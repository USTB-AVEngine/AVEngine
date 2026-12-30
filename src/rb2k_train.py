"""Stage 2 Rocketbox-2K+ (0-4 actors, 12-32s, open-vocab natural language counterfactuals)
trainer & full-val evaluator reusing the EXACT DeltaTrackModel & compute_loss from src/model.py.
STRICT ZERO test/ reads!
"""
import argparse
import json
import math
import os
import pickle
import random
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoTokenizer

_PREEMPTED = False


def _handle_preempt(signum, frame):
    global _PREEMPTED
    _PREEMPTED = True
    print(f"[PREEMPT_SIGNAL] received signal={signum}; will save latest.pt and exit cleanly after current step.", flush=True)


def _append_jsonl(obj: dict, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def _build_clean_gt_ev(batch: dict, device) -> torch.Tensor:
    id_a = batch.get("id_aud_5hz")
    tgt_p = batch.get("target_p")
    asked_s = batch.get("asked_sec")
    B, T = batch["valid_sec"].shape
    if id_a is not None and tgt_p is not None:
        mask = (id_a == tgt_p.view(B, 1, 1)).float()
        if asked_s is not None:
            empty = mask.sum(dim=-1, keepdim=True) < 0.5
            mask = torch.where(empty, asked_s.float().unsqueeze(-1).expand_as(mask), mask)
        return mask.to(device)
    if asked_s is not None:
        return asked_s.float().unsqueeze(-1).expand(B, T, 20).to(device)
    return torch.zeros(B, T, 20, device=device, dtype=torch.float32)


def _atomic_torch_save(obj: dict, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_dump(obj, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _capture_rng_state():
    st = {"py": random.getstate(), "np": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state_all()
    return st


def _restore_rng_state(st: dict):
    try:
        if "py" in st:
            random.setstate(st["py"])
        if "np" in st:
            np.random.set_state(st["np"])
        if "torch_cpu" in st:
            torch.set_rng_state(st["torch_cpu"])
        if torch.cuda.is_available() and "torch_cuda" in st:
            torch.cuda.set_rng_state_all(st["torch_cuda"])
    except Exception as e:
        print(f"[AUTO_RESUME] warning: RNG restore skipped ({e})", flush=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.geometry import build_pool_mapping, bin_centers_rad, mirror_foa_after_cut
from src.dataset import PRE_SYS, POST_STR, _build_cell_fg_and_id, collate_samples
from src.model import DeltaTrackModel, compute_loss


def wrap_rad(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


SECTOR_ANGLES_DEG = [45.0, 135.0, -135.0, -45.0]
SECTOR_ANGLES_RAD = np.radians(SECTOR_ANGLES_DEG).astype(np.float32)
SECTOR_MIRROR_PERM = [3, 2, 1, 0]


def _wrap_rad_np(x: float) -> float:
    return math.atan2(math.sin(x), math.cos(x))


def _find_feat(feat_root: str, split: str, gid: str, n_sectors: int = 1, aud_s4_dir: str = ""):
    vf = os.path.join(feat_root, "vis", f"v_{split}_{gid}.npy")
    if n_sectors == 4:
        a_base = aud_s4_dir if aud_s4_dir else os.path.join(feat_root, "aud_s4")
        af = os.path.join(a_base, f"a4_{split}_{gid}.npy")
        df = os.path.join(feat_root, "dir_s4", f"d4_{split}_{gid}.npy")
    else:
        af = os.path.join(feat_root, "aud", f"a_{split}_{gid}.npy")
        df = os.path.join(feat_root, "dir", f"d_{split}_{gid}.npy")
    if os.path.exists(vf) and os.path.exists(af) and os.path.exists(df):
        return vf, af, df
    return None


def _build_asked_sec(events: list, target_slot: int, T: int) -> np.ndarray:
    asked = np.zeros(T, dtype=np.float32)
    if target_slot < 0:
        return asked
    for ev in events:
        if ev.get("kind") == "reply" and int(ev.get("slot", -99)) == target_slot:
            s0 = max(0, int(math.floor(float(ev["start_s"]))))
            s1 = min(T, int(math.ceil(float(ev["end_s"]))))
            for t in range(s0, s1):
                asked[t] = 1.0
    if asked.sum() == 0:
        for ev in events:
            if int(ev.get("slot", -99)) == target_slot:
                s0 = max(0, int(math.floor(float(ev["start_s"]))))
                s1 = min(T, int(math.ceil(float(ev["end_s"]))))
                for t in range(s0, s1):
                    asked[t] = 1.0
    return asked


def load_rb2k_meta(feat_root: str, split: str, n_sectors: int = 1, use_lm_ask: bool = False,
                   lm_ask_dir: str = "", aud_s4_dir: str = ""):
    assert split in ("train", "val"), f"Forbidden split: {split}"
    meta = pickle.load(open(os.path.join(feat_root, "rb2k_meta.pkl"), "rb"))
    lm_root = lm_ask_dir if lm_ask_dir else os.path.join(feat_root, "lm_ask_s4")
    out = []
    for rec in meta:
        if rec["split"] != split:
            continue
        paths = _find_feat(feat_root, split, rec["group_id"], n_sectors=n_sectors, aud_s4_dir=aud_s4_dir)
        if paths is None:
            continue
        r = dict(rec)
        r["vis_p"], r["aud_p"], r["dir_p"] = paths
        if use_lm_ask:
            lp = os.path.join(lm_root, f"lm_{split}_{rec['group_id']}.npy")
            if not os.path.exists(lp):
                continue
            r["lm_p"] = lp
        out.append(r)
    return out


def make_rb2k_sample(rec: dict, var_idx: int, q: dict, tokenizer, u_pool_np: np.ndarray,
                     max_T: int = 32, max_req_len: int = 40, mirror: bool = False,
                     overlap_dir_id: bool = False, n_sectors: int = 1, qi_pos: int = None):
    T = min(int(rec["T"]), max_T)
    vn = rec["var_names"][var_idx]
    vv = rec["variants"][vn]
    N = int(rec["n_actors"])

    vis = np.load(rec["vis_p"], mmap_mode="r")[:T].astype(np.float32)       # [T, 161, 3584]
    aud_all = np.load(rec["aud_p"], mmap_mode="r")
    dir_all = np.load(rec["dir_p"], mmap_mode="r")
    if n_sectors == 4:
        aud = aud_all[var_idx, :, :T * 25].astype(np.float32)               # [4, T*25, 4864]
        dir25 = dir_all[var_idx, :, :T * 25].astype(np.float32)             # [4, T*25, 6]
    else:
        aud = aud_all[var_idx, :T * 25].astype(np.float32)                  # [T*25, 4864]
        dir25 = dir_all[var_idx, :T * 25].astype(np.float32)                # [T*25, 5]

    az_all = rec["az_1hz"][:, :T].astype(np.float32)                        # [N, T]
    el_all = rec["el_1hz"][:, :T].astype(np.float32)                        # [N, T]
    vis_all = rec["vis_1hz"][:, :T].astype(bool)                            # [N, T]
    act5 = rec["active_5hz"][var_idx, :, :T * 5].astype(bool)               # [N, T*5]

    present = bool(q.get("target_present", True))
    tgt_slot = int(q.get("target_slot", -1)) if present else -1
    rival_slot = int(q.get("rival_slot", -1)) if present else -1
    cut_sec = max(1, min(T - 1, int(round(float(rec.get("prefix_end_s", 4.0))))))

    if present and 0 <= tgt_slot < N:
        az_gt = az_all[tgt_slot].copy()
        el_gt = el_all[tgt_slot].copy()
        vis_tgt = vis_all[tgt_slot].copy()
        tgt_act5 = act5[tgt_slot]
        tgt_speak_sec = tgt_act5.reshape(T, 5).any(axis=1)
        state_gt = np.where(vis_tgt, 0, np.where(tgt_speak_sec, 1, 2)).astype(np.int64)
        asked_sec = _build_asked_sec(vv.get("events", []), tgt_slot, T)
        is_target_t = np.ones(T, dtype=np.bool_)
    else:
        az_gt = np.zeros(T, dtype=np.float32)
        el_gt = np.zeros(T, dtype=np.float32)
        vis_tgt = np.zeros(T, dtype=bool)
        tgt_speak_sec = np.zeros(T, dtype=bool)
        state_gt = np.full(T, 2, dtype=np.int64)  # ABSENT
        asked_sec = np.zeros(T, dtype=np.float32)
        is_target_t = np.zeros(T, dtype=np.bool_)

    d_t = torch.from_numpy(dir25)
    az_t = torch.from_numpy(az_gt)
    vis_t = torch.from_numpy(vis)
    aud_t = torch.from_numpy(aud)
    az_all_t = az_all.copy()
    vis_all_t = vis_all.copy()
    if mirror:
        # Full-clip horizontal mirror: flip visual patches (cols 0..22), negate az, negate uy
        vis_t = vis_t.view(T, 7, 23, -1).flip(dims=[2]).reshape(T, 161, -1).contiguous()
        if n_sectors == 4:
            aud_t = aud_t[SECTOR_MIRROR_PERM].contiguous()
            d_t = d_t[SECTOR_MIRROR_PERM].clone()
            d_t[..., 1] = -d_t[..., 1]
        else:
            d_t = d_t.clone()
            d_t[:, 1] = -d_t[:, 1]
        az_t = -az_t
        if N > 0:
            az_all_t = -az_all_t

    # Build audio VAD / speaker ID / asked-sector labels AFTER mirror so indices match sectors!
    asked_aud_mask = None
    if n_sectors == 4:
        vad_s = np.zeros((T, 4, 5), dtype=np.float32)
        id_s = np.full((T, 4, 5), -1, dtype=np.int64)
        ask_s = np.zeros((T, 4, 5), dtype=np.float32)
        r65 = math.radians(65.0)
        r55 = math.radians(55.0)
        az_tgt_np = az_t.numpy()
        for t in range(T):
            # Sector mask for target's asked reply second
            if present and asked_sec[t] > 0.5:
                diffs_t = [abs(_wrap_rad_np(float(az_tgt_np[t]) - float(SECTOR_ANGLES_RAD[s]))) for s in range(4)]
                s_best = int(np.argmin(diffs_t))
                for s in range(4):
                    if s == s_best or diffs_t[s] <= r55:
                        ask_s[t, s, :] = 1.0
            for sf in range(5):
                k = t * 5 + sf
                who = np.where(act5[:, k])[0] if N > 0 else np.empty(0, dtype=np.int64)
                if len(who) == 0:
                    continue
                # Nearest sector owner per active speaker (assigns clean IDs to simultaneous speakers in distinct quadrants!)
                sec_owners = [[] for _ in range(4)]
                for p in who:
                    p_i = int(p)
                    az_p = float(az_all_t[p_i, t])
                    diffs = [abs(_wrap_rad_np(az_p - float(SECTOR_ANGLES_RAD[s]))) for s in range(4)]
                    s_near = int(np.argmin(diffs))
                    sec_owners[s_near].append(p_i)
                    for s in range(4):
                        if diffs[s] <= r65:
                            vad_s[t, s, sf] = 1.0
                if present:
                    for s in range(4):
                        if len(sec_owners[s]) == 1:
                            id_s[t, s, sf] = sec_owners[s][0]
        vad_gt = vad_s.reshape(T, 20)
        id_aud_5hz = id_s.reshape(T, 20)
        asked_aud_mask = ask_s.reshape(T, 20)
    else:
        if present and 0 <= tgt_slot < N:
            id_aud_5hz = np.full(T * 5, -1, dtype=np.int64)
            for k in range(T * 5):
                who = np.where(act5[:, k])[0]
                if len(who) == 1:
                    id_aud_5hz[k] = int(who[0])
                elif overlap_dir_id and len(who) >= 2:
                    t_sec = k // 5
                    sub = dir25[k * 5:(k + 1) * 5]
                    if sub.shape[0] > 0:
                        j_star = int(np.argmax(sub[:, 3]))
                        if float(sub[j_star, 3]) > 0.35:
                            az_obs = math.atan2(float(sub[j_star, 1]), float(sub[j_star, 0]))
                            errs = []
                            for p in who:
                                d_ang = az_obs - float(az_all[int(p), t_sec])
                                errs.append(abs(math.atan2(math.sin(d_ang), math.cos(d_ang))))
                            order = np.argsort(errs)
                            if errs[order[0]] < math.radians(25.0) and (errs[order[1]] - errs[order[0]]) > math.radians(20.0):
                                id_aud_5hz[k] = int(who[order[0]])
            id_aud_5hz = id_aud_5hz.reshape(T, 5)
        else:
            id_aud_5hz = np.full((T, 5), -1, dtype=np.int64)
        vad_gt = act5.any(axis=0).astype(np.float32).reshape(T, 5) if N > 0 else np.zeros((T, 5), dtype=np.float32)

    fg_pool_gt, id_vis_pool = _build_cell_fg_and_id(az_all_t, vis_all_t, u_pool_np) if N > 0 else (
        np.zeros((T, u_pool_np.shape[0]), dtype=np.float32),
        np.full((T, u_pool_np.shape[0]), -1, dtype=np.int64),
    )

    q_text = str(q["text"]).strip()
    pre_ids = tokenizer.encode(PRE_SYS + q_text + "\n", add_special_tokens=False)
    if len(pre_ids) > max_req_len:
        pre_ids = pre_ids[:max_req_len]
    post_ids = tokenizer.encode(POST_STR, add_special_tokens=False)

    # Zero vis_all mask passed to collate/loss_id on absent queries so compute_loss never fires false loss_id
    vis_all_for_loss = vis_all_t if present else np.zeros_like(vis_all_t)
    prefix_floor_sec = max(0, min(T, int(math.floor(float(rec.get("prefix_end_s", 4.0)) + 1e-6))))
    is_double_swap = False
    vns = rec.get("var_names", [])
    if len(vns) >= 2:
        a0 = rec["variants"][vns[0]].get("assignment", {}) or {}
        a1 = rec["variants"][vns[1]].get("assignment", {}) or {}
        n_diff = sum(1 for kk in set(a0.keys()) | set(a1.keys()) if a0.get(kk) != a1.get(kk))
        is_double_swap = (n_diff >= 4)

    sample = {
        "h_vis_fine": vis_t.to(torch.float16),
        "h_aud_25hz": aud_t.to(torch.float16),
        "dir_25hz": d_t,
        "pre_ids": torch.tensor(pre_ids, dtype=torch.long),
        "post_ids": torch.tensor(post_ids, dtype=torch.long),
        "az_gt": az_t,
        "el_gt": torch.from_numpy(el_gt),
        "state_gt": torch.from_numpy(state_gt),
        "is_target": torch.from_numpy(is_target_t),
        "asked_sec": torch.from_numpy(asked_sec),
        "fg_pool_gt": torch.from_numpy(fg_pool_gt),
        "id_vis_pool": torch.from_numpy(id_vis_pool),
        "id_aud_5hz": torch.from_numpy(id_aud_5hz),
        "vad_gt": torch.from_numpy(vad_gt),
        "az_all": torch.from_numpy(az_all_t) if N > 0 else torch.zeros(1, T),
        "vis_all": torch.from_numpy(vis_all_for_loss) if N > 0 else torch.zeros(1, T, dtype=torch.bool),
        "N": N,
        "n_people": N,
        "target_p": max(0, tgt_slot),
        "rival_p": max(-1, rival_slot),
        "target_present": present,
        "cut_sec": cut_sec,
        "prefix_floor_sec": prefix_floor_sec,
        "prefix_end_s": float(rec.get("prefix_end_s", 4.0)),
        "mirror": bool(mirror),
        "query_text": q_text,
        "is_double_swap": is_double_swap,
        "T": T,
        "gid": rec["group_id"],
        "var_name": vn,
        "q_idx": int(q.get("q_idx", 0)),
        "family": q.get("family", rec.get("family", "unknown")),
        "is_ood_role": any(s.get("is_ood_role", False) for s in rec.get("slots", []) if s.get("slot_id") == tgt_slot),
        "is_ood_fam": bool(rec.get("is_ood_family", False)),
        "regime": rec.get("regime", "unknown"),
        "duration_s": int(rec["T"]),
        "tgt_speak_sec": tgt_speak_sec,
        "vis_tgt": vis_tgt,
    }
    if asked_aud_mask is not None:
        sample["asked_aud_mask"] = torch.from_numpy(asked_aud_mask)
    if "lm_p" in rec:
        lm_all = np.load(rec["lm_p"], mmap_mode="r")
        if qi_pos is None:
            q_list = vv.get("queries", [])
            qi_pos = 0
            for _k, _qq in enumerate(q_list):
                if _qq is q or (_qq.get("q_idx") == q.get("q_idx") and _qq.get("text") == q.get("text")):
                    qi_pos = _k
                    break
        lm_s = lm_all[var_idx, qi_pos, :, :, :T].astype(np.float32).copy()
        if mirror and n_sectors == 4:
            lm_s = lm_s[:, SECTOR_MIRROR_PERM, :].copy()
        sample["lm_ask"] = torch.from_numpy(lm_s)
    return sample


class RB2KDataset(Dataset):
    def __init__(self, recs: list, tokenizer, n_virtual: int, max_T: int = 32,
                 mirror_prob: float = 0.5, paired: bool = True, seed: int = 42,
                 overlap_dir_id: bool = False, n_sectors: int = 1, abs_prob: float = 0.0,
                 n_vis_pool: int = 8):
        self.recs = recs
        self.tokenizer = tokenizer
        self.n_virtual = n_virtual
        self.max_T = max_T
        self.mirror_prob = mirror_prob
        self.paired = paired
        self.seed = seed
        self.overlap_dir_id = bool(overlap_dir_id)
        self.n_sectors = int(n_sectors)
        self.abs_prob = float(abs_prob)
        self.n_vis_pool = int(n_vis_pool)
        _, u_pool, _, _ = build_pool_mapping(7, 23, 1, self.n_vis_pool, 100.0)
        self.u_pool_np = u_pool.numpy()
        self.abs_items = []
        for r in recs:
            for vi, vn in enumerate(r["var_names"]):
                for qi, q in enumerate(r["variants"][vn].get("queries", [])):
                    if not bool(q.get("target_present", True)):
                        self.abs_items.append((r, vi, qi, q))
        # Separate indices that have valid paired counterfactuals (v00 + v01 with swapped target_slot)
        self.cf_recs = []
        for r in recs:
            if len(r["var_names"]) >= 2:
                q0 = r["variants"][r["var_names"][0]].get("queries", [])
                q1 = r["variants"][r["var_names"][1]].get("queries", [])
                if q0 and q1 and len(q0) == len(q1):
                    self.cf_recs.append(r)

    def __len__(self):
        return self.n_virtual

    def __getitem__(self, idx):
        rng = random.Random(self.seed * 1000003 + idx)
        mirror = rng.random() < self.mirror_prob
        if self.abs_prob > 0.0 and self.abs_items and rng.random() < self.abs_prob:
            rec, vi, qi, q = rng.choice(self.abs_items)
            s = make_rb2k_sample(rec, vi, q, self.tokenizer, self.u_pool_np, self.max_T, mirror=mirror, overlap_dir_id=self.overlap_dir_id, n_sectors=self.n_sectors, qi_pos=qi)
            return [s, s] if self.paired else s
        if self.paired and self.cf_recs and rng.random() < 0.75:
            rec = rng.choice(self.cf_recs)
            v0, v1 = 0, 1
            q_list0 = rec["variants"][rec["var_names"][v0]]["queries"]
            q_list1 = rec["variants"][rec["var_names"][v1]]["queries"]
            qi = rng.randrange(len(q_list0))
            return [
                make_rb2k_sample(rec, v0, q_list0[qi], self.tokenizer, self.u_pool_np, self.max_T, mirror=mirror, overlap_dir_id=self.overlap_dir_id, n_sectors=self.n_sectors, qi_pos=qi),
                make_rb2k_sample(rec, v1, q_list1[qi], self.tokenizer, self.u_pool_np, self.max_T, mirror=mirror, overlap_dir_id=self.overlap_dir_id, n_sectors=self.n_sectors, qi_pos=qi),
            ]
        rec = rng.choice(self.recs)
        vi = rng.randrange(len(rec["var_names"]))
        qs = rec["variants"][rec["var_names"][vi]].get("queries", [])
        if not qs:
            return self.__getitem__(idx + 1)
        qi = rng.randrange(len(qs))
        q = qs[qi]
        s = make_rb2k_sample(rec, vi, q, self.tokenizer, self.u_pool_np, self.max_T, mirror=mirror, overlap_dir_id=self.overlap_dir_id, n_sectors=self.n_sectors, qi_pos=qi)
        return [s, s] if self.paired else s


def _angle_stats(errs: list):
    if not errs:
        return {"n": 0, "median": -1.0, "at10": 0.0, "at15": 0.0, "at20": 0.0}
    a = np.asarray(errs, dtype=np.float32)
    return {
        "n": int(len(a)),
        "median": round(float(np.median(a)), 2),
        "at10": round(float(100.0 * (a <= 10.0).mean()), 2),
        "at15": round(float(100.0 * (a <= 15.0).mean()), 2),
        "at20": round(float(100.0 * (a <= 20.0).mean()), 2),
    }


@torch.no_grad()
def eval_rb2k(model, recs: list, tokenizer, device, bs: int = 4,
              max_T: int = 32, fast_limit: int = 0, b_override: str = None,
              n_sectors: int = 1, b_to_attn: bool = True, b_to_head: bool = True,
              n_vis_pool: int = 8):
    model.eval()
    _, u_pool, _, _ = build_pool_mapping(7, 23, 1, int(n_vis_pool), 100.0)
    u_pool_np = u_pool.numpy()
    centers = bin_centers_rad(72, device=torch.device("cpu"), dtype=torch.float32)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    use_recs = recs[:fast_limit] if fast_limit > 0 else recs
    samples = []
    for rec in use_recs:
        for vi, vn in enumerate(rec["var_names"]):
            qs = rec["variants"][vn].get("queries", [])
            # Sample up to 2 queries per variant on fast eval, all queries on full eval
            q_iter = qs[:2] if fast_limit > 0 else qs
            for qi_pos, q in enumerate(q_iter):
                samples.append(make_rb2k_sample(rec, vi, q, tokenizer, u_pool_np, max_T, mirror=False, n_sectors=n_sectors, qi_pos=qi_pos))

    cf_ok_by_key = defaultdict(dict)  # (gid, q_idx) -> {var_name: bool}
    id_ok_all, id_by_n, id_by_dur = [], defaultdict(list), defaultdict(list)
    id_ood_role, id_seen_role, id_ood_fam, id_seen_fam = [], [], [], []
    err_in, err_off, err_all360 = [], [], []
    abs_tp, abs_n, pres_fp, pres_n = 0, 0, 0, 0

    for i in range(0, len(samples), bs):
        chunk = samples[i:i + bs]
        batch = collate_samples(chunk, pad_token_id=pad_id)
        out = model(
            h_vis_fine=batch["h_vis_fine"].to(device),
            h_aud_25hz=batch["h_aud_25hz"].to(device),
            dir_25hz=batch["dir_25hz"].to(device),
            pre_ids=batch["pre_ids"].to(device),
            pre_len=batch["pre_len"].to(device),
            post_ids=batch["post_ids"].to(device),
            valid_sec=batch["valid_sec"].to(device),
            b_override=b_override,
            lm_ask=(batch["lm_ask"].to(device) if "lm_ask" in batch else None),
            b_to_attn=b_to_attn,
            b_to_head=b_to_head,
        )
        az_lp = out["head"]["az_logp"].float().cpu()
        az_pred = centers[az_lp.argmax(dim=-1)].numpy()
        st_pred = out["head"]["state_logits"].float().argmax(dim=-1).cpu().numpy()

        for k, s in enumerate(chunk):
            T = s["T"]
            if not s["target_present"]:
                abs_n += T
                abs_tp += int((st_pred[k, :T] == 2).sum())
                continue
            pres_n += T
            pres_fp += int((st_pred[k, :T] == 2).sum())
            az_gt = s["az_gt"].numpy()
            st_gt = s["state_gt"].numpy()
            for t in range(T):
                err = abs(math.degrees(float(wrap_rad(torch.tensor(az_pred[k, t] - az_gt[t])).item())))
                if st_gt[t] == 0:
                    err_in.append(err)
                    err_all360.append(err)
                elif st_gt[t] == 1:
                    err_off.append(err)
                    err_all360.append(err)

            # Identity discrimination vs rival_slot across active/visible seconds
            tgt_p, riv_p, N = s["target_p"], s["rival_p"], s["n_people"]
            if 0 <= riv_p < N and tgt_p != riv_p:
                az_all = s["az_all"].numpy()
                vis_all = s["vis_all"].numpy()
                sc_t, sc_r = 0.0, 0.0
                used = 0
                for t in range(T):
                    if vis_all[tgt_p, t] or vis_all[riv_p, t] or s["tgt_speak_sec"][t]:
                        bt = int(torch.argmin(torch.abs(wrap_rad(centers - az_all[tgt_p, t]))).item())
                        br = int(torch.argmin(torch.abs(wrap_rad(centers - az_all[riv_p, t]))).item())
                        sc_t += float(az_lp[k, t, bt].item())
                        sc_r += float(az_lp[k, t, br].item())
                        used += 1
                if used > 0:
                    ok = bool(sc_t > sc_r)
                    id_ok_all.append(ok)
                    id_by_n[str(N)].append(ok)
                    id_by_dur[str(s["duration_s"])].append(ok)
                    (id_ood_role if s["is_ood_role"] else id_seen_role).append(ok)
                    (id_ood_fam if s["is_ood_fam"] else id_seen_fam).append(ok)
                    cf_ok_by_key[(s["gid"], s["q_idx"])][s["var_name"]] = ok

    cf_pairs = [v for v in cf_ok_by_key.values() if len(v) >= 2]
    cf_both = round(100.0 * np.mean([all(v.values()) for v in cf_pairs]), 2) if cf_pairs else 0.0
    return {
        "n_samples": len(samples),
        "n_id_queries": len(id_ok_all),
        "id_each": round(100.0 * float(np.mean(id_ok_all)), 2) if id_ok_all else 0.0,
        "n_cf_pairs": len(cf_pairs),
        "cf_pair_both": cf_both,
        "ang_all360": _angle_stats(err_all360),
        "ang_in_fov": _angle_stats(err_in),
        "ang_off_screen": _angle_stats(err_off),
        "absence_reject_acc": round(100.0 * abs_tp / max(1, abs_n), 2) if abs_n else -1.0,
        "present_false_abs": round(100.0 * pres_fp / max(1, pres_n), 2) if pres_n else 0.0,
        "by_n_actors": {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(id_by_n.items())},
        "by_duration_s": {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(id_by_dur.items())},
        "seen_role_id": round(100.0 * float(np.mean(id_seen_role)), 2) if id_seen_role else -1.0,
        "ood_role_id": round(100.0 * float(np.mean(id_ood_role)), 2) if id_ood_role else -1.0,
        "seen_fam_id": round(100.0 * float(np.mean(id_seen_fam)), 2) if id_seen_fam else -1.0,
        "ood_fam_id": round(100.0 * float(np.mean(id_ood_fam)), 2) if id_ood_fam else -1.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_root", default="./data/rb2k")
    ap.add_argument("--model_path", default="./pretrained/Qwen2.5-Omni-7B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iface", default="I1", choices=["I0", "I1", "I2", "I3"])
    ap.add_argument("--head", default="H1", choices=["H0", "H1", "H2"])
    ap.add_argument("--use_graph", type=int, default=1)
    ap.add_argument("--geo_graph", type=int, default=0)
    ap.add_argument("--mem_mode", default="hybrid", choices=["hybrid", "hebb_only", "delta_only"])
    ap.add_argument("--graph_alpha_init", type=float, default=1.5)
    ap.add_argument("--dual_cue", type=int, default=0)
    ap.add_argument("--sharp_pool", type=int, default=0)
    ap.add_argument("--full_horizon_id", type=int, default=0)
    ap.add_argument("--overlap_dir_id", type=int, default=0)
    ap.add_argument("--n_sectors", type=int, default=1)
    ap.add_argument("--sector_iso", type=int, default=0)
    ap.add_argument("--vis_cue_gamma_init", type=float, default=0.5)
    ap.add_argument("--query_cond_ask", type=int, default=0)
    ap.add_argument("--ask_scale_init", type=float, default=20.0)
    ap.add_argument("--pure_voice_graph", type=int, default=0)
    ap.add_argument("--xtime_aa", type=int, default=0)
    ap.add_argument("--znorm_btgt", type=int, default=0)
    ap.add_argument("--freeze_low_layers", type=int, default=0)
    ap.add_argument("--use_lm_ask", type=int, default=0)
    ap.add_argument("--no_ask_res", type=int, default=0)
    ap.add_argument("--vis_to_ask", type=int, default=0)
    ap.add_argument("--vis_to_ask_init", type=float, default=0.8)
    ap.add_argument("--lm_ask_only", type=int, default=0)
    ap.add_argument("--fg_vis_ptr", type=int, default=0)
    ap.add_argument("--b_state_head", type=int, default=0)
    ap.add_argument("--qk_cap", type=float, default=0.0)
    ap.add_argument("--block_graph_std", type=int, default=0)
    ap.add_argument("--no_cannot_link", type=int, default=0)
    ap.add_argument("--sec_pool_aa", type=int, default=0)
    ap.add_argument("--global_vv", type=int, default=0)
    ap.add_argument("--beta_vv_init", type=float, default=15.0)
    ap.add_argument("--beta_ptr_init", type=float, default=-1.0)
    ap.add_argument("--beta_aa_init", type=float, default=-1.0)
    ap.add_argument("--aud_s4_dir", type=str, default="")
    ap.add_argument("--lm_ask_dir", type=str, default="")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--paired", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr_front", type=float, default=2e-4)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--mid_lora_lr_scale", type=float, default=1.0)
    ap.add_argument("--lambda_bind", type=float, default=0.4)
    ap.add_argument("--lambda_aud_ptr", type=float, default=0.0)
    ap.add_argument("--delta_lambda", type=float, default=1.0)
    ap.add_argument("--kappa_init", type=float, default=20.0)
    ap.add_argument("--kappa_max", type=float, default=80.0)
    ap.add_argument("--decay_free", type=int, default=0)
    ap.add_argument("--delta_eta_init", type=float, default=0.0)
    ap.add_argument("--foa_spec_head", type=int, default=0)
    ap.add_argument("--kalman_mem", type=int, default=0)
    ap.add_argument("--steered_aud_keys", type=int, default=0)
    ap.add_argument("--steered_m4_only", type=int, default=0)
    ap.add_argument("--deep_mem_bridge", type=int, default=0)
    ap.add_argument("--deep_cue_gate", type=int, default=0)
    ap.add_argument("--mid_lora_start", type=int, default=-1)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_end", type=int, default=-1)
    ap.add_argument("--lora_target_scope", default="all_linear", choices=["all_linear", "attn_only"])
    ap.add_argument("--mem_arch", default="delta_kalman", choices=["delta_kalman", "gru", "cross_attn_sw", "linear_attn", "titans_mom"])
    ap.add_argument("--clean_gt_evidence", type=int, default=0)
    ap.add_argument("--save_milestone_steps", type=str, default="")
    ap.add_argument("--train_only", type=int, default=0)
    ap.add_argument("--vram_target_gb", type=float, default=0.0)
    ap.add_argument("--high_util_80g", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--off_state_w", type=float, default=2.5)
    ap.add_argument("--abs_state_w", type=float, default=1.0)
    ap.add_argument("--abs_prob", type=float, default=0.0)
    ap.add_argument("--mirror_prob", type=float, default=0.5)
    ap.add_argument("--max_T", type=int, default=32)
    ap.add_argument("--ckpt_layers", type=int, default=-1)
    ap.add_argument("--eval_every", type=int, default=300)
    ap.add_argument("--eval_fast", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_only", type=str, default="")
    ap.add_argument("--audit_causal", type=int, default=0)
    ap.add_argument("--b_to_attn", type=int, default=1)
    ap.add_argument("--b_to_head", type=int, default=1)
    ap.add_argument("--b_to_tokens", type=int, default=0)
    ap.add_argument("--train_zero_b", type=int, default=0)
    ap.add_argument("--evidence_only", type=int, default=0)
    ap.add_argument("--n_vis_pool", type=int, default=8)
    ap.add_argument("--ws_gate", type=int, default=0)
    ap.add_argument("--card_w_init", type=float, default=0.05)
    ap.add_argument("--hier_abs_head", type=int, default=0)
    ap.add_argument("--auto_resume", type=int, default=1)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--save_every", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    signal.signal(signal.SIGTERM, _handle_preempt)
    signal.signal(signal.SIGINT, _handle_preempt)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    set_seed(args.seed)
    device = torch.device("cuda:0")
    pf_val = 2
    if args.high_util_80g:
        args.ckpt_layers = 0
        pf_val = 4
        tot_b = torch.cuda.get_device_properties(device).total_memory
        if args.vram_target_gb == 0.0 and tot_b >= 70 * (1024 ** 3):
            args.vram_target_gb = 64.0
    milestone_steps = {
        int(x.strip()) for x in args.save_milestone_steps.split(",") if x.strip().isdigit()
    }
    telem_path = os.path.join(args.out, "telemetry.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    need_val = (not args.train_only) or bool(args.eval_only)
    tr_recs = load_rb2k_meta(args.feat_root, "train", n_sectors=args.n_sectors,
                             use_lm_ask=bool(args.use_lm_ask), lm_ask_dir=args.lm_ask_dir,
                             aud_s4_dir=args.aud_s4_dir)
    va_recs = (
        load_rb2k_meta(args.feat_root, "val", n_sectors=args.n_sectors,
                       use_lm_ask=bool(args.use_lm_ask), lm_ask_dir=args.lm_ask_dir,
                       aud_s4_dir=args.aud_s4_dir)
        if need_val else []
    )
    print(f"=== RB2K+ Loaded (STRICT ZERO test/, need_val={need_val}, n_sectors={args.n_sectors}, use_lm_ask={args.use_lm_ask}, aud_s4_dir={args.aud_s4_dir or 'aud_s4'}, lm_ask_dir={args.lm_ask_dir or 'lm_ask_s4'}): train={len(tr_recs)} val={len(va_recs)} ===", flush=True)
    assert len(tr_recs) > 500
    if need_val:
        assert len(va_recs) > 50

    model = DeltaTrackModel(
        model_path=args.model_path, iface=args.iface, head_type=args.head,
        use_graph=bool(args.use_graph), mem_mode=args.mem_mode,
        graph_alpha_init=args.graph_alpha_init, grad_ckpt=(int(args.ckpt_layers) != 0), ckpt_layers=args.ckpt_layers,
        dual_cue=bool(args.dual_cue), sharp_pool=bool(args.sharp_pool),
        n_sectors=args.n_sectors,
        sector_iso=bool(args.sector_iso),
        vis_cue_gamma_init=args.vis_cue_gamma_init,
        geo_graph=bool(args.geo_graph),
        query_cond_ask=bool(args.query_cond_ask),
        ask_scale_init=args.ask_scale_init,
        pure_voice_graph=bool(args.pure_voice_graph),
        xtime_aa=bool(args.xtime_aa),
        znorm_btgt=bool(args.znorm_btgt),
        freeze_low_layers=bool(args.freeze_low_layers),
        use_lm_ask=bool(args.use_lm_ask),
        no_ask_res=bool(args.no_ask_res),
        vis_to_ask=bool(args.vis_to_ask),
        vis_to_ask_init=args.vis_to_ask_init,
        lm_ask_only=bool(args.lm_ask_only),
        fg_vis_ptr=bool(args.fg_vis_ptr),
        b_state_head=bool(args.b_state_head),
        qk_cap=args.qk_cap,
        block_graph_std=bool(args.block_graph_std),
        no_cannot_link=bool(args.no_cannot_link),
        sec_pool_aa=bool(args.sec_pool_aa),
        global_vv=bool(args.global_vv),
        beta_vv_init=args.beta_vv_init,
        beta_ptr_init=args.beta_ptr_init,
        beta_aa_init=args.beta_aa_init,
        n_vis_pool=args.n_vis_pool,
        ws_gate=bool(args.ws_gate),
        card_w_init=args.card_w_init,
        hier_abs_head=int(args.hier_abs_head),
        b_to_tokens=bool(args.b_to_tokens),
        evidence_only=bool(args.evidence_only),
        delta_lambda=float(args.delta_lambda),
        kappa_init=float(args.kappa_init),
        kappa_max=float(args.kappa_max),
        decay_free=bool(args.decay_free),
        delta_eta_init=float(args.delta_eta_init),
        foa_spec_head=bool(args.foa_spec_head),
        kalman_mem=bool(args.kalman_mem),
        steered_aud_keys=bool(args.steered_aud_keys),
        steered_m4_only=bool(args.steered_m4_only),
        deep_mem_bridge=bool(args.deep_mem_bridge),
        deep_cue_gate=int(args.deep_cue_gate),
        mid_lora_start=int(args.mid_lora_start),
        lora_r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_end=int(args.lora_end),
        lora_target_scope=args.lora_target_scope,
        mem_arch=args.mem_arch,
    ).to(device)
    front_p, lora_p, param_groups = model.param_groups_split(
        args.lr_front, args.lr_lora, mid_lora_lr_scale=args.mid_lora_lr_scale
    )
    base_lrs = [float(pg["lr"]) for pg in param_groups]
    if args.evidence_only:
        args.b_to_attn = 0
        args.b_to_head = 0
        args.b_to_tokens = 0
        args.lambda_bind = 0.0
    print(f"RB2K Model iface={args.iface} head={args.head} graph={args.use_graph} geo_graph={args.geo_graph} mem={args.mem_mode} dlam={args.delta_lambda} kalman={args.kalman_mem} steered={args.steered_aud_keys} steered_m4={args.steered_m4_only} deep={args.deep_mem_bridge} deep_gate={args.deep_cue_gate} mid_lora={args.mid_lora_start} mid_lr_sc={args.mid_lora_lr_scale} decay_free={args.decay_free} eta_init={args.delta_eta_init} foa_spec={args.foa_spec_head} off_w={args.off_state_w} "
          f"n_sectors={args.n_sectors} n_vp={args.n_vis_pool} ws_g={args.ws_gate} cw={args.card_w_init} habs={args.hier_abs_head} btok={args.b_to_tokens} evonly={args.evidence_only} tzb={args.train_zero_b} sector_iso={args.sector_iso} qask={args.query_cond_ask} asc={args.ask_scale_init} "
          f"pvoice={args.pure_voice_graph} xtime_aa={args.xtime_aa} sec1hz={args.sec_pool_aa} gvv={args.global_vv} bvv={args.beta_vv_init} bpi={args.beta_ptr_init} blkstd={args.block_graph_std} nocl={args.no_cannot_link} baa={args.beta_aa_init} znorm={args.znorm_btgt} frz_low={args.freeze_low_layers} lm_ask={args.use_lm_ask} no_ar={args.no_ask_res} v2a={args.vis_to_ask} lmonly={args.lm_ask_only} fgptr={args.fg_vis_ptr} v2ai={args.vis_to_ask_init} bstate={args.b_state_head} qkcap={args.qk_cap} "
          f"vis_gamma={args.vis_cue_gamma_init} dual_cue={args.dual_cue} sharp_pool={args.sharp_pool} full_hid={args.full_horizon_id} ov_dir={args.overlap_dir_id} abs_w={args.abs_state_w} abs_p={args.abs_prob} "
          f"front={sum(p.numel() for p in front_p)/1e6:.2f}M lora={sum(p.numel() for p in lora_p)/1e6:.2f}M", flush=True)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"], strict=False)
        print(f"Loaded {args.eval_only} step={ck.get('step')}", flush=True)
        default_b_ov = "zero" if (args.train_zero_b and not args.evidence_only) else None
        res = {"rb2k_val": eval_rb2k(model, va_recs, tokenizer, device, bs=args.eval_bs, max_T=args.max_T, b_override=default_b_ov, n_sectors=args.n_sectors, b_to_attn=bool(args.b_to_attn), b_to_head=bool(args.b_to_head), n_vis_pool=args.n_vis_pool)}
        print(f"[EVAL_ONLY] rb2k_val: {res['rb2k_val']}", flush=True)
        if args.audit_causal:
            res["causal_zero_B"] = eval_rb2k(model, va_recs, tokenizer, device, bs=args.eval_bs, max_T=args.max_T, b_override="zero", n_sectors=args.n_sectors, b_to_attn=bool(args.b_to_attn), b_to_head=bool(args.b_to_head), n_vis_pool=args.n_vis_pool)
            print(f"[EVAL_ONLY] causal_zero_B: {res['causal_zero_B']}", flush=True)
            res["causal_shuffle_B"] = eval_rb2k(model, va_recs, tokenizer, device, bs=args.eval_bs, max_T=args.max_T, b_override="shuffle", n_sectors=args.n_sectors, b_to_attn=bool(args.b_to_attn), b_to_head=bool(args.b_to_head), n_vis_pool=args.n_vis_pool)
            print(f"[EVAL_ONLY] causal_shuffle_B: {res['causal_shuffle_B']}", flush=True)
        _atomic_json_dump(res, os.path.join(args.out, "eval_results.json"))
        return

    ds = RB2KDataset(tr_recs, tokenizer, n_virtual=args.steps * args.bs * args.grad_accum + 64,
                     max_T=args.max_T, mirror_prob=args.mirror_prob, paired=bool(args.paired),
                     seed=args.seed, overlap_dir_id=bool(args.overlap_dir_id), n_sectors=args.n_sectors,
                     abs_prob=args.abs_prob, n_vis_pool=args.n_vis_pool)
    print(f"Dataset ready: abs_items={len(ds.abs_items)} cf_recs={len(ds.cf_recs)} abs_prob={args.abs_prob}", flush=True)
    opt = torch.optim.AdamW(param_groups)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}

    start_step = 0
    best_score = -1.0
    history = []
    latest_path = os.path.join(args.out, "latest.pt")
    best_path = os.path.join(args.out, "best.pt")
    hist_path = os.path.join(args.out, "eval_history.json")
    resume_path = args.resume if args.resume else (latest_path if args.auto_resume else "")
    if resume_path and os.path.exists(resume_path):
        ck = None
        for cand in [resume_path] + ([best_path] if resume_path == latest_path and os.path.exists(best_path) else []):
            try:
                ck = torch.load(cand, map_location="cpu", weights_only=False)
                if cand != resume_path:
                    print(f"[AUTO_RESUME] WARNING: fallback loaded {cand}", flush=True)
                resume_path = cand
                break
            except Exception as e:
                print(f"[AUTO_RESUME] WARNING: failed loading {cand} ({e})", flush=True)
        if ck is not None:
            missing, unexpected = model.load_state_dict(ck["state"], strict=False)
            assert len(unexpected) == 0, f"Unexpected keys in resume ckpt: {unexpected[:10]}"
            if "opt_state" in ck:
                opt.load_state_dict(ck["opt_state"])
                has_opt = True
            else:
                has_opt = False
                print("[AUTO_RESUME] legacy ckpt without opt_state; optimizer re-initialized", flush=True)
            start_step = int(ck.get("step", 0))
            best_score = float(ck.get("best_score", -1.0))
            history = list(ck.get("history", []))
            if not history and os.path.exists(hist_path):
                try:
                    history = json.load(open(hist_path, "r", encoding="utf-8"))
                except Exception:
                    history = []
            if best_score < 0.0 and history:
                best_score = max(float(h.get("cf_pair_both", 0.0)) + float(h.get("id_each", 0.0)) for h in history)
            if "rng" in ck:
                _restore_rng_state(ck["rng"])
            print(f"[AUTO_RESUME] resumed from {resume_path} step={start_step}/{args.steps} best_score={best_score:.2f} opt={has_opt} hist={len(history)}", flush=True)

    if start_step >= args.steps:
        print(f"[AUTO_RESUME] Already reached step={start_step}/{args.steps}; skipping training.", flush=True)
        return

    sub_start = start_step * args.bs * args.grad_accum
    sub_ds = Subset(ds, range(sub_start, len(ds)))
    nw = 0 if args.smoke else (max(1, args.num_workers) if len(sub_ds) > 0 else 0)
    dl_kw = dict(batch_size=args.bs, shuffle=False, num_workers=nw, pin_memory=True,
                 collate_fn=lambda b: collate_samples(b, pad_token_id=pad_id))
    if nw > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = int(pf_val)
    dl = DataLoader(sub_ds, **dl_kw)
    it = iter(dl)
    _vram_ballast = None

    def lr_scale(step):
        if step < args.warmup:
            return float(step + 1) / float(max(1, args.warmup))
        prog = float(step - args.warmup) / float(max(1, args.steps - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.time()
    max_step = min(args.steps, start_step + 3) if args.smoke else args.steps
    move_keys = ["h_vis_fine", "h_aud_25hz", "dir_25hz", "pre_ids", "pre_len", "post_ids",
                 "valid_sec", "az_gt", "el_gt", "state_gt", "is_target", "asked_sec",
                 "fg_pool_gt", "id_vis_pool", "id_aud_5hz", "vad_gt",
                 "az_all_pad", "vis_all_pad", "n_people", "target_p", "cut_sec"]

    def _save_latest(cur_step: int):
        state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names}
        _atomic_torch_save({
            "step": cur_step,
            "args": vars(args),
            "state": state_cpu,
            "opt_state": opt.state_dict(),
            "best_score": best_score,
            "history": history,
            "rng": _capture_rng_state(),
        }, latest_path)
        return state_cpu

    for step in range(start_step + 1, max_step + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        sc = lr_scale(step - 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc
        agg = {"loss": 0.0, "l_traj": 0.0, "l_az": 0.0, "l_state": 0.0, "l_id": 0.0, "l_ask_mid": 0.0, "l_ask_sec": 0.0, "l_vis_mid": 0.0, "l_pres": 0.0, "l_bind": 0.0}
        for _ in range(args.grad_accum):
            batch = next(it)
            for k in move_keys:
                batch[k] = batch[k].to(device, non_blocking=True)
            if "asked_aud_mask" in batch:
                batch["asked_aud_mask"] = batch["asked_aud_mask"].to(device, non_blocking=True)
            if "lm_ask" in batch:
                batch["lm_ask"] = batch["lm_ask"].to(device, non_blocking=True)
            out = model(
                h_vis_fine=batch["h_vis_fine"], h_aud_25hz=batch["h_aud_25hz"],
                dir_25hz=batch["dir_25hz"], pre_ids=batch["pre_ids"], pre_len=batch["pre_len"],
                post_ids=batch["post_ids"], valid_sec=batch["valid_sec"],
                lm_ask=batch.get("lm_ask"),
                b_override=("zero" if (args.train_zero_b and not args.evidence_only) else None),
                b_to_attn=bool(args.b_to_attn),
                b_to_head=bool(args.b_to_head),
                clean_gt_evidence=(_build_clean_gt_ev(batch, device) if (args.clean_gt_evidence and args.evidence_only) else None),
            )
            eff_lbind = 0.0 if args.evidence_only else args.lambda_bind
            loss, stats = compute_loss(out, batch, lambda_bind=eff_lbind,
                                       full_horizon_id=bool(args.full_horizon_id),
                                       pure_voice_loss=bool(args.pure_voice_graph),
                                       abs_state_w=args.abs_state_w,
                                       off_state_w=args.off_state_w,
                                       lambda_aud_ptr=args.lambda_aud_ptr)
            assert torch.isfinite(loss), f"NON-FINITE LOSS at step {step}: {stats}"
            (loss / args.grad_accum).backward()
            for k in agg:
                agg[k] += stats.get(k, 0.0) / args.grad_accum

        if args.smoke and step == 1:
            def _gn_p(mod_or_p):
                if mod_or_p is None:
                    return -1.0
                if isinstance(mod_or_p, torch.nn.Parameter):
                    return float(mod_or_p.grad.norm()) if mod_or_p.grad is not None else -1.0
                gs = [p.grad.norm().item() for p in mod_or_p.parameters() if p.grad is not None]
                return float(sum(gs)) if gs else -1.0
            lora_g = next((p.grad.norm().item() for n, p in model.named_parameters() if "lora_B" in n and p.grad is not None), -1.0)
            print(f"  [SMOKE GRADS] v_proj={_gn_p(model.memory.v_proj):.4f} k_proj={_gn_p(model.memory.k_proj):.4f} "
                  f"raw_ridge_k={_gn_p(getattr(model.memory, 'raw_ridge_k', None)):.4f} "
                  f"k32_proj={_gn_p(getattr(model.memory, 'k32_proj', None)):.4f} "
                  f"deep_v_proj={_gn_p(getattr(model, 'deep_v_proj', None)):.4f} "
                  f"lora_B={lora_g:.4f} head={_gn_p(model.traj_head):.4f}", flush=True)

        gn_f = torch.nn.utils.clip_grad_norm_(front_p, 1.0)
        gn_l = torch.nn.utils.clip_grad_norm_(lora_p, 1.0)
        opt.step()

        if _vram_ballast is None and args.vram_target_gb > 0.0:
            tot_b = torch.cuda.get_device_properties(device).total_memory
            peak_b = torch.cuda.max_memory_allocated(device)
            cap_b = max(0, tot_b - 12 * (1024 ** 3))
            want_b = min(int(args.vram_target_gb * (1024 ** 3)), cap_b)
            res_b = max(0, want_b - peak_b - 4 * (1024 ** 3))
            if res_b > 0:
                _vram_ballast = torch.empty(res_b, dtype=torch.uint8, device=device)
                print(f"[HIGH_UTIL_80G] peak={peak_b/1e9:.1f}GB ballast={res_b/1e9:.1f}GB target={args.vram_target_gb:.1f}GB total={tot_b/1e9:.1f}GB", flush=True)

        if _PREEMPTED:
            _save_latest(step)
            print(f"[PREEMPT_SAVE] step={step} saved to {latest_path}", flush=True)
            sys.exit(143)

        if step == 1 or step % (1 if args.smoke else 20) == 0:
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(f"step={step:4d}/{max_step} loss={agg['loss']:.4f} traj={agg['l_traj']:.4f} "
                  f"(az={agg['l_az']:.4f} st={agg['l_state']:.4f} id={agg['l_id']:.4f} am={agg['l_ask_mid']:.4f} as={agg['l_ask_sec']:.4f} vm={agg['l_vis_mid']:.4f} pr={agg['l_pres']:.4f}) "
                  f"bind={agg['l_bind']:.4f} gF={float(gn_f):.2f} gL={float(gn_l):.2f} vram={vram:.1f}GB t={time.time()-t0:.1f}s", flush=True)

        if args.smoke:
            continue

        if step in milestone_steps or (milestone_steps and step % 100 == 0):
            _append_jsonl({
                "step": step, "elapsed_s": round(time.time() - t0, 2),
                "loss": round(agg["loss"], 5), "l_az": round(agg["l_az"], 5),
                "l_state": round(agg["l_state"], 5), "l_id": round(agg["l_id"], 5),
                "l_bind": round(agg["l_bind"], 5),
                "gF": round(float(gn_f), 4), "gL": round(float(gn_l), 4),
                "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "lr_scale": round(sc, 6),
            }, telem_path)
            if step in milestone_steps:
                state_m = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names}
                _atomic_torch_save({"step": step, "args": vars(args), "state": state_m}, os.path.join(args.out, f"ckpt_step{step:04d}.pt"))

        if args.train_only:
            if (args.save_every > 0 and step % args.save_every == 0) or (step == args.steps):
                state_cpu = _save_latest(step)
                if step == args.steps:
                    _atomic_torch_save({"step": step, "args": vars(args), "state": state_cpu, "best_score": best_score}, os.path.join(args.out, "final_weights.pt"))
            continue

        if args.save_every > 0 and (step % args.save_every == 0) and (step % args.eval_every != 0) and (step != args.steps):
            _save_latest(step)

        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_rb2k(model, va_recs, tokenizer, device, bs=args.eval_bs, max_T=args.max_T, fast_limit=args.eval_fast, b_override=("zero" if (args.train_zero_b and not args.evidence_only) else None), n_sectors=args.n_sectors, b_to_attn=bool(args.b_to_attn), b_to_head=bool(args.b_to_head), n_vis_pool=args.n_vis_pool)
            score = ev["cf_pair_both"] + ev["id_each"]
            print(f"[EVAL step={step}] cf_both={ev['cf_pair_both']}% id_each={ev['id_each']}% "
                  f"in={ev['ang_in_fov']['median']}° off={ev['ang_off_screen']['median']}° "
                  f"abs_rej={ev['absence_reject_acc']}% ood_role={ev['ood_role_id']}% ood_fam={ev['ood_fam_id']}%", flush=True)
            history.append({"step": step, **ev})
            _atomic_json_dump(history, hist_path)
            is_best = score >= best_score
            if is_best:
                best_score = score
            state_cpu = _save_latest(step)
            if is_best:
                _atomic_torch_save({"step": step, "args": vars(args), "state": state_cpu, "best_score": best_score}, best_path)
                print(f"  -> NEW BEST score={best_score:.2f} saved to best.pt", flush=True)

    print(f"RB2K_TRAIN_DONE {args.out} elapsed={time.time()-t0:.1f}s best_score={best_score:.2f}", flush=True)


if __name__ == "__main__":
    main()
