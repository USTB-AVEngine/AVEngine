"""Unified N-agnostic Dataset v2 for Delta-Track (fw02 + fw03 + prac + real_fold3_dev).

v2 Updates:
  - N_p = 8 (1x8 horizontal cells across 100-deg FoV, matching model.py v2).
  - TEXT-first Qwen chat template: pre_ids (system + user + request + <|audio_bos|>) & post_ids.
  - asked_sec [T] binary target for auxiliary L_ask head.
  - paired=True counterfactual pairing (same clip, target_p_1 != target_p_2 in every micro-batch!).
  - Strict zero fold4 / pack_test / real-starss-eval-01 safety + Fix 1 & Fix 2 verified labels!
"""
import os
import math
import random
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import build_pool_mapping, mirror_foa_after_cut

N_VIS_POOL = 8
PRE_SYS = "<|im_start|>system\nYou are a spatial audio-visual tracker.<|im_end|>\n<|im_start|>user\n"
PRE_END = "\n"
POST_STR = "<|im_end|>\n<|im_start|>assistant\n"


def _norm_vis_shape(arr: np.ndarray, T: int) -> np.ndarray:
    if arr.shape[1] == 299:
        z = arr.reshape(arr.shape[0], 13, 23, -1)[..., :3584].astype(np.float32)
        m = np.concatenate([0.5 * (z[:, 0:12:2] + z[:, 1:12:2]), z[:, 12:13]], axis=1)
        arr = m.reshape(arr.shape[0], 161, 3584).astype(np.float16)
    elif arr.shape[-1] > 3584:
        arr = arr[..., :3584]
    if arr.shape[0] >= T:
        return arr[:T]
    pad = np.zeros((T - arr.shape[0], 161, 3584), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def _norm_len_25hz(arr: np.ndarray, L25: int) -> np.ndarray:
    if arr.shape[0] >= L25:
        return arr[:L25]
    pad = np.zeros((L25 - arr.shape[0],) + arr.shape[1:], dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def _build_cell_fg_and_id(az_rad: np.ndarray, vis: np.ndarray, u_pool_np: np.ndarray,
                          hfov_half_rad: float = math.radians(52.0)):
    N, T = az_rad.shape
    P = u_pool_np.shape[0]
    az_pool = np.arctan2(u_pool_np[:, 1], u_pool_np[:, 0])
    fg_pool = np.zeros((T, P), dtype=np.float32)
    id_vis = np.full((T, P), -1, dtype=np.int64)
    sigma = math.radians(10.0)
    for t in range(T):
        best_score = np.full(P, 0.25, dtype=np.float32)
        second_score = np.zeros(P, dtype=np.float32)
        best_id = np.full(P, -1, dtype=np.int64)
        for p in range(N):
            if not vis[p, t] or not np.isfinite(az_rad[p, t]):
                continue
            a = float(az_rad[p, t])
            if abs(a) > hfov_half_rad:
                continue
            diff = np.arctan2(np.sin(az_pool - a), np.cos(az_pool - a))
            g = np.exp(-0.5 * (diff / sigma) ** 2).astype(np.float32)
            fg_pool[t] = np.maximum(fg_pool[t], g)
            better = g > best_score
            second_score = np.where(better, best_score, np.maximum(second_score, g))
            best_score = np.where(better, g, best_score)
            best_id = np.where(better, p, best_id)
        unambig = (best_id >= 0) & (best_score > 0.45) & (best_score > second_score * 1.4)
        id_vis[t] = np.where(unambig, best_id, -1)
    return fg_pool, id_vis


def _parse_events(m: dict, pic_key: str, snd_key: str, b: int, q: int):
    N = int(m.get("n", 2))
    sn = m["snds"][snd_key]
    bq = f"{b}{q}"
    w = sn[bq] if bq in sn else {"middle": sn[f"{b}{b}"]["middle"], "late": sn[f"{q}{q}"]["late"], "asked": sn[f"{q}{q}"].get("asked")}
    part = m.get("part", "swap")
    nm = lambda v: v if isinstance(v, str) else "XYZW"[int(v)]
    pv = lambda v: ("XYZW".index(nm(v)) - b) % N
    events = []
    if part == "f" and "talk" in w:
        for kd, w_p, v, s0, s1 in w["talk"]:
            events.append((int(w_p), s0 / 16000.0, s1 / 16000.0, kd != "unclear"))
    else:
        for p_, s0, s1 in w.get("middle", []):
            events.append((int(p_), s0 / 16000.0, s1 / 16000.0, True))
    late_tgt_intervals = []
    target_p = (q - b) % N
    for v, s0, s1 in w.get("late", []):
        pid = pv(v)
        events.append((pid, s0 / 16000.0, s1 / 16000.0, True))
        if pid == target_p:
            late_tgt_intervals.append((s0, s1))
    asked_iv = None
    if "asked" in w and isinstance(w["asked"], (list, tuple)) and len(w["asked"]) == 2:
        asked_iv = (float(w["asked"][0]), float(w["asked"][1]))
    elif bq not in sn:
        asked_iv = None
    return events, target_p, late_tgt_intervals, asked_iv


def _dirnet_mean_az_el(d_ch: np.ndarray, intervals: list):
    us = []
    for s0, s1 in intervals:
        f0 = max(0, int(s0 // 640))
        f1 = min(len(d_ch), int(s1 // 640))
        if f1 <= f0:
            continue
        x = np.nan_to_num(d_ch[f0:f1].astype(np.float64))
        e = np.exp(np.clip(x[:, 4], -20.0, 20.0))
        w = x[:, 3].clip(0.0, 1.0) * e
        u = (x[:, :3] * w[:, None]).sum(axis=0)
        if np.linalg.norm(u) > 1e-6:
            us.append(u)
    if not us:
        return None, 0.0
    u_sum = np.sum(us, axis=0)
    nrm = float(np.linalg.norm(u_sum))
    if nrm < 1e-6:
        return None, 0.0
    u_sum /= nrm
    return math.atan2(float(u_sum[1]), float(u_sum[0])), math.asin(max(-0.999, min(0.999, float(u_sum[2]))))


def _find_file(dirs, fname):
    if isinstance(dirs, str):
        dirs = [dirs]
    for d in dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


def load_records(feat_dirs: dict, dir_dirs: dict, meta_paths: dict,
                 splits: tuple = ("fw02", "fw03", "prac"), mode: str = "train", max_T: int = 60,
                 lm_ask_s1_dir: str = "", lm_ask_real_npz: str = ""):
    records = []
    if "fw02" in splits and meta_paths.get("fw02"):
        M = pickle.load(open(meta_paths["fw02"], "rb"))
        want = "train" if mode == "train" else "val"
        for m in M:
            if m.get("split") != want:
                continue
            xid = m["id"]
            opts = [("FC", "FC"), ("CF", "CF")] if m.get("part") == "f" else [(pk, "clear") for pk in m["pics"].keys()]
            for pk, sk in opts:
                vf = _find_file(feat_dirs["fw02"], f"v_{xid}_{pk}.npy")
                af = _find_file(feat_dirs["fw02"], f"a_{xid}_{sk}.npy")
                df = _find_file(dir_dirs["fw02"], f"{xid}_{sk}.npy")
                if vf and af and df:
                    rec = {"src": "fw02", "m": m, "pic": pk, "snd": sk, "vf": vf, "af": af, "df": df, "N": 2}
                    if lm_ask_s1_dir:
                        lf = os.path.join(lm_ask_s1_dir, f"fw02_{xid}_{sk}.npy")
                        if not os.path.exists(lf):
                            continue
                        rec["lm_f"] = lf
                    records.append(rec)
    if "fw03" in splits and meta_paths.get("fw03"):
        M = pickle.load(open(meta_paths["fw03"], "rb"))
        want = "train" if mode == "train" else "val"
        for m in M:
            if m.get("split") != want:
                continue
            xid = m["id"]
            vf = _find_file(feat_dirs["fw03"], f"v_{xid}_c0.npy")
            af = _find_file(feat_dirs["fw03"], f"a_{xid}_clear.npy")
            df = _find_file(dir_dirs["fw03"], f"{xid}_clear.npy")
            if vf and af and df:
                rec = {"src": "fw03", "m": m, "pic": "c0", "snd": "clear", "vf": vf, "af": af, "df": df, "N": int(m.get("n", 3))}
                if lm_ask_s1_dir:
                    lf = os.path.join(lm_ask_s1_dir, f"fw03_{xid}_clear.npy")
                    if not os.path.exists(lf):
                        continue
                    rec["lm_f"] = lf
                records.append(rec)
    if "prac" in splits and meta_paths.get("prac") and mode == "train":
        M = pickle.load(open(meta_paths["prac"], "rb"))
        for m in M:
            xid = m["id"]
            assert "fold4" not in xid, f"LEAK DETECTED: {xid}"
            vf = _find_file(feat_dirs["prac"], f"v_{xid}_c0.npy")
            af = _find_file(feat_dirs["prac"], f"a_{xid}_clear.npy")
            df = _find_file(dir_dirs["prac"], f"{xid}_clear.npy")
            if vf and af and df:
                records.append({"src": "prac", "m": m, "pic": "c0", "snd": "clear", "vf": vf, "af": af, "df": df, "N": 2})
    if "real_fold3" in splits and meta_paths.get("real_fold3"):
        real_lm = None
        if lm_ask_real_npz and os.path.exists(lm_ask_real_npz):
            npz = np.load(lm_ask_real_npz)
            real_lm = {k: npz[k] for k in npz.files}
        M = pickle.load(open(meta_paths["real_fold3"], "rb"))
        for m in M:
            if m.get("real", {}).get("fold", "") != "fold3":
                continue
            xid = m["id"]
            assert "fold4" not in xid, f"SEALED FOLD4 LEAK: {xid}"
            base_id = xid[:-2] + "~A"
            vf = _find_file(feat_dirs["real_fold3"], f"v_{base_id}_c0.npy")
            af = _find_file(feat_dirs["real_fold3"], f"a_{base_id}_clear.npy")
            df = _find_file(dir_dirs["real_fold3"], f"{xid}_clear.npy")
            if vf and af and df:
                rec = {"src": "real_fold3", "m": m, "pic": "c0", "snd": "clear", "vf": vf, "af": af, "df": df, "N": 2}
                if real_lm is not None and xid in real_lm:
                    rec["lm_arr"] = real_lm[xid]
                records.append(rec)
    return records


def build_sample(rec: dict, b: int, q: int, tokenizer, u_pool_np: np.ndarray,
                 mirror_after_cut: bool = False, max_T: int = 60, max_req_len: int = 32):
    m = rec["m"]; pic_k = rec["pic"]; snd_k = rec["snd"]; N = rec["N"]; src = rec["src"]
    p_info = m["pics"][pic_k]
    T = min(int(p_info["T"]), max_T)
    K = p_info["clock"]
    if "cut" in m:
        cut_sec = int(m["cut"] // 16000)
    else:
        cut_sec = max(1, int(2 * ((K["late"] - 3) // 20)))
    cut_sec = min(cut_sec, T - 1)
    cut_25 = cut_sec * 25
    L25 = T * 25

    v_raw = np.load(rec["vf"], mmap_mode="r")
    if v_raw.shape[0] < T and pic_k != "c0":
        c0_p = os.path.join(os.path.dirname(rec["vf"]), f"v_{m['id']}_c0.npy")
        if os.path.exists(c0_p):
            v_c0 = np.load(c0_p, mmap_mode="r")
            v_comb = np.concatenate([np.array(v_raw), np.array(v_c0[v_raw.shape[0]:T])], axis=0)
        else:
            v_comb = np.array(v_raw)
    else:
        v_comb = v_raw
    v = np.array(_norm_vis_shape(v_comb, T), dtype=np.float16)
    a_raw = np.load(rec["af"], mmap_mode="r")
    d_raw = np.load(rec["df"], mmap_mode="r")

    if src in ("prac", "real_fold3"):
        a = np.array(_norm_len_25hz(a_raw[0], L25), dtype=np.float16)
        d = np.nan_to_num(np.array(_norm_len_25hz(d_raw[0], L25), dtype=np.float32))
        b = 0
        q = 1 if m["id"].endswith("~B") else 0
    else:
        a_b = _norm_len_25hz(a_raw[b], L25); a_q = _norm_len_25hz(a_raw[q], L25)
        a = np.concatenate([a_b[:cut_25], a_q[cut_25:]], axis=0).astype(np.float16)
        d_b = _norm_len_25hz(d_raw[b], L25); d_q = _norm_len_25hz(d_raw[q], L25)
        d = np.nan_to_num(np.concatenate([d_b[:cut_25], d_q[cut_25:]], axis=0).astype(np.float32))

    events, target_p, late_tgt_intervals, asked_iv = _parse_events(m, pic_k, snd_k, b, q)

    az_all = np.radians(np.nan_to_num(np.asarray(p_info["az"][:, :T], dtype=np.float32)))
    el_all = np.radians(np.nan_to_num(np.asarray(p_info["el"][:, :T], dtype=np.float32)))
    vis_all = np.asarray(p_info["vis"][:, :T], dtype=bool)

    az_gt = az_all[target_p].copy()
    el_gt = el_all[target_p].copy()
    vis_tgt = vis_all[target_p].copy()

    if src == "fw03":
        az_gt[cut_sec:] = math.radians(float(m["late_az"][q]))
        el_gt[cut_sec:] = math.radians(float(m["late_el"][q]))
        vis_tgt[cut_sec:] = False
    elif src == "fw02":
        d_az, d_el = _dirnet_mean_az_el(d, late_tgt_intervals)
        if d_az is not None:
            az_gt[cut_sec:] = d_az
            el_gt[cut_sec:] = d_el
        vis_tgt[cut_sec:] = False

    # Exact 5 Hz speech activity, speaker IDs, and asked_sec [T] binary target!
    vad_5hz = np.zeros((T, 5), dtype=np.float32)
    id_aud_5hz = np.full((T, 5), -1, dtype=np.int64)
    tgt_speak_sec = np.zeros(T, dtype=bool)
    asked_sec = np.zeros(T, dtype=np.float32)
    for t in range(T):
        for sf in range(5):
            t0 = t + sf * 0.2; t1 = t0 + 0.2
            ov_list = []
            for p_id, e0, e1, clean in events:
                ov = min(e1, t1) - max(e0, t0)
                if ov > 0.04:
                    ov_list.append((ov, p_id, clean))
            if ov_list:
                vad_5hz[t, sf] = 1.0
                ov_list.sort(reverse=True)
                if len(ov_list) == 1 and ov_list[0][2]:
                    id_aud_5hz[t, sf] = ov_list[0][1]
                if any(p_id == target_p for _, p_id, _ in ov_list):
                    tgt_speak_sec[t] = True
        if asked_iv is not None:
            a0, a1 = asked_iv[0] / 16000.0, asked_iv[1] / 16000.0
            if min(a1, t + 1.0) - max(a0, float(t)) >= 0.25:
                asked_sec[t] = 1.0
        elif t >= cut_sec and tgt_speak_sec[t]:
            asked_sec[t] = 1.0
    # Fallback: for spliced fw02/fw03 worlds lacking explicit 'asked' key, mark target's late speaking seconds
    if asked_sec.sum() == 0:
        for s0, s1 in late_tgt_intervals:
            for t in range(cut_sec, T):
                if min(s1 / 16000.0, t + 1.0) - max(s0 / 16000.0, float(t)) >= 0.25:
                    asked_sec[t] = 1.0

    state_gt = np.where(vis_tgt, 0, np.where(tgt_speak_sec, 1, 2)).astype(np.int64)
    is_target = vis_tgt | tgt_speak_sec

    d_t = torch.from_numpy(d)
    az_t = torch.from_numpy(az_gt)
    if mirror_after_cut:
        d_t, az_t = mirror_foa_after_cut(d_t, az_t, cut_frame=cut_25, cut_sec=cut_sec)

    fg_pool_gt, id_vis_pool = _build_cell_fg_and_id(az_all, vis_all, u_pool_np)

    # TEXT-first Qwen2.5-Omni chat template!
    req = m.get("request", "Track the target speaker.")
    pre_ids = tokenizer.encode(PRE_SYS + req + PRE_END, add_special_tokens=False)[:64]
    post_ids = tokenizer.encode(POST_STR, add_special_tokens=False)

    sample = {
        "id": m["id"],
        "src": src,
        "N": N,
        "bq": f"{b}{q}",
        "target_p": target_p,
        "cut_sec": cut_sec,
        "T": T,
        "h_vis_fine": torch.from_numpy(v),
        "h_aud_25hz": torch.from_numpy(a),
        "dir_25hz": d_t,
        "pre_ids": torch.tensor(pre_ids, dtype=torch.long),
        "post_ids": torch.tensor(post_ids, dtype=torch.long),
        "az_gt": az_t,
        "el_gt": torch.from_numpy(el_gt),
        "state_gt": torch.from_numpy(state_gt),
        "is_target": torch.from_numpy(is_target),
        "asked_sec": torch.from_numpy(asked_sec),
        "fg_pool_gt": torch.from_numpy(fg_pool_gt),
        "id_vis_pool": torch.from_numpy(id_vis_pool),
        "id_aud_5hz": torch.from_numpy(id_aud_5hz),
        "vad_gt": torch.from_numpy(vad_5hz),
        "az_all": torch.from_numpy(az_all),
        "vis_all": torch.from_numpy(vis_all),
        "vis_tgt": torch.from_numpy(vis_tgt),
        "tgt_speak_sec": torch.from_numpy(tgt_speak_sec),
        "part": m.get("part", "swap"),
    }
    if "lm_f" in rec:
        lm_raw = np.load(rec["lm_f"], mmap_mode="r")  # [N, 3, 1, T_full]
        Tl = min(int(lm_raw.shape[-1]), T)
        lm_s = np.full((3, 1, T), -10.0, dtype=np.float32)
        c_end = min(cut_sec, Tl)
        if c_end > 0:
            lm_s[:, :, :c_end] = lm_raw[b, :, :, :c_end].astype(np.float32)
        if Tl > cut_sec:
            lm_s[:, :, cut_sec:Tl] = lm_raw[q, :, :, cut_sec:Tl].astype(np.float32)
        sample["lm_ask"] = torch.from_numpy(lm_s)
    elif "lm_arr" in rec:
        lm_raw = rec["lm_arr"]
        Tl = min(int(lm_raw.shape[-1]), T)
        lm_s = np.full((3, 1, T), -10.0, dtype=np.float32)
        lm_s[:, :, :Tl] = lm_raw[:, :, :Tl].astype(np.float32)
        sample["lm_ask"] = torch.from_numpy(lm_s)
    return sample


def collate_samples(batch_list: list, pad_token_id: int = 0):
    # Support paired counterfactual batching: flatten list of tuples
    flat = []
    for item in batch_list:
        if isinstance(item, (list, tuple)):
            flat.extend(item)
        else:
            flat.append(item)
    batch_list = flat
    B = len(batch_list)
    max_T = max(x["T"] for x in batch_list)
    max_Lpre = max(len(x["pre_ids"]) for x in batch_list)
    Lpost = len(batch_list[0]["post_ids"])
    L25 = max_T * 25
    N_p = batch_list[0]["fg_pool_gt"].shape[-1]
    F_aud = batch_list[0]["vad_gt"].shape[-1]
    aud_is_4d = (batch_list[0]["h_aud_25hz"].ndim == 3)
    dir_dim = batch_list[0]["dir_25hz"].shape[-1]
    has_asked_aud = ("asked_aud_mask" in batch_list[0])
    has_lm_ask = ("lm_ask" in batch_list[0])

    h_vis = torch.zeros(B, max_T, 161, 3584, dtype=torch.float16)
    if aud_is_4d:
        n_sec = batch_list[0]["h_aud_25hz"].shape[0]
        h_aud = torch.zeros(B, n_sec, L25, 4864, dtype=torch.float16)
        dir25 = torch.zeros(B, n_sec, L25, dir_dim, dtype=torch.float32)
    else:
        h_aud = torch.zeros(B, L25, 4864, dtype=torch.float16)
        dir25 = torch.zeros(B, L25, dir_dim, dtype=torch.float32)
    lm_ask_pad = None
    if has_lm_ask:
        lm_ch = batch_list[0]["lm_ask"].shape[0]
        lm_m = batch_list[0]["lm_ask"].shape[1]
        lm_ask_pad = torch.zeros(B, lm_ch, lm_m, max_T, dtype=torch.float32)
    pre_ids = torch.full((B, max_Lpre), pad_token_id, dtype=torch.long)
    pre_len = torch.zeros(B, dtype=torch.long)
    post_ids = torch.zeros(B, Lpost, dtype=torch.long)
    valid_sec = torch.zeros(B, max_T, dtype=torch.bool)
    az_gt = torch.zeros(B, max_T, dtype=torch.float32)
    el_gt = torch.zeros(B, max_T, dtype=torch.float32)
    state_gt = torch.full((B, max_T), 2, dtype=torch.long)
    is_target = torch.zeros(B, max_T, dtype=torch.bool)
    asked_sec = torch.zeros(B, max_T, dtype=torch.float32)
    asked_aud_mask = torch.zeros(B, max_T, F_aud, dtype=torch.float32) if has_asked_aud else None
    fg_pool = torch.zeros(B, max_T, N_p, dtype=torch.float32)
    id_vis = torch.full((B, max_T, N_p), -1, dtype=torch.long)
    id_aud = torch.full((B, max_T, F_aud), -1, dtype=torch.long)
    vad_gt = torch.zeros(B, max_T, F_aud, dtype=torch.float32)
    N_max = max(int(x["az_all"].shape[0]) for x in batch_list)
    az_all_pad = torch.zeros(B, N_max, max_T, dtype=torch.float32)
    vis_all_pad = torch.zeros(B, N_max, max_T, dtype=torch.bool)
    n_people = torch.zeros(B, dtype=torch.long)
    target_p = torch.zeros(B, dtype=torch.long)
    cut_sec = torch.zeros(B, dtype=torch.long)

    for i, x in enumerate(batch_list):
        t = x["T"]; lp = len(x["pre_ids"])
        h_vis[i, :t] = x["h_vis_fine"]
        if aud_is_4d:
            h_aud[i, :, :t*25] = x["h_aud_25hz"]
            dir25[i, :, :t*25] = x["dir_25hz"]
        else:
            h_aud[i, :t*25] = x["h_aud_25hz"]
            dir25[i, :t*25] = x["dir_25hz"]
        pre_ids[i, :lp] = x["pre_ids"]
        pre_len[i] = lp
        post_ids[i] = x["post_ids"]
        valid_sec[i, :t] = True
        az_gt[i, :t] = x["az_gt"]
        el_gt[i, :t] = x["el_gt"]
        state_gt[i, :t] = x["state_gt"]
        is_target[i, :t] = x["is_target"]
        asked_sec[i, :t] = x["asked_sec"]
        if has_asked_aud:
            asked_aud_mask[i, :t] = x["asked_aud_mask"]
        if has_lm_ask:
            lm_ask_pad[i, :, :, :t] = x["lm_ask"]
        fg_pool[i, :t] = x["fg_pool_gt"]
        id_vis[i, :t] = x["id_vis_pool"]
        id_aud[i, :t] = x["id_aud_5hz"]
        vad_gt[i, :t] = x["vad_gt"]
        ni = int(x["az_all"].shape[0])
        az_all_pad[i, :ni, :t] = x["az_all"]
        vis_all_pad[i, :ni, :t] = x["vis_all"]
        n_people[i] = int(x["N"])
        target_p[i] = int(x["target_p"])
        cut_sec[i] = int(x["cut_sec"])

    out_batch = {
        "h_vis_fine": h_vis,
        "h_aud_25hz": h_aud,
        "dir_25hz": dir25,
        "pre_ids": pre_ids,
        "pre_len": pre_len,
        "post_ids": post_ids,
        "valid_sec": valid_sec,
        "az_gt": az_gt,
        "el_gt": el_gt,
        "state_gt": state_gt,
        "is_target": is_target,
        "asked_sec": asked_sec,
        "fg_pool_gt": fg_pool,
        "id_vis_pool": id_vis,
        "id_aud_5hz": id_aud,
        "vad_gt": vad_gt,
        "az_all_pad": az_all_pad,
        "vis_all_pad": vis_all_pad,
        "n_people": n_people,
        "target_p": target_p,
        "cut_sec": cut_sec,
        "meta": batch_list,
    }
    if has_asked_aud:
        out_batch["asked_aud_mask"] = asked_aud_mask
    if has_lm_ask:
        out_batch["lm_ask"] = lm_ask_pad
    return out_batch


class UnifiedDeltaDataset(Dataset):
    def __init__(self, records_by_src: dict, weights: dict, tokenizer,
                 n_virtual: int = 8000, mirror_prob: float = 0.5, max_T: int = 60,
                 paired: bool = False, seed: int = 42):
        self.srcs = [k for k, v in records_by_src.items() if v and weights.get(k, 0) > 0]
        self.recs = records_by_src
        ws = np.array([weights[k] for k in self.srcs], dtype=np.float64)
        self.probs = ws / ws.sum()
        self.tokenizer = tokenizer
        self.n_virtual = n_virtual
        self.mirror_prob = mirror_prob
        self.max_T = max_T
        self.paired = paired
        _, u_pool, _, _ = build_pool_mapping(7, 23, 1, N_VIS_POOL, 100.0)
        self.u_pool_np = u_pool.numpy()
        self.seed = int(seed)
        # Index prac ~A / ~B pairs by clip base ID
        self.prac_pairs = {}
        if "prac" in records_by_src:
            for r in records_by_src["prac"]:
                self.prac_pairs.setdefault(r["m"]["id"][:-2], {})[r["m"]["id"][-1]] = r

    def __len__(self):
        return self.n_virtual

    def __getitem__(self, idx):
        rng = random.Random(self.seed * 1000003 + int(idx))
        r = rng.random()
        acc = 0.0; chosen = self.srcs[-1]
        for s, p in zip(self.srcs, self.probs):
            acc += p
            if r <= acc:
                chosen = s; break
        rec = self.recs[chosen][rng.randrange(len(self.recs[chosen]))]
        mirror = (rng.random() < self.mirror_prob)

        if not self.paired:
            if rec["src"] in ("prac", "real_fold3"):
                b = 0; q = 1 if rec["m"]["id"].endswith("~B") else 0
            else:
                N = rec["N"]; b = rng.randrange(N); q = rng.randrange(N)
            return build_sample(rec, b, q, self.tokenizer, self.u_pool_np, mirror_after_cut=mirror, max_T=self.max_T)

        # Paired counterfactual batch: SAME clip, target_p_1 != target_p_2!
        if rec["src"] in ("prac", "real_fold3"):
            base = rec["m"]["id"][:-2]
            pair = self.prac_pairs.get(base, {})
            ra = pair.get("A", rec); rb = pair.get("B", rec)
            s1 = build_sample(ra, 0, 0, self.tokenizer, self.u_pool_np, mirror_after_cut=mirror, max_T=self.max_T)
            s2 = build_sample(rb, 0, 1, self.tokenizer, self.u_pool_np, mirror_after_cut=mirror, max_T=self.max_T)
            return (s1, s2)
        else:
            N = rec["N"]
            b1 = rng.randrange(N); q1 = rng.randrange(N)
            if rng.random() < 0.5:
                # Topic/asked-utterance counterfactual (same b, different q -> different late speaker!)
                b2 = b1; q2 = (q1 + rng.randrange(1, N)) % N
            else:
                # Voice-swap counterfactual (different b, same q -> same late audio, swapped identity!)
                q2 = q1; b2 = (b1 + rng.randrange(1, N)) % N
            s1 = build_sample(rec, b1, q1, self.tokenizer, self.u_pool_np, mirror_after_cut=mirror, max_T=self.max_T)
            s2 = build_sample(rec, b2, q2, self.tokenizer, self.u_pool_np, mirror_after_cut=mirror, max_T=self.max_T)
            return (s1, s2)
