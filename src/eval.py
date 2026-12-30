"""Formal Delta-Track v2 Evaluation Harness (N_p=8, TEXT-first chat template, Fix 1 & Fix 2 verified!)."""
import numpy as np
import torch

from .geometry import bin_centers_rad, build_pool_mapping
from .dataset import build_sample, collate_samples, N_VIS_POOL


def _pred_az_rad(az_logp: torch.Tensor) -> torch.Tensor:
    centers = bin_centers_rad(72, device=az_logp.device, dtype=torch.float32)
    return centers[az_logp.argmax(dim=-1)]


def _score_identity_from_traj(az_pred_rad: np.ndarray, az_gt_true: np.ndarray,
                              az_all_rad: np.ndarray, vis_all: np.ndarray,
                              vis_tgt: np.ndarray, cut_sec: int, target_p: int, N: int,
                              az_logp_np: np.ndarray = None, tgt_speak_sec: np.ndarray = None):
    T = az_pred_rad.shape[0]
    on_end = min(cut_sec, T)
    centers = np.linspace(-np.pi, np.pi, 72, endpoint=False) + np.pi / 72.0
    scores = np.zeros(N, dtype=np.float64)
    n_on = 0
    for t in range(on_end):
        if all(vis_all[:, t]):
            n_on += 1
            for p in range(N):
                a_p = az_all_rad[p, t]
                if az_logp_np is not None:
                    b_idx = int(np.argmin(np.abs(np.arctan2(np.sin(centers - a_p), np.cos(centers - a_p)))))
                    scores[p] += float(az_logp_np[t, b_idx])
                else:
                    scores[p] -= float(abs(np.degrees(np.arctan2(np.sin(az_pred_rad[t] - a_p), np.cos(az_pred_rad[t] - a_p)))))
    if n_on == 0:
        for t in range(on_end):
            for p in range(N):
                if vis_all[p, t]:
                    a_p = az_all_rad[p, t]
                    if az_logp_np is not None:
                        b_idx = int(np.argmin(np.abs(np.arctan2(np.sin(centers - a_p), np.cos(centers - a_p)))))
                        scores[p] += float(az_logp_np[t, b_idx])
                    else:
                        scores[p] -= float(abs(np.degrees(np.arctan2(np.sin(az_pred_rad[t] - a_p), np.cos(az_pred_rad[t] - a_p)))))
    pred_p = int(np.argmax(scores))
    id_ok = (pred_p == target_p)

    err_in, err_off = [], []
    for t in range(T):
        err = float(abs(np.degrees(np.arctan2(np.sin(az_pred_rad[t] - az_gt_true[t]),
                                              np.cos(az_pred_rad[t] - az_gt_true[t])))))
        if vis_tgt[t]:
            err_in.append(err)
        elif tgt_speak_sec is not None and tgt_speak_sec[t]:
            err_off.append(err)
    return id_ok, err_in, err_off


def _ang_summary(errs: list, ths=(10, 15, 20)):
    if not errs:
        return {"n": 0, "median": None}
    a = np.asarray(errs, dtype=np.float64)
    out = {"n": int(len(a)), "median": round(float(np.median(a)), 2)}
    for th in ths:
        out[f"at{th}"] = round(float(100.0 * (a <= th).mean()), 2)
    return out


@torch.no_grad()
def _infer_items(model, items: list, tokenizer, u_pool_np, device, bs: int = 2,
                 mirror_after_cut: bool = False, b_override: str = None, max_T: int = 60,
                 b_to_attn: bool = True, b_to_head: bool = True,
                 b_to_tokens=None, zero_qk: bool = False):
    model.eval()
    results = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    for i in range(0, len(items), bs):
        chunk = items[i:i+bs]
        samples = [
            build_sample(rec, b, q, tokenizer, u_pool_np, mirror_after_cut=mirror_after_cut, max_T=max_T)
            for rec, b, q in chunk
        ]
        batch = collate_samples(samples, pad_token_id=pad_id)
        out = model(
            h_vis_fine=batch["h_vis_fine"].to(device, non_blocking=True),
            h_aud_25hz=batch["h_aud_25hz"].to(device, non_blocking=True),
            dir_25hz=batch["dir_25hz"].to(device, non_blocking=True),
            pre_ids=batch["pre_ids"].to(device, non_blocking=True),
            pre_len=batch["pre_len"].to(device, non_blocking=True),
            post_ids=batch["post_ids"].to(device, non_blocking=True),
            valid_sec=batch["valid_sec"].to(device, non_blocking=True),
            b_override=b_override,
            lm_ask=(batch["lm_ask"].to(device, non_blocking=True) if "lm_ask" in batch else None),
            b_to_attn=b_to_attn,
            b_to_head=b_to_head,
            b_to_tokens=b_to_tokens,
            zero_qk=zero_qk,
        )
        az_logp = out["head"]["az_logp"].float().cpu()
        az_pred = _pred_az_rad(az_logp).numpy()
        az_logp_np = az_logp.numpy()
        for k, s in enumerate(samples):
            T = s["T"]
            id_ok, e_in, e_off = _score_identity_from_traj(
                az_pred[k, :T], s["az_gt"].numpy(), s["az_all"].numpy(),
                s["vis_all"].numpy(), s["vis_tgt"].numpy(), s["cut_sec"],
                s["target_p"], s["N"], az_logp_np=az_logp_np[k, :T],
                tgt_speak_sec=s["tgt_speak_sec"].numpy(),
            )
            results.append({
                "id": s["id"], "bq": s["bq"], "N": s["N"], "part": s["part"],
                "pic": chunk[k][0]["pic"], "snd": chunk[k][0]["snd"],
                "id_ok": bool(id_ok), "err_in": e_in, "err_off": e_off,
            })
    return results


def eval_real_mirror_twin(model, recs_fold3: list, tokenizer, device, bs: int = 2,
                          b_override: str = None, max_items: int = None,
                          b_to_attn: bool = True, b_to_head: bool = True,
                          b_to_tokens=None, zero_qk: bool = False,
                          n_vis_pool: int = None):
    nvp = int(n_vis_pool) if n_vis_pool is not None else int(getattr(model, "n_vis_pool", N_VIS_POOL))
    _, u_pool, _, _ = build_pool_mapping(7, 23, 1, nvp, 100.0)
    u_pool_np = u_pool.numpy()
    for r in recs_fold3:
        assert "fold4" not in r["m"]["id"], f"SEALED FOLD4 DETECTED: {r['m']['id']}"
    recs = recs_fold3[:max_items] if max_items else recs_fold3
    items = [(r, 0, 1 if r["m"]["id"].endswith("~B") else 0) for r in recs]

    res_o = _infer_items(model, items, tokenizer, u_pool_np, device, bs=bs, mirror_after_cut=False, b_override=b_override, b_to_attn=b_to_attn, b_to_head=b_to_head, b_to_tokens=b_to_tokens, zero_qk=zero_qk)
    res_m = _infer_items(model, items, tokenizer, u_pool_np, device, bs=bs, mirror_after_cut=True, b_override=b_override, b_to_attn=b_to_attn, b_to_head=b_to_head, b_to_tokens=b_to_tokens, zero_qk=zero_qk)

    g_o, g_m = {}, {}; e_in, e_off = [], []
    for ro, rm in zip(res_o, res_m):
        pair_key = ro["id"][:-2]
        g_o.setdefault(pair_key, []).append(ro["id_ok"])
        g_m.setdefault(pair_key, []).append(rm["id_ok"])
        e_in.extend(ro["err_in"]); e_off.extend(ro["err_off"])
    pks = [k for k in sorted(g_o) if len(g_o[k]) == 2 and len(g_m[k]) == 2]
    return {
        "n_pairs": len(pks),
        "orig_each": round(100.0 * float(np.mean([v for k in pks for v in g_o[k]])) if pks else 0.0, 2),
        "orig_both": round(100.0 * float(np.mean([all(g_o[k]) for k in pks])) if pks else 0.0, 2),
        "mirror_both": round(100.0 * float(np.mean([all(g_m[k]) for k in pks])) if pks else 0.0, 2),
        "TWIN_BOTH": round(100.0 * float(np.mean([all(g_o[k]) and all(g_m[k]) for k in pks])) if pks else 0.0, 2),
        "ang_in_fov": _ang_summary(e_in),
        "ang_off_screen": _ang_summary(e_off),
    }


def eval_fourworld(model, recs: list, tokenizer, device, bs: int = 2,
                   b_override: str = None, max_groups: int = None, name: str = "fw",
                   b_to_attn: bool = True, b_to_head: bool = True,
                   b_to_tokens=None, zero_qk: bool = False,
                   n_vis_pool: int = None):
    nvp = int(n_vis_pool) if n_vis_pool is not None else int(getattr(model, "n_vis_pool", N_VIS_POOL))
    _, u_pool, _, _ = build_pool_mapping(7, 23, 1, nvp, 100.0)
    u_pool_np = u_pool.numpy()
    use_recs = recs[:max_groups] if max_groups else recs
    items = [(r, b, q) for r in use_recs for b in range(r["N"]) for q in range(r["N"])]
    res = _infer_items(model, items, tokenizer, u_pool_np, device, bs=bs, mirror_after_cut=False, b_override=b_override, b_to_attn=b_to_attn, b_to_head=b_to_head, b_to_tokens=b_to_tokens, zero_qk=zero_qk)
    by_n = {}
    for x in res:
        by_n.setdefault(x["N"], {}).setdefault((x["id"], x["pic"], x["snd"], x["part"]), []).append(x)
    out = {}
    for N, groups in sorted(by_n.items()):
        all_ok = [v["id_ok"] for g in groups.values() for v in g]
        all_n2 = [all(v["id_ok"] for v in g) for g in groups.values()]
        e_in = [e for g in groups.values() for v in g for e in v["err_in"]]
        e_off = [e for g in groups.values() for v in g for e in v["err_off"]]
        entry = {
            "n_groups": len(groups),
            "each": round(100.0 * float(np.mean(all_ok)), 2),
            f"all_{N*N}": round(100.0 * float(np.mean(all_n2)), 2),
            "ang_in_fov": _ang_summary(e_in),
            "ang_off_screen": _ang_summary(e_off),
        }
        for pt in ("FC", "CF"):
            sub = [g for k, g in groups.items() if k[1] == pt]
            if sub:
                entry[f"{pt}_each"] = round(100.0 * float(np.mean([v["id_ok"] for g in sub for v in g])), 2)
                entry[f"{pt}_all_{N*N}"] = round(100.0 * float(np.mean([all(v["id_ok"] for v in g) for g in sub])), 2)
        out[f"{N}p"] = entry
    return out
