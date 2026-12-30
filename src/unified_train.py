"""Phase-1 Unified Joint Trainer (prac=0, Layer-0 LM-Ask, Homogeneous-M RB2K+ + fw02 + fw03).

Key properties:
  1. Single unified DeltaTrackModel (I1, H1, use_graph=0, mem_mode=delta_only, decay_free=1,
     delta_eta_init=0.15, kappa_init=80, kappa_max=150, n_sectors=4, sector_iso=1,
     n_vis_pool=16, use_lm_ask=1, lm_ask_only=1, freeze_low_layers=1, b_to_tokens=1,
     b_to_attn=1, b_to_head=0, ws_gate=1, hier_abs_head=3).
  2. Trains jointly on RB2K+ (M=4) + fw02 (M=1) + fw03 (M=1) with STRICT prac=0!
     real_fold3 is VAL-ONLY (100% zero-shot Sim-to-Real transfer).
     Asserts ZERO fold4 / pack_test / real-starss-eval-01 / rocketbox_2k/test/.
  3. Homogeneous-M deterministic micro-batch schedule (grad_accum=4, paired bs=1 => 2 clips):
       micro 0, 1: RB2K+ paired (M=4, abs_prob=0.12, mirror=0.5)
       micro 2:    fw02 paired  (M=1, same b, distinct q0!=q1, boundary-exact lm_ask_s1)
       micro 3:    fw03 paired  (M=1, same b, distinct q0!=q1, boundary-exact lm_ask_s1)
  4. Native auto-resume (--auto_resume 1), atomic checkpoints (*.tmp.<pid> + os.replace),
     SIGTERM/SIGINT safe save, deterministic Subset skipping, and periodic val/dev eval.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import build_sample, collate_samples, load_records
from src.eval import eval_fourworld, eval_real_mirror_twin
from src.geometry import build_pool_mapping
from src.model import DeltaTrackModel, compute_loss
from src.rb2k_train import RB2KDataset, eval_rb2k, load_rb2k_meta

_PREEMPTED = False


def _handle_preempt(signum, frame):
    global _PREEMPTED
    _PREEMPTED = True
    print(f"[PREEMPT_SIGNAL] received signal={signum}; saving latest.pt after current step.", flush=True)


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


def _assert_safe_paths(recs: list, tag: str):
    for r in recs:
        xid = str(r.get("gid", r.get("m", {}).get("id", ""))).lower()
        for bad in ("fold4", "pack_test", "real-starss-eval-01", "rocketbox_2k/test"):
            assert bad not in xid, f"FORBIDDEN SEALED PATH in {tag}: {xid}"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_s1_cfg(s1_feat_root: str, real_meta: str, lm_ask_s1_dir: str, lm_ask_real_npz: str):
    DT = s1_feat_root
    return {
        "feat_dirs": {
            "fw02": [f"{DT}/fw02"],
            "fw03": [f"{DT}/fw03"],
            "real_fold3": [f"{DT}/real_fold3"],
        },
        "dir_dirs": {
            "fw02": [f"{DT}/fw02_dir_j", f"{DT}/fw02_dir_2"],
            "fw03": [f"{DT}/fw03_dir"],
            "real_fold3": [f"{DT}/real_fold3_dir"],
        },
        "meta_paths": {
            "fw02": f"{DT}/fw02_meta.pkl",
            "fw03": f"{DT}/fw03_meta.pkl",
            "real_fold3": real_meta,
        },
        "lm_ask_s1_dir": lm_ask_s1_dir,
        "lm_ask_real_npz": lm_ask_real_npz,
    }


class S1PairedDataset(Dataset):
    """Deterministic paired counterfactual dataset for fw02 or fw03 (same b, distinct q0!=q1)."""
    def __init__(self, recs: list, tokenizer, n_virtual: int, n_vis_pool: int = 16,
                 max_T: int = 50, mirror_prob: float = 0.0, seed: int = 42):
        self.recs = recs
        self.tokenizer = tokenizer
        self.n_virtual = int(n_virtual)
        self.max_T = int(max_T)
        self.mirror_prob = float(mirror_prob)
        self.seed = int(seed)
        _, u_pool, _, _ = build_pool_mapping(7, 23, 1, int(n_vis_pool), 100.0)
        self.u_pool_np = u_pool.numpy()

    def __len__(self):
        return self.n_virtual

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed * 1000003 + idx)
        rec = rng.choice(self.recs)
        N = int(rec["N"])
        b = rng.randrange(N)
        q0 = rng.randrange(N)
        q_cands = [q for q in range(N) if q != q0]
        q1 = rng.choice(q_cands) if q_cands else q0
        mir = rng.random() < self.mirror_prob
        s0 = build_sample(rec, b, q0, self.tokenizer, self.u_pool_np, mirror_after_cut=mir, max_T=self.max_T)
        s1 = build_sample(rec, b, q1, self.tokenizer, self.u_pool_np, mirror_after_cut=mir, max_T=self.max_T)
        return [s0, s1]


def _make_loader(ds: Dataset, start_idx: int, pad_id: int, num_workers: int = 4, prefetch_factor: int = 2):
    sub = Subset(ds, range(start_idx, len(ds)))
    nw = num_workers if len(sub) > 0 else 0
    kw = dict(
        batch_size=1,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
        collate_fn=lambda b: collate_samples(b, pad_token_id=pad_id),
    )
    if nw > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(sub, **kw)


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


def _save_ckpt(model: DeltaTrackModel, trainable_names: set, path: str, step: int,
               args_dict: dict, opt_state=None, best_score: float = -1.0, history=None, rng=None):
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names}
    payload = {"step": step, "args": args_dict, "state": state_cpu, "best_score": best_score}
    if opt_state is not None:
        payload["opt_state"] = opt_state
    if history is not None:
        payload["history"] = history
    if rng is not None:
        payload["rng"] = rng
    _atomic_torch_save(payload, path)
    return state_cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_path", default="./pretrained/Qwen2.5-Omni-7B")
    ap.add_argument("--rb_feat_root", default="./data/rb2k")
    ap.add_argument("--s1_feat_root", default="./data/s1")
    ap.add_argument("--real_meta", default="./data/s1/real_fold3_meta.pkl")
    ap.add_argument("--lm_ask_s1_dir", default="./data/s1/lm_ask_s1")
    ap.add_argument("--lm_ask_real_npz", default="./data/s1/lm_ask_real_fold3.npz")
    # Architecture (defaults = Phase-1 Unified Base)
    ap.add_argument("--iface", default="I1", choices=["I1", "I2", "I3"])
    ap.add_argument("--head", default="H1", choices=["H0", "H1", "H2"])
    ap.add_argument("--use_graph", type=int, default=0)
    ap.add_argument("--geo_graph", type=int, default=1)
    ap.add_argument("--mem_mode", default="delta_only", choices=["hybrid", "hebb_only", "delta_only"])
    ap.add_argument("--decay_free", type=int, default=1)
    ap.add_argument("--delta_eta_init", type=float, default=0.15)
    ap.add_argument("--kappa_init", type=float, default=80.0)
    ap.add_argument("--kappa_max", type=float, default=150.0)
    ap.add_argument("--n_sectors", type=int, default=4)
    ap.add_argument("--sector_iso", type=int, default=1)
    ap.add_argument("--n_vis_pool", type=int, default=16)
    ap.add_argument("--sharp_pool", type=int, default=1)
    ap.add_argument("--znorm_btgt", type=int, default=1)
    ap.add_argument("--freeze_low_layers", type=int, default=1)
    ap.add_argument("--use_lm_ask", type=int, default=1)
    ap.add_argument("--lm_ask_only", type=int, default=1)
    ap.add_argument("--no_ask_res", type=int, default=1)
    ap.add_argument("--fg_vis_ptr", type=int, default=1)
    ap.add_argument("--ws_gate", type=int, default=1)
    ap.add_argument("--card_w_init", type=float, default=0.25)
    ap.add_argument("--hier_abs_head", type=int, default=3)
    ap.add_argument("--b_to_tokens", type=int, default=1)
    ap.add_argument("--b_to_attn", type=int, default=1)
    ap.add_argument("--b_to_head", type=int, default=0)
    ap.add_argument("--beta_ptr_init", type=float, default=2.0)
    ap.add_argument("--beta_vv_init", type=float, default=15.0)
    ap.add_argument("--beta_aa_init", type=float, default=15.0)
    ap.add_argument("--ask_scale_init", type=float, default=10.0)
    ap.add_argument("--block_graph_std", type=int, default=1)
    ap.add_argument("--sec_pool_aa", type=int, default=1)
    ap.add_argument("--global_vv", type=int, default=1)
    ap.add_argument("--pure_voice_graph", type=int, default=1)
    ap.add_argument("--xtime_aa", type=int, default=1)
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
    ap.add_argument("--evidence_only", type=int, default=0)
    ap.add_argument("--ckpt_layers", type=int, default=8)
    # Optimization & Losses
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--warmup", type=int, default=120)
    ap.add_argument("--lr_front", type=float, default=2e-4)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--mid_lora_lr_scale", type=float, default=1.0)
    ap.add_argument("--lambda_bind", type=float, default=0.8)
    ap.add_argument("--lambda_cf", type=float, default=0.0)
    ap.add_argument("--lambda_aud_ptr", type=float, default=0.0)
    ap.add_argument("--aud_ptr_scope", default="rb2k", choices=["rb2k", "all"])
    ap.add_argument("--delta_lambda", type=float, default=1.0)
    ap.add_argument("--cf_mode", default="legacy", choices=["legacy", "strict_u"])
    ap.add_argument("--dev_select", default="legacy", choices=["legacy", "sim_only"])
    ap.add_argument("--off_state_w", type=float, default=2.5)
    ap.add_argument("--abs_state_w", type=float, default=1.0)
    ap.add_argument("--abs_prob", type=float, default=0.12)
    ap.add_argument("--mirror_prob", type=float, default=0.5)
    ap.add_argument("--s1_mirror_prob", type=float, default=0.0)
    ap.add_argument("--rb_max_T", type=int, default=32)
    ap.add_argument("--s1_max_T", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=400)
    ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--eval_only", type=str, default="")
    ap.add_argument("--audit_causal", type=int, default=0)
    ap.add_argument("--auto_resume", type=int, default=1)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--num_workers", type=int, default=4)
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
    rb_au = f"{args.rb_feat_root}/aud_dirac_k6"
    rb_lm = f"{args.rb_feat_root}/lm_ask_dirac_k6"
    rb_tr = load_rb2k_meta(args.rb_feat_root, "train", n_sectors=4, use_lm_ask=True, lm_ask_dir=rb_lm, aud_s4_dir=rb_au)
    rb_va = load_rb2k_meta(args.rb_feat_root, "val", n_sectors=4, use_lm_ask=True, lm_ask_dir=rb_lm, aud_s4_dir=rb_au) if need_val else []

    cfg = default_s1_cfg(args.s1_feat_root, args.real_meta, args.lm_ask_s1_dir, args.lm_ask_real_npz)
    tr_fw02 = load_records(cfg["feat_dirs"], cfg["dir_dirs"], cfg["meta_paths"], ("fw02",), "train", args.s1_max_T, lm_ask_s1_dir=cfg["lm_ask_s1_dir"])
    tr_fw03 = load_records(cfg["feat_dirs"], cfg["dir_dirs"], cfg["meta_paths"], ("fw03",), "train", args.s1_max_T, lm_ask_s1_dir=cfg["lm_ask_s1_dir"])
    if need_val:
        va_fw02 = load_records(cfg["feat_dirs"], cfg["dir_dirs"], cfg["meta_paths"], ("fw02",), "val", args.s1_max_T, lm_ask_s1_dir=cfg["lm_ask_s1_dir"])
        va_fw03 = load_records(cfg["feat_dirs"], cfg["dir_dirs"], cfg["meta_paths"], ("fw03",), "val", args.s1_max_T, lm_ask_s1_dir=cfg["lm_ask_s1_dir"])
        va_real = load_records(cfg["feat_dirs"], cfg["dir_dirs"], cfg["meta_paths"], ("real_fold3",), "val", 60, lm_ask_real_npz=cfg["lm_ask_real_npz"])
    else:
        va_fw02, va_fw03, va_real = [], [], []

    for tag, rlist in [("rb_tr", rb_tr), ("rb_va", rb_va), ("fw02_tr", tr_fw02), ("fw03_tr", tr_fw03), ("fw02_va", va_fw02), ("fw03_va", va_fw03), ("real_va", va_real)]:
        _assert_safe_paths(rlist, tag)

    print(f"=== UNIFIED DATA (prac=0 STRICT, ZERO sealed tests!, need_val={need_val}): "
          f"rb2k={len(rb_tr)}/{len(rb_va)} fw02={len(tr_fw02)}/{len(va_fw02)} "
          f"fw03={len(tr_fw03)}/{len(va_fw03)} real_fold3_val={len(va_real)} ===", flush=True)
    assert len(rb_tr) > 500 and len(tr_fw02) > 1000 and len(tr_fw03) > 300, (
        len(rb_tr), len(tr_fw02), len(tr_fw03)
    )
    if need_val:
        assert len(va_real) == 240, len(va_real)

    model = DeltaTrackModel(
        model_path=args.model_path,
        iface=args.iface,
        head_type=args.head,
        use_graph=bool(args.use_graph),
        geo_graph=bool(args.geo_graph),
        mem_mode=args.mem_mode,
        n_sectors=args.n_sectors,
        sector_iso=bool(args.sector_iso),
        n_vis_pool=args.n_vis_pool,
        sharp_pool=bool(args.sharp_pool),
        znorm_btgt=bool(args.znorm_btgt),
        freeze_low_layers=bool(args.freeze_low_layers),
        use_lm_ask=bool(args.use_lm_ask),
        lm_ask_only=bool(args.lm_ask_only),
        no_ask_res=bool(args.no_ask_res),
        fg_vis_ptr=bool(args.fg_vis_ptr),
        ws_gate=bool(args.ws_gate),
        card_w_init=args.card_w_init,
        hier_abs_head=int(args.hier_abs_head),
        b_to_tokens=bool(args.b_to_tokens),
        beta_ptr_init=args.beta_ptr_init,
        beta_vv_init=args.beta_vv_init,
        beta_aa_init=args.beta_aa_init,
        ask_scale_init=args.ask_scale_init,
        block_graph_std=bool(args.block_graph_std),
        sec_pool_aa=bool(args.sec_pool_aa),
        global_vv=bool(args.global_vv),
        pure_voice_graph=bool(args.pure_voice_graph),
        xtime_aa=bool(args.xtime_aa),
        kappa_init=args.kappa_init,
        kappa_max=args.kappa_max,
        decay_free=bool(args.decay_free),
        delta_eta_init=args.delta_eta_init,
        delta_lambda=float(args.delta_lambda),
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
        evidence_only=bool(args.evidence_only),
        grad_ckpt=(int(args.ckpt_layers) != 0),
        ckpt_layers=args.ckpt_layers,
    ).to(device)
    if args.evidence_only:
        args.b_to_attn = 0
        args.b_to_head = 0
        args.b_to_tokens = 0
        args.lambda_bind = 0.0
    front_p, lora_p, param_groups = model.param_groups_split(
        args.lr_front, args.lr_lora, mid_lora_lr_scale=args.mid_lora_lr_scale
    )
    base_lrs = [float(pg["lr"]) for pg in param_groups]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    print(f"=== UNIFIED MODEL mem={args.mem_mode} decay_free={args.decay_free} eta_init={args.delta_eta_init} dlam={args.delta_lambda} "
          f"kalman={args.kalman_mem} steered={args.steered_aud_keys} steered_m4={args.steered_m4_only} deep={args.deep_mem_bridge} deep_gate={args.deep_cue_gate} mid_lora={args.mid_lora_start} mid_lr_sc={args.mid_lora_lr_scale} "
          f"kappa={args.kappa_init}/{args.kappa_max} graph={args.use_graph} foa_spec={args.foa_spec_head} "
          f"l_cf={args.lambda_cf}({args.cf_mode}) l_aud_ptr={args.lambda_aud_ptr}({args.aud_ptr_scope}) dev_select={args.dev_select} off_w={args.off_state_w} "
          f"l_bind={args.lambda_bind} evonly={args.evidence_only} "
          f"front={sum(p.numel() for p in front_p)/1e6:.2f}M lora={sum(p.numel() for p in lora_p)/1e6:.2f}M ===", flush=True)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        miss, unexp = model.load_state_dict(ck["state"], strict=False)
        assert len(unexp) == 0, f"Unexpected keys: {unexp[:10]}"
        print(f"Loaded {args.eval_only} step={ck.get('step')} miss_train={[k for k in miss if k in trainable_names][:5]}", flush=True)
        ba, bh, bt = bool(args.b_to_attn), bool(args.b_to_head), bool(args.b_to_tokens)
        ebs_s1 = max(2, args.eval_bs)
        res = {}
        print("[EVAL_ONLY] real_fold3 (zero-shot)...", flush=True)
        res["real_fold3"] = eval_real_mirror_twin(model, va_real, tokenizer, device, bs=ebs_s1, b_to_attn=ba, b_to_head=bh, b_to_tokens=bt, n_vis_pool=args.n_vis_pool)
        print(f"  real_fold3: {res['real_fold3']}", flush=True)
        print("[EVAL_ONLY] fw02_val (694x4)...", flush=True)
        res["fw02_val"] = eval_fourworld(model, va_fw02, tokenizer, device, bs=ebs_s1, b_to_attn=ba, b_to_head=bh, b_to_tokens=bt, n_vis_pool=args.n_vis_pool)
        print(f"  fw02_val: {res['fw02_val']}", flush=True)
        print("[EVAL_ONLY] fw03_val (60x9 + 40x16)...", flush=True)
        res["fw03_val"] = eval_fourworld(model, va_fw03, tokenizer, device, bs=ebs_s1, b_to_attn=ba, b_to_head=bh, b_to_tokens=bt, n_vis_pool=args.n_vis_pool)
        print(f"  fw03_val: {res['fw03_val']}", flush=True)
        print("[EVAL_ONLY] rb2k_val (118 groups)...", flush=True)
        res["rb2k_val"] = eval_rb2k(model, rb_va, tokenizer, device, bs=max(4, args.eval_bs), max_T=args.rb_max_T, n_sectors=4, b_to_attn=ba, b_to_head=bh, n_vis_pool=args.n_vis_pool)
        print(f"  rb2k_val: {res['rb2k_val']}", flush=True)
        if args.audit_causal:
            for ctag, ov, zqk in [("causal_zero_B", "zero", False), ("causal_shuffle_B", "shuffle", False), ("causal_zero_qk", None, True)]:
                print(f"[EVAL_ONLY] {ctag}...", flush=True)
                res[ctag] = {
                    "real_fold3": eval_real_mirror_twin(model, va_real, tokenizer, device, bs=ebs_s1, b_override=ov, b_to_attn=ba, b_to_head=bh, b_to_tokens=bt, zero_qk=zqk, n_vis_pool=args.n_vis_pool),
                    "fw03_val": eval_fourworld(model, va_fw03, tokenizer, device, bs=ebs_s1, b_override=ov, b_to_attn=ba, b_to_head=bh, b_to_tokens=bt, zero_qk=zqk, n_vis_pool=args.n_vis_pool),
                }
                print(f"  {ctag}: {res[ctag]}", flush=True)
        _atomic_json_dump(res, os.path.join(args.out, "eval_results.json"))
        return

    opt = torch.optim.AdamW(param_groups)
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
                resume_path = cand
                break
            except Exception as e:
                print(f"[AUTO_RESUME] WARNING: failed loading {cand} ({e})", flush=True)
        if ck is not None:
            miss, unexp = model.load_state_dict(ck["state"], strict=False)
            assert len(unexp) == 0, f"Unexpected keys in resume ckpt: {unexp[:10]}"
            if "opt_state" in ck:
                opt.load_state_dict(ck["opt_state"])
            start_step = int(ck.get("step", 0))
            best_score = float(ck.get("best_score", -1.0))
            history = list(ck.get("history", []))
            if not history and os.path.exists(hist_path):
                try:
                    history = json.load(open(hist_path, "r", encoding="utf-8"))
                except Exception:
                    history = []
            if "rng" in ck:
                _restore_rng_state(ck["rng"])
            print(f"[AUTO_RESUME] resumed from {resume_path} step={start_step}/{args.steps} best_score={best_score:.2f}", flush=True)

    if start_step >= args.steps:
        print(f"[AUTO_RESUME] Already at step={start_step}/{args.steps}; done.", flush=True)
        return

    rb_ds = RB2KDataset(
        rb_tr, tokenizer, n_virtual=args.steps * 2 + 32, max_T=args.rb_max_T,
        mirror_prob=args.mirror_prob, paired=True, seed=args.seed,
        n_sectors=4, abs_prob=args.abs_prob, n_vis_pool=args.n_vis_pool,
    )
    fw02_ds = S1PairedDataset(tr_fw02, tokenizer, n_virtual=args.steps + 16, n_vis_pool=args.n_vis_pool,
                              max_T=args.s1_max_T, mirror_prob=args.s1_mirror_prob, seed=args.seed + 101)
    fw03_ds = S1PairedDataset(tr_fw03, tokenizer, n_virtual=args.steps + 16, n_vis_pool=args.n_vis_pool,
                              max_T=args.s1_max_T, mirror_prob=args.s1_mirror_prob, seed=args.seed + 202)
    nw_rb = 0 if args.smoke else max(2, args.num_workers)
    nw_s1 = 0 if args.smoke else max(1, args.num_workers // 2)
    it_rb = iter(_make_loader(rb_ds, start_step * 2, pad_id, num_workers=nw_rb, prefetch_factor=pf_val))
    it_02 = iter(_make_loader(fw02_ds, start_step, pad_id, num_workers=nw_s1, prefetch_factor=pf_val))
    it_03 = iter(_make_loader(fw03_ds, start_step, pad_id, num_workers=nw_s1, prefetch_factor=pf_val))
    _vram_ballast = None

    def lr_scale(step: int):
        if step < args.warmup:
            return float(step + 1) / float(max(1, args.warmup))
        prog = float(step - args.warmup) / float(max(1, args.steps - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    move_keys = [
        "h_vis_fine", "h_aud_25hz", "dir_25hz", "pre_ids", "pre_len", "post_ids",
        "valid_sec", "az_gt", "el_gt", "state_gt", "is_target", "asked_sec",
        "fg_pool_gt", "id_vis_pool", "id_aud_5hz", "vad_gt",
        "az_all_pad", "vis_all_pad", "n_people", "target_p", "cut_sec",
    ]
    t0 = time.time()
    max_step = min(args.steps, start_step + 3) if args.smoke else args.steps
    cf_win = {"rb_pairs": 0, "rb_secs": 0, "rb_dswap": 0, "s1_pairs": 0, "c_sum": 0.0, "r_sum": 0.0, "n_c": 0}
    ap_win = {k: {"secs": 0, "allpos": 0, "ov": 0, "lt1e6": 0, "mmin": 1.0} for k in ("rb2k", "fw02", "fw03")}

    for step in range(start_step + 1, max_step + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        sc = lr_scale(step - 1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * sc

        agg = {"loss": 0.0, "l_az": 0.0, "l_state": 0.0, "l_id": 0.0, "l_cf": 0.0, "l_pres": 0.0, "l_bind": 0.0, "l_aud_ptr": 0.0}
        schedule = [("rb2k", it_rb), ("rb2k", it_rb), ("fw02", it_02), ("fw03", it_03)]
        for micro_i, (src_tag, it_cur) in enumerate(schedule):
            batch = next(it_cur)
            for k in move_keys:
                batch[k] = batch[k].to(device, non_blocking=True)
            for ok in ("asked_aud_mask", "lm_ask"):
                if ok in batch:
                    batch[ok] = batch[ok].to(device, non_blocking=True)
            out = model(
                h_vis_fine=batch["h_vis_fine"],
                h_aud_25hz=batch["h_aud_25hz"],
                dir_25hz=batch["dir_25hz"],
                pre_ids=batch["pre_ids"],
                pre_len=batch["pre_len"],
                post_ids=batch["post_ids"],
                valid_sec=batch["valid_sec"],
                lm_ask=batch.get("lm_ask"),
                b_to_attn=bool(args.b_to_attn),
                b_to_head=bool(args.b_to_head),
                b_to_tokens=bool(args.b_to_tokens),
                clean_gt_evidence=(_build_clean_gt_ev(batch, device) if (args.clean_gt_evidence and args.evidence_only) else None),
            )
            cur_lcf = args.lambda_cf if (args.cf_mode == "legacy" or src_tag == "rb2k") else 0.0
            cur_lap = args.lambda_aud_ptr if (args.aud_ptr_scope == "all" or src_tag == "rb2k") else 0.0
            loss, stats = compute_loss(
                out, batch,
                lambda_bind=(0.0 if args.evidence_only else args.lambda_bind),
                full_horizon_id=(src_tag == "rb2k"),
                pure_voice_loss=(src_tag == "rb2k"),
                abs_state_w=args.abs_state_w,
                lambda_cf=cur_lcf,
                off_state_w=args.off_state_w,
                cf_mode=args.cf_mode,
                lambda_aud_ptr=cur_lap,
            )
            assert torch.isfinite(loss), f"NON-FINITE LOSS step={step}.{micro_i} ({src_tag}): {stats}"
            (loss / 4.0).backward()
            for k in agg:
                agg[k] += stats.get(k, 0.0) / 4.0
            if cur_lap > 0.0 and stats.get("aud_ptr_secs", 0.0) > 0:
                aw = ap_win[src_tag]
                aw["secs"] += int(stats["aud_ptr_secs"])
                aw["allpos"] += int(stats.get("aud_ptr_allpos_secs", 0.0))
                aw["ov"] += int(stats.get("aud_ptr_ov_secs", 0.0))
                aw["lt1e6"] += int(stats.get("aud_ptr_lt1e6_secs", 0.0))
                mm = float(stats.get("aud_ptr_mass_min", -1.0))
                if mm >= 0.0:
                    aw["mmin"] = min(aw["mmin"], mm)
            if args.cf_mode == "strict_u":
                cp_i = int(stats.get("cf_pairs", 0.0))
                if src_tag == "rb2k":
                    cf_win["rb_pairs"] += cp_i
                    cf_win["rb_secs"] += int(stats.get("cf_secs", 0.0))
                    cf_win["rb_dswap"] += int(stats.get("cf_dswap", 0.0))
                    if cp_i > 0:
                        cf_win["c_sum"] += float(stats.get("cf_c", 0.0)) * cp_i
                        cf_win["r_sum"] += float(stats.get("cf_r", 0.0)) * cp_i
                        cf_win["n_c"] += cp_i
                else:
                    cf_win["s1_pairs"] += cp_i

            if args.smoke and step == 1:
                print(f"  [SMOKE micro={micro_i} {src_tag:4s}] M={batch['h_aud_25hz'].shape[1] if batch['h_aud_25hz'].ndim==4 else 1} "
                      f"T={batch['valid_sec'].shape[1]} loss={stats['loss']:.4f} az={stats['l_az']:.4f} "
                      f"id={stats['l_id']:.4f} cf={stats['l_cf']:.4f} bind={stats['l_bind']:.4f}", flush=True)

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
                  f"raw_delta_eta={_gn_p(getattr(model.memory, 'raw_delta_eta', None)):.4f} "
                  f"raw_ridge_k={_gn_p(getattr(model.memory, 'raw_ridge_k', None)):.4f} "
                  f"k32_proj={_gn_p(getattr(model.memory, 'k32_proj', None)):.4f} "
                  f"deep_v_proj={_gn_p(getattr(model, 'deep_v_proj', None)):.4f} "
                  f"btgt_vis={_gn_p(getattr(model, 'btgt_vis_proj', None)):.4f} "
                  f"foa_loc={_gn_p(getattr(model, 'foa_loc_proj', None)):.4f} "
                  f"lora_B={lora_g:.4f} head={_gn_p(model.traj_head):.4f}", flush=True)

        gn_f = torch.nn.utils.clip_grad_norm_(front_p, 2.0)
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
            _save_ckpt(model, trainable_names, latest_path, step, vars(args), opt.state_dict(), best_score, history, _capture_rng_state())
            print(f"[PREEMPT_SAVE] step={step} saved to {latest_path}", flush=True)
            sys.exit(143)

        if step == 1 or step % (1 if args.smoke else 20) == 0:
            vram = torch.cuda.max_memory_allocated() / 1e9
            cf_extra = ""
            if args.cf_mode == "strict_u":
                cm = cf_win["c_sum"] / max(1, cf_win["n_c"])
                rm = cf_win["r_sum"] / max(1, cf_win["n_c"])
                cf_extra = f" cfU(rb_p={cf_win['rb_pairs']},sec={cf_win['rb_secs']},ds={cf_win['rb_dswap']},s1_p={cf_win['s1_pairs']},c={cm:.3f},r={rm:.3f})"
                cf_win = {"rb_pairs": 0, "rb_secs": 0, "rb_dswap": 0, "s1_pairs": 0, "c_sum": 0.0, "r_sum": 0.0, "n_c": 0}
            ap_extra = ""
            if args.lambda_aud_ptr > 0.0:
                parts = []
                tags_show = ("rb2k",) if args.aud_ptr_scope == "rb2k" else ("rb2k", "fw02", "fw03")
                for stg in tags_show:
                    aw = ap_win[stg]
                    mm_s = f"{aw['mmin']:.1e}" if aw["secs"] > 0 else "na"
                    parts.append(f"{stg}:{aw['secs']}/all={aw['allpos']}/ov={aw['ov']}/lt={aw['lt1e6']}/min={mm_s}")
                ap_extra = f" ap={agg['l_aud_ptr']:.4f}({','.join(parts)})"
                ap_win = {k: {"secs": 0, "allpos": 0, "ov": 0, "lt1e6": 0, "mmin": 1.0} for k in ("rb2k", "fw02", "fw03")}
            print(f"step={step:4d}/{max_step} loss={agg['loss']:.4f} (az={agg['l_az']:.4f} st={agg['l_state']:.4f} "
                  f"id={agg['l_id']:.4f} cf={agg['l_cf']:.4f} pr={agg['l_pres']:.4f} b={agg['l_bind']:.4f}{ap_extra}){cf_extra} "
                  f"gF={float(gn_f):.2f} gL={float(gn_l):.2f} vram={vram:.1f}GB t={time.time()-t0:.1f}s", flush=True)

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
                _save_ckpt(model, trainable_names, os.path.join(args.out, f"ckpt_step{step:04d}.pt"), step, vars(args))

        if args.train_only:
            if (args.save_every > 0 and step % args.save_every == 0) or (step == args.steps):
                state_cpu = _save_ckpt(model, trainable_names, latest_path, step, vars(args), opt.state_dict(), best_score, history, _capture_rng_state())
                if step == args.steps:
                    _atomic_torch_save({"step": step, "args": vars(args), "state": state_cpu, "best_score": best_score}, os.path.join(args.out, "final_weights.pt"))
            continue

        if args.save_every > 0 and (step % args.save_every == 0) and (step % args.eval_every != 0) and (step != args.steps):
            _save_ckpt(model, trainable_names, latest_path, step, vars(args), opt.state_dict(), best_score, history, _capture_rng_state())

        if (step % args.eval_every == 0) or (step == args.steps):
            ba, bh, bt = bool(args.b_to_attn), bool(args.b_to_head), bool(args.b_to_tokens)
            ev_rb = eval_rb2k(model, rb_va, tokenizer, device, bs=max(4, args.eval_bs), max_T=args.rb_max_T,
                              fast_limit=50, n_sectors=4, b_to_attn=ba, b_to_head=bh, n_vis_pool=args.n_vis_pool)
            ev_real = eval_real_mirror_twin(model, va_real, tokenizer, device, bs=max(2, args.eval_bs),
                                            b_to_attn=ba, b_to_head=bh, b_to_tokens=bt, n_vis_pool=args.n_vis_pool)
            ev_03 = eval_fourworld(model, va_fw03, tokenizer, device, bs=max(2, args.eval_bs), max_groups=30,
                                   b_to_attn=ba, b_to_head=bh, b_to_tokens=bt, n_vis_pool=args.n_vis_pool)
            fw3p = ev_03.get("3p", {})
            if args.dev_select == "sim_only":
                score = float(ev_rb["cf_pair_both"]) + float(ev_rb["id_each"]) + 0.5 * float(fw3p.get("each", 0.0))
            else:
                score = float(ev_rb["cf_pair_both"]) + float(ev_rb["id_each"]) + 0.5 * float(ev_real["TWIN_BOTH"])
            print(f"[EVAL step={step}] RB2K cf={ev_rb['cf_pair_both']}% id={ev_rb['id_each']}% "
                  f"in={ev_rb['ang_in_fov']['median']}° off={ev_rb['ang_off_screen']['median']}° | "
                  f"REAL(0-shot) TWIN={ev_real['TWIN_BOTH']}% each={ev_real['orig_each']}% | "
                  f"FW03 3p={fw3p.get('each', 0)}%/{fw3p.get('all_9', 0)}% | score({args.dev_select})={score:.2f}", flush=True)
            entry = {"step": step, "score": round(score, 2), "rb2k_fast": ev_rb, "real_fold3": ev_real, "fw03_fast": ev_03}
            history.append(entry)
            _atomic_json_dump(history, hist_path)
            is_best = score >= best_score
            if is_best:
                best_score = score
            state_cpu = _save_ckpt(model, trainable_names, latest_path, step, vars(args), opt.state_dict(), best_score, history, _capture_rng_state())
            if is_best:
                _atomic_torch_save({"step": step, "args": vars(args), "state": state_cpu, "best_score": best_score}, best_path)
                print(f"  -> NEW BEST score={best_score:.2f} saved to best.pt", flush=True)

    print(f"UNIFIED_TRAIN_DONE {args.out} elapsed={time.time()-t0:.1f}s best_score={best_score:.2f}", flush=True)


if __name__ == "__main__":
    main()
