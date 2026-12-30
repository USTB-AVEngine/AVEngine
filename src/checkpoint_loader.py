"""Unified checkpoint model loader with strict config verification.

Pure-Python/stdlib helpers live at top level (zero top-level torch import) so
CPU unit tests run directly on Mac without PyTorch installed.

Prevents silent class-default fallbacks (such as kappa_max clamping to 80.0
when a checkpoint was trained with kappa_max=150.0) by requiring all shared
architecture flags to be present in ckpt["args"] and asserting that every
instantiated model attribute matches the requested kwargs.
"""
from __future__ import annotations

import hashlib
import math
from typing import Collection, Dict, Optional, Tuple

MANDATORY_ARCH_KEYS: Tuple[str, ...] = (
    "iface",
    "use_graph",
    "geo_graph",
    "mem_mode",
    "decay_free",
    "delta_eta_init",
    "kappa_init",
    "kappa_max",
    "n_sectors",
    "sector_iso",
    "n_vis_pool",
    "sharp_pool",
    "znorm_btgt",
    "freeze_low_layers",
    "use_lm_ask",
    "lm_ask_only",
    "no_ask_res",
    "fg_vis_ptr",
    "ws_gate",
    "card_w_init",
    "hier_abs_head",
    "b_to_tokens",
    "foa_spec_head",
    "evidence_only",
    "beta_ptr_init",
    "beta_vv_init",
    "beta_aa_init",
    "ask_scale_init",
    "block_graph_std",
    "sec_pool_aa",
    "global_vv",
    "pure_voice_graph",
    "xtime_aa",
)

_VERIFIED_ATTR_KEYS: Tuple[str, ...] = (
    "iface",
    "head_type",
    "n_sectors",
    "sector_iso",
    "n_vis_pool",
    "sharp_pool",
    "znorm_btgt",
    "freeze_low_layers",
    "use_lm_ask",
    "lm_ask_only",
    "no_ask_res",
    "fg_vis_ptr",
    "ws_gate",
    "card_w_init",
    "hier_abs_head",
    "b_to_tokens",
    "evidence_only",
    "foa_spec_head",
    "delta_lambda",
    "kappa_max",
    "decay_free",
    "mem_mode",
    "use_graph",
    "kalman_mem",
    "steered_aud_keys",
    "steered_m4_only",
    "deep_mem_bridge",
    "deep_cue_gate",
    "mid_lora_start",
    "lora_end",
    "lora_target_scope",
    "mem_arch",
)


def extract_model_init_kwargs(
    cargs: dict,
    model_path: str,
    override_delta_lambda: Optional[float] = None,
    state_keys: Optional[Collection[str]] = None,
) -> dict:
    """Build DeltaTrackModel kwargs strictly from ckpt["args"] without silent defaults."""
    if not isinstance(cargs, dict):
        raise TypeError(f"Expected dict for cargs, got {type(cargs).__name__}")
    missing = [k for k in MANDATORY_ARCH_KEYS if k not in cargs]
    if "delta_lambda" not in cargs and str(cargs.get("mem_mode", "")) != "delta_only":
        missing.append("delta_lambda")
    if "head" not in cargs and "head_type" not in cargs:
        missing.append("head|head_type")
    if missing:
        raise KeyError(
            f"Checkpoint args missing mandatory architecture keys (refusing silent defaults): {missing}"
        )

    if "delta_lambda" in cargs:
        raw_dlam = float(cargs["delta_lambda"])
    else:
        raw_dlam = 1.0  # pre-Wave-2 delta_only write-erase rule (only plain_s42 predates --delta_lambda)
    eff_dlam = raw_dlam if override_delta_lambda is None else float(override_delta_lambda)
    has_btgt_state = bool(state_keys and any(str(k).startswith("btgt_vis_proj.") for k in state_keys))
    has_kalman = bool(cargs.get("kalman_mem", 0)) or bool(state_keys and any(str(k).startswith("memory.raw_ridge_k") for k in state_keys))
    has_steered = bool(cargs.get("steered_aud_keys", 0)) or bool(state_keys and any(str(k).startswith("memory.k32_proj.") for k in state_keys))
    has_deep = bool(cargs.get("deep_mem_bridge", 0)) or bool(state_keys and any(str(k).startswith("deep_v_proj.") for k in state_keys))
    head_val = cargs.get("head", cargs.get("head_type"))
    return {
        "model_path": str(model_path),
        "iface": str(cargs["iface"]).upper(),
        "head_type": str(head_val).upper(),
        "use_graph": bool(cargs["use_graph"]),
        "geo_graph": bool(cargs["geo_graph"]),
        "mem_mode": str(cargs["mem_mode"]),
        "decay_free": bool(cargs["decay_free"]),
        "delta_eta_init": float(cargs["delta_eta_init"]),
        "delta_lambda": eff_dlam,
        "kappa_init": float(cargs["kappa_init"]),
        "kappa_max": float(cargs["kappa_max"]),
        "n_sectors": int(cargs["n_sectors"]),
        "sector_iso": bool(cargs["sector_iso"]),
        "n_vis_pool": int(cargs["n_vis_pool"]),
        "sharp_pool": bool(cargs["sharp_pool"]),
        "znorm_btgt": bool(cargs["znorm_btgt"]),
        "freeze_low_layers": bool(cargs["freeze_low_layers"]),
        "use_lm_ask": bool(cargs["use_lm_ask"]),
        "lm_ask_only": bool(cargs["lm_ask_only"]),
        "no_ask_res": bool(cargs["no_ask_res"]),
        "fg_vis_ptr": bool(cargs["fg_vis_ptr"]),
        "ws_gate": bool(cargs["ws_gate"]),
        "card_w_init": float(cargs["card_w_init"]),
        "hier_abs_head": int(cargs["hier_abs_head"]),
        "b_to_tokens": bool(cargs["b_to_tokens"]) or has_btgt_state,
        "foa_spec_head": bool(cargs["foa_spec_head"]),
        "evidence_only": bool(cargs["evidence_only"]),
        "beta_ptr_init": float(cargs["beta_ptr_init"]),
        "beta_vv_init": float(cargs["beta_vv_init"]),
        "beta_aa_init": float(cargs["beta_aa_init"]),
        "ask_scale_init": float(cargs["ask_scale_init"]),
        "block_graph_std": bool(cargs["block_graph_std"]),
        "sec_pool_aa": bool(cargs["sec_pool_aa"]),
        "global_vv": bool(cargs["global_vv"]),
        "pure_voice_graph": bool(cargs["pure_voice_graph"]),
        "xtime_aa": bool(cargs["xtime_aa"]),
        # Optional legacy flags (present in rb2k_train / older checkpoints, fixed default otherwise)
        "graph_alpha_init": float(cargs.get("graph_alpha_init", 1.5)),
        "dual_cue": bool(cargs.get("dual_cue", 0)),
        "vis_cue_gamma_init": float(cargs.get("vis_cue_gamma_init", 0.5)),
        "query_cond_ask": bool(cargs.get("query_cond_ask", 0)),
        "vis_to_ask": bool(cargs.get("vis_to_ask", 0)),
        "vis_to_ask_init": float(cargs.get("vis_to_ask_init", 0.8)),
        "b_state_head": bool(cargs.get("b_state_head", 0)),
        "qk_cap": float(cargs.get("qk_cap", 0.0)),
        "no_cannot_link": bool(cargs.get("no_cannot_link", 0)),
        "lora_r": int(cargs.get("lora_r", 16)),
        "lora_alpha": int(cargs.get("lora_alpha", 32)),
        "kalman_mem": has_kalman,
        "steered_aud_keys": has_steered,
        "steered_m4_only": bool(cargs.get("steered_m4_only", 0)),
        "deep_mem_bridge": has_deep,
        "deep_cue_gate": int(cargs.get("deep_cue_gate", 0)),
        "mid_lora_start": int(cargs.get("mid_lora_start", -1)),
        "lora_end": int(cargs.get("lora_end", -1)),
        "lora_target_scope": str(cargs.get("lora_target_scope", "all_linear")),
        "mem_arch": str(cargs.get("mem_arch", "delta_kalman")),
        "grad_ckpt": False,
        "ckpt_layers": 0,
    }


def resolve_eval_bridge_flags(cargs: dict) -> Tuple[bool, bool, bool]:
    """Return effective (b_to_attn, b_to_head, b_to_tokens), forcing False for evidence_only."""
    if bool(cargs.get("evidence_only", 0)):
        return False, False, False
    return (
        bool(cargs.get("b_to_attn", 1)),
        bool(cargs.get("b_to_head", 0)),
        bool(cargs.get("b_to_tokens", 1)),
    )


def verify_effective_config_dict(
    kwargs: dict,
    model_attrs: dict,
    exp_kappa: Optional[float] = None,
) -> dict:
    """Assert every effective model attribute matches kwargs and flag any kappa ceiling touch."""
    mismatches: Dict[str, dict] = {}
    for k in _VERIFIED_ATTR_KEYS:
        if k not in model_attrs:
            continue
        want = kwargs[k]
        got = model_attrs[k]
        if isinstance(want, float):
            if not math.isclose(float(got), want, rel_tol=1e-6, abs_tol=1e-7):
                mismatches[k] = {"want": want, "got": got}
        elif got != want:
            mismatches[k] = {"want": want, "got": got}
    if mismatches:
        raise AssertionError(f"Effective model config mismatch vs checkpoint kwargs: {mismatches}")

    kmax = float(kwargs["kappa_max"])
    kappa_clamped = False
    if exp_kappa is not None and float(exp_kappa) > kmax + 1e-5:
        kappa_clamped = True
    return {
        "verified_keys": [k for k in _VERIFIED_ATTR_KEYS if k in model_attrs],
        "kappa_max": kmax,
        "exp_raw_kappa": (round(float(exp_kappa), 6) if exp_kappa is not None else None),
        "kappa_exceeds_ceiling": kappa_clamped,
        "delta_lambda": float(kwargs["delta_lambda"]),
        "b_to_tokens": bool(kwargs["b_to_tokens"]),
        "evidence_only": bool(kwargs["evidence_only"]),
        "foa_spec_head": bool(kwargs["foa_spec_head"]),
    }


def derive_sample_shuffle_seed(sample_uid: str, rep_idx: int = 0) -> int:
    """Batch-independent deterministic 63-bit seed derived from stable sample UID + rep."""
    msg = f"shuffle_b_v2::{sample_uid}::rep{int(rep_idx)}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def load_checkpoint_model(
    ckpt_path: str,
    model_path: str,
    device,
    override_delta_lambda: Optional[float] = None,
):
    """Load DeltaTrackModel from checkpoint with strict key and config-equality assertions."""
    import torch
    from src.model import DeltaTrackModel

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cargs = ck.get("args", {})
    saved = ck["state"]
    kwargs = extract_model_init_kwargs(
        cargs,
        model_path=model_path,
        override_delta_lambda=override_delta_lambda,
        state_keys=saved.keys(),
    )
    model = DeltaTrackModel(**kwargs).to(device)
    _missing, unexpected = model.load_state_dict(saved, strict=False)
    if unexpected:
        raise AssertionError(f"Unexpected state_dict keys in {ckpt_path}: {unexpected[:10]}")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    not_loaded = sorted(trainable - set(saved.keys()))
    if not_loaded:
        raise AssertionError(f"Missing trainable state_dict keys in {ckpt_path}: {not_loaded[:10]}")

    mem = getattr(model, "memory", None)
    exp_kappa = None
    if mem is not None and hasattr(mem, "raw_kappa"):
        exp_kappa = math.exp(float(mem.raw_kappa.detach().float().item()))
    model_attrs = {
        "iface": getattr(model, "iface", None),
        "head_type": getattr(model, "head_type", None),
        "n_sectors": getattr(model, "n_sectors", None),
        "sector_iso": getattr(model, "sector_iso", None),
        "n_vis_pool": getattr(model, "n_vis_pool", None),
        "sharp_pool": getattr(model, "sharp_pool", None),
        "znorm_btgt": getattr(model, "znorm_btgt", None),
        "freeze_low_layers": getattr(model, "freeze_low_layers", None),
        "use_lm_ask": getattr(model, "use_lm_ask", None),
        "lm_ask_only": getattr(model, "lm_ask_only", None),
        "no_ask_res": getattr(model, "no_ask_res", None),
        "fg_vis_ptr": getattr(model, "fg_vis_ptr", None),
        "ws_gate": getattr(model, "ws_gate", None),
        "card_w_init": getattr(model, "card_w_init", None),
        "hier_abs_head": getattr(model, "hier_abs_head", None),
        "b_to_tokens": getattr(model, "b_to_tokens", None),
        "evidence_only": getattr(model, "evidence_only", None),
        "foa_spec_head": getattr(model, "foa_spec_head", None),
        "delta_lambda": getattr(model, "delta_lambda", None),
        "kalman_mem": getattr(model, "kalman_mem", None),
        "steered_aud_keys": getattr(model, "steered_aud_keys", None),
        "steered_m4_only": getattr(model, "steered_m4_only", None),
        "deep_mem_bridge": getattr(model, "deep_mem_bridge", None),
        "deep_cue_gate": getattr(model, "deep_cue_gate", None),
        "mid_lora_start": getattr(model, "mid_lora_start", None),
        "lora_end": getattr(model, "lora_end", None),
        "lora_target_scope": getattr(model, "lora_target_scope", None),
        "mem_arch": getattr(model, "mem_arch", None),
    }
    if mem is not None:
        if hasattr(mem, "kappa_max"):
            model_attrs["kappa_max"] = float(mem.kappa_max)
        if hasattr(mem, "decay_free"):
            model_attrs["decay_free"] = bool(mem.decay_free)
        if hasattr(mem, "mem_mode"):
            model_attrs["mem_mode"] = str(mem.mem_mode)
        if hasattr(mem, "use_graph"):
            model_attrs["use_graph"] = bool(mem.use_graph)
    audit_info = verify_effective_config_dict(kwargs, model_attrs, exp_kappa=exp_kappa)
    audit_info["loaded_keys"] = len(saved)
    audit_info["trainable_keys"] = len(trainable)
    audit_info["override_delta_lambda"] = override_delta_lambda
    legacy_dlam = "delta_lambda" not in cargs
    audit_info["legacy_inferred_delta_lambda"] = legacy_dlam
    if legacy_dlam:
        print(
            f"[LEGACY_KEY_DEFAULT] {ckpt_path} lacks 'delta_lambda' with mem_mode=delta_only; "
            f"inferred 1.0 (effective={kwargs['delta_lambda']})",
            flush=True,
        )
    model.eval()
    return model, cargs, int(ck.get("step", -1)), audit_info
