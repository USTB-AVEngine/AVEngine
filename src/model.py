"""Delta-Track v2.2: Intact 28-layer Qwen2.5-Omni-7B Thinker + LoRA + DeltaGraphMemory v2.

v2.2 Breakthroughs:
  1. Native Qwen2.5-Omni Modal-Block layout:
     [PRE_TEXT | <|vision_bos|> Vis_all (T*8) <|vision_eos|> | <|audio_bos|> Aud_all (T*25) <|audio_eos|> | POST_TEXT | <LOC_0..T-1>]
     Zero-shot Layer-20 open-vocab Centered-MaxSim hits 88.6%/97.1% (fw03_va) and 93.8%/100% (real_fold3)!
  2. Parameter-free Layer-20 Open-Vocab Centered-MaxSim semantic bridge (+ zero-init ask_head_mid residual)
     -> exact MIL ask distribution p_ask_5 -> B_av one-hop bridge onto <LOC_t> -> {VIS, AUD} (layers 21..27)
     + beta_ptr * b_tgt_vis in H1 pointer.
  3. Zero-initialized visual/audio time-PE scales (preserves step-0 pretrained Qwen representations).
  4. Exact MIL distribution loss on p_ask_5 + explicit cross-modal Aud->Vis InfoNCE in L_bind.
"""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen2_5OmniThinkerForConditionalGeneration
from peft import LoraConfig, get_peft_model

from .geometry import build_pool_mapping, SharedSpherePE, TimePE, az_el_to_unit
from .memory import DeltaGraphMemory
from .heads import build_head, circular_gaussian_target, vmf_nll
from .dataset import PRE_SYS

EPS = 1e-6


class DeltaTrackModel(nn.Module):
    def __init__(
        self,
        model_path: str,
        iface: str = "I1",
        head_type: str = "H1",
        use_graph: bool = True,
        mem_mode: str = "hybrid",
        graph_alpha_init: float = 1.5,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        mid_start: int = 8,
        mid_end: int = 20,
        d_mem: int = 256,
        n_vis_pool: int = 8,
        n_aud_mem: int = 5,
        n_aud_llm: int = 25,
        hfov_deg: float = 100.0,
        grad_ckpt: bool = True,
        ckpt_layers: int = -1,
        dual_cue: bool = False,
        sharp_pool: bool = False,
        n_sectors: int = 1,
        sector_iso: bool = False,
        vis_cue_gamma_init: float = 0.5,
        geo_graph: bool = False,
        query_cond_ask: bool = False,
        ask_scale_init: float = 20.0,
        pure_voice_graph: bool = False,
        xtime_aa: bool = False,
        znorm_btgt: bool = False,
        freeze_low_layers: bool = False,
        use_lm_ask: bool = False,
        no_ask_res: bool = False,
        vis_to_ask: bool = False,
        vis_to_ask_init: float = 0.8,
        lm_ask_only: bool = False,
        fg_vis_ptr: bool = False,
        b_state_head: bool = False,
        qk_cap: float = 0.0,
        block_graph_std: bool = False,
        beta_aa_init: float = -1.0,
        no_cannot_link: bool = False,
        sec_pool_aa: bool = False,
        global_vv: bool = False,
        beta_vv_init: float = 15.0,
        beta_ptr_init: float = -1.0,
        ws_gate: bool = False,
        card_w_init: float = 0.05,
        hier_abs_head: int = 0,
        b_to_tokens: bool = False,
        evidence_only: bool = False,
        kappa_init: float = 20.0,
        kappa_max: float = 80.0,
        decay_free: bool = False,
        delta_eta_init: float = 0.0,
        delta_lambda: float = 1.0,
        foa_spec_head: bool = False,
        kalman_mem: bool = False,
        steered_aud_keys: bool = False,
        steered_m4_only: bool = False,
        deep_mem_bridge: bool = False,
        deep_cue_gate: int = 0,
        mid_lora_start: int = -1,
        lora_end: int = -1,
        lora_target_scope: str = "all_linear",
        mem_arch: str = "delta_kalman",
    ):
        super().__init__()
        self.iface = iface.upper()
        self.head_type = head_type.upper()
        self.dual_cue = bool(dual_cue)
        self.sharp_pool = bool(sharp_pool)
        self.n_sectors = int(n_sectors)
        self.sector_iso = bool(sector_iso)
        self.query_cond_ask = bool(query_cond_ask)
        self.pure_voice_graph = bool(pure_voice_graph)
        self.znorm_btgt = bool(znorm_btgt)
        self.freeze_low_layers = bool(freeze_low_layers)
        self.use_lm_ask = bool(use_lm_ask)
        self.no_ask_res = bool(no_ask_res)
        self.vis_to_ask = bool(vis_to_ask)
        self.lm_ask_only = bool(lm_ask_only)
        self.fg_vis_ptr = bool(fg_vis_ptr)
        self.b_state_head_en = bool(b_state_head)
        self.qk_cap = float(qk_cap)
        self.block_graph_std = bool(block_graph_std)
        self.beta_aa_init = float(beta_aa_init)
        self.no_cannot_link = bool(no_cannot_link)
        self.sec_pool_aa = bool(sec_pool_aa)
        self.global_vv = bool(global_vv)
        self.beta_vv_init = float(beta_vv_init)
        self.beta_ptr_init = float(beta_ptr_init)
        self.ws_gate = bool(ws_gate)
        self.card_w_init = float(card_w_init)
        self.hier_abs_head = int(hier_abs_head)
        self.b_to_tokens = bool(b_to_tokens)
        self.evidence_only = bool(evidence_only)
        self.foa_spec_head = bool(foa_spec_head)
        self.delta_lambda = float(delta_lambda)
        self.kalman_mem = bool(kalman_mem)
        self.steered_aud_keys = bool(steered_aud_keys)
        self.steered_m4_only = bool(steered_m4_only)
        self.deep_mem_bridge = bool(deep_mem_bridge)
        self.deep_cue_gate = int(deep_cue_gate)
        self.mid_lora_start = int(mid_lora_start)
        self.lora_end = int(lora_end)
        assert lora_target_scope in ("all_linear", "attn_only"), lora_target_scope
        self.lora_target_scope = str(lora_target_scope)
        self.mem_arch = str(mem_arch)
        self.mid_start = mid_start
        self.mid_end = mid_end
        self.n_vis_pool = n_vis_pool
        self.n_aud_mem_sub = n_aud_mem
        self.n_aud_mem = n_aud_mem * self.n_sectors
        self.n_aud_llm_per_sec = n_aud_llm
        self.n_aud_llm = n_aud_llm * self.n_sectors
        self.aud_rep = n_aud_llm // n_aud_mem  # 5
        self.n_per_sec_mem = n_vis_pool + self.n_aud_mem  # 13 (M=1) or 28 (M=4)
        self.n_per_sec_llm = n_vis_pool + self.n_aud_llm  # 33 (M=1) or 108 (M=4)
        self.grad_ckpt = grad_ckpt

        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.l_sys = len(tok.encode(PRE_SYS, add_special_tokens=False))
        vb_ids = tok.encode("<|vision_bos|>", add_special_tokens=False)
        ve_ids = tok.encode("<|vision_eos|>", add_special_tokens=False)
        ab_ids = tok.encode("<|audio_bos|>", add_special_tokens=False)
        ae_ids = tok.encode("<|audio_eos|>", add_special_tokens=False)
        assert len(vb_ids) == 1 and len(ve_ids) == 1 and len(ab_ids) == 1 and len(ae_ids) == 1, (
            vb_ids, ve_ids, ab_ids, ae_ids
        )
        self.register_buffer("vb_id", torch.tensor(vb_ids, dtype=torch.long), persistent=False)
        self.register_buffer("ve_id", torch.tensor(ve_ids, dtype=torch.long), persistent=False)
        self.register_buffer("ab_id", torch.tensor(ab_ids, dtype=torch.long), persistent=False)
        self.register_buffer("ae_id", torch.tensor(ae_ids, dtype=torch.long), persistent=False)

        base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        if hasattr(base, "visual"):
            del base.visual
        if hasattr(base, "audio_tower"):
            del base.audio_tower
        if hasattr(base, "multi_modal_projector"):
            del base.multi_modal_projector
        torch.cuda.empty_cache()

        for p in base.parameters():
            p.requires_grad = False

        _lora_mods = (
            ["q_proj", "k_proj", "v_proj", "o_proj"]
            if self.lora_target_scope == "attn_only"
            else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=_lora_mods,
        )
        base.model = get_peft_model(base.model, lora_cfg)
        self.thinker = base
        self.text_model = base.model.base_model.model
        self.n_layers = len(self.text_model.layers)
        self.ckpt_layers = (self.n_layers if grad_ckpt else 0) if int(ckpt_layers) < 0 else int(ckpt_layers)
        self.d_model = base.config.text_config.hidden_size

        if self.freeze_low_layers:
            if self.mid_lora_start >= 0:
                freeze_until = min(self.mid_lora_start, self.n_layers)
            elif self.deep_mem_bridge:
                freeze_until = min(14, self.n_layers)
            else:
                freeze_until = min(self.mid_end + 1, self.n_layers)
            for layer_i in range(freeze_until):
                for n_p, p_t in self.text_model.layers[layer_i].named_parameters():
                    if "lora_" in n_p:
                        p_t.requires_grad = False
        if self.lora_end > 0:
            for layer_i in range(min(self.lora_end, self.n_layers), self.n_layers):
                for n_p, p_t in self.text_model.layers[layer_i].named_parameters():
                    if "lora_" in n_p:
                        p_t.requires_grad = False

        # 1x8 horizontal visual pooling across exact 100-deg FoV (12.5 deg/cell!)
        W_pool, u_pool, R_pool, u_fine = build_pool_mapping(
            gh=7, gw=23, oh=1, ow=n_vis_pool, hfov_deg=hfov_deg
        )
        self.register_buffer("W_pool", W_pool, persistent=False)
        self.register_buffer("u_pool", u_pool, persistent=False)
        self.register_buffer("R_pool", R_pool, persistent=False)
        self.register_buffer("u_fine", u_fine, persistent=False)

        self.sphere_pe = SharedSpherePE(d_model=self.d_model)
        self.time_pe = TimePE(d_model=self.d_model)
        # Zero-init time-PE scales for Modal-Block so step-0 pretrained Qwen features are intact!
        self.vis_tpe_scale = nn.Parameter(torch.tensor(0.0))
        self.aud_tpe_scale = nn.Parameter(torch.tensor(0.0))

        self.aud_l12_proj = nn.Linear(1280, self.d_model, bias=False)
        nn.init.zeros_(self.aud_l12_proj.weight)
        self.aud_meta_proj = nn.Linear(2, self.d_model, bias=False)
        nn.init.zeros_(self.aud_meta_proj.weight)

        self.loc_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)

        self.memory = DeltaGraphMemory(
            d_vis=self.d_model,
            d_aud_l12=1280,
            d_mem=d_mem,
            n_vis_fine=161,
            n_vis_pool=n_vis_pool,
            n_aud_per_sec=self.n_aud_mem,
            hfov_deg=hfov_deg,
            use_graph=use_graph,
            mem_mode=mem_mode,
            graph_alpha_init=graph_alpha_init,
            n_sectors=self.n_sectors,
            geo_graph=bool(geo_graph),
            pure_voice_graph=self.pure_voice_graph,
            xtime_aa=bool(xtime_aa),
            block_graph_std=self.block_graph_std,
            beta_aa_init=self.beta_aa_init,
            no_cannot_link=self.no_cannot_link,
            sec_pool_aa=self.sec_pool_aa,
            global_vv=self.global_vv,
            beta_vv_init=self.beta_vv_init,
            ws_gate=self.ws_gate,
            card_w_init=self.card_w_init,
            kappa_init=float(kappa_init),
            kappa_max=float(kappa_max),
            decay_free=bool(decay_free),
            delta_eta_init=float(delta_eta_init),
            delta_lambda=float(delta_lambda),
            kalman_mem=self.kalman_mem,
            steered_aud_keys=self.steered_aud_keys,
            steered_m4_only=self.steered_m4_only,
            mem_arch=self.mem_arch,
        )

        # Auxiliary L_ask head on Layer-28 mean-pooled Aud_t
        self.ask_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 1),
        )
        # v2.2: Zero-init residual on top of parameter-free Layer-20 Open-Vocab Centered-MaxSim!
        self.ask_head_mid = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 1),
        )
        nn.init.zeros_(self.ask_head_mid[-1].weight)
        nn.init.zeros_(self.ask_head_mid[-1].bias)
        self.raw_ask_scale = nn.Parameter(torch.tensor(math.log(float(ask_scale_init))))
        if self.query_cond_ask:
            for p in self.ask_head_mid.parameters():
                p.requires_grad = False
            self.ask_q_aud = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 256, bias=False),
            )
            self.ask_q_req = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 256, bias=False),
            )
            nn.init.zeros_(self.ask_q_aud[-1].weight)

        # v2.4: Optional Joint Audio x Visual Layer-20 Centered-MaxSim cue bridge
        if self.dual_cue:
            self.vis_ask_head_mid = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 1),
            )
            nn.init.zeros_(self.vis_ask_head_mid[-1].weight)
            nn.init.zeros_(self.vis_ask_head_mid[-1].bias)
            self.raw_vis_ask_scale = nn.Parameter(torch.tensor(math.log(12.0)))
            self.raw_vis_cue_gamma = nn.Parameter(torch.tensor(float(vis_cue_gamma_init)))

        if self.no_ask_res:
            for p in self.ask_head_mid.parameters():
                p.requires_grad = False
            if self.query_cond_ask:
                for p in self.ask_q_aud.parameters():
                    p.requires_grad = False
                for p in self.ask_q_req.parameters():
                    p.requires_grad = False
            if self.dual_cue:
                for p in self.vis_ask_head_mid.parameters():
                    p.requires_grad = False

        if self.vis_to_ask:
            self.gamma_vis_to_ask = nn.Parameter(torch.tensor(float(vis_to_ask_init)))

        if self.iface == "I1":
            lam_init = torch.zeros(self.n_layers)
            lam_init[self.mid_start:self.mid_end + 1] = 0.5
            self.lam_layer = nn.Parameter(lam_init)
            lam_loc_init = torch.zeros(self.n_layers)
            lam_loc_init[self.mid_end + 1:] = 1.0
            self.lam_loc = nn.Parameter(lam_loc_init)
            lam_time_init = torch.zeros(self.n_layers)
            lam_time_init[self.mid_end + 1:] = 1.5
            self.lam_time = nn.Parameter(lam_time_init)
            self.ssmax_gamma = nn.Parameter(torch.tensor(0.1))
        elif self.iface == "I2":
            self.id_card_proj = nn.Linear(2 * d_mem, self.d_model)
            nn.init.zeros_(self.id_card_proj.weight)
            nn.init.zeros_(self.id_card_proj.bias)
            a_init = torch.zeros(self.n_layers)
            b_init = torch.zeros(self.n_layers)
            a_init[self.mid_start:self.mid_end + 1] = 0.05
            b_init[self.mid_start:self.mid_end + 1] = 0.2
            self.id_a = nn.Parameter(a_init)
            self.id_b = nn.Parameter(b_init)
        elif self.iface == "I3":
            n_m = self.mid_end - self.mid_start + 1
            self.dmem_k = nn.Linear(2 * d_mem, 256)
            self.dmem_v = nn.Linear(2 * d_mem, 256)
            self.dmem_q = nn.ModuleList([nn.Linear(self.d_model, 256) for _ in range(n_m)])
            self.dmem_o = nn.ModuleList([nn.Linear(256, self.d_model) for _ in range(n_m)])
            self.dmem_g = nn.Parameter(torch.full((n_m,), 0.1))
            for o in self.dmem_o:
                nn.init.normal_(o.weight, std=0.01)
                nn.init.zeros_(o.bias)

        if self.znorm_btgt:
            self.b_tgt_scale_v = nn.Parameter(torch.tensor(2.0))
            self.b_tgt_scale_a = nn.Parameter(torch.tensor(2.0))

        if self.ws_gate:
            self.gamma_ws_ask = nn.Parameter(torch.tensor(2.5))
            self.gamma_e_ask = nn.Parameter(torch.tensor(0.5))

        if self.hier_abs_head == 1:
            self.clip_pres_head = nn.Sequential(
                nn.Linear(6, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
        elif self.hier_abs_head == 2:
            self.clip_pres_head = nn.Sequential(
                nn.LayerNorm(6),
                nn.Linear(6, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            nn.init.constant_(self.clip_pres_head[-1].bias, 2.0)
        elif self.hier_abs_head >= 3:
            self.clip_pres_hloc = nn.Sequential(
                nn.LayerNorm(self.d_model * 2),
                nn.Linear(self.d_model * 2, 64),
                nn.SiLU(),
            )
            self.clip_pres_scal_ln = nn.LayerNorm(10)
            self.clip_pres_head = nn.Sequential(
                nn.Linear(64 + 10, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            nn.init.constant_(self.clip_pres_head[-1].bias, 1.5)

        if self.use_lm_ask:
            self.w_lm_orig = nn.Parameter(torch.tensor(1.5))
            self.w_lm_orig_sc = nn.Parameter(torch.tensor(2.0))
            self.w_lm_spok = nn.Parameter(torch.tensor(1.5))
            self.w_lm_spok_sc = nn.Parameter(torch.tensor(1.0))
            self.w_lm_full = nn.Parameter(torch.tensor(0.5))
            self.lm_abs_head = nn.Linear(4, 1)
            nn.init.zeros_(self.lm_abs_head.weight)
            nn.init.zeros_(self.lm_abs_head.bias)
            if self.hier_abs_head:
                for p in self.lm_abs_head.parameters():
                    p.requires_grad = False

        if self.use_lm_ask and self.lm_ask_only:
            self.raw_ask_scale.requires_grad = False
            if self.dual_cue and float(vis_cue_gamma_init) == 0.0:
                self.raw_vis_cue_gamma.requires_grad = False

        if self.b_state_head_en:
            self.b_state_head = nn.Sequential(
                nn.LayerNorm(8),
                nn.Linear(8, 32),
                nn.SiLU(),
                nn.Linear(32, 3),
            )
            nn.init.normal_(self.b_state_head[-1].weight, std=0.05)
            nn.init.zeros_(self.b_state_head[-1].bias)

        if self.b_to_tokens:
            self.btgt_vis_proj = nn.Sequential(
                nn.LayerNorm(4),
                nn.Linear(4, 256),
                nn.SiLU(),
                nn.Linear(256, self.d_model),
            )
            nn.init.normal_(self.btgt_vis_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.btgt_vis_proj[-1].bias)
            self.btgt_aud_proj = nn.Sequential(
                nn.LayerNorm(5),
                nn.Linear(5, 256),
                nn.SiLU(),
                nn.Linear(256, self.d_model),
            )
            nn.init.normal_(self.btgt_aud_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.btgt_aud_proj[-1].bias)
            self.btgt_vis_tok_scale = nn.Parameter(torch.tensor(1.0))
            self.btgt_aud_tok_scale = nn.Parameter(torch.tensor(1.0))

        if self.evidence_only:
            self.ev_aud_proj = nn.Sequential(
                nn.LayerNorm(6),
                nn.Linear(6, 256),
                nn.SiLU(),
                nn.Linear(256, self.d_model),
            )
            nn.init.normal_(self.ev_aud_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.ev_aud_proj[-1].bias)
            self.ev_aud_tok_scale = nn.Parameter(torch.tensor(1.0))

        if self.foa_spec_head:
            self.foa_loc_proj = nn.Sequential(
                nn.LayerNorm(72),
                nn.Linear(72, 256),
                nn.SiLU(),
                nn.Linear(256, self.d_model),
            )
            nn.init.zeros_(self.foa_loc_proj[-1].weight)
            nn.init.zeros_(self.foa_loc_proj[-1].bias)

        if self.deep_mem_bridge:
            self.deep_q_aud = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 256, bias=False),
            )
            self.deep_q_vis = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 256, bias=False),
            )
            self.deep_q_req = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 256, bias=False),
            )
            self.raw_deep_q_aud_w = nn.Parameter(torch.tensor(0.15))
            self.raw_deep_q_vis_w = nn.Parameter(torch.tensor(0.15))
            self.deep_v_proj = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 256),
                nn.SiLU(),
                nn.Linear(256, 128),
            )
            self.deep_k_proj = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 256),
                nn.SiLU(),
                nn.Linear(256, 128),
            )
            self.deep_card_proj = nn.Sequential(
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 128),
            )
            init_dg = math.log(math.exp(0.5) - 1.0)
            self.raw_deep_ridge = nn.Parameter(torch.tensor(init_dg))
            self.raw_deep_tau = nn.Parameter(torch.tensor(math.log(0.15)))
            self.raw_deep_b_scale = nn.Parameter(torch.tensor(2.0))
            self.raw_deep_b_mix = nn.Parameter(torch.tensor(0.25))
            if self.deep_cue_gate >= 1:
                self.deep_vis_sink = nn.Parameter(torch.tensor(2.0))
                nn.init.normal_(self.deep_q_vis[-1].weight, std=0.02)
                if self.deep_cue_gate == 1 and self.lm_ask_only:
                    self.raw_deep_q_aud_w.data.zero_()
                    self.raw_deep_q_aud_w.requires_grad = False
                    for p in self.deep_q_aud.parameters():
                        p.requires_grad = False

        self.traj_head = build_head(self.head_type, d_model=self.d_model, n_bins=72,
                                    fg_vis_ptr=self.fg_vis_ptr, qk_cap=self.qk_cap,
                                    beta_ptr_init=self.beta_ptr_init,
                                    foa_spec_head=self.foa_spec_head)

    def param_groups_split(
        self,
        lr_frontend: float = 2e-4,
        lr_lora: float = 1e-4,
        wd: float = 0.01,
        mid_lora_lr_scale: float = 1.0,
    ):
        mid_lora_ids = set()
        for li in range(min(self.mid_end + 1, len(self.text_model.layers))):
            for n_p, p_t in self.text_model.layers[li].named_parameters():
                if p_t.requires_grad and "lora_" in n_p:
                    mid_lora_ids.add(id(p_t))
        lora_p, mid_lora_p, high_lora_p, front_p = [], [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in n:
                lora_p.append(p)
                if id(p) in mid_lora_ids:
                    mid_lora_p.append(p)
                else:
                    high_lora_p.append(p)
            else:
                front_p.append(p)
        scale = float(mid_lora_lr_scale)
        if abs(scale - 1.0) < 1e-9 or not mid_lora_p:
            return front_p, lora_p, [
                {"params": front_p, "lr": lr_frontend, "weight_decay": wd},
                {"params": lora_p, "lr": lr_lora, "weight_decay": 0.0},
            ]
        return front_p, lora_p, [
            {"params": front_p, "lr": lr_frontend, "weight_decay": wd},
            {"params": mid_lora_p, "lr": lr_lora * scale, "weight_decay": 0.0},
            {"params": high_lora_p, "lr": lr_lora, "weight_decay": 0.0},
        ]

    def _run_layer(self, layer, hidden_states, attn_mask, pos_ids, pos_embs):
        return layer(
            hidden_states,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_embeddings=pos_embs,
        )[0]

    @staticmethod
    def _acoustic_clause(qt: str) -> str:
        s = str(qt).strip().rstrip(".")
        if " who " in s:
            c = s.split(" who ", 1)[1].strip()
            if c.startswith("who "):
                c = c[4:].strip()
            return c
        return s

    @torch.no_grad()
    def compute_lm_ask_live(self, h_aud_4d: torch.Tensor, q_texts: list, tokenizer):
        """Compute frozen-base Qwen2.5-Omni Layer-28 Yes-No sector scores [B, 3, M, T] live.
        Channels: ch0=clause3 (3s/s2), ch1=orig6 (6s/s3), ch2=clause6 (6s/s3).
        """
        device = h_aud_4d.device
        dtype = torch.bfloat16
        B, M, L25, _ = h_aud_4d.shape
        T = L25 // self.n_aud_llm_per_sec
        embed_fn = self.thinker.get_input_embeddings()
        lm_head = self.thinker.lm_head
        yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = tokenizer.encode("No", add_special_tokens=False)[0]
        pre_yn = "<|im_start|>system\nYou are a helpful audio assistant.<|im_end|>\n<|im_start|>user\n<|audio_bos|>"
        pre_e = embed_fn(torch.tensor(tokenizer.encode(pre_yn, add_special_tokens=False), dtype=torch.long, device=device)).to(dtype)
        min_v = torch.tensor(torch.finfo(dtype).min, device=device, dtype=dtype)
        out_lm = torch.zeros(B, 3, M, T, device=device, dtype=torch.float32)

        def _make_starts(ws: int, stp: int):
            sts = list(range(0, max(1, T - ws + 1), stp))
            if sts[-1] + ws < T:
                sts.append(max(0, T - ws))
            return sts

        win3 = min(3, T)
        win6 = min(6, T)
        starts3 = _make_starts(win3, 2)
        starts6 = _make_starts(win6, 3)

        def _run_yn(aud_batch: torch.Tensor, post_e: torch.Tensor, max_mb: int = 48) -> torch.Tensor:
            outs = []
            for s_i in range(0, aud_batch.shape[0], max_mb):
                sub = aud_batch[s_i:s_i + max_mb]
                Nb = sub.shape[0]
                X_b = torch.cat([pre_e.unsqueeze(0).expand(Nb, -1, -1), sub, post_e.unsqueeze(0).expand(Nb, -1, -1)], dim=1)
                L_b = X_b.shape[1]
                pos_b = torch.arange(L_b, device=device).view(1, 1, L_b).expand(3, Nb, L_b)
                pe_b = self.text_model.rotary_emb(X_b, pos_b)
                c_b = torch.tril(torch.ones(L_b, L_b, dtype=torch.bool, device=device))
                m_b = torch.where(c_b, torch.zeros((), device=device, dtype=dtype), min_v).view(1, 1, L_b, L_b).expand(Nb, 1, L_b, L_b)
                h_b = X_b
                for lyr in self.text_model.layers:
                    h_b = self._run_layer(lyr, h_b, m_b, pos_b, pe_b)
                logits_b = lm_head(self.text_model.norm(h_b)[:, -1, :]).float()
                outs.append(logits_b[:, yes_id] - logits_b[:, no_id])
            return torch.cat(outs, dim=0)

        def _agg_windows(sc_all: torch.Tensor, starts: list, ws: int) -> torch.Tensor:
            sc_wm = sc_all.view(len(starts), M)
            acc = torch.zeros(M, T, device=device, dtype=torch.float32)
            cnt = torch.zeros(M, T, device=device, dtype=torch.float32)
            for wi, st in enumerate(starts):
                acc[:, st:st + ws] = acc[:, st:st + ws] + sc_wm[wi].unsqueeze(1)
                cnt[:, st:st + ws] = cnt[:, st:st + ws] + 1.0
            return acc / cnt.clamp(min=1.0)

        with self.thinker.model.disable_adapter():
            for b_i in range(B):
                qt = str(q_texts[b_i]).strip()
                clause = self._acoustic_clause(qt)
                aud_32 = h_aud_4d[b_i, :, :T * self.n_aud_llm_per_sec, :3584].to(dtype)
                ps_clause = "<|audio_eos|>\nListen carefully to the spoken words, vocal emotion/tone, and sounds in this short audio. Does anyone here " + clause + "? Answer only Yes or No.<|im_end|>\n<|im_start|>assistant\n"
                ps_orig = "<|audio_eos|>\nListen carefully to this audio. Does anyone speaking in this audio match the description: \"" + qt + "\"? Answer only Yes or No.<|im_end|>\n<|im_start|>assistant\n"
                pe_clause = embed_fn(torch.tensor(tokenizer.encode(ps_clause, add_special_tokens=False), dtype=torch.long, device=device)).to(dtype)
                pe_orig = embed_fn(torch.tensor(tokenizer.encode(ps_orig, add_special_tokens=False), dtype=torch.long, device=device)).to(dtype)
                chunks3 = torch.cat([aud_32[:, st * 25:(st + win3) * 25, :] for st in starts3], dim=0)
                chunks6 = torch.cat([aud_32[:, st * 25:(st + win6) * 25, :] for st in starts6], dim=0)
                out_lm[b_i, 0] = _agg_windows(_run_yn(chunks3, pe_clause, max_mb=64), starts3, win3)
                out_lm[b_i, 1] = _agg_windows(_run_yn(chunks6, pe_orig, max_mb=48), starts6, win6)
                out_lm[b_i, 2] = _agg_windows(_run_yn(chunks6, pe_clause, max_mb=48), starts6, win6)
        return out_lm

    @staticmethod
    def _build_ev_feat(ask_score_3d: torch.Tensor, g_aud_3d: torch.Tensor, dir_5hz_t: torch.Tensor,
                       valid_sec: torch.Tensor, cos_hfov: float, M: int, F_sub: int,
                       zero_evidence: bool = False):
        B, T, _ = ask_score_3d.shape
        ma = g_aud_3d.detach().float().clamp(0.0, 1.0)
        vm = valid_sec.float().unsqueeze(-1)
        m_act = ma * vm
        den = m_act.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
        a_sc = ask_score_3d.float()
        mu = (a_sc * m_act).sum(dim=(1, 2), keepdim=True) / den
        var = ((a_sc - mu).pow(2) * m_act).sum(dim=(1, 2), keepdim=True) / den
        sd = (var + 1e-4).sqrt()
        ev_z = ((a_sc - mu) / sd).clamp(-3.5, 3.5) * m_act
        ev_z_rel = ev_z - ev_z.amax(dim=-1, keepdim=True)
        p_ev = F.softmax(a_sc.reshape(B, -1), dim=-1).reshape(B, T, -1)
        p_ev_norm = (p_ev * den.clamp(max=100.0)).clamp(0.0, 10.0)
        log_p_ev = torch.log(p_ev.clamp(min=1e-6)) / 6.0
        in_fov_a = torch.sigmoid((dir_5hz_t.reshape(B, T, M * F_sub, 5)[..., 0].float() - cos_hfov) * 12.0)
        if zero_evidence:
            z0 = torch.zeros_like(ev_z)
            feat = torch.stack([z0, z0, z0, z0, ma, in_fov_a], dim=-1)
        else:
            feat = torch.stack([ev_z, ev_z_rel, p_ev_norm, log_p_ev, ma, in_fov_a], dim=-1)
        return feat.reshape(B, T, M, F_sub, 6), ev_z

    @staticmethod
    def _compute_foa_spec_72(dir_4d: torch.Tensor, valid_sec: torch.Tensor) -> torch.Tensor:
        """Compute 3-tap circularly smoothed 72-bin directional energy spectrum [B, T, 72] FP32."""
        B, M_cur, L25, D_d = dir_4d.shape
        T = L25 // 25
        device = dir_4d.device
        ds = dir_4d.float().reshape(B, M_cur, T, 25, D_d)
        az = torch.atan2(ds[..., 1], ds[..., 0])
        rel = ds[..., 3].clamp(0.0, 1.0)
        energy = torch.exp(ds[..., 4].clamp(-12.0, 12.0))
        w = rel * energy
        if D_d == 6:
            w = w * ds[..., 5].clamp(0.0, 1.0)
        bins = (((torch.rad2deg(az) + 180.0) / 5.0).long()).clamp(0, 71)
        w_bt = w.permute(0, 2, 1, 3).reshape(B, T, M_cur * 25)
        b_bt = bins.permute(0, 2, 1, 3).reshape(B, T, M_cur * 25)
        hist = torch.zeros(B, T, 72, device=device, dtype=torch.float32)
        hist.scatter_add_(2, b_bt, w_bt)
        # 3-tap circular smoothing [0.25, 0.5, 0.25]
        hist_sm = 0.5 * hist + 0.25 * torch.roll(hist, shifts=1, dims=-1) + 0.25 * torch.roll(hist, shifts=-1, dims=-1)
        hist_sm = hist_sm * valid_sec.float().unsqueeze(-1)
        den = hist_sm.sum(dim=-1, keepdim=True)
        hist_norm = torch.where(den > 1e-8, hist_sm / den.clamp(min=1e-8), torch.full_like(hist_sm, 1.0 / 72.0))
        return (hist_norm + 1e-4) / (1.0 + 72.0 * 1e-4)

    def _compute_lm_20_and_ws(self, lm_ask: torch.Tensor, ws_5hz, loge_5hz: torch.Tensor,
                              B: int, T: int, M: int, F_sub: int):
        n_aud_cur = M * F_sub
        lm_f = lm_ask[:, :, :, :T].float()
        ch0 = lm_f[:, 0]
        ch1 = lm_f[:, 1]
        ch2 = lm_f[:, 2]
        sc0 = ch0 - ch0.mean(dim=1, keepdim=True)
        sc1 = ch1 - ch1.mean(dim=1, keepdim=True)
        w0 = self.w_lm_orig.clamp(min=0.0) if self.lm_ask_only else self.w_lm_orig
        w0s = self.w_lm_orig_sc.clamp(min=0.0) if self.lm_ask_only else self.w_lm_orig_sc
        w1 = self.w_lm_spok.clamp(min=0.0) if self.lm_ask_only else self.w_lm_spok
        w1s = self.w_lm_spok_sc.clamp(min=0.0) if self.lm_ask_only else self.w_lm_spok_sc
        w2 = self.w_lm_full.clamp(min=0.0) if self.lm_ask_only else self.w_lm_full
        lm_mt = w0 * ch0 + w0s * sc0 + w1 * ch1 + w1s * sc1 + w2 * ch2
        lm_20 = lm_mt.permute(0, 2, 1).unsqueeze(-1).expand(B, T, M, F_sub).reshape(B, T, n_aud_cur)
        ask_ws_term = 0.0
        if self.ws_gate and ws_5hz is not None:
            ws_5hz_t = ws_5hz.reshape(B, T, n_aud_cur)
            g_ws = self.gamma_ws_ask.clamp(0.0, 8.0)
            g_e = self.gamma_e_ask.clamp(0.0, 4.0)
            le_rel = (loge_5hz - loge_5hz.mean(dim=2, keepdim=True)).clamp(-4.0, 4.0)
            ask_ws_term = g_ws * torch.log(ws_5hz_t.clamp(min=1e-3)) + g_e * le_rel
        return lm_20, ask_ws_term

    def _pool_aud_25_to_5(self, h_aud_4d: torch.Tensor, dir_4d: torch.Tensor, return_a32: bool = False):
        B_cur, M_cur, L25, _ = h_aud_4d.shape
        T_cur = L25 // 25
        F_sub = self.n_aud_mem_sub
        n_aud_mem_cur = M_cur * F_sub
        if dir_4d.shape[-1] == 6:
            ws_25 = dir_4d[..., 5].float().clamp(0.0, 1.0)
            rel_eff = (
                dir_4d[..., 3].float().clamp(0.0, 1.0)
                * (2.0 * ws_25).clamp(0.0, 1.0)
            )
            d25_f = torch.cat([dir_4d[..., :3].float(), rel_eff.unsqueeze(-1), dir_4d[..., 4:5].float()], dim=-1)
        else:
            ws_25 = None
            d25_f = dir_4d.float()

        # Pool audio 25 Hz -> 5 Hz per sector ONLY for DeltaGraphMemory (LLM keeps NATIVE 25 Hz!)
        # Preserve exact (t, s, sf) ordering for DeltaGraphMemory: [B, T * M * 5, ...]
        a25 = h_aud_4d.reshape(B_cur, M_cur, T_cur, F_sub, self.aud_rep, 4864)
        d25_g = d25_f.reshape(B_cur, M_cur, T_cur, F_sub, self.aud_rep, 5)
        e_w = torch.exp(d25_g[..., 4].clamp(-12.0, 12.0))
        rel25 = d25_g[..., 3].clamp(0.0, 1.0)
        if self.sharp_pool:
            aw = e_w * rel25.clamp(min=0.05).pow(3.0)
        else:
            aw = e_w * rel25.clamp(min=0.05)
        aw_n = aw / aw.sum(dim=-1, keepdim=True).clamp(min=EPS)
        u_sum = torch.einsum("bmtfk,bmtfkd->bmtfd", aw_n, F.normalize(d25_g[..., :3], dim=-1, eps=EPS))
        u_len = u_sum.norm(dim=-1, keepdim=True).clamp(min=EPS)
        u_5 = u_sum / u_len
        rel_5 = (rel25 * aw_n).sum(dim=-1, keepdim=True)
        loge_5 = d25_g[..., 4].mean(dim=-1, keepdim=True)
        dir_5_mts = torch.cat([u_5, rel_5, loge_5], dim=-1)
        if self.sharp_pool:
            h_l12_mts = torch.einsum("bmtfk,bmtfkd->bmtfd", aw_n, a25[..., 3584:].float()).to(a25.dtype)
        else:
            h_l12_mts = a25[..., 3584:].mean(dim=4)
        dir_5hz = dir_5_mts.permute(0, 2, 1, 3, 4).reshape(B_cur, T_cur * n_aud_mem_cur, 5)
        h_aud_l12_5hz = h_l12_mts.permute(0, 2, 1, 3, 4).reshape(B_cur, T_cur * n_aud_mem_cur, 1280)
        if ws_25 is not None:
            ws_25_g = ws_25.reshape(B_cur, M_cur, T_cur, F_sub, self.aud_rep)
            ws_5_mts = (ws_25_g * aw_n).sum(dim=-1)          # [B, M, T, F_sub]
            ws_5hz = ws_5_mts.permute(0, 2, 1, 3).reshape(B_cur, T_cur * n_aud_mem_cur)
            ws_mt = ws_5_mts.mean(dim=-1)                    # [B, M, T]
        else:
            ws_5hz = None
            ws_mt = None
        loge_5hz = loge_5.squeeze(-1).permute(0, 2, 1, 3).reshape(B_cur, T_cur, n_aud_mem_cur)
        if return_a32:
            if self.sharp_pool:
                h_a32_mts = torch.einsum("bmtfk,bmtfkd->bmtfd", aw_n, a25[..., :3584].float()).to(a25.dtype)
            else:
                h_a32_mts = a25[..., :3584].mean(dim=4)
            h_aud_32_5hz = h_a32_mts.permute(0, 2, 1, 3, 4).reshape(B_cur, T_cur * n_aud_mem_cur, 3584)
            return d25_f, dir_5hz, h_aud_l12_5hz, ws_5hz, ws_mt, loge_5hz, h_aud_32_5hz
        return d25_f, dir_5hz, h_aud_l12_5hz, ws_5hz, ws_mt, loge_5hz

    def forward(
        self,
        h_vis_fine: torch.Tensor,    # [B, T, 161, 3584]
        h_aud_25hz: torch.Tensor,    # [B, T*25, 4864]
        dir_25hz: torch.Tensor,      # [B, T*25, 5]
        pre_ids: torch.Tensor,       # [B, Lpre]
        pre_len: torch.Tensor,       # [B]
        post_ids: torch.Tensor,      # [B, Lpost]
        valid_sec: torch.Tensor,     # [B, T] bool
        b_override=None,
        lm_ask: torch.Tensor = None, # optional [B, 3, M, T]
        b_to_attn: bool = True,
        b_to_head: bool = True,
        p_ask_override: Optional[torch.Tensor] = None,
        b_to_tokens: Optional[bool] = None,
        zero_qk: bool = False,
        h_loc_override: Optional[torch.Tensor] = None,
        return_h_loc: bool = False,
        return_branch_diag: bool = False,
        readback_cut_cfg: Optional[dict] = None,
        zero_b_deep: bool = False,
        zero_b_mem: bool = False,
        unpadded_pos_ids: bool = False,
        clean_gt_evidence: Optional[torch.Tensor] = None,
    ):
        B, T, _, _ = h_vis_fine.shape
        device = h_vis_fine.device
        dtype = torch.bfloat16
        F_sub = self.n_aud_mem_sub
        N_aud_sub_llm = self.n_aud_llm_per_sec
        N_p = self.n_vis_pool
        N_vis = T * N_p
        N_aud_1 = T * N_aud_sub_llm
        Lpre = pre_ids.shape[1]
        Lpost = post_ids.shape[1]

        # Normalize mono [B, T*25, ...] vs multi-sector [B, M, T*25, ...] inputs (supports dynamic M in {1, n_sectors})
        if h_aud_25hz.ndim == 3:
            h_aud_4d = h_aud_25hz.unsqueeze(1)
        else:
            h_aud_4d = h_aud_25hz
        if dir_25hz.ndim == 3:
            dir_4d = dir_25hz.unsqueeze(1)
        else:
            dir_4d = dir_25hz
        M = h_aud_4d.shape[1]
        assert M in (1, self.n_sectors), (h_aud_4d.shape, self.n_sectors)
        assert dir_4d.shape[1] == M, (dir_4d.shape, M)
        n_aud_mem_cur = M * F_sub
        n_per_sec_mem_cur = N_p + n_aud_mem_cur
        N_av_mem = T * n_per_sec_mem_cur
        if self.steered_aud_keys:
            d25_f, dir_5hz, h_aud_l12_5hz, ws_5hz, ws_mt, loge_5hz, h_aud_32_5hz = self._pool_aud_25_to_5(
                h_aud_4d, dir_4d, return_a32=True
            )
        else:
            d25_f, dir_5hz, h_aud_l12_5hz, ws_5hz, ws_mt, loge_5hz = self._pool_aud_25_to_5(h_aud_4d, dir_4d)
            h_aud_32_5hz = None

        foa_spec = self._compute_foa_spec_72(dir_4d, valid_sec) if self.foa_spec_head else None

        # 2. Frontend cross-modal Delta-Graph Memory v2
        mem = self.memory(
            h_vis_fine=h_vis_fine,
            u_fine=self.u_fine,
            W_pool=self.W_pool,
            h_aud_l12=h_aud_l12_5hz,
            dir_5hz=dir_5hz,
            valid_sec=valid_sec,
            ws_5hz=ws_5hz,
            n_sectors=M,
            h_aud_32=h_aud_32_5hz,
        )
        B_av = mem["B_av"]  # [B, T*(8+M*5), T*(8+M*5)] FP32
        ev_zero = (b_override == "zero")
        ev_z_s2 = None
        saved_b_perm = None
        if self.evidence_only:
            B_av = torch.zeros_like(B_av)
            b_to_attn = False
            b_to_head = False
            b_to_tokens = False
        elif isinstance(b_override, torch.Tensor):
            B_av = b_override.to(device=device, dtype=torch.float32)
        elif b_override == "zero":
            B_av = torch.zeros_like(B_av)
        elif zero_b_mem and (not self.deep_mem_bridge):
            B_av = torch.zeros_like(B_av)
        elif b_override == "shuffle":
            perm = torch.randperm(N_av_mem, device=device)
            saved_b_perm = perm
            B_av = B_av[:, perm][:, :, perm]
        elif isinstance(b_override, dict) and b_override.get("mode") == "shuffle_per_item":
            seeds = b_override.get("seeds")
            if seeds is None or len(seeds) != B:
                raise ValueError(f"shuffle_per_item requires len(seeds)=={B}, got {None if seeds is None else len(seeds)}")
            B_av = B_av.clone()
            saved_b_perm = []
            for b_i in range(B):
                t_val = int(valid_sec[b_i].long().sum().item())
                n_valid = min(N_av_mem, t_val * n_per_sec_mem_cur)
                if n_valid > 1:
                    gen = torch.Generator(device="cpu").manual_seed(int(seeds[b_i]))
                    perm = torch.randperm(n_valid, generator=gen).to(device=device)
                    sub = B_av[b_i, :n_valid, :n_valid]
                    B_av[b_i, :n_valid, :n_valid] = sub[perm][:, perm]
                    saved_b_perm.append((n_valid, perm))
                else:
                    saved_b_perm.append((n_valid, None))

        rbc_mode = readback_cut_cfg.get("mode") if readback_cut_cfg is not None else None
        rbc_t_divs = readback_cut_cfg.get("t_divs") if readback_cut_cfg is not None else None
        if rbc_mode is not None:
            if rbc_mode not in ("btgt_bridge_only", "strict_prefix_isolation"):
                raise ValueError(f"Unsupported readback_cut_cfg mode: {rbc_mode}")
            if self.evidence_only:
                raise ValueError("readback_cut_cfg applies only to binding-memory models, not evidence_only.")
            if rbc_t_divs is None or len(rbc_t_divs) != B:
                raise ValueError(f"readback_cut_cfg.t_divs must have length B={B}")
            strict_pre_cache = {}
            if rbc_mode == "strict_prefix_isolation":
                B_av = B_av.clone()
                mem = dict(mem)
                mem["g_vis_p"] = mem["g_vis_p"].clone()
                mem["g_aud"] = mem["g_aud"].clone()
                for b_i, td in enumerate(rbc_t_divs):
                    if td is None:
                        continue
                    td_i = int(td)
                    if 0 < td_i < T:
                        cut = td_i * n_per_sec_mem_cur
                        hv_pre = h_vis_fine[b_i : b_i + 1, :td_i].contiguous()
                        ha25_pre = h_aud_4d[b_i : b_i + 1, :, : td_i * 25, :].contiguous()
                        d25_raw_pre = dir_4d[b_i : b_i + 1, :, : td_i * 25, :].contiguous()
                        vsec_pre = valid_sec[b_i : b_i + 1, :td_i].contiguous()
                        if self.steered_aud_keys:
                            _, dir_5hz_pre, h_aud_l12_5hz_pre, ws_5hz_pre, _, loge_5hz_pre, h_aud_32_pre = self._pool_aud_25_to_5(
                                ha25_pre, d25_raw_pre, return_a32=True
                            )
                        else:
                            _, dir_5hz_pre, h_aud_l12_5hz_pre, ws_5hz_pre, _, loge_5hz_pre = self._pool_aud_25_to_5(
                                ha25_pre, d25_raw_pre
                            )
                            h_aud_32_pre = None
                        mem_pre = self.memory(
                            h_vis_fine=hv_pre,
                            u_fine=self.u_fine,
                            W_pool=self.W_pool,
                            h_aud_l12=h_aud_l12_5hz_pre,
                            dir_5hz=dir_5hz_pre,
                            valid_sec=vsec_pre,
                            ws_5hz=ws_5hz_pre,
                            n_sectors=M,
                            h_aud_32=h_aud_32_pre,
                        )
                        B_av[b_i, :cut, :cut] = mem_pre["B_av"][0]
                        B_av[b_i, cut:, :cut] = 0.0
                        B_av[b_i, :cut, cut:] = 0.0
                        mem["g_vis_p"][b_i, :td_i] = mem_pre["g_vis_p"][0]
                        mem["g_aud"][b_i, :td_i] = mem_pre["g_aud"][0]
                        strict_pre_cache[b_i] = (mem_pre, ws_5hz_pre, loge_5hz_pre, vsec_pre)
        else:
            strict_pre_cache = {}

        # 3. Visual stream (1x8 horizontal cells + shared sphere PE + zero-init time PE)
        t_idx = torch.arange(T, device=device, dtype=torch.float32)
        tpe_sec = self.time_pe(t_idx, dtype=dtype)  # [T, D]
        W_p = self.W_pool.to(device=device, dtype=dtype)
        v_comp = torch.einsum("pk,btkd->btpd", W_p, h_vis_fine.to(dtype))
        pe_vis = self.sphere_pe(self.u_pool.to(device).float(), self.R_pool.to(device).float()).to(dtype)
        vis_tok = v_comp + pe_vis.unsqueeze(0).unsqueeze(0) + self.vis_tpe_scale.to(dtype) * tpe_sec[None, :, None, :]

        # 4. NATIVE 25 Hz Audio stream(s) + zero-init L12 + shared PE_360 + zero-init time PE
        h_a32_25 = h_aud_4d[..., :3584].to(dtype)
        h_a12_25 = h_aud_4d[..., 3584:].float()
        u_25 = F.normalize(d25_f[..., :3], dim=-1, eps=EPS)
        rel_25 = d25_f[..., 3].clamp(0.0, 1.0)
        le_25 = d25_f[..., 4].clamp(-12.0, 12.0) / 6.0
        pe_aud = self.sphere_pe(u_25, rel_25).to(dtype)
        aud_meta = self.aud_meta_proj(torch.stack([rel_25, le_25], dim=-1)).to(dtype)
        aud_tok_m = (h_a32_25 + self.aud_l12_proj(h_a12_25).to(dtype) + pe_aud + aud_meta).reshape(
            B, M, T, N_aud_sub_llm, self.d_model
        )
        aud_tok_m = aud_tok_m + self.aud_tpe_scale.to(dtype) * tpe_sec[None, None, :, None, :]

        # Stage-2 Evidence-Only: inject LM-Ask evidence directly onto audio tokens BEFORE Layer 0 (ZERO B_av/fast weights!)
        if self.evidence_only and self.use_lm_ask and lm_ask is not None:
            if clean_gt_evidence is not None:
                cgt = clean_gt_evidence.to(device=device, dtype=torch.float32).reshape(B, T, n_aud_mem_cur).clamp(0.0, 1.0)
                ask_pre = (cgt * 10.0 - 5.0).masked_fill(~valid_sec.unsqueeze(-1), -1e4)
            else:
                lm_20_pre, ws_pre = self._compute_lm_20_and_ws(lm_ask, ws_5hz, loge_5hz, B, T, M, F_sub)
                ask_pre = (lm_20_pre + ws_pre + torch.log(mem["g_aud"].clamp(min=1e-4))).masked_fill(
                    ~valid_sec.unsqueeze(-1), -1e4
                )
            ev_feat_pre, ev_z_s2 = self._build_ev_feat(
                ask_pre, mem["g_aud"], dir_5hz, valid_sec, self.memory.cos_hfov, M, F_sub,
                zero_evidence=ev_zero,
            )
            ev_res_5 = self.ev_aud_tok_scale.to(dtype) * self.ev_aud_proj(ev_feat_pre).to(dtype)  # [B, T, M, F_sub, D]
            ev_res_25 = ev_res_5.permute(0, 2, 1, 3, 4).repeat_interleave(self.aud_rep, dim=3).reshape(
                B, M, T, N_aud_sub_llm, self.d_model
            )
            aud_tok_m = aud_tok_m + ev_res_25

        vis_flat = vis_tok.reshape(B, N_vis, self.d_model)
        aud_sec_flats = [aud_tok_m[:, s].reshape(B, N_aud_1, self.d_model) for s in range(M)]

        # 5. Native Qwen2.5-Omni Modal-Block sequence!
        # M=1: [PRE_TEXT | <vb> Vis_all <ve> | <ab> Aud_all <ae> | POST_TEXT | <LOC_0..T-1>]
        # M>1: [PRE_TEXT | <vb> Vis_all <ve> | <ab> Sec_0 <ae> ... <ab> Sec_{M-1} <ae> | POST_TEXT | <LOC_0..T-1>]
        embed_fn = self.thinker.get_input_embeddings()
        pre_tok = embed_fn(pre_ids).to(dtype)
        post_tok = embed_fn(post_ids).to(dtype)
        vb_e = embed_fn(self.vb_id.to(device)).to(dtype).unsqueeze(0).expand(B, -1, -1)
        ve_e = embed_fn(self.ve_id.to(device)).to(dtype).unsqueeze(0).expand(B, -1, -1)
        ab_e = embed_fn(self.ab_id.to(device)).to(dtype).unsqueeze(0).expand(B, -1, -1)
        ae_e = embed_fn(self.ae_id.to(device)).to(dtype).unsqueeze(0).expand(B, -1, -1)
        loc_tok = (self.loc_token.to(dtype) + tpe_sec.unsqueeze(0)).expand(B, -1, -1)
        if self.foa_spec_head and foa_spec is not None:
            loc_tok = loc_tok + self.foa_loc_proj(foa_spec).to(dtype)

        vis_s = Lpre + 1
        vis_e = vis_s + N_vis
        seq_parts = [pre_tok, vb_e, vis_flat, ve_e]
        cur = vis_e + 1
        aud_spans = []
        for s in range(M):
            seq_parts.append(ab_e)
            cur += 1
            sa = cur
            seq_parts.append(aud_sec_flats[s])
            cur += N_aud_1
            ea = cur
            seq_parts.append(ae_e)
            cur += 1
            aud_spans.append((sa, ea))
        seq_parts.extend([post_tok, loc_tok])
        X = torch.cat(seq_parts, dim=1)
        L = X.shape[1]
        aud_s = aud_spans[0][0]
        aud_e = aud_spans[-1][1]
        post_s = aud_e + 1
        post_e = post_s + Lpost
        loc_s = post_e

        # Key validity mask
        key_valid = torch.ones(B, L, dtype=torch.bool, device=device)
        p_pos = torch.arange(Lpre, device=device).unsqueeze(0)
        key_valid[:, :Lpre] = p_pos < pre_len.unsqueeze(1)
        key_valid[:, vis_s:vis_e] = valid_sec.unsqueeze(-1).expand(B, T, N_p).reshape(B, N_vis)
        aud_valid_1 = valid_sec.unsqueeze(-1).expand(B, T, N_aud_sub_llm).reshape(B, N_aud_1)
        for sa, ea in aud_spans:
            key_valid[:, sa:ea] = aud_valid_1
        key_valid[:, loc_s:] = valid_sec

        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))
        if self.sector_iso and M > 1:
            iso_causal = causal.clone()
            for s1, (sa1, ea1) in enumerate(aud_spans):
                for s2, (sa2, ea2) in enumerate(aud_spans):
                    if s1 != s2:
                        iso_causal[sa1 - 1:ea1 + 1, sa2 - 1:ea2 + 1] = False
            causal_allow = (
                (iso_causal.unsqueeze(0) & key_valid.unsqueeze(1))
                | torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
            ).unsqueeze(1)
        else:
            causal_allow = (causal.unsqueeze(0) & key_valid.unsqueeze(1)) | torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
            causal_allow = causal_allow.unsqueeze(1)  # [B, 1, L, L]
        min_val = torch.finfo(dtype).min

        # Memory index maps for Modal-Block coordinates
        t_off_mem = torch.arange(T, device=device).unsqueeze(1) * n_per_sec_mem_cur
        vis_mem_idx = (t_off_mem + torch.arange(N_p, device=device).unsqueeze(0)).reshape(-1)  # [N_vis]
        aud_mem_idx_s = [
            (t_off_mem + (N_p + s * F_sub + torch.arange(F_sub, device=device)).unsqueeze(0)).reshape(-1)
            for s in range(M)
        ]  # M x [T*5]
        aud_llm_mem_idx_s = [idx.repeat_interleave(self.aud_rep) for idx in aud_mem_idx_s]  # M x [T*25]
        aud_mem_idx_all = (t_off_mem + (N_p + torch.arange(n_aud_mem_cur, device=device)).unsqueeze(0)).reshape(-1)  # [T*M*5]
        same_sec_loc_vis = (torch.arange(T, device=device).unsqueeze(1) == (torch.arange(N_vis, device=device) // N_p).unsqueeze(0)).float()
        same_sec_loc_aud_1 = (torch.arange(T, device=device).unsqueeze(1) == (torch.arange(N_aud_1, device=device) // N_aud_sub_llm).unsqueeze(0)).float()

        if self.iface == "I1":
            B_full = torch.zeros(B, 1, L, L, device=device, dtype=torch.float32)
            B_full[:, 0, vis_s:vis_e, vis_s:vis_e] = B_av[:, vis_mem_idx][:, :, vis_mem_idx]
            for s in range(M):
                sa, ea = aud_spans[s]
                idx_s = aud_llm_mem_idx_s[s]
                B_full[:, 0, sa:ea, vis_s:vis_e] = B_av[:, idx_s][:, :, vis_mem_idx]
                s2_iter = (s,) if (self.sector_iso and M > 1) else range(s + 1)
                for s2 in s2_iter:
                    sb, eb = aud_spans[s2]
                    idx_s2 = aud_llm_mem_idx_s[s2]
                    B_full[:, 0, sa:ea, sb:eb] = B_av[:, idx_s][:, :, idx_s2]
            n_i = causal_allow[:, 0].float().sum(dim=-1).clamp(min=1.0)
            ssmax = (1.0 + self.ssmax_gamma * torch.log(n_i / 128.0).clamp(min=0.0)).clamp(0.5, 3.0)
            B_full_ss = (B_full * ssmax.unsqueeze(1).unsqueeze(-1)).to(dtype)

        if unpadded_pos_ids:
            if self.sector_iso and M > 1:
                pos_mat = torch.empty(B, L, device=device, dtype=torch.long)
                pre_vis_end = vis_e + 1
                pv_pre = torch.clamp(key_valid[:, :pre_vis_end].long().cumsum(dim=1) - 1, min=0)
                pos_mat[:, :pre_vis_end] = pv_pre
                base_blk = pv_pre[:, -1:] + 1
                max_blk = torch.zeros(B, 1, device=device, dtype=torch.long)
                for sa, ea in aud_spans:
                    cs = key_valid[:, sa - 1:ea + 1].long().cumsum(dim=1) - 1
                    pos_mat[:, sa - 1:ea + 1] = base_blk + torch.clamp(cs, min=0)
                    max_blk = torch.maximum(max_blk, cs[:, -1:] + 1)
                tail_start = aud_spans[-1][1] + 1
                cs_tail = torch.clamp(key_valid[:, tail_start:].long().cumsum(dim=1) - 1, min=0)
                pos_mat[:, tail_start:] = base_blk + max_blk + cs_tail
                pos_1d = pos_mat.unsqueeze(0).expand(3, B, L)
            else:
                pos_mat = torch.clamp(key_valid.long().cumsum(dim=1) - 1, min=0)
                pos_1d = pos_mat.unsqueeze(0).expand(3, B, L)
        elif self.sector_iso and M > 1:
            pos_vec = torch.empty(L, device=device, dtype=torch.long)
            pre_vis_end = vis_e + 1  # includes <ve>
            pos_vec[:pre_vis_end] = torch.arange(pre_vis_end, device=device)
            blk_len = N_aud_1 + 2    # <ab> + N_aud_1 + <ae>
            for sa, ea in aud_spans:
                pos_vec[sa - 1:ea + 1] = pre_vis_end + torch.arange(blk_len, device=device)
            tail_start = aud_spans[-1][1] + 1  # post_s
            tail_len = L - tail_start
            pos_vec[tail_start:] = pre_vis_end + blk_len + torch.arange(tail_len, device=device)
            pos_1d = pos_vec.view(1, 1, L).expand(3, B, L)
        else:
            pos_1d = torch.arange(L, device=device).view(1, 1, L).expand(3, B, L)
        position_embeddings = self.text_model.rotary_emb(X, pos_1d)

        if self.iface in ("I2", "I3"):
            cards_vis = mem["z_vis"].reshape(B, N_vis, -1)
            z_aud_m = mem["z_aud"].reshape(B, T, M, F_sub, -1)
            cards_aud_s = [z_aud_m[:, :, s].reshape(B, T * F_sub, -1).repeat_interleave(self.aud_rep, dim=1) for s in range(M)]
        if self.iface == "I2":
            card_res_vis = self.id_card_proj(cards_vis.float()).to(dtype)
            card_res_aud_s = [self.id_card_proj(c.float()).to(dtype) for c in cards_aud_s]
        if self.iface == "I3":
            cards_mem = torch.cat([mem["z_vis"], mem["z_aud"]], dim=2).reshape(B, N_av_mem, -1)
            dk = F.normalize(self.dmem_k(cards_mem.float()), dim=-1)
            dv = self.dmem_v(cards_mem.float())
            c_m_vis = (vis_mem_idx.unsqueeze(1) >= torch.arange(N_av_mem, device=device).unsqueeze(0)).unsqueeze(0)
            c_m_aud_s = [(idx.unsqueeze(1) >= torch.arange(N_av_mem, device=device).unsqueeze(0)).unsqueeze(0) for idx in aud_llm_mem_idx_s]

        # Build request mask over [l_sys : Lpre] excluding trailing \n and right-padding
        R = max(1, Lpre - self.l_sys)
        req_pos = self.l_sys + torch.arange(R, device=device).unsqueeze(0)  # [1, R]
        req_end = (pre_len - 1).clamp(min=self.l_sys + 1).unsqueeze(1)      # [B, 1]
        req_mask = req_pos < req_end                                         # [B, R]

        hidden_states = X
        min_val_t = torch.tensor(min_val, device=device, dtype=dtype)
        base_mask_bf16 = torch.where(causal_allow, torch.zeros((), device=device, dtype=dtype), min_val_t)
        ask_mid_logits = None
        ask_score_out = None
        b_tgt_mem = None
        b_tgt_vis_flat = None
        b_tgt_aud_flat_s = None
        b_tgt_vis = None
        b_tgt_aud_5 = None
        p_ask_5 = None
        p_vis_cue = None

        for li, layer in enumerate(self.text_model.layers):
            if self.iface == "I1":
                lam = self.lam_layer[li].to(dtype)
                bias_l = (lam * B_full_ss) if b_to_attn else torch.zeros_like(B_full_ss)
                if li > self.mid_end and b_tgt_vis_flat is not None:
                    b_loc_vis_term = (self.lam_loc[li] * b_tgt_vis_flat.unsqueeze(1)) if b_to_attn else 0.0
                    loc_vis = (b_loc_vis_term + self.lam_time[li] * same_sec_loc_vis.unsqueeze(0).expand(B, -1, -1)).to(dtype)
                    loc_parts = [
                        torch.zeros(B, T, vis_s, device=device, dtype=dtype),
                        loc_vis,
                    ]
                    prev_e = vis_e
                    for s, (sa, ea) in enumerate(aud_spans):
                        if sa > prev_e:
                            loc_parts.append(torch.zeros(B, T, sa - prev_e, device=device, dtype=dtype))
                        b_loc_aud_term = (self.lam_loc[li] * b_tgt_aud_flat_s[s].unsqueeze(1)) if b_to_attn else 0.0
                        loc_aud_s = (b_loc_aud_term + self.lam_time[li] * same_sec_loc_aud_1.unsqueeze(0).expand(B, -1, -1)).to(dtype)
                        loc_parts.append(loc_aud_s)
                        prev_e = ea
                    if L > prev_e:
                        loc_parts.append(torch.zeros(B, T, L - prev_e, device=device, dtype=dtype))
                    loc_rows = torch.cat(loc_parts, dim=-1)
                    loc_pad = F.pad(loc_rows, (0, 0, loc_s, 0)).unsqueeze(1)
                    bias_l = bias_l + loc_pad
                mask_l = torch.where(causal_allow, bias_l, min_val_t)
            else:
                mask_l = base_mask_bf16

            if self.training and li < self.ckpt_layers:
                hidden_states = checkpoint(
                    self._run_layer, layer, hidden_states, mask_l, pos_1d, position_embeddings,
                    use_reentrant=False,
                )
            else:
                hidden_states = self._run_layer(layer, hidden_states, mask_l, pos_1d, position_embeddings)

            if li == self.mid_end:
                # Step A: Visual cue FIRST (so compositional vis_to_ask can gate audio nodes!)
                h_req = hidden_states[:, self.l_sys:self.l_sys + R].float()  # [B, R, D]
                b_vis_mem = None
                va_term = 0.0
                if self.dual_cue:
                    h_vis_20 = hidden_states[:, vis_s:vis_e].float()  # [B, N_vis, D]
                    sim_v = torch.einsum(
                        "bnd,brd->bnr",
                        F.normalize(h_vis_20, dim=-1, eps=EPS),
                        F.normalize(h_req, dim=-1, eps=EPS),
                    )
                    gv_flat = mem["g_vis_p"].reshape(B, N_vis).clamp(min=0.0)
                    w_gv = gv_flat / gv_flat.sum(dim=1, keepdim=True).clamp(min=1e-4)
                    mu_rv = torch.einsum("bn,bnr->br", w_gv, sim_v).unsqueeze(1)
                    sim_vc = (sim_v - mu_rv).masked_fill(~req_mask.unsqueeze(1), -1e4)
                    z_maxsim_v = sim_vc.max(dim=-1).values  # [B, N_vis]
                    z_res_v = 0.0 if self.no_ask_res else self.vis_ask_head_mid(h_vis_20).squeeze(-1)
                    vis_scale = self.raw_vis_ask_scale.exp().clamp(2.0, 60.0)
                    vis_mask = valid_sec.unsqueeze(-1).expand(B, T, N_p).reshape(B, N_vis)
                    vis_score = (vis_scale * z_maxsim_v + z_res_v + torch.log(gv_flat.clamp(min=1e-4))).masked_fill(
                        ~vis_mask, -1e4
                    )
                    p_vis_cue = F.softmax(vis_score, dim=-1)  # [B, N_vis]
                    B_vis_all = B_av[:, vis_mem_idx, :]  # [B, N_vis, T*(8+M*5)]
                    b_vis_mem = torch.bmm((p_vis_cue - w_gv).unsqueeze(1), B_vis_all).squeeze(1)
                    if self.vis_to_ask:
                        b_va = b_vis_mem[:, aud_mem_idx_all].reshape(B, T, n_aud_mem_cur)
                        ma_va = mem["g_aud"].detach().clamp(min=0.0)
                        den_va = ma_va.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                        mu_va = (b_va * ma_va).sum(dim=(1, 2), keepdim=True) / den_va
                        var_va = ((b_va - mu_va).pow(2) * ma_va).sum(dim=(1, 2), keepdim=True) / den_va
                        sd_va = (var_va + 1e-4).sqrt()
                        gate_va = torch.tanh(var_va.clamp(min=0.0).sqrt() / 0.03)
                        b_va_norm = ((b_va - mu_va) / sd_va).clamp(-3.0, 3.0) * gate_va * ma_va
                        v2a_cap = 0.5 if self.lm_ask_only else 3.0
                        va_term = self.gamma_vis_to_ask.clamp(0.0, v2a_cap) * b_va_norm

                g_flat = mem["g_aud"].reshape(B, T * n_aud_mem_cur).clamp(min=0.0)
                w_g = g_flat / g_flat.sum(dim=1, keepdim=True).clamp(min=1e-4)
                fast_lmask = bool(self.use_lm_ask and self.lm_ask_only and (lm_ask is not None) and (not self.dual_cue))
                if fast_lmask:
                    lm_20, ask_ws_term = self._compute_lm_20_and_ws(lm_ask, ws_5hz, loge_5hz, B, T, M, F_sub)
                    ask_mid_logits = lm_20 + va_term
                else:
                    # Step B: Parameter-free Open-Vocab Centered-MaxSim (+ optional residual) across ALL M*T*5 nodes!
                    h_aud_20_list = [
                        hidden_states[:, sa:ea].reshape(B, T, F_sub, self.aud_rep, self.d_model).float()
                        for (sa, ea) in aud_spans
                    ]
                    h_aud_20 = torch.stack(h_aud_20_list, dim=2).reshape(
                        B, T * n_aud_mem_cur, self.aud_rep, self.d_model
                    )  # [B, T*M*5, 5, D]
                    sim = torch.einsum(
                        "bfjd,brd->bfjr",
                        F.normalize(h_aud_20, dim=-1, eps=EPS),
                        F.normalize(h_req, dim=-1, eps=EPS),
                    )
                    sim_5 = sim.max(dim=2).values  # [B, T*M*5, R]
                    mu_r = torch.einsum("bf,bfr->br", w_g, sim_5).unsqueeze(1)  # [B, 1, R]
                    sim_c = (sim_5 - mu_r).masked_fill(~req_mask.unsqueeze(1), -1e4)
                    z_maxsim = sim_c.max(dim=-1).values.reshape(B, T, n_aud_mem_cur)
                    if self.no_ask_res:
                        z_res = 0.0
                    elif self.query_cond_ask:
                        qa_m = self.ask_q_aud(h_aud_20.mean(dim=2))   # [B, T*F_aud, 256]
                        qr_m = self.ask_q_req(h_req)                  # [B, R, 256]
                        sim_q = torch.einsum("bfd,brd->bfr", qa_m, qr_m) / 16.0
                        mu_rq = torch.einsum("bf,bfr->br", w_g, sim_q).unsqueeze(1)
                        sim_qc = (sim_q - mu_rq).masked_fill(~req_mask.unsqueeze(1), -1e4)
                        z_res = sim_qc.max(dim=-1).values.reshape(B, T, n_aud_mem_cur)
                    else:
                        z_res = self.ask_head_mid(h_aud_20.mean(dim=2)).squeeze(-1).reshape(B, T, n_aud_mem_cur)
                    ask_scale = self.raw_ask_scale.exp().clamp(2.0, 80.0)
                    ask_ws_term = 0.0
                    if self.ws_gate and ws_5hz is not None:
                        ws_5hz_t = ws_5hz.reshape(B, T, n_aud_mem_cur)
                        g_ws = self.gamma_ws_ask.clamp(0.0, 8.0)
                        g_e = self.gamma_e_ask.clamp(0.0, 4.0)
                        le_rel = (loge_5hz - loge_5hz.mean(dim=2, keepdim=True)).clamp(-4.0, 4.0)
                        ask_ws_term = g_ws * torch.log(ws_5hz_t.clamp(min=1e-3)) + g_e * le_rel
                    if self.use_lm_ask and lm_ask is not None:
                        lm_20, _ = self._compute_lm_20_and_ws(lm_ask, ws_5hz, loge_5hz, B, T, M, F_sub)
                        ask_mid_logits = (lm_20 + va_term) if self.lm_ask_only else (lm_20 + ask_scale * z_maxsim + z_res + va_term)
                    else:
                        ask_mid_logits = ask_scale * z_maxsim + z_res + va_term
                if self.deep_mem_bridge and (not self.evidence_only):
                    h_vis_20_d = hidden_states[:, vis_s:vis_e].float()
                    h_vis_20_grid = h_vis_20_d.reshape(B, T, N_p, self.d_model)
                    h_aud_20_d_list = [
                        hidden_states[:, sa:ea].reshape(B, T, F_sub, self.aud_rep, self.d_model).float().mean(dim=3)
                        for (sa, ea) in aud_spans
                    ]
                    h_aud_20_5 = torch.stack(h_aud_20_d_list, dim=2).reshape(B, T, n_aud_mem_cur, self.d_model)

                    v_d = F.normalize(self.deep_v_proj(h_vis_20_grid), dim=-1, eps=EPS)
                    k_d_raw = self.deep_k_proj(h_aud_20_5)
                    ga_d = mem["g_aud"].detach().float().clamp(min=0.0)
                    w_kd = ga_d.unsqueeze(-1)
                    mu_kd = (w_kd * k_d_raw).sum(dim=(1, 2), keepdim=True) / w_kd.sum(dim=(1, 2), keepdim=True).clamp(min=EPS)
                    k_d = F.normalize(k_d_raw - mu_kd, dim=-1, eps=EPS)

                    u_aud_d = F.normalize(dir_5hz.float().reshape(B, T, n_aud_mem_cur, 5)[..., :3], dim=-1, eps=EPS)
                    u_pool_d = F.normalize(self.u_pool.float().to(device), dim=-1, eps=EPS)
                    gv_d = mem["g_vis_p"].detach().float().clamp(min=0.0)
                    cos_dp = torch.einsum("btfd,pd->btfp", u_aud_d, u_pool_d)
                    logits_dp = 25.0 * cos_dp + torch.log(gv_d.unsqueeze(2).clamp(min=1e-4))
                    attn_dp = F.softmax(logits_dp, dim=-1)
                    v_obs_d = F.normalize(torch.einsum("btfp,btpd->btfd", attn_dp, v_d), dim=-1, eps=EPS)
                    w_wr_d = mem["w_write"].detach().float()

                    if M == 1:
                        w_steps_d = w_wr_d.sum(dim=-1).clamp(0.0, 1.0)
                        k_steps_d = F.normalize((w_wr_d.unsqueeze(-1) * k_d).sum(dim=2), dim=-1, eps=EPS)
                        v_steps_d = F.normalize((w_wr_d.unsqueeze(-1) * v_obs_d).sum(dim=2), dim=-1, eps=EPS)
                    else:
                        wm_d = w_wr_d.reshape(B, T, M, F_sub)
                        km_d = k_d.reshape(B, T, M, F_sub, 128)
                        vm_d = v_obs_d.reshape(B, T, M, F_sub, 128)
                        w_steps_d = wm_d.sum(dim=-1).clamp(0.0, 1.0).reshape(B, T * M)
                        k_steps_d = F.normalize((wm_d.unsqueeze(-1) * km_d).sum(dim=3), dim=-1, eps=EPS).reshape(B, T * M, 128)
                        v_steps_d = F.normalize((wm_d.unsqueeze(-1) * vm_d).sum(dim=3), dim=-1, eps=EPS).reshape(B, T * M, 128)

                    gamma_d = F.softplus(self.raw_deep_ridge).clamp(0.05, 10.0)
                    S_d, R_d = self.memory.sherman_morrison_kalman_loop(k_steps_d, v_steps_d, w_steps_d, gamma_d, gamma_d)
                    tau_d = self.raw_deep_tau.exp().clamp(0.02, 1.0)
                    v_d_flat = v_d.reshape(B, T * N_p, 128)
                    k_d_flat = k_d.reshape(B, T * n_aud_mem_cur, 128)
                    r_kv_d = torch.bmm(v_d_flat, R_d.transpose(1, 2))
                    k_fv_d = r_kv_d / torch.sqrt(r_kv_d.norm(dim=-1, keepdim=True).pow(2) + tau_d.pow(2) + EPS)
                    r_vk_d = torch.bmm(k_d_flat, S_d.transpose(1, 2))
                    v_fk_d = r_vk_d / torch.sqrt(r_vk_d.norm(dim=-1, keepdim=True).pow(2) + tau_d.pow(2) + EPS)

                    z_vis_d = torch.cat([k_fv_d, v_d_flat], dim=-1).reshape(B, T, N_p, 256) * gv_d.unsqueeze(-1)
                    z_aud_d = torch.cat([k_d_flat, v_fk_d], dim=-1).reshape(B, T, n_aud_mem_cur, 256) * ga_d.unsqueeze(-1)
                    card_vis_d = F.normalize(self.deep_card_proj(z_vis_d), dim=-1, eps=EPS)
                    card_aud_d = F.normalize(self.deep_card_proj(z_aud_d), dim=-1, eps=EPS)
                    mem = dict(mem)
                    mem["card_vis_deep"] = card_vis_d
                    mem["card_aud_deep"] = card_aud_d

                    cards_d = torch.cat([card_vis_d, card_aud_d], dim=2).reshape(B, N_av_mem, 128)
                    weights_d = torch.cat([gv_d, ga_d], dim=2).reshape(B, N_av_mem)
                    eye_d = torch.eye(N_av_mem, device=device, dtype=torch.float32).unsqueeze(0)
                    sim_d_raw = torch.bmm(cards_d, cards_d.transpose(1, 2)) * (1.0 - eye_d)
                    sim_d_std = self.memory._modality_block_std(
                        sim_d_raw, weights_d, eye_d, T, N_p, n_per_sec_mem_cur, N_av_mem, device, eps_var=1e-4
                    )
                    node_gate_d = weights_d.unsqueeze(2) * weights_d.unsqueeze(1)
                    B_deep = torch.tanh(self.raw_deep_b_scale.clamp(-5.0, 5.0) * sim_d_std * 0.5) * 6.0 * node_gate_d

                    w_mix = 0.5 * torch.tanh(self.raw_deep_b_mix)
                    if zero_b_mem and zero_b_deep:
                        B_av_raw_fused = torch.zeros_like(mem["B_av"])
                    elif zero_b_mem:
                        B_av_raw_fused = w_mix * B_deep
                    elif zero_b_deep:
                        B_av_raw_fused = (1.0 - w_mix.abs()) * mem["B_av"]
                    else:
                        B_av_raw_fused = (1.0 - w_mix.abs()) * mem["B_av"] + w_mix * B_deep
                    if isinstance(b_override, torch.Tensor):
                        B_av = b_override.to(device=device, dtype=torch.float32)
                    elif b_override == "zero":
                        B_av = torch.zeros_like(B_av_raw_fused)
                    elif b_override == "shuffle" and saved_b_perm is not None:
                        B_av = B_av_raw_fused[:, saved_b_perm][:, :, saved_b_perm]
                    elif isinstance(b_override, dict) and b_override.get("mode") == "shuffle_per_item" and saved_b_perm is not None:
                        B_av = B_av_raw_fused.clone()
                        for b_i, (n_val_i, perm_i) in enumerate(saved_b_perm):
                            if perm_i is not None and n_val_i > 1:
                                sub_i = B_av[b_i, :n_val_i, :n_val_i]
                                B_av[b_i, :n_val_i, :n_val_i] = sub_i[perm_i][:, perm_i]
                    else:
                        B_av = B_av_raw_fused

                    if rbc_mode == "strict_prefix_isolation":
                        B_av = B_av.clone()
                        for b_i, td in enumerate(rbc_t_divs):
                            if td is None:
                                continue
                            td_i = int(td)
                            if 0 < td_i < T:
                                cut = td_i * n_per_sec_mem_cur
                                B_av[b_i, cut:, :cut] = 0.0
                                B_av[b_i, :cut, cut:] = 0.0

                    if self.iface == "I1":
                        B_full_u = torch.zeros(B, 1, L, L, device=device, dtype=torch.float32)
                        B_full_u[:, 0, vis_s:vis_e, vis_s:vis_e] = B_av[:, vis_mem_idx][:, :, vis_mem_idx]
                        for s_u in range(M):
                            sa_u, ea_u = aud_spans[s_u]
                            idx_su = aud_llm_mem_idx_s[s_u]
                            B_full_u[:, 0, sa_u:ea_u, vis_s:vis_e] = B_av[:, idx_su][:, :, vis_mem_idx]
                            s2_it = (s_u,) if (self.sector_iso and M > 1) else range(s_u + 1)
                            for s2_u in s2_it:
                                sb_u, eb_u = aud_spans[s2_u]
                                idx_s2u = aud_llm_mem_idx_s[s2_u]
                                B_full_u[:, 0, sa_u:ea_u, sb_u:eb_u] = B_av[:, idx_su][:, :, idx_s2u]
                        B_full_ss = (B_full_u * ssmax.unsqueeze(1).unsqueeze(-1)).to(dtype)

                    if not (self.deep_cue_gate == 1 and self.lm_ask_only):
                        qr_d = F.normalize(self.deep_q_req(h_req), dim=-1, eps=EPS)
                        qa_d = F.normalize(self.deep_q_aud(h_aud_20_5.reshape(B, T * n_aud_mem_cur, self.d_model)), dim=-1, eps=EPS)
                        sim_qa = torch.einsum("bfd,brd->bfr", qa_d, qr_d) * 12.0
                        mu_qa = torch.einsum("bf,bfr->br", w_g, sim_qa).unsqueeze(1)
                        z_q20_aud = (sim_qa - mu_qa).masked_fill(~req_mask.unsqueeze(1), -1e4).max(dim=-1).values.reshape(B, T, n_aud_mem_cur)
                        ask_mid_logits = ask_mid_logits + self.raw_deep_q_aud_w.clamp(-2.0, 4.0) * z_q20_aud

                ask_score = (ask_mid_logits + ask_ws_term + torch.log(mem["g_aud"].clamp(min=1e-4))).masked_fill(
                    ~valid_sec.unsqueeze(-1), -1e4
                )
                ask_score_out = ask_score
                if p_ask_override is not None:
                    p_ask_5 = p_ask_override.to(device=device, dtype=torch.float32).reshape(B, T * n_aud_mem_cur)
                else:
                    p_ask_5 = F.softmax(ask_score.reshape(B, T * n_aud_mem_cur), dim=-1)
                B_aud_all = B_av[:, aud_mem_idx_all, :]  # [B, T*M*5, T*(8+M*5)] (uses B_av AFTER b_override!)
                if rbc_mode == "btgt_bridge_only":
                    B_aud_all = B_aud_all.clone()
                    for b_i, td in enumerate(rbc_t_divs):
                        if td is None:
                            continue
                        td_i = int(td)
                        if 0 < td_i < T:
                            B_aud_all[b_i, td_i * n_aud_mem_cur :, : td_i * n_per_sec_mem_cur] = 0.0
                b_aud_mem = torch.bmm((p_ask_5 - w_g).unsqueeze(1), B_aud_all).squeeze(1)
                if rbc_mode == "strict_prefix_isolation":
                    b_aud_mem = b_aud_mem.clone()
                    for b_i, td in enumerate(rbc_t_divs):
                        if td is None:
                            continue
                        td_i = int(td)
                        if 0 < td_i < T:
                            cut = td_i * n_per_sec_mem_cur
                            cut_a = td_i * n_aud_mem_cur
                            mem_pre, ws_5hz_pre, loge_5hz_pre, vsec_pre = strict_pre_cache[b_i]
                            if p_ask_override is not None:
                                p_ovr_pre = p_ask_override.to(device=device, dtype=torch.float32).reshape(
                                    B, T, n_aud_mem_cur
                                )[b_i, :td_i].reshape(-1)
                                p_ask_pre = p_ovr_pre / p_ovr_pre.sum().clamp(min=1e-6)
                            elif self.use_lm_ask and lm_ask is not None and self.lm_ask_only and not self.vis_to_ask:
                                lm_20_p, ask_ws_p = self._compute_lm_20_and_ws(
                                    lm_ask[b_i : b_i + 1, :, :, :td_i].contiguous(),
                                    ws_5hz_pre,
                                    loge_5hz_pre,
                                    1,
                                    td_i,
                                    M,
                                    F_sub,
                                )
                                ask_sc_p = (
                                    lm_20_p + ask_ws_p + torch.log(mem_pre["g_aud"].clamp(min=1e-4))
                                ).masked_fill(~vsec_pre.unsqueeze(-1), -1e4)
                                p_ask_pre = F.softmax(ask_sc_p.reshape(-1), dim=-1)
                            else:
                                p_ask_pre = F.softmax(ask_score[b_i, :td_i].reshape(-1), dim=-1)
                            g_pre = mem_pre["g_aud"].reshape(-1)
                            w_g_pre = g_pre / g_pre.sum().clamp(min=1e-4)
                            b_aud_mem[b_i, :cut] = torch.matmul(
                                p_ask_pre - w_g_pre,
                                B_av[b_i, aud_mem_idx_all[:cut_a], :cut],
                            )
                if self.dual_cue and b_vis_mem is not None:
                    gamma_v = self.raw_vis_cue_gamma.clamp(0.0, 3.0)
                    b_tgt_mem = b_aud_mem + gamma_v * b_vis_mem
                else:
                    b_tgt_mem = b_aud_mem
                if self.deep_mem_bridge and (not self.evidence_only):
                    gv_flat_d = mem["g_vis_p"].detach().float().reshape(B, N_vis).clamp(min=0.0)
                    w_gv_d = gv_flat_d / gv_flat_d.sum(dim=1, keepdim=True).clamp(min=1e-4)
                    qv_d = F.normalize(self.deep_q_vis(hidden_states[:, vis_s:vis_e].float()), dim=-1, eps=EPS)
                    qr_d = F.normalize(self.deep_q_req(h_req), dim=-1, eps=EPS)
                    sim_qv = torch.einsum("bnd,brd->bnr", qv_d, qr_d) * 12.0
                    mu_qv = torch.einsum("bn,bnr->br", w_gv_d, sim_qv).unsqueeze(1)
                    z_q20_vis = (sim_qv - mu_qv).masked_fill(~req_mask.unsqueeze(1), -1e4).max(dim=-1).values
                    vis_mask_d = valid_sec.unsqueeze(-1).expand(B, T, N_p).reshape(B, N_vis)
                    vis_logits_d = (z_q20_vis + torch.log(gv_flat_d.clamp(min=1e-4))).masked_fill(~vis_mask_d, -1e4)
                    if self.deep_cue_gate >= 1:
                        n_fg_d = gv_flat_d.sum(dim=1, keepdim=True).clamp(min=1.0)
                        sink_col = (torch.log(n_fg_d) + self.deep_vis_sink.clamp(-4.0, 8.0)).expand(B, 1)
                        p_vis_with_sink = F.softmax(torch.cat([vis_logits_d, sink_col], dim=-1), dim=-1)
                        p_vis_deep = p_vis_with_sink[:, :N_vis]
                        vis_mass_d = p_vis_deep.sum(dim=-1, keepdim=True)
                        p_vis_cue = p_vis_deep
                        b_vis_deep_mem = torch.bmm((p_vis_deep - vis_mass_d * w_gv_d).unsqueeze(1), B_av[:, vis_mem_idx, :]).squeeze(1)
                    else:
                        p_vis_deep = F.softmax(vis_logits_d, dim=-1)
                        p_vis_cue = p_vis_deep
                        b_vis_deep_mem = torch.bmm((p_vis_deep - w_gv_d).unsqueeze(1), B_av[:, vis_mem_idx, :]).squeeze(1)
                    if zero_b_deep:
                        b_vis_deep_mem = torch.zeros_like(b_vis_deep_mem)
                    b_tgt_mem = b_tgt_mem + self.raw_deep_q_vis_w.clamp(0.0, 2.5) * b_vis_deep_mem
                b_tgt_vis_flat = b_tgt_mem[:, vis_mem_idx]       # [B, N_vis]
                b_tgt_aud_flat_s = [b_tgt_mem[:, idx] for idx in aud_llm_mem_idx_s]  # M x [B, T*25]
                b_tgt_aud_5 = b_tgt_mem[:, aud_mem_idx_all].reshape(B, T, n_aud_mem_cur)  # [B, T, M*5]
                b_tgt_vis = b_tgt_vis_flat.reshape(B, T, N_p)    # [B, T, 8]
                b_tgt_vis_raw = b_tgt_vis.clone()
                b_tgt_aud_5_raw = b_tgt_aud_5.clone()
                if self.znorm_btgt:
                    mv = mem["g_vis_p"].detach().clamp(min=0.0)
                    den_v = mv.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                    mu_v = (b_tgt_vis * mv).sum(dim=(1, 2), keepdim=True) / den_v
                    var_v = ((b_tgt_vis - mu_v).pow(2) * mv).sum(dim=(1, 2), keepdim=True) / den_v
                    sd_v = (var_v + 1e-4).sqrt()
                    gate_v = torch.tanh(var_v.clamp(min=0.0).sqrt() / 0.03)
                    b_tgt_vis = ((b_tgt_vis - mu_v) / sd_v).clamp(-3.5, 3.5) * self.b_tgt_scale_v.clamp(0.5, 5.0) * gate_v * mv

                    ma = mem["g_aud"].detach().clamp(min=0.0)
                    den_a = ma.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                    mu_a = (b_tgt_aud_5 * ma).sum(dim=(1, 2), keepdim=True) / den_a
                    var_a = ((b_tgt_aud_5 - mu_a).pow(2) * ma).sum(dim=(1, 2), keepdim=True) / den_a
                    sd_a = (var_a + 1e-4).sqrt()
                    gate_a = torch.tanh(var_a.clamp(min=0.0).sqrt() / 0.03)
                    b_tgt_aud_5 = ((b_tgt_aud_5 - mu_a) / sd_a).clamp(-3.5, 3.5) * self.b_tgt_scale_a.clamp(0.5, 5.0) * gate_a * ma

                    if rbc_mode == "strict_prefix_isolation":
                        b_tgt_vis = b_tgt_vis.clone()
                        b_tgt_aud_5 = b_tgt_aud_5.clone()
                        for b_i, td in enumerate(rbc_t_divs):
                            if td is None:
                                continue
                            td_i = int(td)
                            if 0 < td_i < T:
                                mvp = mv[b_i : b_i + 1, :td_i]
                                dvp = mvp.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                                bvp = b_tgt_vis_raw[b_i : b_i + 1, :td_i]
                                muvp = (bvp * mvp).sum(dim=(1, 2), keepdim=True) / dvp
                                vvp = ((bvp - muvp).pow(2) * mvp).sum(dim=(1, 2), keepdim=True) / dvp
                                sdvp = (vvp + 1e-4).sqrt()
                                gvp = torch.tanh(vvp.clamp(min=0.0).sqrt() / 0.03)
                                b_tgt_vis[b_i, :td_i] = (
                                    ((bvp - muvp) / sdvp).clamp(-3.5, 3.5)
                                    * self.b_tgt_scale_v.clamp(0.5, 5.0)
                                    * gvp
                                    * mvp
                                )[0]

                                map_ = ma[b_i : b_i + 1, :td_i]
                                dap = map_.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
                                bap = b_tgt_aud_5_raw[b_i : b_i + 1, :td_i]
                                muap = (bap * map_).sum(dim=(1, 2), keepdim=True) / dap
                                vap = ((bap - muap).pow(2) * map_).sum(dim=(1, 2), keepdim=True) / dap
                                sdap = (vap + 1e-4).sqrt()
                                gap = torch.tanh(vap.clamp(min=0.0).sqrt() / 0.03)
                                b_tgt_aud_5[b_i, :td_i] = (
                                    ((bap - muap) / sdap).clamp(-3.5, 3.5)
                                    * self.b_tgt_scale_a.clamp(0.5, 5.0)
                                    * gap
                                    * map_
                                )[0]

                    b_tgt_vis_flat = b_tgt_vis.reshape(B, N_vis)
                    b_aud_m = b_tgt_aud_5.reshape(B, T, M, F_sub)
                    b_tgt_aud_flat_s = [b_aud_m[:, :, s].reshape(B, T * F_sub).repeat_interleave(self.aud_rep, dim=1) for s in range(M)]

                use_btok = (self.b_to_tokens if b_to_tokens is None else bool(b_to_tokens)) and (not self.evidence_only)
                if self.evidence_only and not (self.use_lm_ask and lm_ask is not None):
                    sc_ev_s1 = torch.log(p_ask_5.reshape(B, T, n_aud_mem_cur).clamp(min=1e-6)) if p_ask_override is not None else ask_score
                    ev_feat_s1, ev_z_s2 = self._build_ev_feat(
                        sc_ev_s1, mem["g_aud"], dir_5hz, valid_sec, self.memory.cos_hfov, M, F_sub,
                        zero_evidence=ev_zero,
                    )
                    ev_res_s1 = self.ev_aud_tok_scale.to(dtype) * self.ev_aud_proj(ev_feat_s1).to(dtype)
                    tok_parts = [hidden_states[:, :vis_e]]
                    prev_e = vis_e
                    for s, (sa, ea) in enumerate(aud_spans):
                        tok_parts.append(hidden_states[:, prev_e:sa])
                        res_a_s = ev_res_s1[:, :, s].reshape(B, T * F_sub, self.d_model).repeat_interleave(self.aud_rep, dim=1)
                        tok_parts.append(hidden_states[:, sa:ea] + res_a_s)
                        prev_e = ea
                    tok_parts.append(hidden_states[:, prev_e:])
                    hidden_states = torch.cat(tok_parts, dim=1)
                elif use_btok and hasattr(self, "btgt_vis_proj") and b_tgt_vis is not None and b_tgt_aud_5 is not None:
                    b_v = b_tgt_vis.float()
                    b_v_rel = b_v - b_v.amax(dim=-1, keepdim=True)
                    gv = mem["g_vis_p"].detach().float()
                    b_v_pos = F.relu(b_v) * gv
                    v_feat = torch.stack([b_v, b_v_rel, gv, b_v_pos], dim=-1).reshape(B, N_vis, 4)
                    res_v = self.btgt_vis_tok_scale.to(dtype) * self.btgt_vis_proj(v_feat).to(dtype)

                    b_a = b_tgt_aud_5.float().reshape(B, T, M, F_sub)
                    b_a_rel = b_a - b_tgt_aud_5.float().amax(dim=-1, keepdim=True).unsqueeze(-1)
                    ga = mem["g_aud"].detach().float().reshape(B, T, M, F_sub)
                    in_fov_a = torch.sigmoid((dir_5hz.reshape(B, T, M, F_sub, 5)[..., 0].float() - self.memory.cos_hfov) * 12.0)
                    b_a_pos = F.relu(b_a) * ga
                    a_feat = torch.stack([b_a, b_a_rel, ga, in_fov_a, b_a_pos], dim=-1)
                    res_a_5 = self.btgt_aud_tok_scale.to(dtype) * self.btgt_aud_proj(a_feat).to(dtype)

                    tok_parts = [hidden_states[:, :vis_s], hidden_states[:, vis_s:vis_e] + res_v]
                    prev_e = vis_e
                    for s, (sa, ea) in enumerate(aud_spans):
                        tok_parts.append(hidden_states[:, prev_e:sa])
                        res_a_s = res_a_5[:, :, s].reshape(B, T * F_sub, self.d_model).repeat_interleave(self.aud_rep, dim=1)
                        tok_parts.append(hidden_states[:, sa:ea] + res_a_s)
                        prev_e = ea
                    tok_parts.append(hidden_states[:, prev_e:])
                    hidden_states = torch.cat(tok_parts, dim=1)

            if self.iface == "I2" and self.mid_start <= li <= self.mid_end:
                v_part = hidden_states[:, vis_s:vis_e] + self.id_b[li].to(dtype) * card_res_vis + self.id_a[li].to(dtype) * vis_flat
                parts = [hidden_states[:, :vis_s], v_part]
                prev_e = vis_e
                for s, (sa, ea) in enumerate(aud_spans):
                    parts.append(hidden_states[:, prev_e:sa])
                    a_part = hidden_states[:, sa:ea] + self.id_b[li].to(dtype) * card_res_aud_s[s] + self.id_a[li].to(dtype) * aud_sec_flats[s]
                    parts.append(a_part)
                    prev_e = ea
                parts.append(hidden_states[:, prev_e:])
                hidden_states = torch.cat(parts, dim=1)
            elif self.iface == "I3" and self.mid_start <= li <= self.mid_end:
                idx_m = li - self.mid_start
                g_m = self.dmem_g[idx_m].to(dtype)
                qv = F.normalize(self.dmem_q[idx_m](hidden_states[:, vis_s:vis_e].float()), dim=-1)
                sv = (torch.bmm(qv, dk.transpose(1, 2)) * 8.0).masked_fill(~c_m_vis, -1e4)
                ctx_v = self.dmem_o[idx_m](torch.bmm(F.softmax(sv, dim=-1), dv)).to(dtype)
                parts = [hidden_states[:, :vis_s], hidden_states[:, vis_s:vis_e] + g_m * ctx_v]
                prev_e = vis_e
                for s, (sa, ea) in enumerate(aud_spans):
                    parts.append(hidden_states[:, prev_e:sa])
                    qa = F.normalize(self.dmem_q[idx_m](hidden_states[:, sa:ea].float()), dim=-1)
                    sa_mat = (torch.bmm(qa, dk.transpose(1, 2)) * 8.0).masked_fill(~c_m_aud_s[s], -1e4)
                    ctx_a = self.dmem_o[idx_m](torch.bmm(F.softmax(sa_mat, dim=-1), dv)).to(dtype)
                    parts.append(hidden_states[:, sa:ea] + g_m * ctx_a)
                    prev_e = ea
                parts.append(hidden_states[:, prev_e:])
                hidden_states = torch.cat(parts, dim=1)

        hidden_states = self.text_model.norm(hidden_states)

        h_loc = hidden_states[:, loc_s:]  # [B, T, D]
        h_loc_raw = h_loc.detach() if return_h_loc else None
        if h_loc_override is not None:
            h_loc = h_loc_override.to(device=device, dtype=h_loc.dtype).expand_as(h_loc)
        h_vis_llm = hidden_states[:, vis_s:vis_e].reshape(B, T, N_p, self.d_model)
        h_aud_llm_list = [hidden_states[:, sa:ea].reshape(B, T, N_aud_sub_llm, self.d_model) for (sa, ea) in aud_spans]

        h_aud_5 = torch.stack(
            [h.reshape(B, T, F_sub, self.aud_rep, self.d_model).mean(dim=3) for h in h_aud_llm_list],
            dim=2,
        ).reshape(B, T, n_aud_mem_cur, self.d_model)
        u_aud_5 = dir_5hz.reshape(B, T, n_aud_mem_cur, 5)[..., :3]
        ask_logits = self.ask_head(torch.stack(h_aud_llm_list, dim=2).mean(dim=(2, 3)).float()).squeeze(-1)
        state_bias = None
        if self.b_state_head_en and self.iface == "I1" and b_to_head and b_tgt_vis is not None and b_tgt_aud_5 is not None:
            b_v_f = b_tgt_vis.float()
            b_a_f = b_tgt_aud_5.float()
            gv_f = mem["g_vis_p"].detach().float()
            ga_f = mem["g_aud"].detach().float()
            in_fov_a = torch.sigmoid((u_aud_5[..., 0].float() - self.memory.cos_hfov) * 12.0)
            off_a = 1.0 - in_fov_a
            v_pk = b_v_f.amax(dim=-1)
            a_off_pk = (b_a_f * off_a).amax(dim=-1)
            s_feat = torch.stack([
                v_pk,
                F.relu(b_v_f).sum(dim=-1).clamp(max=10.0) / 4.0,
                gv_f.amax(dim=-1),
                a_off_pk,
                (F.relu(b_a_f) * off_a).sum(dim=-1).clamp(max=10.0) / 4.0,
                (ga_f * off_a).amax(dim=-1),
                (b_a_f * in_fov_a).amax(dim=-1),
                v_pk - a_off_pk,
            ], dim=-1)
            state_bias = self.b_state_head(s_feat)
        clip_pres_logit = None
        if self.use_lm_ask and lm_ask is not None:
            lm_f = lm_ask[:, :, :, :T].float()
            ch0 = lm_f[:, 0]
            ch1 = lm_f[:, 1]
            v_m = valid_sec.unsqueeze(1).expand(B, M, T)
            vf_sum = v_m.float().sum(dim=(1, 2)).clamp(min=1.0)
            max0 = ch0.masked_fill(~v_m, -1e4).amax(dim=(1, 2))
            mean0 = (ch0 * v_m.float()).sum(dim=(1, 2)) / vf_sum
            max1 = ch1.masked_fill(~v_m, -1e4).amax(dim=(1, 2))
            mean1 = (ch1 * v_m.float()).sum(dim=(1, 2)) / vf_sum
            if self.hier_abs_head >= 3:
                if ws_mt is not None:
                    lws = 3.0 * torch.log(ws_mt.clamp(min=1e-3))
                    max_ws0 = (ch0 + lws).masked_fill(~v_m, -1e4).amax(dim=(1, 2))
                    max_ws1 = (ch1 + lws).masked_fill(~v_m, -1e4).amax(dim=(1, 2))
                else:
                    max_ws0 = max0
                    max_ws1 = max1
                hl_f = h_loc.float()
                v_t = valid_sec.float().unsqueeze(-1)
                hl_mean = (hl_f * v_t).sum(dim=1) / v_t.sum(dim=1).clamp(min=1.0)
                hl_max = hl_f.masked_fill(~valid_sec.unsqueeze(-1), -1e4).amax(dim=1)
                hl_feat = self.clip_pres_hloc(torch.cat([hl_mean, hl_max], dim=-1))
                gv_f = mem["g_vis_p"].detach().float()
                gv_m = valid_sec.unsqueeze(-1).expand_as(gv_f)
                gv_max = gv_f.masked_fill(~gv_m, 0.0).amax(dim=(1, 2))
                gv_mean = (gv_f * gv_m.float()).sum(dim=(1, 2)) / gv_m.float().sum(dim=(1, 2)).clamp(min=1.0)
                if self.evidence_only and ev_z_s2 is not None:
                    btv_max = torch.zeros(B, device=h_loc.device)
                    ga_m = valid_sec.unsqueeze(-1).expand_as(ev_z_s2)
                    bta_max = ev_z_s2.detach().float().masked_fill(~ga_m, -10.0).amax(dim=(1, 2))
                else:
                    btv_max = (b_tgt_vis.detach().float().masked_fill(~gv_m, -10.0).amax(dim=(1, 2))
                               if b_tgt_vis is not None else torch.zeros(B, device=h_loc.device))
                    if b_tgt_aud_5 is not None:
                        ga_m = valid_sec.unsqueeze(-1).expand_as(b_tgt_aud_5)
                        bta_max = b_tgt_aud_5.detach().float().masked_fill(~ga_m, -10.0).amax(dim=(1, 2))
                    else:
                        bta_max = torch.zeros(B, device=h_loc.device)
                scal_10 = self.clip_pres_scal_ln(torch.stack([
                    max0, mean0, max1, mean1, max_ws0, max_ws1, gv_max, gv_mean, btv_max, bta_max
                ], dim=-1))
                clip_pres_logit = self.clip_pres_head(torch.cat([hl_feat, scal_10], dim=-1)).squeeze(-1)  # [B]
            elif self.hier_abs_head:
                if ws_mt is not None:
                    lws = 3.0 * torch.log(ws_mt.clamp(min=1e-3))
                    max_ws0 = (ch0 + lws).masked_fill(~v_m, -1e4).amax(dim=(1, 2))
                    max_ws1 = (ch1 + lws).masked_fill(~v_m, -1e4).amax(dim=(1, 2))
                else:
                    max_ws0 = max0
                    max_ws1 = max1
                pres_feat = torch.stack([max0, mean0, max1, mean1, max_ws0, max_ws1], dim=-1)
                clip_pres_logit = self.clip_pres_head(pres_feat).squeeze(-1)  # [B]
            else:
                abs_feat = torch.stack([max0, mean0, max1, mean1], dim=-1)
                abs_shift = F.pad(self.lm_abs_head(abs_feat).unsqueeze(-1), (2, 0))  # [B, 1, 3]
                state_bias = abs_shift if state_bias is None else (state_bias + abs_shift)
        ws_5hz_head = ws_5hz.reshape(B, T, n_aud_mem_cur) if (self.foa_spec_head and ws_5hz is not None) else None
        extra_hd = {"return_branch_diag": True} if (return_branch_diag and hasattr(self.traj_head, "aud_ptr_q")) else {}
        head_out = self.traj_head(
            h_loc, h_vis_llm, self.u_pool,
            b_tgt_vis=(b_tgt_vis if (self.iface == "I1" and b_to_head) else None),
            h_aud_5=h_aud_5,
            u_aud_5=u_aud_5,
            g_aud=mem["g_aud"],
            b_tgt_aud_5=(b_tgt_aud_5 if (self.iface == "I1" and b_to_head) else None),
            g_vis_p=(mem["g_vis_p"] if self.fg_vis_ptr else None),
            state_bias=state_bias,
            zero_qk=zero_qk,
            ws_5hz=ws_5hz_head,
            foa_spec=foa_spec,
            **extra_hd,
        )
        if clip_pres_logit is not None:
            if self.hier_abs_head >= 2:
                head_out["frame_state_logits"] = head_out["state_logits"]
                if self.hier_abs_head >= 3:
                    head_out["clip_pres_w_mult"] = 2.0
                p_pres = torch.sigmoid(clip_pres_logit.detach().float()).view(B, 1)
            else:
                p_pres = torch.sigmoid(clip_pres_logit.float()).view(B, 1)
            p_st = F.softmax(head_out["state_logits"].float(), dim=-1)
            p_final = torch.stack([
                p_pres * p_st[..., 0],
                p_pres * p_st[..., 1],
                (1.0 - p_pres) + p_pres * p_st[..., 2],
            ], dim=-1).clamp(min=1e-6)
            head_out["state_logits"] = torch.log(p_final)
        out_dict = {
            "head": head_out,
            "ask_logits": ask_logits,
            "ask_mid_logits": ask_mid_logits,
            "ask_score": ask_score_out,
            "p_ask_5": p_ask_5,
            "p_vis_cue": p_vis_cue,
            "b_tgt_mem": b_tgt_mem,
            "b_tgt_vis": b_tgt_vis,
            "b_tgt_aud_5": b_tgt_aud_5,
            "clip_pres_logit": clip_pres_logit,
            "mem": mem,
        }
        if return_h_loc:
            out_dict["h_loc"] = h_loc_raw
        if return_branch_diag:
            out_dict["ws_5hz"] = ws_5hz.reshape(B, T, n_aud_mem_cur) if ws_5hz is not None else None
            out_dict["foa_spec"] = foa_spec
            out_dict["g_aud"] = mem["g_aud"]
        if readback_cut_cfg is not None and readback_cut_cfg.get("return_b_av_used"):
            out_dict["B_av_used"] = B_av
        return out_dict


def _supcon_loss(ids_1d: torch.Tensor, feats_2d: torch.Tensor, temp: torch.Tensor):
    pm = ids_1d >= 0
    if pm.sum() < 4:
        return None
    ids_s = ids_1d[pm]
    cs_s = feats_2d[pm]
    if ids_s.unique().numel() < 2:
        return None
    if len(ids_s) > 128:
        sel = torch.randperm(len(ids_s), device=ids_s.device)[:128]
        ids_s = ids_s[sel]
        cs_s = cs_s[sel]
    sim = (cs_s @ cs_s.T) * temp
    eye = torch.eye(len(ids_s), dtype=torch.bool, device=ids_s.device)
    same = (ids_s.unsqueeze(0) == ids_s.unsqueeze(1)) & (~eye)
    has_pos = same.any(dim=1)
    if not has_pos.any():
        return None
    sim = sim.masked_fill(eye, -1e4)
    log_p = F.log_softmax(sim, dim=-1)
    pos_lp = (log_p * same.float()).sum(dim=-1) / same.float().sum(dim=-1).clamp(min=1.0)
    return -pos_lp[has_pos].mean()


def compute_loss(out: dict, batch: dict, lambda_bind: float = 0.4, full_horizon_id: bool = False,
                 pure_voice_loss: bool = False, abs_state_w: float = 1.0,
                 lambda_cf: float = 0.0, off_state_w: float = 2.5,
                 cf_mode: str = "legacy", lambda_aud_ptr: float = 0.0):
    head = out["head"]
    mem = out["mem"]

    az_gt = batch["az_gt"]
    el_gt = batch["el_gt"]
    state_gt = batch["state_gt"]
    valid_sec = batch["valid_sec"]
    is_target = batch["is_target"]

    # 1. Trajectory loss
    if head.get("frame_state_logits") is not None:
        pres_valid = valid_sec & is_target
        if pres_valid.any():
            st_logits = head["frame_state_logits"]
            st_w = torch.tensor([1.0, float(off_state_w), 1.0], device=az_gt.device)
            loss_state = (F.cross_entropy(st_logits.reshape(-1, 3), state_gt.reshape(-1), weight=st_w, reduction="none")
                          .reshape(state_gt.shape) * pres_valid.float()).sum() / pres_valid.float().sum().clamp(min=1.0)
        else:
            loss_state = torch.zeros((), device=az_gt.device)
    else:
        st_logits = head["state_logits"]
        st_w = torch.tensor([1.0, max(3.0, float(off_state_w)), float(abs_state_w)], device=az_gt.device)
        loss_state = (F.cross_entropy(st_logits.reshape(-1, 3), state_gt.reshape(-1), weight=st_w, reduction="none")
                      .reshape(state_gt.shape) * valid_sec.float()).sum() / valid_sec.float().sum().clamp(min=1.0)

    active = valid_sec & (state_gt < 2) & is_target
    if active.any():
        p_tgt = circular_gaussian_target(az_gt, n_bins=72, sigma_deg=7.5)
        kl = F.kl_div(head["az_logp"], p_tgt, reduction="none").sum(dim=-1)
        sec_w = torch.where(state_gt == 1, 1.5, 1.0) * active.float()
        loss_az = (kl * sec_w).sum() / sec_w.sum().clamp(min=1.0)
        loss_el = (F.smooth_l1_loss(head["el_pred"], el_gt.float(), reduction="none") * sec_w).sum() / sec_w.sum().clamp(min=1.0)

        loss_vmf = torch.zeros((), device=az_gt.device)
        if "mu_vmf" in head:
            u_gt = az_el_to_unit(az_gt.float(), el_gt.float())
            nll = vmf_nll(head["mu_vmf"], head["kappa_vmf"], u_gt)
            loss_vmf = (nll * sec_w).sum() / sec_w.sum().clamp(min=1.0) * 0.2
            in_m = active & (state_gt == 0)
            off_m = active & (state_gt == 1)
            loss_aux = torch.zeros((), device=az_gt.device)
            if in_m.any():
                loss_aux = loss_aux + (F.kl_div(head["p_vis"].clamp(min=1e-7).log(), p_tgt, reduction="none").sum(-1) * in_m.float()).sum() / in_m.float().sum()
            if off_m.any():
                loss_aux = loss_aux + (F.kl_div(head["p_aud"].clamp(min=1e-7).log(), p_tgt, reduction="none").sum(-1) * off_m.float()).sum() / off_m.float().sum()
            loss_vmf = loss_vmf + 0.3 * loss_aux
    else:
        loss_az = loss_el = loss_vmf = torch.zeros((), device=az_gt.device)

    # Exact MIL distribution loss on p_ask_5 (ZERO late-only BCE shortcut!) + auxiliary Layer-28 L_ask
    loss_ask = torch.zeros((), device=az_gt.device)
    loss_ask_mid = torch.zeros((), device=az_gt.device)
    if "asked_sec" in batch:
        if "ask_logits" in out:
            pos_w = torch.tensor(5.0, device=az_gt.device)
            la = F.binary_cross_entropy_with_logits(out["ask_logits"], batch["asked_sec"].float(), pos_weight=pos_w, reduction="none")
            loss_ask = (la * valid_sec.float()).sum() / valid_sec.float().sum().clamp(min=1.0)
        if out.get("p_ask_5") is not None:
            pa = out["p_ask_5"]  # [B, T*F_aud]
            B_sz, T_sz = batch["asked_sec"].shape
            if batch.get("asked_aud_mask") is not None:
                asked_5 = batch["asked_aud_mask"].float().reshape(B_sz, -1)
            else:
                f_aud = pa.shape[1] // T_sz
                asked_5 = batch["asked_sec"].float().unsqueeze(-1).expand(B_sz, T_sz, f_aud).reshape(B_sz, T_sz * f_aud)
            has_asked = asked_5.sum(dim=-1) > 0.5
            if has_asked.any():
                mass = (pa[has_asked] * asked_5[has_asked]).sum(dim=-1).clamp(min=1e-6)
                loss_ask_mid = (-torch.log(mass)).mean()

    # v2.4: Weak MIL visual-cue loss on p_vis_cue (when dual_cue=True)
    loss_vis_mid = torch.zeros((), device=az_gt.device)
    if out.get("p_vis_cue") is not None and "id_vis_pool" in batch and "target_p" in batch:
        pv = out["p_vis_cue"]  # [B, N_vis]
        vm_terms = []
        for b_i in range(pv.shape[0]):
            if not is_target[b_i].any():
                continue
            tp_i = int(batch["target_p"][b_i].item())
            tgt_mask = batch["id_vis_pool"][b_i].reshape(-1) == tp_i
            if tgt_mask.any():
                mass = pv[b_i][tgt_mask].sum().clamp(min=1e-6)
                vm_terms.append(-torch.log(mass))
        if vm_terms:
            loss_vis_mid = torch.stack(vm_terms).mean()

    # N-agnostic multi-person on-screen identity CE loss L_id
    loss_id = torch.zeros((), device=az_gt.device)
    if "az_all_pad" in batch and "vis_all_pad" in batch:
        az_all_p = batch["az_all_pad"].float()
        vis_all_p = batch["vis_all_pad"].bool()
        n_ppl = batch["n_people"]
        tgt_p = batch["target_p"]
        cut_s = batch["cut_sec"]
        az_lp = head["az_logp"].float()
        B_sz, T_sz, _ = az_lp.shape
        centers = torch.linspace(-math.pi, math.pi, 73, device=az_gt.device)[:-1] + math.pi / 72.0
        id_terms = []
        min_sep = math.radians(15.0)
        for b_i in range(B_sz):
            N_i = int(n_ppl[b_i].item())
            tp_i = int(tgt_p[b_i].item())
            if full_horizon_id:
                if N_i < 2 or not is_target[b_i].any():
                    continue
                ts = torch.nonzero(valid_sec[b_i] & is_target[b_i] & (state_gt[b_i] < 2), as_tuple=False).squeeze(-1)
                if ts.numel() == 0:
                    continue
                per_t = []
                for t_val in ts.tolist():
                    a_t = az_all_p[b_i, :N_i, t_val]  # [N_i]
                    a_tgt = a_t[tp_i]
                    sep = torch.atan2(torch.sin(a_t - a_tgt), torch.cos(a_t - a_tgt)).abs()
                    keep = [tp_i] + [p for p in range(N_i) if p != tp_i and float(sep[p].item()) > min_sep]
                    if len(keep) < 2:
                        continue
                    a_k = a_t[keep]
                    diff = torch.atan2(torch.sin(a_k.unsqueeze(-1) - centers), torch.cos(a_k.unsqueeze(-1) - centers)).abs()
                    b_idx = diff.argmin(dim=-1)  # [len(keep)]
                    lp_vec = az_lp[b_i, t_val, b_idx]
                    lbl = torch.zeros(1, dtype=torch.long, device=az_gt.device)
                    per_t.append(F.cross_entropy(2.0 * lp_vec.unsqueeze(0), lbl))
                if per_t:
                    id_terms.append(torch.stack(per_t).mean())
            else:
                on_end = min(int(cut_s[b_i].item()), T_sz)
                if N_i < 2 or on_end <= 0:
                    continue
                vis_ok = valid_sec[b_i, :on_end] & vis_all_p[b_i, :N_i, :on_end].all(dim=0)
                ts = torch.nonzero(vis_ok, as_tuple=False).squeeze(-1)
                if ts.numel() == 0:
                    continue
                a_p = az_all_p[b_i, :N_i, ts]  # [N_i, K]
                diff = torch.atan2(torch.sin(a_p.unsqueeze(-1) - centers), torch.cos(a_p.unsqueeze(-1) - centers)).abs()
                b_idx = diff.argmin(dim=-1).T  # [K, N_i]
                lp_k = az_lp[b_i, ts].gather(1, b_idx)  # [K, N_i]
                lbl = torch.full((lp_k.shape[0],), tp_i, dtype=torch.long, device=az_gt.device)
                id_terms.append(F.cross_entropy(2.0 * lp_k, lbl))
        if id_terms:
            loss_id = torch.stack(id_terms).mean()

    # v2.6: Within-reply sector contrastive loss (removes reply-timing shortcut!)
    loss_ask_sec = torch.zeros((), device=az_gt.device)
    if out.get("ask_score") is not None and batch.get("asked_aud_mask") is not None and "asked_sec" in batch:
        ask_sc = out["ask_score"].float()               # [B, T, F_aud]
        ask_m = batch["asked_aud_mask"].float()         # [B, T, F_aud]
        ask_s = batch["asked_sec"].float()              # [B, T]
        sec_terms = []
        for b_i in range(ask_sc.shape[0]):
            ts = torch.nonzero((ask_s[b_i] > 0.5) & (ask_m[b_i].sum(dim=-1) > 0.5), as_tuple=False).squeeze(-1)
            if ts.numel() == 0:
                continue
            p_st = F.softmax(ask_sc[b_i, ts], dim=-1)
            mass_st = (p_st * ask_m[b_i, ts]).sum(dim=-1).clamp(min=1e-6)
            sec_terms.append((-torch.log(mass_st)).mean())
        if sec_terms:
            loss_ask_sec = torch.stack(sec_terms).mean()

    loss_clip_pres = torch.zeros((), device=az_gt.device)
    clip_pres_w = 0.5
    if out.get("clip_pres_logit") is not None:
        y_pres = is_target.any(dim=1).float()
        if head.get("frame_state_logits") is not None:
            abs_mult = float(head.get("clip_pres_w_mult", 1.0))
            w_clip = torch.where(y_pres < 0.5, float(abs_state_w) * abs_mult, 1.0)
            loss_clip_pres = (F.binary_cross_entropy_with_logits(out["clip_pres_logit"].float(), y_pres, reduction="none") * w_clip).mean()
            clip_pres_w = 1.0
        else:
            loss_clip_pres = F.binary_cross_entropy_with_logits(out["clip_pres_logit"].float(), y_pres)

    loss_traj = loss_az + 0.5 * loss_state + 0.5 * loss_el + loss_vmf + 1.0 * loss_ask_mid + 1.0 * loss_ask_sec + 0.5 * loss_vis_mid + 0.2 * loss_ask + 0.5 * loss_id + clip_pres_w * loss_clip_pres

    # 2. Properly normalized frontend binding loss L_bind + explicit cross-modal Aud->Vis InfoNCE
    loss_bind = torch.zeros((), device=az_gt.device)
    if lambda_bind > 0.0:
        if "fg_pool_gt" in batch:
            fg_gt = batch["fg_pool_gt"].float()
            fg_pred = mem["g_vis_p"]
            loss_fg = F.binary_cross_entropy(fg_pred.clamp(1e-5, 1 - 1e-5), fg_gt.clamp(0, 1), reduction="none")
            m_fg = valid_sec.unsqueeze(-1).float()
            loss_bind = loss_bind + (loss_fg * m_fg).sum() / (m_fg.sum() * fg_pred.shape[-1]).clamp(min=1.0)

        if "vad_gt" in batch:
            vad_gt = batch["vad_gt"].float()
            m_v = valid_sec.unsqueeze(-1).float()
            lv = F.binary_cross_entropy_with_logits(mem["vad_logits"], vad_gt, reduction="none")
            loss_bind = loss_bind + (lv * m_v).sum() / (m_v.sum() * vad_gt.shape[-1]).clamp(min=1.0)

        id_vis = batch["id_vis_pool"]
        id_aud = batch["id_aud_5hz"]
        cv = mem["card_vis"]
        ca = mem["card_aud"]
        temp = mem["temp"]
        nce_terms = []
        xmod_terms = []
        spk_terms = []
        spk1_terms = []
        reid_terms = []
        k1_u = mem.get("k1_unit")
        for b in range(cv.shape[0]):
            iv_b = id_vis[b].reshape(-1); ia_b = id_aud[b].reshape(-1)
            cv_b = cv[b].reshape(-1, cv.shape[-1]); ca_b = ca[b].reshape(-1, ca.shape[-1])
            # Combined symmetric InfoNCE
            ids = torch.cat([iv_b, ia_b], dim=0)
            cs = torch.cat([cv_b, ca_b], dim=0)
            t_nce = _supcon_loss(ids, cs, temp)
            if t_nce is not None:
                nce_terms.append(t_nce)
            if pure_voice_loss and "k_unit" in mem and "v_pool" in mem:
                ku_b = mem["k_unit"][b].reshape(-1, mem["k_unit"].shape[-1])
                vp_b = mem["v_pool"][b].reshape(-1, mem["v_pool"].shape[-1])
                t_spk = _supcon_loss(ia_b, ku_b, temp)
                if t_spk is not None:
                    spk_terms.append(t_spk)
                if k1_u is not None:
                    ia_s = id_aud[b].reshape(k1_u.shape[1], k1_u.shape[2], -1)
                    valid_a = ia_s >= 0
                    has_a = valid_a.any(dim=-1)
                    mx_a = ia_s.masked_fill(~valid_a, -1).amax(dim=-1)
                    mn_a = ia_s.masked_fill(~valid_a, 999999).amin(dim=-1)
                    ia1_b = torch.where(has_a & (mx_a == mn_a), mx_a, torch.full_like(mx_a, -1)).reshape(-1)
                    t_spk1 = _supcon_loss(ia1_b, k1_u[b].reshape(-1, k1_u.shape[-1]), temp)
                    if t_spk1 is not None:
                        spk1_terms.append(t_spk1)
                t_reid = _supcon_loss(iv_b, vp_b, temp)
                if t_reid is not None:
                    reid_terms.append(t_reid)
            # Explicit cross-modal Aud->Vis InfoNCE
            mv = iv_b >= 0; ma = ia_b >= 0
            if mv.sum() >= 2 and ma.sum() >= 2:
                iv_m = iv_b[mv]; cv_m = cv_b[mv]
                ia_m = ia_b[ma]; ca_m = ca_b[ma]
                if len(iv_m) > 128:
                    sv = torch.randperm(len(iv_m), device=iv_m.device)[:128]
                    iv_m = iv_m[sv]; cv_m = cv_m[sv]
                if len(ia_m) > 128:
                    sa = torch.randperm(len(ia_m), device=ia_m.device)[:128]
                    ia_m = ia_m[sa]; ca_m = ca_m[sa]
                same_av = (ia_m.unsqueeze(1) == iv_m.unsqueeze(0))
                has_both = same_av.any(dim=1) & (~same_av).any(dim=1)
                if has_both.any():
                    sim_av = (ca_m[has_both] @ cv_m.T) * temp
                    sm_h = same_av[has_both].float()
                    lp_av = F.log_softmax(sim_av, dim=-1)
                    xmod_terms.append(-((lp_av * sm_h).sum(dim=-1) / sm_h.sum(dim=-1).clamp(min=1.0)).mean())
        if nce_terms:
            loss_bind = loss_bind + torch.stack(nce_terms).mean()
        if xmod_terms:
            loss_bind = loss_bind + 0.5 * torch.stack(xmod_terms).mean()
        if spk1_terms:
            loss_bind = loss_bind + 0.5 * torch.stack(spk1_terms).mean()
        if spk_terms:
            loss_bind = loss_bind + (0.25 if spk1_terms else 0.5) * torch.stack(spk_terms).mean()
        if reid_terms:
            loss_bind = loss_bind + 0.5 * torch.stack(reid_terms).mean()
        if "card_vis_deep" in mem and "card_aud_deep" in mem:
            cv_d = mem["card_vis_deep"]
            ca_d = mem["card_aud_deep"]
            d_nce_terms = []
            d_xmod_terms = []
            for b in range(cv_d.shape[0]):
                iv_b = id_vis[b].reshape(-1); ia_b = id_aud[b].reshape(-1)
                cv_b = cv_d[b].reshape(-1, cv_d.shape[-1]); ca_b = ca_d[b].reshape(-1, ca_d.shape[-1])
                t_d_nce = _supcon_loss(torch.cat([iv_b, ia_b], dim=0), torch.cat([cv_b, ca_b], dim=0), temp)
                if t_d_nce is not None:
                    d_nce_terms.append(t_d_nce)
                mv = iv_b >= 0; ma = ia_b >= 0
                if mv.sum() >= 2 and ma.sum() >= 2:
                    iv_m = iv_b[mv]; cv_m = cv_b[mv]
                    ia_m = ia_b[ma]; ca_m = ca_b[ma]
                    if len(iv_m) > 128:
                        sv = torch.randperm(len(iv_m), device=iv_m.device)[:128]
                        iv_m = iv_m[sv]; cv_m = cv_m[sv]
                    if len(ia_m) > 128:
                        sa = torch.randperm(len(ia_m), device=ia_m.device)[:128]
                        ia_m = ia_m[sa]; ca_m = ca_m[sa]
                    same_av = (ia_m.unsqueeze(1) == iv_m.unsqueeze(0))
                    has_both = same_av.any(dim=1) & (~same_av).any(dim=1)
                    if has_both.any():
                        sim_av = (ca_m[has_both] @ cv_m.T) * temp
                        sm_h = same_av[has_both].float()
                        lp_av = F.log_softmax(sim_av, dim=-1)
                        d_xmod_terms.append(-((lp_av * sm_h).sum(dim=-1) / sm_h.sum(dim=-1).clamp(min=1.0)).mean())
            deep_b_loss = torch.zeros((), device=az_gt.device)
            if d_nce_terms:
                deep_b_loss = deep_b_loss + torch.stack(d_nce_terms).mean()
            if d_xmod_terms:
                deep_b_loss = deep_b_loss + 0.5 * torch.stack(d_xmod_terms).mean()
            loss_bind = loss_bind + 0.5 * deep_b_loss

    # Counterfactual Retrospective Loss L_CF on verified shared prefix U
    loss_cf = torch.zeros((), device=az_gt.device)
    cf_diag = {"cf_pairs": 0.0, "cf_secs": 0.0, "cf_dswap": 0.0, "cf_c": 0.0, "cf_r": 0.0}
    if float(lambda_cf) > 0.0 and cf_mode == "strict_u" and "az_all_pad" in batch and "h_vis_fine" in batch:
        meta_list = batch.get("meta")
        if meta_list is not None:
            az_all_p = batch["az_all_pad"].float()
            n_ppl = batch["n_people"]
            tgt_p = batch["target_p"]
            az_lp = head["az_logp"].float()
            p_az = torch.exp(az_lp)
            p_st = F.softmax(head["state_logits"].float(), dim=-1)
            g_nr = (1.0 - p_st[..., 2]).clamp(0.0, 1.0)
            B_sz, T_sz, _ = az_lp.shape
            centers = torch.linspace(-math.pi, math.pi, 73, device=az_gt.device)[:-1] + math.pi / 72.0
            min_sep = math.radians(20.0)
            hit_tol = math.radians(10.0) + 1e-6
            cf_traj_terms = []
            cf_pairs = 0
            cf_secs = 0
            cf_dswap = 0
            cf_c_vals = []
            cf_r_vals = []
            for k in range(0, B_sz - 1, 2):
                if k + 1 >= len(meta_list):
                    break
                m0, m1 = meta_list[k], meta_list[k + 1]
                if not (bool(m0.get("target_present", is_target[k].any().item()))
                        and bool(m1.get("target_present", is_target[k + 1].any().item()))):
                    continue
                if m0.get("gid") is None or m0.get("gid") != m1.get("gid"):
                    continue
                if m0.get("var_name") == m1.get("var_name"):
                    continue
                if m0.get("q_idx") != m1.get("q_idx"):
                    continue
                qt0 = str(m0.get("query_text", "")).strip()
                qt1 = str(m1.get("query_text", "")).strip()
                if not qt0 or qt0 != qt1:
                    continue
                if bool(m0.get("mirror", False)) != bool(m1.get("mirror", False)):
                    continue
                n0, n1 = int(n_ppl[k].item()), int(n_ppl[k + 1].item())
                if n0 != n1 or n0 < 2:
                    continue
                p0, p1 = int(tgt_p[k].item()), int(tgt_p[k + 1].item())
                if p0 == p1 or not (0 <= p0 < n0 and 0 <= p1 < n0):
                    continue
                pf0 = int(m0.get("prefix_floor_sec", 0))
                pf1 = int(m1.get("prefix_floor_sec", 0))
                if pf0 != pf1 or pf0 <= 0:
                    continue
                if float((batch["h_vis_fine"][k, 0] - batch["h_vis_fine"][k + 1, 0]).abs().max().item()) >= 1e-2:
                    continue
                cs = min(pf0, T_sz)
                pair_t = []
                for t in range(cs):
                    if not (valid_sec[k, t] and valid_sec[k + 1, t]):
                        continue
                    if int(state_gt[k, t].item()) not in (0, 1) or int(state_gt[k + 1, t].item()) not in (0, 1):
                        continue
                    a0 = az_all_p[k, p0, t]
                    a1 = az_all_p[k, p1, t]
                    sep = abs(float(torch.atan2(torch.sin(a0 - a1), torch.cos(a0 - a1)).item()))
                    if sep <= min_sep:
                        continue
                    d0 = torch.atan2(torch.sin(centers - a0), torch.cos(centers - a0)).abs()
                    d1 = torch.atan2(torch.sin(centers - a1), torch.cos(centers - a1)).abs()
                    mask0 = (d0 <= hit_tol).float()
                    mask1 = (d1 <= hit_tol).float()
                    c0 = g_nr[k, t] * (p_az[k, t] * mask0).sum()
                    r0 = g_nr[k, t] * (p_az[k, t] * mask1).sum()
                    c1 = g_nr[k + 1, t] * (p_az[k + 1, t] * mask1).sum()
                    r1 = g_nr[k + 1, t] * (p_az[k + 1, t] * mask0).sum()
                    pair_t.append(1.0 - 0.5 * (c0 + c1) + 0.5 * (r0 + r1))
                    cf_c_vals.append(float(0.5 * (c0 + c1).detach().item()))
                    cf_r_vals.append(float(0.5 * (r0 + r1).detach().item()))
                if pair_t:
                    cf_traj_terms.append(torch.stack(pair_t).mean())
                    cf_pairs += 1
                    cf_secs += len(pair_t)
                    if bool(m0.get("is_double_swap", False)):
                        cf_dswap += 1
            if cf_traj_terms:
                loss_cf = torch.stack(cf_traj_terms).mean()
            cf_diag = {
                "cf_pairs": float(cf_pairs),
                "cf_secs": float(cf_secs),
                "cf_dswap": float(cf_dswap),
                "cf_c": float(sum(cf_c_vals) / len(cf_c_vals)) if cf_c_vals else 0.0,
                "cf_r": float(sum(cf_r_vals) / len(cf_r_vals)) if cf_r_vals else 0.0,
            }
    elif float(lambda_cf) > 0.0 and "az_all_pad" in batch and "h_vis_fine" in batch:
        az_all_p = batch["az_all_pad"].float()
        n_ppl = batch["n_people"]
        tgt_p = batch["target_p"]
        cut_s = batch["cut_sec"]
        az_lp = head["az_logp"].float()
        B_sz, T_sz, _ = az_lp.shape
        centers = torch.linspace(-math.pi, math.pi, 73, device=az_gt.device)[:-1] + math.pi / 72.0
        min_sep = math.radians(15.0)
        b_v_opt = out.get("b_tgt_vis")
        id_vp_opt = batch.get("id_vis_pool")
        cf_traj_terms = []
        cf_mem_terms = []
        for k in range(0, B_sz - 1, 2):
            if not (is_target[k].any() and is_target[k + 1].any()):
                continue
            n0, n1 = int(n_ppl[k].item()), int(n_ppl[k + 1].item())
            if n0 != n1 or n0 < 2:
                continue
            p0, p1 = int(tgt_p[k].item()), int(tgt_p[k + 1].item())
            if p0 == p1:
                continue
            cs0, cs1 = int(cut_s[k].item()), int(cut_s[k + 1].item())
            if cs0 != cs1 or cs0 <= 0:
                continue
            if float((batch["h_vis_fine"][k, 0] - batch["h_vis_fine"][k + 1, 0]).abs().max().item()) >= 1e-2:
                continue
            cs = min(cs0, T_sz)
            pair_t = []
            pair_m = []
            for t in range(cs):
                if not (valid_sec[k, t] and valid_sec[k + 1, t]):
                    continue
                if not (state_gt[k, t] < 2 or state_gt[k + 1, t] < 2):
                    continue
                a0 = az_all_p[k, p0, t]
                a1 = az_all_p[k, p1, t]
                sep = abs(float(torch.atan2(torch.sin(a0 - a1), torch.cos(a0 - a1)).item()))
                if sep > min_sep:
                    bp0 = int(torch.atan2(torch.sin(centers - a0), torch.cos(centers - a0)).abs().argmin().item())
                    bp1 = int(torch.atan2(torch.sin(centers - a1), torch.cos(centers - a1)).abs().argmin().item())
                    if bp0 != bp1:
                        m_A = az_lp[k, t, bp0] - az_lp[k, t, bp1]
                        m_B = az_lp[k + 1, t, bp1] - az_lp[k + 1, t, bp0]
                        pair_t.append(0.5 * (F.softplus(2.0 - m_A) + F.softplus(2.0 - m_B)))
                if b_v_opt is not None and id_vp_opt is not None:
                    mp0 = id_vp_opt[k, t] == p0
                    mp1 = id_vp_opt[k, t] == p1
                    if mp0.any() and mp1.any():
                        bv0 = b_v_opt[k, t].float()
                        bv1 = b_v_opt[k + 1, t].float()
                        mb_A = bv0[mp0].max() - bv0[mp1].max()
                        mb_B = bv1[mp1].max() - bv1[mp0].max()
                        pair_m.append(0.5 * (F.softplus(1.5 - mb_A) + F.softplus(1.5 - mb_B)))
            if pair_t:
                cf_traj_terms.append(torch.stack(pair_t).mean())
            if pair_m:
                cf_mem_terms.append(torch.stack(pair_m).mean())
        if cf_traj_terms:
            loss_cf = loss_cf + torch.stack(cf_traj_terms).mean()
        if cf_mem_terms:
            loss_cf = loss_cf + 0.5 * torch.stack(cf_mem_terms).mean()

    # Direct 5Hz target-node supervision on p_aud_ptr (training-only, ZERO inference GT!)
    loss_aud_ptr = torch.zeros((), device=az_gt.device)
    aud_ptr_secs = 0.0
    aud_ptr_allpos_secs = 0.0
    aud_ptr_ov_secs = 0.0
    aud_ptr_lt1e6_secs = 0.0
    aud_ptr_mass_min = -1.0
    if (float(lambda_aud_ptr) > 0.0 and head.get("p_aud_ptr") is not None
            and "id_aud_5hz" in batch and "target_p" in batch):
        p_ptr = head["p_aud_ptr"].float()
        logits_ptr = head.get("aud_ptr_logits")
        id_a = batch["id_aud_5hz"]
        tgt_p_v = batch["target_p"].view(-1, 1, 1)
        off_m = valid_sec & (state_gt == 1) & is_target
        pos_m = (id_a == tgt_p_v) & (id_a >= 0)
        riv_m = (id_a >= 0) & (id_a != tgt_p_v)
        has_pos = off_m & pos_m.any(dim=-1)
        if has_pos.any():
            mass_pos = (p_ptr * pos_m.float()).sum(dim=-1)
            mass_h = mass_pos[has_pos]
            if logits_ptr is not None:
                l_h = logits_ptr.float()[has_pos]
                pm_h = pos_m[has_pos]
                # Exact FP32 set-NLL: -(logsumexp(logits_pos) - logsumexp(logits_all)); no eps gradient attenuation
                lse_all = torch.logsumexp(l_h, dim=-1)
                lse_pos = torch.logsumexp(l_h.masked_fill(~pm_h, float("-inf")), dim=-1)
                loss_aud_ptr = (lse_all - lse_pos).mean()
            else:
                loss_aud_ptr = (-torch.log(mass_h + 1e-6)).mean()
            aud_ptr_secs = float(has_pos.sum().item())
            F_sz = int(id_a.shape[-1])
            aud_ptr_allpos_secs = float((has_pos & (pos_m.sum(dim=-1) == F_sz)).sum().item())
            aud_ptr_lt1e6_secs = float((mass_h < 1e-6).sum().item())
            aud_ptr_mass_min = float(mass_h.min().detach().item())
            # True simultaneous subframe overlap (reshape 4 sectors x 5 subframes when F==20)
            if F_sz == 20:
                pos_sub = pos_m.reshape(pos_m.shape[0], pos_m.shape[1], 4, 5).any(dim=2)
                riv_sub = riv_m.reshape(riv_m.shape[0], riv_m.shape[1], 4, 5).any(dim=2)
                ov_any = (pos_sub & riv_sub).any(dim=-1)
            else:
                ov_any = (pos_m & riv_m).any(dim=-1)
            aud_ptr_ov_secs = float((has_pos & ov_any).sum().item())

    total = loss_traj + lambda_bind * loss_bind + float(lambda_cf) * loss_cf + float(lambda_aud_ptr) * loss_aud_ptr
    return total, {
        "loss": float(total.detach()),
        "l_traj": float(loss_traj.detach()),
        "l_az": float(loss_az.detach()),
        "l_state": float(loss_state.detach()),
        "l_ask": float(loss_ask.detach()),
        "l_ask_mid": float(loss_ask_mid.detach()),
        "l_ask_sec": float(loss_ask_sec.detach()),
        "l_vis_mid": float(loss_vis_mid.detach()),
        "l_id": float(loss_id.detach()),
        "l_pres": float(loss_clip_pres.detach()),
        "l_cf": float(loss_cf.detach()),
        "l_bind": float(loss_bind.detach()),
        "l_aud_ptr": float(loss_aud_ptr.detach()),
        "aud_ptr_secs": aud_ptr_secs,
        "aud_ptr_allpos_secs": aud_ptr_allpos_secs,
        "aud_ptr_ov_secs": aud_ptr_ov_secs,
        "aud_ptr_lt1e6_secs": aud_ptr_lt1e6_secs,
        "aud_ptr_mass_min": aud_ptr_mass_min,
        **cf_diag,
    }
