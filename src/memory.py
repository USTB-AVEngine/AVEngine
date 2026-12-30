"""DeltaGraphMemory v2: Box-free, K-free, slot-free cross-modal associative memory.

v2 Fixes:
  1. LayerNorm on raw h_vis_fine / h_aud_l12 before fg_head / vad_head (no +-16 initial logits).
  2. Row-standardized contrastive multi-hop graph bias B_av in [-6, +6] (fixes 22x dilution!).
  3. Safe, un-squashed w_write (fixes 1e-6 collapse when rel or alignment dips).
  4. Dynamic n_vis_pool (default 8 = 1x8 horizontal cells across 100-deg FoV).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


class DeltaGraphMemory(nn.Module):
    def __init__(
        self,
        d_vis: int = 3584,
        d_aud_l12: int = 1280,
        d_mem: int = 256,
        n_vis_fine: int = 161,
        n_vis_pool: int = 8,
        n_aud_per_sec: int = 5,
        hfov_deg: float = 100.0,
        delta_init: float = 0.5,
        kappa_init: float = 20.0,
        use_graph: bool = True,
        mem_mode: str = "hybrid",
        graph_alpha_init: float = 1.5,
        n_sectors: int = 1,
        geo_graph: bool = False,
        pure_voice_graph: bool = False,
        xtime_aa: bool = False,
        block_graph_std: bool = False,
        beta_aa_init: float = -1.0,
        no_cannot_link: bool = False,
        sec_pool_aa: bool = False,
        global_vv: bool = False,
        beta_vv_init: float = 15.0,
        ws_gate: bool = False,
        card_w_init: float = 0.05,
        kappa_max: float = 80.0,
        decay_free: bool = False,
        delta_eta_init: float = 0.0,
        delta_lambda: float = 1.0,
        kalman_mem: bool = False,
        steered_aud_keys: bool = False,
        steered_m4_only: bool = False,
        mem_arch: str = "delta_kalman",
    ):
        super().__init__()
        self.d_mem = d_mem
        self.n_vis_fine = n_vis_fine
        self.n_vis_pool = n_vis_pool
        self.n_aud_per_sec = n_aud_per_sec
        self.n_sectors = int(n_sectors)
        assert n_aud_per_sec % self.n_sectors == 0, (n_aud_per_sec, self.n_sectors)
        self.n_aud_sub = n_aud_per_sec // self.n_sectors
        self.cos_hfov = math.cos(math.radians(hfov_deg * 0.5 + 3.0))
        self.use_graph = use_graph
        self.mem_mode = mem_mode
        self.geo_graph = bool(geo_graph)
        self.pure_voice_graph = bool(pure_voice_graph)
        self.xtime_aa = bool(xtime_aa)
        self.block_graph_std = bool(block_graph_std)
        self.no_cannot_link = bool(no_cannot_link)
        self.sec_pool_aa = bool(sec_pool_aa)
        self.global_vv = bool(global_vv)
        self.ws_gate = bool(ws_gate)
        self.card_w_init = float(card_w_init)
        self.kappa_max = float(kappa_max)
        self.decay_free = bool(decay_free)
        self.delta_eta_init = float(delta_eta_init)
        self.delta_lambda = float(delta_lambda)
        self.kalman_mem = bool(kalman_mem)
        self.steered_aud_keys = bool(steered_aud_keys)
        self.steered_m4_only = bool(steered_m4_only)
        assert mem_arch in ("delta_kalman", "gru", "cross_attn_sw", "linear_attn", "titans_mom"), mem_arch
        self.mem_arch = str(mem_arch)

        # Appearance & voiceprint projections into shared memory dim
        self.v_norm = nn.LayerNorm(d_vis)
        self.v_proj = nn.Sequential(
            nn.Linear(d_vis, 512),
            nn.SiLU(),
            nn.Linear(512, d_mem),
        )
        self.k_norm = nn.LayerNorm(d_aud_l12)
        self.k_proj = nn.Sequential(
            nn.Linear(d_aud_l12, 512),
            nn.SiLU(),
            nn.Linear(512, d_mem),
        )

        # Normalized foreground person gate (box-free: walls/furniture -> 0)
        self.fg_norm = nn.LayerNorm(d_vis)
        self.fg_head = nn.Sequential(
            nn.Linear(d_vis, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        nn.init.constant_(self.fg_head[-1].bias, -1.0)

        # Normalized speech activity / quality gate (silence/noise -> 0)
        self.vad_norm = nn.LayerNorm(d_aud_l12)
        self.vad_head = nn.Sequential(
            nn.Linear(d_aud_l12 + 2, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        nn.init.constant_(self.vad_head[-1].bias, -0.3)

        # Learnable physical hyperparameters
        self.raw_kappa = nn.Parameter(torch.tensor(math.log(kappa_init)))
        self.raw_alpha_mem = nn.Parameter(torch.tensor(3.5))
        if self.decay_free:
            self.raw_alpha_mem.requires_grad = False
        self.raw_delta = nn.Parameter(torch.tensor(math.log(delta_init)))
        self.raw_ctx_gate = nn.Parameter(torch.tensor(0.0))
        self.raw_hebb_blend = nn.Parameter(torch.tensor(0.0))
        if self.mem_mode == "delta_only":
            self.raw_hebb_blend.requires_grad = False
        if self.delta_eta_init > 0.0:
            _r = min(max(self.delta_eta_init / 0.5, 1e-3), 0.999)
            self.raw_delta_eta = nn.Parameter(torch.tensor(math.log(_r / (1.0 - _r))))
        if self.ws_gate:
            self.raw_ws_thresh = nn.Parameter(torch.tensor(0.22))
            self.raw_ws_slope = nn.Parameter(torch.tensor(math.log(18.0)))
        if self.geo_graph:
            if self.pure_voice_graph and self.xtime_aa:
                _cw = min(max(self.card_w_init, 1e-3), 0.90)
                _sc = (1.0 - _cw) / 0.95
                self.raw_kernel_w = nn.Parameter(torch.tensor([
                    math.log(_cw), math.log(0.35 * _sc), math.log(0.25 * _sc), math.log(0.35 * _sc)
                ]))
                _baa = float(beta_aa_init) if float(beta_aa_init) > 0.0 else 4.0
                self.raw_beta_aa = nn.Parameter(torch.tensor(math.log(_baa)))
            elif self.pure_voice_graph:
                self.raw_kernel_w = nn.Parameter(torch.tensor([
                    math.log(0.15), math.log(0.35), math.log(0.25), math.log(0.25)
                ]))
                _baa = float(beta_aa_init) if float(beta_aa_init) > 0.0 else 12.0
                self.raw_beta_aa = nn.Parameter(torch.tensor(math.log(_baa)))
            else:
                self.raw_kernel_w = nn.Parameter(torch.tensor([
                    math.log(0.20), math.log(0.40), math.log(0.30), math.log(0.10)
                ]))
            self.raw_graph_alpha = nn.Parameter(torch.tensor(2.0))
            self.raw_graph_beta = nn.Parameter(torch.tensor(math.log(15.0)))
            if self.global_vv:
                self.raw_beta_vv = nn.Parameter(torch.tensor(math.log(float(beta_vv_init))))
        else:
            self.raw_graph_alpha = nn.Parameter(torch.tensor(float(graph_alpha_init)))
            self.raw_graph_beta = nn.Parameter(torch.tensor(math.log(6.0)))
        self.raw_cl_gamma = nn.Parameter(torch.tensor(0.0))
        self.raw_b_scale = nn.Parameter(torch.tensor(2.0))
        self.raw_b_shift = nn.Parameter(torch.tensor(0.0))

        self.card_proj = nn.Sequential(
            nn.Linear(2 * d_mem, d_mem),
            nn.LayerNorm(d_mem),
            nn.SiLU(),
            nn.Linear(d_mem, d_mem),
        )
        self.infonce_temp = nn.Parameter(torch.tensor(math.log(10.0)))

        if self.kalman_mem:
            init_g = math.log(math.exp(0.5) - 1.0)
            self.raw_ridge_k = nn.Parameter(torch.tensor(init_g))
            self.raw_ridge_v = nn.Parameter(torch.tensor(init_g))
            self.raw_ret_tau = nn.Parameter(torch.tensor(math.log(0.15)))
            self.raw_excl_beta = nn.Parameter(torch.tensor(0.35))

        if self.steered_aud_keys:
            self.k32_norm = nn.LayerNorm(d_vis)
            self.k32_proj = nn.Sequential(
                nn.Linear(d_vis, 512),
                nn.SiLU(),
                nn.Linear(512, d_mem),
            )
            nn.init.normal_(self.k32_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.k32_proj[-1].bias)
            self.raw_bys_orth = nn.Parameter(torch.tensor(0.0))
            self.raw_sec_dom = nn.Parameter(torch.tensor(math.log(1.5)))

        # Opt-in parameter-matched memory family alternatives (E8b).
        # Untouched when mem_arch == "delta_kalman" so existing checkpoints load strictly.
        if self.mem_arch == "gru":
            self.n_gru_slots = 4
            self.gru_slot_k_init = nn.Parameter(torch.randn(self.n_gru_slots, d_mem) * 0.02)
            self.gru_slot_v_init = nn.Parameter(torch.randn(self.n_gru_slots, d_mem) * 0.02)
            self.gru_k_cell = nn.GRUCell(d_mem, d_mem)
            self.gru_v_cell = nn.GRUCell(d_mem, d_mem)
            self.gru_read_temp = nn.Parameter(torch.tensor(math.log(8.0)))
        elif self.mem_arch == "cross_attn_sw":
            self.sw_window = 8
            self.sw_q_v = nn.Linear(d_mem, d_mem, bias=False)
            self.sw_q_k = nn.Linear(d_mem, d_mem, bias=False)
            self.sw_temp = nn.Parameter(torch.tensor(math.log(10.0)))
        elif self.mem_arch == "linear_attn":
            self.lin_temp = nn.Parameter(torch.tensor(0.0))
        elif self.mem_arch == "titans_mom":
            self.titans_raw_alpha = nn.Parameter(torch.tensor(3.0))
            self.titans_raw_beta = nn.Parameter(torch.tensor(0.85))
            self.titans_raw_eta = nn.Parameter(torch.tensor(-0.85))

    @staticmethod
    def _sym_norm(A_mat: torch.Tensor) -> torch.Tensor:
        d = A_mat.sum(dim=-1)
        has = (d > EPS).float()
        inv_s = d.clamp(min=EPS).rsqrt() * has
        return A_mat * inv_s.unsqueeze(-1) * inv_s.unsqueeze(-2)

    @staticmethod
    def sherman_morrison_kalman_loop(
        k_steps: torch.Tensor,
        v_steps: torch.Tensor,
        w_steps: torch.Tensor,
        gamma_k,
        gamma_v,
    ):
        """Exact FP32 recursive ridge / Kalman fast-weight update via Sherman-Morrison.

        Solves S = (V^T W K)(K^T W K + gamma_k I)^{-1} and symmetric R in O(1) matrix state,
        invariant to the ordering of steps.
        """
        B, S_steps, D = k_steps.shape
        device = k_steps.device
        k_f = k_steps.float()
        v_f = v_steps.float()
        w_f = w_steps.float().clamp(min=0.0)
        gk_val = gamma_k.float() if torch.is_tensor(gamma_k) else torch.tensor(float(gamma_k), device=device, dtype=torch.float32)
        gv_val = gamma_v.float() if torch.is_tensor(gamma_v) else torch.tensor(float(gamma_v), device=device, dtype=torch.float32)
        gk_val = gk_val.clamp(min=1e-4)
        gv_val = gv_val.clamp(min=1e-4)

        S = torch.zeros(B, D, D, device=device, dtype=torch.float32)
        R = torch.zeros(B, D, D, device=device, dtype=torch.float32)
        eye_d = torch.eye(D, device=device, dtype=torch.float32).unsqueeze(0)
        P_k = (1.0 / gk_val) * eye_d.expand(B, D, D).clone()
        P_v = (1.0 / gv_val) * eye_d.expand(B, D, D).clone()

        for i in range(S_steps):
            wt = w_f[:, i:i + 1]
            kt = k_f[:, i, :]
            vt = v_f[:, i, :]

            Pk_k = torch.bmm(P_k, kt.unsqueeze(-1)).squeeze(-1)
            den_k = 1.0 + wt * (kt * Pk_k).sum(dim=-1, keepdim=True).clamp(min=0.0)
            gk = (wt / den_k) * Pk_k
            err_s = vt - torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + torch.bmm(err_s.unsqueeze(-1), gk.unsqueeze(1))
            P_k = P_k - torch.bmm(gk.unsqueeze(-1), Pk_k.unsqueeze(1))
            P_k = 0.5 * (P_k + P_k.transpose(1, 2))

            Pv_v = torch.bmm(P_v, vt.unsqueeze(-1)).squeeze(-1)
            den_v = 1.0 + wt * (vt * Pv_v).sum(dim=-1, keepdim=True).clamp(min=0.0)
            gv = (wt / den_v) * Pv_v
            err_r = kt - torch.bmm(R, vt.unsqueeze(-1)).squeeze(-1)
            R = R + torch.bmm(err_r.unsqueeze(-1), gv.unsqueeze(1))
            P_v = P_v - torch.bmm(gv.unsqueeze(-1), Pv_v.unsqueeze(1))
            P_v = 0.5 * (P_v + P_v.transpose(1, 2))
        return S, R

    @staticmethod
    def _build_cannot_link(
        u_pool_f: torch.Tensor,
        u_aud: torch.Tensor,
        g_vis_pool: torch.Tensor,
        g_aud: torch.Tensor,
        T: int,
        N_p: int,
        F_aud: int,
        M_cur: int,
        N_av: int,
        device,
    ) -> torch.Tensor:
        cos_pp = u_pool_f @ u_pool_f.T
        eye_T = torch.eye(T, device=device)
        cl_cell = torch.sigmoid((0.92 - cos_pp) * 15.0) * (1.0 - torch.eye(N_p, device=device))
        g_vp_pair = g_vis_pool.unsqueeze(-1) * g_vis_pool.unsqueeze(-2)
        cl_blocks = g_vp_pair * cl_cell.unsqueeze(0).unsqueeze(0)
        cl_pad = F.pad(cl_blocks, (0, F_aud, 0, F_aud))
        if M_cur > 1:
            cos_aa = torch.einsum("btid,btjd->btij", u_aud, u_aud)
            cl_aa = torch.sigmoid((0.50 - cos_aa) * 12.0) * (1.0 - torch.eye(F_aud, device=device))
            g_aa_pair = g_aud.unsqueeze(-1) * g_aud.unsqueeze(-2)
            cl_aa_blk = g_aa_pair * cl_aa
            cl_pad = torch.cat([
                cl_pad[:, :, :N_p, :],
                torch.cat([cl_pad[:, :, N_p:, :N_p], cl_aa_blk], dim=-1),
            ], dim=2)
        return torch.einsum("btij,ts->btsij", cl_pad, eye_T).permute(0, 1, 3, 2, 4).reshape(B := g_vis_pool.shape[0], N_av, N_av)

    @staticmethod
    def _modality_block_std(
        mat: torch.Tensor,
        weights: torch.Tensor,
        eye: torch.Tensor,
        T: int,
        N_p: int,
        N_per_s: int,
        N_av: int,
        device,
        eps_var: float = 1e-8,
    ) -> torch.Tensor:
        act = (weights > 0.1).float()
        is_vis_slot = torch.zeros(N_per_s, dtype=torch.bool, device=device)
        is_vis_slot[:N_p] = True
        is_vis_col = is_vis_slot.repeat(T)
        vm = (act * is_vis_col.float()).unsqueeze(1) * (1.0 - eye)
        am_m = (act * (~is_vis_col).float()).unsqueeze(1) * (1.0 - eye)
        v_den = vm.sum(dim=-1, keepdim=True).clamp(min=1.0)
        v_mu = (mat * vm).sum(dim=-1, keepdim=True) / v_den
        v_sd = (((mat - v_mu).pow(2) * vm).sum(dim=-1, keepdim=True) / v_den + eps_var).sqrt()
        a_den = am_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
        a_mu = (mat * am_m).sum(dim=-1, keepdim=True) / a_den
        a_sd = (((mat - a_mu).pow(2) * am_m).sum(dim=-1, keepdim=True) / a_den + eps_var).sqrt()
        return torch.where(
            is_vis_col.view(1, 1, N_av),
            (mat - v_mu) / v_sd,
            (mat - a_mu) / a_sd,
        ).clamp(-4.0, 4.0)

    def forward(
        self,
        h_vis_fine: torch.Tensor,   # [B, T, 161, 3584]
        u_fine: torch.Tensor,       # [161, 3]
        W_pool: torch.Tensor,       # [n_vis_pool, 161]
        h_aud_l12: torch.Tensor,    # [B, T*5, 1280]
        dir_5hz: torch.Tensor,      # [B, T*5, 5] = [ux, uy, uz, rel, log_e]
        valid_sec: torch.Tensor = None,
        ws_5hz: torch.Tensor = None,
        n_sectors: int = None,
        h_aud_32: torch.Tensor = None,
    ):
        B, T, P, _ = h_vis_fine.shape
        device = h_vis_fine.device
        assert P == self.n_vis_fine, (P, self.n_vis_fine)
        M_cur = self.n_sectors if n_sectors is None else int(n_sectors)
        F_sub = self.n_aud_sub
        F_aud = M_cur * F_sub
        N_p = self.n_vis_pool
        N_per_s = N_p + F_aud
        N_av = T * N_per_s

        if valid_sec is None:
            valid_sec = torch.ones(B, T, dtype=torch.bool, device=device)

        # Run ALL memory math strictly in FP32
        hv = h_vis_fine.float()
        ha = h_aud_l12.float()

        fg_fine_logits = self.fg_head(self.fg_norm(hv)).squeeze(-1)  # [B, T, 161]
        fg_fine = torch.sigmoid(fg_fine_logits) * valid_sec.unsqueeze(-1).float()

        v_fine = F.normalize(self.v_proj(self.v_norm(hv)), dim=-1, eps=EPS)

        # Pool fine visual features & foreground weights -> [B, T, N_p, ...]
        W_p = W_pool.float().to(device)
        fg_w = fg_fine.unsqueeze(-2) * W_p.unsqueeze(0).unsqueeze(0)
        fg_pool_den = fg_w.sum(dim=-1).clamp(min=EPS)
        v_pool = F.normalize(torch.einsum("btpk,btkd->btpd", fg_w, v_fine) / fg_pool_den.unsqueeze(-1), dim=-1, eps=EPS)
        g_vis_pool = (fg_fine @ W_p.T).clamp(0.0, 1.0)               # [B, T, N_p]

        # Audio L12 projections & VAD gate
        h_l12 = ha.reshape(B, T, F_aud, -1)
        d5 = dir_5hz.float().reshape(B, T, F_aud, 5)
        u_aud = F.normalize(d5[..., :3], dim=-1, eps=EPS)
        rel = d5[..., 3].clamp(0.0, 1.0)
        log_e_s = d5[..., 4].clamp(-12.0, 12.0) / 6.0
        vad_in = torch.cat([self.vad_norm(h_l12), rel.unsqueeze(-1), log_e_s.unsqueeze(-1)], dim=-1)
        vad_logits = self.vad_head(vad_in).squeeze(-1)               # [B, T, 5]
        g_aud = torch.sigmoid(vad_logits) * valid_sec.unsqueeze(-1).float()
        if self.ws_gate and ws_5hz is not None:
            ws_m = ws_5hz.float().reshape(B, T, F_aud).clamp(0.0, 1.0)
            ws_thresh = self.raw_ws_thresh.clamp(0.05, 0.55)
            ws_slope = self.raw_ws_slope.exp().clamp(4.0, 40.0)
            g_aud = g_aud * torch.sigmoid((ws_m - ws_thresh) * ws_slope)

        k_raw = self.k_proj(self.k_norm(h_l12))
        use_steered_cur = self.steered_aud_keys and ((not self.steered_m4_only) or (M_cur > 1))
        if use_steered_cur and h_aud_32 is not None:
            k_raw = k_raw + self.k32_proj(self.k32_norm(h_aud_32.float().reshape(B, T, F_aud, -1)))

        # In-FoV flag for 100-deg camera (260-deg blind zone strictly forced to write weight 0!)
        in_fov_soft = torch.sigmoid((u_aud[..., 0] - self.cos_hfov) * 12.0)

        # Context-adaptive centering
        eta_ctx = torch.sigmoid(self.raw_ctx_gate)
        w_all = g_aud.unsqueeze(-1)
        mu_glob = (w_all * k_raw).sum(dim=(1, 2), keepdim=True) / w_all.sum(dim=(1, 2), keepdim=True).clamp(min=EPS)
        w_in = (g_aud * in_fov_soft).unsqueeze(-1)
        w_off = (g_aud * (1.0 - in_fov_soft)).unsqueeze(-1)
        mu_in = (w_in * k_raw).sum(dim=(1, 2), keepdim=True) / w_in.sum(dim=(1, 2), keepdim=True).clamp(min=EPS)
        mu_off = (w_off * k_raw).sum(dim=(1, 2), keepdim=True) / w_off.sum(dim=(1, 2), keepdim=True).clamp(min=EPS)
        mu_ctx = in_fov_soft.unsqueeze(-1) * mu_in + (1.0 - in_fov_soft).unsqueeze(-1) * mu_off
        mu = (1.0 - eta_ctx) * mu_glob + eta_ctx * mu_ctx
        k_unit = F.normalize(k_raw - mu, dim=-1, eps=EPS)

        k1_unit = None
        if self.sec_pool_aa and M_cur > 1:
            kr_s = k_raw.reshape(B, T, M_cur, F_sub, self.d_mem)
            ga_s = g_aud.reshape(B, T, M_cur, F_sub)
            w_s = ga_s.unsqueeze(-1)
            k1_raw = (w_s * kr_s).sum(dim=3) / w_s.sum(dim=3).clamp(min=EPS)
            ga1 = ga_s.mean(dim=3, keepdim=True)
            mu1 = (ga1 * k1_raw).sum(dim=(1, 2), keepdim=True) / ga1.sum(dim=(1, 2), keepdim=True).clamp(min=EPS)
            k1_unit = F.normalize(k1_raw - mu1, dim=-1, eps=EPS)

        # Sharp acoustic-visual alignment over the 161 fine patches
        kappa = self.raw_kappa.exp().clamp(2.0, self.kappa_max)
        uf = u_fine.float().to(device)
        cos_av = torch.einsum("btfd,pd->btfp", u_aud, uf)
        logits_av = kappa * cos_av + torch.log(fg_fine.unsqueeze(2).clamp(min=1e-4))
        attn_av = F.softmax(logits_av, dim=-1)
        fg_align = (attn_av * fg_fine.unsqueeze(2)).sum(dim=-1)
        w_write = g_aud * rel.clamp(min=0.05).pow(1.0) * in_fov_soft * fg_align
        v_obs_raw = F.normalize(torch.einsum("btfp,btpd->btfd", attn_av, v_fine), dim=-1, eps=EPS)
        if use_steered_cur:
            w_bys = fg_fine.unsqueeze(2) * torch.sigmoid((0.90 - cos_av) * 15.0)
            bys_mass = w_bys.sum(dim=-1, keepdim=True)
            v_bys = F.normalize(torch.einsum("btfp,btpd->btfd", w_bys, v_fine), dim=-1, eps=EPS)
            eta_orth = torch.sigmoid(self.raw_bys_orth) * torch.tanh(bys_mass)
            proj_bys = (v_obs_raw * v_bys).sum(dim=-1, keepdim=True).clamp(min=0.0)
            v_obs = F.normalize(v_obs_raw - eta_orth * proj_bys * v_bys, dim=-1, eps=EPS)
            if M_cur > 1:
                tau_dom = self.raw_sec_dom.exp().clamp(0.3, 6.0)
                loge_m = d5[..., 4].clamp(-12.0, 12.0).reshape(B, T, M_cur, F_sub)
                dom_w = (F.softmax(tau_dom * loge_m, dim=2) * (float(M_cur) * 0.5)).clamp(0.15, 1.5).reshape(B, T, F_aud)
                w_write = w_write * dom_w
        else:
            v_obs = v_obs_raw

        # FP32 Fast-Weight Bidirectional Memory (S: Voice->Vis, R: Vis->Voice)
        alpha_m = 1.0 if self.decay_free else torch.sigmoid(self.raw_alpha_mem).clamp(0.8, 0.999)
        delta_h = self.raw_delta.exp().clamp(0.1, 3.0)
        hebb_mix = torch.sigmoid(self.raw_hebb_blend)
        eta_d = (torch.sigmoid(self.raw_delta_eta) * 0.5).clamp(0.02, 0.45) if self.delta_eta_init > 0.0 else None

        k_seq = k_unit.reshape(B, T * F_aud, self.d_mem)
        v_seq = v_obs.reshape(B, T * F_aud, self.d_mem)
        w_seq = w_write.reshape(B, T * F_aud)

        w_norm = w_seq / w_seq.sum(dim=1, keepdim=True).clamp(min=EPS)
        n_act = (w_seq > 0.02).float().sum(dim=1, keepdim=True).clamp(min=1.0)
        w_norm = (w_norm * n_act * 0.25).clamp(0.0, 1.0)

        S_hebb = torch.einsum("btd,bte->bde", w_norm.unsqueeze(-1) * v_seq, k_seq)
        R_hebb = torch.einsum("btd,bte->bde", w_norm.unsqueeze(-1) * k_seq, v_seq)
        S_hebb = S_hebb / (S_hebb.norm(dim=(-2, -1), keepdim=True).clamp(min=EPS) / math.sqrt(self.d_mem))
        R_hebb = R_hebb / (R_hebb.norm(dim=(-2, -1), keepdim=True).clamp(min=EPS) / math.sqrt(self.d_mem))

        alt_kv = None
        alt_vk = None
        if self.mem_arch != "delta_kalman":
            if M_cur == 1:
                w_steps = w_write.sum(dim=-1).clamp(0.0, 1.0)
                k_steps = F.normalize((w_write.unsqueeze(-1) * k_unit).sum(dim=2), dim=-1, eps=EPS)
                v_steps = F.normalize((w_write.unsqueeze(-1) * v_obs).sum(dim=2), dim=-1, eps=EPS)
            else:
                w_m = w_write.reshape(B, T, M_cur, F_sub)
                k_m = k_unit.reshape(B, T, M_cur, F_sub, self.d_mem)
                v_m = v_obs.reshape(B, T, M_cur, F_sub, self.d_mem)
                w_steps = w_m.sum(dim=-1).clamp(0.0, 1.0).reshape(B, T * M_cur)
                k_steps = F.normalize((w_m.unsqueeze(-1) * k_m).sum(dim=3), dim=-1, eps=EPS).reshape(B, T * M_cur, self.d_mem)
                v_steps = F.normalize((w_m.unsqueeze(-1) * v_m).sum(dim=3), dim=-1, eps=EPS).reshape(B, T * M_cur, self.d_mem)
            S_steps = k_steps.shape[1]
            v_flat_alt = v_pool.reshape(B, T * N_p, self.d_mem)

            if self.mem_arch == "gru":
                K_sl = self.n_gru_slots
                hk = self.gru_slot_k_init.float().unsqueeze(0).expand(B, K_sl, self.d_mem).contiguous()
                hv_s = self.gru_slot_v_init.float().unsqueeze(0).expand(B, K_sl, self.d_mem).contiguous()
                temp_g = self.gru_read_temp.exp().clamp(1.0, 30.0)
                for i in range(S_steps):
                    wt = w_steps[:, i:i + 1]
                    kt = k_steps[:, i, :]
                    vt = v_steps[:, i, :]
                    ak = F.softmax(temp_g * torch.bmm(F.normalize(hk, dim=-1, eps=EPS), kt.unsqueeze(-1)).squeeze(-1), dim=-1)
                    gk_w = (wt * ak).clamp(0.0, 1.0)
                    hk_new = self.gru_k_cell(
                        kt.unsqueeze(1).expand(B, K_sl, self.d_mem).reshape(B * K_sl, self.d_mem),
                        hk.reshape(B * K_sl, self.d_mem),
                    ).reshape(B, K_sl, self.d_mem)
                    hv_new = self.gru_v_cell(
                        vt.unsqueeze(1).expand(B, K_sl, self.d_mem).reshape(B * K_sl, self.d_mem),
                        hv_s.reshape(B * K_sl, self.d_mem),
                    ).reshape(B, K_sl, self.d_mem)
                    hk = hk + gk_w.unsqueeze(-1) * (hk_new - hk)
                    hv_s = hv_s + gk_w.unsqueeze(-1) * (hv_new - hv_s)
                hk_n = F.normalize(hk, dim=-1, eps=EPS)
                hv_n = F.normalize(hv_s, dim=-1, eps=EPS)
                att_kv = F.softmax(temp_g * torch.bmm(v_flat_alt, hv_n.transpose(1, 2)), dim=-1)
                att_vk = F.softmax(temp_g * torch.bmm(k_seq, hk_n.transpose(1, 2)), dim=-1)
                alt_kv = F.normalize(torch.bmm(att_kv, hk_n), dim=-1, eps=EPS)
                alt_vk = F.normalize(torch.bmm(att_vk, hv_n), dim=-1, eps=EPS)
            elif self.mem_arch == "cross_attn_sw":
                temp_sw = self.sw_temp.exp().clamp(1.0, 30.0)
                qv_sw = F.normalize(self.sw_q_v(v_flat_alt), dim=-1, eps=EPS)
                qk_sw = F.normalize(self.sw_q_k(k_seq), dim=-1, eps=EPS)
                step_pos = torch.arange(S_steps, device=device)
                vis_sec = torch.arange(T, device=device).repeat_interleave(N_p)
                aud_sec = torch.arange(T, device=device).repeat_interleave(F_aud)
                win_len = self.sw_window * M_cur
                vis_hi = (vis_sec + 1) * M_cur - 1
                aud_hi = (aud_sec + 1) * M_cur - 1
                m_vis = (step_pos.unsqueeze(0) <= vis_hi.unsqueeze(1)) & (step_pos.unsqueeze(0) > (vis_hi - win_len).unsqueeze(1))
                m_aud = (step_pos.unsqueeze(0) <= aud_hi.unsqueeze(1)) & (step_pos.unsqueeze(0) > (aud_hi - win_len).unsqueeze(1))
                log_w = torch.log(w_steps.clamp(min=1e-4)).unsqueeze(1)
                sc_kv = (temp_sw * torch.bmm(qv_sw, v_steps.transpose(1, 2)) + log_w).masked_fill(~m_vis.unsqueeze(0), -1e4)
                sc_vk = (temp_sw * torch.bmm(qk_sw, k_steps.transpose(1, 2)) + log_w).masked_fill(~m_aud.unsqueeze(0), -1e4)
                alt_kv = F.normalize(torch.bmm(F.softmax(sc_kv, dim=-1), k_steps), dim=-1, eps=EPS)
                alt_vk = F.normalize(torch.bmm(F.softmax(sc_vk, dim=-1), v_steps), dim=-1, eps=EPS)
            elif self.mem_arch == "linear_attn":
                # Unnormalized positive-feature Hebbian linear attention (zero delta erasure / zero inverse)
                phi_k = F.elu(k_steps) + 1.0
                phi_v = F.elu(v_steps) + 1.0
                w_l = w_steps.unsqueeze(-1)
                S_lin = torch.einsum("btd,bte->bde", w_l * v_steps, phi_k)
                R_lin = torch.einsum("btd,bte->bde", w_l * k_steps, phi_v)
                zk = (w_l * phi_k).sum(dim=1, keepdim=True)
                zv = (w_l * phi_v).sum(dim=1, keepdim=True)
                phi_q_k = F.elu(k_seq) + 1.0
                phi_q_v = F.elu(v_flat_alt) + 1.0
                den_vk = (phi_q_k * zk).sum(dim=-1, keepdim=True).clamp(min=EPS)
                den_kv = (phi_q_v * zv).sum(dim=-1, keepdim=True).clamp(min=EPS)
                alt_vk = F.normalize(torch.bmm(phi_q_k, S_lin.transpose(1, 2)) / den_vk, dim=-1, eps=EPS)
                alt_kv = F.normalize(torch.bmm(phi_q_v, R_lin.transpose(1, 2)) / den_kv, dim=-1, eps=EPS)
            elif self.mem_arch == "titans_mom":
                alpha_tm = torch.sigmoid(self.titans_raw_alpha).clamp(0.85, 0.999)
                beta_tm = torch.sigmoid(self.titans_raw_beta).clamp(0.1, 0.95)
                eta_tm = (torch.sigmoid(self.titans_raw_eta) * 0.45).clamp(0.02, 0.45)
                S = torch.zeros(B, self.d_mem, self.d_mem, device=device, dtype=torch.float32)
                R = torch.zeros(B, self.d_mem, self.d_mem, device=device, dtype=torch.float32)
                Ms = torch.zeros_like(S)
                Mr = torch.zeros_like(R)
                for i in range(S_steps):
                    wt = w_steps[:, i:i + 1]
                    kt = k_steps[:, i, :]
                    vt = v_steps[:, i, :]
                    err_s = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1) - vt
                    err_r = torch.bmm(R, vt.unsqueeze(-1)).squeeze(-1) - kt
                    gs = wt.unsqueeze(-1) * torch.bmm(err_s.unsqueeze(-1), kt.unsqueeze(1))
                    gr = wt.unsqueeze(-1) * torch.bmm(err_r.unsqueeze(-1), vt.unsqueeze(1))
                    Ms = beta_tm * Ms - eta_tm * gs
                    Mr = beta_tm * Mr - eta_tm * gr
                    S = alpha_tm * S + Ms
                    R = alpha_tm * R + Mr
                alt_kv = F.normalize(torch.bmm(v_flat_alt, R.transpose(1, 2)), dim=-1, eps=EPS)
                alt_vk = F.normalize(torch.bmm(k_seq, S.transpose(1, 2)), dim=-1, eps=EPS)
            S_eff, R_eff = S_hebb, R_hebb
        elif self.kalman_mem:
            if M_cur == 1:
                ws_sum = w_write.sum(dim=-1)
                k_steps = F.normalize((w_write.unsqueeze(-1) * k_unit).sum(dim=2), dim=-1, eps=EPS)
                v_steps = F.normalize((w_write.unsqueeze(-1) * v_obs).sum(dim=2), dim=-1, eps=EPS)
                w_steps = ws_sum.clamp(0.0, 1.0)
            else:
                M = M_cur
                w_m = w_write.reshape(B, T, M, F_sub)
                k_m = k_unit.reshape(B, T, M, F_sub, self.d_mem)
                v_m = v_obs.reshape(B, T, M, F_sub, self.d_mem)
                w_steps = w_m.sum(dim=-1).clamp(0.0, 1.0).reshape(B, T * M)
                k_steps = F.normalize((w_m.unsqueeze(-1) * k_m).sum(dim=3), dim=-1, eps=EPS).reshape(B, T * M, self.d_mem)
                v_steps = F.normalize((w_m.unsqueeze(-1) * v_m).sum(dim=3), dim=-1, eps=EPS).reshape(B, T * M, self.d_mem)
            gamma_k = F.softplus(self.raw_ridge_k).clamp(0.05, 10.0)
            gamma_v = F.softplus(self.raw_ridge_v).clamp(0.05, 10.0)
            S, R = self.sherman_morrison_kalman_loop(k_steps, v_steps, w_steps, gamma_k, gamma_v)
        else:
            S = torch.zeros(B, self.d_mem, self.d_mem, device=device, dtype=torch.float32)
            R = torch.zeros(B, self.d_mem, self.d_mem, device=device, dtype=torch.float32)
            c_k = torch.zeros(B, self.d_mem, device=device, dtype=torch.float32)
            c_v = torch.zeros(B, self.d_mem, device=device, dtype=torch.float32)
            if M_cur == 1:
                ws_sum = w_write.sum(dim=-1)
                ks_sec = F.normalize((w_write.unsqueeze(-1) * k_unit).sum(dim=2), dim=-1, eps=EPS)
                vs_sec = F.normalize((w_write.unsqueeze(-1) * v_obs).sum(dim=2), dim=-1, eps=EPS)
                w_sec = ws_sum.clamp(0.0, 1.0)
                for t in range(T):
                    wt = w_sec[:, t:t+1]
                    kt = ks_sec[:, t, :]
                    vt = vs_sec[:, t, :]
                    S_dec = S if self.decay_free else (alpha_m * S)
                    R_dec = R if self.decay_free else (alpha_m * R)
                    if eta_d is not None:
                        bk = (eta_d * wt).clamp(0.0, 0.95)
                        bv = bk
                    else:
                        ov_k = F.relu((c_k * kt).sum(dim=-1, keepdim=True))
                        ov_v = F.relu((c_v * vt).sum(dim=-1, keepdim=True))
                        bk = wt / (ov_k + wt + EPS)
                        bv = wt / (ov_v + wt + EPS)
                    err_s = vt - self.delta_lambda * torch.bmm(S_dec, kt.unsqueeze(-1)).squeeze(-1)
                    err_r = kt - self.delta_lambda * torch.bmm(R_dec, vt.unsqueeze(-1)).squeeze(-1)
                    psi_s = (delta_h / (err_s.norm(dim=-1, keepdim=True) + EPS)).clamp(max=1.0)
                    psi_r = (delta_h / (err_r.norm(dim=-1, keepdim=True) + EPS)).clamp(max=1.0)
                    S = S_dec + (bk * psi_s).unsqueeze(-1) * torch.bmm(err_s.unsqueeze(-1), kt.unsqueeze(1))
                    R = R_dec + (bv * psi_r).unsqueeze(-1) * torch.bmm(err_r.unsqueeze(-1), vt.unsqueeze(1))
                    c_k = (c_k if self.decay_free else alpha_m * c_k) + wt * kt
                    c_v = (c_v if self.decay_free else alpha_m * c_v) + wt * vt
            else:
                M = M_cur
                w_m = w_write.reshape(B, T, M, F_sub)
                k_m = k_unit.reshape(B, T, M, F_sub, self.d_mem)
                v_m = v_obs.reshape(B, T, M, F_sub, self.d_mem)
                ws_ts = w_m.sum(dim=-1).clamp(0.0, 1.0)
                ks_ts = F.normalize((w_m.unsqueeze(-1) * k_m).sum(dim=3), dim=-1, eps=EPS)
                vs_ts = F.normalize((w_m.unsqueeze(-1) * v_m).sum(dim=3), dim=-1, eps=EPS)
                for t in range(T):
                    if not self.decay_free:
                        S = alpha_m * S
                        R = alpha_m * R
                        c_k = alpha_m * c_k
                        c_v = alpha_m * c_v
                    for s_idx in range(M):
                        wt = ws_ts[:, t, s_idx:s_idx+1]
                        kt = ks_ts[:, t, s_idx, :]
                        vt = vs_ts[:, t, s_idx, :]
                        if eta_d is not None:
                            bk = (eta_d * wt).clamp(0.0, 0.95)
                            bv = bk
                        else:
                            ov_k = F.relu((c_k * kt).sum(dim=-1, keepdim=True))
                            ov_v = F.relu((c_v * vt).sum(dim=-1, keepdim=True))
                            bk = wt / (ov_k + wt + EPS)
                            bv = wt / (ov_v + wt + EPS)
                        err_s = vt - self.delta_lambda * torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
                        err_r = kt - self.delta_lambda * torch.bmm(R, vt.unsqueeze(-1)).squeeze(-1)
                        psi_s = (delta_h / (err_s.norm(dim=-1, keepdim=True) + EPS)).clamp(max=1.0)
                        psi_r = (delta_h / (err_r.norm(dim=-1, keepdim=True) + EPS)).clamp(max=1.0)
                        S = S + (bk * psi_s).unsqueeze(-1) * torch.bmm(err_s.unsqueeze(-1), kt.unsqueeze(1))
                        R = R + (bv * psi_r).unsqueeze(-1) * torch.bmm(err_r.unsqueeze(-1), vt.unsqueeze(1))
                        c_k = c_k + wt * kt
                        c_v = c_v + wt * vt

        if self.mem_arch != "delta_kalman":
            S_eff, R_eff = S_hebb, R_hebb
        elif self.mem_mode == "hebb_only":
            S_eff, R_eff = S_hebb, R_hebb
        elif self.mem_mode == "delta_only":
            S_eff, R_eff = S, R
        else:
            S_eff = (1.0 - hebb_mix) * S + hebb_mix * S_hebb
            R_eff = (1.0 - hebb_mix) * R + hebb_mix * R_hebb

        # Bidirectional completed 512-d identity cards
        v_flat = v_pool.reshape(B, T * N_p, self.d_mem)
        uncl = None
        if alt_kv is not None and alt_vk is not None:
            k_from_v = alt_kv
            v_from_k = alt_vk
            if self.kalman_mem:
                uncl = torch.zeros(B, N_av, device=device, dtype=torch.float32)
        elif self.kalman_mem:
            tau_r = self.raw_ret_tau.exp().clamp(0.02, 1.0)
            raw_kv = torch.bmm(v_flat, R_eff.transpose(1, 2))
            norm_kv = raw_kv.norm(dim=-1, keepdim=True)
            k_from_v = raw_kv / torch.sqrt(norm_kv.pow(2) + tau_r.pow(2) + EPS)
            raw_vk = torch.bmm(k_seq, S_eff.transpose(1, 2))
            norm_vk = raw_vk.norm(dim=-1, keepdim=True)
            v_from_k = raw_vk / torch.sqrt(norm_vk.pow(2) + tau_r.pow(2) + EPS)
            c_vis = torch.tanh(norm_kv.squeeze(-1) / tau_r.clamp(min=0.05)).reshape(B, T, N_p)
            c_aud = torch.tanh(norm_vk.squeeze(-1) / tau_r.clamp(min=0.05)).reshape(B, T, F_aud)
            uncl = torch.cat([(1.0 - c_vis) * g_vis_pool, (1.0 - c_aud) * g_aud], dim=2).reshape(B, N_av)
        else:
            k_from_v = F.normalize(torch.bmm(v_flat, R_eff.transpose(1, 2)), dim=-1, eps=EPS)
            v_from_k = F.normalize(torch.bmm(k_seq, S_eff.transpose(1, 2)), dim=-1, eps=EPS)
        z_vis = torch.cat([k_from_v, v_flat], dim=-1).reshape(B, T, N_p, 2 * self.d_mem) * g_vis_pool.unsqueeze(-1)
        z_aud = torch.cat([k_seq, v_from_k], dim=-1).reshape(B, T, F_aud, 2 * self.d_mem) * g_aud.unsqueeze(-1)

        card_vis = F.normalize(self.card_proj(z_vis), dim=-1, eps=EPS)  # [B, T, N_p, D]
        card_aud = F.normalize(self.card_proj(z_aud), dim=-1, eps=EPS)  # [B, T, 5, D]

        # Interleave per second: [Vis_t(N_p), Aud_t(5)] -> [B, N_av, D]
        cards = torch.cat([card_vis, card_aud], dim=2).reshape(B, N_av, self.d_mem)
        weights = torch.cat([g_vis_pool, g_aud], dim=2).reshape(B, N_av)

        sim_raw = torch.bmm(cards, cards.transpose(1, 2))
        node_gate = weights.unsqueeze(2) * weights.unsqueeze(1)
        eye = torch.eye(N_av, device=device, dtype=torch.float32).unsqueeze(0)

        if self.use_graph:
            # Vectorized, 100% out-of-place block-diagonal cannot-link matrix over N_av
            u_pool_f = F.normalize(W_p @ uf, dim=-1, eps=EPS)
            cos_pp = u_pool_f @ u_pool_f.T
            eye_T = torch.eye(T, device=device)
            if self.no_cannot_link:
                cl_mat = torch.zeros(B, N_av, N_av, device=device, dtype=torch.float32)
            else:
                cl_mat = self._build_cannot_link(
                    u_pool_f, u_aud, g_vis_pool, g_aud, T, N_p, F_aud, M_cur, N_av, device
                )

            if self.geo_graph:
                beta_g = self.raw_graph_beta.exp().clamp(2.0, 30.0)
                A_card = torch.exp(beta_g * (sim_raw - 1.0)) * node_gate * (1.0 - eye)

                if self.pure_voice_graph:
                    if k1_unit is not None:
                        k_flat = k1_unit.unsqueeze(3).expand(B, T, M_cur, F_sub, self.d_mem).reshape(B, T * F_aud, self.d_mem)
                    else:
                        k_flat = k_unit.reshape(B, T * F_aud, self.d_mem)
                    sim_kk = torch.bmm(k_flat, k_flat.transpose(1, 2))
                    beta_aa = self.raw_beta_aa.exp().clamp(2.0, 30.0)
                    g_af = g_aud.reshape(B, T * F_aud)
                    if self.xtime_aa:
                        t_vec = torch.arange(T, device=device).repeat_interleave(F_aud)
                        aa_keep = ((t_vec.unsqueeze(1) - t_vec.unsqueeze(0)).abs() >= 2).float().unsqueeze(0)
                    else:
                        aa_keep = 1.0 - torch.eye(T * F_aud, device=device, dtype=torch.float32).unsqueeze(0)
                    A_aa_sub = torch.exp(beta_aa * (sim_kk - 1.0)) * (g_af.unsqueeze(2) * g_af.unsqueeze(1)) * aa_keep
                    A_aa_blk = A_aa_sub.reshape(B, T, F_aud, T, F_aud)
                    A_aa = F.pad(A_aa_blk, (N_p, 0, 0, 0, N_p, 0)).reshape(B, N_av, N_av)
                else:
                    is_aud_slot = torch.zeros(N_per_s, dtype=torch.bool, device=device)
                    is_aud_slot[N_p:] = True
                    is_aud_node = is_aud_slot.repeat(T)
                    aa_mask = (is_aud_node.unsqueeze(1) & is_aud_node.unsqueeze(0)).float()
                    A_aa = A_card * aa_mask.unsqueeze(0)

                cos_av_p = torch.einsum("btfd,pd->btfp", u_aud, u_pool_f)
                e_av = (
                    g_aud.unsqueeze(-1)
                    * g_vis_pool.unsqueeze(2)
                    * rel.unsqueeze(-1)
                    * in_fov_soft.unsqueeze(-1)
                    * torch.exp(16.0 * (cos_av_p - 1.0))
                )
                z_vv = torch.zeros(B, T, N_p, N_p, device=device, dtype=e_av.dtype)
                z_aa = torch.zeros(B, T, F_aud, F_aud, device=device, dtype=e_av.dtype)
                blk_av = torch.cat([
                    torch.cat([z_vv, e_av.transpose(-1, -2)], dim=-1),
                    torch.cat([e_av, z_aa], dim=-1),
                ], dim=2)
                A_av = torch.einsum("btij,ts->btsij", blk_av, eye_T).permute(0, 1, 3, 2, 4).reshape(B, N_av, N_av)

                if T > 1:
                    ang_pp = torch.acos(cos_pp.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
                    app_src = v_pool if self.pure_voice_graph else card_vis
                    app_sim = torch.einsum("btpd,btqd->btpq", app_src[:, :-1], app_src[:, 1:]).clamp(min=0.0)
                    if self.global_vv:
                        K_vv_geo = torch.exp(-0.5 * (ang_pp / math.radians(10.0)) ** 2)
                        e_vv = (
                            (g_vis_pool[:, :-1].unsqueeze(-1) * g_vis_pool[:, 1:].unsqueeze(-2))
                            * K_vv_geo.unsqueeze(0).unsqueeze(0)
                            * torch.exp(8.0 * (app_sim - 1.0))
                        )
                        e_vv_pad = F.pad(e_vv, (0, F_aud, 0, F_aud))
                        m_sub = torch.einsum(
                            "btij,ts->btsij", e_vv_pad, torch.eye(T - 1, device=device)
                        ).permute(0, 1, 3, 2, 4).reshape(B, (T - 1) * N_per_s, (T - 1) * N_per_s)
                        A_vv_up = F.pad(m_sub, (N_per_s, 0, 0, N_per_s))
                        A_vv_adj = A_vv_up + A_vv_up.transpose(1, 2)

                        vf_flat = app_src.reshape(B, T * N_p, self.d_mem)
                        gvf = g_vis_pool.reshape(B, T * N_p)
                        sim_vv = torch.bmm(vf_flat, vf_flat.transpose(1, 2))
                        beta_vv = self.raw_beta_vv.exp().clamp(2.0, 30.0)
                        t_vis = torch.arange(T, device=device).repeat_interleave(N_p)
                        vv_keep = (t_vis.unsqueeze(1) != t_vis.unsqueeze(0)).float().unsqueeze(0)
                        A_vv_sub = torch.exp(beta_vv * (sim_vv - 1.0)) * (gvf.unsqueeze(2) * gvf.unsqueeze(1)) * vv_keep
                        A_vv_gl = F.pad(A_vv_sub.reshape(B, T, N_p, T, N_p), (0, F_aud, 0, 0, 0, F_aud)).reshape(B, N_av, N_av)
                        A_vv_term = 0.5 * self._sym_norm(A_vv_adj) + 0.5 * self._sym_norm(A_vv_gl)
                    else:
                        K_vv_geo = torch.exp(-0.5 * (ang_pp / math.radians(15.0)) ** 2)
                        e_vv = (
                            (g_vis_pool[:, :-1].unsqueeze(-1) * g_vis_pool[:, 1:].unsqueeze(-2))
                            * K_vv_geo.unsqueeze(0).unsqueeze(0)
                            * (0.3 + 0.7 * app_sim)
                        )
                        e_vv_pad = F.pad(e_vv, (0, F_aud, 0, F_aud))
                        m_sub = torch.einsum(
                            "btij,ts->btsij", e_vv_pad, torch.eye(T - 1, device=device)
                        ).permute(0, 1, 3, 2, 4).reshape(B, (T - 1) * N_per_s, (T - 1) * N_per_s)
                        A_vv_up = F.pad(m_sub, (N_per_s, 0, 0, N_per_s))
                        A_vv = A_vv_up + A_vv_up.transpose(1, 2)
                        A_vv_term = self._sym_norm(A_vv)
                else:
                    A_vv_term = torch.zeros_like(A_card)

                pi = F.softmax(self.raw_kernel_w, dim=0)
                W_pos = (
                    pi[0] * self._sym_norm(A_card)
                    + pi[1] * self._sym_norm(A_av)
                    + pi[2] * A_vv_term
                    + pi[3] * self._sym_norm(A_aa)
                )
                W_pos = W_pos * (1.0 - 0.9 * cl_mat)
                alpha_g = 0.90 * torch.sigmoid(self.raw_graph_alpha)
            else:
                alpha_g = 0.85 * torch.sigmoid(self.raw_graph_alpha)
                beta_g = self.raw_graph_beta.exp().clamp(1.0, 20.0)
                A = torch.exp(beta_g * (sim_raw - 1.0)) * node_gate * (1.0 - eye)
                deg = A.sum(dim=-1).clamp(min=EPS)
                inv_sqrt_deg = deg.rsqrt()
                W_pos = A * inv_sqrt_deg.unsqueeze(-1) * inv_sqrt_deg.unsqueeze(-2)
                W_pos = W_pos * (1.0 - 0.9 * cl_mat)

            M_sys = eye - alpha_g * W_pos
            G = torch.linalg.solve(M_sys, eye.expand(B, -1, -1))
            g_diag = torch.diagonal(G, dim1=-2, dim2=-1).clamp(min=EPS).rsqrt()
            G_norm = (G * g_diag.unsqueeze(-1) * g_diag.unsqueeze(-2)) * (1.0 - eye)

            # v2 / v2.13: Row-standardize G_norm over active nodes (or modality-block separately)
            act = (weights > 0.1).float()                            # [B, N_av]
            if self.block_graph_std:
                G_std = self._modality_block_std(G_norm, weights, eye, T, N_p, N_per_s, N_av, device, eps_var=1e-8)
            else:
                act_m = act.unsqueeze(1) * (1.0 - eye)               # [B, N_av, N_av]
                den = act_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
                row_mu = (G_norm * act_m).sum(dim=-1, keepdim=True) / den
                G_cent = G_norm - row_mu
                row_std = (((G_cent.pow(2) * act_m).sum(dim=-1, keepdim=True) / den) + 1e-4).sqrt()
                G_std = (G_cent / row_std).clamp(-4.0, 4.0)

            gamma_cl = F.softplus(self.raw_cl_gamma)
            aff = (G_std + self.raw_b_shift) * node_gate - gamma_cl * cl_mat
        elif self.kalman_mem:
            u_pool_f = F.normalize(W_p @ uf, dim=-1, eps=EPS)
            if self.no_cannot_link:
                cl_mat = torch.zeros(B, N_av, N_av, device=device, dtype=torch.float32)
            else:
                cl_mat = self._build_cannot_link(
                    u_pool_f, u_aud, g_vis_pool, g_aud, T, N_p, F_aud, M_cur, N_av, device
                )
            is_vis_slot = torch.zeros(N_per_s, dtype=torch.bool, device=device)
            is_vis_slot[:N_p] = True
            is_vis_col = is_vis_slot.repeat(T)
            cross_mod = (is_vis_col.unsqueeze(1) != is_vis_col.unsqueeze(0)).float().unsqueeze(0)
            beta_excl = self.raw_excl_beta.clamp(-2.0, 4.0)
            sim_aug = (sim_raw + beta_excl * (uncl.unsqueeze(2) * uncl.unsqueeze(1)) * cross_mod) * (1.0 - eye)
            sim_std = self._modality_block_std(sim_aug, weights, eye, T, N_p, N_per_s, N_av, device, eps_var=1e-4)
            gamma_cl = F.softplus(self.raw_cl_gamma)
            aff = (sim_std + self.raw_b_shift) * node_gate - gamma_cl * cl_mat
        else:
            # Also row-standardize direct cosine similarity when graph disabled
            act = (weights > 0.1).float()
            act_m = act.unsqueeze(1) * (1.0 - eye)
            den = act_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            sim_nd = sim_raw * (1.0 - eye)
            row_mu = (sim_nd * act_m).sum(dim=-1, keepdim=True) / den
            s_cent = sim_nd - row_mu
            row_std = (((s_cent.pow(2) * act_m).sum(dim=-1, keepdim=True) / den) + 1e-4).sqrt()
            aff = ((s_cent / row_std).clamp(-4.0, 4.0) + self.raw_b_shift) * node_gate

        b_scale = self.raw_b_scale.clamp(-5.0, 5.0)
        B_av = torch.tanh(b_scale * aff * 0.5) * 6.0                 # crisp [-6, +6] contrastive range!

        ret = {
            "B_av": B_av,
            "z_vis": z_vis,
            "z_aud": z_aud,
            "g_vis_p": g_vis_pool,
            "g_aud": g_aud,
            "fg_fine": fg_fine_logits,
            "vad_logits": vad_logits,
            "card_vis": card_vis,
            "card_aud": card_aud,
            "k_unit": k_unit,
            "v_pool": v_pool,
            "w_write": w_write,
            "temp": self.infonce_temp.exp().clamp(1.0, 50.0),
        }
        if k1_unit is not None:
            ret["k1_unit"] = k1_unit
        return ret
