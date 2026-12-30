"""Axis 3 Native Layer-28 <LOC_t> 360-degree trajectory heads (H0 / H1 / H2).

All heads output:
  - az_logp:    [B, T, 72] log-probability over 72 azimuth bins (5-deg spacing)
  - el_pred:    [B, T] elevation prediction in radians
  - state_logits:[B, T, 3] = (in-FoV, off-screen speaking, absent/silent)
  - mu_vmf/kappa_vmf (H1 only): continuous S^2 von Mises-Fisher parameters
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .geometry import bin_centers_rad, az_el_to_unit


def _log_sinh(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(sinh(x)) for x > 0."""
    # For large x: log(sinh(x)) ~ x - log(2)
    return torch.where(
        x > 15.0,
        x - math.log(2.0),
        torch.log(torch.sinh(x.clamp(min=1e-6, max=15.0)).clamp(min=1e-12)),
    )


def vmf_nll(mu: torch.Tensor, kappa: torch.Tensor, u_gt: torch.Tensor) -> torch.Tensor:
    """Exact 3D von Mises-Fisher negative log-likelihood on S^2.
    mu: [..., 3] unit vector
    kappa: [...] > 0 concentration
    u_gt: [..., 3] unit target
    """
    mu = F.normalize(mu.float(), dim=-1)
    u_gt = F.normalize(u_gt.float(), dim=-1)
    k = kappa.float().clamp(min=1e-3, max=80.0)
    # Normalization constant C_3(k) = k / (4*pi*sinh(k))
    # -log p = -k * (mu . u_gt) - log(k) + log(sinh(k)) + log(4*pi)
    # For tiny k < 1e-2, sinh(k)/k ~ 1 + k^2/6
    log_c_inv = torch.where(
        k < 1e-2,
        torch.log1p(k * k / 6.0) + math.log(4.0 * math.pi),
        _log_sinh(k) - torch.log(k) + math.log(4.0 * math.pi),
    )
    return -k * (mu * u_gt).sum(dim=-1) + log_c_inv


def circular_gaussian_target(az_gt_rad: torch.Tensor, n_bins: int = 72, sigma_deg: float = 7.5):
    """Build smooth circular Gaussian distribution over n_bins for each target angle."""
    centers = bin_centers_rad(n_bins, device=az_gt_rad.device, dtype=torch.float32)  # [72]
    diff = torch.atan2(torch.sin(az_gt_rad.float().unsqueeze(-1) - centers),
                       torch.cos(az_gt_rad.float().unsqueeze(-1) - centers))
    sigma = math.radians(sigma_deg)
    logits = -0.5 * (diff / sigma) ** 2
    return F.softmax(logits, dim=-1)


class Bins72Head(nn.Module):
    """H0 baseline: Layer-28 <LOC_t> -> 2-layer MLP -> 72-bin azimuth + el + 3-state."""
    def __init__(self, d_model: int = 3584, hidden: int = 512, n_bins: int = 72):
        super().__init__()
        self.n_bins = n_bins
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.az_out = nn.Linear(hidden, n_bins)
        self.el_out = nn.Linear(hidden, 1)
        self.state_out = nn.Linear(hidden, 3)

    def forward(self, h_loc: torch.Tensor, h_vis_llm: torch.Tensor = None,
                u_pool: torch.Tensor = None, b_tgt_vis: torch.Tensor = None,
                h_aud_5: torch.Tensor = None, u_aud_5: torch.Tensor = None,
                g_aud: torch.Tensor = None, b_tgt_aud_5: torch.Tensor = None,
                g_vis_p: torch.Tensor = None, state_bias: torch.Tensor = None,
                zero_qk: bool = False, ws_5hz: torch.Tensor = None, foa_spec: torch.Tensor = None):
        h = self.trunk(h_loc.float())
        az_logits = self.az_out(h)
        az_logp = F.log_softmax(az_logits, dim=-1)
        el_pred = torch.tanh(self.el_out(h).squeeze(-1)) * (math.pi * 0.45)
        state_logits = self.state_out(h)
        if state_bias is not None:
            state_logits = state_logits + state_bias
        return {
            "az_logp": az_logp,
            "az_logits": az_logits,
            "el_pred": el_pred,
            "state_logits": state_logits,
        }


class PointerBayesVMFHead(nn.Module):
    """H1 primary: H0 + GUI-Actor in-FoV visual pointer + 3-state Bayesian causal off-screen
    gate + closed-form S^2 von Mises-Fisher continuous refinement.
    """
    def __init__(self, d_model: int = 3584, hidden: int = 512, n_bins: int = 72, hfov_deg: float = 100.0,
                 fg_vis_ptr: bool = False, qk_cap: float = 0.0, beta_ptr_init: float = -1.0,
                 foa_spec_head: bool = False):
        super().__init__()
        self.n_bins = n_bins
        self.hfov_deg = hfov_deg
        self.fg_vis_ptr = bool(fg_vis_ptr)
        self.qk_cap = float(qk_cap)
        self.foa_spec_head = bool(foa_spec_head)
        if self.foa_spec_head:
            self.raw_foa_spec_beta = nn.Parameter(torch.tensor(1.5))
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.aud_az_out = nn.Linear(hidden, n_bins)
        self.el_out = nn.Linear(hidden, 1)
        self.state_out = nn.Linear(hidden, 3)

        # GUI-Actor style in-FoV pointer from <LOC_t> onto Vis_t (16 tokens)
        self.ptr_q = nn.Linear(hidden, 256)
        self.ptr_k = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 256))
        if self.qk_cap > 0.0:
            if float(beta_ptr_init) > 0.0:
                self.ptr_scale = nn.Parameter(torch.tensor(math.log(min(1.5, self.qk_cap))))
                self.ptr_sigma = nn.Parameter(torch.tensor(math.log(math.radians(6.0))))
                self.beta_ptr = nn.Parameter(torch.tensor(float(beta_ptr_init)))
            else:
                self.ptr_scale = nn.Parameter(torch.tensor(math.log(min(1.0, self.qk_cap))))
                self.ptr_sigma = nn.Parameter(torch.tensor(math.log(math.radians(6.0))))
                self.beta_ptr = nn.Parameter(torch.tensor(4.0))
        else:
            self.ptr_scale = nn.Parameter(torch.tensor(math.log(6.0 if self.fg_vis_ptr else 16.0)))
            self.ptr_sigma = nn.Parameter(torch.tensor(math.log(math.radians(8.0))))
            self.beta_ptr = nn.Parameter(torch.tensor(3.0 if self.fg_vis_ptr else 2.0))

        # Symmetric 360-deg acoustic pointer from <LOC_t> onto 5Hz Aud_t tokens (v2.3)
        self.aud_ptr_q = nn.Linear(hidden, 256)
        self.aud_ptr_k = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 256))
        if self.qk_cap > 0.0:
            if float(beta_ptr_init) > 0.0:
                self.aud_ptr_scale = nn.Parameter(torch.tensor(math.log(min(1.5, self.qk_cap))))
                self.aud_ptr_sigma = nn.Parameter(torch.tensor(math.log(math.radians(6.0))))
                self.beta_aud_ptr = nn.Parameter(torch.tensor(float(beta_ptr_init) + 0.5))
            else:
                self.aud_ptr_scale = nn.Parameter(torch.tensor(math.log(min(1.0, self.qk_cap))))
                self.aud_ptr_sigma = nn.Parameter(torch.tensor(math.log(math.radians(6.0))))
                self.beta_aud_ptr = nn.Parameter(torch.tensor(4.0))
            self.raw_aud_geo_gate = nn.Parameter(torch.tensor(3.5))
        else:
            self.aud_ptr_scale = nn.Parameter(torch.tensor(math.log(6.0 if self.fg_vis_ptr else 12.0)))
            self.aud_ptr_sigma = nn.Parameter(torch.tensor(math.log(math.radians(8.0))))
            self.beta_aud_ptr = nn.Parameter(torch.tensor(2.5 if self.fg_vis_ptr else 1.5))
            self.raw_aud_geo_gate = nn.Parameter(torch.tensor(2.0))

        # Closed-form S^2 vMF refinement head (mu_res + kappa)
        self.vmf_dir = nn.Linear(hidden, 3)
        self.vmf_kappa = nn.Linear(hidden, 1)
        nn.init.zeros_(self.vmf_dir.weight)
        nn.init.zeros_(self.vmf_dir.bias)
        nn.init.constant_(self.vmf_kappa.bias, 2.0)

    def forward(self, h_loc: torch.Tensor, h_vis_llm: torch.Tensor, u_pool: torch.Tensor,
                b_tgt_vis: torch.Tensor = None, h_aud_5: torch.Tensor = None,
                u_aud_5: torch.Tensor = None, g_aud: torch.Tensor = None,
                b_tgt_aud_5: torch.Tensor = None, g_vis_p: torch.Tensor = None,
                state_bias: torch.Tensor = None, zero_qk: bool = False,
                ws_5hz: torch.Tensor = None, foa_spec: torch.Tensor = None,
                return_branch_diag: bool = False):
        """
        h_loc:     [B, T, d_model]
        h_vis_llm: [B, T, 16, d_model] Layer-28 hidden states of Vis_t tokens
        u_pool:    [16, 3] unit spherical centroids of the 16 visual tokens
        """
        B, T, _ = h_loc.shape
        device = h_loc.device
        h = self.trunk(h_loc.float())                                # [B, T, H]
        state_logits = self.state_out(h)                             # [B, T, 3]
        if state_bias is not None:
            state_logits = state_logits + state_bias
        p_state = F.softmax(state_logits, dim=-1)                    # (p_in, p_off, p_abs)

        centers = bin_centers_rad(self.n_bins, device=device, dtype=torch.float32)  # [72]
        u_p = F.normalize(u_pool.float().to(device), dim=-1)         # [16, 3]
        az_p = torch.atan2(u_p[:, 1], u_p[:, 0])                     # [16]
        s_min = 0.0 if self.qk_cap > 0.0 else 1.0
        s_cap = self.qk_cap if self.qk_cap > 0.0 else (20.0 if self.fg_vis_ptr else 40.0)

        # Off-screen 360-deg acoustic distribution: symmetric acoustic pointer + MLP (or FOA-gated) residual
        aud_logits_mlp = self.aud_az_out(h)
        if self.foa_spec_head and foa_spec is not None:
            aud_logits_mlp = aud_logits_mlp + self.raw_foa_spec_beta.clamp(0.0, 4.0) * torch.log(
                foa_spec.float().clamp(min=1e-4)
            )
        p_aud_mlp = F.softmax(aud_logits_mlp, dim=-1)                # [B, T, 72]
        p_aud_ptr = None
        aud_ptr_logits = None
        p_aud_geo = None
        az_a = None
        sigma_a = None
        g_geo = None
        if h_aud_5 is not None and u_aud_5 is not None:
            qa = F.normalize(self.aud_ptr_q(h), dim=-1)              # [B, T, 256]
            ka = F.normalize(self.aud_ptr_k(h_aud_5.float()), dim=-1)  # [B, T, 5, 256]
            if zero_qk:
                aud_ptr_logits = torch.zeros((B, T, h_aud_5.shape[2]), device=device, dtype=torch.float32)
            else:
                aud_ptr_logits = torch.einsum("btd,btfd->btf", qa, ka) * self.aud_ptr_scale.exp().clamp(s_min, s_cap)
            if g_aud is not None:
                aud_ptr_logits = aud_ptr_logits + torch.log(g_aud.float().clamp(min=1e-4))
            if self.foa_spec_head and ws_5hz is not None:
                aud_ptr_logits = aud_ptr_logits + torch.log(ws_5hz.float().clamp(min=1e-2))
            if b_tgt_aud_5 is not None:
                aud_ptr_logits = aud_ptr_logits + self.beta_aud_ptr * b_tgt_aud_5.float()
            aud_ptr_logits = aud_ptr_logits.float()
            p_aud_ptr = F.softmax(aud_ptr_logits, dim=-1)            # [B, T, 5]
            u_a = F.normalize(u_aud_5.float().to(device), dim=-1)    # [B, T, 5, 3]
            az_a = torch.atan2(u_a[..., 1], u_a[..., 0])             # [B, T, 5]
            sig_max = math.radians(10.0) if self.foa_spec_head else math.radians(25.0)
            sigma_a = self.aud_ptr_sigma.exp().clamp(math.radians(3.0), sig_max)
            diff_a = torch.atan2(
                torch.sin(centers.view(1, 1, 1, -1) - az_a.unsqueeze(-1)),
                torch.cos(centers.view(1, 1, 1, -1) - az_a.unsqueeze(-1)),
            )                                                        # [B, T, 5, 72]
            K_aud = F.softmax(-0.5 * (diff_a / sigma_a) ** 2, dim=-1)
            p_aud_geo = torch.einsum("btf,btfk->btk", p_aud_ptr, K_aud)
            g_geo = torch.sigmoid(self.raw_aud_geo_gate)
            p_aud = (g_geo * p_aud_geo + (1.0 - g_geo) * p_aud_mlp).clamp(min=1e-7)
            p_aud = p_aud / p_aud.sum(dim=-1, keepdim=True)
        else:
            p_aud = p_aud_mlp

        # GUI-Actor in-FoV visual pointer distribution over 16 visual tokens
        q = F.normalize(self.ptr_q(h), dim=-1)                       # [B, T, 256]
        k = F.normalize(self.ptr_k(h_vis_llm.float()), dim=-1)       # [B, T, 16, 256]
        if zero_qk:
            ptr_logits = torch.zeros((B, T, h_vis_llm.shape[2]), device=device, dtype=torch.float32)
        else:
            ptr_logits = torch.einsum("btd,btpd->btp", q, k) * self.ptr_scale.exp().clamp(s_min, s_cap)
        if self.fg_vis_ptr and g_vis_p is not None:
            ptr_logits = ptr_logits + torch.log(g_vis_p.float().clamp(min=1e-4))
        if b_tgt_vis is not None:
            ptr_logits = ptr_logits + self.beta_ptr * b_tgt_vis.float()
        p_ptr = F.softmax(ptr_logits, dim=-1)                        # [B, T, 16]

        # Map pointer distribution to 72 circular azimuth bins via learnable Gaussian kernel
        sigma = self.ptr_sigma.exp().clamp(math.radians(3.0), math.radians(25.0))
        diff = torch.atan2(torch.sin(centers.unsqueeze(0) - az_p.unsqueeze(1)),
                           torch.cos(centers.unsqueeze(0) - az_p.unsqueeze(1)))  # [16, 72]
        K_vis = F.softmax(-0.5 * (diff / sigma) ** 2, dim=-1)        # [16, 72]
        p_vis = p_ptr @ K_vis                                        # [B, T, 72]

        # 3-State Bayesian causal off-screen gate:
        # When off-screen (p_off high), visual decoys CANNOT pull the 260-deg acoustic distribution!
        gate_vis = p_state[..., 0:1] / (p_state[..., 0:1] + p_state[..., 1:2] + 1e-6)
        p_mix = (gate_vis * p_vis + (1.0 - gate_vis) * p_aud).clamp(min=1e-7)
        p_mix = p_mix / p_mix.sum(dim=-1, keepdim=True)
        az_logp = torch.log(p_mix)

        el_pred = torch.tanh(self.el_out(h).squeeze(-1)) * (math.pi * 0.45)

        # Closed-form S^2 vMF refinement around expected distribution direction
        u_bins = torch.stack([torch.cos(centers), torch.sin(centers), torch.zeros_like(centers)], dim=-1)
        u_base = torch.einsum("btk,kd->btd", p_mix, u_bins)
        # Blend elevation into base direction
        u_base = az_el_to_unit(torch.atan2(u_base[..., 1], u_base[..., 0]), el_pred)
        mu_vmf = F.normalize(u_base + 0.5 * torch.tanh(self.vmf_dir(h)), dim=-1)
        kappa_vmf = F.softplus(self.vmf_kappa(h).squeeze(-1)).clamp(min=0.1, max=60.0)

        out = {
            "az_logp": az_logp,
            "az_logits": az_logp,
            "p_vis": p_vis,
            "p_aud": p_aud,
            "p_aud_ptr": p_aud_ptr,
            "aud_ptr_logits": aud_ptr_logits,
            "p_ptr": p_ptr,
            "el_pred": el_pred,
            "state_logits": state_logits,
            "mu_vmf": mu_vmf,
            "kappa_vmf": kappa_vmf,
        }
        if return_branch_diag:
            out["p_aud_geo"] = p_aud_geo
            out["p_aud_mlp"] = p_aud_mlp
            out["az_a"] = az_a
            out["sigma_a"] = sigma_a.detach() if sigma_a is not None else None
            out["g_geo"] = g_geo.detach() if g_geo is not None else None
            out["foa_spec_beta"] = self.raw_foa_spec_beta.clamp(0.0, 4.0).detach() if self.foa_spec_head else None
        return out


class HarmonicExpHead(nn.Module):
    """H2: 16-order circular Harmonic Exponential Filter head (33 dims: a_1..16, b_1..16 + absent)."""
    def __init__(self, d_model: int = 3584, hidden: int = 512, order: int = 16, n_bins: int = 72):
        super().__init__()
        self.order = order
        self.n_bins = n_bins
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.harm_out = nn.Linear(hidden, 2 * order)
        self.el_out = nn.Linear(hidden, 1)
        self.state_out = nn.Linear(hidden, 3)

        # Precompute harmonic basis on 72 bins: [2*order, 72]
        centers = bin_centers_rad(n_bins, dtype=torch.float32)
        ks = torch.arange(1, order + 1, dtype=torch.float32).unsqueeze(1)  # [M, 1]
        basis = torch.cat([torch.cos(ks * centers.unsqueeze(0)),
                           torch.sin(ks * centers.unsqueeze(0))], dim=0)
        self.register_buffer("basis", basis, persistent=False)

    def forward(self, h_loc: torch.Tensor, h_vis_llm: torch.Tensor = None,
                u_pool: torch.Tensor = None, b_tgt_vis: torch.Tensor = None,
                h_aud_5: torch.Tensor = None, u_aud_5: torch.Tensor = None,
                g_aud: torch.Tensor = None, b_tgt_aud_5: torch.Tensor = None,
                g_vis_p: torch.Tensor = None, state_bias: torch.Tensor = None,
                zero_qk: bool = False, ws_5hz: torch.Tensor = None, foa_spec: torch.Tensor = None):
        h = self.trunk(h_loc.float())
        coeffs = self.harm_out(h)                                    # [B, T, 2*M]
        # Exact periodic log-density over circular bins
        az_logits = coeffs @ self.basis.to(coeffs.device)            # [B, T, 72]
        az_logp = F.log_softmax(az_logits, dim=-1)
        el_pred = torch.tanh(self.el_out(h).squeeze(-1)) * (math.pi * 0.45)
        state_logits = self.state_out(h)
        if state_bias is not None:
            state_logits = state_logits + state_bias
        return {
            "az_logp": az_logp,
            "az_logits": az_logits,
            "harm_coeffs": coeffs,
            "el_pred": el_pred,
            "state_logits": state_logits,
        }


def build_head(head_type: str, d_model: int = 3584, n_bins: int = 72,
               fg_vis_ptr: bool = False, qk_cap: float = 0.0, beta_ptr_init: float = -1.0,
               foa_spec_head: bool = False) -> nn.Module:
    ht = head_type.upper()
    if ht == "H0":
        return Bins72Head(d_model=d_model, n_bins=n_bins)
    elif ht == "H1":
        return PointerBayesVMFHead(d_model=d_model, n_bins=n_bins, fg_vis_ptr=fg_vis_ptr, qk_cap=qk_cap,
                                   beta_ptr_init=beta_ptr_init, foa_spec_head=foa_spec_head)
    elif ht == "H2":
        return HarmonicExpHead(d_model=d_model, n_bins=n_bins)
    raise ValueError(f"Unknown head_type: {head_type}")
