"""Exact 100-deg FoV perspective camera geometry (640x360, 7x23 MERGE=1 grid),
shared spherical PE, continuous time PE, and Mirror-Twin Y-axis flip utils."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_cam_rays(gh: int = 7, gw: int = 23, hfov_deg: float = 100.0):
    """Build exact unit 3D camera rays u_p in S^2 matching Qwen2.5-Omni 640x360 MERGE=1 grid.
    Convention: +x forward, +y left (az > 0 left, az < 0 right), +z up.
    When gh == 7: rows 0..11 of the 13-row grid are pairwise-averaged + row 12.
    """
    f_px = 320.0 / math.tan(math.radians(hfov_deg * 0.5))
    xs = (torch.arange(gw, dtype=torch.float32) + 0.5) * (640.0 / gw)
    az = torch.atan((320.0 - xs) / f_px)  # [gw] radians, +left
    if gh == 7:
        yc13 = (torch.arange(13, dtype=torch.float32) + 0.5) * (360.0 / 13.0)
        yc = torch.cat([0.5 * (yc13[0:12:2] + yc13[1:12:2]), yc13[12:13]], dim=0)
    else:
        yc = (torch.arange(gh, dtype=torch.float32) + 0.5) * (360.0 / gh)
    el = torch.atan2(180.0 - yc[:, None], f_px / torch.cos(az)[None, :])  # [gh, gw]
    ux = torch.cos(el) * torch.cos(az)[None, :]
    uy = torch.cos(el) * torch.sin(az)[None, :]
    uz = torch.sin(el).expand(gh, gw)
    u = F.normalize(torch.stack([ux, uy, uz], dim=-1), dim=-1)
    return u, u.reshape(gh * gw, 3)


def build_pool_mapping(gh: int = 7, gw: int = 23, oh: int = 2, ow: int = 8,
                       hfov_deg: float = 100.0, vfov_deg: float = 0.0):
    """Build normalized pooling weights [oh*ow, gh*gw] and post-pool spherical centroids."""
    _, u_fine = build_cam_rays(gh, gw, hfov_deg)
    W = torch.zeros(oh * ow, gh, gw)
    for ih in range(gh):
        for iw in range(gw):
            imp = torch.zeros(1, 1, gh, gw)
            imp[0, 0, ih, iw] = 1.0
            out = F.adaptive_avg_pool2d(imp, (oh, ow))[0, 0].reshape(oh * ow)
            W[:, ih, iw] = out
    W_flat = W.reshape(oh * ow, gh * gw)
    W_flat = W_flat / W_flat.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    vec = W_flat @ u_fine
    R_pool = vec.norm(dim=-1).clamp(min=1e-6, max=1.0)
    u_pool = vec / R_pool.unsqueeze(-1)
    return W_flat, u_pool, R_pool, u_fine


def az_el_to_unit(az_rad: torch.Tensor, el_rad: torch.Tensor) -> torch.Tensor:
    ce = torch.cos(el_rad)
    return torch.stack([ce * torch.cos(az_rad), ce * torch.sin(az_rad), torch.sin(el_rad)], dim=-1)


def unit_to_az_el(u: torch.Tensor):
    u = F.normalize(u, dim=-1)
    az = torch.atan2(u[..., 1], u[..., 0])
    el = torch.asin(u[..., 2].clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    return az, el


def bin_centers_rad(n_bins: int = 72, device=None, dtype=torch.float32) -> torch.Tensor:
    step = 2.0 * math.pi / n_bins
    return torch.linspace(-math.pi, math.pi - step, n_bins, device=device, dtype=dtype) + 0.5 * step


def circular_abs_err_deg(pred_rad: torch.Tensor, gt_rad: torch.Tensor) -> torch.Tensor:
    diff = torch.atan2(torch.sin(pred_rad - gt_rad), torch.cos(pred_rad - gt_rad))
    return torch.rad2deg(diff.abs())


class SharedSpherePE(nn.Module):
    """Shared spherical positional encoding e(u) for BOTH Vis_t (PE_cam) and Aud_t (PE_360)."""
    def __init__(self, d_model: int = 3584, n_freqs: int = 6, hidden: int = 256):
        super().__init__()
        freqs = 2.0 ** torch.arange(n_freqs, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = 3 + 6 * n_freqs + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, u: torch.Tensor, sharpness: torch.Tensor = None) -> torch.Tensor:
        orig_dtype = u.dtype
        uf = F.normalize(u.float(), dim=-1)
        ang = uf.unsqueeze(-1) * (self.freqs * math.pi)
        fourier = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)
        if sharpness is None:
            r = torch.ones(uf.shape[:-1] + (1,), device=uf.device, dtype=torch.float32)
        else:
            r = sharpness.float().clamp(0.0, 1.0).unsqueeze(-1)
        feat = torch.cat([uf, fourier, r], dim=-1)
        return self.out(self.mlp(feat)).to(orig_dtype)


class TimePE(nn.Module):
    """Continuous sinusoidal time positional encoding for variable-length <LOC_t>."""
    def __init__(self, d_model: int = 3584, hidden: int = 256, max_period: float = 128.0):
        super().__init__()
        self.n_freqs = 16
        inv = torch.exp(-math.log(max_period) * torch.arange(self.n_freqs, dtype=torch.float32) / self.n_freqs)
        self.register_buffer("inv_freq", inv, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(2 * self.n_freqs, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )
        nn.init.normal_(self.proj[-1].weight, std=0.01)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, t_sec: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
        ang = t_sec.float().unsqueeze(-1) * self.inv_freq
        enc = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.proj(enc).to(dtype)


def mirror_foa_after_cut(dir_seq: torch.Tensor, az_gt: torch.Tensor = None,
                         cut_frame: int = 0, cut_sec: int = 0):
    """Mirror-Twin Y-axis flip STRICTLY for frames >= cut (NEVER before cut!)."""
    d = dir_seq.clone()
    d[..., cut_frame:, 1] = -d[..., cut_frame:, 1]
    if az_gt is None:
        return d
    az = az_gt.clone()
    az[..., cut_sec:] = -az[..., cut_sec:]
    return d, az
