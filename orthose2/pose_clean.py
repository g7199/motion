"""Clean Orthogonal Full-22-Joint Pose Diffusion & Progressive L-BFGS Carving (Stage 2).

  1. Exact Orthogonal Decomposition:
       u = u_low (Stage 1, span(Phi_lo), f < 0.71 Hz) + u_high (Stage 2, span(Phi_hi), f >= 0.71 Hz)
       <u_low, u_high> = 0 identically (0.000000% low-band leak).
  2. Unified Sparse 22-Joint & Partial-Axis Conditioning:
       Hint tensor (B, T, 22, 6) = [normalized_pos (22x3) | axis_mask (22x3)] = 132 dims.
       Unspecified joints and axes are simply zero.
  3. Universal Non-Adjacent Body-Segment Clearance:
       Symmetric geometric clearance over non-adjacent limb/trunk pairs (arms-legs,
       forearms-trunk, left-shin vs right-shin).
  4. Progressive SNR-Scheduled Orthogonal L-BFGS Carving during 25-Step DDIM:
       - Jointly refines [z_pose, u_high] in Z_pose (+) span(Pi_hi) with exact Pi_hi gradient
         projection (0.000000% low-band leak);
       - Differentiates directly through the exact screened-Poisson readout (`decode_fused_world_torch`,
         matching `fuse_body_relative(lam=0.13)` to <1e-4 mm);
       - Native diffusion SNR schedule: gamma_t = sqrt(alpha_bar_t), k_t = ceil(K * alpha_bar_t)
         with a single integer step budget K = 8 (two-loop L-BFGS, m = 5).
"""
import math
import numpy as np
import scipy.fft as sfft
import torch
import torch.nn as nn
import torch.nn.functional as F

from orthose2 import pose_manifold as _PM
from orthose2.models import body_edit as _be
from orthose2.models.diffusion_utils import NormalizedTimeEmb, SinusoidalPosEmb, cosine_beta_schedule
from orthose2.models.pose_hint_diffusion import _linspace01
from orthose2.traj_se2 import npoints_se2

N_JOINTS = 22
HINT_DIM_22 = N_JOINTS * 6  # 132 = 22 * (x, y, z, mx, my, mz)

_ARM_SEG = [(17, 19, 0.038), (19, 21, 0.032), (16, 18, 0.038), (18, 20, 0.032)]
_LEG_SEG = [(2, 5, 0.068), (5, 8, 0.048), (1, 4, 0.068), (4, 7, 0.048)]
_TRK_SEG = [(0, 6, 0.090), (6, 9, 0.095)]
BODY_CLEARANCE_PAIRS = (
    [(a0, a1, l0, l1, ra + rl) for a0, a1, ra in _ARM_SEG for l0, l1, rl in _LEG_SEG]
    + [(a0, a1, t0, t1, ra + rt) for a0, a1, ra in (_ARM_SEG[1], _ARM_SEG[3]) for t0, t1, rt in _TRK_SEG]
    + [(5, 8, 4, 7, 0.045 + 0.045)]
)

_CLR_PA0 = [p[0] for p in BODY_CLEARANCE_PAIRS]
_CLR_PA1 = [p[1] for p in BODY_CLEARANCE_PAIRS]
_CLR_PB0 = [p[2] for p in BODY_CLEARANCE_PAIRS]
_CLR_PB1 = [p[3] for p in BODY_CLEARANCE_PAIRS]
_CLR_R_BASE = [p[4] for p in BODY_CLEARANCE_PAIRS]
_CLR_R_CACHE = {}
_DCT_CACHE = {}
_FUSE_MAT_CACHE = {}


def get_fuse_mats(L: int, lam: float, device: torch.device):
    """Precompute exact screened-Poisson operators (lam * F, F @ D^T) for F = (lam I + D^T D)^{-1}."""
    key = (int(L), float(lam), str(device))
    val = _FUSE_MAT_CACHE.get(key)
    if val is None:
        D = np.zeros((L - 1, L), dtype=np.float64)
        idx = np.arange(L - 1)
        D[idx, idx] = -1.0
        D[idx, idx + 1] = 1.0
        F_inv = np.linalg.inv(float(lam) * np.eye(L, dtype=np.float64) + D.T @ D)
        val = (
            torch.from_numpy((float(lam) * F_inv).astype(np.float32)).to(device),
            torch.from_numpy((F_inv @ D.T).astype(np.float32)).to(device),
        )
        _FUSE_MAT_CACHE[key] = val
    return val


def decode_fused_world_torch(h, W_pv, b_pv, rx_all, rz_all, H_all, gen, lam=0.13, fuse_mats_b=None):
    """Exact differentiable PyTorch equivalent of `world_joints(fuse_body_relative(decode(z), lam))`.

    Returns world joint positions `J_world` (B, T, 22, 3) and root-local `q_all` (B, T, 22, 3).
    When `lam is None`, bypasses screened-Poisson velocity fusion and returns raw VAE positions.
    """
    B, T, _ = h.shape
    d = F.linear(h.float(), W_pv, b_pv)  # (B, T, 1 + 63 + 66 = 130)
    pel_y = d[..., 0]
    q21 = d[..., 1:64].unflatten(-1, (21, 3))
    v22_loc = d[..., 64:130].unflatten(-1, (22, 3))

    ch = torch.cos(H_all)
    sh = torch.sin(H_all)
    p0 = torch.stack([rx_all, pel_y, rz_all], dim=-1).unsqueeze(2)
    p21 = torch.stack([
        rx_all.unsqueeze(-1) + q21[..., 0] * ch.unsqueeze(-1) - q21[..., 2] * sh.unsqueeze(-1),
        q21[..., 1],
        rz_all.unsqueeze(-1) + q21[..., 0] * sh.unsqueeze(-1) + q21[..., 2] * ch.unsqueeze(-1),
    ], dim=-1)
    P = torch.cat([p0, p21], dim=2)  # (B, T, 22, 3)

    if lam is None:
        z0 = torch.zeros_like(pel_y)
        q_all = torch.cat([torch.stack([z0, pel_y, z0], dim=-1).unsqueeze(2), q21], dim=2)
        return P, q_all

    V_raw = torch.stack([
        v22_loc[..., 0] * ch.unsqueeze(-1) - v22_loc[..., 2] * sh.unsqueeze(-1),
        v22_loc[..., 1],
        v22_loc[..., 0] * sh.unsqueeze(-1) + v22_loc[..., 2] * ch.unsqueeze(-1),
    ], dim=-1)

    dr_step = P[:, 1:, :1, :] - P[:, :-1, :1, :]
    vx_rel = (V_raw[:, :-1, 1:, 0] - V_raw[:, :-1, :1, 0]) + dr_step[..., 0]
    vz_rel = (V_raw[:, :-1, 1:, 2] - V_raw[:, :-1, :1, 2]) + dr_step[..., 2]
    v_j1 = torch.stack([vx_rel, V_raw[:, :-1, 1:, 1], vz_rel], dim=-1)
    V_use = torch.cat([V_raw[:, :-1, :1, :], v_j1], dim=2)  # (B, T-1, 22, 3)

    if all(int(L) == T for L in gen):
        lamF, FDt = get_fuse_mats(T, lam, h.device)
        X = (
            torch.einsum("ij,bjc->bic", lamF, P.reshape(B, T, 66))
            + torch.einsum("ij,bjc->bic", FDt, V_use.reshape(B, T - 1, 66))
        ).reshape(B, T, 22, 3)
        j0 = torch.stack([P[:, :, 0, 0], X[:, :, 0, 1], P[:, :, 0, 2]], dim=-1).unsqueeze(2)
        J_world = torch.cat([j0, X[:, :, 1:]], dim=2)
    else:
        if fuse_mats_b is None:
            lamF_b = torch.zeros(B, T, T, device=h.device, dtype=torch.float32)
            FDt_b = torch.zeros(B, T, max(T - 1, 1), device=h.device, dtype=torch.float32)
            vmask = torch.zeros(B, T, 1, 1, device=h.device, dtype=torch.float32)
            for b, L_ in enumerate(gen):
                L = int(L_)
                lf, fd = get_fuse_mats(L, lam, h.device)
                lamF_b[b, :L, :L] = lf
                FDt_b[b, :L, :L - 1] = fd
                vmask[b, :L] = 1.0
        else:
            lamF_b, FDt_b, vmask = fuse_mats_b
        X = (
            torch.bmm(lamF_b, P.reshape(B, T, 66))
            + torch.bmm(FDt_b, V_use.reshape(B, T - 1, 66))
        ).reshape(B, T, 22, 3)
        j0 = torch.stack([P[:, :, 0, 0], X[:, :, 0, 1], P[:, :, 0, 2]], dim=-1).unsqueeze(2)
        J_world = torch.cat([j0, X[:, :, 1:]], dim=2) * vmask

    dx = J_world[..., 0] - rx_all.unsqueeze(-1)
    dz = J_world[..., 2] - rz_all.unsqueeze(-1)
    q_fused = torch.stack([
        dx * ch.unsqueeze(-1) + dz * sh.unsqueeze(-1),
        J_world[..., 1],
        -dx * sh.unsqueeze(-1) + dz * ch.unsqueeze(-1),
    ], dim=-1)
    return J_world, q_fused


def dct_split_basis(L: int, device: torch.device, dtype=torch.float64):
    """Exact orthonormal DCT-II split: Phi_lo (L, K), Phi_hi (L, L-K), Pi_lo, Pi_hi."""
    key = (int(L), str(device), str(dtype))
    val = _DCT_CACHE.get(key)
    if val is None:
        K = int(npoints_se2(int(L)))
        Phi = sfft.dct(np.eye(int(L), dtype=np.float64), type=2, norm="ortho", axis=0).T
        Phi_lo = torch.from_numpy(Phi[:, :K].copy()).to(device=device, dtype=dtype)
        Phi_hi = torch.from_numpy(Phi[:, K:].copy()).to(device=device, dtype=dtype)
        Pi_lo = Phi_lo @ Phi_lo.T
        Pi_hi = torch.eye(int(L), device=device, dtype=dtype) - Pi_lo
        val = (Phi_lo, Phi_hi, Pi_lo, Pi_hi)
        _DCT_CACHE[key] = val
    return val


def integrate_root_torch(u: torch.Tensor):
    """Exact differentiable PyTorch root integration: u (B, T, 3) -> x, z, H each (B, T)."""
    B, T, _ = u.shape
    zeros = torch.zeros((B, 1), device=u.device, dtype=u.dtype)
    H = torch.cat([zeros, torch.cumsum(2.0 * u[:, :-1, 0], dim=1)], dim=1)
    ch = torch.cos(H[:, 1:])
    sh = torch.sin(H[:, 1:])
    vx, vz = u[:, :-1, 1], u[:, :-1, 2]
    dx = ch * vx - sh * vz
    dz = sh * vx + ch * vz
    x = torch.cat([zeros, torch.cumsum(dx, dim=1)], dim=1)
    z = torch.cat([zeros, torch.cumsum(dz, dim=1)], dim=1)
    return x, z, H


def seg_dist_torch(P0, P1, Q0, Q1, eps=1e-8):
    """Exact differentiable segment-to-segment distance in PyTorch."""
    u = P1 - P0; v = Q1 - Q0; w = P0 - Q0
    a = (u * u).sum(-1); b = (u * v).sum(-1); c = (v * v).sum(-1)
    d = (u * w).sum(-1); e = (v * w).sum(-1)
    D = a * c - b * b
    sm = D < 1e-10
    sN = torch.where(sm, torch.zeros_like(D), b * e - c * d)
    sD = torch.where(sm, torch.ones_like(D), D)
    tN = torch.where(sm, e, a * e - b * d)
    tD = torch.where(sm, c, D)
    ns = sN < 0.0
    sN = torch.where(ns, torch.zeros_like(sN), sN); tN = torch.where(ns, e, tN); tD = torch.where(ns, c, tD)
    gs = sN > sD
    sN = torch.where(gs, sD, sN); tN = torch.where(gs, e + b, tN); tD = torch.where(gs, c, tD)
    nt = tN < 0.0
    tN = torch.where(nt, torch.zeros_like(tN), tN)
    sN = torch.where(nt & (-d < 0.0), torch.zeros_like(sN),
                     torch.where(nt & (-d > a), sD, torch.where(nt, -d, sN)))
    sD = torch.where(nt & (-d >= 0.0) & (-d <= a), a, sD)
    gt = tN > tD
    tN = torch.where(gt, tD, tN); nb = -d + b
    sN = torch.where(gt & (nb < 0.0), torch.zeros_like(sN),
                     torch.where(gt & (nb > a), sD, torch.where(gt, nb, sN)))
    sD = torch.where(gt & (nb >= 0.0) & (nb <= a), a, sD)
    sc = torch.where(sN.abs() < 1e-10, torch.zeros_like(sN), sN / sD.clamp_min(1e-10)).clamp(0.0, 1.0)
    tc = torch.where(tN.abs() < 1e-10, torch.zeros_like(tN), tN / tD.clamp_min(1e-10)).clamp(0.0, 1.0)
    diff = (P0 + sc.unsqueeze(-1) * u) - (Q0 + tc.unsqueeze(-1) * v)
    return torch.sqrt((diff * diff).sum(-1) + eps)


def body_clearance_loss(q_all: torch.Tensor, valid: torch.Tensor = None, margin: float = 0.005,
                        r_min: torch.Tensor = None):
    """Symmetric non-adjacent body-segment clearance residual on (B, T, 22, 3) joints -> (B,)."""
    if r_min is None:
        key = (str(q_all.device), str(q_all.dtype), float(margin))
        r_min = _CLR_R_CACHE.get(key)
        if r_min is None:
            r_min = torch.tensor([r + margin for r in _CLR_R_BASE], device=q_all.device, dtype=q_all.dtype)
            _CLR_R_CACHE[key] = r_min
    d = seg_dist_torch(q_all[:, :, _CLR_PA0], q_all[:, :, _CLR_PA1], q_all[:, :, _CLR_PB0], q_all[:, :, _CLR_PB1])
    viol = F.relu(r_min[None, None, :] - d)
    per_f = (viol * viol).sum(-1)
    if valid is not None:
        per_f = per_f * valid
    return 0.5 * per_f.sum(1)


def make_hint_22(pos_norm: torch.Tensor, axis_mask: torch.Tensor) -> torch.Tensor:
    """(B, T, 22, 3), (B, T, 22, 3) -> (B, T, 132) sparse 22-joint hint tensor."""
    return torch.cat([(pos_norm * axis_mask).flatten(-2), axis_mask.flatten(-2)], dim=-1)


class PoseCleanDenoiser(nn.Module):
    """8-layer Transformer denoiser over [z_pose (12) | u_high (3)] with sparse 22-joint hints (132)."""

    def __init__(self, latent_dim=15, traj_dim=3, hint_dim=HINT_DIM_22,
                 d_model=512, nhead=8, num_layers=8, text_dim=512, dropout=0.1):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.traj_dim = int(traj_dim)
        self.hint_dim = int(hint_dim)
        self.patch = 1
        self.input_proj = nn.Linear(self.latent_dim + self.hint_dim + self.traj_dim, d_model)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Linear(d_model, self.latent_dim),
        )
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(d_model), nn.Linear(d_model, d_model * 4),
            nn.GELU(), nn.Linear(d_model * 4, d_model),
        )
        self.pos_emb = NormalizedTimeEmb(d_model)
        self.length_emb = nn.Sequential(
            nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.text_proj = nn.Linear(text_dim, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

    def forward(self, z_t, t, text_tokens, lengths, traj_cond=None, hint=None, unmasked=False):
        B, T, _ = z_t.shape
        dev = z_t.device
        if traj_cond is None:
            traj_cond = torch.zeros(B, T, self.traj_dim, device=dev, dtype=z_t.dtype)
        if hint is None:
            hint = torch.zeros(B, T, self.hint_dim, device=dev, dtype=z_t.dtype)
        x = torch.cat([z_t, hint, traj_cond], dim=-1)
        if unmasked:
            t_norm = torch.linspace(0.0, 1.0, T, device=dev, dtype=torch.float32)[None] if T > 1 else torch.zeros(1, 1, device=dev)
            len_vals = torch.full((1, 1), float(T) / 196.0, device=dev, dtype=torch.float32)
            h = self.input_proj(x) + self.pos_emb(t_norm) + self.length_emb(len_vals).unsqueeze(1) + self.time_emb(t).unsqueeze(1)
            out = self.decoder(tgt=h, memory=self.text_proj(text_tokens), tgt_key_padding_mask=None)
            return self.out_proj(out)

        lens = torch.as_tensor(lengths, device=dev)
        valid = torch.arange(T, device=dev)[None] < lens[:, None]
        t_norm = _linspace01(lens, T)
        len_vals = (lens.double() / 196.0).float()[:, None]
        h = self.input_proj(x) + self.pos_emb(t_norm) + self.length_emb(len_vals).unsqueeze(1) + self.time_emb(t).unsqueeze(1)
        out = self.decoder(tgt=h, memory=self.text_proj(text_tokens), tgt_key_padding_mask=~valid)
        return self.out_proj(out) * valid[..., None].to(out.dtype)


class PoseCleanDiffusion(nn.Module):
    """v-prediction diffusion over [z_pose (12) | u_high (3)] with sparse 22-joint hints."""

    def __init__(self, latent_dim=15, traj_dim=3, hint_dim=HINT_DIM_22,
                 num_timesteps=200, d_model=512, nhead=8, num_layers=8, text_dim=512):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.traj_dim = int(traj_dim)
        self.hint_dim = int(hint_dim)
        self.patch = 1
        self.num_timesteps = int(num_timesteps)
        self.denoiser = PoseCleanDenoiser(
            latent_dim=latent_dim, traj_dim=traj_dim, hint_dim=hint_dim,
            d_model=d_model, nhead=nhead, num_layers=num_layers, text_dim=text_dim,
        )
        self.null_text = nn.Parameter(torch.zeros(1, 77, text_dim))
        betas = cosine_beta_schedule(num_timesteps)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", ac)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(ac))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - ac))

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sa = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sm = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sa * x0 + sm * noise, noise

    def _v_target(self, x0, noise, t):
        sa = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sm = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sa * noise - sm * x0

    def _v_to_x0(self, x_t, v, t):
        sa = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sm = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sa * x_t - sm * v

    def _v_to_eps(self, x_t, v, t):
        sa = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sm = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sm * x_t + sa * v


@torch.no_grad()
def sample_pose_clean(
    M, jobs, guidance=4.0, g_hi=2.0, num_steps=25, carve_iters=8, carve_gamma=1.0,
    w_self=4.0, margin=0.005, use_map_readout=True, lbfgs_m=5,
):
    """Clean Stage-2 DDIM sampler over [z_pose (12) | u_high (3) in span(Phi_hi)]:
      - Strict orthogonal high-band projection Pi_hi(u_high) (0.000000% low-band leak);
      - Progressive SNR-scheduled L-BFGS carving over [z_pose, Pi_hi u_high] directly through
        the exact differentiable screened-Poisson readout (`decode_fused_world_torch`, lam=0.13);
      - Native diffusion schedule: gamma_t = carve_gamma * sqrt(alpha_bar_t),
        k_t = ceil(carve_iters * alpha_bar_t) with a single step budget K = carve_iters = 8.
    """
    dev = M.device
    pm = M.pose_model
    vae = M.vae
    lat = M.lat
    gen = [int(j["length"]) for j in jobs]
    B, T = len(jobs), max(gen)
    ls = float(M.latent_scale)
    hi_scale = torch.as_tensor(M.u_hi_scale, device=dev, dtype=torch.float32)
    mean = torch.as_tensor(M.mean, device=dev, dtype=torch.float32)
    std = torch.as_tensor(M.std, device=dev, dtype=torch.float32)
    p22_mu = torch.as_tensor(M.p22_mean, device=dev, dtype=torch.float32)
    p22_sd = torch.as_tensor(M.p22_std, device=dev, dtype=torch.float32)

    u_lo_phys = torch.zeros(B, T, 3, device=dev, dtype=torch.float32)
    traj_cond = torch.zeros(B, T, 3, device=dev, dtype=torch.float32)
    pos_hint = torch.zeros(B, T, N_JOINTS, 3, device=dev, dtype=torch.float32)
    mask_hint = torch.zeros(B, T, N_JOINTS, 3, device=dev, dtype=torch.float32)
    noise = torch.zeros(B, T, pm.latent_dim, device=dev, dtype=torch.float32)

    contact_rows, pel_xz_rows = [], []
    for b, j in enumerate(jobs):
        L = int(j["length"])
        u_lo_np = np.asarray(j["traj_phys"][:L, :3], dtype=np.float32)
        u_lo_phys[b, :L] = torch.from_numpy(u_lo_np).to(dev)
        traj_cond[b, :L] = (u_lo_phys[b, :L] - mean[:3]) / std[:3]
        if j.get("noise") is not None and j["noise"].shape[-1] == pm.latent_dim:
            noise[b, :L] = j["noise"][:L].to(dev)
        else:
            g_n = torch.Generator().manual_seed(int(j.get("seed", 0)))
            noise[b, :L] = torch.randn(L, pm.latent_dim, generator=g_n).to(dev)

        x_lo, z_lo = np.asarray(j["traj_x"][:L], np.float64), np.asarray(j["traj_z"][:L], np.float64)
        H_lo = np.concatenate([[0.0], np.cumsum(2.0 * u_lo_np[:-1, 0].astype(np.float64))])

        def put_hint_only(f, jj, w_world):
            if not (0 <= f < L and 0 <= jj < N_JOINTS):
                return
            w = np.asarray(w_world, dtype=np.float64)
            fin = np.isfinite(w)
            if fin[0] and fin[2]:
                dx, dz = w[0] - x_lo[f], w[2] - z_lo[f]
                ch, sh = math.cos(-H_lo[f]), math.sin(-H_lo[f])
                pos_hint[b, f, jj, 0] = float(ch * dx - sh * dz)
                pos_hint[b, f, jj, 2] = float(sh * dx + ch * dz)
                mask_hint[b, f, jj, 0] = 1.0
                mask_hint[b, f, jj, 2] = 1.0
            if fin[1]:
                pos_hint[b, f, jj, 1] = float(w[1])
                mask_hint[b, f, jj, 1] = 1.0

        def put_target(f, jj, w_world, reach=0.0, write_hint=True):
            if not (0 <= f < L and 0 <= jj < N_JOINTS):
                return
            w = np.asarray(w_world, dtype=np.float64)
            fin = np.isfinite(w)
            if not fin.any():
                return
            par = int(_be.PARENTS[jj])
            w_s = np.where(fin, w, 0.0)
            contact_rows.append((b, f, jj, max(par, 0), float(w_s[0]), float(w_s[1]), float(w_s[2]),
                                 float(fin[0]), float(fin[1]), float(fin[2]), float(reach)))
            if write_hint:
                put_hint_only(f, jj, w)

        anc = j.get("anchors") or {}
        carriers = set(j.get("carriers") or ())
        py_map = {}
        world_jts = list(j.get("world_joint_targets") or ())
        has_explicit_wjt = len(world_jts) > 0
        for f_l, j_l, v_l in (j.get("locals") or []):
            f_i, j_i = int(f_l), int(j_l)
            if not (0 <= f_i < L):
                continue
            if j_i == 0:
                py_map[f_i] = float(v_l[1])
            elif (not has_explicit_wjt) and ((f_i, j_i) not in carriers):
                ch, sh = math.cos(H_lo[f_i]), math.sin(H_lo[f_i])
                lx, ly, lz = float(v_l[0]), float(v_l[1]), float(v_l[2])
                world_jts.append((f_i, j_i, [x_lo[f_i] + ch * lx - sh * lz, ly, z_lo[f_i] + sh * lx + ch * lz]))
        for f_p, y_p in (j.get("pelvis_heights") or {}).items():
            f_i = int(f_p)
            if 0 <= f_i < L:
                py_map[f_i] = float(y_p)
        for f_a in sorted(set(anc.keys()) | set(py_map.keys())):
            if f_a in anc and 0 <= f_a < L:
                dx, dz = anc[f_a][0] - x_lo[f_a], anc[f_a][1] - z_lo[f_a]
                ch, sh = math.cos(-H_lo[f_a]), math.sin(-H_lo[f_a])
                pos_hint[b, f_a, 0, 0] = float(ch * dx - sh * dz)
                pos_hint[b, f_a, 0, 2] = float(sh * dx + ch * dz)
                mask_hint[b, f_a, 0, 0] = 1.0
                mask_hint[b, f_a, 0, 2] = 1.0
                pel_xz_rows.append((b, f_a, float(anc[f_a][0]), float(anc[f_a][1])))
            if f_a in py_map and 0 <= f_a < L:
                pos_hint[b, f_a, 0, 1] = float(py_map[f_a])
                mask_hint[b, f_a, 0, 1] = 1.0
                contact_rows.append((b, f_a, 0, 0, 0.0, float(py_map[f_a]), 0.0, 0.0, 1.0, 0.0, 0.0))

        contacts = list(j.get("contacts") or ())
        held = {(int(c[0]), int(c[1])) for c in contacts}
        hinted_jt = set()
        for f_t, j_t, w_t in world_jts:
            fi, ji = int(f_t), int(j_t)
            hinted_jt.add((fi, ji))
            if (fi, ji) not in held:
                put_target(fi, ji, w_t, 0.0, write_hint=True)
            else:
                put_hint_only(fi, ji, w_t)
        for c in contacts:
            fi, ji = int(c[0]), int(c[1])
            put_target(fi, ji, c[2], float(c[3]) if len(c) > 3 else 0.0, write_hint=((fi, ji) not in hinted_jt))

    pos_norm = (pos_hint - p22_mu[None, None]) / p22_sd[None, None]
    hint = make_hint_22(pos_norm, mask_hint)
    text = M.clip.encode_tokens([j["text"] for j in jobs]).float().to(dev)

    has_contacts = len(contact_rows) > 0
    has_pel_xz = len(pel_xz_rows) > 0
    has_anchors = has_pel_xz or any(bool(j.get("headings")) for j in jobs)
    has_any_constraint = has_contacts or has_anchors
    has_self = has_any_constraint and (float(w_self) > 0.0)
    do_carve = has_any_constraint and (int(carve_iters) > 0) and (float(carve_gamma) > 0.0) and (has_contacts or has_pel_xz or has_self)

    lens_t = torch.as_tensor(gen, device=dev)
    pad = torch.arange(T, device=dev)[None] >= lens_t[:, None]
    valid = (~pad).float()
    fuse_lam = 0.13 if use_map_readout else None

    if do_carve:
        idx_pv = torch.tensor([3] + list(range(4, 67)) + list(range(193, 259)), device=dev, dtype=torch.long)
        W_pv = vae.motion_output.weight.detach()[idx_pv].float() * std[idx_pv][:, None]
        b_pv = vae.motion_output.bias.detach()[idx_pv].float() * std[idx_pv] + mean[idx_pv]
        cond_h = vae.dec_pos[:, :T, :]
        if has_contacts:
            cb = torch.tensor([r[0] for r in contact_rows], device=dev, dtype=torch.long)
            cf = torch.tensor([r[1] for r in contact_rows], device=dev, dtype=torch.long)
            cj = torch.tensor([r[2] for r in contact_rows], device=dev, dtype=torch.long)
            cp = torch.tensor([r[3] for r in contact_rows], device=dev, dtype=torch.long)
            cw = torch.tensor([[r[4], r[5], r[6]] for r in contact_rows], device=dev, dtype=torch.float32)
            cm = torch.tensor([[r[7], r[8], r[9]] for r in contact_rows], device=dev, dtype=torch.float32)
            cr = torch.tensor([r[10] for r in contact_rows], device=dev, dtype=torch.float32)
        if has_pel_xz:
            pb = torch.tensor([r[0] for r in pel_xz_rows], device=dev, dtype=torch.long)
            pf = torch.tensor([r[1] for r in pel_xz_rows], device=dev, dtype=torch.long)
            pw = torch.tensor([[r[2], r[3]] for r in pel_xz_rows], device=dev, dtype=torch.float32)

    Pi_hi_by_L = {L: dct_split_basis(L, dev, dtype=torch.float32)[3] for L in set(gen)}
    Pi_hi_b = torch.zeros(B, T, T, device=dev, dtype=torch.float32)
    for b, L in enumerate(gen):
        Pi_hi_b[b, :L, :L] = Pi_hi_by_L[L]

    fuse_mats_b = None
    if do_carve and fuse_lam is not None and not all(int(L) == T for L in gen):
        lamF_b = torch.zeros(B, T, T, device=dev, dtype=torch.float32)
        FDt_b = torch.zeros(B, T, max(T - 1, 1), device=dev, dtype=torch.float32)
        for b, L in enumerate(gen):
            lf, fd = get_fuse_mats(L, fuse_lam, dev)
            lamF_b[b, :L, :L] = lf
            FDt_b[b, :L, :L - 1] = fd
        fuse_mats_b = (lamF_b, FDt_b, valid[:, :, None, None])

    def proj_hi(zh):
        return torch.bmm(Pi_hi_b, zh)

    def carve_step(z0, n_it: int, gamma_val: float):
        # 1. Exact orthogonal high-band subspace projection Pi_hi(u_high) (0.000000% low-band leak)
        z0[..., lat:lat + 3] = proj_hi(z0[..., lat:lat + 3].float()).to(z0.dtype)
        if n_it <= 0 or gamma_val <= 1e-4 or not (has_contacts or has_pel_xz or has_self):
            return

        # 2. Progressive two-loop L-BFGS carving on [z_pose, Pi_hi u_high] through exact readout
        with torch.enable_grad():
            zl = z0[..., :lat].detach().float().clone().requires_grad_(True)
            zh = z0[..., lat:lat + 3].detach().float().clone().requires_grad_(True)
            S_hist, Y_hist, RHO_hist = [], [], []
            prev_x = prev_g = None
            for _ in range(n_it):
                u_tot = u_lo_phys + zh / hi_scale
                rx_all, rz_all, H_all = integrate_root_torch(u_tot)
                h = vae.decoder(vae.dec_z_proj(zl / ls) + cond_h, src_key_padding_mask=pad)
                J_world, q_all = decode_fused_world_torch(h, W_pv, b_pv, rx_all, rz_all, H_all, gen, lam=fuse_lam, fuse_mats_b=fuse_mats_b)

                f = torch.zeros(B, device=dev, dtype=torch.float32)
                if has_contacts:
                    pk = J_world[cb, cf, cj]
                    if (cr != 0.0).any():
                        pp = J_world[cb, cf, cp]
                        ev = pk - pp
                        pt = pk + cr[:, None] * (ev / ev.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    else:
                        pt = pk
                    f = f.index_add(0, cb, 0.5 * (((pt - cw) ** 2) * cm).sum(-1))
                if has_pel_xz:
                    p_cur = torch.stack([rx_all[pb, pf], rz_all[pb, pf]], dim=-1)
                    f = f.index_add(0, pb, 0.5 * ((p_cur - pw) ** 2).sum(-1))
                if has_self:
                    f = f + float(w_self) * body_clearance_loss(q_all, valid=valid, margin=margin)
                if float(f.max().detach()) < 1e-10:
                    break

                gl, gh = torch.autograd.grad(f.sum(), (zl, zh))
                gl = gl.masked_fill(pad[..., None], 0.0)
                gh = proj_hi(gh.masked_fill(pad[..., None], 0.0))
                x_cur = torch.cat([zl, zh], dim=-1).reshape(B, -1).detach()
                g_cur = torch.cat([gl, gh], dim=-1).reshape(B, -1).detach()

                if prev_x is not None:
                    s_k, y_k = x_cur - prev_x, g_cur - prev_g
                    sy = (s_k * y_k).sum(-1)
                    rho_k = torch.where(sy > 1e-8, 1.0 / sy.clamp_min(1e-8), torch.zeros_like(sy))
                    S_hist.append(s_k); Y_hist.append(y_k); RHO_hist.append(rho_k)
                    if len(S_hist) > int(lbfgs_m):
                        S_hist.pop(0); Y_hist.pop(0); RHO_hist.pop(0)

                q = g_cur.clone()
                alphas = []
                for s_i, y_i, rho_i in zip(reversed(S_hist), reversed(Y_hist), reversed(RHO_hist)):
                    a_i = rho_i * (s_i * q).sum(-1)
                    alphas.append(a_i)
                    q = q - a_i[:, None] * y_i
                polyak_r = (2.0 * float(gamma_val) * f / ((g_cur * g_cur).sum(-1) + 1e-4))[:, None] * g_cur
                if S_hist:
                    sy_l = (S_hist[-1] * Y_hist[-1]).sum(-1)
                    yy_l = (Y_hist[-1] * Y_hist[-1]).sum(-1)
                    r = torch.where(sy_l > 1e-8, sy_l / yy_l.clamp_min(1e-8), torch.ones_like(sy_l)).clamp(1e-3, 1e3)[:, None] * q
                else:
                    r = polyak_r
                for (s_i, y_i, rho_i), a_i in zip(zip(S_hist, Y_hist, RHO_hist), reversed(alphas)):
                    r = r + (a_i - rho_i * (y_i * r).sum(-1))[:, None] * s_i
                gd = (g_cur * r).sum(-1)
                step_vec = torch.where((gd > 0)[:, None], float(gamma_val) * r, polyak_r)
                step_vec = torch.where((f > 1e-10)[:, None], step_vec, torch.zeros_like(step_vec))

                prev_x, prev_g = x_cur, g_cur
                x_nxt = (x_cur - step_vec).reshape(B, T, lat + 3)
                zl = x_nxt[..., :lat].detach().requires_grad_(True)
                zh = proj_hi(x_nxt[..., lat:lat + 3]).detach().requires_grad_(True)
        z0[..., :lat] = zl.detach().clamp(-6.0, 6.0).to(z0.dtype)
        z0[..., lat:lat + 3] = zh.detach().clamp(-12.0, 12.0).to(z0.dtype)

    z = noise.clone()
    for i, l in enumerate(gen):
        if l < T:
            z[i, l:] = 0.0
    steps = torch.linspace(pm.num_timesteps - 1, 0, int(num_steps), device=dev).long()
    null = pm.null_text.expand(B, -1, -1).to(text)
    cat = lambda a: None if a is None else torch.cat([a, a], 0)
    need_cfg = (guidance != 1.0) or (g_hi != 1.0)

    for idx in range(len(steps)):
        t = steps[idx].expand(B)
        if not need_cfg:
            v = pm.denoiser(z, t, text, gen, traj_cond=traj_cond, hint=hint)
        else:
            v_both = pm.denoiser(
                torch.cat([z, z], 0), torch.cat([t, t], 0),
                torch.cat([text, null], 0), gen + gen,
                traj_cond=cat(traj_cond), hint=cat(hint),
            )
            v_c, v_u = v_both[:B], v_both[B:]
            if g_hi == guidance:
                v = v_u + guidance * (v_c - v_u)
            else:
                v = torch.empty_like(v_c)
                v[..., :lat] = v_u[..., :lat] + guidance * (v_c[..., :lat] - v_u[..., :lat])
                v[..., lat:] = v_u[..., lat:] + g_hi * (v_c[..., lat:] - v_u[..., lat:])
        z0 = pm._v_to_x0(z, v, t)
        z0[..., :lat].clamp_(-6.0, 6.0)
        z0[..., lat:].clamp_(-12.0, 12.0)
        if do_carve:
            a_t = pm.alphas_cumprod[steps[idx]].view(1, 1, 1)
            a_bar = float(a_t.item())
            carve_step(z0, int(math.ceil(float(carve_iters) * a_bar)), float(carve_gamma) * math.sqrt(a_bar))
            eps = (z - a_t.sqrt() * z0) / (1.0 - a_t).clamp(min=1e-8).sqrt()
        else:
            eps = pm._v_to_eps(z, v, t)
            if idx + 1 == len(steps):
                z0[..., lat:lat + 3] = proj_hi(z0[..., lat:lat + 3].float()).to(z0.dtype)
        if idx + 1 < len(steps):
            a_prev = pm.alphas_cumprod[steps[idx + 1]].view(1, 1, 1)
            z = a_prev.sqrt() * z0 + (1.0 - a_prev).clamp(min=0).sqrt() * eps
        else:
            z = z0
        for i, l in enumerate(gen):
            if l < T:
                z[i, l:] = 0.0

    dec = vae.decode(z[..., :lat] / ls, gen, traj_cond=None).cpu().numpy()
    u_hi_out = (z[..., lat:lat + 3].float() / hi_scale).cpu().numpy()
    u_lo_out = u_lo_phys.cpu().numpy()
    out = []
    for i, j in enumerate(jobs):
        L = gen[i]
        m = (dec[i, :L] * M.std + M.mean).astype(np.float64)
        m[:, :3] = u_lo_out[i, :L] + u_hi_out[i, :L]
        if use_map_readout:
            m = _PM.fuse_body_relative(m, lam=0.13)
        out.append(m.astype(np.float32))
    return out
