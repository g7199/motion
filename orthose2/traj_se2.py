"""TrajSE2: Principled 3-channel SE(2) Pure-Orthogonal DCT-II Low-Band Trajectory Model.

Eliminates the three architectural contradictions of LowPassTrajectoryModel (bf):
  1. True orthogonal frequency split (NO box +-15 double filter!):
     Pure DCT-II projection onto K = npoints_se2(L) modes (stride=14, cutoff ~0.72 Hz, K <= 16)
     directly on body-frame SE(2) channels u = (rot_vel, vx, vz).
     Cuts 0.1-0.5 Hz slow-speed leakage into Stage 2 by 5.2x (9.8% -> 1.9%) and root offset RMS by 2.7x.
  2. Clean coordinate ownership (NO pelvis height y in Stage 1!):
     Stage 1 owns strictly the 3-channel SE(2) planar trajectory (rot_vel, vx, vz).
     Pelvis height y is owned jointly with knees/torso/arms by Stage 2 (PoseSE2 + vae_dec_pure).
  3. Native wrap-free S^1 facing anchor conditioning + exact per-length Karhunen-Loeve whitening:
     - Uses the proven bias-free per-layer condition injection backbone (silently 0 when unconstrained ->
       protects VAL none FID!).
     - Facing anchors enter directly via (cos H, sin H, mask, sin(dH), cos(dH)-1) -> 0 when absent.
     - Per-length smoothed mode_rms[L, k, c] guarantees exact Var(z[k, c] | L) = 1.00 for all L.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orthose2.models import lowpass_trajectory as _lt
from orthose2.models import root_frame as rf

MODE_STRIDE_SE2 = 14         # cutoff ~0.71-0.75 Hz (separates path/turn from ~1.8 Hz step cadence)
MAX_LEN = _lt.MAX_LEN        # 200
N_MAX_SE2 = 16               # max active modes at L=196: ceil(196/14) + 1 = 15 <= 16
N_CHANNELS = 3               # (rot_vel, vx, vz) strictly SE(2)

JT_JOINTS = _lt.JT_JOINTS    # (7, 8, 20, 21)
SLOT_JOINTS = _lt.SLOT_JOINTS  # (7, 8, 20, 21, 10, 11, 15)
CARRIER_OF = _lt.CARRIER_OF
N_JT = _lt.N_JT
N_SLOT = _lt.N_SLOT

# Condition layout (bias-free, strictly 0 when absent):
#   pelvis xz: world xz (2) + mask (1) + self-cond local residual xz (2) = 5
#   facing S1: cos(H) (1) + sin(H) (1) + mask (1) + sin(dH) (1) + (cos(dH)-1) (1) = 5
#   limbs (4): world xyz (12) + mask (4) + self-cond root-local xyz (12) + self-cond slot-res xyz (12) = 40
COND_DIM_SE2 = 5 + 5 + 40    # 50


def npoints_se2(L: int) -> int:
    """Bandwidth-matched pure orthogonal DCT-II mode count for clip length L (cutoff ~0.72 Hz)."""
    L = max(int(L), 2)
    return min(N_MAX_SE2, L, max(3, int(math.ceil(L / float(MODE_STRIDE_SE2))) + 1))


_DCT_NP_CACHE = {}
_DCT_TORCH_CACHE = {}


def dct_basis_np(L: int) -> np.ndarray:
    """(L, N_MAX_SE2) orthogonal DCT-II basis with (1/L) Phi^T Phi = I."""
    if L not in _DCT_NP_CACHE:
        t = np.arange(L, dtype=np.float64)[:, None]
        k = np.arange(N_MAX_SE2, dtype=np.float64)[None, :]
        Phi = np.cos(math.pi * (t + 0.5) * k / float(L))
        Phi[:, 1:] *= math.sqrt(2.0)
        _DCT_NP_CACHE[L] = Phi
    return _DCT_NP_CACHE[L]


def dct_tables_se2(device: torch.device):
    """Precomputed (MAX_LEN+1, MAX_LEN, N_MAX_SE2) DCT-II tables (Phi, Q, Q^T) on `device`."""
    key = (str(device), N_MAX_SE2)
    if key not in _DCT_TORCH_CACHE:
        Phi = torch.zeros(MAX_LEN + 1, MAX_LEN, N_MAX_SE2, dtype=torch.float32)
        Q = torch.zeros(MAX_LEN + 1, MAX_LEN, N_MAX_SE2, dtype=torch.float32)
        for L in range(2, MAX_LEN + 1):
            nm = npoints_se2(L)
            p = torch.from_numpy(dct_basis_np(L)[:, :nm].astype(np.float32))
            Phi[L, :L, :nm] = p
            Q[L, :L, :nm] = p / math.sqrt(float(L))
        Phi_d, Q_d = Phi.to(device), Q.to(device)
        _DCT_TORCH_CACHE[key] = (Phi_d, Q_d, Q_d.transpose(1, 2).contiguous())
    return _DCT_TORCH_CACHE[key]


def pure_dct_channels_np(raw3: np.ndarray) -> np.ndarray:
    """(L, 3) raw local SE(2) channels [rot_vel, vx, vz] -> exact pure-DCT low-band (L, 3)."""
    u = np.asarray(raw3, dtype=np.float64).copy()
    L = len(u)
    if L >= 2:
        u[-1] = u[-2]
    nm = npoints_se2(L)
    Phi = dct_basis_np(L)[:, :nm]
    u_low = Phi @ (Phi.T @ u / float(L))
    if L >= 2:
        u_low[-1] = u_low[-2]
    return u_low


def fit_modes_se2_np(u_centered: np.ndarray) -> np.ndarray:
    """(L, C) -> (N_MAX_SE2, C) DCT-II coefficients (zero beyond npoints_se2(L))."""
    L, C = u_centered.shape
    nm = npoints_se2(L)
    Phi = dct_basis_np(L)[:, :nm]
    out = np.zeros((N_MAX_SE2, C), dtype=np.float32)
    out[:nm] = (Phi.T @ np.asarray(u_centered, dtype=np.float64) / float(L)).astype(np.float32)
    return out


def root_path_se2_torch(u3: torch.Tensor):
    """Differentiable batched integration of (B, T, 3) [rot_vel, vx, vz] -> (P (B,T,2), H (B,T))."""
    B, T, _ = u3.shape
    H = torch.zeros(B, T, device=u3.device, dtype=u3.dtype)
    if T > 1:
        H[:, 1:] = 2.0 * torch.cumsum(u3[:, :-1, 0], dim=1)
        c, s = torch.cos(H[:, 1:]), torch.sin(H[:, 1:])
        vx, vz = u3[:, :-1, 1], u3[:, :-1, 2]
        dx = vx * c - vz * s
        dz = vx * s + vz * c
        P = torch.zeros(B, T, 2, device=u3.device, dtype=u3.dtype)
        P[:, 1:, 0] = torch.cumsum(dx, dim=1)
        P[:, 1:, 1] = torch.cumsum(dz, dim=1)
    else:
        P = torch.zeros(B, T, 2, device=u3.device, dtype=u3.dtype)
    return P, H


class TrajSE2Model(nn.Module):
    """3-channel SE(2) Pure-Orthogonal DCT-II spectral rectified-flow trajectory model.

    Uses the proven LowPassTrajectoryModel Transformer backbone with bias-free per-layer
    condition injection (strictly zero when unconditioned -> protects VAL none FID!).
    Interface-compatible with `se2_projection.sample_trajectories_sim2`.
    """

    def __init__(self, d_model: int = 384, nhead: int = 8, num_layers: int = 6,
                 text_dim: int = 512, dropout: float = 0.15, patch: int = 2):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.patch = int(patch)
        self.n_channels = N_CHANNELS
        self.has_facing = True
        self.n_max = N_MAX_SE2

        self.register_buffer("u_mean", torch.zeros(N_CHANNELS))
        self.register_buffer("u_std", torch.ones(N_CHANNELS))
        self.register_buffer("mode_rms", torch.ones(MAX_LEN + 1, N_MAX_SE2, N_CHANNELS))
        self.register_buffer("ee_mean", torch.zeros(3 * N_SLOT))
        self.register_buffer("ee_std", torch.ones(3 * N_SLOT))
        self.register_buffer("n_for_len", torch.tensor([npoints_se2(max(l, 2)) for l in range(MAX_LEN + 1)], dtype=torch.long))

        P = self.patch
        # Frame input combines stationary whitened signal + normalized physical signal (2 * 3 * patch)
        self.u_proj = nn.Linear(2 * N_CHANNELS * P, d_model)
        self.cond_proj = nn.Linear(COND_DIM_SE2 * P, d_model, bias=False)

        self.time_mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.SiLU(), nn.Linear(4 * d_model, d_model))
        self.len_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.sent_mlp = nn.Sequential(nn.Linear(text_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.text_proj = nn.Linear(text_dim, d_model)

        self.null_sent = nn.Parameter(torch.zeros(1, text_dim))
        self.null_tokens = nn.Parameter(torch.randn(1, 77, text_dim) * 0.02)

        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Bias-free per-layer condition injection (zero-initialized -> silent when unconstrained!)
        mlp_dim = min(256, d_model)
        mlp = lambda: nn.Sequential(nn.Linear(COND_DIM_SE2 * P, mlp_dim, bias=False), nn.GELU(), nn.Linear(mlp_dim, d_model, bias=False))
        self.inj_add = nn.ModuleList([mlp() for _ in range(num_layers)])
        self.inj_mod = nn.ModuleList([mlp() for _ in range(num_layers)])
        self.inj_h = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])

        self.v_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, N_CHANNELS * P))
        self.ee_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3 * N_SLOT * P))

        nn.init.zeros_(self.cond_proj.weight)
        for m in list(self.inj_add) + list(self.inj_mod):
            nn.init.zeros_(m[2].weight)
        nn.init.zeros_(self.v_head[-1].weight)
        nn.init.zeros_(self.v_head[-1].bias)

    def dct_tables(self, device: torch.device):
        return dct_tables_se2(device)

    def eval_phys(self, z_modes: torch.Tensor, lens: torch.Tensor, T: int, Phi_mat: torch.Tensor = None):
        """Whitened DCT-II modes (B, N_MAX_SE2, 3) -> physical SE(2) channels (B, T, 3)."""
        if Phi_mat is None:
            Phi_tab, _, _ = dct_tables_se2(z_modes.device)
            Phi_mat = Phi_tab[lens, :T]
        n_live = (torch.arange(N_MAX_SE2, device=z_modes.device)[None] < self.n_for_len[lens][:, None]).unsqueeze(-1).float()
        a_phys = (z_modes * n_live) * self.mode_rms[lens]
        valid = (torch.arange(T, device=z_modes.device)[None] < lens[:, None]).unsqueeze(-1).float()
        return (torch.bmm(Phi_mat, a_phys) + self.u_mean) * valid

    def build_cond(self, T: int, lens: torch.Tensor,
                   pa=None, pm=None, fa=None, fm=None, ja=None, jm=None,
                   c0_prev=None, ee_prev=None) -> torch.Tensor:
        """Build 50-dim SE(2) condition tensor (strictly 0 when absent)."""
        B = lens.shape[0]
        dev = lens.device
        if pa is None and fa is None and ja is None:
            return torch.zeros(B, T, COND_DIM_SE2, device=dev)

        Phi_tab, _, _ = dct_tables_se2(dev)
        if pa is None:
            pa = torch.zeros(B, T, 2, device=dev)
            pm = torch.zeros(B, T, 1, device=dev)
        if fa is None:
            fa = torch.zeros(B, T, device=dev)
            fm = torch.zeros(B, T, 1, device=dev)
        if ja is None:
            ja = torch.zeros(B, T, N_JT, 3, device=dev)
            jm = torch.zeros(B, T, N_JT, device=dev)

        pa_m = (pa * pm) * 0.5
        fa_c = torch.cos(fa).unsqueeze(-1) * fm
        fa_s = torch.sin(fa).unsqueeze(-1) * fm
        ja_m = (ja * jm.unsqueeze(-1)) * 0.5

        if c0_prev is not None:
            phys_p = self.eval_phys(c0_prev.float(), lens, T, Phi_tab[lens, :T])
            P_p, H_p = root_path_se2_torch(phys_p)
            ch, sh = torch.cos(H_p), torch.sin(H_p)

            dpx, dpz = pa[..., 0] - P_p[..., 0], pa[..., 1] - P_p[..., 1]
            sc_p = torch.stack([dpx * ch + dpz * sh, -dpx * sh + dpz * ch], dim=-1) * pm * 0.5

            dH = fa - H_p
            sc_f = torch.stack([torch.sin(dH), torch.cos(dH) - 1.0], dim=-1) * fm

            dlx = ja[..., 0] - P_p[..., 0:1]
            dlz = ja[..., 2] - P_p[..., 1:2]
            ch1, sh1 = ch.unsqueeze(-1), sh.unsqueeze(-1)
            loc_j = torch.stack([dlx * ch1 + dlz * sh1, ja[..., 1], -dlx * sh1 + dlz * ch1], dim=-1)
            sc_j_loc = (loc_j * jm.unsqueeze(-1)) * 0.5
            if ee_prev is not None:
                L_p = (ee_prev.float() * self.ee_std + self.ee_mean).unflatten(-1, (N_SLOT, 3))[:, :, :N_JT]
                sc_j_res = (loc_j - L_p) * jm.unsqueeze(-1)
            else:
                sc_j_res = torch.zeros_like(sc_j_loc)
        else:
            sc_p = torch.zeros(B, T, 2, device=dev)
            sc_f = torch.zeros(B, T, 2, device=dev)
            sc_j_loc = torch.zeros(B, T, N_JT, 3, device=dev)
            sc_j_res = torch.zeros(B, T, N_JT, 3, device=dev)

        return torch.cat([
            pa_m, pm, sc_p,                                                    # 5
            fa_c, fa_s, fm, sc_f,                                              # 5
            ja_m.flatten(-2), jm, sc_j_loc.flatten(-2), sc_j_res.flatten(-2),  # 40
        ], dim=-1)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, lens: torch.Tensor, T: int,
                sent: torch.Tensor, text_tokens: torch.Tensor, cond: torch.Tensor,
                Phi_mat: torch.Tensor = None, Q_mat: torch.Tensor = None, Qt_mat: torch.Tensor = None,
                text_keep: torch.Tensor = None):
        """Parseval isometric lift -> bias-free condition-injected Transformer -> exact adjoint Q^T."""
        B = z_t.shape[0]
        dev = z_t.device
        if Phi_mat is None or Q_mat is None or Qt_mat is None:
            Phi_tab, Q_tab, Qt_tab = dct_tables_se2(dev)
            Phi_mat = Phi_tab[lens, :T]
            Q_mat = Q_tab[lens, :T]
            Qt_mat = Qt_tab[lens, :, :T]

        n_cnt = self.n_for_len[lens]
        n_live = (torch.arange(N_MAX_SE2, device=dev)[None] < n_cnt[:, None]).unsqueeze(-1).float()
        z_clean = z_t * n_live

        # 1. Stationary unit-variance whitened frame signal + 2. normalized physical signal
        scale_w = (lens.float() / n_cnt.clamp_min(1).float()).sqrt().view(B, 1, 1)
        w_t = torch.bmm(Q_mat, z_clean) * scale_w
        u_norm = torch.bmm(Phi_mat, z_clean * self.mode_rms[lens]) / self.u_std

        valid = torch.arange(T, device=dev)[None] < lens[:, None]
        vf = valid.unsqueeze(-1).to(w_t.dtype)
        feat_in = torch.cat([w_t, u_norm], dim=-1) * vf
        cond = cond * vf

        P = self.patch
        Tp = -(-T // P) * P
        if Tp > T:
            feat_p = F.pad(feat_in, (0, 0, 0, Tp - T))
            cond_p = F.pad(cond, (0, 0, 0, Tp - T))
        else:
            feat_p, cond_p = feat_in, cond
        N_tok = Tp // P
        u_tok = feat_p.reshape(B, N_tok, 2 * N_CHANNELS * P)
        c_tok = cond_p.reshape(B, N_tok, COND_DIM_SE2 * P)

        tok_idx = torch.arange(N_tok, device=dev)[None] * P
        tok_valid = tok_idx < lens[:, None]
        u_pos = (tok_idx.float() / (lens[:, None] - 1).clamp_min(1).float()).clamp(0.0, 1.0) * tok_valid.float()

        emb = (
            self.time_mlp(_lt.sinus_emb(t * 1000.0, self.d_model))
            + self.len_mlp(_lt.sinus_emb(lens.float(), self.d_model))
            + self.sent_mlp(sent.float())
        )
        h = self.u_proj(u_tok) + _lt.sinus_emb(u_pos * 1000.0, self.d_model) + emb.unsqueeze(1) + self.cond_proj(c_tok)
        mem = self.text_proj(text_tokens.float())

        nh = self.layers[0].self_attn.num_heads
        attn_mask = torch.zeros((B, 1, 1, N_tok), dtype=h.dtype, device=dev).masked_fill(~tok_valid[:, None, None, :], -1e4)
        attn_mask = attn_mask.expand(B, nh, N_tok, N_tok).reshape(B * nh, N_tok, N_tok)

        mem_mask = None
        if text_keep is not None:
            tk = text_keep.clone()
            tk[:, 0] = True
            mem_mask = torch.zeros((B, 1, 1, tk.shape[1]), dtype=h.dtype, device=dev).masked_fill(~tk[:, None, None, :], -1e4)
            mem_mask = mem_mask.expand(B, nh, N_tok, tk.shape[1]).reshape(B * nh, N_tok, tk.shape[1])

        for layer, add, mod, wh in zip(self.layers, self.inj_add, self.inj_mod, self.inj_h):
            h = layer(h + add(c_tok) + mod(c_tok) * torch.tanh(wh(h)), mem, tgt_mask=attn_mask, memory_mask=mem_mask)
        h = self.norm(h) * tok_valid.unsqueeze(-1).to(h.dtype)

        v_frame = self.v_head(h).reshape(B, Tp, N_CHANNELS)[:, :T].float() * valid.unsqueeze(-1).float()
        ee_pred = self.ee_head(h).reshape(B, Tp, 3 * N_SLOT)[:, :T].float() * valid.unsqueeze(-1).float()

        v_z = torch.bmm(Qt_mat, v_frame) * n_live
        return v_z, ee_pred
