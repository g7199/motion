"""Low-frequency root trajectory generation in the whitened local-frame spectral subspace.

Principle (100% local coordinate frame + integration):
  The root's position low-pass path (x, z, heading, height; +-15-frame box filter
  with point-symmetric boundaries) corresponds one-to-one via root_frame.channels
  to smooth body-frame root channels u(t) = (rot_vel, vx, vz, height).

  Expanding u(t) - u_mean = Phi_L (sigma_mode * z) in the bandwidth-matched
  orthogonal Discrete Cosine Transform (DCT-II) basis Phi_L (K <= 20 modes,
  wavelength >= 20 frames, (1/L) Phi_L^T Phi_L = I) and whitening each mode by its
  empirical root-mean-square amplitude sigma_mode yields z ~ N(0, I) across every
  frequency mode and channel:

    1. Exact local-frame non-holonomic coupling: guidance acts on local turn rate
       and body-frame velocity, so heading and travel turn together on integration
       with zero lateral crab-walk and exact start gauge (x[0] = z[0] = H[0] = 0);
    2. Exact Parseval isometry & Karhunen-Loeve whitening: Q_L = Phi_L / sqrt(L)
       has unit singular values across all modes (condition number 1.00), avoiding
       the >3000x mode-variance skew of unwhitened spline knots;
    3. Unified Mahalanobis Gauss-Newton projection: at each sampling step, clean
       estimates (z_root, z_slot) are refined in the same whitened low-pass basis
       with quadrature-normalized target weights, smoothly partitioning limb vs
       root motion across both sparse keyframes and contiguous spans.

  A pelvis FLOOR anchor (a waypoint, a stand point: no height) cannot be a hint of the pose stage -- its pelvis slot
  holds all three coordinates -- so the trajectory stage meets it: the finished plan is projected onto the floor
  anchors and the facings (project_plan: the posterior mean of the whitened modes given the targets, the root's high
  band as their noise). A pelvis target with its height stays with the carve above and the pose stage.

  Conditioning uses strictly the 5 allowed hint slots: pelvis (0) and the four
  limb end-effectors JT_JOINTS = (7, 8, 20, 21). An auxiliary head regresses clean
  body-frame positions of SLOT_JOINTS = (7, 8, 20, 21, 10, 11, 15) so targets on
  toes (10, 11) or the head (15) never enter the network directly, reaching both
  stages through their anatomical carrier (ankle 7/8, pelvis 0).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import root_frame as rf

W_LP = 15                                       # low-pass box half-window (frames)
MODE_STRIDE = 10                                # min half-wavelength (frames) -> period >= 20 frames
MAX_LEN = 200                                   # max sequence length supported
N_MAX = 20                                      # max spectral modes at 196 frames
QUAD_TAU = 10.0                                 # quadrature correlation scale (frames)
MAX_LAG = 96                                    # lags (frames) the high band's covariance is kept for (dataset/LowBandCov.npz)

JT_JOINTS = (7, 8, 20, 21)                      # strictly 4 limb condition slots (+ pelvis 0 = 5 total)
SLOT_JOINTS = JT_JOINTS + (10, 11, 15)          # predicted body-frame slots (+ toes, head for carrier)
CARRIER_OF = {10: 7, 11: 8, 15: 0}
N_JT = len(JT_JOINTS)                           # 4
N_SLOT = len(SLOT_JOINTS)                       # 7

# Condition dimensions per frame (zero when absent; bias-free projections):
# pelvis: world xz (2) + xz_mask (1) + height y (1) + y_mask (1) + self-cond local xz (2) + local y (1) = 8
# limbs:  world xyz (12) + mask (4) + self-cond root-local xyz (12) + self-cond slot-residual xyz (12) = 40
COND_DIM = 8 + 40                               # 48


def npoints(L: int) -> int:
    """Bandwidth-matched active DCT-II mode count for clip length L (wavelength >= 20 frames)."""
    L = max(int(L), 2)
    return min(N_MAX, L, max(4, int(math.ceil(L / float(MODE_STRIDE))) + 2))


def box_odd_np(y: np.ndarray, w: int = W_LP) -> np.ndarray:
    """1-D +-w box filter with point-symmetric reflection (preserves endpoints y[0], y[-1])."""
    k = min(w, len(y) - 1)
    if k <= 0:
        return np.asarray(y, dtype=np.float64).copy()
    p = np.pad(np.asarray(y, dtype=np.float64), k, mode="reflect", reflect_type="odd")
    return np.convolve(p, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def lowpass_path_np(raw4: np.ndarray) -> np.ndarray:
    """(L, 4) physical root channels -> (L, 4) low-pass path [x, z, H, y]."""
    x, z, H = rf.path(raw4[:, 0], raw4[:, 1], raw4[:, 2])
    return np.stack([box_odd_np(x), box_odd_np(z), box_odd_np(H), box_odd_np(raw4[:, 3])], axis=1)


def path_to_channels_np(P: np.ndarray) -> np.ndarray:
    """(L, 4) path [x, z, H, y] -> (L, 4) physical local root channels [rot_vel, vx, vz, y]."""
    rv, vx, vz = rf.channels(P[:, 0], P[:, 1], P[:, 2], (0.0, 0.0, 0.0))
    out = np.stack([rv, vx, vz, P[:, 3]], axis=1)
    if len(out) >= 2:
        out[-1, :3] = out[-2, :3]
    return out


def lowpass_channels_np(raw4: np.ndarray) -> np.ndarray:
    """(L, 4) physical root channels -> (L, 4) physical local channels of its position low-pass."""
    return path_to_channels_np(lowpass_path_np(raw4))


_DCT_NP_CACHE = {}
_DCT_TORCH_CACHE = {}


def _dct_np(L: int) -> np.ndarray:
    """Amplitude-normalized DCT-II basis Phi_L (L, N_MAX) float64 with (1/L) Phi_L^T Phi_L = I_{n(L)}."""
    L = max(int(L), 2)
    if L not in _DCT_NP_CACHE:
        nm = npoints(L)
        t = np.arange(L, dtype=np.float64)[:, None]
        k = np.arange(nm, dtype=np.float64)[None, :]
        Phi = np.cos(math.pi * (t + 0.5) * k / L)
        if nm > 1:
            Phi[:, 1:] *= math.sqrt(2.0)
        out = np.zeros((L, N_MAX), dtype=np.float64)
        out[:, :nm] = Phi
        _DCT_NP_CACHE[L] = out
    return _DCT_NP_CACHE[L]


def fit_modes_np(u_centered: np.ndarray) -> np.ndarray:
    """(L, C) mean-centered local channels -> (N_MAX, C) float32 amplitude-normalized DCT-II coefficients."""
    L = len(u_centered)
    Phi = _dct_np(L)
    return ((Phi.T @ np.asarray(u_centered, dtype=np.float64)) / float(L)).astype(np.float32)


@torch._dynamo.disable
def dct_tables(device: torch.device, max_len: int = MAX_LEN):
    """Precomputed orthogonal DCT-II tables on `device` for all clip lengths 2..max_len.

    Phi_tab: (max_len + 1, max_len, N_MAX) float32 -- synthesis u - u_mean = Phi_L @ a
    Q_tab:   (max_len + 1, max_len, N_MAX) float32 -- orthonormal Q_L = Phi_L / sqrt(L), Q_L^T Q_L = I_{n(L)}
    Qt_tab:  (max_len + 1, N_MAX, max_len) float32 -- orthonormal analysis Q_L^T (all singular values == 1.0)
    """
    key = (str(device), max_len)
    if key in _DCT_TORCH_CACHE:
        return _DCT_TORCH_CACHE[key]

    Phi_tab = np.zeros((max_len + 1, max_len, N_MAX), dtype=np.float32)
    Q_tab = np.zeros((max_len + 1, max_len, N_MAX), dtype=np.float32)
    Qt_tab = np.zeros((max_len + 1, N_MAX, max_len), dtype=np.float32)
    for L in range(2, max_len + 1):
        Phi = _dct_np(L)
        Q = Phi / math.sqrt(float(L))
        Phi_tab[L, :L] = Phi.astype(np.float32)
        Q_tab[L, :L] = Q.astype(np.float32)
        Qt_tab[L, :, :L] = Q.T.astype(np.float32)

    out = (
        torch.from_numpy(Phi_tab).to(device),
        torch.from_numpy(Q_tab).to(device),
        torch.from_numpy(Qt_tab).to(device),
    )
    _DCT_TORCH_CACHE[key] = out
    return out


def root_path_torch(phys: torch.Tensor):
    """(B, T, 4) physical local root channels -> P (B, T, 2) world xz, H (B, T) heading, y (B, T) height."""
    H = F.pad(2.0 * torch.cumsum(phys[:, :-1, 0], dim=1), (1, 0))
    c, s = torch.cos(H[:, 1:]), torch.sin(H[:, 1:])
    dx = phys[:, :-1, 1] * c - phys[:, :-1, 2] * s
    dz = phys[:, :-1, 1] * s + phys[:, :-1, 2] * c
    P = F.pad(torch.stack([torch.cumsum(dx, dim=1), torch.cumsum(dz, dim=1)], dim=-1), (0, 0, 1, 0))
    return P, H, phys[:, :, 3]


def slot_world_torch(P: torch.Tensor, H: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Body-frame slots L (B, T, J, 3: local_x, abs_y, local_z) -> world (B, T, J, 3)."""
    c, s = torch.cos(H).unsqueeze(-1), torch.sin(H).unsqueeze(-1)
    x = P[..., :1] + L[..., 0] * c - L[..., 2] * s
    z = P[..., 1:] + L[..., 0] * s + L[..., 2] * c
    return torch.stack([x, L[..., 1], z], dim=-1)


def slot_local_torch(P: torch.Tensor, H: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """World joints W (B, T, J, 3) -> body-frame (B, T, J, 3: local_x, abs_y, local_z)."""
    e = W[..., [0, 2]] - P.unsqueeze(2)
    c, s = torch.cos(H).unsqueeze(-1), torch.sin(H).unsqueeze(-1)
    return torch.stack([e[..., 0] * c + e[..., 1] * s, W[..., 1], -e[..., 0] * s + e[..., 1] * c], dim=-1)


def sinus_emb(x: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half - 1, 1))
    args = x.float().unsqueeze(-1) * freqs
    return torch.cat([args.sin(), args.cos()], dim=-1)


class LowPassTrajectoryModel(nn.Module):
    """Flow-matching generator over whitened local-frame DCT-II modes z (B, N_MAX, 4) + auxiliary slot regressor."""

    def __init__(self, d_model: int = 384, nhead: int = 8, num_layers: int = 6,
                 text_dim: int = 512, dropout: float = 0.15, patch: int = 2):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.patch = int(patch)

        self.register_buffer("u_mean", torch.zeros(4))                          # frame mean of local channels
        self.register_buffer("u_std", torch.ones(4))                            # frame std of local channels
        self.register_buffer("mode_rms", torch.ones(N_MAX, 4))                  # per-mode RMS for Karhunen-Loeve whitening
        self.register_buffer("ee_mean", torch.zeros(3 * N_SLOT))
        self.register_buffer("ee_std", torch.ones(3 * N_SLOT))
        self.register_buffer("slot_mode_rms", torch.ones(N_MAX, 3 * N_SLOT))    # per-mode RMS of body-frame slots
        self.register_buffer("n_for_len", torch.tensor([npoints(max(l, 2)) for l in range(MAX_LEN + 1)], dtype=torch.long))

        P = self.patch
        # Frame input combines stationary whitened signal + normalized physical signal (8 channels * patch)
        self.u_proj = nn.Linear(8 * P, d_model)
        self.cond_proj = nn.Linear(COND_DIM * P, d_model, bias=False)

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

        # Bias-free per-layer condition injection (strictly silent when no spatial condition is present)
        mlp_dim = min(256, d_model)
        mlp = lambda: nn.Sequential(nn.Linear(COND_DIM * P, mlp_dim, bias=False), nn.GELU(), nn.Linear(mlp_dim, d_model, bias=False))
        self.inj_add = nn.ModuleList([mlp() for _ in range(num_layers)])
        self.inj_mod = nn.ModuleList([mlp() for _ in range(num_layers)])
        self.inj_h = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])

        self.v_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4 * P))
        self.ee_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3 * N_SLOT * P))

        nn.init.zeros_(self.cond_proj.weight)
        for m in list(self.inj_add) + list(self.inj_mod):
            nn.init.zeros_(m[2].weight)
        nn.init.zeros_(self.v_head[-1].weight)
        nn.init.zeros_(self.v_head[-1].bias)

    def eval_phys(self, z_norm: torch.Tensor, lens: torch.Tensor, T: int, Phi_mat: torch.Tensor = None) -> torch.Tensor:
        """(B, N_MAX, 4) whitened spectral modes -> (B, T, 4) physical local root channels [rot_vel, vx, vz, y]."""
        if Phi_mat is None:
            Phi_tab, _, _ = dct_tables(z_norm.device)
            Phi_mat = Phi_tab[lens, :T]
        n_live = (torch.arange(N_MAX, device=z_norm.device)[None] < self.n_for_len[lens][:, None]).unsqueeze(-1).float()
        a_phys = (z_norm * n_live) * self.mode_rms
        valid = (torch.arange(T, device=z_norm.device)[None] < lens[:, None]).unsqueeze(-1).float()
        return (torch.bmm(Phi_mat, a_phys) + self.u_mean) * valid

    def build_cond(
        self, T: int, lens: torch.Tensor,
        pos_anchor=None, pos_mask=None, y_anchor=None, y_mask=None,
        joint_anchor=None, joint_mask=None, c0_prev=None, ee_prev=None,
    ) -> torch.Tensor:
        """Assemble per-frame 5-slot condition vector (B, T, COND_DIM), strictly zero where unconditioned."""
        B = lens.shape[0]
        dev = lens.device
        z = lambda *sh: torch.zeros(B, *sh, device=dev, dtype=torch.float32)

        pa = z(T, 2) if pos_anchor is None else pos_anchor.float()
        pm = z(T, 1) if pos_mask is None else pos_mask.float()
        ya = z(T, 1) if y_anchor is None else y_anchor.float()
        ym = z(T, 1) if y_mask is None else y_mask.float()
        ja = z(T, N_JT, 3) if joint_anchor is None else joint_anchor.float()
        jm = z(T, N_JT) if joint_mask is None else joint_mask.float()

        pa = pa * pm
        ya = ya * ym
        ja_m = (ja * jm.unsqueeze(-1)).reshape(B, T, 3 * N_JT)

        if c0_prev is not None:
            phys_prev = self.eval_phys(c0_prev.float(), lens, T)
            P, H, y_hat = root_path_torch(phys_prev)
            e_xz = pa - P
            ch, sh = torch.cos(H), torch.sin(H)
            psc_xz = torch.stack([e_xz[..., 0] * ch + e_xz[..., 1] * sh,
                                  -e_xz[..., 0] * sh + e_xz[..., 1] * ch], dim=-1) * pm
            psc_y = (ya - y_hat.unsqueeze(-1)) * ym
            loc_j = slot_local_torch(P, H, ja)
            loc_rel = loc_j.clone()
            loc_rel[..., 1] = ja[..., 1] - y_hat.unsqueeze(-1)
            jsc = (loc_rel * jm.unsqueeze(-1)).reshape(B, T, 3 * N_JT)
            if ee_prev is not None:
                own = (ee_prev.float() * self.ee_std + self.ee_mean).unflatten(-1, (N_SLOT, 3))[:, :, :N_JT]
                ee_sc = ((loc_j - own) * jm.unsqueeze(-1)).reshape(B, T, 3 * N_JT)
            else:
                ee_sc = z(T, 3 * N_JT)
        else:
            psc_xz, psc_y, jsc, ee_sc = z(T, 2), z(T, 1), z(T, 3 * N_JT), z(T, 3 * N_JT)

        return torch.cat([
            pa * 0.5, pm, ya * 0.5, ym, psc_xz * 0.5, psc_y,
            ja_m * 0.5, jm, jsc * 0.5, ee_sc,
        ], dim=-1)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, lens: torch.Tensor, T: int,
                sent: torch.Tensor, text_tokens: torch.Tensor, cond: torch.Tensor,
                Phi_mat: torch.Tensor = None, Q_mat: torch.Tensor = None, Qt_mat: torch.Tensor = None,
                text_keep: torch.Tensor = None):
        """z_t (B, N_MAX, 4) whitened spectral state, t (B,) in [0, 1], lens (B,), cond (B, T, COND_DIM)
        -> v_z (B, N_MAX, 4) isometric spectral velocity, ee_pred (B, T, 21) normalized body-frame slots."""
        B = z_t.shape[0]
        dev = z_t.device
        if Phi_mat is None or Q_mat is None or Qt_mat is None:
            Phi_tab, Q_tab, Qt_tab = dct_tables(dev)
            Phi_mat = Phi_tab[lens, :T]
            Q_mat = Q_tab[lens, :T]
            Qt_mat = Qt_tab[lens, :, :T]

        n_cnt = self.n_for_len[lens]                                                # (B,)
        n_live = (torch.arange(N_MAX, device=dev)[None] < n_cnt[:, None]).unsqueeze(-1).float()
        z_clean = z_t * n_live

        # 1. Stationary unit-variance whitened frame signal w_t = sqrt(L / n) * Q_L @ z_t
        scale_w = (lens.float() / n_cnt.clamp_min(1).float()).sqrt().view(B, 1, 1)
        w_t = torch.bmm(Q_mat, z_clean) * scale_w                                   # (B, T, 4)
        # 2. Physical-scale local signal u_norm = (Phi_L @ (z_t * mode_rms)) / u_std
        u_norm = torch.bmm(Phi_mat, z_clean * self.mode_rms) / self.u_std           # (B, T, 4)

        idx = torch.arange(T, device=dev)[None]
        valid = idx < lens[:, None]
        vf = valid.unsqueeze(-1).to(w_t.dtype)
        feat_in = torch.cat([w_t, u_norm], dim=-1) * vf                             # (B, T, 8)
        cond = cond * vf

        P = self.patch
        Tp = -(-T // P) * P
        if Tp > T:
            feat_p = F.pad(feat_in, (0, 0, 0, Tp - T))
            cond_p = F.pad(cond, (0, 0, 0, Tp - T))
        else:
            feat_p, cond_p = feat_in, cond
        N_tok = Tp // P
        u_tok = feat_p.reshape(B, N_tok, 8 * P)
        c_tok = cond_p.reshape(B, N_tok, COND_DIM * P)

        tok_idx = torch.arange(N_tok, device=dev)[None] * P
        tok_valid = tok_idx < lens[:, None]
        u_pos = (tok_idx.float() / (lens[:, None] - 1).clamp_min(1).float()).clamp(0.0, 1.0) * tok_valid.float()

        emb = (self.time_mlp(sinus_emb(t * 1000.0, self.d_model))
               + self.len_mlp(sinus_emb(lens.float(), self.d_model))
               + self.sent_mlp(sent.float()))

        h = self.u_proj(u_tok) + sinus_emb(u_pos * 1000.0, self.d_model) + emb.unsqueeze(1) + self.cond_proj(c_tok)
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

        v_frame = self.v_head(h).reshape(B, Tp, 4)[:, :T].float() * valid.unsqueeze(-1).float()
        ee_pred = self.ee_head(h).reshape(B, Tp, 3 * N_SLOT)[:, :T].float() * valid.unsqueeze(-1).float()

        # Exact orthonormal Parseval projection Qt_mat = Q_L^T (all singular values == 1.0 across all modes and lengths!)
        v_z = torch.bmm(Qt_mat, v_frame) * n_live
        return v_z, ee_pred


def _quadrature_weights(frames_list: list, mu0: float, device: torch.device, tau: float = QUAD_TAU) -> torch.Tensor:
    """Nadaraya-Watson quadrature weights w_i = mu0 / sum_j exp(-|f_i - f_j| / tau).
    Makes 1 isolated keyframe and a dense contiguous span carry the exact same weight mu0 per correlation scale tau.
    """
    f = torch.tensor(frames_list, dtype=torch.float64, device=device)
    dens = torch.exp(-(f[:, None] - f[None, :]).abs() / tau).sum(dim=1).clamp_min(1.0)
    return mu0 / dens


def carve_whitened_one(
    z0_norm: torch.Tensor, ee_norm: torch.Tensor, L: int,
    u_mean: torch.Tensor, u_std: torch.Tensor, mode_rms: torch.Tensor,
    ee_mean: torch.Tensor, ee_std: torch.Tensor,
    Phi_mat: torch.Tensor, Q_mat: torch.Tensor,
    pos_anchors: dict, y_anchors: dict, limb_targets: list,
    mu_pel: float = 2400.0, mu_y: float = 2400.0, mu_limb: float = 900.0, iters: int = 3,
    heading_anchors: dict = None, mu_head: float = 2400.0,
):
    """Bandlimited Parseval least-change projection in the local-frame DCT-II subspace.

    Minimizes 0.5 ||Delta u / u_std||_{L2}^2 + 0.5 ||Delta L / ee_std||_{L2}^2 + 0.5 sum_i w_i ||W_i - W_i^*||^2
    over Delta u = Q_L db_r * u_std and Delta L = Q_L db_s * ee_std in the orthonormal subspace Q_L^T Q_L = I_{n(L)}.
    By Parseval's identity, ||Delta u / u_std||_{L2}^2 == ||db_r||_2^2 and ||Delta L / ee_std||_{L2}^2 == ||db_s||_2^2,
    matching the exact local-channel least-change metric of slot_least_change / anchor_least_change while guaranteeing
    strict low-pass smoothness across both sparse keyframes and contiguous spans.
    """
    n = npoints(L)
    pa_f = sorted(int(f) for f in pos_anchors if 0 < int(f) < L)
    ya_f = sorted(int(f) for f in y_anchors if 0 <= int(f) < L)
    ha_f = sorted(int(f) for f in (heading_anchors or {}) if 0 < int(f) < L)
    lt = [(int(c[0]), int(c[1]), c[2], c[3] if len(c) > 3 else None)
          for c in limb_targets if 0 <= int(c[0]) < L]
    if not pa_f and not ya_f and not ha_f and not lt:
        return z0_norm, ee_norm

    dev = z0_norm.device
    Phi64 = Phi_mat[:L, :n].double()                                                # (L, n)
    Q64 = Q_mat[:L, :n].double()                                                    # (L, n), Q^T Q = I_n
    um, us = u_mean.double(), u_std.double()                                        # (4,), (4,)
    mr = mode_rms[:n].double()                                                      # (n, 4)
    em, es = ee_mean.double(), ee_std.double()

    u0_phys = Phi64 @ (z0_norm[:n].double() * mr) + um                              # (L, 4)
    # Slightly tighter lateral slip penalty on vx (ch 1) so turns rotate heading + step forward cleanly
    r_scale = us.clone()
    r_scale[1] = r_scale[1] * 0.5

    active_slots = sorted({k for _, k, _, _ in lt})
    slot_to_idx = {k: idx for idx, k in enumerate(active_slots)}
    n_act = len(active_slots)
    n_r = 4 * n
    n_s = 3 * n * n_act
    n_tot = n_r + n_s

    db_r = torch.zeros((n, 4), dtype=torch.float64, device=dev)
    db_s = torch.zeros(n_s, dtype=torch.float64, device=dev)
    # Exact biharmonic Laplacian prior in the DCT-II eigenbasis: lam_k = 1 + (k / 3.5)^4
    lam_k = 1.0 + (torch.arange(n, dtype=torch.float64, device=dev) / 3.5) ** 4
    diag_r = lam_k[:, None].expand(n, 4).reshape(-1)
    diag_s = lam_k[None, :, None].expand(n_act, n, 3).reshape(-1) if n_s > 0 else torch.zeros(0, dtype=torch.float64, device=dev)
    prior_diag = torch.cat([diag_r, diag_s], dim=0)
    eye_tot = torch.diag(prior_diag)

    L_base = (ee_norm[:L].double() * es + em).unflatten(-1, (N_SLOT, 3))            # (L, 7, 3)

    ar_L = torch.arange(L, device=dev)
    Q_sub = Q64[:L - 1]                                                             # (L-1, n)

    if pa_f:
        pf_t = torch.tensor(pa_f, dtype=torch.long, device=dev)
        pa_tgt = torch.tensor([pos_anchors[f] for f in pa_f], dtype=torch.float64, device=dev)
        w_pel = _quadrature_weights(pa_f, mu_pel, dev)
        low_p = (ar_L[None, :L - 1] < pf_t[:, None]).double()
    if ya_f:
        yf_t = torch.tensor(ya_f, dtype=torch.long, device=dev)
        ya_tgt = torch.tensor([y_anchors[f] for f in ya_f], dtype=torch.float64, device=dev)
        w_y = _quadrature_weights(ya_f, mu_y, dev)
    if ha_f:
        hf_t = torch.tensor(ha_f, dtype=torch.long, device=dev)
        ha_tgt = torch.tensor([float(heading_anchors[f]) for f in ha_f], dtype=torch.float64, device=dev)
        w_head = _quadrature_weights(ha_f, mu_head, dev)
        low_h = (ar_L[None, :L - 1] < hf_t[:, None]).double()

    if lt:
        lf_t = torch.tensor([f for f, _, _, _ in lt], dtype=torch.long, device=dev)
        lk_t = torch.tensor([k for _, k, _, _ in lt], dtype=torch.long, device=dev)
        lw_t = torch.stack([torch.as_tensor(w, dtype=torch.float64, device=dev) for _, _, w, _ in lt])
        lo_t = torch.stack([torch.zeros(3, dtype=torch.float64, device=dev) if o is None
                            else torch.as_tensor(o, dtype=torch.float64, device=dev) for *_, o in lt])
        low_l = (ar_L[None, :L - 1] < lf_t[:, None]).double()
        w_limb = torch.zeros(len(lt), dtype=torch.float64, device=dev)
        for k_s in active_slots:
            idx_k = [i for i, (_, k, _, _) in enumerate(lt) if k == k_s]
            fr_k = [lt[i][0] for i in idx_k]
            w_limb[torch.tensor(idx_k, device=dev)] = _quadrature_weights(fr_k, mu_limb, dev)

    for _ in range(iters):
        u_phys = u0_phys + (Q64 @ db_r) * r_scale                                   # (L, 4)
        P, H, y_cur = root_path_torch(u_phys.unsqueeze(0))
        P, H, y_cur = P[0], H[0], y_cur[0]
        c1, s1 = torch.cos(H[1:]), torch.sin(H[1:])

        H_sys = eye_tot.clone()
        g_sys = -(prior_diag * torch.cat([db_r.reshape(-1), db_s], dim=0))

        if pa_f:
            Kp = len(pa_f)
            res_p = (pa_tgt - P[pf_t]).reshape(-1)
            dP = P[pf_t][:, None, :] - P[None, :L - 1, :]
            Ju = torch.zeros((Kp, 2, L - 1, 4), dtype=torch.float64, device=dev)
            Ju[:, 0, :, 0] = -2.0 * dP[..., 1] * low_p * r_scale[0]
            Ju[:, 1, :, 0] = 2.0 * dP[..., 0] * low_p * r_scale[0]
            Ju[:, 0, :, 1] = low_p * c1 * r_scale[1]
            Ju[:, 1, :, 1] = low_p * s1 * r_scale[1]
            Ju[:, 0, :, 2] = -low_p * s1 * r_scale[2]
            Ju[:, 1, :, 2] = low_p * c1 * r_scale[2]
            Jb = torch.einsum("kauc,un->kanc", Ju, Q_sub).reshape(2 * Kp, n_r)
            wp2 = w_pel.repeat_interleave(2)
            H_sys[:n_r, :n_r] = H_sys[:n_r, :n_r] + Jb.T @ (wp2[:, None] * Jb)
            g_sys[:n_r] = g_sys[:n_r] + Jb.T @ (wp2 * res_p)

        if ya_f:
            Ky = len(ya_f)
            res_y = ya_tgt - y_cur[yf_t]
            Jy = torch.zeros((Ky, n, 4), dtype=torch.float64, device=dev)
            Jy[:, :, 3] = Q64[yf_t] * r_scale[3]
            Jy = Jy.reshape(Ky, n_r)
            H_sys[:n_r, :n_r] = H_sys[:n_r, :n_r] + Jy.T @ (w_y[:, None] * Jy)
            g_sys[:n_r] = g_sys[:n_r] + Jy.T @ (w_y * res_y)

        if ha_f:
            Kh = len(ha_f)
            rh = ha_tgt - H[hf_t]
            res_h = torch.atan2(torch.sin(rh), torch.cos(rh))
            Jh = torch.zeros((Kh, n, 4), dtype=torch.float64, device=dev)
            Jh[:, :, 0] = 2.0 * (low_h @ Q_sub) * r_scale[0]
            Jh = Jh.reshape(Kh, n_r)
            H_sys[:n_r, :n_r] = H_sys[:n_r, :n_r] + Jh.T @ (w_head[:, None] * Jh)
            g_sys[:n_r] = g_sys[:n_r] + Jh.T @ (w_head * res_h)

        if lt:
            Kl = len(lt)
            db_mat = db_s.view(n_act, n, 3)
            L_cur_all = L_base.clone()
            # Limb mode scale: sqrt(L / n) * ee_std puts 1 unit of db_s at ~1 ee_std amplitude over a span!
            s_amp = math.sqrt(float(L) / float(n))
            for k_s, a_i in slot_to_idx.items():
                es_k = es[3 * k_s:3 * k_s + 3] * s_amp                              # (3,)
                L_cur_all[:, k_s] = L_cur_all[:, k_s] + (Q64 @ db_mat[a_i]) * es_k

            l_cur = L_cur_all[lf_t, lk_t] + lo_t
            cf, sf = torch.cos(H[lf_t]), torch.sin(H[lf_t])
            wxz = P[lf_t] + torch.stack([l_cur[:, 0] * cf - l_cur[:, 2] * sf,
                                         l_cur[:, 0] * sf + l_cur[:, 2] * cf], dim=1)
            res_l = torch.stack([lw_t[:, 0] - wxz[:, 0], lw_t[:, 2] - wxz[:, 1], lw_t[:, 1] - l_cur[:, 1]], dim=1).reshape(-1)

            dW = wxz[:, None, :] - P[None, :L - 1, :]
            Ju_l = torch.zeros((Kl, 3, L - 1, 4), dtype=torch.float64, device=dev)
            Ju_l[:, 0, :, 0] = -2.0 * dW[..., 1] * low_l * r_scale[0]
            Ju_l[:, 1, :, 0] = 2.0 * dW[..., 0] * low_l * r_scale[0]
            Ju_l[:, 0, :, 1] = low_l * c1 * r_scale[1]
            Ju_l[:, 1, :, 1] = low_l * s1 * r_scale[1]
            Ju_l[:, 0, :, 2] = -low_l * s1 * r_scale[2]
            Ju_l[:, 1, :, 2] = low_l * c1 * r_scale[2]
            Jb_l = torch.einsum("kauc,un->kanc", Ju_l, Q_sub).reshape(3 * Kl, n_r)

            Js_l = torch.zeros((Kl, 3, n_act, n, 3), dtype=torch.float64, device=dev)
            Q_lf = Q64[lf_t]                                                        # (Kl, n)
            for k_s, a_i in slot_to_idx.items():
                mask_ks = (lk_t == k_s)
                if mask_ks.any():
                    es_k = es[3 * k_s:3 * k_s + 3] * s_amp
                    q_m = Q_lf[mask_ks]                                             # (Km, n)
                    cf_m, sf_m = cf[mask_ks, None], sf[mask_ks, None]
                    Js_l[mask_ks, 0, a_i, :, 0] = cf_m * q_m * es_k[0]
                    Js_l[mask_ks, 0, a_i, :, 2] = -sf_m * q_m * es_k[2]
                    Js_l[mask_ks, 1, a_i, :, 0] = sf_m * q_m * es_k[0]
                    Js_l[mask_ks, 1, a_i, :, 2] = cf_m * q_m * es_k[2]
                    Js_l[mask_ks, 2, a_i, :, 1] = q_m * es_k[1]
            J_full = torch.cat([Jb_l, Js_l.reshape(3 * Kl, n_s)], dim=1)
            wl3 = w_limb.repeat_interleave(3)
            H_sys = H_sys + J_full.T @ (wl3[:, None] * J_full)
            g_sys = g_sys + J_full.T @ (wl3 * res_l)

        step = torch.linalg.solve(H_sys, g_sys)
        db_r = db_r + step[:n_r].reshape(n, 4)
        if n_s > 0:
            db_s = db_s + step[n_r:]

    # Map updated bandlimited physical channels u_fin = u0_phys + (Q64 @ db_r) * r_scale back to whitened z_out
    a_delta = ((Q64.T @ ((Q64 @ db_r) * r_scale)) / math.sqrt(float(L)))            # = db_r * r_scale / sqrt(L), exact!
    z_out = z0_norm.clone()
    z_out[:n] = (z0_norm[:n].double() + a_delta / mr).to(z0_norm.dtype)

    ee_out = ee_norm.clone()
    if n_s > 0:
        db_mat = db_s.view(n_act, n, 3)
        L_fin = L_base.clone()
        s_amp = math.sqrt(float(L) / float(n))
        for k_s, a_i in slot_to_idx.items():
            es_k = es[3 * k_s:3 * k_s + 3] * s_amp
            L_fin[:, k_s] = L_fin[:, k_s] + (Q64 @ db_mat[a_i]) * es_k
        ee_out[:L] = ((L_fin.reshape(L, 3 * N_SLOT) - em) / es).to(ee_norm.dtype)
    return z_out, ee_out


@torch.no_grad()
def sample_trajectories(
    model: LowPassTrajectoryModel,
    sent: torch.Tensor,
    text_tokens: torch.Tensor,
    lengths: list,
    specs: list,
    guidance: float = 2.0,
    steps: int = 30,
    noises: torch.Tensor = None,
    use_carve: bool = True,
    ntok: torch.Tensor = None,
):
    """Batched trajectory sampling in the whitened local-frame spectral subspace."""
    dev = sent.device
    B = len(lengths)
    T = max(lengths)
    lens = torch.tensor(lengths, dtype=torch.long, device=dev)
    Phi_tab, Q_tab, Qt_tab = dct_tables(dev)
    Phi_mat = Phi_tab[lens, :T]
    Q_mat = Q_tab[lens, :T]
    Qt_mat = Qt_tab[lens, :, :T]

    n_live = (torch.arange(N_MAX, device=dev)[None] < model.n_for_len[lens][:, None]).unsqueeze(-1).float()
    x = (torch.randn(B, N_MAX, 4, device=dev) if noises is None else noises.to(dev).clone()) * n_live

    pa_base = torch.zeros(B, T, 2, device=dev)
    pm_base = torch.zeros(B, T, 1, device=dev)
    ya_base = torch.zeros(B, T, 1, device=dev)
    ym_base = torch.zeros(B, T, 1, device=dev)
    ja_base = torch.zeros(B, T, N_JT, 3, device=dev)
    jm_base = torch.zeros(B, T, N_JT, device=dev)

    to_pelvis = [[] for _ in range(B)]
    to_ankle = [[] for _ in range(B)]
    raw_pel = [dict() for _ in range(B)]
    raw_y = [dict() for _ in range(B)]
    raw_head = [dict() for _ in range(B)]
    raw_limb = [[] for _ in range(B)]

    for b, (L, sp) in enumerate(zip(lengths, specs)):
        pa_d = sp.get("pos_anchors") or {}
        yh_d = sp.get("pelvis_heights") or {}
        ha_d = sp.get("heading_anchors") or {}
        jts = sp.get("joint_targets") or []
        have = {(int(f), int(j)) for f, j, _ in jts} | {(int(f), 0) for f in pa_d}

        for f, (px, pz) in pa_d.items():
            f = int(f)
            if 0 <= f < L:
                pa_base[b, f, 0], pa_base[b, f, 1], pm_base[b, f, 0] = float(px), float(pz), 1.0
                if f > 0:
                    raw_pel[b][f] = (float(px), float(pz))
        for f, py in yh_d.items():
            f = int(f)
            if 0 <= f < L:
                ya_base[b, f, 0], ym_base[b, f, 0] = float(py), 1.0
                raw_y[b][f] = float(py)
        for f, fh in ha_d.items():
            f = int(f)
            if 0 < f < L:
                raw_head[b][f] = float(fh)

        for f, j, w in jts:
            f, j = int(f), int(j)
            if not (0 <= f < L):
                continue
            w = np.asarray(w, dtype=np.float64)
            if j in JT_JOINTS:
                k = JT_JOINTS.index(j)
                ja_base[b, f, k] = torch.as_tensor(w, dtype=torch.float32, device=dev)
                jm_base[b, f, k] = 1.0
                raw_limb[b].append((f, k, w))
            elif j in CARRIER_OF and (f, CARRIER_OF[j]) not in have:
                ks = SLOT_JOINTS.index(j)
                if CARRIER_OF[j] == 0:
                    if f > 0:
                        to_pelvis[b].append((f, ks, w))
                else:
                    ka = JT_JOINTS.index(CARRIER_OF[j])
                    to_ankle[b].append((f, ks, ka, w))

    pa, pm, ya, ym, ja, jm = pa_base.clone(), pm_base.clone(), ya_base.clone(), ym_base.clone(), ja_base.clone(), jm_base.clone()
    c0_prev, ee_prev = None, None

    null_s = model.null_sent.expand(B, -1)
    null_t = model.null_tokens.expand(B, -1, -1)
    two = lambda a: torch.cat([a, a], dim=0)

    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for i in range(steps):
        t_cur, t_next = ts[i], ts[i + 1]
        cond = model.build_cond(T, lens, pa, pm, ya, ym, ja, jm, c0_prev, ee_prev)

        if guidance == 1.0:
            v_z, ee = model(x, t_cur.expand(B), lens, T, sent, text_tokens, cond, Phi_mat, Q_mat, Qt_mat)
        else:
            vb, eeb = model(
                two(x), t_cur.expand(2 * B), two(lens), T,
                torch.cat([sent, null_s], dim=0),
                torch.cat([text_tokens, null_t], dim=0),
                two(cond),
                two(Phi_mat), two(Q_mat), two(Qt_mat),
            )
            vz_cond, vz_uncond = vb.chunk(2, dim=0)
            ee_cond, _ = eeb.chunk(2, dim=0)
            v_z = vz_uncond + guidance * (vz_cond - vz_uncond)
            ee = ee_cond

        z0 = (x - t_cur * v_z).clamp(-6.0, 6.0) * n_live

        # Update carried conditions (head -> pelvis, toe -> ankle) from model's own clean slot estimate
        phys_est = model.eval_phys(z0, lens, T, Phi_mat)
        P_est, H_est, y_est = root_path_torch(phys_est)
        L_est = (ee * model.ee_std + model.ee_mean).unflatten(-1, (N_SLOT, 3))

        pa, pm = pa_base.clone(), pm_base.clone()
        ya, ym = ya_base.clone(), ym_base.clone()
        ja, jm = ja_base.clone(), jm_base.clone()

        carve_pel = [dict(d) for d in raw_pel]
        carve_y = [dict(d) for d in raw_y]
        carve_limb = [list(l) for l in raw_limb]

        for b in range(B):
            for f, ks, w in to_pelvis[b]:
                h_f = float(H_est[b, f])
                ox, oy, oz = (float(v) for v in L_est[b, f, ks])
                px = w[0] - (ox * math.cos(h_f) - oz * math.sin(h_f))
                pz = w[2] - (ox * math.sin(h_f) + oz * math.cos(h_f))
                py = w[1] - (oy - float(y_est[b, f]))
                pa[b, f, 0], pa[b, f, 1], pm[b, f, 0] = px, pz, 1.0
                ya[b, f, 0], ym[b, f, 0] = py, 1.0
                carve_pel[b][f] = (px, pz)
                carve_y[b][f] = py
            for f, ks, ka, w in to_ankle[b]:
                h_f = float(H_est[b, f])
                diff = L_est[b, f, ks] - L_est[b, f, ka]
                ox, oy, oz = float(diff[0]), float(diff[1]), float(diff[2])
                ax = w[0] - (ox * math.cos(h_f) - oz * math.sin(h_f))
                ay = w[1] - oy
                az = w[2] - (ox * math.sin(h_f) + oz * math.cos(h_f))
                ja[b, f, ka] = torch.tensor([ax, ay, az], device=dev, dtype=torch.float32)
                jm[b, f, ka] = 1.0
                carve_limb[b].append((f, ka, w, np.array([ox, oy, oz])))

        # Self-conditioning reads the model's uncarved estimate; state steps toward the carved estimate
        c0_prev, ee_prev = z0.detach(), ee.detach()

        if use_carve and float(t_cur) <= 0.85:
            w_step = (1.0 - float(t_next)) ** 2
            last_iters = 3 if i == steps - 1 else 2
            for b, L in enumerate(lengths):
                if carve_pel[b] or carve_y[b] or raw_head[b] or carve_limb[b]:
                    z_carved, ee_carved = carve_whitened_one(
                        z0[b], ee[b], L,
                        model.u_mean, model.u_std, model.mode_rms, model.ee_mean, model.ee_std,
                        Phi_tab[L], Q_tab[L], carve_pel[b], carve_y[b], carve_limb[b], iters=last_iters,
                        heading_anchors=raw_head[b],
                    )
                    z0[b] = z0[b] + w_step * (z_carved - z0[b])
                    if i == steps - 1:
                        ee_prev[b] = ee_carved

        x = (x + (t_next - t_cur) * (x - z0) / t_cur.clamp_min(1e-6)) * n_live

    phys_final = model.eval_phys(x, lens, T, Phi_mat)
    P_fin, H_fin, _ = root_path_torch(phys_final)
    L_fin = (ee_prev * model.ee_std + model.ee_mean).unflatten(-1, (N_SLOT, 3))
    W_fin = slot_world_torch(P_fin, H_fin, L_fin).cpu().numpy()
    phys_np = phys_final.cpu().numpy()

    results = []
    for b, (L, sp) in enumerate(zip(lengths, specs)):
        p = phys_np[b, :L].copy()
        if L >= 2:
            p[-1, :3] = p[-2, :3]
        ankles = {}
        for f, ks, ka, w in to_ankle[b]:
            ankle_j = JT_JOINTS[ka]
            ankles[(f, ankle_j)] = w - (W_fin[b, f, ks] - W_fin[b, f, ka]).astype(np.float64)
        through_pelvis = [(f, 15) for f, _, _ in to_pelvis[b]]
        results.append(dict(traj_phys=p.astype(np.float32), carried_ankles=ankles, through_pelvis=through_pelvis,
                            state=x[b].detach().cpu()))
    return results


# ── the finished plan projected onto the pelvis's floor anchors and facings ─────────────────────────────────────
_BOX = {}


def box_matrix(L: int) -> np.ndarray:
    """The path's low-pass (box_odd_np) as a matrix: box_odd_np(y) == box_matrix(len(y)) @ y."""
    if L not in _BOX:
        _BOX[L] = np.stack([box_odd_np(e) for e in np.eye(L)], axis=1)
    return _BOX[L]


def _lag_matrix(a, b, c: np.ndarray) -> np.ndarray:
    """Covariance between frames a and frames b from an autocovariance c[lag] (zero beyond its length)."""
    lag = np.abs(np.subtract.outer(np.asarray(a), np.asarray(b)))
    return np.where(lag < len(c), c[np.minimum(lag, len(c) - 1)], 0.0)


def lowpass_targets(L: int, tg: dict, c: np.ndarray, origin=None, c_band=None):
    """Targets {frame: value} of one root coordinate -> what they say of its low-pass path.

    The path is the root's low-pass. At a frame whose whole low-pass window is given, the path is given too: the targets'
    low-pass -- up to what the state's band leaves of it (covariance c_band[lag]) -- and with it the root's offset there.
    At the other target frames the path is the target less the root's offset, a zero-mean process of covariance c[lag]
    (the high band): the offset expected there given the offsets already known is taken off the target, and the
    covariance is what remains.
    origin: the coordinate's value at frame 0 where the gauge gives it (the floor position starts at 0).
    -> frames (sorted), the path's values there, their noise covariance (frames x frames)."""
    F = sorted(tg)
    B = box_matrix(L)
    known = dict(tg)
    if origin is not None:
        known.setdefault(0, origin)
    det, val = [], {}
    for f in F:
        sup = np.nonzero(B[f])[0]
        if all(int(g) in known for g in sup):
            det.append(f)
            val[f] = float(sum(B[f, g] * known[int(g)] for g in sup))
    edge = [f for f in F if f not in val]
    S = np.zeros((len(F), len(F)))
    at = {f: i for i, f in enumerate(F)}
    if det and c_band is not None:
        i_d = [at[f] for f in det]
        S[np.ix_(i_d, i_d)] = _lag_matrix(det, det, c_band)
    if edge:
        See = _lag_matrix(edge, edge, c)
        if det:
            K = np.linalg.solve(_lag_matrix(det, det, c) + 1e-8 * np.eye(len(det)), _lag_matrix(det, edge, c)).T      # (edge, det)
            mu = K @ np.array([tg[f] - val[f] for f in det])
            See = See - K @ _lag_matrix(det, edge, c)
            for f, m in zip(edge, mu):
                val[f] = float(tg[f] - m)
        else:
            for f in edge:
                val[f] = float(tg[f])
        i_e = [at[f] for f in edge]
        S[np.ix_(i_e, i_e)] = 0.5 * (See + See.T)
    return F, np.array([val[f] for f in F]), S


def project_state(z0, L, um, mr, Phi, cov_root, cov_band, pos=None, facing=None, iters=10, tol=1e-6):
    """The posterior projection of a plan's whitened root modes onto pelvis floor targets and facings.

    A target gives the root's full-band position; the state holds its low band (the path). What a target holds beyond
    the state is the root's high band -- the offset the pose stage generates -- whose covariance over time is measured
    on the training split. The state z0, unit Gaussian in the data, is moved to the posterior mean under that prior and
    that noise:

        z = z0 + J^T (J J^T + S)^-1 (a - c(z0))        (iterated: c, the integrated path, is not linear)

    J: the targets' Jacobian in the whitened modes; S: the high band's covariance between the targets' frames
    (lowpass_targets). An isolated target comes out met to a fraction of the high band's spread -- the path's own
    spread under the unit prior is far larger. No weight to set.

    z0 (N_MAX, 4); pos {f: (x, z)}; facing {f: H}; cov_root (3, lags): the root's floor offset per axis, its height's
    detail, its heading offset; cov_band (2, lags): the band's residual, floor per axis and height."""
    n = npoints(L)
    pf = sorted(int(f) for f in (pos or {}) if 0 < int(f) < L)
    hf = sorted(int(f) for f in (facing or {}) if 0 < int(f) < L)
    if not (pf or hf):
        return z0
    f64 = torch.float64
    Ph = Phi[:L, :n].to("cpu", f64)
    Phs = Ph[:L - 1]
    mr_, um_ = mr[:n].to("cpu", f64), um.to("cpu", f64)
    cr, cb = np.asarray(cov_root, np.float64), np.asarray(cov_band, np.float64)
    k_p, k_h = len(pf), len(hf)
    m = 2 * k_p + k_h
    S = np.zeros((m, m))
    tx = tz = np.zeros(0)
    if k_p:
        _, tx, Sx = lowpass_targets(L, {f: pos[f][0] for f in pf}, cr[0], origin=0.0, c_band=cb[0])
        _, tz, Sz = lowpass_targets(L, {f: pos[f][1] for f in pf}, cr[0], origin=0.0, c_band=cb[0])
        S[:k_p, :k_p], S[k_p:2 * k_p, k_p:2 * k_p] = Sx, Sz
    if k_h:
        S[2 * k_p:, 2 * k_p:] = _lag_matrix(hf, hf, cr[2])
    S = torch.from_numpy(S) + 1e-8 * torch.eye(m, dtype=f64)
    tgt = torch.from_numpy(np.concatenate([tx, tz, [facing[f] for f in hf]]).astype(np.float64))
    pf_t, hf_t = torch.tensor(pf, dtype=torch.long), torch.tensor(hf, dtype=torch.long)
    ar = torch.arange(L - 1)
    zb = z0[:n].to("cpu", f64)
    z = zb.clone()
    for _ in range(iters):
        u = Ph @ (z * mr_) + um_
        P, H, _ = root_path_torch(u[None])
        P, H = P[0], H[0]
        c1, s1 = torch.cos(H[1:]), torch.sin(H[1:])
        J = torch.zeros(m, n, 4, dtype=f64)
        val = torch.zeros(m, dtype=f64)
        if k_p:
            # a turn before f swings the path's point at f about where the root then was; a step before f carries it along
            low = (ar[None] < pf_t[:, None]).to(f64)
            dW = P[pf_t][:, None, :] - P[None, :L - 1, :]
            Jx = torch.stack([(-2.0 * dW[..., 1] * low) @ Phs * mr_[:, 0], (low * c1) @ Phs * mr_[:, 1], (-low * s1) @ Phs * mr_[:, 2]], -1)
            Jz = torch.stack([(2.0 * dW[..., 0] * low) @ Phs * mr_[:, 0], (low * s1) @ Phs * mr_[:, 1], (low * c1) @ Phs * mr_[:, 2]], -1)
            J[:k_p, :, :3], J[k_p:2 * k_p, :, :3] = Jx, Jz
            val[:k_p], val[k_p:2 * k_p] = P[pf_t, 0], P[pf_t, 1]
        if k_h:
            J[2 * k_p:, :, 0] = 2.0 * ((ar[None] < hf_t[:, None]).to(f64) @ Phs) * mr_[:, 0]
            val[2 * k_p:] = H[hf_t]
        r = tgt - val
        if k_h:
            r[2 * k_p:] = torch.atan2(torch.sin(r[2 * k_p:]), torch.cos(r[2 * k_p:]))
        Jm = J.reshape(m, n * 4)
        new = zb.reshape(-1) + Jm.T @ torch.linalg.solve(Jm @ Jm.T + S, r + Jm @ (z - zb).reshape(-1))
        step = float((new - z.reshape(-1)).abs().max())
        z = new.view(n, 4)
        if step < tol:
            break
    out = z0.clone()
    out[:n] = z.to(z0)
    return out


def project_plan(model, state, L, pos, facing, cov_root, cov_band) -> np.ndarray:
    """A finished plan (its whitened modes, sample_trajectories' "state") projected onto pelvis floor anchors
    {f: (x, z)} and facings {f: H} -> the plan's physical channels (L, 4)."""
    um, mr = model.u_mean.detach().cpu(), model.mode_rms.detach().cpu()
    Phi = dct_tables(torch.device("cpu"))[0][L]
    z = project_state(state[:, :4].to("cpu", torch.float64), L, um, mr, Phi, cov_root, cov_band, pos, facing)
    n = npoints(L)
    u = (Phi[:L, :n].double() @ (z[:n] * mr[:n].double()) + um.double()).numpy()
    if L >= 2:
        u[-1, :3] = u[-2, :3]
    return u.astype(np.float32)
