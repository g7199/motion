"""Shared dataset loading, EMA, and trajectory-offset helpers for training OrthoSE2."""
import copy
import math
from pathlib import Path

import numpy as np
import torch

from orthose2.data.calibration import RAISED, arms, reviewed
from orthose2.models.pose_hint_diffusion import HINT_JOINTS, joint_channels, pose_block_torch


class PowerEMA:
    """Power-function EMA of model weights (Karras et al., 2024)."""

    def __init__(self, model, sigma_rel: float = 0.05, t: int = 0):
        lo, hi = 0.0, 1e4
        for _ in range(200):
            g = (lo + hi) / 2.0
            lo, hi = (g, hi) if (g + 1.0) ** 0.5 / ((g + 2.0) * (g + 3.0) ** 0.5) > sigma_rel else (lo, g)
        self.gamma = (lo + hi) / 2.0
        self.t = int(t)
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.t += 1
        beta = (1.0 - 1.0 / self.t) ** (self.gamma + 1.0)
        torch._foreach_lerp_(list(self.model.parameters()), [q.detach() for q in model.parameters()], 1.0 - beta)


def root_path(r: torch.Tensor):
    """Integrate (B, T, >=3) physical root channels -> planar path (x, z, H) each (B, T)."""
    H = torch.zeros_like(r[..., 0])
    H[..., 1:] = 2.0 * torch.cumsum(r[..., :-1, 0], dim=-1)
    c, s = torch.cos(H[..., 1:]), torch.sin(H[..., 1:])
    zero = torch.zeros_like(H[..., :1])
    x = torch.cat([zero, torch.cumsum(r[..., :-1, 1] * c - r[..., :-1, 2] * s, dim=-1)], dim=-1)
    z = torch.cat([zero, torch.cumsum(r[..., :-1, 1] * s + r[..., :-1, 2] * c, dim=-1)], dim=-1)
    return x, z, H


def root_offset(raw: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """Compute (B, T, 3) high-band root offset (dx_loc, dz_loc, dH) of `raw` relative to `cond`."""
    xr, zr, Hr = root_path(raw.double())
    xc, zc, Hc = root_path(cond.double())
    c, s = torch.cos(Hc), torch.sin(Hc)
    dx, dz = xr - xc, zr - zc
    return torch.stack([dx * c + dz * s, -dx * s + dz * c, Hr - Hc], dim=-1)


def hint_positions(motions_den, off, mean_t, std_t, off_rms):
    """Normalized 5-slot hint coordinates (B, T, 5, 3) in the low-band trajectory frame."""
    p = pose_block_torch(motions_den, mean_t, std_t)
    if off is None:
        return p
    off = off.float()
    c, s = torch.cos(off[..., 2]), torch.sin(off[..., 2])
    for k, j in enumerate(HINT_JOINTS[1:], start=1):
        ch = joint_channels(j)
        q = motions_den[..., ch].float()
        p[..., k, 0] = (off[..., 0] + q[..., 0] * c - q[..., 2] * s - mean_t[ch][0]) / std_t[ch][0]
        p[..., k, 2] = (off[..., 1] + q[..., 0] * s + q[..., 2] * c - mean_t[ch][2]) / std_t[ch][2]
    p[..., 0, 0] = off[..., 0] / off_rms[0]
    p[..., 0, 2] = off[..., 1] / off_rms[1]
    return p


def build_clean_dataset(data_dir: Path, split: str, trim_calibration: bool = True):
    """Load HumanML3D motions and captions (optionally trimming static lead-in frames on train)."""
    data_dir = Path(data_dir)
    cuts = reviewed() if trim_calibration else {}
    names = (data_dir / f"{split}.txt").read_text().strip().split()
    items = []
    unique_caps = {}
    cap_list = []

    def reg_cap(c: str) -> int:
        if c not in unique_caps:
            unique_caps[c] = len(cap_list)
            cap_list.append(c)
        return unique_caps[c]

    for name in names:
        mp = data_dir / "motions" / f"{name}.npy"
        tp = data_dir / "texts" / f"{name}.txt"
        if not (mp.exists() and tp.exists()):
            continue
        m_full = np.load(mp).astype(np.float32)
        base = name.lstrip("M")
        s_cut, cap_override = cuts.get(base, (0, 0))
        m_trimmed = m_full[s_cut:]
        lines = [ln.strip() for ln in tp.read_text().splitlines() if ln.strip()]
        if not lines:
            continue

        whole_caps = []
        seg_entries = []
        for idx_l, ln in enumerate(lines):
            parts = ln.split("#")
            txt = parts[0].strip()
            if not txt:
                continue
            try:
                f_sec = 0.0 if len(parts) < 3 or parts[2] in ("", "nan") else float(parts[2])
                t_sec = 0.0 if len(parts) < 4 or parts[3] in ("", "nan") else float(parts[3])
            except ValueError:
                f_sec, t_sec = 0.0, 0.0
            if math.isnan(f_sec):
                f_sec = 0.0
            if math.isnan(t_sec):
                t_sec = 0.0
            if f_sec == 0.0 and t_sec == 0.0:
                whole_caps.append((idx_l, txt))
            elif split == "train":
                i0 = max(s_cut, int(round(f_sec * 20)))
                i1 = min(len(m_full), int(round(t_sec * 20)))
                if 40 <= i1 - i0 <= 196:
                    seg_entries.append((m_full[i0:i1], txt))

        is_trimmed_or_raised = (base in cuts) or bool(
            (arms(m_trimmed[:1].astype(np.float64))[0] >= RAISED).all() if len(m_trimmed) > 0 else False
        )
        if len(m_trimmed) >= 40:
            if split != "train" or is_trimmed_or_raised:
                chosen_idx = cap_override if base in cuts else 0
                txt = lines[min(chosen_idx, len(lines) - 1)].split("#")[0].strip()
                if txt:
                    items.append((m_trimmed, [reg_cap(txt)]))
            elif whole_caps:
                items.append((m_trimmed, [reg_cap(t) for _, t in whole_caps]))
            else:
                txt = lines[0].split("#")[0].strip()
                if txt:
                    items.append((m_trimmed, [reg_cap(txt)]))

        for seg_m, seg_txt in seg_entries:
            items.append((seg_m, [reg_cap(seg_txt)]))

    return items, cap_list
