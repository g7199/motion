"""
Per-frame latent VAE for motion.

Unlike MLD's global z (B, 1, D), this produces per-frame z (B, T, D).
Enables frame-level CondMDI control in the diffusion stage.

Architecture:
  Encoder: motion (B, T, 263) → Transformer → per-frame mu, logvar → z (B, T, latent_dim)
  Decoder: z (B, T, latent_dim) + traj_cond (B, T, 4) → Transformer → motion (B, T, 263)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import List, Optional, Tuple, Dict
import math


def lengths_to_mask(lengths, device, max_len):
    """(B,) lengths (a list or a tensor) -> (B, max_len) bool, True = a valid frame (one comparison, no per-clip loop)."""
    lens = torch.as_tensor(lengths, device=device)
    return torch.arange(max_len, device=device)[None] < lens[:, None]


class PerFrameVAE(nn.Module):
    """
    Per-frame latent VAE.

    Encoder: (B, T, 263) → (B, T, latent_dim)  per-frame z
    Decoder: (B, T, latent_dim) + traj_cond → (B, T, 263)
    """

    def __init__(
        self,
        motion_dim: int = 263,
        latent_dim: int = 64,
        d_model: int = 256,
        nhead: int = 4,
        num_enc_layers: int = 4,
        num_dec_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 256,
        traj_dim: int = 4,
        traj_dropout_prob: float = 0.15,
    ):
        super().__init__()
        self.motion_dim = motion_dim
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.traj_dim = traj_dim
        self.traj_dropout_prob = traj_dropout_prob

        # ── Encoder ──
        self.enc_embed = nn.Linear(motion_dim, d_model)
        self.enc_pos = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers)
        self.mu_proj = nn.Linear(d_model, latent_dim)
        self.logvar_proj = nn.Linear(d_model, latent_dim)

        # ── Decoder ──
        self.dec_z_proj = nn.Linear(latent_dim, d_model)
        self.dec_pos = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.traj_embed = nn.Sequential(
            nn.Linear(traj_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=num_dec_layers)
        self.motion_output = nn.Linear(d_model, motion_dim)

    def encode(self, motion, lengths=None):
        """(B, T, 263) → z (B, T, latent_dim), dist. lengths None: every clip has T frames (no padding, no mask)."""
        B, T, _ = motion.shape
        device = motion.device
        mask = None if lengths is None else ~lengths_to_mask(lengths, device, T)  # True = padding

        h = self.enc_embed(motion) + self.enc_pos[:, :T, :]
        h = self.encoder(h, src_key_padding_mask=mask)

        mu = self.mu_proj(h)
        logvar = self.logvar_proj(h).clamp(-10, 10)
        std = (0.5 * logvar).exp()
        dist = Normal(mu, std)
        z = dist.rsample()  # (B, T, latent_dim)

        # Zero out padding
        if mask is not None:
            z = z.masked_fill(mask[..., None], 0.0)

        return z, dist

    def decode(self, z, lengths, traj_cond=None):
        """z (B, T, latent_dim) + traj_cond → motion (B, T, 263)."""
        B = z.shape[0]
        T = z.shape[1]
        device = z.device

        h = self.dec_z_proj(z) + self.dec_pos[:, :T, :]

        # Add trajectory condition
        if traj_cond is not None:
            if traj_cond.shape[1] < T:
                pad = traj_cond[:, -1:].expand(-1, T - traj_cond.shape[1], -1)
                traj_cond = torch.cat([traj_cond, pad], dim=1)
            elif traj_cond.shape[1] > T:
                traj_cond = traj_cond[:, :T]
            h = h + self.traj_embed(traj_cond)

        if lengths is None:                       # every clip has T frames: no padding, no mask
            return self.motion_output(self.decoder(h))
        mask = ~lengths_to_mask(lengths, device, T)
        h = self.decoder(h, src_key_padding_mask=mask)
        motion = self.motion_output(h)
        return motion.masked_fill(mask[..., None], 0.0)

    def forward(self, motion, lengths=None, traj_cond=None):
        B, T, D = motion.shape
        if lengths is None:
            lengths = [T] * B

        if traj_cond is None:
            traj_cond = motion[:, :, :self.traj_dim]

        z, dist = self.encode(motion, lengths)

        # Trajectory dropout
        if self.training and self.traj_dropout_prob > 0:
            drop = torch.rand(B, device=motion.device) < self.traj_dropout_prob
            if drop.any():
                traj_cond = traj_cond.clone()
                traj_cond[drop] = 0.0

        recon = self.decode(z, lengths, traj_cond)

        return {
            'recon': recon,
            'z': z,
            'mu': dist.loc,
            'logvar': torch.log(dist.scale ** 2),
        }
