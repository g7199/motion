"""Shared training utilities: batching with captions, VAE loading, and the
box-smoothed root-channel condition."""
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from orthose2.models.vae_perframe import PerFrameVAE

TEXT_DIR = Path(__file__).resolve().parent / "dataset" / "texts"


CAPTION_INDEX = {}   # {clip: the caption to read} where it is not the first (the trainer sets it from the dataset)
CAPTION_POOL = {}    # {clip: [caption indices]}: the clip reads one of them at random each time (--all_captions)


def caption(name):
    """The clip's training caption: one of CAPTION_POOL's at random, else its first or the one CAPTION_INDEX names."""
    f = TEXT_DIR / f"{name}.txt"
    if not f.exists():
        return ""
    lines = [l for l in f.read_text().splitlines() if l.strip()]
    k = random.choice(CAPTION_POOL[name]) if name in CAPTION_POOL else CAPTION_INDEX.get(name, 0)
    return lines[k].split("#")[0].strip() if k < len(lines) else ""


def collate_fn(batch):
    """HumanML3DDataset items -> (motions, lengths, captions); trims to the
    batch-max length and reads each clip's training caption (caption())."""
    motions = torch.stack([b[0] for b in batch])
    lengths = [int(b[1]) for b in batch]
    names = [b[2] for b in batch]
    motions = motions[:, :max(lengths), :]
    captions = []
    for name in names:
        cap = caption(name)
        captions.append(cap if cap else "a person performs an action")
    return motions, lengths, captions


def smooth_traj_cond(traj: torch.Tensor, lengths, window: int = 15) -> torch.Tensor:
    """Box-smooth the (B,T,4) root channels over +-window frames, respecting
    each clip's valid length."""
    if window <= 0:
        return traj
    B, T, _ = traj.shape
    valid = torch.zeros(B, 1, T, device=traj.device, dtype=traj.dtype)
    for b, length in enumerate(lengths):
        valid[b, :, :length] = 1.0
    k = window * 2 + 1
    weight = traj.new_ones(4, 1, k)
    x = traj.transpose(1, 2) * valid
    num = F.conv1d(x, weight, padding=window, groups=4)
    den = F.conv1d(valid, traj.new_ones(1, 1, k), padding=window).clamp_min(1.0)
    return (num / den).transpose(1, 2) * valid.transpose(1, 2)


def load_vae(ckpt_path: str, device):
    """Load a trained PerFrameVAE checkpoint, frozen. Returns (vae, args, epoch)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    vae = PerFrameVAE(
        latent_dim=args["latent_dim"], d_model=args["d_model"], nhead=args["nhead"],
        num_enc_layers=args["num_enc_layers"], num_dec_layers=args["num_dec_layers"],
    ).to(device)
    vae.load_state_dict(ckpt["model_state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    return vae, args, ckpt.get("epoch", None)
