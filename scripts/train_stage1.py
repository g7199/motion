"""Train TrajSE2: Clean 3-channel SE(2) Pure-Orthogonal DCT-II Flow Model (from scratch).

Key improvements over train_lowpass_trajectory.py (bf):
  1. Pure orthogonal DCT-II (stride=14, cutoff ~0.72 Hz, K <= 16) — NO box +-15 double filter!
  2. Strictly 3-channel SE(2) (rot_vel, vx, vz) — NO pelvis height y in Stage 1!
  3. Exact per-length Karhunen-Loeve whitening mode_rms[L, k, c] (smoothed across L, sigma=8).
  4. Native S^1 facing anchor conditioning + realistic condition mixtures (text-only, anchors+facings,
     facing-only, limbs, anchors+facings+limbs, carried toes/head).
  5. Train-consistent zero initial self-conditioning (never None!) and healthy loss balance
     (loss_v + 0.45*loss_path + 0.25*loss_step + 0.50*loss_slot; auxiliary terms never swamp loss_v).
  6. Private validation RNG (never perturbs training RNG).

Usage:
  python scripts/train_stage1.py --data_dir dataset --epochs 200 --batch_size 128 \
      --save_dir checkpoints/stage1_traj
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from orthose2.models.clip_encoder import CLIPTextEncoder
from orthose2.models import root_frame as rf
from orthose2.training_utils import build_clean_dataset

from orthose2.traj_se2 import (
    CARRIER_OF, JT_JOINTS, MAX_LEN, N_CHANNELS, N_JT, N_MAX_SE2, N_SLOT, SLOT_JOINTS,
    TrajSE2Model, dct_tables_se2, fit_modes_se2_np, npoints_se2, pure_dct_channels_np,
    root_path_se2_torch,
)

P_DROP_TEXT = 0.10
P_DROP_TOK = 0.10
P_SELFCOND = 0.50


def compute_window_features_se2(m32: np.ndarray, u_mean: np.ndarray):
    """(L, 263) float32 -> pure-DCT SE(2) modes, low-band SE(2) path, raw pelvis/heading, world/local slots."""
    m = m32.astype(np.float64)
    L = len(m)
    raw3 = m[:, :3]
    u_lp = pure_dct_channels_np(raw3)                              # (L, 3): pure orthogonal DCT!
    a_modes = fit_modes_se2_np(u_lp - u_mean)                      # (N_MAX_SE2, 3)

    xl, zl, Hl = rf.path(u_lp[:, 0], u_lp[:, 1], u_lp[:, 2])
    p_lp = np.stack([xl, zl, Hl], axis=1).astype(np.float32)

    xr, zr, Hr = rf.path(raw3[:, 0], raw3[:, 1], raw3[:, 2])
    raw_se2 = np.stack([xr, zr, Hr], axis=1).astype(np.float32)

    loc = m[:, 4:67].reshape(L, 21, 3)[:, [j - 1 for j in SLOT_JOINTS]]
    c_r, s_r = np.cos(Hr)[:, None], np.sin(Hr)[:, None]
    wx = xr[:, None] + loc[:, :, 0] * c_r - loc[:, :, 2] * s_r
    wz = zr[:, None] + loc[:, :, 0] * s_r + loc[:, :, 2] * c_r
    wy = loc[:, :, 1]
    slots_w = np.stack([wx, wy, wz], axis=-1).astype(np.float32)

    # Body-frame slot coordinates in the pure-DCT low-band frame
    dx, dz = wx - xl[:, None], wz - zl[:, None]
    c_l, s_l = np.cos(Hl)[:, None], np.sin(Hl)[:, None]
    lx = dx * c_l + dz * s_l
    lz = -dx * s_l + dz * c_l
    slots_loc = np.stack([lx, wy, lz], axis=-1).reshape(L, 3 * N_SLOT).astype(np.float32)

    return dict(
        a_modes=a_modes,
        p_lp=p_lp,
        raw_se2=raw_se2,
        slots_w=slots_w,
        slots_loc=slots_loc,
        length=L,
    )


class CleanRamTrajSE2Dataset(Dataset):
    def __init__(self, raw_items, u_mean: np.ndarray, train: bool = True):
        self.train = train
        self.u_mean = u_mean
        self.items = raw_items
        self.cache = []
        for m, _ in raw_items:
            if not train:
                self.cache.append(compute_window_features_se2(m[:196], u_mean))
            elif len(m) <= 196:
                self.cache.append(compute_window_features_se2(m, u_mean))
            else:
                self.cache.append(None)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        m, cap_ids = self.items[idx]
        if not self.train:
            return self.cache[idx], cap_ids[0]
        cid = random.choice(cap_ids)
        if self.cache[idx] is not None:
            return self.cache[idx], cid
        s0 = random.randint(0, len(m) - 196)
        return compute_window_features_se2(m[s0:s0 + 196], self.u_mean), cid


def sample_conditions_se2(B: int, T: int, lens_list: list, raw_se2: torch.Tensor,
                          slots_w: torch.Tensor, device: torch.device, rng=None):
    """Sample realistic SE(2) training conditions:
      25%: unconstrained text-only (preserves VAL none FID!)
      25%: pelvis floor anchors (+ 60% with facing anchors at same/subset frames)
      10%: facing anchors (alone or paired with sparse floor/limbs)
      28%: limb targets (1..4 slots, + 25% with floor anchors & facings)
      12%: carried targets (head 15 -> pelvis xz, toes 10/11 -> ankles)
    """
    r_fn = rng if rng is not None else random
    pm = torch.zeros(B, T, 1)
    fm = torch.zeros(B, T, 1)
    jm = torch.zeros(B, T, N_JT)
    cm = torch.zeros(B, T, 3)

    def span_or_sparse(L: int):
        m = torch.zeros(L)
        r = r_fn.random()
        if r < 0.50:
            seg = min(r_fn.randint(12, max(12, int(L * 0.38))), L - 1)
            s0 = r_fn.randint(1, max(1, L - seg))
            m[s0:s0 + seg] = 1.0
        elif r < 0.85:
            k = r_fn.randint(1, min(6, L - 1))
            for f in r_fn.sample(range(1, L), k):
                m[f] = 1.0
        else:
            # Dense stride (matches VAL s0.25!)
            stride = r_fn.choice([2, 4, 8])
            for f in range(stride, L, stride):
                m[f] = 1.0
        return m

    for b, L in enumerate(lens_list):
        if L < 16:
            continue
        u = r_fn.random()
        if u < 0.25:
            continue
        elif u < 0.50:
            pat = span_or_sparse(L)
            pm[b, :L, 0] = pat
            if r_fn.random() < 0.60:
                fm[b, :L, 0] = pat if r_fn.random() < 0.70 else span_or_sparse(L)
        elif u < 0.60:
            fm[b, :L, 0] = span_or_sparse(L)
            if r_fn.random() < 0.50:
                pm[b, :L, 0] = span_or_sparse(L)
            if r_fn.random() < 0.50:
                k = r_fn.randrange(N_JT)
                jm[b, :L, k] = span_or_sparse(L)
        elif u < 0.88:
            n_j = 1 if r_fn.random() < 0.70 else r_fn.randint(2, N_JT)
            shared = span_or_sparse(L) if r_fn.random() < 0.6 else None
            for k in r_fn.sample(range(N_JT), n_j):
                jm[b, :L, k] = shared if shared is not None else span_or_sparse(L)
            if r_fn.random() < 0.25:
                pat_p = span_or_sparse(L)
                pm[b, :L, 0] = pat_p
                if r_fn.random() < 0.70:
                    fm[b, :L, 0] = pat_p
        else:
            which = 2 if r_fn.random() < 0.5 else r_fn.choice([0, 1])
            cm[b, :L, which] = span_or_sparse(L)

    pm, fm, jm, cm = (a.to(device, non_blocking=True) for a in (pm, fm, jm, cm))
    pa = raw_se2[:, :, :2] * pm
    fa = raw_se2[:, :, 2] * fm.squeeze(-1)
    ja = slots_w[:, :, :N_JT, :] * jm.unsqueeze(-1)
    return pa, pm, fa, fm, ja, jm, cm


def collate_traj_se2(batch):
    feats, cids = zip(*batch)
    B = len(feats)
    lens = [f["length"] for f in feats]
    T = 196

    a_modes = np.stack([f["a_modes"] for f in feats], axis=0)
    p_lp = np.zeros((B, T, 3), dtype=np.float32)
    raw_se2 = np.zeros((B, T, 3), dtype=np.float32)
    slots_w = np.zeros((B, T, N_SLOT, 3), dtype=np.float32)
    slots_loc = np.zeros((B, T, 3 * N_SLOT), dtype=np.float32)

    for i, f in enumerate(feats):
        L = f["length"]
        p_lp[i, :L] = f["p_lp"]
        raw_se2[i, :L] = f["raw_se2"]
        slots_w[i, :L] = f["slots_w"]
        slots_loc[i, :L] = f["slots_loc"]

    rs_t = torch.from_numpy(raw_se2)
    sw_t = torch.from_numpy(slots_w)
    conds = sample_conditions_se2(B, T, lens, rs_t, sw_t, torch.device("cpu"))

    return (
        torch.from_numpy(a_modes),
        torch.from_numpy(p_lp),
        rs_t,
        sw_t,
        torch.from_numpy(slots_loc),
        torch.tensor(lens, dtype=torch.long),
        torch.tensor(cids, dtype=torch.long),
        *conds,
    )


def apply_carried_se2(
    model: TrajSE2Model, z0_est: torch.Tensor, ee_est: torch.Tensor, lens: torch.Tensor, T: int,
    Phi_mat: torch.Tensor,
    pa: torch.Tensor, pm: torch.Tensor, ja: torch.Tensor, jm: torch.Tensor,
    cm: torch.Tensor, extras_w: torch.Tensor,
):
    phys_e = model.eval_phys(z0_est, lens, T, Phi_mat)
    _, H_e = root_path_se2_torch(phys_e)
    L_e = (ee_est * model.ee_std + model.ee_mean).unflatten(-1, (N_SLOT, 3))
    ch, sh = torch.cos(H_e), torch.sin(H_e)
    rot_xz = lambda o: torch.stack([o[..., 0] * ch - o[..., 2] * sh, o[..., 0] * sh + o[..., 2] * ch], dim=-1)

    pa, pm = pa.clone(), pm.clone()
    ja, jm = ja.clone(), jm.clone()

    ex_joints = SLOT_JOINTS[N_JT:]
    for k_ex, j_id in enumerate(ex_joints):
        mask_k = cm[:, :, k_ex] > 0
        carrier = CARRIER_OF[j_id]
        if carrier == 0:
            off_h = L_e[:, :, N_JT + k_ex]
            pa_c = extras_w[:, :, k_ex, [0, 2]] - rot_xz(off_h)
            pa = torch.where(mask_k.unsqueeze(-1), pa_c, pa)
            pm = torch.maximum(pm, mask_k.float().unsqueeze(-1))
        else:
            ka = JT_JOINTS.index(carrier)
            diff = L_e[:, :, N_JT + k_ex] - L_e[:, :, ka]
            axz = extras_w[:, :, k_ex, [0, 2]] - rot_xz(diff)
            aw = torch.stack([axz[..., 0], extras_w[:, :, k_ex, 1] - diff[..., 1], axz[..., 1]], dim=-1)
            ja[:, :, ka] = torch.where(mask_k.unsqueeze(-1), aw, ja[:, :, ka])
            jm[:, :, ka] = torch.maximum(jm[:, :, ka], mask_k.float())
    return pa, pm, ja, jm


def compute_per_length_mode_rms(train_ds, train_raw, u_mean_np, sigma_L: float = 8.0):
    """Exact per-length Karhunen-Loeve RMS mode_rms[L, k, c] with smooth length-kernel pooling."""
    sq_by_L = np.zeros((MAX_LEN + 1, N_MAX_SE2, N_CHANNELS), dtype=np.float64)
    cnt_by_L = np.zeros((MAX_LEN + 1, 1, 1), dtype=np.float64)
    for i in range(len(train_ds)):
        f = train_ds.cache[i] if train_ds.cache[i] is not None else compute_window_features_se2(train_raw[i][0][:196], u_mean_np)
        L = int(f["length"])
        nm = npoints_se2(L)
        sq_by_L[L, :nm] += f["a_modes"][:nm].astype(np.float64) ** 2
        cnt_by_L[L] += 1.0

    # Global fallback RMS per mode
    glob_rms = np.sqrt(sq_by_L.sum(0) / np.maximum(cnt_by_L.sum(0), 1.0)).clip(min=5e-5)

    # Smooth across length L with Gaussian kernel (only over lengths where mode k is active!)
    Ls = np.arange(MAX_LEN + 1, dtype=np.float64)
    mode_rms = np.ones((MAX_LEN + 1, N_MAX_SE2, N_CHANNELS), dtype=np.float32)
    for L in range(2, MAX_LEN + 1):
        nm = npoints_se2(L)
        w = np.exp(-0.5 * ((Ls - L) / sigma_L) ** 2) * cnt_by_L[:, 0, 0]
        for k in range(nm):
            active = np.array([npoints_se2(int(l)) > k for l in range(MAX_LEN + 1)], dtype=np.float64)
            wk = w * active
            den = wk.sum()
            if den > 10.0:
                num = (np.exp(-0.5 * ((Ls - L) / sigma_L) ** 2)[:, None] * active[:, None] * sq_by_L[:, k, :]).sum(0)
                mode_rms[L, k] = np.sqrt(num / den).clip(min=5e-5).astype(np.float32)
            else:
                mode_rms[L, k] = glob_rms[k].astype(np.float32)
    return mode_rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="dataset")
    ap.add_argument("--save_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--num_layers", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--weight_decay", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--max_batches", type=int, default=0, help=">0 for fast CPU smoke test")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    t0 = time.time()
    print("Loading clean HumanML3D dataset for TrajSE2 (pure orthogonal DCT, 3-ch SE(2))...", flush=True)
    train_raw, train_caps = build_clean_dataset(data_dir, "train", trim_calibration=True)
    val_raw, val_caps = build_clean_dataset(data_dir, "val", trim_calibration=True)
    if args.max_batches > 0:
        train_raw = train_raw[:max(args.batch_size * 2, 64)]
        val_raw = val_raw[:max(args.batch_size, 32)]

    # Estimate exact SE(2) local-channel mean/std
    u_samples = [pure_dct_channels_np(train_raw[i][0][:196, :3].astype(np.float64))
                 for i in range(0, len(train_raw), 3 if args.max_batches == 0 else 1)]
    u_cat0 = np.concatenate(u_samples, axis=0)
    u_mean_np = u_cat0.mean(0).astype(np.float64)
    u_mean_np[:2] = 0.0  # exact left-right symmetry for rot_vel and lateral vx!
    u_std_np = u_cat0.std(0).clip(min=1e-4).astype(np.float32)

    train_ds = CleanRamTrajSE2Dataset(train_raw, u_mean_np, train=True)
    val_ds = CleanRamTrajSE2Dataset(val_raw, u_mean_np, train=False)
    print(f"Precomputed pure-DCT SE(2) RAM features in {time.time() - t0:.1f}s: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    mode_rms_np = compute_per_length_mode_rms(train_ds, train_raw, u_mean_np)
    ee_list = [
        (train_ds.cache[i] if train_ds.cache[i] is not None else compute_window_features_se2(train_raw[i][0][:196], u_mean_np))["slots_loc"]
        for i in range(0, len(train_ds), 2 if args.max_batches == 0 else 1)
    ]
    ee_cat = np.concatenate(ee_list, axis=0)
    ee_mean_np = ee_cat.mean(0).astype(np.float32)
    ee_std_np = ee_cat.std(0).clip(min=1e-3).astype(np.float32)

    if args.max_batches > 0 and dev.type == "cpu":
        # Fast deterministic fake CLIP bank for CPU smoke test (skips CLIP download/CPU overhead)
        g_c = torch.Generator().manual_seed(0)
        tr_sent_bank = torch.randn(len(train_caps), 512, generator=g_c)
        tr_tok_bank = torch.randn(len(train_caps), 77, 512, generator=g_c)
        va_sent_bank = torch.randn(len(val_caps), 512, generator=g_c)
        va_tok_bank = torch.randn(len(val_caps), 77, 512, generator=g_c)
    else:
        clip = CLIPTextEncoder(device=str(dev))
        clip._load_clip()

        def encode_all(caps_list):
            sents, toks = [], []
            with torch.no_grad():
                for i in range(0, len(caps_list), 512):
                    chunk = caps_list[i:i + 512]
                    sents.append(clip.encode(chunk).half().cpu())
                    toks.append(clip.encode_tokens(chunk).half().cpu())
            return torch.cat(sents, 0), torch.cat(toks, 0)

        t1 = time.time()
        tr_sent_bank, tr_tok_bank = encode_all(train_caps)
        va_sent_bank, va_tok_bank = encode_all(val_caps)
        tr_sent_bank = tr_sent_bank.to(dev)
        va_sent_bank = va_sent_bank.to(dev)
        if dev.type == "cuda":
            tr_tok_bank = tr_tok_bank.pin_memory()
            va_tok_bank = va_tok_bank.pin_memory()
        del clip
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Encoded captions in {time.time() - t1:.1f}s", flush=True)

    arch = dict(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers, dropout=args.dropout, patch=2)
    model = TrajSE2Model(**arch).to(dev)
    model.u_mean.copy_(torch.from_numpy(u_mean_np.astype(np.float32)))
    model.u_std.copy_(torch.from_numpy(u_std_np))
    model.mode_rms.copy_(torch.from_numpy(mode_rms_np))
    model.ee_mean.copy_(torch.from_numpy(ee_mean_np))
    model.ee_std.copy_(torch.from_numpy(ee_std_np))
    Phi_tab, Q_tab, Qt_tab = dct_tables_se2(dev)

    print(f"TrajSE2Model ({arch}) params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"u_mean={model.u_mean.cpu().numpy().round(5)}, mode_rms[120, 0]={model.mode_rms[120, 0].cpu().numpy().round(5)}, mode_rms[120, 9]={model.mode_rms[120, 9].cpu().numpy().round(5)}", flush=True)

    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and not n.startswith("null_")]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or n.startswith("null_"))]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, fused=(dev.type == "cuda"),
    )
    total_steps = max(1, args.epochs * max(1, len(train_ds) // args.batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / 400.0) * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps))),
    )

    nw = args.num_workers if args.max_batches == 0 else 0
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=(len(train_ds) >= args.batch_size),
        num_workers=nw, collate_fn=collate_traj_se2, pin_memory=(dev.type == "cuda"),
        persistent_workers=(nw > 0), prefetch_factor=3 if nw > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=min(2, nw), collate_fn=collate_traj_se2, pin_memory=(dev.type == "cuda"),
    )

    if dev.type == "cuda":
        import torch._dynamo.config as dcfg
        dcfg.cache_size_limit = 64

        def model_fwd(z_t, t, lens_d, T, sent, tok, cond, Phi_mat, Q_mat, Qt_mat, text_keep):
            return TrajSE2Model.forward(model, z_t, t, lens_d, T, sent, tok, cond, Phi_mat, Q_mat, Qt_mat, text_keep)

        fwd_model = torch.compile(model_fwd)
    else:
        fwd_model = model

    best_val = float("inf")
    log_path = save_dir / "train_log.jsonl"
    t_start = time.time()
    global_step = 0
    ar_77 = torch.arange(77, device=dev)[None]
    use_amp = (dev.type == "cuda")

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_v, ep_path, ep_step, ep_slot, n_seen = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for bi, batch_items in enumerate(train_loader):
            a_modes, p_lp, raw_se2, slots_w, slots_loc, lens, cids, pa, pm, fa, fm, ja, jm, cm = batch_items
            B = lens.shape[0]
            T = p_lp.shape[1]

            a_modes = a_modes.to(dev, non_blocking=True)
            p_lp = p_lp.to(dev, non_blocking=True)
            slots_w = slots_w.to(dev, non_blocking=True)
            slots_loc = slots_loc.to(dev, non_blocking=True)
            lens_d = lens.to(dev, non_blocking=True)
            cids_d = cids.to(dev, non_blocking=True)
            pa, pm, fa, fm, ja, jm, cm = (a.to(dev, non_blocking=True) for a in (pa, pm, fa, fm, ja, jm, cm))
            Phi_mat = Phi_tab[lens_d, :T]
            Q_mat = Q_tab[lens_d, :T]
            Qt_mat = Qt_tab[lens_d, :, :T]

            sent_clean = tr_sent_bank[cids_d].float()
            tok_clean = tr_tok_bank[cids].to(dev, non_blocking=True).float()

            drop = torch.rand(B, device=dev) < P_DROP_TEXT
            sent = torch.where(drop[:, None], model.null_sent.expand(B, -1), sent_clean)
            tok = torch.where(drop[:, None, None], model.null_tokens.expand(B, -1, -1), tok_clean)

            tok_keep = (ar_77 == 0) | (torch.rand((B, 77), device=dev) >= P_DROP_TOK)
            text_keep = torch.where(drop[:, None], torch.ones_like(tok_keep), tok_keep)

            n_live = (torch.arange(N_MAX_SE2, device=dev)[None] < model.n_for_len[lens_d][:, None]).unsqueeze(-1).float()
            valid_f = (torch.arange(T, device=dev)[None] < lens_d[:, None]).unsqueeze(-1).float()

            mr_b = model.mode_rms[lens_d]                              # (B, N_MAX_SE2, 3) exact per-length KL!
            z0 = (a_modes / mr_b) * n_live
            ee_gt = ((slots_loc - model.ee_mean) / model.ee_std) * valid_f

            t = torch.rand(B, device=dev)
            eps = torch.randn_like(z0) * n_live
            z_t = ((1.0 - t[:, None, None]) * z0 + t[:, None, None] * eps) * n_live
            v_tgt = (eps - z0) * n_live

            has_car = cm.flatten(1).amax(1) > 0
            use_sc = (torch.rand(B, device=dev) < P_SELFCOND) | has_car
            z0_zero = torch.zeros_like(z0)
            ee_zero = torch.zeros_like(ee_gt)

            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                # Train-consistent zero initial self-conditioning (never None!)
                cond_1 = model.build_cond(T, lens_d, pa, pm, fa, fm, ja, jm, z0_zero, ee_zero)
                v1, ee1 = fwd_model(z_t, t, lens_d, T, sent, tok, cond_1, Phi_mat, Q_mat, Qt_mat, text_keep)
                z0_1 = (z_t - t[:, None, None] * v1.float()).clamp(-6.0, 6.0) * n_live
                pa, pm, ja, jm = apply_carried_se2(
                    model, z0_1, ee1.float(), lens_d, T, Phi_mat, pa, pm, ja, jm, cm, slots_w[:, :, N_JT:]
                )
                u_m = use_sc.view(B, 1, 1)
                z0_prev = torch.where(u_m, z0_1, z0_zero)
                ee_prev = torch.where(u_m, ee1.float(), ee_zero)

            cond = model.build_cond(T, lens_d, pa, pm, fa, fm, ja, jm, z0_prev, ee_prev)

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                v_pred, ee_pred = fwd_model(z_t, t, lens_d, T, sent, tok, cond, Phi_mat, Q_mat, Qt_mat, text_keep)

            v_pred, ee_pred = v_pred.float(), ee_pred.float()
            loss_v = (((v_pred - v_tgt) ** 2) * n_live).sum() / (n_live.sum() * float(N_CHANNELS)).clamp_min(1.0)

            # Balanced integrated SE(2) path + circular facing + world step supervision (NEVER swamping loss_v!)
            z0_hat = (z_t - t[:, None, None] * v_pred).clamp(-7.0, 7.0) * n_live
            w_snr = (1.0 / (1.0 + 4.0 * (t ** 2))).view(B, 1, 1)

            u_hat = model.eval_phys(z0_hat, lens_d, T, Phi_mat)
            P_hat, H_hat = root_path_se2_torch(u_hat)
            cond_f = torch.maximum(pm, torch.maximum(fm, jm.amax(dim=-1, keepdim=True)))
            w_frame = (1.0 + 3.0 * cond_f) * valid_f * w_snr
            dH_err = H_hat - p_lp[:, :, 2]
            pe = (
                ((P_hat - p_lp[:, :, :2]) / 0.38).pow(2).sum(dim=-1, keepdim=True)
                + ((dH_err / 0.40).pow(2) + fm.squeeze(-1) * 2.0 * (1.0 - torch.cos(dH_err)) / (0.35 ** 2)).unsqueeze(-1)
            ) / 3.0
            loss_path = (pe * w_frame).sum() / w_frame.sum().clamp_min(1.0)

            valid_step = (torch.arange(T - 1, device=dev)[None] < (lens_d[:, None] - 1)).unsqueeze(-1).float()
            dP_hat = P_hat[:, 1:] - P_hat[:, :-1]
            dP_gt = p_lp[:, 1:, :2] - p_lp[:, :-1, :2]
            loss_step = (((dP_hat - dP_gt) / 0.018).pow(2) * valid_step * w_snr).sum() / (valid_step.sum() * 2.0).clamp_min(1.0)

            w_slot = 0.5 * (1.0 + ((1.0 - t) ** 2).view(B, 1, 1)) * valid_f
            loss_slot = (((ee_pred - ee_gt) ** 2) * w_slot).sum() / (w_slot.sum() * (3.0 * N_SLOT)).clamp_min(1.0)

            loss = loss_v + 0.45 * loss_path + 0.25 * loss_step + 0.50 * loss_slot

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            ema_decay = min(args.ema, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema_model.parameters()), [p.detach() for p in model.parameters()], 1.0 - ema_decay)

            ep_loss += float(loss.detach()) * B
            ep_v += float(loss_v.detach()) * B
            ep_path += float(loss_path.detach()) * B
            ep_step += float(loss_step.detach()) * B
            ep_slot += float(loss_slot.detach()) * B
            n_seen += B
            if args.max_batches > 0 and bi + 1 >= args.max_batches:
                break

        tr_loss = ep_loss / max(n_seen, 1)

        if epoch in (1, 5) or epoch % 15 == 0 or epoch == args.epochs:
            ema_model.eval()
            va_unc, va_cnd, va_pth, va_slt, va_n = 0.0, 0.0, 0.0, 0.0, 0
            py_rng = random.Random(1234)
            gen_v = torch.Generator(device=dev).manual_seed(1234)
            with torch.no_grad():
                for bi, batch_v in enumerate(val_loader):
                    a_modes, p_lp, raw_se2, slots_w, slots_loc, lens, cids = batch_v[:7]
                    B = lens.shape[0]
                    T = p_lp.shape[1]
                    a_modes = a_modes.to(dev)
                    p_lp = p_lp.to(dev)
                    raw_se2 = raw_se2.to(dev)
                    slots_w = slots_w.to(dev)
                    slots_loc = slots_loc.to(dev)
                    lens_d = lens.to(dev)
                    cids_d = cids.to(dev)
                    sent_v = va_sent_bank[cids_d].float()
                    tok_v = va_tok_bank[cids].to(dev).float()
                    Phi_v = Phi_tab[lens_d, :T]
                    Q_v = Q_tab[lens_d, :T]
                    Qt_v = Qt_tab[lens_d, :, :T]

                    n_live = (torch.arange(N_MAX_SE2, device=dev)[None] < ema_model.n_for_len[lens_d][:, None]).unsqueeze(-1).float()
                    valid_f = (torch.arange(T, device=dev)[None] < lens_d[:, None]).unsqueeze(-1).float()
                    z0 = (a_modes / ema_model.mode_rms[lens_d]) * n_live
                    ee_gt = ((slots_loc - ema_model.ee_mean) / ema_model.ee_std) * valid_f
                    t = torch.rand(B, device=dev, generator=gen_v)
                    eps = torch.randn(z0.shape, device=dev, dtype=z0.dtype, generator=gen_v) * n_live
                    z_t = ((1.0 - t[:, None, None]) * z0 + t[:, None, None] * eps) * n_live

                    # 1. Text-only val
                    cond0 = ema_model.build_cond(T, lens_d)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        vp_u, ee_u = ema_model(z_t, t, lens_d, T, sent_v, tok_v, cond0, Phi_v, Q_v, Qt_v)
                    vp_u = vp_u.float()
                    lv_u = (((vp_u - (eps - z0)) ** 2) * n_live).sum() / (n_live.sum() * float(N_CHANNELS)).clamp_min(1.0)
                    ls_u = (((ee_u.float() - ee_gt) ** 2) * valid_f).sum() / (valid_f.sum() * (3.0 * N_SLOT)).clamp_min(1.0)

                    z0_u = (z_t - t[:, None, None] * vp_u).clamp(-7.0, 7.0) * n_live
                    P_u, H_u = root_path_se2_torch(ema_model.eval_phys(z0_u, lens_d, T, Phi_v))
                    w_v = valid_f * (1.0 / (1.0 + 4.0 * (t ** 2))).view(B, 1, 1)
                    lp_u = (
                        (((P_u - p_lp[:, :, :2]) / 0.38).pow(2).sum(-1, keepdim=True)
                         + ((H_u - p_lp[:, :, 2]) / 0.40).pow(2).unsqueeze(-1)) / 3.0 * w_v
                    ).sum() / w_v.sum().clamp_min(1.0)

                    # 2. Conditioned + self-conditioned val
                    pa_v, pm_v, fa_v, fm_v, ja_v, jm_v, cm_v = sample_conditions_se2(
                        B, T, lens.tolist(), raw_se2, slots_w, dev, rng=py_rng
                    )
                    z0_z, ee_z = torch.zeros_like(z0), torch.zeros_like(ee_gt)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        cond_c1 = ema_model.build_cond(T, lens_d, pa_v, pm_v, fa_v, fm_v, ja_v, jm_v, z0_z, ee_z)
                        vc1, eec1 = ema_model(z_t, t, lens_d, T, sent_v, tok_v, cond_c1, Phi_v, Q_v, Qt_v)
                        z0_c1 = (z_t - t[:, None, None] * vc1.float()).clamp(-6.0, 6.0) * n_live
                        pa_v, pm_v, ja_v, jm_v = apply_carried_se2(
                            ema_model, z0_c1, eec1.float(), lens_d, T, Phi_v, pa_v, pm_v, ja_v, jm_v, cm_v, slots_w[:, :, N_JT:]
                        )
                        cond_c2 = ema_model.build_cond(T, lens_d, pa_v, pm_v, fa_v, fm_v, ja_v, jm_v, z0_c1, eec1.float())
                        vp_c, _ = ema_model(z_t, t, lens_d, T, sent_v, tok_v, cond_c2, Phi_v, Q_v, Qt_v)
                    lv_c = (((vp_c.float() - (eps - z0)) ** 2) * n_live).sum() / (n_live.sum() * float(N_CHANNELS)).clamp_min(1.0)

                    va_unc += float(lv_u) * B
                    va_cnd += float(lv_c) * B
                    va_pth += float(lp_u) * B
                    va_slt += float(ls_u) * B
                    va_n += B
                    if args.max_batches > 0 and bi + 1 >= args.max_batches:
                        break

            v_u, v_c, v_p, v_s = va_unc / max(va_n, 1), va_cnd / max(va_n, 1), va_pth / max(va_n, 1), va_slt / max(va_n, 1)
            val_combo = 0.5 * (v_u + v_c) + 0.35 * v_p + 0.25 * v_s
            is_best = val_combo < best_val
            best_val = min(best_val, val_combo)
            elapsed = time.time() - t_start
            print(
                f"[{epoch:3d}/{args.epochs}] train={tr_loss:.4f} (v={ep_v/n_seen:.4f} path={ep_path/n_seen:.4f} step={ep_step/n_seen:.4f} slot={ep_slot/n_seen:.4f}) "
                f"| val_unc={v_u:.4f} val_cnd={v_c:.4f} val_pth={v_p:.4f} val_slot={v_s:.4f} (combo={val_combo:.4f} best={best_val:.4f}{' *' if is_best else ''}) "
                f"| {elapsed:.0f}s ({elapsed/epoch:.2f}s/ep)",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(json.dumps({
                    "epoch": epoch, "train": round(tr_loss, 5), "train_v": round(ep_v / n_seen, 5),
                    "train_path": round(ep_path / n_seen, 5), "train_slot": round(ep_slot / n_seen, 5),
                    "val_unc": round(v_u, 5), "val_cnd": round(v_c, 5), "val_pth": round(v_p, 5), "val_slot": round(v_s, 5),
                    "val": round(val_combo, 5), "best": round(best_val, 5), "elapsed": round(elapsed, 1),
                }) + "\n")
            ckpt = {
                "kind": "traj_se2",
                "epoch": epoch,
                "arch": arch,
                "model_state_dict": ema_model.state_dict(),
                "raw_state_dict": model.state_dict(),
                "args": vars(args),
                "best_val": best_val,
            }
            torch.save(ckpt, save_dir / "traj_latest.pt")
            if is_best:
                torch.save(ckpt, save_dir / "traj_best.pt")
            if epoch % 50 == 0:
                torch.save(ckpt, save_dir / f"traj_epoch{epoch}.pt")

    print(f"Done in {time.time() - t_start:.1f}s. Best val: {best_val:.5f}", flush=True)


if __name__ == "__main__":
    main()
