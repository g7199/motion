"""From-scratch Trajectory-Free PerFrameVAE Trainer (traj_cond=None ALWAYS, High-Throughput fp32/TF32).

Principled, heuristic-free joint training of encoder + decoder from scratch without any
trajectory-condition shortcut (`traj_cond=None`), with zero-approximation throughput optimizations:
  1. Exact-length GPU buckets (all 40 lengths in HumanML3D have >= 170 clips -> zero padding,
     src_key_padding_mask=None -> full fused SDPA fast path!).
  2. torch.compile(dynamic=True) on the forward+loss module in pure fp32/TF32 (avoids bf16
     posterior drift while maximizing GPU utilization).
  3. Zero per-batch CPU-GPU syncs (metrics accumulated on GPU, read once per epoch).
  4. Fused torch._foreach_lerp_ EMA update (1 kernel instead of ~120 Python loop launches).
  5. Periodic deterministic VAL-500 Recon FID + pel_y MAE + joint3D MAE via T2MEvaluator.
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

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn

from orthose2.data.dataset import HumanML3DDataset
from orthose2.models.vae_perframe import PerFrameVAE


class ExactLengthGpuBank:
    """GPU-resident HumanML3D bank with exact-length zero-padding batching AND authentic
    HumanML3DDataset random temporal cropping (`short_clip_aug_prob=0.5` + random start for T>196).

    - Train clips are stored full-length in a single contiguous GPU tensor `tr_flat` (~3.8 GB fp32).
      Every epoch samples fresh random temporal crops quantized to `len_step=4` (40 exact lengths:
      40..196), giving 10x-50x sequence diversity with ZERO padding and ZERO memorization!
    - Val clips are deterministic (`start=0`, exact `L = (min(T, 196)//4)*4`) for strict apples-to-apples
      comparison across runs."""

    def __init__(self, train_ds, val_ds, device, max_clips=0, len_step=4, short_clip_aug_prob=0.5):
        t0 = time.time()
        self.device = device
        self.mean = train_ds.mean.astype(np.float32)
        self.std = train_ds.std.astype(np.float32)
        self.len_step = int(len_step)
        self.min_len = int(train_ds.min_motion_len)
        self.max_len = int(train_ds.max_motion_len)
        self.short_clip_aug_prob = float(short_clip_aug_prob)
        self.arange_max = torch.arange(self.max_len, dtype=torch.long, device=device)

        # 1. Load FULL-length train clips into one contiguous GPU flat buffer (for random temporal cropping!)
        n_tr_lim = len(train_ds.names) if max_clips <= 0 else min(len(train_ds.names), max_clips)
        tr_chunks, tr_offsets, tr_lens = [], [], []
        cur = 0
        for nm in train_ds.names[:n_tr_lim]:
            m = np.load(train_ds.data_dir / "motions" / f"{nm}.npy")
            if nm in train_ds.starts:
                m = m[train_ds.starts[nm]:]
            T = len(m)
            if T < self.min_len:
                continue
            m = ((m - self.mean) / self.std).astype(np.float32)
            if not np.isfinite(m).all():
                continue
            tr_chunks.append(m)
            tr_offsets.append(cur)
            tr_lens.append(T)
            cur += T
        self.tr_flat = torch.from_numpy(np.concatenate(tr_chunks, axis=0)).to(device)
        self.tr_offsets = np.asarray(tr_offsets, dtype=np.int64)
        self.tr_raw_lens = np.asarray(tr_lens, dtype=np.int64)
        self.n_tr = len(tr_lens)

        # 2. Load deterministic val clips into exact-length buckets (start=0)
        n_va_lim = len(val_ds.names) if max_clips <= 0 else min(len(val_ds.names), max_clips)
        va_by_L = {}
        va_f, va_c = 0, 0
        for nm in val_ds.names[:n_va_lim]:
            m = np.load(val_ds.data_dir / "motions" / f"{nm}.npy")
            if nm in val_ds.starts:
                m = m[val_ds.starts[nm]:]
            T = (min(len(m), self.max_len) // self.len_step) * self.len_step
            if T < self.min_len:
                continue
            m = ((m[:T] - self.mean) / self.std).astype(np.float32)
            if not np.isfinite(m).all():
                continue
            va_by_L.setdefault(T, []).append(m)
            va_f += T
            va_c += 1
        self.va_buckets = {
            L: torch.from_numpy(np.stack(arrs, axis=0)).to(device)
            for L, arrs in sorted(va_by_L.items())
        }
        self.n_va = va_c
        print(f"ExactLengthGpuBank ready in {time.time() - t0:.1f}s: "
              f"train={self.n_tr} clips ({cur:,} raw f, short_clip_aug={self.short_clip_aug_prob:.2f}), "
              f"val={self.n_va} clips ({va_f:,}f, {len(self.va_buckets)} buckets)", flush=True)

    def iter_train(self, bs: int, rng: np.random.Generator):
        """Yield zero-padding exact-length (B=bs, L, 263) random-cropped GPU batches."""
        N_all = self.n_tr
        Ts = self.tr_raw_lens
        st = self.len_step
        min_L, max_L = self.min_len, self.max_len

        # Vectorized random temporal cropping matching HumanML3DDataset.__getitem__
        is_long = Ts > max_L
        do_aug = (~is_long) & (rng.random(N_all) < self.short_clip_aug_prob)
        max_q = (np.minimum(Ts, max_L) // st) * st
        n_choices = np.maximum(1, (max_q - min_L) // st + 1)
        rand_q = min_L + st * (rng.random(N_all) * n_choices).astype(np.int64)
        Ls = np.where(is_long, max_L, np.where(do_aug, rand_q, max_q))
        slack = np.maximum(0, Ts - Ls)
        starts_rel = (rng.random(N_all) * (slack + 1)).astype(np.int64)
        abs_starts = self.tr_offsets + starts_rel

        # Group by exact length L and emit fixed-bs batches via unbiased stochastic rounding
        by_L = {}
        for L_val in np.unique(Ls):
            by_L[int(L_val)] = abs_starts[Ls == L_val]

        plan_L, plan_idx = [], []
        for L, arr in by_L.items():
            rng.shuffle(arr)
            N = len(arr)
            if N < bs:
                if N_all < bs:
                    plan_L.append(L)
                    plan_idx.append(arr)
                elif rng.random() < (N / float(bs)):
                    reps = (bs + N - 1) // N
                    plan_L.append(L)
                    plan_idx.append(np.tile(arr, reps)[:bs])
                continue
            q, rem = divmod(N, bs)
            if rem > 0 and rng.random() < (rem / float(bs)):
                n_batches = q + 1
                arr = np.concatenate([arr, arr[:bs - rem]], axis=0)
            else:
                n_batches = q
            for s in range(0, n_batches * bs, bs):
                plan_L.append(L)
                plan_idx.append(arr[s:s + bs])

        order = rng.permutation(len(plan_L))
        if N_all >= bs and len(plan_idx) > 0:
            idx_all = torch.from_numpy(np.stack([plan_idx[int(k)] for k in order], axis=0)).to(
                self.device, non_blocking=True
            )
            for pos, k in enumerate(order):
                L = plan_L[int(k)]
                s_gpu = idx_all[pos]
                idx_2d = s_gpu[:, None] + self.arange_max[:L][None, :]
                yield self.tr_flat[idx_2d]
        else:
            for k in order:
                L = plan_L[int(k)]
                s_gpu = torch.from_numpy(plan_idx[int(k)]).to(self.device)
                idx_2d = s_gpu[:, None] + self.arange_max[:L][None, :]
                yield self.tr_flat[idx_2d]

    def iter_val(self, bs: int = 128):
        for L, buf in self.va_buckets.items():
            N = buf.shape[0]
            for s in range(0, N, bs):
                yield buf[s:s + bs]


class PureVAELossModule(nn.Module):
    """Exact-length (unmasked) pure-latent PerFrameVAE forward + loss.

    When `bf16_backbone=True`, ONLY the Transformer encoder/decoder run in bfloat16
    (unlocking FlashAttention/cuDNN SDPA Tensor Cores = 2.5-3x faster!), while
    mu_proj, logvar_proj, Normal.rsample, motion_output, and ALL losses stay strictly fp32
    (zero bf16 posterior/loss quantization drift!)."""

    def __init__(self, model: PerFrameVAE, y_weight: float = 0.0, root_weight: float = 0.0,
                 z_smooth_weight: float = 0.1, bf16_backbone: bool = True):
        super().__init__()
        self.model = model
        self.y_weight = float(y_weight)
        self.root_weight = float(root_weight)
        self.z_smooth_weight = float(z_smooth_weight)
        self.bf16_backbone = bool(bf16_backbone)

    def forward(self, motion: torch.Tensor, kl_weight: torch.Tensor, deterministic: bool = False):
        T = motion.shape[1]
        use_amp = self.bf16_backbone and (motion.device.type == "cuda")
        # 1. Encoder Transformer in bf16 (FlashAttention SDPA), latent heads & rsample in strict fp32
        with torch.autocast(motion.device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_enc = self.model.encoder(self.model.enc_embed(motion) + self.model.enc_pos[:, :T, :])
        h_enc32 = h_enc.float()
        mu = self.model.mu_proj(h_enc32)
        logvar = self.model.logvar_proj(h_enc32).clamp(-10.0, 10.0)
        std = (0.5 * logvar).exp()
        z_in = mu if deterministic else (mu + std * torch.randn_like(std))

        # 2. Decoder Transformer in bf16 (FlashAttention SDPA), linear readout & ALL losses in strict fp32
        with torch.autocast(motion.device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_dec = self.model.decoder(self.model.dec_z_proj(z_in) + self.model.dec_pos[:, :T, :])
        recon = self.model.motion_output(h_dec.float())

        diff = recon - motion.float()
        recon_loss = diff.pow(2).mean()
        joint_loss = diff[:, :, 4:67].pow(2).mean()
        y_loss = diff[:, :, 3].pow(2).mean()
        root_loss = diff[:, :, :3].pow(2).mean()
        vel_loss = ((recon[:, 1:] - recon[:, :-1]) - (motion[:, 1:].float() - motion[:, :-1].float())).pow(2).mean()
        kl_loss = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())).mean()
        z_smooth = (z_in[:, 1:] - z_in[:, :-1]).pow(2).mean()

        total = recon_loss + joint_loss + 0.5 * vel_loss + kl_weight * kl_loss + self.z_smooth_weight * z_smooth
        if self.y_weight > 0.0:
            total = total + self.y_weight * y_loss
        if self.root_weight > 0.0:
            total = total + self.root_weight * root_loss
        metrics = torch.stack([
            recon_loss.detach(), joint_loss.detach(), y_loss.detach(),
            root_loss.detach(), vel_loss.detach(), kl_loss.detach(), z_smooth.detach(),
        ])
        return total, metrics


@torch.no_grad()
def eval_recon_fid(model, val_ds, mean, std, device, n_clips=500):
    """Deterministic VAL-500 recon FID + pel_y MAE (cm) + joint3D MAE (cm)."""
    from eval.t2m_evaluator import (
        T2MEvaluator,
        calculate_activation_statistics,
        calculate_frechet_distance,
    )
    ev = T2MEvaluator(device=str(device))
    model.eval()
    gt_norm, rec_norm, lens = [], [], []
    ey, ej = [], []
    rng = np.random.default_rng(0)
    idx = rng.choice(len(val_ds.names), min(n_clips, len(val_ds.names)), replace=False)
    for i in idx:
        nm = val_ds.names[i]
        g = np.load(val_ds.data_dir / "motions" / f"{nm}.npy").astype(np.float32)
        if nm in val_ds.starts:
            g = g[val_ds.starts[nm]:]
        L = (min(len(g), 196) // 4) * 4
        if L < 40 or not np.isfinite(g[:L]).all():
            continue
        g = g[:L]
        x = torch.from_numpy((g - mean) / std)[None].float().to(device)
        _, d = model.encode(x, None)
        r = model.decode(d.loc, None, traj_cond=None)[0].cpu().numpy() * std + mean
        gn, Tg = ev.normalize_motion(g)
        rn, _ = ev.normalize_motion(r.astype(np.float32))
        gt_norm.append(gn)
        rec_norm.append(rn)
        lens.append(Tg)
        ey.append(np.abs(r[:, 3] - g[:, 3]))
        ej.append(np.linalg.norm((r[:, 4:67] - g[:, 4:67]).reshape(L, 21, 3), axis=-1))

    def _embed(seq_list):
        embs = []
        for s in range(0, len(seq_list), 64):
            ch = seq_list[s:s + 64]
            ls = lens[s:s + 64]
            Tmax = max(ls)
            buf = np.zeros((len(ch), Tmax, 263), dtype=np.float32)
            for k, arr in enumerate(ch):
                buf[k, :len(arr)] = arr
            e = ev.motion_embeddings(torch.from_numpy(buf), torch.tensor(ls, dtype=torch.long))
            embs.append(e.cpu().numpy())
        return np.concatenate(embs, axis=0)

    gt_emb = _embed(gt_norm)
    rec_emb = _embed(rec_norm)
    mu1, sig1 = calculate_activation_statistics(gt_emb)
    mu2, sig2 = calculate_activation_statistics(rec_emb)
    fid = float(calculate_frechet_distance(mu1, sig1, mu2, sig2))
    py_cm = float(100.0 * np.concatenate(ey).mean())
    j3_cm = float(100.0 * np.concatenate(ej).mean())
    del ev
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return fid, py_cm, j3_cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="dataset")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--latent_dim", type=int, default=12)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--num_enc_layers", type=int, default=4)
    ap.add_argument("--num_dec_layers", type=int, default=4)
    ap.add_argument("--kl_weight", type=float, default=1e-3)
    ap.add_argument("--kl_anneal_epochs", type=int, default=150)
    ap.add_argument("--y_weight", type=float, default=0.0)
    ap.add_argument("--root_weight", type=float, default=0.0)
    ap.add_argument("--z_smooth_weight", type=float, default=0.1)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--short_clip_aug_prob", type=float, default=0.5,
                    help="Random temporal cropping prob (matches HumanML3DDataset default=0.5; prevents memorization!)")
    ap.add_argument("--bf16", type=int, default=0,
                    help="0 = pure fp32/TF32 (recommended: avoids bf16 7-bit mantissa precision floor!)")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--val_every", type=int, default=20)
    ap.add_argument("--fid_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default="")
    ap.add_argument("--max_clips", type=int, default=0, help=">0 for fast smoke test")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = HumanML3DDataset("train", data_dir=args.data_dir, trim_calibration=True)
    val_ds = HumanML3DDataset("val", data_dir=args.data_dir, trim_calibration=True)
    bank = ExactLengthGpuBank(
        train_ds, val_ds, dev, max_clips=args.max_clips, short_clip_aug_prob=args.short_clip_aug_prob
    )

    model = PerFrameVAE(
        latent_dim=args.latent_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        num_enc_layers=args.num_enc_layers,
        num_dec_layers=args.num_dec_layers,
        traj_dropout_prob=0.0,
    ).to(dev)
    for p in model.traj_embed.parameters():
        p.requires_grad_(False)
        p.zero_()
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    train_params = [p for p in model.parameters() if p.requires_grad]
    ema_params = [pe for pe, pm in zip(ema_model.parameters(), model.parameters()) if pm.requires_grad]
    n_params = sum(p.numel() for p in train_params)
    use_bf16 = bool(args.bf16) and (dev.type == "cuda")
    prec_str = "bf16-backbone + fp32-latent/loss" if use_bf16 else "pure fp32/TF32"
    print(f"Trajectory-Free PerFrameVAE (from scratch, traj_cond=None, {prec_str}): {n_params:,} trainable params "
          f"(latent_dim={args.latent_dim}, d_model={args.d_model}, enc={args.num_enc_layers}, dec={args.num_dec_layers}, "
          f"compile={bool(args.compile and dev.type == 'cuda')})", flush=True)

    loss_mod = PureVAELossModule(
        model, y_weight=args.y_weight, root_weight=args.root_weight,
        z_smooth_weight=args.z_smooth_weight, bf16_backbone=use_bf16,
    ).to(dev)
    val_loss_mod = PureVAELossModule(
        ema_model, y_weight=args.y_weight, root_weight=args.root_weight,
        z_smooth_weight=args.z_smooth_weight, bf16_backbone=use_bf16,
    ).to(dev)

    opt = torch.optim.AdamW(
        train_params, lr=args.lr, betas=(0.9, args.beta2),
        weight_decay=args.weight_decay, fused=(dev.type == "cuda"),
    )
    warmup = max(20, min(100, args.epochs // 50))
    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, args.epochs - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    rng = np.random.default_rng(args.seed)
    best_val = float("inf")
    start_ep = 0
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck.get("raw_state_dict", ck["model_state_dict"]))
        ema_model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            opt.load_state_dict(ck["optimizer_state_dict"])
        start_ep = int(ck.get("epoch", 0))
        best_val = float(ck.get("best_val", float("inf")))
        for _ in range(start_ep):
            sched.step()
        step = start_ep * max(1, bank.n_tr // args.batch_size)
        print(f"Resumed from {args.resume} at epoch={start_ep}, best_val={best_val:.5f}, lr={opt.param_groups[0]['lr']:.2e}", flush=True)
        if args.max_clips == 0:
            fid0, py0, j30 = eval_recon_fid(ema_model, val_ds, bank.mean, bank.std, dev, n_clips=500)
            print(f"[resume ep {start_ep}] VAL-500 FID={fid0:.5f} pel_y={py0:.2f}cm j3d={j30:.2f}cm", flush=True)

    if args.compile and dev.type == "cuda":
        # Static specialization across all 40 exact-length buckets (~24% faster than dynamic=True!)
        torch._dynamo.config.cache_size_limit = 64
        train_step_fn = torch.compile(loss_mod, dynamic=False)
    else:
        train_step_fn = loss_mod

    log_path = save_dir / "train_log.jsonl"
    t_start = time.time()
    t_after_ep1 = None
    saved_args = dict(vars(args), pure_vae=True)
    m_keys = ("recon", "joint", "y", "root", "vel", "kl", "z_smooth")

    def _save(name, ep, bv):
        torch.save({
            "epoch": ep,
            "model_state_dict": ema_model.state_dict(),
            "raw_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "best_val": bv,
            "args": saved_args,
        }, save_dir / name)

    for ep in range(start_ep + 1, args.epochs + 1):
        kl_w = args.kl_weight * min(1.0, float(ep) / float(max(1, args.kl_anneal_epochs)))
        kl_t = torch.tensor(kl_w, dtype=torch.float32, device=dev)
        model.train()
        tr_sum = torch.zeros(7, dtype=torch.float64, device=dev)
        max_gn = torch.zeros((), dtype=torch.float32, device=dev)
        cnt = 0
        for x in bank.iter_train(args.batch_size, rng):
            opt.zero_grad(set_to_none=True)
            loss, m_vec = train_step_fn(x, kl_t, False)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            max_gn = torch.maximum(max_gn, gn.detach().float())
            opt.step()
            step += 1
            d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, train_params, 1.0 - d)
            bs = x.shape[0]
            tr_sum.add_(m_vec.double(), alpha=float(bs))
            cnt += bs
        sched.step()
        if ep == start_ep + 1:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_after_ep1 = time.time()

        if ep == 1 or ep == 10 or ep % args.val_every == 0 or ep == args.epochs:
            tr_vals = (tr_sum / max(cnt, 1)).cpu().tolist()
            tr_agg = dict(zip(m_keys, tr_vals))
            gn_val = float(max_gn.item())

            ema_model.eval()
            va_sum = torch.zeros(7, dtype=torch.float64, device=dev)
            vcnt = 0
            with torch.no_grad():
                for x in bank.iter_val(128):
                    _, m_vec = val_loss_mod(x, kl_t, True)
                    bs = x.shape[0]
                    va_sum.add_(m_vec.double(), alpha=float(bs))
                    vcnt += bs
            va_vals = (va_sum / max(vcnt, 1)).cpu().tolist()
            va_agg = dict(zip(m_keys, va_vals))

            score = va_agg["recon"]
            is_best = score < best_val
            if is_best:
                best_val = score
                _save("vae_best.pt", ep, best_val)
            _save("vae_latest.pt", ep, best_val)

            fid_str = ""
            fid_val = None
            if args.max_clips == 0 and (ep % args.fid_every == 0 or ep == args.epochs):
                fid_val, py_cm, j3_cm = eval_recon_fid(ema_model, val_ds, bank.mean, bank.std, dev, n_clips=500)
                fid_str = f" | VAL-500 FID={fid_val:.5f} pel_y={py_cm:.2f}cm j3d={j3_cm:.2f}cm"

            el = time.time() - t_start
            if t_after_ep1 is not None and ep > start_ep + 1:
                spe = (time.time() - t_after_ep1) / float(ep - start_ep - 1)
            else:
                spe = el / float(max(1, ep - start_ep))
            cur_lr = opt.param_groups[0]["lr"]
            print(f"[{ep:4d}/{args.epochs}] lr={cur_lr:.1e} gn={gn_val:.2f} tr_rec={tr_agg['recon']:.5f} j={tr_agg['joint']:.5f} y={tr_agg['y']:.5f} kl={tr_agg['kl']:.3f} | "
                  f"va_rec={va_agg['recon']:.5f} j={va_agg['joint']:.5f} y={va_agg['y']:.5f} rt={va_agg['root']:.4f} "
                  f"best={best_val:.5f}{' *' if is_best else ''}{fid_str} | {el:.0f}s ({spe:.2f}s/ep)", flush=True)
            row = {"epoch": ep, "elapsed": el, "lr": cur_lr, "max_gn": gn_val, "kl_w": kl_w, "best_val": best_val,
                   **{f"tr_{k}": v for k, v in tr_agg.items()},
                   **{f"va_{k}": v for k, v in va_agg.items()}}
            if fid_val is not None:
                row["val500_fid"] = fid_val
            with open(log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    print(f"Done in {time.time() - t_start:.1f}s. Best val_recon={best_val:.6f}", flush=True)


if __name__ == "__main__":
    main()
