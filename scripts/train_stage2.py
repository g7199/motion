#!/usr/bin/env python3
"""Train OrthoSE2 Stage 2: Orthogonal High-Band Velocity + Full 22-Joint Pose Diffusion.

Key properties:
  1. Exact Orthogonal Velocity Split: u = u_low (Stage 1, span(Phi_lo)) + u_high (Stage 2, span(Phi_hi)),
     with <u_low, u_high> = 0 identically (0.000000% low-band energy leak).
  2. Sparse 22-Joint & Partial-Axis Conditioning: (B, T, 22, 6) = 132 dims; unspecified joints/axes are 0.
  3. Differentiable 22-Joint Position Loss through the frozen Pure Pose VAE (1 decode pass).
  4. Gentle Non-Adjacent Body-Segment Clearance Loss weighted by alpha_bar^2.

Usage:
  python scripts/train_stage2.py --data_dir dataset \
      --vae_ckpt checkpoints/stage2_vae.pt \
      --save_dir checkpoints/stage2_pose \
      --epochs 1200 --batch_size 128
"""
import argparse
import json
import math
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
import torch.nn.functional as F

import orthose2.common as common
from orthose2.common import load_vae
from orthose2.data.dataset import HumanML3DDataset
from orthose2.models.clip_encoder import CLIPTextEncoder
from orthose2 import pose_clean as PC
from orthose2.training_utils import PowerEMA

N_JOINTS = PC.N_JOINTS  # 22
PRIMARY_JOINTS = (0, 7, 8, 10, 11, 15, 20, 21)


def extract_q_phys(mot_phys: torch.Tensor) -> torch.Tensor:
    """(B, T, 263) physical -> (B, T, 22, 3) root-local joints."""
    pel_y = mot_phys[..., 3]
    z0 = torch.zeros_like(pel_y)
    q0 = torch.stack([z0, pel_y, z0], dim=-1).unsqueeze(2)
    return torch.cat([q0, mot_phys[..., 4:67].unflatten(-1, (21, 3))], dim=2)


def split_u_and_p22(mot_norm: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor):
    """Exact float64 orthogonal split for exact-length batch (B, L, 263)."""
    B, L, _ = mot_norm.shape
    dev = mot_norm.device
    phys = mot_norm.double() * std_t.double() + mean_t.double()
    u = phys[..., :3].clone()
    if L >= 2:
        u[:, -1] = u[:, -2]
    _, _, Pi_lo, _ = PC.dct_split_basis(L, dev, dtype=torch.float64)
    u_lo = torch.einsum("tu,buc->btc", Pi_lo, u)
    u_hi = u - u_lo

    x_lo, z_lo, H_lo = PC.integrate_root_torch(u_lo)
    x_gt, z_gt, H_gt = PC.integrate_root_torch(u)
    q_gt = extract_q_phys(phys)

    cg, sg = torch.cos(H_gt)[..., None], torch.sin(H_gt)[..., None]
    wx = x_gt[..., None] + q_gt[..., 0] * cg - q_gt[..., 2] * sg
    wz = z_gt[..., None] + q_gt[..., 0] * sg + q_gt[..., 2] * cg
    wy = q_gt[..., 1]

    dx, dz = wx - x_lo[..., None], wz - z_lo[..., None]
    cl, sl = torch.cos(-H_lo)[..., None], torch.sin(-H_lo)[..., None]
    lx = dx * cl - dz * sl
    lz = dx * sl + dz * cl
    p22_in_lo = torch.stack([lx, wy, lz], dim=-1)
    return u_lo, u_hi, p22_in_lo


@torch.no_grad()
def compute_clean_stats(vae, ds, device, mean_t, std_t, every=8):
    """Estimate unit-RMS scaling for z_pose, u_high, and 22-joint low-frame coordinates."""
    zs, uhs, p22s = [], [], []
    for i in range(0, len(ds), every):
        nm = ds.names[i]
        m = np.load(ds.data_dir / "motions" / f"{nm}.npy")[ds.starts.get(nm, 0):][:ds.max_motion_len]
        L = (len(m) // 4) * 4
        if L < ds.min_motion_len:
            continue
        mt = torch.from_numpy(((m[:L] - ds.mean) / ds.std).astype(np.float32))[None].to(device)
        zs.append(vae.encode(mt, [L])[1].loc[0].float())
        _, u_hi, p22 = split_u_and_p22(mt, mean_t, std_t)
        uhs.append(u_hi[0])
        p22s.append(p22[0])
    z = torch.cat(zs).double()
    uh = torch.cat(uhs).double()
    p22 = torch.cat(p22s).double()

    z_rms = float(z.pow(2).mean().sqrt())
    latent_scale = 1.0 / z_rms
    u_hi_rms = uh.pow(2).mean(0).sqrt().clamp_min(1e-6)
    u_hi_scale = (1.0 / u_hi_rms).tolist()
    return dict(
        z_rms=z_rms,
        latent_scale=latent_scale,
        u_hi_rms=u_hi_rms.tolist(),
        u_hi_scale=u_hi_scale,
        p22_mean=p22.mean(0).tolist(),
        p22_std=p22.std(0).clamp_min(1e-3).tolist(),
    )


class CleanPoseGpuBank:
    """Exact-length GPU bank storing [z0 (lat+3) | u_lo_phys (3) | p22_in_lo_phys (66)] per frame."""

    def __init__(self, vae, clip, train_ds, val_ds, mean_t, std_t, stats,
                 bs, device, len_step=4, n_sub=4, max_clips=0):
        t0 = time.time()
        self.ds, self.val_ds = train_ds, val_ds
        self.mean_t, self.std_t = mean_t, std_t
        self.latent_scale = float(stats["latent_scale"])
        self.u_hi_scale_t = torch.as_tensor(stats["u_hi_scale"], device=device, dtype=torch.float32)
        self.bs, self.device = int(bs), device
        self.len_step, self.n_sub = int(len_step), int(n_sub)
        self.lat_dim = int(vae.latent_dim)
        self.z_dim = self.lat_dim + 3
        self.pack_dim = self.z_dim + 3 + N_JOINTS * 3
        self.arange_max = torch.arange(train_ds.max_motion_len, dtype=torch.long, device=device)

        n_tr = len(train_ds.names) if max_clips <= 0 else min(len(train_ds.names), max_clips)
        n_va = len(val_ds.names) if max_clips <= 0 else min(len(val_ds.names), max_clips)

        cap_to_id, cap_list = {}, []
        fallback = "a person performs a motion"

        def _reg(ds, n_lim, use_pool):
            per = []
            for nm in ds.names[:n_lim]:
                tf = ds.data_dir / "texts" / f"{nm}.txt"
                lines = [ln.split("#")[0].strip() for ln in tf.read_text().splitlines() if ln.strip()] if tf.exists() else []
                idxs = ds.caption_pool[nm] if (use_pool and nm in ds.caption_pool) else [ds.captions.get(nm, 0)]
                ids = []
                for k in idxs:
                    s = lines[k] if (k < len(lines) and lines[k]) else fallback
                    cid = cap_to_id.get(s)
                    if cid is None:
                        cid = len(cap_list); cap_to_id[s] = cid; cap_list.append(s)
                    ids.append(cid)
                per.append(tuple(ids) if ids else (0,))
            return per

        self.clip_caps = _reg(train_ds, n_tr, use_pool=True)
        val_caps = _reg(val_ds, n_va, use_pool=False)

        if clip is None:
            g_c = torch.Generator().manual_seed(0)
            self.tok_bank = torch.randn(len(cap_list), 77, 512, generator=g_c).half()
        else:
            chunks = []
            with torch.no_grad():
                for s in range(0, len(cap_list), 512):
                    chunks.append(clip.encode_tokens(cap_list[s:s + 512]).half().cpu())
            self.tok_bank = torch.cat(chunks, dim=0)
            if device.type == "cuda":
                if getattr(clip, "_clip_model", None) is not None:
                    clip._clip_model.cpu(); clip._clip_model = None
                torch.cuda.empty_cache()

        self.txt_pin = ([torch.empty((self.bs, 77, 512), dtype=torch.float16).pin_memory() for _ in range(2)]
                        if device.type == "cuda" else None)
        self._pin_idx = 0

        mean32, std32 = train_ds.mean.astype(np.float32), train_ds.std.astype(np.float32)
        self.motions, self.lengths = [], []
        whole_specs, whole_map = [], {}
        for i, name in enumerate(train_ds.names[:n_tr]):
            m = np.load(train_ds.data_dir / "motions" / f"{name}.npy")
            if name in train_ds.starts:
                m = m[train_ds.starts[name]:]
            mot = ((m - mean32) / std32).astype(np.float32)
            self.motions.append(mot)
            T = len(mot); self.lengths.append(T)
            if T <= train_ds.max_motion_len:
                Lw = max(train_ds.min_motion_len, (T // self.len_step) * self.len_step)
                whole_map[i] = (len(whole_specs), Lw)
                whole_specs.append((i, 0, Lw))
        whole_gpu, whole_ptrs = self._encode_windows_by_len(vae, whole_specs)
        self.whole_cpu = whole_gpu.cpu().pin_memory() if device.type == "cuda" else whole_gpu.cpu()
        self.whole_frames = int(self.whole_cpu.shape[0])
        del whole_gpu
        self.whole_index = {i: (whole_ptrs[slot], Lw) for i, (slot, Lw) in whole_map.items()}

        self.val_batches = self._build_val(vae, val_caps, n_va)
        self.bank_flat, self.sub_index = None, None
        self.refresh_windows(vae)
        print(f"CleanPoseGpuBank ready in {time.time() - t0:.1f}s: {len(self.motions)} train clips, "
              f"{len(cap_list)} caps, bank {self.bank_flat.shape[0]:,} frames, val {len(self.val_batches)} batches",
              flush=True)

    @torch.no_grad()
    def _encode_windows_by_len(self, vae, specs, chunk_bs=256):
        by_L = {}
        for slot, (i, s0, L) in enumerate(specs):
            by_L.setdefault(L, []).append((slot, i, s0))
        M_tot = sum(L for _, _, L in specs)
        flat = torch.empty((M_tot, self.pack_dim), dtype=torch.float32, device=self.device)
        ptrs = [0] * len(specs); cur = 0
        for L in sorted(by_L):
            grp = by_L[L]
            for s in range(0, len(grp), chunk_bs):
                ch = grp[s:s + chunk_bs]; bc = len(ch)
                mot = torch.from_numpy(np.stack([self.motions[ik][s0k:s0k + L] for _, ik, s0k in ch])).to(
                    self.device, non_blocking=True
                )
                z_lat = vae.mu_proj(vae.encoder(vae.enc_embed(mot) + vae.enc_pos[:, :L, :])).float()
                u_lo, u_hi, p22 = split_u_and_p22(mot, self.mean_t, self.std_t)
                z0_full = torch.cat([z_lat * self.latent_scale, u_hi.float() * self.u_hi_scale_t], dim=-1)
                pack_c = torch.cat([z0_full, u_lo.float(), p22.float().flatten(-2)], dim=-1)
                n_fr = bc * L
                flat[cur:cur + n_fr] = pack_c.reshape(n_fr, self.pack_dim)
                for r, (slot_k, _, _) in enumerate(ch):
                    ptrs[slot_k] = cur + r * L
                cur += n_fr
        return flat, ptrs

    @torch.no_grad()
    def refresh_windows(self, vae):
        min_L, max_L, st = self.ds.min_motion_len, self.ds.max_motion_len, self.len_step
        specs = []; self.sub_index = [[] for _ in range(len(self.motions))]
        for i, T in enumerate(self.lengths):
            max_q = (min(T, max_L) // st) * st
            for _ in range(self.n_sub):
                if T > max_L:
                    L = max_L; s0 = random.randint(0, T - L)
                else:
                    n_ch = max(1, (max_q - min_L) // st + 1)
                    L = min_L + st * random.randrange(n_ch)
                    s0 = random.randint(0, T - L)
                self.sub_index[i].append((len(specs), L))
                specs.append((i, s0, L))
        sub_gpu, sub_ptrs = self._encode_windows_by_len(vae, specs)
        self.sub_index = [[(self.whole_frames + sub_ptrs[slot], L) for slot, L in lst] for lst in self.sub_index]
        self.bank_flat = torch.cat([self.whole_cpu.to(self.device), sub_gpu], dim=0)
        del sub_gpu

    @torch.no_grad()
    def _build_val(self, vae, val_caps, n_va, val_bs=64):
        mean32, std32 = self.val_ds.mean.astype(np.float32), self.val_ds.std.astype(np.float32)
        by_L = {}
        for i, name in enumerate(self.val_ds.names[:n_va]):
            m = np.load(self.val_ds.data_dir / "motions" / f"{name}.npy")
            if name in self.val_ds.starts:
                m = m[self.val_ds.starts[name]:]
            L = (min(len(m), self.val_ds.max_motion_len) // self.len_step) * self.len_step
            if L < self.val_ds.min_motion_len:
                continue
            by_L.setdefault(L, []).append((((m[:L] - mean32) / std32).astype(np.float32), val_caps[i][0]))
        batches = []
        for L in sorted(by_L):
            grp = by_L[L]
            for s in range(0, len(grp), val_bs):
                ch = grp[s:s + val_bs]
                mot = torch.from_numpy(np.stack([x[0] for x in ch])).to(self.device)
                z_lat = vae.mu_proj(vae.encoder(vae.enc_embed(mot) + vae.enc_pos[:, :L, :])).float()
                u_lo, u_hi, p22 = split_u_and_p22(mot, self.mean_t, self.std_t)
                z0_full = torch.cat([z_lat * self.latent_scale, u_hi.float() * self.u_hi_scale_t], dim=-1)
                pack = torch.cat([z0_full, u_lo.float(), p22.float().flatten(-2)], dim=-1)
                cids = torch.tensor([x[1] for x in ch], dtype=torch.long)
                batches.append((pack, [L] * len(ch), cids))
        return batches

    def gather_text(self, cids: torch.Tensor):
        if self.txt_pin is not None and len(cids) == self.bs:
            buf = self.txt_pin[self._pin_idx]; self._pin_idx ^= 1
            torch.index_select(self.tok_bank, 0, cids, out=buf)
            return buf.to(self.device, non_blocking=True)
        return self.tok_bank[cids].to(self.device, non_blocking=True)

    def iter_epoch(self, rng: np.random.Generator):
        N_all = len(self.motions)
        by_L = {}
        for i in range(N_all):
            if (i in self.whole_index) and (rng.random() < 0.5):
                ptr, L = self.whole_index[i]
            else:
                ptr, L = self.sub_index[i][int(rng.integers(self.n_sub))]
            caps = self.clip_caps[i]
            cid = caps[int(rng.integers(len(caps)))]
            by_L.setdefault(L, []).append((ptr, cid))
        plan = []
        bs = self.bs
        for L, lst in by_L.items():
            rng.shuffle(lst)
            N = len(lst)
            if N < bs:
                if N_all < bs:
                    plan.append((L, lst))
                elif rng.random() < (N / float(bs)):
                    reps = (bs + N - 1) // N
                    plan.append((L, (lst * reps)[:bs]))
                continue
            q, rem = divmod(N, bs)
            if rem > 0 and rng.random() < (rem / float(bs)):
                n_b = q + 1; lst = lst + lst[:bs - rem]
            else:
                n_b = q
            for s in range(0, n_b * bs, bs):
                plan.append((L, lst[s:s + bs]))
        for k in rng.permutation(len(plan)):
            L, lst = plan[int(k)]
            ptrs = torch.tensor([x[0] for x in lst], dtype=torch.long, device=self.device)
            cids = torch.tensor([x[1] for x in lst], dtype=torch.long)
            idx_2d = ptrs[:, None] + self.arange_max[:L][None, :]
            yield self.bank_flat[idx_2d], [L] * len(lst), self.gather_text(cids)


class CleanPoseLossModule(nn.Module):
    def __init__(self, model: PC.PoseCleanDiffusion, vae, mean_t, std_t, stats,
                 hint_weight=10.0, pos_loss_weight=1.0, self_loss_weight=10.0,
                 p_none=0.15, sparse_prob=0.5, cfg_drop=0.1, max_len=200):
        super().__init__()
        self.model = model
        self.vae = vae
        self.lat_dim = int(vae.latent_dim)
        self.latent_scale = float(stats["latent_scale"])
        self.hint_weight = float(hint_weight)
        self.pos_loss_weight = float(pos_loss_weight)
        self.self_loss_weight = float(self_loss_weight)
        self.p_none = float(p_none)
        self.sparse_prob = float(sparse_prob)
        self.cfg_drop = float(cfg_drop)

        self.register_buffer("mean_t", mean_t.float())
        self.register_buffer("std_t", std_t.float())
        self.register_buffer("u_hi_scale", torch.as_tensor(stats["u_hi_scale"], dtype=torch.float32))
        self.register_buffer("p22_mean", torch.as_tensor(stats["p22_mean"], dtype=torch.float32))
        self.register_buffer("p22_std", torch.as_tensor(stats["p22_std"], dtype=torch.float32))
        self.register_buffer("primary_idx", torch.tensor(PRIMARY_JOINTS, dtype=torch.long))
        self.register_buffer("clr_r_min", torch.tensor([r + 0.005 for r in PC._CLR_R_BASE], dtype=torch.float32))

        pi_tbl = torch.zeros(max_len + 1, max_len, max_len, dtype=torch.float32)
        for L_i in range(4, max_len + 1):
            _, _, _, pi_hi = PC.dct_split_basis(L_i, torch.device("cpu"), dtype=torch.float64)
            pi_tbl[L_i, :L_i, :L_i] = pi_hi.float()
        self.register_buffer("Pi_hi_table", pi_tbl)

        idx_all = torch.tensor([3] + list(range(4, 67)), dtype=torch.long)
        W_all = vae.motion_output.weight.detach()[idx_all].float() * std_t[idx_all].float()[:, None]
        b_all = vae.motion_output.bias.detach()[idx_all].float() * std_t[idx_all].float() + mean_t[idx_all].float()
        self.register_buffer("W_all", W_all)
        self.register_buffer("b_all", b_all)

    def _sample_22joint_mask(self, B: int, L: int, dev: torch.device):
        mask = torch.zeros(B, L, N_JOINTS, 3, device=dev)
        if L < 16:
            return mask
        has_hint = torch.rand(B, device=dev) >= self.p_none
        is_sparse = torch.rand(B, device=dev) < self.sparse_prob

        max_seg = max(12, int(L * 0.35))
        seg = torch.randint(12, min(max_seg, L) + 1, (B,), device=dev)
        s0 = (torch.rand(B, device=dev) * (L - seg + 1).float()).long().clamp_min(0)
        ar = torch.arange(L, device=dev)[None]
        span_t = (ar >= s0[:, None]) & (ar < (s0 + seg)[:, None])

        max_k = max(1, int(L * 0.30))
        k_sp = torch.exp(torch.rand(B, 1, device=dev) * math.log(float(max_k) + 1e-6)).round().long().clamp(1, max_k)
        sparse_t = torch.rand(B, L, device=dev).argsort(dim=1).argsort(dim=1) < k_sp
        time_m = torch.where(is_sparse[:, None], sparse_t, span_t) & has_hint[:, None]

        use_prim = torch.rand(B, device=dev) < 0.90
        r_p = torch.rand(B, len(PRIMARY_JOINTS), device=dev).argsort(dim=1).argsort(dim=1)
        k_p = torch.randint(1, 5, (B, 1), device=dev)
        j_prim = torch.zeros(B, N_JOINTS, dtype=torch.bool, device=dev)
        j_prim[:, self.primary_idx] = r_p < k_p
        r_a = torch.rand(B, N_JOINTS, device=dev).argsort(dim=1).argsort(dim=1)
        k_a = torch.randint(1, 6, (B, 1), device=dev)
        j_all = r_a < k_a
        j_sel = torch.where(use_prim[:, None], j_prim, j_all)

        ax_m = torch.ones(B, N_JOINTS, 3, device=dev)
        partial = torch.rand(B, N_JOINTS, device=dev) < 0.25
        y_only = torch.rand(B, N_JOINTS, device=dev) < 0.5
        ax_y = torch.tensor([0.0, 1.0, 0.0], device=dev)
        ax_xz = torch.tensor([1.0, 0.0, 1.0], device=dev)
        ax_p = torch.where(y_only[..., None], ax_y, ax_xz)
        ax_m = torch.where(partial[..., None], ax_p, ax_m)

        return (time_m[:, :, None, None] & j_sel[:, None, :, None]).float() * ax_m[:, None, :, :]

    def forward(self, pack: torch.Tensor, text_tokens: torch.Tensor, lens, fixed_mask=None, fixed_t=None, fixed_noise=None):
        B, L, _ = pack.shape
        dev = pack.device
        z0 = pack[..., :self.lat_dim + 3].float()
        u_lo = pack[..., self.lat_dim + 3:self.lat_dim + 6].float()
        p22_phys = pack[..., self.lat_dim + 6:].float().view(B, L, N_JOINTS, 3)
        p22_norm = (p22_phys - self.p22_mean[None, None]) / self.p22_std[None, None]

        ax_mask = self._sample_22joint_mask(B, L, dev) if fixed_mask is None else fixed_mask
        hint = PC.make_hint_22(p22_norm, ax_mask)
        traj_cond = (u_lo - self.mean_t[:3]) / self.std_t[:3]

        if fixed_t is None:
            drop = torch.rand(B, device=dev) < self.cfg_drop
            null = self.model.null_text.expand(B, -1, -1).to(text_tokens)
            txt = torch.where(drop.view(B, 1, 1), null, text_tokens).float()
            t = torch.randint(0, self.model.num_timesteps, (B,), device=dev)
        else:
            txt = text_tokens.float()
            t = fixed_t

        z_t, noise = self.model.q_sample(z0, t, noise=fixed_noise)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v_pred = self.model.denoiser(z_t, t, txt, lens, traj_cond=traj_cond, hint=hint, unmasked=True)
        v_pred = v_pred.float()
        v_tgt = self.model._v_target(z0, noise, t)

        se = (v_pred - v_tgt).pow(2)
        hinted = (ax_mask.amax(dim=(-2, -1), keepdim=False) > 0).float().unsqueeze(-1)
        w = 1.0 + (self.hint_weight - 1.0) * hinted
        loss_v = (se * w).sum() / (w.sum() * float(self.model.latent_dim)).clamp_min(1.0)

        x0p = self.model._v_to_x0(z_t, v_pred, t)
        Pi_hi = self.Pi_hi_table[L, :L, :L]
        u_hi_pred = torch.einsum("tu,buc->btc", Pi_hi, x0p[..., self.lat_dim:] / self.u_hi_scale)
        u_tot_pred = u_lo + u_hi_pred
        x_lo, z_lo, H_lo = PC.integrate_root_torch(u_lo)
        x_pr, z_pr, H_pr = PC.integrate_root_torch(u_tot_pred)

        zl = x0p[..., :self.lat_dim] / self.latent_scale
        h_dec = self.vae.decoder(self.vae.dec_z_proj(zl) + self.vae.dec_pos[:, :L, :])
        d = F.linear(h_dec.float(), self.W_all, self.b_all)
        pel_y = d[..., 0]
        q21 = d[..., 1:].unflatten(-1, (21, 3))
        z0_z = torch.zeros_like(pel_y)
        q_all = torch.cat([torch.stack([z0_z, pel_y, z0_z], dim=-1).unsqueeze(2), q21], dim=2)

        cp, sp_ = torch.cos(H_pr)[..., None], torch.sin(H_pr)[..., None]
        wx = x_pr[..., None] + q_all[..., 0] * cp - q_all[..., 2] * sp_
        wz = z_pr[..., None] + q_all[..., 0] * sp_ + q_all[..., 2] * cp
        dx, dz = wx - x_lo[..., None], wz - z_lo[..., None]
        cl, sl = torch.cos(-H_lo)[..., None], torch.sin(-H_lo)[..., None]
        p22_pred_phys = torch.stack([dx * cl - dz * sl, q_all[..., 1], dx * sl + dz * cl], dim=-1)
        p22_pred_norm = (p22_pred_phys - self.p22_mean[None, None]) / self.p22_std[None, None]

        ab = self.model.alphas_cumprod[t]
        pw = ax_mask * ab.view(B, 1, 1, 1)
        loss_pos = ((p22_pred_norm - p22_norm).pow(2) * pw).sum() / pw.sum().clamp_min(1.0)

        if self.self_loss_weight > 0.0:
            clr_per_clip = PC.body_clearance_loss(q_all, valid=None, r_min=self.clr_r_min) / float(L)
            loss_self = (clr_per_clip * ab.pow(2)).mean()
        else:
            loss_self = torch.zeros((), device=dev)

        total = loss_v + self.pos_loss_weight * loss_pos + self.self_loss_weight * loss_self
        return total, loss_v.detach(), loss_pos.detach(), loss_self.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="dataset")
    ap.add_argument("--vae_ckpt", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--epochs", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--num_layers", type=int, default=8)
    ap.add_argument("--num_timesteps", type=int, default=200)
    ap.add_argument("--hint_weight", type=float, default=10.0)
    ap.add_argument("--pos_loss_weight", type=float, default=1.0)
    ap.add_argument("--self_loss_weight", type=float, default=10.0)
    ap.add_argument("--refresh_every", type=int, default=10)
    ap.add_argument("--val_every", type=int, default=20)
    ap.add_argument("--snapshot_every", type=int, default=400)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--max_clips", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    vae, vae_args, _ = load_vae(args.vae_ckpt, dev)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    train_ds = HumanML3DDataset("train", data_dir=args.data_dir, trim_calibration=True, all_captions=True)
    val_ds = HumanML3DDataset("val", data_dir=args.data_dir, trim_calibration=True, all_captions=False)
    mean_t = torch.from_numpy(train_ds.mean.astype(np.float32)).to(dev)
    std_t = torch.from_numpy(train_ds.std.astype(np.float32)).to(dev)

    stats = compute_clean_stats(vae, train_ds, dev, mean_t, std_t, every=8 if args.max_clips == 0 else 1)
    print(f"Stage-2 orthogonal stats: z_rms={stats['z_rms']:.4f}, u_hi_rms={[round(x, 5) for x in stats['u_hi_rms']]}",
          flush=True)

    clip = None if (args.max_clips > 0 and dev.type == "cpu") else CLIPTextEncoder(device=str(dev))
    if clip is not None:
        clip._load_clip()

    bank = CleanPoseGpuBank(vae, clip, train_ds, val_ds, mean_t, std_t, stats,
                            bs=args.batch_size, device=dev, max_clips=args.max_clips)

    model = PC.PoseCleanDiffusion(
        latent_dim=vae.latent_dim + 3, traj_dim=3, hint_dim=PC.HINT_DIM_22,
        num_timesteps=args.num_timesteps, d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
    ).to(dev)
    ema = PowerEMA(model, sigma_rel=0.05)

    loss_mod = CleanPoseLossModule(
        model, vae, mean_t, std_t, stats,
        hint_weight=args.hint_weight, pos_loss_weight=args.pos_loss_weight,
        self_loss_weight=args.self_loss_weight,
    ).to(dev)
    val_loss_mod = CleanPoseLossModule(
        ema.model, vae, mean_t, std_t, stats,
        hint_weight=args.hint_weight, pos_loss_weight=args.pos_loss_weight,
        self_loss_weight=args.self_loss_weight,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    warmup = max(10, args.epochs // 40)

    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, args.epochs - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    train_fn = torch.compile(loss_mod, dynamic=False) if (args.compile and dev.type == "cuda") else loss_mod
    if args.compile and dev.type == "cuda":
        torch._dynamo.config.cache_size_limit = 64

    saved_args = dict(vars(args), clean_ortho_22j=True, **stats)
    rng = np.random.default_rng(args.seed)
    best_val = float("inf"); t_start = time.time(); log_path = save_dir / "train_log.jsonl"

    def _save(name, ep, bv, use_ema=True):
        torch.save({
            "epoch": ep,
            "model_state_dict": ema.model.state_dict() if use_ema else model.state_dict(),
            "vae_args": vae_args,
            "args": saved_args,
            "best_val": bv,
        }, save_dir / name)

    for ep in range(1, args.epochs + 1):
        if ep > 1 and ep % args.refresh_every == 0:
            bank.refresh_windows(vae)
        model.train()
        tr_v, tr_p, tr_s, cnt = 0.0, 0.0, 0.0, 0
        for pack, lens, txt in bank.iter_epoch(rng):
            opt.zero_grad(set_to_none=True)
            loss, lv, lp, ls_ = train_fn(pack, txt, lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            b = pack.shape[0]
            tr_v += float(lv) * b; tr_p += float(lp) * b; tr_s += float(ls_) * b; cnt += b
        sched.step()

        if ep == 1 or ep % args.val_every == 0 or ep == args.epochs:
            ema.model.eval()
            va_v, va_p, va_s, vcnt = 0.0, 0.0, 0.0, 0
            g_v = torch.Generator(device=dev).manual_seed(2026)
            with torch.no_grad():
                for pack, lens, cids in bank.val_batches:
                    B_v, L_v, _ = pack.shape
                    txt = bank.gather_text(cids)
                    t_v = torch.randint(0, model.num_timesteps, (B_v,), device=dev, generator=g_v)
                    n_v = torch.randn(B_v, L_v, model.latent_dim, device=dev, generator=g_v)
                    m_v = torch.zeros(B_v, L_v, N_JOINTS, 3, device=dev)
                    fr_v = torch.linspace(0, L_v - 1, 5, device=dev).long()
                    for j_p in (0, 10, 11, 15, 20, 21):
                        m_v[:, fr_v, j_p, :] = 1.0
                    _, lv, lp, ls_ = val_loss_mod(pack, txt, lens, fixed_mask=m_v, fixed_t=t_v, fixed_noise=n_v)
                    va_v += float(lv) * B_v; va_p += float(lp) * B_v; va_s += float(ls_) * B_v; vcnt += B_v
            va_tot = (va_v + args.pos_loss_weight * va_p) / max(vcnt, 1)
            is_best = va_tot < best_val
            if is_best:
                best_val = va_tot
                _save("diff_best_ema.pt", ep, best_val, use_ema=True)
            _save("diff_latest_ema.pt", ep, best_val, use_ema=True)
            if args.snapshot_every > 0 and ep % args.snapshot_every == 0:
                _save(f"diff_epoch{ep}_ema.pt", ep, best_val, use_ema=True)
            el = time.time() - t_start
            print(f"[{ep:4d}/{args.epochs}] lr={opt.param_groups[0]['lr']:.1e} | "
                  f"tr v={tr_v/cnt:.4f} pos={tr_p/cnt:.4f} self={tr_s/cnt:.5f} | "
                  f"va v={va_v/vcnt:.4f} pos={va_p/vcnt:.4f} self={va_s/vcnt:.5f} best={best_val:.4f}{'*' if is_best else ''} | "
                  f"{el/60:.1f}m", flush=True)
            with open(log_path, "a") as fh:
                fh.write(json.dumps(dict(ep=ep, elapsed=el, tr_v=tr_v / cnt, tr_p=tr_p / cnt, tr_s=tr_s / cnt,
                                         va_v=va_v / vcnt, va_p=va_p / vcnt, va_s=va_s / vcnt, va_tot=va_tot)) + "\n")

    print(f"Finished Stage 2 in {(time.time() - t_start) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
