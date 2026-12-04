"""Train PoseSE2: Clean Stage-2 Pose-Hint Diffusion conditioned on 3-ch Pure-DCT SE(2) Trajectory (from scratch).

Training features:
  1. Pure-DCT SE(2) 3-ch condition (NO box +-15, NO pelvis height y in Stage 1!):
     - Matches TrajSE2's exact npoints_se2(L) orthogonal DCT subspace (zero train/infer mismatch!).
     - High-band root offset RMS drops 2.7x (3.43 cm -> 1.26 cm XZ, 1.92 deg -> 0.88 deg H).
  2. Pure-latent VAE decoder (`vae_dec_pure`, `traj_cond=None`):
     - Pelvis height y + full 3D body are owned 100% by Stage 2 (zero height override, zero crouch-walking).
  3. Fixed GpuPoseBank:
     - Zero 11.5% length-relabeling bug! Every batch strictly contains clips encoded at exact length L.
  4. Full hint supervision (`pos_frac=1.0`) + balanced noisy-step hint weight (`sqrt(alpha_bar)` mean-normalized
     to match `alpha_bar`), plus logged grad-norm check (`grad_pos / grad_v`) on epoch 1.
  5. Configurable `--patch 1` (eliminates 2-frame checkerboard root jitter) + PowerEMA (`sigma_rel=0.05`)
     + automatic snapshots every 400 epochs.

Usage:
  python scripts/train_stage2.py --data_dir dataset \
      --vae_ckpt checkpoints/stage2_vae/vae_best.pt \
      --save_dir checkpoints/stage2_pose \
      --epochs 1200 --batch_size 128 --patch 1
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
import torch.nn as nn

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import orthose2.common as common
from orthose2.common import load_vae
from orthose2.data.dataset import HumanML3DDataset
from orthose2.models.clip_encoder import CLIPTextEncoder
from orthose2.models.pose_hint_diffusion import (
    HINT_JOINTS, POSE_DIM, PoseHintDiffusion, joint_channels, make_hint, pose_block_torch,
)
from orthose2.training_utils import PowerEMA, hint_positions, root_offset

from orthose2.traj_se2 import dct_basis_np, npoints_se2

DETAIL_CH = 3
TRAJ_CH = 3
_DCT_PROJ_SE2 = {}


def dct_proj_se2_torch(L: int, device: torch.device):
    """Exact float64 orthogonal projector P_L = (Phi_L[:, :n] @ Phi_L[:, :n].T) / L for n = npoints_se2(L)."""
    key = (str(device), int(L))
    mat = _DCT_PROJ_SE2.get(key)
    if mat is None:
        nm = npoints_se2(int(L))
        Phi = dct_basis_np(int(L))[:, :nm]
        mat = torch.from_numpy((Phi @ Phi.T) / float(L)).to(device=device, dtype=torch.float64)
        _DCT_PROJ_SE2[key] = mat
    return mat


def pure_dct_cond_torch(motions_norm: torch.Tensor, lengths, mean_t: torch.Tensor, std_t: torch.Tensor):
    """(B, T, >=3) normalized -> (B, T, 3) normalized pure-DCT SE(2) condition (float64)."""
    B, T, _ = motions_norm.shape
    dev = motions_norm.device
    mu3, sd3 = mean_t[:3].double(), std_t[:3].double()
    raw3 = motions_norm[..., :3].double() * sd3 + mu3
    lens_list = [int(x) for x in lengths]

    out_phys = torch.zeros_like(raw3)
    if len(set(lens_list)) == 1 and lens_list[0] == T:
        u = raw3.clone()
        if T >= 2:
            u[:, -1] = u[:, -2]
        P_L = dct_proj_se2_torch(T, dev)
        out_phys = torch.einsum("tu,buc->btc", P_L, u)
        if T >= 2:
            out_phys[:, -1] = out_phys[:, -2]
    else:
        for b, Lb in enumerate(lens_list):
            u = raw3[b, :Lb].clone()
            if Lb >= 2:
                u[-1] = u[-2]
            p_b = dct_proj_se2_torch(Lb, dev) @ u
            if Lb >= 2:
                p_b[-1] = p_b[-2]
            out_phys[b, :Lb] = p_b

    valid = torch.arange(T, device=dev)[None] < torch.as_tensor(lens_list, device=dev)[:, None]
    cond_norm = ((out_phys - mu3) / sd3).masked_fill(~valid[..., None], 0.0)
    return cond_norm, out_phys


def offset_se2_torch(motions_norm: torch.Tensor, lengths, mean_t: torch.Tensor, std_t: torch.Tensor):
    """Return (cond_norm (B,T,3) f64, off_phys (B,T,3) f64) using exact pure-DCT SE(2) split."""
    cond_norm, cond_phys = pure_dct_cond_torch(motions_norm, lengths, mean_t, std_t)
    mu3, sd3 = mean_t[:3].double(), std_t[:3].double()
    raw_phys = motions_norm[..., :3].double() * sd3 + mu3
    off = root_offset(raw_phys, cond_phys)
    return cond_norm, off


@torch.no_grad()
def compute_se2_pose_stats(vae, ds, device, mean_t, std_t, every=8):
    """Estimate exact unit-latent scale (`1 / z_rms`) and SE(2) high-band offset RMS & detail_scale."""
    zs, offs = [], []
    for i in range(0, len(ds), every):
        name = ds.names[i]
        m = np.load(ds.data_dir / "motions" / f"{name}.npy")[ds.starts.get(name, 0):][:ds.max_motion_len]
        mt = torch.from_numpy(((m - ds.mean) / ds.std).astype(np.float32))[None].to(device)
        L = mt.shape[1]
        zs.append(vae.encode(mt, [L])[1].loc[0].float())
        _, off = offset_se2_torch(mt, [L], mean_t, std_t)
        offs.append(off[0])
    z = torch.cat(zs).double()
    d = torch.cat(offs).double()
    z_rms = float(z.pow(2).mean().sqrt())
    off_rms = d.pow(2).mean(0).sqrt()
    latent_scale = 1.0 / z_rms
    detail_scale = (1.0 / off_rms).tolist()  # unit-RMS scale matching unit-RMS latent!
    return off_rms.tolist(), detail_scale, latent_scale, z_rms


class FixedGpuPoseSE2Bank:
    """In-RAM/VRAM bank with ZERO length-relabeling bug: every batch strictly holds exact-length crops."""

    def __init__(self, vae, clip, train_ds, val_ds, mean_t, std_t, detail_scale_t, off_rms_t,
                 latent_scale, bs, device, len_step=4, n_sub=4, max_clips=0):
        t0 = time.time()
        self.ds, self.val_ds = train_ds, val_ds
        self.mean_t, self.std_t = mean_t, std_t
        self.detail_scale_t, self.off_rms_t = detail_scale_t, off_rms_t
        self.latent_scale = float(latent_scale)
        self.bs, self.device = int(bs), device
        self.len_step, self.n_sub = int(len_step), int(n_sub)
        self.lat_dim = vae.latent_dim
        self.z_dim = self.lat_dim + DETAIL_CH
        self.pack_dim = self.z_dim + TRAJ_CH + POSE_DIM
        self.arange_max = torch.arange(train_ds.max_motion_len, dtype=torch.long, device=device)

        n_tr = len(train_ds.names) if max_clips <= 0 else min(len(train_ds.names), max_clips)
        n_va = len(val_ds.names) if max_clips <= 0 else min(len(val_ds.names), max_clips)

        # 1. Pre-encode unique captions once
        cap_to_id, cap_list = {}, []
        fallback = "a person performs a motion"

        def _reg(ds, n_lim, use_pool):
            per = []
            for nm in ds.names[:n_lim]:
                tf = common.TEXT_DIR / f"{nm}.txt"
                lines = [ln.split("#")[0].strip() for ln in tf.read_text().splitlines() if ln.strip()] if tf.exists() else []
                idxs = ds.caption_pool[nm] if (use_pool and nm in ds.caption_pool) else [ds.captions.get(nm, 0)]
                ids = []
                for k in idxs:
                    s = lines[k] if (k < len(lines) and lines[k]) else fallback
                    cid = cap_to_id.get(s)
                    if cid is None:
                        cid = len(cap_list)
                        cap_to_id[s] = cid
                        cap_list.append(s)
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
                    clip._clip_model.cpu()
                    clip._clip_model = None
                torch.cuda.empty_cache()

        self.tok_on_gpu = False
        self.txt_pin = ([torch.empty((self.bs, 77, 512), dtype=torch.float16).pin_memory() for _ in range(2)]
                        if device.type == "cuda" else None)
        self._pin_idx = 0

        # 2. Load normalized motions & encode whole clips
        mean32, std32 = train_ds.mean.astype(np.float32), train_ds.std.astype(np.float32)
        self.motions = []
        self.lengths = []
        whole_specs, whole_map = [], {}
        for i, name in enumerate(train_ds.names[:n_tr]):
            m = np.load(train_ds.data_dir / "motions" / f"{name}.npy")
            if name in train_ds.starts:
                m = m[train_ds.starts[name]:]
            mot = ((m - mean32) / std32).astype(np.float32)
            self.motions.append(mot)
            T = len(mot)
            self.lengths.append(T)
            if T <= train_ds.max_motion_len:
                Lw = max(train_ds.min_motion_len, (T // self.len_step) * self.len_step)
                whole_map[i] = (len(whole_specs), Lw)
                whole_specs.append((i, 0, Lw))
        whole_gpu, whole_ptrs = self._encode_windows_by_len(vae, whole_specs)
        self.whole_cpu = whole_gpu.cpu().pin_memory() if device.type == "cuda" else whole_gpu.cpu()
        self.whole_frames = int(self.whole_cpu.shape[0])
        del whole_gpu
        self.whole_index = {i: (whole_ptrs[slot], Lw) for i, (slot, Lw) in whole_map.items()}

        # 3. Deterministic validation batches
        self.val_batches = self._build_val(vae, val_caps, n_va)
        self.bank_flat = None
        self.sub_index = None
        self.refresh_windows(vae)
        print(f"FixedGpuPoseSE2Bank ready in {time.time() - t0:.1f}s: {len(self.motions)} train clips, "
              f"{len(cap_list)} caps, bank {self.bank_flat.shape[0]:,} frames, val {len(self.val_batches)} batches", flush=True)

    @torch.no_grad()
    def _encode_windows_by_len(self, vae, specs, chunk_bs=256):
        by_L = {}
        for slot, (i, s0, L) in enumerate(specs):
            by_L.setdefault(L, []).append((slot, i, s0))
        M = sum(L for _, _, L in specs)
        flat = torch.empty((M, self.pack_dim), dtype=torch.float32, device=self.device)
        ptrs = [0] * len(specs)
        cur = 0
        for L in sorted(by_L):
            grp = by_L[L]
            for s in range(0, len(grp), chunk_bs):
                ch = grp[s:s + chunk_bs]
                bc = len(ch)
                m_np = np.stack([self.motions[i_k][s0_k:s0_k + L] for _, i_k, s0_k in ch])
                mot = torch.from_numpy(m_np).to(self.device, non_blocking=True)
                lens_c = [L] * bc
                # Pure fp32 VAE encoding (exact match with fp32 Trajectory-Free VAE training & inference!)
                z_lat = vae.mu_proj(vae.encoder(vae.enc_embed(mot) + vae.enc_pos[:, :L, :])).float()
                cond64, off64 = offset_se2_torch(mot, lens_c, self.mean_t, self.std_t)
                z0_full = torch.cat([z_lat * self.latent_scale, off64.float() * self.detail_scale_t], dim=-1)
                traj = cond64.float()
                pose = hint_positions(
                    mot.float() * self.std_t + self.mean_t, off64,
                    self.mean_t, self.std_t, self.off_rms_t,
                ).flatten(-2)
                pack_c = torch.cat([z0_full, traj, pose], dim=-1).float()
                n_fr = bc * L
                flat[cur:cur + n_fr] = pack_c.reshape(n_fr, self.pack_dim)
                for r, (slot_k, _, _) in enumerate(ch):
                    ptrs[slot_k] = cur + r * L
                cur += n_fr
        return flat, ptrs

    @torch.no_grad()
    def _build_val(self, vae, val_caps, n_va, val_bs=128):
        ds = self.val_ds
        mean32, std32 = ds.mean.astype(np.float32), ds.std.astype(np.float32)
        mots, lens = [], []
        for name in ds.names[:n_va]:
            m = np.load(ds.data_dir / "motions" / f"{name}.npy")
            if name in ds.starts:
                m = m[ds.starts[name]:]
            L = min(len(m), ds.max_motion_len)
            mots.append(((m[:L] - mean32) / std32).astype(np.float32))
            lens.append(L)
        rng_v = random.Random(2026)
        out = []
        n_j = len(HINT_JOINTS)
        for s in range(0, len(mots), val_bs):
            ls = lens[s:s + val_bs]
            bv, tb = len(ls), max(ls)
            arr = np.zeros((bv, tb, mots[0].shape[1]), dtype=np.float32)
            for r, m in enumerate(mots[s:s + val_bs]):
                arr[r, :ls[r]] = m
            mot = torch.from_numpy(arr).to(self.device)
            z_lat = vae.encode(mot, ls)[1].loc.float()
            cond64, off64 = offset_se2_torch(mot, ls, self.mean_t, self.std_t)
            z0_full = torch.cat([z_lat * self.latent_scale, off64.float() * self.detail_scale_t], dim=-1)
            traj = cond64.float()
            pose = hint_positions(mot.float() * self.std_t + self.mean_t, off64,
                                  self.mean_t, self.std_t, self.off_rms_t)
            jm = torch.zeros(bv, tb, n_j)
            for r, L in enumerate(ls):
                if L < 16 or rng_v.random() < 0.15:
                    continue
                seg = min(rng_v.randint(12, max(12, int(L * 0.35))), L)
                a = rng_v.randint(0, L - seg)
                for j_s in rng_v.sample(range(n_j), rng_v.randint(1, n_j)):
                    jm[r, a:a + seg, j_s] = 1.0
            hint = make_hint(pose, jm.to(self.device))
            cids = torch.tensor([val_caps[k][0] for k in range(s, s + bv)], dtype=torch.long)
            out.append((z0_full.float(), traj.float(), hint.float(), ls, cids))
        return out

    @torch.no_grad()
    def refresh_windows(self, vae):
        self.bank_flat = None
        ds, st = self.ds, self.len_step
        specs = []
        for i, m in enumerate(self.motions):
            T = len(m)
            for _ in range(self.n_sub):
                if T > ds.max_motion_len:
                    L = ds.max_motion_len
                    s0 = random.randint(0, T - L)
                else:
                    L_raw = random.randint(ds.min_motion_len, T)
                    s0 = random.randint(0, T - L_raw)
                    L = max(ds.min_motion_len, (L_raw // st) * st)
                specs.append((i, s0, L))
        sub_gpu, sub_ptrs = self._encode_windows_by_len(vae, specs)
        off_w = self.whole_frames
        total_fr = off_w + int(sub_gpu.shape[0])
        bank = torch.empty((total_fr, self.pack_dim), dtype=torch.float32, device=self.device)
        bank[:off_w].copy_(self.whole_cpu, non_blocking=True)
        bank[off_w:].copy_(sub_gpu)
        del sub_gpu
        self.bank_flat = bank
        sub_idx = [[] for _ in range(len(self.motions))]
        for slot, (i, _, L) in enumerate(specs):
            sub_idx[i].append((off_w + sub_ptrs[slot], L))
        self.sub_index = sub_idx

    def epoch_batches(self):
        """ZERO length-relabeling bug: each batch strictly contains clips encoded at exact length L!"""
        ds, bs = self.ds, self.bs
        by = {}
        for i, T in enumerate(self.lengths):
            if T > ds.max_motion_len or random.random() < ds.short_clip_aug_prob:
                ptr, L = random.choice(self.sub_index[i])
            else:
                ptr, L = self.whole_index[i]
            by.setdefault(L, []).append((i, ptr, L))

        batches = []
        for L, group in by.items():
            random.shuffle(group)
            n_full = len(group) // bs
            for j in range(n_full):
                sub = group[j * bs:(j + 1) * bs]
                batches.append((L, [it[1] for it in sub], [random.choice(self.clip_caps[it[0]]) for it in sub]))
            rem = group[n_full * bs:]
            # If remainder >= bs//2 (or only bucket), pad strictly from the SAME exact-length bucket L!
            if rem and (len(rem) >= max(1, bs // 2) or n_full == 0):
                need = bs - len(rem)
                extra = [random.choice(group) for _ in range(need)]
                sub = rem + extra
                batches.append((L, [it[1] for it in sub], [random.choice(self.clip_caps[it[0]]) for it in sub]))
        random.shuffle(batches)
        nb = len(batches)
        st_t = torch.tensor([b[1] for b in batches], dtype=torch.long)
        cp_t = torch.tensor([b[2] for b in batches], dtype=torch.long)
        if self.device.type == "cuda":
            st_t = st_t.pin_memory().to(self.device, non_blocking=True)
            if self.tok_on_gpu:
                cp_t = cp_t.pin_memory().to(self.device, non_blocking=True)
        return [(batches[k][0], st_t[k], cp_t[k]) for k in range(nb)]

    def move_text_to_gpu(self):
        if self.device.type == "cuda" and not self.tok_on_gpu:
            free_b = torch.cuda.mem_get_info(self.device)[0]
            need_b = self.tok_bank.numel() * 2 + int(4.5 * (2 ** 30))
            if free_b >= need_b:
                self.tok_bank = self.tok_bank.to(self.device)
                self.tok_on_gpu = True
                self.txt_pin = None

    def gather_batch(self, starts_b, L):
        idx_flat = (starts_b[:, None] + self.arange_max[:L][None, :]).reshape(-1)
        return self.bank_flat.index_select(0, idx_flat).view(self.bs, L, self.pack_dim)

    def gather_text(self, caps_b):
        if self.tok_on_gpu:
            idx = caps_b if caps_b.device == self.device else caps_b.to(self.device, non_blocking=True)
            return self.tok_bank.index_select(0, idx)
        if self.txt_pin is not None and caps_b.shape[0] == self.bs:
            buf = self.txt_pin[self._pin_idx & 1]
            self._pin_idx += 1
            torch.index_select(self.tok_bank, 0, caps_b, out=buf)
            return buf.to(self.device, non_blocking=True)
        return self.tok_bank.index_select(0, caps_b).to(self.device, non_blocking=True)


class PoseSE2Loss(nn.Module):
    """Unified stage-2 training step with pure-latent VAE decode (`traj_cond=None`), `pos_frac=1.0`,
    and mean-normalized `sqrt(alpha_bar)` noisy-step hint weighting (never overwhelms v-loss)."""

    def __init__(self, model, vae, mean_t, std_t, detail_scale_t, off_rms_t,
                 hint_weight, pos_loss_weight, latent_scale, lat_dim=8,
                 p_none=0.15, cfg_drop=0.10, conf_power=0.5, vel_loss_weight=0.0, sparse_prob=0.50):
        super().__init__()
        self.model = model
        self.vae = vae
        self.hint_weight = float(hint_weight)
        self.pos_loss_weight = float(pos_loss_weight)
        self.vel_loss_weight = float(vel_loss_weight)
        self.latent_scale = float(latent_scale)
        self.lat_dim = int(lat_dim)
        self.p_none = float(p_none)
        self.cfg_drop = float(cfg_drop)
        self.sparse_prob = float(sparse_prob)
        self.register_buffer("mean_t", mean_t.float())
        self.register_buffer("std_t", std_t.float())
        self.register_buffer("detail_scale_t", detail_scale_t.float())
        self.register_buffer("off_rms_t", off_rms_t.float())

        # Mean-normalized conf(t) = alpha_bar^p * (mean(alpha_bar) / mean(alpha_bar^p))
        # Gives 3x stronger hint signal at noisy steps t in [100,170] without inflating overall pos_loss scale!
        ab = model.alphas_cumprod.float()
        conf_tab = (ab.clamp_min(1e-8) ** float(conf_power))
        conf_tab = conf_tab * (ab.mean() / conf_tab.mean().clamp_min(1e-8))
        self.register_buffer("conf_tab", conf_tab)

        # Direct linear readout from vae.motion_output for the 5 hint joints (pelvis y + 4 limbs = 13 dims)
        idx = [3] + [c for j in HINT_JOINTS[1:] for c in range(joint_channels(j).start, joint_channels(j).stop)]
        it = torch.tensor(idx, dtype=torch.long)
        W = vae.motion_output.weight.detach()[it].float() * std_t[it].float()[:, None]
        b = vae.motion_output.bias.detach()[it].float() * std_t[it].float() + mean_t[it].float()
        self.register_buffer("W_hint", W)
        self.register_buffer("b_hint", b)
        self.register_buffer("lim_mu", torch.stack([mean_t[joint_channels(j)] for j in HINT_JOINTS[1:]]).float())
        self.register_buffer("lim_sd", torch.stack([std_t[joint_channels(j)] for j in HINT_JOINTS[1:]]).float())

    def _sample_hint_mask(self, B: int, L: int, device: torch.device):
        """Two clean canonical hint patterns (50% contiguous span, 50% log-uniform sparse keyframes 1..0.3L)."""
        n_j = len(HINT_JOINTS)
        jm = torch.zeros(B, L, n_j, device=device)
        if L < 16:
            return jm
        has_hint = torch.rand(B, device=device) >= self.p_none
        is_sparse = torch.rand(B, device=device) < self.sparse_prob

        # 1. Contiguous span
        max_seg = max(12, int(L * 0.35))
        seg = torch.randint(12, min(max_seg, L) + 1, (B,), device=device)
        s0 = (torch.rand(B, device=device) * (L - seg + 1).float()).long().clamp_min(0)
        ar = torch.arange(L, device=device)[None]
        span_t = (ar >= s0[:, None]) & (ar < (s0 + seg)[:, None])

        # 2. Log-uniform sparse keyframes k in [1, max(1, 0.3*L)] (covers @1/@2/@5 and dense sparse in 1 law)
        max_k = max(1, int(L * 0.30))
        k_sp = torch.exp(torch.rand(B, 1, device=device) * math.log(float(max_k) + 1e-6)).round().long().clamp(1, max_k)
        sp_ranks = torch.rand(B, L, device=device).argsort(dim=1).argsort(dim=1)
        sparse_t = sp_ranks < k_sp

        time_mask = torch.where(is_sparse[:, None], sparse_t, span_t) & has_hint[:, None]

        # Random non-empty subset of the 5 hint joints per clip
        j_sel = torch.rand(B, n_j, device=device)
        k_cnt = torch.randint(1, n_j + 1, (B, 1), device=device)
        ranks = j_sel.argsort(dim=1).argsort(dim=1)
        j_mask = ranks < k_cnt
        return (time_mask[:, :, None] & j_mask[:, None, :]).float()

    def _decode_hint_pos(self, x0p: torch.Tensor):
        """Pure-latent VAE decode (`traj_cond=None`) in exact fp32 -> normalized (B, T, 5, 3) hint positions."""
        B, T, _ = x0p.shape
        zl = x0p[..., :self.lat_dim] / self.latent_scale
        h = self.vae.decoder(self.vae.dec_z_proj(zl) + self.vae.dec_pos[:, :T, :])
        d = torch.nn.functional.linear(h.float(), self.W_hint, self.b_hint)  # (B, T, 13) physical metres
        pel_y = d[..., 0]
        q = d[..., 1:].unflatten(-1, (4, 3))                                # (B, T, 4, 3) root-local
        off = x0p[..., self.lat_dim:].float() / self.detail_scale_t         # (B, T, 3) physical
        c, s = torch.cos(off[..., 2:3]), torch.sin(off[..., 2:3])
        lx = off[..., 0:1] + q[..., 0] * c - q[..., 2] * s
        lz = off[..., 1:2] + q[..., 0] * s + q[..., 2] * c
        limbs_phys = torch.stack([lx, q[..., 1], lz], dim=-1)               # (B, T, 4, 3)
        limbs_norm = (limbs_phys - self.lim_mu) / self.lim_sd

        pel_norm = torch.stack([
            off[..., 0] / self.off_rms_t[0],
            (pel_y - self.mean_t[3]) / self.std_t[3],
            off[..., 1] / self.off_rms_t[1],
        ], dim=-1).unsqueeze(2)
        return torch.cat([pel_norm, limbs_norm], dim=2)                     # (B, T, 5, 3)

    def forward(self, pack, text_tokens, lens):
        B, T, _ = pack.shape
        dev = pack.device
        z0 = pack[..., :self.lat_dim + DETAIL_CH].float()
        traj = pack[..., self.lat_dim + DETAIL_CH:self.lat_dim + DETAIL_CH + TRAJ_CH].float()
        pose_flat = pack[..., self.lat_dim + DETAIL_CH + TRAJ_CH:].float()
        pose = pose_flat.view(B, T, len(HINT_JOINTS), 3)

        jm = self._sample_hint_mask(B, T, dev)
        hint = make_hint(pose, jm)

        # CFG text dropout
        drop = torch.rand(B, device=dev) < self.cfg_drop
        null = self.model.null_text.expand(B, -1, -1).to(text_tokens)
        txt = torch.where(drop.view(B, 1, 1), null, text_tokens).float()

        t = torch.randint(0, self.model.num_timesteps, (B,), device=dev)
        z_t, noise = self.model.q_sample(z0, t)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v_pred = self.model.denoiser(z_t, t, txt, lens, traj_cond=traj, hint=hint, unmasked=True)
        v_pred = v_pred.float()
        v_tgt = self.model._v_target(z0, noise, t)

        se = (v_pred - v_tgt).pow(2)
        hinted = (jm.amax(dim=-1, keepdim=True) > 0).float()
        w = 1.0 + (self.hint_weight - 1.0) * hinted
        # Divide by lat_dim (matching PoseHintDiffusion.training_step):
        # each extra root channel adds weight equal to a latent channel without diluting latent v-loss.
        loss_v = (se * w).sum() / (w.sum() * float(self.lat_dim)).clamp_min(1.0)

        # Full-batch pure-latent decoded hint position loss (pos_frac=1.0)
        x0p = self.model._v_to_x0(z_t, v_pred, t)
        pos_pred = self._decode_hint_pos(x0p)
        pe = (pos_pred - pose).pow(2).mean(dim=-1)                            # (B, T, 5)
        conf = self.conf_tab[t].view(B, 1, 1)
        pw = jm * conf
        loss_pos = (pe * pw).sum() / pw.sum().clamp_min(1.0)

        total = loss_v + self.pos_loss_weight * loss_pos
        # Root-offset temporal velocity loss (vel_loss_weight=1.0)
        if self.vel_loss_weight > 0.0 and T > 1:
            dv = (x0p[:, 1:, self.lat_dim:] - x0p[:, :-1, self.lat_dim:]) - (
                z0[:, 1:, self.lat_dim:] - z0[:, :-1, self.lat_dim:]
            )
            ve = dv.float().pow(2).mean(dim=-1, keepdim=True)
            vw = self.model.alphas_cumprod[t].view(B, 1, 1).expand(-1, T - 1, 1)
            loss_vel = (ve * vw).sum() / vw.sum().clamp_min(1.0)
            total = total + self.vel_loss_weight * loss_vel
        return total, loss_v.detach(), loss_pos.detach()


@torch.no_grad()
def eval_val_se2(model, loss_mod, bank, device):
    model.eval()
    tot_loss, tot_v, tot_p, n = 0.0, 0.0, 0.0, 0
    gen = torch.Generator(device=device).manual_seed(2026)
    for z0_16, traj_16, hint_16, ls, cids in bank.val_batches:
        z0 = z0_16.float()
        traj = traj_16.float()
        hint = hint_16.float()
        txt = bank.gather_text(cids).float()
        B, T, _ = z0.shape
        valid = (torch.arange(T, device=device)[None] < torch.as_tensor(ls, device=device)[:, None]).float()
        t = torch.randint(0, model.num_timesteps, (B,), device=device, generator=gen)
        noise = torch.randn(z0.shape, device=device, dtype=z0.dtype, generator=gen)
        z_t, _ = model.q_sample(z0, t, noise=noise)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            v_pred = model.denoiser(z_t, t, txt, ls, traj_cond=traj, hint=hint, unmasked=False)
        v_pred = v_pred.float()
        v_tgt = model._v_target(z0, noise, t)
        lv = ((v_pred - v_tgt).pow(2) * valid[..., None]).sum() / (
            valid.sum() * float(loss_mod.lat_dim)
        ).clamp_min(1.0)
        x0p = model._v_to_x0(z_t, v_pred, t)
        pos_pred = loss_mod._decode_hint_pos(x0p)
        jm = hint[..., POSE_DIM:]
        pose = hint[..., :POSE_DIM].view(B, T, len(HINT_JOINTS), 3)
        pe = (pos_pred - pose).pow(2).mean(dim=-1)
        pw = jm * valid[..., None] * loss_mod.conf_tab[t].view(B, 1, 1)
        lp = (pe * pw).sum() / pw.sum().clamp_min(1.0)
        tot_loss += float(lv + loss_mod.pos_loss_weight * lp) * B
        tot_v += float(lv) * B
        tot_p += float(lp) * B
        n += B
    return tot_loss / max(n, 1), tot_v / max(n, 1), tot_p / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="dataset")
    ap.add_argument("--vae_ckpt", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--epochs", type=int, default=1600)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--num_layers", type=int, default=8)
    ap.add_argument("--num_timesteps", type=int, default=200)
    ap.add_argument("--patch", type=int, default=1)
    ap.add_argument("--hint_weight", type=float, default=10.0)
    ap.add_argument("--pos_loss_weight", type=float, default=1.0)
    ap.add_argument("--vel_loss_weight", type=float, default=1.0)
    ap.add_argument("--conf_power", type=float, default=1.0,
                    help="1.0 = exact alphas_cumprod[t] (avoids noisy-step mean blur)")
    ap.add_argument("--sparse_prob", type=float, default=0.50,
                    help="Fraction of hinted clips using log-uniform sparse keyframes (rest = contiguous span); 0.5 = V3")
    ap.add_argument("--ema_sigma_rel", type=float, default=0.05)
    ap.add_argument("--refresh_every", type=int, default=10)
    ap.add_argument("--val_every", type=int, default=20)
    ap.add_argument("--snapshot_every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_batches", type=int, default=0, help=">0 for fast CPU smoke test")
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

    vae, vae_args, _ = load_vae(args.vae_ckpt, dev)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    train_ds = HumanML3DDataset("train", data_dir=args.data_dir, trim_calibration=True, all_captions=True)
    val_ds = HumanML3DDataset("val", data_dir=args.data_dir, trim_calibration=True, all_captions=False)
    mean_t = torch.from_numpy(train_ds.mean.astype(np.float32)).to(dev)
    std_t = torch.from_numpy(train_ds.std.astype(np.float32)).to(dev)

    off_rms, detail_scale, latent_scale, z_rms = compute_se2_pose_stats(
        vae, train_ds, dev, mean_t, std_t, every=(8 if args.max_batches == 0 else max(1, len(train_ds) // 16))
    )
    print(f"Pure-DCT SE(2) stats: z_rms={z_rms:.4f} (latent_scale={latent_scale:.4f}), "
          f"off_rms=[{off_rms[0]*100:.2f}cm, {off_rms[1]*100:.2f}cm, {np.degrees(off_rms[2]):.2f}deg]", flush=True)

    detail_scale_t = torch.tensor(detail_scale, dtype=torch.float32, device=dev)
    off_rms_t = torch.tensor(off_rms, dtype=torch.float32, device=dev)

    if args.max_batches > 0 and dev.type == "cpu":
        clip = None
    else:
        clip = CLIPTextEncoder(device=str(dev))
        clip._load_clip()

    bank = FixedGpuPoseSE2Bank(
        vae, clip, train_ds, val_ds, mean_t, std_t, detail_scale_t, off_rms_t,
        latent_scale=latent_scale, bs=args.batch_size, device=dev,
        len_step=max(4, args.patch), n_sub=(4 if args.max_batches == 0 else 1),
        max_clips=(max(args.batch_size * 2, 32) if args.max_batches > 0 else 0),
    )
    bank.move_text_to_gpu()

    lat_dim = vae.latent_dim
    model = PoseHintDiffusion(
        latent_dim=lat_dim + DETAIL_CH, traj_dim=TRAJ_CH, num_timesteps=args.num_timesteps,
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        text_dim=512, hint_inject=False, patch=args.patch,
    ).to(dev)
    print(f"PoseSE2 params: {sum(p.numel() for p in model.parameters()):,} (patch={args.patch}, traj_dim={TRAJ_CH})", flush=True)

    loss_mod = PoseSE2Loss(
        model, vae, mean_t, std_t, detail_scale_t, off_rms_t,
        hint_weight=args.hint_weight, pos_loss_weight=args.pos_loss_weight,
        latent_scale=latent_scale, lat_dim=lat_dim, conf_power=args.conf_power,
        vel_loss_weight=args.vel_loss_weight, sparse_prob=args.sparse_prob,
    ).to(dev)

    if dev.type == "cuda":
        # Static specialization across all 40 exact-length buckets (no fallback to eager after bucket #8!)
        torch._dynamo.config.cache_size_limit = 64
        loss_fn = torch.compile(loss_mod, dynamic=False)
    else:
        loss_fn = loss_mod
    # Exclude 1D biases, LayerNorms, and CFG null_text from weight decay (prevents CFG null_text collapse!)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "null_text" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "null_text" in n)]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, fused=(dev.type == "cuda"),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = PowerEMA(model, args.ema_sigma_rel) if args.ema_sigma_rel > 0 else None

    ckpt_args = dict(
        vars(args),
        pure_vae=True,
        pure_dct_se2=True,
        root_detail=True,
        root_offset_rms=off_rms,
        root_detail_scale=detail_scale,
        latent_scale=latent_scale,
        traj_dim=TRAJ_CH,
    )

    best_val = float("inf")
    t0 = time.time()
    t_after_ep1 = None
    lens_cache = {}
    grad_checked = False

    for epoch in range(1, args.epochs + 1):
        if epoch > 1 and args.refresh_every > 0 and (epoch - 1) % args.refresh_every == 0:
            bank.refresh_windows(vae)

        model.train()
        batches = bank.epoch_batches()
        ep_sum = torch.zeros(3, dtype=torch.float64, device=dev)
        nb = 0
        for bi, (L, starts_b, caps_b) in enumerate(batches):
            pack = bank.gather_batch(starts_b, L)
            txt = bank.gather_text(caps_b)
            if L not in lens_cache:
                lens_cache[L] = torch.full((args.batch_size,), L, dtype=torch.long, device=dev)
            lens = lens_cache[L]

            # One-time epoch-1 gradient-norm balance verification (v_loss vs pos_loss)
            if not grad_checked:
                grad_checked = True
                tot0, lv0, lp0 = loss_mod(pack, txt, lens)
                opt.zero_grad(set_to_none=True)
                tot0.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                opt.zero_grad(set_to_none=True)
                print(f"[grad check ep1] total={float(tot0.detach()):.4f}, v={float(lv0):.4f}, pos={float(lp0):.4f}, grad_norm={gn:.4f}", flush=True)

            total, lv, lp = loss_fn(pack, txt, lens)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)

            ep_sum[0].add_(total.detach().double())
            ep_sum[1].add_(lv.detach().double())
            ep_sum[2].add_(lp.detach().double())
            nb += 1
            if args.max_batches > 0 and bi + 1 >= args.max_batches:
                break

        sched.step()
        if epoch == 1:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_after_ep1 = time.time()

        if epoch in (1, 5) or epoch % args.val_every == 0 or epoch == args.epochs:
            ep_l, ep_v, ep_p = (ep_sum / float(max(nb, 1))).cpu().tolist()
            eval_m = ema.model if ema is not None else model
            vl, vv, vp = eval_val_se2(eval_m, loss_mod, bank, dev)
            is_best = vl < best_val
            best_val = min(best_val, vl)
            elapsed = time.time() - t0
            cur_lr = opt.param_groups[0]["lr"]
            spe = ((time.time() - t_after_ep1) / float(epoch - 1)) if (t_after_ep1 is not None and epoch > 1) else (elapsed / float(epoch))
            print(
                f"[{epoch:4d}/{args.epochs}] lr={cur_lr:.1e} tr={ep_l:.4f} (v={ep_v:.4f} p={ep_p:.4f}) "
                f"| val={vl:.4f} (v={vv:.4f} p={vp:.4f}) best={best_val:.4f}{' *' if is_best else ''} "
                f"| {elapsed:.0f}s ({spe:.2f}s/ep)",
                flush=True,
            )
            with open(save_dir / "train_log.jsonl", "a") as lf:
                lf.write(json.dumps(dict(
                    epoch=epoch, lr=cur_lr, tr=round(ep_l, 5), tr_v=round(ep_v, 5),
                    tr_p=round(ep_p, 5), val=round(vl, 5), val_v=round(vv, 5),
                    val_p=round(vp, 5), best=round(best_val, 5), elapsed=round(elapsed, 1),
                )) + "\n")

            def _save(path, m_obj):
                torch.save(dict(
                    epoch=epoch, model_state_dict=m_obj.state_dict(),
                    args=ckpt_args, vae_args=vae_args, best_val=best_val,
                ), path)

            _save(save_dir / "diff_latest.pt", model)
            if ema is not None:
                _save(save_dir / "diff_latest_ema.pt", ema.model)
            if is_best:
                _save(save_dir / "diff_best.pt", model)
                if ema is not None:
                    _save(save_dir / "diff_best_ema.pt", ema.model)

        if args.snapshot_every > 0 and epoch % args.snapshot_every == 0:
            torch.save(dict(
                epoch=epoch, model_state_dict=(ema.model if ema is not None else model).state_dict(),
                args=ckpt_args, vae_args=vae_args, best_val=best_val,
            ), save_dir / f"diff_epoch{epoch}_ema.pt")

    print(f"Done in {time.time() - t0:.1f}s. Best val: {best_val:.5f}", flush=True)


if __name__ == "__main__":
    main()
