"""Reading the VAE decoder's output as one joint trajectory.

The decoder predicts every frame's joint positions (channels 4:67, and the
pelvis height 3) and, separately, every joint's step to the next frame
(channels 193:259). Its positions carry frame-to-frame noise that its steps do
not (on HumanML3D reconstructions the 4th difference of the decoded wrists is
3.3x the data's, of the decoded steps 0.6x). The motion read from a decode is
the trajectory that agrees with both, each by its error variance (maximum
likelihood under independent Gaussian errors), per joint and axis:

    J = argmin  |J - P|^2 / s_p^2  +  sum_t |J[t+1] - J[t] - V[t]|^2 / s_v^2

a screened Poisson (gradient-domain) reconstruction, (lam I + D^T D) J =
lam P + D^T V with lam = s_v^2 / s_p^2. The pelvis's floor path and heading are the
trajectory's and are not read from here -- unless the pose model generates
the root's offset from the trajectory: those are positions too, with the
frame noise of a raw state channel, and the decoder's root channels are their
steps (fuse_root).

lam is a property of the decoder: the ratio of its two error variances on
reconstructions of 400 random HumanML3D *train* clips (fit_lam; cached per
checkpoint in checkpoints/decode_fusion_lam.json). For the paper's decoder
(vae_dec_smooth, latest): s_p = 1.55 cm, s_v = 0.532 cm/frame,
lam = 0.1174."""
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from . import effector_edit as _ee
from . import root_frame as _rf

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints", "decode_fusion_lam.json")
_VEL = slice(193, 259)


def world_steps(m, heading):
    """Decoded per-joint steps (T,22,3) in the world: vel[t] = R(-H[t]) (J[t+1] - J[t])."""
    T = len(m)
    v = m[:, _VEL].reshape(T, 22, 3).astype(np.float64)
    W = np.empty_like(v)
    W[..., 0], W[..., 2] = _rf.rotate(heading[:, None], v[..., 0], v[..., 2])
    W[..., 1] = v[..., 1]
    return W


def fuse(m, lam):
    """(T,263) denormalised decode -> the same with positions (and the joint
    steps, recomputed from them) of the fused trajectory."""
    m = np.asarray(m, np.float64)
    T = len(m)
    if T < 3:
        return m
    P, aux = _ee.feats_to_joints(m)
    V = world_steps(m, aux[0])
    D = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
    X = spla.splu((lam * sp.eye(T) + D.T @ D).tocsc()).solve(
        lam * P.reshape(T, 66) + D.T @ V[:-1].reshape(T - 1, 66)).reshape(T, 22, 3)
    J = P.copy()
    J[:, 1:] = X[:, 1:]
    J[:, 0, 1] = X[:, 0, 1]
    out = _ee.joints_to_feats(m, J, aux)
    out[:, 3] = J[:, 0, 1]
    return out


def fuse_root(m, x, z, h, lam, lam_h):
    """The root's floor path and heading read as the joints are. Positions:
    x, z, h (T,) -- no drift, frame-to-frame noise. Steps: the decode's own root
    channels of m (T,263, denormalised) -- the heading's half step (0), the
    floor step in the next frame's facing (1:3); smooth, drifting. -> the path
    x, z, h that agrees with both, each by its error variance (lam the floor
    path's, lam_h the heading's): the heading first, the floor steps turned by it."""
    T = len(m)
    if T < 3:
        return x, z, h
    D = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
    lap = D.T @ D
    h = spla.splu((lam_h * sp.eye(T) + lap).tocsc()).solve(lam_h * np.asarray(h, np.float64) + D.T @ (2.0 * m[:-1, 0].astype(np.float64)))
    dx, dz = _rf.rotate(h[1:], m[:-1, 1].astype(np.float64), m[:-1, 2].astype(np.float64))
    X = spla.splu((lam * sp.eye(T) + lap).tocsc()).solve(lam * np.stack([x, z], 1) + D.T @ np.stack([dx, dz], 1))
    return X[:, 0], X[:, 1], h


def _train_clips(dataset_dir, min_len=40, max_len=200):
    """The HumanML3D train split as the evaluation loader reads it (whole clips
    and their time-tagged segments, 40 <= T < 200)."""
    out = []
    for name in open(os.path.join(dataset_dir, "train.txt")).read().split():
        mp, tp = os.path.join(dataset_dir, "motions", name + ".npy"), os.path.join(dataset_dir, "texts", name + ".txt")
        if not (os.path.exists(mp) and os.path.exists(tp)):
            continue
        motion = np.load(mp).astype(np.float32)
        if not min_len <= len(motion) < max_len:
            continue
        whole = False
        for line in open(tp).read().strip().split("\n"):
            p = line.strip().split("#")
            if len(p) < 4:
                continue
            f = 0.0 if p[2] in ("", "nan") else float(p[2])
            to = 0.0 if p[3] in ("", "nan") else float(p[3])
            f, to = (0.0 if np.isnan(f) else f), (0.0 if np.isnan(to) else to)
            if f == 0.0 and to == 0.0:
                whole = True
            else:
                seg = motion[int(f * 20):int(to * 20)]
                if min_len <= len(seg) < max_len:
                    out.append(seg)
        if whole:
            out.append(motion)
    return out


@torch.no_grad()
def fit_lam(vae, mean, std, dataset_dir, n=400, seed=0):
    """s_v^2 / s_p^2 of the decoder's reconstructions (root-relative positions,
    world steps) of n random train clips. Returns (lam, s_p, s_v)."""
    dev = next(vae.parameters()).device
    clips = _train_clips(dataset_dir)
    ep, ev = [], []
    for i in np.random.default_rng(seed).choice(len(clips), n, replace=False):
        g = clips[i]; L = len(g)
        x = torch.from_numpy((g - mean) / std)[None].float().to(dev)
        _, d = vae.encode(x, [L])
        m = vae.decode(d.loc, [L], traj_cond=x[:, :, :4])[0].cpu().numpy() * std + mean
        P, a = _ee.feats_to_joints(m.astype(np.float64)); Pg, _ = _ee.feats_to_joints(g.astype(np.float64))
        ep.append(((P - P[:, :1]) - (Pg - Pg[:, :1]))[:, 1:].ravel())
        ev.append((world_steps(m, a[0])[:-1] - np.diff(Pg, axis=0))[:, 1:].ravel())
    sp2, sv2 = np.var(np.concatenate(ep)), np.var(np.concatenate(ev))
    return float(sv2 / sp2), float(np.sqrt(sp2)), float(np.sqrt(sv2))


def lam_for(path, vae, mean, std, dataset_dir):
    """The decoder's lam, fitted once per checkpoint file and cached."""
    key = f"{os.path.realpath(path)}@{os.path.getmtime(path):.0f}"
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    if key not in cache:
        lam, s_p, s_v = fit_lam(vae, mean, std, dataset_dir)
        cache[key] = dict(lam=lam, s_p=s_p, s_v=s_v)
        json.dump(cache, open(CACHE, "w"), indent=1)
        print(f"[decode_fusion] {os.path.basename(path)}: s_p {s_p * 100:.2f} cm, s_v {s_v * 100:.3f} cm/frame, lam {lam:.4f}")
    return cache[key]["lam"]


def read_fused(vae, mean, std, lam):
    """Make vae.decode return the fused reading of its output (normalised in,
    normalised out, the same signature)."""
    decode = vae.decode
    mean_t, std_t = torch.from_numpy(np.asarray(mean)), torch.from_numpy(np.asarray(std))

    def fused_decode(z, lengths, traj_cond=None):
        out = decode(z, lengths, traj_cond=traj_cond)
        mu, sd = mean_t.to(out), std_t.to(out)
        res = out.clone()
        for i, L in enumerate(lengths):
            L = int(L)
            m = (out[i, :L] * sd + mu).double().cpu().numpy()
            res[i, :L] = (torch.from_numpy(fuse(m, lam)).to(out) - mu) / sd
        return res
    vae.decode = fused_decode
    return vae
