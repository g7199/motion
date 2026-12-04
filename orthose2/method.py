"""The method's sampler, written as the one thing it does.

Which trajectory stage runs is read from the trajectory checkpoint (load: M.low_band).

The low-band method (models/lowpass_trajectory, plan_low): the trajectory stage generates the LOW BAND of the root
(its floor path, facing and height, as whitened DCT-II modes of the local channels); the pose stage generates the pose
latent and the root's HIGH BAND -- its offset from the low-band path, three state channels in metres -- on that path,
with the limb targets as hints; one whole-body Laplacian edit then meets every target exactly. The pelvis's targets
are met by the networks' own motion:
  trajectory  the model's own carve at every step (lowpass_trajectory.sample_trajectories). A pelvis floor anchor
              (no height) cannot be a hint of the pose stage, a facing neither: the finished plan is projected onto
              them -- the posterior mean of its whitened modes given the targets, the root's high band (measured on
              the training split, dataset/LowBandCov.npz) as their noise (lowpass_trajectory.project_plan);
  pose        the root = path + offset: at every step the offset is carried onto the gauge (zero at frame 0), the
              pelvis's floor targets and the facings by the Laplacian channel edit (offset_projection): the root's
              positions meet them as the networks' own motion, before the final edit. The root is then read as
              every joint of the decode is (models/decode_fusion): the path that agrees with these positions -- no
              drift, but the frame noise of a raw state channel -- and with the decoder's own steps of the root,
              each by its frame-to-frame error variance (fuse_root; the weights: fit_root_fusion).

The earlier method (models/trajectory_model: the full-band smoothed root, below), kept for the checkpoints trained
with it. Two diffusion models are sampled in turn, each with DDIM and classifier-free guidance on the text:

  trajectory  the trajectory network (models/trajectory_model). At every step its clean estimate is carried onto the
              targets by the least change that meets them (a Laplacian edit), weighed by the signal level alpha_bar of
              the state the step goes to (nothing at pure noise, exact at the last step), and the step goes on from
              the carried estimate with the model's own noise;
  pose        the pose latent diffusion on the planned trajectory, the model alone;

and the decoded motion is carried onto all its targets once, exactly, by one whole-body Laplacian edit.

    M = load(traj_checkpoint, pose_checkpoint, vae_checkpoint)
    motions = generate_batch(M, specs, traj_guidance, motion_guidance)

Each request's noise, for both stages, is drawn from its own seed on the CPU: its motion does not depend on the
requests it is batched with, nor on the device.

A request gives its text, the pelvis's floor position (anchors) and facing (heading anchors) at frames, its height,
joint targets (the five joints and the toes / head through their carriers), and contacts for the final edit: a point
carried by a joint (the palm or a held tool's tip, `reach` along the forearm), some of its axes free.

The trajectory carry (in the network's normalised channels):
  1. joint targets (the hint joints, and a toe through its ankle) -- the least change of the root and the slot
     joints that puts the slots on their targets;
  2. pelvis anchors (given, and the head's, where the estimate's body has the pelvis under the head) and heading
     anchors -- the least change of the root channels, then the Laplacian path edit;
  3. the root's change low-passed over the window the trajectory is smoothed with (the network's state is the
     smoothed root);
  4. the slot joints exactly on their targets.
"""
import json
import os
import types

import numpy as np
import torch

from orthose2.common import smooth_traj_cond
from orthose2.models import body_edit as _be
from orthose2.models import decode_fusion as _fusion
from orthose2.models import effector_edit as _ee
from orthose2.models import laplacian_edit as _lap
from orthose2.models import root_frame as _rf
from orthose2.models.pose_hint_diffusion import HINT_JOINTS, PACK_SLOTS, joint_channels, make_hint
from orthose2.models import lowpass_trajectory as _lt
from orthose2.models.trajectory_model import N_JT, JT_JOINTS, SLOT_JOINTS, CARRIER_OF, root_path, slot_local, slot_world

COND_WINDOW = 15            # the trajectory's smoothing window (common.smooth_traj_cond), the network's state space
TRAJ_GUIDANCE = 2.5         # the text guidance of the two stages (chosen on the validation split, 2026-11-12)
POSE_GUIDANCE = 3.5
LOW_TRAJ_GUIDANCE = 3.0     # the low-band trajectory model's text guidance and steps (validation split, 2026-11-29)
LOW_TRAJ_STEPS = 30
OFFSET_PROJECTION = True    # the pose stage projects its root offset onto what the request fixes of the root (root_targets)
PLAN_PROJECTION = True      # the finished low-band plan is projected onto the pelvis's floor anchors and the facings


# ── the trajectory carry ───────────────────────────────────────────────────
def slot_least_change(x0, scale, shift, ee_mean, ee_std, targets, iters=3):
    """(T,4+EE) normalised clean estimate -> the least change of it, in the network's own normalised channels (root
    turn rate, body-frame velocity and the slot joints alike), that puts slot joints on world targets
    [(frame, slot k, xyz[, offset])] -- the slot joint, or a joint it carries at the body-frame offset (a toe, its
    ankle): Gauss-Newton with the minimum-norm step. A target is met by moving the body and by moving the joint
    within it, as the channel statistics weigh them.

    With w = p[f] + R(H[f]) l: dw/dv[u] = R(H[u+1]) (u < f), dw/drv[u] = 2 perp(w - p[u]) (u < f),
    dw/dl = R(H[f]) (x, z) and 1 (y)."""
    T = x0.shape[0]
    tg = [(int(c[0]), int(c[1]), np.asarray(c[2], np.float64), np.asarray(c[3], np.float64) if len(c) > 3 else np.zeros(3))
          for c in targets if 0 <= int(c[0]) < T]
    if not tg:
        return x0
    sc, sh, em, es = (a.double().cpu().numpy() for a in (scale, shift, ee_mean, ee_std))
    x = x0.double().cpu().numpy().copy()
    nR = 4 * T
    slot = {}                                   # each targeted joint's three unknowns
    for f, k, _, _ in tg:
        slot.setdefault((f, k), len(slot))
    n = len(tg)
    fr = np.array([f for f, _, _, _ in tg]); ks = np.array([k for _, k, _, _ in tg])
    W = np.stack([w for _, _, w, _ in tg]); O = np.stack([o for _, _, _, o in tg])
    ch = 3 * ks[:, None] + np.arange(3)[None, :]                      # (n,3) each target's slot channels
    E, Mn = es[ch], em[ch]
    j0 = nR + 3 * np.array([slot[(f, k)] for f, k, _, _ in tg])
    sf_, sk_ = np.array([f for f, _ in slot]), np.array([k for _, k in slot])
    ar = np.arange(T)
    low = (ar[None, :T - 1] < fr[:, None]).astype(np.float64)        # (n,T-1) the steps before each target's frame
    lw = (ar[None, :] < fr[:, None]).astype(np.float64)              # (n,T)
    i0, i1, i2 = 3 * np.arange(n), 3 * np.arange(n) + 1, 3 * np.arange(n) + 2
    cv, cz, cr = 1 + 4 * ar[None, :T - 1], 2 + 4 * ar[None, :T - 1], 4 * ar[None, :]
    for _ in range(iters):
        ph = x[:, :4] * sc + sh
        H = np.concatenate([[0.0], 2.0 * np.cumsum(ph[:-1, 0])])
        c1, s1 = np.cos(H[1:]), np.sin(H[1:])
        st = np.stack([ph[:-1, 1] * c1 - ph[:-1, 2] * s1, ph[:-1, 1] * s1 + ph[:-1, 2] * c1], 1)
        P = np.concatenate([np.zeros((1, 2)), np.cumsum(st, 0)])
        J = np.zeros((3 * n, nR + 3 * len(slot))); r = np.zeros(3 * n)
        cf, sf = np.cos(H[fr]), np.sin(H[fr])
        l = x[fr[:, None], 4 + ch] * E + Mn + O
        wxz = P[fr] + np.stack([l[:, 0] * cf - l[:, 2] * sf, l[:, 0] * sf + l[:, 2] * cf], 1)
        # x, z through the root: its steps and its turns before f
        J[i0[:, None], cv] = low * c1 * sc[1]; J[i0[:, None], cz] = -low * s1 * sc[2]
        J[i1[:, None], cv] = low * s1 * sc[1]; J[i1[:, None], cz] = low * c1 * sc[2]
        d = wxz[:, None, :] - P[None]
        J[i0[:, None], cr] = -2.0 * d[..., 1] * lw * sc[0]
        J[i1[:, None], cr] = 2.0 * d[..., 0] * lw * sc[0]
        # x, z, y through the joint in the body
        J[i0, j0] = cf * E[:, 0]; J[i0, j0 + 2] = -sf * E[:, 2]
        J[i1, j0] = sf * E[:, 0]; J[i1, j0 + 2] = cf * E[:, 2]
        J[i2, j0 + 1] = E[:, 1]
        r[i0], r[i1], r[i2] = W[:, 0] - wxz[:, 0], W[:, 2] - wxz[:, 1], W[:, 1] - l[:, 1]
        A = J @ J.T
        A += 1e-6 * np.trace(A) / len(A) * np.eye(len(A))
        dx = J.T @ np.linalg.solve(A, r)
        x[:, :4] += dx[:nR].reshape(T, 4)
        x[sf_[:, None], 4 + 3 * sk_[:, None] + np.arange(3)[None, :]] += dx[nR:].reshape(-1, 3)
    return torch.from_numpy(x).to(x0)


def anchor_least_change(x0, scale, shift, pos_anchors, heading_anchors=None, iters=3):
    """(T,4) normalised clean estimate -> the least change of it, in the network's own normalised channels (turn
    rate and body-frame velocity alike), that puts the integrated root on the anchors {frame: (x, z)} and its facing
    on the heading anchors {frame: H}: Gauss-Newton with the minimum-norm step. A path bent by the anchors is met by
    turning the body as much as by re-aiming its steps, as the channel statistics weigh them; the Laplacian edit that
    follows makes the anchors exact.

    With p[t] = sum_{u<t} R(H[u+1]) v[u] and H[k] = 2 sum_{w<k} rv[w]:
    dp[t]/dv[u] = R(H[u+1]) (u < t), dp[t]/drv[w] = 2 perp(p[t] - p[w]) (w < t), dH[k]/drv[w] = 2 (w < k)."""
    T = x0.shape[0]
    # p[0] is the origin whatever the channels: frame 0 is the Laplacian edit's (a translation)
    fr = np.array(sorted(int(k) for k in pos_anchors if 0 < int(k) < T), dtype=int)
    hk = np.array(sorted(int(k) for k in (heading_anchors or {}) if 0 < int(k) < T), dtype=int)
    if len(fr) == 0 and len(hk) == 0:
        return x0
    sc = scale.double().cpu().numpy(); sh = shift.double().cpu().numpy()
    tgt = np.array([pos_anchors[int(f)] for f in fr], np.float64).reshape(-1, 2)
    th = np.array([heading_anchors[int(k)] for k in hk], np.float64)
    x = x0.double().cpu().numpy()
    K = len(fr); low = (np.arange(T)[None, :] < fr[:, None]).astype(np.float64)      # (K,T): u < t
    for _ in range(iters):
        ph = x * sc + sh
        H = np.concatenate([[0.0], 2.0 * np.cumsum(ph[:-1, 0])])
        c, s = np.cos(H[1:]), np.sin(H[1:])
        st = np.stack([ph[:-1, 1] * c - ph[:-1, 2] * s, ph[:-1, 1] * s + ph[:-1, 2] * c], 1)
        P = np.concatenate([np.zeros((1, 2)), np.cumsum(st, 0)])
        r = (tgt - P[fr]).reshape(-1)
        J = np.zeros((K, 2, T, 4))
        lw = low[:, :T - 1]
        J[:, 0, :T - 1, 1], J[:, 0, :T - 1, 2] = lw * c, -lw * s
        J[:, 1, :T - 1, 1], J[:, 1, :T - 1, 2] = lw * s, lw * c
        d = P[fr][:, None, :] - P[None, :, :]                         # (K,T,2) p[t] - p[w]
        J[:, 0, :, 0], J[:, 1, :, 0] = -2.0 * d[..., 1] * low, 2.0 * d[..., 0] * low
        J = (J * sc[None, None, None, :]).reshape(2 * K, 4 * T)
        if len(hk):
            Jh = np.zeros((len(hk), T, 4))
            Jh[:, :, 0] = 2.0 * (np.arange(T)[None, :] < hk[:, None]) * sc[0]
            rh = th - H[hk]
            J = np.concatenate([J, Jh.reshape(len(hk), 4 * T)]); r = np.concatenate([r, np.arctan2(np.sin(rh), np.cos(rh))])
        A = J @ J.T
        A += 1e-6 * np.trace(A) / len(A) * np.eye(len(A))
        x = x + (J.T @ np.linalg.solve(A, r)).reshape(T, 4)
    return torch.from_numpy(x).to(x0)


def slot_exact(x0, scale, shift, ee_mean, ee_std, targets):
    """The targeted slot joints set on their targets through the estimate's own root (the joint takes up what the
    root does not), (T,4+EE) normalised; a carried joint's target sets its carrier at the offset back."""
    if not targets:
        return x0
    x = x0.clone()
    tg = [c for c in targets if 0 <= int(c[0]) < x.shape[0]]
    if not tg:
        return x
    dev = x.device
    P, H = root_path((x[:, :4] * scale + shift)[None])
    fr = torch.as_tensor([int(c[0]) for c in tg], device=dev)
    ch = 3 * torch.as_tensor([int(c[1]) for c in tg], device=dev)[:, None] + torch.arange(3, device=dev)[None, :]
    W = torch.as_tensor(np.stack([np.asarray(c[2], np.float32) for c in tg]), device=dev)
    l = slot_local(P[:, fr], H[:, fr], W[None, :, None, :])[0, :, 0]
    off = [i for i, c in enumerate(tg) if len(c) > 3]
    if off:
        oi = torch.as_tensor(off, device=dev)
        l[oi] = l[oi] - torch.as_tensor(np.stack([np.asarray(tg[i][3], np.float32) for i in off]), device=dev)
    x[fr[:, None], 4 + ch] = (l - ee_mean[ch]) / ee_std[ch]
    return x


def box_smooth(x, window):
    """(T,C) -> the mean over +-window frames inside the clip, per channel (common.smooth_traj_cond on one clip)."""
    T, C = x.shape
    k = 2 * window + 1
    num = torch.nn.functional.conv1d(x.t().unsqueeze(0), x.new_ones(C, 1, k), padding=window, groups=C)[0].t()
    den = torch.nn.functional.conv1d(x.new_ones(1, 1, T), x.new_ones(1, 1, k), padding=window)[0, 0].clamp_min(1.0)
    return num / den[:, None]


def tri_smooth(x, window):
    """A low-pass of about the box's width with no negative lobes: the box of 2/3 the window applied twice (a
    triangle). The carry's change goes through it every step; a box's negative side lobe would feed the raw targets'
    sway back into the state step after step."""
    w2 = max(1, int(round(window * 2 / 3)))
    return box_smooth(box_smooth(x, w2), w2)


def _carry(model, x0, tg, pa, w, scale, shift, ha=None):
    """One carry of a sample's clean estimate x0 (L,4+EE) onto its targets, weighed by w: tg [(frame, slot k, world
    xyz)] the joint targets (the hint joints, the toes), pa {frame: (x, z)} the pelvis anchors (given, the head's),
    ha {frame: H} the heading anchors."""
    if not tg and not pa and not ha:
        return x0
    b0 = x0.clone()
    xi = b0.clone()
    if tg:
        # a toe is met through its ankle, at the estimate's own toe-over-ankle offset
        L = b0[:, 4:] * model.ee_std + model.ee_mean
        Ln = L.double().cpu().numpy() if any(int(c[1]) >= N_JT for c in tg) else None
        via = []
        for c in tg:
            f, k = int(c[0]), int(c[1])
            if k < N_JT:
                via.append(c)
            else:
                ka = JT_JOINTS.index(CARRIER_OF[SLOT_JOINTS[k]])
                via.append((f, ka, c[2], Ln[f, 3 * k:3 * k + 3] - Ln[f, 3 * ka:3 * ka + 3]))
        xi = slot_least_change(xi, model.phys_scale, model.phys_shift, model.ee_mean, model.ee_std, via)
    if pa or ha:
        r4 = anchor_least_change(xi[:, :4], scale, shift, pa, ha)
        phys = (r4 * scale + shift).detach().cpu().numpy().astype(np.float64)
        # (frame 0's floor position is the motion's start, the origin, whatever an anchor there says)
        phys = _lap.edit_traj_phys(phys, pos_anchors={f: (p if f > 0 else (0.0, 0.0)) for f, p in pa.items()},
                                   heading_anchors=ha or None, auto_rigid=False)
        if np.isfinite(phys).all():
            r4 = (torch.from_numpy(phys).to(x0) - shift) / scale
        xi = xi.clone(); xi[:, :4] = r4
    xi = xi.clone()
    xi[:, :4] = b0[:, :4] + tri_smooth(xi[:, :4] - b0[:, :4], COND_WINDOW)
    if tg:
        xi = slot_exact(xi, model.phys_scale, model.phys_shift, model.ee_mean, model.ee_std, via)
        toes = [(c, cv) for c, cv in zip(tg, via) if cv is not c]
        if toes:                    # the toe with its ankle, at the offset
            dev = xi.device
            fr = torch.as_tensor([int(c[0]) for c, _ in toes], device=dev)
            a3 = torch.arange(3, device=dev)[None, :]
            ct = 3 * torch.as_tensor([int(c[1]) for c, _ in toes], device=dev)[:, None] + a3
            ca = 3 * torch.as_tensor([int(cv[1]) for _, cv in toes], device=dev)[:, None] + a3
            la = xi[fr[:, None], 4 + ca] * model.ee_std[ca] + model.ee_mean[ca]
            lt = la + torch.as_tensor(np.stack([np.asarray(cv[3], np.float32) for _, cv in toes]), device=dev)
            xi[fr[:, None], 4 + ct] = (lt - model.ee_mean[ct]) / model.ee_std[ct]
    return b0 + w * (xi - b0) if w != 1.0 else xi


def inputs(length, pos_anchors, joint_targets, device):
    """The network's inputs for one request: pelvis anchors {f: (x, z)}, joint targets [(f, joint, world xyz)] --
    the hint joints as targets, the toes and the head as carried targets (where their carrier has none)."""
    pa = torch.zeros(1, length, 2, device=device); pm = torch.zeros(1, length, 1, device=device)
    for f, (x_, z_) in pos_anchors.items():
        pa[0, f, 0], pa[0, f, 1], pm[0, f, 0] = x_, z_, 1.0
    ja = torch.zeros(1, length, N_JT, 3, device=device); jm = torch.zeros(1, length, N_JT, device=device)
    have = {(int(f), int(j)) for f, j, _ in joint_targets} | {(int(f), 0) for f in pos_anchors}
    carried = []
    for f, j, w in joint_targets:
        a = CARRIER_OF.get(int(j))
        if a is None or not 0 <= int(f) < length or (int(f), a) in have:
            continue
        carried.append((int(f), SLOT_JOINTS.index(int(j)), np.asarray(w, np.float64)))
    for f, j, w in joint_targets:
        if int(j) in JT_JOINTS and 0 <= int(f) < length:
            k = JT_JOINTS.index(int(j))
            ja[0, int(f), k] = torch.as_tensor(np.asarray(w, np.float32), device=device); jm[0, int(f), k] = 1.0
    return pa, pm, ja, jm, carried


def edit_path(phys, pos_anchors, heading_anchors=None):
    """The Laplacian path edit (Kim et al. 2009) meeting the pelvis anchors and the heading anchors exactly (the path
    as it is if the solve degenerates). The path starts at the origin, whatever an anchor at frame 0 says."""
    pa = {int(f): (p if int(f) > 0 else (0.0, 0.0)) for f, p in (pos_anchors or {}).items()}
    out = _lap.edit_traj_phys(np.asarray(phys, np.float64), pos_anchors=pa, heading_anchors=heading_anchors or {},
                              auto_rigid=False)
    ok = np.isfinite(out).all() and np.abs(out[:, 1:3]).max() < 1.0 and np.abs(out[:, 0]).max() < np.pi
    return (out if ok else np.asarray(phys)).astype(np.float32)


@torch.no_grad()
def trajectory(M, tokens, length, guidance, pos_anchors, joint_targets, noise=None, heading_anchors=None):
    """One request, from its initial noise (1,T,4): the root (T,4 physical) with the pelvis anchors and heading
    anchors met exactly, the network's own plan before that edit, and each carried toe target's ankle where the
    network's own body puts it {(frame, ankle): world xyz}."""
    model = M.traj_model
    pos_anchors = {int(k): (float(v[0]), float(v[1])) for k, v in (pos_anchors or {}).items()}
    # (frame 0's facing is the features' own: the motion starts facing +z)
    ha = {int(k): float(v) for k, v in (heading_anchors or {}).items() if 0 < int(k) < length}
    pa, pm, ja, jm, carried = inputs(length, pos_anchors, joint_targets or [], tokens.device)
    # the carry's joint targets: the given ones, then the toes' (the head's reach it as pelvis anchors)
    tg = [(f, k, ja[0, f, k].double().cpu().numpy()) for _, f, k in jm.nonzero().tolist()]
    tg += [c for c in carried if CARRIER_OF[SLOT_JOINTS[c[1]]] != 0]

    def carry(x0, w, pelvis):
        anchors = dict(pos_anchors)
        for f, a in pelvis[0].items():
            anchors.setdefault(f, a)
        x0[0, :length] = _carry(model, x0[0, :length], tg, anchors, w, M.scale, M.shift, ha)

    x, slots = model.sample(tokens, [length], guidance, pa, pm, ja, jm, [carried], carry=carry, noise=noise)
    phys = (x[0, :length].cpu().numpy() * M.traj_std + M.traj_mean) * M.std4 + M.mean4
    plan = phys
    ankles = {}
    if carried:
        P, H = root_path(torch.from_numpy(phys[None].astype(np.float32)).to(tokens.device))
        L = (slots[0, :length] * model.ee_std + model.ee_mean).unflatten(-1, (len(SLOT_JOINTS), 3))
        Wd = slot_world(P, H, L[None])[0].cpu().numpy()
        for f, k, w in carried:
            a = CARRIER_OF[SLOT_JOINTS[k]]
            if a in SLOT_JOINTS:
                ankles[(f, a)] = np.asarray(w, np.float64) - (Wd[f, k] - Wd[f, SLOT_JOINTS.index(a)]).astype(np.float64)
    if pos_anchors or ha:
        phys = edit_path(phys, pos_anchors, ha)
    return phys, plan, ankles


# ── the pose stage ─────────────────────────────────────────────────────────
def integrate_phys(phys):
    """Physical (T,4) root -> its path x, z and heading, in the dataset's root frame (models/root_frame)."""
    return _rf.path(phys[:, 0], phys[:, 1], phys[:, 2])


def lock_root_to_trajectory(motion, traj_phys, traj_x, traj_z):
    """The motion's turn rate and root-frame velocities set from the planned trajectory (its root height kept)."""
    H = _rf.heading(traj_phys[:, 0])
    motion[:, 0], motion[:, 1], motion[:, 2] = _rf.channels(traj_x, traj_z, H, traj_phys[-1, :3])
    return motion


def _hint(locals_, length, mean, std, device, offset_rms=None):
    """Targets of the five hint joints in the trajectory's frame -> (1,T,20). The pelvis only for a model that
    generates its root's offset from the trajectory (offset_rms: that offset's scale); otherwise the trajectory is
    the root and holds the pelvis itself."""
    pose = np.zeros((length, len(HINT_JOINTS), 3), dtype=np.float32)
    jm = np.zeros((length, len(HINT_JOINTS)), dtype=np.float32)
    for f, j, local in locals_:
        if not 0 <= f < length or j not in PACK_SLOTS or (j == 0 and offset_rms is None):
            continue
        if j == 0:
            pose[f, 0] = (local[0] / offset_rms[0], (local[1] - mean[3]) / std[3], local[2] / offset_rms[1])
        else:
            ch = joint_channels(j)
            pose[f, PACK_SLOTS[j]] = (np.asarray(local) - mean[ch]) / std[ch]
        jm[f, PACK_SLOTS[j]] = 1.0
    return make_hint(torch.from_numpy(pose).unsqueeze(0).to(device), torch.from_numpy(jm).unsqueeze(0).to(device))


def _to_local(path, f, w):
    """A world point -> the root's frame at frame f of the path (x, z, heading): (x, absolute height, z)."""
    tx, tz, th = path
    c0, s0 = np.cos(th[f]), np.sin(th[f])
    dx, dz = w[0] - tx[f], w[2] - tz[f]
    return np.array([dx * c0 + dz * s0, w[1], -dx * s0 + dz * c0])


def _pelvis(M, job):
    """For a model that generates its root's offset from the trajectory: where the root must be, in the trajectory's
    frame -- at a pelvis target (its anchor and height) and where a target is reached through the pelvis (the head,
    trajectory_model.CARRIER_OF: the trajectory put the root there, so the offset is held at zero). [] otherwise."""
    if M.detail_scale is None:
        return []
    path = (job["traj_x"], job["traj_z"], _rf.heading(job["traj_phys"][:, 0]))
    out = []
    for f, j, local in job["locals"]:
        if j == 0 and f in job["anchors"]:
            a = job["anchors"][f]
            out.append((f, 0, _to_local(path, f, np.array([a[0], local[1], a[1]]))))
    have = {f for f, _, _ in out}
    for f in sorted({int(f) for f, j in job["through_pelvis"]} - have):
        out.append((f, 0, np.array([0.0, float(job["traj_phys"][f, 3]), 0.0])))
    return out


def root_targets(job):
    """What a request fixes of the root, as the root's offset from the planned path (the pose stage's own state, in
    the path's frame): nothing at frame 0 (the features start the root at the origin facing +z, as the path does), the
    pelvis anchors' floor positions, the facings. -> {frame: (x, z)}, {frame: heading}."""
    x, z, H = job["traj_x"], job["traj_z"], _rf.heading(job["traj_phys"][:, 0])
    L = job["length"]
    pos, face = {0: (0.0, 0.0)}, {0: 0.0}
    for f, a in job["anchors"].items():
        if 0 < f < L:
            pos[f] = _rf.rotate(-H[f], a[0] - x[f], a[1] - z[f])
    for f, h in job.get("headings", {}).items():
        if 0 < f < L:
            face[f] = float(np.arctan2(np.sin(h - H[f]), np.cos(h - H[f])))
    return pos, face


def offset_projection(M, jobs):
    """The pose sampler's projection: at every step the clean estimate's root offset (three state channels: x, z,
    heading, in metres / radians over M.detail_scale) is carried onto root_targets exactly by the Laplacian channel
    edit, reaching INFLUENCE frames from a target (the edit as a matrix: laplacian_edit.channel_edit_operator). The
    root then meets the pelvis's floor targets and facings as the networks' own motion, before the final edit."""
    lat, dev = M.lat, M.device
    ds = torch.as_tensor(np.asarray(M.detail_scale, np.float64), device=dev)
    ops = []
    for j in jobs:
        pos, face = root_targets(j)
        n, fp, ff = len(j["noise"]), sorted(pos), sorted(face)
        Gp = torch.from_numpy(_lap.channel_edit_operator(n, fp, _ee.INFLUENCE)).to(dev)
        Gf = Gp if ff == fp else torch.from_numpy(_lap.channel_edit_operator(n, ff, _ee.INFLUENCE)).to(dev)
        ops.append((n, torch.tensor(fp, device=dev), Gp, torch.tensor([pos[f] for f in fp], dtype=torch.float64, device=dev),
                    torch.tensor(ff, device=dev), Gf, torch.tensor([face[f] for f in ff], dtype=torch.float64, device=dev)))

    def carve(z0):
        for i, (n, fp, Gp, vp, ff, Gf, vf) in enumerate(ops):
            off = z0[i, :n, lat:lat + 3].double() / ds
            off[:, :2] = off[:, :2] + Gp @ (vp - off[fp, :2])
            off[:, 2] = off[:, 2] + Gf @ (vf - off[ff, 2])
            z0[i, :n, lat:lat + 3] = (off * ds).to(z0.dtype)
    return carve


def _pose_noise(M, length, g):
    """A request's pose-stage noise: `length` frames, then the frames that complete the denoiser's last token (a
    model whose tokens hold `patch` frames generates whole tokens; the extra frames are dropped after decoding)."""
    D, P = M.pose_model.latent_dim, M.pose_model.denoiser.patch
    noise = torch.randn(length, D, generator=g)
    pad = -length % P
    return noise if pad == 0 else torch.cat([noise, torch.randn(pad, D, generator=g)])


@torch.no_grad()
def _sample_pose(M, jobs, guidance, steps):
    """DDIM over the pose latent with text guidance (the trajectory and the hints in both branches), from each job's
    own noise, decoded. A model that generates its root's offset from the trajectory has that offset projected at
    every step (offset_projection). A job's noise may hold a few frames more than its length (_pose_noise): they are
    generated on the path as it ended, and dropped. -> each job's decode (length,263; the decoder's own root channels
    in it) and its generated offset (length,3), None from a model that generates none."""
    dev = M.device
    pm = M.pose_model
    gen = [len(j["noise"]) for j in jobs]
    B, T = len(jobs), max(gen)
    traj_cond = torch.zeros(B, T, 4, device=dev); hint = torch.zeros(B, T, 20, device=dev)
    noise = torch.zeros(B, T, pm.latent_dim)
    for i, j in enumerate(jobs):
        tc = torch.from_numpy(j["traj_hml"]).to(dev)
        traj_cond[i, :j["length"]] = tc
        traj_cond[i, j["length"]:gen[i]] = tc[-1]
        loc = [l for l in j["locals"] if l[1] != 0] + _pelvis(M, j)
        hint[i, :j["length"]] = _hint(loc, j["length"], M.mean, M.std, dev, M.offset_rms)[0]
        noise[i, :gen[i]] = j["noise"]
    text = M.clip.encode_tokens([j["text"] for j in jobs])
    carve = offset_projection(M, jobs) if (M.detail_scale is not None and OFFSET_PROJECTION) else None
    z = pm.sample(text, gen, steps, guidance, traj_cond=traj_cond, hint=hint, noise=noise, carve=carve)
    dec = M.vae.decode(z[..., :M.lat] / getattr(M, "latent_scale", 1.0), gen, traj_cond=traj_cond).cpu().numpy()
    offset = None
    if M.detail_scale is not None:  # the root's offset from the trajectory the network generated beside the latent
        offset = z[..., M.lat:].double().cpu().numpy() / M.detail_scale
    return ([dec[i, :j["length"]] * M.std + M.mean for i, j in enumerate(jobs)],
            [None if offset is None else offset[i, :j["length"]] for i, j in enumerate(jobs)])


def offset_root(job, offset):
    """The planned path moved by a generated offset (T,3) -> the root's positions: x, z and heading."""
    return _rf.apply_offset(job["traj_x"], job["traj_z"], _rf.heading(job["traj_phys"][:, 0]), offset)


def pose(M, jobs, guidance, steps=50):
    """The pose stage (_sample_pose) and the root of each decode. A generated offset: the root = the planned
    trajectory moved by it, read with the decoder's own steps of the root (decode_fusion.fuse_root: the offset is a raw
    state channel and carries frame noise, the decoder's root channels do not). No offset: the root on the planned
    trajectory."""
    out = []
    for j, m, off in zip(jobs, *_sample_pose(M, jobs, guidance, steps)):
        if off is not None:
            x, zz, h = offset_root(j, off)
            if M.root_lam is not None:
                x, zz, h = _fusion.fuse_root(m, x, zz, h, *M.root_lam)
            m[:, 0], m[:, 1], m[:, 2] = _rf.channels(x, zz, h, j["traj_phys"][-1, :3])
        elif not M.own_root:        # a model trained to reproduce the condition's low frequencies keeps its own root
            m = lock_root_to_trajectory(m, j["traj_phys"], j["traj_x"], j["traj_z"])
        out.append(_ee.fix_bone_lengths(m).astype(np.float32))
    return out


def fit_root_fusion(M, data, n=256, seed=0):
    """decode_fusion.fuse_root's weights (lam, lam_h) for the low-band method's models: the ratio of the two readings'
    FRAME-TO-FRAME error variances -- the errors' first differences are read (the steps' slow error, their drift, is no
    frame noise); a white step error's difference has twice its variance, a white position error's second difference
    six times:
      the decoder's steps      on reconstructions of n training clips, the root's low band as the decoder's condition:
                               s_v^2 = var(d (decoded - real root step)) / 2;
      the generated positions  on the method's own text-only motions for those clips' texts and lengths:
                               s_p^2 = (var(d2 positions - d decoded steps) - 2 s_v^2) / 6;
    lam = s_v^2 / s_p^2 for the floor path, likewise for the heading. None: the positions carry no frame noise."""
    rng = np.random.default_rng(seed)
    names = open(os.path.join(data, "train.txt")).read().split()
    clips = []
    for i in rng.permutation(len(names)):
        mp, tp = (os.path.join(data, d, names[i] + e) for d, e in (("motions", ".npy"), ("texts", ".txt")))
        if not (os.path.exists(mp) and os.path.exists(tp)):
            continue
        g = np.load(mp).astype(np.float32)[:_lt.MAX_LEN - 4]
        if len(g) >= 40 and np.isfinite(g).all():
            clips.append((g, open(tp).readline().split("#")[0].strip()))
        if len(clips) == n:
            break
    state = torch.random.get_rng_state()             # (fitted inside load: the caller's random stream is left as it was)
    dv, dh, rp, rh = [], [], [], []
    with torch.no_grad():
        for g, _ in clips:
            L = len(g)
            Phi = _lt._dct_np(L)[:, :_lt.npoints(L)]
            u = Phi @ (Phi.T @ _lt.lowpass_channels_np(g[:, :4].astype(np.float64)) / L)       # the root's low band
            u[-1, :3] = u[-2, :3]
            x = torch.from_numpy((g - M.mean) / M.std)[None].float().to(M.device)
            cond = torch.from_numpy(((u - M.mean4) / M.std4).astype(np.float32))[None].to(M.device)
            m = M.vae.decode(M.vae.encode(x, [L])[1].loc, [L], traj_cond=cond)[0].cpu().numpy() * M.std + M.mean
            e = (m[:-1, :3] - g[:-1, :3]).astype(np.float64)
            dv.append(np.diff(e[:, 1:3], axis=0).ravel()); dh.append(2.0 * np.diff(e[:, 0]))
        specs = [dict(text=t, length=len(g), seed=i, pos_anchors={}, pelvis_heights={}, joint_targets=[]) for i, (g, t) in enumerate(clips)]
        for a in range(0, n, 64):
            jobs = plan_low(M, specs[a:a + 64], LOW_TRAJ_GUIDANCE)
            for j, m, off in zip(jobs, *_sample_pose(M, jobs, POSE_GUIDANCE, 50)):
                x, z, h = offset_root(j, off)
                dx, dz = _rf.rotate(h[1:], m[:-1, 1].astype(np.float64), m[:-1, 2].astype(np.float64))
                rp.append((np.diff(np.stack([x, z], 1), 2, axis=0) - np.diff(np.stack([dx, dz], 1), axis=0)).ravel())
                rh.append(np.diff(h, 2) - 2.0 * np.diff(m[:-1, 0].astype(np.float64)))
    torch.random.set_rng_state(state)
    var_dv, var_dh = np.var(np.concatenate(dv)), np.var(np.concatenate(dh))
    s_p2, s_h2 = (np.var(np.concatenate(rp)) - var_dv) / 6.0, (np.var(np.concatenate(rh)) - var_dh) / 6.0
    if s_p2 <= 0 or s_h2 <= 0:
        return None
    print(f"[root fusion] decoder steps {1000 * (0.5 * var_dv) ** 0.5:.2f} mm / {np.degrees((0.5 * var_dh) ** 0.5):.3f} deg per frame, "
          f"generated positions {1000 * s_p2 ** 0.5:.2f} mm / {np.degrees(s_h2 ** 0.5):.3f} deg -> lam {0.5 * var_dv / s_p2:.3f}, lam_h {0.5 * var_dh / s_h2:.3f}")
    return float(0.5 * var_dv / s_p2), float(0.5 * var_dh / s_h2)


def root_fusion(M, data, checkpoints):
    """fit_root_fusion's weights for these checkpoints, fitted once and kept beside the decoder's (decode_fusion.CACHE)."""
    key = "root|" + "|".join(f"{os.path.realpath(p)}@{os.path.getmtime(p):.0f}" for p in checkpoints) + f"|{LOW_TRAJ_GUIDANCE}|{POSE_GUIDANCE}"
    read = lambda: json.load(open(_fusion.CACHE)) if os.path.exists(_fusion.CACHE) else {}       # noqa: E731
    if key not in read():
        lam = fit_root_fusion(M, data)
        cache = read()
        cache[key] = dict(lam=lam)
        json.dump(cache, open(_fusion.CACHE + ".tmp", "w"), indent=1)
        os.replace(_fusion.CACHE + ".tmp", _fusion.CACHE)
    lam = read()[key]["lam"]
    return None if lam is None else tuple(lam)


def prepare(M, text, length, seed, pos_anchors, pelvis_heights, joint_targets, guidance, heading_anchors=None,
            contacts=None):
    """The trajectory for one request and what the pose stage reads: the root-local targets, the carried ankles
    (conditions only), the pose model's root condition (the plan plus the smoothed final edit), and the pose stage's
    noise, and what the final edit holds (the anchors, the contacts). Both stages' noise comes from the request's seed
    (none: the global stream)."""
    if M.low_band:
        return plan_low(M, [dict(text=text, length=length, seed=seed, pos_anchors=pos_anchors, pelvis_heights=pelvis_heights,
                                 joint_targets=joint_targets, heading_anchors=heading_anchors, contacts=contacts)], guidance)[0]
    g = torch.Generator().manual_seed(int(seed)) if seed is not None and seed >= 0 else None
    traj_noise = torch.randn(1, length, 4, generator=g)
    pose_noise = _pose_noise(M, length, g)
    tokens = M.clip.encode_tokens([text])
    traj_phys, plan_phys, carried = trajectory(M, tokens, length, guidance, pos_anchors, joint_targets, traj_noise,
                                               heading_anchors)
    path = integrate_phys(traj_phys)
    locals_ = [(int(f), 0, np.array([0.0, float(y), 0.0])) for f, y in (pelvis_heights or {}).items()]
    for f, j, w in joint_targets or []:
        locals_.append((int(f), int(j), _to_local(path, int(f), np.asarray(w, np.float64))))
    carriers = set()
    have = {(int(f), int(j)) for f, j, _ in joint_targets or []}
    for (f, a), wpos in carried.items():
        if (f, a) in have:
            continue
        locals_.append((int(f), int(a), _to_local(path, int(f), wpos)))
        carriers.add((int(f), int(a)))
    hip = {int(f): float(l[1]) for f, j, l in locals_ if j == 0 and 0 <= int(f) < length}
    if hip:
        traj_phys = traj_phys.copy()
        traj_phys[:, 3] = _lap.edit_channel(traj_phys[:, 3], hip, influence=_ee.INFLUENCE)
    d = torch.from_numpy((traj_phys - plan_phys).astype(np.float32))[None]
    cond_phys = plan_phys + smooth_traj_cond(d, [length], COND_WINDOW)[0].numpy()
    return dict(text=text, length=length, traj_phys=traj_phys, traj_x=path[0], traj_z=path[1],
                traj_hml=((cond_phys - M.mean4) / M.std4).astype(np.float32), locals=locals_, carriers=carriers,
                noise=pose_noise, anchors={int(f): (float(p[0]), float(p[1])) for f, p in (pos_anchors or {}).items()},
                headings={int(f): float(h) for f, h in (heading_anchors or {}).items()},
                through_pelvis=[(int(f), int(j)) for f, j, _ in joint_targets or [] if CARRIER_OF.get(int(j)) == 0],
                contacts=[(int(f), int(j), np.asarray(w, np.float64), float(r[0]) if r else 0.0) for f, j, w, *r in (contacts or [])])


@torch.no_grad()
def plan_low(M, specs, guidance):
    """The low-band method's trajectory stage for a batch of requests (models/lowpass_trajectory), and what the pose
    stage reads of each: the planned low-band root, the targets in its frame, the carried ankles (conditions only), the
    pose stage's noise, what the root's offset and the final edit hold. Each request's noise comes from its own seed."""
    dev = M.device
    lengths = [int(sp["length"]) for sp in specs]
    texts = [sp["text"] for sp in specs]
    sent = M.clip.encode(texts).float().to(dev)
    tokens = M.clip.encode_tokens(texts).float().to(dev)
    traj_noise, pose_noise = [], []
    for sp, L in zip(specs, lengths):
        sd = sp.get("seed", -1)
        seeded = sd is not None and sd >= 0
        g = torch.Generator().manual_seed(int(sd)) if seeded else None
        torch.randn(1, L, 4, generator=g)       # (the stream's first draw was the earlier method's trajectory noise)
        pose_noise.append(_pose_noise(M, L, g))
        traj_noise.append(torch.randn(_lt.N_MAX, 4, generator=torch.Generator().manual_seed(int(sd) + 7919) if seeded else None))
    plans = _lt.sample_trajectories(M.traj_model, sent, tokens, lengths, specs, guidance=float(guidance), steps=LOW_TRAJ_STEPS,
                                    noises=torch.stack(traj_noise))
    jobs = []
    for sp, L, noise, plan in zip(specs, lengths, pose_noise, plans):
        anchors = {int(f): (float(p[0]), float(p[1])) for f, p in (sp.get("pos_anchors") or {}).items()}
        heights = {int(f): float(y) for f, y in (sp.get("pelvis_heights") or {}).items()}
        facings = {int(f): float(h) for f, h in (sp.get("heading_anchors") or {}).items()}
        # a floor anchor (no height) is not a hint the pose stage can take, and a facing never is: the plan meets them
        floor = {f: a for f, a in anchors.items() if f not in heights}
        phys = plan["traj_phys"]
        if PLAN_PROJECTION and (floor or facings):
            phys = _lt.project_plan(M.traj_model, plan["state"], L, floor, facings, M.cov_root, M.cov_band)
        path = integrate_phys(phys)
        joints = [(int(f), int(j), np.asarray(w, np.float64)) for f, j, w in (sp.get("joint_targets") or [])]
        locals_ = [(f, 0, _to_local(path, f, np.array([anchors[f][0], y, anchors[f][1]])) if f in anchors else np.array([0.0, y, 0.0]))
                   for f, y in heights.items()]
        locals_ += [(f, j, _to_local(path, f, w)) for f, j, w in joints]
        carriers, have = set(), {(f, j) for f, j, _ in joints}
        for (f, a), wpos in plan["carried_ankles"].items():
            if (f, a) not in have:
                locals_.append((int(f), int(a), _to_local(path, int(f), wpos)))
                carriers.add((int(f), int(a)))
        jobs.append(dict(text=sp["text"], length=L, traj_phys=phys, traj_x=path[0], traj_z=path[1],
                         traj_hml=((phys - M.mean4) / M.std4).astype(np.float32), locals=locals_, carriers=carriers, noise=noise,
                         anchors=anchors, headings=facings, through_pelvis=[],
                         contacts=[(int(f), int(j), np.asarray(w, np.float64), float(r[0]) if r else 0.0)
                                   for f, j, w, *r in (sp.get("contacts") or [])]))
    return jobs


def final_edit(motion, targets, anchors=None, contacts=()):
    """A motion (T,263) carried onto world targets [(frame, joint, xyz)] once, exactly, by one whole-body Laplacian
    edit; with them the pelvis's floor position where an anchor {frame: (x, z)} has no height target, and the
    contacts [(frame, joint, xyz with NaN axes free, reach)], each in place of a joint target of its frame and joint."""
    m = np.asarray(motion, np.float64)
    targets = list(targets)
    if targets or contacts:
        high = {int(f) for f, j, _ in targets if int(j) == 0}
        # (frame 0's floor position is the features' origin, which the edit keeps)
        targets += [(f, 0, [x, np.nan, z]) for f, (x, z) in sorted((anchors or {}).items()) if f not in high and 0 < f < len(m)]
        contacts = [c for c in contacts if 0 <= int(c[0]) < len(m)]
        held = {(int(f), int(j)) for f, j, *_ in contacts}
        targets = [t for t in targets if (int(t[0]), int(t[1])) not in held] + list(contacts)
    out = _be.edit(m, targets) if targets else m
    return (out if _be.sane(out) else m).astype(np.float32)


def close(job, motion):
    """The decoded motion carried onto all its targets once, exactly (final_edit): the targeted joints, the pelvis and
    the contacts (the carried ankles were conditions only)."""
    local = [l for l in job["locals"] if (int(l[0]), int(l[1])) not in job["carriers"]]
    m = motion.astype(np.float64)
    # the targets were made root-local on the plan, so they go back to the world through the plan
    on_plan = lock_root_to_trajectory(np.asarray(motion, np.float32).copy(), job["traj_phys"], job["traj_x"], job["traj_z"])
    world = _be.world_targets(on_plan.astype(np.float64), local)
    # a pelvis height given without a floor anchor holds the height alone: the floor position there is the motion's own
    # (its root is the plan moved by the generated offset, not the plan)
    world = [(f, j, [np.nan, p[1], np.nan]) if j == 0 and f not in job["anchors"] else (f, j, p) for f, j, p in world]
    return final_edit(m, world, job["anchors"], job["contacts"])


def generate_batch(M, specs, traj_guidance, motion_guidance, batch_size=32):
    """specs: dict(text, length, seed, pos_anchors {f: (x, z)}, heading_anchors {f: H}, pelvis_heights {f: y},
    joint_targets [(f, j, xyz)], contacts [(f, j, xyz with NaN axes free, reach)]). Trajectories one by one, the pose
    stage batched."""
    out = []
    for s in range(0, len(specs), batch_size):
        chunk = specs[s:s + batch_size]
        jobs = plan_low(M, chunk, traj_guidance) if M.low_band else [
            prepare(M, sp["text"], sp["length"], sp.get("seed", -1), sp.get("pos_anchors") or {},
                    sp.get("pelvis_heights") or {}, sp.get("joint_targets") or [], traj_guidance,
                    sp.get("heading_anchors") or {}, sp.get("contacts") or []) for sp in chunk]
        motions = pose(M, jobs, motion_guidance)
        out += [close(j, m) for j, m in zip(jobs, motions)]
    return out


# ── the models ─────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))


def load(traj, pose, vae, device=None):
    """The method's models from their checkpoints: the trajectory network (its root statistics next to it), the pose
    latent diffusion, the VAE (read as the fusion of its positions and steps), CLIP; frozen. The low-band method's
    root-fusion weights are fitted on the first load of a set of checkpoints (root_fusion: ~1 min, then cached)."""
    from orthose2.common import load_vae
    from orthose2.models.clip_encoder import CLIPTextEncoder
    from orthose2.models.pose_hint_diffusion import PoseHintDiffusion
    from orthose2.models.trajectory_model import TrajectoryModel
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = os.path.join(HERE, "dataset")
    M = types.SimpleNamespace(device=dev)
    M.mean = np.load(os.path.join(data, "Mean.npy")).astype(np.float32)
    M.std = np.load(os.path.join(data, "Std.npy")).astype(np.float32)
    M.mean4, M.std4 = M.mean[:4], M.std[:4]
    M.clip = CLIPTextEncoder(device=str(dev))
    M.clip._load_clip()          # now: loading inside a seeded call would draw from the random stream
    v = load_vae(vae, dev)[0]
    M.vae = _fusion.read_fused(v, M.mean, M.std, _fusion.lam_for(vae, v, M.mean, M.std, data))
    ck = torch.load(traj, map_location=dev, weights_only=False)
    M.low_band = "arch" in ck           # the low-band trajectory model (models/lowpass_trajectory), or the earlier one
    if M.low_band:
        M.traj_model = _lt.LowPassTrajectoryModel(**ck["arch"])
        cov = np.load(os.path.join(data, "LowBandCov.npz"))    # the root's high band on the training split (data/low_band_cov.py)
        M.cov_root, M.cov_band = cov["cov_root"].astype(np.float64), cov["cov_band"].astype(np.float64)
    else:
        M.traj_mean = np.load(os.path.join(os.path.dirname(traj), "TrajMean.npy")).astype(np.float32)
        M.traj_std = np.load(os.path.join(os.path.dirname(traj), "TrajStd.npy")).astype(np.float32)
        M.scale = torch.from_numpy(M.traj_std * M.std4).float().to(dev)            # normalised -> physical root
        M.shift = torch.from_numpy(M.traj_mean * M.std4 + M.mean4).float().to(dev)
        M.traj_model = TrajectoryModel()
    M.traj_model.load_state_dict(ck["model_state_dict"])
    ck = torch.load(pose, map_location=dev, weights_only=False)
    a = ck["args"]
    # a model trained with --root_detail also generates its root's offset from the trajectory (train_pose_hint)
    M.lat = ck["vae_args"]["latent_dim"]
    if a.get("root_detail") and "root_offset_rms" not in a:
        raise ValueError(f"{pose}: a root-detail model of the earlier (velocity) kind, which this method no longer reads")
    M.detail_scale = np.asarray(a["root_detail_scale"], np.float64) if a.get("root_detail") else None
    M.offset_rms = np.asarray(a["root_offset_rms"], np.float64) if a.get("root_detail") else None
    M.latent_scale = float(a.get("latent_scale", 1.0) or 1.0)
    M.pose_model = PoseHintDiffusion(latent_dim=M.lat + (0 if M.detail_scale is None else len(M.detail_scale)), traj_dim=4,
                                     num_timesteps=a["num_timesteps"],
                                     d_model=a["d_model"], nhead=a["nhead"], num_layers=a["num_layers"], text_dim=512,
                                     hint_inject=bool(a.get("hint_inject", False)), patch=int(a.get("patch", 1) or 1))
    M.pose_model.load_state_dict(ck["model_state_dict"])
    M.own_root = float(a.get("root_loss_weight", 0.0) or 0.0) > 0
    for m in (M.traj_model, M.pose_model):
        m.to(dev).eval()
        for q in m.parameters():
            q.requires_grad_(False)
    M.root_lam = root_fusion(M, data, (traj, pose, vae)) if (M.low_band and M.detail_scale is not None) else None
    return M
