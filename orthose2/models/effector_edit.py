"""End-effector editing for HumanML3D motions — the Laplacian sculpting operator.

The wrist/ankle WORLD trajectory over time is just another curve: we edit it
with a 1-D second-difference solve per coordinate (the same family of
Laplacian edit that shapes the root path and height), then
realize the edited curve on the body with closed-form two-bone IK whose swivel
follows the original pose (the limb analog of "heading follows the tangent").

Because IK runs against the EDITED CURVE at every frame — and that curve equals
the original outside the influence window — no separate temporal blending pass
is needed: smoothness is inherited from the curve, bone lengths are exact by
construction, and the edit is identity where it should be.

`manifold_close_locals` runs this operator THROUGH the frozen per-frame VAE
(edit -> encode -> decode -> root relock, iterated) so the constraint is met
exactly while the displayed motion stays decoder output.
"""
import numpy as np

from . import laplacian_edit as _lap
from . import root_frame as _rf

# ── HumanML3D 22-joint (t2m) indices ──
JOINTS = {
    'l_ankle': 7, 'r_ankle': 8, 'l_foot': 10, 'r_foot': 11,
    'l_wrist': 20, 'r_wrist': 21,
}
# limb chains root→mid→end (shoulder→elbow→wrist / hip→knee→ankle)
CHAINS = {
    20: (16, 18, 20), 21: (17, 19, 21),
    7: (1, 4, 7), 8: (2, 5, 8),
    10: (4, 7, 10), 11: (5, 8, 11),   # foot targets drive the knee→ankle→foot
}
# 263-feature layout (t2m standard)
_POS = slice(4, 67)          # 21 non-root joints, root-local XZ / absolute Y
_VEL = slice(193, 259)       # 22 joints, root-frame local velocities
INFLUENCE = 14               # frames of curve-edit influence (±0.7 s): the residual is reconciled within this window


# HumanML3D skeleton: parent of each joint and its canonical bone length
# (median over training clips; the dataset is retargeted to one skeleton, so
# every clip has these lengths within a millimetre)
BONE_PARENT = {2: 0, 5: 2, 8: 5, 11: 8, 1: 0, 4: 1, 7: 4, 10: 7, 3: 0, 6: 3, 9: 6, 12: 9, 15: 12, 14: 9, 17: 14, 19: 17, 21: 19, 13: 9, 16: 13, 18: 16, 20: 18}
BONE_LENGTH = {2: 0.1099, 5: 0.3902, 8: 0.4256, 11: 0.1494, 1: 0.1031, 4: 0.3936, 7: 0.4324, 10: 0.1434, 3: 0.1316, 6: 0.1432, 9: 0.0574, 12: 0.2194, 15: 0.103, 14: 0.1434, 17: 0.123, 19: 0.2631, 21: 0.2699, 13: 0.1375, 16: 0.1316, 18: 0.2568, 20: 0.266}


def restore_bone_lengths(J):
    """(T,22,3) joints -> same joints with every bone rescaled to its canonical
    length, root outward (directions kept). The decoders output positions
    without a bone-length constraint and can shorten a limb; the IK that
    closes a target keeps whatever length it is given, so restore it first."""
    out = np.array(J, dtype=np.float64, copy=True)
    for j in range(1, 22):
        p = BONE_PARENT[j]
        v = out[:, j] - out[:, p]
        n = np.linalg.norm(v, axis=1, keepdims=True)
        out[:, j] = out[:, p] + v / np.maximum(n, 1e-9) * BONE_LENGTH[j]
    return out


def fix_bone_lengths(m):
    """Feature-space wrapper of restore_bone_lengths (root channels untouched)."""
    m64 = np.asarray(m, dtype=np.float64)
    J, aux = feats_to_joints(m64)
    return joints_to_feats(m64, restore_bone_lengths(J), aux)


# ─────────────────────────── feature ↔ joints ───────────────────────────

def feats_to_joints(m):
    """(T,263) denormalized features → world joints (T,22,3) + (heading, rx, rz),
    in the dataset's root frame (models/root_frame)."""
    T = len(m)
    rx, rz, heading = _rf.path(m[:, 0], m[:, 1], m[:, 2])
    J = np.zeros((T, 22, 3))
    J[:, 0, 0] = rx; J[:, 0, 1] = m[:, 3]; J[:, 0, 2] = rz
    loc = m[:, _POS].reshape(T, 21, 3)
    J[:, 1:, 0], J[:, 1:, 2] = _rf.rotate(heading[:, None], loc[:, :, 0], loc[:, :, 2])
    J[:, 1:, 0] += rx[:, None]; J[:, 1:, 2] += rz[:, None]
    J[:, 1:, 1] = loc[:, :, 1]
    return J, (heading, rx, rz)


def joints_to_feats(m, J, aux):
    """Inverse of feats_to_joints for the channels an effector edit touches.

    Root channels (0:4) are untouched (the caller writes the root);
    positions (4:67) are rewritten exactly; local velocities (193:259) are
    recomputed with the dataset's convention so the feature vector stays
    coherent for the VAE. Rotation 6D channels are left as-is (the
    decoder-visible skeleton is positional; P0 measures whether the VAE cares).
    """
    T = len(m)
    heading, rx, rz = aux
    out = m.copy()
    loc = np.empty((T, 21, 3))
    loc[:, :, 0], loc[:, :, 2] = _rf.rotate(-heading[:, None], J[:, 1:, 0] - rx[:, None], J[:, 1:, 2] - rz[:, None])
    loc[:, :, 1] = J[:, 1:, 1]
    out[:, _POS] = loc.reshape(T, 63)
    vel = out[:, _VEL].reshape(T, 22, 3).copy()          # the last frame's velocity points past the clip
    dJ = J[1:] - J[:-1]
    vel[:-1, :, 0], vel[:-1, :, 2] = _rf.rotate(-heading[:-1, None], dJ[:, :, 0], dJ[:, :, 2])
    vel[:-1, :, 1] = dJ[:, :, 1]
    out[:, _VEL] = vel.reshape(T, 66)
    return out


# ─────────────────────────── curve editing (A) ───────────────────────────

def edit_effector_curve(e, anchors):
    """Edit an effector world curve e (T,3).

    anchors: {frame: (x,y,z)} — a hold window is expressed upstream as
    per-frame anchors to one point (which pins the run flat by itself).
    Each coordinate gets the 1-D second-difference solve (the boundary pins
    outside the influence windows arrive as anchors, so the terms decouple).
    Outside the influence neighborhoods the LS keeps the curve as-is."""
    out = e.copy()
    for ax in range(3):
        out[:, ax] = _lap.edit_channel(e[:, ax], {int(k): float(v[ax]) for k, v in anchors.items()})
    return out


# ─────────────────────────── limb IK (B) ───────────────────────────

def _two_bone_ik(S, M, E, target):
    """Closed-form 2-bone IK: keep bone lengths, move end E→target, preserve
    the original swivel (elbow/knee stays in its original bend plane)."""
    L1 = np.linalg.norm(M - S); L2 = np.linalg.norm(E - M)
    t = target - S
    d = np.linalg.norm(t)
    d = min(max(d, abs(L1 - L2) + 1e-6), L1 + L2 - 1e-6)
    t_dir = t / max(np.linalg.norm(t), 1e-9)
    # original bend plane normal (swivel); degenerate → any perpendicular
    n = np.cross(E - S, M - S)
    if np.linalg.norm(n) < 1e-8:
        n = np.cross(t_dir, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(n) < 1e-8:
            n = np.cross(t_dir, np.array([1.0, 0.0, 0.0]))
    n /= max(np.linalg.norm(n), 1e-9)
    # mid joint position on the plane spanned by t_dir and (n × t_dir)
    a = (L1 * L1 - L2 * L2 + d * d) / (2 * d)      # along t
    h2 = L1 * L1 - a * a
    h = np.sqrt(max(h2, 0.0))
    side = np.cross(n, t_dir)
    side /= max(np.linalg.norm(side), 1e-9)
    # choose the side matching the ORIGINAL elbow offset direction
    orig_off = (M - S) - np.dot(M - S, t_dir) * t_dir
    if np.dot(orig_off, side) < 0:
        side = -side
    M_new = S + a * t_dir + h * side
    E_new = S + t_dir * d
    return M_new, E_new


# ─────────────────────────── full operator ───────────────────────────

def apply_effector_edit(motion, anchors, influence=INFLUENCE,
                        dwell=2):
    """The complete A→B operator on denormalized features.

    motion : (T,263) denormalized
    anchors: list of dicts {joint: str|int, frame: int, target: (3,),
                            window: (s,e) optional}
    Returns edited (T,263). Root channels untouched.
    """
    if not anchors:
        return motion
    m = np.asarray(motion, dtype=np.float64)
    T = len(m)
    J, aux = feats_to_joints(m)
    Jn = J.copy()
    # group anchors per end joint
    per = {}
    for a in anchors:
        j = a['joint'] if isinstance(a['joint'], int) else JOINTS[a['joint']]
        per.setdefault(j, []).append(a)
    for j, group in per.items():
        base, mid, end = CHAINS[j]
        curve = J[:, j].copy()
        cons = {}
        windows = []
        frames = []
        for a in group:
            k = int(np.clip(a['frame'], 0, T - 1))
            tgt = np.asarray(a['target'], dtype=np.float64)
            # an instant touch gets a short implicit dwell: real contacts
            # pause, and a single-frame pin reads as a glitchy poke. This is
            # hand-authored timing, so it is OFF (dwell=0) when the edit only
            # builds a control signal — there the network decides the timing.
            for f in range(max(0, k - dwell), min(T, k + dwell + 1)):
                cons[f] = tgt
                frames.append(f)
            if a.get('window'):
                s0, e0 = a['window']
                windows.append((int(np.clip(s0, 0, T - 1)), int(np.clip(e0, 0, T - 1))))
                # a hold means the target holds through the window
                for f in range(*windows[-1]):
                    cons[f] = cons[k]
                frames += list(range(*windows[-1]))
        if j in (7, 8, 10, 11):
            # contact glue — the foot analog of the trajectory system's
            # "stationary sub-paths become constraints": planted frames must
            # not be dragged by the smooth displacement field, or every stance
            # hovers off the ground. A planted run that overlaps an anchor is
            # released (the anchor RELOCATES that step); all others are pinned
            # to where they already are.
            y_th = 0.13 if j in (7, 8) else 0.07
            spd = np.zeros(T)
            spd[1:] = np.linalg.norm(np.diff(curve[:, [0, 2]], axis=0), axis=1)
            planted = (curve[:, 1] < y_th) & (spd < 0.025)
            near = np.zeros(T, dtype=bool)
            for f in set(frames):
                near[max(0, f - 3):f + 4] = True
            t0 = 0
            while t0 < T:
                if not planted[t0]:
                    t0 += 1
                    continue
                t1 = t0
                while t1 + 1 < T and planted[t1 + 1]:
                    t1 += 1
                if t1 - t0 + 1 >= 3 and not near[t0:t1 + 1].any():
                    for f in range(t0, t1 + 1):
                        cons.setdefault(f, curve[f].copy())
                t0 = t1 + 1
        # Region of interest: only +-influence frames around an anchor may
        # move; every other frame is pinned to itself. The pins are per anchor
        # cluster, so two spans far apart (a knock, then the ending) each get
        # a local bump and the curve BETWEEN them stays exactly as sampled
        # (one window spanning both blended the wrist across the gap and the
        # arm drifted across the body).
        near = np.zeros(T, dtype=bool)
        for f in set(frames):
            near[max(0, f - influence):min(T, f + influence + 1)] = True
        for f in np.where(~near)[0]:
            cons.setdefault(int(f), curve[f].copy())
        new_curve = edit_effector_curve(curve, cons)
        # realize with per-frame IK only where the curve actually moved
        moved = np.linalg.norm(new_curve - curve, axis=1) > 1e-6
        moved &= near
        for t in np.nonzero(moved)[0]:
            S = J[t, base].copy()
            L = (np.linalg.norm(J[t, mid] - S)
                 + np.linalg.norm(J[t, j] - J[t, mid]))
            v = new_curve[t] - S
            d = np.linalg.norm(v)
            # shoulder participation: when the reach is tight the shoulder leans
            # toward the target (30% of the deficit, ≤8 cm) — arms-only reaching
            # is what reads as "forced"
            deficit = d - 0.90 * L
            if deficit > 0 and d > 1e-9:
                # at least what makes the target reachable (30% of the deficit
                # alone left a few mm when the target was >4% beyond reach)
                shift = v / d * min(0.08, max(0.3 * deficit, d - 0.995 * L))
                S = S + shift
                Jn[t, base] = S
            # the limb moves with the shifted shoulder, so the IK sees the true
            # bone lengths (measuring from the moved shoulder to the old elbow
            # shortened the upper limb by the shift and undid the extra reach)
            dS = S - J[t, base]
            M_new, E_new = _two_bone_ik(S, J[t, mid] + dS, J[t, j] + dS, new_curve[t])
            Jn[t, mid] = M_new
            Jn[t, j] = E_new
            # a foot-chain edit carries the toe joint along rigidly
            if j in (7, 8):
                toe = 10 if j == 7 else 11
                Jn[t, toe] = J[t, toe] + (E_new - J[t, j])
    return joints_to_feats(m, Jn, aux)


def manifold_close_locals(vae, motion, locals_, traj_cond, mean, std,
                          lengths=None, root_fix=None, iters=1,
                          margin=INFLUENCE):
    """manifold_close for constraints given in ROOT-LOCAL coordinates.

    The pose hint conditions the model on root-local channel values, so that —
    not any fixed world point — is the thing to hold. Each round trip through
    the VAE (edit → encode → decode → root relock) can shift the integrated
    root, so the world anchors are REBUILT from the current motion's own
    (heading, root) before every edit; freezing them once would smuggle the
    accumulated heading drift in as constraint error (measured: it turned a
    2 mm close into 121 mm). Per-frame targets, so no implicit dwell.

    locals_: [(frame, joint_index, local_xyz)] for limb joints only.
    """
    import torch
    m = np.asarray(motion, dtype=np.float64)
    m0 = m.copy()
    T = len(m)
    L = lengths or [T]
    dev = next(vae.parameters()).device
    frames = sorted({int(f) for f, _j, _p in locals_ if 0 <= int(f) < T})
    if not frames:
        return m

    def build_anchors(mm):
        _J, (hd, rx, rz) = feats_to_joints(mm)
        out = []
        for f, j, p in locals_:
            f = int(f)
            if not (0 <= f < T):
                continue
            c0, s0 = np.cos(hd[f]), np.sin(hd[f])
            out.append({'joint': int(j), 'frame': f, 'target': [
                float(p[0] * c0 - p[2] * s0 + rx[f]),
                float(p[1]),
                float(p[0] * s0 + p[2] * c0 + rz[f])]})
        return out

    for _ in range(int(iters)):
        m_e = apply_effector_edit(m, build_anchors(m), dwell=0)
        if not np.isfinite(m_e).all() or np.abs(m_e[:, 4:67]).max() > 10.0:
            break                      # degenerate solve: keep the last good motion
        with torch.no_grad():
            e_norm = torch.from_numpy(((m_e - mean) / std)[None]).float().to(dev)
            _, dist = vae.encode(e_norm, L)
            dec = vae.decode(dist.loc, L, traj_cond=traj_cond)
        m = (dec[0, :T].cpu().numpy() * std + mean).astype(np.float64)
        if root_fix is not None:
            m = np.asarray(root_fix(m), dtype=np.float64)
        m = fix_bone_lengths(m)

    # the round trip re-renders the whole clip; keep it where the hints are:
    # full weight on hinted frames, cosine-decaying to zero +-margin frames
    # away, so the motion between two distant spans stays exactly as sampled
    # and the free frames next to a span are not re-rendered at full strength
    # (the decoder keeps more of the edit there than at the anchors, and with
    # repeated round trips that drift accumulated into an arm held up in
    # front of the chest for a second after a knock)
    dist = np.full(T, float(margin))
    for f in frames:
        i = np.arange(max(0, f - margin), min(T, f + margin + 1))
        dist[i] = np.minimum(dist[i], np.abs(i - f))
    lam = 0.5 * (1 + np.cos(np.pi * dist / margin))
    m = m0 + lam[:, None] * (m - m0)
    m[:, :4] = m0[:, :4]
    m = fix_bone_lengths(m)
    out = apply_effector_edit(m, build_anchors(m), dwell=0)
    return out if np.isfinite(out).all() and np.abs(out[:, 4:67]).max() <= 10.0 else m
