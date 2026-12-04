"""The whole-body Laplacian edit: the least change of a motion's joints that meets targets.

A target is a joint at a frame at a world position, or a point carried by the joint: `reach` m beyond it along its
bone (the forearm carries the palm and a held tool's tip). An axis given as NaN is free (a height only; a floor
position only). The edit is one least-squares problem over a displacement field D (T,22,3) of the joints, near the
targets' frames:

  temporal Laplacian   |D[t-1] - 2 D[t] + D[t+1]|^2   per joint and axis: the motion keeps its shape in time, and
                                                       the change made at the targets fades over the window;
  skeletal Laplacian   |D_child - D_parent|^2          at the targets' frames: a moved hand draws the arm, the
                                                       shoulder and, as far as needed, the trunk and the pelvis with it;
  bone lengths         n . (D_child - D_parent) = L - |bone|   (linearised, Gauss-Newton rounds): the skeleton
                                                       stays rigid;
  targets, contacts    weighted far above the rest: met (a carried point linearised with the bone lengths, every
                       round); a foot on the ground and still stays on the ground and still while it is (its height
                       kept, D_xz[t] = D_xz[t-1] along the contact), wherever the edit places the contact;
  the origin           the root's horizontal place at frame 0 stays (the features start the root there).

Frames further than INFLUENCE from every target do not move. Reaching low makes the pelvis come down and the knees
bend (the planted feet stay still), with no separate rule.

    motion = edit(motion, targets)                      # motion (T,263) features, targets [(frame, joint, xyz[, reach])]
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from orthose2.models import root_frame as _rf
from orthose2.models.effector_edit import BONE_LENGTH, INFLUENCE, feats_to_joints, joints_to_feats, restore_bone_lengths

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
BONES = [(PARENTS[c], c) for c in range(1, 22)]
W_TIME = 1.0          # temporal second difference
W_SKEL = 0.15         # skeletal Laplacian
W_REG = 1e-3          # stay where the motion is
W_BONE = 30.0         # bone length (linearised)
W_HARD = 300.0        # targets and holds
ROUNDS = 4            # Gauss-Newton rounds (bone lengths)
FEET = (7, 8, 10, 11)
MIN_RUN = 3           # frames a foot stays down to be a contact
SPEED_TH = 0.025      # m/frame: a low foot slower than this is held (the edit adds no foot sliding)


def planted(J, targeted):
    """(frame, foot joint) on the ground and still, in runs of MIN_RUN+ frames (a foot with a target of its own --
    its ankle or toe, one segment -- is free along the whole contact that holds the target's frame: the target, not the
    contact, says where that foot is then)."""
    side = {7: (7, 10), 10: (7, 10), 8: (8, 11), 11: (8, 11)}
    free = set(targeted) | {(f, k) for f, j in targeted for k in side.get(j, ())}
    T = len(J)
    out = set()
    for j in FEET:
        spd = np.zeros(T)
        spd[1:] = np.linalg.norm(np.diff(J[:, j, [0, 2]], axis=0), axis=1)
        on = (J[:, j, 1] < (0.13 if j in (7, 8) else 0.07)) & (spd < SPEED_TH)
        t = 0
        while t < T:
            if not on[t]:
                t += 1
                continue
            u = t
            while u + 1 < T and on[u + 1]:
                u += 1
            if u - t + 1 >= MIN_RUN and not any((f, j) in free for f in range(t, u + 1)):
                out |= {(f, j) for f in range(t, u + 1)}
            t = u + 1
    return out


def solve(J, targets, holds):
    """J (T,22,3) joints, targets [(frame, joint, xyz, reach)] (NaN axes free), holds {(frame, joint)} kept where they
    are -> the edited joints."""
    T = len(J)
    frames = {f for f, *_ in targets}
    if not frames:
        return J
    act = np.zeros(T, bool)
    for f in frames:
        act[max(0, f - INFLUENCE):min(T, f + INFLUENCE + 1)] = True
    A = np.nonzero(act)[0]
    pos = -np.ones(T, int); pos[A] = np.arange(len(A))
    nA = len(A)
    n = nA * 66
    idx = lambda t, k, a: (pos[t] * 22 + k) * 3 + a            # noqa: E731  (arrays broadcast)
    L0 = np.array([BONE_LENGTH[c] for _, c in BONES])
    bp = np.array([p for p, _ in BONES]); bc = np.array([c for _, c in BONES])
    blocks = []                                   # (rows, cols, vals, rhs, m) with rows local to the block

    def block(cols, vals, rhs, w):
        """cols/vals (m, q), rhs (m,): m rows of q terms each."""
        cols = np.asarray(cols); vals = np.asarray(vals, float) * w
        m, q = cols.shape
        blocks.append((np.repeat(np.arange(m), q), cols.ravel(), vals.ravel(), np.asarray(rhs, float) * w, m))
    # temporal second difference (frames outside are fixed at 0)
    ts = np.arange(1, T - 1)
    ts = ts[act[ts - 1] | act[ts] | act[ts + 1]]
    tri = np.stack([ts - 1, ts, ts + 1], 1)
    ok = act[tri]
    coef = np.array([1.0, -2.0, 1.0])
    for kk in range(66):
        block(np.where(ok, pos[tri] * 66 + kk, 0), np.where(ok, coef[None, :], 0.0), np.zeros(len(ts)), W_TIME)
    # skeletal Laplacian at the targets' frames (time carries the change from there), regulariser
    K = np.array(sorted(f for f in frames if 0 <= f < T))
    tt = np.repeat(K, 21 * 3); bb = np.tile(np.repeat(np.arange(21), 3), len(K)); aa = np.tile(np.arange(3), len(K) * 21)
    block(np.stack([idx(tt, bc[bb], aa), idx(tt, bp[bb], aa)], 1), np.tile([1.0, -1.0], (len(tt), 1)), np.zeros(len(tt)), W_SKEL)
    block(np.arange(n)[:, None], np.ones((n, 1)), np.zeros(n), W_REG)
    # contacts (a planted foot stays on the ground and still along its run inside the window) and targets
    hs = {(t, k) for t, k in holds if 0 <= t < T}
    hy = sorted((t, k) for t, k in hs if act[t])
    if hy:                                        # on the ground: its height stays
        h = np.array(hy)
        block(idx(h[:, 0], h[:, 1], 1)[:, None], np.ones((len(h), 1)), np.zeros(len(h)), W_HARD)
    hl = sorted((t, k) for t, k in hs if (t - 1, k) in hs and act[t] and act[t - 1])
    if hl:                                        # still: no sliding along the ground
        h = np.array(hl)
        ht = np.repeat(h[:, 0], 2); hk = np.repeat(h[:, 1], 2); ha = np.tile(np.array([0, 2]), len(h))
        block(np.stack([idx(ht, hk, ha), idx(ht - 1, hk, ha)], 1), np.tile([1.0, -1.0], (len(ht), 1)), np.zeros(len(ht)), W_HARD)
    cl = [(t, k, a, float(tgt[a] - J[t, k, a])) for t, k, tgt, r in targets if 0 <= t < T and act[t] and r == 0
          for a in range(3) if np.isfinite(tgt[a])]
    carried = [(t, k, tgt, r) for t, k, tgt, r in targets if 0 <= t < T and act[t] and r != 0]
    if cl:
        c = np.array(cl)
        block(idx(c[:, 0].astype(int), c[:, 1].astype(int), c[:, 2].astype(int))[:, None], np.ones((len(c), 1)), c[:, 3], W_HARD)
    # the features' gauge: the root's horizontal position at frame 0 is their origin, which the edit cannot move
    if act[0]:
        block(np.array([[idx(0, 0, 0)], [idx(0, 0, 2)]]), np.ones((2, 1)), np.zeros(2), W_HARD)
    fixed = list(blocks)
    D = np.zeros((T, 22, 3))
    for _ in range(ROUNDS):
        blocks = list(fixed)
        X = J + D
        # bone lengths, linearised at the current estimate
        e = X[A][:, bc] - X[A][:, bp]
        ln = np.linalg.norm(e, axis=-1); nrm = e / np.maximum(ln, 1e-9)[..., None]
        dD = D[A][:, bc] - D[A][:, bp]
        rhs = (L0[None] - ln + (nrm * dD).sum(-1)).ravel()
        tA = np.repeat(A, 21); bi = np.tile(np.arange(21), nA)
        cols = np.concatenate([np.stack([idx(tA, bc[bi], a) for a in range(3)], 1), np.stack([idx(tA, bp[bi], a) for a in range(3)], 1)], 1)
        nv = nrm.reshape(-1, 3)
        block(cols, np.concatenate([nv, -nv], 1), rhs, W_BONE)
        # carried points, linearised at the current estimate: p = X_k + r u, u = (X_k - X_parent) / |.|,
        # dp = (I + P) dD_k - P dD_parent with P = r (I - u u^T) / |X_k - X_parent|
        for t, k, tgt, r in carried:
            q = PARENTS[k]
            e = X[t, k] - X[t, q]; le = max(float(np.linalg.norm(e)), 1e-9); u = e / le
            Pm = r * (np.eye(3) - np.outer(u, u)) / le
            Ak, Aq = np.eye(3) + Pm, -Pm
            p0 = X[t, k] + r * u
            for a in range(3):
                if np.isfinite(tgt[a]):
                    block(np.array([[idx(t, k, 0), idx(t, k, 1), idx(t, k, 2), idx(t, q, 0), idx(t, q, 1), idx(t, q, 2)]]),
                          np.array([np.r_[Ak[a], Aq[a]]]), [tgt[a] - p0[a] + Ak[a] @ D[t, k] + Aq[a] @ D[t, q]], W_HARD)
        R, C, V, Bv, r0 = [], [], [], [], 0
        for r, c, v, b, m in blocks:
            R.append(r + r0); C.append(c); V.append(v); Bv.append(b); r0 += m
        M = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(r0, n))
        x = spla.spsolve((M.T @ M).tocsc(), M.T @ np.concatenate(Bv))
        D = np.zeros((T, 22, 3))
        D[A] = x.reshape(nA, 22, 3)
    return J + D


def edit(motion, targets):
    """motion (T,263) denormalised features, targets [(frame, joint, world xyz[, reach])] -> the edited motion (the
    root follows the pelvis)."""
    m = np.asarray(motion, dtype=np.float64)
    T = len(m)
    J, (heading, rx, rz) = feats_to_joints(m)
    tg = [(int(np.clip(f, 0, T - 1)), int(j), np.asarray(w, float), float(r[0]) if r else 0.0) for f, j, w, *r in targets]
    for _, j, _, r in tg:
        if r != 0 and (PARENTS[j] < 0 or not np.isfinite(r)):
            raise ValueError(f"a carried point needs a joint with a bone and a finite reach (joint {j}, reach {r})")
    J2 = solve(J, tg, planted(J, {(f, j) for f, j, _, _ in tg}))
    if J2 is J:
        return m
    J2 = restore_bone_lengths(J2)
    rx2, rz2 = J2[:, 0, 0], J2[:, 0, 2]
    out = m.copy()
    _, out[:, 1], out[:, 2] = _rf.channels(rx2, rz2, heading, m[-1, :3])
    out[:, 3] = J2[:, 0, 1]
    return joints_to_feats(out, J2, (heading, rx2, rz2))


def world_targets(m, local):
    """Root-local targets [(frame, joint, xyz)] -> world targets through the motion's own root (heading, path)."""
    _J, (hd, rx, rz) = feats_to_joints(m)
    out = []
    for f, j, p in local:
        if not 0 <= int(f) < len(m):
            continue
        c, s = np.cos(hd[f]), np.sin(hd[f])
        out.append((int(f), int(j), [float(p[0] * c - p[2] * s + rx[f]), float(p[1]), float(p[0] * s + p[2] * c + rz[f])]))
    return out


def sane(m):
    return np.isfinite(m).all() and np.abs(m[:, 4:67]).max() <= 10.0
