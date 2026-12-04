"""Laplacian path editing of the root trajectory (single character).

The sampled trajectory is integrated to a ground-plane path; the path is then
deformed so that the position anchors are satisfied EXACTLY (hard constraints
via KKT) while its Laplacian coordinates, the step vectors p_t - p_{t-1}, are
preserved in least squares. A weighted second-difference term keeps the speed
from jumping at an anchor, the start frame is pinned, the step out of every
anchor is kept as planned, and stationary runs (holds) keep a constant
displacement so a standing character does not slide. The displacement is
therefore a smooth ramp up to an anchor and a constant translation after it:
moving one anchor by 1 m carries everything after it by 1 m.

The facing is the one the trajectory model planned (rotation-velocity channel
unchanged); heading anchors are met exactly by a C1 smoothstep ramp of the
residual, and the root-frame velocities are re-integrated under the corrected
heading so the steps turn with the body. The height channel passes through (it is edited with edit_channel).
"""
import numpy as np

from . import root_frame as _rf

# stationary detection on the 2-frame tangent ||p_{i+1} - p_{i-1}||.
# HumanML3D 20 fps: walking tangent ~0.06 m, sitting ~0.004 m.
RIGID_THRES = 0.02
RIGID_FILL_GAP = 1
RIGID_MIN_RUN = 2
_EPS = 1e-9
PATH_SMOOTH_W = 200.0     # second-difference weight for the integrated ground path (corners rounded over ~14 frames)
PAIR_W = 1e4             # kept steps (into / out of pinned runs, across rigid runs): soft, this weight
CHANNEL_SMOOTH_W = 50.0   # ... for absolute channels: root height, effector curves (~7 frames)


def detect_rigid(points, thres=RIGID_THRES, fill_gap=RIGID_FILL_GAP,
                 min_run=RIGID_MIN_RUN):
    """(T,2) path -> (T,) bool stationary mask (get_cons_rigid_2d + clean_up)."""
    T = len(points)
    rigid = np.zeros(T, dtype=bool)
    for i in range(2, T - 2):
        rigid[i] = np.linalg.norm(points[i + 1] - points[i - 1]) < thres
    # fill short moving gaps inside holds
    i = 2
    while i < T - 2:
        if not rigid[i] and rigid[i - 1]:
            j = i
            while j < T - 2 and not rigid[j]:
                j += 1
            if rigid[j % T] and (j - i) <= fill_gap:
                rigid[i:j] = True
            i = j
        else:
            i += 1
    # drop short holds
    i = 2
    while i < T - 2:
        if rigid[i] and not rigid[i - 1]:
            j = i
            while j < T - 2 and rigid[j]:
                j += 1
            if (j - i) <= min_run:
                rigid[i:j] = False
            i = j
        else:
            i += 1
    return rigid



def _solve_kkt(soft_rows, soft_rhs, hard_rows, hard_rhs, n, bias=None,
               bias_w=1e-9):
    # bias_w must stay far below the shape rows' working residuals: at 1e-6 the
    # regularizer visibly BENT otherwise-straight solutions (it out-priced a
    # millimeter-level shape violation against the similarity solution's larger
    # displacement). 1e-9 only breaks gauge ties, never geometry.
    """min ||A u - b||^2 + bias_w*||u - bias||^2  s.t.  H u = h.

    The bias regularizes the near-null directions of the shape system (slowly
    varying similarity modulations along the chain are almost free) toward the
    INPUT path rather than toward zero — "preserve the original as much as
    possible" — and makes the unconstrained edit an exact identity."""
    A = np.asarray(soft_rows, dtype=np.float64)
    b = np.asarray(soft_rhs, dtype=np.float64)
    fallback = (np.asarray(bias, dtype=np.float64).reshape(-1) if bias is not None
                else np.zeros(n))
    if not (np.isfinite(A).all() and np.isfinite(b).all()
            and (not hard_rows or (np.isfinite(np.asarray(hard_rows)).all()
                                   and np.isfinite(np.asarray(hard_rhs)).all()))):
        return fallback                      # poisoned system: keep the input
    AtA = A.T @ A + np.eye(n) * bias_w
    Atb = A.T @ b
    if bias is not None:
        Atb = Atb + bias_w * fallback
    if hard_rows:
        H = np.asarray(hard_rows)
        h = np.asarray(hard_rhs)
        m = len(h)
        K = np.zeros((n + m, n + m))
        K[:n, :n] = AtA
        K[:n, n:] = H.T
        K[n:, :n] = H
        rhs = np.concatenate([Atb, h])
        try:
            sol = np.linalg.solve(K, rhs)
            if np.isfinite(sol).all():
                return sol[:n]
        except np.linalg.LinAlgError:
            pass
        # Redundant or inconsistent hard constraints (several pins inside one
        # rigid range) make the KKT singular. Degrade to a penalty solve: the
        # hard rows become soft rows with a large weight, so consistent
        # constraints stay (numerically) exact and inconsistent ones get a
        # least-squares compromise — never a wild or non-finite solution.
        w = 1e6
        A2 = np.concatenate([A, H * w], 0)
        b2 = np.concatenate([b, h * w])
        AtA2 = A2.T @ A2 + np.eye(n) * bias_w
        Atb2 = A2.T @ b2 + bias_w * fallback
        try:
            sol = np.linalg.lstsq(AtA2, Atb2, rcond=None)[0]
        except np.linalg.LinAlgError:
            return fallback
        return sol if np.isfinite(sol).all() else fallback
    try:
        sol = np.linalg.solve(AtA, Atb)
    except np.linalg.LinAlgError:
        return fallback
    return sol if np.isfinite(sol).all() else fallback



def _system_1d(y, anchors, pairs=(), smooth_w=CHANNEL_SMOOTH_W):
    """The rows of the one-dimensional Laplacian edit (see _laplacian_1d):
    soft rows A u ~ b, hard rows H u = h."""
    y = np.asarray(y, dtype=np.float64)
    T = len(y)
    soft, srhs = [], []
    for i in range(1, T):
        r = np.zeros(T); r[i - 1] = -1; r[i] = 1
        soft.append(r); srhs.append(float(y[i] - y[i - 1]))
    sw = float(smooth_w) ** 0.5
    for i in range(1, T - 1):
        r = np.zeros(T); r[i - 1] = sw; r[i] = -2 * sw; r[i + 1] = sw
        soft.append(r); srhs.append(float(sw * (y[i - 1] - 2 * y[i] + y[i + 1])))
    hard, hrhs = [], []
    for k, v in anchors.items():
        r = np.zeros(T); r[k] = 1
        hard.append(r); hrhs.append(float(v))
    # kept steps are a preference on the shape, not a constraint: weighted far
    # above the other steps, but soft, so that where kept steps and pins
    # disagree (dense pins) the difference spreads over the free steps instead
    # of landing on the one step left between them
    pw = PAIR_W ** 0.5
    for a, b in pairs:
        r = np.zeros(T); r[a] = -pw; r[b] = pw
        soft.append(r); srhs.append(float(pw * (y[b] - y[a])))
    return soft, srhs, hard, hrhs


def _laplacian_1d(y, anchors, pairs=(), smooth_w=CHANNEL_SMOOTH_W):
    """The one-dimensional Laplacian edit every channel goes through.
    min sum_t |(q_t - q_{t-1}) - (y_t - y_{t-1})|^2 + w sum_t |D2 q_t - D2 y_t|^2
    s.t. q_k = anchors[k] (hard) and q_b - q_a = y_b - y_a for (a, b) in pairs.
    The Laplacian coordinate of a channel is its step; preserving steps makes
    the displacement piecewise linear between the pins and constant beyond
    the last one, the weighted second differences round its corners over
    ~sqrt(w) frames, and a kept step makes the displacement flat across it."""
    soft, srhs, hard, hrhs = _system_1d(y, anchors, pairs, smooth_w)
    return _solve_kkt(soft, srhs, hard, hrhs, len(y), bias=np.asarray(y, dtype=np.float64))


DISC_ITERS = 2000
DISC_TOL = 1e-5           # m
DISC_RHO = 100.0          # ADMM penalty (the path energy's scale: converges in ~10-20 ms)


def _disc_path(p, cons, pairs, discs, smooth_w):
    """The ground-path Laplacian edit (the same energy as _laplacian_1d, both
    axes) with inequalities: |q_f - c| <= r for every disc (f, cx, cz, r), all
    solved together (ADMM on the convex problem, then the discs on their
    boundary made exact as pins). One frame's disc does not drag the path on
    its own: the path touches a boundary only where it must, and the shape
    term decides how, over all the discs at once."""
    T = len(p)
    rows = [_system_1d(p[:, ax], {k: v[ax] for k, v in cons.items()}, pairs, smooth_w) for ax in range(2)]
    A = np.asarray(rows[0][0]); n = T
    Q = A.T @ A + np.eye(n) * 1e-9
    c = np.stack([A.T @ np.asarray(rows[ax][1]) + 1e-9 * p[:, ax] for ax in range(2)], 1)
    H = np.asarray(rows[0][2]) if rows[0][2] else np.zeros((0, n))
    h = np.stack([np.asarray(rows[ax][3]) for ax in range(2)], 1) if rows[0][2] else np.zeros((0, 2))
    f = np.array([d[0] for d in discs], int)
    ctr = np.array([[d[1], d[2]] for d in discs], np.float64)
    rad = np.array([d[3] for d in discs], np.float64)
    S = np.zeros((len(f), n)); S[np.arange(len(f)), f] = 1.0
    rho = DISC_RHO
    m = len(H)
    K = np.zeros((n + m, n + m)); K[:n, :n] = Q + rho * S.T @ S; K[:n, n:] = H.T; K[n:, :n] = H
    try:
        import scipy.linalg as sla
        lu = sla.lu_factor(K)
    except Exception:
        return None

    def proj(x):
        d = x - ctr; nr = np.linalg.norm(d, axis=1, keepdims=True)
        return np.where(nr > rad[:, None], ctr + d / np.maximum(nr, 1e-12) * rad[:, None], x)

    z = proj(p[f]); u = np.zeros_like(z); q = p.copy()
    for _ in range(DISC_ITERS):
        rhs = np.concatenate([c + rho * S.T @ (z - u), h], 0)
        q = sla.lu_solve(lu, rhs)[:n]
        z_old = z
        z = proj(q[f] + u)
        u = u + q[f] - z
        if np.abs(q[f] - z).max() < DISC_TOL and np.abs(z - z_old).max() < DISC_TOL:
            break
    # exact: the discs the solution rests on become pins at its point
    on = np.linalg.norm(q[f] - ctr, axis=1) >= rad - 1e-3
    pins = dict(cons)
    for i in np.where(on)[0]:
        if int(f[i]) not in cons:
            pins[int(f[i])] = ctr[i] + (q[f[i]] - ctr[i]) / max(np.linalg.norm(q[f[i]] - ctr[i]), 1e-12) * rad[i]
    out = np.stack([_solve_kkt(*_system_1d(p[:, ax], {k: v[ax] for k, v in pins.items()}, pairs, smooth_w), n,
                               bias=p[:, ax]) for ax in range(2)], 1)
    return out if np.isfinite(out).all() else None


def _run_edge_pairs(T, anchored):
    """Steps into and out of every anchored run (never between two anchored
    frames): kept as sampled, so the displacement leaves an anchor flat and
    decays monotonically instead of carrying the run's trend past it."""
    out = []
    for k in anchored:
        for a, b in ((k - 1, k), (k, k + 1)):
            if 0 <= a and b < T and (a in anchored) != (b in anchored):
                out.append((a, b))
    return sorted(set(out))


def edit_channel(y, anchors, influence=None, smooth_w=CHANNEL_SMOOTH_W):
    """Laplacian edit of an ABSOLUTE channel (root height, one coordinate of
    an effector curve): anchors {frame: value} hard; frames farther than
    `influence` from every anchor are pinned to themselves, so the edit is a
    local bump that is exactly zero outside the window (None = no pins)."""
    y = np.asarray(y, dtype=np.float64)
    T = len(y)
    cons = {int(k): float(v) for k, v in (anchors or {}).items() if 0 <= int(k) < T}
    if not cons:
        return y.copy()
    if influence is not None:
        near = np.zeros(T, dtype=bool)
        for k in cons:
            near[max(0, k - influence):min(T, k + influence + 1)] = True
        for k in np.where(~near)[0]:
            cons.setdefault(int(k), float(y[k]))
    out = _laplacian_1d(y, cons, _run_edge_pairs(T, set(cons)), smooth_w)
    return out if np.isfinite(out).all() else y.copy()


def channel_edit_operator(T, frames, influence=None, smooth_w=CHANNEL_SMOOTH_W):
    """edit_channel as a matrix, for a channel edited again and again at the same frames (a sampler's projection):
    the edit's change is linear in the anchors' residuals, so

        edit_channel(y, {f: v_f}, influence) == y + G @ (v - y[frames])          G: (T, len(frames))

    with G depending only on the frames (and T, influence, smooth_w). One factorisation of the edit's own system."""
    frames = [int(f) for f in frames]
    cons = {f: 0.0 for f in frames}
    if influence is not None:
        near = np.zeros(T, dtype=bool)
        for k in frames:
            near[max(0, k - influence):min(T, k + influence + 1)] = True
        for k in np.where(~near)[0]:
            cons.setdefault(int(k), 0.0)
    soft, _, hard, _ = _system_1d(np.zeros(T), cons, _run_edge_pairs(T, set(cons)), smooth_w)
    A, H = np.asarray(soft, dtype=np.float64), np.asarray(hard, dtype=np.float64)
    m = len(H)
    K = np.zeros((T + m, T + m))
    K[:T, :T] = A.T @ A + np.eye(T) * 1e-9
    K[:T, T:] = H.T
    K[T:, :T] = H
    row = {int(np.argmax(h)): i for i, h in enumerate(H)}             # hard row of each constrained frame
    rhs = np.zeros((T + m, len(frames)))
    for j, f in enumerate(frames):
        rhs[T + row[f], j] = 1.0
    return np.linalg.solve(K, rhs)[:T]


def edit_path_translation(p, cons, rigid=None, discs=()):
    """Laplacian edit of the INTEGRATED ground path (T,2), per axis: anchors
    {frame: (x, z)} hard, steps into/out of anchored runs kept, and the
    displacement constant inside a stationary (rigid) run so a standing
    character does not slide. Nothing is pinned but the start (added by the
    caller): a displacement propagates through the integration, so moving one
    anchor 1 m carries everything after it 1 m."""
    p = np.asarray(p, dtype=np.float64)
    T = len(p)
    discs = [d for d in discs if 0 <= int(d[0]) < T]
    if not cons and not discs:
        return p.copy()
    rigid = np.zeros(T, dtype=bool) if rigid is None else np.asarray(rigid, dtype=bool)
    pairs = set(_run_edge_pairs(T, set(cons)))
    t = 0
    while t < T:
        if not rigid[t]:
            t += 1
            continue
        s = t
        while t < T and rigid[t]:
            t += 1
        # two hard pins inside one rigid run would be inconsistent: let it flex
        if sum(1 for k in cons if s <= k < t) < 2:
            pairs.update((i, i + 1) for i in range(s, t - 1))
    if discs:
        sol = _disc_path(p, cons, sorted(pairs), discs, PATH_SMOOTH_W)
        return p.copy() if sol is None else sol
    out = p.copy()
    for ax in range(2):
        sol = _laplacian_1d(p[:, ax], {k: v[ax] for k, v in cons.items()}, sorted(pairs), PATH_SMOOTH_W)
        if not np.isfinite(sol).all():
            return p.copy()
        out[:, ax] = sol
    return out


def edit_traj_phys(traj_phys, pos_anchors=None, heading_anchors=None, auto_rigid=True, pos_discs=None):
    """Deform a (T,4) physical trajectory [rot_vel, vx_local, vz_local, y]
    so the anchors hold exactly.

    pos_anchors:     {frame: (world_x, world_z)}   satisfied exactly
    pos_discs:       [(frame, x, z, r)]            the path within r of (x, z) there (inequalities)
    heading_anchors: {frame: absolute heading}     satisfied exactly
    auto_rigid:      keep auto-detected stationary sub-paths (holds) rigid
    Returns the edited (T,4). The height channel passes through unchanged.
    """
    ph = np.asarray(traj_phys, dtype=np.float64)
    T = len(ph)
    # integrate to path + heading (the dataset's root frame, models/root_frame)
    x, z, heading = _rf.path(ph[:, 0], ph[:, 1], ph[:, 2])
    p = np.stack([x, z], 1)

    # facing stays as planned; every heading anchor is made exact with a C1
    # smoothstep ramp of its residual (an in-place turn spread smoothly, no
    # rot_vel spike at the anchor frame)
    new_heading = heading.copy()
    hk = sorted(int(k) for k in (heading_anchors or {}) if 0 <= int(k) < T)
    if hk:
        offs = np.zeros(T)
        cur = 0.0
        prev = 0
        for k in hk:
            err = float(heading_anchors[k]) - (new_heading[k] + cur)
            err = float(np.arctan2(np.sin(err), np.cos(err)))   # directions are mod 2pi
            seg = k - prev
            if seg > 0:
                t = np.linspace(0.0, 1.0, seg + 1)
                offs[prev:k + 1] = cur + err * (t * t * (3 - 2 * t))
            else:
                offs[k] = cur + err
            cur += err
            prev = k
        offs[prev:] = cur
        new_heading = new_heading + offs
        # the body's steps turn with it: re-integrate the planned root-frame
        # velocities under the corrected heading, so the character keeps
        # walking the way it faces (keeping the world steps while turning the
        # facing made it walk sideways or backwards after a large correction)
        dx, dz = _rf.rotate(new_heading[1:], ph[:-1, 1], ph[:-1, 2])
        p = np.stack([np.concatenate([[0.0], np.cumsum(dx)]), np.concatenate([[0.0], np.cumsum(dz)])], 1)

    cons_pos = {int(k): np.asarray(v, dtype=np.float64)
                for k, v in (pos_anchors or {}).items() if 0 <= int(k) < T}
    # the start of the motion never teleports unless the user anchored it
    cons_pos.setdefault(0, p[0].copy())
    rigid = detect_rigid(p) if auto_rigid else np.zeros(T, dtype=bool)
    q = edit_path_translation(p, cons_pos, rigid, discs=pos_discs or ())

    # exact inverse of the integration
    out = ph.copy()
    out[:, 0], out[:, 1], out[:, 2] = _rf.channels(q[:, 0], q[:, 1], new_heading, ph[-1, :3])
    return out
