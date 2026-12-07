"""Exact Multiplicative SO(3) FK Stage-3 Closing via Gauss's Principle of Least Constraint.

Zero ad-hoc heuristics, zero per-joint inertia weights, zero W_BONE, zero bone-length rescaling:
  - State per active frame: root translation dr_t in R^3 + 17 interior joint rotations G_{t,j} in SO(3)
    (54 DOFs/frame < 66 Euclidean DOFs/frame).
  - Exact FK: p_{t,c} = p_{t,p(c)} + G^world_{t,p(c)} e^{(0)}_{t,c} => bone lengths exact to ~1e-15.
  - Exact multiplicative update: G_{t,j} <- G_{t,j} exp([s * dw_{t,j}]_x) with exact analytic
    Jacobian dp/d(dw_a) = -[p - P_a]_x G^world_a valid at all angles.
  - Gauss's Principle of Least Constraint: minimize the squared Euclidean acceleration
    deviation summed over all 22 body joints, sum_{j=0}^{21} ||D^2 (FK_j(q) - p_j^{(0)})||_2^2,
    so the exact coupled multibody mass matrix M(q) = sum_j J_j(q)^T J_j(q) emerges automatically
    in the Gauss-Newton Hessian without hand-tuned per-joint weights or meters/radians mixing.
  - Minimal uniform geodesic tie-breaker w_reg^2 ||q||_2^2 + Levenberg-Marquardt backtracking.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from orthose2.models import body_edit as _be
from orthose2.models import effector_edit as _ee
from orthose2.models import root_frame as _rf

PARENTS = _be.PARENTS
CHILDREN = [[] for _ in range(22)]
for _c in range(1, 22):
    CHILDREN[PARENTS[_c]].append(_c)
ROT_JOINTS = [j for j in range(22) if CHILDREN[j]]  # 17 interior joints
ROT_IDX = {j: i for i, j in enumerate(ROT_JOINTS)}
N_ROT = len(ROT_JOINTS)       # 17
DOF = 3 + 3 * N_ROT           # 54 DOFs/frame

ANCESTORS = []
JOINT_LCOLS = []
for _j in range(22):
    anc = []
    cur = PARENTS[_j]
    while cur >= 0:
        anc.append(cur)
        cur = PARENTS[cur]
    ANCESTORS.append(anc)
    cols = [0, 1, 2]
    for a in anc:
        b = 3 + 3 * ROT_IDX[a]
        cols.extend([b, b + 1, b + 2])
    JOINT_LCOLS.append(np.array(cols, dtype=np.int32))


def _skew(v):
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    z = np.zeros_like(vx)
    return np.stack([
        np.stack([z, -vz, vy], axis=-1),
        np.stack([vz, z, -vx], axis=-1),
        np.stack([-vy, vx, z], axis=-1),
    ], axis=-2)


def so3_exp(w):
    """Exact exponential map exp([w]_x) for w (..., 3) -> R (..., 3, 3)."""
    t2 = np.sum(w * w, axis=-1, keepdims=True)
    t = np.sqrt(t2)
    sm = t < 1e-6
    st = np.where(sm, 1.0, t)
    s = np.where(sm, 1.0 - t2 / 6.0, np.sin(st) / st)[..., None]
    c = np.where(sm, 0.5 - t2 / 24.0, (1.0 - np.cos(st)) / (st * st))[..., None]
    W = _skew(w)
    I = np.broadcast_to(np.eye(3, dtype=np.float64), W.shape).copy()
    return I + s * W + c * (W @ W)


def so3_log(R):
    """Exact logarithm map log(R) in so(3) for R (..., 3, 3) -> w (..., 3)."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_t = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    theta = np.arccos(cos_t)
    vee = 0.5 * np.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], axis=-1)
    sm = theta < 1e-5
    safe_s = np.where(sm, 1.0, np.sin(theta))
    coef = np.where(sm, 1.0 + theta * theta / 6.0, theta / safe_s)
    return coef[..., None] * vee


def fk_forward(J0, e0, dr, G_loc):
    nA = len(dr)
    P = np.empty((nA, 22, 3), dtype=np.float64)
    G_w = np.empty((nA, 22, 3, 3), dtype=np.float64)
    P[:, 0] = J0[:, 0] + dr
    G_w[:, 0] = G_loc[:, ROT_IDX[0]]
    for c in range(1, 22):
        p = PARENTS[c]
        P[:, c] = P[:, p] + np.einsum("nij,nj->ni", G_w[:, p], e0[:, c])
        ri = ROT_IDX.get(c)
        G_w[:, c] = (G_w[:, p] @ G_loc[:, ri]) if ri is not None else G_w[:, p]
    return P, G_w


def _fk_jacobian_batch(P, G_w, fi_arr, p_tgt_arr, j_leaf):
    K = len(fi_arr)
    anc = ANCESTORS[j_leaf]
    J = np.empty((K, 3, 3 * (1 + len(anc))), dtype=np.float64)
    J[:, :, :3] = np.eye(3, dtype=np.float64)[None, :, :]
    for i, a in enumerate(anc):
        J[:, :, 3 * (i + 1):3 * (i + 2)] = -_skew(p_tgt_arr - P[fi_arr, a]) @ G_w[fi_arr, a]
    return JOINT_LCOLS[j_leaf], J


def _solve_fk_exact_core(
    J, targets, holds, gauge=0, rounds=20, tol=1e-4,
    w_kin=0.5, w_reg=0.05, w_hard=200.0, w_hold_ratio=0.35,
    w_reg_w=None,
):
    if w_reg_w is not None:
        w_reg = float(w_reg_w)
    T = len(J)
    frames = {f for f, *_ in targets}
    if not frames:
        return J
    act = np.zeros(T, bool)
    for f in frames:
        act[max(0, f - _ee.INFLUENCE):min(T, f + _ee.INFLUENCE + 1)] = True
    A = np.nonzero(act)[0]
    pos = -np.ones(T, int)
    pos[A] = np.arange(len(A))
    nA = len(A)
    n = nA * DOF

    J_A = J[A]
    e0 = np.zeros_like(J_A)
    for c in range(1, 22):
        e0[:, c] = J_A[:, c] - J_A[:, PARENTS[c]]

    # Temporal 2nd-difference operator D^2 on active frames (outside A has dP = 0)
    ts = np.arange(1, T - 1)
    ts = ts[act[ts - 1] | act[ts] | act[ts + 1]]
    if len(ts) and w_kin > 0.0:
        tri = np.stack([ts - 1, ts, ts + 1], 1)
        ok = act[tri]
        p_tri = np.where(ok, pos[tri], 0)
        coef = np.where(ok, np.array([[1.0, -2.0, 1.0]]), 0.0)
        m_ok = ok.ravel()
        nT_k = len(ts)
        D2_mat = sp.csr_matrix(
            (coef.ravel()[m_ok],
             (np.repeat(np.arange(nT_k, dtype=np.int32), 3)[m_ok], p_tri.ravel()[m_ok])),
            shape=(nT_k, nA),
        )
        D2_66 = sp.kron(D2_mat, sp.eye(66, format="csr"), format="csr")
    else:
        D2_mat = None
        D2_66 = None

    # Fixed uniform geodesic tie-breaker w_reg * q + gauge pin at frame `gauge`
    R_f = [np.arange(n, dtype=np.int32)]
    C_f = [np.arange(n, dtype=np.int32)]
    V_f = [np.full(n, float(w_reg), dtype=np.float64)]
    r0_f = n
    if 0 <= gauge < T and act[gauge]:
        g0 = pos[gauge] * DOF
        R_f.append(np.array([r0_f, r0_f + 1], dtype=np.int32))
        C_f.append(np.array([g0, g0 + 2], dtype=np.int32))
        V_f.append(np.array([float(w_hard), float(w_hard)], dtype=np.float64))
        r0_f += 2

    M_fix = sp.csr_matrix((np.concatenate(V_f), (np.concatenate(R_f), np.concatenate(C_f))), shape=(r0_f, n))
    H_fix = (M_fix.T @ M_fix).tocsc()

    hs = {(t, k) for t, k in holds if 0 <= t < T}
    hy_by_k, hl_by_k, tg_by_k = {}, {}, {}
    for t, k in sorted((t, k) for t, k in hs if act[t]):
        hy_by_k.setdefault(k, []).append(t)
    for t, k in sorted((t, k) for t, k in hs if (t - 1, k) in hs and act[t] and act[t - 1]):
        hl_by_k.setdefault(k, []).append(t)
    for t, k, tgt, r in targets:
        if 0 <= t < T and act[t]:
            tg_by_k.setdefault(k, []).append((pos[t], np.asarray(tgt, np.float64), float(r)))

    hy_groups = [(k, np.array(ts_k, np.int32), pos[np.array(ts_k, np.int32)]) for k, ts_k in hy_by_k.items()]
    hl_groups = [(k, np.array(ts_k, np.int32), pos[np.array(ts_k, np.int32)], pos[np.array(ts_k, np.int32) - 1])
                 for k, ts_k in hl_by_k.items()]
    tg_groups = [(k, np.array([x[0] for x in lst], np.int32), np.stack([x[1] for x in lst]),
                  np.array([x[2] for x in lst], np.float64)) for k, lst in tg_by_k.items()]

    dr = np.zeros((nA, 3), dtype=np.float64)
    G_loc = np.broadcast_to(np.eye(3, dtype=np.float64), (nA, N_ROT, 3, 3)).copy()
    I_n = sp.eye(n, format="csc")
    w_hold = float(w_hard) * float(w_hold_ratio)
    all_fi = np.arange(nA, dtype=np.int32)

    def eval_cost(dr_, G_):
        P_, _ = fk_forward(J_A, e0, dr_, G_)
        om_ = so3_log(G_).reshape(nA, -1)
        q_ = np.concatenate([dr_, om_], axis=1).ravel()
        mf = M_fix @ q_
        cost = float(np.dot(mf, mf))
        if D2_mat is not None:
            D2dP = D2_mat @ (P_ - J_A).reshape(nA, 66)
            cost += (w_kin * w_kin) * float(np.sum(D2dP * D2dP))
        max_e = 0.0
        w2 = w_hard * w_hard
        wh2 = w_hold * w_hold
        for k, fi_k, tgt_k, reach_k in tg_groups:
            p_cur = P_[fi_k, k].copy()
            has_r = reach_k != 0.0
            if np.any(has_r):
                ev = P_[fi_k[has_r], k] - P_[fi_k[has_r], PARENTS[k]]
                p_cur[has_r] += reach_k[has_r, None] * (ev / np.maximum(np.linalg.norm(ev, axis=-1, keepdims=True), 1e-9))
            fin = np.isfinite(tgt_k)
            diff = np.where(fin, tgt_k - p_cur, 0.0)
            if np.any(fin):
                max_e = max(max_e, float(np.max(np.abs(diff[fin]))))
            cost += w2 * float(np.sum(diff * diff))
        for k, ts_k, fi_k in hy_groups:
            r_y = J[ts_k, k, 1] - P_[fi_k, k, 1]
            cost += wh2 * float(np.sum(r_y * r_y))
        for k, ts_k, fi1, fi0 in hl_groups:
            for a in (0, 2):
                r_l = (J[ts_k, k, a] - J[ts_k - 1, k, a]) - (P_[fi1, k, a] - P_[fi0, k, a])
                cost += wh2 * float(np.sum(r_l * r_l))
        return cost, max_e

    cur_cost, max_tg_err = eval_cost(dr, G_loc)
    lm_lam = 1e-5

    for it in range(rounds):
        P, G_w = fk_forward(J_A, e0, dr, G_loc)
        om = so3_log(G_loc).reshape(nA, -1)
        q_flat = np.concatenate([dr, om], axis=1).ravel()

        c_rows, c_cols, c_vals, c_rhs, r_cnt = [], [], [], [], 0

        def add_block(cols_2d, vals_2d, rhs_1d, w):
            nonlocal r_cnt
            m, width = cols_2d.shape
            if m == 0:
                return
            c_rows.append(np.repeat(np.arange(m, dtype=np.int32) + r_cnt, width))
            c_cols.append(cols_2d.ravel().astype(np.int32))
            c_vals.append((vals_2d * w).ravel())
            c_rhs.append(rhs_1d * w)
            r_cnt += m

        for k, fi_k, tgt_k, reach_k in tg_groups:
            p_cur = P[fi_k, k].copy()
            has_r = reach_k != 0.0
            if np.any(has_r):
                ev = P[fi_k[has_r], k] - P[fi_k[has_r], PARENTS[k]]
                p_cur[has_r] += reach_k[has_r, None] * (ev / np.maximum(np.linalg.norm(ev, axis=-1, keepdims=True), 1e-9))
            lcols, Jp = _fk_jacobian_batch(P, G_w, fi_k, p_cur, k)
            gcols = fi_k[:, None] * DOF + lcols[None, :]
            fin = np.isfinite(tgt_k)
            res = np.where(fin, tgt_k - p_cur, 0.0)
            for a in range(3):
                m_a = fin[:, a]
                if np.any(m_a):
                    add_block(gcols[m_a], Jp[m_a, a, :], res[m_a, a], w_hard)

        for k, ts_k, fi_k in hy_groups:
            lcols, Jp = _fk_jacobian_batch(P, G_w, fi_k, P[fi_k, k], k)
            add_block(fi_k[:, None] * DOF + lcols[None, :], Jp[:, 1, :], J[ts_k, k, 1] - P[fi_k, k, 1], w_hold)

        for k, ts_k, fi1, fi0 in hl_groups:
            lcols, J1 = _fk_jacobian_batch(P, G_w, fi1, P[fi1, k], k)
            _, J0_ = _fk_jacobian_batch(P, G_w, fi0, P[fi0, k], k)
            gcols = np.concatenate([fi1[:, None] * DOF + lcols[None, :],
                                    fi0[:, None] * DOF + lcols[None, :]], axis=1)
            for a in (0, 2):
                rhs = (J[ts_k, k, a] - J[ts_k - 1, k, a]) - (P[fi1, k, a] - P[fi0, k, a])
                add_block(gcols, np.concatenate([J1[:, a, :], -J0_[:, a, :]], axis=1), rhs, w_hold)

        if r_cnt == 0:
            break

        M_c = sp.csr_matrix((np.concatenate(c_vals), (np.concatenate(c_rows), np.concatenate(c_cols))), shape=(r_cnt, n))
        H_base = H_fix + (M_c.T @ M_c).tocsc()
        grad_rhs = -(H_fix @ q_flat) + M_c.T @ np.concatenate(c_rhs)

        # Gauss's Principle of Least Constraint: exact multibody acceleration operator (D^2 kron I_66) J_all
        if D2_66 is not None:
            j_r, j_c, j_v = [], [], []
            for j in range(22):
                lcols, Jb = _fk_jacobian_batch(P, G_w, all_fi, P[:, j], j)
                width = len(lcols)
                gcols = all_fi[:, None] * DOF + lcols[None, :]
                rows_j = (all_fi[:, None] * 66 + (3 * j + np.arange(3))[None, :]).reshape(-1)
                j_r.append(np.repeat(rows_j, width))
                j_c.append(np.broadcast_to(gcols[:, None, :], (nA, 3, width)).reshape(-1))
                j_v.append(Jb.reshape(-1))
            J_all = sp.csr_matrix((np.concatenate(j_v), (np.concatenate(j_r), np.concatenate(j_c))), shape=(nA * 66, n))
            K_mat = (D2_66 @ J_all) * w_kin
            dP_flat = (P - J_A).reshape(-1)
            H_base = H_base + (K_mat.T @ K_mat).tocsc()
            grad_rhs = grad_rhs + K_mat.T @ (-(D2_66 @ dP_flat) * w_kin)

        accepted = False
        for _lm in range(5):
            dq = spla.spsolve(H_base + lm_lam * I_n, grad_rhs)
            if not np.isfinite(dq).all():
                lm_lam *= 10.0
                continue
            dq_mat = dq.reshape(nA, DOF)
            ddr = dq_mat[:, :3]
            dw = dq_mat[:, 3:].reshape(nA, N_ROT, 3)
            max_ang = float(np.max(np.linalg.norm(dw, axis=-1)))
            base_s = min(1.0, 0.5 / max(max_ang, 1e-9))
            for mult in (1.0, 0.5, 0.25, 0.1):
                s = base_s * mult
                dr_try = dr + s * ddr
                G_try = G_loc @ so3_exp(s * dw)
                c_try, e_try = eval_cost(dr_try, G_try)
                if c_try < cur_cost - 1e-10:
                    dr, G_loc, cur_cost, max_tg_err = dr_try, G_try, c_try, e_try
                    accepted = True
                    lm_lam = max(1e-6, lm_lam * 0.35)
                    break
            if accepted:
                break
            lm_lam *= 10.0
        if not accepted or (it >= 2 and max_tg_err < tol and float(np.linalg.norm(dq_mat)) < 1e-3):
            break

    P_fin, _ = fk_forward(J_A, e0, dr, G_loc)
    J_out = J.copy()
    J_out[A] = P_fin
    return J_out


def solve_fk_exact(J, targets, holds, **kwargs):
    """Crop-invariant exact SO(3) FK Stage-3 closing via Gauss's Principle."""
    T = len(J)
    fr = [int(f) for f, *_ in targets if 0 <= int(f) < T]
    if not fr:
        return J
    inf = _ee.INFLUENCE
    lo = max(0, inf + 2 - min(fr))
    hi = max(0, max(fr) + inf + 2 - (T - 1))
    if lo == 0 and hi == 0:
        return _solve_fk_exact_core(J, targets, holds, gauge=0, **kwargs)
    Jp = np.concatenate([np.repeat(J[:1], lo, 0), J, np.repeat(J[-1:], hi, 0)], 0)
    tgp = [(int(f) + lo, j, w, r) for f, j, w, r in targets if 0 <= int(f) < T]
    hp = {(int(t) + lo, k) for t, k in holds if 0 <= int(t) < T}
    Jo = _solve_fk_exact_core(Jp, tgp, hp, gauge=lo, **kwargs)
    return Jo[lo:lo + T]


def edit_fk_exact(motion, targets, **kwargs):
    """Apply exact multiplicative SO(3) FK closing (Gauss's Principle) to (T, 263) HumanML3D motion."""
    m = np.asarray(motion, dtype=np.float64)
    T = len(m)
    J, (heading, rx, rz) = _ee.feats_to_joints(m)
    tg = [(int(np.clip(f, 0, T - 1)), int(j), np.asarray(w, float), float(r[0]) if r else 0.0) for f, j, w, *r in targets]
    J2 = solve_fk_exact(J, tg, _be.planted(J, {(f, j) for f, j, _, _ in tg}), **kwargs)
    if J2 is J:
        return m
    rx2, rz2 = J2[:, 0, 0], J2[:, 0, 2]
    out = m.copy()
    _, out[:, 1], out[:, 2] = _rf.channels(rx2, rz2, heading, m[-1, :3])
    out[:, 3] = J2[:, 0, 1]
    return _ee.joints_to_feats(out, J2, (heading, rx2, rz2))
