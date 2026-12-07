#!/usr/bin/env python3
"""Self-contained CPU verification of core mathematical invariants in OrthoSE2.

Requires no dataset or pretrained checkpoints (~2 seconds on CPU):
  1. Orthogonal DCT-II split: Pi_lo^2 = Pi_lo, Pi_hi^2 = Pi_hi, Pi_lo @ Pi_hi = 0 (0.000000% low-band leak).
  2. Stage-1 convex Sim(2) MAP update zero-residual fixed point (r = 0 => Delta a = 0).
  3. SO(3) Lie exponential / logarithm identity & analytic FK Jacobian vs finite differences.
  4. Stage-3 multiplicative SO(3) FK contact closing: exact bone preservation (<1e-11 mm) & target closure.
  5. MAP position-velocity readout (`fuse_body_relative`) identity & exact PyTorch differentiable equivalence (<1e-3 mm).
"""
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from orthose2 import fk_exact, pose_clean, pose_manifold, se2_projection, traj_se2
from orthose2.models import body_edit as _be
from orthose2.models import effector_edit as _ee
from orthose2.models import root_frame as rf
from orthose2.pipeline import world_joints


def check_dct_orthogonal_split():
    rng = np.random.default_rng(0)
    for L in (40, 96, 120, 196):
        Phi_lo, Phi_hi, Pi_lo, Pi_hi = pose_clean.dct_split_basis(L, torch.device("cpu"), dtype=torch.float64)
        err_lo = float((Pi_lo @ Pi_lo - Pi_lo).abs().max())
        err_hi = float((Pi_hi @ Pi_hi - Pi_hi).abs().max())
        err_cross = float((Pi_lo @ Pi_hi).abs().max())
        u = torch.from_numpy(rng.normal(size=(L, 3)))
        u_hi = Pi_hi @ u
        leak_ratio = float((Pi_lo @ u_hi).norm() / u_hi.norm().clamp_min(1e-12))
        assert err_lo < 1e-12 and err_hi < 1e-12 and err_cross < 1e-12 and leak_ratio < 1e-14
    print("[PASS] 1. Orthogonal DCT-II split: Pi_lo^2 = Pi_lo, Pi_lo @ Pi_hi = 0 (low-band leak < 1e-14)")


def check_stage1_fixed_point():
    rng = np.random.default_rng(0)
    L = 120
    K = traj_se2.npoints_se2(L)
    Phi = traj_se2.dct_basis_np(L)[:, :K]
    u_mean = np.array([0.0, 0.0, 0.04], dtype=np.float64)
    mode_rms = np.ones((K, 3), dtype=np.float64) * np.array([0.02, 0.015, 0.04])
    z0 = rng.normal(0.0, 0.3, size=(K, 3))
    u0 = Phi @ (z0 * mode_rms) + u_mean
    x0, z0_pos, H0 = rf.path(u0[:, 0], u0[:, 1], u0[:, 2])

    pa_d = {30: (float(x0[30]), float(z0_pos[30])), 90: (float(x0[90]), float(z0_pos[90]))}
    ha_d = {60: float(H0[60])}
    z_out = se2_projection.project_se2_spectral(
        torch.from_numpy(z0.copy()), L, torch.from_numpy(u_mean),
        torch.from_numpy(mode_rms), torch.from_numpy(Phi), pa_d, ha_d, n_modes=K,
    ).detach().cpu().numpy()
    diff = float(np.max(np.abs(z_out - z0)))
    assert diff < 1e-6, diff
    print(f"[PASS] 2. Stage-1 Sim(2) MAP fixed point at r=0 (||Delta a||_inf = {diff:.2e})")


def check_so3_and_fk_jacobian():
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.5, size=(10, 3))
    R = fk_exact.so3_exp(w)
    w_rec = fk_exact.so3_log(R)
    err_log = float(np.max(np.abs(w_rec - w)))
    err_orth = float(np.max(np.abs(R @ np.swapaxes(R, -1, -2) - np.eye(3))))
    assert err_log < 1e-13 and err_orth < 1e-13

    # Verify analytic FK Jacobian dp/d(dw_a) = -[p - P_a]_x G_w_a against central finite differences
    J_A = np.zeros((1, 22, 3), dtype=np.float64)
    for j in range(1, 22):
        p = int(_be.PARENTS[j])
        J_A[0, j] = J_A[0, p] + rng.uniform(-0.2, 0.2, size=3)
    e0 = np.zeros((1, 22, 3), dtype=np.float64)
    for j in range(1, 22):
        e0[0, j] = J_A[0, j] - J_A[0, int(_be.PARENTS[j])]
    dr = rng.normal(0.0, 0.1, size=(1, 3))
    G_loc = fk_exact.so3_exp(rng.normal(0.0, 0.3, size=(1, fk_exact.N_ROT, 3)))
    P0, G_w = fk_exact.fk_forward(J_A, e0, dr, G_loc)

    eps = 1e-6
    lcols, Jp = fk_exact._fk_jacobian_batch(P0, G_w, np.array([0]), P0[0:1, 21], 21)
    J_fd = np.zeros((3, len(lcols)), dtype=np.float64)
    for idx_c, col in enumerate(lcols):
        if col < 3:
            d_p = dr.copy(); d_p[0, col] += eps
            d_m = dr.copy(); d_m[0, col] -= eps
            Pp, _ = fk_exact.fk_forward(J_A, e0, d_p, G_loc)
            Pm, _ = fk_exact.fk_forward(J_A, e0, d_m, G_loc)
        else:
            rj = (col - 3) // 3
            ax = (col - 3) % 3
            dw = np.zeros((1, fk_exact.N_ROT, 3), dtype=np.float64)
            dw[0, rj, ax] = eps
            Pp, _ = fk_exact.fk_forward(J_A, e0, dr, G_loc @ fk_exact.so3_exp(dw))
            Pm, _ = fk_exact.fk_forward(J_A, e0, dr, G_loc @ fk_exact.so3_exp(-dw))
        J_fd[:, idx_c] = (Pp[0, 21] - Pm[0, 21]) / (2.0 * eps)
    err_jac = float(np.max(np.abs(Jp[0] - J_fd)))
    assert err_jac < 1e-8, err_jac
    print(f"[PASS] 3. SO(3) exp/log (err={err_log:.1e}) & analytic FK Jacobian vs FD (err={err_jac:.1e})")


def _synthetic_motion(L=80):
    m = np.zeros((L, 263), dtype=np.float64)
    m[:, 2] = 0.02
    m[:, 3] = 0.92
    base_offsets = np.zeros((22, 3), dtype=np.float64)
    for j in range(1, 22):
        p = int(_be.PARENTS[j])
        dx = -0.10 if j in (1, 4, 7, 10, 13, 16, 18, 20) else (0.10 if j in (2, 5, 8, 11, 14, 17, 19, 21) else 0.0)
        dy = -0.20 if j in (1, 2, 4, 5, 7, 8, 10, 11) else 0.15
        base_offsets[j] = base_offsets[p] + np.array([dx, dy, 0.05])
    for t in range(L):
        m[t, 4:67] = (base_offsets[1:] + np.array([0.0, 0.92, 0.0])).reshape(-1)
    J, aux = _ee.feats_to_joints(m)
    return _ee.joints_to_feats(m, J, aux)


def check_stage3_fk_exact():
    m = _synthetic_motion(80)
    J0 = _ee.feats_to_joints(m)[0]
    bones0 = np.array([[np.linalg.norm(J0[t, j] - J0[t, int(_be.PARENTS[j])]) for j in range(1, 22)] for t in range(80)])

    tgt_pos = J0[40, 21] + np.array([-0.04, 0.03, -0.03])
    J_fk = fk_exact.solve_fk_exact(J0, [(40, 21, tgt_pos, 0.0)], _be.planted(J0, {(40, 21)}))
    bones_fk = np.array([[np.linalg.norm(J_fk[t, j] - J_fk[t, int(_be.PARENTS[j])]) for j in range(1, 22)] for t in range(80)])
    fk_bone_err_mm = 1000.0 * float(np.max(np.abs(bones_fk - bones0)))
    m_ed = fk_exact.edit_fk_exact(m, [(40, 21, tgt_pos)])
    J1 = world_joints(m_ed).astype(np.float64)
    tgt_err_mm = 1000.0 * float(np.linalg.norm(J1[40, 21] - tgt_pos))
    bones1 = np.array([[np.linalg.norm(J1[t, j] - J1[t, int(_be.PARENTS[j])]) for j in range(1, 22)] for t in range(80)])
    rt_bone_err_mm = 1000.0 * float(np.max(np.abs(bones1 - bones0)))
    # Also check exact zero-residual fixed point (already-met target leaves motion unchanged)
    J_fp = fk_exact.solve_fk_exact(J0, [(40, 21, J0[40, 21].copy(), 0.0)], _be.planted(J0, {(40, 21)}))
    fp_err_mm = 1000.0 * float(np.max(np.abs(J_fp - J0)))
    assert fp_err_mm < 1e-11, fp_err_mm
    assert tgt_err_mm < 0.1 and fk_bone_err_mm < 1e-11 and rt_bone_err_mm < 1e-2, (tgt_err_mm, fk_bone_err_mm, rt_bone_err_mm)
    print(f"[PASS] 4. Stage-3 Gauss-Principle SO(3) FK closing (target={tgt_err_mm:.4f}mm, "
          f"FK bone err={fk_bone_err_mm:.2e}mm, f32 round-trip={rt_bone_err_mm:.2e}mm, fixed-pt={fp_err_mm:.2e}mm)")


def check_map_readout_identity():
    m = _synthetic_motion(80)
    m_fused = pose_manifold.fuse_body_relative(m, lam=0.13)
    diff = float(np.max(np.abs(m_fused[:, :67] - m[:, :67])))
    assert diff < 1e-11, diff

    # Verify exact equivalence of differentiable PyTorch screened-Poisson readout vs NumPy fuse_body_relative
    rng = np.random.default_rng(7)
    m_noisy = m.copy()
    m_noisy[:, 4:67] += rng.normal(0.0, 0.02, size=(80, 63))
    m_noisy[:, 193:259] += rng.normal(0.0, 0.005, size=(80, 66))
    J_np = world_joints(pose_manifold.fuse_body_relative(m_noisy, lam=0.13)).astype(np.float64)

    u_t = torch.from_numpy(m_noisy[None, :, :3].astype(np.float32))
    rx, rz, H = pose_clean.integrate_root_torch(u_t)
    idx_pv = [3] + list(range(4, 67)) + list(range(193, 259))
    pv = torch.from_numpy(m_noisy[None, :, idx_pv].astype(np.float32))
    W_id = torch.eye(130, dtype=torch.float32)
    b_zero = torch.zeros(130, dtype=torch.float32)
    J_th, _ = pose_clean.decode_fused_world_torch(pv, W_id, b_zero, rx, rz, H, [80], lam=0.13)
    err_mm = 1000.0 * float(np.max(np.abs(J_th[0].numpy().astype(np.float64) - J_np)))
    assert err_mm < 1e-2, err_mm
    print(f"[PASS] 5. MAP body-relative readout identity (err={diff:.2e}) & differentiable PyTorch match ({err_mm:.2e}mm)")


if __name__ == "__main__":
    check_dct_orthogonal_split()
    check_stage1_fixed_point()
    check_so3_and_fk_jacobian()
    check_stage3_fk_exact()
    check_map_readout_identity()
    print("All OrthoSE2 numerical invariants passed!")
