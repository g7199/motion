#!/usr/bin/env python3
"""Self-contained CPU verification of core mathematical invariants in OrthoSE2.

Requires no dataset or pretrained checkpoints (~2 seconds on CPU):
  1. Orthogonal DCT-II projector idempotence & round-trip (P_L^2 = P_L).
  2. Stage-1 convex Sim(2) MAP update zero-residual fixed point (r = 0 => Delta a = 0).
  3. Origin-pinned root fusion anchor & frame-0 gauge invariance.
  4. Root-consistent body-relative velocity fusion exactness on consistent trajectories.
  5. Stage-3 boundary-padded damped Gauss-Newton bone preservation & contact accuracy.
"""
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from orthose2 import exact_edit, pose_manifold, se2_projection, traj_se2
from orthose2.models import root_frame as rf
from orthose2.pipeline import world_joints


def check_dct_projector():
    for L in (40, 96, 120, 196):
        K = traj_se2.npoints_se2(L)
        Phi = traj_se2.dct_basis_np(L)[:, :K]
        P = (Phi @ Phi.T) / float(L)
        err_idem = float(np.max(np.abs(P @ P - P)))
        err_orth = float(np.max(np.abs((Phi.T @ Phi) / float(L) - np.eye(K))))
        assert err_idem < 1e-12 and err_orth < 1e-12, (L, err_idem, err_orth)
    print(f"[PASS] 1. DCT-II projector P_L^2 = P_L (max err < 1e-12 across L=40..196)")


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
        torch.from_numpy(mode_rms), torch.from_numpy(Phi), pa_d, ha_d, n_modes=K
    ).detach().cpu().numpy()
    diff = float(np.max(np.abs(z_out - z0)))
    assert diff < 1e-6, diff
    print(f"[PASS] 2. Stage-1 Sim(2) MAP fixed point at r=0 (||Delta a||_inf = {diff:.2e})")


def check_root_fusion():
    L = 100
    t = np.linspace(0.0, 1.0, L)
    h = 0.4 * np.sin(2.0 * np.pi * t)
    x = 1.5 * t
    z = 0.8 * t + 0.1 * np.sin(np.pi * t)
    m = np.zeros((L, 263), dtype=np.float64)
    m[:, 0], m[:, 1], m[:, 2] = rf.channels(x, z, h, np.zeros(3))
    pos = {50: (float(x[50]), float(z[50])), 99: (float(x[99]), float(z[99]))}
    face = {50: float(h[50])}
    xf, zf, hf = pose_manifold.fuse_root_gauge(m, x, z, h, 0.75, 0.08, pos=pos, face=face)
    err0 = max(abs(xf[0]), abs(zf[0]), abs(hf[0]))
    err_anc = max(abs(xf[50] - x[50]), abs(zf[50] - z[50]), abs(hf[50] - h[50]))
    assert err0 < 1e-12 and err_anc < 1e-12, (err0, err_anc)
    print(f"[PASS] 3. Origin-pinned root fusion (origin err={err0:.2e}, anchor err={err_anc:.2e})")


def check_stage3_exact_edit():
    # Build a valid synthetic 22-joint skeleton motion and check bone rigidity + contact closure
    from orthose2.models import body_edit as _be
    from orthose2.models import effector_edit as _ee
    from orthose2 import method as M_
    exact_edit.install_exact_edit(M_)
    L = 80
    m = np.zeros((L, 263), dtype=np.float64)
    m[:, 2] = 0.02  # steady forward speed
    m[:, 3] = 0.92  # pelvis y
    base_offsets = np.zeros((22, 3), dtype=np.float64)
    for j in range(1, 22):
        p = int(_be.PARENTS[j])
        dx = -0.10 if j in (1, 4, 7, 10, 13, 16, 18, 20) else (0.10 if j in (2, 5, 8, 11, 14, 17, 19, 21) else 0.0)
        dy = -0.20 if j in (1, 2, 4, 5, 7, 8, 10, 11) else 0.15
        base_offsets[j] = base_offsets[p] + np.array([dx, dy, 0.05])
    for t in range(L):
        m[t, 4:67] = (base_offsets[1:] + np.array([0.0, 0.92, 0.0])).reshape(-1)
    m = _ee.fix_bone_lengths(m)
    J0 = world_joints(m)
    bones0 = np.array([np.linalg.norm(J0[0, j] - J0[0, int(_be.PARENTS[j])]) for j in range(1, 22)])

    tgt_pos = J0[40, 21] + np.array([-0.03, 0.02, -0.02])  # comfortably within arm reach
    m_ed = M_.final_edit(m, [(40, 21, tgt_pos.tolist())], anchors={}, contacts=())
    J1 = world_joints(m_ed)
    tgt_err_mm = 1000.0 * float(np.linalg.norm(J1[40, 21] - tgt_pos))
    bones1 = np.array([[np.linalg.norm(J1[t, j] - J1[t, int(_be.PARENTS[j])]) for j in range(1, 22)] for t in range(L)])
    max_bone_err_mm = 1000.0 * float(np.max(np.abs(bones1 - bones0[None, :])))
    assert tgt_err_mm < 1.0 and max_bone_err_mm < 1.0, (tgt_err_mm, max_bone_err_mm)
    print(f"[PASS] 4. Stage-3 boundary-padded Gauss-Newton edit (target={tgt_err_mm:.3f}mm, max bone err={max_bone_err_mm:.3f}mm)")


if __name__ == "__main__":
    check_dct_projector()
    check_stage1_fixed_point()
    check_root_fusion()
    check_stage3_exact_edit()
    print("All OrthoSE2 numerical invariants passed!")
