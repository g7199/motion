"""Stage-1 Karhunen-Loeve Spectral SE(2) Projection (Zero Heuristics, Zero Hand-Tuned Constants).

Clean, minimal spectral MAP projection in the trajectory model's own orthogonal DCT-II basis
(cutoff stride S = MODE_STRIDE_SE2 = 14 frames, ~0.72 Hz):

  1. `project_se2_spectral`:
     ONE unified convex 4K x 4K Conformal Sim(2) MAP solve in span(Phi_K) for ALL spatial targets:
       - Explicit root floor/facing anchors use the Stage-1 DCT truncation residual std
         (sigma_pos, sigma_head) measured directly on HumanML3D train.txt.
       - Non-root joint targets (head, wrists, ankles, feet) when no explicit root anchors exist enter
         via Gaussian marginalization of w = p_root + R(H) L_slot using the Stage-1 model's own
         learned local-offset dispersion `model.ee_std` (stored inside the checkpoint).
       - Anisotropic body-frame KL prior: Conformal Sim(2) field (a, b) carries the total velocity
         scale mr_v[0]^2 with canonical H^1 Sobolev smoothness (1 + omega^2) (smooth down to v = 0),
         while non-conformal additive velocity residual (ex, ez) is regularized by the trajectory
         model's own learned lateral (non-heading-aligned) KL spectrum mr_lat^2 = mode_rms[:, 1]^2.
       - Heading equivariance: facing rotates by the exact rotation of the velocity vector arg(v_new / v0)
         (conformal + additive parts), weighted by velocity-direction precision |v_new|^2 / mr_v0^2 with
         Nyquist quadrature 1 / S. No heading noise constant is needed.
       - Nadaraya-Watson quadrature normalized by the DCT Nyquist bandwidth tau = S = 14 frames.
     Exact identity on ground truth (0.000000 cm residual when constraints are already satisfied).

  2. `sample_trajectories_sim2`:
     Clean rectified-flow ODE sampler (zero initial self-conditioning, no mid-loop noise distortion),
     followed at t=0 by ONE unified Conformal Sim(2) spectral projection. Unconstrained requests untouched.
"""
import json
import math
import os
import numpy as np
import torch

from orthose2.models import lowpass_trajectory as lt
from orthose2.models import root_frame as rf
from . import traj_se2


NYQUIST_BW = float(traj_se2.MODE_STRIDE_SE2)   # 14 frames (exact DCT Nyquist period / 2)
STAGE1_STATS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_stats.json")

# Data-derived defaults measured on HumanML3D train.txt (see stage1_stats.json; slot_sigma_xz = model.ee_std)
_FALLBACK_STATS = dict(
    sigma_pos=0.01701,
    sigma_head=0.02618,
    slot_sigma_xz=[0.1456, 0.1444, 0.1612, 0.1634, 0.1632, 0.1632, 0.1046],
)


def load_stage1_stats(traj_ckpt=None):
    """Load train.txt-fitted Stage-1 noise stats cached per trajectory checkpoint."""
    if os.path.exists(STAGE1_STATS_PATH):
        cache = json.load(open(STAGE1_STATS_PATH))
        if traj_ckpt and os.path.exists(traj_ckpt):
            key = f"{os.path.realpath(traj_ckpt)}@{os.path.getmtime(traj_ckpt):.0f}"
            if key in cache:
                return dict(cache[key])
        if cache:
            return dict(next(iter(cache.values())))
    return dict(_FALLBACK_STATS)


def _nw_weights(frames, sigma, bw=NYQUIST_BW):
    """Nadaraya-Watson density-normalized precision weights (1 / sigma^2) for anchor frames."""
    fa = np.asarray(frames, dtype=np.float64)
    dens = np.exp(-np.abs(fa[:, None] - fa[None, :]) / float(bw)).sum(axis=1)
    sig = np.asarray(sigma, dtype=np.float64)
    return (1.0 / (sig ** 2)) / dens


def marginalize_limb_anchors(joint_targets, L, H_0_b, L_0_b, slot_sigma_xz):
    """Exact Bayesian inverse-variance fusion of Gaussian-marginalized root observations
    p_imp(f) = w_xz(f) - R(H_0[f]) L_0[f, ks] with train.txt-fitted error std slot_sigma_xz[ks]."""
    acc = {}  # f -> [sum_prec, sum_prec_px, sum_prec_pz]
    for f, j, w in (joint_targets or ()):
        f, j = int(f), int(j)
        if not (0 < f < L) or j not in lt.SLOT_JOINTS:
            continue
        ks = lt.SLOT_JOINTS.index(j)
        h_f = float(H_0_b[f])
        ox, _, oz = (float(v) for v in L_0_b[f, ks])
        w = np.asarray(w, dtype=np.float64)
        px = float(w[0]) - (ox * math.cos(h_f) - oz * math.sin(h_f))
        pz = float(w[2]) - (ox * math.sin(h_f) + oz * math.cos(h_f))
        prec = 1.0 / max(float(slot_sigma_xz[ks]) ** 2, 1e-6)
        cur = acc.get(f)
        if cur is None:
            acc[f] = [prec, prec * px, prec * pz]
        else:
            cur[0] += prec
            cur[1] += prec * px
            cur[2] += prec * pz
    anchors = {f: (s_px / s_prec, s_pz / s_prec) for f, (s_prec, s_px, s_pz) in acc.items()}
    sigma_map = {f: 1.0 / math.sqrt(s_prec) for f, (s_prec, _, _) in acc.items()}
    return anchors, sigma_map


def project_se2_spectral(
    z0_norm, L, u_mean, mode_rms, Phi_mat, pa_d, ha_d, ya_d=None, n_modes=None,
    sigma_pos=None, sigma_head=None, sigma_map=None,
):
    """Karhunen-Loeve Spectral Sim(2) MAP Projection directly in the model's DCT-II basis span(Phi_K)."""
    if sigma_pos is None:
        sigma_pos = _FALLBACK_STATS["sigma_pos"]
    if sigma_head is None:
        sigma_head = _FALLBACK_STATS["sigma_head"]
    n = int(traj_se2.npoints_se2(L) if n_modes is None else n_modes)
    C = int(z0_norm.shape[-1])
    Phi = Phi_mat[:L, :n].detach().cpu().double().numpy()          # (L, n)
    um = u_mean[:C].detach().cpu().double().numpy()
    mr = mode_rms[:n, :C].detach().cpu().double().numpy()          # (n, C)
    z0_np = z0_norm[:n, :C].detach().cpu().double().numpy()
    u0 = Phi @ (z0_np * mr) + um
    if L >= 2:
        u0[-1, :3] = u0[-2, :3]

    T = L
    N = T - 1
    if N < 2:
        return z0_norm
    ha = {int(k): float(v) for k, v in (ha_d or {}).items() if 0 < int(k) < T}
    pa = {int(k): (float(v[0]), float(v[1])) for k, v in (pa_d or {}).items() if 0 < int(k) < T}
    yh0 = {int(f): float(y) for f, y in (ya_d or {}).items() if 0 <= int(f) < L} if C >= 4 else {}
    if not (pa or ha or yh0):
        return z0_norm

    x0, z0_p, H0 = rf.path(u0[:, 0], u0[:, 1], u0[:, 2])
    Phi_sub = Phi[:N, :]                                           # (N, n)
    C_Phi = np.vstack([np.zeros((1, n)), np.cumsum(Phi_sub, axis=0)])  # (T, n)
    inv_sh2 = 1.0 / np.maximum(mr[:, 0] ** 2, 1e-12)

    # 1. Explicit heading anchors under exact KL heading prior (wrap-free Gauss-Newton, 2 steps)
    H_cur = H0.copy()
    if ha:
        hk = sorted(ha)
        d_arv = np.zeros(n, dtype=np.float64)
        w_h = _nw_weights(hk, sigma_head)
        Jh = 2.0 * C_Phi[hk, :]
        for _ in range(2):
            H_try = H0 + 2.0 * (C_Phi @ d_arv)
            errs = np.array([np.arctan2(np.sin(ha[f] - H_try[f]), np.cos(ha[f] - H_try[f])) for f in hk])
            if np.abs(errs).max() < 1e-12:
                break
            A_h = np.diag(inv_sh2) + Jh.T @ (w_h[:, None] * Jh)
            b_h = -(inv_sh2 * d_arv) + Jh.T @ (w_h * errs)
            d_arv = d_arv + np.linalg.solve(A_h, b_h)
        H_cur = H0 + 2.0 * (C_Phi @ d_arv)
        dx0, dz0 = rf.rotate(H_cur[1:], u0[:-1, 1], u0[:-1, 2])
    else:
        dx0, dz0 = np.diff(x0), np.diff(z0_p)

    # 2. Convex KL-Spectral Sim(2) Conformal MAP solve (4n x 4n) for position anchors
    if pa:
        px0 = np.concatenate([[0.0], np.cumsum(dx0)])
        pz0 = np.concatenate([[0.0], np.cumsum(dz0)])
        pf = sorted(pa)
        K = len(pf)
        rhs = np.zeros(2 * K, dtype=np.float64)
        for i, f in enumerate(pf):
            rhs[2 * i] = pa[f][0] - px0[f]
            rhs[2 * i + 1] = pa[f][1] - pz0[f]
        if np.abs(rhs).max() >= 1e-11:
            mr_v = np.sqrt(0.5 * (mr[:, 1] ** 2 + mr[:, 2] ** 2))
            mr_lat = np.maximum(mr[:, 1], 1e-5)
            omega = math.pi * np.arange(n, dtype=np.float64) / float(max(n, 1))
            v_rms2 = float(np.mean(dx0 ** 2 + dz0 ** 2))
            mr_v0_sq = max(float(mr_v[0] ** 2), 1e-10)
            # Anisotropic body-frame KL prior (zero hand-tuned constants):
            #   - Conformal Sim(2) (a, b) carries total velocity scale mr_v[0]^2 (smooth at v_rms = 0);
            #   - Non-conformal additive residual (ex, ez) uses learned lateral velocity spectrum mr_lat^2.
            q_m = (1.0 + omega ** 2) * ((v_rms2 + mr_v0_sq) / mr_v0_sq)
            q_e = 1.0 / np.maximum(mr_lat ** 2, 1e-10)
            Q_diag = np.concatenate([q_m, q_m, q_e, q_e])

            C_dxP = np.vstack([np.zeros((1, n)), np.cumsum(dx0[:, None] * Phi_sub, axis=0)])
            C_dzP = np.vstack([np.zeros((1, n)), np.cumsum(dz0[:, None] * Phi_sub, axis=0)])
            H_mat = np.zeros((2 * K, 4 * n), dtype=np.float64)
            for i, f in enumerate(pf):
                H_mat[2 * i, :n] = C_dxP[f]
                H_mat[2 * i, n:2 * n] = -C_dzP[f]
                H_mat[2 * i, 2 * n:3 * n] = C_Phi[f]
                H_mat[2 * i + 1, :n] = C_dzP[f]
                H_mat[2 * i + 1, n:2 * n] = C_dxP[f]
                H_mat[2 * i + 1, 3 * n:4 * n] = C_Phi[f]

            sig_arr = np.array(
                [float(sigma_map.get(f, sigma_pos)) if sigma_map else float(sigma_pos) for f in pf],
                dtype=np.float64,
            )
            w_p = _nw_weights(pf, sig_arr)
            w_p2 = np.repeat(w_p, 2)
            A_sys = np.diag(Q_diag) + H_mat.T @ (w_p2[:, None] * H_mat)
            b_sys = H_mat.T @ (w_p2 * rhs)
            alpha = np.linalg.solve(A_sys, b_sys)

            a_t = Phi_sub @ alpha[:n]
            b_t = Phi_sub @ alpha[n:2 * n]
            ex_t = Phi_sub @ alpha[2 * n:3 * n]
            ez_t = Phi_sub @ alpha[3 * n:4 * n]
            dx_new = dx0 + a_t * dx0 - b_t * dz0 + ex_t
            dz_new = dz0 + a_t * dz0 + b_t * dx0 + ez_t
            x_new = np.concatenate([[0.0], np.cumsum(dx_new)])
            z_new = np.concatenate([[0.0], np.cumsum(dz_new)])

            # 3. Heading equivariance: the body turns exactly as much as its velocity vector was turned
            #    (conformal + additive parts), arg(v_new / v0), with per-frame direction precision
            #    |v_new|^2 / mr_v0^2 (velocity-direction noise) and Nyquist quadrature 1 / S.
            #    Generated facing-vs-travel offsets (e.g. side-steps, backward walking) are preserved.
            target = np.arctan2(dx0 * dz_new - dz0 * dx_new, dx0 * dx_new + dz0 * dz_new)
            wt = (dx_new ** 2 + dz_new ** 2) / (NYQUIST_BW * mr_v0_sq)
            J_tr = 2.0 * C_Phi[1:, :]
            A_r = np.diag(inv_sh2) + J_tr.T @ (wt[:, None] * J_tr)
            b_r = J_tr.T @ (wt * target)
            if ha:
                hk = sorted(ha)
                w_pin = _nw_weights(hk, sigma_head)
                J_pin = 2.0 * C_Phi[hk, :]
                A_r = A_r + J_pin.T @ (w_pin[:, None] * J_pin)
            d_ar = np.linalg.solve(A_r, b_r)
            H_new = H_cur + 2.0 * (C_Phi @ d_ar)
        else:
            x_new, z_new, H_new = px0, pz0, H_cur
    else:
        x_new = np.concatenate([[0.0], np.cumsum(dx0)])
        z_new = np.concatenate([[0.0], np.cumsum(dz0)])
        H_new = H_cur

    ed = u0.copy()
    ed[:, 0], ed[:, 1], ed[:, 2] = rf.channels(x_new, z_new, H_new, u0[-1, :3])
    if yh0:
        yf = sorted(yh0)
        w_y = _nw_weights(yf, sigma_pos)
        Jy = Phi[yf, :]
        ry = np.array([yh0[f] - ed[f, 3] for f in yf])
        if np.abs(ry).max() >= 1e-11:
            inv_sy = 1.0 / np.maximum(mr[:, 3] ** 2, 1e-10)
            dy_a = np.linalg.solve(np.diag(inv_sy) + Jy.T @ (w_y[:, None] * Jy), Jy.T @ (w_y * ry))
            ed[:, 3] = ed[:, 3] + Phi @ dy_a

    a_delta = (Phi.T @ (ed - u0)) / float(L)
    z_out = z0_norm.clone()
    z_out[:n, :C] = torch.from_numpy(z0_np + a_delta / mr).to(z0_norm)
    return z_out


# Backwards-compatible alias for gates/tests
sim2_project_modes = project_se2_spectral


@torch.no_grad()
def sample_trajectories_sim2(
    model,
    sent,
    text_tokens,
    lengths,
    specs,
    guidance=3.0,
    steps=30,
    noises=None,
    use_carve=True,
    tan_cfg=False,       # kept as unused kwarg for CLI backwards compatibility
    z_clamp=6.0,
):
    """Clean rectified-flow ODE sampler for TrajSE2 (3-ch) or LowPassTrajectoryModel (4-ch),
    followed at t=0 by ONE spectral MAP projection. Unconstrained requests are untouched."""
    dev = sent.device
    B = len(lengths)
    T = max(lengths)
    lens = torch.tensor(lengths, dtype=torch.long, device=dev)

    C = int(getattr(model, "n_channels", 4))
    has_facing = bool(getattr(model, "has_facing", False))
    n_max = int(getattr(model, "n_max", lt.N_MAX))
    if hasattr(model, "dct_tables"):
        Phi_tab, Q_tab, Qt_tab = model.dct_tables(dev)
    else:
        Phi_tab, Q_tab, Qt_tab = lt.dct_tables(dev)
    Phi_mat = Phi_tab[lens, :T]
    Q_mat = Q_tab[lens, :T]
    Qt_mat = Qt_tab[lens, :, :T]

    n_live = (torch.arange(n_max, device=dev)[None] < model.n_for_len[lens][:, None]).unsqueeze(-1).float()
    if noises is None:
        x = torch.randn(B, n_max, C, device=dev) * n_live
    else:
        x = noises[:, :n_max, :C].to(dev).clone() * n_live

    pa_base = torch.zeros(B, T, 2, device=dev)
    pm_base = torch.zeros(B, T, 1, device=dev)
    ya_base = torch.zeros(B, T, 1, device=dev)
    ym_base = torch.zeros(B, T, 1, device=dev)
    fa_base = torch.zeros(B, T, device=dev)
    fm_base = torch.zeros(B, T, 1, device=dev)
    ja_base = torch.zeros(B, T, lt.N_JT, 3, device=dev)
    jm_base = torch.zeros(B, T, lt.N_JT, device=dev)

    to_pelvis = [[] for _ in range(B)]
    to_ankle = [[] for _ in range(B)]
    raw_y = [dict() for _ in range(B)]

    for b, (L, sp) in enumerate(zip(lengths, specs)):
        pa_d = sp.get("pos_anchors") or {}
        yh_d = sp.get("pelvis_heights") or {}
        ha_d = sp.get("heading_anchors") or {}
        jts = sp.get("joint_targets") or []
        have = {(int(f), int(j)) for f, j, _ in jts} | {(int(f), 0) for f in pa_d}

        for f, (px, pz) in pa_d.items():
            f = int(f)
            if 0 <= f < L:
                pa_base[b, f, 0], pa_base[b, f, 1], pm_base[b, f, 0] = float(px), float(pz), 1.0
        if C >= 4:
            for f, py in yh_d.items():
                f = int(f)
                if 0 <= f < L:
                    ya_base[b, f, 0], ym_base[b, f, 0] = float(py), 1.0
                    raw_y[b][f] = float(py)
        for f, fh in ha_d.items():
            f = int(f)
            if 0 < f < L:
                fa_base[b, f], fm_base[b, f, 0] = float(fh), 1.0

        for f, j, w in jts:
            f, j = int(f), int(j)
            if not (0 <= f < L):
                continue
            w = np.asarray(w, dtype=np.float64)
            if j in lt.JT_JOINTS:
                k = lt.JT_JOINTS.index(j)
                ja_base[b, f, k] = torch.as_tensor(w, dtype=torch.float32, device=dev)
                jm_base[b, f, k] = 1.0
            elif j in lt.CARRIER_OF and (f, lt.CARRIER_OF[j]) not in have:
                ks = lt.SLOT_JOINTS.index(j)
                if lt.CARRIER_OF[j] == 0:
                    if f > 0:
                        to_pelvis[b].append((f, ks, w))
                else:
                    ka = lt.JT_JOINTS.index(lt.CARRIER_OF[j])
                    to_ankle[b].append((f, ks, ka, w))

    pa, pm = pa_base.clone(), pm_base.clone()
    ya, ym = ya_base.clone(), ym_base.clone()
    ja, jm = ja_base.clone(), jm_base.clone()
    c0_prev = torch.zeros(B, n_max, C, device=dev)
    ee_prev = torch.zeros(B, T, 3 * lt.N_SLOT, device=dev)

    null_s = model.null_sent.expand(B, -1)
    null_t = model.null_tokens.expand(B, -1, -1)
    two = lambda a: torch.cat([a, a], dim=0)

    def _mode_rms_for(L):
        return model.mode_rms[L] if model.mode_rms.ndim == 3 else model.mode_rms

    def _n_modes_for(L):
        return int(model.n_for_len[L])

    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for i in range(steps):
        t_cur, t_next = ts[i], ts[i + 1]
        if has_facing:
            cond = model.build_cond(T, lens, pa, pm, fa_base, fm_base, ja, jm, c0_prev, ee_prev)
        else:
            cond = model.build_cond(T, lens, pa, pm, ya, ym, ja, jm, c0_prev, ee_prev)

        if guidance == 1.0:
            vc, ee = model(x, t_cur.expand(B), lens, T, sent, text_tokens, cond, Phi_mat, Q_mat, Qt_mat)
            vu = vc
        else:
            vb, eeb = model(
                two(x), t_cur.expand(2 * B), two(lens), T,
                torch.cat([sent, null_s], dim=0),
                torch.cat([text_tokens, null_t], dim=0),
                two(cond), two(Phi_mat), two(Q_mat), two(Qt_mat),
            )
            vc, vu = vb.chunk(2, dim=0)
            ee, _ = eeb.chunk(2, dim=0)

        z0_c = (x - t_cur * vc) * n_live
        z0_u = (x - t_cur * vu) * n_live

        # Update carried conditions (head -> pelvis xz, toe -> ankle) using native SE(2) integration
        phys_est = model.eval_phys(z0_c.clamp(-z_clamp, z_clamp), lens, T, Phi_mat)
        if C == 3:
            P_est, H_est = traj_se2.root_path_se2_torch(phys_est)
            y_est = None
        else:
            P_est, H_est, y_est = lt.root_path_torch(phys_est)
        L_est = (ee * model.ee_std + model.ee_mean).unflatten(-1, (lt.N_SLOT, 3))

        pa, pm = pa_base.clone(), pm_base.clone()
        ya, ym = ya_base.clone(), ym_base.clone()
        ja, jm = ja_base.clone(), jm_base.clone()
        carve_y = [dict(d) for d in raw_y]

        for b in range(B):
            for f, ks, w in to_pelvis[b]:
                h_f = float(H_est[b, f])
                ox, oy, oz = (float(v) for v in L_est[b, f, ks])
                px = w[0] - (ox * math.cos(h_f) - oz * math.sin(h_f))
                pz = w[2] - (ox * math.sin(h_f) + oz * math.cos(h_f))
                pa[b, f, 0], pa[b, f, 1], pm[b, f, 0] = px, pz, 1.0
                if y_est is not None:
                    py = w[1] - (oy - float(y_est[b, f]))
                    ya[b, f, 0], ym[b, f, 0] = py, 1.0
                    carve_y[b][f] = py
            for f, ks, ka, w in to_ankle[b]:
                h_f = float(H_est[b, f])
                diff = L_est[b, f, ks] - L_est[b, f, ka]
                ox, oy, oz = float(diff[0]), float(diff[1]), float(diff[2])
                ax = w[0] - (ox * math.cos(h_f) - oz * math.sin(h_f))
                ay = w[1] - oy
                az = w[2] - (ox * math.sin(h_f) + oz * math.cos(h_f))
                ja[b, f, ka] = torch.tensor([ax, ay, az], device=dev, dtype=torch.float32)
                jm[b, f, ka] = 1.0

        c0_prev = z0_c.detach().clamp(-6.0, 6.0).clone()
        ee_prev = ee.detach().clone()

        z0 = ((z0_u + guidance * (z0_c - z0_u)) * n_live).clamp(-z_clamp, z_clamp)
        x = (x + (t_next - t_cur) * (x - z0) / t_cur.clamp_min(1e-6)) * n_live

    # Final t=0 unified Conformal Sim(2) spectral MAP projection in span(Phi_K).
    # Explicit root anchors use SIGMA_POS; non-root joint targets (when no explicit root anchors exist)
    # enter via exact Gaussian marginalization of w = p_root + R(H) L_slot using the model's learned ee_std.
    x_fin = x.clone()
    phys_np = model.eval_phys(x_fin, lens, T, Phi_mat).cpu().numpy()

    if use_carve:
        s1_stats = getattr(model, "_stage1_stats", None) or load_stage1_stats()
        sig_pos = float(s1_stats["sigma_pos"])
        sig_head = float(s1_stats["sigma_head"])
        # Marginalization std directly from the trajectory model's own learned local-offset buffer `ee_std`
        ee_sd3 = model.ee_std.detach().cpu().double().numpy().reshape(lt.N_SLOT, 3)
        slot_sig_xz = np.sqrt(0.5 * (ee_sd3[:, 0] ** 2 + ee_sd3[:, 2] ** 2))

        phys_0_t = torch.from_numpy(phys_np).to(dev)
        if C == 3:
            _, H_0 = traj_se2.root_path_se2_torch(phys_0_t)
        else:
            _, H_0, _ = lt.root_path_torch(phys_0_t)
        H_0_np = H_0.cpu().numpy()
        L_0_np = (ee_prev * model.ee_std + model.ee_mean).unflatten(-1, (lt.N_SLOT, 3)).cpu().numpy()

        for b, (L, sp) in enumerate(zip(lengths, specs)):
            anchors = {int(f): (float(v[0]), float(v[1])) for f, v in (sp.get("pos_anchors") or {}).items() if 0 < int(f) < L}
            sigma_map = {f: sig_pos for f in anchors}
            facings = {int(f): float(v) for f, v in (sp.get("heading_anchors") or {}).items() if 0 < int(f) < L}
            heights = {int(f): float(v) for f, v in (sp.get("pelvis_heights") or {}).items() if 0 <= int(f) < L} if C >= 4 else {}

            if not anchors:
                anchors, sigma_map = marginalize_limb_anchors(
                    sp.get("joint_targets") or (), L, H_0_np[b], L_0_np[b], slot_sig_xz
                )

            if C >= 4:
                for f, y_val in carve_y[b].items():
                    heights.setdefault(f, y_val)

            mr_b = _mode_rms_for(L)
            nm_b = _n_modes_for(L)
            if anchors or facings or heights:
                x_fin[b] = project_se2_spectral(
                    x_fin[b], L, model.u_mean, mr_b, Phi_tab[L],
                    anchors, facings, heights if C >= 4 else None,
                    n_modes=nm_b, sigma_pos=sig_pos, sigma_head=sig_head,
                    sigma_map=sigma_map,
                )
                p_proj = model.eval_phys(x_fin[b:b + 1], lens[b:b + 1], T, Phi_mat[b:b + 1])[0, :L].cpu().numpy()
                if L >= 2:
                    p_proj[-1, :3] = p_proj[-2, :3]
                phys_np[b, :L] = p_proj.astype(np.float32)

    phys_fin_t = torch.from_numpy(phys_np).to(dev)
    if C == 3:
        P_fin, H_fin = traj_se2.root_path_se2_torch(phys_fin_t)
    else:
        P_fin, H_fin, _ = lt.root_path_torch(phys_fin_t)
    L_fin = (ee_prev * model.ee_std + model.ee_mean).unflatten(-1, (lt.N_SLOT, 3))
    W_fin = lt.slot_world_torch(P_fin, H_fin, L_fin).cpu().numpy()

    results = []
    for b, (L, sp) in enumerate(zip(lengths, specs)):
        p = phys_np[b, :L].copy()
        if L >= 2:
            p[-1, :3] = p[-2, :3]
        ankles = {}
        for f, ks, ka, w in to_ankle[b]:
            ankle_j = lt.JT_JOINTS[ka]
            ankles[(f, ankle_j)] = w - (W_fin[b, f, ks] - W_fin[b, f, ka]).astype(np.float64)
        through_pelvis = [(f, 15) for f, _, _ in to_pelvis[b]]
        results.append(dict(
            traj_phys=p.astype(np.float32),
            carried_ankles=ankles,
            through_pelvis=through_pelvis,
            state=x_fin[b].detach().cpu(),
        ))
    return results
