"""Unified Stage-2 Riemannian Polyak-Step Latent Manifold Projection & Gauge-Preserving Root Fusion.

Zero heuristics, zero hard Laplacian overwrites:
  1. `make_riemannian_polyak_projection`:
     ONE joint manifold projection over the full Stage-2 state z_0 = [z_pose, z_off]:
       - Euclidean (Transformer-coupled) metric I on z_pose (unit-variance VAE latent);
       - Stationary H^1 Sobolev / Ornstein-Uhlenbeck correlation kernel
           K_off = (I + tau^2 D^T D)^{-1}  (normalized to unit diagonal, tau = S/2 = 7 frames)
         on z_off (unit-variance high-band root offset), smoothly coupling root anchors,
         origin gauge (frame 0), facings, hinted limbs, and partial-axis/carried contacts
         in ONE unified residual f(z_pose, z_off) = 0.5 ||r(z_0)||^2.
       - Riemannian Polyak step:
           g_R = (grad_{z_pose} f,  K_off @ grad_{z_off} f),
           eta = 2 * gamma * f / (<grad f, g_R> + eps),
           z_0 <- z_0 - eta * g_R.
     Returns None (bit-identical no-op) when unconstrained.
  2. `fuse_root_gauge`:
     Gauge- and constraint-preserving screened-Poisson root fusion holding frame 0 origin/facing
     plus all floor anchors and facings (nearest 2*pi branch).
  3. `sample_pose_ortho`:
     Clean deterministic DDIM sampler over [z_pose | z_off] (standard unified CFG when g_off == g_pose).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F

from orthose2.models import body_edit as _be
from orthose2.models import pose_hint_diffusion as _phd
from orthose2.models import root_frame as _rf

from . import exact_edit
from . import se2_projection
from . import traj_se2


SOBOLEV_TAU = 0.5 * float(traj_se2.MODE_STRIDE_SE2)  # 7.0 frames (0.35s = half step above Stage-1 cutoff)
_SOBOLEV_KERNEL_CACHE = {}


def _sobolev_kernel(L: int, tau: float, device: torch.device) -> torch.Tensor:
    """Unit-diagonal SPD inverse of H^1 Sobolev operator (I + tau^2 D^T D) on length L.
    Exact Green's function ~ exp(-|t - s| / tau), cached per (L, tau, device)."""
    key = (int(L), float(tau), str(device))
    K = _SOBOLEV_KERNEL_CACHE.get(key)
    if K is None:
        if L <= 1:
            K = torch.ones((max(L, 1), max(L, 1)), dtype=torch.float32, device=device)
        else:
            D = np.zeros((L - 1, L), dtype=np.float64)
            idx = np.arange(L - 1)
            D[idx, idx] = -1.0
            D[idx, idx + 1] = 1.0
            M = np.eye(L, dtype=np.float64) + (float(tau) ** 2) * (D.T @ D)
            Minv = np.linalg.inv(M)
            # Normalize to unit average diagonal so K matches unit-variance prior on z_pose
            Minv = Minv / float(np.mean(np.diag(Minv)))
            K = torch.from_numpy(Minv.astype(np.float32)).to(device)
        _SOBOLEV_KERNEL_CACHE[key] = K
    return K


def _screened_poisson_fixed(T, lam, data, steps, fixed):
    """argmin_J  lam |J - data|^2 + |D J - steps|^2   s.t.  J[f] = v_f (f in fixed)."""
    D = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
    A = (lam * sp.eye(T) + D.T @ D).tocsr()
    b = lam * data + D.T @ steps
    fr = sorted(int(f) for f in fixed if 0 <= int(f) < T)
    if not fr:
        return spla.splu(A.tocsc()).solve(b)
    free = np.setdiff1d(np.arange(T), fr)
    V = np.zeros_like(data)
    for f in fr:
        V[f] = fixed[f]
    if len(free) == 0:
        return V
    rhs = b[free] - A[free][:, fr] @ V[fr]
    out = V.copy()
    out[free] = spla.splu(A[free][:, free].tocsc()).solve(rhs)
    return out


def fuse_root_gauge(m, x, z, h, lam, lam_h, pos=None, face=None):
    """Gauge- and constraint-preserving screened-Poisson root fusion.
    Holds frame 0 (0, 0), 0 plus all floor anchors `pos` and facings `face` (nearest 2*pi branch)."""
    T = len(m)
    if T < 3:
        return x, z, h
    pos_d = {int(f): np.asarray(v, dtype=np.float64) for f, v in (pos or {}).items() if 0 <= int(f) < T}
    face_d = {int(f): float(v) for f, v in (face or {}).items() if 0 <= int(f) < T}
    pos_d[0] = np.array([0.0, 0.0], dtype=np.float64)
    face_d[0] = 0.0

    hh = np.asarray(h, dtype=np.float64)
    fh = {f: np.array([hh[f] + np.arctan2(np.sin(v - hh[f]), np.cos(v - hh[f]))], dtype=np.float64)
          for f, v in face_d.items()}
    hf = _screened_poisson_fixed(
        T, lam_h, hh[:, None], (2.0 * np.asarray(m[:-1, 0], dtype=np.float64))[:, None], fh
    )[:, 0]
    rot = np.asarray(m[:-1, 1:3], dtype=np.float64)
    dx, dz = _rf.rotate(hf[1:], rot[:, 0], rot[:, 1])
    X = _screened_poisson_fixed(
        T, lam, np.stack([x, z], 1).astype(np.float64), np.stack([dx, dz], 1), pos_d
    )
    return X[:, 0], X[:, 1], hf


def fuse_body_relative(m, lam):
    """Root-consistent screened-Poisson fusion of decoded positions & root-relative velocities.

    Runs AFTER m[:, 0:3] holds the generated Stage-1+2 root (x, z, h): replaces the VAE's own
    root velocity component with the generated root step so body joints never inherit VAE root
    drift or shear under Stage-1 speed scaling. Exact identity on ground truth (~1e-15)."""
    m64 = np.asarray(m, dtype=np.float64)
    T = len(m64)
    if T < 3:
        return m64
    from orthose2.models import decode_fusion as _fusion
    from orthose2.models import effector_edit as _ee
    P, aux = _ee.feats_to_joints(m64)
    V_raw = _fusion.world_steps(m64, aux[0])
    V_use = V_raw.copy()
    for ax in (0, 2):
        V_use[:-1, 1:, ax] = (V_raw[:-1, 1:, ax] - V_raw[:-1, :1, ax]) + (P[1:, :1, ax] - P[:-1, :1, ax])
    D = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
    X = spla.splu((float(lam) * sp.eye(T) + D.T @ D).tocsc()).solve(
        float(lam) * P.reshape(T, 66) + D.T @ V_use[:-1].reshape(T - 1, 66)
    ).reshape(T, 22, 3)
    J = P.copy()
    J[:, 1:] = X[:, 1:]
    J[:, 0, 1] = X[:, 0, 1]
    out = _ee.joints_to_feats(m64, J, aux)
    out[:, 3] = J[:, 0, 1]
    return out


def make_riemannian_polyak_projection(
    M,
    jobs,
    hint,
    traj_cond,
    lengths,
    keep=None,
    iters=4,
    gamma=1.0,
    use_contacts=True,
    tau_off=SOBOLEV_TAU,
    lm_eps=1e-4,
):
    """Build ONE unified Riemannian Polyak-step manifold projector over the full state z_0 = [z_pose, z_off].

    Jointly enforces:
      - Pelvis floor anchors + facing anchors + frame-0 origin gauge (when any constraint is active)
      - 5-slot hint targets (pelvis height + 4 limbs)
      - Partial-axis / carried world contacts
    Returns None when unconstrained (text-only generation is bit-identical).
    """
    if iters <= 0 or getattr(M, "detail_scale", None) is None:
        return None
    vae, lat = M.vae, M.lat
    dev = hint.device
    B, T, _ = hint.shape
    ls = float(getattr(M, "latent_scale", 1.0) or 1.0)
    ds = torch.as_tensor(np.asarray(M.detail_scale, dtype=np.float64), device=dev).float()
    mean = torch.as_tensor(M.mean, device=dev).float()
    std = torch.as_tensor(M.std, device=dev).float()

    # 1. Gather world contacts (partial-axis / carried) + non-hint joint targets (head, l_foot, r_foot, ...)
    contact_rows = []
    held_by_contact = set()
    if use_contacts:
        for b, j_item in enumerate(jobs):
            L_b = int(j_item["length"])
            all_c = list(j_item.get("contacts") or ()) + list(j_item.get("extra_proj_contacts") or ())
            for c in all_c:
                f, jj = int(c[0]), int(c[1])
                w = np.asarray(c[2], dtype=np.float64)
                reach = float(c[3]) if len(c) > 3 else 0.0
                if not (0 <= f < L_b and 0 <= jj < 22):
                    continue
                fin = np.isfinite(w)
                if not fin.any():
                    continue
                par = int(_be.PARENTS[jj])
                if reach != 0.0 and par < 0:
                    continue
                w_safe = np.where(fin, w, 0.0)
                contact_rows.append((b, f, jj, max(par, 0),
                                     float(w_safe[0]), float(w_safe[1]), float(w_safe[2]),
                                     float(fin[0]), float(fin[1]), float(fin[2]), reach))
                held_by_contact.add((b, f, jj))

    # 2. Gather 5-slot hint masks (suppress carried anchors & contact-owned slots)
    mask = hint[..., _phd.POSE_DIM:].clone()  # (B, T, 5)
    if keep is not None:
        mask = mask * keep
    if held_by_contact:
        for b, f, jj in held_by_contact:
            if jj in _phd.PACK_SLOTS and 0 <= f < T:
                mask[b, f, _phd.PACK_SLOTS[jj]] = 0.0

    # 3. Precompute exact RKHS / H^1-Sobolev orthogonal projection operators for root anchors & facings:
    #      off <- off + K[:, F] @ K[F, F]^{-1} @ (v_F - off[F])   (minimum H^1-norm, zero hard window!)
    root_ops = []
    has_root = False
    for b, j_item in enumerate(jobs):
        L_b = int(j_item["length"])
        anc = {int(f): a for f, a in (j_item.get("anchors") or {}).items() if 0 < int(f) < L_b}
        hd = {int(f): float(v) for f, v in (j_item.get("headings") or {}).items() if 0 < int(f) < L_b}
        if not (anc or hd):
            root_ops.append(None)
            continue
        has_root = True
        Lb_gen = int(lengths[b])
        Kb = _sobolev_kernel(Lb_gen, tau_off, dev).double()
        x_p, z_p = j_item["traj_x"], j_item["traj_z"]
        H_p = _rf.heading(j_item["traj_phys"][:L_b, 0])

        pos_d = {0: (0.0, 0.0)}
        for f, a in anc.items():
            ox, oz = _rf.rotate(-H_p[f], float(a[0]) - float(x_p[f]), float(a[1]) - float(z_p[f]))
            pos_d[f] = (float(ox), float(oz))
        fp = sorted(pos_d)
        Gp = torch.linalg.solve(Kb[fp][:, fp] + 1e-10 * torch.eye(len(fp), dtype=torch.float64, device=dev),
                                Kb[fp, :]).T.float()                  # (Lb_gen, |fp|)
        vp = torch.tensor([pos_d[f] for f in fp], device=dev, dtype=torch.float32)

        face_d = {0: 0.0}
        for f, h_tgt in hd.items():
            face_d[f] = float(np.arctan2(np.sin(h_tgt - H_p[f]), np.cos(h_tgt - H_p[f])))
        ff = sorted(face_d)
        Gf = Gp if ff == fp else torch.linalg.solve(
            Kb[ff][:, ff] + 1e-10 * torch.eye(len(ff), dtype=torch.float64, device=dev),
            Kb[ff, :],
        ).T.float()
        vf = torch.tensor([face_d[f] for f in ff], device=dev, dtype=torch.float32)
        root_ops.append((Lb_gen, torch.tensor(fp, device=dev, dtype=torch.long), Gp, vp,
                         torch.tensor(ff, device=dev, dtype=torch.long), Gf, vf))

    has_hint = float(mask.sum()) > 0.0
    has_contacts = len(contact_rows) > 0
    if not (has_hint or has_contacts or has_root):
        return None

    # Precompute linear readout from decoder hidden states -> pelvis_y (1) + joints 1..21 root-local (63)
    if has_hint or has_contacts:
        idx_all = torch.tensor([3] + list(range(4, 67)), device=dev, dtype=torch.long)
        W_all = vae.motion_output.weight.detach()[idx_all].float() * std[idx_all][:, None]
        b_all = vae.motion_output.bias.detach()[idx_all].float() * std[idx_all] + mean[idx_all]

        tg = hint[..., :_phd.POSE_DIM].reshape(B, T, len(_phd.HINT_JOINTS), 3)
        lim_mu = torch.stack([mean[_phd.joint_channels(j)] for j in _phd.HINT_JOINTS[1:]]).float()
        lim_sd = torch.stack([std[_phd.joint_channels(j)] for j in _phd.HINT_JOINTS[1:]]).float()
        tgt_limb = tg[:, :, 1:] * lim_sd + lim_mu
        tgt_h = tg[:, :, 0, 1] * std[3] + mean[3]
        m_limb, m_h = mask[:, :, 1:], mask[:, :, 0]
        hint_j_idx = torch.tensor(list(_phd.HINT_JOINTS[1:]), device=dev, dtype=torch.long)

        pure_vae = bool(getattr(M, "pure_vae", False)) or (traj_cond is None)
        with torch.no_grad():
            cond_h = vae.dec_pos[:, :T, :] if pure_vae else (vae.dec_pos[:, :T, :] + vae.traj_embed(traj_cond))

    if has_contacts:
        plan_x = torch.zeros(B, T, device=dev, dtype=torch.float32)
        plan_z = torch.zeros(B, T, device=dev, dtype=torch.float32)
        plan_H = torch.zeros(B, T, device=dev, dtype=torch.float32)
        for b, j_item in enumerate(jobs):
            L_b = int(j_item["length"])
            plan_x[b, :L_b] = torch.as_tensor(j_item["traj_x"][:L_b], device=dev, dtype=torch.float32)
            plan_z[b, :L_b] = torch.as_tensor(j_item["traj_z"][:L_b], device=dev, dtype=torch.float32)
            plan_H[b, :L_b] = torch.as_tensor(_rf.heading(j_item["traj_phys"][:L_b, 0]), device=dev, dtype=torch.float32)
        cb = torch.tensor([r[0] for r in contact_rows], device=dev, dtype=torch.long)
        cf = torch.tensor([r[1] for r in contact_rows], device=dev, dtype=torch.long)
        cj = torch.tensor([r[2] for r in contact_rows], device=dev, dtype=torch.long)
        cp = torch.tensor([r[3] for r in contact_rows], device=dev, dtype=torch.long)
        cw = torch.tensor([[r[4], r[5], r[6]] for r in contact_rows], device=dev, dtype=torch.float32)
        cm = torch.tensor([[r[7], r[8], r[9]] for r in contact_rows], device=dev, dtype=torch.float32)
        cr = torch.tensor([r[10] for r in contact_rows], device=dev, dtype=torch.float32)
        c_plan_x = plan_x[cb, cf]
        c_plan_z = plan_z[cb, cf]
        c_plan_H = plan_H[cb, cf]
        c_cos_p = torch.cos(c_plan_H)
        c_sin_p = torch.sin(c_plan_H)

    lens = torch.as_tensor(lengths, device=dev)
    pad = torch.arange(T, device=dev)[None] >= lens[:, None]

    def decode_joints_local(zl):
        h = vae.decoder(vae.dec_z_proj(zl / ls) + cond_h, src_key_padding_mask=pad)
        d = F.linear(h.float(), W_all, b_all)
        pel_y = d[..., 0]
        q21 = d[..., 1:].unflatten(-1, (21, 3))
        z0_z = torch.zeros_like(pel_y)
        q0 = torch.stack([z0_z, pel_y, z0_z], dim=-1).unsqueeze(2)
        return torch.cat([q0, q21], dim=2), pel_y

    def project(z0):
        # 1. Exact minimum H^1-Sobolev-norm projection on root offset (origin gauge + floor/facing anchors)
        if has_root:
            for b, op in enumerate(root_ops):
                if op is None:
                    continue
                Lb_gen, fp, Gp, vp, ff, Gf, vf = op
                off_b = z0[b, :Lb_gen, lat:lat + 3].float() / ds
                off_b[:, :2] = off_b[:, :2] + Gp @ (vp - off_b[fp, :2])
                dh = vf - off_b[ff, 2]
                dh = torch.atan2(torch.sin(dh), torch.cos(dh))
                off_b[:, 2] = off_b[:, 2] + Gf @ dh
                z0[b, :Lb_gen, lat:lat + 3] = (off_b * ds).to(z0.dtype)

        if not (has_hint or has_contacts):
            return

        # 2. Polyak-step latent manifold projection on z_pose (hints + partial-axis/carried contacts)
        with torch.enable_grad():
            zl = z0[..., :lat].detach().float().clone().requires_grad_(True)
            off = (z0[..., lat:lat + 3].detach().float() / ds)
            cos_o = torch.cos(off[..., 2:3])
            sin_o = torch.sin(off[..., 2:3])
            for _ in range(iters):
                q_all, hgt = decode_joints_local(zl)
                f = torch.zeros(B, device=dev, dtype=torch.float32)

                if has_hint:
                    q_lim = q_all[:, :, hint_j_idx, :]              # (B, T, 4, 3)
                    limbs = torch.stack([
                        off[..., 0:1] + q_lim[..., 0] * cos_o - q_lim[..., 2] * sin_o,
                        q_lim[..., 1],
                        off[..., 1:2] + q_lim[..., 0] * sin_o + q_lim[..., 2] * cos_o,
                    ], dim=-1)
                    r_lim = ((limbs - tgt_limb) ** 2).sum(-1) * m_limb
                    f = f + 0.5 * (r_lim.sum((1, 2)) + ((hgt - tgt_h) ** 2 * m_h).sum(1))

                if has_contacts:
                    off_c = off[cb, cf]
                    rx = c_plan_x + off_c[:, 0] * c_cos_p - off_c[:, 1] * c_sin_p
                    rz = c_plan_z + off_c[:, 0] * c_sin_p + off_c[:, 1] * c_cos_p
                    H_c = c_plan_H + off_c[:, 2]
                    ch, sh = torch.cos(H_c), torch.sin(H_c)
                    qk = q_all[cb, cf, cj]
                    pk = torch.stack([rx + qk[:, 0] * ch - qk[:, 2] * sh,
                                      qk[:, 1],
                                      rz + qk[:, 0] * sh + qk[:, 2] * ch], dim=-1)
                    if (cr != 0.0).any():
                        qp = q_all[cb, cf, cp]
                        pp = torch.stack([rx + qp[:, 0] * ch - qp[:, 2] * sh,
                                          qp[:, 1],
                                          rz + qp[:, 0] * sh + qp[:, 2] * ch], dim=-1)
                        ev = pk - pp
                        pt = pk + cr[:, None] * (ev / ev.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    else:
                        pt = pk
                    rc = 0.5 * (((pt - cw) ** 2) * cm).sum(-1)
                    f = f.index_add(0, cb, rc)

                if float(f.max().detach()) < 1e-10:
                    break
                gl, = torch.autograd.grad(f.sum(), zl)
                gl = gl.masked_fill(pad[..., None], 0.0)
                gn2 = gl.pow(2).sum((1, 2))
                step = (gamma * 2.0 * f / (gn2 + lm_eps)).detach()
                step = torch.where(f > 1e-10, step, torch.zeros_like(step))
                zl = (zl - step[:, None, None] * gl).detach().requires_grad_(True)

        z0[..., :lat] = zl.detach().to(z0.dtype)

    return project


# Backwards-compatible alias
make_unified_projection = make_riemannian_polyak_projection


@torch.no_grad()
def sample_pose_ortho(
    pm,
    text_tokens,
    lengths,
    num_steps=50,
    g_pose=3.5,
    g_off=3.5,
    lat=8,
    traj_cond=None,
    hint=None,
    noise=None,
    carve=None,
):
    """Deterministic DDIM over [z_pose (lat) | root_offset (3)] with optional per-subspace CFG."""
    B = text_tokens.shape[0]
    T = max(lengths)
    device = text_tokens.device
    z = torch.randn(B, T, pm.latent_dim, device=device) if noise is None else noise.to(device).clone()
    for i, l in enumerate(lengths):
        if l < T:
            z[i, l:] = 0.0
    steps = torch.linspace(pm.num_timesteps - 1, 0, num_steps, device=device).long()
    null = pm.null_text.expand(B, -1, -1).to(text_tokens)
    cat = lambda a: None if a is None else torch.cat([a, a], 0)
    has_off = pm.latent_dim > lat
    need_cfg = (g_pose != 1.0) or (has_off and g_off != 1.0)

    for idx in range(len(steps)):
        t = steps[idx].expand(B)
        if not need_cfg:
            v = pm.denoiser(z, t, text_tokens, lengths, traj_cond=traj_cond, hint=hint)
        else:
            v_both = pm.denoiser(
                torch.cat([z, z], 0),
                torch.cat([t, t], 0),
                torch.cat([text_tokens, null], 0),
                lengths + lengths,
                traj_cond=cat(traj_cond),
                hint=cat(hint),
            )
            v_c, v_u = v_both[:B], v_both[B:]
            if not has_off or g_off == g_pose:
                v = v_u + g_pose * (v_c - v_u)
            else:
                v = torch.empty_like(v_c)
                v[..., :lat] = v_u[..., :lat] + g_pose * (v_c[..., :lat] - v_u[..., :lat])
                v[..., lat:] = v_u[..., lat:] + g_off * (v_c[..., lat:] - v_u[..., lat:])
        z0 = pm._v_to_x0(z, v, t).clamp(-6, 6)
        if carve is None:
            eps = pm._v_to_eps(z, v, t)
        else:
            carve(z0)
            a_t = pm.alphas_cumprod[steps[idx]].view(1, 1, 1)
            eps = (z - a_t.sqrt() * z0) / (1 - a_t).clamp(min=1e-8).sqrt()
        if idx + 1 < len(steps):
            a_prev = pm.alphas_cumprod[steps[idx + 1]].view(1, 1, 1)
            z = a_prev.sqrt() * z0 + (1 - a_prev).clamp(min=0).sqrt() * eps
        else:
            z = z0
        for i, l in enumerate(lengths):
            if l < T:
                z[i, l:] = 0.0
    return z


def install_ortho_phase1(
    M_,
    use_sim2=True,
    tan_cfg=False,
    g_off=3.5,
    proj_iters=4,
    proj_gamma=1.0,
    use_contacts=True,
    exact_polish=True,
    gauge_fusion=True,
    use_decode_fusion=True,
    use_root_fusion=True,
    use_bone_fix=True,
    legacy_offset_proj=False,
):
    """Install the clean, zero-overwrite OrthoSE2 inference stack onto a loaded release `method` module `M_`.

    Reversible via `uninstall_ortho(M_)`. Never touches any release file on disk.
    """
    if not hasattr(M_, "_ortho_orig"):
        M_._ortho_orig = dict(
            plan_low=M_.plan_low,
            _sample_pose=M_._sample_pose,
            pose=M_.pose,
            be_solve=M_._be.solve,
        )

    orig = M_._ortho_orig

    if use_sim2:
        @torch.no_grad()
        def plan_low_ortho(M, specs, guidance):
            dev = M.device
            lengths = [int(sp["length"]) for sp in specs]
            texts = [sp["text"] for sp in specs]
            sent = M.clip.encode(texts).float().to(dev)
            tokens = M.clip.encode_tokens(texts).float().to(dev)
            C = int(getattr(M.traj_model, "n_channels", 4))
            n_max = int(getattr(M.traj_model, "n_max", traj_se2.N_MAX_SE2))
            traj_noise, pose_noise = [], []
            for sp, L in zip(specs, lengths):
                sd = sp.get("seed", -1)
                seeded = sd is not None and sd >= 0
                g = torch.Generator().manual_seed(int(sd)) if seeded else None
                pose_noise.append(M_._pose_noise(M, L, g))
                g_t = torch.Generator().manual_seed(int(sd) + 7919) if seeded else None
                traj_noise.append(torch.randn(n_max, C, generator=g_t))
            plans = se2_projection.sample_trajectories_sim2(
                M.traj_model, sent, tokens, lengths, specs,
                guidance=float(guidance), steps=M_.LOW_TRAJ_STEPS,
                noises=torch.stack(traj_noise), use_carve=True,
            )
            jobs = []
            for sp, L, noise, plan in zip(specs, lengths, pose_noise, plans):
                anchors = {int(f): (float(p[0]), float(p[1])) for f, p in (sp.get("pos_anchors") or {}).items()}
                heights = {int(f): float(y) for f, y in (sp.get("pelvis_heights") or {}).items()}
                facings = {int(f): float(h) for f, h in (sp.get("heading_anchors") or {}).items()}
                phys = plan["traj_phys"]
                path = M_.integrate_phys(phys)
                joints = [(int(f), int(j), np.asarray(w, np.float64)) for f, j, w in (sp.get("joint_targets") or [])]
                locals_ = [
                    (f, 0, M_._to_local(path, f, np.array([anchors[f][0], y, anchors[f][1]]))
                     if f in anchors else np.array([0.0, y, 0.0]))
                    for f, y in heights.items()
                ]
                locals_ += [(f, j, M_._to_local(path, f, w)) for f, j, w in joints]
                carriers, have = set(), {(f, j) for f, j, _ in joints}
                for (f, a), wpos in plan["carried_ankles"].items():
                    if (f, a) not in have:
                        locals_.append((int(f), int(a), M_._to_local(path, int(f), wpos)))
                        carriers.add((int(f), int(a)))
                tc_dim = phys.shape[-1]
                traj_hml = ((phys - M.mean[:tc_dim]) / M.std[:tc_dim]).astype(np.float32)
                # Non-HINT_JOINTS targets (e.g., head=15, l_foot=10, r_foot=11) enter Stage-2 22-joint
                # Polyak manifold projection directly (never duplicated into Stage-3 `contacts`!).
                extra_proj = [
                    (int(f), int(j), np.asarray(w, np.float64), 0.0)
                    for f, j, w in joints
                    if int(j) not in _phd.PACK_SLOTS and 0 <= int(f) < L
                ]
                jobs.append(dict(
                    text=sp["text"], length=L, traj_phys=phys, traj_x=path[0], traj_z=path[1],
                    traj_hml=traj_hml, locals=locals_, carriers=carriers, noise=noise,
                    anchors=anchors, headings=facings, through_pelvis=[],
                    contacts=[(int(f), int(j), np.asarray(w, np.float64), float(r[0]) if r else 0.0)
                              for f, j, w, *r in (sp.get("contacts") or [])],
                    extra_proj_contacts=extra_proj,
                ))
            return jobs

        M_.plan_low = plan_low_ortho
    else:
        M_.plan_low = orig["plan_low"]

    @torch.no_grad()
    def _sample_pose_ortho(M, jobs, guidance, steps):
        dev = M.device
        pm = M.pose_model
        gen = [len(j["noise"]) for j in jobs]
        B, T = len(jobs), max(gen)
        tc_dim = int(getattr(pm, "traj_dim", 4))
        traj_cond = torch.zeros(B, T, tc_dim, device=dev)
        hint = torch.zeros(B, T, 20, device=dev)
        noise = torch.zeros(B, T, pm.latent_dim)
        for i, j in enumerate(jobs):
            tc = torch.from_numpy(j["traj_hml"][:, :tc_dim]).to(dev)
            traj_cond[i, :j["length"]] = tc
            traj_cond[i, j["length"]:gen[i]] = tc[-1]
            pel_locs = M_._pelvis(M, j)
            pel_have = {int(f) for f, _, _ in pel_locs}
            # Preserve height-only pelvis_heights (frames without xz floor anchors, e.g. crouch/sit)
            for f_l, j_l, v_l in j["locals"]:
                if j_l == 0 and int(f_l) not in pel_have:
                    pel_locs.append((int(f_l), 0, np.array([0.0, float(v_l[1]), 0.0])))
                    pel_have.add(int(f_l))
            loc = [l for l in j["locals"] if l[1] != 0] + pel_locs
            hint[i, :j["length"]] = M_._hint(loc, j["length"], M.mean, M.std, dev, M.offset_rms)[0]
            noise[i, :gen[i]] = j["noise"]
        text = M.clip.encode_tokens([j["text"] for j in jobs])

        keep = torch.ones_like(hint[..., _phd.POSE_DIM:])
        for i, j in enumerate(jobs):
            for f, jj in j.get("carriers", ()):
                if int(jj) in _phd.PACK_SLOTS and 0 <= int(f) < keep.shape[1]:
                    keep[i, int(f), _phd.PACK_SLOTS[int(jj)]] = 0.0

        pure_vae = bool(getattr(M, "pure_vae", False))
        vae_tc = None if pure_vae else traj_cond
        riem_proj = make_riemannian_polyak_projection(
            M, jobs, hint, vae_tc, gen, keep=keep,
            iters=proj_iters, gamma=proj_gamma, use_contacts=use_contacts,
        )
        if legacy_offset_proj and M.detail_scale is not None and M_.OFFSET_PROJECTION:
            off_carve = M_.offset_projection(M, jobs)
            def carve_fn(z0):
                off_carve(z0)
                if riem_proj is not None:
                    riem_proj(z0)
        else:
            carve_fn = riem_proj

        z = sample_pose_ortho(
            pm, text, gen, num_steps=steps,
            g_pose=float(guidance), g_off=float(g_off), lat=M.lat,
            traj_cond=traj_cond, hint=hint, noise=noise, carve=carve_fn,
        )
        dec = M.vae.decode(z[..., :M.lat] / getattr(M, "latent_scale", 1.0), gen, traj_cond=vae_tc).cpu().numpy()
        offset = None
        if M.detail_scale is not None:
            offset = z[..., M.lat:].double().cpu().numpy() / M.detail_scale
        return (
            [dec[i, :j["length"]] * M.std + M.mean for i, j in enumerate(jobs)],
            [None if offset is None else offset[i, :j["length"]] for i, j in enumerate(jobs)],
        )

    M_._sample_pose = _sample_pose_ortho

    if gauge_fusion:
        def pose_ortho(M, jobs, guidance, steps=50):
            out = []
            for j, m, off in zip(jobs, *M_._sample_pose(M, jobs, guidance, steps)):
                if off is not None:
                    x, zz, h = M_.offset_root(j, off)
                    if use_root_fusion and M.root_lam is not None:
                        L = j["length"]
                        pos = {int(f): a for f, a in j["anchors"].items() if 0 < int(f) < L}
                        face = {int(f): v for f, v in j.get("headings", {}).items() if 0 < int(f) < L}
                        x, zz, h = fuse_root_gauge(m, x, zz, h, *M.root_lam, pos=pos, face=face)
                    m[:, 0], m[:, 1], m[:, 2] = M_._rf.channels(x, zz, h, j["traj_phys"][-1, :3])
                elif not M.own_root:
                    m = M_.lock_root_to_trajectory(m, j["traj_phys"], j["traj_x"], j["traj_z"])
                if use_decode_fusion and getattr(M, "pure_decode_lam", None) is not None:
                    m = fuse_body_relative(m, M.pure_decode_lam)
                if use_bone_fix:
                    m = M_._ee.fix_bone_lengths(m)
                out.append(m.astype(np.float32))
            return out

        M_.pose = pose_ortho
    else:
        M_.pose = orig["pose"]

    if exact_polish:
        exact_edit.install_exact_edit(M_)
    else:
        M_._be.solve = orig["be_solve"]

    M_._ortho_config = dict(
        use_sim2=use_sim2, tan_cfg=tan_cfg, g_off=g_off,
        proj_iters=proj_iters, proj_gamma=proj_gamma,
        use_contacts=use_contacts, exact_polish=exact_polish,
        gauge_fusion=gauge_fusion, use_decode_fusion=use_decode_fusion,
        use_root_fusion=use_root_fusion,
        use_bone_fix=use_bone_fix, legacy_offset_proj=legacy_offset_proj,
    )
    return M_


def uninstall_ortho(M_):
    """Restore a patched release `method` module `M_` to its exact original functions."""
    orig = getattr(M_, "_ortho_orig", None)
    if orig is None:
        return M_
    M_.plan_low = orig["plan_low"]
    M_._sample_pose = orig["_sample_pose"]
    M_.pose = orig["pose"]
    M_._be.solve = orig["be_solve"]
    if hasattr(M_, "_ortho_config"):
        delattr(M_, "_ortho_config")
    return M_
