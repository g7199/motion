"""High-level inference pipeline for OrthoSE2.

Example:
    pipe = OrthoSE2Pipeline.from_checkpoints(
        traj_ckpt="checkpoints/stage1_traj.pt",
        pose_ckpt="checkpoints/stage2_pose.pt",
        vae_ckpt="checkpoints/stage2_vae.pt",
        mean_path="dataset/Mean.npy",
        std_path="dataset/Std.npy",
        device="cuda",
    )
    res = pipe.generate_one(
        text="a person walks forward and waves with the right hand",
        length=120,
        anchors={60: (0.0, 1.2)},
        joint_targets=[(90, 21, [0.3, 1.5, 1.4])],
        seed=0,
    )
    motion_263 = res["post"]            # (120, 263) HumanML3D features
    joints_xyz = world_joints(motion_263)  # (120, 22, 3) world positions (meters)
"""
import types
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from orthose2 import fk_exact, method as M_, pose_clean, pose_manifold, se2_projection, traj_se2
from orthose2.common import load_vae
from orthose2.models import body_edit as _be
from orthose2.models.clip_encoder import CLIPTextEncoder
from orthose2.models.pose_hint_diffusion import PoseHintDiffusion
from orthose2.traj_se2 import TrajSE2Model


# Default MAP position-velocity readout weight fitted on HumanML3D train split
DEFAULT_DECODE_LAM = 0.13
# Legacy Stage-2 checkpoint fallback weights
DEFAULT_ROOT_LAM = (0.7496839093500913, 0.07563243814219635)

# Standard HumanML3D 22-joint name map
JOINT_NAMES = {
    "pelvis": 0, "l_hip": 1, "r_hip": 2, "spine1": 3, "l_knee": 4, "r_knee": 5,
    "spine2": 6, "l_ankle": 7, "r_ankle": 8, "spine3": 9, "l_foot": 10, "r_foot": 11,
    "neck": 12, "l_collar": 13, "r_collar": 14, "head": 15, "l_shoulder": 16,
    "r_shoulder": 17, "l_elbow": 18, "r_elbow": 19, "l_wrist": 20, "r_wrist": 21,
}


def world_joints(motion: np.ndarray) -> np.ndarray:
    """Convert (T, 263) physical HumanML3D features -> (T, 22, 3) world joint positions (m)."""
    m = np.asarray(motion, dtype=np.float64)
    T = len(m)
    rv = m[:, 0]
    H = np.zeros(T, dtype=np.float64)
    H[1:] = 2.0 * np.cumsum(rv[:-1])
    c1, s1 = np.cos(H[1:]), np.sin(H[1:])
    vx, vz = m[:-1, 1], m[:-1, 2]
    dx = vx * c1 - vz * s1
    dz = vx * s1 + vz * c1
    rx = np.concatenate([[0.0], np.cumsum(dx)])
    rz = np.concatenate([[0.0], np.cumsum(dz)])

    J = np.zeros((T, 22, 3), dtype=np.float64)
    J[:, 0, 0] = rx
    J[:, 0, 1] = m[:, 3]
    J[:, 0, 2] = rz
    loc = m[:, 4:67].reshape(T, 21, 3)
    c, s = np.cos(H)[:, None], np.sin(H)[:, None]
    J[:, 1:, 0] = loc[:, :, 0] * c - loc[:, :, 2] * s + rx[:, None]
    J[:, 1:, 2] = loc[:, :, 0] * s + loc[:, :, 2] * c + rz[:, None]
    J[:, 1:, 1] = loc[:, :, 1]
    return J.astype(np.float32)


@torch.no_grad()
def _plan_stage1_sim2(M, specs, guidance: float):
    """Stage 1: Orthogonal SE(2) low-band spectral flow + one convex Sim(2) MAP solve."""
    dev = M.device
    lengths = [int(sp["length"]) for sp in specs]
    texts = [sp["text"] for sp in specs]
    sent = M.clip.encode(texts).float().to(dev)
    tokens = M.clip.encode_tokens(texts).float().to(dev)
    C = int(getattr(M.traj_model, "n_channels", 3))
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
        jobs.append(dict(
            text=sp["text"],
            length=L,
            traj_phys=phys,
            traj_x=path[0],
            traj_z=path[1],
            traj_hml=traj_hml,
            locals=locals_,
            carriers=carriers,
            noise=noise,
            anchors=anchors,
            pelvis_heights=heights,
            headings=facings,
            world_joint_targets=joints,
            contacts=[(int(f), int(j), np.asarray(w, np.float64), float(r[0]) if r else 0.0)
                      for f, j, w, *r in (sp.get("contacts") or [])],
        ))
    return jobs


def _close_stage3_fk(job: dict, motion: np.ndarray) -> np.ndarray:
    """Stage 3: Gauss-Principle pure multiplicative SO(3) FK contact closing (zero bone distortion)."""
    m = np.asarray(motion, dtype=np.float64)
    L = len(m)
    anchors = job.get("anchors") or {}
    heights = job.get("pelvis_heights") or {}
    targets = [
        (int(f), int(j), np.asarray(w, dtype=np.float64))
        for f, j, w in (job.get("world_joint_targets") or [])
        if 0 <= int(f) < L
    ]
    for f, y in sorted(heights.items()):
        if 0 <= f < L:
            if f in anchors and f > 0:
                targets.append((f, 0, np.array([anchors[f][0], y, anchors[f][1]], dtype=np.float64)))
            else:
                targets.append((f, 0, np.array([np.nan, y, np.nan], dtype=np.float64)))
    high = {int(f) for f, j, _ in targets if int(j) == 0}
    for f, (x, z) in sorted(anchors.items()):
        if f not in high and 0 < f < L:
            targets.append((f, 0, np.array([x, np.nan, z], dtype=np.float64)))
    contacts = [c for c in (job.get("contacts") or []) if 0 <= int(c[0]) < L]
    if contacts:
        held = {(int(c[0]), int(c[1])) for c in contacts}
        targets = [t for t in targets if (int(t[0]), int(t[1])) not in held] + list(contacts)
    if not targets:
        return m.astype(np.float32)
    out = fk_exact.edit_fk_exact(m, targets)
    return (out if _be.sane(out) else m).astype(np.float32)


class OrthoSE2Pipeline:
    """Three-stage OrthoSE2 inference pipeline:
      Stage 1: Low-band SE(2) Spectral Flow + Convex Sim(2) MAP Adaptation
      Stage 2: Orthogonal High-Band + 22-Joint Pose Diffusion with Progressive SNR L-BFGS Carving
      Stage 3: Gauss-Principle Pure Multiplicative SO(3) Forward-Kinematics Closing
    """

    def __init__(
        self,
        M: types.SimpleNamespace,
        traj_guidance: float = 3.0,
        pose_guidance: float = 4.0,
        high_band_guidance: float = 2.0,
        ddim_steps: int = 25,
        carve_iters: int = 8,
        carve_gamma: float = 1.0,
        w_self: float = 4.0,
        use_map_readout: bool = True,
    ):
        self.M = M
        self.traj_guidance = float(traj_guidance)
        self.pose_guidance = float(pose_guidance)
        self.high_band_guidance = float(high_band_guidance)
        self.ddim_steps = int(ddim_steps)
        self.carve_iters = int(carve_iters)
        self.carve_gamma = float(carve_gamma)
        self.w_self = float(w_self)
        self.use_map_readout = bool(use_map_readout)

    @classmethod
    def from_checkpoints(
        cls,
        traj_ckpt: str,
        pose_ckpt: str,
        vae_ckpt: str,
        mean_path: str,
        std_path: str,
        device: str = "cuda",
        traj_guidance: float = 3.0,
        pose_guidance: float = 4.0,
        high_band_guidance: float = 2.0,
        ddim_steps: int = 25,
        carve_iters: int = 8,
        carve_gamma: float = 1.0,
        w_self: float = 4.0,
        decode_lam: Optional[float] = DEFAULT_DECODE_LAM,
        root_lam: Optional[Tuple[float, float]] = DEFAULT_ROOT_LAM,
    ) -> "OrthoSE2Pipeline":
        """Load the three frozen OrthoSE2 checkpoints (auto-detects Clean 22-joint vs legacy Stage 2)."""
        dev = torch.device(device)
        ck_t = torch.load(traj_ckpt, map_location="cpu", weights_only=False)
        ck_p = torch.load(pose_ckpt, map_location="cpu", weights_only=False)
        ck_v = torch.load(vae_ckpt, map_location="cpu", weights_only=False)

        M = types.SimpleNamespace(device=dev)
        M.mean = np.load(mean_path).astype(np.float32)
        M.std = np.load(std_path).astype(np.float32)
        M.mean4, M.std4 = M.mean[:4], M.std[:4]

        M.clip = CLIPTextEncoder(device=str(dev))
        M.clip._load_clip()

        M.vae = load_vae(vae_ckpt, dev)[0]
        M.pure_vae = bool(ck_v.get("args", {}).get("pure_vae", True))
        M.pure_decode_lam = None if decode_lam is None else float(decode_lam)

        M.low_band = True
        M.traj_model = TrajSE2Model(**ck_t["arch"])
        M.traj_model.load_state_dict(ck_t["model_state_dict"], strict=True)
        M.traj_model._stage1_stats = se2_projection.load_stage1_stats(traj_ckpt)

        a = ck_p["args"]
        M.lat = int(ck_p["vae_args"]["latent_dim"])
        M.latent_scale = float(a.get("latent_scale", 1.0) or 1.0)
        M.clean_ortho_22j = bool(a.get("clean_ortho_22j", False))

        if M.clean_ortho_22j:
            M.u_hi_scale = np.asarray(a["u_hi_scale"], dtype=np.float32)
            M.p22_mean = np.asarray(a["p22_mean"], dtype=np.float32)
            M.p22_std = np.asarray(a["p22_std"], dtype=np.float32)
            M.pose_model = pose_clean.PoseCleanDiffusion(
                latent_dim=M.lat + 3,
                traj_dim=3,
                hint_dim=pose_clean.HINT_DIM_22,
                num_timesteps=int(a["num_timesteps"]),
                d_model=int(a["d_model"]),
                nhead=int(a["nhead"]),
                num_layers=int(a["num_layers"]),
                text_dim=512,
            )
            M.pose_model.load_state_dict(ck_p["model_state_dict"], strict=True)
        else:
            M.detail_scale = np.asarray(a["root_detail_scale"], np.float64) if a.get("root_detail") else None
            M.offset_rms = np.asarray(a["root_offset_rms"], np.float64) if a.get("root_detail") else None
            tc_dim = int(a.get("traj_dim", 3))
            M.pose_model = PoseHintDiffusion(
                latent_dim=M.lat + (0 if M.detail_scale is None else len(M.detail_scale)),
                traj_dim=tc_dim,
                num_timesteps=a["num_timesteps"],
                d_model=a["d_model"],
                nhead=a["nhead"],
                num_layers=a["num_layers"],
                text_dim=512,
                hint_inject=bool(a.get("hint_inject", False)),
                patch=int(a.get("patch", 1) or 1),
            )
            M.pose_model.load_state_dict(ck_p["model_state_dict"], strict=True)
            M.own_root = False
            M.root_lam = None if root_lam is None else (float(root_lam[0]), float(root_lam[1]))
            pose_manifold.install_ortho_phase1(
                M_,
                use_sim2=True,
                tan_cfg=False,
                g_off=float(pose_guidance),
                proj_iters=4,
                proj_gamma=1.0,
                use_contacts=True,
                exact_polish=True,
                gauge_fusion=True,
                use_decode_fusion=(M.pure_decode_lam is not None),
                use_root_fusion=(M.root_lam is not None),
                use_bone_fix=True,
                legacy_offset_proj=False,
            )

        for mod in (M.traj_model, M.pose_model):
            mod.to(dev).eval()
            for p in mod.parameters():
                p.requires_grad_(False)

        return cls(
            M,
            traj_guidance=traj_guidance,
            pose_guidance=pose_guidance,
            high_band_guidance=high_band_guidance,
            ddim_steps=ddim_steps,
            carve_iters=carve_iters,
            carve_gamma=carve_gamma,
            w_self=w_self,
            use_map_readout=(M.pure_decode_lam is not None),
        )

    @torch.no_grad()
    def generate_batch(self, specs: Sequence[dict], apply_stage3: bool = True) -> List[dict]:
        """Generate a batch of motions from specification dicts.

        Each spec dict accepts:
          - text (str): natural-language prompt
          - length (int): clip length in frames (20 fps, typically 40..196)
          - seed (int): deterministic noise seed
          - pos_anchors (dict[int, (x, z)]): optional floor waypoints in meters
          - headings (dict[int, float]): optional facing angles in radians
          - pelvis_heights (dict[int, float]): optional pelvis heights in meters
          - joint_targets (list[(frame, joint_idx, [x, y, z])]): optional 3D targets for any of 22 joints
          - contacts (list[(frame, joint_idx, [x, y, z], reach)]): optional partial-axis/carried contacts
        """
        norm_specs = []
        for s in specs:
            hd = s.get("heading_anchors") if s.get("heading_anchors") is not None else s.get("headings")
            norm_specs.append(
                dict(
                    text=str(s["text"]),
                    length=int(s["length"]),
                    seed=int(s.get("seed", 0)),
                    pos_anchors={int(f): (float(v[0]), float(v[1])) for f, v in (s.get("pos_anchors") or {}).items()},
                    heading_anchors={int(f): float(v) for f, v in (hd or {}).items()},
                    pelvis_heights={int(f): float(v) for f, v in (s.get("pelvis_heights") or {}).items()},
                    joint_targets=[
                        (int(f), int(j), [float(x) for x in w]) for f, j, w in (s.get("joint_targets") or [])
                    ],
                    contacts=list(s.get("contacts") or []),
                )
            )

        if self.M.clean_ortho_22j:
            jobs = _plan_stage1_sim2(self.M, norm_specs, self.traj_guidance)
            pre_motions = pose_clean.sample_pose_clean(
                self.M,
                jobs,
                guidance=self.pose_guidance,
                g_hi=self.high_band_guidance,
                num_steps=self.ddim_steps,
                carve_iters=self.carve_iters,
                carve_gamma=self.carve_gamma,
                w_self=self.w_self,
                use_map_readout=self.use_map_readout,
            )
            results = []
            for j, m_pre in zip(jobs, pre_motions):
                m_pre = np.asarray(m_pre, dtype=np.float32)
                m_post = _close_stage3_fk(j, m_pre) if apply_stage3 else m_pre.copy()
                results.append(dict(pre=m_pre, post=m_post))
            return results

        jobs = M_.plan_low(self.M, norm_specs, self.traj_guidance)
        pre_motions = M_.pose(self.M, jobs, self.pose_guidance, self.ddim_steps)
        results = []
        for j, m_pre in zip(jobs, pre_motions):
            m_pre = np.asarray(m_pre, dtype=np.float32)
            m_post = np.asarray(M_.close(j, m_pre), dtype=np.float32) if apply_stage3 else m_pre.copy()
            results.append(dict(pre=m_pre, post=m_post))
        return results

    def generate_one(
        self,
        text: str,
        length: int = 120,
        seed: int = 0,
        anchors: Optional[Dict[int, Tuple[float, float]]] = None,
        headings: Optional[Dict[int, float]] = None,
        pelvis_heights: Optional[Dict[int, float]] = None,
        joint_targets: Optional[List[Tuple[int, int, Sequence[float]]]] = None,
        contacts: Optional[List[tuple]] = None,
        apply_stage3: bool = True,
    ) -> dict:
        """Convenience wrapper for single-clip generation."""
        spec = dict(
            text=text,
            length=int(length),
            seed=int(seed),
            pos_anchors=anchors or {},
            headings=headings or {},
            pelvis_heights=pelvis_heights or {},
            joint_targets=joint_targets or [],
            contacts=contacts or [],
        )
        return self.generate_batch([spec], apply_stage3=apply_stage3)[0]
