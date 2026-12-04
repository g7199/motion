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
import os
import types
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from orthose2 import method as M_
from orthose2 import pose_manifold, se2_projection
from orthose2.common import load_vae
from orthose2.models.clip_encoder import CLIPTextEncoder
from orthose2.models.pose_hint_diffusion import PoseHintDiffusion
from orthose2.traj_se2 import TrajSE2Model


# Default Wiener variance-ratio fusion weights fitted on HumanML3D train split
DEFAULT_ROOT_LAM = (0.7496839093500913, 0.07563243814219635)
DEFAULT_PURE_DECODE_LAM = 0.12991492803915813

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


class OrthoSE2Pipeline:
    """Three-stage OrthoSE2 inference pipeline (Stage 1 Spectral Flow + Stage 2 Pose Diffusion + Stage 3 Edit)."""

    def __init__(
        self,
        M: types.SimpleNamespace,
        traj_guidance: float = 3.0,
        pose_guidance: float = 4.0,
        ddim_steps: int = 50,
    ):
        self.M = M
        self.traj_guidance = float(traj_guidance)
        self.pose_guidance = float(pose_guidance)
        self.ddim_steps = int(ddim_steps)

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
        polyak_iters: int = 4,
        ddim_steps: int = 50,
        root_lam: Optional[Tuple[float, float]] = DEFAULT_ROOT_LAM,
        decode_lam: Optional[float] = DEFAULT_PURE_DECODE_LAM,
    ) -> "OrthoSE2Pipeline":
        """Load the three frozen OrthoSE2 checkpoints and install the full Stage 1-3 stack."""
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
        M.detail_scale = np.asarray(a["root_detail_scale"], np.float64) if a.get("root_detail") else None
        M.offset_rms = np.asarray(a["root_offset_rms"], np.float64) if a.get("root_detail") else None
        M.latent_scale = float(a.get("latent_scale", 1.0) or 1.0)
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

        for mod in (M.traj_model, M.pose_model):
            mod.to(dev).eval()
            for p in mod.parameters():
                p.requires_grad_(False)

        pose_manifold.install_ortho_phase1(
            M_,
            use_sim2=True,
            tan_cfg=False,
            g_off=float(pose_guidance),
            proj_iters=int(polyak_iters),
            proj_gamma=1.0,
            use_contacts=True,
            exact_polish=True,
            gauge_fusion=True,
            use_decode_fusion=(M.pure_decode_lam is not None),
            use_root_fusion=(M.root_lam is not None),
            use_bone_fix=True,
            legacy_offset_proj=False,
        )
        return cls(M, traj_guidance=traj_guidance, pose_guidance=pose_guidance, ddim_steps=ddim_steps)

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
          - joint_targets (list[(frame, joint_idx, [x, y, z])]): optional 3D joint targets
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
