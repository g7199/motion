#!/usr/bin/env python3
"""Command-line inference for OrthoSE2.

Examples:
  # Unconstrained text-to-motion
  python scripts/infer.py \
      --text "a person walks forward and turns left" \
      --length 120 --seed 0 --out outputs/walk.npz

  # Floor waypoint + facing + right-wrist 3D target
  python scripts/infer.py \
      --text "a person walks forward and waves with the right hand" \
      --length 120 --seed 0 \
      --anchor 60:0.0,1.2 \
      --heading 60:0.0 \
      --joint 90:r_wrist:0.30,1.50,1.40 \
      --out outputs/wave.npz
"""
import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from orthose2.pipeline import JOINT_NAMES, OrthoSE2Pipeline, world_joints


def _parse_joint(tok: str) -> int:
    tok = tok.strip().lower()
    return JOINT_NAMES[tok] if tok in JOINT_NAMES else int(tok)


def main():
    ap = argparse.ArgumentParser(description="Generate spatially controllable 3D human motion with OrthoSE2.")
    ap.add_argument("--text", type=str, required=True, help="Natural-language motion prompt.")
    ap.add_argument("--length", type=int, default=120, help="Clip length in frames (20 fps, 40..196).")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic random seed.")
    ap.add_argument("--anchor", action="append", default=[],
                    help="Floor anchor as FRAME:X,Z in meters (repeatable).")
    ap.add_argument("--heading", action="append", default=[],
                    help="Facing anchor as FRAME:RADIANS (repeatable).")
    ap.add_argument("--pelvis_y", action="append", default=[],
                    help="Pelvis height anchor as FRAME:Y in meters (repeatable).")
    ap.add_argument("--joint", action="append", default=[],
                    help="3D joint target as FRAME:JOINT:X,Y,Z (JOINT is name or 0..21; repeatable).")
    ap.add_argument("--traj_ckpt", type=str, default="checkpoints/stage1_traj.pt")
    ap.add_argument("--pose_ckpt", type=str, default="checkpoints/stage2_pose.pt")
    ap.add_argument("--vae_ckpt", type=str, default="checkpoints/stage2_vae.pt")
    ap.add_argument("--mean", type=str, default="dataset/Mean.npy")
    ap.add_argument("--std", type=str, default="dataset/Std.npy")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--traj_guidance", type=float, default=3.0)
    ap.add_argument("--pose_guidance", type=float, default=4.0)
    ap.add_argument("--high_band_guidance", type=float, default=2.0)
    ap.add_argument("--ddim_steps", type=int, default=25)
    ap.add_argument("--no_stage3", action="store_true", help="Skip Stage-3 SO(3) FK closing.")
    ap.add_argument("--out", type=str, default="output.npz", help="Output .npz path.")
    args = ap.parse_args()

    anchors = {}
    for item in args.anchor:
        f_s, xz_s = item.split(":")
        x, z = (float(v) for v in xz_s.split(","))
        anchors[int(f_s)] = (x, z)

    headings = {}
    for item in args.heading:
        f_s, h_s = item.split(":")
        headings[int(f_s)] = float(h_s)

    pelvis_heights = {}
    for item in args.pelvis_y:
        f_s, y_s = item.split(":")
        pelvis_heights[int(f_s)] = float(y_s)

    joint_targets = []
    for item in args.joint:
        f_s, j_s, xyz_s = item.split(":")
        xyz = [float(v) for v in xyz_s.split(",")]
        joint_targets.append((int(f_s), _parse_joint(j_s), xyz))

    pipe = OrthoSE2Pipeline.from_checkpoints(
        traj_ckpt=args.traj_ckpt,
        pose_ckpt=args.pose_ckpt,
        vae_ckpt=args.vae_ckpt,
        mean_path=args.mean,
        std_path=args.std,
        device=args.device,
        traj_guidance=args.traj_guidance,
        pose_guidance=args.pose_guidance,
        high_band_guidance=args.high_band_guidance,
        ddim_steps=args.ddim_steps,
    )
    res = pipe.generate_one(
        text=args.text,
        length=args.length,
        seed=args.seed,
        anchors=anchors,
        headings=headings,
        pelvis_heights=pelvis_heights,
        joint_targets=joint_targets,
        apply_stage3=(not args.no_stage3),
    )

    joints_pre = world_joints(res["pre"])
    joints_post = world_joints(res["post"])
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez(
        args.out,
        motion_pre=res["pre"],
        motion_post=res["post"],
        joints_pre=joints_pre,
        joints_post=joints_post,
        text=args.text,
    )
    print(f"Saved {args.out}: motion={res['post'].shape}, joints={joints_post.shape}")
    if joint_targets:
        errs_pre = [100.0 * np.linalg.norm(joints_pre[f, j] - np.asarray(w)) for f, j, w in joint_targets]
        errs_post = [100.0 * np.linalg.norm(joints_post[f, j] - np.asarray(w)) for f, j, w in joint_targets]
        print(f"Joint target error: Pre-edit={np.mean(errs_pre):.2f} cm | Post-edit={np.mean(errs_post):.2f} cm")
    if anchors:
        a_pre = [100.0 * np.hypot(*(joints_pre[f, 0, [0, 2]] - np.asarray(xz))) for f, xz in anchors.items()]
        a_post = [100.0 * np.hypot(*(joints_post[f, 0, [0, 2]] - np.asarray(xz))) for f, xz in anchors.items()]
        print(f"Floor anchor error: Pre-edit={np.mean(a_pre):.2f} cm | Post-edit={np.mean(a_post):.2f} cm")


if __name__ == "__main__":
    main()
