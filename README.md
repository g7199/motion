# OrthoSE2

**Orthogonal SE(2) Spectral Decomposition and Equivariant Adaptation for Controllable Human Motion Generation**

`OrthoSE2` is a three-stage text-conditioned 3D human motion generator for spatial constraints: floor waypoints, facing angles, pelvis heights, arbitrary 3D joint targets, and partial-axis or carried-object contacts.

## Overview

1. **Stage 1 — Orthogonal $\mathrm{SE}(2)$ Spectral Flow & Equivariant $\mathrm{Sim}(2)$ Adaptation** (`orthose2/traj_se2.py`, `orthose2/se2_projection.py`)
   - Generates low-frequency planar root motion $(\dot{H}/2, v_{\mathrm{lat}}, v_{\mathrm{fwd}})$ below $0.71\,\mathrm{Hz}$ directly in an orthonormal DCT-II basis ($P_L^2 = P_L$, stride $S=14$), excluding pelvis height $p_y$.
   - Adapts planar paths in one convex $4K \times 4K$ $\mathrm{Sim}(2)$ MAP solve ($0.47\,\mathrm{ms}$/clip), marginalizing non-root targets via learned limb dispersion and rotating facing equivariantly with the velocity turn angle $\arg(v_{\mathrm{new}} / v_0)$.

2. **Stage 2 — Trajectory-Free Pose Diffusion, Per-Step Updates & Fusion** (`orthose2/pose_manifold.py`, `orthose2/models/vae_perframe.py`, `orthose2/models/pose_hint_diffusion.py`)
   - Models full-body local articulation, pelvis height $p_y$, and residual root offsets in the latent space of a trajectory-free fp32 Transformer VAE ($d=12$).
   - Applies smooth $H^1$ root-offset projection ($\tau = 7$) and four Polyak latent steps per DDIM step, followed by origin-pinned root fusion and root-consistent body-relative velocity fusion.

3. **Stage 3 — Boundary-Padded Whole-Body Refinement** (`orthose2/exact_edit.py`)
   - Model-agnostic Laplacian whole-body refinement with virtual boundary padding, full-window skeletal coupling, and damped Gauss--Newton bone-length constraints ($<1\,\mathrm{mm}$ bone error).

When no spatial constraints are supplied, all constraint modules are bypassed and the same model directly synthesizes unconstrained text-to-motion.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the standalone package and core mathematical invariants on CPU (~2 seconds, no dataset or checkpoints required):

```bash
python scripts/verify_invariants.py
```

## Pretrained Checkpoints & Data Layout

Place the three frozen checkpoints and HumanML3D normalization statistics as follows:

```text
checkpoints/
  stage1_traj.pt        # Stage-1 6-layer spectral SE(2) rectified-flow Transformer
  stage2_pose.pt        # Stage-2 8-layer joint [z_pose | z_off] diffusion Transformer
  stage2_vae.pt         # Trajectory-free fp32 Transformer Pose VAE (d=12)
dataset/
  Mean.npy              # HumanML3D 263-dim mean
  Std.npy               # HumanML3D 263-dim std
  train.txt / val.txt / test.txt
  motions/*.npy
  texts/*.txt
```

## Quickstart Inference

### Command Line

```bash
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
```

### Python API

```python
from orthose2 import OrthoSE2Pipeline, world_joints

pipe = OrthoSE2Pipeline.from_checkpoints(
    traj_ckpt="checkpoints/stage1_traj.pt",
    pose_ckpt="checkpoints/stage2_pose.pt",
    vae_ckpt="checkpoints/stage2_vae.pt",
    mean_path="dataset/Mean.npy",
    std_path="dataset/Std.npy",
    device="cuda",
)

out = pipe.generate_one(
    text="a person walks forward and picks something up",
    length=120,
    seed=0,
    anchors={60: (0.0, 1.0)},
    joint_targets=[(60, 21, [0.25, 0.55, 1.20])],
)
motion_263 = out["post"]            # (120, 263) HumanML3D representation
joints_xyz = world_joints(motion_263)  # (120, 22, 3) world joint positions (m)
```

## Training from Scratch

1. **Trajectory-free Pose VAE (fp32, $d=12$):**
   ```bash
   python scripts/train_vae.py --data_dir dataset --save_dir checkpoints/stage2_vae
   ```
2. **Stage-1 Spectral $\mathrm{SE}(2)$ Rectified-Flow Trajectory Model:**
   ```bash
   python scripts/train_stage1.py --data_dir dataset --epochs 200 --batch_size 128 --save_dir checkpoints/stage1_traj
   ```
3. **Stage-2 Joint Pose--Offset Diffusion Model:**
   ```bash
   python scripts/train_stage2.py --data_dir dataset \
     --vae_ckpt checkpoints/stage2_vae/vae_best.pt \
     --epochs 1200 --batch_size 128 --patch 1 --save_dir checkpoints/stage2_pose
   ```

## License

Released under the MIT License (see [LICENSE](LICENSE)).
