# OrthoSE2

**Orthogonal SE(2) Spectral Decomposition and Equivariant Adaptation for Controllable Human Motion Generation**

`OrthoSE2` is a three-stage text-conditioned 3D human motion generator for spatial constraints: floor waypoints, facing angles, pelvis heights, arbitrary 3D joint targets (any of the 22 joints), and partial-axis or carried-object contacts.

## Overview

Each stage owns a clean, non-overlapping piece of the motion:

1. **Stage 1 — Low-Band $\mathrm{SE}(2)$ Path Flow & Convex $\mathrm{Sim}(2)$ Adaptation** (`orthose2/traj_se2.py`, `orthose2/se2_projection.py`)
   - Generates low-frequency planar root velocity $u_{\text{low}}$ below $0.71\,\mathrm{Hz}$ directly in an orthonormal DCT-II basis ($\Pi_{\text{lo}}^2 = \Pi_{\text{lo}}$, stride $S=14$), leaving pelvis height $p_y$ to Stage 2.
   - Adapts planar paths in one convex $4K \times 4K$ $\mathrm{Sim}(2)$ MAP solve ($<0.5\,\mathrm{ms}$/clip), converting non-root targets via learned limb dispersion and rotating facing with the path turn angle.

2. **Stage 2 — Orthogonal High-Band Velocity & Full 22-Joint Pose Diffusion** (`orthose2/pose_clean.py`)
   - Jointly generates body pose latents $z_{\text{pose}}$ (in a frozen pure-pose Transformer VAE, $d=12$) and high-band root velocity $u_{\text{high}} \in \mathrm{span}(\Phi_{\text{hi}})$ so that $u = u_{\text{low}} + u_{\text{high}}$ has **exact zero low-band overlap** ($\langle u_{\text{low}}, u_{\text{high}} \rangle = 0$).
   - Accepts unified sparse conditioning over all 22 joints and partial axes `(T, 22, 6)`.
   - Uses progressive SNR-scheduled L-BFGS carving during 25-step DDIM directly through the exact differentiable screened-Poisson readout ($\lambda=0.13$) over $[z_{\text{pose}}, \Pi_{\text{hi}} u_{\text{high}}]$ ($\gamma_t = \sqrt{\bar{\alpha}_t}$, $k_t = \lceil K\bar{\alpha}_t \rceil$ with $K=8$, $m=5$) for active targets, floor anchors, and body-segment clearance.

3. **Stage 3 — Pure Multiplicative $\mathrm{SO}(3)$ Forward-Kinematics Closing** (`orthose2/fk_exact.py`)
   - Closes remaining millimeter-level contact residuals using root translation plus 17 interior joint rotations in $\mathrm{SO}(3)$ via **Gauss's Principle of Least Constraint** ($\sum_{j=0}^{21}\|D^2(\mathrm{FK}_j(q)-p_j^{(0)})\|_2^2 + \lambda_{\mathrm{reg}}^2\|q\|_2^2$, zero per-joint heuristic weights) and Levenberg--Marquardt backtracking.
   - Bone lengths are preserved to machine precision by construction (no bone-length penalty or post-hoc rescaling), and the exact coupled multibody mass matrix $M(q) = \sum_j J_j(q)^\top J_j(q)$ keeps the trunk and head calm during rapid hand manipulation ($7.5\times$ lower head recoil and $10.5\times$ lower pelvis recoil than coordinate-space $D^2 q$ on 15-pen-lift chalkboard writing).

When no spatial constraints are supplied, all constraint modules are bypassed and the same model directly synthesizes unconstrained text-to-motion.

## Verified Results (HumanML3D Test, Strict FP32, 5 Replications)

| Benchmark | FID $\downarrow$ | Pre-Edit Err (cm) $\downarrow$ | Post-Edit Err (cm) $\downarrow$ | $<1\,\mathrm{cm}$ (%) $\uparrow$ | R@3 $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unconstrained text-to-motion ($n=4640$) | 0.0735 | — | — | — | 0.808 |
| Dense contiguous spans (`@s0.25`, 6-joint mean) | *pending* | *pending* | 0.00 | 100.0% | *pending* |
| Sparse random keyframes (`@5`, 6-joint mean) | *pending* | *pending* | 0.00 | *pending* | *pending* |

*Note: Full 5-replication dense/sparse 6-joint means and interactive/batched FP32 runtime are currently running under the unified progressive SNR L-BFGS + Gauss-Principle $\mathrm{SO}(3)$ FK configuration and will replace `*pending*` verbatim upon completion. Completed 5-rep dense joints already reach sub-centimeter Pre-edit tracking before Stage 3: `pelvis@s0.25` `0.27 cm` (`98.2%` $<1\,\mathrm{cm}$, FID `0.0723 -> 0.0723`), `l_foot@s0.25` `0.46 cm` (`90.4%`, FID `0.0893 -> 0.0898`), `r_foot@s0.25` `0.47 cm` (`89.6%`, FID `0.0889 -> 0.0893`), and `l_wrist@s0.25` `0.61 cm` (`85.4%`, FID `0.1112 -> 0.1114`).*

- **Invariants**: `0.000%` low-band spectrum leak ($\Pi_{\text{lo}} \Pi_{\text{hi}} = 0$), `1.67e-13 mm` direct FK bone-length error (`1.1e-4 mm` f32 round-trip), `0.47 ms` $\mathrm{Sim}(2)$ MAP solve, `7.2e-4 mm` differentiable screened-Poisson readout parity.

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
  stage2_pose.pt        # Stage-2 8-layer orthogonal [z_pose | u_high] diffusion Transformer
  stage2_vae.pt         # Pure-pose fp32 Transformer VAE (d=12)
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

1. **Pure-Pose VAE (fp32, $d=12$):**
   ```bash
   python scripts/train_vae.py --data_dir dataset --save_dir checkpoints/stage2_vae
   ```
2. **Stage-1 Low-Band $\mathrm{SE}(2)$ Rectified-Flow Trajectory Model:**
   ```bash
   python scripts/train_stage1.py --data_dir dataset --epochs 200 --batch_size 128 --save_dir checkpoints/stage1_traj
   ```
3. **Stage-2 Orthogonal High-Band + 22-Joint Pose Diffusion Model:**
   ```bash
   python scripts/train_stage2.py --data_dir dataset \
     --vae_ckpt checkpoints/stage2_vae/vae_best.pt \
     --epochs 1200 --batch_size 128 --save_dir checkpoints/stage2_pose
   ```

## License

Released under the MIT License (see [LICENSE](LICENSE)).
