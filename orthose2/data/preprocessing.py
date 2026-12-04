"""
Preprocess HumanML3D Parquet data for MoMask training.

Converts Parquet files → individual npy/txt files, computes Mean/Std from train split.

Usage:
    conda run -n mdm python text_to_motion/data/preprocessing.py
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "HumanML3D" / "data"
OUT_DIR = Path(__file__).parent.parent / "dataset"
MOTION_DIM = 263
FEAT_BIAS = 5


def load_split(split: str) -> pd.DataFrame:
    """Load all parquet files for a given split and concatenate."""
    files = sorted(DATA_DIR.glob(f"{split}-*.parquet"))
    assert len(files) > 0, f"No parquet files found for split '{split}' in {DATA_DIR}"
    dfs = [pd.read_parquet(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def save_samples(df: pd.DataFrame) -> list[str]:
    """Save individual motion npy and caption txt files. Returns list of sample names."""
    motions_dir = OUT_DIR / "motions"
    texts_dir = OUT_DIR / "texts"
    motions_dir.mkdir(parents=True, exist_ok=True)
    texts_dir.mkdir(parents=True, exist_ok=True)

    names = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Saving samples"):
        name = row["meta_data"]["name"]
        names.append(name)

        # Stack motion frames: list of (263,) → (T, 263)
        motion = np.stack(row["motion"]).astype(np.float32)
        assert motion.shape[1] == MOTION_DIM, f"{name}: expected dim {MOTION_DIM}, got {motion.shape[1]}"
        np.save(motions_dir / f"{name}.npy", motion)

        # Caption: strip trailing whitespace, write as-is
        caption = row["caption"].strip()
        (texts_dir / f"{name}.txt").write_text(caption + "\n")

    return names


def compute_mean_std(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-dimension Mean and Std from train motions with feat_bias adjustment."""
    motions_dir = OUT_DIR / "motions"
    all_frames = []
    for name in tqdm(names, desc="Loading train motions"):
        motion = np.load(motions_dir / f"{name}.npy")
        all_frames.append(motion)

    all_frames = np.concatenate(all_frames, axis=0)  # (N, 263)
    print(f"Total train frames: {all_frames.shape[0]}")

    mean = all_frames.mean(axis=0).astype(np.float32)  # (263,)
    std = all_frames.std(axis=0).astype(np.float32)     # (263,)

    # feat_bias: reduce std for root and foot_contact features
    std[0] /= FEAT_BIAS        # root_rot_velocity
    std[1:3] /= FEAT_BIAS      # root_linear_velocity
    std[3] /= FEAT_BIAS        # root_y
    std[259:263] /= FEAT_BIAS  # foot_contact

    return mean, std


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load and save each split
    split_names = {}
    for split in ["train", "val", "test"]:
        print(f"\n=== Processing {split} ===")
        df = load_split(split)
        print(f"  {len(df)} samples loaded")
        names = save_samples(df)
        split_names[split] = names

        # Write split file
        split_file = OUT_DIR / f"{split}.txt"
        split_file.write_text("\n".join(names) + "\n")
        print(f"  {split}.txt written ({len(names)} entries)")

    # Compute Mean/Std from train split only
    print("\n=== Computing Mean/Std ===")
    mean, std = compute_mean_std(split_names["train"])

    np.save(OUT_DIR / "Mean.npy", mean)
    np.save(OUT_DIR / "Std.npy", std)
    print(f"Mean shape: {mean.shape}, Std shape: {std.shape}")
    print(f"Mean range: [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"Std range:  [{std.min():.6f}, {std.max():.4f}]")

    # Summary
    total = sum(len(v) for v in split_names.values())
    print(f"\nDone! Total samples: {total}")
    print(f"  train: {len(split_names['train'])}")
    print(f"  val:   {len(split_names['val'])}")
    print(f"  test:  {len(split_names['test'])}")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
