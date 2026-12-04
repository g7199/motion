"""
PyTorch Dataset for preprocessed HumanML3D motion data.

Loads per-sample .npy motions, applies Mean/Std normalization,
and handles variable-length sequences via crop/pad.

Usage:
    conda run -n mdm python text_to_motion/data/dataset.py
"""

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader


DEFAULT_DATA_DIR = Path(__file__).parent.parent / "dataset"


def whole_captions(path):
    """The indices (among the non-empty lines, as common.caption counts them) of a clip's captions that describe the
    whole clip: time tags 0#0 (or missing / NaN), as HumanML3D marks them."""
    if not Path(path).exists():
        return []
    out = []
    for i, line in enumerate(l for l in Path(path).read_text().splitlines() if l.strip()):
        p = line.strip().split("#")
        try:
            f, t = float(p[2]), float(p[3])
        except (IndexError, ValueError):
            f, t = 0.0, 0.0
        if (np.isnan(f) or f == 0.0) and (np.isnan(t) or t == 0.0):
            out.append(i)
    return out


class HumanML3DDataset(Dataset):
    def __init__(self, split="train", max_motion_len=196, min_motion_len=40, data_dir=None,
                 short_clip_aug_prob=0.5, trim_calibration=False, all_captions=False):
        """trim_calibration: cut the reviewed calibration poses (data/calibration.py) off the clips' starts;
        self.captions = {clip: caption index} for the trimmed clips whose training caption is not the first.
        all_captions: self.caption_pool = {clip: [caption indices]}: the clip reads one of its whole-clip captions at
        random each time (a caption time-tagged to a part of the clip describes only that part), not only the first.
        A trimmed clip and a clip whose first frame has both upper arms raised keep the one caption they read without
        it: whether a text asks for the raised start was reviewed for that caption (data/calibration.py)."""
        self.split = split
        self.max_motion_len = max_motion_len
        self.min_motion_len = min_motion_len
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        # Probability of random-cropping short clips (train only)
        self.short_clip_aug_prob = short_clip_aug_prob

        # Load Mean / Std
        self.mean = np.load(self.data_dir / "Mean.npy")  # (263,)
        self.std = np.load(self.data_dir / "Std.npy")      # (263,)

        # Load sample names from split file, filter by min_motion_len
        split_file = self.data_dir / f"{split}.txt"
        all_names = split_file.read_text().strip().split("\n")

        self.names = []
        self.lengths = []
        self.starts, self.captions, self.caption_pool = {}, {}, {}
        cuts = {}
        if trim_calibration:
            from data.calibration import reviewed
            cuts = reviewed()
        if all_captions:
            from data.calibration import RAISED, arms
        motions_dir = self.data_dir / "motions"
        for name in all_names:
            path = motions_dir / f"{name}.npy"
            # Read only the shape without loading the full array
            m = np.load(path, mmap_mode="r")
            t = m.shape[0]
            if name.lstrip("M") in cuts:                 # a mirror "M<clip>" takes its original's entry
                s, k = cuts[name.lstrip("M")]
                self.starts[name] = s
                t -= s
                if k:
                    self.captions[name] = k
            if t >= min_motion_len:
                self.names.append(name)
                self.lengths.append(t)
                if all_captions and name not in self.starts and not (arms(np.asarray(m[:1], np.float64))[0] >= RAISED).all():
                    pool = whole_captions(self.data_dir / "texts" / f"{name}.txt")
                    if pool:
                        self.caption_pool[name] = pool

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        motion = np.load(self.data_dir / "motions" / f"{name}.npy")  # (T, 263)
        if name in self.starts:
            motion = motion[self.starts[name]:]

        # Normalize
        motion = (motion - self.mean) / self.std

        T, D = motion.shape

        if T > self.max_motion_len:
            # Long clip: always random-crop during train
            if self.split == "train":
                start = np.random.randint(0, T - self.max_motion_len + 1)
            else:
                start = 0
            motion = motion[start : start + self.max_motion_len]
            length = self.max_motion_len
        else:
            # Short clip: randomly crop a sub-sequence during train
            if self.split == "train" and np.random.random() < self.short_clip_aug_prob:
                crop_len = np.random.randint(self.min_motion_len, T + 1)
                start = np.random.randint(0, T - crop_len + 1)
                motion = motion[start : start + crop_len]
                length = crop_len
            else:
                length = T

            padded = np.zeros((self.max_motion_len, D), dtype=np.float32)
            padded[:length] = motion[:length]
            motion = padded

        motion = torch.from_numpy(motion.astype(np.float32))  # (max_motion_len, 263)
        return motion, length, name


def collate_fn(batch):
    """Collate with trimming to batch-max length for memory efficiency."""
    motions, lengths, names = zip(*batch)
    motions = torch.stack(motions)       # (B, max_motion_len, 263)
    lengths = torch.tensor(lengths)      # (B,)
    batch_max = lengths.max().item()
    motions = motions[:, :batch_max, :]  # (B, batch_max, 263)
    return motions, lengths, list(names)


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        ds = HumanML3DDataset(split=split)
        print(f"{split}: {len(ds)} samples (after filtering)")

    # DataLoader sanity check on train split
    ds = HumanML3DDataset(split="train")
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    motions, lengths, names = next(iter(loader))

    print(f"\nBatch shape: {motions.shape}, dtype: {motions.dtype}")
    print(f"Lengths: min={lengths.min().item()}, max={lengths.max().item()}")

    # Check normalization range (non-padded region of first sample)
    m0 = motions[0, : lengths[0]]
    print(f"Normalized value range: [{m0.min().item():.3f}, {m0.max().item():.3f}]")

    # Check that padded region is zero
    if lengths[0] < motions.shape[1]:
        pad_region = motions[0, lengths[0] :]
        assert (pad_region == 0).all(), "Padded region contains non-zero values!"
        print("Padded region is all zeros: OK")
    else:
        print("No padding for first sample (was cropped)")
