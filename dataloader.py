import os
import csv
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import defaultdict

SEQUENCE_LEN = 64


# ─── Augmentation ─────────────────────────────────────────────────────────────

def time_warp(seq: np.ndarray, sigma: float = 0.15) -> np.ndarray:
    T = len(seq)
    new_T = int(T * random.uniform(1 - sigma, 1 + sigma))
    new_T = max(new_T, 10)
    idx = np.linspace(0, T - 1, new_T)
    return np.array([seq[int(round(min(i, T - 1)))] for i in idx])


def spatial_noise(seq: np.ndarray, sigma: float = 0.005) -> np.ndarray:
    return seq + np.random.normal(0, sigma, seq.shape).astype(np.float32)


def horizontal_flip(seq: np.ndarray) -> np.ndarray:
    flipped = seq.copy()

    # Negate X coordinates (every 3rd index: x,y,z assumed)
    for i in range(0, seq.shape[1], 3):
        flipped[:, i] *= -1

    # Swap left ↔ right hand (if structure matches)
    if seq.shape[1] >= 126:
        flipped[:, 0:63], flipped[:, 63:126] = (
            seq[:, 63:126].copy(),
            seq[:, 0:63].copy(),
        )

    return flipped


def random_scale(seq: np.ndarray, sigma: float = 0.1) -> np.ndarray:
    scale = random.uniform(1 - sigma, 1 + sigma)
    return seq * scale


def random_rotation_2d(seq: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    angle = np.radians(random.uniform(-max_angle, max_angle))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotated = seq.copy()

    for i in range(0, seq.shape[1], 3):
        x = seq[:, i].copy()
        y = seq[:, i + 1].copy()
        rotated[:, i] = cos_a * x - sin_a * y
        rotated[:, i + 1] = sin_a * x + cos_a * y

    return rotated


# ─── Dataset ──────────────────────────────────────────────────────────────────

class ASLDataset(Dataset):
    def __init__(self, csv_path: str, split: str = "train",
                 seq_len: int = SEQUENCE_LEN, augment: bool = True):
        self.seq_len = seq_len
        self.augment = augment and (split == "train")

        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        self.samples = []
        for row in rows:
            if row["split"] != split:
                continue

            npy_path = row.get("npy_path", "")
            if not npy_path or not os.path.exists(npy_path):
                continue

            self.samples.append({
                "npy_path": npy_path,
                "label_index": int(row["label_index"]),
                "sign": row["sign"],
            })

        print(f"[{split:5s}] {len(self.samples)} samples")

        # ✅ AUTO-DETECT FEATURE DIM
        if len(self.samples) > 0:
            sample_seq = np.load(self.samples[0]["npy_path"])
            self.feature_dim = sample_seq.shape[1]
        else:
            self.feature_dim = 114  # fallback

        print(f"[{split}] feature_dim = {self.feature_dim}")

    def __len__(self):
        return len(self.samples)

    def _pad_or_truncate(self, seq: np.ndarray) -> np.ndarray:
        T = len(seq)

        if T >= self.seq_len:
            start = (T - self.seq_len) // 2
            return seq[start: start + self.seq_len]

        pad = np.zeros((self.seq_len - T, self.feature_dim), dtype=np.float32)
        return np.concatenate([seq, pad], axis=0)

    def __getitem__(self, idx):
        s = self.samples[idx]
        seq = np.load(s["npy_path"]).astype(np.float32)

        if self.augment:
            if random.random() < 0.6:
                seq = time_warp(seq)
            if random.random() < 0.5:
                seq = horizontal_flip(seq)
            if random.random() < 0.5:
                seq = spatial_noise(seq)
            if random.random() < 0.4:
                seq = random_scale(seq)
            if random.random() < 0.4:
                seq = random_rotation_2d(seq)

        seq = self._pad_or_truncate(seq)

        return (
            torch.tensor(seq, dtype=torch.float32),
            torch.tensor(s["label_index"], dtype=torch.long),
        )

    def get_labels(self):
        return [s["label_index"] for s in self.samples]


# ─── Factory ──────────────────────────────────────────────────────────────────

def get_dataloaders(csv_path: str, batch_size: int = 64,
                    seq_len: int = SEQUENCE_LEN, num_workers: int = 0,
                    use_sampler: bool = True):

    # ✅ FIXED LABEL MAP LOGIC
    label_map_path = csv_path.replace(".csv", "_label_map.json")

    if not os.path.exists(label_map_path):
        print("⚠️ Label map not found, using fallback")
        label_map_path = "data/dataset_small_label_map.json"

    with open(label_map_path, encoding="utf-8") as f:
        label_map = json.load(f)

    num_classes = len(label_map)

    # Use processed CSV if exists
    proc_csv = csv_path.replace(".csv", "_processed.csv")
    use_csv = proc_csv if os.path.exists(proc_csv) else csv_path

    train_ds = ASLDataset(use_csv, "train", seq_len, augment=True)
    val_ds   = ASLDataset(use_csv, "val",   seq_len, augment=False)
    test_ds  = ASLDataset(use_csv, "test",  seq_len, augment=False)

    sampler = None
    if use_sampler and len(train_ds) > 0:
        labels = train_ds.get_labels()
        counts = defaultdict(int)

        for l in labels:
            counts[l] += 1

        weights = [1.0 / counts[l] for l in labels]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True
    )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, num_classes, label_map


# ─── Test ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_loader, val_loader, test_loader, num_classes, label_map = get_dataloaders(
        "data/dataset_small_ub_processed.csv", batch_size=8
    )

    print(f"Classes: {num_classes}")
    x, y = next(iter(train_loader))
    print(f"x: {x.shape}  y: {y.shape}")