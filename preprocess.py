"""
Step 2: Preprocess Parquet → NPY
Reads each parquet file, extracts hand + pose landmarks,
normalizes, and saves as .npy file.

No MediaPipe needed — landmarks are already in the parquet files!

Parquet columns:
    frame, row_id, type, landmark_index, x, y, z
    type: 'left_hand', 'right_hand', 'pose', 'face'

Usage:
    python preprocess.py --csv data/dataset.csv --output data/landmarks
"""

import os
import csv
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

# We use only hands + pose (drop face to reduce noise)
# left_hand:  21 landmarks
# right_hand: 21 landmarks
# pose:       33 landmarks
# Total: 75 landmarks × 3 = 225 features per frame

NUM_HAND = 21
NUM_POSE = 33
FEATURE_DIM = (NUM_HAND + NUM_HAND + NUM_POSE) * 3   # 225


def parquet_to_sequence(parquet_path: str) -> np.ndarray:
    """
    Read one parquet file and return (T, 225) landmark array.
    Handles missing landmarks by filling zeros.
    """
    df = pd.read_parquet(parquet_path)

    # Keep only hands and pose
    df = df[df["type"].isin(["left_hand", "right_hand", "pose"])]

    frames = sorted(df["frame"].unique())
    if len(frames) == 0:
        return np.zeros((1, FEATURE_DIM), dtype=np.float32)

    sequence = []
    for frame in frames:
        frame_df = df[df["frame"] == frame]

        # Left hand
        lh_df = frame_df[frame_df["type"] == "left_hand"].sort_values("landmark_index")
        if len(lh_df) == NUM_HAND:
            lh = lh_df[["x", "y", "z"]].values.astype(np.float32)
        else:
            lh = np.zeros((NUM_HAND, 3), dtype=np.float32)

        # Right hand
        rh_df = frame_df[frame_df["type"] == "right_hand"].sort_values("landmark_index")
        if len(rh_df) == NUM_HAND:
            rh = rh_df[["x", "y", "z"]].values.astype(np.float32)
        else:
            rh = np.zeros((NUM_HAND, 3), dtype=np.float32)

        # Pose
        pose_df = frame_df[frame_df["type"] == "pose"].sort_values("landmark_index")
        if len(pose_df) >= NUM_POSE:
            pose = pose_df[["x", "y", "z"]].values[:NUM_POSE].astype(np.float32)
        else:
            pose = np.zeros((NUM_POSE, 3), dtype=np.float32)

        frame_vec = np.concatenate([lh.flatten(), rh.flatten(), pose.flatten()])
        sequence.append(frame_vec)

    sequence = np.array(sequence, dtype=np.float32)   # (T, 225)

    # Fill NaNs
    sequence = np.nan_to_num(sequence, nan=0.0)

    # Normalize relative to nose (pose landmark 0 = index 126-128)
    nose = sequence[:, 126:129].copy()
    valid = np.abs(nose).sum(axis=1) > 0
    if valid.any():
        nose_mean = nose[valid].mean(axis=0)
        for i in range(0, FEATURE_DIM, 3):
            sequence[:, i]   -= nose_mean[0]
            sequence[:, i+1] -= nose_mean[1]
            sequence[:, i+2] -= nose_mean[2]

    return sequence


def preprocess_all(csv_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Deduplicate by path
    seen  = set()
    tasks = []
    for row in rows:
        p = row["path"]
        if p in seen:
            continue
        seen.add(p)
        # Use sequence_id as filename
        out_name = f"{row['participant']}_{row['sequence_id']}.npy"
        out_path = os.path.join(output_dir, out_name)
        tasks.append((p, out_path))

    print(f"Processing {len(tasks)} parquet files...")
    success, failed = 0, 0

    for parquet_path, out_path in tqdm(tasks):
        if os.path.exists(out_path):
            success += 1
            continue
        try:
            seq = parquet_to_sequence(parquet_path)
            np.save(out_path, seq)
            success += 1
        except Exception as e:
            failed += 1

    print(f"\n=== Preprocessing Summary ===")
    print(f"  Successful: {success}")
    print(f"  Failed:     {failed}")
    print(f"  Output:     {output_dir}")

    # Update CSV with npy paths
    updated = []
    for row in rows:
        out_name = f"{row['participant']}_{row['sequence_id']}.npy"
        row["npy_path"] = os.path.join(output_dir, out_name)
        updated.append(row)

    updated_csv = csv_path.replace(".csv", "_processed.csv")
    with open(updated_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=updated[0].keys())
        writer.writeheader()
        writer.writerows(updated)
    print(f"  Updated CSV: {updated_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    default="data/dataset.csv")
    parser.add_argument("--output", default="data/landmarks")
    args = parser.parse_args()
    preprocess_all(args.csv, args.output)
