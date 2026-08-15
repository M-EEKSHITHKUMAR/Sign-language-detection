"""
preprocess_upperbody.py
Extracts only upper body landmarks (no face, no legs):
  - Left hand:  21 landmarks × 2 (x,y) = 42
  - Right hand: 21 landmarks × 2 (x,y) = 42
  - Upper pose: 15 landmarks × 2 (x,y) = 30
  Total: 114 features per frame

Upper body pose landmarks kept (from MediaPipe 33 pose landmarks):
  0  = nose
  11 = left shoulder
  12 = right shoulder
  13 = left elbow
  14 = right elbow
  15 = left wrist
  16 = right wrist
  17 = left pinky
  18 = right pinky
  19 = left index
  20 = right index
  21 = left thumb
  22 = right thumb
  23 = left hip
  24 = right hip

Usage:
    python preprocess_upperbody.py --csv data/dataset_small.csv \
                                    --output data/landmarks_ub
"""

import os
import csv
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

NUM_HAND = 21
NUM_POSE = 33

# Only keep these pose landmark indices (upper body)
UPPER_BODY_POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
NUM_UPPER_POSE      = len(UPPER_BODY_POSE_IDX)   # 15

# Total features: (21 + 21 + 15) × 2 = 114
FEATURE_DIM = (NUM_HAND + NUM_HAND + NUM_UPPER_POSE) * 2


def parquet_to_upperbody(parquet_path: str) -> np.ndarray:
    df = pd.read_parquet(parquet_path)
    df = df[df["type"].isin(["left_hand", "right_hand", "pose"])]

    frames = sorted(df["frame"].unique())
    if len(frames) == 0:
        return np.zeros((1, FEATURE_DIM), dtype=np.float32)

    sequence = []
    for frame in frames:
        frame_df = df[df["frame"] == frame]

        # Left hand x,y
        lh_df = frame_df[frame_df["type"] == "left_hand"].sort_values("landmark_index")
        lh = lh_df[["x", "y"]].values.astype(np.float32) \
             if len(lh_df) == NUM_HAND else np.zeros((NUM_HAND, 2), dtype=np.float32)

        # Right hand x,y
        rh_df = frame_df[frame_df["type"] == "right_hand"].sort_values("landmark_index")
        rh = rh_df[["x", "y"]].values.astype(np.float32) \
             if len(rh_df) == NUM_HAND else np.zeros((NUM_HAND, 2), dtype=np.float32)

        # Upper body pose x,y only
        pose_df = frame_df[frame_df["type"] == "pose"].sort_values("landmark_index")
        if len(pose_df) >= NUM_POSE:
            all_pose = pose_df[["x", "y"]].values.astype(np.float32)
            pose_ub  = all_pose[UPPER_BODY_POSE_IDX]   # (15, 2)
        else:
            pose_ub = np.zeros((NUM_UPPER_POSE, 2), dtype=np.float32)

        frame_vec = np.concatenate([lh.flatten(), rh.flatten(), pose_ub.flatten()])
        sequence.append(frame_vec)

    sequence = np.array(sequence, dtype=np.float32)   # (T, 114)
    sequence = np.nan_to_num(sequence, nan=0.0)

    # Normalize relative to nose
    # Pose block starts at (21+21)*2 = 84
    # Nose is UPPER_BODY_POSE_IDX[0]=0, so it's at index 84,85 in the vector
    nose_x = sequence[:, 84]
    nose_y = sequence[:, 85]
    valid  = (np.abs(nose_x) + np.abs(nose_y)) > 0

    if valid.any():
        nx = nose_x[valid].mean()
        ny = nose_y[valid].mean()
        for i in range(0, FEATURE_DIM, 2):
            sequence[:, i]   -= nx
            sequence[:, i+1] -= ny

    return sequence


def preprocess_all(csv_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    seen, tasks = set(), []
    for row in rows:
        p = row["path"]
        if p in seen:
            continue
        seen.add(p)
        out_name = f"{row['participant']}_{row['sequence_id']}.npy"
        out_path = os.path.join(output_dir, out_name)
        tasks.append((p, out_path, row))

    print(f"Processing {len(tasks)} files...")
    print(f"Feature dim: {FEATURE_DIM} (upper body only, x,y)")
    success, failed = 0, 0

    for parquet_path, out_path, row in tqdm(tasks):
        if os.path.exists(out_path):
            success += 1
            continue
        try:
            seq = parquet_to_upperbody(parquet_path)
            np.save(out_path, seq)
            success += 1
        except Exception as e:
            failed += 1

    print(f"\n=== Preprocessing Summary ===")
    print(f"  Feature dim : {FEATURE_DIM}")
    print(f"  Breakdown   : hands({NUM_HAND}+{NUM_HAND}) + upper_pose({NUM_UPPER_POSE}) × 2(x,y)")
    print(f"  Successful  : {success}")
    print(f"  Failed      : {failed}")
    print(f"  Output      : {output_dir}")

    # Update CSV with npy paths
    updated = []
    for row in rows:
        out_name = f"{row['participant']}_{row['sequence_id']}.npy"
        row = dict(row)
        row["npy_path"] = os.path.join(output_dir, out_name)
        updated.append(row)

    updated_csv = csv_path.replace(".csv", "_ub_processed.csv")
    with open(updated_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=updated[0].keys())
        writer.writeheader()
        writer.writerows(updated)

    print(f"  Updated CSV : {updated_csv}")
    print(f"\nNext steps:")
    print(f"  python train_ub.py --csv {updated_csv} --output models/asl_model_ub.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    default="data/dataset_small.csv")
    parser.add_argument("--output", default="data/landmarks_ub")
    args = parser.parse_args()
    preprocess_all(args.csv, args.output)
