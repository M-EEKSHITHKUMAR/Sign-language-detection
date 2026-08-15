"""
Step 1: Prepare Google ASL Signs Dataset
Reads train.csv and sign_to_prediction_index_map.json,
creates a clean dataset.csv with train/val/test splits.

Dataset structure after download:
    asl-signs/
    ├── train.csv                          <- path, participant_id, sequence_id, sign
    ├── sign_to_prediction_index_map.json  <- sign -> label index
    └── train_landmark_files/
        └── {participant_id}/
            └── {sequence_id}.parquet      <- landmark data

Usage:
    python prepare_dataset.py --data asl-signs --output data/dataset.csv
"""

import os
import json
import csv
import argparse
import pandas as pd
from collections import defaultdict
import random


def prepare_dataset(data_dir: str, output_csv: str):
    train_csv   = os.path.join(data_dir, "train.csv")
    sign_map    = os.path.join(data_dir, "sign_to_prediction_index_map.json")

    # Load sign -> index map
    with open(sign_map) as f:
        label_map = json.load(f)
    print(f"Total signs (classes): {len(label_map)}")

    # Load train.csv
    df = pd.read_csv(train_csv)
    print(f"Total samples in train.csv: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")

    # Build full path for each parquet file
    rows = []
    missing = 0
    for _, row in df.iterrows():
        path       = row["path"]                              # relative path like train_landmark_files/1/1.parquet
        full_path  = os.path.join(data_dir, path)
        sign       = row["sign"]
        label_idx  = label_map.get(sign, -1)

        if not os.path.exists(full_path):
            missing += 1
            continue

        rows.append({
            "path":        full_path,
            "sign":        sign,
            "label_index": label_idx,
            "participant": row.get("participant_id", 0),
            "sequence_id": row.get("sequence_id", 0),
        })

    print(f"Found {len(rows)} valid samples ({missing} missing)")

    # Train/val/test split — 80/10/10 per sign
    random.seed(42)
    by_sign = defaultdict(list)
    for r in rows:
        by_sign[r["sign"]].append(r)

    final_rows   = []
    split_counts = defaultdict(int)

    for sign, sign_rows in by_sign.items():
        random.shuffle(sign_rows)
        n       = len(sign_rows)
        n_train = max(1, int(n * 0.80))
        n_val   = max(1, int(n * 0.10))

        for i, r in enumerate(sign_rows):
            if i < n_train:
                r["split"] = "train"
            elif i < n_train + n_val:
                r["split"] = "val"
            else:
                r["split"] = "test"
            split_counts[r["split"]] += 1
            final_rows.append(r)

    # Save CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "sign", "label_index", "participant", "sequence_id", "split"]
        )
        writer.writeheader()
        writer.writerows(final_rows)

    # Save label map
    label_map_path = output_csv.replace(".csv", "_label_map.json")
    with open(label_map_path, "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"\n=== Dataset Summary ===")
    print(f"  Signs (classes) : {len(label_map)}")
    print(f"  Total samples   : {len(final_rows)}")
    print(f"  Train           : {split_counts['train']}")
    print(f"  Val             : {split_counts['val']}")
    print(f"  Test            : {split_counts['test']}")
    print(f"  Avg per sign    : {len(final_rows) // len(label_map)}")
    print(f"\nSaved -> {output_csv}")
    print(f"Saved -> {label_map_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="asl-signs",       help="Path to asl-signs folder")
    parser.add_argument("--output", default="data/dataset.csv")
    args = parser.parse_args()
    prepare_dataset(args.data, args.output)
