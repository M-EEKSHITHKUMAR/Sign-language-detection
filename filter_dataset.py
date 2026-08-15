"""
filter_dataset.py
Filters dataset to top N signs with most videos.
This reduces preprocessing time and dataset size significantly.

Usage:
    python filter_dataset.py --csv data/dataset.csv \
                              --signs 50 \
                              --output data/dataset_small.csv

Time estimates after filtering:
    50  signs → ~2 hrs preprocessing, ~1 hr training
    100 signs → ~4 hrs preprocessing, ~2 hrs training
"""

import os
import csv
import json
import argparse
from collections import defaultdict
import random


def filter_dataset(input_csv: str, output_csv: str,
                   n_signs: int = 50, max_per_sign: int = 200):

    with open(input_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Count videos per sign
    sign_counts = defaultdict(list)
    for row in rows:
        sign_counts[row["sign"]].append(row)

    print(f"Original: {len(rows)} samples, {len(sign_counts)} signs")

    # Pick top N signs by video count
    top_signs = sorted(sign_counts, key=lambda s: -len(sign_counts[s]))[:n_signs]
    print(f"Selected top {n_signs} signs")

    # Build filtered rows with max_per_sign limit
    random.seed(42)
    filtered = []
    new_label_map = {}
    label_idx = 0

    split_counts = defaultdict(int)
    for sign in sorted(top_signs):
        new_label_map[sign] = label_idx
        sign_rows = sign_counts[sign]
        random.shuffle(sign_rows)

        # Limit videos per sign
        sign_rows = sign_rows[:max_per_sign]

        # Re-assign splits: 80/10/10
        n       = len(sign_rows)
        n_train = max(1, int(n * 0.80))
        n_val   = max(1, int(n * 0.10))

        for i, row in enumerate(sign_rows):
            row = dict(row)
            row["label_index"] = label_idx
            if i < n_train:
                row["split"] = "train"
            elif i < n_train + n_val:
                row["split"] = "val"
            else:
                row["split"] = "test"
            split_counts[row["split"]] += 1
            filtered.append(row)

        label_idx += 1

    # Save filtered CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=filtered[0].keys())
        writer.writeheader()
        writer.writerows(filtered)

    # Save new label map
    label_map_path = output_csv.replace(".csv", "_label_map.json")
    with open(label_map_path, "w") as f:
        json.dump(new_label_map, f, indent=2)

    print(f"\n=== Filtered Dataset ===")
    print(f"  Signs   : {len(new_label_map)}")
    print(f"  Total   : {len(filtered)}")
    print(f"  Train   : {split_counts['train']}")
    print(f"  Val     : {split_counts['val']}")
    print(f"  Test    : {split_counts['test']}")
    print(f"  Per sign: ~{len(filtered) // len(new_label_map)} videos")
    print(f"\nSaved -> {output_csv}")
    print(f"Saved -> {label_map_path}")

    print(f"\nSelected signs:")
    for s in sorted(top_signs):
        print(f"  {s}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",          default="data/dataset.csv")
    parser.add_argument("--output",       default="data/dataset_small.csv")
    parser.add_argument("--signs",        type=int, default=50,
                        help="Number of signs to keep")
    parser.add_argument("--max_per_sign", type=int, default=200,
                        help="Max videos per sign")
    args = parser.parse_args()
    filter_dataset(args.csv, args.output, args.signs, args.max_per_sign)
