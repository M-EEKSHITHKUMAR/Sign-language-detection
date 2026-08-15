"""
Step 6: Evaluate trained model
Shows Accuracy, Precision, Recall, F1 + per-class report + confusion matrix

Usage:
    python evaluate.py --model models/asl_model.pt --csv data/dataset.csv
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from collections import defaultdict

from dataloader import get_dataloaders
from model import ASLTransformer, ASLRecognizer


def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt             = torch.load(args.model, map_location=device)
    label_map        = ckpt["label_map"]
    idx_to_sign      = {v: k for k, v in label_map.items()}
    num_classes      = ckpt["num_classes"]
    use_transformer  = ckpt.get("use_transformer", True)

    model_state = ckpt["model_state"]
    if "proj.weight" in model_state:
        input_dim = model_state["proj.weight"].shape[1]
    elif "norm.weight" in model_state:
        input_dim = model_state["norm.weight"].shape[0]
    else:
        input_dim = ckpt.get("input_dim", 225)

    if use_transformer:
        model = ASLTransformer(input_dim=input_dim, d_model=256, nhead=8,
                               num_layers=4, num_classes=num_classes, dropout=0.3)
    else:
        model = ASLRecognizer(input_dim=input_dim, hidden_dim=256, num_layers=2,
                              num_classes=num_classes, dropout=0.4)

    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    _, _, test_loader, _, _ = get_dataloaders(args.csv, batch_size=64)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x      = x.to(device)
            logits = model(x)
            all_preds.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(y.tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    classes    = sorted(set(all_labels.tolist()))

    # Overall accuracy
    accuracy = (all_preds == all_labels).mean()

    # Per-class TP FP FN
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for true, pred in zip(all_labels, all_preds):
        if true == pred:
            tp[true] += 1
        else:
            fp[pred] += 1
            fn[true] += 1

    per_class = {}
    for c in classes:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        rec  = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "sign":      idx_to_sign.get(c, str(c)),
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
            "support":   int((all_labels == c).sum()),
        }

    total   = len(all_labels)
    w_prec  = sum(per_class[c]["precision"] * per_class[c]["support"] for c in classes) / total
    w_rec   = sum(per_class[c]["recall"]    * per_class[c]["support"] for c in classes) / total
    w_f1    = sum(per_class[c]["f1"]        * per_class[c]["support"] for c in classes) / total
    m_prec  = np.mean([per_class[c]["precision"] for c in classes])
    m_rec   = np.mean([per_class[c]["recall"]    for c in classes])
    m_f1    = np.mean([per_class[c]["f1"]        for c in classes])

    print(f"\n{'='*65}")
    print(f"  EVALUATION REPORT — {os.path.basename(args.model)}")
    print(f"{'='*65}")
    print(f"\n  Accuracy          : {accuracy*100:.2f}%")
    print(f"  Weighted Precision : {w_prec*100:.2f}%")
    print(f"  Weighted Recall    : {w_rec*100:.2f}%")
    print(f"  Weighted F1-Score  : {w_f1*100:.2f}%")
    print(f"  Macro Precision    : {m_prec*100:.2f}%")
    print(f"  Macro Recall       : {m_rec*100:.2f}%")
    print(f"  Macro F1-Score     : {m_f1*100:.2f}%")
    print(f"  Test samples       : {total}")
    print(f"  Classes            : {num_classes}")

    # Top 10 best and worst
    sorted_by_f1 = sorted(per_class.items(), key=lambda x: -x[1]["f1"])
    print(f"\n  Top 10 best signs:")
    print(f"  {'Sign':20s} {'Precision':>10} {'Recall':>10} {'F1':>10} {'N':>6}")
    print(f"  {'-'*58}")
    for c, d in sorted_by_f1[:10]:
        print(f"  {d['sign']:20s} {d['precision']:10.4f} {d['recall']:10.4f} {d['f1']:10.4f} {d['support']:6d}")

    print(f"\n  Bottom 10 worst signs:")
    print(f"  {'Sign':20s} {'Precision':>10} {'Recall':>10} {'F1':>10} {'N':>6}")
    print(f"  {'-'*58}")
    for c, d in sorted_by_f1[-10:]:
        print(f"  {d['sign']:20s} {d['precision']:10.4f} {d['recall']:10.4f} {d['f1']:10.4f} {d['support']:6d}")

    print(f"\n  {'-'*58}")
    print(f"  {'Weighted Avg':20s} {w_prec:10.4f} {w_rec:10.4f} {w_f1:10.4f} {total:6d}")
    print(f"  {'Macro Avg':20s} {m_prec:10.4f} {m_rec:10.4f} {m_f1:10.4f}")

    # Save report
    os.makedirs("eval", exist_ok=True)
    report = {
        "accuracy":          round(float(accuracy), 4),
        "weighted_precision": round(float(w_prec),   4),
        "weighted_recall":    round(float(w_rec),     4),
        "weighted_f1":        round(float(w_f1),      4),
        "macro_precision":    round(float(m_prec),    4),
        "macro_recall":       round(float(m_rec),     4),
        "macro_f1":           round(float(m_f1),      4),
        "per_class": {d["sign"]: {"precision": d["precision"], "recall": d["recall"],
                                   "f1": d["f1"], "support": d["support"]}
                      for d in per_class.values()},
    }
    with open("eval/report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved -> eval/report.json")

    # Confusion matrix
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        N        = min(40, num_classes)
        top_c    = sorted(classes, key=lambda c: -per_class[c]["support"])[:N]
        names    = [per_class[c]["sign"] for c in top_c]
        remap    = {c: i for i, c in enumerate(top_c)}
        matrix   = np.zeros((N, N), dtype=int)
        for true, pred in zip(all_labels, all_preds):
            if true in remap and pred in remap:
                matrix[remap[true]][remap[pred]] += 1

        fig, ax = plt.subplots(figsize=(16, 14))
        sns.heatmap(matrix, annot=False, xticklabels=names,
                    yticklabels=names, cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix (top {N} signs)")
        plt.tight_layout()
        plt.savefig("eval/confusion_matrix.png", dpi=150)
        print(f"  Confusion matrix -> eval/confusion_matrix.png")
    except ImportError:
        print("  pip install matplotlib seaborn for confusion matrix")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/asl_model.pt")
    parser.add_argument("--csv",   default="data/dataset.csv")
    args = parser.parse_args()
    evaluate(args)
