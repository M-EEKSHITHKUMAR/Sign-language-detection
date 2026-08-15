"""
train_ub.py — Training with Upper Body landmarks (114 features)
No face, no legs — only hands + upper body pose (x,y only)

Usage:
    python train_ub.py --csv data/dataset_small_ub_processed.csv \
                        --epochs 100 \
                        --batch_size 64 \
                        --output models/asl_model_ub.pt
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import defaultdict

from dataloader import get_dataloaders
from model import ASLTransformer, ASLRecognizer, count_parameters

FEATURE_DIM_UB = 114   # (21+21+15) × 2


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(all_preds, all_labels, num_classes):
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy   = (all_preds == all_labels).mean()

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for true, pred in zip(all_labels, all_preds):
        if true == pred:
            tp[true] += 1
        else:
            fp[pred] += 1
            fn[true] += 1

    precisions, recalls, f1s, supports = [], [], [], []
    for c in range(num_classes):
        sup  = int((all_labels == c).sum())
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        rec  = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(sup)

    total  = len(all_labels)
    w_prec = sum(p * s for p, s in zip(precisions, supports)) / total
    w_rec  = sum(r * s for r, s in zip(recalls,   supports)) / total
    w_f1   = sum(f * s for f, s in zip(f1s,       supports)) / total

    return {
        "accuracy":  round(float(accuracy), 4),
        "precision": round(float(w_prec),   4),
        "recall":    round(float(w_rec),     4),
        "f1":        round(float(w_f1),      4),
    }


def get_scheduler(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(model, loader, optimizer, criterion, device, num_classes, scaler=None):
    model.train()
    loss_sum, all_preds, all_labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if scaler:
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss   = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss   = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        loss_sum += loss.item() * x.size(0)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(y.cpu().tolist())
    return loss_sum / len(all_labels), compute_metrics(all_preds, all_labels, num_classes)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device, num_classes):
    model.eval()
    loss_sum, all_preds, all_labels = 0.0, [], []
    for x, y in loader:
        x, y   = x.to(device), y.to(device)
        logits = model(x)
        loss   = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(y.cpu().tolist())
    return loss_sum / len(all_labels), compute_metrics(all_preds, all_labels, num_classes)


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device       : {device}")
    print(f"Feature dim  : {FEATURE_DIM_UB} (hands + upper body, x,y only)")

    train_loader, val_loader, test_loader, num_classes, label_map = get_dataloaders(
        csv_path=args.csv, batch_size=args.batch_size, num_workers=0,
    )

    # Build model with input_dim=114
    use_transformer = device == "cuda" or args.transformer
    if use_transformer:
        model = ASLTransformer(
            input_dim=FEATURE_DIM_UB,
            d_model=256, nhead=8, num_layers=4,
            num_classes=num_classes,
            dropout=0.3, dim_feedforward=512,
        )
    else:
        model = ASLRecognizer(
            input_dim=FEATURE_DIM_UB,
            hidden_dim=256, num_layers=2,
            num_classes=num_classes, dropout=0.4,
        )

    model = model.to(device)
    print(f"Model        : {'Transformer' if use_transformer else 'BiLSTM'}")
    print(f"Parameters   : {count_parameters(model):,}")
    print(f"Classes      : {num_classes}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = get_scheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)
    scaler    = torch.amp.GradScaler("cuda") if device == "cuda" else None

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    best_val_acc = 0.0
    patience_ctr = 0
    history      = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_m = train_epoch(model, train_loader, optimizer, criterion,
                                          device, num_classes, scaler)
        val_loss,   val_m   = eval_epoch(model, val_loader, criterion, device, num_classes)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_m.items()},
            **{f"val_{k}":   v for k, v in val_m.items()},
        })

        print(
            f"Epoch {epoch:4d}/{args.epochs} | "
            f"Train Loss {train_loss:.3f}  Acc {train_m['accuracy']*100:.1f}%  "
            f"F1 {train_m['f1']*100:.1f}% | "
            f"Val Loss {val_loss:.3f}  Acc {val_m['accuracy']*100:.1f}%  "
            f"F1 {val_m['f1']*100:.1f}%  LR {lr:.5f}"
        )

        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "num_classes":     num_classes,
                "label_map":       label_map,
                "val_accuracy":    val_m["accuracy"],
                "val_f1":          val_m["f1"],
                "use_transformer": use_transformer,
                "input_dim":       FEATURE_DIM_UB,
                "feature_mode":    "upper_body_2d",
            }, args.output)
            print(f"  ✓ Saved  val_accuracy={val_m['accuracy']*100:.1f}%  "
                  f"val_f1={val_m['f1']*100:.1f}%")
            patience_ctr = 0
        else:
            patience_ctr += 1

        if patience_ctr >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    # Save history
    with open(args.output.replace(".pt", "_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Final test evaluation
    print("\n=== Final Test Evaluation (Upper Body 2D) ===")
    ckpt = torch.load(args.output, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_m = eval_epoch(model, test_loader, criterion, device, num_classes)

    print(f"\n  Feature mode : upper body 2D ({FEATURE_DIM_UB} features)")
    print(f"  Test Loss    : {test_loss:.4f}")
    print(f"  Accuracy     : {test_m['accuracy']*100:.2f}%")
    print(f"  Precision    : {test_m['precision']*100:.2f}%")
    print(f"  Recall       : {test_m['recall']*100:.2f}%")
    print(f"  F1-Score     : {test_m['f1']*100:.2f}%")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",         default="data/dataset_small_ub_processed.csv")
    parser.add_argument("--output",      default="models/asl_model_ub.pt")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--batch_size",  type=int,   default=64)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--patience",    type=int,   default=15)
    parser.add_argument("--transformer", action="store_true")
    args = parser.parse_args()
    train(args)
