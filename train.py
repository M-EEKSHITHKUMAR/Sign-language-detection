"""
Step 5: Training Script — Google ASL Signs
Optimised training with:
  - Transformer model (better accuracy than LSTM)
  - Cosine LR with warmup
  - Label smoothing
  - Weighted random sampler (handles class imbalance)
  - Mixed precision (if GPU available)
  - Early stopping
  - Accuracy, Precision, Recall, F1 logging

Usage:
    python train.py --csv data/dataset.csv --epochs 100 --output models/asl_model.pt

Expected accuracy: 70-85% on Google ASL Signs (250 classes)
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
from model import build_model, count_parameters


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(all_preds, all_labels, num_classes):
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    classes    = list(range(num_classes))

    accuracy = (all_preds == all_labels).mean()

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
    for c in classes:
        sup  = int((all_labels == c).sum())
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        rec  = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(sup)

    total     = len(all_labels)
    w_prec    = sum(p * s for p, s in zip(precisions, supports)) / total
    w_rec     = sum(r * s for r, s in zip(recalls, supports)) / total
    w_f1      = sum(f * s for f, s in zip(f1s, supports)) / total

    return {
        "accuracy":  round(float(accuracy), 4),
        "precision": round(float(w_prec),   4),
        "recall":    round(float(w_rec),     4),
        "f1":        round(float(w_f1),      4),
    }


# ─── LR Warmup + Cosine decay ─────────────────────────────────────────────────

def get_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─── Train one epoch ──────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    loss_sum, all_preds, all_labels = 0.0, [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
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

    n       = len(all_labels)
    metrics = compute_metrics(all_preds, all_labels, model.classifier[-1].out_features
                               if hasattr(model, 'classifier') else 250)
    return loss_sum / n, metrics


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

    n       = len(all_labels)
    metrics = compute_metrics(all_preds, all_labels, num_classes)
    return loss_sum / n, metrics


# ─── Main ─────────────────────────────────────────────────────────────────────

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, num_classes, label_map = get_dataloaders(
        csv_path=args.csv,
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    use_transformer = device == "cuda" or args.transformer
    model = build_model(num_classes=num_classes, device=device,
                        use_transformer=use_transformer)
    print(f"Model: {'Transformer' if use_transformer else 'BiLSTM'}")
    print(f"Parameters: {count_parameters(model):,}  |  Classes: {num_classes}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = get_scheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)
    scaler    = torch.amp.GradScaler("cuda") if device == "cuda" else None

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    best_val_acc  = 0.0
    patience_ctr  = 0
    history       = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_m = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss,   val_m   = eval_epoch(model, val_loader, criterion, device, num_classes)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch, "lr": round(lr, 6),
            "train_loss": round(train_loss, 4), **{f"train_{k}": v for k, v in train_m.items()},
            "val_loss":   round(val_loss, 4),   **{f"val_{k}":   v for k, v in val_m.items()},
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
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "num_classes": num_classes,
                "label_map":   label_map,
                "val_accuracy": val_m["accuracy"],
                "val_f1":      val_m["f1"],
                "use_transformer": use_transformer,
            }, args.output)
            print(f"  ✓ Saved best model  val_accuracy={val_m['accuracy']*100:.1f}%  "
                  f"val_f1={val_m['f1']*100:.1f}%")
            patience_ctr = 0
        else:
            patience_ctr += 1

        if patience_ctr >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    # Save history
    history_path = args.output.replace(".pt", "_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Final test
    print("\n=== Final Test Evaluation ===")
    ckpt = torch.load(args.output, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_m = eval_epoch(model, test_loader, criterion, device, num_classes)

    print(f"\n  Test Loss      : {test_loss:.4f}")
    print(f"  Accuracy       : {test_m['accuracy']*100:.2f}%")
    print(f"  Precision      : {test_m['precision']*100:.2f}%")
    print(f"  Recall         : {test_m['recall']*100:.2f}%")
    print(f"  F1-Score       : {test_m['f1']*100:.2f}%")
    print(f"\nBest model saved: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",         default="data/dataset.csv")
    parser.add_argument("--output",      default="models/asl_model.pt")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--batch_size",  type=int,   default=64)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--patience",    type=int,   default=15)
    parser.add_argument("--workers",     type=int,   default=0)
    parser.add_argument("--transformer", action="store_true",
                        help="Force transformer model even on CPU")
    args = parser.parse_args()
    train(args)
