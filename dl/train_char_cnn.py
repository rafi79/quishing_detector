"""
train_char_cnn.py
------------------
Trains and evaluates the character-level CNN and BiLSTM models on the same
debiased, class-weighted URL dataset used for the classical models
(src/train_model.py), so results are directly comparable.

Run from the project root (quishing_detector/):
    python3 dl/train_char_cnn.py --model cnn --epochs 3
    python3 dl/train_char_cnn.py --model lstm --epochs 3

On a 6GB laptop GPU or a Kaggle T4, this trains the full ~410K-URL dataset
in a few minutes per epoch. On CPU-only (e.g. this sandbox), use --limit to
sanity-check on a subset first.
"""

import os
import sys
import time
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from train_model import load_dataset, AUGMENTATION_WEIGHT  # noqa: E402
from dataset_url import URLCharDataset, MAX_LEN              # noqa: E402
from char_models import CharCNN, CharBiLSTM                  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    t0 = time.time()
    n = 0
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(y.numpy().tolist())
            n += len(y)
    infer_ms_per_sample = (time.time() - t0) * 1000 / max(n, 1)

    preds = (np.array(all_probs) >= 0.5).astype(int)
    labels = np.array(all_labels).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, all_probs) if len(set(labels)) > 1 else float("nan"),
        "infer_ms": infer_ms_per_sample,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "lstm"], default="cnn")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=None,
                     help="Subsample this many rows total for a quick sanity run (e.g. on CPU).")
    args = ap.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    print("Loading dataset (shared with classical pipeline)...")
    df = load_dataset()
    if args.limit:
        # Keep class balance while subsampling for a fast smoke test, and
        # crucially always keep the homepage-debiasing augmentation rows in
        # full (they're a tiny ~2K slice of the ~346K legitimate class and
        # would otherwise be diluted away by a naive random sample -- the
        # same bias this augmentation was added to fix in the first place).
        bad = df[df.y == 1]
        good_all = df[df.y == 0]
        good_aug = good_all[good_all.is_augmented]
        good_orig = good_all[~good_all.is_augmented]

        n_each = args.limit // 2
        n_bad = min(len(bad), n_each)
        n_good_orig = max(min(len(good_orig), n_each - len(good_aug)), 0)

        df = pd.concat([
            bad.sample(n_bad, random_state=42),
            good_aug,
            good_orig.sample(n_good_orig, random_state=42),
        ]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Dataset size: {len(df)} | class balance:\n{df.y.value_counts()}")

    sw = np.where(df["is_augmented"].values, AUGMENTATION_WEIGHT, 1.0)

    # .to_numpy(dtype=object) instead of .values: on newer pandas versions
    # that store strings in an Arrow-backed array by default, sklearn's
    # internal fancy-indexing can't index .values directly and raises a
    # TypeError. Forcing a plain numpy object array avoids that.
    urls_all = df["url"].astype(str).to_numpy(dtype=object)
    y_all = df["y"].to_numpy(dtype=int)

    urls_train, urls_test, y_train, y_test, w_train, w_test = train_test_split(
        urls_all, y_all, sw,
        test_size=0.2, random_state=42, stratify=y_all,
    )

    train_ds = URLCharDataset(urls_train, y_train, w_train)
    test_ds = URLCharDataset(urls_test, y_test, w_test)

    # WeightedRandomSampler (with replacement) instead of relying only on
    # loss-weighting: this GUARANTEES augmented homepage rows show up
    # proportionally often in every epoch's batches, rather than depending
    # on their correct *expected* contribution averaging out over many
    # epochs -- which in practice was not enough to overcome the model's
    # learned bias at full dataset scale (see dl/README.md "Known issue").
    sampler = WeightedRandomSampler(
        weights=w_train.astype("float64"), num_samples=len(w_train), replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = (CharCNN() if args.model == "cnn" else CharBiLSTM()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} | params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()  # sampler now handles augmentation emphasis; no need to double-weight the loss too

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        t0 = time.time()
        for x, y, w in train_loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        elapsed = time.time() - t0
        val_metrics = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{args.epochs} | loss={total_loss / n_batches:.4f} | "
              f"time={elapsed:.1f}s | val_acc={val_metrics['accuracy']:.4f} "
              f"val_f1={val_metrics['f1']:.4f} val_auc={val_metrics['roc_auc']:.4f}")

    final_metrics = evaluate(model, test_loader, device)
    final_metrics["model"] = f"char_{args.model}"
    final_metrics["params"] = n_params
    print("\nFinal test metrics:", json.dumps(final_metrics, indent=2))

    os.makedirs(MODEL_DIR, exist_ok=True)
    ckpt_path = os.path.join(MODEL_DIR, f"char_{args.model}.pt")
    torch.save({"state_dict": model.state_dict(), "model_type": args.model,
                "max_len": MAX_LEN}, ckpt_path)
    print(f"Saved model -> {ckpt_path}")

    metrics_path = os.path.join(MODEL_DIR, f"char_{args.model}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
