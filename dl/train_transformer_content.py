"""
train_transformer_content.py
-----------------------------
Fine-tunes a small transformer (DistilBERT) to classify webpage content
(HTML/text) as phishing or legitimate -- the content-analysis layer
described in the paper's architecture diagram, now actually trained rather
than rule-based.

*** RUN THIS ON KAGGLE (or Colab), NOT on the local sandbox that built the
    rest of this repo. *** It needs two things the sandbox does not have:
      1. Internet access to the Hugging Face Hub (to download the dataset
         and the pretrained DistilBERT weights).
      2. A real GPU -- fine-tuning a transformer on CPU is impractically
         slow even for a small model.

Kaggle setup:
  1. New Notebook -> Settings -> Accelerator: GPU T4 x2 (or x1) -> Internet: On
  2. pip install -q transformers datasets accelerate
  3. Upload this file (or paste it into a cell) and run:
         python3 train_transformer_content.py --epochs 2

Dataset: ealvaradob/phishing-dataset ("web" config) on the HF Hub --
80K-instance corpus of legitimate/phishing webpages, each row containing
the raw page text and a 0/1 label. See the dataset card for provenance:
https://huggingface.co/datasets/ealvaradob/phishing-dataset
"""

import os
import time
import argparse
import json

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256  # DistilBERT max is 512; 256 keeps memory/time reasonable for HTML/text
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    t0 = time.time()
    n = 0
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())
            n += len(labels)
    infer_ms = (time.time() - t0) * 1000 / max(n, 1)

    preds = (np.array(all_probs) >= 0.5).astype(int)
    labels = np.array(all_labels)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, all_probs) if len(set(labels)) > 1 else float("nan"),
        "infer_ms": infer_ms,
    }


def main():
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup,
    )
    from datasets import load_dataset as hf_load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--limit", type=int, default=None,
                     help="Subsample rows for a quick run, e.g. --limit 5000")
    args = ap.parse_args()

    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("WARNING: no GPU detected. This script is intended for a "
              "Kaggle/Colab GPU runtime -- CPU fine-tuning will be very slow.")

    print("Downloading dataset from Hugging Face Hub (web/HTML config)...")
    ds = hf_load_dataset("ealvaradob/phishing-dataset", "web", trust_remote_code=True)
    df = ds["train"].to_pandas()
    print(f"Loaded {len(df)} labeled webpage samples.")

    if args.limit:
        df = df.sample(min(len(df), args.limit), random_state=42).reset_index(drop=True)

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    print(f"Loading tokenizer/model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    train_ds = TextDataset(train_df["text"], train_df["label"], tokenizer)
    test_ds = TextDataset(test_df["text"], test_df["label"], tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        t0 = time.time()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += out.loss.item()
            n_batches += 1
        elapsed = time.time() - t0
        val = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{args.epochs} | loss={total_loss/n_batches:.4f} | "
              f"time={elapsed:.1f}s | val_acc={val['accuracy']:.4f} "
              f"val_f1={val['f1']:.4f} val_auc={val['roc_auc']:.4f}")

    final_metrics = evaluate(model, test_loader, device)
    final_metrics["model"] = "distilbert_content"
    final_metrics["params"] = n_params
    print("\nFinal test metrics:", json.dumps(final_metrics, indent=2))

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, "distilbert_content")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    with open(os.path.join(MODEL_DIR, "distilbert_content_metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Saved model -> {save_path}")


if __name__ == "__main__":
    main()
