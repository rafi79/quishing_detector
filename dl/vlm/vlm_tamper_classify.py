"""
vlm_tamper_classify.py
------------------------
Zero-shot QR tamper detection using a small vision-language model
(Moondream2, ~1.8B params -- fits comfortably on a 6GB GPU, no fine-tuning
needed or possible since we have no real labeled tamper data, see README).

This is NOT a trained classifier like the char-CNN/XGBoost models -- it's
prompted zero-shot on each image and evaluated against the synthetic
dataset from tamper_data_gen.py. Treat results as a proof-of-concept
signal, not a benchmark-grade number (see dl/vlm/README.md).

*** RUN THIS ON YOUR LOCAL GPU OR KAGGLE, NOT the sandbox that built the
    rest of this repo *** -- it needs Hugging Face Hub access to download
    model weights, which this development sandbox does not have.

Setup:
    pip install transformers torch pillow einops

Usage:
    python3 dl/vlm/tamper_data_gen.py --n_per_class 60   # if not already run
    python3 dl/vlm/vlm_tamper_classify.py
"""

import os
import json
import time
import argparse

import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATASET_DIR = os.path.join(os.path.dirname(__file__), "tamper_dataset")
MODEL_ID = "vikhyatk/moondream2"

PROMPT = (
    "Look at this image of a QR code. A normal, unmodified QR code has "
    "exactly one continuous black-and-white square module grid with three "
    "large square corner markers, all part of a single flat pattern.\n\n"
    "Question: does this image show that single unified pattern, or does "
    "it show a second, separate patch of pattern -- with its own visible "
    "edge, border, shadow, or rotation different from the rest -- layered "
    "on top of the main code, like a sticker stuck onto it?\n\n"
    "Reply with exactly one word on the first line: SINGLE or LAYERED. "
    "Then explain what you actually see in one sentence."
)


MODEL_REVISION = "2025-06-21"  # pin for reproducibility; the model updates frequently


def load_model(device):
    from transformers import AutoModelForCausalLM
    print(f"Loading {MODEL_ID}@{MODEL_REVISION} (first run downloads ~3.7GB)...")
    # NOTE: Moondream's API changed since older tutorials/snippets -- current
    # releases use a single model.query(image, question) call rather than
    # separate encode_image() + answer_question() + a standalone tokenizer.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map={"": device.type},
    )
    model.eval()
    return model


def parse_response(answer: str) -> str:
    """
    Parse the VLM's free-text answer into a clean/tampered label.
    Small VLMs don't always follow the requested one-word format, so this
    handles verbose responses too -- with a negation check first, since a
    naive substring search for "layered"/"tamper" would wrongly match
    phrases like "no signs of tampering" or "not layered" as positive.
    """
    if not answer or not answer.strip():
        return "clean"

    text = answer.strip()
    first_line = text.splitlines()[0].strip().upper()

    # Strict case: model followed the requested format exactly.
    if first_line in ("SINGLE", "LAYERED"):
        return "tampered" if first_line == "LAYERED" else "clean"
    if first_line in ("TAMPERED", "CLEAN"):  # backward-compat with the older prompt
        return "tampered" if first_line == "TAMPERED" else "clean"

    # Fallback for verbose responses: check negation phrasing before the
    # generic keyword match, since these should count as CLEAN despite
    # containing "tamper"/"layer" as a substring.
    lower = text.lower()
    negation_patterns = [
        "no sign", "no evidence", "not tampered", "not appear tampered",
        "does not appear", "doesn't appear", "appears clean", "looks clean",
        "seems clean", "untampered", "no tampering", "not been tampered",
        "single unified", "single, unified", "not layered", "no layering",
        "not overlapping", "single pattern", "single continuous",
    ]
    if any(p in lower for p in negation_patterns):
        return "clean"

    return "tampered" if ("tamper" in lower or "layered" in lower or "overlap" in lower) else "clean"


def classify_image(model, image_path: str) -> dict:
    image = Image.open(image_path).convert("RGB")
    answer = model.query(image, PROMPT)["answer"]
    return {"raw_response": answer, "prediction": parse_response(answer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Only classify the first N of each class (quick test)")
    args = ap.parse_args()

    labels_path = os.path.join(DATASET_DIR, "labels.json")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(
            f"No dataset at {labels_path}. Generate it first:\n"
            f"  python3 dl/vlm/tamper_data_gen.py --n_per_class 60"
        )
    with open(labels_path) as f:
        records = json.load(f)

    if args.limit:
        clean = [r for r in records if r["label"] == "clean"][:args.limit]
        tampered = [r for r in records if r["label"] == "tampered"][:args.limit]
        records = clean + tampered

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = load_model(device)

    results = []
    t0 = time.time()
    for i, rec in enumerate(records):
        img_path = os.path.join(DATASET_DIR, "images", rec["file"])
        out = classify_image(model, img_path)
        results.append({**rec, **out})
        print(f"[{i+1}/{len(records)}] {rec['file']} | true={rec['label']:9s} "
              f"| pred={out['prediction']:9s} | {out['raw_response'][:60].splitlines()[0] if out['raw_response'] else ''}")

    elapsed = time.time() - t0
    y_true = [1 if r["label"] == "tampered" else 0 for r in results]
    y_pred = [1 if r["prediction"] == "tampered" else 0 for r in results]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "avg_inference_s": elapsed / len(results),
        "n_samples": len(results),
        "model": "moondream2_zeroshot",
    }

    print("\n=== Zero-shot VLM tamper detection results (SYNTHETIC data) ===")
    print(json.dumps(metrics, indent=2))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_true, y_pred))

    out_path = os.path.join(DATASET_DIR, "vlm_results.json")
    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "per_sample": results}, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
