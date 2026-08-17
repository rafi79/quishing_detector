"""
predict_char_cnn.py
--------------------
End-to-end inference using the trained character-level model instead of the
classical lexical-feature classifier: QR image -> decoded URL -> character
encoding -> CharCNN/CharBiLSTM -> verdict.

Mirrors src/predict.py's CLI so you can compare the two side by side on the
same inputs.

Usage:
    python3 dl/predict_char_cnn.py samples/phishing1.png
    python3 dl/predict_char_cnn.py --url "http://paypal-verify.xyz/login"
    python3 dl/predict_char_cnn.py --model lstm samples/legit1.png
"""

import os
import sys
import argparse

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from qr_utils import decode_qr           # noqa: E402
from dataset_url import encode_url        # noqa: E402
from char_models import CharCNN, CharBiLSTM  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_model(model_name: str):
    ckpt_path = os.path.join(MODEL_DIR, f"char_{model_name}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"No checkpoint at {ckpt_path}. Train it first with:\n"
            f"  python3 dl/train_char_cnn.py --model {model_name}"
        )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_cls = CharCNN if ckpt["model_type"] == "cnn" else CharBiLSTM
    model = model_cls()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("max_len", 200)


def classify_url(url: str, model, max_len: int) -> dict:
    x = encode_url(url, max_len).unsqueeze(0)  # (1, max_len)
    with torch.no_grad():
        logit = model(x)
        prob = torch.sigmoid(logit).item()

    verdict = "PHISHING" if prob >= 0.5 else "LEGITIMATE"
    risk_level = "HIGH" if prob >= 0.75 else "MEDIUM" if prob >= 0.4 else "LOW"

    return {
        "url": url,
        "verdict": verdict,
        "phishing_probability": round(prob, 4),
        "risk_level": risk_level,
    }


def classify_qr_image(image_path: str, model, max_len: int) -> dict:
    decoded = decode_qr(image_path)
    if not decoded:
        return {"error": "No QR code detected in image."}
    result = classify_url(decoded[0], model, max_len)
    result["decoded_from_qr"] = True
    return result


def main():
    ap = argparse.ArgumentParser(description="QR phishing detection (char-level DL model)")
    ap.add_argument("image", nargs="?", help="Path to QR code image")
    ap.add_argument("--url", help="Classify a raw URL directly (skip QR decode)")
    ap.add_argument("--model", choices=["cnn", "lstm"], default="cnn")
    args = ap.parse_args()

    model, max_len = load_model(args.model)

    if args.url:
        result = classify_url(args.url, model, max_len)
    elif args.image:
        result = classify_qr_image(args.image, model, max_len)
    else:
        ap.error("Provide either an image path or --url")

    print(f"\nModel     : char_{args.model}")
    print(f"URL       : {result.get('url')}")
    print(f"Verdict   : {result.get('verdict')}")
    print(f"Risk      : {result.get('risk_level')}  (score: {result.get('phishing_probability')})")


if __name__ == "__main__":
    main()
