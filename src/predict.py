"""
predict.py
----------
End-to-end inference pipeline:
    QR code image -> decoded URL -> lexical features -> ML model -> verdict

This is the module a mobile/web app would call after scanning a QR code.

Usage:
    python3 src/predict.py path/to/qr_image.png
    python3 src/predict.py --url "http://some-url.com"   # skip QR decoding
"""

import os
import sys
import json
import argparse
import joblib
import pandas as pd

from qr_utils import decode_qr
from url_features import extract_features, FEATURE_NAMES

# Resolve model paths relative to this file's location so the script works
# regardless of the current working directory it's invoked from.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR = os.path.join(_BASE_DIR, "..", "models")

MODEL_TYPE_PATH = os.path.join(_MODEL_DIR, "model_type.json")
XGB_MODEL_PATH = os.path.join(_MODEL_DIR, "url_classifier_xgb.json")
JOBLIB_MODEL_PATH = os.path.join(_MODEL_DIR, "url_classifier.joblib")
SCALER_PATH = os.path.join(_MODEL_DIR, "scaler.joblib")
FEATURE_NAMES_PATH = os.path.join(_MODEL_DIR, "feature_names.joblib")


def load_pipeline():
    # Prefer XGBoost's native format when that was the best model -- see
    # train_model.py for why (joblib-pickled XGBoost models aren't
    # guaranteed to load across different xgboost versions).
    model_type = "sklearn"
    if os.path.exists(MODEL_TYPE_PATH):
        with open(MODEL_TYPE_PATH) as f:
            model_type = json.load(f).get("model_type", "sklearn")

    if model_type == "xgboost" and os.path.exists(XGB_MODEL_PATH):
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(XGB_MODEL_PATH)
    else:
        model = joblib.load(JOBLIB_MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    return model, scaler, feature_names


def classify_url(url: str, model, scaler, feature_names) -> dict:
    feats = extract_features(url)
    X = pd.DataFrame([feats], columns=feature_names)

    needs_scaling = model.__class__.__name__ == "LogisticRegression"
    X_input = scaler.transform(X) if needs_scaling else X

    pred = model.predict(X_input)[0]
    proba = model.predict_proba(X_input)[0][1] if hasattr(model, "predict_proba") else float(pred)

    verdict = "PHISHING" if pred == 1 else "LEGITIMATE"
    risk_level = (
        "HIGH" if proba >= 0.75 else
        "MEDIUM" if proba >= 0.4 else
        "LOW"
    )

    # Human-readable reasons pulled from the strongest known indicators
    reasons = []
    if feats["has_ip_address"]:
        reasons.append("URL uses a raw IP address instead of a domain name")
    if feats["is_shortener"]:
        reasons.append("URL uses a known shortening service (destination hidden)")
    if feats["has_suspicious_keyword"]:
        reasons.append(f"Contains {feats['num_suspicious_keywords']} phishing-associated keyword(s)")
    if feats["suspicious_tld"]:
        reasons.append("Uses a top-level domain frequently abused in phishing")
    if feats["num_subdomains"] >= 3:
        reasons.append("Unusually high number of subdomains")
    if feats["host_entropy"] > 4.0:
        reasons.append("Domain name has high randomness/entropy (possible obfuscation)")
    if not feats["has_https"]:
        reasons.append("No HTTPS encryption detected")
    if not reasons:
        reasons.append("No strong individual red flags; verdict based on overall pattern")

    return {
        "url": url,
        "verdict": verdict,
        "phishing_probability": round(float(proba), 4),
        "risk_level": risk_level,
        "reasons": reasons,
        "features": feats,
    }


def classify_qr_image(image_path: str, model, scaler, feature_names) -> dict:
    decoded = decode_qr(image_path)
    if not decoded:
        return {"error": "No QR code detected in image."}
    # Analyze the first decoded payload (a QR normally encodes one URL)
    url = decoded[0]
    result = classify_url(url, model, scaler, feature_names)
    result["decoded_from_qr"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description="QR phishing detection")
    parser.add_argument("image", nargs="?", help="Path to QR code image")
    parser.add_argument("--url", help="Classify a raw URL directly (skip QR decode)")
    args = parser.parse_args()

    model, scaler, feature_names = load_pipeline()

    if args.url:
        result = classify_url(args.url, model, scaler, feature_names)
    elif args.image:
        result = classify_qr_image(args.image, model, scaler, feature_names)
    else:
        parser.error("Provide either an image path or --url")

    print(f"\nURL       : {result.get('url')}")
    print(f"Verdict   : {result.get('verdict')}")
    print(f"Risk      : {result.get('risk_level')}  (score: {result.get('phishing_probability')})")
    print("Reasons   :")
    for r in result.get("reasons", []):
        print(f"  - {r}")


if __name__ == "__main__":
    main()
