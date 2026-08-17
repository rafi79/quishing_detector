"""
app.py
------
Local web demo backend. Loads your actual trained models (classical
lexical-feature models, char-CNN/BiLSTM, and optionally the LLM URL
reasoning model) and serves predictions from all of them side by side for
a given URL or QR code image.

Run from the project root:
    pip install -r webapp/requirements-webapp.txt
    python3 webapp/app.py

Then open http://localhost:5000 in your browser.

Design notes:
- Classical + char-level models load once at startup (fast, small).
- The LLM (Qwen2.5-1.5B) is lazy-loaded only on first use of the
  "Explain" feature, since it's a much bigger download/load and most
  quick checks don't need it -- keeps app startup fast.
- Every model is optional: if a checkpoint isn't present (e.g. you
  haven't trained char-BiLSTM, or don't want to wait for the LLM
  download), that section just doesn't appear in the results rather than
  erroring out.
"""

import os
import sys
import io
import json

import joblib
import pandas as pd
import torch
from flask import Flask, request, jsonify, render_template
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(BASE_DIR, "..")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "dl"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "dl", "llm"))

from url_features import extract_features, FEATURE_NAMES  # noqa: E402
from qr_utils import decode_qr  # noqa: E402
from dataset_url import encode_url, MAX_LEN  # noqa: E402
from char_models import CharCNN, CharBiLSTM  # noqa: E402

app = Flask(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Model loading (classical + char-level at startup; LLM lazy on first use)
# ---------------------------------------------------------------------------

_state = {
    "classical_model": None, "scaler": None, "feature_names": None,
    "char_cnn": None, "char_lstm": None,
    "llm_model": None, "llm_tokenizer": None,
}


def load_classical():
    # Prefer XGBoost's native format when that was the best model -- joblib-
    # pickled XGBoost models embed a C-level buffer that isn't guaranteed to
    # load across different xgboost versions (this is what caused the
    # "input stream corrupted" crash if you hit it before this fix).
    model_type_path = os.path.join(MODEL_DIR, "model_type.json")
    xgb_path = os.path.join(MODEL_DIR, "url_classifier_xgb.json")
    joblib_path = os.path.join(MODEL_DIR, "url_classifier.joblib")

    model_type = "sklearn"
    if os.path.exists(model_type_path):
        with open(model_type_path) as f:
            model_type = json.load(f).get("model_type", "sklearn")

    if model_type == "xgboost" and os.path.exists(xgb_path):
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(xgb_path)
        _state["classical_model"] = model
    elif os.path.exists(joblib_path):
        _state["classical_model"] = joblib.load(joblib_path)
    else:
        print("  classical model: not found, skipping")
        return

    _state["scaler"] = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    _state["feature_names"] = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
    print(f"  classical model: loaded ({_state['classical_model'].__class__.__name__})")


def load_char_model(name: str, model_cls):
    path = os.path.join(MODEL_DIR, f"char_{name}.pt")
    if not os.path.exists(path):
        print(f"  char_{name}: not found, skipping")
        return None
    ckpt = torch.load(path, map_location=DEVICE)
    model = model_cls().to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"  char_{name}: loaded")
    return model


def load_all_startup_models():
    print("Loading models...")
    load_classical()
    _state["char_cnn"] = load_char_model("cnn", CharCNN)
    _state["char_lstm"] = load_char_model("lstm", CharBiLSTM)
    print("Startup model loading complete.\n")


def get_llm():
    """Lazy-load the LLM only when /api/explain is first called."""
    if _state["llm_model"] is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("Loading LLM (Qwen2.5-1.5B-Instruct) for the first time -- this may take a while...")
        MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
        _state["llm_tokenizer"] = AutoTokenizer.from_pretrained(MODEL_ID)
        _state["llm_model"] = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
        ).to(DEVICE)
        _state["llm_model"].eval()
        print("LLM loaded.")
    return _state["llm_model"], _state["llm_tokenizer"]


# ---------------------------------------------------------------------------
# Per-model inference
# ---------------------------------------------------------------------------

def predict_classical(url: str):
    if _state["classical_model"] is None:
        return None
    feats = extract_features(url)
    X = pd.DataFrame([feats])[_state["feature_names"]]
    model = _state["classical_model"]
    needs_scaling = model.__class__.__name__ == "LogisticRegression"
    X_input = _state["scaler"].transform(X) if needs_scaling else X
    proba = model.predict_proba(X_input)[0][1] if hasattr(model, "predict_proba") else float(model.predict(X_input)[0])

    reasons = []
    if feats["has_ip_address"]:
        reasons.append("URL uses a raw IP address instead of a domain name")
    if feats["is_shortener"]:
        reasons.append("URL uses a known shortening service (destination hidden)")
    if feats["has_suspicious_keyword"]:
        reasons.append(f"Contains {feats['num_suspicious_keywords']} phishing-associated keyword(s)")
    if feats["suspicious_tld"]:
        reasons.append("Uses a top-level domain frequently abused in phishing")
    if feats["host_entropy"] > 4.0:
        reasons.append("Domain name has high randomness/entropy")
    if not reasons:
        reasons.append("No strong individual red flags; verdict based on overall pattern")

    return {
        "model_name": model.__class__.__name__,
        "probability": round(float(proba), 4),
        "verdict": "PHISHING" if proba >= 0.5 else "LEGITIMATE",
        "reasons": reasons,
    }


def predict_char(url: str, model_key: str, display_name: str):
    model = _state[model_key]
    if model is None:
        return None
    x = encode_url(url, MAX_LEN).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    return {
        "model_name": display_name,
        "probability": round(prob, 4),
        "verdict": "PHISHING" if prob >= 0.5 else "LEGITIMATE",
    }


def explain_with_llm(url: str) -> str:
    model, tokenizer = get_llm()
    system_prompt = (
        "You are a cybersecurity assistant that judges whether a URL belongs "
        "to a genuine, well-known legitimate service, brand, or payment "
        "provider, or whether it looks like a fake/suspicious link designed "
        "to impersonate one. Look for signs of impersonation: misspelled or "
        "altered brand names, extra hyphens/subdomains wrapped around a "
        "brand name, unusual top-level domains, raw IP addresses, and URL "
        "shorteners hiding the real destination.\n\n"
        "Reply in exactly this format:\n"
        "VERDICT: LEGITIMATE or SUSPICIOUS\n"
        "REASON: one or two sentences, referring to specifics of the URL."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Judge this URL, which was decoded from a QR code:\n\n{url}"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=120, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "classical": _state["classical_model"] is not None,
        "char_cnn": _state["char_cnn"] is not None,
        "char_lstm": _state["char_lstm"] is not None,
        "llm_loaded": _state["llm_model"] is not None,
        "device": str(DEVICE),
    })


@app.route("/api/analyze", methods=["POST"])
def analyze():
    url = None

    if "image" in request.files and request.files["image"].filename:
        img_bytes = request.files["image"].read()
        tmp_path = os.path.join(BASE_DIR, "_tmp_upload.png")
        with open(tmp_path, "wb") as f:
            f.write(img_bytes)
        try:
            decoded = decode_qr(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        if not decoded:
            return jsonify({"error": "No QR code detected in the uploaded image."}), 400
        url = decoded[0]
    else:
        data = request.get_json(silent=True) or {}
        url = data.get("url", "").strip()

    if not url:
        return jsonify({"error": "Provide a URL or upload a QR code image."}), 400

    results = {
        "url": url,
        "classical": predict_classical(url),
        "char_cnn": predict_char(url, "char_cnn", "CharCNN"),
        "char_lstm": predict_char(url, "char_lstm", "CharBiLSTM"),
    }
    return jsonify(results)


@app.route("/api/explain", methods=["POST"])
def explain():
    data = request.get_json(silent=True) or {}
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "No URL provided."}), 400
    try:
        explanation = explain_with_llm(url)
    except Exception as e:
        return jsonify({"error": f"LLM explanation failed: {e}"}), 500
    return jsonify({"url": url, "explanation": explanation})


if __name__ == "__main__":
    load_all_startup_models()
    app.run(debug=True, port=5000, use_reloader=False)
