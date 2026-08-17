"""
vlm_payment_link_check.py
---------------------------
A more grounded reformulation of the VLM module: instead of pixel-level
tamper forensics (which vlm_tamper_classify.py found small VLMs cannot do
reliably -- see dl/vlm/README.md), this decodes the QR code's URL
deterministically (using the same reliable OpenCV decoder as the rest of
this project), then asks the VLM to REASON about whether that URL belongs
to a genuine, known payment/brand domain or looks like an impersonation --
a knowledge/reasoning task, which plays to a VLM's strengths far better
than resolving dense QR module patterns does.

The QR image itself is still shown to the model too, so it can flag
obvious visual tampering as a secondary signal, but the URL-legitimacy
judgment is the primary task here.

Evaluated on the same 6 real sample QR codes used to test the classical
and char-CNN models (samples/legit1-3.png, samples/phishing1-3.png), so
results are directly comparable across every model in this project.

*** RUN THIS ON YOUR LOCAL GPU (Moondream weights are likely already
    cached from the tamper-detection module) ***

Usage:
    python3 dl/vlm/vlm_payment_link_check.py
    python3 dl/vlm/vlm_payment_link_check.py --image path/to/qr.png  # single image
"""

import os
import sys
import json
import argparse

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from qr_utils import decode_qr  # noqa: E402

MODEL_ID = "vikhyatk/moondream2"
MODEL_REVISION = "2025-06-21"

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "samples")
# Ground truth for the existing project-wide sample set, so this module's
# results are directly comparable to the classical/char-CNN models' results
# on the exact same 6 QR codes.
SAMPLE_LABELS = {
    "legit1.png": "legitimate", "legit2.png": "legitimate", "legit3.png": "legitimate",
    "phishing1.png": "suspicious", "phishing2.png": "suspicious", "phishing3.png": "suspicious",
}

PROMPT_TEMPLATE = (
    "This image shows a QR code. It has been decoded and encodes the "
    "following URL:\n\n{url}\n\n"
    "Task: judge whether this URL belongs to a genuine, well-known, "
    "legitimate service or brand (for example a real payment provider, "
    "bank, or major company's official domain), OR whether it looks like "
    "a fake or suspicious link designed to impersonate one -- for example "
    "a misspelled or altered brand name, extra hyphens or subdomains "
    "added around a brand name, an unusual top-level domain, a raw IP "
    "address instead of a domain name, or a URL-shortening service hiding "
    "the real destination.\n\n"
    "Also glance at the QR code image itself for any obvious visual signs "
    "of physical tampering, such as a sticker or patch pasted over part "
    "of it, though the URL judgment is the main thing to focus on.\n\n"
    "Reply with exactly one word on the first line: LEGITIMATE or "
    "SUSPICIOUS. Then explain your reasoning in one or two sentences, "
    "referring to specifics of the URL."
)


def load_model(device):
    from transformers import AutoModelForCausalLM
    print(f"Loading {MODEL_ID}@{MODEL_REVISION}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map={"": device.type},
    )
    model.eval()
    return model


def parse_response(answer: str) -> str:
    """Same negation-aware parsing approach as vlm_tamper_classify.py, adapted
    to the LEGITIMATE/SUSPICIOUS vocabulary."""
    if not answer or not answer.strip():
        return "suspicious"  # fail safe: no answer should not count as a clean bill of health

    text = answer.strip()
    first_line = text.splitlines()[0].strip().upper()

    if first_line in ("LEGITIMATE", "SUSPICIOUS"):
        return first_line.lower()

    lower = text.lower()
    negation_patterns = [
        "not legitimate", "not appear legitimate", "does not appear legitimate",
        "doesn't appear legitimate", "looks suspicious", "appears suspicious",
        "seems suspicious", "looks fake", "appears fake", "not genuine",
    ]
    if any(p in lower for p in negation_patterns):
        return "suspicious"

    positive_patterns = ["legitimate", "genuine", "appears real", "looks real", "official domain"]
    if any(p in lower for p in positive_patterns) and "suspicious" not in lower and "fake" not in lower:
        return "legitimate"

    return "suspicious"  # fail safe default for ambiguous responses


def classify_qr(model, image_path: str) -> dict:
    decoded = decode_qr(image_path)
    if not decoded:
        return {"error": "No QR code detected in image.", "prediction": None}
    url = decoded[0]

    image = Image.open(image_path).convert("RGB")
    prompt = PROMPT_TEMPLATE.format(url=url)
    answer = model.query(image, prompt)["answer"]

    return {"url": url, "raw_response": answer, "prediction": parse_response(answer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="Classify a single QR image instead of the full sample set")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = load_model(device)

    if args.image:
        result = classify_qr(model, args.image)
        print(f"\nURL       : {result.get('url')}")
        print(f"Verdict   : {result.get('prediction')}")
        print(f"Reasoning : {result.get('raw_response')}")
        return

    if not os.path.isdir(SAMPLES_DIR):
        raise FileNotFoundError(f"Samples directory not found: {SAMPLES_DIR}")

    results = []
    correct = 0
    for fname, true_label in SAMPLE_LABELS.items():
        img_path = os.path.join(SAMPLES_DIR, fname)
        if not os.path.exists(img_path):
            print(f"skip (missing): {fname}")
            continue
        out = classify_qr(model, img_path)
        is_correct = out["prediction"] == true_label
        correct += int(is_correct)
        results.append({"file": fname, "true_label": true_label, **out, "correct": is_correct})
        mark = "OK  " if is_correct else "FAIL"
        print(f"[{mark}] {fname:16s} | true={true_label:11s} | pred={out['prediction']}")
        print(f"       url: {out.get('url')}")
        print(f"       reason: {out.get('raw_response', '').strip()[:150]}")

    print(f"\n{correct}/{len(results)} correct on the real sample set")

    out_path = os.path.join(os.path.dirname(__file__), "payment_link_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
