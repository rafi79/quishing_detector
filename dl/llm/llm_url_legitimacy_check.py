"""
llm_url_legitimacy_check.py
------------------------------
Text-only LLM reasoning about whether a decoded QR URL belongs to a
genuine, known brand/payment service or looks like an impersonation.

This deliberately drops vision from the equation: vlm_payment_link_check.py
(Moondream2, a vision-specialist model) produced degenerate, templated
non-answers on this task ("SUSPICIOUS" for google.com, wikipedia.org, AND
github.com, with generic non-specific justifications) -- a strong signal
that a small vision-first model simply lacks the broad-knowledge reasoning
this task actually needs. Since the QR is already decoded deterministically
to an exact URL string before this runs, there is nothing for vision to
add here; this is purely a language/knowledge reasoning task, so it gets a
model built for that instead.

Uses Qwen2.5-1.5B-Instruct: small enough to comfortably fit a 6GB GPU
alongside anything else you have loaded, and -- unlike Moondream2 -- a
standard architecture with native `transformers` support, so no
trust_remote_code and none of the v5-compatibility issues from the VLM
module. Swap MODEL_ID for a larger variant (Qwen2.5-3B/7B-Instruct) if you
have VRAM headroom and want stronger reasoning; larger sizes are a good
fit for Kaggle's T4 if your local 6GB card is tight.

Usage:
    python3 dl/llm/llm_url_legitimacy_check.py
    python3 dl/llm/llm_url_legitimacy_check.py --url "http://paypal-verify.xyz/login"
"""

import os
import sys
import json
import argparse

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from qr_utils import decode_qr  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "samples")
SAMPLE_LABELS = {
    "legit1.png": "legitimate", "legit2.png": "legitimate", "legit3.png": "legitimate",
    "phishing1.png": "suspicious", "phishing2.png": "suspicious", "phishing3.png": "suspicious",
}

SYSTEM_PROMPT = (
    "You are a cybersecurity assistant that judges whether a URL belongs "
    "to a genuine, well-known legitimate service, brand, or payment "
    "provider, or whether it looks like a fake/suspicious link designed "
    "to impersonate one. Use your knowledge of real domains for major "
    "companies, banks, and payment providers. Look for signs of "
    "impersonation: misspelled or altered brand names, extra hyphens or "
    "subdomains wrapped around a brand name, unusual top-level domains, "
    "raw IP addresses instead of domain names, and URL shorteners hiding "
    "the real destination.\n\n"
    "Always reply in exactly this format:\n"
    "VERDICT: LEGITIMATE or SUSPICIOUS\n"
    "REASON: one or two sentences, referring to specifics of the URL."
)

USER_PROMPT_TEMPLATE = "Judge this URL, which was decoded from a QR code:\n\n{url}"


def load_model(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, url: str, device) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(url=url)},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=120, do_sample=False, temperature=None, top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_response(answer: str) -> str:
    """Parse the LLM's response into a legitimate/suspicious label, with a
    negation-aware fallback for responses that don't follow the requested
    VERDICT: format exactly, and a conservative fail-safe default."""
    if not answer or not answer.strip():
        return "suspicious"

    text = answer.strip()
    upper = text.upper()

    # Strict case: model followed the requested "VERDICT: X" format.
    for line in text.splitlines():
        line_upper = line.strip().upper()
        if line_upper.startswith("VERDICT:"):
            verdict = line_upper.split("VERDICT:", 1)[1].strip()
            if "LEGITIMATE" in verdict:
                return "legitimate"
            if "SUSPICIOUS" in verdict:
                return "suspicious"

    # Fallback: check negation phrasing before generic keyword match.
    lower = text.lower()
    negation_patterns = [
        "not legitimate", "not appear legitimate", "does not appear legitimate",
        "doesn't appear legitimate", "looks suspicious", "appears suspicious",
        "seems suspicious", "looks fake", "appears fake", "not genuine",
    ]
    if any(p in lower for p in negation_patterns):
        return "suspicious"

    if "legitimate" in lower and "suspicious" not in lower and "fake" not in lower:
        return "legitimate"

    return "suspicious"


def classify_url(model, tokenizer, url: str, device) -> dict:
    answer = generate(model, tokenizer, url, device)
    return {"url": url, "raw_response": answer, "prediction": parse_response(answer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="Judge a single URL directly (skip QR decoding and the sample set)")
    ap.add_argument("--image", help="Decode a single QR image and judge its URL")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model, tokenizer = load_model(device)

    if args.url:
        result = classify_url(model, tokenizer, args.url, device)
        print(f"\nURL       : {result['url']}")
        print(f"Verdict   : {result['prediction']}")
        print(f"Reasoning : {result['raw_response']}")
        return

    if args.image:
        decoded = decode_qr(args.image)
        if not decoded:
            print("No QR code detected in image.")
            return
        result = classify_url(model, tokenizer, decoded[0], device)
        print(f"\nURL       : {result['url']}")
        print(f"Verdict   : {result['prediction']}")
        print(f"Reasoning : {result['raw_response']}")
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
        decoded = decode_qr(img_path)
        if not decoded:
            print(f"skip (no QR detected): {fname}")
            continue
        out = classify_url(model, tokenizer, decoded[0], device)
        is_correct = out["prediction"] == true_label
        correct += int(is_correct)
        results.append({"file": fname, "true_label": true_label, **out, "correct": is_correct})
        mark = "OK  " if is_correct else "FAIL"
        print(f"[{mark}] {fname:16s} | true={true_label:11s} | pred={out['prediction']}")
        print(f"       url: {out['url']}")
        print(f"       reason: {out['raw_response'][:200]}")

    print(f"\n{correct}/{len(results)} correct on the real sample set")

    out_path = os.path.join(os.path.dirname(__file__), "llm_url_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
