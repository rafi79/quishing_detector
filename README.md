# AI-Based QR Code Phishing (Quishing) Detection Framework


https://github.com/user-attachments/assets/04b15a83-ce03-41c9-bd7e-f7c76cf6351b


A working prototype implementing the framework described in the paper:
QR code image → decoded URL → feature analysis → ML classification → verdict.

## Architecture

```
 QR Image
    |
    v
[qr_utils.py]  --decode-->  raw URL string
    |
    v
[url_features.py]  --extract-->  20 lexical/structural features
    |                              (length, entropy, IP-host, shortener,
    |                               suspicious TLD/keywords, subdomains...)
    v
[trained classifier]  --predict-->  phishing probability
    |
    v
[predict.py]  --> verdict (PHISHING / LEGITIMATE) + risk level + reasons

  (optional second layer, decoupled by design — see Limitations)
[content_features.py]  -->  HTML/NLP signals (login forms, urgency
                             language, brand-domain mismatch, hidden
                             elements) for webpage-content analysis
```

## Project structure

```
quishing_detector/
├── data/
│   └── fetch_dataset.sh       # downloads training data + domain lists (not bundled, ~22MB)
├── models/
│   ├── url_classifier_xgb.json # trained XGBoost model, native format (~1.6MB)
│   ├── model_type.json        # records which classical model won (xgboost/sklearn)
│   ├── scaler.joblib
│   ├── feature_names.joblib
│   └── results_summary.csv    # metrics for all 3 classical models
├── samples/                   # example QR codes (3 phishing, 3 legitimate)
├── demo/
│   └── index.html             # standalone client-side JS demo (heuristic, not the real models)
├── src/
│   ├── url_features.py        # Layer 1: URL lexical feature extraction
│   ├── content_features.py    # Layer 2: HTML/content feature extraction
│   ├── qr_utils.py            # QR generate/decode (OpenCV-based)
│   ├── train_model.py         # trains & evaluates LR / RF / XGBoost
│   └── predict.py             # end-to-end inference pipeline (CLI)
├── dl/                        # deep learning extension
│   ├── char_models.py         # CharCNN / CharBiLSTM architectures
│   ├── dataset_url.py         # character-level URL tokenizer
│   ├── train_char_cnn.py      # trains/evaluates the char-level models
│   ├── predict_char_cnn.py    # CLI inference with the char-level models
│   ├── compare_models.py      # unified comparison across all models
│   ├── train_transformer_content.py  # DistilBERT content model (Kaggle)
│   ├── vlm/                   # QR-image tamper detection (VLM, exploratory)
│   └── llm/                   # URL/payment-link legitimacy reasoning (LLM)
├── webapp/                    # local Flask demo serving your real trained models
│   ├── app.py
│   └── templates/index.html
└── requirements.txt
```

## Interactive demo

`demo/index.html` is a standalone, single-file browser demo (no server
needed) — paste a URL or drop a QR code image and see a live risk score,
signal breakdown, and verdict. It mirrors the same feature logic as
`url_features.py` client-side in JavaScript (with a lightweight weighted
heuristic in place of the trained model, since the trained XGBoost model
can't run in-browser) so you have something visual to demo or embed in a
presentation alongside the paper. Just open the file in any browser.

## Quick start

```bash
pip install -r requirements.txt --break-system-packages

# (Optional) re-download the training data if you want to retrain
bash data/fetch_dataset.sh
python3 src/train_model.py

# Classify a QR code image
python3 src/predict.py samples/phishing1.png

# Or classify a raw URL directly (skip QR decoding)
python3 src/predict.py --url "http://paypal-verify-account.xyz/login"
```

Example output:
```
URL       : http://secure-paypal-login.account-verify.xyz/webscr?cmd=confirm
Verdict   : PHISHING
Risk      : HIGH  (score: 0.9999)
Reasons   :
  - Contains 6 phishing-associated keyword(s)
  - Uses a top-level domain frequently abused in phishing
  - Domain name has high randomness/entropy (possible obfuscation)
  - No HTTPS encryption detected
```

## Dataset

- **Base data**: ~420K labeled URLs (good/bad), a public malicious-URL dataset.
- **De-biasing augmentation**: the base dataset's "good" class skewed toward
  long specific paths (wiki articles, social posts) and under-represented
  plain top-level homepages, while "bad" contained many bare short domains.
  Left uncorrected, the model learned to flag ordinary homepages (e.g.
  `google.com`) as phishing. This was found and fixed during development by
  injecting ~2,000 real top-ranked domains as bare-homepage legitimate
  examples (oversampled 5x so they aren't diluted by random subsampling).
  This is a good discussion point for your paper's "Data Preparation" or
  "Threats to Validity" section — dataset bias is a real, citable issue in
  phishing-detection literature.
- Training uses a stratified 60,000-URL subsample (30K/30K) for fast
  iteration; set `SAMPLE_SIZE = None` in `train_model.py` to train on the
  full ~420K + augmentation set.

## Results (full ~420K dataset + de-biasing augmentation, class-weighted)

| Model               | Accuracy | Precision | Recall | F1     | ROC-AUC | Inference (ms/sample) |
|---------------------|----------|-----------|--------|--------|---------|------------------------|
| Logistic Regression | 0.740    | 0.333     | 0.614  | 0.432  | 0.778   | 0.0000                 |
| Random Forest       | 0.862    | 0.550     | 0.788  | 0.648  | 0.912   | 0.0064                 |
| **XGBoost (best)**  | **0.872**| 0.568     | **0.838** | **0.677** | **0.939** | 0.0039              |

Note on metrics: the real-world dataset is imbalanced (~5:1 legitimate:phishing).
Class weighting was applied to all models so recall on phishing (the class
that matters most to catch) stays high — XGBoost catches **83.8%** of
phishing URLs at 0.94 ROC-AUC, trading some precision (more URLs get
flagged for a second look) for far fewer missed attacks. Report both
ROC-AUC and recall in your paper alongside accuracy, since accuracy alone
is misleading on imbalanced security data — this is itself a good point to
make in your Methodology/Discussion section.

## Two-layer design & why content analysis is decoupled

The framework has two analysis layers, as described in the abstract:
1. **URL analysis** (`url_features.py`) — fully implemented, trained, and
   evaluated above. Runs on every scanned QR code with no network call.
2. **Content analysis** (`content_features.py`) — implemented and unit
   tested, but deliberately **not wired to a live web fetcher** in this
   prototype. Visiting arbitrary phishing URLs to scrape their HTML should
   only happen inside an isolated sandbox/headless browser with no
   credentials — not from a general-purpose script. To use it for real:
   ```python
   html = your_sandboxed_fetch_function(url)   # implement with a headless
                                                  # browser / isolated VM
   feats = content_features.extract_content_features(html, url)
   ```
   For your paper, you can present this as a hybrid architecture and discuss
   the content layer's features (login-form detection, urgency-language
   scoring, brand-domain mismatch) even though the live-fetch integration is
   flagged as a production/deployment concern rather than a modeling one.

## Deep learning extension

`dl/` contains character-level CNN/BiLSTM models for URL classification and
a DistilBERT fine-tuning script for the content-analysis layer, comparable
head-to-head with the classical models above via `dl/compare_models.py`.
See `dl/README.md` for hardware recommendations (char models run great
locally on a 6GB GPU; the transformer needs Kaggle for Hub access + more
VRAM) and step-by-step run instructions.

`dl/vlm/` contains a separate, exploratory module: zero-shot QR-image
tamper detection using a vision-language model, evaluated on a synthetic
dataset (no real tampered-QR dataset exists publicly). Read
`dl/vlm/README.md` before citing any numbers from it -- the honest
caveats matter here more than for the rest of this project.

`dl/llm/` contains a follow-on module: judging whether a QR-decoded URL
belongs to a genuine brand/payment provider or looks like an
impersonation, using a text-only instruction-tuned LLM rather than a
vision model, after the VLM version of this same task produced degenerate
results. See `dl/llm/README.md` for why.

## Local web demo

`webapp/` is a real Flask app (not a JS reimplementation) that loads your
actual trained checkpoints and serves live predictions from all of them
side by side, with an optional LLM reasoning explanation. Run
`python3 webapp/app.py` and open http://localhost:5000. See
`webapp/README.md` for details.

## Known limitations (useful for your paper's Discussion/Future Work)

- Base dataset lacked reliable URL scheme (http/https) information for most
  rows — the classical `has_https` feature is present but weakly supported
  by data. This same gap caused a real bug in the char-level models (see
  `dl/README.md`), since the character encoder had no scheme-normalization
  step; fixed there, but worth knowing about if you extend this further.
- Deep sub-paths of unfamiliar legitimate sites can still be harder cases
  for every model here — the classical model scored `github.com/anthropics`
  borderline (0.53); the char-CNN resolved it correctly, but this class of
  case (a real, valid path on a domain not well-represented in training)
  is worth stress-testing further before production use.
- The VLM/LLM modules (`dl/vlm/`, `dl/llm/`) are exploratory, not held to
  the same evidentiary bar as the trained URL/char-level models — see their
  READMEs for detailed, honest caveats about synthetic data and small
  zero-shot model capability limits.
- No live content-analysis integration yet — `content_features.py` and
  `train_transformer_content.py` are implemented but not wired to a
  sandboxed web fetcher or evaluated end-to-end in this project.

## Uploading to GitHub

```bash
cd quishing_detector
git init
git add .
git commit -m "Initial commit: QR phishing detection framework"
```

Create a new empty repository on GitHub (no README/license/gitignore —
you already have those), then:

```bash
git remote add origin https://github.com/<your-username>/<repo-name>.git
git branch -M main
git push -u origin main
```

A few things worth doing before or right after your first push:

- **Edit `LICENSE`** — replace `[Your Name]` with your actual name.
- **Edit the paper author block** if you're also including
  `quishing_paper.tex`/`.pdf` — replace the placeholder name/affiliation.
- **Check repo size**: `du -sh .git` after your first commit. This project
  is small (~25MB with the bundled models and sample images), so a normal
  `git push` is all you need — no Git LFS required.
- **Add topics/description** on the GitHub repo page (e.g. `phishing-detection`,
  `qr-code`, `cybersecurity`, `machine-learning`, `pytorch`) so it's
  discoverable.
- If you later add large files (bigger model checkpoints, more VLM sample
  data), check `.gitignore` still covers them — it's currently tuned for
  what's in this repo today.

To pull the large raw dataset back down on a fresh clone (it's gitignored,
not bundled):
```bash
bash data/fetch_dataset.sh
```
