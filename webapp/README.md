# Local Web Demo

A real backend web app — not a JS reimplementation like `demo/index.html` —
that loads your actual trained model checkpoints and serves live
predictions from all of them side by side.

## Setup

```bash
cd quishing_detector
pip install -r webapp/requirements-webapp.txt
python3 webapp/app.py
```

Open **http://localhost:5000** in your browser.

## What loads when

- **Classical model** (`models/url_classifier.joblib`) and **CharCNN** /
  **CharBiLSTM** (`models/char_cnn.pt`, `models/char_lstm.pt`) load once at
  startup, if present. Whichever you haven't trained yet just won't show
  up in results — the app doesn't require all of them.
- The **LLM reasoning** button is lazy: nothing downloads or loads until
  you click "Get AI reasoning" for the first time, since it's a much
  bigger model and most quick checks don't need it. First click will be
  slow (model load + download if not already cached); after that it's
  fast for the rest of the session.

## Using it

- **Paste URL** tab: type or paste any URL directly.
- **Upload QR** tab: drop or select a QR code image (uses the same
  OpenCV decoder as the rest of the project).
- Click **Analyze** — you'll get a card per available model with its
  verdict, probability score, and (for the classical model) the specific
  triggered indicators.
- Click **Get AI reasoning** on any result to see the LLM's written
  judgment on whether the URL matches a known legitimate brand/payment
  provider or looks like an impersonation.

## Notes

- This is a Flask **development server**, meant for you to run locally
  and poke at — not for deploying anywhere public-facing. Flask prints
  this warning itself; it's expected.
- All inference runs on your GPU if available (checked automatically),
  falling back to CPU otherwise.
- If you've retrained a model and want the app to pick up the new
  checkpoint, restart `app.py` — models are loaded once at startup, not
  reloaded per-request.
