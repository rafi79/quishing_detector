# LLM-Based Payment/Brand Link Legitimacy Check

Judges whether a QR-decoded URL belongs to a genuine, known brand/payment
provider or looks like an impersonation -- using a text-only instruction-
tuned LLM, not a vision model.

## Why this exists (read `dl/vlm/README.md` first for context)

`dl/vlm/vlm_payment_link_check.py` tried this same task with Moondream2 (a
vision-specialist VLM) and got a degenerate result: 3/6 on the real sample
set (exactly chance level), predicting "SUSPICIOUS" for `google.com`,
`wikipedia.org`, and `github.com` alike, with generic, templated
justifications that didn't reference any actual facts about the URLs. That
result, combined with Moondream's earlier degenerate failure on QR pixel
tamper detection, is a fairly clear signal: a small vision-first model
doesn't have the broad-knowledge reasoning this task needs, and there's
nothing for *vision* to contribute here anyway -- the QR is already
decoded to an exact URL string via `qr_utils.decode_qr()` before either
model ever runs. So this module drops vision entirely and uses
Qwen2.5-1.5B-Instruct, a small but properly instruction-tuned language
model, for what is fundamentally a knowledge/reasoning task.

## What was and wasn't verified in the development sandbox

Verified: syntax, the response-parsing logic (8 test cases covering
strict-format responses, negation phrasing, and empty/ambiguous fallback
defaulting safely to "suspicious"), and the QR-decoding integration against
all 6 real sample images. **Not verified: actual model generation quality**
-- the development sandbox has no Hugging Face Hub access, so the model
could not be downloaded and run there. The chat-template/generation code
follows Qwen's standard, well-documented usage pattern, but you'll be the
first to see real output.

## Running it

```bash
pip install transformers torch

python3 dl/llm/llm_url_legitimacy_check.py                 # full sample set
python3 dl/llm/llm_url_legitimacy_check.py --url "http://paypal-verify.xyz/login"
python3 dl/llm/llm_url_legitimacy_check.py --image samples/phishing1.png
```

Qwen2.5-1.5B-Instruct (~3GB in fp16) is a standard architecture with native
`transformers` support -- no `trust_remote_code`, so none of the
Moondream v5-compatibility issues apply here. Should load quickly even
alongside Moondream2 already cached on your machine.

## If results are still weak

If a 1.5B model also struggles with this reasoning task (plausible --
knowing *specific* real vs. fake domains for less-famous brands requires
real-world knowledge a 1.5B model may only have shallowly), the natural
next step is scaling up: change `MODEL_ID` to `Qwen/Qwen2.5-3B-Instruct` or
`Qwen/Qwen2.5-7B-Instruct` (the latter needs Kaggle's T4, not your local
6GB card) rather than continuing to tune the prompt -- unlike the VLM
tamper-detection case, this task is much more likely to be a genuine
capability/scale issue than a resolution/architecture mismatch, so a bigger
model is a reasonable thing to try before concluding it doesn't work at
all.
