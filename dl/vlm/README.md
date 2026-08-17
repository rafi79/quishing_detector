# VLM-Based QR Tamper Detection (Proof of Concept)

Detects physical QR tampering (a sticker with a malicious code pasted over
a legitimate one) using a vision-language model prompted zero-shot on the
raw QR image -- distinct from everything else in this project, which
analyzes the *decoded URL*, not the QR image itself.

## Read this before trusting any number this module produces

**There is no public dataset of real tampered QR code photos.** This is a
niche physical-security problem with no established benchmark. Two
consequences that matter for how you use and report this:

1. `tamper_data_gen.py` generates a **synthetic** dataset -- a patch of one
   QR code pasted onto another, with a border, drop shadow, slight
   rotation, and (for some samples) photographic noise, meant to simulate
   how a printed sticker looks when photographed. It is a reasonable
   proof-of-concept stand-in, not a validated benchmark. A model that does
   well here has learned to recognize *our specific synthetic artifact
   generation*, which may or may not transfer to real printed stickers,
   different lighting, paper texture, camera angles, etc.
2. Because there's no real labeled data, the VLM is used **zero-shot**
   (prompted, not fine-tuned) -- there's nothing to fine-tune on. This is
   fundamentally different from the char-CNN/XGBoost models elsewhere in
   this project, which are trained and evaluated on ~430K real-world
   labeled URLs. Don't present this module's numbers in the paper with the
   same confidence as those.

If you want a genuinely rigorous version of this component, the real
bottleneck is data collection (photographing real sticker-over-QR
tampering under varied conditions), not modeling.

## What's here

| File | What it does |
|---|---|
| `tamper_data_gen.py` | Generates the synthetic clean/tampered image set |
| `vlm_tamper_classify.py` | Zero-shot classification with Moondream2, evaluated against the synthetic labels |

## Prompt design matters more than usual here

An earlier version of the prompt (listing many specific things to look for
-- "a sticker... different print quality... irregular border... second
pattern...") caused Moondream2 to predict TAMPERED on **100% of images,
including clean ones** (accuracy 0.50, precision 0.50 -- chance level; the
1.0 recall was meaningless, since it just said yes to everything). Two
likely causes: the exhaustive list of suspicious signs primed the model to
pattern-match *something* in every image, and QR codes are inherently
dense/blocky patterns that may look "irregular" to a general-purpose VLM
with no specific grounding in what a normal QR code looks like. The current
prompt instead asks a single, concrete, groundable question (single
unified pattern vs. a second layered patch) rather than enumerating
suspicious features -- worth keeping in mind if you iterate on this
further: leading, exhaustive prompts push small VLMs toward false
positives on this kind of binary judgment task.

## Troubleshooting

**`AttributeError: 'HfMoondream' object has no attribute 'all_tied_weights_keys'`**
This is a `transformers` v5.0+ compatibility break, not specific to this
project -- it affects many `trust_remote_code=True` models whose custom
modeling code predates a v5 change to how tied weights are initialized.
Fix: downgrade to a 4.x release.
```bash
pip install "transformers<5"
```

## Running it

```bash
cd quishing_detector
pip install transformers torch pillow einops

python3 dl/vlm/tamper_data_gen.py --n_per_class 60
python3 dl/vlm/vlm_tamper_classify.py --limit 10   # quick sanity check first
python3 dl/vlm/vlm_tamper_classify.py               # full run
```

Moondream2 (~1.8B params, ~3.7GB download) fits comfortably on your local
6GB GPU -- no need for Kaggle here, unlike the DistilBERT content model.
First run downloads the weights from the Hugging Face Hub.

Results are printed and saved to `dl/vlm/tamper_dataset/vlm_results.json`,
including the raw text response for every sample (worth reading through --
seeing *why* the model got specific cases wrong is more informative than
the aggregate accuracy number, given the small/synthetic evaluation set).

## What was actually validated in the development sandbox

The synthetic data generator was run and its output visually inspected
(sticker placement, rotation, shadow, and border rendering all confirmed
to look plausible). The response-parsing logic was unit-tested against 10
realistic VLM response patterns, including verbose non-compliant responses
and negation phrasing (e.g. correctly reading "no signs of tampering" as
CLEAN rather than matching "tamper" as a substring and misreading it as
TAMPERED). The actual Moondream2 inference could not be run in the
development sandbox, since it requires downloading weights from the
Hugging Face Hub, which that sandbox cannot reach -- so the classification
quality itself is unverified until you run it.

## If you want to extend this

- Swap in a different/larger VLM by editing `MODEL_ID` and `load_model()`
  in `vlm_tamper_classify.py` -- e.g. `Qwen/Qwen2-VL-2B-Instruct` for a
  more capable but heavier alternative (still fits on a 6GB GPU in fp16;
  needs a different loading/prompting API, since it's not Moondream's
  simple `.answer_question()` interface).
- Try a few-shot prompt (include 2-3 labeled example images in the prompt)
  instead of zero-shot -- often improves small-VLM classification
  reliability noticeably.
- If you do collect any real tampered-QR photos, even a handful, add them
  to `labels.json` manually and treat that subset separately in results --
  real examples, however few, are more informative than another thousand
  synthetic ones.
