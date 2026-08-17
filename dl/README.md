# Deep Learning Extension: Char-CNN/BiLSTM + DistilBERT Content Model

This extends the classical pipeline (`src/`) with two deep-learning
components, so you can compare classical lexical-feature models against
learned representations, exactly as promised in the paper's Future Work.

## What's here

| File | What it does | Where to run it |
|---|---|---|
| `dataset_url.py` | Character-level tokenizer for raw URLs | anywhere |
| `char_models.py` | `CharCNN` and `CharBiLSTM` architectures | anywhere |
| `train_char_cnn.py` | Trains/evaluates the char-level URL model | **your laptop (6GB GPU is plenty)** |
| `train_transformer_content.py` | Fine-tunes DistilBERT on webpage content | **Kaggle T4 (needs internet + more VRAM)** |
| `compare_models.py` | Merges all trained models into one results table | anywhere, after training |

## Known issue found and fixed (read this before retraining)

While testing on real QR-decoded URLs, the char-CNN misclassified `google.com`,
`wikipedia.org`, and `github.com` as phishing with very high confidence
(0.90-0.99), despite excellent held-out test metrics (97.6% accuracy,
F1 0.925). Root cause, found by direct diagnosis rather than guesswork:

**99.97% of the training corpus has no `http://`/`https://` scheme prefix
at all** (it's almost entirely bare `domain.com/path`-style strings), but
the character-level encoder (`dataset_url.py`) did zero URL normalization
unlike the classical pipeline's `url_features.py`. So the model never
learned what a scheme prefix looks like -- and every real-world QR code
(which encodes a full `https://...` URL) was silently out-of-distribution
input at inference time, independent of whether the destination was
actually malicious. This is now fixed: `encode_url()` strips any
`http(s)://` prefix before encoding, for both training and inference, so
the two distributions match.

Two secondary improvements were made alongside this while investigating:
- The homepage-debiasing augmentation set was expanded from ~2,000 to
  ~18,600 real domains (adding a filtered, quality-checked slice of the
  OpenDNS top-10,000 list to the original top-sites list) for more
  character-level diversity, and `AUGMENTATION_WEIGHT` was recalibrated
  from 25 to 5 to avoid overcorrecting on the larger base set.
- `train_char_cnn.py` now uses a `WeightedRandomSampler` instead of pure
  loss-reweighting, so augmented rows are guaranteed to appear proportionally
  in every epoch rather than relying on expectation over many epochs.

**If you already trained `char_cnn.pt` / `char_lstm.pt` before this fix,
retrain them** -- the scheme-prefix bug affects any checkpoint trained with
the old `dataset_url.py`.

## Hardware plan (recap)

- **Char-CNN / BiLSTM on URLs** → run locally. Sequences are short (200
  chars), vocab is tiny (~60 symbols), and the model is under 100K
  parameters — your 6GB GPU trains a full epoch on 410K URLs in well under
  a minute. No need to burn Kaggle quota on this part.
- **DistilBERT content classifier** → run on Kaggle. Two reasons: (1) it
  needs Hugging Face Hub access to pull the dataset and pretrained weights,
  which a locked-down sandbox/offline machine won't have, and (2) fine-tuning
  a transformer benefits from the T4's extra VRAM for larger batch sizes and
  faster iteration than a 6GB card.

## 1. Character-level URL models (run locally)

```bash
cd quishing_detector
pip install torch  # CPU or CUDA build depending on your machine
bash data/fetch_dataset.sh  # now also fetches the larger OpenDNS domain list

# Full training run (uses the same debiased, class-weighted dataset as the
# classical models, for a fair comparison)
python3 dl/train_char_cnn.py --model cnn  --epochs 5
python3 dl/train_char_cnn.py --model lstm --epochs 5
```
Each run saves a checkpoint (`models/char_cnn.pt` / `char_lstm.pt`) and a
metrics JSON. Use `--limit 5000` first if you just want a fast sanity check
before committing to a full run.

## 2. DistilBERT content model (run on Kaggle)

1. Kaggle → New Notebook → **Settings → Accelerator: GPU T4 → Internet: On**.
2. In a cell:
   ```bash
   pip install -q transformers datasets accelerate
   ```
3. Upload `train_transformer_content.py` (Add Data → Upload, or paste into a
   cell) and run:
   ```bash
   python3 train_transformer_content.py --epochs 2
   ```
   Use `--limit 5000` for a first pass — the full ~80K-page dataset takes
   longer per epoch than the URL models due to sequence length (256 tokens)
   and model size (66M parameters).
4. Download `models/distilbert_content/` and `models/distilbert_content_metrics.json`
   from the Kaggle output panel and copy them into your local `models/`
   folder so `compare_models.py` can find them.

Dataset used: [`ealvaradob/phishing-dataset`](https://huggingface.co/datasets/ealvaradob/phishing-dataset)
(`"web"` config — ~80K webpages with raw text/HTML content and a 0/1 label).
This is a different, real dataset from the URL corpus used elsewhere in this
project, since content-level phishing detection needs actual page text, not
just the URL.

## 3. Compare everything

Once you've trained whichever subset of models you want to compare:
```bash
python3 dl/compare_models.py
```
This reads `models/results_summary.csv` (classical models) plus any
`models/*_metrics.json` files (deep models) and writes
`models/all_models_comparison.csv` — the table to drop straight into the
paper.

## Notes

- All scripts were structurally validated (forward/backward pass, loss
  computation, checkpoint saving) before being handed off here. The
  char-CNN/BiLSTM training loop was verified end-to-end on a small
  CPU sanity run; only `train_transformer_content.py` could not be run
  end-to-end in the development sandbox, since it requires Hugging Face
  Hub access that sandbox doesn't have — its model/training-loop logic was
  validated separately with a randomly-initialized DistilBERT config.
- If you rerun the char-level models, the sample weighting for the
  homepage-augmentation rows (`AUGMENTATION_WEIGHT = 25`) is imported
  directly from `src/train_model.py`, so any future tuning you do there
  automatically stays consistent across both classical and deep pipelines.
