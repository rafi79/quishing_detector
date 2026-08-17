#!/bin/bash
# Re-downloads the datasets used for training (kept out of the packaged
# deliverable to save space). Run this before train_model.py if data/ is empty.
set -e
mkdir -p data

echo "Downloading labeled URL dataset (~420K URLs, good/bad)..."
curl -sL -o data/malicious_urls.csv \
  "https://raw.githubusercontent.com/faizann24/Using-machine-learning-to-detect-malicious-URLs/master/data/data.csv"

echo "Downloading top-ranked domains list (for de-biasing the legitimate class)..."
curl -sL -o data/top_domains.json \
  "https://raw.githubusercontent.com/Kikobeats/top-sites/master/top-sites.json"

echo "Downloading larger diverse legitimate-domain list (10,000 domains, for stronger de-biasing)..."
curl -sL -o data/opendns_top_domains.txt \
  "https://raw.githubusercontent.com/opendns/public-domain-lists/master/opendns-top-domains.txt"

echo "Done. Files in data/:"
ls -la data/
