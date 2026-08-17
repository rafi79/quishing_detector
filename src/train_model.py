"""
train_model.py
---------------
Trains and evaluates ML classifiers on URL-lexical features extracted from
a labeled dataset of ~420K URLs (good/bad), sourced from a public
malicious-URL dataset. This is the URL-analysis layer of the framework.

Usage:
    python3 src/train_model.py
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
)
from xgboost import XGBClassifier

from url_features import extract_features, FEATURE_NAMES

DATA_PATH = "data/malicious_urls.csv"
TOP_DOMAINS_PATH = "data/top_domains.json"
OPENDNS_DOMAINS_PATH = "data/opendns_top_domains.txt"
MODEL_DIR = "models"
SAMPLE_SIZE = None  # use full ~420K dataset + augmentation


def load_top_domain_augmentation():
    """
    The base dataset's 'good' class skews toward long specific paths
    (wiki articles, social-media posts, forum threads) and under-represents
    plain top-level homepages (e.g. 'google.com'), while the 'bad' class
    contains many bare short domains. Left uncorrected, a model trained on
    this data learns to associate *short, path-less URLs* with phishing --
    which is backwards, since navigating straight to a well-known homepage
    is one of the most common and legitimate QR-code use cases.

    This turned out to matter more for the character-level deep learning
    models (dl/train_char_cnn.py) than for the classical lexical-feature
    models: a handful of numeric features (e.g. "num_subdomains == 0") can
    be corrected with sample-weighting alone even from a small augmentation
    set, but a model learning directly from character sequences needs a
    genuinely *diverse* set of examples to generalize "bare domain = often
    fine" rather than memorizing a few thousand specific strings. So we
    combine two real-world domain-ranking sources for ~10,500 unique
    domains (up from ~500 originally) as additional bare-homepage
    legitimate examples, in both 'www.' and bare forms, with and without a
    trailing slash -- mirroring how these URLs actually appear in QR codes.
    """
    domains = set()

    with open(TOP_DOMAINS_PATH) as f:
        domains.update(d["rootDomain"] for d in json.load(f))

    if os.path.exists(OPENDNS_DOMAINS_PATH):
        # The file is ranked by DNS query popularity. The top ~6,000 are
        # overwhelmingly real, recognizable sites; past that it increasingly
        # turns into ad-tech/tracking domains, some with gibberish-looking
        # names (e.g. "bsqptibskvk.cn") that would teach the character-level
        # model the wrong lesson -- that random-looking domains are safe,
        # directly undermining the entropy-based phishing signal elsewhere
        # in this project. Capping the cutoff trades a bit of extra
        # diversity for keeping the augmentation set clean.
        with open(OPENDNS_DOMAINS_PATH) as f:
            lines = [line.strip() for line in f if line.strip()]
        domains.update(lines[:6000])

    urls = set()
    for d in domains:
        bare = d.replace("www.", "")
        urls.add(d)
        urls.add(bare)
        urls.add(bare + "/")
        urls.add("www." + bare)

    aug = pd.DataFrame({"url": sorted(urls)})
    aug["label"] = "good"
    aug["y"] = 0
    return aug


def load_dataset():
    df = pd.read_csv(DATA_PATH, on_bad_lines="skip", engine="python").dropna()
    df.columns = ["url", "label"]
    df["y"] = (df["label"] == "bad").astype(int)

    # Merge in the top-domain augmentation to correct the class bias
    # described above, then de-duplicate (some may already be present).
    aug = load_top_domain_augmentation()
    df = pd.concat([df, aug]).drop_duplicates(subset="url", keep="first").reset_index(drop=True)
    aug_urls = set(aug["url"])
    df["is_augmented"] = df["url"].isin(aug_urls)

    if SAMPLE_SIZE:
        # Stratified subsample to keep class balance representative and
        # training fast, while always keeping every augmented row (never
        # let random sampling dilute the small, important correction set).
        bad = df[df.y == 1]
        good_all = df[df.y == 0]
        good_aug = good_all[good_all.is_augmented]
        good_orig = good_all[~good_all.is_augmented]

        n_bad = min(len(bad), SAMPLE_SIZE // 2)
        n_good_orig = max(min(len(good_orig), SAMPLE_SIZE // 2 - len(good_aug)), 0)

        good_sampled = pd.concat(
            [good_aug, good_orig.sample(n_good_orig, random_state=42)]
        )

        df = pd.concat([
            bad.sample(n_bad, random_state=42),
            good_sampled,
        ]).sample(frac=1, random_state=42).reset_index(drop=True)

    return df


# How much more weight/sampling-probability each augmented "known top-domain
# homepage" row gets relative to an ordinary training row. Calibrated for
# the current ~18,600-row augmentation set (originally 25 was calibrated for
# a much smaller ~2,000-row set; keeping that value here would now push
# augmented rows to ~65% of all "legitimate" exposure and overcorrect the
# model into ignoring genuine bare-domain phishing indicators).
AUGMENTATION_WEIGHT = 5


def build_feature_matrix(df: pd.DataFrame):
    rows = [extract_features(u) for u in df["url"]]
    X = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = df["y"].values
    return X, y


def evaluate(name, model, X_test, y_test):
    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time_ms = (time.time() - t0) * 1000 / len(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    print(f"\n=== {name} ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1       : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Avg inference time: {infer_time_ms:.4f} ms/sample")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    return {
        "name": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "infer_ms": infer_time_ms,
    }


def main():
    print("Loading dataset...")
    df = load_dataset()
    print(f"Dataset size (subsampled): {len(df)} | class balance:\n{df.y.value_counts()}")

    print("\nExtracting URL features...")
    X, y = build_feature_matrix(df)
    is_aug = df["is_augmented"].values

    X_train, X_test, y_train, y_test, aug_train, aug_test = train_test_split(
        X, y, is_aug, test_size=0.2, random_state=42, stratify=y
    )
    sw_train = np.where(aug_train, AUGMENTATION_WEIGHT, 1.0)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = []

    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train_s, y_train, sample_weight=sw_train)
    results.append(evaluate("Logistic Regression", lr, X_test_s, y_test))

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=12, n_jobs=-1, random_state=42,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train, sample_weight=sw_train)
    results.append(evaluate("Random Forest", rf, X_test, y_test))

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        eval_metric="logloss", n_jobs=-1, random_state=42,
        scale_pos_weight=scale_pos_weight,
    )
    xgb.fit(X_train, y_train, sample_weight=sw_train)
    results.append(evaluate("XGBoost", xgb, X_test, y_test))

    # Pick best model by F1 for the final saved pipeline
    best = max(results, key=lambda r: r["f1"])
    print(f"\nBest model: {best['name']} (F1={best['f1']:.4f})")

    best_model = {"Logistic Regression": lr, "Random Forest": rf, "XGBoost": xgb}[best["name"]]

    # XGBoost's own docs warn that pickling (joblib/pickle) the full model
    # object embeds a C-level buffer whose format isn't guaranteed stable
    # across xgboost versions -- loading a pickle saved by one version with
    # a different version installed can fail with cryptic errors like
    # "input stream corrupted". Save via XGBoost's native format (portable
    # across versions) whenever the best model is XGBoost; joblib remains
    # fine for Random Forest / Logistic Regression (plain sklearn objects,
    # no equivalent C-buffer versioning issue).
    model_type = {"Logistic Regression": "sklearn", "Random Forest": "sklearn", "XGBoost": "xgboost"}[best["name"]]
    if model_type == "xgboost":
        best_model.save_model(f"{MODEL_DIR}/url_classifier_xgb.json")
    else:
        joblib.dump(best_model, f"{MODEL_DIR}/url_classifier.joblib")
    with open(f"{MODEL_DIR}/model_type.json", "w") as f:
        json.dump({"model_type": model_type, "model_name": best["name"]}, f)

    joblib.dump(scaler, f"{MODEL_DIR}/scaler.joblib")
    joblib.dump(FEATURE_NAMES, f"{MODEL_DIR}/feature_names.joblib")

    # Feature importance (if available) — useful for the paper's discussion section
    if hasattr(best_model, "feature_importances_"):
        importances = sorted(
            zip(FEATURE_NAMES, best_model.feature_importances_),
            key=lambda t: -t[1],
        )
        print("\nTop feature importances:")
        for name, imp in importances[:10]:
            print(f"  {name:28s} {imp:.4f}")

    pd.DataFrame(results).to_csv(f"{MODEL_DIR}/results_summary.csv", index=False)
    model_path = f"{MODEL_DIR}/url_classifier_xgb.json" if model_type == "xgboost" else f"{MODEL_DIR}/url_classifier.joblib"
    print(f"\nSaved model -> {model_path}")
    print(f"Saved results -> {MODEL_DIR}/results_summary.csv")


if __name__ == "__main__":
    main()
