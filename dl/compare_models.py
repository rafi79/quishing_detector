"""
compare_models.py
------------------
Merges results from the classical pipeline (src/train_model.py) and the
deep learning models (dl/train_char_cnn.py, dl/train_transformer_content.py)
into one comparison table -- the source of truth for the paper's results
table once all five models have been trained.

Run from the project root after training whichever models you have:
    python3 dl/compare_models.py
"""

import os
import json
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_classical():
    path = os.path.join(MODEL_DIR, "results_summary.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df.rename(columns={"name": "model"})
    return df[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "infer_ms"]]


def load_deep(name):
    path = os.path.join(MODEL_DIR, f"{name}_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        m = json.load(f)
    return {
        "model": m.get("model", name),
        "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
        "f1": m["f1"], "roc_auc": m["roc_auc"], "infer_ms": m["infer_ms"],
        "params": m.get("params"),
    }


def main():
    rows = []
    classical = load_classical()
    if not classical.empty:
        rows.extend(classical.to_dict("records"))
    else:
        print("No classical results found (run src/train_model.py first).")

    for key in ["char_cnn", "char_lstm", "distilbert_content"]:
        r = load_deep(key)
        if r:
            rows.append(r)
        else:
            print(f"No results found for {key} (run its training script first).")

    if not rows:
        print("Nothing to compare yet.")
        return

    df = pd.DataFrame(rows)
    for col in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        if col in df.columns:
            df[col] = df[col].round(4)
    df["infer_ms"] = df["infer_ms"].apply(lambda x: f"{x:.5f}")

    df = df.sort_values("f1", ascending=False)
    print("\n=== Unified Model Comparison ===")
    print(df.to_string(index=False))

    out_path = os.path.join(MODEL_DIR, "all_models_comparison.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
