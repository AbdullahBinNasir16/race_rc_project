"""
evaluate.py
===========
Metric computation for Model A and Model B.
Produces all required metrics per the rubric.

Usage:
    python src/evaluate.py --model_a ensemble --split test
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, r2_score
)

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import (
    load_all_splits, load_tfidf_vectorizer, load_bow_vectorizer, OPTION_COLS
)
from model_a_train import build_per_sample_features, clustering_purity
from model_b_train import (
    evaluate_distractors, precision_at_k,
    build_hint_training_data, bleu1_score
)

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
MODELS_DIR_A = os.path.join(os.path.dirname(__file__), "..", "models", "model_a", "traditional")


def load_model(name: str):
    path = os.path.join(MODELS_DIR_A, f"{name}.pkl")
    if not os.path.exists(path):
        print(f"[WARNING] Model not found: {path}")
        return None
    return joblib.load(path)


def evaluate_model_a(model_name: str = "ensemble", split: str = "val") -> dict:
    """Full Model A evaluation on a given split.  Returns metrics dict."""
    print(f"\n{'='*60}")
    print(f"Evaluating Model A [{model_name}] on [{split}] split")
    print(f"{'='*60}")

    train_df, val_df, test_df = load_all_splits(DATA_DIR)
    df = {"train": train_df, "val": val_df, "test": test_df}[split]
    df = df.sample(min(2000, len(df)), random_state=42).reset_index(drop=True)

    tfidf_vec = load_tfidf_vectorizer()
    bow_vec   = load_bow_vectorizer()

    X, y_true = build_per_sample_features(df, tfidf_vec, bow_vec)

    model = load_model(model_name)
    if model is None:
        print("Model not found. Train first with model_a_train.py")
        return {}

    y_pred = model.predict(X)

    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    em   = acc
    cm   = confusion_matrix(y_true, y_pred)

    metrics = {
        "model":      model_name,
        "split":      split,
        "n_samples":  len(y_true),
        "accuracy":   acc,
        "macro_f1":   f1,
        "precision":  prec,
        "recall":     rec,
        "exact_match": em,
        "confusion_matrix": cm,
    }

    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Macro F1   : {f1:.4f}")
    print(f"  Precision  : {prec:.4f}")
    print(f"  Recall     : {rec:.4f}")
    print(f"  Exact Match: {em:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    return metrics


def evaluate_all_models(split: str = "val") -> pd.DataFrame:
    """Run evaluation for every saved Model A classifier and return comparison table."""
    model_names = [
        "logistic_regression", "svm", "naive_bayes",
        "random_forest", "ensemble_soft_vote",
    ]
    rows = []
    for name in model_names:
        try:
            m = evaluate_model_a(model_name=name, split=split)
            if m:
                rows.append(m)
        except Exception as e:
            print(f"[ERROR] Could not evaluate {name}: {e}")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)[["model", "accuracy", "macro_f1", "precision", "recall", "exact_match"]]
    print(f"\n{'='*60}")
    print("FULL COMPARISON TABLE")
    print(df.to_string(index=False))
    return df


def evaluate_model_b(split: str = "val", n_samples: int = 200) -> dict:
    """Full Model B evaluation."""
    print(f"\n{'='*60}")
    print(f"Evaluating Model B on [{split}] split")
    print(f"{'='*60}")

    train_df, val_df, test_df = load_all_splits(DATA_DIR)
    df = {"train": train_df, "val": val_df, "test": test_df}[split]

    tfidf_vec = load_tfidf_vectorizer()
    bow_vec   = load_bow_vectorizer()

    dist_ranker_path = os.path.join(
        os.path.dirname(__file__), "..", "models", "model_b", "traditional",
        "distractor_ranker_lr.pkl"
    )
    hint_reg_path = os.path.join(
        os.path.dirname(__file__), "..", "models", "model_b", "traditional",
        "hint_ranker_rf_reg.pkl"
    )

    if not os.path.exists(dist_ranker_path):
        print("[WARNING] Distractor ranker not found. Train Model B first.")
        return {}

    dist_ranker = joblib.load(dist_ranker_path)
    dist_metrics = evaluate_distractors(df, dist_ranker, tfidf_vec, bow_vec, n=n_samples)

    pk3 = precision_at_k(df, tfidf_vec, k=3, n=n_samples)
    print(f"  Precision@3 (hints): {pk3:.4f}")

    r2 = None
    if os.path.exists(hint_reg_path):
        hint_reg = joblib.load(hint_reg_path)
        X_hint, y_hint = build_hint_training_data(df, tfidf_vec, n_rows=500)
        if len(X_hint) > 0:
            y_pred_hint = hint_reg.predict(X_hint)
            r2 = r2_score(y_hint, y_pred_hint)
            print(f"  Hint Ranker R²  : {r2:.4f}")

    return {**dist_metrics, "precision_at_3": pk3, "r2": r2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RACE Project Evaluation")
    parser.add_argument("--model_a", default="ensemble_soft_vote",
                        help="Model A name to evaluate")
    parser.add_argument("--split",   default="val",
                        choices=["train", "val", "test"])
    parser.add_argument("--all",     action="store_true",
                        help="Evaluate all Model A models")
    parser.add_argument("--model_b", action="store_true",
                        help="Also evaluate Model B")
    args = parser.parse_args()

    if args.all:
        evaluate_all_models(split=args.split)
    else:
        evaluate_model_a(model_name=args.model_a, split=args.split)

    if args.model_b:
        evaluate_model_b(split=args.split)
