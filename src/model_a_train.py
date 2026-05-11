"""
model_a_train.py
================
Training script for Model A:
  - Logistic Regression      (MA-SV-01)
  - SVM                      (MA-SV-02)
  - Naive Bayes              (MA-SV-03)
  - Random Forest            (MA-SV-04)
  - K-Means Clustering       (MA-US-01 … MA-US-03)
  - Label Propagation        (MA-US-04)
  - Gaussian Mixture Model   (MA-US-05)
  - Soft-Vote Ensemble       (MA-EN-01 … MA-EN-03)

Run:
    python src/model_a_train.py

All models saved to models/model_a/traditional/.
"""

import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.semi_supervised import LabelPropagation
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix,
    silhouette_score
)
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import (
    load_all_splits, fit_tfidf_on_articles, load_tfidf_vectorizer,
    fit_bow_vectorizer, load_bow_vectorizer,
    build_lexical_features, vectorize_verification_features,
    OPTION_COLS, ANSWER_MAP
)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "model_a", "traditional")
DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(MODELS_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Helper: save model
# ──────────────────────────────────────────────────────────────────────────────

def save_model(model, name: str):
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")


def load_saved_model(name: str):
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    return joblib.load(path)


# ──────────────────────────────────────────────────────────────────────────────
# Feature building
# ──────────────────────────────────────────────────────────────────────────────

def build_per_sample_features(df: pd.DataFrame, tfidf_vec, bow_vec) -> tuple:
    """
    Build (X, y) where X has shape (N, 4*features) and y has shape (N,)
    with values 0-3 representing the correct answer.

    Feature vector per sample = concat of:
      - TF-IDF cosine similarity of each option vs article+question  (4 floats)
      - BoW cosine similarity of each option vs article+question     (4 floats)
      - Jaccard between question tokens and option tokens            (4 floats)
      - Char-match score of option vs article                        (4 floats)
      - Passage frequency of option phrase                           (4 floats)
    Total: 20 features per sample.
    """
    from sklearn.metrics.pairwise import cosine_similarity
    from preprocessing import (
        jaccard_similarity, char_match_score, passage_frequency,
        extract_content_words
    )

    X_rows = []
    y = []

    for _, row in df.iterrows():
        aq = f"{row['article']} {row['article']} {row['question']}"
        aq_tfidf = tfidf_vec.transform([aq])
        aq_bow   = bow_vec.transform([aq])
        q_tokens = set(row["question"].split())
        feat = []
        for opt in OPTION_COLS:
            opt_text = row[opt]
            opt_tfidf = tfidf_vec.transform([opt_text])
            opt_bow   = bow_vec.transform([opt_text])
            cs_tfidf  = float(cosine_similarity(aq_tfidf, opt_tfidf)[0, 0])
            cs_bow    = float(cosine_similarity(aq_bow,   opt_bow)[0, 0])
            jac       = jaccard_similarity(q_tokens, set(opt_text.split()))
            cm        = char_match_score(opt_text, row["article"])
            pf        = passage_frequency(opt_text, row["article"])
            feat.extend([cs_tfidf, cs_bow, jac, cm, pf])
        X_rows.append(feat)
        y.append(row["label"])

    return np.array(X_rows, dtype=np.float32), np.array(y, dtype=int)


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(model, X, y_true, name: str) -> dict:
    t0 = time.time()
    y_pred = model.predict(X)
    elapsed = time.time() - t0

    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    # Exact Match = same as accuracy for single-label classification
    em   = acc

    print(f"\n[{name}]")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Macro F1  : {f1:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Exact Match: {em:.4f}")
    print(f"  Inference : {elapsed:.2f}s for {len(y_true)} samples")
    print(f"  Confusion Matrix:\n{cm}")

    return {"name": name, "accuracy": acc, "f1": f1, "precision": prec,
            "recall": rec, "exact_match": em, "confusion_matrix": cm}


def clustering_purity(y_true: np.ndarray, cluster_labels: np.ndarray) -> float:
    """Compute clustering purity score.  (MA-US-02)"""
    total = len(y_true)
    correct = 0
    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        if mask.sum() == 0:
            continue
        most_common = np.bincount(y_true[mask]).argmax()
        correct += (y_true[mask] == most_common).sum()
    return correct / total


# ──────────────────────────────────────────────────────────────────────────────
# Main training pipeline
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("MODEL A TRAINING PIPELINE")
    print("=" * 70)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    train_df, val_df, _ = load_all_splits(DATA_DIR)
    # Use up to 20k samples to keep training fast
    train_df = train_df.sample(min(20000, len(train_df)), random_state=42).reset_index(drop=True)

    # ── 2. Fit vectorizers on training data only ──────────────────────────────
    print("\n[Step 2] Fitting TF-IDF and BoW vectorizers on training articles …")
    tfidf_vec = fit_tfidf_on_articles(train_df, max_features=10000, ngram_range=(1, 2))
    bow_vec   = fit_bow_vectorizer(train_df, max_features=10000)

    # ── 3. Build feature matrices ─────────────────────────────────────────────
    print("\n[Step 3] Building feature matrices …")
    X_train, y_train = build_per_sample_features(train_df, tfidf_vec, bow_vec)
    X_val,   y_val   = build_per_sample_features(val_df,   tfidf_vec, bow_vec)
    print(f"  X_train shape: {X_train.shape},  class balance: {y_train.mean():.3f}")

    results = []

    # ── 4. Logistic Regression  (MA-SV-01) ───────────────────────────────────
    print("\n[Step 4] Training Logistic Regression …")
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs",
                            multi_class="multinomial", random_state=42)
    lr.fit(X_train, y_train)
    save_model(lr, "logistic_regression")
    results.append(evaluate(lr, X_val, y_val, "Logistic Regression"))

    # ── 5. SVM  (MA-SV-02) ───────────────────────────────────────────────────
    print("\n[Step 5] Training SVM (LinearSVC with calibration) …")
    svm_base = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    svm = CalibratedClassifierCV(svm_base, cv=3)
    svm.fit(X_train, y_train)
    save_model(svm, "svm")
    results.append(evaluate(svm, X_val, y_val, "SVM"))

    # ── 6. Naive Bayes  (MA-SV-03) ───────────────────────────────────────────
    print("\n[Step 6] Training Naive Bayes …")
    X_train_nn = np.clip(X_train, 0, None)   # MultinomialNB requires non-negative
    X_val_nn   = np.clip(X_val,   0, None)
    nb = MultinomialNB(alpha=1.0)
    nb.fit(X_train_nn, y_train)
    save_model(nb, "naive_bayes")
    results.append(evaluate(nb, X_val_nn, y_val, "Naive Bayes"))

    # ── 7. Random Forest  (MA-SV-04) ─────────────────────────────────────────
    print("\n[Step 7] Training Random Forest …")
    rf = RandomForestClassifier(n_estimators=200, max_depth=20,
                                 random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    save_model(rf, "random_forest")
    results.append(evaluate(rf, X_val, y_val, "Random Forest"))

    # ── 8. Soft-Vote Ensemble  (MA-EN-01) ────────────────────────────────────
    print("\n[Step 8] Training Soft-Vote Ensemble (LR + SVM + RF) …")
    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("svm", svm), ("rf", rf)],
        voting="soft",
    )
    ensemble.fit(X_train, y_train)
    save_model(ensemble, "ensemble_soft_vote")
    results.append(evaluate(ensemble, X_val, y_val, "Soft-Vote Ensemble"))

    # ── 9. K-Means Clustering  (MA-US-01) ────────────────────────────────────
    print("\n[Step 9] K-Means Clustering (k=4) …")
    # Reduce dimensionality before clustering for speed
    svd = TruncatedSVD(n_components=10, random_state=42)
    X_train_reduced = svd.fit_transform(X_train)
    X_val_reduced   = svd.transform(X_val)

    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    km.fit(X_train_reduced)
    save_model(km, "kmeans")
    save_model(svd, "svd_reducer")

    km_labels_val = km.predict(X_val_reduced)
    purity = clustering_purity(y_val, km_labels_val)
    sil_score = silhouette_score(X_val_reduced[:2000], km_labels_val[:2000],
                                  sample_size=2000, random_state=42)
    print(f"  [K-Means] Purity: {purity:.4f}  |  Silhouette: {sil_score:.4f}")
    results.append({"name": "K-Means", "purity": purity,
                    "silhouette": sil_score, "accuracy": purity, "f1": None})

    # ── 10. Label Propagation  (MA-US-04) ────────────────────────────────────
    print("\n[Step 10] Label Propagation (semi-supervised, 10% labeled) …")
    n_labeled = int(0.10 * len(y_train))
    y_lp = y_train.copy().astype(int)
    y_lp[n_labeled:] = -1   # -1 = unlabeled

    # LabelPropagation does not scale to large n → use a 3k sample
    n_lp = min(3000, len(X_train_reduced))
    lp = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=500)
    lp.fit(X_train_reduced[:n_lp], y_lp[:n_lp])
    save_model(lp, "label_propagation")
    lp_pred = lp.predict(X_val_reduced)
    lp_f1 = f1_score(y_val, lp_pred, average="macro", zero_division=0)
    lp_acc = accuracy_score(y_val, lp_pred)
    print(f"  [Label Propagation] Accuracy: {lp_acc:.4f}  F1: {lp_f1:.4f}")
    results.append({"name": "Label Propagation", "accuracy": lp_acc,
                    "f1": lp_f1, "precision": None, "recall": None})

    # ── 11. Gaussian Mixture Model  (MA-US-05) ───────────────────────────────
    print("\n[Step 11] Gaussian Mixture Model (4 components) …")
    gmm = GaussianMixture(n_components=4, random_state=42, max_iter=200)
    gmm.fit(X_train_reduced)
    save_model(gmm, "gmm")
    gmm_labels = gmm.predict(X_val_reduced)
    gmm_purity = clustering_purity(y_val, gmm_labels)
    print(f"  [GMM] Purity: {gmm_purity:.4f}")
    results.append({"name": "GMM", "purity": gmm_purity, "accuracy": gmm_purity, "f1": None})

    # ── 12. Summary comparison table  (MA-SV-05, MA-US-06) ──────────────────
    print("\n" + "=" * 70)
    print("COMPARISON TABLE (Validation Set)")
    print("=" * 70)
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10} {'Precision':>10} {'Recall':>10}")
    print("-" * 70)
    for r in results:
        print(f"{r['name']:<25} "
              f"{r.get('accuracy', 0) or 0:>10.4f} "
              f"{r.get('f1', 0) or 0:>10.4f} "
              f"{r.get('precision', 0) or 0:>10.4f} "
              f"{r.get('recall', 0) or 0:>10.4f}")

    # Save results table
    results_df = pd.DataFrame(results)
    results_path = os.path.join(MODELS_DIR, "comparison_table.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved → {results_path}")

    return results


if __name__ == "__main__":
    main()
