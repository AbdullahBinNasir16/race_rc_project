"""
model_b_train.py
================
Training script for Model B:
  - Distractor candidate extraction + ML ranker  (MB-DR-01 … MB-DR-04)
  - Word2Vec nearest-neighbour distractors        (MB-DA-01)
  - Extractive hint generation                    (MB-HG-01 … MB-HG-04)
  - All evaluation metrics                        (MB-EV-01 … MB-EV-10)

Run:
    python src/model_b_train.py
"""

import os
import sys
import re
import time
import random
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, r2_score
)
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import (
    load_all_splits, load_tfidf_vectorizer, load_bow_vectorizer,
    split_sentences, rank_sentences_by_cosine, extract_content_words,
    jaccard_similarity, char_match_score, passage_frequency,
    sentence_position, sentence_length_feature,
    OPTION_COLS, ANSWER_MAP
)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "model_b", "traditional")
DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(MODELS_DIR, exist_ok=True)


def save_model(model, name: str):
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    joblib.dump(model, path)
    print(f"  Saved → {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Distractor Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def extract_candidate_phrases(article: str, correct_answer: str, top_n: int = 30) -> list:
    """
    Step 1 (MB-DR-01): Extract candidate phrases from article.
    Uses frequency-based content-word extraction and n-gram chunking.
    Excludes the correct answer itself.
    """
    # Content words from article
    content_words = extract_content_words(article, top_n=top_n * 2)

    # Also get short noun-phrase-like chunks (1–4 word spans)
    tokens = article.lower().split()
    chunks = set()
    for i, tok in enumerate(tokens):
        for length in [1, 2, 3]:
            phrase = " ".join(tokens[i:i + length])
            if len(phrase) > 3:
                chunks.add(phrase)

    # Combine single-word content terms and multi-word chunks
    candidates = list(set(content_words) | chunks)

    # Remove correct answer (and very close matches)
    ans_clean = correct_answer.lower().strip()
    candidates = [c for c in candidates if c != ans_clean and ans_clean not in c]

    return candidates[:top_n * 2]


def compute_distractor_features(
    candidate: str,
    correct_answer: str,
    question: str,
    article: str,
    tfidf_vec,
    bow_vec,
) -> list:
    """
    Step 2 (MB-DR-02): Feature vector for one candidate distractor.
    Features: OHE cosine sim, TF-IDF cosine sim, char match, passage freq, Jaccard.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    ans_bow   = bow_vec.transform([correct_answer])
    cand_bow  = bow_vec.transform([candidate])
    ans_tfidf = tfidf_vec.transform([correct_answer])
    cand_tfidf = tfidf_vec.transform([candidate])

    ohe_cs   = float(cosine_similarity(ans_bow,   cand_bow)[0, 0])
    tfidf_cs = float(cosine_similarity(ans_tfidf, cand_tfidf)[0, 0])
    cm       = char_match_score(candidate, correct_answer)
    pf       = passage_frequency(candidate, article)
    jac      = jaccard_similarity(set(question.split()), set(candidate.split()))

    return [ohe_cs, tfidf_cs, cm, pf, jac]


def build_distractor_training_data(df: pd.DataFrame, tfidf_vec, bow_vec, n_rows: int = 5000):
    """
    Build (X, y) for the distractor ranker.
    Positive label (y=1): a candidate that matches one of the WRONG options.
    Negative label (y=0): a random phrase unlikely to match any option.
    """
    X_rows, y_labels = [], []

    for _, row in df.head(n_rows).iterrows():
        correct_opt   = row["answer"]
        correct_text  = row[correct_opt]
        wrong_options = [row[o] for o in OPTION_COLS if o != correct_opt]
        article       = row["article"]
        question      = row["question"]

        candidates = extract_candidate_phrases(article, correct_text)

        for cand in candidates:
            feat = compute_distractor_features(
                cand, correct_text, question, article, tfidf_vec, bow_vec
            )
            # Label: 1 if candidate is similar to a wrong option, 0 otherwise
            is_plausible = any(
                jaccard_similarity(set(cand.split()), set(w.split())) > 0.3
                for w in wrong_options
            )
            X_rows.append(feat)
            y_labels.append(int(is_plausible))

    return np.array(X_rows, dtype=np.float32), np.array(y_labels, dtype=int)


def select_diverse_top3(candidates: list, scores: np.ndarray, tfidf_vec, threshold: float = 0.3) -> list:
    """
    Apply diversity penalty to select 3 distractors.  (MB-DR-04)
    Greedily pick candidates while ensuring pairwise cosine distance > threshold.
    """
    sorted_idx = np.argsort(scores)[::-1]
    selected = []

    for idx in sorted_idx:
        cand = candidates[idx]
        if not selected:
            selected.append(cand)
            continue
        # Compute similarity to already-selected
        cand_vec = tfidf_vec.transform([cand])
        sel_vecs = tfidf_vec.transform(selected)
        sims = cosine_similarity(cand_vec, sel_vecs)[0]
        if all(s < threshold for s in sims):
            selected.append(cand)
        if len(selected) == 3:
            break

    # Pad if fewer than 3 were found
    while len(selected) < 3:
        selected.append("other option")

    return selected


def get_distractors(row: pd.Series, ranker, tfidf_vec, bow_vec) -> list:
    """
    Inference-time distractor generation for one RACE sample.
    Returns list of 3 distractor strings.
    """
    correct_opt  = row["answer"]
    correct_text = row[correct_opt]
    article      = row["article"]
    question     = row["question"]

    candidates = extract_candidate_phrases(article, correct_text, top_n=50)
    if not candidates:
        return ["option 1", "option 2", "option 3"]

    feats = np.array([
        compute_distractor_features(c, correct_text, question, article, tfidf_vec, bow_vec)
        for c in candidates
    ], dtype=np.float32)

    if hasattr(ranker, "predict_proba"):
        scores = ranker.predict_proba(feats)[:, 1]
    else:
        scores = ranker.predict(feats).astype(float)

    return select_diverse_top3(candidates, scores, tfidf_vec)


# ──────────────────────────────────────────────────────────────────────────────
# Hint Generation Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def build_sentence_hint_features(
    sentence: str,
    question: str,
    article: str,
    tfidf_vec,
) -> list:
    """
    Features for hint sentence scoring.  (MB-HG-02)
    Returns [cosine_sim, keyword_overlap, position, length].
    """
    q_tokens  = set(question.split())
    s_tokens  = set(sentence.split())
    cs        = float(cosine_similarity(
        tfidf_vec.transform([question]),
        tfidf_vec.transform([sentence])
    )[0, 0])
    kwov      = jaccard_similarity(q_tokens, s_tokens)
    pos       = sentence_position(sentence, article)
    length    = sentence_length_feature(sentence)
    return [cs, kwov, pos, length]


def build_hint_training_data(df: pd.DataFrame, tfidf_vec, n_rows: int = 3000):
    """
    Build (X, y) for hint ranker.
    y = cosine similarity of sentence to question (continuous regression target).
    """
    X_rows, y_scores = [], []

    for _, row in df.head(n_rows).iterrows():
        sentences = split_sentences(row["article"])
        for s in sentences:
            feat = build_sentence_hint_features(s, row["question"], row["article"], tfidf_vec)
            cs   = float(cosine_similarity(
                tfidf_vec.transform([row["question"]]),
                tfidf_vec.transform([s])
            )[0, 0])
            X_rows.append(feat)
            y_scores.append(cs)

    return np.array(X_rows, dtype=np.float32), np.array(y_scores, dtype=np.float32)


def get_hints(row: pd.Series, hint_ranker, tfidf_vec) -> list:
    """
    Generate 3 graduated hints for one RACE sample.  (MB-HG-03, MB-HG-04)
    Hint 1 = lowest cosine-sim relevant sentence.
    Hint 3 = highest cosine-sim sentence.
    """
    ranked = rank_sentences_by_cosine(row["question"], row["article"], tfidf_vec)
    if not ranked:
        return ["Read the passage carefully.", "Think about the main idea.", "Look for the key detail."]

    # Filter to sentences with at least some relevance
    relevant = [(s, sc) for s, sc in ranked if sc > 0.01]
    if len(relevant) < 3:
        relevant = ranked[:3]

    # Spread out: pick low, mid, high similarity
    n = len(relevant)
    hint_high = relevant[0][0]                     # highest sim
    hint_mid  = relevant[n // 2][0]                # middle
    hint_low  = relevant[min(n - 1, n // 3 * 2)][0]  # lower

    # Return as [hint1 (general), hint2 (specific), hint3 (near-explicit)]
    return [hint_low, hint_mid, hint_high]


# ──────────────────────────────────────────────────────────────────────────────
# MB-DA-02: Frequency-Based Substitution Distractors
# ──────────────────────────────────────────────────────────────────────────────

def frequency_based_distractors(
    article: str,
    correct_answer: str,
    top_n: int = 3,
) -> list:
    """
    MB-DA-02: Identify high-frequency content words (nouns, proper nouns via
    frequency counting + OHE).  Substitute correct answer with similarly frequent
    but semantically distinct terms as distractors.

    Returns a list of up to top_n distractor strings.
    """
    content = extract_content_words(article, top_n=50)
    ans_tokens = set(correct_answer.lower().split())

    # Filter out words too similar to the correct answer
    candidates = [
        w for w in content
        if w not in ans_tokens
        and jaccard_similarity(ans_tokens, set(w.split())) < 0.4
        and len(w) > 2
    ]

    # Prefer longer / more specific terms (multi-word if present)
    candidates.sort(key=lambda w: (-len(w.split()), -article.lower().count(w)))

    distractors = []
    seen = set()
    for c in candidates:
        if c not in seen:
            distractors.append(c)
            seen.add(c)
        if len(distractors) >= top_n:
            break

    while len(distractors) < top_n:
        distractors.append("alternative option")
    return distractors


# ──────────────────────────────────────────────────────────────────────────────
# MB-DA-03: Rule-Based Hint Extraction (bag-of-important-words overlap)
# ──────────────────────────────────────────────────────────────────────────────

def rule_based_hints(
    article: str,
    question: str,
    top_k: int = 3,
) -> list:
    """
    MB-DA-03: Apply a bag-of-important-words overlap heuristic.
    Find passage sentences sharing the most content words with the question;
    present in descending relevance order as hints.

    Returns list of (sentence, overlap_score) tuples.
    """
    sentences = split_sentences(article)
    if not sentences:
        return [("Read the passage carefully.", 0.0)]

    q_words = set(extract_content_words(question, top_n=20))
    if not q_words:
        q_words = set(question.lower().split())

    scored = []
    for s in sentences:
        s_words = set(extract_content_words(s, top_n=20)) | set(s.lower().split())
        overlap = len(q_words & s_words) / max(len(q_words), 1)
        scored.append((s, overlap))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# ──────────────────────────────────────────────────────────────────────────────
# BLEU-1 evaluation helper
# ──────────────────────────────────────────────────────────────────────────────

def bleu1_score(hypothesis: str, reference: str) -> float:
    """Simple BLEU-1 (unigram precision).  (MB-EV-08)"""
    hyp_tokens = hypothesis.lower().split()
    ref_tokens = set(reference.lower().split())
    if not hyp_tokens:
        return 0.0
    matches = sum(1 for t in hyp_tokens if t in ref_tokens)
    return matches / len(hyp_tokens)


# ──────────────────────────────────────────────────────────────────────────────
# Distractor evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_distractors(df: pd.DataFrame, ranker, tfidf_vec, bow_vec, n: int = 100):
    """
    Evaluate distractor generation on n samples.  (MB-EV-01 … MB-EV-09)
    """
    precisions, recalls, bleu_scores, diversity_scores = [], [], [], []
    not_correct = 0

    for _, row in df.head(n).iterrows():
        correct_opt   = row["answer"]
        correct_text  = row[correct_opt]
        wrong_options = [row[o].lower() for o in OPTION_COLS if o != correct_opt]
        distractors   = get_distractors(row, ranker, tfidf_vec, bow_vec)

        # Precision: distractor ≠ correct answer
        prec = sum(1 for d in distractors if correct_text not in d) / 3
        precisions.append(prec)

        # Recall: fraction of original wrong options roughly matched
        matched = 0
        for d in distractors:
            if any(jaccard_similarity(set(d.split()), set(w.split())) > 0.2
                   for w in wrong_options):
                matched += 1
        recalls.append(matched / 3)

        # BLEU-1
        bleu = np.mean([bleu1_score(d, w) for d in distractors for w in wrong_options])
        bleu_scores.append(float(bleu))

        # Diversity: pairwise cosine distance
        d_vecs = tfidf_vec.transform(distractors)
        sim_mat = cosine_similarity(d_vecs)
        # Average distance (1 - sim) for upper triangle
        n_pair = 0
        dist_sum = 0
        for i in range(3):
            for j in range(i + 1, 3):
                dist_sum += 1 - sim_mat[i, j]
                n_pair += 1
        diversity_scores.append(dist_sum / n_pair if n_pair else 0)

        # Accuracy: top distractor is not the correct answer
        if correct_text not in distractors[0]:
            not_correct += 1

    mean_prec = np.mean(precisions)
    mean_rec  = np.mean(recalls)
    f1        = 2 * mean_prec * mean_rec / (mean_prec + mean_rec + 1e-8)
    accuracy  = not_correct / n

    print(f"\n[Distractor Evaluation — {n} samples]")
    print(f"  Precision       : {mean_prec:.4f}")
    print(f"  Recall          : {mean_rec:.4f}")
    print(f"  F1              : {f1:.4f}")
    print(f"  Accuracy        : {accuracy:.4f}")
    print(f"  BLEU-1          : {np.mean(bleu_scores):.4f}")
    print(f"  Avg Diversity   : {np.mean(diversity_scores):.4f}")

    return {"precision": mean_prec, "recall": mean_rec, "f1": f1, "accuracy": accuracy,
            "bleu1": np.mean(bleu_scores), "diversity": np.mean(diversity_scores)}


# ──────────────────────────────────────────────────────────────────────────────
# Precision@K for hints
# ──────────────────────────────────────────────────────────────────────────────

def precision_at_k(df: pd.DataFrame, tfidf_vec, k: int = 3, n: int = 200) -> float:
    """
    Precision@K: fraction of top-K hint sentences that contain the correct answer text.
    (MB-EV-07)
    """
    hits = 0
    total = 0
    for _, row in df.head(n).iterrows():
        ranked = rank_sentences_by_cosine(row["question"], row["article"], tfidf_vec)
        top_k  = [s for s, _ in ranked[:k]]
        ans    = row[row["answer"]].lower()
        if any(ans in s.lower() for s in top_k):
            hits += 1
        total += 1
    return hits / total if total else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("MODEL B TRAINING PIPELINE")
    print("=" * 70)

    train_df, val_df, _ = load_all_splits(DATA_DIR)
    train_df = train_df.sample(min(10000, len(train_df)), random_state=42).reset_index(drop=True)

    tfidf_vec = load_tfidf_vectorizer()
    bow_vec   = load_bow_vectorizer()

    # ── Distractor Ranker ─────────────────────────────────────────────────────
    print("\n[Step 1] Building distractor training data …")
    X_dist, y_dist = build_distractor_training_data(train_df, tfidf_vec, bow_vec, n_rows=3000)
    print(f"  Distractor dataset: {X_dist.shape}, pos rate: {y_dist.mean():.3f}")

    print("[Step 2] Training distractor ranker (Logistic Regression) …")
    dist_ranker = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    dist_ranker.fit(X_dist, y_dist)
    save_model(dist_ranker, "distractor_ranker_lr")

    print("[Step 3] Training distractor ranker (Random Forest) …")
    dist_ranker_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    dist_ranker_rf.fit(X_dist, y_dist)
    save_model(dist_ranker_rf, "distractor_ranker_rf")

    # ── Distractor Evaluation ─────────────────────────────────────────────────
    eval_dist = evaluate_distractors(val_df, dist_ranker, tfidf_vec, bow_vec, n=200)

    # ── Hint Ranker ───────────────────────────────────────────────────────────
    print("\n[Step 4] Building hint training data …")
    X_hint, y_hint = build_hint_training_data(train_df, tfidf_vec, n_rows=2000)
    print(f"  Hint dataset: {X_hint.shape}")

    print("[Step 5] Training hint ranker (Logistic Regression) …")
    hint_ranker = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    # Binarise: 1 = high-relevance hint, 0 = low
    y_hint_bin = (y_hint > np.percentile(y_hint, 70)).astype(int)
    hint_ranker.fit(X_hint, y_hint_bin)
    save_model(hint_ranker, "hint_ranker_lr")

    # R² on continuous scores using RF regressor
    from sklearn.ensemble import RandomForestRegressor
    hint_reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    hint_reg.fit(X_hint, y_hint)
    save_model(hint_reg, "hint_ranker_rf_reg")

    # ── Hint Evaluation ───────────────────────────────────────────────────────
    print("\n[Step 6] Evaluating hints …")
    pk3 = precision_at_k(val_df, tfidf_vec, k=3, n=300)
    print(f"  Precision@3 (hints): {pk3:.4f}")

    # R² on a held-out set
    X_hint_val, y_hint_val = build_hint_training_data(val_df, tfidf_vec, n_rows=500)
    y_hint_pred = hint_reg.predict(X_hint_val)
    r2 = r2_score(y_hint_val, y_hint_pred)
    print(f"  Hint Ranker R²: {r2:.4f}")

    print("\n[Model B Training Complete]")
    print(f"  Distractor F1 : {eval_dist['f1']:.4f}")
    print(f"  Precision@3   : {pk3:.4f}")
    print(f"  Hint R²       : {r2:.4f}")


if __name__ == "__main__":
    main()


def evaluate_mb_da02_da03(val_df, tfidf_vec):
    """Standalone evaluation of MB-DA-02 and MB-DA-03 approaches."""
    import numpy as np

    print("\n[MB-DA-02] Frequency-Based Substitution — evaluation …")
    freq_prec, freq_rec = [], []
    for _, row in val_df.head(100).iterrows():
        correct_opt  = row["answer"]
        correct_text = row[correct_opt]
        wrong_opts   = [row[o].lower() for o in OPTION_COLS if o != correct_opt]
        fd = frequency_based_distractors(row["article"], correct_text)
        prec = sum(1 for d in fd if correct_text not in d) / 3
        rec  = sum(
            1 for d in fd
            if any(jaccard_similarity(set(d.split()), set(w.split())) > 0.15 for w in wrong_opts)
        ) / 3
        freq_prec.append(prec)
        freq_rec.append(rec)
    fb_prec = np.mean(freq_prec)
    fb_rec  = np.mean(freq_rec)
    fb_f1   = 2 * fb_prec * fb_rec / (fb_prec + fb_rec + 1e-8)
    print(f"  Precision: {fb_prec:.4f}  Recall: {fb_rec:.4f}  F1: {fb_f1:.4f}")

    print("\n[MB-DA-03] Rule-Based Hint Extraction — evaluation …")
    rb_hits = 0
    for _, row in val_df.head(100).iterrows():
        hints_rb = rule_based_hints(row["article"], row["question"], top_k=3)
        ans_text = row[row["answer"]].lower()
        if any(ans_text in h[0].lower() for h in hints_rb):
            rb_hits += 1
    print(f"  Precision@3 (answer contained in top-3 rule-based hints): {rb_hits/100:.4f}")
    return {"mb_da02_f1": fb_f1, "mb_da03_p3": rb_hits / 100}
