"""
inference.py
============
Unified inference API for Model A and Model B.
Loaded once at startup; used by the Streamlit UI and tests.

Usage:
    from inference import RACEInference
    engine = RACEInference()
    result = engine.run(article, question, options)
"""

import os
import sys
import time
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import (
    clean_text, split_sentences, rank_sentences_by_cosine,
    jaccard_similarity, char_match_score, passage_frequency,
    build_combined_text, extract_content_words,
    OPTION_COLS, ANSWER_MAP
)

MODELS_DIR_A = os.path.join(os.path.dirname(__file__), "..", "models", "model_a")
MODELS_DIR_B = os.path.join(os.path.dirname(__file__), "..", "models", "model_b", "traditional")
TRAD_DIR_A   = os.path.join(MODELS_DIR_A, "traditional")

OPTION_LABELS = ["A", "B", "C", "D"]


def _load(path: str):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


class RACEInference:
    """
    Loads all trained models once and provides inference methods.
    All inference completes in < 10 seconds for a single article.  (CON-02)
    """

    def __init__(self):
        print("[RACEInference] Loading models …")

        # Vectorizers
        self.tfidf_vec = _load(os.path.join(MODELS_DIR_A, "tfidf_vectorizer.pkl"))
        self.bow_vec   = _load(os.path.join(MODELS_DIR_A, "bow_vectorizer.pkl"))

        # Model A classifiers
        self.lr_model       = _load(os.path.join(TRAD_DIR_A, "logistic_regression.pkl"))
        self.svm_model      = _load(os.path.join(TRAD_DIR_A, "svm.pkl"))
        self.rf_model       = _load(os.path.join(TRAD_DIR_A, "random_forest.pkl"))
        self.ensemble_model = _load(os.path.join(TRAD_DIR_A, "ensemble_soft_vote.pkl"))
        self.km_model       = _load(os.path.join(TRAD_DIR_A, "kmeans.pkl"))
        self.svd_reducer    = _load(os.path.join(TRAD_DIR_A, "svd_reducer.pkl"))

        # Model B
        self.dist_ranker  = _load(os.path.join(MODELS_DIR_B, "distractor_ranker_lr.pkl"))
        self.hint_ranker  = _load(os.path.join(MODELS_DIR_B, "hint_ranker_lr.pkl"))
        self.hint_reg     = _load(os.path.join(MODELS_DIR_B, "hint_ranker_rf_reg.pkl"))

        print("[RACEInference] Ready.")

    # ──────────────────────────────────────────────────────────────────────────
    # Internal feature builder
    # ──────────────────────────────────────────────────────────────────────────

    def _build_features(self, article: str, question: str, options: list) -> np.ndarray:
        """Build 20-dim feature vector for one (article, question, options) sample."""
        from sklearn.metrics.pairwise import cosine_similarity

        feat = []
        aq = f"{article} {article} {question}"

        for opt_text in options:
            if self.tfidf_vec:
                cs_tfidf = float(cosine_similarity(
                    self.tfidf_vec.transform([aq]),
                    self.tfidf_vec.transform([opt_text])
                )[0, 0])
            else:
                cs_tfidf = 0.0

            if self.bow_vec:
                cs_bow = float(cosine_similarity(
                    self.bow_vec.transform([aq]),
                    self.bow_vec.transform([opt_text])
                )[0, 0])
            else:
                cs_bow = 0.0

            jac = jaccard_similarity(set(question.split()), set(opt_text.split()))
            cm  = char_match_score(opt_text, article)
            pf  = passage_frequency(opt_text, article)

            feat.extend([cs_tfidf, cs_bow, jac, cm, pf])

        return np.array(feat, dtype=np.float32).reshape(1, -1)

    # ──────────────────────────────────────────────────────────────────────────
    # Model A — Answer Verification
    # ──────────────────────────────────────────────────────────────────────────

    def verify_answer(self, article: str, question: str, options: list,
                      model: str = "ensemble") -> dict:
        """
        Predict the correct answer label (0-3 → A-D).

        Parameters
        ----------
        article, question : str
        options           : list of 4 strings [A_text, B_text, C_text, D_text]
        model             : one of "lr", "svm", "rf", "ensemble" (default)

        Returns
        -------
        dict with keys: predicted_label (int), predicted_option (str),
                        probabilities (list of 4 floats), latency_ms (float)
        """
        t0 = time.time()

        article  = clean_text(article)
        question = clean_text(question)
        options  = [clean_text(o) for o in options]

        X = self._build_features(article, question, options)

        model_map = {
            "lr":       self.lr_model,
            "svm":      self.svm_model,
            "rf":       self.rf_model,
            "ensemble": self.ensemble_model,
        }
        clf = model_map.get(model, self.ensemble_model)

        if clf is None:
            # Fallback: cosine similarity argmax
            probs = [X[0, i * 5] for i in range(4)]
            predicted = int(np.argmax(probs))
        elif hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X)[0].tolist()
            # probs is shape (4,) for 4-class
            predicted = int(np.argmax(probs))
        else:
            predicted = int(clf.predict(X)[0])
            probs = [0.25] * 4
            probs[predicted] = 1.0

        latency_ms = (time.time() - t0) * 1000

        return {
            "predicted_label":  predicted,
            "predicted_option": OPTION_LABELS[predicted],
            "probabilities":    probs if len(probs) == 4 else [0.25] * 4,
            "latency_ms":       latency_ms,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Model A — Question Generation
    # ──────────────────────────────────────────────────────────────────────────

    WH_TEMPLATES = {
        "who":   "Who {rest}?",
        "what":  "What {rest}?",
        "where": "Where {rest}?",
        "when":  "When {rest}?",
        "why":   "Why {rest}?",
        "how":   "How {rest}?",
    }

    def generate_question(self, article: str, correct_answer: str) -> str:
        """
        Template-based question generation.  (MA-QG-01 … MA-QG-04)
        Returns a question string.
        """
        article_clean = clean_text(article)
        ans_clean     = clean_text(correct_answer)

        if not self.tfidf_vec:
            return f"What does the passage say about '{correct_answer}'?"

        # Step 1: find the sentence most relevant to the answer
        ranked = rank_sentences_by_cosine(ans_clean, article_clean, self.tfidf_vec)
        if not ranked:
            return f"What does the passage say about '{correct_answer}'?"

        best_sentence = ranked[0][0]

        # Step 2: apply Wh-word template
        best_sentence = best_sentence.strip().rstrip(".")
        words = best_sentence.split()

        # Detect a suitable Wh-word heuristically
        if any(w in ["he", "she", "they", "mr", "mrs", "dr"] for w in words[:5]):
            wh = "who"
        elif any(w in ["because", "due", "since", "therefore"] for w in words):
            wh = "why"
        elif any(w in ["where", "city", "country", "place", "location"] for w in words):
            wh = "where"
        elif any(w in ["when", "year", "month", "day", "time", "date"] for w in words):
            wh = "when"
        elif any(w in ["how", "method", "way", "process"] for w in words):
            wh = "how"
        else:
            wh = "what"

        # Build question by stripping the answer span from the sentence
        rest = best_sentence.replace(ans_clean, "___").strip()
        question = f"{wh.capitalize()} {rest}?"

        return question

    # ──────────────────────────────────────────────────────────────────────────
    # Model B — Distractor Generation
    # ──────────────────────────────────────────────────────────────────────────

    def get_distractors(self, article: str, question: str, correct_answer: str) -> list:
        """
        Generate 3 plausible distractors.  Returns list of 3 strings.
        """
        from model_b_train import get_distractors as _get_distractors

        import pandas as pd
        # Build a fake row for the model_b function
        row = pd.Series({
            "article":  clean_text(article),
            "question": clean_text(question),
            "answer":   "A",
            "A":        clean_text(correct_answer),
            "B": "", "C": "", "D": "",
        })
        if self.dist_ranker and self.tfidf_vec and self.bow_vec:
            return _get_distractors(row, self.dist_ranker, self.tfidf_vec, self.bow_vec)

        # Fallback: frequency-based extraction
        content = extract_content_words(article, top_n=15)
        ans_tokens = set(correct_answer.lower().split())
        distractors = [w for w in content if w not in ans_tokens][:3]
        while len(distractors) < 3:
            distractors.append("another option")
        return distractors

    # ──────────────────────────────────────────────────────────────────────────
    # Model B — Hint Generation
    # ──────────────────────────────────────────────────────────────────────────

    def get_hints(self, article: str, question: str) -> list:
        """
        Generate 3 graduated hints.  Returns list of 3 strings.
        Hint 1 = most general, Hint 3 = near-explicit.  (MB-HG-03, MB-HG-04)
        """
        from model_b_train import get_hints as _get_hints
        import pandas as pd

        row = pd.Series({
            "article":  clean_text(article),
            "question": clean_text(question),
            "answer":   "A",
            "A": "", "B": "", "C": "", "D": "",
        })
        if self.tfidf_vec:
            return _get_hints(row, self.hint_ranker, self.tfidf_vec)
        return [
            "Think carefully about the passage.",
            "Look for key terms related to the question.",
            "Re-read the relevant section of the passage.",
        ]

    # ──────────────────────────────────────────────────────────────────────────
    # Full pipeline
    # ──────────────────────────────────────────────────────────────────────────

    def run(self, article: str, question: str = None, options: list = None,
            correct_answer: str = None, model: str = "ensemble") -> dict:
        """
        Run the complete inference pipeline.

        If question is None, generate one from the article + correct_answer.
        If options is None, generate distractors from the article + correct_answer.

        Returns dict with all outputs and latency.
        """
        t0 = time.time()

        article = clean_text(article)

        if correct_answer:
            correct_answer = clean_text(correct_answer)
        if question:
            question = clean_text(question)
        else:
            question = self.generate_question(article, correct_answer or "")

        if options is None or len(options) < 4:
            distractors = self.get_distractors(article, question, correct_answer or "")
            options = [correct_answer or "correct answer"] + distractors

        verification = self.verify_answer(article, question, options, model=model)
        hints        = self.get_hints(article, question)

        total_ms = (time.time() - t0) * 1000

        return {
            "question":         question,
            "options":          options,
            "verification":     verification,
            "hints":            hints,
            "total_latency_ms": total_ms,
        }
