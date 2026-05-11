"""
preprocessing.py
================
Text cleaning, OHE feature engineering, and TF-IDF feature engineering
for the RACE Reading Comprehension project.

Also handles automatic train/dev/test splitting when the Kaggle download
contains identical files (a known issue with the RACE dataset on Kaggle).

All functions are designed to be importable and reusable across training,
evaluation, and inference pipelines.
"""

import re
import string
import os
import numpy as np
import pandas as pd
import joblib
import scipy.sparse as sp

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

ANSWER_MAP  = {"A": 0, "B": 1, "C": 2, "D": 3}
OPTION_COLS = ["A", "B", "C", "D"]

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR_A  = os.path.join(os.path.dirname(__file__), "..", "models", "model_a")


# ──────────────────────────────────────────────────────────────────────────────
# 0. Data Splitting  (DAT-01 … DAT-06)
#    Automatically called by load_all_splits() when all three CSVs are identical,
#    which is the case with the standard Kaggle RACE download.
# ──────────────────────────────────────────────────────────────────────────────

def _files_are_identical(path_a: str, path_b: str) -> bool:
    """
    Check if two CSVs are identical by comparing row counts AND first 5 articles.
    """
    try:
        # First check row counts — if different, they're already split
        count_a = sum(1 for _ in open(path_a))
        count_b = sum(1 for _ in open(path_b))
        if count_a != count_b:
            return False
        # Then check content
        df_a = pd.read_csv(path_a, index_col=0, usecols=["article"], nrows=5)
        df_b = pd.read_csv(path_b, index_col=0, usecols=["article"], nrows=5)
        return df_a["article"].tolist() == df_b["article"].tolist()
    except Exception:
        return False


def ensure_splits(data_dir: str) -> None:
    """
    Check whether train.csv / dev.csv / test.csv are all identical (Kaggle
    duplicate issue).  If they are, re-split train.csv into proper
    80 / 10 / 10 stratified splits and overwrite the three files in-place.

    This is called automatically at the top of load_all_splits() so no
    manual intervention is needed.

    Split ratios  : 80 % train  |  10 % dev  |  10 % test
    Stratified on : answer column (keeps ~25 % per class in every split)
    Random seed   : 42  (reproducible)
    """
    train_path = os.path.join(data_dir, "train.csv")

    # Resolve val path — support both 'dev.csv' and 'val.csv'
    dev_path = os.path.join(data_dir, "dev.csv")
    if not os.path.exists(dev_path):
        dev_path = os.path.join(data_dir, "val.csv")

    test_path = os.path.join(data_dir, "test.csv")

    # Nothing to do if dev/test don't exist yet
    if not os.path.exists(dev_path) or not os.path.exists(test_path):
        print("[ensure_splits] dev/test not found — skipping split check.")
        return

    # Check if all three files are duplicates
    if not (_files_are_identical(train_path, dev_path) and
            _files_are_identical(train_path, test_path)):
        # Files are already different — proper splits already exist
        return

    print("[ensure_splits] All three CSVs are identical (Kaggle duplicate issue).")
    print("[ensure_splits] Re-splitting into 80/10/10 stratified splits …")

    df = pd.read_csv(train_path, index_col=0)

    train_df, temp_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["answer"]
    )
    dev_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["answer"]
    )

    train_df.to_csv(train_path, index=False)
    dev_df.to_csv(dev_path,     index=False)
    test_df.to_csv(test_path,   index=False)

    print(f"[ensure_splits] Done — train: {len(train_df)} | "
          f"dev: {len(dev_df)} | test: {len(test_df)}")
    print(f"[ensure_splits] Answer balance (train):\n"
          f"{train_df['answer'].value_counts().to_string()}")


# ──────────────────────────────────────────────────────────────────────────────
# 1. Text Cleaning  (PRE-01, PRE-02, PRE-03)
# ──────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Lowercase, remove punctuation, collapse whitespace.
    Does NOT remove stopwords here — TfidfVectorizer handles that.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_row(row: pd.Series) -> pd.Series:
    """Apply clean_text to article, question, and all option columns."""
    row = row.copy()
    for col in ["article", "question"] + OPTION_COLS:
        if col in row:
            row[col] = clean_text(row[col])
    return row


# ──────────────────────────────────────────────────────────────────────────────
# 2. Data Loading  (DAT-01 … DAT-06)
# ──────────────────────────────────────────────────────────────────────────────

def load_split(path: str, clean: bool = True) -> pd.DataFrame:
    """
    Load one CSV split.  Validates columns, maps answer labels to int,
    drops rows with any NaN in critical columns.

    Uses index_col=0 to silently drop the 'Unnamed: 0' column that
    pandas adds when a DataFrame is saved with index=True (common in
    the Kaggle RACE download).
    """
    # index_col=0 drops the leftover pandas index column ('Unnamed: 0')
    df = pd.read_csv(path, index_col=0)

    required_cols = {"id", "article", "question", "A", "B", "C", "D", "answer"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    # DAT-04: handle missing values
    critical = ["article", "question", "A", "B", "C", "D", "answer"]
    before = len(df)
    df = df.dropna(subset=critical).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"[load_split] Dropped {dropped} rows with NaN in {path}")

    # DAT-05: convert answer to int index
    df["label"] = df["answer"].map(ANSWER_MAP)

    if clean:
        print(f"[load_split] Cleaning text for {path} …")
        df = df.apply(clean_row, axis=1)

    return df


def load_all_splits(data_dir: str = "data/raw", clean: bool = True):
    """
    Load train, dev/val, test splits.  Returns (train_df, val_df, test_df).

    Two things happen automatically before any CSV is read:
      1. ensure_splits() detects and fixes the Kaggle duplicate-file issue
         by re-splitting the single file into proper 80/10/10 stratified splits.
      2. Accepts either 'dev.csv' (RACE default on Kaggle) or 'val.csv' for
         the validation split — whichever exists on disk.
    """
    # Step 1: fix duplicate splits if needed
    ensure_splits(data_dir)

    # Step 2: load train
    train = load_split(os.path.join(data_dir, "train.csv"), clean=clean)

    # Step 3: support both 'dev.csv' and 'val.csv'
    val_path = os.path.join(data_dir, "dev.csv")
    if not os.path.exists(val_path):
        val_path = os.path.join(data_dir, "val.csv")
    val = load_split(val_path, clean=clean)

    # Step 4: load test
    test = load_split(os.path.join(data_dir, "test.csv"), clean=clean)

    print(f"[load_all_splits] train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


# ──────────────────────────────────────────────────────────────────────────────
# 3. TF-IDF Vectorisation  (TF-01 … TF-12)
# ──────────────────────────────────────────────────────────────────────────────

def build_tfidf_vectorizer(
    max_features: int = 10000,
    ngram_range: tuple = (1, 2),
    sublinear_tf: bool = True,
    min_df: int = 2,
    max_df: float = 0.95,
) -> TfidfVectorizer:
    """Return a configured (unfitted) TfidfVectorizer."""
    return TfidfVectorizer(
        max_features=max_features,
        stop_words="english",       # PRE-03 / TF-02
        sublinear_tf=sublinear_tf,  # TF-03
        ngram_range=ngram_range,    # TF-05
        min_df=min_df,              # TF-06
        max_df=max_df,              # TF-07
        norm="l2",
    )


def fit_tfidf_on_articles(train_df: pd.DataFrame, **kwargs) -> TfidfVectorizer:
    """
    Fit TF-IDF on TRAINING article column only.  (TF-01: fit only on train.)
    Saves the fitted vectorizer to models/model_a/tfidf_vectorizer.pkl.  (TF-09)
    """
    vectorizer = build_tfidf_vectorizer(**kwargs)
    corpus = train_df["article"].tolist()
    vectorizer.fit(corpus)  # fit only — no transform yet

    save_path = os.path.join(MODELS_DIR_A, "tfidf_vectorizer.pkl")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(vectorizer, save_path)
    print(f"[fit_tfidf_on_articles] Saved vectorizer → {save_path}")
    return vectorizer


def load_tfidf_vectorizer() -> TfidfVectorizer:
    """Load saved TF-IDF vectorizer from disk.  (TF-10)"""
    path = os.path.join(MODELS_DIR_A, "tfidf_vectorizer.pkl")
    return joblib.load(path)


def build_combined_text(row: pd.Series, option_col: str) -> str:
    """
    Build the concatenated feature string for one (article, question, option).
    Article is doubled to give it more weight.  (TF-12)
    """
    return f"{row['article']} {row['article']} {row['question']} {row[option_col]}"


def vectorize_verification_features(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    fit: bool = False,
) -> tuple:
    """
    For each row produce 4 sparse TF-IDF vectors (one per option) and
    4 cosine-similarity scalars vs the article+question.

    Returns
    -------
    X_sparse : scipy.sparse matrix, shape (4*N, max_features)
    y        : np.ndarray of int labels (0=A … 3=D), shape (4*N,)
               1 if this option is the correct answer, 0 otherwise
    """
    texts = []
    labels = []

    for _, row in df.iterrows():
        for i, opt in enumerate(OPTION_COLS):
            combined = build_combined_text(row, opt)
            texts.append(combined)
            labels.append(1 if row["label"] == i else 0)

    if fit:
        X = vectorizer.fit_transform(texts)
    else:
        X = vectorizer.transform(texts)   # TF-01: no refit on val/test

    return X, np.array(labels)


# ──────────────────────────────────────────────────────────────────────────────
# 4. One-Hot Encoding / Bag-of-Words Features  (OHE-01 … OHE-05)
# ──────────────────────────────────────────────────────────────────────────────

def build_bow_vectorizer(max_features: int = 10000) -> CountVectorizer:
    """Return a configured (unfitted) CountVectorizer for OHE/BoW features."""
    return CountVectorizer(
        max_features=max_features,
        stop_words="english",
        binary=True,   # binary = one-hot presence, not count
        ngram_range=(1, 1),
        min_df=2,
        max_df=0.95,
    )


def fit_bow_vectorizer(train_df: pd.DataFrame, max_features: int = 10000) -> CountVectorizer:
    """Fit BoW/OHE vectorizer on training articles only."""
    cv = build_bow_vectorizer(max_features=max_features)
    corpus = train_df["article"].tolist()
    cv.fit(corpus)
    save_path = os.path.join(MODELS_DIR_A, "bow_vectorizer.pkl")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(cv, save_path)
    print(f"[fit_bow_vectorizer] Saved BoW vectorizer → {save_path}")
    return cv


def load_bow_vectorizer() -> CountVectorizer:
    path = os.path.join(MODELS_DIR_A, "bow_vectorizer.pkl")
    return joblib.load(path)


# ──────────────────────────────────────────────────────────────────────────────
# 5. Handcrafted Lexical Features  (LEX-01 … LEX-06)
# ──────────────────────────────────────────────────────────────────────────────

def cosine_sim_texts(text_a: str, text_b: str, vectorizer: TfidfVectorizer) -> float:
    """Cosine similarity between two text strings using the fitted vectorizer."""
    vecs = vectorizer.transform([text_a, text_b])
    return float(cosine_similarity(vecs[0], vecs[1])[0, 0])


def jaccard_similarity(set_a: set, set_b: set) -> float:
    """Jaccard similarity between two token sets.  (LEX-02)"""
    if not set_a or not set_b:
        return 0.0
    inter = set_a & set_b
    union = set_a | set_b
    return len(inter) / len(union)


def char_match_score(text_a: str, text_b: str) -> float:
    """Fraction of characters in text_a that also appear in text_b.  (LEX-03)"""
    if not text_a or not text_b:
        return 0.0
    chars_a = set(text_a.replace(" ", ""))
    chars_b = set(text_b.replace(" ", ""))
    return len(chars_a & chars_b) / len(chars_a) if chars_a else 0.0


def passage_frequency(phrase: str, article: str) -> float:
    """How many times phrase appears in article, normalised by article length.  (LEX-04)"""
    if not phrase or not article:
        return 0.0
    tokens = article.split()
    count = article.count(phrase)
    return count / max(len(tokens), 1)


def sentence_position(sentence: str, article: str) -> float:
    """Normalised position of sentence in article (0=start, 1=end).  (LEX-05)"""
    sentences = re.split(r"[.!?]+", article)
    for i, s in enumerate(sentences):
        if sentence.strip() in s:
            return i / max(len(sentences) - 1, 1)
    return 0.5


def sentence_length_feature(sentence: str) -> float:
    """Word count of sentence, normalised to [0,1] assuming max 50 words.  (LEX-06)"""
    return min(len(sentence.split()) / 50.0, 1.0)


def build_lexical_features(
    df: pd.DataFrame, vectorizer: TfidfVectorizer
) -> np.ndarray:
    """
    Build a matrix of handcrafted lexical features for answer verification.
    Returns shape (N, 4*num_features) — 4 options × features per option.
    Features per option: cosine_sim, jaccard, char_match, passage_freq.
    """
    rows = []
    for _, row in df.iterrows():
        feat_row = []
        aq_text = f"{row['article']} {row['question']}"
        q_tokens = set(row["question"].split())
        for opt in OPTION_COLS:
            opt_text = row[opt]
            opt_tokens = set(opt_text.split())
            cs = cosine_sim_texts(aq_text, opt_text, vectorizer)
            jac = jaccard_similarity(q_tokens, opt_tokens)
            cm = char_match_score(opt_text, row["article"])
            pf = passage_frequency(opt_text, row["article"])
            feat_row.extend([cs, jac, cm, pf])
        rows.append(feat_row)
    return np.array(rows, dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# 6. Sentence-Level Utilities (used by Model B hint + distractor pipelines)
# ──────────────────────────────────────────────────────────────────────────────

def split_sentences(text: str) -> list:
    """Split text into sentences on . ! ?"""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sents if len(s.split()) > 3]


def rank_sentences_by_cosine(
    question: str,
    article: str,
    vectorizer: TfidfVectorizer,
) -> list:
    """
    Return article sentences sorted by cosine similarity to question.
    Returns list of (sentence, score) tuples, descending.
    """
    sentences = split_sentences(article)
    if not sentences:
        return []
    docs = [question] + sentences
    mat = vectorizer.transform(docs)
    q_vec = mat[0]
    s_vecs = mat[1:]
    scores = cosine_similarity(q_vec, s_vecs)[0]
    ranked = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)
    return ranked


def extract_content_words(text: str, top_n: int = 20) -> list:
    """
    Return the top_n most frequent non-stopword tokens from text.
    Used for keyword overlap in OHE candidate extraction.  (OHE-05)
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    tokens = re.findall(r"\b\w{3,}\b", text.lower())
    tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    return sorted(freq, key=freq.get, reverse=True)[:top_n]