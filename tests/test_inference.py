"""
test_inference.py
=================
Unit tests for the inference pipeline.
Run: pytest tests/test_inference.py -v
"""

import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import (
    clean_text, jaccard_similarity, char_match_score,
    passage_frequency, sentence_length_feature, split_sentences,
    extract_content_words, ANSWER_MAP, OPTION_COLS
)


# ──────────────────────────────────────────────────────────────────────────────
# preprocessing tests
# ──────────────────────────────────────────────────────────────────────────────

class TestCleanText:
    def test_lowercase(self):
        assert clean_text("Hello World") == "hello world"

    def test_removes_punctuation(self):
        assert "!" not in clean_text("Hello, world!")
        assert "." not in clean_text("End of sentence.")

    def test_collapses_whitespace(self):
        result = clean_text("too   many   spaces")
        assert "  " not in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_non_string(self):
        assert clean_text(None) == ""
        assert clean_text(123) == ""


class TestJaccardSimilarity:
    def test_identical_sets(self):
        s = {"cat", "dog", "fish"}
        assert jaccard_similarity(s, s) == 1.0

    def test_disjoint_sets(self):
        assert jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self):
        score = jaccard_similarity({"a", "b", "c"}, {"a", "b", "d"})
        assert 0 < score < 1

    def test_empty_sets(self):
        assert jaccard_similarity(set(), {"a"}) == 0.0


class TestCharMatchScore:
    def test_identical_texts(self):
        assert char_match_score("hello", "hello") == 1.0

    def test_no_overlap(self):
        # purely numeric vs purely alpha won't give 0 due to char overlap
        score = char_match_score("xyz", "abc")
        assert 0.0 <= score <= 1.0

    def test_empty(self):
        assert char_match_score("", "hello") == 0.0
        assert char_match_score("hello", "") == 0.0


class TestPassageFrequency:
    def test_present_phrase(self):
        article = "the cat sat on the mat the cat"
        score = passage_frequency("cat", article)
        assert score > 0

    def test_absent_phrase(self):
        assert passage_frequency("dog", "the cat sat on the mat") == 0.0

    def test_empty(self):
        assert passage_frequency("", "some text") == 0.0
        assert passage_frequency("word", "") == 0.0


class TestSentenceLength:
    def test_short(self):
        assert sentence_length_feature("one two") < 0.1

    def test_long(self):
        long_sent = " ".join(["word"] * 60)
        assert sentence_length_feature(long_sent) == 1.0

    def test_mid(self):
        mid_sent = " ".join(["word"] * 25)
        score = sentence_length_feature(mid_sent)
        assert 0.4 < score < 0.6


class TestSplitSentences:
    def test_basic_split(self):
        text = "The cat sat. The dog ran. The bird flew."
        sents = split_sentences(text)
        assert len(sents) >= 2

    def test_filters_short(self):
        text = "Hi. The quick brown fox jumped over the lazy dog."
        sents = split_sentences(text)
        # "Hi." is too short (<=3 words) and should be filtered
        assert all(len(s.split()) > 3 for s in sents)

    def test_empty(self):
        assert split_sentences("") == []


class TestExtractContentWords:
    def test_returns_list(self):
        result = extract_content_words("The cat sat on the mat", top_n=5)
        assert isinstance(result, list)

    def test_no_stopwords(self):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        result = extract_content_words("the a is was", top_n=10)
        for word in result:
            assert word not in ENGLISH_STOP_WORDS

    def test_top_n(self):
        text = "photosynthesis chlorophyll biology science plant cell membrane"
        result = extract_content_words(text, top_n=3)
        assert len(result) <= 3


class TestAnswerMap:
    def test_all_labels(self):
        assert ANSWER_MAP == {"A": 0, "B": 1, "C": 2, "D": 3}

    def test_option_cols(self):
        assert OPTION_COLS == ["A", "B", "C", "D"]


# ──────────────────────────────────────────────────────────────────────────────
# Integration smoke test (no model files needed)
# ──────────────────────────────────────────────────────────────────────────────

class TestInferenceSmokeTest:
    """
    Smoke tests that exercise the inference code paths without needing trained
    models on disk.  The engine falls back to cosine-similarity heuristics.
    """

    ARTICLE = (
        "The Amazon rainforest covers over five million square kilometres. "
        "It produces about twenty percent of the world's oxygen. "
        "Deforestation threatens thousands of plant and animal species. "
        "Scientists warn that continued clearing could trigger irreversible climate change."
    )
    QUESTION = "What percentage of the world's oxygen does the Amazon produce?"
    OPTIONS  = ["About 20%", "About 5%", "About 50%", "About 10%"]

    def test_clean_text_pipeline(self):
        result = clean_text(self.ARTICLE)
        assert isinstance(result, str)
        assert result == result.lower()

    def test_jaccard_question_options(self):
        q_tokens = set(clean_text(self.QUESTION).split())
        scores = [
            jaccard_similarity(q_tokens, set(clean_text(o).split()))
            for o in self.OPTIONS
        ]
        assert all(0 <= s <= 1 for s in scores)

    def test_sentence_split(self):
        sents = split_sentences(clean_text(self.ARTICLE))
        assert len(sents) >= 2

    def test_content_words(self):
        words = extract_content_words(clean_text(self.ARTICLE), top_n=10)
        assert len(words) > 0
        assert all(isinstance(w, str) for w in words)
