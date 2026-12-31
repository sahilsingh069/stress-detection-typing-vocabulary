"""Compact text classifier for Cadence. No downloads or pretrained encoders."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import text_features


MIN_WORDS = 8


def official_split(path):
    # Keep the public test set out of both model selection and the shipped weights.
    rows = pd.read_csv(path, usecols=["post_id", "text", "label"])
    rows["stress_label"] = rows["label"].map(config.DREADDIT_LABEL_MAP)
    if rows.isna().any().any():
        raise ValueError("Incomplete Dreaddit split")
    return rows


def design(texts):
    if text_features._VADER is None:
        raise RuntimeError("Install the NLTK vader_lexicon before fitting the extension model")
    text = texts.reset_index(drop=True).rename("text")
    return pd.concat([text, text_features.build_text_features(text)], axis=1)


def pipeline(ling_cols):
    pre = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), "text"),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  min_df=10, sublinear_tf=True), "text"),
        ("ling", StandardScaler(), ling_cols),
    ], transformer_weights={"ling": 0.08})
    return Pipeline([("pre", pre), ("clf", LogisticRegression(
        class_weight="balanced", C=1, solver="liblinear", max_iter=500, random_state=42))])


def fit():
    train = official_split(config.DREADDIT_TRAIN_PATH)
    x = design(train["text"])
    cols = list(x.columns[1:])
    return pipeline(cols).fit(x, train["stress_label"]), cols
