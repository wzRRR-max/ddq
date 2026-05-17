"""KNN + TF-IDF：根据合作文本预测医院（课程分类算法演示）。"""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


def build_text_column(df: pd.DataFrame) -> pd.Series:
    cols = ["title", "clinical_problem", "expected_outcome", "team"]
    parts = []
    for c in cols:
        if c in df.columns:
            parts.append(df[c].fillna("").astype(str))
    if not parts:
        return pd.Series([""] * len(df))
    out = parts[0]
    for p in parts[1:]:
        out = out + " " + p
    return out


def train_knn_hospital(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
    n_neighbors: int = 3,
) -> tuple[Pipeline, dict]:
    X = build_text_column(df)
    y = df["hospital"].astype(str)
    if len(df) < 6:
        raise ValueError("样本过少：请先成功导入三家医院 Excel 数据。")

    vc = y.value_counts()
    stratify = y if vc.min() >= 2 and len(df) >= 9 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    k = min(max(1, n_neighbors), len(X_train))
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1, 2))),
            ("knn", KNeighborsClassifier(n_neighbors=k)),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    return pipe, {
        "classification_report": report,
        "y_test": list(y_test),
        "pred": list(pred),
    }
