"""决策树、KNN、朴素贝叶斯：心脏病风险（disease）二分类。"""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocess.heart_preprocess import FEATURE_COLS


def train_three_classifiers(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    X = df[FEATURE_COLS]
    y = df["disease"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = {
        "决策树": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    KNeighborsClassifier(n_neighbors=7, weights="distance"),
                ),
            ]
        ),
        "朴素贝叶斯": GaussianNB(),
    }

    reports: dict[str, dict] = {}
    matrices: dict[str, list] = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        reports[name] = classification_report(
            y_test, pred, output_dict=True, zero_division=0
        )
        matrices[name] = confusion_matrix(y_test, pred).tolist()

    return {
        "reports": reports,
        "confusion_matrices": matrices,
        "feature_names": FEATURE_COLS,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
