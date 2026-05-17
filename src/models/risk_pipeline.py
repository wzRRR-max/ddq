"""训练并持久化心脏病风险预测管道；供单条/批量推理使用。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RISK_ADVICE_MODEL_PATH
from src.preprocess.heart_preprocess import FEATURE_COLS


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=10,
                    min_samples_leaf=4,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train_and_save(df: pd.DataFrame, path: Path | None = None) -> dict[str, Any]:
    path = path or RISK_ADVICE_MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    X = df[FEATURE_COLS].astype(float)
    y = df["disease"].astype(int)
    pipe = _build_pipeline()
    pipe.fit(X, y)
    bundle = {
        "pipeline": pipe,
        "feature_names": list(FEATURE_COLS),
        "n_train": int(len(df)),
        "positive_rate": float(y.mean()),
    }
    joblib.dump(bundle, path)
    return bundle


def load_bundle(path: Path | None = None) -> dict[str, Any]:
    path = path or RISK_ADVICE_MODEL_PATH
    return joblib.load(path)


def ensure_trained_pipeline(
    df: pd.DataFrame,
    force_retrain: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    path = path or RISK_ADVICE_MODEL_PATH
    if not force_retrain and path.exists():
        return load_bundle(path)
    return train_and_save(df, path)


def predict_risk_row(bundle: dict[str, Any], row: dict[str, float]) -> dict[str, Any]:
    cols = bundle["feature_names"]
    pipe = bundle["pipeline"]
    X = pd.DataFrame([{c: float(row[c]) for c in cols}])[cols]
    pred = int(pipe.predict(X)[0])
    proba_row = pipe.predict_proba(X)[0]
    classes = [int(c) for c in pipe.classes_]
    pmap = {c: float(p) for c, p in zip(classes, proba_row)}
    p_pos = float(pmap.get(1, float(max(proba_row))))
    return {"pred_disease": pred, "proba_positive": p_pos, "classes": classes}


def predict_risk_dataframe(bundle: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    cols = bundle["feature_names"]
    pipe = bundle["pipeline"]
    X = df[cols].astype(float)
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X)
    classes = [int(c) for c in pipe.classes_]
    idx1 = classes.index(1) if 1 in classes else len(classes) - 1
    ppos = proba[:, idx1].astype(float)
    out = df.copy().reset_index(drop=True)
    out["pred_disease"] = pred.astype(int)
    out["proba_positive"] = ppos
    return out
