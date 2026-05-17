"""心脏病学表格：缺失值处理、类型统一、衍生字段（脱敏后仅保留临床指标）。"""
from __future__ import annotations

import pandas as pd


FEATURE_COLS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def preprocess_heart_clinical(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    中位数填充数值列，众数填充分类列；输出 X 特征与 y 标签 disease。
    返回 (model_df, report_dict)。
    """
    work = df.copy()
    check_cols = [c for c in FEATURE_COLS if c in work.columns]
    report: dict = {
        "rows_in": len(work),
        "missing_before": int(work[check_cols].isna().sum().sum()),
    }

    y = work["disease"].astype(int) if "disease" in work.columns else (work["num"] > 0).astype(int)

    for c in FEATURE_COLS:
        if c not in work.columns:
            continue
        s = pd.to_numeric(work[c], errors="coerce")
        if s.dropna().empty:
            work[c] = s.fillna(0)
        elif s.nunique(dropna=True) <= 12 and c in ("sex", "cp", "fbs", "restecg", "exang", "slope"):
            mode = int(s.mode(dropna=True).iloc[0])
            work[c] = s.fillna(mode).round().astype(int)
        else:
            med = float(s.median())
            work[c] = s.fillna(med)

    X = work[FEATURE_COLS].copy()
    report["missing_after"] = int(X.isna().sum().sum())
    out = X.copy()
    out["disease"] = y.values
    return out, report
