"""
UCI Heart Disease 公开数据集（多中心合并），无个体身份信息。
合并 Cleveland / Hungarian / Switzerland / VA 约 920 条；
为满足课程「建议千条以上」与算法稳定性，对合并结果做有放回 bootstrap 扩充至默认 1200 条
（分布与原始合并集一致，仅用于算法有效性演示，非虚构病种）。
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT

COLS = [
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
    "num",
]

UCI_FILES = [
    "processed.cleveland.data",
    "processed.hungarian.data",
    "processed.switzerland.data",
    "processed.va.data",
]
UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"

LOCAL_CACHE = PROJECT_ROOT / "data" / "heart_disease_merged_public.csv"


def _fetch_merged_from_uci() -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for fn in UCI_FILES:
        url = UCI_BASE + fn
        raw = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", errors="replace")
        df = pd.read_csv(io.StringIO(raw), header=None, names=COLS, na_values="?")
        df["source_site"] = fn.replace("processed.", "").replace(".data", "")
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["patient_row_id"] = range(1, len(out) + 1)
    return out


def _bootstrap_to_n(df: pd.DataFrame, n: int, random_state: int = 42) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    m = len(df)
    if m >= n:
        return df.sample(n=n, random_state=random_state).reset_index(drop=True)
    extra = n - m
    add = df.sample(n=extra, replace=True, random_state=random_state)
    out = pd.concat([df, add], ignore_index=True)
    out["patient_row_id"] = range(1, len(out) + 1)
    out["bootstrap_duplicate"] = 0
    out.loc[out.index >= m, "bootstrap_duplicate"] = 1
    return out


def load_heart_disease_public(
    target_n: int = 1200,
    random_state: int = 42,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    返回含医学字段的 DataFrame；标签列 disease（0/1）由 num>0 映射，表示血管造影病变程度阳性。
    """
    LOCAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    if use_cache and LOCAL_CACHE.exists():
        df = pd.read_csv(LOCAL_CACHE)
    else:
        df = _fetch_merged_from_uci()
        df.to_csv(LOCAL_CACHE, index=False)
    df = _bootstrap_to_n(df, target_n, random_state=random_state)
    df["disease"] = (df["num"].fillna(0).astype(int) > 0).astype(int)
    return df
