"""医学场景聚合分析：分组统计、交叉汇总、风险对比。"""
from __future__ import annotations

from typing import Any

import pandas as pd


def run_aggregation(df: pd.DataFrame) -> dict[str, Any]:
    """df 需含 disease 及临床特征列。"""
    out: dict[str, Any] = {}
    work = df.copy()
    work["age_group"] = pd.cut(
        work["age"],
        bins=[0, 45, 55, 65, 200],
        labels=["<=45", "46-55", "56-65", ">65"],
    )

    out["by_disease"] = (
        work.groupby("disease")
        .agg(
            n=("disease", "count"),
            mean_age=("age", "mean"),
            mean_chol=("chol", "mean"),
            mean_trestbps=("trestbps", "mean"),
            male_ratio=("sex", "mean"),
        )
        .round(3)
    )

    out["by_sex_disease"] = (
        work.pivot_table(
            index="sex",
            columns="disease",
            values="age",
            aggfunc="mean",
            margins=False,
        )
        .round(2)
    )

    out["age_group_disease_rate"] = (
        work.groupby("age_group", observed=False)["disease"]
        .agg(["count", "mean"])
        .rename(columns={"count": "人数", "mean": "患病比例"})
        .round(4)
    )

    out["chol_quartile_summary"] = (
        work.assign(chol_q=pd.qcut(work["chol"], q=4, duplicates="drop"))
        .groupby("chol_q", observed=True)["disease"]
        .mean()
        .round(4)
    )

    return out
