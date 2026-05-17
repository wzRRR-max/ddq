"""将连续临床指标离散化为「购物篮」项，用 Apriori 挖掘与患病（disease）相关的组合。"""
from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def _row_to_items(row: pd.Series) -> list[str]:
    items: list[str] = []
    sex = "男" if int(row["sex"]) == 1 else "女"
    items.append(f"性别_{sex}")
    cp_map = {1: "胸痛类型_典型", 2: "胸痛类型_非典型", 3: "胸痛类型_非心绞痛", 4: "胸痛类型_无症状"}
    cp = int(row["cp"])
    items.append(cp_map.get(cp, f"胸痛类型_{cp}"))
    items.append("年龄_" + ("高" if row["age"] >= 55 else "低"))
    items.append("胆固醇_" + ("高" if row["chol"] >= 240 else "正常"))
    items.append("血压_" + ("高" if row["trestbps"] >= 140 else "正常"))
    items.append("运动诱发心绞痛_" + ("是" if int(row["exang"]) == 1 else "否"))
    items.append("血管造影病变_" + ("阳性" if int(row["disease"]) == 1 else "阴性"))
    return items


def build_medical_transactions(df: pd.DataFrame) -> list[list[str]]:
    txs = []
    for _, r in df.iterrows():
        txs.append(_row_to_items(r))
    return txs


def mine_apriori_medical(
    df: pd.DataFrame,
    min_support: float = 0.15,
    min_confidence: float = 0.55,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    txs = build_medical_transactions(df)
    te = TransactionEncoder()
    oht = pd.DataFrame(te.fit(txs).transform(txs), columns=te.columns_)
    freq = apriori(oht, min_support=min_support, use_colnames=True)
    if freq.empty:
        return freq, pd.DataFrame()
    rules = association_rules(
        freq, metric="confidence", min_threshold=min_confidence
    )
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    conseq_pos = rules["consequents"].apply(
        lambda s: any("血管造影病变_阳性" in str(x) for x in s)
    )
    rules = rules[conseq_pos]
    return freq, rules
