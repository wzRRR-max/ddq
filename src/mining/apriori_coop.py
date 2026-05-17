"""Apriori：由医院、主题标签等构建事务，挖掘关联规则。"""
from __future__ import annotations

import re

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def _token_tags(text: str | None) -> list[str]:
    if not text or not str(text).strip():
        return []
    s = str(text)
    tags: list[str] = []
    patterns = [
        ("主题_AI医学影像", r"AI|大模型|影像|MRI|超声|CT|PACS"),
        ("主题_血管与透析", r"血管|内瘘|透析|血流|血栓"),
        ("主题_肿瘤乳腺", r"肿瘤|乳腺|保乳|切除"),
        ("主题_骨科关节", r"关节|OA|软骨|膝"),
        ("主题_神经脑血管", r"脑|血管|ICAS|颅内"),
        ("成果_论文专利", r"论文|SCI|专利|课题|项目"),
        ("需求_平台算力", r"平台|GPU|算力|数据|标注"),
    ]
    for label, pat in patterns:
        if re.search(pat, s, re.I):
            tags.append(label)
    if not tags:
        tags.append("主题_其他医学合作")
    return tags


def build_transactions(df: pd.DataFrame) -> list[list[str]]:
    txs: list[list[str]] = []
    for _, r in df.iterrows():
        items: list[str] = [f"医院_{r['hospital']}"]
        blob = " ".join(
            str(x)
            for x in (
                r.get("title"),
                r.get("clinical_problem"),
                r.get("expected_outcome"),
                r.get("help_needed"),
            )
            if x is not None and str(x) != "nan"
        )
        items.extend(_token_tags(blob))
        txs.append(sorted(set(items)))
    return txs


def mine_apriori(
    df: pd.DataFrame,
    min_support: float = 0.12,
    min_threshold: float = 0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    txs = build_transactions(df)
    te = TransactionEncoder()
    te_ary = te.fit(txs).transform(txs)
    oht = pd.DataFrame(te_ary, columns=te.columns_)
    freq = apriori(oht, min_support=min_support, use_colnames=True)
    if freq.empty:
        return freq, pd.DataFrame()
    rules = association_rules(
        freq, metric="confidence", min_threshold=min_threshold
    )
    rules = rules.sort_values("lift", ascending=False)
    return freq, rules
