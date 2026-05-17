"""
医学数据仓库与挖掘 — Streamlit 主程序（数据-预处理-算法-可视化闭环）。

运行：在项目根目录执行
  .venv\\Scripts\\streamlit run app_streamlit.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import DEFAULT_EXCEL_PATHS, DW_DB_PATH, FACT_TABLE, RISK_ADVICE_MODEL_PATH
from src.datasets.heart_uci import load_heart_disease_public
from src.etl.excel_to_dw import full_refresh
from src.mining.aggregation_medical import run_aggregation
from src.mining.apriori_coop import build_transactions, mine_apriori as mine_apriori_coop
from src.mining.apriori_medical import build_medical_transactions, mine_apriori_medical
from src.mining.classifiers_medical import train_three_classifiers
from src.mining.knn_hospital import train_knn_hospital
from src.models.advice_rules import build_health_recommendations
from src.models.risk_pipeline import (
    ensure_trained_pipeline,
    predict_risk_dataframe,
    predict_risk_row,
)
from src.preprocess.heart_preprocess import FEATURE_COLS, preprocess_heart_clinical

st.set_page_config(page_title="医学数据挖掘与数据仓库", layout="wide")

HEART_FEATURE_HINT = (
    "age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,num 或 disease"
)


@st.cache_data
def load_fact_from_sqlite(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    q = f"""
    SELECT f.id, h.hospital_name AS hospital, f.serial_no, f.title, f.team,
           f.clinical_problem, f.expected_outcome, f.help_needed, f.contact_line
    FROM {FACT_TABLE} f
    JOIN dim_hospital h ON h.hospital_id = f.hospital_id
    """
    df = pd.read_sql_query(q, conn)
    conn.close()
    return df


def _plot_confusion(cm: list, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["预测阴性", "预测阳性"],
        yticklabels=["真实阴性", "真实阳性"],
    )
    ax.set_title(title)
    return fig


def main() -> None:
    st.title("医学领域：心脏病风险分析与医院科研合作数据仓库")
    st.markdown(
        """
**闭环说明**：公开临床指标数据（UCI Heart Disease，无姓名/身份证）→ **导入** → **预处理**
→ **聚合分析**（分组统计）→ **Apriori**（症状/指标与病变关联）→ **分类**（决策树 / KNN / 朴素贝叶斯）
→ **可视化** → **⑥ 训练模型推理与健康管理建议（演示）**。另附三家医院「科研合作意向」入库与文本挖掘。
        """.strip()
    )

    with st.sidebar:
        st.subheader("主数据（心脏病公开集）")
        target_n = st.number_input("目标样本量（建议 ≥1000）", 500, 5000, 1200, 50)
        refresh_uci = st.button("重新拉取 UCI 并生成样本", type="primary")
        st.caption(
            "首次会从网络下载四中心合并数据并缓存到 data/；不足条数时用有放回抽样扩充至目标量。"
            "修改「目标样本量」后需再点「重新拉取」才会生效。"
        )
        st.divider()
        st.subheader("合作意向 Excel")
        paths = {}
        for name, default in DEFAULT_EXCEL_PATHS.items():
            paths[name] = Path(
                st.text_input(name, value=str(default), key=f"path_{name}")
            )
        if st.button("写入合作意向 SQLite 仓库"):
            with st.spinner("ETL…"):
                info = full_refresh(paths)
            st.success(f"合作意向已写入 {info['rows']} 行")
        st.divider()
        st.subheader("Apriori 参数")
        min_sup_heart = st.slider("心脏病事务 最小支持度", 0.05, 0.45, 0.18, 0.01)
        min_conf_heart = st.slider("心脏病规则 最小置信度", 0.3, 0.95, 0.55, 0.05)
        min_sup_coop = st.slider("合作意向 最小支持度", 0.05, 0.5, 0.12, 0.01)
        min_conf_coop = st.slider("合作意向 最小置信度", 0.2, 0.9, 0.35, 0.05)
        st.divider()
        st.subheader("风险 + 建议 模型")
        if st.button("使用当前主数据重新训练并保存"):
            st.session_state["risk_model_force"] = True
            st.rerun()
        st.caption(f"模型文件：{RISK_ADVICE_MODEL_PATH.name}")

    if "heart_raw" not in st.session_state:
        st.session_state["heart_raw"] = load_heart_disease_public(
            target_n=1200, use_cache=True
        )

    if refresh_uci:
        p = Path(__file__).resolve().parent / "data" / "heart_disease_merged_public.csv"
        if p.exists():
            p.unlink()
        st.session_state["heart_raw"] = load_heart_disease_public(
            target_n=int(target_n), use_cache=False
        )
        st.session_state["heart_clean"] = None
        st.rerun()

    raw = st.session_state["heart_raw"]
    boot_n = int(raw["bootstrap_duplicate"].sum()) if "bootstrap_duplicate" in raw.columns else 0
    st.info(
        f"当前主数据集：**{len(raw)}** 条；字段为临床检查指标（脱敏），"
        f"其中为达到目标样本量而做的有放回扩充行：**{boot_n}** 条。"
    )

    up = st.file_uploader(
        f"可选：上传 CSV 覆盖主数据（{HEART_FEATURE_HINT}）",
        type=["csv"],
    )
    if up is not None:
        try:
            custom = pd.read_csv(io.BytesIO(up.getvalue()))
            if "disease" not in custom.columns:
                if "num" in custom.columns:
                    custom = custom.copy()
                    custom["disease"] = (
                        pd.to_numeric(custom["num"], errors="coerce").fillna(0) > 0
                    ).astype(int)
                else:
                    st.error("上传文件需包含列 num 或 disease。")
                if "disease" in custom.columns:
                    st.session_state["heart_raw"] = custom
                    st.session_state["heart_clean"] = None
                    st.success(f"已载入上传文件：{len(custom)} 行。")
            else:
                st.session_state["heart_raw"] = custom
                st.session_state["heart_clean"] = None
                st.success(f"已载入上传文件：{len(custom)} 行。")
        except Exception as e:
            st.error(str(e))

    tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "① 数据导入",
            "② 预处理",
            "③ 聚合分析",
            "④ Apriori（临床项）",
            "⑤ 分类（树/KNN/贝叶斯）",
            "⑥ 风险推理与建议（演示）",
            "⑦ 合作意向专题",
        ]
    )

    with tab0:
        st.subheader("数据导入与说明")
        st.write(
            "主数据采用 **UCI Heart Disease** 多中心公开数据（Cleveland / Hungarian / "
            "Switzerland / VA），仅含年龄、性别、胸痛类型、血压、胆固醇等检查变量，"
            "**不含患者身份信息**；`disease` 由血管造影病变标签 `num>0` 映射，用于风险二分类演示。"
        )
        st.dataframe(raw.head(15), use_container_width=True)
        st.download_button(
            "导出当前主数据 CSV（便于写报告）",
            data=raw.to_csv(index=False).encode("utf-8-sig"),
            file_name="heart_clinical_import.csv",
            mime="text/csv",
        )

    with tab1:
        st.subheader("预处理（缺失值、类型统一）")
        clean, rep = preprocess_heart_clinical(raw)
        st.session_state["heart_clean"] = clean
        c1, c2, c3 = st.columns(3)
        c1.metric("行数", rep["rows_in"])
        c2.metric("缺失值（处理前）", rep["missing_before"])
        c3.metric("缺失值（处理后）", rep["missing_after"])
        st.dataframe(clean.describe().T, use_container_width=True)
        st.caption("说明：分类字段用众数、连续字段用中位数填充，符合课程对清洗环节的要求。")

    clean = st.session_state.get("heart_clean")
    if clean is None:
        clean, _ = preprocess_heart_clinical(raw)
        st.session_state["heart_clean"] = clean

    risk_force = st.session_state.pop("risk_model_force", False)
    bundle = ensure_trained_pipeline(clean, force_retrain=risk_force)
    if risk_force:
        st.toast("已重新训练并保存「风险+建议」模型", icon="✅")

    with tab2:
        st.subheader("聚合分析（分组统计、汇总、患病率对比）")
        agg = run_aggregation(clean)
        st.write("按是否病变（disease）汇总")
        st.dataframe(agg["by_disease"], use_container_width=True)
        st.write("不同年龄组患病比例")
        st.dataframe(agg["age_group_disease_rate"], use_container_width=True)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        rate = agg["age_group_disease_rate"]["患病比例"].astype(float)
        rate.plot(kind="bar", ax=ax, color="steelblue")
        ax.set_ylabel("患病比例")
        ax.set_xlabel("年龄组")
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)
        st.write("胆固醇四分位 vs 平均患病率")
        st.dataframe(agg["chol_quartile_summary"].to_frame("患病比例"))

    with tab3:
        st.subheader("Apriori：胸痛类型、性别、年龄/血脂/血压档位 → 与病变阳性关联")
        txs = build_medical_transactions(clean)
        st.caption(f"事务数 {len(txs)}；示例：{txs[0][:6]} …")
        freq, rules = mine_apriori_medical(
            clean, min_support=min_sup_heart, min_confidence=min_conf_heart
        )
        if freq.empty:
            st.warning("频繁项集为空，请在侧栏降低最小支持度。")
        else:
            st.dataframe(freq.head(25), use_container_width=True)
        if not rules.empty:
            disp = rules[
                ["antecedents", "consequents", "support", "confidence", "lift"]
            ].head(25)
            st.dataframe(disp.astype(str), use_container_width=True)
        else:
            st.info("未得到指向「血管造影病变_阳性」的规则，可调低置信度或支持度。")

    with tab4:
        st.subheader("分类：决策树、KNN（标准化）、高斯朴素贝叶斯")
        res = train_three_classifiers(clean)
        for name, rep in res["reports"].items():
            st.markdown(f"**{name}** — 准确率 **{rep['accuracy']:.4f}**")
            st.json(
                {
                    "0": rep.get("0", {}),
                    "1": rep.get("1", {}),
                    "macro avg": rep.get("macro avg", {}),
                }
            )
            fig = _plot_confusion(res["confusion_matrices"][name], f"{name} 混淆矩阵")
            st.pyplot(fig)
            plt.close(fig)

    with tab5:
        st.subheader("训练后模型：输入检查指标 → 风险概率 + 健康管理 / 就医导向建议")
        st.error(
            "**重要声明（必读）**：本页输出仅为课程项目演示，基于公开数据集训练的统计模型，"
            "**不构成医疗诊断、处方或治疗方案**；不能替代执业医师面诊。身体不适请务必到医疗机构就诊。"
        )
        meta = f"训练样本 {bundle['n_train']} 条；阳性率约 {bundle['positive_rate']:.1%}；"
        meta += f"模型已保存至 `{RISK_ADVICE_MODEL_PATH}`。"
        st.info(meta)

        med = clean[FEATURE_COLS].median(numeric_only=True)

        with st.form("risk_advice_form"):
            st.markdown("**单条录入**（数值含义与 UCI Heart Disease 一致；不确定时请由医护人员填写）")
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("年龄 age", 18, 100, int(med.get("age", 55)))
            sex = c2.selectbox("性别 sex", options=[0, 1], format_func=lambda x: "女(0)" if x == 0 else "男(1)")
            cp = c3.selectbox(
                "胸痛类型 cp",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "1 典型心绞痛",
                    2: "2 非典型心绞痛",
                    3: "3 非心绞痛",
                    4: "4 无症状",
                }[x],
                index=3,
            )
            c4, c5, c6 = st.columns(3)
            trestbps = c4.number_input("静息血压 trestbps", 80, 220, int(med.get("trestbps", 130)))
            chol = c5.number_input("血清胆固醇 chol", 100, 600, int(med.get("chol", 240)))
            fbs = c6.selectbox("空腹血糖>120mg/dl fbs", [0, 1])
            c7, c8, c9 = st.columns(3)
            restecg = c7.selectbox("静息心电图 restecg", [0, 1, 2])
            thalach = c8.number_input("最大心率 thalach", 60, 220, int(med.get("thalach", 150)))
            exang = c9.selectbox("运动诱发心绞痛 exang", [0, 1], format_func=lambda x: "否(0)" if x == 0 else "是(1)")
            c10, c11, c12 = st.columns(3)
            oldpeak = c10.number_input("ST 压低 oldpeak", 0.0, 10.0, float(med.get("oldpeak", 1.0)), 0.1)
            slope = c11.selectbox("ST 段斜率 slope", [1, 2, 3])
            ca = c12.number_input("主要血管造影狭窄数 ca", 0.0, 4.0, float(med.get("ca", 0.0)), 0.1)
            thal = st.number_input("thal", 0.0, 7.0, float(med.get("thal", 3.0)), 0.5)
            submitted = st.form_submit_button("生成风险解读与建议")

        if submitted:
            row = {
                "age": float(age),
                "sex": float(sex),
                "cp": float(cp),
                "trestbps": float(trestbps),
                "chol": float(chol),
                "fbs": float(fbs),
                "restecg": float(restecg),
                "thalach": float(thalach),
                "exang": float(exang),
                "oldpeak": float(oldpeak),
                "slope": float(slope),
                "ca": float(ca),
                "thal": float(thal),
            }
            pr = predict_risk_row(bundle, row)
            adv = build_health_recommendations(
                row, pr["pred_disease"], pr["proba_positive"]
            )
            st.metric("模型预测：病变阳性(1) 概率", f"{pr['proba_positive']:.1%}")
            st.metric("离散预测标签 pred_disease（0/1）", pr["pred_disease"])
            st.markdown("### 健康管理 / 就医导向建议（演示）")
            for line in adv:
                st.markdown(f"- {line}")

        st.divider()
        st.markdown("**批量 CSV**（需包含列：" + "、".join(FEATURE_COLS) + "）")
        bfile = st.file_uploader("上传多行检查数据", type=["csv"], key="batch_risk")
        if bfile is not None:
            try:
                bdf = pd.read_csv(io.BytesIO(bfile.getvalue()))
                miss = [c for c in FEATURE_COLS if c not in bdf.columns]
                if miss:
                    st.error(f"缺少列：{miss}")
                else:
                    bout = predict_risk_dataframe(bundle, bdf)
                    summaries = []
                    for _, r in bout.iterrows():
                        rd = {c: float(r[c]) for c in FEATURE_COLS}
                        prb = predict_risk_row(bundle, rd)
                        lines = build_health_recommendations(
                            rd, prb["pred_disease"], prb["proba_positive"]
                        )
                        summaries.append(lines[0] if lines else "")
                    bout["建议摘要"] = summaries
                    st.dataframe(bout, use_container_width=True, height=280)
                    st.download_button(
                        "下载批量推理结果 CSV",
                        data=bout.to_csv(index=False).encode("utf-8-sig"),
                        file_name="risk_advice_batch_result.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(str(e))

    with tab6:
        st.subheader("医院科研合作意向：数据仓库 + 文本关联 + 文本分类")
        if not DW_DB_PATH.exists():
            st.warning("请先在侧栏点击「写入合作意向 SQLite 仓库」。")
        else:
            df_coop = load_fact_from_sqlite(str(DW_DB_PATH))
            st.dataframe(df_coop, use_container_width=True, height=260)
            vc = df_coop["hospital"].value_counts()
            fig, ax = plt.subplots(figsize=(5, 2.8))
            sns.barplot(x=vc.index.astype(str), y=vc.values, ax=ax)
            plt.xticks(rotation=15, ha="right")
            st.pyplot(fig)
            plt.close(fig)
            st.subheader("Apriori（合作主题标签）")
            txs2 = build_transactions(df_coop)
            f2, r2 = mine_apriori_coop(
                df_coop, min_support=min_sup_coop, min_threshold=min_conf_coop
            )
            st.dataframe(f2.head(15), use_container_width=True)
            if not r2.empty:
                st.dataframe(
                    r2[
                        ["antecedents", "consequents", "support", "confidence", "lift"]
                    ]
                    .head(20)
                    .astype(str),
                    use_container_width=True,
                )
            st.subheader("KNN：按文本预测医院")
            try:
                _, repk = train_knn_hospital(df_coop)
                st.json(repk["classification_report"])
            except Exception as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
