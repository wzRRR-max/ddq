"""路径与常量配置：三家医院合作意向表 + 本地数据仓库文件。"""
from __future__ import annotations

from pathlib import Path

# 项目根目录：大数据大作业/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 合作意向 Excel（项目内相对路径，便于 Streamlit Cloud 等云端部署）
_EXCEL_DIR = PROJECT_ROOT / "data" / "excel"
DEFAULT_EXCEL_PATHS = {
    "山大二院": _EXCEL_DIR / "山大二院中北大学合作意向表-给学生.xlsx",
    "山西白求恩医院": _EXCEL_DIR / "山西白求恩医院合作意向清单汇总表-给学生.xlsx",
    "山西省人民医院": _EXCEL_DIR / "山西省人民医院合作意向清单-给学生.xlsx",
}

# 作业要求文档（可选；仅本机说明用，云端可不存在）
ASSIGNMENT_DOC = PROJECT_ROOT / "docs" / "课程大作业要求.docx"

# SQLite 数据仓库文件
DW_DB_PATH = PROJECT_ROOT / "data" / "medical_coop_dw.sqlite"

# 心脏病风险 + 建议推理模型（训练后保存）
RISK_ADVICE_MODEL_PATH = PROJECT_ROOT / "data" / "heart_risk_advice_pipeline.joblib"

# 统一事实表名
FACT_TABLE = "fact_cooperation_intention"
