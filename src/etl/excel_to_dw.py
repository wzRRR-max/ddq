"""从三家医院 Excel 抽取并清洗为统一结构，写入 SQLite 分层表。"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DEFAULT_EXCEL_PATHS, DW_DB_PATH, FACT_TABLE

HEADER_ROW_MARKER = "序号"

UNIFIED_COLUMNS = [
    "hospital",
    "serial_no",
    "title",
    "team",
    "clinical_problem",
    "expected_outcome",
    "help_needed",
    "contact_line",
]


def _read_sheet(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=0, header=None, engine="openpyxl")


def _find_header_row(df: pd.DataFrame) -> int:
    for i in range(min(10, len(df))):
        row = df.iloc[i].astype(str).str.strip()
        if (row == HEADER_ROW_MARKER).any():
            return i
    return 2


def _normalize_one_file(hospital_name: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"未找到文件: {path}")

    raw = _read_sheet(path)
    hrow = _find_header_row(raw)
    header = raw.iloc[hrow].tolist()
    body = raw.iloc[hrow + 1 :].copy()
    body.columns = [str(c).strip() if pd.notna(c) else f"col_{i}" for i, c in enumerate(header)]

    col_map: dict[str, str] = {}
    for c in body.columns:
        cs = str(c).strip()
        if cs == "序号":
            col_map[c] = "serial_no"
        elif cs == "题目":
            col_map[c] = "title"
        elif "科室" in cs or "团队" in cs:
            col_map[c] = "team"
        elif "临床" in cs:
            col_map[c] = "clinical_problem"
        elif "预期" in cs:
            col_map[c] = "expected_outcome"
        elif "困难" in cs or "帮助" in cs:
            col_map[c] = "help_needed"
        elif "联系" in cs or "负责人" in cs:
            col_map[c] = "contact_line"

    use = {v: k for k, v in col_map.items()}
    out = pd.DataFrame()
    out["hospital"] = hospital_name
    for std in [
        "serial_no",
        "title",
        "team",
        "clinical_problem",
        "expected_outcome",
        "help_needed",
        "contact_line",
    ]:
        src = use.get(std)
        if src and src in body.columns:
            out[std] = body[src]
        else:
            out[std] = None

    for c in out.columns:
        if c == "hospital":
            continue
        out[c] = out[c].apply(lambda x: x if pd.notna(x) else None)
        if out[c].dtype == object:
            out[c] = out[c].apply(
                lambda x: re.sub(r"\s+", " ", str(x)).strip() if x is not None else None
            )

    out["serial_no"] = pd.to_numeric(out["serial_no"], errors="coerce").ffill()

    mask = out[["title", "team", "clinical_problem"]].apply(
        lambda r: any(v is not None and str(v).strip() not in ("", "nan") for v in r),
        axis=1,
    )
    out = out.loc[mask].reset_index(drop=True)
    return out


def build_staging_frames(paths: dict[str, Path] | None = None) -> pd.DataFrame:
    paths = paths or DEFAULT_EXCEL_PATHS
    parts: list[pd.DataFrame] = []
    for hosp, p in paths.items():
        part = _normalize_one_file(hosp, p)
        part["hospital"] = hosp
        parts.append(part)
    merged = pd.concat(parts, ignore_index=True)
    merged = merged[merged["hospital"].notna()].copy()
    merged["hospital"] = merged["hospital"].astype(str).str.strip()
    merged = merged[
        merged["hospital"].ne("") & merged["hospital"].str.lower().ne("nan")
    ].reset_index(drop=True)
    merged["id"] = range(1, len(merged) + 1)
    return merged


def init_sqlite_dw(db_path: Path | None = None) -> Path:
    db_path = db_path or DW_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS dim_hospital (
            hospital_id INTEGER PRIMARY KEY AUTOINCREMENT,
            hospital_name TEXT NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS raw_cooperation_excel (
            raw_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT,
            sheet_name TEXT,
            row_json TEXT,
            loaded_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS fact_cooperation_intention (
            id INTEGER PRIMARY KEY,
            hospital_id INTEGER NOT NULL,
            serial_no REAL,
            title TEXT,
            team TEXT,
            clinical_problem TEXT,
            expected_outcome TEXT,
            help_needed TEXT,
            contact_line TEXT,
            FOREIGN KEY (hospital_id) REFERENCES dim_hospital(hospital_id)
        );
        CREATE INDEX IF NOT EXISTS idx_fact_hospital
            ON fact_cooperation_intention(hospital_id);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def load_to_dw(merged: pd.DataFrame, db_path: Path | None = None) -> dict[str, Any]:
    db_path = db_path or DW_DB_PATH
    merged = merged.copy()
    merged = merged[merged["hospital"].notna()].copy()
    merged["hospital"] = merged["hospital"].astype(str).str.strip()
    merged = merged[
        merged["hospital"].ne("") & merged["hospital"].str.lower().ne("nan")
    ]
    init_sqlite_dw(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    for h in merged["hospital"].unique():
        cur.execute(
            "INSERT OR IGNORE INTO dim_hospital (hospital_name) VALUES (?);",
            (h,),
        )
    conn.commit()

    cur.execute("SELECT hospital_id, hospital_name FROM dim_hospital")
    hid = {name: h_id for h_id, name in cur.fetchall()}

    cur.execute(f"DELETE FROM {FACT_TABLE}")
    conn.commit()

    rows = []
    for _, r in merged.iterrows():
        rows.append(
            (
                int(r["id"]),
                int(hid[r["hospital"]]),
                float(r["serial_no"]) if pd.notna(r["serial_no"]) else None,
                r["title"],
                r["team"],
                r["clinical_problem"],
                r["expected_outcome"],
                r["help_needed"],
                r["contact_line"],
            )
        )
    cur.executemany(
        f"""
        INSERT INTO {FACT_TABLE}
        (id, hospital_id, serial_no, title, team, clinical_problem,
         expected_outcome, help_needed, contact_line)
        VALUES (?,?,?,?,?,?,?,?,?)
        """,
        rows,
    )
    conn.commit()
    n = cur.execute(f"SELECT COUNT(*) FROM {FACT_TABLE}").fetchone()[0]
    conn.close()
    return {"db_path": str(db_path), "rows": n}


def full_refresh(paths: dict[str, Path] | None = None) -> dict[str, Any]:
    merged = build_staging_frames(paths)
    info = load_to_dw(merged)
    info["preview_columns"] = list(merged.columns)
    return info
