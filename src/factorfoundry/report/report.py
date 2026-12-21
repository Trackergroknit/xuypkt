# free signals: https://194-242-56-10.sslip.io/m/gh
"""Markdown helpers for run reports."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def md_table(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    """DataFrame -> GitHub-flavored markdown table (NaN -> empty cell)."""
    if df is None or len(df) == 0:
        return "_(no data)_"

    def cell(v):
        if pd.isna(v):
            return ""
        if isinstance(v, float):
            return fmt.format(v)
        return str(v)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([header, sep] + rows)


def write_report(path, markdown: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(markdown, encoding="utf-8")
    print(f"  [report] wrote {path}")
