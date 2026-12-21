# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Factor correlation dedup.

Greedy selection in descending |ICIR|: a factor is kept only if its
cross-sectional Spearman correlation with every already-kept factor is
below the threshold.  Correlation is computed on stacked rank-percentile
values over all (date, symbol) pairs -- the standard industry check.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def factor_corr_matrix(factors: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Spearman correlation between factors over stacked (date, symbol) values."""
    cols = {}
    for name, f in factors.items():
        r = f.rank(axis=1, pct=True)
        cols[name] = r.stack()
    df = pd.DataFrame(cols).dropna(how="all")
    return df.corr(method="spearman", min_periods=200)


def greedy_select(candidates: List[dict], factor_values: Dict[str, pd.DataFrame],
                  threshold: float = 0.6, icir_key: str = "icir") -> List[dict]:
    """Keep the strongest, most orthogonal factors.

    ``candidates``: dicts with at least ``name`` and an |ICIR|-like score.
    Returns the kept subset (same dicts, order preserved by rank).
    """
    if not candidates:
        return []
    ranked = sorted(candidates, key=lambda c: abs(c.get(icir_key) or 0), reverse=True)
    kept: List[str] = []
    out = []
    for cand in ranked:
        name = cand["name"]
        if name not in factor_values:
            continue
        ok = True
        if kept:
            corr = factor_corr_matrix({k: factor_values[k] for k in kept + [name]})
            block = corr.loc[name, kept].abs()
            if (block > threshold).any():
                ok = False
        if ok:
            kept.append(name)
            out.append(cand)
    return out
