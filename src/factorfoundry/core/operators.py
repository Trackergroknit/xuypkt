# free signals: https://194-242-56-10.sslip.io/m/gh
"""Operator registry.

Every operator takes and returns ``pandas.DataFrame`` panels shaped
``(dates x symbols)`` (scalars broadcast).  The registry is the single
source of truth shared by the expression parser, the GP miner and the
LLM prompt builder.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

Panel = dict  # field name -> DataFrame(dates x symbols)


def _x(x, panel: Panel):
    """Resolve a field name to its panel, pass frames/scalars through."""
    if isinstance(x, str):
        if x not in panel:
            raise KeyError(f"unknown field {x!r}; available: {sorted(panel)}")
        return panel[x]
    return x


def _clean(df):
    if isinstance(df, pd.DataFrame):
        return df.replace([np.inf, -np.inf], np.nan)
    return df


# ---------------------------------------------------------------- cross-sectional
def cs_rank(panel, x):
    return _x(x, panel).rank(axis=1, pct=True)


def cs_zscore(panel, x):
    df = _x(x, panel)
    mu = df.mean(axis=1)
    sd = df.std(axis=1)
    return df.sub(mu, axis=0).div(sd.where(sd > 0), axis=0)


def cs_scale(panel, x):
    df = _x(x, panel)
    s = df.abs().sum(axis=1)
    return df.div(s.where(s > 0), axis=0)


# ---------------------------------------------------------------- unary
def f_abs(panel, x):
    return _x(x, panel).abs()


def f_log(panel, x):
    v = _x(x, panel)
    if isinstance(v, pd.DataFrame):
        v = v.where(v > 0)
    return np.log(v)


def f_sqrt(panel, x):
    v = _x(x, panel)
    if isinstance(v, pd.DataFrame):
        v = v.where(v >= 0)
    return np.sqrt(v)


def f_sign(panel, x):
    return np.sign(_x(x, panel))


def f_neg(panel, x):
    return -_x(x, panel)


# ---------------------------------------------------------------- binary
def b_add(panel, a, b):
    return _clean(_x(a, panel) + _x(b, panel))


def b_sub(panel, a, b):
    return _clean(_x(a, panel) - _x(b, panel))


def b_mul(panel, a, b):
    return _clean(_x(a, panel) * _x(b, panel))


def b_div(panel, a, b):
    return _clean(_x(a, panel) / _x(b, panel))


def b_min(panel, a, b):
    return _clean(np.minimum(_x(a, panel), _x(b, panel)))


def b_max(panel, a, b):
    return _clean(np.maximum(_x(a, panel), _x(b, panel)))


def b_power(panel, a, b):
    return _clean(_x(a, panel) ** _x(b, panel))


# ---------------------------------------------------------------- rolling (window = int)
def _roll(x, d):
    return x.rolling(d, min_periods=d)


def ts_mean(panel, x, d):
    return _roll(_x(x, panel), d).mean()


def ts_sum(panel, x, d):
    return _roll(_x(x, panel), d).sum()


def ts_std(panel, x, d):
    return _roll(_x(x, panel), d).std()


def ts_max(panel, x, d):
    return _roll(_x(x, panel), d).max()


def ts_min(panel, x, d):
    return _roll(_x(x, panel), d).min()


def ts_shift(panel, x, d):
    return _x(x, panel).shift(d)


def ts_delta(panel, x, d):
    x = _x(x, panel)
    return x - x.shift(d)


def ts_return(panel, x, d):
    x = _x(x, panel)
    return _clean(x / x.shift(d) - 1.0)


def ts_rank(panel, x, d):
    return _roll(_x(x, panel), d).rank(pct=True)


def ts_skew(panel, x, d):
    return _roll(_x(x, panel), d).skew()


def ts_zscore(panel, x, d):
    x = _x(x, panel)
    m = _roll(x, d).mean()
    s = _roll(x, d).std()
    return (x - m) / s.where(s > 0)


def ts_corr(panel, x, y, d):
    return _roll(_x(x, panel), d).corr(_x(y, panel))


def ts_cov(panel, x, y, d):
    return _roll(_x(x, panel), d).cov(_x(y, panel))


# ---------------------------------------------------------------- registry
# kind: 'cs' (cross-sectional, 1 cont arg) | 'unary' | 'bin' | 'roll1' (x, d)
#       | 'roll2' (x, y, d)
REGISTRY: Dict[str, dict] = {
    name: {"fn": fn, "kind": kind, "arity": arity, "desc": desc}
    for name, kind, arity, fn, desc in [
        ("rank",      "cs",     1, cs_rank,  "cross-sectional percentile rank in (0,1]"),
        ("zscore",    "cs",     1, cs_zscore, "cross-sectional z-score"),
        ("scale",     "cs",     1, cs_scale, "scale so sum(|x|)=1 across symbols"),
        ("abs",       "unary",  1, f_abs,   "elementwise absolute value"),
        ("log",       "unary",  1, f_log,   "natural log (x<=0 -> NaN)"),
        ("sqrt",      "unary",  1, f_sqrt,  "square root (x<0 -> NaN)"),
        ("sign",      "unary",  1, f_sign,  "sign function"),
        ("neg",       "unary",  1, f_neg,   "unary minus"),
        ("add",       "bin",    2, b_add,   "a + b"),
        ("sub",       "bin",    2, b_sub,   "a - b"),
        ("mul",       "bin",    2, b_mul,   "a * b"),
        ("div",       "bin",    2, b_div,   "a / b (b==0 -> NaN)"),
        ("min",       "bin",    2, b_min,   "elementwise minimum"),
        ("max",       "bin",    2, b_max,   "elementwise maximum"),
        ("power",     "bin",    2, b_power, "a ** b"),
        ("ts_mean",   "roll1",  2, ts_mean, "rolling mean over d days"),
        ("ts_sum",    "roll1",  2, ts_sum,  "rolling sum over d days"),
        ("ts_std",    "roll1",  2, ts_std,  "rolling std over d days"),
        ("ts_max",    "roll1",  2, ts_max,  "rolling max over d days"),
        ("ts_min",    "roll1",  2, ts_min,  "rolling min over d days"),
        ("ts_shift",  "roll1",  2, ts_shift, "value d days ago"),
        ("ts_delta",  "roll1",  2, ts_delta, "x - x(d days ago)"),
        ("ts_return", "roll1",  2, ts_return, "x / x(d days ago) - 1"),
        ("ts_rank",   "roll1",  2, ts_rank, "percentile rank of today within past d days"),
        ("ts_skew",   "roll1",  2, ts_skew, "rolling skewness over d days"),
        ("ts_zscore", "roll1",  2, ts_zscore, "(x - rolling mean) / rolling std"),
        ("ts_corr",   "roll2",  3, ts_corr, "rolling correlation of x and y over d days"),
        ("ts_cov",    "roll2",  3, ts_cov,  "rolling covariance of x and y over d days"),
    ]
}


def op_signature(name: str) -> Optional[str]:
    if name not in REGISTRY:
        return None
    info = REGISTRY[name]
    kind = info["kind"]
    if kind in ("cs", "unary"):
        return f"{name}(x)"
    if kind == "bin":
        return f"{name}(a, b)"
    if kind == "roll1":
        return f"{name}(x, d)   # d = integer window, {MIN_WINDOW}..{MAX_WINDOW}"
    return f"{name}(x, y, d)   # d = integer window, {MIN_WINDOW}..{MAX_WINDOW}"


MAX_WINDOW = 250
MIN_WINDOW = 1
