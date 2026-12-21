# free signals: https://194-242-56-10.sslip.io/m/gh
"""Evaluation metrics for alpha factors: IC, ICIR, decay, layered returns.

All functions assume panels shaped ``(dates x symbols)`` and enforce the
same point-in-time discipline: a factor value at date ``t`` may only use
information from bars ``<= t``; its quality is measured against forward
returns ``t -> t+h``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------- forward returns
def forward_returns(close: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Forward close-to-close return: ``close[t+h]/close[t] - 1``, aligned at t."""
    return close.shift(-horizon) / close - 1.0


# ---------------------------------------------------------------- information coefficient
def daily_ic(factor: pd.DataFrame, fwd: pd.DataFrame, min_names: int = 8) -> pd.Series:
    """Cross-sectional Spearman IC per date (rank correlation), NaN-safe."""
    a = factor.rank(axis=1, pct=True)
    b = fwd.rank(axis=1, pct=True)
    valid = (a.notna() & b.notna()).sum(axis=1)
    ac = a.sub(a.mean(axis=1), axis=0)
    bc = b.sub(b.mean(axis=1), axis=0)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    ic = num / den.where(den > 0)
    ic[valid < min_names] = np.nan
    return ic


def ic_stats(ic: pd.Series) -> dict:
    ic = ic.dropna()
    n = len(ic)
    if n == 0:
        return {"n": 0, "ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan,
                "t_stat": np.nan, "ic_positive": np.nan}
    mean, std = ic.mean(), ic.std()
    icir = mean / std if std and std > 0 else np.nan
    t_stat = mean / std * np.sqrt(n) if std and std > 0 else np.nan
    return {
        "n": int(n),
        "ic_mean": float(mean),
        "ic_std": float(std),
        "icir": float(icir) if np.isfinite(icir) else np.nan,
        "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "ic_positive": float((ic > 0).mean()),
    }


def ic_decay(factor: pd.DataFrame, close: pd.DataFrame,
             horizons=(1, 2, 3, 5, 10, 20)) -> pd.Series:
    """Mean IC at increasing horizons -- how fast the signal decays."""
    out = {}
    for h in horizons:
        ic = daily_ic(factor, forward_returns(close, h))
        out[h] = ic.mean()
    return pd.Series(out, name="ic_mean")


# ---------------------------------------------------------------- layered (quantile) backtest
def quantile_groups(factor: pd.DataFrame, q: int = 5, min_names: int = 8) -> pd.DataFrame:
    """Assign each (date, symbol) to quantile group 1..q (1 = lowest factor).

    Symbols with NaN factor are excluded; dates with too few valid names
    get all-NaN rows.
    """
    r = factor.rank(axis=1, pct=True)
    g = np.ceil(r * q).clip(1, q)
    valid = r.notna().sum(axis=1)
    g[valid < min_names] = np.nan
    return g


def layered_backtest(factor: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame,
                     q: int = 5, cost_bps: float = 0.0) -> dict:
    """Long-only equal-weight portfolio per factor-quantile, conservative fills.

    Same point-in-time contract as the engine: groups are formed from the
    factor at ``t`` and the positions earned are ``t+1``'s intraday returns
    (weights lagged by one bar).  Returns NAVs per group plus per-group stats.
    """
    from .engine import intraday_returns, weights_from_groups, pnl_from_weights

    groups = quantile_groups(factor, q)
    rets = intraday_returns(open_, close)
    navs, rows = {}, {}
    for g in range(1, q + 1):
        w = weights_from_groups(groups, g)
        positions = w.shift(1).fillna(0.0)            # the one-bar information lag
        pnl = pnl_from_weights(positions, rets)
        if cost_bps > 0:
            traded = (positions - positions.shift(1).fillna(0.0)).abs().sum(axis=1)
            pnl = pnl - traded * cost_bps / 1e4
        pnl = pnl.dropna()
        navs[f"q{g}"] = (1 + pnl).cumprod()
        rows[f"q{g}"] = compute_stats(pnl)
    spread = navs[f"q{q}"] / navs["q1"]
    return {"navs": pd.DataFrame(navs), "stats": rows, "high_low_spread": spread}


# ---------------------------------------------------------------- generic stats
def compute_stats(daily_ret: pd.Series, freq: int = TRADING_DAYS) -> dict:
    """Annualized return/vol/Sharpe/max-drawdown/Calmar from a daily return series."""
    daily_ret = daily_ret.dropna()
    n = len(daily_ret)
    if n < 2:
        return {"n": n, "ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan,
                "max_drawdown": np.nan, "calmar": np.nan, "win_rate": np.nan}
    nav = (1 + daily_ret).cumprod()
    years = n / freq
    ann_ret = nav.iloc[-1] ** (1 / years) - 1
    vol = daily_ret.std() * np.sqrt(freq)
    sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(freq) if daily_ret.std() > 0 else np.nan
    dd = nav / nav.cummax() - 1
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.nan
    return {
        "n": int(n),
        "ann_ret": float(ann_ret),
        "ann_vol": float(vol),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "max_drawdown": float(max_dd),
        "calmar": float(calmar) if np.isfinite(calmar) else np.nan,
        "win_rate": float((daily_ret > 0).mean()),
    }
