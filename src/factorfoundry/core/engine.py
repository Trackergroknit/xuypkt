"""Vectorized long-short backtest engine (numpy/pandas only, no backtest framework).

Execution conventions -- the point-in-time contract::

    signal      factor F_t may only use bars with timestamp <= t
    orientation positive-IC factors are longed (long = highest values),
                matching metrics.daily_ic; flip the sign for negative-IC
    decision    target weights W_target_t derived from F_t
    positions   P_t = W_target_{t-1}          (weights are lagged by one bar)
    fills       next_open      : traded at open_t,  earn close_t/open_t - 1
                                 (intraday only, the overnight gap is NOT
                                  collected -- deliberately conservative)
                close_to_close : traded at close_{t-1}, earn the full
                                 close_t/close_{t-1} - 1 (the common, mildly
                                 optimistic approximation)
    costs       cost_bps per unit notional traded, on sum|dP| each day

Suspensions (NaN prices) earn 0 while held; names without a factor value
get 0 weight that day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .metrics import compute_stats


@dataclass
class BacktestConfig:
    exec_mode: str = "next_open"      # "next_open" | "close_to_close"
    top_frac: float = 0.10            # fraction of names in the long leg
    bottom_frac: float = 0.10         # fraction of names in the short leg
    gross: float = 1.0                # total gross exposure (sum |w|)
    cost_bps: float = 15.0            # per side, per unit notional traded
    min_names: int = 20               # skip rebalancing days with fewer valid names

    def __post_init__(self):
        if self.exec_mode not in ("next_open", "close_to_close"):
            raise ValueError(f"bad exec_mode {self.exec_mode!r}")
        if not (0 < self.top_frac < 1 and 0 < self.bottom_frac < 1):
            raise ValueError("top_frac/bottom_frac must be in (0,1)")


@dataclass
class BacktestResult:
    nav: pd.Series
    daily_ret: pd.Series
    daily_ret_gross: pd.Series
    turnover: pd.Series
    stats: dict
    long_leg: dict
    short_leg: dict
    config: BacktestConfig = field(default_factory=BacktestConfig)


# ---------------------------------------------------------------- returns
def intraday_returns(open_: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """close_t / open_t - 1 (earned by positions filled at open_t)."""
    return close / open_ - 1.0


def cc_returns(close: pd.DataFrame) -> pd.DataFrame:
    """close_t / close_{t-1} - 1 (full-day return including the overnight gap)."""
    return close / close.shift(1) - 1.0


# ---------------------------------------------------------------- weights
def weights_from_factor(factor: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """Target weights at date t from factor at date t (NOT lagged here).

    Convention (matches ``metrics.daily_ic``): a *positive*-IC factor is
    longed -- the long leg holds the ``top_frac`` HIGHEST factor values,
    the short leg the ``bottom_frac`` LOWEST.  Factors with negative IC
    must be sign-flipped by the caller.  Equal weight within each leg;
    the two legs split ``gross`` exposure evenly.  Days with fewer than
    ``min_names`` valid values get zero weights.
    """
    # ascending rank: smallest factor value -> smallest percentile
    r = factor.rank(axis=1, pct=True, ascending=True)
    n_valid = r.notna().sum(axis=1)
    long_mask = (r >= 1 - cfg.top_frac) & r.notna()
    short_mask = (r <= cfg.bottom_frac) & r.notna()
    long_mask = long_mask.where(n_valid >= cfg.min_names, other=False)
    short_mask = short_mask.where(n_valid >= cfg.min_names, other=False)

    n_long = long_mask.sum(axis=1)
    n_short = short_mask.sum(axis=1)
    lw = long_mask.div(n_long.where(n_long > 0), axis=0) * (cfg.gross / 2)
    sw = short_mask.div(n_short.where(n_short > 0), axis=0) * (cfg.gross / 2)
    w = lw.fillna(0.0) - sw.fillna(0.0)
    return w


def weights_from_groups(groups: pd.DataFrame, group: int,
                        gross: float = 1.0, min_names: int = 2) -> pd.DataFrame:
    """Equal-weight long-only membership weights for one quantile group."""
    mask = (groups == group) & groups.notna()
    n = mask.sum(axis=1)
    w = mask.div(n.where(n > 0), axis=0) * gross
    return w.where(n >= min_names, other=0.0).fillna(0.0)


# ---------------------------------------------------------------- PnL
def pnl_from_weights(positions: pd.DataFrame, rets: pd.DataFrame) -> pd.Series:
    """Daily portfolio return of ``positions`` held over ``rets`` (NaN -> 0)."""
    prod = positions * rets
    return prod.sum(axis=1)


# ---------------------------------------------------------------- main entry
def run_backtest(factor: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame,
                 cfg: Optional[BacktestConfig] = None) -> BacktestResult:
    cfg = cfg or BacktestConfig()
    w_target = weights_from_factor(factor, cfg)
    positions = w_target.shift(1).fillna(0.0)          # the one-bar information lag

    if cfg.exec_mode == "next_open":
        rets = intraday_returns(open_, close)
    else:
        rets = cc_returns(close)

    gross_ret = pnl_from_weights(positions, rets)
    traded = (positions - positions.shift(1).fillna(0.0)).abs().sum(axis=1)
    net_ret = gross_ret - traded * cfg.cost_bps / 1e4

    valid = net_ret.dropna()
    nav = (1 + valid).cumprod()

    long_only = positions.clip(lower=0.0)
    short_only = positions.clip(upper=0.0)
    long_leg = compute_stats(pnl_from_weights(long_only, rets))
    short_leg = compute_stats(-pnl_from_weights(short_only, rets))  # short leg PnL sign-fixed

    return BacktestResult(
        nav=nav,
        daily_ret=valid,
        daily_ret_gross=gross_ret.dropna(),
        turnover=traded.iloc[1:] if len(traded) > 1 else traded,
        stats=compute_stats(valid),
        long_leg=long_leg,
        short_leg=short_leg,
        config=cfg,
    )


def benchmark_nav(open_: pd.DataFrame, close: pd.DataFrame,
                  cfg: Optional[BacktestConfig] = None,
                  min_names: int = 10) -> pd.Series:
    """Equal-weight universe NAV under the same execution convention."""
    cfg = cfg or BacktestConfig()
    rets = intraday_returns(open_, close) if cfg.exec_mode == "next_open" else cc_returns(close)
    n = rets.notna().sum(axis=1)
    ret = rets.where(n >= min_names).mean(axis=1).dropna()
    return (1 + ret).cumprod()
