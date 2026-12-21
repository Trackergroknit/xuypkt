# free signals: https://194-242-56-10.sslip.io/m/gh
"""Panel data store: long-format parquet <-> wide field panels, plus a
synthetic-data generator with known factor structure for offline demos."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_FIELDS = ["open", "high", "low", "close", "volume", "amount", "turnover"]
DERIVED_FIELDS = ["ret", "vwap", "amihud"]


def to_panels(long_df: pd.DataFrame) -> dict:
    """Long df [date, symbol, field...] -> dict of wide DataFrames."""
    long_df = long_df.drop_duplicates(subset=["date", "symbol"])
    panels = {}
    for f in BASE_FIELDS + [c for c in long_df.columns if c in DERIVED_FIELDS]:
        if f in long_df.columns:
            panels[f] = long_df.pivot(index="date", columns="symbol", values=f).sort_index()
    return add_derived(panels)


def add_derived(panels: dict) -> dict:
    """Compute ret / vwap / amihud if the raw fields are present."""
    p = dict(panels)
    if "close" in p and "ret" not in p:
        p["ret"] = p["close"] / p["close"].shift(1) - 1.0
    if "amount" in p and "volume" in p and "vwap" not in p:
        p["vwap"] = (p["amount"] / (p["volume"] * 100)).replace([np.inf, -np.inf], np.nan)
    if "ret" in p and "amount" in p and "amihud" not in p:
        p["amihud"] = p["ret"].abs() / (p["amount"] + 1.0)
    return p


def save_panels(panels: dict, path) -> pd.DataFrame:
    """Melt panels to long format and write one parquet file."""
    frames = []
    for f, wide in panels.items():
        frames.append(wide.stack().rename(f))
    long_df = pd.concat(frames, axis=1).reset_index()
    long_df.columns = ["date", "symbol"] + [c for c in long_df.columns[2:]]
    long_df = long_df.sort_values(["symbol", "date"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_parquet(path, index=False)
    return long_df


def load_panels(path) -> dict:
    return to_panels(pd.read_parquet(path))


# ---------------------------------------------------------------- synthetic
def generate_synthetic(n_symbols: int = 60, n_days: int = 500, seed: int = 42,
                       start: str = "2024-01-02") -> dict:
    """Synthetic universe with planted, economically-sensible effects.

    Planted effects (so miners *can* find something real):
      * short-term reversal:    drift  -0.10 * mean(ret[t-5..t-1])
      * intermediate momentum:  drift  +0.06 * mean(ret[t-120..t-21])
      * low-volatility anomaly: drift  -0.0003 * zscore(realized vol)
      * volume surge reversal:  high |ret| days come with high volume, and
        yesterday's volume surge slightly mean-reverts
    """
    rng = np.random.default_rng(seed)
    syms = [f"S{i:03d}" for i in range(n_symbols)]
    dates = pd.bdate_range(start, periods=n_days)

    beta = rng.uniform(0.6, 1.5, n_symbols)
    vol = np.exp(rng.normal(-4.2, 0.35, n_symbols))          # per-stock idio vol
    shares = np.exp(rng.uniform(np.log(5e8), np.log(5e10), n_symbols))

    mkt = rng.normal(0.0003, 0.011, n_days)
    ret = np.zeros((n_days, n_symbols))
    for t in range(n_days):
        rev = -0.10 * ret[t - 5:t].mean(axis=0) if t >= 5 else 0.0
        mom = 0.06 * ret[max(0, t - 120):max(0, t - 20)].mean(axis=0) if t > 20 else 0.0
        lv = -0.0012 * (vol / vol.mean() - 1.0) if t >= 20 else 0.0  # low-vol drift
        eps = rng.normal(0, 1, n_symbols) * vol
        ret[t] = beta * mkt[t] + rev + mom + lv + eps

    close = 20 * np.exp(np.cumsum(ret, axis=0))
    gap = rng.normal(0, 0.004, (n_days, n_symbols))
    open_ = np.vstack([close[0:1] * (1 + gap[0:1]),
                       close[:-1] * (1 + gap[1:])])
    rng_hi = np.abs(rng.normal(0, vol * 1.4)) + vol * 0.8
    high = np.maximum(open_, close) * (1 + rng_hi)
    low = np.minimum(open_, close) * (1 - rng_hi)

    base_log_v = rng.normal(14.0, 0.4, n_symbols)
    shock = np.abs(ret) * 250
    volume = np.exp(base_log_v[None, :]
                    + rng.normal(0, 0.25, (n_days, n_symbols))
                    + 0.5 * shock)
    turnover = np.clip(volume * 100 / shares[None, :], 1e-5, 1.0)
    vwap = (high + low + close) / 3.0
    amount = volume * 100 * vwap

    def W(a):
        return pd.DataFrame(a, index=dates, columns=syms)

    panels = {
        "open": W(open_), "high": W(high), "low": W(low), "close": W(close),
        "volume": W(volume), "amount": W(amount), "turnover": W(turnover),
    }
    return add_derived(panels)
