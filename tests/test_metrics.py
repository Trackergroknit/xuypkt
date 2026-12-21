# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd

from factorfoundry.core.engine import intraday_returns
from factorfoundry.core.metrics import (compute_stats, daily_ic, forward_returns,
                                        ic_stats, layered_backtest, quantile_groups)


def test_ic_perfect_signal(syn):
    close = syn["close"]
    fwd = forward_returns(close, 1)
    ic = daily_ic(fwd, fwd)
    assert ic.dropna().mean() > 0.99


def test_ic_random_signal_near_zero(syn):
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(size=syn["close"].shape),
                         index=syn["close"].index, columns=syn["close"].columns)
    ic = daily_ic(noise, forward_returns(syn["close"], 1))
    assert abs(ic.dropna().mean()) < 0.2


def test_ic_stats_sane(syn):
    fwd = forward_returns(syn["close"], 1)
    st = ic_stats(daily_ic(fwd, fwd))
    assert st["n"] > 100
    assert st["ic_mean"] > 0.99
    assert st["ic_positive"] == 1.0


def test_quantile_groups_sizes(syn):
    rng = np.random.default_rng(1)
    f = pd.DataFrame(rng.normal(size=(20, syn["close"].shape[1])),
                     index=syn["close"].index[:20], columns=syn["close"].columns)
    g = quantile_groups(f, q=5)
    counts = g.iloc[10].value_counts()
    assert counts.max() <= 4 and counts.min() >= 2


def test_layered_monotonic_for_perfect_signal(flat):
    """Factor = next day's intraday return -> q5 must beat q1, deterministically.

    Weights are lagged one bar inside layered_backtest, so group g formed
    from signal_{t-1} (= intraday_t + noise) earns intraday_t: the top
    quantile holds exactly the names with the highest return today.
    """
    signal = intraday_returns(flat["open"], flat["close"]).shift(-1)
    signal = signal + pd.DataFrame(np.random.default_rng(2).normal(0, 1e-9,
                                   size=signal.shape), index=signal.index,
                                   columns=signal.columns)
    lb = layered_backtest(signal, flat["open"], flat["close"], q=5, cost_bps=0)
    assert lb["navs"]["q5"].iloc[-1] > lb["navs"]["q1"].iloc[-1]


def test_layered_no_lookahead(flat):
    """Factor spike on day 10 only: no quantile portfolio may earn anything
    on days <= 10 (groups from day 10 act on day 11 at the earliest)."""
    f = pd.DataFrame(0.0, index=flat["idx"], columns=flat["cols"])
    f.iloc[10] = np.arange(flat["N"], dtype=float)
    lb = layered_backtest(f, flat["open"], flat["close"], q=5, cost_bps=0)
    navs = lb["navs"]
    # days 0..10: all-tied rows collapse into the middle group, so the top
    # and bottom quantiles must sit exactly at NAV 1.0
    assert (navs.loc[:flat["idx"][10], ["q1", "q5"]] == 1.0).all().all()
    # day 11: q5 holds the highest-factor names (highest intraday r)
    assert navs["q5"].loc[flat["idx"][11]] > navs["q1"].loc[flat["idx"][11]]


def test_compute_stats_guards():
    const = pd.Series([0.01] * 100)
    st = compute_stats(const)
    assert st["max_drawdown"] == 0 and np.isnan(st["calmar"])
    zero = pd.Series([0.0] * 50)
    assert np.isnan(compute_stats(zero)["sharpe"])


def test_forward_returns_alignment(flat):
    fwd = forward_returns(flat["close"], 2)
    assert fwd.iloc[-1].isna().all()
    expected = flat["close"].shift(-2) / flat["close"] - 1
    pd.testing.assert_frame_equal(fwd, expected)
