# free signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from factorfoundry.core.engine import (BacktestConfig, benchmark_nav,
                                       weights_from_factor, run_backtest)


def _factor_spike(flat):
    """Zero everywhere except a unique cross-section on day 10."""
    f = pd.DataFrame(0.0, index=flat["idx"], columns=flat["cols"])
    f.iloc[10] = np.arange(flat["N"], dtype=float)
    return f


def test_no_lookahead_next_open(flat):
    """Signal on day 10 must not earn anything before day 11.

    Factor spike = name index (0..19).  Engine convention: long the
    HIGHEST factor values: pct-rank >= 0.8 -> ranks 16..20 -> values
    {15..19} (mean r 0.017); short leg pct <= 0.2 -> ranks 1..4 ->
    values {0..3} (mean 0.0015).  Gross = 1.0 split half/half:
    day-11 return = 0.5*0.017 - 0.5*0.0015 = 0.00775.
    """
    cfg = BacktestConfig(exec_mode="next_open", top_frac=0.2, bottom_frac=0.2,
                         cost_bps=0.0, min_names=10)
    res = run_backtest(_factor_spike(flat), flat["open"], flat["close"], cfg)
    dr = res.daily_ret
    assert dr.iloc[:11].abs().sum() == pytest.approx(0.0)      # days 0..10 flat
    assert dr.iloc[11] == pytest.approx(0.00775)              # spread earned
    assert dr.iloc[12:].abs().sum() == pytest.approx(0.0)      # signal gone -> flat


def test_turnover_and_costs(flat):
    cfg0 = BacktestConfig(exec_mode="next_open", top_frac=0.2, bottom_frac=0.2,
                          cost_bps=0.0, min_names=10)
    cfg100 = BacktestConfig(exec_mode="next_open", top_frac=0.2, bottom_frac=0.2,
                            cost_bps=100.0, min_names=10)
    r0 = run_backtest(_factor_spike(flat), flat["open"], flat["close"], cfg0)
    r100 = run_backtest(_factor_spike(flat), flat["open"], flat["close"], cfg100)
    assert r0.turnover.loc[flat["idx"][11]] == pytest.approx(1.0)   # full build
    # entry cost: 100bp on notional 1.0
    assert r100.daily_ret.iloc[11] == pytest.approx(0.00775 - 0.01)


def test_weights_normalization(flat):
    cfg = BacktestConfig(top_frac=0.2, bottom_frac=0.2, min_names=10)
    w = weights_from_factor(_factor_spike(flat), cfg)
    assert w.iloc[10].abs().sum() == pytest.approx(cfg.gross)
    assert w.iloc[10][w.iloc[10] > 0].sum() == pytest.approx(cfg.gross / 2)
    assert w.iloc[10][w.iloc[10] < 0].sum() == pytest.approx(-cfg.gross / 2)
    # all-tied rows (zero factor) produce no legs
    assert w.drop(index=flat["idx"][10]).abs().sum().sum() == 0


def test_suspension_nan_handled(flat):
    close = flat["close"].copy()
    close.iloc[15, 3] = np.nan                       # one name suspended
    cfg = BacktestConfig(top_frac=0.2, bottom_frac=0.2, min_names=10)
    res = run_backtest(_factor_spike(flat), flat["open"], close, cfg)
    assert res.daily_ret.notna().all()


def test_both_exec_modes_run(flat):
    for mode in ("next_open", "close_to_close"):
        cfg = BacktestConfig(exec_mode=mode, top_frac=0.2, bottom_frac=0.2,
                             min_names=10)
        res = run_backtest(_factor_spike(flat), flat["open"], flat["close"], cfg)
        assert len(res.nav) > 0
    assert benchmark_nav(flat["open"], flat["close"]).iloc[-1] > 0


def test_bad_mode_rejected():
    with pytest.raises(ValueError, match="exec_mode"):
        BacktestConfig(exec_mode="magic")
