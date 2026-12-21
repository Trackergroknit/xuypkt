# free signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd

from factorfoundry.core.operators import cs_rank, ts_corr, ts_delta, ts_mean, ts_shift


def _df(a):
    idx = pd.date_range("2024-01-01", periods=len(a))
    return pd.DataFrame(a, index=idx, columns=[f"S{i}" for i in range(a.shape[1])])


def test_ts_mean_matches_pandas():
    x = _df(np.arange(1, 21, dtype=float).reshape(10, 2))
    out = ts_mean({}, x, 5)
    expect = x.rolling(5, min_periods=5).mean()
    pd.testing.assert_frame_equal(out, expect)


def test_ts_shift_and_delta():
    x = _df(np.ones((6, 2)))
    assert ts_shift({}, x, 3).isna().sum().sum() == 6  # 3 rows x 2 cols
    d = ts_delta({}, x, 1)
    assert (d.iloc[1:] == 0).all().all()


def test_ts_corr_perfect():
    idx = pd.date_range("2024-01-01", periods=40)
    x = pd.DataFrame(np.sin(np.arange(40)), index=idx, columns=["A"])
    out = ts_corr({}, x, x.copy(), 10)
    valid = out.dropna()
    assert np.allclose(valid.values, 1.0)


def test_cs_rank_bounds():
    x = _df(np.array([[1.0, 2, 3], [3, 1, 2]]))
    r = cs_rank({}, x)
    assert ((r > 0) & (r <= 1)).all().all()
    assert r.iloc[0].tolist() == [1 / 3, 2 / 3, 1.0]


def test_cs_rank_all_nan_row():
    x = _df(np.full((3, 2), np.nan))
    assert cs_rank({}, x).isna().all().all()
