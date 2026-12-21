# free signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from factorfoundry.mining.dedup import factor_corr_matrix, greedy_select


def test_dedup_drops_duplicates():
    rng = np.random.default_rng(3)
    base = pd.DataFrame(rng.normal(size=(80, 10)))
    dup = base + rng.normal(scale=1e-6, size=(80, 10))
    orth = pd.DataFrame(rng.normal(size=(80, 10)))
    values = {"a": base, "b": dup, "c": orth}
    cands = [{"name": "a", "icir": 2.0}, {"name": "b", "icir": 1.5},
             {"name": "c", "icir": 1.0}]
    kept = greedy_select(cands, values, threshold=0.6)
    names = [c["name"] for c in kept]
    assert "a" in names and "b" not in names and "c" in names


def test_corr_matrix_diagonal_and_range():
    rng = np.random.default_rng(4)
    f1 = pd.DataFrame(rng.normal(size=(60, 8)))
    f2 = pd.DataFrame(rng.normal(size=(60, 8)))
    corr = factor_corr_matrix({"f1": f1, "f2": f2})
    assert corr.shape == (2, 2)
    assert corr.iloc[0, 0] == pytest.approx(1.0)
    assert corr.abs().max().max() <= 1.0
