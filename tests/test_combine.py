# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from factorfoundry.data.store import generate_synthetic
from factorfoundry.synthesis.combine import walk_forward_oof


@pytest.fixture(scope="module")
def env():
    panels = generate_synthetic(n_symbols=15, n_days=420, seed=5)
    f1 = -(panels["close"] / panels["close"].shift(5) - 1)   # planted reversal
    return panels, f1


def test_oof_warmup_is_nan(env):
    panels, f1 = env
    score, imp, name = walk_forward_oof({"rev": f1}, panels["close"],
                                        min_train=120, step=40, use_model="ridge")
    assert name == "ridge"
    assert score.shape == f1.shape
    assert score.iloc[:120].isna().all().all()      # no model -> no invented scores
    assert score.iloc[125:].notna().any().any()


def test_importance_normalized(env):
    panels, f1 = env
    f2 = panels["turnover"]                          # second feature
    score, imp, _ = walk_forward_oof({"rev": f1, "to": f2}, panels["close"],
                                     min_train=120, step=40, use_model="ridge")
    assert set(imp) == {"rev", "to"}
    assert abs(sum(imp.values()) - 1.0) < 1e-9


def test_lightgbm_path_runs(env):
    pytest.importorskip("lightgbm")
    panels, f1 = env
    score, imp, name = walk_forward_oof({"rev": f1}, panels["close"],
                                        min_train=120, step=40, use_model="lightgbm")
    assert name == "lightgbm"
    assert score.iloc[125:].notna().any().any()


def test_too_short_data_raises(env):
    panels, f1 = env
    short = panels["close"].iloc[:60]
    f1s = f1.loc[short.index]
    with pytest.raises(ValueError, match="not enough dates"):
        walk_forward_oof({"rev": f1s}, short, min_train=250, step=60, use_model="ridge")
