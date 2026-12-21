import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factorfoundry.data.store import generate_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def syn():
    """Small synthetic universe for metrics/dedup tests."""
    panels = generate_synthetic(n_symbols=15, n_days=180, seed=1)
    return {"panels": panels, "open": panels["open"], "close": panels["close"]}


@pytest.fixture(scope="session")
def flat():
    """Deterministic environment for engine tests.

    Every day, name i earns intraday return 0.001*i, so a dollar-neutral
    long-short book earns the cross-sectional spread, not the market move.
    """
    T, N = 30, 20
    r = np.array([0.001 * i for i in range(N)])
    idx = pd.bdate_range("2024-01-02", periods=T)
    cols = [f"S{i:02d}" for i in range(N)]
    open_ = pd.DataFrame(100.0, index=idx, columns=cols)
    close = open_ * (1 + r[None, :])
    return {"open": open_, "close": close, "idx": idx, "cols": cols,
            "T": T, "N": N, "r": r}
