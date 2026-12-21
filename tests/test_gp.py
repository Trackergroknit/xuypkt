"""GP smoke test: on synthetic data with planted reversal/momentum/low-vol
effects, a small GP budget must find a factor with meaningful train ICIR."""
import numpy as np

from factorfoundry.data.store import generate_synthetic
from factorfoundry.mining.gp import GPConfig, GPMiner


def test_gp_finds_signal():
    panels = generate_synthetic(n_symbols=25, n_days=320, seed=3)
    cfg = GPConfig(population=24, generations=8, seed=11, max_depth=4,
                   complexity_penalty=0.002)
    miner = GPMiner(panels, panels["open"], panels["close"], cfg)
    found = miner.run(verbose=False)

    assert len(found) >= 5
    assert all(f["fitness"] >= -1 for f in found)  # -1 = coverage/eval failure, filtered downstream
    # deterministic seed -> the best fitness is stable; must beat the noise floor
    assert found[0]["fitness"] > 0.12, f"best fitness {found[0]['fitness']}"
    # every returned expression must parse & evaluate through the shared engine
    from factorfoundry.core.expression import evaluate
    for f in found[:5]:
        out = evaluate(f["expression"], panels)
        assert out.shape == panels["close"].shape


def test_gp_train_end_respected():
    panels = generate_synthetic(n_symbols=15, n_days=200, seed=2)
    dates = panels["close"].index
    train_end = dates[140]
    cfg = GPConfig(population=8, generations=2, seed=5, max_depth=3)
    miner = GPMiner(panels, panels["open"], panels["close"], cfg, train_end=train_end)
    assert miner.train_close.index[-1] == train_end
    found = miner.run(verbose=False)
    assert found  # candidates returned
