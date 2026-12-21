# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Factor combination via walk-forward out-of-fold predictions.

Leak-safety contract, checked by construction and by tests:

* features  at date ``s`` = cross-sectional ranks of factors at ``s``
  (only bars ``<= s`` enter a factor);
* target    at date ``s`` = rank of the forward return ``s -> s+1``,
  which is fully known at close of ``s+1``;
* training  rows for a model deployed on date ``d`` use only
  ``s <= d - 2``  (label of row ``s`` is known by ``s+1 <= d-1 <= d-1``);
* prediction  each model scores the next ``step`` dates, so every OOF
  score on date ``d`` comes from a model that never saw ``d`` or later.

Model: LightGBM regression on cross-sectional rank targets (native API,
no sklearn).  Falls back to a closed-form ridge if lightgbm is missing.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _model():
    try:
        import lightgbm as lgb
        return lgb, "lightgbm"
    except ImportError:
        return None, "ridge"


def _fit_predict_lgb(lgb, Xtr, ytr, Xte, seed):
    params = {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_threads": 4,
        "verbosity": -1,
        "seed": seed,
    }
    dtrain = lgb.Dataset(Xtr, label=ytr)
    booster = lgb.train(params, dtrain, num_boost_round=250)
    pred = booster.predict(Xte)
    imp = dict(zip(range(Xtr.shape[1]), booster.feature_importance("gain")))
    return pred, imp


def _fit_predict_ridge(Xtr, ytr, Xte, seed=0, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    A = (Xtr - mu) / sd
    B = (Xte - mu) / sd
    A = np.nan_to_num(A)
    B = np.nan_to_num(B)
    G = A.T @ A + lam * np.eye(A.shape[1])
    w = np.linalg.solve(G, A.T @ ytr)
    return B @ w, {i: abs(w[i]) for i in range(len(w))}


def walk_forward_oof(features: Dict[str, pd.DataFrame],
                     close: pd.DataFrame,
                     min_train: int = 250, step: int = 60,
                     seed: int = 7,
                     use_model: str = "auto") -> Tuple[pd.DataFrame, dict, str]:
    """Return (OOF score panel, mean feature importance, model name).

    The score panel is NaN before ``min_train`` -- those dates simply have
    no model old enough to trust, and no score is invented for them.
    """
    names = sorted(features)
    panels = [features[n].rank(axis=1, pct=True) for n in names]
    dates = sorted(set.intersection(*[set(p.index) for p in panels]))
    syms = features[names[0]].columns
    X_all = np.stack([p.loc[dates].to_numpy() for p in panels], axis=-1)  # T x N x F
    fwd1 = close.shift(-1) / close - 1.0
    y_rank = fwd1.loc[dates].rank(axis=1, pct=True).to_numpy()            # T x N

    T, N, F = X_all.shape
    score = np.full((T, N), np.nan)

    lgb, model_name = (None, use_model) if use_model != "auto" else _model()
    if use_model == "ridge":
        lgb, model_name = None, "ridge"
    imp_acc = {}

    starts = list(range(min_train, T - 1, step))
    if not starts:
        raise ValueError(f"not enough dates ({T}) for min_train={min_train}")
    for k, s in enumerate(starts):
        e = min(s + step, T)
        tr_rows = np.arange(0, max(0, s - 1))            # s <= d-2  <=>  row < s-1
        Xtr = X_all[tr_rows].reshape(-1, F)
        ytr = y_rank[tr_rows].reshape(-1)
        ok = np.isfinite(Xtr).all(axis=1) & np.isfinite(ytr)
        Xte = X_all[s:e].reshape(-1, F)
        if ok.sum() < 500:
            continue
        if lgb is not None:
            pred, imp = _fit_predict_lgb(lgb, Xtr[ok], ytr[ok],
                                         Xte, seed + k)
        else:
            pred, imp = _fit_predict_ridge(Xtr[ok], ytr[ok], Xte)
        score[s:e] = pred.reshape(e - s, N)
        for i, v in imp.items():
            imp_acc[i] = imp_acc.get(i, 0.0) + v

    total = sum(imp_acc.values()) or 1.0
    importance = {names[i]: v / total for i, v in sorted(imp_acc.items())}
    out = pd.DataFrame(score, index=pd.DatetimeIndex(dates), columns=syms)
    return out, importance, model_name
