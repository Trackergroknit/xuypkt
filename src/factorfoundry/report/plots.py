# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Matplotlib figure builders (Agg backend, English labels to stay font-safe)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2",
           "#be185d", "#65a30d", "#475569", "#9333ea"]


def plot_nav(navs: Dict[str, pd.Series], path, title: str = "Cumulative NAV"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (name, nav) in enumerate(navs.items()):
        nav = nav.dropna()
        if nav.empty:
            continue
        c = PALETTE[i % len(PALETTE)]
        lw = 2.0 if name.lower().startswith(("combined", "combo", "equal")) else 1.2
        ax.plot(nav.index, nav.values, label=name, color=c, linewidth=lw)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel("NAV (log)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, path)


def plot_nav_with_dd(nav: pd.Series, path, title: str = "NAV and drawdown"):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True,
                                 height_ratios=[2.2, 1])
    nav = nav.dropna()
    a1.plot(nav.index, nav.values, color=PALETTE[0], linewidth=1.6)
    a1.set_yscale("log")
    a1.set_title(title)
    dd = nav / nav.cummax() - 1
    a2.fill_between(dd.index, dd.values, 0, color=PALETTE[1], alpha=0.4)
    a2.set_ylabel("drawdown")
    fig.tight_layout()
    _save(fig, path)


def plot_layered(navs: pd.DataFrame, path,
                 title: str = "Quantile portfolios (q1 = lowest factor)"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cmap = plt.cm.RdYlGn
    n = navs.shape[1]
    for i, col in enumerate(navs.columns):
        nav = navs[col].dropna()
        ax.plot(nav.index, nav.values, label=col,
                color=cmap(0.12 + 0.76 * i / max(1, n - 1)), linewidth=1.4)
    ax.legend(fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)


def plot_ic_decay(decay: pd.Series, path, title: str = "IC decay by horizon"):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar([str(h) for h in decay.index], decay.values,
           color=[PALETTE[0] if v > 0 else PALETTE[1] for v in decay.values])
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("horizon (days)")
    ax.set_ylabel("mean IC")
    fig.tight_layout()
    _save(fig, path)


def plot_monthly_ic(ic: pd.Series, path, title: str = "Monthly mean IC"):
    s = ic.dropna()
    if s.empty:
        return
    tbl = s.groupby([s.index.year, s.index.month]).mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(tbl.values, cmap="RdYlGn", aspect="auto",
                   vmin=-abs(tbl.values).max(), vmax=abs(tbl.values).max())
    ax.set_xticks(range(tbl.shape[1]), [str(c) for c in tbl.columns])
    ax.set_yticks(range(tbl.shape[0]), [str(c) for c in tbl.index])
    for i in range(tbl.shape[0]):
        for j in range(tbl.shape[1]):
            v = tbl.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    _save(fig, path)


def plot_corr_heatmap(corr: pd.DataFrame, path, title: str = "Factor correlation"):
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(corr.values[i, j]) > 0.5 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    _save(fig, path)


def plot_importance(importance: Dict[str, float], path,
                    title: str = "Combined-model feature importance"):
    s = pd.Series(importance).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(s) + 1.4))
    ax.barh(s.index, s.values, color=PALETTE[0])
    ax.set_title(title)
    ax.set_xlabel("share of gain")
    fig.tight_layout()
    _save(fig, path)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
