# free signals: https://194-242-56-10.sslip.io/m/gh
"""End-to-end demo: data -> mine (LLM + GP) -> evaluate -> dedup -> backtest
-> combine (walk-forward OOF) -> report.

Data resolution order:
  1. --data <path> if given
  2. data/raw/ashare_csi300.parquet   (fetched by scripts/fetch_data.py)
  3. data/sample/synthetic_sample.parquet  (bundled offline demo)

Selection discipline: factor selection and the GP fitness see TRAIN data
only (first 70% of dates); the holdout tail is reported as confirmation,
and the combined model is scored walk-forward OOF over the whole sample.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factorfoundry.core.engine import BacktestConfig, benchmark_nav, run_backtest  # noqa: E402
from factorfoundry.core.expression import evaluate  # noqa: E402
from factorfoundry.core.metrics import (  # noqa: E402
    daily_ic, forward_returns, ic_decay, ic_stats, layered_backtest,
)
from factorfoundry.data import store as dstore  # noqa: E402
from factorfoundry.mining.dedup import factor_corr_matrix, greedy_select  # noqa: E402
from factorfoundry.mining.gp import GPConfig, GPMiner  # noqa: E402
from factorfoundry.mining.llm import load_hypotheses, validate_hypotheses  # noqa: E402
from factorfoundry.report import plots  # noqa: E402
from factorfoundry.report.report import md_table, write_report  # noqa: E402
from factorfoundry.synthesis.combine import walk_forward_oof  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FACTOR_DIR = ROOT / "factors"


def resolve_data(args) -> Path:
    if args.data:
        return Path(args.data)
    real = ROOT / "data" / "raw" / "ashare_csi300.parquet"
    if real.exists():
        return real
    return ROOT / "data" / "sample" / "synthetic_sample.parquet"


STAT_COLS = ["ann_ret", "ann_vol", "sharpe", "max_drawdown", "calmar", "win_rate"]


def evaluate_factor(expr: str, panels: dict, close: pd.DataFrame,
                    train_end, test_start) -> dict:
    """Full-sample factor panel + train/holdout IC statistics."""
    f = evaluate(expr, panels)
    fwd = forward_returns(close, 1)
    tr = ic_stats(daily_ic(f.loc[:train_end], fwd.loc[:train_end]))
    ho = ic_stats(daily_ic(f.loc[test_start:], fwd.loc[test_start:]))
    return {
        "factor": f,
        "train": tr,
        "holdout": ho,
        "coverage": float(f.notna().sum(axis=1).gt(0).mean()),
    }


def backtest_row(name: str, factor: pd.DataFrame, open_, close, cfg) -> dict:
    res = run_backtest(factor, open_, close, cfg)
    row = {"strategy": name, "mode": cfg.exec_mode}
    row.update({k: res.stats.get(k) for k in STAT_COLS})
    row["turnover_avg"] = float(res.turnover.mean())
    return row, res


def main():
    ap = argparse.ArgumentParser(description="FactorFoundry end-to-end demo")
    ap.add_argument("--data", default=None)
    ap.add_argument("--outdir", default=None, help="default experiments/<timestamp>")
    ap.add_argument("--miners", default="llm,gp", help="comma set: llm,gp")
    ap.add_argument("--gp-pop", type=int, default=60)
    ap.add_argument("--gp-gens", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--top-k", type=int, default=8, help="strategies to backtest")
    ap.add_argument("--dedup-threshold", type=float, default=0.6)
    ap.add_argument("--skip-combine", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    miners = {m.strip().lower() for m in args.miners.split(",") if m.strip()}
    outdir = Path(args.outdir) if args.outdir else ROOT / "experiments" / time.strftime("run_%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data
    data_path = resolve_data(args)
    is_real = "raw" in data_path.parts
    print(f"[1/6] data: {data_path.name} ({'real A-share' if is_real else 'synthetic'})")
    panels = dstore.load_panels(data_path)
    open_, close = panels["open"], panels["close"]
    dates = close.index
    fields = sorted(panels.keys())
    print(f"      {len(dates)} dates x {close.shape[1]} symbols, fields: {fields}")

    split = int(len(dates) * 0.7)
    train_end, test_start = dates[split - 1], dates[split]

    # ---------------------------------------------------------------- candidates
    print(f"[2/6] candidate factors (train slice only: {dates[0].date()} .. {train_end.date()})")
    candidates = []

    for fname in ("handcrafted.json", "llm_hypotheses.json"):
        path = FACTOR_DIR / fname
        if not path.exists():
            continue
        hyps = validate_hypotheses(load_hypotheses(path), fields)
        for h in hyps:
            candidates.append({"name": h.name, "expression": h.expression,
                               "source": h.source, "rationale": h.rationale})

    gp_values = {}
    if "gp" in miners:
        print(f"      GP mining: pop={args.gp_pop} gens={args.gp_gens} seed={args.seed}")
        gpcfg = GPConfig(population=args.gp_pop, generations=args.gp_gens, seed=args.seed)
        miner = GPMiner(panels, open_, close, gpcfg, train_end=train_end)
        found = miner.run(verbose=True)
        for i, f in enumerate(found):
            if f["fitness"] <= 0:
                continue
            candidates.append({"name": f"gp_{i:02d}", "expression": f["expression"],
                               "source": "gp", "rationale": f"GP fitness={f['fitness']:.3f}"})

    # ---------------------------------------------------------------- evaluate
    print(f"[3/6] evaluating {len(candidates)} candidates")
    values = {}
    rows = []
    for c in candidates:
        try:
            ev = evaluate_factor(c["expression"], panels, close, train_end, test_start)
        except Exception as e:
            print(f"  [eval] {c['name']} failed: {e}")
            continue
        if ev["train"]["n"] == 0:
            continue
        c = dict(c)
        c["train_ic"] = ev["train"]["ic_mean"]
        c["train_icir"] = ev["train"]["icir"]
        c["train_tstat"] = ev["train"]["t_stat"]
        c["coverage"] = ev["coverage"]
        c["holdout_ic"] = ev["holdout"]["ic_mean"]
        c["holdout_icir"] = ev["holdout"]["icir"]
        values[c["name"]] = ev["factor"]
        rows.append(c)
    cand_df = pd.DataFrame(rows)
    cand_df.to_csv(outdir / "candidates_train_holdout.csv", index=False)
    print(cand_df[["name", "source", "train_ic", "train_icir", "holdout_ic", "holdout_icir"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---------------------------------------------------------------- selection
    print("[4/6] selection (by TRAIN |ICIR|, correlation dedup on train values)")
    for c in rows:
        c["_values_train"] = values[c["name"]].loc[:train_end]
    selected = greedy_select(rows, {c["name"]: c["_values_train"] for c in rows},
                             threshold=args.dedup_threshold, icir_key="train_icir")
    for c in rows:
        del c["_values_train"]
    selected = selected[: args.top_k]
    for c in selected:
        c["direction"] = 1.0 if (c["train_ic"] or 0) >= 0 else -1.0
    print(f"      selected {len(selected)}: " + ", ".join(c["name"] for c in selected))

    # ---------------------------------------------------------------- backtests
    print("[5/6] portfolio backtests (conservative next_open fills, cost 15bp/side)")
    cfg_next = BacktestConfig(exec_mode="next_open")
    cfg_cc = BacktestConfig(exec_mode="close_to_close")
    bt_rows, navs = [], {}

    navs["benchmark (universe EW)"] = benchmark_nav(open_, close, cfg_next)

    for c in selected:
        f = values[c["name"]] * c["direction"]
        row, res = backtest_row(c["name"], f, open_, close, cfg_next)
        row["holdout_icir"] = c["holdout_icir"]
        bt_rows.append(row)
        navs[c["name"]] = res.nav
    cc_rows = []
    for c in selected:
        row, _ = backtest_row(c["name"] + " [cc]", values[c["name"]] * c["direction"],
                              open_, close, cfg_cc)
        cc_rows.append(row)

    # equal-weight composite of selected factors (direction-adjusted ranks)
    composite = None
    if selected:
        ranks = [((values[c["name"]].rank(axis=1, pct=True) - 0.5) * 2 * c["direction"])
                 for c in selected]
        composite = pd.concat(ranks).groupby(level=0).mean()
        row, res = backtest_row("composite (EW of selected)", composite, open_, close, cfg_next)
        row["holdout_icir"] = ic_stats(daily_ic(composite.loc[test_start:],
                                                forward_returns(close, 1).loc[test_start:]))["icir"]
        bt_rows.append(row)
        navs["composite (EW of selected)"] = res.nav
        row_cc, _ = backtest_row("composite [cc]", composite, open_, close, cfg_cc)
        cc_rows.append(row_cc)

    bt_df = pd.DataFrame(bt_rows)
    cc_df = pd.DataFrame(cc_rows)
    bt_df.to_csv(outdir / "backtests_next_open.csv", index=False)
    cc_df.to_csv(outdir / "backtests_close_to_close.csv", index=False)

    # ---------------------------------------------------------------- combined model
    combined_nav = None
    if not args.skip_combine and selected:
        print("[6/6] walk-forward OOF combination (LightGBM, retrain every 60d)")
        features = {c["name"]: values[c["name"]] for c in selected}
        score, importance, model_name = walk_forward_oof(features, close,
                                                         min_train=250, step=60,
                                                         seed=args.seed)
        print(f"      model: {model_name}; OOF coverage from {score.dropna(how='all').index[0].date()}")
        row, res = backtest_row("combined (OOF LightGBM)" if model_name == "lightgbm"
                                else "combined (OOF ridge)", score, open_, close, cfg_next)
        bt_rows.append(row)
        bt_df = pd.DataFrame(bt_rows)
        bt_df.to_csv(outdir / "backtests_next_open.csv", index=False)
        navs["combined (OOF)"] = res.nav
        pd.Series(importance).sort_values().to_csv(outdir / "combined_importance.csv",
                                                   header=["gain_share"])
        plots.plot_importance(importance, outdir / "fig_importance.png")

    # ---------------------------------------------------------------- figures
    plots.plot_nav(navs, outdir / "fig_nav.png",
                   title=f"Strategies vs benchmark ({'A-share CSI300' if is_real else 'synthetic sample'})")
    best = max(selected, key=lambda c: abs(c["train_icir"])) if selected else None
    if best:
        # direction-adjusted so q5 (highest factor) is always the long side
        lb = layered_backtest(values[best["name"]] * best["direction"], open_, close,
                              q=5, cost_bps=15)
        plots.plot_layered(lb["navs"], outdir / "fig_layered_best.png",
                           title=f"Quantile layers - {best['name']} (q5 = long side)")
        d = ic_decay(values[best["name"]] * best["direction"], close)
        d.to_csv(outdir / "ic_decay_best.csv", header=["ic_mean"])
        plots.plot_ic_decay(d, outdir / "fig_ic_decay_best.png",
                            title=f"IC decay - {best['name']} (direction-adjusted)")
        mi = daily_ic(values[best["name"]] * best["direction"], forward_returns(close, 1))
        plots.plot_monthly_ic(mi, outdir / "fig_monthly_ic_best.png",
                              title=f"Monthly IC - {best['name']}")
    corr = factor_corr_matrix(values)
    corr.to_csv(outdir / "factor_corr.csv")
    plots.plot_corr_heatmap(corr, outdir / "fig_corr.png")

    # ---------------------------------------------------------------- report
    (outdir / "selected_factors.json").write_text(json.dumps(
        [{k: c.get(k) for k in ("name", "expression", "source", "rationale",
                                "train_ic", "train_icir", "direction")} for c in selected],
        indent=2, ensure_ascii=False), encoding="utf-8")

    md = [f"# FactorFoundry experiment report",
          f"",
          f"- data: `{data_path.name}` ({'real A-share, hfq-adjusted' if is_real else 'synthetic, factor structure planted'})",
          f"- period: {dates[0].date()} .. {dates[-1].date()} | train: .. {train_end.date()} | holdout: {test_start.date()} ..",
          f"- universe: {close.shape[1]} symbols | candidates: {len(rows)} | selected: {len(selected)}",
          f"- execution: next-open fills, intraday-only PnL (conservative), cost 15bp/side",
          f"",
          f"## Candidates (train slice / holdout confirmation)",
          md_table(cand_df[["name", "source", "train_ic", "train_icir", "train_tstat",
                            "holdout_ic", "holdout_icir", "coverage"]]),
          f"",
          f"## Backtests (next_open)",
          md_table(bt_df),
          f"",
          f"## Backtests (close_to_close, optimistic comparison)",
          md_table(cc_df),
          f"",
          f"## Figures",
          f"![NAV](fig_nav.png)", "",
          f"![corr](fig_corr.png)", "",
        ]
    if best:
        md += [f"Best single factor by train |ICIR|: **{best['name']}** — `{best['expression']}`", "",
               f"![layered](fig_layered_best.png)", "",
               f"![decay](fig_ic_decay_best.png)", "",
               f"![monthly](fig_monthly_ic_best.png)", ""]
    if (outdir / "fig_importance.png").exists():
        md += [f"![importance](fig_importance.png)", ""]
    md += ["## Limitations",
           "- Candidate selection is by train statistics; holdout numbers are a single "
           "confirmation slice, not a repeated experiment.",
           "- If real data: current-index membership implies survivorship bias; hfq prices.",
           "- Costs are a flat 15bp/side; no impact model, no intraday execution.",
           "", "_Research only. Not investment advice._"]
    write_report(outdir / "report.md", "\n".join(md))

    print(f"\ndone in {time.time() - t0:.0f}s -> {outdir}")


if __name__ == "__main__":
    main()
