> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# ⚗️ FactorFoundry

> LLM × genetic-programming alpha factor mining, with a hand-rolled, leak-safe vectorized backtest engine.

![ci](https://github.com/EAnge1o/factorfoundry/actions/workflows/ci.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-green)
![python](https://img.shields.io/badge/python-3.9%2B-blue)

## What this is

FactorFoundry is a complete quantitative factor research pipeline: **data → mining → evaluation → dedup → synthesis → backtest → reporting**, all from a single command. It answers one question: *when three completely different sources of "smart" (human textbooks, genetic programming, large language models) are run through the same rigorous evaluation regime, which one actually mines real alpha?*

> 🧪 **Want a web workbench?** This repo is the engine library; the browser-based research platform (data / factor lab / backtest studio / parameter sweeps / strategy versions / one-click reports) lives in the sister repo **[AlphaLab](https://github.com/EAnge1o/alphalab)** — it depends on FactorFoundry as its engine and drives every core capability of this repo through a UI.

Three design principles run through everything:

1. **One expression language, three factor frontends.** Hand-written factors, GP-evolved trees, and LLM-proposed hypotheses all compile down to the same AST and take the same evaluation path — the scoring system plays no favorites.
2. **Leak protection is proven by tests, not asserted in prose.** The unit tests include dedicated no-lookahead assertions: signals only take effect on the next bar; the conservative mode only earns intraday (buy at open, sell at close) and deliberately gives up overnight gaps.
3. **The data is the judge; never trust a model's self-report.** LLM hypotheses first go through the expression parser (syntactic garbage is discarded outright), then through the IC/ICIR pipeline (the data decides); GP fitness is computed only on the training slice, and the holdout is never shown to the miners.

## Architecture

```
                ┌─────────────────────────────────────────────────┐
                │              factor expression AST               │
                │   handcrafted.json   GP trees    LLM hypotheses  │
                └───────────────┬─────────────────────────────────┘
                                │ parse (no eval, whitelist registry)
┌──────────────┐   ┌────────────▼────────────┐   ┌──────────────────────┐
│ data layer   │   │  evaluation pipeline    │   │ synthesis            │
│ akshare →    ├──►│  daily IC / ICIR /      ├──►│ walk-forward OOF     │
│ parquet →    │   │  t-stat / decay /       │   │ LightGBM (or ridge)  │
│ wide panels  │   │  quantile layers        │   │ retrain every 60d    │
└──────────────┘   └────────────┬────────────┘   └──────────┬───────────┘
                                │ rank → weights (1-bar lag)│
                   ┌────────────▼────────────┐   ┌──────────▼───────────┐
                   │  backtest engine        │   │ greedy dedup         │
                   │  next-open conservative │◄──┤ |ρ| < 0.6            │
                   │  / close-to-close       │   └──────────────────────┘
                   └────────────┬────────────┘
                                │ NAV / Sharpe / drawdown / turnover
                   ┌────────────▼────────────┐
                   │  report: tables + plots │
                   └─────────────────────────┘
```

## Quick start

```bash
git clone https://github.com/EAnge1o/factorfoundry.git
cd factorfoundry
pip install -e ".[dev]"

pytest -q                          # 44 tests, no network needed
python scripts/make_sample.py      # bundled offline demo data
python scripts/run_demo.py         # full pipeline (real CSI300 if cached, else sample)
```

Pull real A-share data (CSI 300, backward-adjusted daily bars):

```bash
python scripts/fetch_data.py       # → data/raw/ashare_csi300.parquet
python scripts/run_demo.py         # auto-detects and uses the real data
```

## Experimental results

<!-- RESULTS:BEGIN -->

### Experiment 1 · Synthetic data (machine self-check): every planted effect is recovered

| Factor | IC | Zero-cost gross return (annualized) | After 15bp costs |
|---|---|---|---|
| 5-day reversal (planted effect) | +0.048 | **+29.3%** | negative (turnover 0.9/day → costs ~34%/year) |
| Low volatility (planted effect) | +0.016 | **+9.1%** | negative |

The pipeline finds the real effects, with the right sign and a sensible magnitude; **cost — not signal — is the number-one killer in daily-frequency quant**. Full report: [`experiments/run_synthetic_demo/`](experiments/run_synthetic_demo/report.md)

### Experiment 2 · Real CSI 300 (2022-01 ~ 2026-10, 300 names, 1167 trading days): an honest negative result

Holdout (from 2025-05, invisible to the miners) mean |ICIR| across the three sources:

| Source | n | Train | holdout | Decay |
|---|---|---|---|---|
| Genetic programming | 9 | 0.146 | 0.066 | −55% |
| Human textbooks | 6 | 0.088 | 0.046 | −48% |
| **LLM 假设** | 10 | 0.070 | **0.071** | **≈0%** |

holdout 单因子前二均为 LLM 提出:`amount_pulse`(0.176)、`vol_cooldown`(0.155)。

但均值口径的多空组合全部亏损——被定位到**秩相关 IC 的厚尾盲区**:低换手因子中位数日价差 +0.22%/天(≈+55%/年),而 2024-09-30 等熔涨日单日 −11%,8 个最差日吃掉 79% 的负收益。IC 说真话,组合被尾部击穿。

![NAV](experiments/run_csi300_main/fig_nav.png)

完整机制分析见 **[docs/writeup.md](docs/writeup.md)**,全部产物在 [`experiments/run_csi300_main/`](experiments/run_csi300_main/report.md)。

<!-- RESULTS:END -->

## 用你自己的 LLM 挖因子

LLM 循环对接任何 OpenAI 兼容接口,零 SDK 依赖(`urllib` 直连):

```bash
python -m factorfoundry.mining.llm \
  --base-url https://api.example.com/v1 \
  --api-key sk-xxx \
  --model your-model \
  --out factors/llm_new.json
```

Prompt 会给模型:字段清单、全部算子签名、已有因子表达式(要求避开高相关)、约束(窗口必须是整数字面量、禁止未来数据)。返回的 JSON 数组逐条过解析器,废品在进入回测之前就被丢掉。

`factors/llm_hypotheses.json` 里那 10 个因子假设,是开发期由 GLM(ZCode 内)用与本仓库完全相同的 prompt schema 生成的——也就是说,这个仓库自带一次真实的 "LLM 挖矿" 产物。

## 已知局限(诚实清单)

- **幸存者偏差**:真实实验用的是*当前*沪深300成分股,退市股不在池内。修复需要 point-in-time 成分历史(见 roadmap)。
- **单一确认切片**:holdout 只有一段,不是重复实验。合成模型的 OOF 分数才是更严格的口径。
- **成本模型简化**:固定 15bp/边,无冲击成本模型、无日内执行细节。
- **日线频率**:无分钟级数据,信息衰减快的信号会被低估。

## Roadmap

- [ ] point-in-time 指数成分历史,消除幸存者偏差
- [ ] 因子正交化(相对既有因子池回归取残差)
- [ ] 组合优化层(风险模型、行业中性)
- [ ] GP 多目标(适应度 + 与池内相关性联合)
- [ ] 实盘对接(paper trading 优先)

## License

MIT


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
