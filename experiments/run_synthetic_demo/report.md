# FactorFoundry experiment report

- data: `synthetic_sample.parquet` (synthetic, factor structure planted)
- period: 2024-01-02 .. 2025-12-29 | train: .. 2025-05-23 | holdout: 2025-05-26 ..
- universe: 60 symbols | candidates: 26 | selected: 8
- execution: next-open fills, intraday-only PnL (conservative), cost 15bp/side

## Candidates (train slice / holdout confirmation)
| name | source | train_ic | train_icir | train_tstat | holdout_ic | holdout_icir | coverage |
|---|---|---|---|---|---|---|---|
| reversal_5d | handcrafted | 0.0501 | 0.3755 | 7.1140 | 0.0454 | 0.3451 | 0.9904 |
| momentum_120_20 | handcrafted | 0.0069 | 0.0490 | 0.7655 | 0.0091 | 0.0671 | 0.7692 |
| low_vol_20 | handcrafted | 0.0129 | 0.0794 | 1.4723 | 0.0240 | 0.1730 | 0.9615 |
| amihud_20 | handcrafted | -0.0009 | -0.0071 | -0.1312 | -0.0021 | -0.0170 | 0.9615 |
| turnover_20 | handcrafted | 0.0037 | 0.0299 | 0.5556 | 0.0138 | 0.1095 | 0.9635 |
| high_20d_prox | handcrafted | -0.0240 | -0.1746 | -3.2426 | -0.0247 | -0.1919 | 0.9635 |
| candle_body_pos | llm | -0.0186 | -0.1344 | -2.4966 | -0.0359 | -0.3091 | 0.9635 |
| vwap_premium_rev | llm | 0.0491 | 0.3773 | 7.1582 | 0.0453 | 0.3355 | 0.9923 |
| pv_divergence | llm | 0.0035 | 0.0259 | 0.4814 | 0.0104 | 0.0897 | 0.9635 |
| vol_cooldown | llm | -0.0030 | -0.0220 | -0.3839 | -0.0014 | -0.0114 | 0.8865 |
| amount_pulse | llm | 0.0091 | 0.0695 | 1.3169 | 0.0062 | 0.0437 | 0.9904 |
| skew_lottery | llm | -0.0136 | -0.0957 | -1.6683 | -0.0097 | -0.0796 | 0.8846 |
| range_compression | llm | 0.0102 | 0.0727 | 1.3501 | 0.0011 | 0.0086 | 0.9635 |
| price_pos_60 | llm | -0.0131 | -0.1013 | -1.7696 | -0.0162 | -0.1291 | 0.8865 |
| gap_reversal | llm | -0.0052 | -0.0397 | -0.7523 | -0.0107 | -0.0722 | 0.9904 |
| illiq_shock | llm | -0.0028 | -0.0207 | -0.3830 | 0.0015 | 0.0108 | 0.9615 |
| gp_00 | gp | -0.0430 | -0.3034 | -5.7486 | -0.0299 | -0.2289 | 0.9904 |
| gp_01 | gp | 0.0365 | 0.2696 | 5.1076 | 0.0375 | 0.3133 | 0.9904 |
| gp_02 | gp | -0.0365 | -0.2696 | -5.1076 | -0.0375 | -0.3133 | 0.9904 |
| gp_03 | gp | 0.0365 | 0.2696 | 5.1076 | 0.0375 | 0.3133 | 0.9904 |
| gp_04 | gp | -0.0387 | -0.2637 | -4.9817 | -0.0352 | -0.2604 | 0.9865 |
| gp_05 | gp | 0.0326 | 0.2336 | 4.4386 | 0.0256 | 0.2006 | 0.9942 |
| gp_06 | gp | -0.0326 | -0.2336 | -4.4386 | -0.0256 | -0.2006 | 0.9942 |
| gp_07 | gp | 0.0240 | 0.1784 | 3.3796 | 0.0158 | 0.1128 | 0.9904 |
| gp_08 | gp | -0.0156 | -0.1134 | -2.1614 | -0.0113 | -0.0861 | 0.9981 |
| gp_09 | gp | 0.0156 | 0.1134 | 2.1614 | 0.0113 | 0.0861 | 0.9981 |

## Backtests (next_open)
| strategy | mode | ann_ret | ann_vol | sharpe | max_drawdown | calmar | win_rate | turnover_avg | holdout_icir |
|---|---|---|---|---|---|---|---|---|---|
| vwap_premium_rev | next_open | -0.0266 | 0.0755 | -0.3202 | -0.1523 | -0.1750 | 0.4962 | 0.9038 | 0.3355 |
| gp_00 | next_open | -0.1262 | 0.0785 | -1.6785 | -0.2459 | -0.5132 | 0.4558 | 1.0147 | -0.2289 |
| gp_01 | next_open | -0.0220 | 0.0735 | -0.2660 | -0.1024 | -0.2148 | 0.4885 | 0.7061 | 0.3133 |
| gp_07 | next_open | -0.2132 | 0.0729 | -3.2491 | -0.4000 | -0.5329 | 0.4019 | 1.0122 | 0.1128 |
| high_20d_prox | next_open | -0.0838 | 0.0702 | -1.2110 | -0.2050 | -0.4087 | 0.4462 | 0.5684 | -0.1919 |
| gp_08 | next_open | -0.4228 | 0.0773 | -7.0648 | -0.6783 | -0.6234 | 0.3327 | 1.7401 | -0.0861 |
| skew_lottery | next_open | -0.0438 | 0.0680 | -0.6258 | -0.1191 | -0.3681 | 0.4288 | 0.2187 | -0.0796 |
| low_vol_20 | next_open | -0.0090 | 0.0781 | -0.0771 | -0.1298 | -0.0695 | 0.4923 | 0.2764 | 0.1730 |
| composite (EW of selected) | next_open | -0.0443 | 0.0751 | -0.5657 | -0.1818 | -0.2436 | 0.4712 | 1.0337 | 0.3666 |
| combined (OOF LightGBM) | next_open | -0.1887 | 0.0549 | -3.7832 | -0.3505 | -0.5384 | 0.1808 | 0.7941 |  |

## Backtests (close_to_close, optimistic comparison)
| strategy | mode | ann_ret | ann_vol | sharpe | max_drawdown | calmar | win_rate | turnover_avg |
|---|---|---|---|---|---|---|---|---|
| vwap_premium_rev [cc] | close_to_close | -0.0499 | 0.0727 | -0.6679 | -0.1614 | -0.3091 | 0.4808 | 0.9038 |
| gp_00 [cc] | close_to_close | -0.1256 | 0.0764 | -1.7181 | -0.2443 | -0.5140 | 0.4538 | 1.0147 |
| gp_01 [cc] | close_to_close | -0.0598 | 0.0727 | -0.8119 | -0.1468 | -0.4072 | 0.4788 | 0.7061 |
| gp_07 [cc] | close_to_close | -0.2116 | 0.0713 | -3.2968 | -0.3904 | -0.5420 | 0.4250 | 1.0122 |
| high_20d_prox [cc] | close_to_close | -0.0878 | 0.0670 | -1.3377 | -0.2000 | -0.4388 | 0.4462 | 0.5684 |
| gp_08 [cc] | close_to_close | -0.4198 | 0.0756 | -7.1594 | -0.6748 | -0.6221 | 0.3231 | 1.7401 |
| skew_lottery [cc] | close_to_close | -0.0434 | 0.0643 | -0.6590 | -0.1070 | -0.4061 | 0.4154 | 0.2187 |
| low_vol_20 [cc] | close_to_close | -0.0159 | 0.0758 | -0.1737 | -0.1352 | -0.1177 | 0.4923 | 0.2764 |
| composite [cc] | close_to_close | -0.0541 | 0.0734 | -0.7205 | -0.1913 | -0.2828 | 0.4673 | 1.0337 |

## Figures
![NAV](fig_nav.png)

![corr](fig_corr.png)

Best single factor by train |ICIR|: **vwap_premium_rev** — `-ts_mean(close / vwap - 1, 5)`

![layered](fig_layered_best.png)

![decay](fig_ic_decay_best.png)

![monthly](fig_monthly_ic_best.png)

![importance](fig_importance.png)

## Limitations
- Candidate selection is by train statistics; holdout numbers are a single confirmation slice, not a repeated experiment.
- If real data: current-index membership implies survivorship bias; hfq prices.
- Costs are a flat 15bp/side; no impact model, no intraday execution.

_Research only. Not investment advice._

---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
