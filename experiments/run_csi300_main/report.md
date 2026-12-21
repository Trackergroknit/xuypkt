# FactorFoundry experiment report

- data: `ashare_csi300.parquet` (real A-share, hfq-adjusted)
- period: 2022-01-04 .. 2026-10-30 | train: .. 2025-05-21 | holdout: 2025-05-22 ..
- universe: 300 symbols | candidates: 25 | selected: 8
- execution: next-open fills, intraday-only PnL (conservative), cost 15bp/side

## Candidates (train slice / holdout confirmation)
| name | source | train_ic | train_icir | train_tstat | holdout_ic | holdout_icir | coverage |
|---|---|---|---|---|---|---|---|
| reversal_5d | handcrafted | 0.0179 | 0.0812 | 2.3124 | 0.0145 | 0.0673 | 0.9957 |
| momentum_120_20 | handcrafted | 0.0063 | 0.0274 | 0.7231 | 0.0011 | 0.0048 | 0.8972 |
| low_vol_20 | handcrafted | 0.0455 | 0.1609 | 4.5398 | 0.0281 | 0.0837 | 0.9829 |
| amihud_20 | handcrafted | 0.0058 | 0.0422 | 1.1906 | -0.0035 | -0.0260 | 0.9829 |
| turnover_20 | handcrafted | 0.0426 | 0.1610 | 4.5443 | 0.0199 | 0.0601 | 0.9837 |
| high_20d_prox | handcrafted | 0.0143 | 0.0561 | 1.5826 | 0.0096 | 0.0354 | 0.9837 |
| candle_body_pos | llm | 0.0029 | 0.0135 | 0.3806 | -0.0020 | -0.0093 | 0.9837 |
| vwap_premium_rev | llm | 0.0050 | 0.0513 | 1.4604 | -0.0061 | -0.0783 | 0.9966 |
| pv_divergence | llm | 0.0194 | 0.1220 | 3.4447 | 0.0082 | 0.0460 | 0.9837 |
| vol_cooldown | llm | 0.0121 | 0.0805 | 2.2153 | 0.0231 | 0.1545 | 0.9494 |
| amount_pulse | llm | 0.0097 | 0.0701 | 1.9971 | 0.0239 | 0.1764 | 0.9957 |
| skew_lottery | llm | 0.0182 | 0.1307 | 3.5936 | 0.0073 | 0.0640 | 0.9486 |
| range_compression | llm | 0.0390 | 0.1409 | 3.9784 | 0.0271 | 0.0850 | 0.9837 |
| price_pos_60 | llm | -0.0116 | -0.0515 | -1.4176 | -0.0009 | -0.0039 | 0.9494 |
| gap_reversal | llm | -0.0029 | -0.0192 | -0.5470 | -0.0115 | -0.0627 | 0.9957 |
| illiq_shock | llm | -0.0029 | -0.0211 | -0.5963 | 0.0036 | 0.0286 | 0.9829 |
| gp_00 | gp | -0.0365 | -0.2576 | -7.3579 | -0.0241 | -0.1014 | 1.0000 |
| gp_01 | gp | -0.0359 | -0.2523 | -7.1188 | -0.0240 | -0.1011 | 0.9829 |
| gp_02 | gp | -0.0242 | -0.2054 | -5.8348 | -0.0089 | -0.0513 | 0.9923 |
| gp_03 | gp | -0.0311 | -0.1953 | -4.6381 | -0.0149 | -0.0615 | 0.7841 |
| gp_04 | gp | 0.0344 | 0.1910 | 4.5489 | 0.0174 | 0.1119 | 0.7866 |
| gp_05 | gp | -0.0150 | -0.0600 | -1.6722 | 0.0026 | 0.0101 | 0.9657 |
| gp_06 | gp | 0.0125 | 0.0754 | 2.0752 | 0.0102 | 0.0881 | 0.9494 |
| gp_07 | gp | -0.0048 | -0.0467 | -1.3300 | -0.0034 | -0.0351 | 0.9957 |
| gp_08 | gp | 0.0005 | 0.0283 | 0.8023 | -0.0004 | -0.0353 | 1.0000 |

## Backtests (next_open)
| strategy | mode | ann_ret | ann_vol | sharpe | max_drawdown | calmar | win_rate | turnover_avg | holdout_icir |
|---|---|---|---|---|---|---|---|---|---|
| gp_00 | next_open | -0.2675 | 0.1276 | -2.3736 | -0.8175 | -0.3272 | 0.4284 | 0.4883 | -0.1014 |
| gp_04 | next_open | -0.0156 | 0.0727 | -0.1797 | -0.2925 | -0.0533 | 0.4010 | 0.0125 | 0.1119 |
| turnover_20 | next_open | -0.2231 | 0.1631 | -1.4649 | -0.7788 | -0.2864 | 0.4542 | 0.0491 | 0.0601 |
| skew_lottery | next_open | -0.0971 | 0.0704 | -1.4154 | -0.3894 | -0.2493 | 0.4310 | 0.1536 | 0.0640 |
| pv_divergence | next_open | -0.2234 | 0.0878 | -2.8324 | -0.7018 | -0.3182 | 0.4284 | 0.3520 | 0.0460 |
| reversal_5d | next_open | -0.3243 | 0.1206 | -3.1858 | -0.8415 | -0.3853 | 0.4019 | 0.7903 | 0.0673 |
| vol_cooldown | next_open | -0.4299 | 0.0881 | -6.3290 | -0.9259 | -0.4643 | 0.2793 | 1.1231 | 0.1545 |
| amount_pulse | next_open | -0.4523 | 0.0813 | -7.3536 | -0.9385 | -0.4820 | 0.2862 | 1.3492 | 0.1764 |
| composite (EW of selected) | next_open | -0.4168 | 0.1168 | -4.5518 | -0.9221 | -0.4520 | 0.3787 | 0.8512 | 0.1595 |
| combined (OOF LightGBM) | next_open | -0.2944 | 0.0847 | -4.0729 | -0.8057 | -0.3654 | 0.2682 | 0.7509 |  |

## Backtests (close_to_close, optimistic comparison)
| strategy | mode | ann_ret | ann_vol | sharpe | max_drawdown | calmar | win_rate | turnover_avg |
|---|---|---|---|---|---|---|---|---|
| gp_00 [cc] | close_to_close | -0.1297 | 0.1363 | -0.9515 | -0.6192 | -0.2095 | 0.4722 | 0.4883 |
| gp_04 [cc] | close_to_close | 0.0071 | 0.0788 | 0.1298 | -0.2472 | 0.0289 | 0.4147 | 0.0125 |
| turnover_20 [cc] | close_to_close | -0.1054 | 0.1755 | -0.5468 | -0.6221 | -0.1695 | 0.4739 | 0.0491 |
| skew_lottery [cc] | close_to_close | -0.0807 | 0.0811 | -0.9964 | -0.3409 | -0.2367 | 0.4576 | 0.1536 |
| pv_divergence [cc] | close_to_close | -0.1614 | 0.0953 | -1.7998 | -0.5855 | -0.2757 | 0.4653 | 0.3520 |
| reversal_5d [cc] | close_to_close | -0.3203 | 0.1392 | -2.7010 | -0.8381 | -0.3822 | 0.4165 | 0.7903 |
| vol_cooldown [cc] | close_to_close | -0.3559 | 0.0957 | -4.5436 | -0.8696 | -0.4093 | 0.3265 | 1.1231 |
| amount_pulse [cc] | close_to_close | -0.3993 | 0.0884 | -5.7125 | -0.9059 | -0.4407 | 0.3282 | 1.3492 |
| composite [cc] | close_to_close | -0.3050 | 0.1277 | -2.7828 | -0.8441 | -0.3614 | 0.4336 | 0.8512 |

## Figures
![NAV](fig_nav.png)

![corr](fig_corr.png)

Best single factor by train |ICIR|: **gp_00** — `amount`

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

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
