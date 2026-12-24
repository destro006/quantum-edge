# NOVA brain research — findings (2026-12-24)

Data: 6 crypto pairs (BTC, ETH, SOL, BNB, XRP, DOGE) × 6 timeframes (5m–4h), 1–4 years of closed Binance bars with
order flow (taker-buy volume, trade count) + Binance USD-M futures metrics (open interest, top-trader and global
long/short ratios, taker long/short volume, funding) from data.binance.vision. 33 specialist families evaluated on
every bar (nothing eliminated), ~1.3 M simulated signals with live-engine rules and real costs
(`nova_brain_diary.py`). All results below are out-of-sample (purged walk-forward or half/half with thresholds fit
on the other half).

| Test | Win rate | Expectancy | PF |
|---|---|---|---|
| All patterns, no filter | 48.7 % | −0.047 R | 0.89 |
| Gradient-boosted meta model, classic features (top-confidence) | 39–49 % | worse | <0.9 |
| + order flow | ≈ same | ≈ same | ≈ same |
| + futures positioning | ≈ same (AUC 0.52) | ≈ 0 | ≈ 1.0 |
| Raw crowd-contrarian rule (L/S ratio level) | 53.3 % | +0.081 R | 1.24 |
| Same rule, ratio de-meaned per symbol (7 d) | 47.7 % | −0.016 R | 0.96 |

* Gross edge before costs is +0.003 … +0.035 R per trade; costs are 0.03 … 0.07 R. Classic indicators carry no
  exploitable information at these horizons.
* The raw crowd rule selected 100 % SELL signals in the test half: it was a directional bias of the period
  (alt-coin long/short ratios rise while price falls), not a contrarian edge. Not deployed.
* A model that predicts "≥80 %" on this information is over-fitting: realised win rate of its most confident
  bucket was 39 %.
