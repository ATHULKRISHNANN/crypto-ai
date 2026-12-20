# Edge research programme: pre-registered protocol

Written and committed **before any result of these experiments was seen** (20 Dec 2026).
Rules below are not changed after results are known. Every config tested is logged in `docs/edge/registry.csv`.

## Data
- Binance public archive, USDT spot pairs **including delisted ones**, 2019-01-01 → 2026-12-19. 1d for all pairs; 4h for pairs ever in the monthly top 60 by quote volume; 1h for pairs ever in the top 30. Binance USD-M funding history where it exists.
- **Point-in-time universe:** at each decision, only pairs in the top N by trailing-30-day median quote volume (as of that day), with enough history. N = 50 (1d, 4h) and 30 (1h). No knowledge of future listings, delistings or rankings.
- Delisted pairs are force-closed at their last available price with an extra 2% slippage.
- 15m/30m data (33 coins, Nov 2024+) is used only for an exploratory timeframe-cost comparison, never for selection.

## Execution and costs (conservative)
- Decision at a bar's close; fill at the **next bar's open** (no same-bar fills).
- Per side: taker fee 0.05% + slippage by liquidity (trailing 30-day median daily quote volume): ≥$1B 0.02%, ≥$200M 0.04%, ≥$50M 0.08%, ≥$10M 0.15%, below that 0.30%.
- Funding: actual historical Binance funding by side where available (longs pay positive rates, shorts receive them). Otherwise 0.01% per 8h charged to every position.
- Cost stress: everything rerun at 2× costs.

## Periods (one calendar for all assets)
| Period | Dates | Use |
|---|---|---|
| Development | 2019-01-01 → 2023-12-31 | grids, walk-forward (out-of-sample years 2021, 2022, 2023, each choosing on all earlier data) |
| Validation | 2024-01-01 → 2025-12-31 | ONE evaluation per pre-selected config; statistics; FDR |
| Final test | 2026-01-01 → 2026-12-19 | ONE evaluation, only for strategies that passed validation |
| Untouched forward | 2026-12-20 → | shadow paper accounts only |

Signals use only past prices (indicator warm-up may use earlier data). Selection uses only returns inside the period allowed at that step. A 30-day embargo applies between the end of a period used for a decision and the next one.

Note: 2026 was seen in aggregate for the *old* scanner strategy (and the other session's 4h breakout + DI candidate). The strategy families below were never evaluated on it.

## Strategy families and grids (fixed)
Directional signals are sized inverse to 30-day volatility. Long-short unless noted.
1. **Trend (time-series):** sign(close − SMA n), n ∈ {20, 50, 100, 200}; long-short or long-only.
2. **Momentum continuation (TSMOM):** sign of the L-bar return, L ∈ {7, 14, 30, 60, 90}.
3. **Mean reversion:** z = (close − SMA L)/sd L; enter at |z| > k against the move, exit when |z| < 0.5 or after 2L bars. k ∈ {1.5, 2, 2.5}, L ∈ {10, 20}.
4. **Volatility breakout:** close beyond the previous close ± k·ATR14, hold H bars. k ∈ {0.5, 1, 1.5}, H ∈ {3, 10}.
5. **Volatility contraction → expansion:** Bollinger width in the bottom p of its 120-bar range, then a close beyond the N-bar range; exit on the opposite N/2 range. p ∈ {0.1, 0.2}, N ∈ {20, 40}.
6. **Support/resistance reversal:** a wick beyond the N-bar extreme with the close back inside → fade it; hold H. N ∈ {20, 55}, H ∈ {5, 10}.
7. **Regime trend pullback:** in an uptrend (SMA50 > SMA200, close > SMA200), buy when RSI(3) < r; exit when close > SMA5 or after 10 bars. Mirror for shorts in downtrends. r ∈ {10, 20, 30}.
8. **Volume-confirmed breakout:** close beyond the N-bar Donchian channel with volume > m × 20-bar average; exit on the opposite N/2 channel. N ∈ {20, 55}, m ∈ {1.5, 2.5}.
9. **Relative strength vs BTC:** sign(ratio / SMA n(ratio) − 1), ratio = coin/BTC; n ∈ {20, 50, 100}.
10. **Cross-sectional momentum:** weekly rank of the L-bar return (skipping the last bar); long the top q, short the bottom q; L ∈ {7, 14, 30, 60}, q ∈ {0.1, 0.2}.
11. **Funding:** (a) carry: short the top q by 7-day average funding, long the bottom q, daily; (b) contrarian: short when 3-day funding > its trailing 95th percentile, long below the 5th. q ∈ {0.1, 0.2}. 1d only, from 2020.
12. **Higher-timeframe swing:** weekly decisions: sign(close − SMA of 10 weeks) and a 20-week Donchian, held for the week. 1d data only.

Families 1–9 run on 1d, 4h and 1h; 10 on 1d and 4h; 11 and 12 on 1d.

**Phase-5 hypotheses** (separate entries, same tests): H1 shorts only when BTC is in a bear regime; H2 longs only in a bull regime; H3 trades only in high volatility (BTC 30-day volatility > its trailing 80th percentile); H4 volume breakout with m = 3.5; H5 pullback (family 7) vs chase (family 8) is read from the families themselves; H6 higher-timeframe structure = family 12. H1–H3 are applied to families 1, 2, 4 and 8 at their dev-selected parameters.

## Selection rules (all must pass, in order)
1. **Development:** walk-forward out-of-sample net Sharpe > 0 **and** ≥ 50% of the family's grid has positive dev net Sharpe (plateau, not a spike).
2. **Validation** (one config per family and timeframe, chosen on development only):
   - net Sharpe > 0;
   - block-bootstrap (7-day blocks) one-sided p < 0.05;
   - circular-shift permutation p < 0.05;
   - Benjamini–Hochberg FDR at q = 0.10 across **every** hypothesis evaluated in validation;
   - net Sharpe > 0 at 2× costs;
   - positive in both 2024 and 2025;
   - no single coin > 30% of profit;
   - ≥ 50% of the grid positive in validation.
3. **Final test:** net Sharpe > 0 and mean > 0. The confidence interval is reported whatever its width.
4. If nothing passes: **report that no edge was found.** No re-searching of validation or test with new parameters. New hypotheses must be genuinely different and get their own registry entries.

Machine learning is out of scope unless a rule-based family shows predictive information in validation.
