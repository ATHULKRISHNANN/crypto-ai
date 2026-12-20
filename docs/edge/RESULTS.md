# Edge research programme: results (20 Dec 2026)

**No strategy passed validation, so no trading edge has been found.** All 28 hypotheses that reached the validation stage (out of 52 family × timeframe combinations plus 21 regime and volume hypotheses) failed the pre-registered gates in `PROTOCOL.md`. As the protocol requires, the final test on 2026 was **not run**, so 2026 stays unused for these families. Nothing is recommended for real money.

## What was tested
- **Data:** Binance public archive 2019-01-01 → 2026-12-19, **711 USDT pairs including 195 delisted ones**, with point-in-time top-50 (1d, 4h) and top-30 (1h) universes. A relisted ticker (LUNA → LUNA 2.0) is treated as a new coin. Binance funding history is used by side where it exists (411 contracts).
- **Costs:** taker 0.05% plus 0.02–0.30% slippage by liquidity, per side, plus funding. Fills at the next bar's open.
- **Process:** 12 families × 3 timeframes → development walk-forward (out-of-sample years 2021–23) → one look at validation (2024–25) for development survivors, with block-bootstrap and circular-shift permutation p-values, Benjamini–Hochberg FDR across all 28, cost stress, year consistency, coin concentration and parameter plateau.
- **Registry:** every configuration and result is in `registry.csv` (332 rows, including a superseded buggy run).

### Stage 1 - development 2019-2023 (net of costs, daily-aggregated Sharpe)

| Family | 1d dev net (gross) | 1d WF-OOS | 4h dev net (gross) | 4h WF-OOS | 1h dev net (gross) | 1h WF-OOS |
|---|---|---|---|---|---|---|
| trend | +0.74 (+1.25) | +0.47 ✅ | +0.35 (+1.59) | +0.14 ✅ | -1.43 (+0.52) | -1.33  |
| tsmom | +0.88 (+1.22) | +0.47 ✅ | +0.01 (+0.88) | -0.00  | -2.23 (+0.49) | -1.38  |
| meanrev | -0.24 (-0.18) | -0.19  | -1.66 (-0.76) | -1.43  | -2.65 (+0.37) | -2.16  |
| volbreak | +0.82 (+1.13) | +0.58 ✅ | -0.46 (+1.01) | -0.33  | -4.11 (+0.08) | -2.55  |
| squeeze | +0.36 (+0.64) | +0.36 ✅ | +0.39 (+0.90) | +0.48 ✅ | -1.14 (-0.17) | -1.17  |
| srrev | -0.99 (-0.83) | -1.00  | -2.30 (-1.10) | -1.98  | -4.68 (-0.80) | -3.77  |
| pullback | -0.13 (+0.05) | +0.02  | -0.24 (+1.34) | +0.33  | -2.03 (+2.69) | -0.90  |
| volbo | +0.53 (+0.81) | +0.54 ✅ | +0.45 (+0.98) | +0.41 ✅ | -1.07 (+0.24) | -0.67  |
| rsbtc | -0.36 (+0.02) | -0.39  | -0.70 (+0.23) | -0.59  | -3.94 (-0.71) | -2.87  |
| xsmom | +0.68 (+0.98) | -0.20  | +0.77 (+1.18) | +0.68 ✅ | n/a | n/a |
| funding | +0.32 (+0.35) | -0.41  | n/a | n/a | n/a | n/a |
| htf | +0.35 (+0.58) | +0.53 ✅ | n/a | n/a | n/a | n/a |

### Stage 2 - validation 2024-2025 (one look per pre-selected config)

| TF | Hypothesis | Params | Net Sharpe | p (bootstrap) | p (permutation) | 2x costs | 2024 / 2025 (sum of daily net returns, engine sizing) | Failed gates |
|---|---|---|---|---|---|---|---|---|
| 1d | volbreak+bull_longs | `{"H": 10, "k": 1.5}` | +0.47 | 0.25 | 0.23 | +0.24 | +55.5% / -21.4% | 4: p_boot<.05, p_perm<.05, FDR q.10… |
| 1d | tsmom | `{"L": 30}` | +0.31 | 0.31 | 0.19 | +0.01 | +15.8% / +19.1% | 3: p_boot<.05, p_perm<.05, FDR q.10 |
| 1d | volbreak | `{"H": 10, "k": 1.5}` | +0.25 | 0.37 | 0.23 | -0.02 | +49.4% / -25.4% | 5: p_boot<.05, p_perm<.05, FDR q.10… |
| 1d | squeeze | `{"N": 20, "p": 0.2}` | +0.08 | 0.46 | 0.44 | -0.13 | -13.4% / +23.4% | 6: p_boot<.05, p_perm<.05, FDR q.10… |
| 1d | htf | `{"kind": "sma10w"}` | -0.02 | 0.50 | 0.47 | -0.20 | -25.3% / +22.7% | 8: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | tsmom+highvol | `{"L": 30}` | -0.03 | 0.50 | 0.40 | -0.27 | +2.6% / -4.0% | 6: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | volbo | `{"N": 20, "m": 1.5}` | -0.05 | 0.53 | 0.40 | -0.28 | -5.5% / -0.7% | 8: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | xsmom | `{"L": 14, "q": 0.1}` | -0.07 | 0.52 | 0.46 | -0.41 | +3.6% / -7.2% | 8: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | volbo_m3.5 | `{"N": 20, "m": 3.5}` | -0.09 | 0.55 | 0.38 | -0.26 | -18.7% / +9.8% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | volbo+bull_longs | `{"N": 20, "m": 1.5}` | -0.26 | 0.63 | 0.67 | -0.47 | +19.5% / -44.7% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | volbreak+highvol | `{"H": 10, "k": 1.5}` | -0.28 | 0.62 | 0.65 | -0.45 | -13.1% / -0.2% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | tsmom+bull_longs | `{"L": 30}` | -0.42 | 0.71 | 0.76 | -0.76 | +4.0% / -48.3% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | volbo+bear_shorts | `{"N": 55, "m": 2.5}` | -0.55 | 0.87 | 0.80 | -0.69 | -20.0% / -5.6% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | volbo+highvol | `{"N": 20, "m": 1.5}` | -0.59 | 0.79 | 0.77 | -0.78 | -19.8% / -11.3% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | trend | `{"long_only": true, "n": 20}` | -0.76 | 0.84 | 0.96 | -1.21 | +23.0% / -115.9% | 8: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | volbo+bear_shorts | `{"N": 20, "m": 1.5}` | -0.80 | 0.89 | 0.89 | -0.86 | -29.2% / -8.7% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | trend+bear_shorts | `{"long_only": true, "n": 20}` | -0.82 | 0.90 | 0.85 | -0.97 | -35.6% / -3.8% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | volbo | `{"N": 55, "m": 2.5}` | -0.83 | 0.91 | 0.84 | -1.28 | -25.8% / -78.3% | 8: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | volbo_m3.5 | `{"N": 55, "m": 3.5}` | -0.90 | 0.90 | 0.85 | -1.29 | -16.9% / -92.1% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | trend+bull_longs | `{"long_only": true, "n": 20}` | -1.07 | 0.93 | 0.96 | -1.48 | +9.3% / -122.8% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | trend | `{"long_only": true, "n": 100}` | -1.12 | 0.94 | 0.92 | -2.18 | -9.6% / -132.9% | 8: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | volbreak+bull_longs | `{"H": 10, "k": 1.5}` | -1.15 | 0.95 | 0.85 | -1.94 | -37.6% / -53.3% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | volbo+bull_longs | `{"N": 55, "m": 2.5}` | -1.18 | 0.94 | 0.97 | -1.51 | -13.0% / -94.2% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 1d | tsmom+bear_shorts | `{"L": 30}` | -1.20 | 0.94 | 0.95 | -1.35 | -54.2% / -7.7% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | squeeze | `{"N": 40, "p": 0.1}` | -1.21 | 0.98 | 0.98 | -1.57 | -42.6% / -76.9% | 8: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | tsmom+bull_longs | `{"L": 90}` | -1.25 | 0.96 | 0.93 | -2.09 | -27.4% / -114.9% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | trend+bull_longs | `{"long_only": true, "n": 100}` | -1.25 | 0.96 | 0.95 | -2.13 | -13.4% / -122.6% | 7: sharpe>0, p_boot<.05, p_perm<.05… |
| 4h | volbo+highvol | `{"N": 55, "m": 2.5}` | -1.49 | 0.99 | 0.97 | -1.76 | -71.0% / -16.5% | 7: sharpe>0, p_boot<.05, p_perm<.05… |

Regime Sharpe in validation for the four best (bull / bear / sideways / high-vol):

- 1d volbreak+bull_longs: +0.57 / n/a / -0.03 / +0.91
- 1d tsmom: +0.84 / -1.22 / -0.65 / -0.23
- 1d volbreak: +0.80 / -0.72 / -1.45 / -0.48
- 1d squeeze: +0.39 / -0.40 / -0.77 / -2.25


## Main findings
1. **Development results did not survive.** Ten family × timeframe combinations looked good in 2019–2023 (net Sharpe 0.35–0.88), largely because the 2020–21 bull market dominates that period. In 2024–25 none were significant; the best p-value was 0.19.
2. **The most consistent near-miss is 30-day time-series momentum (1d):** Sharpe +0.31, positive in both 2024 and 2025, but p = 0.19–0.31 and break-even at 2× costs. That isn't evidence, but it is the most plausible lead.
3. **Lower timeframes are dominated by costs.** For the most liquid coins, a round trip costs about 29% of a typical 15-minute move, 20% of a 30-minute move, 15% of 1h, 7.5% of 4h and 3% of 1d (2025 data). On 1h, every family loses after costs even where the gross signal is positive. The clearest case is 1h regime pullbacks: gross Sharpe +2.69, net −2.03. That's the same mechanism that sank the original scanner (0.148R cost per trade).
4. **The "promising hypotheses" from the audit didn't hold up:**
   - **Shorts in bear regimes** were negative in validation on every family tested (best −0.55).
   - **Longs in bull regimes:** +0.47 for 1d volatility breakout, but it lost money in 2025.
   - **High-volatility-only:** negative.
   - **Stronger volume confirmation (m = 3.5):** negative.
   - **Pullbacks:** better gross than chasing, but lost after costs on every timeframe.
   - **Higher-timeframe structure (weekly):** −0.02.
   - **The RSI-momentum factor:** belongs to the old scanner score and wasn't retested here. The scanner research already showed every factor moves results by ≤0.05R.
5. **Families that failed outright, even in development:** mean reversion, support/resistance reversals, relative strength vs BTC, and 1d funding carry/contrarian (walk-forward −0.41).

## Independent check of the other session's candidate (`research/candidate`)
That candidate is a 4h breakout with +DI − −DI > 15, all out at 2R. It was developed on 2025–26. On data it never saw:
- **2019–2023:** **+0.040R per trade** (n = 6,257, 95% CI +0.005 to +0.077), but nearly all of it from 2019–2020 (2021: +0.003, 2023: +0.006).
- **2024:** **−0.032R** (n = 1,392).

So it's not a stable edge. This agrees with its own report of a 19% chance the true average is ≤0.

## What changed in the system
- **Trade alerts paused** (`alerts.when_unvalidated: pause`): nothing is validated, so the system now chooses not to trade. Paper trading, research and reports carry on.
- **Shadow paper portfolios (untouched forward test from 21 Dec 2026):** the four daily strategies that passed development and stayed positive in validation without significance:
  - `tsmom30_1d`
  - `volbreak_1d`
  - `volbreak_bull_1d`
  - `squeeze_1d`

  They run from the scanner's own daily candles using the *same* lab code, append to `state/portfolio_shadow.csv`, and appear in the weekly report with Sharpe, drawdown, cost share and confidence intervals. They are watched, not recommended.
- **Research tooling:**
  - `tools/edge/export_history.py` (survivorship-aware archive export)
  - `tools/edge/lab.py` (portfolio engine)
  - `tools/edge/run.py` (staged protocol with finalize)
  - `tools/edge/candidate_check.py`
  - tests in `tests/test_edge_lab.py`: no look-ahead in any family, cost scaling, delisting exits, and no false edge on random data

## Limitations
- **2019–2026 is about 1.5 crypto cycles.** The development period's strength is mostly the 2020–21 bull run.
- **Funding history** starts in 2020 and is missing for some contracts, which get the conservative flat charge.
- **Point-in-time universe:** built from daily volume, a proxy for liquidity rather than market cap.
- **Order books:** no historical spreads. The liquidity tiers are an assumption, so the cost stress test matters.
- **Spot prices stand in for perpetual futures prices.**
- **Intrabar risk:** the portfolio engine sizes by volatility and exits on closes, with no intrabar stops.

## Next hypotheses (genuinely different, to be pre-registered before testing)
1. **Lower turnover by design:** weekly-rebalanced 1d time-series momentum on the top 10–20 liquid coins only (attacks the cost problem directly). Test on 2026 only after pre-registration.
2. **Execution, not signal:** maker-only entries (limit orders at the prior close) to halve costs. This needs a fill model with a miss probability; the 1h pullback result shows signal is there gross.
3. **Market-neutral funding/basis** with real perpetual prices (needs perp candle history, not spot).
4. Ensembles of the near-miss daily families. These are only allowed if pre-registered, and evaluated on 2026 once.
