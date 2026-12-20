# Edge research programme v2: pre-registered protocol

Committed **before any v2 analysis was run** (20 Dec 2026). The rules don't change after results are seen. v1 (`PROTOCOL.md`) found no edge. v2 does **not** retest v1's configurations. It tests new information sources (perpetual-futures data, funding, open interest, order flow), lower turnover and better execution. All validation gates from v1 apply unchanged.

## Periods (one calendar for all assets)
| Period | Dates | Use |
|---|---|---|
| Development | data start → 2023-12-31 | grids, walk-forward, diagnostics |
| Validation | 2024-01-01 → 2025-12-31 | ONE evaluation per pre-selected config |
| Final test | 2026-01-01 → 2026-12-19 | ONE evaluation, only for validation survivors (never used by any v1 or v2 family) |
| Untouched forward | 2026-12-21 → | shadow paper portfolios only |

Datasets that start later (open-interest metrics, about Dec 2021) use the same calendar. Their development period is simply shorter. A 30-day embargo applies after each period used for a decision.

## Gates (identical to v1)
A strategy passes validation only if **all** of these hold:
- net Sharpe > 0;
- 7-day block-bootstrap p < 0.05;
- circular-shift permutation p < 0.05;
- Benjamini–Hochberg FDR at q = 0.10 across **every v2 hypothesis evaluated in validation**;
- Sharpe > 0 at 2× costs;
- positive in both 2024 and 2025;
- no single coin > 30% of profit;
- ≥ 50% of the family's grid positive in validation.

For directional strategies there is one extra gate: alpha against BTC (daily regression, Newey–West 7 lags) with t > 2 in validation. That shows value beyond simply holding the market. Survivors get one final test.

## A. The 1h regime-pullback effect (diagnostic first)
v1 family 7 on 1h: gross dev Sharpe +2.69, net −2.03. Questions, all answered on **development data only**:
1. Reproduce gross and net; gross Sharpe by year 2019–2023.
2. Holding periods: exit at SMA5 (v1), or a fixed 6 / 12 / 24 / 48 bars.
3. Lower frequency: at most one new entry per coin per 24h; a cooldown of 12 bars.
4. Liquidity: top 5 / 10 / 30 point-in-time coins.
5. Break-even cost: gross P&L ÷ turnover = the maximum affordable cost per side.
6. Execution (2021–2023, 1-minute perpetual data, 8 most liquid coins): market at the next open (taker 5 bps + measured half-spread) vs post-only limit at the signal close (maker 2 bps). The limit fills **only if price trades through it by ≥ 1 bp within 60 minutes** (queue-conservative; a touch is not a fill). Unfilled signals are missed, with their counterfactual return recorded. Adverse selection = return after fills vs all signals.

**Pre-specified decision:** if any variant has dev net Sharpe > 0 under the conservative limit-order model **and** a fill rate ≥ 50%, the single best such variant (by dev net Sharpe) is validated once. Otherwise the effect is reported as **not tradable at realistic costs** and rejected.

## B. Lower-frequency momentum (daily data 2019+, point-in-time universe)
Universe: top 10 or top 20 coins by trailing-30-day median volume. Sizing: inverse 30-day volatility. Turnover buffer: trade only if a weight moves more than 25% of its target.

| ID | Strategy | Grid (development walk-forward selects one) |
|---|---|---|
| B1 | Time-series momentum, long/short | lookback L ∈ {14, 30, 60, 90, 120} days; rebalance weekly or biweekly; universe top 10 / top 20 |
| B2 | Time-series momentum, long-only (cash otherwise) | same grid |
| B3 | Cross-sectional momentum, market-neutral (long top 5, short bottom 5 of the top 20) | L ∈ {14, 30, 60, 90}; weekly or biweekly |
| B4 | Volatility-managed buy-and-hold (Moreira & Muir style): equal-weight top 10, exposure ∝ 1 / trailing 30-day variance (capped at 2×), weekly | variance window ∈ {30, 60} days |

**Benchmarks** reported alongside: BTC buy-and-hold, and equal-weight top-10 buy-and-hold (weekly rebalance). Alpha vs BTC and vs that equal-weight market are reported for B1, B2 and B4.

## C. New information sources (only where reliable history exists)
| ID | Strategy | Data | Grid |
|---|---|---|---|
| C1 | Funding carry, delta-neutral: long spot + short perpetual on the top-q coins by 7-day average funding (positive only); daily; 4 legs of costs | Binance funding, spot + perp, 2020+ | q ∈ {3, 5} coins of the top 20 |
| C2 | Cross-sectional basis: short the perpetuals with the highest 24h average premium index, long the lowest; market-neutral; daily | premium-index klines | q ∈ {3, 5} |
| C3 | Open interest–price confirmation: position = sign(24h return) × sign(24h open-interest change), i.e. follow when both agree, fade when they disagree; daily; top 20 | metrics (OI), about Dec 2021+ | horizon ∈ {24h, 72h} |
| C4 | Taker order-flow imbalance, imb = 2·takerBuyQuote/quoteVolume − 1: (a) cross-sectional long top-q / short bottom-q by 7-day imbalance; (b) time-series sign of the 7-day imbalance; daily | spot klines 2019+ | q ∈ {0.2}; window ∈ {3, 7} days |
| C5 | Statistical-arbitrage pairs among the top 20: hedge ratio by 90-day OLS of log prices; pairs need 180-day correlation > 0.8; enter at \|z\| > 2, exit at \|z\| < 0.5, max hold 20 days; daily | spot 1d | entry z ∈ {2, 2.5} |

**Not testable** (documented, not substituted): liquidation history (no public archive), and historical order-book depth and spreads before the archive's sampled files. Every spread and depth number used is **measured** from sampled bookTicker and bookDepth files. Nothing is invented.

## D. Costs
- **Fees:** Binance USDⓈ-M VIP0 (2026), maker 0.02%, taker 0.05%. Spot 0.10%.
- **Spreads and depth:** measured half-spread and depth by coin from archive samples. Where no sample exists, the v1 liquidity tiers apply, flagged as an assumption.
- **Funding:** actual by side.
- **Market impact:** for reported sizes, taken from measured depth (the fraction of depth within ±0.2% consumed).
- **Missed fills:** recorded, never treated as fills.

## E. Registry
Every configuration, including diagnostics and failures, is appended to `docs/edge/registry_v2.csv`, with stage and period.
