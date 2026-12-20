# Edge research programme v2: results (20 Dec 2026)

**Conclusion: no strategy has a validated edge after realistic costs.** 11 hypothesis families were tested under the pre-registered `PROTOCOL_v2.md` (committed before any analysis): 5 failed development, 6 were validated once, and 0 passed. The 2026 final-test data was therefore **not used** and stays untouched. Trade alerts stay off. Every experiment is in `registry_v2.csv`, verdicts are in `v2/verdicts.json`, and per-strategy evidence is in `v2/evidence/`.

Two findings are real but not tradable at this account's costs. Both are documented below so nobody rediscovers them as "new edges":
1. **The 1h pullback reversal** survives a random-timing test in 2024–25 (gross +13 bps/trade, p = 0.003), but net is about +2 bps/trade and its gross was cut almost in half from development.
2. **Market-neutral cross-sectional momentum (B3)**: validation Sharpe +1.02, missed significance (bootstrap p = 0.059). It is now tracked as a paper-only forward shadow.

## 1. Data (section 1 of the brief)
Source: Binance public archive (data.binance.vision), exported by `tools/edge/export_futures.py` to branch `data-futures`. Inventory is in `v2/inventory.json` and coverage in `v2/data_export_summary.json`.

| Data | Coverage | Used for | Limitations |
|---|---|---|---|
| USD-M perp klines 1d/1h (incl. taker-buy volume) | 2020-01 → 2026-11, 35 symbols | perp prices, execution | archive starts 2020-01; delisted perps are not in this export (35 surviving majors). Survivorship is limited to the perp universe, while spot history includes delisted pairs |
| Premium index klines 1h (perp vs index basis) | 2020-01+ | C2 | index composition changes over time |
| Funding rate | 2019-09 (BTC) / 2020+ | carry, cost model | none material |
| Open interest + long/short + taker ratios (metrics) | 2020-09+, 20 symbols | C3 | 5-minute snapshots, resampled to the end of each hour |
| bookTicker (best bid/ask) | **only 2023-05-16 → 2024-03-30** | measured spreads (3 sample days × 8 coins) | short window; spreads outside it are extrapolated |
| bookDepth (±0.2–5%) | 2023+ | impact check | daily files, sampled 4×/year |
| 1-minute perp klines | 2021+, 8 most liquid | fill model | candles, not the queue: queue position is unknowable, so a limit fill requires a trade-through of ≥ 1 bp |
| aggTrades | available | not used (1m candles were enough for the fill test) | very large |
| **Liquidations** | **not available** (no liquidationSnapshot files) | — | liquidation strategies **not tested** |
| Spot klines 2019+ incl. 195 delisted pairs | (v1 export) | B, C4, C5 | — |

Nothing was invented. A coin-day missing a required series is simply untradable in the backtest.

## 2. Cost decomposition (section 2)
- **Fees** (Binance USD-M VIP0): maker 0.02%, taker 0.05%. Spot: 0.10%.
- **Measured median half-spreads** (perp bookTicker samples, `v2/spreads.csv`):
  - BTC 0.01 bp, ETH 0.02 bp, SOL 0.16 bp, LINK 0.34 bp, DOGE 0.67 bp, XRP 0.80 bp, AVAX about 0.3 bp, NEAR about 3 bp.
  - For liquid perps, **the spread is negligible next to the fee**.
- **Depth:** BTC has about $76–170M within 1% of mid on each side (`v2/depth.csv`). Impact is negligible at retail size.
- **v1's cost model** (5 bps taker plus liquidity-tier slippage of 2–30 bps) was **too pessimistic for majors**: about 19 bps per side on the 1h top-30 universe, against roughly 5–6 bps measured on liquid perps. It was reasonable for mid-caps. All v2 results use the tiers where nothing was measured; the execution study uses measured spreads.
- **Funding:** actual Binance rates by side. Default 0.03%/day where a perp didn't exist yet (conservative).
- **Limit and post-only orders** (1-minute fill model, pullback signals 2021–23):
  - fill rate 98.6% with a trade-through of ≥ 1 bp within 60 minutes;
  - adverse selection −1.8 bps (filled trades are slightly worse than average);
  - **the 1.4% of signals that don't fill are the big winners, averaging +150 bps**: the classic missed-opportunity cost;
  - partial fills are not observable from candles. Orders are treated as all-or-nothing, which is the conservative choice.

## 3. The 1h pullback (section 3)
Script: `tools/edge/v2_pullback.py`. Results: `v2/pullback_dev.json`, `v2/execution_pullback.json`, `v2/pullback_validation.json`.

| Question (development data, 2019–2023) | Answer |
|---|---|
| Reproduce v1 | Yes: gross Sharpe +2.69, net −2.03, turnover 1.72×/day |
| Genuine? | The gross effect is positive in every year 2019–2023 (Sharpe 2.1–3.4). **But entering one bar later halves it** (+1.40; break-even 5.4 vs 10.7 bps), so much of it is immediate reversal: a liquidity-provision effect |
| Longer holding? | Fixed 24h: gross +1.66, net −0.57, break-even 15.1 bps. Fixed 48h: net −0.68. Less damage from costs, smaller effect |
| Lower frequency? | A 24-bar cooldown barely changes anything (net −2.03) |
| More liquid coins? | Top 10: break-even 7.9 bps vs model cost 13.6. Top 5: 5.2 vs 11.3. The effect shrinks as liquidity rises |
| **Maximum affordable cost** | **10.7 bps per side** (top-30, spot) or **about 12 bps round trip** for the 8 liquid perps in development, down to **about 6.5 bps per side in 2024–25** (gross 13.1 bps round trip) |
| Execution alternatives (2021–23, 8 liquid perps, 1-minute data) | market +12.6 bps/trade net; post-only both sides (trade-through rule, market fallback) +14.5 bps/signal; t = 3.3. **This met the pre-registered rule, so the variant got one validation run** |
| **Validation 2024–25** (primary = market, decided before the run) | 1,848 trades. Gross +13.1 bps, **net +2.1 bps/trade, Sharpe +0.28**. 2024 +1.15, **2025 −0.40**. Bootstrap p = 0.40 (the random-timing permutation p = 0.003 says the timing is real, the profit isn't). **2× costs: Sharpe −1.17.** Alpha t = 0.32. One coin = 45% of profit. Post-only variant: +3.9 bps/signal, Sharpe 0.51 |

**Verdict: rejected.** The effect exists, but it has decayed: gross went from 23.6 to 13.1 bps/trade. Profiting needs fees at or below about 2 bps per side, i.e. maker-rebate or VIP-tier pricing, plus near-certain queue fills. Those conditions are unrealistic for this account. One note: a 24h fixed hold was the strongest grid point in validation (+1.50 total return). That **must not** be adopted from validation data. It can only be a new hypothesis, tested on future data.

## 4. Low-frequency momentum (section 4)
Script: `tools/edge/v2_lowfreq.py`. Point-in-time top 10 or 20 by 30-day median volume, inverse-volatility weights, 25% turnover buffer, weekly or biweekly rebalance. The lookback is chosen by a development walk-forward. Costs: perp taker + tiers + funding.

**Benchmarks, validation 2024–25:** BTC buy-and-hold Sharpe 1.00 (+48%/yr, max drawdown −37%); equal-weight top 10 Sharpe 0.80.

| Family | Selected (dev) | Val Sharpe | Bootstrap p | Perm p | 2× cost | Alpha t vs BTC | β | 2024 / 2025 | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| B1 TS momentum L/S | L30, weekly, top 10 | +0.69 | 0.157 | 0.124 | +0.54 | 1.14 | −0.09 | +0.49 / +0.87 | fail |
| B2 TS momentum long-only | L30, weekly, top 10 | +1.03 | 0.087 | 0.149 | +0.86 | 0.67 | 0.51 | +1.36 / +0.58 | fail: **no better than holding BTC** |
| B3 XS momentum, market-neutral | L14, biweekly | **+1.02** | **0.059** | 0.035 | +0.81 | 1.80 | −0.06 | +0.63 / +1.42 | **near miss**: fails bootstrap and FDR |
| B4 vol-managed equal-weight top 10 | 60d | +0.84 | 0.122 | 0.254 | +0.71 | 0.07 | 1.46 | +1.43 / +0.14 | fail: pure leveraged beta |

Market regimes are covered by the walk-forward years (2021 bull, 2022 bear, 2023 recovery) and the per-year table. The long-only strategies earn their money in bull years, and their alpha against BTC is insignificant. **They add no genuine value over passive BTC.**

## 5. Alternative families (section 5)
| Family | Dev result | Verdict |
|---|---|---|
| C1 funding carry (spot long + perp short, highest 7-day funding, daily) | Received about 23–24%/yr in funding, but **costs were 27–39%/yr** from daily rotation through four legs. Net Sharpe −3.55 / −0.78. 2023 strongly negative as funding compressed | dev fail |
| C2 cross-sectional basis (premium index) | net −0.60 / −1.05 | dev fail |
| C3 OI × price sign | dev net +0.26 / +0.20, but all of it from 2020. Walk-forward −0.24 | dev fail |
| C4 taker order-flow imbalance (XS / TS, daily) | net −0.26 / −0.62. Consistent with the literature: the effect lives at seconds-to-minutes horizons | dev fail |
| C5 pairs stat-arb (top 20, return correlation > 0.8) | passed development weakly (walk-forward +0.40). **Validation −0.61** | fail |
| Liquidation behaviour | **not tested: no historical liquidation data** | — |
| Volatility regime transitions | covered by B4 (volatility-managed exposure) and v1's squeeze/volbreak families | fail |
| Cross-exchange arbitrage | not reachable with one exchange account (Makarov & Schoar: deviations are mostly across capital-control borders) | not tested |

Risks considered:
- **Carry/basis:** margin and liquidation of the short leg, and exchange counterparty risk (two venues or accounts).
- **Funding:** charged by side, with a conservative default.
- **Liquidity:** point-in-time universes, delistings forced out at 2% slippage.

## 6. Validation integrity (section 7)
- The protocol was committed before the analyses. The pullback validation script was committed before it ran (git history shows both).
- Calendar splits as in v1, with a 30-day embargo.
- One validation evaluation per family.
- BH-FDR at q = 0.10 across all 6 validated hypotheses: none pass.
- No search on the 2026 test set.
- Bug log:
  - B3 crashed on its first run (a pandas broadcasting error) after B1/B2 had been evaluated. Only the bug was fixed, and B1/B2 were re-run with unchanged code, giving identical numbers.
  - The export failed once on mixed header/no-header archive files. That was fixed without touching any data.

## 7. Infrastructure built (sections 8–9)
- **`engine/lifecycle.py` + `strategies/registry.yaml`:** every strategy's status and evidence, for discover → develop → validate → forward-test → approve → monitor → suspend/retire.
  - **Automated code can only move a strategy down.**
  - `approve` needs a named human, a passed **and independently reproduced** validation, and at least 90 forward-shadow days.
- **Hard alert gate:** the scanner sends a trade alert only if `alerts_permitted()` is true. Today it is false for every strategy.
- **`engine/shadow_v2.py`:** one independent paper portfolio per experimental strategy, kept in a ledger separate from the v1 shadows. Every order records:
  - signal timestamp (completed candles only) and the actual available price when the system acts;
  - order type and estimated/observed cost;
  - status: filled, unfilled (post-only needs a trade-through, with the counterfactual recorded), or rejected with a reason;
  - strategy version.

  Daily rows hold net, equity and drawdown. A monitor auto-suspends a strategy whose forward drawdown exceeds 2× its validation drawdown.
- **Forward shadow:** `B3_xsmom_neutral` (paper-only, `validation_failed`) from 2026-12-21. Its live universe is the scan's top 100 by market cap, ranked by a close×volume proxy, which is slightly different from research.
- The four v1 daily shadows (`engine/portfolio_shadow.py`) and branch `research/candidate` are **unchanged**.
- Tests: `tests/test_v2.py`, 9 tests covering approval rules, the audit trail, ignoring the incomplete candle, the trade-through rule, and no look-ahead in the engines and strategies. The full suite is 26 passing.

## What would change the conclusion
- Lower fees (VIP or market-maker tiers) would make the 1h reversal worth revisiting. It would need a new pre-registered test on post-2026 data.
- B3 accumulating a strong forward record. It would still need an independent re-validation plus your explicit approval before any alert.
- New data sources with long history (liquidations, full order books) that don't exist publicly today.
