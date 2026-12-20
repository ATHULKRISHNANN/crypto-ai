# Research cycle 3: results (20 Dec 2026)

**Conclusion: no strategy is validated. Further progress now requires new market data, not more historical optimisation.**

The cycle ran under `PROTOCOL_v3.md`, committed before any analysis with fixed grids, gates and budget.
- H3-2 failed development.
- H3-1 and H3-3 were evaluated **once** on the untouched 2026 holdout. Both failed the significance gate.
- 2 of 3 holdout evaluations were used.
- Every historical bar through 2026-11-30 has now been searched or used as a holdout, so the pipeline refuses any new holdout on it (`pipeline.py new-cycle`).

| Hypothesis | Development (2019–2025) | Holdout 2026-01-01 → 11-30 (K=2, α = 0.025 one-sided) | Verdict |
|---|---|---|---|
| H3-1 market-neutral momentum, turnover-aware | net Sharpe 1.26, walk-forward OOS 0.36, 2× cost 1.09, Deflated Sharpe 0.59 | **net Sharpe −0.05**, return −1.2%, max drawdown −15.5%, p = 0.69 | rejected |
| H3-2 1h pullback, realistic retail execution | **0 of 50** configs pass. Every USDT-M venue loses in 2025; the USDC-M promo venue has only 2 years of data | not evaluated | rejected (development) |
| H3-3 low volatility + low funding + near 52-week high, market-neutral | net Sharpe 1.17, alpha t 2.96, β 0.00, 2× cost 0.97, Deflated Sharpe 0.47 | **net Sharpe +0.80**, return +10.3%, max drawdown −8.4%, β 0.01, 2× cost +0.47, p = **0.26** | rejected (not significant), **paper-only forward shadow** |

**H3-3 is independently reproduced.** A separate implementation (`tools/edge/reproduce.py`) shares no construction or backtest code with the research engine and matches within the 0.15 tolerance: development 1.18 vs 1.17, holdout 0.800 vs 0.799.

## Why "failed" is not "disproved" (power, computed in advance)
An 11-month holdout at α = 0.025 needs an observed Sharpe ≥ 2.05 to pass. A strategy with a **true** net Sharpe of 1.0 passes only about **16%** of the time. H3-3's holdout (+0.80, positive in 7 of 11 months, no market beta) is consistent with a real moderate effect **and** with luck.

Telling these apart takes about 6 years of new data for one strategy at α = 0.05, or about 9 years at α = 0.0167, for 80% power at a true Sharpe of 1 (`pipeline.py plan`). **This is the binding constraint now**, and no amount of re-analysing 2019–2026 can remove it. H3-3 therefore runs as an isolated paper shadow (`strategies/registry.yaml`: `H3-3_feature_combo`, status `validation_failed`, from 2026-12-21).

## 1. Market-neutral momentum (H3-1)
- **Did reducing unnecessary position changes help?** Yes, but only through buffers and frequency. Paired comparisons across the 32-config grid, everything else equal:

  | Change | Δ net Sharpe (mean) | Share of pairs improved | Δ turnover/day |
  |---|---|---|---|
  | Exit buffer (exit at rank > 8 instead of > 5) | **+0.17** | 78% | −0.019 |
  | Biweekly instead of weekly rebalance | **+0.39** | 94% | −0.020 |
  | 28-day minimum holding period | **−0.44** | 9% | −0.029 |
  | BTC-beta neutralisation | −0.17 | 6% | ≈0 |
  | 28-day instead of 14-day lookback | −0.31 | 19% | −0.014 |

  A rigid minimum hold *reduces gross* return, because it keeps stale positions. Buffers and a lower frequency cut costs without hurting the signal. The portfolio is already near beta-neutral (β −0.01), so explicit neutralisation only added noise.
- **Selected construction:** 14-day lookback, biweekly, exit buffer 8.
- **Risk diagnostics:**
  - funding about +4.3%/yr paid on the long leg and about +4.1%/yr received on the short leg (net ≈ 0);
  - largest correlation-cluster net exposure 20% of gross on average (p90 32%);
  - top-coin profit share 13%, maximum weight 15%;
  - Sharpe by regime: bull 1.74, bear 0.84, sideways 0.49.
- **Holdout: flat (−0.05).** The development Sharpe (1.26) did not carry into 2026.

## 2. Pullback execution (H3-2)
- **Fee schedules** (published retail tiers, `engine/fees.py`):

  | Venue | Maker | Taker | Note |
  |---|---|---|---|
  | Binance USDT-M (BNB discount) | 0.018% | 0.045% | |
  | **Binance USDC-M** | **0.00%** | 0.04% | **limited-time promotion** |
  | Bybit VIP0 | 0.02% | 0.055% | |
  | OKX regular | 0.02% | 0.05% | |
  | Hyperliquid tier 0 | 0.015% | 0.045% | |

  VIP and market-maker tiers are excluded as unavailable pricing privileges.
- **Reconciliation** (8 liquid perps, SMA5 exit, 2021–2025, 4,550 signals, bps per signal):

  | | Market/market (4.5 bp taker) | Post-only both, ≥ 1 bp trade-through |
  |---|---|---|
  | Reference gross (close → close) | 19.3 | 19.3 |
  | Missed (unfilled) | 0% | 1.7% of signals, which averaged **+114 bps** |
  | Adverse selection (filled vs all) | 0 | −1.7 |
  | Executed gross per fill | 19.3 | 14.5 (limit exits give back about 3 bps) |
  | Fees per fill | 9.0 | 3.1–3.7 |
  | Spread per fill | 1.0 | 0.0 |
  | **Net per signal** | **+9.3** | **+10.6 to 11.2** |
  | Break-even fee per side | 9.2 | 7.3 |
  | **2025 net** | **−2.3** | **−2.2 to −2.7** |

- **Consistency with v2.** These match v2: 2021–23 averages +13.7 bps at a 4.5 bp taker, against v2's +12.6 at 5 bp; 2024–25 averages +3.2, against v2's +2.1. The 1 bp difference is the fee.
- **Decay is the problem, not the fee.** The effect earns money through 2024 and loses on every retail venue in 2025.
- **Signal decay with entry delay** (gross bps):

  | Delay | 0 min | 5 min | 15 min | 30 min | 60 min |
  |---|---|---|---|---|---|
  | Gross | 19.3 | 17.6 | 16.7 | 15.8 | 13.9 |

  A fixed 24h hold has almost no gross (about 2 bps): it is a short-lived liquidity effect.
- **Fill realism.** Requiring a 3 bp trade-through instead of 1 bp cuts the fill rate from 98% to 96% and net by about 4 bps. Results depend heavily on queue assumptions, and candles cannot verify those. Partial fills cannot be observed, so orders are all-or-nothing.
- **USDC-M promo venue:** post-only both sides earns +6.4 bps/signal (t = 1.2) on its own book, with +12.0 in 2024 and +1.8 in 2025. But its fee is promotional, its spread is assumed (no sample exists; flagged), and it has only 2 years of history. **Rejected under the strict pre-registered year rule.** (A first run of my code applied that rule loosely; I corrected it before any holdout use.)

## 3. Predictive features (section F)
33 tests (11 features × 1/7/28-day horizons). Discovery 2019–2023 used BH at q = 0.05; the independent check is 2024–2025.

| Feature | Horizon | IC discovery (t) | IC check (t) | Credible |
|---|---|---|---|---|
| Low volatility (−vol30) | 1/7/28d | −0.065 (−6.5) / −0.074 (−3.4) / −0.118 (−2.8) | −0.085 (−5.0) / −0.143 (−4.3) / −0.238 (−3.6) | **yes** (all horizons) |
| Funding 7d (high → worse) | 1d | −0.024 (−3.0) | −0.045 (−3.8) | **yes** |
| Premium 7d (high → worse) | 1d | −0.025 (−3.1) | −0.026 (−2.1) | yes (correlated with funding) |
| Near 52-week high | 1/7d | +0.024 (+2.6) / +0.056 (+3.1) | +0.049 (+3.1) / +0.089 (+2.9) | **yes** |
| Momentum 7/28/90d, volume change, order flow, OI change, relative strength | — | not significant after BH | — | no |

Raw momentum on its own is **not** a credible predictor in this point-in-time top-20 universe. The B3/H3-1 profits depended on construction, consistent with H3-1's holdout failure. Three distinct credible features qualified H3-3. **Machine learning was not pursued:** three features is the minimum, and the simple combination already failed its holdout.

## 4. Portfolio level (development, diagnostic only)
- **Correlations (2021–2025).**
  - H3-3 is nearly uncorrelated with everything: |ρ| ≤ 0.11.
  - H3-1 correlates 0.33–0.35 with the trend strategies.
  - The v1/v2 trend strategies largely duplicate each other: ρ 0.58–0.84 (e.g. v1 tsmom30 vs squeeze 0.84).
  - The pullback is uncorrelated (|ρ| ≤ 0.04).
- **Market exposure.** Long-only and vol-managed streams carry most of the market exposure: β to BTC of 0.49 for B2 and 0.89 for B4.
- **Costs.** Trend streams cost 10–21%/yr. H3-3's costs are offset by the funding it receives.

No stream passed both development and holdout, so **no combination is formed** (fixed rule). Combining these would only produce an attractive in-sample curve. Full table: `v3/portfolio_dev.json`.

## 5. Infrastructure added
- **`engine/fees.py`:** verified retail fee schedules, with a refusal for privileged tiers.
- **`tools/edge/infra.py`:**
  - versioned datasets (sha256 manifest per file plus a version id): `docs/edge/datasets/`, spot `ebf6103fe387…`, futures `db0733ec4551…`;
  - automatic data-quality reports (duplicates, gaps, OHLC violations, non-positive prices, extreme returns, stale runs). All datasets are clean apart from flagged extreme bars and a few coins with more than 1% missing;
  - experiment tracking (`experiments/ledger.jsonl`, with git commit, dirty flag, dataset versions and environment);
  - the **holdout guard**: it refuses unregistered, uncommitted, over-budget or repeated holdout evaluations, and logs corrections separately.
- **`tools/edge/reproduce.py`:** independent re-implementation and tolerance check.
- **`tools/edge/pipeline.py`:** cycle status, power-based data plan, and a refusal for holdouts that overlap searched data.
- **`engine/integrity.py` and `tests/test_integrity.py`:**
  - a ledger hash chain, checked in the daily scan; violations are recorded, never repaired silently;
  - pinned hashes for the v1 daily shadows and the B3 forward shadow;
  - a test that no strategy is approved;
  - a test that no order-placing code exists.
- **`engine/lifecycle.py`:** approval now also needs a **statistically credible forward record**: ≥ 90 shadow days, Sharpe > 0 and one-sided p < 0.05, plus independent reproduction and a named human.
- `requirements-research.txt` (pinned environment) and `live-builder-check` (verifies live builders on exchange data).

## 6. Corrections made during this cycle (all before or outside verdicts)
1. **H3-1 reporting bug:** a market-beta column overwrote the beta-neutral flag. The deterministic grid was rerun with the same selection.
2. **Engine cost stress:** 2× costs also doubled funding *received*. It now stresses transaction costs only (stricter). v1 shadows are unaffected (separate code). v2's 2× numbers were slightly flattering, but no v2 verdict depended on them.
3. **H3-2 gate:** applied loosely by my code on the first run, then strictly, before any holdout.
4. **Holdout evaluator:** cutting prices at 30 Nov charged a fake 2% delisting exit on the last day. The same strategies were re-evaluated with prices through 1 Dec, **logged as a correction** in `research/holdout_log.jsonl`. Original numbers are kept in `v3/holdout_uncorrected.json`. Verdicts are unchanged.

## 7. What would move this forward
- **Forward data:** the B3 and H3-3 paper shadows from 21 Dec 2026. Check with `pipeline.py status` and the weekly report.
- **New data types** with real history: liquidations, full order books, an exchange's own trade-level data. These are not publicly archived today.
- **A structurally cheaper venue for the pullback:** maker rebates without VIP status. None found.

Trade alerts stay off. Real-money trading code does not exist. No strategy can be approved without validation, reproduction, a credible forward record and your explicit approval.
