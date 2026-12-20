# Research cycle 3: pre-registered protocol

Committed **before any cycle-3 analysis** (20 Dec 2026). Thresholds, grids and the experiment budget are fixed here and do not change after results are seen. Validation rules from v1/v2 are kept. Nothing is relaxed.

## 0. Why the data roles change
2024–2025 was the v2 validation period. It has now been **seen** for B3 (market-neutral momentum) and the 1h pullback. Tuning those same effects and re-checking them on 2024–25 would be validation reuse. So in cycle 3:

| Role | Dates | Rule |
|---|---|---|
| Development | data start → **2025-12-31** | all grids, walk-forward, diagnostics |
| **Holdout** | **2026-01-01 → 2026-11-30** | never used by any previous search (v1 and v2 left it untouched). **One evaluation per hypothesis, at most 3 this cycle** |
| Forward | 2026-12-21 → | shadow portfolios only; never used for development |

The holdout ends on 30 Nov because the perp, premium and funding archives end there.

**Multiple testing.** A correction applies to the tests run on a given dataset. All earlier searches (v1: 28 validated hypotheses / about 330 configs; v2: 11 families / about 95 configs) were run on 2019–2025. **None touched 2026.** The holdout tests are corrected with Bonferroni across the K holdout evaluations actually run (α = 0.05 / K, K ≤ 3). For the development-stage selection, the **Deflated Sharpe Ratio** (Bailey & López de Prado) is reported using the **cumulative number of configurations tried across v1 + v2 + v3**. It is a diagnostic of how much of the development Sharpe is explained by search.

## 1. Statistical power (computed before any test)
Holdout length is 334 days (0.92 years). One-sided test on daily net Sharpe:

| α (Bonferroni) | Minimum observed Sharpe to pass | Power if true Sharpe = 0.5 / 1.0 / 1.5 / 2.0 / 3.0 |
|---|---|---|
| 0.05 (K=1) | 1.72 | 12% / 25% / 42% / 61% / 89% |
| 0.025 (K=2) | 2.05 | 7% / 16% / 30% / 48% / 82% |
| 0.0167 (K=3) | 2.22 | 5% / 12% / 24% / 41% / 77% |

For 80% power at α = 0.0167 you need about **8.8 years at Sharpe 1.0**, 3.9 years at 1.5, or 2.2 years at 2.0.

**Implication, stated in advance:** a strategy with a true net Sharpe around 1 (the size of B3's validation result) has only about a 12% chance of passing this holdout even if it is real. **A failure in this holdout is weak evidence against such a strategy. A pass is strong evidence for it.** Confirming moderate effects requires forward data, i.e. new market data, not more historical optimisation. For trade-level strategies (the pullback) the test is per-trade (about 900 trades/year), which has more power.

## 2. Experiment budget (cycle 3)
| Item | Budget |
|---|---|
| H3-1 development configs | 32 |
| H3-2 development configs | 2 exits × 3 methods × 2 fill thresholds = 12, under 5 fee schedules (a cost transform, not a fit) |
| Feature study | 11 features × 3 horizons = 33 IC tests (no trading configs) |
| Holdout evaluations | **at most 3**: H3-1, H3-2, and H3-3 only if the feature study qualifies |

Once the budget is spent, the cycle ends. The next cycle needs new forward data.

## 3. H3-1: market-neutral momentum construction
- **Base:** v2 B3. Point-in-time top 20 by 30-day median volume, long the strongest / short the weakest by trailing return, inverse-volatility weights, 50/50 gross legs, perp costs (taker 0.05% plus measured/tiered slippage), actual funding by side, delisting exit at 2%.
- **Always on:** per-coin cap of 15% of gross; a 25% no-trade band.
- **Grid** (2⁵ = 32): lookback L ∈ {14, 28} days × rebalance ∈ {7, 14} days × exit buffer (enter at rank ≤ 5 from either end, exit when rank > m) with m ∈ {5 (none), 8} × minimum holding ∈ {0, 28} days × BTC-beta neutralisation ∈ {off, on}. Beta-neutral uses rolling 90-day OLS beta of each coin's daily return on BTC, with legs rescaled so Σ wᵢβᵢ = 0 and gross held at 1.
- **Diagnostics** (not selected on):
  - correlation-cluster exposure (hierarchical clusters of 90-day return correlation, 4 clusters);
  - concentration (top-coin share of P&L);
  - funding paid/received per leg;
  - turnover;
  - paired comparisons answering "does reducing position changes improve net?" (buffer on vs off, min-hold on vs off, everything else equal).
- **Development stage:** walk-forward on 2019–2025 (OOS years 2021–2025, each choosing the best net Sharpe on all earlier data). Passes if WF OOS net Sharpe > 0, ≥ 50% of the grid has positive net Sharpe, and the selected config has Sharpe > 0 at 2× costs. **Holdout candidate** = the config with the best full-development net Sharpe.

## 4. H3-2: 1h pullback with realistic execution
- **Fee schedules** (verified from published pages, 20 Dec 2026): `engine/fees.py`, retail tiers only.
  - Binance USDT-M regular 0.02/0.05%; with the BNB 10% discount 0.018/0.045%.
  - Binance USDC-M **promotional** 0.00/0.04% (labelled limited-time).
  - Bybit VIP0 0.02/0.055%.
  - OKX regular 0.02/0.05%.
  - Hyperliquid tier 0 0.015/0.045%.
  - VIP / market-maker tiers are **excluded** (unavailable pricing privileges).
- **Signals:** v1/v2 rule (RSI3 < 10 in an uptrend / > 90 in a downtrend, SMA50/200 regime) on the 8 most liquid USDT-M perps; 1-minute data 2021-01 → 2025-12. For the USDC-M venue, the same signal is executed on the USDC-M book when its data exists. Where it doesn't, that venue is evaluated on USDT-M prices and **flagged**.
- **Grid:**
  - exit ∈ {SMA5 exit (max 10h), fixed 24h};
  - method ∈ {market/market, post-only entry + market exit, post-only both with market fallback at minute 60};
  - fill threshold ∈ {trade-through ≥ 1 bp, ≥ 3 bp}.

  **A touch is never a fill.** Partial fills are not observable in candles, so orders are all-or-nothing. Unfilled entries are missed trades with zero P&L; their counterfactual is recorded.
- **Diagnostics:**
  - signal decay with entry delays of 0/1/5/15/30/60 minutes;
  - adverse selection (filled vs all signals);
  - per-year;
  - a reconciliation table (gross → fees → spread → missed fills → net), with break-even fees checked against the measured gross.
- **Development stage passes if:** the selected config's net per trade is > 0 in at least 4 of 5 years **including both 2024 and 2025** (the decay concern), *and* it is net-positive under the best **non-promotional** schedule (Hyperliquid tier 0). **Holdout candidate** = the best full-development net per trade among passing configs and venues.

## 5. Feature study (section F): measure before modelling
- **Features** (each computed at the daily close, point-in-time top 20):
  1. momentum 7d
  2. momentum 28d
  3. momentum 90d
  4. volume change (7d mean / 90d mean quote volume)
  5. realised volatility 30d
  6. funding 7d sum
  7. open-interest change 7d
  8. taker order-flow imbalance 7d
  9. spot–perp premium (7-day mean of the premium index)
  10. relative strength vs BTC (28d residual return after removing beta × BTC return)
  11. market structure (close / 365-day high)
  12. *(diagnostic only, not counted)* correlation to BTC (90d)

  That is 11 counted features plus 1 diagnostic.
- **Targets:** forward perp returns over 1d, 7d and 28d (open-to-open after the signal).
- **Statistic:** daily cross-sectional Spearman IC. The mean IC gets a Newey–West t with lags = horizon.
- **Credible** means: BH-significant at q = 0.05 across all 33 tests on **2019–2023**, *and* the same sign with p < 0.05 on **2024–2025**. 2024–25 has never been used to evaluate any of these features, so it is out-of-sample for this hypothesis family.
- **H3-3** (a simple equal-weight z-score combination of the credible features, market-neutral, weekly) is built only if **≥ 3 features are credible with pairwise |correlation| < 0.7**. Machine learning is considered only under the same condition, and not in this cycle.

## 6. Portfolio-level study
Return streams: H3-1 selected, H3-2 selected, the v2 B1/B2/B4 selections, the four v1 daily shadows' strategy definitions (backtest only), and BTC / equal-weight benchmarks.

Reported on development data:
- correlation matrix;
- beta to BTC and to the equal-weight market;
- marginal risk contribution under inverse-volatility weights;
- turnover;
- combined costs;
- drawdown;
- expected net return.

**Combination rule (fixed now):** a stream may enter a combined portfolio only if it passed its own development stage *and* its own holdout. Weights are inverse-volatility with no optimisation. Losing or unvalidated streams appear in the analysis only, never in a combination.

## 7. Holdout gates (every one required)
1. net Sharpe (daily) > 0;
2. one-sided significance < 0.05 / K: block-bootstrap p for portfolio strategies, Newey–West per-trade t for the pullback;
3. net Sharpe > 0 at 2× costs (for the pullback: 2× the non-promotional costs);
4. no coin > 30% of profit;
5. market-neutral strategies: |beta to BTC| < 0.3; directional ones: alpha t vs BTC > 2.

**Pass →** status `validated`, pending an **independent reproduction** (`tools/edge/reproduce.py`, a separate implementation that must match within tolerance), then ≥ 90 days of forward shadow, then explicit human approval. **Fail →** rejected. 2026 is never used for that idea again.

## 8. Safeguards (unchanged)
- No real-money trading code.
- Trade alerts only via `lifecycle.alerts_permitted()` (human approval).
- Existing experimental accounts are unchanged: the four v1 daily shadows, the forward B3 shadow, `research/candidate`.
- Forward-test integrity is checked in CI (`tests/test_integrity.py`).
