# Scanner investigation — December 2026

Branch `research/candidate` (on top of `main` 524defe). Data: `data` branch (public Binance spot candles via the market-data
host, OKX for CRO/OKB; 15m/1h/4h/1d, 1 Nov 2024 – 20 Dec 2026, 33 coins). Code: `tools/` (research
only), `engine/` (fixes + candidate strategy). Every number below can be reproduced with
`tools/research_lab.py` and `tools/forensics.py`.

## 1. The records, verified

| Item | Reported | Verified | Note |
|---|---|---|---|
| Telegram signals 9–20 Dec | 42 | 42 (41 futures, 1 swing) | |
| Closed trades | 22 | 22 = 21 futures + 1 swing | two accounts mixed together |
| Result | −0.09R, $9,996 | futures **−0.09R / −$4.33**; swing +0.27R / +$13.34; **all 22: +0.18R / +$9.01** | the earlier summary was wrong about this |
| Wins | 13 | 12 futures + 1 swing | |
| "Breakeven with small profit" | 9 | 9 | half closed at TP1 (+0.5R gross), rest stopped at entry; ~0.1–0.2R of that goes on costs |
| Cancelled | 5 | 5 | **all 5 caused by the ~1h detection delay** (with an on-time fill all 5 would have filled) |
| Open | 1 | 1 (ZEC short, signal bar 18 Dec 22:00, detected 2h42m late) | |
| Not paper-traded | 14 | 14 | see §4 |

The simulator was re-run on the exported candles for every signal: it reproduces the recorded
results (e.g. UNI +0.89R, XLM −1.29R, SOL −0.33R). One XLM trade differs (−1.12R recorded vs −0.72R
re-simulated) because the fill landed in a different 15-minute candle.

**Costs** (modelled per trade): 0.05% fee + 0.05% slippage on each side, plus 0.01% funding per 8h.
On a 1% stop that is about **0.2R per trade**. The median for 1h signals is 0.16R; for 4h it is 0.08R.
Actual OKX funding while these trades were open was close to zero (|cost| < 0.02R per trade). The model charges funding to shorts as well, which is conservative.

**Detection delay**: 1h signals were detected a median **59 minutes** after the candle closed. GitHub's
30-minute schedule mostly did not fire, so the hourly watchdog started the scans at :57. The backtest assumes
a fill at the next candle open.

## 2. Losing trades (9, futures account)

| # | Trade | R | What happened | Category (evidence) |
|---|---|---|---|---|
| 1 | XLM 4h breakdown, 10 Dec 12:00 | −1.12 | Score 100, 2.0x volume, daily + BTC trend down. Filled 59 min late, 0.36R nearer the stop. MFE 1.37R, just short of TP1 measured from the signal price, then reversed to the stop. An on-time fill also loses (−1.08R in the replay). | Normal statistical loss |
| 2 | XLM 4h resistance reject, 12 Dec 04:00 | −1.29 | Shorted into a short-term rally: price 0.7 ATR above EMA20, +DI ahead of −DI by 13, MACD rising, up 1.6 ATR in 10 bars, volume 0.58x. MFE 0.16R. | Against short-term momentum; weak volume |
| 3 | HBAR 1h breakdown retest, 12 Dec 23:00 | −0.38 | ADX 9 (no trend). Stop only 0.88% (costs 0.23R). Filled after price had moved 0.85R toward the stop. MFE 0. Price reached TP2 after the stop-out. | Late entry; stop too tight vs costs; ranging market |
| 4 | UNI 1h resistance reject, 14 Dec 11:00 | −1.15 | Tightest stop of the set (0.75 ATR, 0.82%; costs 0.24R). MFE 0.73R, then the stop; TP1 and TP2 were both reached afterwards. | Stop too tight / inside the noise |
| 5 | ZEC 1h resistance reject, 16 Dec 15:00 | −1.24 | Short after an extended drop: RSI 34, 1.3 ATR below EMA20, down 2.2 ATR in 10 bars. MFE 0.29R, never recovered. | Normal loss (2-year data does **not** support an "extended" filter) |
| 6 | SOL 1h resistance reject, 17 Dec 09:00 | −0.33 | Price up 3.9 ATR in 10 bars, 1.9 ATR above EMA20, +DI dominant. Filled 0.85R toward the stop. TP1/TP2 reached after the stop. | Against short-term momentum; late entry |
| 7 | SUI 4h resistance reject, 17 Dec 12:00 | −0.67 | Rally of 2.45 ATR, BTC 1h trend up, +DI dominant. MFE 0.01R, no recovery. | Against momentum |
| 8 | OKB 1h breakdown retest, 18 Dec 12:00 | −1.34 | Retest on 0.46x volume (retests have no volume rule). MFE 0.28R. | Insufficient volume; normal loss |
| 9 | SUI 1h breakdown retest, 19 Dec 20:00 | −0.32 | Against the 4h trend (up) and the 1h EMA50>EMA200, volume 0.41x. Filled 0.87R toward the stop. TP1/TP2 reached afterwards. | Against higher-timeframe trend; low volume; late entry |

No execution or software error caused a loss. In 5 of the 9 the late fill was already close to the
stop. That made those losses *smaller* (−0.3R instead of −1.1R), because size is fixed by the planned risk.
Was any loss preventable? Only in the sense that a different strategy would not have taken it. No
simple filter tested on 2 years of data turns these setups into winners (§6).

## 3. Winning trades (13)

The 13 winners had wider stops (1.37 vs 1.12 ATR), higher volume (1.31x vs 1.06x), and momentum in
the trade direction (+0.7 ATR over the prior 10 bars vs −0.2 for the losers). Price had moved slightly in their favour before the fill (+0.06R vs −0.32R).
Average MFE was 2.0R vs 0.34R. With 21 trades these are hints only, but the 2-year data
points the same way: momentum and wide stops are the only features with a consistent sign.

The 9 breakeven exits reached about 1.4R on average, then came back to the entry. The 2-year replay
shows break-even timing **does not matter**. Taking 50% at 1R and moving the stop to entry (current
plan) gives −0.182R per trade (train). Never moving the stop gives −0.183R, a later break-even
−0.181R, trailing −0.174R, and one target at 2R −0.180R. Changing exits cannot fix this strategy.

## 4. The 14 untraded signals

| Code | Count | Signals |
|---|---|---|
| DUP_COIN (already in this coin) | 7 | UNI 10 Dec, XLM 11 Dec 00:58, HYPE + DOGE 11 Dec, UNI 12 Dec, ZEC 14 Dec, XLM 15 Dec |
| MAX_OPEN_RISK (4 positions = 2% cap) | 3 | ZEC 4h, OKB and UNI on 15 Dec |
| MAX_OPEN_RISK from a rounding **bug** (fixed 12 Dec) | 3 | XLM, ZEC, ZEC on 11 Dec: 3 open at 0.5% + equity 0.56% below start pushed the 4th to 2.008% |
| Stale-position **bug** (fixed on `main` 21900ef) | 1 | XLM 18 Dec: the old XLM trade had already hit its exit, but positions were only updated *after* new signals were checked |

No order rejections, margin, API or database errors were involved. Replayed on real candles, the 14
would have added roughly **−4R**. Every signal now records `paper_status` (`opened #id in account`, or a
standard code such as `DUP_COIN`/`MAX_OPEN_RISK` with the reason) and `detect_delay_min`.

## 5. Why almost every signal was a short

The detector itself is balanced: 53% of raw Dec signals were shorts. The **score** decides: in a BTC bear regime
longs lose 15 (BTC against) + 10 (counter-trend) points and shorts gain 25 or more. In Dec the
average classic score was 37.6 for longs vs 72.8 for shorts. So at the ≥55 bar 87% are shorts, and
the per-coin gate passed 0 of 48 long candidates. In Q3 2025 (BTC bull) the same score produced 76%
longs. This is **by design (regime-following)**, not a code defect. Long and short entry code is symmetric.

## 6. Two-year replay of the original strategy

109,821 signals (all setups, 1h + 4h), filled on 15m candles, costs included.

| Set | Train 2025 | Validate Jan–Aug 2026 | Holdout Sep–Dec 2026 |
|---|---|---|---|
| All signals | −0.182R (n 51,143) | −0.202R (41,138) | −0.163R (17,382) |
| Classic score ≥55 | −0.172R | −0.180R | −0.123R |
| Learned score ≥55 (live on `main` since 20 Dec) | −0.085R (1,815) | −0.088R (2,983) | +0.047R (716)* |
| Gross, before costs (all) | −0.029R | −0.009R | |

\* The learned weights were fitted on Aug–Nov 2026, so the holdout is not clean for them; train and validate are.

**Root cause:** the signals carry essentially **no directional information**. Before costs they are
around 0R per trade, so the costs (≈0.14R median) are the loss. Every setup is negative in both periods
(support bounce and sweeps are worst). With the paper limits (one per coin, 2% open risk), the
classic≥55 strategy loses ~76% a year and the learned score loses 33–38% a year in the clean periods.
The per-coin gate checks 30 coins × 2 timeframes × 8 setups against their own short history, which is
selection on noise: the weekly research shows verified signals at −0.005R held-out.

Exit plans, BTC/HTF alignment, ADX, RSI, VWAP, EMA200 side and volatility regime each move results by
≤0.05R. None turns gross expectancy positive in both train and validate.

## 7. Candidate strategy (pre-declared rules, tested once on the holdout)

13 rules × 5 exit plans were tested on train/validate. All are in `tools/research_runs/an3.py`, and the
tables are reproduced in the chat report. One was positive in both periods:

**4h breakout / breakdown + directional momentum (+DI − −DI > 15 in the trade direction), all out at 2R, no break-even.**

| | Train | Validate | Holdout (seen once) |
|---|---|---|---|
| All signals, avg R | +0.075 (818) | +0.075 (701) | **+0.213 (301), t 2.56** |
| Costs ×2 | +0.024 | +0.012 | +0.161 |
| Portfolio with paper limits | +0.031R, +4.1%, max DD −7.8% | +0.027R, +2.6%, max DD −21.7% | +0.053R, +2.4%, max DD −13.5% |
| Sharpe / Sortino (daily, annualised) | 0.33 / 0.68 | 0.30 / 0.76 | 0.48 / 1.22 |

Robustness: longs and shorts are both positive (+0.07 / +0.08 train). DI thresholds 0–25 are all
positive in both periods. 21 of 32 coins are positive. 4 of 7 quarters are positive, and the results are carried by 2025Q3 and 2026Q1.
A weekly block bootstrap on train+validate gives a 19% chance that the true average is ≤0. A Monte Carlo year of 350 trades gives
−9% / +13% / +40% (5/50/95th percentile), an 18% chance of a losing year, and a median max drawdown of 10% (95th percentile 19%).

**Verdict:** a weak, not statistically credible edge. It is worth forward paper-testing, not real money.

## 8. Software issues found

1. **Stale positions block signals** – paper positions were advanced after new signals were evaluated (fixed on `main` 21900ef, found independently here too).
2. **Open-risk cap rounding** – rejected a 4th 0.5% position after a small drawdown (fixed 12 Dec in 0068ccd; regression test added).
3. **Detection delay ~59 min** – infrastructure: GitHub cron not firing; scans are started hourly at :57. It changes which trades fill (it caused all 5 cancellations) but not the expectancy (−0.152R vs −0.172R in 2-year data). `main` now asks for a run every 10 minutes; an external trigger is still more reliable.
4. **Asymmetric no-chase rule** – a fill 0.85R *toward* the stop is accepted, while 0.3R in favour is cancelled. 2-year data does not show this hurts expectancy, so it is left unchanged and documented.
5. **Funding charged to shorts** regardless of sign – conservative model choice, documented.
6. **Backtest vs paper mismatch** – the backtest fills on signal-timeframe candles at once; paper fills on 15m candles after the detection delay. The research lab uses the paper method.
7. **Research sample too short / leakage** – the weekly research used 3,000 candles (~125 days of 1h, one regime) and a per-coin split that leaked market-wide moves. `main` e01734f switched to a calendar split with an embargo and reverted the learned score; the 2-year replay here agrees (learned ≥55: −0.085R train, −0.088R validate).

## 9. Changes in this branch (changelog)

`main` (another session, 20 Dec) already holds: positions updated before new signals, a paper
decision per signal, calendar walk-forward validation, the learned score reverted, alert labels
or pause while unvalidated, auto-suspension, and a 10-minute cron. This branch adds:

- `engine/scanner.py`: candidate strategy (`_candidate`) in its own account `candidate_futures`.
  `paper_status` now starts with a standard code (DUP_COIN, MAX_OPEN_RISK, MAX_POSITIONS,
  DAILY_LOSS_LIMIT, MAX_DRAWDOWN, LOSS_STREAK_PAUSE). New `detect_delay_min` column.
  `alerts.trade_signals` (all / candidate / none), default `all` = unchanged.
- `engine/paper.py`: `REJECT_CODES`, `reject_code()`, candidate account.
- `engine/indicators.py`: Wilder +DI / −DI columns (`pdi`, `ndi`).
- `engine/report.py`: candidate vs original in the daily futures update.
- `config.yaml`: `candidate` block, `fixed_2r` exit plan (adds one shadow account), `alerts.trade_signals`.
- `tests/test_paper.py`: limits, codes, the 12 Dec risk-cap regression, stop-first, no-chase, partial + break-even, costs, candidate account.
- `tools/` + `.github/workflows/export-data.yml`: data export to the `data` branch, research lab (2-year replay, portfolio simulator), forensics, and the scripts behind every number here.
- Original strategy untouched as the baseline. Risk limits unchanged (0.5% per trade, 2% open, 2% daily, 15% max DD, 4-loss pause).

## 10. Deployment and monitoring plan

1. Merge to `main`, with `trade_signals` set to the user's choice. The original and candidate accounts paper-trade side by side under the same limits.
2. The daily futures update compares the two accounts. The weekly research continues.
3. Decision rule, fixed in advance: after **≥50 closed candidate trades**, switch Telegram to `candidate`
   only if its average is >0 after costs *and* its drawdown stays under 15%. Otherwise retire it.
   Expect 3–6 months at ~1 trade per 1–2 days.
4. No live trading or real-money exposure.
5. Trigger: `main` now requests a scan every 10 min. If GitHub keeps skipping runs, an external scheduler calling
   `workflow_dispatch` makes it reliable.

## 11. Limitations

- Survivorship bias: coins are today's top 33. Delisted or dropped coins are missing.
- Spot candles stand in for perpetual prices. Funding history is only available for 3 months, and open interest for 30 days, so neither could be tested over 2 years.
- News/economic data: no timestamped history available; not tested.
- Same-candle stop/target is resolved stop-first on 15m candles. That is conservative, but 15m is still not tick data.
- Overlapping signals across coins are correlated, so per-signal t-statistics overstate certainty. The portfolio figures are the realistic ones.
