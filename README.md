# crypto-ai

An automated crypto signal scanner that **paper-trades every signal** so you can measure its real accuracy, and sends everything to **Telegram**. It runs free on GitHub Actions every 30 minutes.

What it does each run:
- **Scans the top 100 coins** for swing / long-term trades (4h and 1d candles) and the **top 30** for futures (1h and 4h). BTC, ETH and SOL are marked ⭐ as preferred futures coins. Rankings come from CoinGecko, with stablecoins and wrapped tokens excluded.
- **Finds buy/sell zones** and detects these setups:
  - early breakouts and breakdowns
  - breakout retests
  - support bounces and resistance rejections
  - liquidity sweeps
- **Backtests every signal** on that same coin, timeframe, setup and direction, using only history before the signal, with fees included. Only setups that pass are sent as **verified** signals.
- **Paper-trades every signal.** It enters at the first 15-minute candle after detection, takes 50% at TP1 and moves the stop to break-even, then exits at TP2, the stop, or a time limit. Fees, slippage and funding are included.
- **Sends to Telegram:**
  - verified signals, each with a chart, its reasons and its backtest stats
  - paper-trade fills, TP1 hits and closes
  - a watchlist of coins entering strong zones
  - high-impact news, new top-100 coins and new exchange listings
  - a **daily accuracy report** with an equity chart
- **Keeps a permanent record** on the `state` branch: `signals.csv` (every signal), `trades.csv` (every closed paper trade, never edited) and `paper.json` (open positions and balances).

> No tool makes every trade a winner. The paper-trading record shows how this one actually performs, so you can judge it on evidence. Not financial advice. The scanner never places real trades and needs no exchange API keys.

---

## Setup (about 10 minutes)

### 1. Create a Telegram bot
1. In Telegram, open **@BotFather**, send `/newbot` and follow the prompts. Copy the **bot token**.
2. Open your new bot and send it any message (for example `hi`).
3. Get your **chat ID**. Either message **@userinfobot**, or open `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser and copy `"chat":{"id": ...}`.

### 2. Add the secrets to this repo
GitHub → this repo → **Settings → Secrets and variables → Actions → New repository secret**:

| Name | Value | Required |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | the token from BotFather | yes |
| `TELEGRAM_CHAT_ID` | your chat ID | yes |
| `ANTHROPIC_API_KEY` | lets Claude analyse news impact (otherwise keyword rules are used) | optional |
| `COINGECKO_API_KEY` | free CoinGecko demo key, for fewer rate-limit errors | optional |

Secrets stay hidden even though the repo is public.

### 3. Start it
1. Open the **Actions** tab and enable workflows if GitHub asks.
2. Open **scan → Run workflow** to start the first run by hand.
3. The first run downloads price history for 100 coins, which takes about 10–20 minutes. You'll get a "✅ crypto-ai scanner online" message saying which exchange it's using.
4. After that it runs automatically every 30 minutes. The daily report arrives around 08:11 Adelaide time.

---

## Choosing coins

In `config.yaml` under `universe`:

```yaml
top_n: 100                  # swing / long-term universe
futures_top_n: 30           # futures universe
futures_focus: [BTC, ETH, SOL]
futures_focus_only: false   # set true for futures signals on BTC, ETH and SOL only
```

## Reading the results

Each trade signal arrives as **one chart photo** with a short card under it, and the full reasoning as a reply:
- **Chart:**
  - the key level that triggered the trade (amber)
  - the nearest buy zones (green) and sell zones (red)
  - a risk/reward box with price tags for entry, stop, TP1 and TP2
  - the signal candle labelled with the setup name
  - earlier occurrences of the same setup on that coin (green ▲ = won, red = lost)
- **Card:** direction, pair, setup, verified or not, the entry/stop/target table with % and R, and a one-line plain-English reason. It also shows that coin's past results for this setup and the last 5 outcomes as 🟩/🟥.
- **Reply:**
  - 🧠 why take it (measured evidence)
  - ⚠️ what could go wrong
  - ⛔ invalidation
  - 📐 position size and leverage
  - 📊 backtest detail
  - 🗺 zones and 📰 news

To see the format right away, open **Actions → preview-format → Run workflow**. It sends 3 clearly labelled DEMO signals made from synthetic data.

| Telegram message | Meaning |
| --- | --- |
| 🟢 LONG / 🔴 SHORT | Verified signal: passed its own backtest gate (≥15 past trades, profit factor ≥1.3, avg ≥ +0.15R, win rate ≥45%). A paper trade is opened. |
| ▶️ / 🎯 / ✅ ❌ ➖ / ⚪ | Paper trade filled / TP1 hit / closed win, loss or break-even / cancelled because price ran away before entry |
| 👀 WATCHLIST | Price is inside a strong zone. Not an entry; wait for a signal. |
| 📰 NEWS | High-impact headline, with likely effect |
| 🆕 | New top-100 coin or new exchange listing |
| 📊 DAILY REPORT | Accuracy per account: win rate, average R, profit factor, drawdown, equity |

**Four separate paper accounts** ($10,000 virtual each, 0.5% risk per trade):
- `swing` and `futures` trade **verified** signals only. These are the accuracy numbers that matter.
- `swing_research` and `futures_research` silently paper-trade signals that **didn't** pass the backtest gate. That measures whether the gate itself adds value.

Risk limits per account: 6 open positions, 2% total open risk, 2% daily loss, a 24-hour pause after 4 losses in a row, and a freeze at 15% drawdown.

**When to trust the numbers:** wait for about 30+ closed trades in an account. Before that, the win rate is mostly noise.

---

## Getting better over time (research, exit plans, shadow accounts)

The tool is built to improve **on evidence, not hunches**:

- **No chasing:** if price has already moved more than 0.3R past the signal price by the time a paper trade would fill, the trade is skipped. This applies the same way in backtests and paper trading.
- **Exit plans** (`config.yaml → exits.profiles`):

  | Plan | What it does |
  | --- | --- |
  | `current` | 50% off at 1R, stop moved to entry, the rest at the next zone or 2.5R |
  | `tp2_1_5` | same, but the final target is 1.5R |
  | `late_be` | stop moves to entry only after 1.3R; final target 2R |
  | `trail` | 50% off at 1R, the rest trailed 0.8R behind the best price |
  | `single_1_2` | everything off at 1.2R |

- **Shadow paper accounts** trade every live signal under every exit plan at once. The daily futures update shows them side by side, on the same signals and the same market.
- **Weekly research** (Actions → research, every Monday morning, or run it by hand) replays years of history for all coins. It learns on the first 70% of each coin's history and judges on the held-out 30%:
  - which exit plan works best on data it never saw
  - whether the backtest filter ("verified") really beats the unfiltered signals
  - which setups and factors actually help, and whether a **learned score** ranks trades better than the hand-set one

  Results go to Telegram and to `state/research/`.
- **Validation status (20 Dec 2026): no validated edge.** An independent calendar walk-forward with an embargo found every variant negative after costs on out-of-sample data: the learned score at 55+ gave −0.25R per trade (95% CI −0.38 to −0.12), classic score plus per-coin gate −0.19R, no filter −0.17R. An earlier "+0.07R" result came from a per-coin train/test split that leaked market-wide information. That split has been replaced with a single calendar cut plus embargo. The live score is back to **classic + per-coin gate**, and while validation finds no edge, every alert is labelled **🧪 RESEARCH SIGNAL – not a trade recommendation** (or set `alerts.when_unvalidated: pause` to stop alerts entirely).
- **Weekly validation** (`engine/validate.py`, runs with the research) reports PASS / FAIL for:
  - costs, with 2× and 3× stress
  - leakage (permutation test, weight stability)
  - 95% CIs, per trade and clustered by day
  - bull / bear / sideways / high-volatility regimes
  - walk-forward folds and an untouched forward test
  - all exit plans on identical signals
  - threshold robustness, the fallback, and losing-trade patterns

  Results are in `state/research/validation.md`.
- **Auto-suspend:** trade alerts stop if the live verified record breaks limits derived from out-of-sample results (a run of trades that bad would happen by chance less than 1% of the time), or if its 95% CI falls entirely below zero. Paper trading continues. Alerts resume only after re-validation.
- **Exit plans don't switch automatically.** When the research results *and* the shadow accounts agree, change `exits.live_profile`.
- Every trade's R is measured against the **planned** risk (signal price to stop), so a fill near the stop can't inflate the results.

## Data sources and GitHub's US location

GitHub's runners are in the US, where some exchange APIs are blocked. The scanner tries exchanges in the order set in `config.yaml` and uses the first that works:

- **spot:** Binance's market-data host → OKX → KuCoin → Kraken
- **futures:** Binance USD-M → Bybit → OKX → Kraken Futures

The "online" message tells you which one was picked. If it falls back to Kraken, backtests are shorter, because Kraken only serves about 720 candles per timeframe.

**Best option for full data:** run it on your own PC or a cheap VPS in Asia or Australia as a [self-hosted runner](https://docs.github.com/en/actions/hosting-your-own-runners). Add the runner in Settings → Actions → Runners, then change `runs-on: ubuntu-latest` to `runs-on: self-hosted` in `.github/workflows/scan.yml`.

---

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
python main.py demo             # offline test on synthetic data
python main.py scan --only BTC ETH SOL
python main.py daily-report
python main.py zones SOL --tf 4h
python main.py backtest SOL --tf 4h --mode futures
python -m pytest -q tests       # look-ahead, random-walk and paper-trading tests
```

## How honest is the backtest?
- **No look-ahead:** a swing point only exists after its confirmation candles close. A test re-runs on cut-off history and fails if any signal changes.
- **Same code live and in backtest:** one detection function serves both.
- **Conservative fills:** entries happen at the next open. If a candle touches both the stop and the target, the stop is assumed first.
- **Tested on random prices:** every setup loses roughly its trading costs, which is what should happen with no real edge.

## Files
```
main.py                    CLI (scan, daily-report, zones, backtest, demo, run)
config.yaml                every setting: universe, exchanges, setups, risk, paper limits, gate
engine/data.py             exchange fallback chain + candle cache
engine/universe.py         top-100 universe, symbol mapping, new listings
engine/zones.py            swing points, zones, market structure
engine/signals.py          setup detection, confluence score, stop/targets (no look-ahead)
engine/backtest.py         trade simulation + statistics in R
engine/paper.py            paper-trading accounts, fills, limits
engine/report.py           daily accuracy report + equity chart
engine/news.py             news impact (rules or Claude)
engine/scanner.py          orchestration
engine/charts.py, alerts.py, storage.py, indicators.py
.github/workflows/         scan (every 30 min), daily-report, tests
```

The full platform design and roadmap (two engines, ICT/SMC strategy library, walk-forward validation, dashboard) is in the separate design document. This repo is the working foundation it builds on.
