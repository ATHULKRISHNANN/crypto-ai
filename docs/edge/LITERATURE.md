# Literature and exchange documentation behind the v2 hypotheses

Each entry gives the source, the economic rationale, the data it needs, its known weaknesses, the costs to expect, and how we tested it. Academic results are **not** assumed to carry over: most were estimated on earlier samples, broader coin sets, and without perpetual-futures costs.

## 1. Time-series momentum (B1, B2)
- **Sources:**
  - Liu & Tsyvinski, "Risks and Returns of Cryptocurrency", *Review of Financial Studies* 34(6), 2021, pp. 2689–2727 (BTC, XRP, ETH). They report a strong time-series momentum effect, and attention proxies forecasting returns.
  - Moskowitz, Ooi & Pedersen, "Time Series Momentum", *Journal of Financial Economics* 104(2), 2012: the original multi-asset evidence.
- **Rationale:** under-reaction, then trend-chasing by leveraged retail demand. That is the same force Schmeling et al. link to the crypto carry.
- **Data:** daily prices. Available from 2019 here, including delisted pairs.
- **Weaknesses:** the published samples end around 2018–2019. The effect may be mostly market beta, since crypto mostly rose. And it is a crowded trade.
- **Expected costs:** low. Weekly rebalancing gave turnover of about 4–8% a day. Funding on long perp exposure is the larger cost, at about 4–5% a year.
- **Our test:** PROTOCOL_v2 B1/B2, with alpha against BTC as an explicit gate.

## 2. Cross-sectional momentum, size and market factors (B3)
- **Source:** Liu, Tsyvinski & Wu, "Common Risk Factors in Cryptocurrency", *Journal of Finance* 77(2), 2022, pp. 1133–1177. A three-factor model (market, size, momentum) captures the cross-section of returns. Long-short quintile strategies on 1–4-week momentum earned large weekly excess returns in 2014–2018.
- **Rationale:** investor attention and slow diffusion of information across coins.
- **Data:** daily prices and liquidity for a broad cross-section.
- **Weaknesses:** the paper's universe includes thousands of small coins. We restrict to the 20 most liquid (point-in-time), which should shrink the effect. Shorting small coins was costly or impossible for much of their sample.
- **Expected costs:** turnover of about 10% a day weekly, roughly 5% a year in fees and slippage on perps.
- **Our test:** B3, market-neutral top 5 vs bottom 5.

## 3. Futures basis and funding carry (C1, C2)
- **Sources:**
  - Schmeling, Schrimpf & Todorov, "Crypto Carry", BIS Working Paper 1087 (2023, revised 2025); published in *Management Science*. For BTC and ETH, the futures–spot basis averaged above 10% a year. It is driven by a volatile convenience yield: leveraged demand from trend-chasing small investors, and scarce arbitrage capital, because cash-and-carry is exposed to margin spikes and liquidations in drawdowns. High carry also helps predict crashes.
  - He, Manela, Ross & von Wachter, "Fundamentals of Perpetual Futures" (arXiv 2212.06888). Perpetuals need not converge to spot. Funding paid by longs to shorts is proportional to the perp–spot gap. Deviations in crypto are large and comove across coins. They derive no-arbitrage bounds with trading costs, and a strategy that exploits deviations from them.
  - Binance fee and funding documentation: USDⓈ-M VIP0 maker 0.02% / taker 0.05%, and when funding is positive, longs pay shorts.
- **Rationale:** the carry trader earns a risk premium for providing leverage, and bears crash and margin risk.
- **Data:** funding (Binance archive, 2019-09+ for BTC), perp klines and premium index (2020-01+), spot klines.
- **Weaknesses:**
  - The premium may have shrunk as arbitrage capital grew (ETFs, basis funds).
  - The return is short-volatility-like: small steady gains, rare large losses.
  - It needs collateral on two venues or accounts. Exchange counterparty risk is real (FTX).
  - Liquidation risk on the short perp leg during spikes.
- **Expected costs:** four legs per round trip (spot 0.10% plus perp 0.05%, plus slippage, each way), about 0.3% or more per full rotation.
- **Our test:** C1 (spot long + perp short on the highest-funding coins) and C2 (cross-sectional premium, perp-only).

## 4. Order flow and open interest (C3, C4)
- **Sources:**
  - Makarov & Schoar, "Trading and Arbitrage in Cryptocurrency Markets", *Journal of Financial Economics* 135(2), 2020, pp. 293–319. A common component of signed volume across exchanges explains about 80% of bitcoin returns. That is a **contemporaneous** relation, not evidence of predictability.
  - Recent microstructure papers (e.g. arXiv 2602.00776, Bieganowski) find order-flow imbalance predicts returns only at very short horizons, from tick-level book data.
- **Rationale:** aggressive (taker) buying reveals demand, and rising OI with rising price signals new leveraged longs.
- **Data:** taker-buy volume in Binance klines (2019+). OI from Binance metrics (2020-09+).
- **Weaknesses:** the documented predictability lives at seconds-to-minutes horizons, where our costs dominate. Daily aggregates are likely too slow.
- **Our test:** C3 (OI × price sign) and C4 (taker imbalance), both daily.

## 5. Arbitrage across exchanges and pairs
Makarov & Schoar document large cross-exchange deviations, mostly **across countries**, linked to capital controls. These aren't reachable with a single offshore exchange account, so we do not test cross-exchange arbitrage. Pairs statistical arbitrage within Binance (C5) is a generic relative-value test without a specific crypto paper behind it.

## 6. Short-horizon reversal (section A)
The 1h pullback effect is a short-term reversal. Microstructure work attributes much of this to liquidity provision: prices give way to absorb aggressive flow, then recover (see the cited taker-imbalance literature). That means the profit belongs to whoever *provides* liquidity, i.e. limit orders that face adverse selection. That is why A6 tests execution explicitly. Our own delay test agrees: entering one bar later halves the gross effect.

## Not available, so not tested
- Liquidation history: Binance's archive has no liquidationSnapshot files.
- Full order-book history: depth files only exist from 2023, and spread files only for May 2023 to March 2024.
- Attention proxies such as Google Trends: no reproducible point-in-time source in this pipeline.
