"""News scanner: RSS headlines -> affected coins, event type, direction, impact (1-5) and an
explanation of the likely market effect. Uses Claude for the analysis when ANTHROPIC_API_KEY
is set, otherwise a rule-based classifier.

News is context, not a backtested edge: it adjusts the confluence score of live signals and
raises warnings, but it is never part of the historical win-rate numbers."""
import calendar
import hashlib
import json
import re
import time
from dataclasses import dataclass, field

import requests

try:
    import feedparser
except ImportError:
    feedparser = None


@dataclass
class NewsItem:
    title: str
    url: str
    source: str
    published: float
    summary: str = ""
    coins: list = field(default_factory=list)
    market_wide: bool = False
    event: str = "general"
    direction: str = "neutral"     # bullish / bearish / neutral / volatile
    impact: int = 1                # 1-5
    explanation: str = ""

    @property
    def key(self):
        return hashlib.sha1(self.url.encode()).hexdigest()[:16]


# (event, keyword regexes, direction, impact, market_wide, explanation)
RULES = [
    ("hack", r"\b(hack(ed)?|exploit(ed)?|drain(ed)?|breach|stolen|attacker|rug ?pull)\b", "bearish", 4, False,
     "Security incidents usually cause immediate selling in the affected token, possible exchange deposit freezes, "
     "and contagion into tokens of the same ecosystem or protocol."),
    ("depeg", r"\bde-?peg", "bearish", 5, True,
     "A stablecoin losing its peg drains liquidity and confidence across the whole market; expect high volatility and liquidations."),
    ("delisting", r"\bdelist", "bearish", 4, False,
     "Delisting cuts liquidity and access; price typically falls into the delisting date."),
    ("etf_negative", r"\betf\b.*\b(reject|delay|outflow)|\b(reject|delay|outflow)s?\b.*\betf\b", "bearish", 3, True,
     "ETF delays/outflows reduce expected institutional demand; usually weighs on BTC/ETH and drags alts."),
    ("etf_positive", r"\betf\b.*\b(approv|launch|inflow|record)|\b(approv|inflow)\w*\b.*\betf\b", "bullish", 4, True,
     "ETF approvals/inflows signal fresh institutional demand; historically supportive for BTC/ETH first, then large caps."),
    ("regulation_negative", r"\b(sues|lawsuit|charged|indict|crackdown|ban(s|ned)?|enforcement|subpoena|wells notice)\b", "bearish", 3, False,
     "Regulatory action creates legal and listing risk; the named token often underperforms until it is resolved."),
    ("regulation_positive", r"\b(dismiss(ed|es)?|settle(s|d|ment)?|regulatory clarity|legal win|bill pass|approved by)\b", "bullish", 3, False,
     "Removal of legal overhang tends to trigger relief rallies, often sharp for the named token."),
    ("listing", r"\b(will list|to list|lists|listing|launchpool|adds support for|now available on)\b", "bullish", 3, False,
     "Major-exchange listings bring liquidity and a short-term pump, frequently followed by a 'sell-the-news' retrace."),
    ("unlock", r"\b(token unlock|unlocks?|vesting)\b", "bearish", 3, False,
     "Token unlocks add new supply; price often drifts down into the unlock as early holders may sell."),
    ("macro", r"\b(fed|fomc|powell|interest rates?|rate (cut|hike)|cpi|inflation|jobs report|nonfarm|tariff|recession)\b", "volatile", 3, True,
     "Macro data and central-bank decisions move risk assets together; crypto tends to follow equities/liquidity. "
     "Expect volatility around the release; rate cuts and soft inflation are risk-on, hikes and hot inflation risk-off."),
    ("treasury_buy", r"\b(buys|bought|acquires|adds)\b.*\b(bitcoin|btc|eth|ether|sol)\b|\btreasury\b", "bullish", 3, False,
     "Corporate/treasury buying is direct spot demand and a sentiment boost for the asset."),
    ("liquidations", r"\b(liquidat\w+|sell-?off|crash|plunge|dump)\b", "bearish", 3, True,
     "Large liquidations show leveraged positioning being flushed; often marks short-term volatility and, after the flush, potential bounces."),
    ("upgrade", r"\b(mainnet|upgrade|hard fork|partnership|integrat\w+|launch(es|ed)?)\b", "bullish", 2, False,
     "Upgrades and partnerships are mildly positive; impact is usually small unless the partner is very large."),
    ("rally", r"\b(surge|rall(y|ies)|soar|all-time high|ath|breaks? above)\b", "bullish", 2, False,
     "Momentum headlines confirm what price already did - useful context, rarely a fresh edge on their own."),
]
COMMON_WORDS = {"THE", "FOR", "AND", "ONE", "NEW", "NOW", "ALL", "TOP", "BIG", "CAN", "GAS", "ANY", "OUT", "WIN", "KEY",
                "ETF", "SEC", "CEO", "USA", "USD", "API", "AI", "DAO", "NFT", "IPO", "FED", "CPI", "GDP", "JUST", "WELL",
                "MOVE", "SAFE", "TRUMP", "WORLD", "HOME", "SUN", "BEAM", "FLOW", "CORE", "MAGIC", "PEOPLE", "ACT"}


def _parse_feed(url):
    if feedparser is None:
        return []
    try:
        fp = feedparser.parse(url)
    except Exception:
        return []
    items = []
    src = fp.feed.get("title", url) if hasattr(fp, "feed") else url
    for e in fp.entries:
        t = e.get("published_parsed") or e.get("updated_parsed")
        ts = calendar.timegm(t) if t else time.time()
        summ = re.sub("<[^>]+>", "", e.get("summary", ""))[:400]
        items.append(NewsItem(title=e.get("title", ""), url=e.get("link", ""), source=src, published=ts, summary=summ))
    return items


def match_coins(text, universe):
    found = []
    for c in universe:
        s, name = c["symbol"], c["name"]
        if len(name) >= 4 and re.search(rf"\b{re.escape(name)}\b", text, re.I):
            found.append(s); continue
        if re.search(rf"(\${re.escape(s)}\b|\({re.escape(s)}\))", text):
            found.append(s); continue
        if len(s) >= 3 and s not in COMMON_WORDS and re.search(rf"\b{re.escape(s)}\b", text):
            found.append(s)
    return found


def classify_rules(item, universe):
    text = f"{item.title}. {item.summary}"
    item.coins = match_coins(text, universe)
    for ev, rx, d, imp, mw, expl in RULES:
        if re.search(rx, text, re.I):
            item.event, item.direction, item.impact, item.explanation = ev, d, imp, expl
            item.market_wide = mw or not item.coins
            if ev == "macro":
                if re.search(r"rate cut|cuts rates|cooler|softer|eases", text, re.I):
                    item.direction = "bullish"
                elif re.search(r"rate hike|hikes|hotter|sticky inflation|higher for longer", text, re.I):
                    item.direction = "bearish"
            if set(item.coins) & {"BTC", "ETH"} and item.impact < 5:
                item.impact += 1; item.market_wide = True
            return item
    item.market_wide = not item.coins
    item.explanation = "No clear catalyst type detected; informational."
    return item


def classify_llm(items, universe, cfg):
    key = cfg["secrets"].get("anthropic_key")
    if not key or not items:
        return False
    syms = ", ".join(c["symbol"] for c in universe)
    lines = "\n".join(f"{i}. {it.title} -- {it.summary[:200]}" for i, it in enumerate(items))
    prompt = (
        "You are a crypto market analyst. For each headline, return a JSON array with one object per headline: "
        '{"i": index, "coins": [tickers from this list only: ' + syms + '], "market_wide": bool, '
        '"event": short type, "direction": "bullish"|"bearish"|"neutral"|"volatile", "impact": 1-5, '
        '"explanation": 1-2 sentences on how this is likely to affect the coin(s) and the wider market, '
        "including second-order effects (e.g. sell-the-news, contagion, liquidity)}. "
        "Be measured: most news is impact 1-2. Output only the JSON array.\n\n" + lines)
    try:
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                          json={"model": cfg["news"]["llm_model"], "max_tokens": 4000,
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = "".join(b.get("text", "") for b in r.json().get("content", []))
        arr = json.loads(text[text.find("["): text.rfind("]") + 1])
    except Exception as e:
        print(f"[news] LLM analysis failed, using rules: {e}")
        return False
    for o in arr:
        try:
            it = items[int(o["i"])]
        except (KeyError, IndexError, ValueError):
            continue
        it.coins = [s for s in o.get("coins", []) if isinstance(s, str)]
        it.market_wide = bool(o.get("market_wide"))
        it.event = o.get("event", it.event)
        it.direction = o.get("direction", it.direction)
        it.impact = int(o.get("impact", it.impact))
        it.explanation = o.get("explanation", it.explanation)
    return True


def fetch_news(cfg, universe):
    ncfg = cfg["news"]
    if not ncfg.get("enabled"):
        return []
    cutoff = time.time() - ncfg["lookback_hours"] * 3600
    items, seen = [], set()
    for url in ncfg["rss_feeds"]:
        for it in _parse_feed(url):
            if it.published >= cutoff and it.url not in seen:
                seen.add(it.url)
                items.append(it)
    items.sort(key=lambda x: -x.published)
    items = items[:60]
    for it in items:
        classify_rules(it, universe)
    use = ncfg.get("use_llm", "auto")
    if use is True or (use == "auto" and cfg["secrets"].get("anthropic_key")):
        classify_llm(items, universe, cfg)
    return items


def news_for(symbol, items):
    return [n for n in items if symbol in n.coins or (n.market_wide and n.impact >= 3)]


def news_adjust(direction, items):
    """Score adjustment + warnings for a live signal from relevant news."""
    adj, notes = 0, []
    for n in items:
        if n.direction in ("bullish", "bearish") and n.impact >= 3:
            agrees = (n.direction == "bullish") == (direction == "long")
            adj += 5 if agrees else -15
            notes.append(("supports" if agrees else "CONFLICTS WITH") + f" the trade: {n.title}")
        elif n.direction == "volatile" and n.impact >= 3:
            notes.append(f"High-volatility event - consider smaller size: {n.title}")
    return max(-30, min(10, adj)), notes
