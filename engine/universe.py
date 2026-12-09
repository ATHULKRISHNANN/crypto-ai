"""Top-N coins by market cap (CoinGecko), mapped to the symbols of whichever exchanges are in use."""
import time

import requests

CG_URL = "https://api.coingecko.com/api/v3/coins/markets"
NON_COIN_WORDS = ("wrapped", "staked", "bridged", "liquid staking", "restaked", " usd", "tokenized",
                  "treasury", "fund", "bond", "heloc", "money market", "t-bill", "gold", "yield")


def fetch_top(cfg):
    u = cfg["universe"]
    excl = {s.upper() for s in u["exclude_symbols"]}
    headers = {"accept": "application/json"}
    if cfg["secrets"].get("coingecko_key"):
        headers["x-cg-demo-api-key"] = cfg["secrets"]["coingecko_key"]
    coins = []
    for page in (1, 2):
        for attempt in range(3):
            r = requests.get(CG_URL, params={"vs_currency": "usd", "order": "market_cap_desc",
                                             "per_page": 250, "page": page}, headers=headers, timeout=30)
            if r.status_code == 429:
                time.sleep(20 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        for c in r.json():
            sym = c["symbol"].upper()
            name = c["name"]
            if sym in excl or any(w in name.lower() for w in NON_COIN_WORDS):
                continue
            coins.append({"id": c["id"], "symbol": sym, "name": name,
                          "rank": c.get("market_cap_rank"), "mcap": c.get("market_cap")})
            if len(coins) >= int(u["top_n"] * 1.4):      # extra, so coins no exchange lists can be replaced
                return coins
        time.sleep(3)
    return coins


def map_markets(coins, md):
    """Each coin gets the first spot source that lists it (primary exchange first, then backups),
    plus a perpetual contract on the futures exchange if one exists."""
    fut_mk, fq = md.markets("futures"), md.fut_quote
    srcs = [(k, md.markets(k), md.quote(k)) for k in md.spot_sources()]
    out = []
    for c in coins:
        s = c["symbol"]
        spot, spot_src = None, None
        for key, mk, q in srcs:
            sym = f"{s}/{q}"
            if sym in mk and mk[sym].get("active", True) is not False:
                spot, spot_src = sym, key
                break
        fut, mult = None, 1
        if fq:
            for pre, m in (("", 1), ("1000", 1000), ("1000000", 1000000)):
                k = f"{pre}{s}/{fq}:{fq}"
                if k in fut_mk and fut_mk[k].get("active", True) is not False:
                    fut, mult = k, m
                    break
        if spot or fut:
            out.append({**c, "spot": spot, "spot_src": spot_src, "futures": fut, "fut_mult": mult})
    return out


def load_universe(cfg, md, store):
    """Returns (universe, new_entries). The CoinGecko list is cached for refresh_hours;
    the exchange mapping is redone every run (exchanges may differ between runs)."""
    cached = store.kv_get("cg_top")
    ts = float(store.kv_get("cg_top_ts") or 0)
    new = []
    want = int(cfg["universe"]["top_n"] * 1.4)
    if cached and len(cached) < want * 0.9:          # cached list made under older, smaller settings
        cached_ok = False
    else:
        cached_ok = bool(cached)
    if cached_ok and (time.time() - ts) < cfg["universe"]["refresh_hours"] * 3600:
        coins = cached
    else:
        try:
            coins = fetch_top(cfg)
            if cached:
                old = {c["symbol"] for c in cached}
                new = [c for c in coins if c["symbol"] not in old]
            store.kv_set("cg_top", coins)
            store.kv_set("cg_top_ts", time.time())
        except Exception as e:
            print(f"[universe] CoinGecko error: {e}")
            coins = cached or []
    excl = {x.upper() for x in cfg["universe"]["exclude_symbols"]}
    coins = [c for c in coins if c["symbol"] not in excl and not any(w in c["name"].lower() for w in NON_COIN_WORDS)]
    top_n = cfg["universe"]["top_n"]
    uni = map_markets(coins, md)[:top_n]             # the top N coins that can actually be traded
    mapped = {c["symbol"] for c in uni}
    cutoff = uni[-1]["rank"] if uni else 0
    missing = [c["symbol"] for c in coins if c["symbol"] not in mapped and (c.get("rank") or 0) <= cutoff]
    if missing:
        print(f"[universe] skipped, not listed on any reachable exchange ({len(missing)}): {', '.join(missing)}")
    new_syms = {c["symbol"] for c in new}
    return uni, [c for c in uni if c["symbol"] in new_syms]


def new_listings(md, store):
    """Markets that appeared on the exchanges in use since the last run."""
    found = []
    for which, ex_id, q in (("spot", md.spot_id, md.spot_quote), ("futures", md.fut_id, md.fut_quote)):
        mk = md.markets(which)
        if not mk or not ex_id:
            continue
        cur = sorted(k for k, v in mk.items() if v.get("quote") == q and v.get("active", True) is not False
                     and ((which == "spot" and v.get("spot")) or (which == "futures" and v.get("swap"))))
        key = f"markets_{ex_id}_{which}"
        prev = store.kv_get(key)
        if prev:
            old = set(prev)
            found += [(which, ex_id, m) for m in cur if m not in old]
        store.kv_set(key, cur)
    return found
