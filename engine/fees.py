"""Exchange fee schedules for research cost modelling (retail tiers only).

Every rate below was read from the exchange's published fee page or announcement on 2026-12-20 (source
recorded per entry). VIP / market-maker tiers are deliberately absent: research may not assume pricing
privileges the account does not have. Fees are fractions (0.0005 = 0.05%) of notional per fill.
"""
SCHEDULES = {
    "binance_usdtm_regular": {"maker": 0.0002, "taker": 0.0005, "promotional": False,
                              "source": "binance.com/support/faq/360033544231 (regular user maker 0.02%, taker 0.05%)"},
    "binance_usdtm_bnb": {"maker": 0.00018, "taker": 0.00045, "promotional": False,
                          "source": "same page: 10% discount when fees are paid in BNB from the USD-M futures wallet"},
    "binance_usdcm_promo": {"maker": 0.0, "taker": 0.0004, "promotional": True,
                            "source": "Binance announcement: limited-time fee discount for USDC-margined perpetuals (regular user 0.00% / 0.04%)"},
    "bybit_vip0": {"maker": 0.0002, "taker": 0.00055, "promotional": False,
                   "source": "bybit.com Trading Fee Structure, VIP 0 perpetual & futures"},
    "okx_regular": {"maker": 0.0002, "taker": 0.0005, "promotional": False,
                    "source": "OKX regular-user perpetual swap schedule (0.02% / 0.05%)"},
    "hyperliquid_tier0": {"maker": 0.00015, "taker": 0.00045, "promotional": False,
                          "source": "hyperliquid.gitbook.io trading/fees, tier 0 (< $5M 14-day volume)"},
}
SPOT = {"binance_spot_regular": {"maker": 0.001, "taker": 0.001, "source": "Binance spot regular 0.10%"}}
BEST_NON_PROMO = "hyperliquid_tier0"


def get(name):
    if name not in SCHEDULES:
        raise KeyError(f"unknown fee schedule {name}; VIP/market-maker tiers are not allowed in research")
    return SCHEDULES[name]


def round_trip(name, entry="taker", exit="taker"):
    s = get(name)
    return s[entry] + s[exit]
