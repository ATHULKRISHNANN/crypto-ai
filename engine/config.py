import os
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # optional
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))          # disposable: price cache, charts
CACHE_DIR = DATA_DIR / "cache"
CHART_DIR = DATA_DIR / "charts"
STATE_DIR = Path(os.getenv("STATE_DIR", ROOT / "state"))       # permanent: signals, paper trades (state branch in CI)


def load_config(path=None):
    if load_dotenv:
        load_dotenv(ROOT / ".env")
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for d in (DATA_DIR, CACHE_DIR, CHART_DIR, STATE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    cfg["secrets"] = {
        "telegram_token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
        "telegram_chat": os.getenv("TELEGRAM_CHAT_ID", ""),
        "anthropic_key": os.getenv("ANTHROPIC_API_KEY", ""),
        "coingecko_key": os.getenv("COINGECKO_API_KEY", ""),
    }
    cfg["ci"] = os.getenv("GITHUB_ACTIONS") == "true"
    return cfg


TF_HOURS = {"1m": 1 / 60, "5m": 5 / 60, "15m": 0.25, "30m": 0.5, "1h": 1, "2h": 2,
            "4h": 4, "6h": 6, "8h": 8, "12h": 12, "1d": 24, "3d": 72, "1w": 168}
