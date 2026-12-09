import os
import re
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


TOKEN_RE = re.compile(r"\d{6,12}:[A-Za-z0-9_-]{30,40}")


def _clean_token(raw):
    """Pull a valid Telegram bot token out of whatever was pasted (spaces, quotes, 'bot' prefix, labels)."""
    m = TOKEN_RE.search(raw or "")
    return m.group(0) if m else (raw or "").strip()


def token_check(tok):
    """Describe the token's shape without revealing it."""
    if not tok:
        return "missing"
    return "format OK" if TOKEN_RE.fullmatch(tok) else f"format looks wrong (length {len(tok)}, expected digits:35 characters)"


def load_config(path=None):
    if load_dotenv:
        load_dotenv(ROOT / ".env")
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for d in (DATA_DIR, CACHE_DIR, CHART_DIR, STATE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    cfg["secrets"] = {
        "telegram_token": _clean_token(os.getenv("TELEGRAM_BOT_TOKEN", "")),
        "telegram_chat": os.getenv("TELEGRAM_CHAT_ID", "").strip().strip('"\''),
        "anthropic_key": os.getenv("ANTHROPIC_API_KEY", ""),
        "coingecko_key": os.getenv("COINGECKO_API_KEY", ""),
    }
    cfg["ci"] = os.getenv("GITHUB_ACTIONS") == "true"
    return cfg


TF_HOURS = {"1m": 1 / 60, "5m": 5 / 60, "15m": 0.25, "30m": 0.5, "1h": 1, "2h": 2,
            "4h": 4, "6h": 6, "8h": 8, "12h": 12, "1d": 24, "3d": 72, "1w": 168}
