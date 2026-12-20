"""Plain-text, append-friendly state so the record is readable and auditable on GitHub.

state/
  kv.json          small key/value state (universe cache, last processed bars, sent-alert keys)
  signals.csv      every signal ever sent or paper-traded (append-only)
  trades.csv       every closed paper trade (append-only, never edited)
  paper.json       open paper positions and account balances
"""
import csv
import json
import os
import time

from .config import STATE_DIR

SIGNAL_COLS = ["id", "created_utc", "bar_time", "symbol", "data_symbol", "exchange", "tf", "mode", "setup",
               "direction", "price", "stop", "tp1", "tp2", "score", "verified", "bt_n", "bt_win_rate",
               "bt_pf", "bt_avg_r", "sent_to_telegram", "score_classic", "score_learned", "features",
               "paper_account", "paper_id", "paper_status", "paper_reason", "detect_delay_min"]
TRADE_COLS = ["id", "signal_id", "symbol", "tf", "mode", "setup", "direction", "verified", "signal_bar",
              "entry_time", "entry", "stop", "tp1", "tp2", "exit_time", "exit_reason", "r", "pnl_usd",
              "risk_usd", "equity_after", "bars", "mfe_r", "mae_r", "profile"]


def _atomic_write(path, text):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


class Store:
    def __init__(self, root=STATE_DIR):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.kv_path = root / "kv.json"
        self.kv = json.loads(self.kv_path.read_text()) if self.kv_path.exists() else {}
        self.kv.setdefault("sent", {})
        self.kv.setdefault("last_bar", {})

    # ---------- key/value
    def kv_get(self, k, default=None):
        return self.kv.get(k, default)

    def kv_set(self, k, v):
        self.kv[k] = v

    def once(self, key) -> bool:
        """True the first time a key is seen (so each alert is sent once)."""
        if key in self.kv["sent"]:
            return False
        self.kv["sent"][key] = time.time()
        return True

    def save(self):
        cutoff = time.time() - 45 * 86400          # forget dedupe keys after 45 days
        self.kv["sent"] = {k: t for k, t in self.kv["sent"].items() if t >= cutoff}
        _atomic_write(self.kv_path, json.dumps(self.kv, indent=1, sort_keys=True, default=str))

    # ---------- append-only CSVs
    def _append(self, name, cols, row):
        path = self.root / name
        new = not path.exists()
        if not new:
            with open(path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header and header != cols and set(header) <= set(cols):
                # new columns were added in a code update: rewrite the header, keep every row as it was
                old = self._read(name)
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(old)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def _read(self, name):
        path = self.root / name
        if not path.exists():
            return []
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def add_signal(self, row):
        self._append("signals.csv", SIGNAL_COLS, row)

    def add_trade(self, row):
        self._append("trades.csv", TRADE_COLS, row)

    def signals(self):
        return self._read("signals.csv")

    def trades(self):
        return self._read("trades.csv")

    # ---------- paper book
    def load_paper(self, defaults):
        path = self.root / "paper.json"
        if path.exists():
            book = json.loads(path.read_text())
        else:
            book = {"accounts": {}, "positions": [], "next_id": 1}
        for mode, eq in defaults.items():
            book["accounts"].setdefault(mode, {"equity": eq, "start": eq, "peak": eq, "day": "", "day_start": eq,
                                               "consec_losses": 0, "paused_until": 0})
        return book

    def save_paper(self, book):
        _atomic_write(self.root / "paper.json", json.dumps(book, indent=1, default=str))
