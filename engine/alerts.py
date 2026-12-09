"""Alert delivery: console (GitHub Actions log) + Telegram (text and chart image), rate-limited."""
import time

import requests


class Alerter:
    def __init__(self, cfg):
        self.console = cfg["alerts"].get("console", True)
        self.token = cfg["secrets"]["telegram_token"]
        self.chat = cfg["secrets"]["telegram_chat"]
        self.tg = bool(cfg["alerts"].get("telegram", True) and self.token and self.chat)
        self._last = 0.0
        if cfg["alerts"].get("telegram", True) and not self.tg:
            print("[alerts] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set - console only")

    def _post(self, method, **kw):
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        for _ in range(3):
            wait = 1.1 - (time.time() - self._last)          # stay under Telegram's per-chat limit
            if wait > 0:
                time.sleep(wait)
            r = requests.post(url, timeout=30, **kw)
            self._last = time.time()
            if r.status_code == 429:
                time.sleep(int(r.json().get("parameters", {}).get("retry_after", 5)) + 1)
                continue
            if not r.ok:
                print(f"[alerts] Telegram {method} failed: {r.status_code} {r.text[:200]}")
            return r
        return None

    def send(self, text, image=None):
        if self.console:
            print("\n" + "=" * 70 + "\n" + text + (f"\n[chart] {image}" if image else "") + "\n" + "=" * 70)
        if not self.tg:
            return
        try:
            if image:
                with open(image, "rb") as f:
                    self._post("sendPhoto", data={"chat_id": self.chat}, files={"photo": f})
            for chunk in [text[i:i + 3900] for i in range(0, len(text), 3900)]:
                self._post("sendMessage", data={"chat_id": self.chat, "text": chunk,
                                                "disable_web_page_preview": True})
        except Exception as e:
            print(f"[alerts] Telegram error: {type(e).__name__}")   # never print the token
