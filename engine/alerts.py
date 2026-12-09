"""Alert delivery: console (GitHub Actions log) + Telegram, rate-limited.

A trade signal is sent as ONE photo (the annotated chart) with a short card as its caption,
followed by the full reasoning as a reply to that photo, so the two stay together in the chat."""
import re
import time

import requests

TAG = re.compile(r"<[^>]+>")


def strip_html(s):
    return TAG.sub("", s).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


class Alerter:
    def __init__(self, cfg):
        self.console = cfg["alerts"].get("console", True)
        self.token = cfg["secrets"]["telegram_token"]
        self.chat = cfg["secrets"]["telegram_chat"]
        self.tg = bool(cfg["alerts"].get("telegram", True) and self.token and self.chat)
        self._last = 0.0
        if cfg["alerts"].get("telegram", True) and not self.tg:
            print("[alerts] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set - console only")
        elif self.tg:
            from .config import token_check
            chat_ok = self.chat.lstrip("-").isdigit()
            print(f"[alerts] Telegram token: {token_check(self.token)} · chat id: {'format OK' if chat_ok else 'format looks wrong'}")
            self._checked = False

    def _post(self, method, data, files=None):
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        for _ in range(4):
            wait = 1.1 - (time.time() - self._last)          # stay under Telegram's per-chat limit
            if wait > 0:
                time.sleep(wait)
            if files:
                for f in files.values():
                    f.seek(0)
            try:
                r = requests.post(url, data=data, files=files, timeout=30)
            except requests.RequestException as e:          # network blip: wait and retry
                print(f"[alerts] Telegram {method}: {type(e).__name__}, retrying")
                self._last = time.time()
                time.sleep(3)
                continue
            self._last = time.time()
            if r.status_code == 429:
                time.sleep(int(r.json().get("parameters", {}).get("retry_after", 5)) + 1)
                continue
            if r.status_code == 400 and data.get("parse_mode"):     # formatting problem -> send as plain text
                data = dict(data)
                data.pop("parse_mode")
                for k in ("text", "caption"):
                    if k in data:
                        data[k] = strip_html(data[k])
                continue
            if not r.ok:
                hint = {404: "Telegram does not recognise the bot token - re-copy it from @BotFather into the TELEGRAM_BOT_TOKEN secret",
                        401: "bot token rejected - revoked? get a fresh one from @BotFather",
                        403: "the bot is blocked or you never pressed Start in the bot's chat",
                        400: "check TELEGRAM_CHAT_ID (your numeric id) and that you pressed Start in the bot's chat"}.get(r.status_code, "")
                print(f"[alerts] Telegram {method} failed: {r.status_code} {r.text[:160]}" + (f" -> {hint}" if hint else ""))
            return r
        return None

    def send(self, text, image=None, caption=None, html=False):
        """text: message (or the reply under the photo when image is given). caption: card on the photo."""
        if self.console:
            body = (strip_html(caption) + "\n" + "-" * 40 + "\n" if caption else "") + (strip_html(text) if html else text)
            print("\n" + "=" * 70 + "\n" + body + (f"\n[chart] {image}" if image else "") + "\n" + "=" * 70)
        if not self.tg:
            return
        pm = {"parse_mode": "HTML"} if html else {}
        try:
            reply_to = None
            if image:
                with open(image, "rb") as f:
                    data = {"chat_id": self.chat, **pm}
                    if caption:
                        data["caption"] = caption[:1024]
                    r = self._post("sendPhoto", data, files={"photo": f})
                if r is not None and r.ok:
                    reply_to = r.json().get("result", {}).get("message_id")
            if text:
                for chunk in [text[i:i + 3900] for i in range(0, len(text), 3900)]:
                    data = {"chat_id": self.chat, "text": chunk, "disable_web_page_preview": True, **pm}
                    if reply_to:
                        data["reply_to_message_id"] = reply_to
                    self._post("sendMessage", data)
                    reply_to = None
        except Exception as e:
            print(f"[alerts] Telegram error: {type(e).__name__}")   # never print the token
