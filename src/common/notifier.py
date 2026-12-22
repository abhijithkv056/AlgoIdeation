"""Telegram notification client with graceful local-run fallback."""

from __future__ import annotations

import logging

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None


class TelegramNotifier:
    """Send operational and trade alerts to Telegram, or log locally if unconfigured."""

    def __init__(self, bot_token: str = "", chat_id: str = "", logger: logging.Logger | None = None) -> None:
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self.logger = logger or logging.getLogger(__name__)
        self.enabled = bool(self.bot_token and self.chat_id and requests is not None)

    def send(self, message: str) -> bool:
        """Send a message. Returns True if delivered via Telegram, False if logged locally."""
        if not self.enabled:
            self.logger.info("[ALERT-LOCAL] %s", message)
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        try:
            resp = requests.post(
                url,
                json={"chat_id": self.chat_id, "text": message, "parse_mode": "Markdown"},
                timeout=5,
            )
            resp.raise_for_status()
            return True
        except Exception as exc:
            self.logger.warning("Failed to send Telegram alert: %s | msg=%s", exc, message)
            return False
