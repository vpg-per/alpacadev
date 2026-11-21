import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from time import gmtime, strftime
from zoneinfo import ZoneInfo
import os
import io

class AlertManager:
    def __init__(self):
        
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        
        self._message = []
        self.token = os.getenv("TELE_TOKEN")
        self.chat_id = os.getenv("TELE_CHAT_ID")

    def send_chart_alert(self, s_message):
        """Send a text message. Raises RuntimeError if it was not delivered, so
        the caller can retry on the next run. The text is posted as form data
        (URL-safe: '+', '&', '#', unicode are fine). The bot token is never put
        in an error message."""
        if not self.token or not self.chat_id:
            raise RuntimeError("Missing TELE_TOKEN / TELE_CHAT_ID.")
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        data = {"chat_id": self.chat_id, "text": str(s_message)[:4096]}   # Telegram max 4096 chars
        try:
            resp = requests.post(url, data=data, timeout=20)
        except requests.RequestException as e:
            raise RuntimeError(f"Telegram request failed ({type(e).__name__})") from None
        try:
            result = resp.json()
        except ValueError:
            result = {}
        if not resp.ok or not result.get("ok"):
            raise RuntimeError(f"Telegram rejected the message (HTTP {resp.status_code}): "
                               f"{result.get('description', 'no details')}")
        return result
    
    def send_photo_alert(self, image_buffer: io.BytesIO,filename:     str = "sp.png", set_title = ""):
        image_buffer.seek(0)
        data  = {"chat_id": self.chat_id, "caption": set_title, "parse_mode": "HTML"}
        files = {"photo": (filename, image_buffer, "image/png")}        
        
        url = f"https://api.telegram.org/bot{self.token}/sendPhoto"
        resp = requests.post(url, data=data, files=files, timeout=20)
        resp.raise_for_status()
        result = resp.json()
        if result.get("ok"):
            print(f"[Telegram] ✓ Photo sent successfully " )        
        return 

    def get_message(self):
        return self._message
    
    def set_message(self, new_message):
        self._message = new_message


