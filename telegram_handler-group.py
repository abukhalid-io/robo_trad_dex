"""
telegram_handler.py — Telegram Alerts via direct HTTP (no asyncio)
Fixed: 'Event loop is closed' error — replaced async library with requests.get()
"""

import logging
import requests
from datetime import datetime, timezone

from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
try:
    from config import TELEGRAM_GROUP_ID
except ImportError:
    TELEGRAM_GROUP_ID = None

logger = logging.getLogger(__name__)

TELEGRAM_API = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"


def _fmt(value, decimals=4):
    try:
        return f"{float(value):,.{decimals}f}"
    except Exception:
        return str(value)


class TelegramHandler:
    """
    Sends messages to Telegram using plain HTTP GET requests.
    No asyncio, no event loop — cannot crash with 'Event loop is closed'.
    """

    def __init__(self):
        self.enabled = (
            bool(TELEGRAM_TOKEN)
            and TELEGRAM_TOKEN != "YOUR_TELEGRAM_BOT_TOKEN"
            and bool(TELEGRAM_CHAT_ID)
            and TELEGRAM_CHAT_ID != "YOUR_TELEGRAM_CHAT_ID"
        )
        # Build list of chat targets (private + optional group)
        self.targets = []
        if self.enabled:
            self.targets.append(TELEGRAM_CHAT_ID)
            if TELEGRAM_GROUP_ID and TELEGRAM_GROUP_ID != "YOUR_GROUP_CHAT_ID":
                self.targets.append(TELEGRAM_GROUP_ID)
                logger.info(f"Telegram alerts → private + group ({TELEGRAM_GROUP_ID})")
            else:
                logger.info("Telegram alerts → private chat only")
        else:
            logger.warning("Telegram not configured — alerts disabled. Fill in config.py.")

    # ── Core send ─────────────────────────────────────────────────────────

    def _send(self, text: str):
        """Send a message to all configured Telegram targets (private + group)."""
        if not self.enabled:
            return
        for chat_id in self.targets:
            try:
                resp = requests.get(
                    TELEGRAM_API + "/sendMessage",
                    params={
                        "chat_id":    chat_id,
                        "text":       text,
                        "parse_mode": "HTML",
                    },
                    timeout=10,
                )
                data = resp.json()
                if not data.get("ok"):
                    logger.warning(f"Telegram [{chat_id}] error: {data.get('description')}")
            except requests.exceptions.ConnectionError:
                logger.warning(f"Telegram [{chat_id}]: no connection — skipped.")
            except requests.exceptions.Timeout:
                logger.warning(f"Telegram [{chat_id}]: timed out.")
            except Exception as e:
                logger.error(f"Telegram [{chat_id}] send failed: {e}")

    # ── Alert types ───────────────────────────────────────────────────────

    def send_entry(self, symbol: str, side: str, entry: float, sl: float,
                   tp_levels: list, size: float, leverage: int,
                   ml_conf: float, balance: float, ict=None):
        emoji = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
        tp_lines = "\n".join([
            f"  TP{i+1}: {_fmt(tp['price'])} ({int(tp['close_ratio']*100)}% close)"
            for i, tp in enumerate(tp_levels)
        ])

        # Build ICT section
        ict_section = ""
        if ict:
            ict_score   = ict.long_score if side == "LONG" else ict.short_score
            ict_reasons = ict.reasons_long if side == "LONG" else ict.reasons_short
            sb_tag      = " 🥈 Silver Bullet!" if ict.in_silver_bullet else ""
            kz_tag      = f" 🕐 {ict.kill_zone_name}" if ict.in_kill_zone else ""
            reason_lines = "\n".join(ict_reasons[:4])  # max 4 reasons in Telegram
            ict_section = (
                f"\n{'─'*28}\n"
                f"<b>🧠 ICT Analysis</b>{sb_tag}{kz_tag}\n"
                f"Structure : {ict.structure}\n"
                f"ICT Score : {ict_score:.0f}/100\n"
                f"{reason_lines}"
            )

        self._send(
            f"<b>⚡ NEW TRADE — {symbol}</b>\n"
            f"{'─'*28}\n"
            f"Direction : {emoji}\n"
            f"Entry     : <b>{_fmt(entry)}</b> USDT\n"
            f"Size      : {_fmt(size, 6)}\n"
            f"Leverage  : {leverage}x\n"
            f"Stop-Loss : {_fmt(sl)} USDT\n"
            f"Take-Profits:\n{tp_lines}\n"
            f"ML Conf   : {ml_conf:.1%}\n"
            f"Balance   : {_fmt(balance, 2)} USDT"
            f"{ict_section}\n"
            f"🕐 {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC"
        )

    def send_tp_hit(self, symbol: str, tp_num: int, price: float,
                    pnl: float, remaining_pct: float):
        sign = "+" if pnl >= 0 else ""
        self._send(
            f"<b>🎯 TP{tp_num} HIT — {symbol}</b>\n"
            f"Price     : {_fmt(price)}\n"
            f"PnL       : <b>{sign}{_fmt(pnl, 2)} USDT</b>\n"
            f"Remaining : {remaining_pct:.0%} of position\n"
            f"🕐 {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC"
        )

    def send_sl_hit(self, symbol: str, price: float, pnl: float, reason: str = "Stop-Loss"):
        sign = "+" if pnl >= 0 else ""
        self._send(
            f"<b>🛑 {reason} — {symbol}</b>\n"
            f"Price : {_fmt(price)}\n"
            f"PnL   : <b>{sign}{_fmt(pnl, 2)} USDT</b>\n"
            f"🕐 {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC"
        )

    def send_close(self, symbol: str, price: float, pnl: float, reason: str = "Manual"):
        emoji = "✅" if pnl >= 0 else "❌"
        sign  = "+" if pnl >= 0 else ""
        self._send(
            f"<b>{emoji} CLOSED — {symbol}</b>\n"
            f"Reason : {reason}\n"
            f"Price  : {_fmt(price)}\n"
            f"PnL    : <b>{sign}{_fmt(pnl, 2)} USDT</b>\n"
            f"🕐 {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC"
        )

    def send_status(self, balance: float, open_positions: list,
                    daily_pnl: float, total_trades: int, win_rate: float):
        pos_lines = ""
        for p in open_positions:
            pnl_str = f"{p.get('unrealized_pnl', 0):+.2f}"
            pos_lines += f"\n  • {p['symbol']} {p['side']} @ {_fmt(p['entry'])} | {pnl_str} USDT"
        if not pos_lines:
            pos_lines = "\n  (no open positions)"

        sign = "+" if daily_pnl >= 0 else ""
        self._send(
            f"<b>📊 STATUS REPORT</b>\n"
            f"{'─'*28}\n"
            f"Balance     : <b>{_fmt(balance, 2)} USDT</b>\n"
            f"Daily PnL   : {sign}{_fmt(daily_pnl, 2)} USDT\n"
            f"Total Trades: {total_trades}\n"
            f"Win Rate    : {win_rate:.1%}\n"
            f"\nOpen Positions:{pos_lines}\n"
            f"🕐 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC"
        )

    def send_halt(self, reason: str):
        self._send(
            f"🚨 <b>TRADING HALTED</b>\n"
            f"Reason: {reason}\n"
            f"🕐 {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC"
        )

    def send_info(self, text: str):
        self._send(f"ℹ️ {text}")

    def send_error(self, text: str):
        self._send(f"⚠️ <b>ERROR</b>: {text}")
