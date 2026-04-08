"""
telegram_handler.py — Telegram Alerts v4.2
Sends all risk metrics in status report:
  Sharpe, Sortino, Calmar, Kelly, Profit Factor, VaR 95%, CVaR, Max DD
Multi-target: private chat + optional group.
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


def _rating(value: float, thresholds: list, labels: list) -> str:
    """Map a numeric value to a descriptive label."""
    for threshold, label in zip(thresholds, labels):
        if value >= threshold:
            return label
    return labels[-1]


class TelegramHandler:
    """
    Sends messages to Telegram using plain HTTP (no asyncio).
    Cannot crash with 'Event loop is closed'.
    """

    def __init__(self):
        self.enabled = (
            bool(TELEGRAM_TOKEN)
            and TELEGRAM_TOKEN not in ("YOUR_TELEGRAM_BOT_TOKEN", "your_telegram_token_here")
            and bool(TELEGRAM_CHAT_ID)
            and TELEGRAM_CHAT_ID not in ("YOUR_TELEGRAM_CHAT_ID", "your_chat_id_here")
        )
        self.targets = []
        if self.enabled:
            self.targets.append(TELEGRAM_CHAT_ID)
            if (TELEGRAM_GROUP_ID
                    and TELEGRAM_GROUP_ID not in ("YOUR_GROUP_CHAT_ID", "your_group_id_here")):
                self.targets.append(TELEGRAM_GROUP_ID)
                logger.info(f"Telegram alerts → private + group ({TELEGRAM_GROUP_ID})")
            else:
                logger.info("Telegram alerts → private chat only")
        else:
            logger.warning("Telegram not configured — alerts disabled.")

    # ── Core send ──────────────────────────────────────────────────────────────

    def _send(self, text: str):
        if not self.enabled:
            return
        for chat_id in self.targets:
            try:
                resp = requests.get(
                    TELEGRAM_API + "/sendMessage",
                    params={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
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

    # ── Trade alerts ───────────────────────────────────────────────────────────

    def send_entry(self, symbol: str, side: str, entry: float, sl: float,
                   tp_levels: list, size: float, leverage: int,
                   ml_conf: float, balance: float, ict=None):
        emoji    = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
        tp_lines = "\n".join([
            f"  TP{i+1}: {_fmt(tp['price'])} ({int(tp['close_ratio']*100)}% close)"
            for i, tp in enumerate(tp_levels)
        ])
        ict_section = ""
        if ict:
            ict_score   = ict.long_score if side == "LONG" else ict.short_score
            ict_reasons = ict.reasons_long if side == "LONG" else ict.reasons_short
            sb_tag  = " 🥈 Silver Bullet!" if ict.in_silver_bullet else ""
            kz_tag  = f" 🕐 {ict.kill_zone_name}" if ict.in_kill_zone else ""
            reason_lines = "\n".join(ict_reasons[:4])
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
            f"Balance   : {_fmt(balance, 2)} USDT\n"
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

    # ── Status report ──────────────────────────────────────────────────────────

    def send_status(
        self,
        balance:        float,
        open_positions: list,
        daily_pnl:      float,
        total_trades:   int,
        win_rate:       float,
        # ── Risk metrics (now always passed) ────────────────────────────────
        all_time_pnl:   float = 0.0,
        calmar:         float = 0.0,
        max_dd:         float = 0.0,
        sharpe:         float = 0.0,
        sortino:        float = 0.0,
        kelly:          float = 0.0,
        profit_factor:  float = 0.0,
        var_95:         float = 0.0,
        cvar_95:        float = 0.0,
        best_trade:     float = 0.0,
        worst_trade:    float = 0.0,
        max_win_streak: int   = 0,
        max_loss_streak: int  = 0,
        # ── Bot status ───────────────────────────────────────────────────────
        train_status:   str   = "",
        ws_status:      str   = "",
        lev_mode:       str   = "",
    ):
        pos_lines = ""
        for p in open_positions:
            pnl_str = f"{p.get('unrealized_pnl', 0):+.2f}"
            pos_lines += f"\n  • {p['symbol']} {p['side']} @ {_fmt(p['entry'])} | {pnl_str} USDT"
        if not pos_lines:
            pos_lines = "\n  (no open positions)"

        # Calmar rating
        calmar_note = (
            "✅ Excellent" if calmar > 3.0 else
            "✅ Good"      if calmar > 1.5 else
            "⚠ Fair"      if calmar > 0.5 else
            "⚠ Weak"      if calmar > 0   else
            "— (need 30+ trades)" if total_trades < 30 else "❌ Negative"
        )
        sortino_note = (
            "✅ Exceptional" if sortino > 3.0 else
            "✅ Excellent"   if sortino > 2.0 else
            "✅ Good"        if sortino > 1.0 else
            "⚠ Fair"        if sortino > 0   else
            "— N/A"         if total_trades < 3 else "❌ Negative"
        )
        sharpe_note = (
            "✅ Excellent" if sharpe > 2.0 else
            "✅ Good"      if sharpe > 1.0 else
            "⚠ Fair"      if sharpe > 0   else
            "— N/A"       if total_trades < 3 else "❌ Negative"
        )
        pf_note = (
            "✅ Excellent" if profit_factor > 2.0 else
            "✅ Good"      if profit_factor > 1.5 else
            "⚠ Fair"      if profit_factor > 1.2 else
            "⚠ Weak"      if profit_factor > 1.0 else
            "— N/A"       if total_trades < 3 else "❌ Losing"
        )

        d_sign  = "+" if daily_pnl   >= 0 else ""
        at_sign = "+" if all_time_pnl >= 0 else ""

        # ── Compose message ──────────────────────────────────────────────────
        lines = [
            f"<b>📊 STATUS REPORT</b>",
            f"{'─'*30}",
            f"Balance     : <b>{_fmt(balance, 2)} USDT</b>",
            f"Daily PnL   : {d_sign}{_fmt(daily_pnl, 2)} USDT",
            f"All-time PnL: {at_sign}{_fmt(all_time_pnl, 2)} USDT",
            f"{'─'*30}",
            f"<b>📈 Trade Stats</b>",
            f"Total Trades: {total_trades}",
            f"Win Rate    : <b>{win_rate:.1%}</b>",
            f"Best Trade  : +{_fmt(best_trade, 2)} USDT",
            f"Worst Trade : {_fmt(worst_trade, 2)} USDT",
            f"Win Streak  : {max_win_streak} | Loss Streak: {max_loss_streak}",
            f"{'─'*30}",
            f"<b>📉 Risk Metrics</b>",
            f"Max Drawdown: <b>{max_dd:.1%}</b>",
            f"Calmar Ratio: {calmar:.2f}  {calmar_note}",
            f"Sharpe Ratio: {sharpe:.2f}  {sharpe_note}",
            f"Sortino     : {sortino:.2f}  {sortino_note}",
            f"Kelly %     : {kelly:.1%}",
            f"Profit Factor:{profit_factor:.2f}  {pf_note}",
            f"{'─'*30}",
            f"<b>⚠ Tail Risk (95% confidence)</b>",
            f"VaR  95%    : -{_fmt(var_95, 2)} USDT",
            f"CVaR 95%    : -{_fmt(cvar_95, 2)} USDT",
            f"{'─'*30}",
        ]

        if train_status or ws_status or lev_mode:
            lines += [
                f"<b>⚙ Bot Status</b>",
                f"{train_status}" if train_status else "",
                f"{ws_status}"    if ws_status    else "",
                f"{lev_mode}"     if lev_mode      else "",
                f"{'─'*30}",
            ]
            lines = [l for l in lines if l]  # remove empty

        lines += [
            f"\nOpen Positions:{pos_lines}",
            f"🕐 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC",
        ]

        self._send("\n".join(lines))

    def send_risk_alert(self, symbol: str, metric: str, value: float, threshold: float):
        """Send a dedicated risk warning when a metric breaches threshold."""
        self._send(
            f"⚠️ <b>RISK ALERT — {symbol}</b>\n"
            f"Metric    : {metric}\n"
            f"Value     : {value:.4f}\n"
            f"Threshold : {threshold:.4f}\n"
            f"🕐 {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC"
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
