"""
bitget_client.py — Bitget Exchange Interface
  - Signed REST API for all order/account/position operations
  - WebSocket price feed (ccxt.pro) with automatic REST fallback
  - fetch_funding_rate(), fetch_open_interest()

Price feed priority:
  1. ccxt.pro watch_tickers()  — real-time WebSocket stream
  2. ccxt REST fetch_ticker()  — if WebSocket disconnects
  3. Last cached price         — prevents crash when both unavailable

Weekend leverage override:
  - ALL pairs use WEEKEND_LEVERAGE_MIN/MAX on weekends (Fri 20:00–Mon 08:00 UTC)
  - This explicitly overrides HIGH_PRICE leverage (BTC, ETH, etc.)
  - No exceptions — weekend = conservative for every symbol
"""

import logging
import hmac
import hashlib
import base64
import json
import urllib.parse
import requests as req_lib
import ccxt
from datetime import datetime, timezone

from config import (
    BITGET_API_KEY, BITGET_API_SECRET, BITGET_PASSPHRASE,
    TESTNET, MARGIN_MODE, TIMEFRAME,
    WS_ENABLED,
)

logger = logging.getLogger(__name__)

BITGET_BASE  = "https://api.bitget.com"
PRODUCT_TYPE = "usdt-futures"


# ── Signing ───────────────────────────────────────────────────────────────

def _sign(ts: str, method: str, path: str, query: str = "", body: str = "") -> str:
    msg = ts + method.upper() + path
    if query:
        msg += "?" + query
    if body:
        msg += body
    mac = hmac.new(BITGET_API_SECRET.encode("utf-8"),
                   msg.encode("utf-8"), hashlib.sha256)
    return base64.b64encode(mac.digest()).decode()


def _rest(method: str, path: str, params: dict = None, body: dict = None) -> dict:
    ts        = str(int(datetime.now(timezone.utc).timestamp() * 1000))
    body_str  = json.dumps(body, separators=(",", ":")) if body else ""
    query_str = urllib.parse.urlencode(params) if params else ""

    headers = {
        "ACCESS-KEY":        BITGET_API_KEY,
        "ACCESS-SIGN":       _sign(ts, method, path, query_str, body_str),
        "ACCESS-TIMESTAMP":  ts,
        "ACCESS-PASSPHRASE": BITGET_PASSPHRASE,
        "Content-Type":      "application/json",
        "locale":            "en-US",
    }
    if TESTNET:
        headers["paptrading"] = "1"

    url = BITGET_BASE + path
    try:
        if method.upper() == "GET":
            full_url = f"{url}?{query_str}" if query_str else url
            r = req_lib.get(full_url, headers=headers, timeout=10)
        else:
            r = req_lib.post(url, headers=headers, data=body_str, timeout=10)
        data = r.json()
        if data.get("code") not in ("00000", None):
            logger.debug(f"REST {method} {path} [{data.get('code')}] {data.get('msg')}")
        return data
    except Exception as e:
        logger.error(f"REST {method} {path} failed: {e}")
        return {}


# ── Symbol helpers ────────────────────────────────────────────────────────

def _coin(symbol: str) -> str:
    return symbol.split(":")[0].replace("/", "")


# ── Client ────────────────────────────────────────────────────────────────

class BitgetClient:

    def __init__(self):
        self.exchange = ccxt.bitget({
            "apiKey":          BITGET_API_KEY,
            "secret":          BITGET_API_SECRET,
            "password":        BITGET_PASSPHRASE,
            "enableRateLimit": True,   # ccxt built-in rate limiter — first defense
            "rateLimit":       200,    # ms per request (Bitget allows ~5 req/s)
            "options":         {"defaultType": "swap", "defaultSubType": "linear"},
        })
        self.exchange.load_markets()
        mode = "TESTNET (Demo)" if TESTNET else "LIVE"
        logger.info(f"Bitget client ready — Mode: {mode}")

        if TESTNET:
            logger.info("=" * 65)
            logger.info("  DEMO MODE ACTIVE — using 'paptrading: 1' header")
            logger.info("=" * 65)

        self._check_access()
        self._set_position_mode()

        # ── WebSocket price feed ───────────────────────────────────────────
        # Started here so all callers share a single feed instance.
        # Falls back to REST automatically if ccxt.pro is not installed or
        # the WebSocket connection drops.
        from ws_price_feed import PriceFeed
        self.price_feed = PriceFeed(exchange_rest=self.exchange)
        self.price_feed.start()

    # ── Startup ───────────────────────────────────────────────────────────

    def _set_position_mode(self):
        result = _rest("POST", "/api/v2/mix/account/set-position-mode", body={
            "productType": PRODUCT_TYPE,
            "posMode":     "one_way_mode",
        })
        code = result.get("code", "")
        msg  = result.get("msg", "")
        if code == "00000":
            logger.info("✅ Position mode: one_way_mode confirmed")
        elif code == "43012" or "already" in msg.lower() or "same" in msg.lower():
            logger.info("Position mode already one_way_mode — OK")
        else:
            logger.error(f"❌ set_position_mode FAILED [{code}]: {msg}")

    def _check_access(self):
        result = _rest("GET", "/api/v2/mix/account/accounts",
                       params={"productType": PRODUCT_TYPE})
        code = result.get("code", "")
        if code == "00000":
            data = result.get("data", [])
            usdt = next((float(a.get("usdtEquity", 0)) for a in data
                         if a.get("marginCoin") == "USDT"), 0)
            env = "Demo" if TESTNET else "Live"
            logger.info(f"✅ Futures API OK [{env}] — USDT Equity: {usdt:.4f}")
        elif code == "40099":
            logger.error("❌ ERROR 40099 — Wrong API key type for this mode")
        elif code in ("40001", "40004", "40007", "40011"):
            logger.error(f"❌ Auth error [{code}]: {result.get('msg')}")
        else:
            logger.warning(f"Startup check: {result}")

    # ── Market data ───────────────────────────────────────────────────────

    def fetch_ohlcv(self, symbol: str, timeframe: str = TIMEFRAME,
                    limit: int = None) -> list:
        """
        Fetch OHLCV candles. Default limit comes from config so DataManager
        can request DATA_TRAINING_CANDLES (training) or API_INFERENCE_CANDLES
        (inference) without callers needing to pass explicit limits each time.
        ccxt enableRateLimit=True provides built-in first-line rate limiting.
        DataManager adds a second layer (API_REQUEST_DELAY) for training fetches.
        """
        from config import DATA_TRAINING_CANDLES
        if limit is None:
            limit = DATA_TRAINING_CANDLES
        try:
            return self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        except Exception as e:
            logger.error(f"fetch_ohlcv({symbol}): {e}")
            return []

    def fetch_ticker(self, symbol: str) -> dict:
        try:
            return self.exchange.fetch_ticker(symbol)
        except Exception as e:
            logger.error(f"fetch_ticker({symbol}): {e}")
            return {}

    def get_current_price(self, symbol: str) -> float:
        """
        Get the latest price using the WebSocket cache if available.

        Price resolution order:
          1. WS cache (if fresh < WS_PRICE_STALE_SECS)
          2. REST fetch_ticker() called inline as fallback
          3. Last stale WS cache value (never returns 0 for a known symbol)

        This method is called by the inference loop every POLL_INTERVAL
        seconds for every symbol. With WS active it costs ~0ms.
        With REST fallback it costs ~150-400ms per call.
        """
        # Provide a REST fallback lambda so get_price() can call it inline
        # if the WS cache is stale for this specific symbol.
        def _rest_fallback():
            ticker = self.exchange.fetch_ticker(symbol)
            return ticker.get("last") or ticker.get("close", 0)

        price = self.price_feed.get_price(symbol, fallback_fn=_rest_fallback)
        if price > 0:
            return price
        # Last resort: direct REST (should only happen on first startup
        # before WS/REST cache has populated)
        return float(self.fetch_ticker(symbol).get("last", 0))

    # ── Funding Rate ─────────────────────────────────────────────────────

    def fetch_funding_rate(self, symbol: str) -> dict:
        """
        Fetch current and predicted next funding rate for a perpetual.
        Returns dict:
            current_rate   : float  — current funding rate (e.g. 0.0001 = 0.01%)
            next_rate      : float  — predicted next funding rate
            is_positive    : bool   — True = longs pay shorts (over-leveraged long)
            is_extreme     : bool   — True if abs(rate) > 0.05% (strong contrarian signal)
        """
        result = _rest("GET", "/api/v2/mix/market/current-fund-rate",
                       params={"symbol": _coin(symbol), "productType": PRODUCT_TYPE})
        empty = {"current_rate": 0.0, "next_rate": 0.0,
                 "is_positive": False, "is_extreme": False}
        if result.get("code") != "00000":
            return empty
        data = result.get("data", {})
        if isinstance(data, list):
            data = data[0] if data else {}
        try:
            current = float(data.get("fundingRate") or data.get("currentFundingRate") or 0)
            nxt     = float(data.get("nextFundingRate") or current)
            extreme = abs(current) > 0.0005   # > 0.05%
            return {
                "current_rate": current,
                "next_rate":    nxt,
                "is_positive":  current > 0,
                "is_extreme":   extreme,
            }
        except Exception as e:
            logger.debug(f"fetch_funding_rate({symbol}) parse error: {e}")
            return empty

    # ── Open Interest ─────────────────────────────────────────────────────

    def fetch_open_interest(self, symbol: str) -> dict:
        """
        Fetch current open interest and 24h change.
        Returns dict:
            oi_value      : float  — total OI in USDT
            oi_change_pct : float  — % change vs 24h ago (positive = building up)
            is_rising     : bool
            is_falling    : bool
        """
        result = _rest("GET", "/api/v2/mix/market/open-interest",
                       params={"symbol": _coin(symbol), "productType": PRODUCT_TYPE})
        empty = {"oi_value": 0.0, "oi_change_pct": 0.0, "is_rising": False, "is_falling": False}
        if result.get("code") != "00000":
            return empty
        data = result.get("data", {})
        if isinstance(data, list):
            data = data[0] if data else {}
        try:
            oi    = float(data.get("openInterestList", [{}])[0].get("size", 0) if isinstance(data.get("openInterestList"), list) else data.get("openInterestValue") or data.get("size") or 0)
            change = float(data.get("change", 0))
            return {
                "oi_value":      oi,
                "oi_change_pct": change,
                "is_rising":     change > 0,
                "is_falling":    change < 0,
            }
        except Exception as e:
            logger.debug(f"fetch_open_interest({symbol}) parse error: {e}")
            return empty

    # ── Balance ───────────────────────────────────────────────────────────

    def _account_data(self) -> dict:
        result = _rest("GET", "/api/v2/mix/account/accounts",
                       params={"productType": PRODUCT_TYPE})
        if result.get("code") == "00000":
            for acc in result.get("data", []):
                if acc.get("marginCoin") == "USDT":
                    return acc
        logger.warning(f"_account_data: [{result.get('code')}] {result.get('msg')}")
        return {}

    def fetch_balance(self) -> float:
        acc = self._account_data()
        return float(acc.get("available") or acc.get("maxOpenPosAvailable") or 0)

    def fetch_total_balance(self) -> float:
        acc = self._account_data()
        return float(acc.get("usdtEquity") or acc.get("equity") or 0)

    # ── Leverage & margin ─────────────────────────────────────────────────

    def set_leverage(self, symbol: str, leverage: int, side: str = "long") -> bool:
        result = _rest("POST", "/api/v2/mix/account/set-leverage", body={
            "symbol":      _coin(symbol),
            "productType": PRODUCT_TYPE,
            "marginCoin":  "USDT",
            "leverage":    str(leverage),
            "holdSide":    side,
        })
        code = result.get("code", "")
        if code == "00000" or "43012" in code or "same" in result.get("msg", "").lower():
            if code == "00000":
                logger.info(f"Leverage: {symbol} {side} → {leverage}x")
            return True
        logger.warning(f"set_leverage({symbol} {side}) [{code}]: {result.get('msg')}")
        return False

    def set_margin_mode(self, symbol: str) -> bool:
        result = _rest("POST", "/api/v2/mix/account/set-margin-mode", body={
            "symbol":      _coin(symbol),
            "productType": PRODUCT_TYPE,
            "marginCoin":  "USDT",
            "marginMode":  MARGIN_MODE,
        })
        code = result.get("code", "")
        if code == "00000" or "43012" in code or "already" in result.get("msg", "").lower():
            return True
        logger.warning(f"set_margin_mode({symbol}) [{code}]: {result.get('msg')}")
        return False

    # ── Orders ────────────────────────────────────────────────────────────

    def _build_order_body(self, symbol: str, side: str, amount: float,
                          order_type: str, price: float = None,
                          reduce_only: bool = False) -> dict:
        body = {
            "symbol":      _coin(symbol),
            "productType": PRODUCT_TYPE,
            "marginMode":  MARGIN_MODE,
            "marginCoin":  "USDT",
            "size":        str(amount),
            "side":        side,
            "orderType":   order_type,
        }
        if reduce_only:
            body["reduceOnly"] = "YES"
        if price is not None:
            body["price"] = str(price)
        return body

    def place_market_order(self, symbol: str, side: str, amount: float,
                           reduce_only: bool = False) -> dict:
        body   = self._build_order_body(symbol, side, amount, "market", reduce_only=reduce_only)
        result = _rest("POST", "/api/v2/mix/order/place-order", body=body)
        code   = result.get("code", "")
        if code == "00000":
            order_id = result.get("data", {}).get("orderId", "")
            logger.info(f"Market order OK: {symbol} {side} {amount} "
                        f"({'close' if reduce_only else 'open'}) → {order_id}")
            return {"id": order_id, "symbol": symbol, "side": side,
                    "amount": amount, "average": self.get_current_price(symbol)}
        logger.error(f"place_market_order({symbol}) [{code}]: {result.get('msg')}")
        return {}

    def place_limit_order(self, symbol: str, side: str, amount: float,
                          price: float, reduce_only: bool = False) -> dict:
        body   = self._build_order_body(symbol, side, amount, "limit", price=price,
                                        reduce_only=reduce_only)
        result = _rest("POST", "/api/v2/mix/order/place-order", body=body)
        code   = result.get("code", "")
        if code == "00000":
            order_id = result.get("data", {}).get("orderId", "")
            logger.info(f"Limit order OK: {symbol} {side} {amount} @ {price}")
            return {"id": order_id}
        logger.error(f"place_limit_order({symbol}) [{code}]: {result.get('msg')}")
        return {}

    def cancel_order(self, order_id: str, symbol: str) -> bool:
        result = _rest("POST", "/api/v2/mix/order/cancel-order", body={
            "symbol":      _coin(symbol),
            "productType": PRODUCT_TYPE,
            "orderId":     order_id,
        })
        return result.get("code") == "00000"

    def cancel_all_orders(self, symbol: str) -> bool:
        result = _rest("POST", "/api/v2/mix/order/batch-cancel-orders", body={
            "symbol":      _coin(symbol),
            "productType": PRODUCT_TYPE,
            "marginCoin":  "USDT",
        })
        return result.get("code") == "00000"

    # ── Positions ─────────────────────────────────────────────────────────

    def fetch_positions(self, symbol: str = None) -> list:
        params = {"productType": PRODUCT_TYPE, "marginCoin": "USDT"}
        if symbol:
            params["symbol"] = _coin(symbol)
        result = _rest("GET", "/api/v2/mix/position/all-position", params=params)
        if result.get("code") == "00000":
            positions = result.get("data", [])
            return [p for p in positions if float(p.get("total", 0)) > 0]
        logger.error(f"fetch_positions [{result.get('code')}]: {result.get('msg')}")
        return []

    def get_position_for_symbol(self, symbol: str) -> dict | None:
        coin = _coin(symbol)
        for p in self.fetch_positions(symbol):
            if p.get("symbol") == coin:
                return p
        return None

    def _position_contracts(self, position: dict) -> float:
        return float(position.get("total") or position.get("available") or 0)

    def _position_side(self, position: dict) -> str:
        return position.get("holdSide", "long")

    def close_position(self, symbol: str, position: dict) -> dict:
        contracts  = self._position_contracts(position)
        if not contracts:
            return {}
        pos_side   = self._position_side(position)
        close_side = "sell" if pos_side == "long" else "buy"
        return self.place_market_order(symbol, close_side, contracts, reduce_only=True)

    def close_partial(self, symbol: str, position: dict, ratio: float) -> dict:
        contracts  = self._position_contracts(position)
        amount     = round(contracts * ratio, 8)
        if not amount:
            return {}
        pos_side   = self._position_side(position)
        close_side = "sell" if pos_side == "long" else "buy"
        return self.place_market_order(symbol, close_side, amount, reduce_only=True)

    # ── Utility ───────────────────────────────────────────────────────────

    def get_min_amount(self, symbol: str) -> float:
        try:
            m = self.exchange.market(symbol)
            return float(m.get("limits", {}).get("amount", {}).get("min", 0.001))
        except Exception:
            return 0.001

    def get_price_precision(self, symbol: str) -> int:
        try:
            m = self.exchange.market(symbol)
            return int(m.get("precision", {}).get("price", 4))
        except Exception:
            return 4
