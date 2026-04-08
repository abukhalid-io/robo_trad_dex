"""
ws_price_feed.py — WebSocket Price Feed with REST Fallback
══════════════════════════════════════════════════════════

Fallback chain:
  1. ccxt.pro WebSocket watch_tickers()  ← primary (real-time, ~10ms latency)
  2. ccxt REST fetch_ticker()            ← if WS disconnects or errors
  3. Last cached price                   ← prevents crash if both fail

Architecture:
  PriceFeed (singleton, thread-safe)
  │
  ├── Background asyncio thread  (runs WS event loop forever)
  │     • subscribe to all SYMBOLS via watch_tickers()
  │     • on update: write to _cache dict (thread-safe via asyncio.Lock)
  │     • on error/disconnect: log, increment retry count, reconnect with delay
  │     • when WS_MAX_RETRIES exceeded: set _ws_healthy=False → REST mode
  │
  ├── REST fallback thread  (only active when _ws_healthy=False)
  │     • loops through SYMBOLS, calls ccxt.fetch_ticker() sequentially
  │     • writes to same _cache dict
  │     • every WS_RECONNECT_INTERVAL seconds, attempts WS reconnect
  │
  └── get_price(symbol) → float  (called by inference loop, non-blocking, ~0ms)
        reads from _cache, checks staleness, falls back to REST on miss

Usage in main.py:
    from ws_price_feed import PriceFeed
    feed = PriceFeed(exchange_rest)   # pass the ccxt REST exchange object
    feed.start()
    ...
    price = feed.get_price("BTC/USDT:USDT")   # instant, from cache
    ...
    feed.stop()
"""

import asyncio
import logging
import threading
import time
from typing import Optional, Dict

logger = logging.getLogger(__name__)

# ── Config import (with safe defaults) ────────────────────────────────────
try:
    from config import (
        SYMBOLS, BITGET_API_KEY, BITGET_API_SECRET, BITGET_PASSPHRASE, TESTNET,
        WS_ENABLED, WS_RECONNECT_DELAY, WS_MAX_RETRIES,
        WS_PRICE_STALE_SECS, WS_REST_FALLBACK_DELAY, WS_RECONNECT_INTERVAL,
    )
except ImportError:
    SYMBOLS               = []
    WS_ENABLED            = True
    WS_RECONNECT_DELAY    = 3.0
    WS_MAX_RETRIES        = 5
    WS_PRICE_STALE_SECS   = 10.0
    WS_REST_FALLBACK_DELAY = 1.0
    WS_RECONNECT_INTERVAL = 60.0
    BITGET_API_KEY        = ""
    BITGET_API_SECRET     = ""
    BITGET_PASSPHRASE     = ""
    TESTNET               = False


# ── ccxt.pro availability check ────────────────────────────────────────────
_CCXT_PRO_AVAILABLE = False
try:
    import ccxt.pro as ccxt_ws
    _CCXT_PRO_AVAILABLE = True
except ImportError:
    logger.warning(
        "ccxt.pro not installed — WebSocket unavailable. "
        "Install with: pip install 'ccxt[pro]'\n"
        "Falling back to REST-only price feed."
    )


class _PriceCache:
    """Thread-safe dict: symbol → {price, ts, source}."""

    def __init__(self):
        self._data: Dict[str, dict] = {}
        self._lock = threading.Lock()

    def update(self, symbol: str, price: float, source: str):
        with self._lock:
            self._data[symbol] = {
                "price":  price,
                "ts":     time.monotonic(),
                "source": source,
            }

    def get(self, symbol: str) -> Optional[dict]:
        with self._lock:
            return self._data.get(symbol)

    def age(self, symbol: str) -> float:
        """Seconds since last update for this symbol, or inf if not cached."""
        with self._lock:
            entry = self._data.get(symbol)
            if entry is None:
                return float("inf")
            return time.monotonic() - entry["ts"]

    def price(self, symbol: str) -> Optional[float]:
        with self._lock:
            entry = self._data.get(symbol)
            return entry["price"] if entry else None


class PriceFeed:
    """
    Live price feed for all SYMBOLS.
    Primary: ccxt.pro WebSocket (if available and WS_ENABLED=True).
    Fallback: ccxt REST polling with WS_REST_FALLBACK_DELAY between calls.
    """

    def __init__(self, exchange_rest):
        """
        exchange_rest: the existing ccxt.bitget() instance from BitgetClient.
                       Used for REST fallback — avoids creating a second client.
        """
        self._rest_exchange = exchange_rest
        self._cache         = _PriceCache()
        self._ws_healthy    = False    # True when WS stream is live
        self._ws_retries    = 0
        self._stop_event    = threading.Event()

        # Background threads
        self._ws_thread:   Optional[threading.Thread] = None
        self._rest_thread: Optional[threading.Thread] = None
        self._ws_loop:     Optional[asyncio.AbstractEventLoop] = None

    # ── Public API ─────────────────────────────────────────────────────────

    def start(self):
        """Start the price feed. Non-blocking — returns immediately."""
        if WS_ENABLED and _CCXT_PRO_AVAILABLE:
            self._start_ws_thread()
            logger.info("PriceFeed: WebSocket mode (ccxt.pro) — REST on standby")
        else:
            self._start_rest_thread()
            mode = "WS_ENABLED=False" if not WS_ENABLED else "ccxt.pro not installed"
            logger.info(f"PriceFeed: REST-only mode ({mode})")

    def stop(self):
        """Signal all threads to stop."""
        self._stop_event.set()
        if self._ws_loop and not self._ws_loop.is_closed():
            self._ws_loop.call_soon_threadsafe(self._ws_loop.stop)
        logger.info("PriceFeed stopped.")

    def get_price(self, symbol: str, fallback_fn=None) -> float:
        """
        Get the latest price for a symbol.

        Priority:
          1. WS cache if fresh (< WS_PRICE_STALE_SECS)
          2. REST cache if WS is stale
          3. fallback_fn() if provided (e.g. lambda: client.fetch_ticker(sym)['last'])
          4. 0.0 (should never happen in practice)

        This is O(1) — reads from dict, no I/O.
        """
        age   = self._cache.age(symbol)
        price = self._cache.price(symbol)

        # Fresh cache hit
        if price is not None and age < WS_PRICE_STALE_SECS:
            return price

        # Stale or missing — try REST immediately if caller provided fallback
        if fallback_fn is not None:
            try:
                p = float(fallback_fn())
                if p > 0:
                    self._cache.update(symbol, p, "rest_sync")
                    return p
            except Exception as e:
                logger.debug(f"PriceFeed.get_price fallback error [{symbol}]: {e}")

        # Return stale cache rather than 0
        if price is not None:
            logger.debug(
                f"PriceFeed: [{symbol}] stale cache ({age:.1f}s) — using last known price"
            )
            return price

        return 0.0

    @property
    def ws_healthy(self) -> bool:
        return self._ws_healthy

    def status(self) -> str:
        """One-line status summary for logging."""
        live = sum(
            1 for s in SYMBOLS if self._cache.age(s) < WS_PRICE_STALE_SECS
        )
        mode = "WS" if self._ws_healthy else "REST"
        return f"PriceFeed[{mode}]: {live}/{len(SYMBOLS)} symbols live"

    # ── WebSocket thread ───────────────────────────────────────────────────

    def _start_ws_thread(self):
        self._ws_thread = threading.Thread(
            target=self._ws_thread_main,
            name="WSPriceFeed",
            daemon=True,
        )
        self._ws_thread.start()

    def _ws_thread_main(self):
        """Owns its own asyncio event loop for all WS operations."""
        self._ws_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._ws_loop)
        try:
            self._ws_loop.run_until_complete(self._ws_main_loop())
        except Exception as e:
            logger.error(f"PriceFeed WS thread crashed: {e}")
        finally:
            self._ws_loop.close()
            # If WS thread exits, activate REST fallback
            if not self._stop_event.is_set():
                logger.warning(
                    "PriceFeed: WS thread exited unexpectedly — "
                    "switching to REST fallback"
                )
                self._ws_healthy = False
                self._start_rest_thread()

    async def _ws_main_loop(self):
        """
        Outer retry loop. On each connection attempt:
          - Creates a fresh ccxt.pro exchange
          - Calls watch_tickers() in an inner loop
          - On error: waits WS_RECONNECT_DELAY, increments retry
          - After WS_MAX_RETRIES: switches to REST fallback permanently
        """
        while not self._stop_event.is_set():
            ws_exchange = None
            try:
                ws_exchange = self._make_ws_exchange()
                logger.info("PriceFeed: connecting WebSocket...")

                # Subscribe to all symbols in one connection
                # watch_tickers() receives all tickers as a single batch update
                self._ws_retries = 0
                self._ws_healthy = True
                logger.info(
                    f"PriceFeed: WebSocket connected — "
                    f"watching {len(SYMBOLS)} symbols"
                )

                # Deactivate REST fallback thread if it was running
                if self._rest_thread and self._rest_thread.is_alive():
                    logger.info("PriceFeed: WS reconnected — REST fallback deactivated")

                while not self._stop_event.is_set():
                    try:
                        # watch_tickers() blocks until a price update arrives
                        tickers = await ws_exchange.watch_tickers(SYMBOLS)
                        for sym, ticker in tickers.items():
                            price = ticker.get("last") or ticker.get("close")
                            if price and float(price) > 0:
                                self._cache.update(sym, float(price), "ws")

                    except asyncio.CancelledError:
                        break
                    except Exception as inner_e:
                        # Connection dropped mid-stream
                        logger.warning(
                            f"PriceFeed: WS stream error: {inner_e} — reconnecting..."
                        )
                        break

            except Exception as outer_e:
                self._ws_retries += 1
                self._ws_healthy = False
                logger.warning(
                    f"PriceFeed: WS connection failed "
                    f"(attempt {self._ws_retries}/{WS_MAX_RETRIES}): {outer_e}"
                )

                if self._ws_retries >= WS_MAX_RETRIES:
                    logger.error(
                        f"PriceFeed: WS failed {WS_MAX_RETRIES} times — "
                        "switching to REST fallback permanently. "
                        "Will retry WS every "
                        f"{WS_RECONNECT_INTERVAL:.0f}s."
                    )
                    self._start_rest_thread()
                    # Wait a long time before trying WS again
                    await asyncio.sleep(WS_RECONNECT_INTERVAL)
                    self._ws_retries = 0
                    continue

            finally:
                if ws_exchange:
                    try:
                        await ws_exchange.close()
                    except Exception:
                        pass

            if not self._stop_event.is_set():
                await asyncio.sleep(WS_RECONNECT_DELAY)

    def _make_ws_exchange(self):
        """Create a fresh ccxt.pro Bitget exchange instance."""
        params = {
            "apiKey":          BITGET_API_KEY,
            "secret":          BITGET_API_SECRET,
            "password":        BITGET_PASSPHRASE,
            "enableRateLimit": True,
            "options":         {"defaultType": "swap", "defaultSubType": "linear"},
        }
        if TESTNET:
            params["options"]["sandboxMode"] = True
        return ccxt_ws.bitget(params)

    # ── REST fallback thread ───────────────────────────────────────────────

    def _start_rest_thread(self):
        if self._rest_thread and self._rest_thread.is_alive():
            return   # already running
        self._rest_thread = threading.Thread(
            target=self._rest_fallback_loop,
            name="RESTFallbackFeed",
            daemon=True,
        )
        self._rest_thread.start()
        logger.info("PriceFeed: REST fallback thread started")

    def _rest_fallback_loop(self):
        """
        Sequential REST polling — runs when WS is unhealthy.
        Stops itself when WS recovers (_ws_healthy becomes True).
        """
        ws_reconnect_timer = time.monotonic()

        while not self._stop_event.is_set():
            # If WS recovered, exit REST loop
            if self._ws_healthy:
                logger.info("PriceFeed: WS healthy — REST fallback thread exiting")
                break

            # Poll each symbol sequentially (rate-limited)
            for symbol in SYMBOLS:
                if self._stop_event.is_set() or self._ws_healthy:
                    break
                try:
                    ticker = self._rest_exchange.fetch_ticker(symbol)
                    price  = ticker.get("last") or ticker.get("close", 0)
                    if price and float(price) > 0:
                        self._cache.update(symbol, float(price), "rest")
                except Exception as e:
                    logger.debug(f"PriceFeed REST [{symbol}]: {e}")

                time.sleep(WS_REST_FALLBACK_DELAY)

            # Periodic WS reconnect attempt (if WS available)
            if (WS_ENABLED and _CCXT_PRO_AVAILABLE and
                    time.monotonic() - ws_reconnect_timer > WS_RECONNECT_INTERVAL):
                ws_reconnect_timer = time.monotonic()
                logger.info(
                    "PriceFeed: attempting WS reconnect from REST fallback..."
                )
                # Re-launch WS thread — it will re-check _ws_healthy
                if not (self._ws_thread and self._ws_thread.is_alive()):
                    self._ws_retries = 0
                    self._start_ws_thread()
                    break   # REST loop exits; WS thread will restart REST if needed
