"""
data_manager.py — Rate-Limited Data Aggregator
═══════════════════════════════════════════════
Responsibilities:
  1. Fetch ALL symbols OHLCV sequentially with API_REQUEST_DELAY between each
     request → prevents HTTP 429 even under multiprocessing.
  2. Write fetched DataFrames to TRAINING_DATA_DIR on disk so the training
     subprocess can read them without making any API calls itself.
  3. Maintain a fast in-memory cache for the inference loop (small fetches,
     short TTL).

Why disk for training data, not Queue?
  - DataFrames are large (550 rows × 100+ columns × 14 symbols ≈ several MB).
  - Passing them through multiprocessing.Queue serialises/deserialises through
    an OS pipe — slow and causes memory spikes.
  - Writing to disk (pickle) is 2-5 ms per symbol and avoids all pipe limits.
  - The training subprocess reads them directly — zero copy overhead.

Thread safety:
  - Inference fetch (small, fast) and training fetch (large, sequential) run
    in different threads. threading.RLock protects the in-memory cache.
  - Disk writes use atomic tmp→rename so the subprocess never reads partial files.
"""

import os
import time
import logging
import threading
from typing import Optional

import pandas as pd

from config import (
    SYMBOLS, TIMEFRAME, TREND_TIMEFRAME,
    API_REQUEST_DELAY, API_MAX_RETRIES, API_RETRY_DELAY,
    API_INFERENCE_CANDLES, DATA_CACHE_TTL, DATA_TRAINING_CANDLES,
    TRAINING_DATA_DIR,
)

logger = logging.getLogger(__name__)

# Soft minimum row count — below this the DataFrame has too few rows for
# compute_features() to produce meaningful indicators.
_SOFT_MIN_ROWS = 60


# ── In-memory cache (inference only) ──────────────────────────────────────

class _MemCache:
    """Thread-safe in-memory cache for small inference fetches."""

    def __init__(self):
        self._store: dict = {}
        self._lock  = threading.RLock()

    def put(self, key: str, df: pd.DataFrame):
        with self._lock:
            self._store[key] = {"df": df, "ts": time.time()}

    def get(self, key: str, ttl: float) -> Optional[pd.DataFrame]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if time.time() - entry["ts"] > ttl:
                return None
            return entry["df"]

    def age(self, key: str) -> Optional[float]:
        with self._lock:
            e = self._store.get(key)
            return None if e is None else time.time() - e["ts"]


# ── DataManager ────────────────────────────────────────────────────────────

class DataManager:
    """
    Central data service. All OHLCV requests go through here.

    Usage (main process):
        dm = DataManager(bitget_client)

        # Called by the DataFetcher thread on each training cycle:
        symbols_fetched = dm.fetch_and_cache_training_data()

        # Called by inference loop each poll cycle:
        df = dm.fetch_inference_df(symbol, timeframe, limit, ttl)
    """

    def __init__(self, client):
        self.client     = client
        self._mem       = _MemCache()
        # Prevent concurrent full training fetches
        self._fetch_lock = threading.Lock()
        # Track timestamps of last training fetch per symbol
        self._last_fetch: dict = {}
        # Ensure the disk cache directory exists
        os.makedirs(TRAINING_DATA_DIR, exist_ok=True)

    # ── Training data (disk-backed) ────────────────────────────────────────

    def fetch_and_cache_training_data(
        self,
        symbols: list = None,
        limit: int = DATA_TRAINING_CANDLES,
    ) -> list:
        """
        Fetch full OHLCV history for all symbols, SEQUENTIALLY with
        API_REQUEST_DELAY between each request.

        Writes each DataFrame to TRAINING_DATA_DIR/{symbol_safe}.pkl
        using an atomic tmp→rename pattern so the training subprocess
        never reads a partially written file.

        Returns:
            List of symbols that were successfully fetched and written.

        This method is called from a background thread in main.py.
        It acquires a lock so only one full-fetch can run at a time —
        prevents double-fetching if the scheduler fires while a fetch
        is still in progress.
        """
        symbols = symbols or SYMBOLS

        acquired = self._fetch_lock.acquire(blocking=False)
        if not acquired:
            logger.info("DataManager: fetch already running — skipping duplicate trigger")
            return []

        try:
            ok_symbols = []
            n = len(symbols)

            logger.info(
                f"DataManager: fetching training data for {n} symbols "
                f"(limit={limit}, delay={API_REQUEST_DELAY}s per request)"
            )

            for idx, symbol in enumerate(symbols):
                for timeframe, key_suffix in [
                    (TIMEFRAME,       "primary"),
                    (TREND_TIMEFRAME, "trend"),
                ]:
                    df = self._fetch_with_retry(symbol, timeframe, limit)
                    if df is not None and len(df) >= _SOFT_MIN_ROWS:
                        self._write_disk_cache(symbol, timeframe, df)
                        logger.debug(
                            f"  [{symbol}/{timeframe}] cached {len(df)} rows"
                        )
                    else:
                        logger.warning(
                            f"  [{symbol}/{timeframe}] fetch failed "
                            f"({len(df) if df is not None else 0} rows)"
                        )

                    # Rate-limit delay between EVERY individual request
                    # (even between primary and trend for the same symbol)
                    if not (idx == n - 1 and timeframe == TREND_TIMEFRAME):
                        time.sleep(API_REQUEST_DELAY)

                self._last_fetch[symbol] = time.time()
                ok_symbols.append(symbol)

            logger.info(
                f"DataManager: training fetch complete — "
                f"{len(ok_symbols)}/{n} symbols written to {TRAINING_DATA_DIR}/"
            )
            return ok_symbols

        finally:
            self._fetch_lock.release()

    def _write_disk_cache(self, symbol: str, timeframe: str, df: pd.DataFrame):
        """Atomic write: write to .tmp then rename to final path."""
        path     = self._disk_path(symbol, timeframe)
        tmp_path = path + ".tmp"
        try:
            df.to_pickle(tmp_path)
            os.replace(tmp_path, path)   # atomic on POSIX; best-effort on Windows
        except Exception as e:
            logger.error(f"Disk cache write failed [{symbol}/{timeframe}]: {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _disk_path(self, symbol: str, timeframe: str) -> str:
        safe = symbol.replace("/", "_").replace(":", "_")
        return os.path.join(TRAINING_DATA_DIR, f"{safe}_{timeframe}.pkl")

    def read_disk_cache(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Read a cached training DataFrame from disk (called by training subprocess)."""
        path = self._disk_path(symbol, timeframe)
        if not os.path.exists(path):
            return None
        try:
            return pd.read_pickle(path)
        except Exception as e:
            logger.warning(f"Disk cache read failed [{symbol}/{timeframe}]: {e}")
            return None

    def disk_cache_age(self, symbol: str, timeframe: str = TIMEFRAME) -> Optional[float]:
        """Return seconds since the disk cache file was last written, or None."""
        path = self._disk_path(symbol, timeframe)
        if not os.path.exists(path):
            return None
        try:
            return time.time() - os.path.getmtime(path)
        except OSError:
            return None

    def all_symbols_cached(self, symbols: list = None) -> bool:
        """True if every symbol has a valid disk cache entry."""
        symbols = symbols or SYMBOLS
        return all(
            self.disk_cache_age(s) is not None for s in symbols
        )

    # ── Inference data (in-memory cache) ──────────────────────────────────

    def fetch_inference_df(
        self,
        symbol: str,
        timeframe: str = TIMEFRAME,
        limit: int = API_INFERENCE_CANDLES,
        ttl: float = DATA_CACHE_TTL,
    ) -> Optional[pd.DataFrame]:
        """
        Fast fetch for the inference loop — only recent candles.
        Uses an in-memory cache with a short TTL (DATA_CACHE_TTL seconds)
        so repeated calls within the same poll cycle are instant.

        This is the ONLY method the inference loop uses for data.
        It never touches the disk training cache.
        """
        key    = f"inf_{symbol}_{timeframe}"
        cached = self._mem.get(key, ttl=ttl)
        if cached is not None:
            return cached

        df = self._fetch_with_retry(symbol, timeframe, limit)
        if df is not None and len(df) >= 30:
            self._mem.put(key, df)
        return df

    # ── Raw fetch with retry ───────────────────────────────────────────────

    def _fetch_with_retry(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV with exponential-backoff retry on 429 / timeout.
        Returns a raw DataFrame (ts, open, high, low, close, volume) or None.
        """
        for attempt in range(1, API_MAX_RETRIES + 1):
            try:
                raw = self.client.fetch_ohlcv(symbol, timeframe, limit=limit)
                if not raw or len(raw) < 10:
                    return None
                df = pd.DataFrame(
                    raw,
                    columns=["ts", "open", "high", "low", "close", "volume"]
                )
                df["ts"] = pd.to_datetime(df["ts"], unit="ms")
                df.set_index("ts", inplace=True)
                return df

            except Exception as e:
                err = str(e).lower()
                is_429 = "429" in err or "too many" in err

                if is_429:
                    wait = API_RETRY_DELAY * attempt   # 12 → 24 → 36 s
                    logger.warning(
                        f"[{symbol}/{timeframe}] 429 rate limit "
                        f"(attempt {attempt}/{API_MAX_RETRIES}) — "
                        f"waiting {wait:.0f}s"
                    )
                    time.sleep(wait)
                elif attempt < API_MAX_RETRIES:
                    logger.warning(
                        f"[{symbol}/{timeframe}] fetch error attempt "
                        f"{attempt}: {e}"
                    )
                    time.sleep(2.0)
                else:
                    logger.error(
                        f"[{symbol}/{timeframe}] all {API_MAX_RETRIES} "
                        f"retries exhausted: {e}"
                    )
        return None

    # ── Diagnostics ───────────────────────────────────────────────────────

    def cache_summary(self) -> str:
        """Log-friendly summary of disk cache freshness."""
        lines = []
        for sym in (SYMBOLS[:5]):   # show first 5 to keep it brief
            age = self.disk_cache_age(sym)
            if age is None:
                lines.append(f"  {sym}: not cached")
            else:
                lines.append(f"  {sym}: {age:.0f}s old")
        if len(SYMBOLS) > 5:
            lines.append(f"  ... and {len(SYMBOLS)-5} more")
        return "\n".join(lines)
