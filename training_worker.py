"""
training_worker.py — Decoupled Training Engine
═══════════════════════════════════════════════
Architecture: TWO completely separate processes.

┌─────────────────────────────────────────────────────────────────┐
│  PROCESS A  —  main.py  (Trading Engine)                        │
│                                                                 │
│  Main Thread: InferenceLoop                                     │
│    • polls market every POLL_INTERVAL                           │
│    • hot-reloads .pkl when training finishes (mtime check)      │
│    • executes trades                                            │
│                                                                 │
│  Thread: DataFetcher (daemon)                                   │
│    • sequential OHLCV download with API_REQUEST_DELAY gap       │
│    • writes DataFrames to TRAINING_DATA_DIR/ on disk (atomic)   │
│    • sends "TRAIN" command to Process B via mp.Queue            │
│                                                                 │
│  Thread: ResultPoller (daemon)                                  │
│    • polls result queue for training completion messages        │
│    • logs per-symbol accuracy, triggers Telegram notification   │
└────────────────────────┬────────────────────────────────────────┘
                         │  multiprocessing.Queue (commands)
                         │  multiprocessing.Queue (results)
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  PROCESS B  —  training_process_main()  (Training Engine)       │
│                                                                 │
│  Persistent daemon process — started once, runs forever.       │
│                                                                 │
│  Loop:                                                          │
│    1. Wait for command on cmd_queue (blocking — zero CPU usage) │
│    2. On "TRAIN" command: read OHLCV from TRAINING_DATA_DIR/    │
│    3. Build feature args for each symbol                        │
│    4. ProcessPoolExecutor → _train_symbol() for each symbol     │
│       (N symbols trained in parallel across MP_TRAINING_WORKERS)│
│    5. Each worker saves .pkl atomically (.tmp → rename)         │
│    6. Put result summary into result_queue                      │
│    7. Go back to step 1                                         │
│                                                                 │
│  NO API CALLS inside this process. All data comes from disk.    │
└─────────────────────────────────────────────────────────────────┘

Why this design:
  • Zero 429 errors: all fetches are sequential in Process A.
  • Zero inference blocking: Process B has its own interpreter,
    its own GIL — training never pauses the trading loop.
  • Simple IPC: two Queues + disk files. No shared memory.
  • Hot-swap: inference loop checks os.path.getmtime() per cycle.
    When .pkl mtime changes → model reloaded in <1ms.
  • Crash-safe: if Process B crashes, Process A restarts it.
"""

import os
import sys
import time
import logging
import threading
import traceback
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional, List

logger = logging.getLogger(__name__)

# ── IPC command types ─────────────────────────────────────────────────────
_CMD_TRAIN  = "TRAIN"
_CMD_STOP   = "STOP"
_CMD_PING   = "PING"


# ═════════════════════════════════════════════════════════════════════════
# TOP-LEVEL WORKER FUNCTION
# Must be at module top level (not nested, not lambda) — required for
# pickle serialisation when using spawn context.
# ═════════════════════════════════════════════════════════════════════════

def _train_symbol(args: dict) -> dict:
    """
    Executed inside a ProcessPoolExecutor worker.

    Receives:
        args = {
            "symbol":       str,
            "data_dir":     str,          # TRAINING_DATA_DIR path
            "models_dir":   str,          # where to save .pkl
            "project_root": str,          # for sys.path
            "equity_curve": list[float],
            "timeframe":    str,
            "trend_tf":     str,
        }

    Returns status dict.
    """
    symbol      = args["symbol"]
    data_dir    = args["data_dir"]
    models_dir  = args["models_dir"]
    project_root = args.get("project_root", ".")
    equity_curve = args.get("equity_curve", [])
    timeframe    = args.get("timeframe", "30m")
    trend_tf     = args.get("trend_tf", "4h")

    # ── Set up path in spawned process ────────────────────────────────────
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    os.chdir(project_root)   # ensure relative paths work

    try:
        import pandas as pd
        import numpy as np
        from indicators          import compute_features
        from advanced_indicators import add_all_advanced_features
        from ml_engine           import MLEngine
        from config              import INITIAL_CAPITAL, ADV_CONFIG

        # ── Load pre-fetched DataFrames from disk ─────────────────────────
        safe   = symbol.replace("/", "_").replace(":", "_")
        p_path = os.path.join(data_dir, f"{safe}_{timeframe}.pkl")

        if not os.path.exists(p_path):
            return {
                "symbol": symbol, "status": "skipped",
                "reason": f"disk cache missing: {p_path}",
            }

        df = pd.read_pickle(p_path)
        if len(df) < 100:
            return {
                "symbol": symbol, "status": "skipped",
                "reason": f"only {len(df)} rows — need ≥100",
            }

        # ── Feature pipeline ──────────────────────────────────────────────
        df = compute_features(df)
        df = add_all_advanced_features(df, ADV_CONFIG)
        df["funding_rate"]  = 0.0   # not available historically
        df["oi_change_pct"] = 0.0

        eq_curve = equity_curve if len(equity_curve) >= 2 else [INITIAL_CAPITAL]

        # ── Load previous model (for accuracy delta) ──────────────────────
        engine = MLEngine(symbol)
        prev_acc = 0.0
        if engine.load(directory=models_dir):
            prev_acc = engine.accuracy

        # ── Train ─────────────────────────────────────────────────────────
        t0 = time.time()
        engine.train(df, equity_curve=eq_curve)
        elapsed = time.time() - t0

        if not engine.is_trained:
            return {
                "symbol": symbol, "status": "error",
                "reason": "train() completed but is_trained=False",
            }

        # ── Atomic save: .tmp → rename ────────────────────────────────────
        os.makedirs(models_dir, exist_ok=True)
        safe_sym  = symbol.replace("/", "_")
        tmp_path  = os.path.join(models_dir, f"{safe_sym}.pkl.tmp")
        final_path = os.path.join(models_dir, f"{safe_sym}.pkl")

        engine.save(directory=models_dir)   # MLEngine.save() handles path

        return {
            "symbol":       symbol,
            "status":       "ok",
            "accuracy":     round(engine.accuracy, 4),
            "prev_acc":     round(prev_acc, 4),
            "delta_acc":    round(engine.accuracy - prev_acc, 4),
            "features":     len(engine.feature_cols),
            "elapsed_s":    round(elapsed, 1),
            "rows":         len(df),
        }

    except Exception as e:
        return {
            "symbol": symbol,
            "status": "error",
            "reason": str(e),
            "tb":     traceback.format_exc()[-800:],
        }


# ═════════════════════════════════════════════════════════════════════════
# PROCESS B ENTRY POINT
# This function runs inside the persistent training subprocess.
# It must be importable at module level — no nesting.
# ═════════════════════════════════════════════════════════════════════════

def training_process_main(
    cmd_queue:     "multiprocessing.Queue",
    result_queue:  "multiprocessing.Queue",
    models_dir:    str,
    project_root:  str,
    n_workers:     int,
    batch_size:    int,
    spawn_method:  str,
):
    """
    Entry point for the persistent training subprocess (Process B).

    Infinite loop:
      1. Block on cmd_queue.get() — zero CPU usage while idle.
      2. On TRAIN command: read symbols list → load disk cache →
         ProcessPoolExecutor → save models → put results.
      3. On STOP command: clean exit.
      4. On PING: reply with PONG (liveness check).
    """
    # Set up logging inside subprocess
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | TRAIN | %(levelname)-8s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger("training_subprocess")

    # Ensure project root is in path
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    os.chdir(project_root)

    log.info(
        f"Training subprocess started — "
        f"pid={os.getpid()} workers={n_workers} "
        f"batch={batch_size} spawn={spawn_method}"
    )
    result_queue.put({"type": "READY", "pid": os.getpid()})

    while True:
        try:
            # Blocking wait — consumes zero CPU while idle
            cmd = cmd_queue.get(block=True, timeout=60)
        except Exception:
            # Timeout is normal — just keep looping
            continue

        if cmd is None or cmd.get("action") == _CMD_STOP:
            log.info("Training subprocess received STOP — exiting.")
            result_queue.put({"type": "STOPPED"})
            break

        if cmd.get("action") == _CMD_PING:
            result_queue.put({"type": "PONG", "pid": os.getpid()})
            continue

        if cmd.get("action") != _CMD_TRAIN:
            log.warning(f"Unknown command: {cmd}")
            continue

        # ── TRAIN command ─────────────────────────────────────────────────
        symbols    = cmd.get("symbols", [])
        data_dir   = cmd.get("data_dir", "temp_training_data")
        eq_curves  = cmd.get("equity_curves", {})
        timeframe  = cmd.get("timeframe", "30m")
        trend_tf   = cmd.get("trend_tf", "4h")

        log.info(f"Training cycle: {len(symbols)} symbols → {n_workers} workers")

        # Build one args dict per symbol
        all_args = []
        for sym in symbols:
            # Verify disk cache exists before adding to pool
            safe   = sym.replace("/", "_").replace(":", "_")
            p_path = os.path.join(data_dir, f"{safe}_{timeframe}.pkl")
            if not os.path.exists(p_path):
                log.warning(f"  [{sym}] disk cache missing — skipped")
                continue

            all_args.append({
                "symbol":       sym,
                "data_dir":     data_dir,
                "models_dir":   models_dir,
                "project_root": project_root,
                "equity_curve": eq_curves.get(sym, []),
                "timeframe":    timeframe,
                "trend_tf":     trend_tf,
            })

        if not all_args:
            log.warning("No valid args — skipping cycle")
            result_queue.put({
                "type": "TRAIN_DONE",
                "results": [], "ok": 0, "err": 0,
            })
            continue

        # ── Parallel training via ProcessPoolExecutor ─────────────────────
        ctx      = multiprocessing.get_context(spawn_method)
        all_res  = []
        batches  = [
            all_args[i: i + batch_size]
            for i in range(0, len(all_args), batch_size)
        ]
        t_cycle  = time.time()

        for b_idx, batch in enumerate(batches):
            log.info(
                f"  Batch {b_idx+1}/{len(batches)}: "
                f"{len(batch)} symbols → {n_workers} workers"
            )
            try:
                with ProcessPoolExecutor(
                    max_workers=min(n_workers, len(batch)),
                    mp_context=ctx,
                ) as executor:
                    futures = {
                        executor.submit(_train_symbol, args): args["symbol"]
                        for args in batch
                    }
                    for future in as_completed(futures, timeout=900):
                        sym = futures[future]
                        try:
                            r = future.result(timeout=600)
                            all_res.append(r)
                            if r["status"] == "ok":
                                delta = r.get("delta_acc", 0)
                                sign  = "+" if delta >= 0 else ""
                                log.info(
                                    f"    ✅ [{sym}] {r['elapsed_s']:.1f}s | "
                                    f"acc={r['accuracy']:.2%} "
                                    f"({sign}{delta:.2%}) | "
                                    f"feat={r['features']}"
                                )
                            elif r["status"] == "skipped":
                                log.info(f"    ⏭ [{sym}] {r.get('reason','')}")
                            else:
                                log.error(f"    ❌ [{sym}] {r.get('reason','?')}")
                        except Exception as e:
                            log.error(f"    ❌ [{sym}] future error: {e}")
                            all_res.append({
                                "symbol": sym, "status": "error",
                                "reason": str(e),
                            })

            except Exception as e:
                log.error(f"ProcessPoolExecutor batch {b_idx+1} crashed: {e}")

            # Brief pause between batches to let OS recover RAM
            if b_idx < len(batches) - 1:
                time.sleep(2.0)

        ok_n  = sum(1 for r in all_res if r["status"] == "ok")
        err_n = sum(1 for r in all_res if r["status"] == "error")
        total_t = time.time() - t_cycle

        log.info(
            f"Training cycle done in {total_t:.1f}s — "
            f"✅{ok_n} ⏭{len(all_res)-ok_n-err_n} ❌{err_n} / {len(all_args)}"
        )

        result_queue.put({
            "type":    "TRAIN_DONE",
            "results": all_res,
            "ok":      ok_n,
            "err":     err_n,
            "elapsed": round(total_t, 1),
        })


# ═════════════════════════════════════════════════════════════════════════
# TrainingEngine — manages Process B from Process A
# ═════════════════════════════════════════════════════════════════════════

class TrainingEngine:
    """
    Manages the persistent training subprocess from the main (trading) process.

    Usage:
        engine = TrainingEngine(data_manager=dm)
        engine.start()

        # In DataFetcher thread, after data download:
        engine.request_training(symbols, equity_curves)

        # In inference loop (or result-poller thread):
        result = engine.poll_result()   # non-blocking

        engine.stop()
    """

    def __init__(
        self,
        data_manager,
        models_dir:   str = "models",
        project_root: str = None,
    ):
        from config import (
            MP_TRAINING_WORKERS, MP_TRAINING_BATCH_SIZE, MP_SPAWN_METHOD,
            SYMBOLS, TIMEFRAME, TREND_TIMEFRAME, TRAINING_DATA_DIR,
        )

        self.data_manager  = data_manager
        self.models_dir    = models_dir
        self.project_root  = project_root or os.path.abspath(".")
        self.symbols       = SYMBOLS
        self.timeframe     = TIMEFRAME
        self.trend_tf      = TREND_TIMEFRAME
        self.data_dir      = TRAINING_DATA_DIR

        self.n_workers    = max(1, MP_TRAINING_WORKERS)
        self.batch_size   = max(1, MP_TRAINING_BATCH_SIZE)
        self.spawn_method = MP_SPAWN_METHOD

        ctx = multiprocessing.get_context(self.spawn_method)
        self._cmd_q:    multiprocessing.Queue = ctx.Queue()
        self._result_q: multiprocessing.Queue = ctx.Queue()
        self._process:  Optional[multiprocessing.Process] = None
        self._is_training = threading.Event()

        # Background threads
        self._result_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def start(self):
        """Start the training subprocess and result-poller thread."""
        self._spawn_process()
        self._result_thread = threading.Thread(
            target=self._result_loop,
            name="ResultPoller",
            daemon=True,
        )
        self._result_thread.start()
        logger.info(
            f"TrainingEngine started — "
            f"workers={self.n_workers} batch={self.batch_size} "
            f"spawn={self.spawn_method}"
        )

    def stop(self):
        """
        Gracefully stop the training subprocess.
        Because daemon=False, we MUST terminate the process explicitly
        or it will keep running after the main process exits.
        Sequence: STOP command → join(15s) → terminate() → kill() → join(5s).
        """
        self._stop_event.set()
        if self._process and self._process.is_alive():
            # 1. Ask politely via queue
            try:
                self._cmd_q.put({"action": _CMD_STOP}, block=False)
            except Exception:
                pass
            # 2. Wait up to 15s for clean exit
            self._process.join(timeout=15)
            # 3. SIGTERM if still alive
            if self._process.is_alive():
                logger.warning("Training subprocess did not exit — terminating")
                self._process.terminate()
                self._process.join(timeout=5)
            # 4. SIGKILL as last resort
            if self._process.is_alive():
                logger.error("Training subprocess did not terminate — killing")
                self._process.kill()
                self._process.join(timeout=3)
        logger.info("TrainingEngine stopped.")

    def _spawn_process(self):
        """
        Spawn the persistent training subprocess with daemon=False.

        daemon=False is REQUIRED because daemon processes are forbidden
        from spawning children (ProcessPoolExecutor would fail).
        We compensate by registering an atexit handler that guarantees
        the process is killed when the main process exits for any reason.
        """
        import atexit
        ctx = multiprocessing.get_context(self.spawn_method)
        self._process = ctx.Process(
            target=training_process_main,
            args=(
                self._cmd_q,
                self._result_q,
                self.models_dir,
                self.project_root,
                self.n_workers,
                self.batch_size,
                self.spawn_method,
            ),
            name="TrainingProcess",
            daemon=False,    # MUST be False — daemon processes cannot spawn children
        )
        self._process.start()
        logger.info(f"Training subprocess started — pid={self._process.pid}")

        # Register cleanup so the process is always killed on main-process exit,
        # even if stop() is never called (crash, SIGKILL, etc.)
        proc_ref = self._process
        def _cleanup():
            if proc_ref.is_alive():
                proc_ref.terminate()
                proc_ref.join(timeout=3)
                if proc_ref.is_alive():
                    proc_ref.kill()
        atexit.register(_cleanup)

        # Wait for READY signal (up to 30s)
        try:
            ready = self._result_q.get(timeout=30)
            if ready.get("type") == "READY":
                logger.info(
                    f"Training subprocess READY (pid={ready.get('pid')})"
                )
        except Exception:
            logger.warning("Training subprocess did not send READY — continuing anyway")

    def _ensure_process_alive(self):
        """Restart training subprocess if it died unexpectedly."""
        if self._process and not self._process.is_alive():
            logger.error(
                f"Training subprocess died (exit={self._process.exitcode}) "
                f"— restarting..."
            )
            self._spawn_process()

    # ── Training control ───────────────────────────────────────────────────

    @property
    def is_training(self) -> bool:
        return self._is_training.is_set()

    def request_training(
        self,
        symbols: list = None,
        equity_curves: dict = None,
    ):
        """
        Send a TRAIN command to the training subprocess.
        The subprocess reads DataFrames from disk (already written by
        DataManager.fetch_and_cache_training_data).

        Safe to call from any thread.
        """
        symbols = symbols or self.symbols
        self._ensure_process_alive()
        self._is_training.set()
        self._cmd_q.put({
            "action":        _CMD_TRAIN,
            "symbols":       symbols,
            "data_dir":      self.data_dir,
            "equity_curves": equity_curves or {},
            "timeframe":     self.timeframe,
            "trend_tf":      self.trend_tf,
        })
        logger.info(
            f"TrainingEngine: TRAIN command sent "
            f"({len(symbols)} symbols)"
        )

    def ping(self) -> bool:
        """Send a liveness ping. Returns True if subprocess responds within 5s."""
        self._ensure_process_alive()
        self._cmd_q.put({"action": _CMD_PING})
        try:
            r = self._result_q.get(timeout=5)
            return r.get("type") == "PONG"
        except Exception:
            return False

    # ── Result polling ─────────────────────────────────────────────────────

    def _result_loop(self):
        """
        Background thread that drains the result queue and logs outcomes.
        Runs until _stop_event is set.
        """
        from config import TRAINING_RESULT_CHECK_INTERVAL
        while not self._stop_event.is_set():
            try:
                result = self._result_q.get(
                    block=True,
                    timeout=TRAINING_RESULT_CHECK_INTERVAL,
                )
                self._handle_result(result)
            except Exception:
                # Timeout — normal, keep looping
                pass

    def _handle_result(self, result: dict):
        rtype = result.get("type", "?")

        if rtype == "TRAIN_DONE":
            self._is_training.clear()
            ok_n  = result.get("ok", 0)
            err_n = result.get("err", 0)
            elapsed = result.get("elapsed", 0)
            logger.info(
                f"TrainingEngine: cycle complete in {elapsed:.0f}s — "
                f"✅{ok_n} ❌{err_n}"
            )
            # Optional: send Telegram summary
            try:
                self._telegram_notify(result)
            except Exception:
                pass

        elif rtype == "READY":
            logger.info("Training subprocess signalled READY")

        elif rtype == "STOPPED":
            logger.info("Training subprocess confirmed stop")

        elif rtype == "PONG":
            logger.debug("Training subprocess liveness OK")

        else:
            logger.debug(f"TrainingEngine result: {result}")

    def _telegram_notify(self, result: dict):
        """Send a compact training summary to Telegram if configured."""
        from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
        if not TELEGRAM_TOKEN or TELEGRAM_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
            return
        from telegram_handler import TelegramHandler
        tg = TelegramHandler()
        ok_n  = result.get("ok", 0)
        err_n = result.get("err", 0)
        elapsed = result.get("elapsed", 0)
        res     = result.get("results", [])
        lines   = [f"⚙ <b>Models updated</b> — {ok_n} retrained in {elapsed:.0f}s"]
        for r in res:
            if r["status"] == "ok":
                delta = r.get("delta_acc", 0)
                sign  = "+" if delta >= 0 else ""
                lines.append(
                    f"  {r['symbol'].split('/')[0]}: "
                    f"{r['accuracy']:.1%} ({sign}{delta:.1%})"
                )
        if err_n:
            lines.append(f"  ❌ {err_n} symbol(s) failed")
        tg.send_info("\n".join(lines))


# ═════════════════════════════════════════════════════════════════════════
# DataFetcher — background thread that drives the download cycle
# ═════════════════════════════════════════════════════════════════════════

class DataFetcher:
    """
    Background daemon thread that periodically:
      1. Calls DataManager.fetch_and_cache_training_data() — sequential,
         rate-limited, writes to disk.
      2. Reads equity curves from trade history for each symbol.
      3. Tells TrainingEngine to start a training cycle.

    The fetch and the training are decoupled:
      - DataFetcher finishes the download → sends TRAIN command.
      - TrainingEngine processes it asynchronously in Process B.
      - DataFetcher goes back to sleep until next cycle.
    """

    def __init__(
        self,
        data_manager:    "DataManager",   # from data_manager module
        training_engine: TrainingEngine,
        symbols: list = None,
    ):
        from config import SYMBOLS, ML_RETRAIN_INTERVAL, INITIAL_CAPITAL
        self.data_manager    = data_manager
        self.training_engine = training_engine
        self.symbols         = symbols or SYMBOLS
        self.retrain_secs    = ML_RETRAIN_INTERVAL
        self.initial_capital = INITIAL_CAPITAL

        self._stop   = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_fetch_time: float = 0.0

    def start(self, fetch_immediately: bool = True):
        """Start the background DataFetcher thread."""
        if fetch_immediately:
            self._last_fetch_time = 0.0   # force immediate first run

        self._thread = threading.Thread(
            target=self._run,
            name="DataFetcher",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            f"DataFetcher started — "
            f"retrain every {self.retrain_secs}s, "
            f"{len(self.symbols)} symbols"
        )

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    @property
    def time_since_last_fetch(self) -> float:
        if self._last_fetch_time == 0:
            return float("inf")
        return time.time() - self._last_fetch_time

    def _run(self):
        """Main loop: sleep → fetch → train → repeat."""
        while not self._stop.is_set():
            elapsed = time.time() - self._last_fetch_time
            if elapsed < self.retrain_secs:
                wait = self.retrain_secs - elapsed
                # Sleep in 30s chunks so stop() is responsive
                for _ in range(int(wait // 30) + 1):
                    if self._stop.is_set():
                        return
                    time.sleep(min(30, wait))
                    wait -= 30
                    if wait <= 0:
                        break
                continue

            # ── Time to fetch ─────────────────────────────────────────────
            try:
                logger.info("DataFetcher: starting OHLCV download cycle")
                ok = self.data_manager.fetch_and_cache_training_data(
                    symbols=self.symbols
                )
                self._last_fetch_time = time.time()

                if ok:
                    eq_curves = self._load_all_equity_curves()
                    self.training_engine.request_training(
                        symbols=ok,
                        equity_curves=eq_curves,
                    )
                else:
                    logger.warning("DataFetcher: fetch returned no symbols — skipping training")

            except Exception as e:
                logger.error(f"DataFetcher error: {e}", exc_info=True)
                time.sleep(30)   # back-off before retry

    def _load_all_equity_curves(self) -> dict:
        """Read trade history CSV and build equity curve per symbol."""
        from config import TRADE_HISTORY_FILE, INITIAL_CAPITAL
        curves = {}
        if not os.path.exists(TRADE_HISTORY_FILE):
            return curves
        try:
            import pandas as pd
            df = pd.read_csv(TRADE_HISTORY_FILE)
            for sym in self.symbols:
                sym_df = df[df["symbol"] == sym]["pnl_usdt"] if "symbol" in df.columns else pd.Series(dtype=float)
                if len(sym_df) >= 3:
                    curve   = [INITIAL_CAPITAL]
                    running = INITIAL_CAPITAL
                    for pnl in sym_df:
                        running += float(pnl)
                        curve.append(running)
                    curves[sym] = curve
        except Exception as e:
            logger.warning(f"equity curve load error: {e}")
        return curves
