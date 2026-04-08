"""
walk_forward.py — Walk-Forward Backtesting Module
══════════════════════════════════════════════════
Implements honest walk-forward optimization to verify that the bot's
win rate is genuine rather than the result of overfitting.

Based on:
  - Lopez de Prado (2018) "Advances in Financial Machine Learning" — Ch 7
  - Ang & Timmermann (2012) "Regime Changes and Financial Markets"

Usage:
    python walk_forward.py

The script:
  1. Loads real OHLCV data for each symbol from Bitget (or from CSV cache)
  2. Runs rolling walk-forward windows (train → test → roll forward)
  3. Trains the full stacking ML engine on each training window
  4. Evaluates on the held-out test window with the live signal logic
  5. Computes per-regime performance breakdown
  6. Reports in-sample vs out-of-sample win rates side by side
  7. Sends a summary to Telegram

Key output:
  - If OOS win rate is close to IS win rate → model is generalising ✅
  - If OOS is much lower → model is overfitting → reduce features/complexity
"""

import os
import sys
import logging
import csv
from datetime import datetime, timezone
from collections import defaultdict

import numpy as np
import pandas as pd

# Allow running standalone from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SYMBOLS, TIMEFRAME, INITIAL_CAPITAL, TRADE_HISTORY_FILE, LOG_LEVEL,
    ADV_CONFIG, ML_LOOKBACK, ML_PURGE_EMBARGO,
)
from indicators import compute_features, detect_regime
from ml_engine import MLEngine, purged_cv_splits
from price_action import add_all_price_action_features
from advanced_indicators import add_all_advanced_features
from risk_metrics import build_risk_report

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("walk_forward")


# ── Configuration ─────────────────────────────────────────────────────────

WF_CONFIG = {
    "train_window":   400,    # Candles per training fold
    "test_window":    100,    # Candles per test fold (25% of train)
    "step":           50,     # Roll forward by this many candles each fold
    "n_folds":        6,      # Number of walk-forward folds
    "forward_bars":   3,      # Candles ahead for labelling (must match ml_engine.py)
    "threshold":      0.003,  # Return threshold for LONG label (must match ml_engine.py)
    "output_csv":     "walk_forward_results.csv",
}


# ── Data loading ──────────────────────────────────────────────────────────

def load_ohlcv(symbol: str, limit: int = 2000) -> pd.DataFrame | None:
    """Load OHLCV via BitgetClient. Falls back to cached CSV if offline."""
    try:
        from bitget_client import BitgetClient
        client = BitgetClient()
        raw = client.fetch_ohlcv(symbol, TIMEFRAME, limit=limit)
        if not raw or len(raw) < 200:
            return None
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms")
        df.set_index("ts", inplace=True)
        return df
    except Exception as e:
        logger.warning(f"[{symbol}] OHLCV load failed: {e}")
        return None


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply full feature pipeline."""
    df = compute_features(df)
    df = add_all_advanced_features(df, ADV_CONFIG)
    df = add_all_price_action_features(df)
    df["funding_rate"]  = 0.0   # zero-fill for backtesting (no historical funding)
    df["oi_change_pct"] = 0.0
    return df


# ── Label generation (must match ml_engine.py exactly) ───────────────────

def make_labels(df: pd.DataFrame,
                forward_bars: int = WF_CONFIG["forward_bars"],
                threshold:    float = WF_CONFIG["threshold"]) -> pd.Series:
    fwd = df["close"].shift(-forward_bars) / df["close"] - 1
    return (fwd > threshold).astype(int)


# ── Single fold evaluation ────────────────────────────────────────────────

def evaluate_fold(symbol: str, df_full: pd.DataFrame,
                  train_start: int, train_end: int,
                  test_start: int, test_end: int,
                  embargo: int = ML_PURGE_EMBARGO) -> dict:
    """
    Train on [train_start:train_end], evaluate on [test_start:test_end].
    Returns dict of metrics.
    """
    # Apply embargo between train and test
    real_train_end = min(train_end, test_start - embargo)
    if real_train_end <= train_start + 60:
        return {}

    df_train = df_full.iloc[train_start:real_train_end].copy()
    df_test  = df_full.iloc[test_start:test_end].copy()

    if len(df_train) < 60 or len(df_test) < 10:
        return {}

    # Train ML engine
    engine = MLEngine(f"{symbol}_wf_temp")
    engine.train(df_train, equity_curve=[INITIAL_CAPITAL])
    if not engine.is_trained:
        return {}

    # In-sample accuracy
    labels_train = make_labels(df_train)
    is_available = [c for c in engine.feature_cols if c in df_train.columns]
    X_train_df   = df_train[is_available].copy()
    mask_is      = X_train_df.notna().all(axis=1) & labels_train.notna()
    if mask_is.sum() > 10:
        from sklearn.metrics import accuracy_score
        X_is  = engine.scaler.transform(X_train_df[mask_is].values)
        y_is  = labels_train[mask_is].values
        preds = engine.rf.predict(X_is)
        is_acc = float(accuracy_score(y_is, preds))
    else:
        is_acc = 0.0

    # Out-of-sample prediction + evaluate
    labels_test = make_labels(df_test)
    correct = 0
    total   = 0
    regime_results = defaultdict(lambda: {"correct": 0, "total": 0})

    for i in range(len(df_test) - WF_CONFIG["forward_bars"]):
        try:
            row_df   = df_test.iloc[:i+1]
            if len(row_df) < 5:
                continue
            pred     = engine.predict(row_df)
            signal   = pred["signal"]
            true_lbl = int(labels_test.iloc[i])

            if signal == "WAIT":
                continue

            # Regime at this bar
            regime_info = detect_regime(row_df)
            regime      = regime_info["regime"]

            pred_lbl = 1 if signal == "LONG" else 0
            hit = (pred_lbl == true_lbl)
            correct += int(hit)
            total   += 1
            regime_results[regime]["correct"] += int(hit)
            regime_results[regime]["total"]   += 1

        except Exception:
            continue

    oos_wr = correct / total if total > 0 else 0.0

    return {
        "train_start":    train_start,
        "train_end":      real_train_end,
        "test_start":     test_start,
        "test_end":       test_end,
        "is_accuracy":    is_acc,
        "oos_win_rate":   oos_wr,
        "oos_signals":    total,
        "overfit_gap":    is_acc - oos_wr,
        "regime_results": dict(regime_results),
        "feature_count":  len(engine.feature_cols),
    }


# ── Walk-forward runner ───────────────────────────────────────────────────

def run_walk_forward(symbol: str, df_full: pd.DataFrame) -> list:
    """
    Run multiple rolling walk-forward folds.
    Returns list of fold result dicts.
    """
    cfg        = WF_CONFIG
    n          = len(df_full)
    train_w    = cfg["train_window"]
    test_w     = cfg["test_window"]
    step       = cfg["step"]
    n_folds    = cfg["n_folds"]
    embargo    = ML_PURGE_EMBARGO

    results = []
    fold_start = 0

    for fold_idx in range(n_folds):
        train_start = fold_start
        train_end   = fold_start + train_w
        test_start  = train_end + embargo
        test_end    = test_start + test_w

        if test_end > n:
            logger.info(f"[{symbol}] Fold {fold_idx+1}: not enough data. Stopping.")
            break

        logger.info(
            f"[{symbol}] Fold {fold_idx+1}/{n_folds} | "
            f"Train [{train_start}:{train_end}] ({train_w} bars) | "
            f"Test [{test_start}:{test_end}] ({test_w} bars)"
        )

        result = evaluate_fold(
            symbol, df_full,
            train_start, train_end,
            test_start, test_end,
            embargo=embargo,
        )
        if result:
            result["fold"]  = fold_idx + 1
            result["symbol"] = symbol
            results.append(result)
            logger.info(
                f"  IS accuracy: {result['is_accuracy']:.2%} | "
                f"OOS win rate: {result['oos_win_rate']:.2%} | "
                f"Gap: {result['overfit_gap']:+.2%} | "
                f"Signals: {result['oos_signals']}"
            )
            # Per-regime breakdown
            for regime, rr in result["regime_results"].items():
                if rr["total"] > 0:
                    wr = rr["correct"] / rr["total"]
                    logger.info(f"    Regime {regime}: WR={wr:.2%} ({rr['total']} signals)")

        fold_start += step

    return results


# ── Report ────────────────────────────────────────────────────────────────

def print_summary(all_results: list):
    if not all_results:
        print("\n⚠ No walk-forward results — check data and config.\n")
        return

    df = pd.DataFrame(all_results)

    print("\n" + "═" * 70)
    print("  WALK-FORWARD BACKTESTING REPORT")
    print("═" * 70)
    print(f"  Symbols tested : {df['symbol'].nunique()}")
    print(f"  Total folds    : {len(df)}")
    print(f"  Total OOS signals: {df['oos_signals'].sum()}")
    print()

    for sym in df["symbol"].unique():
        sub = df[df["symbol"] == sym]
        avg_is  = sub["is_accuracy"].mean()
        avg_oos = sub["oos_win_rate"].mean()
        avg_gap = sub["overfit_gap"].mean()
        total_sig = sub["oos_signals"].sum()

        print(f"  {sym}")
        print(f"    IS accuracy (avg):  {avg_is:.2%}")
        print(f"    OOS win rate (avg): {avg_oos:.2%}  ← this is the real number")
        print(f"    Overfit gap:        {avg_gap:+.2%}  {'✅ OK' if abs(avg_gap) < 0.08 else '⚠ High'}")
        print(f"    OOS signals:        {total_sig}")

        # Interpretation
        if avg_oos >= 0.60:
            verdict = "✅ Strong — genuine edge detected"
        elif avg_oos >= 0.52:
            verdict = "⚠ Moderate — usable but monitor closely"
        else:
            verdict = "❌ Weak — model may be overfitting or market too random"
        print(f"    Verdict: {verdict}")
        print()

    # Regime aggregate
    regime_agg = defaultdict(lambda: {"correct": 0, "total": 0})
    for row in all_results:
        for regime, rr in row.get("regime_results", {}).items():
            regime_agg[regime]["correct"] += rr["correct"]
            regime_agg[regime]["total"]   += rr["total"]

    if regime_agg:
        print("  Regime Performance Breakdown:")
        for regime, rr in sorted(regime_agg.items()):
            if rr["total"] > 0:
                wr = rr["correct"] / rr["total"]
                rec = "✅ Trade" if wr >= 0.55 else ("⚠ Reduce" if wr >= 0.48 else "❌ Skip")
                print(f"    {regime:20s}: WR={wr:.2%}  ({rr['total']} signals)  {rec}")
    print("═" * 70)


def save_results(all_results: list, path: str = WF_CONFIG["output_csv"]):
    if not all_results:
        return
    rows = []
    for r in all_results:
        row = {k: v for k, v in r.items() if k != "regime_results"}
        for regime, rr in r.get("regime_results", {}).items():
            wr = rr["correct"] / rr["total"] if rr["total"] > 0 else 0
            row[f"wr_{regime.lower()[:8]}"] = round(wr, 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info(f"Results saved to {path}")


def send_telegram_summary(all_results: list):
    """Optional: send walk-forward summary to Telegram."""
    try:
        from telegram_handler import TelegramHandler
        tg = TelegramHandler()
        if not tg.enabled or not all_results:
            return
        df     = pd.DataFrame(all_results)
        lines  = ["📊 <b>Walk-Forward Backtest Results</b>"]
        for sym in df["symbol"].unique():
            sub     = df[df["symbol"] == sym]
            avg_oos = sub["oos_win_rate"].mean()
            avg_gap = sub["overfit_gap"].mean()
            icon    = "✅" if avg_oos >= 0.58 else ("⚠" if avg_oos >= 0.52 else "❌")
            lines.append(
                f"{icon} {sym}: OOS WR={avg_oos:.1%} | Gap={avg_gap:+.1%}"
            )
        tg.send_info("\n".join(lines))
    except Exception as e:
        logger.warning(f"Telegram summary failed: {e}")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    logger.info("═" * 60)
    logger.info("  WALK-FORWARD BACKTEST — Honest OOS Evaluation")
    logger.info(f"  Config: {WF_CONFIG['n_folds']} folds | "
                f"train={WF_CONFIG['train_window']} | "
                f"test={WF_CONFIG['test_window']} | "
                f"embargo={ML_PURGE_EMBARGO}")
    logger.info("═" * 60)

    all_results = []

    for symbol in SYMBOLS:
        logger.info(f"\n{'─'*50}")
        logger.info(f"Symbol: {symbol}")
        logger.info(f"{'─'*50}")

        df_raw = load_ohlcv(
            symbol,
            limit=WF_CONFIG["train_window"] * WF_CONFIG["n_folds"] +
                  WF_CONFIG["test_window"] + 200
        )
        if df_raw is None:
            logger.warning(f"[{symbol}] No data — skipping.")
            continue

        try:
            df_full = prepare_features(df_raw)
        except Exception as e:
            logger.error(f"[{symbol}] Feature prep failed: {e}")
            continue

        results = run_walk_forward(symbol, df_full)
        all_results.extend(results)

    print_summary(all_results)
    save_results(all_results)
    send_telegram_summary(all_results)


if __name__ == "__main__":
    main()
