"""
ml_engine.py — Stacking ML Ensemble with Reward/Penalty Feedback
═════════════════════════════════════════════════════════════════
Architecture:
  Layer 1 — Base models (XGBoost, RandomForest, LightGBM, TemporalMLP)
  Layer 2 — Meta-learner (LogisticRegression or XGBoost)
  + Feature importance pruning
  + Purged cross-validation (Lopez de Prado 2018)
  + ML Reward/Penalty feedback from live closed trades
  + PKL / ONNX model persistence
"""

import numpy as np
import pandas as pd
import logging
import time
import pickle
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.base import BaseEstimator, ClassifierMixin

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
    XGB_AVAILABLE = False
    logging.warning("XGBoost not installed — using GradientBoosting fallback.")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    logging.warning("LightGBM not installed. Run: pip install lightgbm")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
    tf.get_logger().setLevel('ERROR')
except ImportError:
    TF_AVAILABLE = False
    logging.warning("TensorFlow not installed — using MLP fallback for temporal model. Run: pip install tensorflow")

# ── ONNX availability ─────────────────────────────────────────────────────────
_ONNX_RT_AVAILABLE  = False
_SKL2ONNX_AVAILABLE = False
try:
    import onnxruntime as ort
    _ONNX_RT_AVAILABLE = True
except ImportError:
    pass
try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    _SKL2ONNX_AVAILABLE = True
except ImportError:
    pass

from config import (
    ML_LOOKBACK, ML_CONFIDENCE_THRESHOLD, ML_RETRAIN_INTERVAL,
    ML_USE_LIGHTGBM, ML_USE_TEMPORAL_MODEL, ML_META_LEARNER,
    ML_TEMPORAL_LAGS, ML_FEATURE_IMPORTANCE_THRESHOLD, ML_MIN_FEATURES_AFTER_PRUNE,
    ML_STACKING_FOLDS, ML_PURGE_EMBARGO,
    WEEKEND_ML_CONFIDENCE,
    ML_REWARD_WIN, ML_PENALTY_LOSS, ML_FEEDBACK_WINDOW, ML_FEEDBACK_RETRAIN,
    MODEL_FORMAT,
)
from price_action import add_all_price_action_features, PA_FEATURE_COLS
from advanced_indicators import ADVANCED_FEATURE_COLS

logger = logging.getLogger(__name__)

# ── Feature columns ────────────────────────────────────────────────────────────

_BASE_FEATURE_COLS = [
    "ema_diff", "ema_cross", "rsi", "rsi_prev",
    "macd_line", "macd_signal", "macd_hist", "macd_cross",
    "bb_width", "bb_pct",
    "atr_pct", "vol_ratio", "vol_surge",
    "stoch_k", "stoch_d", "williams_r",
    "ret_3", "ret_5", "ret_10", "ret_20",
    "vol_3", "vol_5", "vol_10", "vol_20",
    "body", "upper_wick", "lower_wick", "bullish",
    "above_trend",
    "adx", "plus_di", "minus_di", "atr_ratio",
]

_EQUITY_FEATURE_COLS = [
    "eq_momentum_5", "eq_momentum_10",
    "eq_drawdown_now", "eq_recovery",
    "eq_volatility", "eq_is_recovering",
]

_MARKET_EXTRA_COLS = ["funding_rate", "oi_change_pct"]

FEATURE_COLS = (
    _BASE_FEATURE_COLS + PA_FEATURE_COLS +
    _EQUITY_FEATURE_COLS + ADVANCED_FEATURE_COLS + _MARKET_EXTRA_COLS
)


# ── Purged Cross-Validation ────────────────────────────────────────────────────

def purged_cv_splits(n_samples: int, n_splits: int, embargo: int = 5):
    fold_size = n_samples // (n_splits + 1)
    splits = []
    for i in range(n_splits):
        test_start = (i + 1) * fold_size
        test_end   = test_start + fold_size
        train_end  = max(0, test_start - embargo)
        train_idx  = np.arange(0, train_end)
        test_idx   = np.arange(test_start, min(test_end, n_samples))
        if len(train_idx) >= 30 and len(test_idx) >= 10:
            splits.append((train_idx, test_idx))
    return splits


# ── Temporal Feature Builder ───────────────────────────────────────────────────

def _build_temporal_features(X: np.ndarray, lags: int = ML_TEMPORAL_LAGS) -> np.ndarray:
    out = []
    for i in range(lags, len(X)):
        out.append(np.concatenate([X[i - lag] for lag in range(lags)]))
    return np.array(out)


# ── Model builders ─────────────────────────────────────────────────────────────

def _build_xgb():
    if XGB_AVAILABLE:
        return XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            verbosity=0, random_state=42,
        )
    from sklearn.ensemble import GradientBoostingClassifier
    return GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42,
    )


def _build_rf():
    return RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=5,
        n_jobs=1, random_state=42,
    )


def _build_lgb():
    if LGB_AVAILABLE:
        return lgb.LGBMClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, num_leaves=31,
            verbose=-1, random_state=42,
        )
    return None


class KerasLSTMClassifier(BaseEstimator, ClassifierMixin):
    """
    LSTM-based classifier wrapped in sklearn-compatible interface.
    Uses Bidirectional LSTM with attention-like dense layers.
    
    Advantages over MLP:
    - Captures temporal dependencies in sequential data
    - Bidirectional: processes sequence in both directions
    - Better at detecting patterns in time-series
    """
    
    def __init__(
        self,
        sequence_length: int = 5,
        lstm_units: int = 64,
        dropout: float = 0.3,
        epochs: int = 50,
        batch_size: int = 32,
        patience: int = 10,
        random_state: int = 42,
    ):
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state
        self.model_ = None
        self._fitted = False
        
    def _build_model(self, n_features: int) -> Sequential:
        model = Sequential([
            Bidirectional(LSTM(self.lstm_units, return_sequences=True), 
                         input_shape=(self.sequence_length, n_features)),
            Dropout(self.dropout),
            Bidirectional(LSTM(self.lstm_units // 2, return_sequences=False)),
            Dropout(self.dropout),
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(self.dropout),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return model
    
    def fit(self, X, y, **kwargs):
        if len(X) < self.sequence_length + 10:
            self._fitted = False
            return self
            
        tf.random.set_seed(self.random_state)
        import numpy as np
        np.random.seed(self.random_state)
        
        try:
            n_features = X.shape[-1]
            self.model_ = self._build_model(n_features)
            
            X_seq = self._create_sequences(X)
            y_seq = y[self.sequence_length:]
            
            split = int(len(X_seq) * 0.85)
            X_train, X_val = X_seq[:split], X_seq[split:]
            y_train, y_val = y_seq[:split], y_seq[split:]
            
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=self.patience, 
                            restore_best_weights=True, mode='min'),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, mode='min')
            ]
            
            self.model_.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=self.epochs,
                batch_size=self.batch_size,
                callbacks=callbacks,
                verbose=0
            )
            self._fitted = True
        except Exception as e:
            logger.warning(f"LSTM training failed: {e}")
            self._fitted = False
        return self
    
    def _create_sequences(self, X):
        import numpy as np
        sequences = []
        for i in range(self.sequence_length, len(X)):
            sequences.append(X[i - self.sequence_length:i])
        return np.array(sequences)
    
    def predict_proba(self, X):
        if not self._fitted or self.model_ is None:
            return np.array([[0.5, 0.5]])
        try:
            X = np.asarray(X, dtype=np.float32)
            if X.ndim == 2:
                X = X[np.newaxis, np.newaxis, :]
            elif X.ndim == 3 and X.shape[0] == 1:
                pass
            else:
                return np.array([[0.5, 0.5]])
            prob = self.model_.predict(X, verbose=0)
            short_prob = 1 - prob[0, 0]
            long_prob = prob[0, 0]
            return np.array([[short_prob, long_prob]])
        except Exception:
            return np.array([[0.5, 0.5]])
    
    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def score(self, X, y):
        pred = self.predict(X)
        return np.mean(pred == y)


def _build_temporal(input_dim: int):
    """Build temporal model: LSTM if TensorFlow available, else MLP fallback."""
    if TF_AVAILABLE:
        return KerasLSTMClassifier(
            sequence_length=ML_TEMPORAL_LAGS,
            lstm_units=64,
            dropout=0.3,
            epochs=50,
            batch_size=32,
            patience=10,
            random_state=42,
        )
    return MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation="relu",
        max_iter=300, learning_rate_init=0.001, random_state=42,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
    )


def _build_meta(meta_type: str = "logistic"):
    if meta_type == "xgboost" and XGB_AVAILABLE:
        return XGBClassifier(
            n_estimators=50, max_depth=3, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss",
            verbosity=0, random_state=42,
        )
    return LogisticRegression(C=1.0, max_iter=500, random_state=42)


# ── Main engine ────────────────────────────────────────────────────────────────

class MLEngine:
    """
    Stacking ensemble with:
      - Purged OOF meta-learning
      - Feature importance pruning
      - ML Reward/Penalty feedback from live trades
      - PKL / ONNX persistence
      - Weekend stricter confidence threshold
    """

    def __init__(self, symbol: str):
        self.symbol       = symbol
        self.scaler       = StandardScaler()
        self.scaler_temp  = StandardScaler()
        self.is_trained   = False
        self.last_trained = 0
        self.accuracy     = 0.0
        self.feature_cols: list = []
        self._pruned_cols: list = []

        self.rf       = _build_rf()
        self.xgb      = _build_xgb()
        self.lgb      = _build_lgb() if (ML_USE_LIGHTGBM and LGB_AVAILABLE) else None
        self.temporal = None
        self.meta     = _build_meta(ML_META_LEARNER)

        self._n_base = 2 + (1 if self.lgb else 0) + (1 if ML_USE_TEMPORAL_MODEL else 0)

        # ── Feedback buffer ───────────────────────────────────────────────────
        # Each entry: {"row_dict": {col: val}, "y": 0|1, "w": float}
        self._feedback_buf:       list = []
        self._feedback_new_count: int  = 0

        # ── ONNX ─────────────────────────────────────────────────────────────
        self._onnx_sessions: dict = {}
        self._use_onnx        = False

    # ── Label generation ───────────────────────────────────────────────────────

    @staticmethod
    def _make_labels(df: pd.DataFrame,
                     forward_candles: int = 3,
                     threshold: float = 0.003) -> pd.Series:
        fwd = df["close"].shift(-forward_candles) / df["close"] - 1
        return (fwd > threshold).astype(int)

    # ── Feature preparation ────────────────────────────────────────────────────

    def _prepare_X(self, df: pd.DataFrame, equity_curve: list = None) -> pd.DataFrame:
        df = add_all_price_action_features(df.copy())
        if equity_curve and len(equity_curve) > 4:
            from risk_metrics import equity_curve_features
            for k, v in equity_curve_features(equity_curve).items():
                df[k] = v
        for col in _MARKET_EXTRA_COLS:
            if col not in df.columns:
                df[col] = 0.0
        return df

    # ── Feature importance pruning ─────────────────────────────────────────────

    def _get_importances(self) -> dict:
        imps   = {}
        models = [("xgb", self.xgb), ("rf", self.rf)]
        if self.lgb:
            models.append(("lgb", self.lgb))
        for _, model in models:
            try:
                fi    = model.feature_importances_
                total = fi.sum()
                if total > 0:
                    fi = fi / total
                for col, imp in zip(self.feature_cols, fi):
                    imps[col] = imps.get(col, 0.0) + imp
            except Exception:
                pass
        n = len(models)
        return {k: v / n for k, v in imps.items()}

    def _prune_features(self, X_df: pd.DataFrame) -> pd.DataFrame:
        imps = self._get_importances()
        if not imps:
            return X_df
        sorted_cols = sorted(imps.keys(), key=lambda c: imps[c], reverse=True)
        kept        = [c for c in sorted_cols if imps[c] >= ML_FEATURE_IMPORTANCE_THRESHOLD]
        if len(kept) < ML_MIN_FEATURES_AFTER_PRUNE:
            kept = sorted_cols[:ML_MIN_FEATURES_AFTER_PRUNE]
        pruned = len(self.feature_cols) - len(kept)
        if pruned > 0:
            logger.info(
                f"[{self.symbol}] Pruning: {len(self.feature_cols)} → "
                f"{len(kept)} features (removed {pruned})"
            )
        self._pruned_cols = kept
        return X_df[[c for c in kept if c in X_df.columns]]

    # ── ML REWARD / PENALTY FEEDBACK SYSTEM ──────────────────────────────────
    #
    # record_trade_outcome() is called from main.py after EVERY closed position.
    # It stores the feature snapshot from trade entry alongside the outcome.
    #
    # WIN  → label=1,  weight=ML_REWARD_WIN   (2.0× by default)
    # LOSS → label=0,  weight=ML_PENALTY_LOSS  (4.0× by default)
    #
    # On the next training cycle _build_augmented_data() mixes these samples
    # into the historical data using sample_weight — models are forced to
    # treat recent live trade mistakes as 4× more important than historical data.
    # ─────────────────────────────────────────────────────────────────────────

    def record_trade_outcome(self, df: pd.DataFrame, side: str, pnl: float):
        """
        Store a closed trade outcome for feedback-weighted retraining.
        Called from main.py _close() with the df snapshot saved at entry.

        Args:
            df   : DataFrame snapshot from when the trade was entered
            side : "LONG" or "SHORT"
            pnl  : Realized PnL in USDT (positive = win, negative = loss)
        """
        if not self.is_trained or not self.feature_cols:
            return
        try:
            df_feat  = self._prepare_X(df)
            use_cols = [c for c in self.feature_cols if c in df_feat.columns]
            if not use_cols:
                return
            row = df_feat[use_cols].iloc[-1]
            if row.isna().any():
                return

            label  = 1 if pnl > 0 else 0
            weight = ML_REWARD_WIN if pnl > 0 else ML_PENALTY_LOSS
            outcome_str = f"WIN ✅ (+{pnl:.4f})" if pnl > 0 else f"LOSS ❌ ({pnl:.4f})"

            self._feedback_buf.append({
                "row_dict": row.to_dict(),
                "y":        label,
                "w":        weight,
            })

            # Sliding window: remove oldest when buffer is full
            if len(self._feedback_buf) > ML_FEEDBACK_WINDOW:
                self._feedback_buf.pop(0)

            self._feedback_new_count += 1
            logger.info(
                f"[{self.symbol}] ML Feedback: {outcome_str} | "
                f"weight={weight:.1f} | buf={len(self._feedback_buf)} | "
                f"new_since_retrain={self._feedback_new_count}"
            )
        except Exception as e:
            logger.debug(f"[{self.symbol}] record_trade_outcome error: {e}")

    def _build_augmented_data(self, X_scaled: np.ndarray,
                              y: np.ndarray) -> tuple:
        """
        Mix historical data (weight=1.0) with feedback samples (boosted weights).
        Returns (X_aug, y_aug, w_aug) for model.fit(..., sample_weight=w_aug).
        """
        base_w = np.ones(len(X_scaled))

        if not self._feedback_buf:
            return X_scaled, y, base_w

        fb_X, fb_y, fb_w = [], [], []
        for fb in self._feedback_buf:
            try:
                row_dict = fb["row_dict"]
                x_raw    = np.array([[row_dict.get(c, 0.0) for c in self.feature_cols]])
                x_scaled = self.scaler.transform(x_raw)
                fb_X.append(x_scaled[0])
                fb_y.append(fb["y"])
                fb_w.append(fb["w"])
            except Exception:
                continue

        if not fb_X:
            return X_scaled, y, base_w

        X_aug = np.vstack([X_scaled, np.array(fb_X)])
        y_aug = np.concatenate([y, np.array(fb_y)])
        w_aug = np.concatenate([base_w, np.array(fb_w)])

        wins  = sum(1 for f in self._feedback_buf if f["y"] == 1)
        losses = len(self._feedback_buf) - wins
        logger.info(
            f"[{self.symbol}] Augmented training: "
            f"historical={len(X_scaled)} + feedback={len(fb_X)} "
            f"(wins={wins} losses={losses} avg_w_fb={np.mean(fb_w):.1f})"
        )
        return X_aug, y_aug, w_aug

    # ── Training ───────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame, equity_curve: list = None):
        if len(df) < ML_LOOKBACK + 20:
            logger.warning(f"[{self.symbol}] Not enough data ({len(df)} rows).")
            return

        df_feat = self._prepare_X(df, equity_curve)
        labels  = self._make_labels(df_feat)

        available = [c for c in FEATURE_COLS if c in df_feat.columns]
        X_df      = df_feat[available].copy()
        mask      = X_df.notna().all(axis=1) & labels.notna()
        X_df      = X_df[mask].iloc[:-3]
        y         = labels[mask].iloc[:-3]

        if len(X_df) < 60:
            logger.warning(f"[{self.symbol}] Too few clean samples: {len(X_df)}")
            return

        # Step 1: initial fit for importance
        self.feature_cols = list(X_df.columns)
        X_scaled = self.scaler.fit_transform(X_df.values)
        self.xgb.fit(X_scaled, y.values)
        self.rf.fit(X_scaled, y.values)
        if self.lgb:
            self.lgb.fit(X_scaled, y.values)

        # Step 2: prune low-importance features
        X_pruned_df       = self._prune_features(X_df)
        self.feature_cols = list(X_pruned_df.columns)
        X_scaled          = self.scaler.fit_transform(X_pruned_df.values)

        # Step 3: augment with feedback (reward/penalty weights)
        X_aug, y_aug, w_aug = self._build_augmented_data(X_scaled, y.values)

        # Step 4: stacking OOF meta-learning
        splits = purged_cv_splits(len(X_scaled), ML_STACKING_FOLDS, ML_PURGE_EMBARGO)

        if len(splits) >= 2:
            oof_meta = self._build_oof_predictions(X_scaled, y.values, splits)
            self._train_all_base(X_aug, y_aug, w_aug)
            n_oof  = len(oof_meta)
            y_meta = y.values[-n_oof:] if n_oof <= len(y) else y.values
            self._train_meta(oof_meta, y_meta)
        else:
            logger.warning(f"[{self.symbol}] Not enough splits — simple ensemble.")
            self._train_all_base(X_aug, y_aug, w_aug)

        # Step 5: temporal model
        if ML_USE_TEMPORAL_MODEL:
            self._train_temporal(X_scaled, y.values)

        # Step 6: CV accuracy on last fold
        if splits:
            lt, lv = splits[-1]
            self.xgb.fit(X_scaled[lt], y.values[lt])
            self.accuracy = float(accuracy_score(y.values[lv], self.xgb.predict(X_scaled[lv])))
        else:
            self.accuracy = 0.0

        # Final retrain on all augmented data
        self._train_all_base(X_aug, y_aug, w_aug)

        self.is_trained          = True
        self.last_trained        = time.time()
        self._feedback_new_count = 0   # reset trigger counter

        logger.info(
            f"[{self.symbol}] Trained | "
            f"features={len(self.feature_cols)} | "
            f"samples={len(X_scaled)} aug={len(X_aug)} | "
            f"CV acc≈{self.accuracy:.2%} | base={self._n_base}"
        )
        self.save()

    def _train_all_base(self, X: np.ndarray, y: np.ndarray, w: np.ndarray = None):
        kw = {"sample_weight": w} if w is not None else {}
        self.xgb.fit(X, y, **kw)
        self.rf.fit(X, y, **kw)
        if self.lgb:
            self.lgb.fit(X, y, **kw)

    def _build_oof_predictions(self, X: np.ndarray, y: np.ndarray,
                                splits: list) -> np.ndarray:
        total_test = sum(len(t) for _, t in splits)
        n_cols     = self._n_base * 2
        oof_probs  = np.zeros((total_test, n_cols))
        row        = 0
        for train_idx, test_idx in splits:
            col = 0
            for model in self._get_base_models():
                model.fit(X[train_idx], y[train_idx])
                probs = model.predict_proba(X[test_idx])
                oof_probs[row:row+len(test_idx), col:col+2] = probs
                col += 2
            row += len(test_idx)
        return oof_probs

    def _train_meta(self, oof_probs: np.ndarray, y_all: np.ndarray):
        n_oof = len(oof_probs)
        n_y   = min(n_oof, len(y_all))
        try:
            self.meta.fit(oof_probs[:n_y], y_all[-n_y:])
        except Exception as e:
            logger.warning(f"[{self.symbol}] Meta-learner failed: {e}")

    def _train_temporal(self, X: np.ndarray, y: np.ndarray):
        try:
            if TF_AVAILABLE and self.temporal is not None and isinstance(self.temporal, KerasLSTMClassifier):
                X_seq = self._create_lstm_sequences(X)
                y_seq = y[ML_TEMPORAL_LAGS:]
                if len(X_seq) < 40:
                    logger.debug(f"[{self.symbol}] Not enough sequences for LSTM ({len(X_seq)})")
                    return
                X_st = self.scaler_temp.fit_transform(X_seq.reshape(-1, X_seq.shape[-1]))
                X_st = X_st.reshape(X_seq.shape)
                self.temporal.fit(X_st, y_seq)
                logger.info(f"[{self.symbol}] LSTM trained on {len(X_seq)} sequences")
            else:
                X_temp = _build_temporal_features(X, ML_TEMPORAL_LAGS)
                y_temp = y[ML_TEMPORAL_LAGS:]
                if len(X_temp) < 40:
                    return
                X_st = self.scaler_temp.fit_transform(X_temp)
                self.temporal = _build_temporal(X_temp.shape[1])
                self.temporal.fit(X_st, y_temp)
        except Exception as e:
            logger.warning(f"[{self.symbol}] Temporal model failed: {e}")
            self.temporal = None
    
    def _create_lstm_sequences(self, X: np.ndarray) -> np.ndarray:
        sequences = []
        for i in range(ML_TEMPORAL_LAGS, len(X)):
            sequences.append(X[i - ML_TEMPORAL_LAGS:i])
        return np.array(sequences)

    def _get_base_models(self):
        models = [self.xgb, self.rf]
        if self.lgb:
            models.append(self.lgb)
        return models

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame, equity_curve: list = None,
                is_weekend: bool = False) -> dict:
        empty = {"long_prob": 0.5, "short_prob": 0.5, "signal": "WAIT",
                 "confidence": 0.0, "model_votes": {},
                 "threshold": ML_CONFIDENCE_THRESHOLD}
        if not self.is_trained or not self.feature_cols:
            return empty

        df_feat  = self._prepare_X(df, equity_curve)
        use_cols = [c for c in self.feature_cols if c in df_feat.columns]
        if not use_cols:
            return empty

        row = df_feat[use_cols].iloc[[-1]]
        if row.isna().any().any():
            return empty

        X = self.scaler.transform(row.values)

        if self._use_onnx and self._onnx_sessions:
            base_probs, votes = self._predict_onnx(X)
        else:
            base_probs, votes = self._predict_sklearn(X, df_feat, use_cols)

        if not base_probs:
            return empty

        n_expected = self._n_base * 2
        meta_feats = np.zeros((1, n_expected))
        for i, p in enumerate(base_probs):
            if i * 2 + 1 < n_expected:
                meta_feats[0, i*2]   = p[0]
                meta_feats[0, i*2+1] = p[1]

        try:
            if self._use_onnx and "meta" in self._onnx_sessions:
                sess = self._onnx_sessions["meta"]
                out  = sess.run(None, {sess.get_inputs()[0].name: meta_feats.astype(np.float32)})
                fp   = out[1][0]
            else:
                fp = self.meta.predict_proba(meta_feats)[0]
            short_p, long_p = float(fp[0]), float(fp[1])
        except Exception:
            avg     = np.mean(base_probs, axis=0)
            short_p, long_p = float(avg[0]), float(avg[1])

        threshold  = WEEKEND_ML_CONFIDENCE if is_weekend else ML_CONFIDENCE_THRESHOLD
        confidence = max(long_p, short_p)

        if long_p >= threshold:
            signal = "LONG"
        elif short_p >= threshold:
            signal = "SHORT"
        else:
            signal = "WAIT"

        return {
            "long_prob":   long_p,
            "short_prob":  short_p,
            "signal":      signal,
            "confidence":  confidence,
            "model_votes": votes,
            "threshold":   threshold,
        }

    def _predict_sklearn(self, X, df_feat, use_cols):
        base_probs, votes = [], {}
        for name, model in [("XGB", self.xgb), ("RF", self.rf)]:
            try:
                p = model.predict_proba(X)[0]
                base_probs.append(p)
                votes[name] = {"short": float(p[0]), "long": float(p[1])}
            except Exception:
                pass
        if self.lgb:
            try:
                p = self.lgb.predict_proba(X)[0]
                base_probs.append(p)
                votes["LGB"] = {"short": float(p[0]), "long": float(p[1])}
            except Exception:
                pass
        if ML_USE_TEMPORAL_MODEL and self.temporal is not None:
            try:
                X_all = df_feat[use_cols].dropna().values
                if len(X_all) >= ML_TEMPORAL_LAGS + 1:
                    X_all_s = self.scaler.transform(X_all)
                    last_w  = X_all_s[-(ML_TEMPORAL_LAGS+1):]
                    
                    if TF_AVAILABLE and isinstance(self.temporal, KerasLSTMClassifier):
                        seq = last_w[np.newaxis, :, :]
                        p = self.temporal.predict_proba(seq)[0]
                    else:
                        X_temp = _build_temporal_features(last_w, ML_TEMPORAL_LAGS)
                        if len(X_temp) > 0:
                            p = self.temporal.predict_proba(
                                self.scaler_temp.transform(X_temp[-1:]))[0]
                        else:
                            p = [0.5, 0.5]
                    
                    base_probs.append(p)
                    votes["LSTM" if TF_AVAILABLE and isinstance(self.temporal, KerasLSTMClassifier) else "Temporal"] = {
                        "short": float(p[0]), "long": float(p[1])
                    }
            except Exception as e:
                logger.debug(f"Temporal predict error: {e}")
        return base_probs, votes

    def _predict_onnx(self, X):
        base_probs, votes = [], {}
        X_f32 = X.astype(np.float32)
        if "rf" in self._onnx_sessions:
            try:
                sess = self._onnx_sessions["rf"]
                out  = sess.run(None, {sess.get_inputs()[0].name: X_f32})
                p    = np.array(list(out[1][0].values())) if isinstance(out[1][0], dict) else out[1][0]
                base_probs.append(p)
                votes["RF_ONNX"] = {"short": float(p[0]), "long": float(p[1])}
            except Exception:
                pass
        try:
            p = self.xgb.predict_proba(X)[0]
            base_probs.append(p)
            votes["XGB"] = {"short": float(p[0]), "long": float(p[1])}
        except Exception:
            pass
        if self.lgb:
            try:
                p = self.lgb.predict_proba(X)[0]
                base_probs.append(p)
                votes["LGB"] = {"short": float(p[0]), "long": float(p[1])}
            except Exception:
                pass
        return base_probs, votes

    # ── Auto-retrain trigger ────────────────────────────────────────────────────

    def needs_retrain(self) -> bool:
        time_trigger     = (time.time() - self.last_trained) > ML_RETRAIN_INTERVAL
        feedback_trigger = (
            ML_FEEDBACK_RETRAIN
            and self._feedback_new_count >= 5
            and self.is_trained
        )
        if feedback_trigger:
            logger.info(
                f"[{self.symbol}] Feedback retrain triggered "
                f"({self._feedback_new_count} new live samples in buf={len(self._feedback_buf)})"
            )
        return time_trigger or feedback_trigger

    # ── ONNX export ────────────────────────────────────────────────────────────

    def save_onnx(self, directory: str = "models") -> bool:
        if not _ONNX_RT_AVAILABLE or not _SKL2ONNX_AVAILABLE:
            logger.warning(f"[{self.symbol}] ONNX skipped — pip install onnxruntime skl2onnx")
            return False
        os.makedirs(directory, exist_ok=True)
        safe    = self.symbol.replace("/", "_").replace(":", "_")
        n_feat  = len(self.feature_cols)
        n_meta  = self._n_base * 2
        exported = []
        for name, model, n_in in [("rf", self.rf, n_feat), ("meta", self.meta, n_meta)]:
            try:
                proto = convert_sklearn(
                    model, initial_types=[("input", FloatTensorType([None, n_in]))]
                )
                path = os.path.join(directory, f"{safe}_{name}.onnx")
                with open(path, "wb") as f:
                    f.write(proto.SerializeToString())
                exported.append(name)
            except Exception as e:
                logger.warning(f"[{self.symbol}] ONNX export {name} failed: {e}")
        if XGB_AVAILABLE:
            try:
                self.xgb.get_booster().save_model(
                    os.path.join(directory, f"{safe}_xgb.json")
                )
                exported.append("xgb_native")
            except Exception:
                pass
        try:
            with open(os.path.join(directory, f"{safe}_onnx_meta.pkl"), "wb") as f:
                pickle.dump({
                    "scaler": self.scaler, "scaler_temp": self.scaler_temp,
                    "feature_cols": self.feature_cols, "pruned_cols": self._pruned_cols,
                    "accuracy": self.accuracy, "n_base": self._n_base,
                    "lgb": self.lgb, "temporal": self.temporal,
                }, f)
        except Exception as e:
            logger.error(f"[{self.symbol}] ONNX meta save failed: {e}")
        logger.info(f"[{self.symbol}] ONNX exported: {exported}")
        return bool(exported)

    def load_onnx(self, directory: str = "models") -> bool:
        if not _ONNX_RT_AVAILABLE:
            return False
        safe      = self.symbol.replace("/", "_").replace(":", "_")
        meta_path = os.path.join(directory, f"{safe}_onnx_meta.pkl")
        if not os.path.exists(meta_path):
            return False
        try:
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            self.scaler       = meta["scaler"]
            self.scaler_temp  = meta.get("scaler_temp", StandardScaler())
            self.feature_cols = meta["feature_cols"]
            self._pruned_cols = meta.get("pruned_cols", [])
            self.accuracy     = meta["accuracy"]
            self._n_base      = meta.get("n_base", 2)
            self.lgb          = meta.get("lgb")
            self.temporal     = meta.get("temporal")
            self._onnx_sessions = {}
            for name in ["rf", "meta"]:
                p = os.path.join(directory, f"{safe}_{name}.onnx")
                if os.path.exists(p):
                    self._onnx_sessions[name] = ort.InferenceSession(p)
            xgb_path = os.path.join(directory, f"{safe}_xgb.json")
            if os.path.exists(xgb_path) and XGB_AVAILABLE:
                self.xgb = XGBClassifier()
                self.xgb.load_model(xgb_path)
            self.is_trained = True
            self._use_onnx  = bool(self._onnx_sessions)
            logger.info(f"[{self.symbol}] ONNX loaded | sessions={list(self._onnx_sessions)} | acc={self.accuracy:.2%}")
            return True
        except Exception as e:
            logger.warning(f"[{self.symbol}] ONNX load failed: {e}")
            return False

    # ── PKL persistence ─────────────────────────────────────────────────────────

    def save(self, directory: str = "models"):
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self.symbol.replace('/', '_')}.pkl")
        try:
            with open(path, "wb") as f:
                pickle.dump({
                    "rf": self.rf, "xgb": self.xgb,
                    "lgb": self.lgb, "temporal": self.temporal,
                    "meta": self.meta,
                    "scaler": self.scaler, "scaler_temp": self.scaler_temp,
                    "feature_cols": self.feature_cols,
                    "pruned_cols": self._pruned_cols,
                    "accuracy": self.accuracy,
                    "n_base": self._n_base,
                    "feedback_buf": self._feedback_buf[-50:],
                }, f)
            logger.info(f"[{self.symbol}] Model saved (pkl) → {path}")
        except Exception as e:
            logger.error(f"[{self.symbol}] pkl save failed: {e}")
        if MODEL_FORMAT == "onnx":
            self.save_onnx(directory)

    def load(self, directory: str = "models") -> bool:
        if MODEL_FORMAT == "onnx":
            if self.load_onnx(directory):
                return True
            logger.info(f"[{self.symbol}] ONNX not found — falling back to pkl")
        path = os.path.join(directory, f"{self.symbol.replace('/', '_')}.pkl")
        if not os.path.exists(path):
            return False
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.rf            = data["rf"]
            self.xgb           = data["xgb"]
            self.lgb           = data.get("lgb")
            self.temporal      = data.get("temporal")
            self.meta          = data["meta"]
            self.scaler        = data["scaler"]
            self.scaler_temp   = data.get("scaler_temp", StandardScaler())
            self.feature_cols  = data["feature_cols"]
            self._pruned_cols  = data.get("pruned_cols", [])
            self.accuracy      = data["accuracy"]
            self._n_base       = data.get("n_base", 2)
            self._feedback_buf = data.get("feedback_buf", [])
            self.is_trained    = True
            self._use_onnx     = False
            logger.info(
                f"[{self.symbol}] Model loaded (pkl) | "
                f"acc={self.accuracy:.2%} | feedback={len(self._feedback_buf)}"
            )
            return True
        except Exception as e:
            logger.warning(f"[{self.symbol}] pkl load failed ({e}) — will retrain.")
            return False
