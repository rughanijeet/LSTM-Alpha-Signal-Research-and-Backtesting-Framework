"""
LSTM Trend Prediction (Binary) – End‑to‑End Reproducible Pipeline

Asset: BTC-USD (Bitcoin vs USD)
Frequency: Daily
Horizon: Next 1-day move (predict P(up) ≥ threshold)
Label: 1 if next-day return ≥ +0.25%, else 0 (threshold configurable)
Train window: last ~5 years by default

Usage (from terminal):
    python lstm_trend_pipeline.py --ticker BTC-USD --years 5 --lookback 60 --threshold 0.0025 \
        --epochs 30 --lr 1e-3 --tune 1 --cost_bps 5

This script is modular and self-contained:
- Data: yfinance
- FE: technical indicators + volatility estimators
- Model: Keras LSTM (binary classification)
- Tuning: simple grid over a few hyperparameters
- Evaluation: AUC, confusion matrix, classification report
- Backtest: thresholded long-only strategy; compares vs buy&hold

Notes:
- For strict reproducibility, set the random seeds.
- No SMOTE on time series; we handle imbalance via class weights and decision threshold.
- To switch asset or horizon, just change CLI args.
"""

import os
import math
import json
import argparse
import warnings
from dataclasses import dataclass
from typing import Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from sklearn.utils import class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------
# Reproducibility
# -----------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

warnings.filterwarnings("ignore")

# -----------------------------
# Dataclass for configuration
# -----------------------------
@dataclass
class Config:
    ticker: str = "AAPL"
    years: int = 5
    lookback: int = 60
    horizon: int = 1  # predict next-day return sign
    threshold: float = 0.0025  # 0.25%
    test_size_ratio: float = 0.15
    val_size_ratio: float = 0.15
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    dropout: float = 0.2
    lstm_units: int = 64
    dense_units: int = 32
    tune: int = 1  # 0=no tuning, 1=light grid search
    patience: int = 5
    cost_bps: float = 5.0  # round-trip cost in basis points
    prob_threshold: float = 0.5  # classification threshold

# -----------------------------
# Utilities
# -----------------------------

def date_range_years(years: int) -> Tuple[str, str]:
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=365*years + 10)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

# -----------------------------
# Data Loading
# -----------------------------

def load_data(ticker: str, years: int) -> pd.DataFrame:
    start, end = date_range_years(years)
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker} from {start} to {end}.")
    # Ensure standard columns
    df = df.rename(columns={c: c.capitalize() for c in df.columns})
    df = df.dropna()
    return df

# -----------------------------
# Feature Engineering
# -----------------------------

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/length, adjust=False).mean()
    roll_down = down.ewm(alpha=1/length, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-12)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series]:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd = ema_fast - ema_slow
    signal_line = _ema(macd, signal)
    return macd, signal_line


def _bollinger(close: pd.Series, length: int = 20, num_std: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ma = close.rolling(length).mean()
    sd = close.rolling(length).std(ddof=0)
    upper = ma + num_std * sd
    lower = ma - num_std * sd
    return ma, upper, lower


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    tr = _true_range(high, low, close)
    atr = tr.ewm(alpha=1/length, adjust=False).mean()
    return atr


def _garman_klass_vol(high: pd.Series, low: pd.Series, open_: pd.Series, close: pd.Series, window: int = 20) -> pd.Series:
    log_hl = (np.log(high) - np.log(low)) ** 2
    log_co = (np.log(close) - np.log(open_)) ** 2
    var = 0.5 * log_hl - (2*np.log(2)-1) * log_co
    vol = var.rolling(window).mean().apply(lambda x: max(x, 0))
    return np.sqrt(vol)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    # Returns
    df["ret_1d"] = c.pct_change()
    for k in [2, 3, 5, 10]:
        df[f"ret_{k}d"] = c.pct_change(k)

    # Momentum & trend
    df["sma_10"] = c.rolling(10).mean()
    df["sma_20"] = c.rolling(20).mean()
    df["ema_10"] = _ema(c, 10)
    df["ema_20"] = _ema(c, 20)
    df["rsi_14"] = _rsi(c, 14)
    macd, macd_sig = _macd(c)
    df["macd"] = macd
    df["macd_sig"] = macd_sig
    df["macd_hist"] = macd - macd_sig

    # Bands & volatility
    ma20, bb_up, bb_low = _bollinger(c, 20, 2.0)
    df["bb_mid"] = ma20
    df["bb_up"] = bb_up
    df["bb_low"] = bb_low
    df["bb_width"] = (bb_up - bb_low) / (ma20 + 1e-12)
    df["atr_14"] = _atr(h, l, c, 14)
    df["gk_vol_20"] = _garman_klass_vol(h, l, o, c, 20)

    # Volume features
    df["vol_ema_10"] = _ema(v.astype(float), 10)
    df["vol_ratio"] = v / (df["vol_ema_10"] + 1e-12)
    df["log_vol"] = np.log(v.replace(0, np.nan)).fillna(0)

    # Price relative to bands/MAs
    df["prc_ma20_rel"] = (c - ma20) / (ma20 + 1e-12)
    df["prc_sma10_rel"] = (c - df["sma_10"]) / (df["sma_10"] + 1e-12)

    # Rolling higher moments
    df["roll_std_20"] = df["ret_1d"].rolling(20).std()
    df["roll_skew_20"] = df["ret_1d"].rolling(20).skew()
    df["roll_kurt_20"] = df["ret_1d"].rolling(20).kurt()

    df = df.dropna().copy()
    return df

# -----------------------------
# Labels
# -----------------------------

def make_labels(df: pd.DataFrame, horizon: int, threshold: float) -> pd.DataFrame:
    df = df.copy()
    # Forward return over horizon
    df["fwd_ret"] = df["Close"].pct_change(periods=horizon).shift(-horizon)
    # Drop near-zero small positives if below threshold – group with 0 (no signal)
    df["y"] = (df["fwd_ret"] >= threshold).astype(int)
    # We can optionally mask tiny moves to reduce noise (keep in dataset as class 0)
    return df.dropna()

# -----------------------------
# Train/Val/Test split (time-ordered)
# -----------------------------

def time_split(df: pd.DataFrame, val_ratio: float, test_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train+n_val]
    test = df.iloc[n_train+n_val:]
    return train, val, test

# -----------------------------
# Scaling & Sequence Dataset
# -----------------------------

def prepare_xy(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, lookback: int, feature_cols: List[str]) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], RobustScaler]:
    scaler = RobustScaler()
    X_train_2d = scaler.fit_transform(train[feature_cols])
    X_val_2d = scaler.transform(val[feature_cols])
    X_test_2d = scaler.transform(test[feature_cols])

    def make_seq(X_2d: np.ndarray, y: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for i in range(lookback, len(X_2d)):
            Xs.append(X_2d[i-lookback:i, :])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    y_train = train["y"].values
    y_val = val["y"].values
    y_test = test["y"].values

    X_train, y_train = make_seq(X_train_2d, y_train, lookback)
    X_val, y_val = make_seq(X_val_2d, y_val, lookback)
    X_test, y_test = make_seq(X_test_2d, y_test, lookback)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler

# -----------------------------
# Model
# -----------------------------

def build_model(input_shape: Tuple[int, int], lstm_units: int, dense_units: int, dropout: float, lr: float) -> keras.Model:
    inp = layers.Input(shape=input_shape)
    x = layers.Masking(mask_value=0.0)(inp)
    x = layers.LSTM(lstm_units, return_sequences=False)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc"), keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")])
    return model

# -----------------------------
# Training & (light) Hyperparameter Search
# -----------------------------

def train_and_tune(X_train, y_train, X_val, y_val, cfg: Config) -> Tuple[keras.Model, Dict[str, Any]]:
    # Class weights to mitigate imbalance
    cls_w = class_weight.compute_class_weight(class_weight="balanced",
                                              classes=np.unique(y_train),
                                              y=y_train)
    cls_w_dict = {i: w for i, w in enumerate(cls_w)}

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_auc", patience=cfg.patience, mode="max", restore_best_weights=True)
    ]

    search_space = [{
        "lstm_units": u,
        "dense_units": d,
        "dropout": dr,
        "lr": lr,
        "batch_size": bs
    } for u in [32, 64]
      for d in [16, 32]
      for dr in [0.1, 0.2]
      for lr in [cfg.lr, cfg.lr/3]
      for bs in [64, 128]] if cfg.tune else [{
        "lstm_units": cfg.lstm_units,
        "dense_units": cfg.dense_units,
        "dropout": cfg.dropout,
        "lr": cfg.lr,
        "batch_size": cfg.batch_size
    }]

    best = {"val_auc": -np.inf}
    best_model = None
    input_shape = X_train.shape[1:]

    for i, params in enumerate(search_space, 1):
        model = build_model(input_shape, params["lstm_units"], params["dense_units"], params["dropout"], params["lr"])
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=cfg.epochs,
            batch_size=params["batch_size"],
            verbose=0,
            class_weight=cls_w_dict,
            callbacks=callbacks
        )
        val_auc = max(history.history["val_auc"]) if "val_auc" in history.history else history.history["val_auc"][-1]
        if val_auc > best["val_auc"]:
            best = {"val_auc": float(val_auc), **params}
            best_model = model

    return best_model, best

# -----------------------------
# Evaluation & Backtesting
# -----------------------------

def evaluate_and_backtest(model: keras.Model, X_train, y_train, X_val, y_val, X_test, y_test, df_train, df_val, df_test, cfg: Config, feature_cols: List[str], scaler: RobustScaler) -> Dict[str, Any]:
    # Predictions (probabilities)
    p_train = model.predict(X_train, verbose=0).ravel()
    p_val = model.predict(X_val, verbose=0).ravel()
    p_test = model.predict(X_test, verbose=0).ravel()

    # Metrics
    metrics = {
        "auc_train": float(roc_auc_score(y_train, p_train)) if len(np.unique(y_train))>1 else np.nan,
        "auc_val": float(roc_auc_score(y_val, p_val)) if len(np.unique(y_val))>1 else np.nan,
        "auc_test": float(roc_auc_score(y_test, p_test)) if len(np.unique(y_test))>1 else np.nan,
        "cm_test": confusion_matrix(y_test, (p_test>=cfg.prob_threshold)).tolist(),
        "report_test": classification_report(y_test, (p_test>=cfg.prob_threshold), output_dict=True)
    }

    # Align to dates after sequence window
    def align_probs(df, probs, lookback):
        idx = df.index[lookback:]
        s = pd.Series(probs, index=idx)
        return s

    s_train = align_probs(df_train, p_train, cfg.lookback)
    s_val = align_probs(df_val, p_val, cfg.lookback)
    s_test = align_probs(df_test, p_test, cfg.lookback)

    # Build signal and backtest
    def backtest(df: pd.DataFrame, prob: pd.Series, threshold: float, cost_bps: float) -> pd.DataFrame:
        d = df.copy()
        d = d.loc[prob.index]
        d["prob_up"] = prob
        d["signal"] = (d["prob_up"] >= threshold).astype(int)  # 1 = long, 0 = cash
        # Shift signal to execute at next open (avoid lookahead)
        d["signal_shifted"] = d["signal"].shift(1).fillna(0)
        # Daily returns
        d["ret"] = d["Close"].pct_change().fillna(0)
        # Strategy returns
        d["strat_gross"] = d["signal_shifted"] * d["ret"]
        # Transaction costs applied when signal changes: cost_bps is round-trip per flip; half for each side
        changes = d["signal_shifted"].diff().abs().fillna(0)
        cost = (cost_bps/10000.0) * changes  # cost in decimal per change
        d["strat_net"] = d["strat_gross"] - cost
        d["bh_cum"] = (1 + d["ret"]).cumprod()
        d["strat_cum"] = (1 + d["strat_net"]).cumprod()
        return d

    bt_train = backtest(df_train, s_train, cfg.prob_threshold, cfg.cost_bps)
    bt_val = backtest(df_val, s_val, cfg.prob_threshold, cfg.cost_bps)
    bt_test = backtest(df_test, s_test, cfg.prob_threshold, cfg.cost_bps)

    def perf(d: pd.DataFrame) -> Dict[str, float]:
        rets = d["strat_net"].dropna()
        if len(rets) == 0:
            return {"CAGR": np.nan, "Sharpe": np.nan, "MaxDD": np.nan, "CumRet": np.nan}
        ann = 252
        cum = float((1 + rets).prod() - 1)
        cagr = float(d["strat_cum"].iloc[-1] ** (ann/len(d)) - 1)
        sharpe = float(np.sqrt(ann) * rets.mean() / (rets.std() + 1e-12))
        roll_max = d["strat_cum"].cummax()
        dd = (d["strat_cum"] / roll_max - 1).min()
        return {"CAGR": cagr, "Sharpe": sharpe, "MaxDD": float(dd), "CumRet": cum}

    perf_train = perf(bt_train)
    perf_val = perf(bt_val)
    perf_test = perf(bt_test)

    # Save artifacts
    out = {
        "metrics": metrics,
        "perf_train": perf_train,
        "perf_val": perf_val,
        "perf_test": perf_test,
    }
    return out

# -----------------------------
# Main
# -----------------------------

def run(cfg: Config) -> Dict[str, Any]:
    # 1) Load
    df = load_data(cfg.ticker, cfg.years)

    # 2) FE
    df = engineer_features(df)

    # 3) Labels
    df = make_labels(df, cfg.horizon, cfg.threshold)

    # 4) Feature set
    base_cols = [
        "ret_1d","ret_2d","ret_3d","ret_5d","ret_10d",
        "sma_10","sma_20","ema_10","ema_20","rsi_14",
        "macd","macd_sig","macd_hist","bb_mid","bb_up","bb_low","bb_width",
        "atr_14","gk_vol_20","vol_ema_10","vol_ratio","log_vol",
        "prc_ma20_rel","prc_sma10_rel","roll_std_20","roll_skew_20","roll_kurt_20"
    ]
    # Drop any residual NaNs
    df = df.dropna(subset=base_cols + ["y"]).copy()

    # 5) Split
    train_df, val_df, test_df = time_split(df, val_ratio=cfg.val_size_ratio, test_ratio=cfg.test_size_ratio)

    # 6) Scale & sequences
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = prepare_xy(train_df, val_df, test_df, cfg.lookback, base_cols)

    # 7) Train & tune
    model, best = train_and_tune(X_train, y_train, X_val, y_val, cfg)

    # 8) Evaluate & backtest
    results = evaluate_and_backtest(model, X_train, y_train, X_val, y_val, X_test, y_test, train_df, val_df, test_df, cfg, base_cols, scaler)

    results["best_params"] = best
    results["config"] = cfg.__dict__

    # Save JSON summary
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/summary.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save model
    model.save("artifacts/best_lstm.keras")

    return results


def parse_args() -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", type=str, default="BTC-USD")
    p.add_argument("--years", type=int, default=5)
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--threshold", type=float, default=0.0025)
    p.add_argument("--test_ratio", type=float, default=0.15)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lstm_units", type=int, default=64)
    p.add_argument("--dense_units", type=int, default=32)
    p.add_argument("--tune", type=int, default=1)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--cost_bps", type=float, default=5.0)
    p.add_argument("--prob_threshold", type=float, default=0.5)
    args = p.parse_args()

    return Config(
        ticker=args.ticker,
        years=args.years,
        lookback=args.lookback,
        horizon=args.horizon,
        threshold=args.threshold,
        test_size_ratio=args.test_ratio,
        val_size_ratio=args.val_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
        lstm_units=args.lstm_units,
        dense_units=args.dense_units,
        tune=args.tune,
        patience=args.patience,
        cost_bps=args.cost_bps,
        prob_threshold=args.prob_threshold,
    )


if __name__ == "__main__":
    # If running as a script, parse CLI; if in notebook, you may call run(Config()) directly
    try:
        cfg = parse_args()
    except SystemExit:
        # Fallback defaults for interactive environments
        cfg = Config()
    results = run(cfg)
    print(json.dumps(results["best_params"], indent=2))
    print("Test AUC:", results["metrics"].get("auc_test"))
    print("Backtest (Test) Performance:", json.dumps(results["perf_test"], indent=2))
