"""Data download, validation and features: the course's code, wrapped in functions."""
import json
import ssl
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd

# Fixed evaluation window shared by all students; end is exclusive.
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")
TRAIN_START = EVAL_START - pd.DateOffset(years=1)
DOWNLOAD_START = TRAIN_START - pd.Timedelta(days=7)
VAL_DAYS = 30
VAL_START = EVAL_START - pd.Timedelta(days=VAL_DAYS)


def validate_hourly(frame, start, end, label, verbose=True):
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if (frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or len(missing) or len(unexpected)):
        raise ValueError(f"{label}: incomplete/invalid hourly data; "
                         f"missing={len(missing)}, unexpected={len(unexpected)}, "
                         f"first missing={missing[:5].tolist()}")
    values = frame[["open", "high", "low", "close", "volume"]]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: non-finite OHLCV values")
    if ((values[["open", "high", "low", "close"]] <= 0).any().any()
            or (values["volume"] < 0).any()
            or (values["high"] < values[["open", "low", "close"]].max(axis=1)).any()
            or (values["low"] > values[["open", "high", "close"]].min(axis=1)).any()):
        raise ValueError(f"{label}: invalid OHLCV values")
    if verbose:
        print(f"{label}: {len(frame):,} candles, {frame.index.min()} to {frame.index.max()}; no missing hours")


def _download(start, end):
    rows = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    while cursor < end_ms:
        query = urlencode(dict(symbol="BTCUSDT", interval="1h", startTime=cursor,
                               endTime=end_ms - 1, limit=1000))
        with urlopen("https://data-api.binance.vision/api/v3/klines?" + query, timeout=30,
                     context=ssl.create_default_context(cafile=certifi.where())) as response:
            batch = json.load(response)
        if not isinstance(batch, list) or not batch:
            raise RuntimeError(f"Binance returned no usable data at {cursor}: {batch}")
        next_cursor = int(batch[-1][0]) + 3_600_000
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        rows.extend(batch)
        cursor = next_cursor
        time.sleep(0.1)
    df = pd.DataFrame([row[1:6] for row in rows],
                      columns=["open", "high", "low", "close", "volume"], dtype=float,
                      index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True))
    df.index.name = "date_open"
    df["date_close"] = pd.to_datetime([row[6] for row in rows], unit="ms", utc=True)
    return df


def add_features(df):
    # Causal features (course defaults): all rolling windows use only present/past candles.
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    return df.replace([np.inf, -np.inf], np.nan).dropna()


TREND_FEATURES = ["feature_ret_24h", "feature_ret_72h", "feature_ret_168h", "feature_vol_24h", "feature_ma_gap_168h"]


def add_trend_features(df):
    """Extra causal features describing the recent trend and volatility (past candles only).
    Must be applied to the raw candles (before add_features drops the warm-up rows): the 7-day
    warm-up downloaded before the training period covers the longest window (168 h)."""
    df = df.copy()
    close = df["close"]
    hourly = close.pct_change()
    df["feature_ret_24h"] = close.pct_change(24)                        # 1-day trend
    df["feature_ret_72h"] = close.pct_change(72)                        # 3-day trend
    df["feature_ret_168h"] = close.pct_change(168)                      # 7-day trend
    df["feature_vol_24h"] = hourly.rolling(24).std()                    # 1-day volatility
    df["feature_ma_gap_168h"] = close / close.rolling(168).mean() - 1   # distance to the 7-day average
    return df


def load_data(data_folder="data", verbose=True, trend_features=False):
    """Load the cached Binance candles (or download them), validate them and add the features
    (the course's 5 features, plus TREND_FEATURES if trend_features=True)."""
    data_folder = Path(data_folder)
    data_folder.mkdir(parents=True, exist_ok=True)
    data_path = data_folder / f"binance-BTCUSDT-1h-{DOWNLOAD_START:%Y%m%d}-{EVAL_END:%Y%m%d}.pkl"
    df = pd.read_pickle(data_path) if data_path.exists() else _download(DOWNLOAD_START, EVAL_END)
    validate_hourly(df, DOWNLOAD_START, EVAL_END, "Downloaded data", verbose)
    df.to_pickle(data_path)
    if trend_features:
        df = add_trend_features(df)
    return add_features(df)


def split_periods(df, verbose=True):
    """Fit / validation (last 30 days of training) / evaluation (fixed by the course)."""
    df_train = df.loc[(df.index >= TRAIN_START) & (df.index < EVAL_START)].copy()
    df_eval = df.loc[(df.index >= EVAL_START) & (df.index < EVAL_END)].copy()
    validate_hourly(df_train, TRAIN_START, EVAL_START, "Training", verbose)
    validate_hourly(df_eval, EVAL_START, EVAL_END, "Evaluation", verbose)
    df_fit = df_train.loc[df_train.index < VAL_START].copy()
    df_val = df_train.loc[df_train.index >= VAL_START].copy()
    assert df_fit.index.max() < df_val.index.min() and df_val.index.max() < df_eval.index.min()
    return {"fit": df_fit, "val": df_val, "train": df_train, "eval": df_eval}


def market_return(frame):
    return frame["close"].iloc[-1] / frame["close"].iloc[0] - 1


def split_with_val_block(df, val_start, val_end, embargo_hours=168, verbose=True):
    """Alternative split: the validation month is a block INSIDE the training year, so that the agent
    also trains on the most recent months. Training data = everything before the block, plus everything
    after it (minus an embargo, so that no feature window reaches back into the validation block).
    Returns {"fit_parts": [before, after], "fit": both concatenated (for statistics only), "val", "eval"}."""
    val_start, val_end = pd.Timestamp(val_start, tz="UTC"), pd.Timestamp(val_end, tz="UTC")
    df_train = df.loc[(df.index >= TRAIN_START) & (df.index < EVAL_START)].copy()
    df_eval = df.loc[(df.index >= EVAL_START) & (df.index < EVAL_END)].copy()
    validate_hourly(df_train, TRAIN_START, EVAL_START, "Training", verbose)
    validate_hourly(df_eval, EVAL_START, EVAL_END, "Evaluation", verbose)
    embargo_end = val_end + pd.Timedelta(hours=embargo_hours)
    before = df_train.loc[df_train.index < val_start].copy()
    val = df_train.loc[(df_train.index >= val_start) & (df_train.index < val_end)].copy()
    after = df_train.loc[df_train.index >= embargo_end].copy()
    assert before.index.max() < val.index.min() and val.index.max() < after.index.min()
    assert after.index.max() < df_eval.index.min()
    return {"fit_parts": [before, after], "fit": pd.concat([before, after]), "val": val, "eval": df_eval}
