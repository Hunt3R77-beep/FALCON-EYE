"""
Backtester for 1-minute binary-option strategies on Mughal QX candle data.

What makes it "proper":
  * CAUSAL: a signal is computed from candles up to and including candle t and traded on candle t+1.
    Nothing from the future is ever visible (tests/verify this by truncating the data).
  * WALK-FORWARD: the time-of-day strategy is re-trained on a rolling window of strictly earlier days.
  * IN-SAMPLE / OUT-OF-SAMPLE: parameter sweeps pick the winner on the first part of the data and
    report it on the unseen second part. Multiple-testing is corrected (Bonferroni).
  * REAL PAYOFFS: uses each candle's payout when the export has it; wins pay p, losses cost 1,
    dojis refund. Optional MTG 1 (second trade on the next candle) with a stake multiplier.
  * HONEST STATS: expected value per trade with a 95% confidence interval and p-value, break-even
    win rate, max drawdown, longest losing streak, and a random-entry baseline.

Usage:
  python backtest.py fetch --market otc --days 8        # download + merge into ./bt_data (run daily to build history)
  python backtest.py run --strategy all --market otc    # backtest what you have stored
  python backtest.py run --strategy rsi --sweep --mtg
"""

import argparse
import asyncio
import itertools
import math
import os
import sys
import gzip
import tempfile
import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import feed
import storage

DATA_DIR = storage.directory_path("BT_DATA_DIR", "bt_data")
PO_DATA_DIR = storage.directory_path("PO_BT_DATA_DIR", "bt_data_pocket_option")
DEFAULT_PAYOUT = float(os.getenv("DEFAULT_PAYOUT", "85"))
MAX_HISTORY_DAYS = 30
CANDLE_RETENTION_TRADING_DAYS = max(5, int(os.getenv("CANDLE_RETENTION_TRADING_DAYS", "14")))
_store_lock = threading.RLock()


# ======================================================================================
# Local data store (merge-on-fetch, so history can grow beyond the feed's ~8 days)
# ======================================================================================
def _path(pair: str, data_dir: str | None = None) -> str:
    return os.path.join(data_dir or DATA_DIR, f"{pair}.csv.gz")


def import_pocket_option_export(source: str) -> tuple[int, int]:
    """Import the Pocket Option all-pairs JSON export into a separate candle store."""
    import json

    with open(source, encoding="utf-8") as file:
        rows = json.load(file)
    if not isinstance(rows, list):
        raise ValueError("Pocket Option export must be a JSON array")
    raw = pd.DataFrame(rows)
    required = {"pair", "timestamp", "open", "close"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Pocket Option export is missing columns: {', '.join(sorted(missing))}")
    import feed
    normalized = feed.normalize_df(raw, broker="pocket_option")
    if normalized is None:
        raise ValueError("Pocket Option export contains no usable candles")
    totals = 0
    pairs = 0
    original_dir = DATA_DIR
    try:
        globals()["DATA_DIR"] = PO_DATA_DIR
        for pair, indexes in raw.groupby("pair").groups.items():
            pair_rows = raw.loc[indexes]
            pair_df = feed.normalize_df(pair_rows, broker="pocket_option")
            if pair_df is None or pair_df.empty:
                continue
            totals += save_store(str(pair), pair_df)
            pairs += 1
    finally:
        globals()["DATA_DIR"] = original_dir
    return pairs, totals


def load_store(pair: str, data_dir: str | None = None) -> pd.DataFrame | None:
    with _store_lock:
        return _load_store(pair, data_dir)


def _load_store(pair: str, data_dir: str | None = None) -> pd.DataFrame | None:
    p = _path(pair, data_dir)
    paths = [path for path in (p[:-3], p) if os.path.isfile(path)]
    if not paths:
        return None
    frames = [pd.read_csv(path, index_col="time", parse_dates=True) for path in paths]
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["dir"] = df["dir"].astype(int)
    return df


def save_store(pair: str, df: pd.DataFrame, data_dir: str | None = None) -> int:
    """Merge candles, retain recent trading dates and write verified gzip CSV."""
    with _store_lock:
        return _save_compressed_store(pair, df, data_dir)


def _save_compressed_store(pair: str, df: pd.DataFrame, data_dir: str | None = None) -> int:
    target_dir = data_dir or DATA_DIR
    os.makedirs(target_dir, exist_ok=True)
    cols = [c for c in ("open", "high", "low", "close", "dir", "payout") if c in df.columns]
    new = df[cols].copy()
    if "payout" not in new:
        new["payout"] = np.nan
    old = load_store(pair, target_dir)
    merged = pd.concat([old, new]) if old is not None else new
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    if not merged.empty:
        dates = merged.index.normalize().unique().sort_values()
        offset = 6 if os.path.abspath(target_dir) == os.path.abspath(PO_DATA_DIR) else feed.FEED_UTC_OFFSET
        today = pd.Timestamp.utcnow().tz_localize(None) + pd.Timedelta(hours=offset)
        keep = CANDLE_RETENTION_TRADING_DAYS + int(dates[-1] >= today.normalize())
        dates = dates[-keep:]
        merged = merged.loc[merged.index.normalize().isin(dates)]
    destination = _path(pair, target_dir)
    fd, temporary = tempfile.mkstemp(prefix="candles-", suffix=".tmp", dir=target_dir)
    os.close(fd)
    try:
        merged.to_csv(temporary, index_label="time", compression={"method": "gzip", "compresslevel": 6})
        restored = pd.read_csv(temporary, index_col="time", parse_dates=True, compression="gzip")
        pd.testing.assert_frame_equal(merged, restored, check_dtype=False, check_freq=False, check_names=False,
                                      check_exact=False, rtol=1e-10, atol=1e-12)
        os.replace(temporary, destination)
        legacy = destination[:-3]
        if os.path.isfile(legacy):
            os.remove(legacy)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return len(merged)


def local_pairs() -> list[str]:
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted({f[:-7] if f.endswith(".csv.gz") else f[:-4]
                   for f in os.listdir(DATA_DIR) if f.endswith((".csv", ".csv.gz"))})


def migrate_candle_store(data_dir: str) -> dict:
    """Compress legacy CSVs individually, preserving originals on failure."""
    result = {"migrated": 0, "failed": 0}
    if not os.path.isdir(data_dir):
        return result
    for name in os.listdir(data_dir):
        if not name.endswith(".csv"):
            continue
        try:
            with _store_lock:
                pair = name[:-4]
                frame = load_store(pair, data_dir)
                if frame is not None:
                    save_store(pair, frame, data_dir)
                    result["migrated"] += 1
        except Exception as exc:
            result["failed"] += 1
            print(f"Candle migration failed for {name}: {exc}")
    return result


def store_summary(data_dir: str) -> dict:
    """Count candles in compressed and legacy stores without double counting pairs."""
    if not os.path.isdir(data_dir):
        return {"pairs": 0, "candles": 0, "latest": None}
    pairs = candles = 0
    latest = None
    names = os.listdir(data_dir)
    pairs_to_read = {name[:-7] if name.endswith(".csv.gz") else name[:-4]
                     for name in names if name.endswith((".csv", ".csv.gz"))}
    for pair in pairs_to_read:
        path = _path(pair, data_dir)
        if not os.path.isfile(path):
            path = path[:-3]
        if not os.path.isfile(path):
            continue
        pairs += 1
        row_count, last_line = 0, b""
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rb") as file:
            next(file, None)
            for line in file:
                row_count += 1
                last_line = line
        candles += row_count
        if row_count and last_line:
            stamp = pd.to_datetime(last_line.split(b",", 1)[0].decode("utf-8", "ignore"), errors="coerce")
            if not pd.isna(stamp) and (latest is None or stamp > latest):
                latest = stamp
    return {"pairs": pairs, "candles": candles, "latest": latest.isoformat() if latest is not None else None}


def pick_market(pairs: list[str], market: str) -> list[str]:
    if market == "both":
        return pairs
    return [p for p in pairs if p.endswith("_otc") == (market == "otc")]


# ======================================================================================
# Strategies: each returns a Series aligned to df.index with +1 (CALL), -1 (PUT), 0 (nothing).
# The value at candle t means "decided at the close of candle t, enter on candle t+1".
# ======================================================================================
def sig_tod(df: pd.DataFrame, conf: float = 0.80, train_days: int = 5) -> pd.Series:
    """Time-of-day pattern, re-trained on the previous `train_days` days only (rolling walk-forward)."""
    n = len(df)
    sig = np.zeros(n, dtype=int)
    d = df[df["dir"] != 0]
    if d.empty:
        return pd.Series(sig, index=df.index)
    flat = pd.DataFrame({"date": d.index.normalize(), "mod": d.index.hour * 60 + d.index.minute, "dir": d["dir"].values})
    mat = flat.pivot_table(index="date", columns="mod", values="dir", aggfunc="first").reindex(columns=range(1440))
    dates = list(mat.index)
    df_date = df.index.normalize()
    df_mod = (df.index.hour * 60 + df.index.minute).to_numpy()
    for j in range(train_days, len(dates)):
        w = mat.iloc[j - train_days:j]                       # strictly earlier days
        cnt, up = w.notna().sum(), (w == 1).sum()
        rate = (up / cnt.replace(0, np.nan)).to_numpy()
        ok = (cnt.to_numpy() >= train_days - 1)
        side = np.zeros(1440, dtype=int)
        side[ok & (rate >= conf)] = 1
        side[ok & (rate <= 1 - conf)] = -1
        pos = np.flatnonzero(df_date == dates[j])
        s = side[df_mod[pos]]
        tgt = pos[(s != 0)] - 1                             # the signal sits on the candle BEFORE the entry
        keep = tgt >= 0
        sig[tgt[keep]] = s[s != 0][keep]
    return pd.Series(sig, index=df.index)


def sig_rsi(df: pd.DataFrame, period: int = 14, lo: float = 30, hi: float = 70, mode: str = "revert") -> pd.Series:
    r = feed.rsi(df["close"], period)
    prev = r.shift(1)
    s = pd.Series(0, index=df.index)
    s[(r <= lo) & (prev > lo)] = 1
    s[(r >= hi) & (prev < hi)] = -1
    s.iloc[: period * 3] = 0                                # indicator warm-up
    return s if mode == "revert" else -s


def sig_ema(df: pd.DataFrame, fast: int = 9, slow: int = 21, mode: str = "trend") -> pd.Series:
    f, sl = df["close"].ewm(span=fast, adjust=False).mean(), df["close"].ewm(span=slow, adjust=False).mean()
    s = pd.Series(0, index=df.index)
    s[(f > sl) & (f.shift(1) <= sl.shift(1))] = 1
    s[(f < sl) & (f.shift(1) >= sl.shift(1))] = -1
    s.iloc[: slow * 3] = 0
    return s if mode == "trend" else -s


def sig_streak(df: pd.DataFrame, n: int = 3, mode: str = "revert") -> pd.Series:
    d = df["dir"]
    run = d.groupby((d != d.shift()).cumsum()).cumcount() + 1
    hit = (run == n) & (d != 0)
    s = pd.Series(0, index=df.index)
    s[hit] = -d[hit] if mode == "revert" else d[hit]
    return s


def sig_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    close = df["close"]
    macd = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    trigger = macd.ewm(span=signal, adjust=False).mean()
    out = pd.Series(0, index=df.index)
    out[(macd > trigger) & (macd.shift(1) <= trigger.shift(1))] = 1
    out[(macd < trigger) & (macd.shift(1) >= trigger.shift(1))] = -1
    out.iloc[: slow * 3] = 0
    return out


def sig_trend(df: pd.DataFrame, fast: int = 9, slow: int = 21,
              macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9) -> pd.Series:
    """Trend continuation when EMA structure and MACD agree; signal at close, enter next candle."""
    close = df["close"]
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = close.ewm(span=macd_fast, adjust=False).mean() - close.ewm(span=macd_slow, adjust=False).mean()
    trigger = macd.ewm(span=macd_signal, adjust=False).mean()
    out = pd.Series(0, index=df.index)
    out[(ema_fast > ema_slow) & (close > ema_fast) & (macd > trigger)] = 1
    out[(ema_fast < ema_slow) & (close < ema_fast) & (macd < trigger)] = -1
    out.iloc[: max(slow, macd_slow) * 3] = 0
    return out


def sig_pullback(df: pd.DataFrame, fast: int = 9, slow: int = 21,
                 pullback_bars: int = 5, tolerance_atr: float = 0.15) -> pd.Series:
    """Confirm a candle with trend after a recent touch of either EMA."""
    close = df["close"]
    fast_line = close.ewm(span=fast, adjust=False).mean()
    slow_line = close.ewm(span=slow, adjust=False).mean()
    high, low, opening = df["high"], df["low"], df["open"]
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    tolerance = tr.rolling(14).mean() * tolerance_atr
    uptrend, downtrend = fast_line > slow_line, fast_line < slow_line
    lower_band = pd.concat([fast_line, slow_line], axis=1).min(axis=1)
    upper_band = pd.concat([fast_line, slow_line], axis=1).max(axis=1)
    touched_up = uptrend & (low <= upper_band + tolerance) & (low >= lower_band - tolerance)
    touched_down = downtrend & (high >= lower_band - tolerance) & (high <= upper_band + tolerance)
    recent_up = touched_up.shift(1, fill_value=False).rolling(pullback_bars, min_periods=1).max().astype(bool)
    recent_down = touched_down.shift(1, fill_value=False).rolling(pullback_bars, min_periods=1).max().astype(bool)
    bullish = uptrend & recent_up & (close > fast_line) & (close > opening)
    bearish = downtrend & recent_down & (close < fast_line) & (close < opening)
    bullish = bullish & ~bullish.shift(1, fill_value=False)
    bearish = bearish & ~bearish.shift(1, fill_value=False)
    out = pd.Series(np.select([bullish, bearish], [1, -1], default=0), index=df.index)
    out.iloc[:slow * 3] = 0
    return out


def sig_breakout_retest(df: pd.DataFrame, lookback: int = 20, tolerance_atr: float = 0.15,
                        retest_bars: int = 5) -> pd.Series:
    """Confirm the first retest within five candles of a range breakout."""
    high, low, close = df["high"], df["low"], df["close"]
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    resistance = high.rolling(lookback).max().shift(1).to_numpy()
    support = low.rolling(lookback).min().shift(1).to_numpy()
    highs, lows, closes, volatility = high.to_numpy(), low.to_numpy(), close.to_numpy(), atr.to_numpy()
    values = np.zeros(len(df), dtype=int)
    pending = []
    for i in range(lookback, len(df)):
        remaining = []
        for start, level, side in pending:
            if i - start > retest_bars:
                continue
            tolerance = volatility[i] * tolerance_atr
            if side * (closes[i] - level) <= 0:
                continue
            touched = lows[i] <= level + tolerance if side == 1 else highs[i] >= level - tolerance
            if touched and np.isfinite(tolerance):
                values[i] = side
            else:
                remaining.append((start, level, side))
        if closes[i] > resistance[i]:
            remaining.append((i, resistance[i], 1))
        elif closes[i] < support[i]:
            remaining.append((i, support[i], -1))
        pending = remaining
    out = pd.Series(values, index=df.index)
    out.iloc[:lookback + 14] = 0
    return out


def sig_meanrev(df: pd.DataFrame, period: int = 14, lo: float = 30, hi: float = 70,
                band_period: int = 20, width: float = 2.0) -> pd.Series:
    """Mean reversion on RSI leaving an extreme as price re-enters its Bollinger band."""
    close = df["close"]
    rsi_value = feed.rsi(close, period)
    middle = close.rolling(band_period).mean()
    deviation = close.rolling(band_period).std(ddof=0)
    lower, upper = middle - width * deviation, middle + width * deviation
    out = pd.Series(0, index=df.index)
    bullish = (rsi_value.shift(1) < lo) & (rsi_value >= lo) & (close.shift(1) <= lower.shift(1)) & (close > lower)
    bearish = (rsi_value.shift(1) > hi) & (rsi_value <= hi) & (close.shift(1) >= upper.shift(1)) & (close < upper)
    out[bullish] = 1
    out[bearish] = -1
    out.iloc[: max(period, band_period) * 3] = 0
    return out


def sig_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.Series:
    """Pulse: Supertrend direction, +1 green/up and -1 red/down."""
    high, low, close = df["high"], df["low"], df["close"]
    previous_close = close.shift(1)
    tr = pd.concat([high-low, (high-previous_close).abs(), (low-previous_close).abs()], axis=1).max(axis=1)
    atr = pd.Series(np.nan, index=df.index, dtype=float)
    if len(tr) >= period:
        atr.iloc[period - 1] = tr.iloc[:period].mean()
        for i in range(period, len(tr)):
            atr.iloc[i] = (atr.iloc[i - 1] * (period - 1) + tr.iloc[i]) / period
    midpoint = (high + low) / 2
    upper = midpoint + multiplier * atr
    lower = midpoint - multiplier * atr
    final_upper, final_lower = upper.copy(), lower.copy()
    direction = pd.Series(0, index=df.index, dtype=int)
    if len(df) >= period:
        direction.iloc[period - 1] = -1
    for i in range(period, len(df)):
        if pd.isna(atr.iloc[i]):
            continue
        final_upper.iloc[i] = upper.iloc[i] if (upper.iloc[i] < final_upper.iloc[i-1] or close.iloc[i-1] > final_upper.iloc[i-1]) else final_upper.iloc[i-1]
        final_lower.iloc[i] = lower.iloc[i] if (lower.iloc[i] > final_lower.iloc[i-1] or close.iloc[i-1] < final_lower.iloc[i-1]) else final_lower.iloc[i-1]
        if direction.iloc[i-1] > 0:
            direction.iloc[i] = -1 if close.iloc[i] < final_lower.iloc[i] else 1
        else:
            direction.iloc[i] = 1 if close.iloc[i] > final_upper.iloc[i] else -1
    direction.iloc[:period*3] = 0
    return direction


def sig_stoch(df: pd.DataFrame, period: int = 14, smooth: int = 3,
              lo: float = 20, hi: float = 80) -> pd.Series:
    low = df["low"].rolling(period).min()
    high = df["high"].rolling(period).max()
    k = 100 * (df["close"] - low) / (high - low).replace(0, np.nan)
    k = k.rolling(smooth).mean()
    out = pd.Series(0, index=df.index)
    out[(k.shift(1) < lo) & (k >= lo)] = 1
    out[(k.shift(1) > hi) & (k <= hi)] = -1
    out.iloc[:period * 3] = 0
    return out


def sig_cci(df: pd.DataFrame, period: int = 20, extreme: float = 100) -> pd.Series:
    typical = (df["high"] + df["low"] + df["close"]) / 3
    mean = typical.rolling(period).mean()
    mad = typical.rolling(period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    cci = (typical - mean) / (0.015 * mad.replace(0, np.nan))
    out = pd.Series(0, index=df.index)
    out[(cci.shift(1) < -extreme) & (cci >= -extreme)] = 1
    out[(cci.shift(1) > extreme) & (cci <= extreme)] = -1
    out.iloc[:period * 3] = 0
    return out


def sig_adx(df: pd.DataFrame, period: int = 14, threshold: float = 20) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift()).abs(), (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    out = pd.Series(0, index=df.index)
    out[(adx >= threshold) & (plus_di > minus_di)] = 1
    out[(adx >= threshold) & (minus_di > plus_di)] = -1
    out.iloc[:period * 3] = 0
    return out


def sig_bollinger(df: pd.DataFrame, period: int = 20, width: float = 2.0) -> pd.Series:
    close = df["close"]
    middle = close.rolling(period).mean()
    deviation = close.rolling(period).std(ddof=0)
    lower, upper = middle - width * deviation, middle + width * deviation
    out = pd.Series(0, index=df.index)
    out[(close <= lower) & (close.shift(1) > lower.shift(1))] = 1
    out[(close >= upper) & (close.shift(1) < upper.shift(1))] = -1
    out.iloc[: period * 2] = 0
    return out


def sig_engulfing(df: pd.DataFrame) -> pd.Series:
    open_price, close = df["open"], df["close"]
    prior_open, prior_close = open_price.shift(1), close.shift(1)
    bullish = (close > open_price) & (prior_close < prior_open) & (open_price <= prior_close) & (close >= prior_open)
    bearish = (close < open_price) & (prior_close > prior_open) & (open_price >= prior_close) & (close <= prior_open)
    return pd.Series(np.select([bullish, bearish], [1, -1], default=0), index=df.index)


def sig_random(df: pd.DataFrame, rate: float = 0.02, seed: int = 7) -> pd.Series:
    """Baseline: random direction at random times. Any real strategy must beat this."""
    mask = np.random.default_rng(seed).random(len(df)) < rate           # separate streams, so the first
    side = np.where(np.random.default_rng(seed + 1).random(len(df)) < 0.5, -1, 1)   # N values never depend on len(df)
    return pd.Series(np.where(mask, side, 0), index=df.index)


STRATEGIES = {
    "tod":    (sig_tod,    {"conf": 0.80, "train_days": 5},
               {"conf": [0.75, 0.80, 0.85, 1.0], "train_days": [4, 5, 6]}),
    "rsi":    (sig_rsi,    {"period": 14, "lo": 30, "hi": 70, "mode": "revert"},
               {"period": [7, 14], "lo": [20, 25, 30], "hi": [70, 75, 80], "mode": ["revert", "trend"]}),
    "ema":    (sig_ema,    {"fast": 9, "slow": 21, "mode": "trend"},
               {"fast": [5, 9, 12], "slow": [13, 21, 26], "mode": ["trend", "fade"]}),
    "streak": (sig_streak, {"n": 3, "mode": "revert"},
               {"n": [2, 3, 4, 5], "mode": ["revert", "momentum"]}),
    "macd":   (sig_macd, {"fast": 12, "slow": 26, "signal": 9},
               {"fast": [8, 12], "slow": [21, 26], "signal": [6, 9]}),
    "trend":  (sig_trend, {"fast": 9, "slow": 21, "macd_fast": 12, "macd_slow": 26, "macd_signal": 9},
               {"fast": [5, 9], "slow": [13, 21], "macd_fast": [12], "macd_slow": [26], "macd_signal": [9]}),
    "pullback": (sig_pullback, {"fast": 9, "slow": 21}, {"fast": [5, 9, 12], "slow": [13, 21, 26]}),
    "breakout": (sig_breakout_retest, {"lookback": 20, "tolerance_atr": 0.15}, {"lookback": [10, 20, 30], "tolerance_atr": [0.1, 0.15, 0.2]}),
    "meanrev": (sig_meanrev, {"period": 14, "lo": 30, "hi": 70, "band_period": 20, "width": 2.0},
                {"period": [7, 14], "lo": [25, 30], "hi": [70, 75], "band_period": [14, 20], "width": [1.8, 2.0]}),
    "bb":     (sig_bollinger, {"period": 20, "width": 2.0},
               {"period": [14, 20], "width": [1.8, 2.0, 2.2]}),
    "engulf": (sig_engulfing, {}, {}),
    "random": (sig_random, {"rate": 0.02, "seed": 7}, {"seed": [7]}),
}


# ======================================================================================
# Execution simulator
# ======================================================================================
@dataclass
class Opts:
    gap: int = 1                    # minimum minutes between entries
    mtg: bool = False               # 1 martingale step on the next candle after a loss
    mtg_mult: float = 2.0           # stake multiplier of the martingale trade
    min_payout: float = 0.0         # skip entries whose candle payout is below this
    default_payout: float = DEFAULT_PAYOUT
    is_frac: float = 0.5            # share of the date range used as in-sample
    min_is_trades: int = 100        # a sweep candidate needs at least this many in-sample trades
    sweep: bool = False
    names: tuple = ("tod", "trend", "pullback", "breakout", "meanrev", "rsi", "ema", "streak", "random")


EMPTY_TRADES = ["entry", "side", "result", "net", "payout", "pair"]


def run_trades(df: pd.DataFrame, sig: pd.Series, o: Opts) -> pd.DataFrame:
    n = len(df)
    if n < 3:
        return pd.DataFrame(columns=EMPTY_TRADES)
    d = df["dir"].to_numpy()
    pay = (df["payout"] if "payout" in df else pd.Series(np.nan, index=df.index)).fillna(o.default_payout).to_numpy() / 100.0
    mins = df.index.values.astype("datetime64[m]").astype("int64")
    s = sig.reindex(df.index).fillna(0).to_numpy()
    rows, free = [], 0
    for i in np.flatnonzero(s):
        e = i + 1                                           # entry candle = the one AFTER the signal candle
        if e >= n or e < free or mins[e] - mins[i] != 1:    # busy, end of data, or a gap in the data
            continue
        if pay[e] * 100 < o.min_payout:
            continue
        side, p, used, out = int(s[i]), pay[e], 1, d[e]
        if out == 0:
            res, net = "TIE", 0.0
        elif out == side:
            res, net = "WIN", p
        elif not o.mtg:
            res, net = "LOSS", -1.0
        else:
            if e + 1 >= n or mins[e + 1] - mins[e] != 1:
                continue
            used, out2, p2 = 2, d[e + 1], pay[e + 1]
            if out2 == side:
                res, net = "WIN1", -1.0 + o.mtg_mult * p2
            elif out2 == 0:
                res, net = "LOSS_TIE", -1.0
            else:
                res, net = "LOSS", -(1.0 + o.mtg_mult)
        free = max(e + used, e + o.gap)
        rows.append((df.index[e], side, res, net, p * 100, ""))
    return pd.DataFrame(rows, columns=EMPTY_TRADES)


# ======================================================================================
# Statistics
# ======================================================================================
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z * z / n
    centre = ph + z * z / (2 * n)
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return (centre - half) / den, (centre + half) / den


def summarize(tr: pd.DataFrame) -> dict:
    n = len(tr)
    if n == 0:
        return {"n": 0}
    tr = tr.sort_values("entry")
    net = tr["net"].to_numpy()
    wins = int(tr["result"].isin(["WIN", "WIN1"]).sum())
    losses = int(tr["result"].isin(["LOSS", "LOSS_TIE"]).sum())
    direct = int((tr["result"] == "WIN").sum())
    ties = int((tr["result"] == "TIE").sum())
    settled = max(wins + losses, 1)
    mean = float(net.mean())
    se = float(net.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    t = mean / se if se and se > 0 else 0.0
    p = math.erfc(abs(t) / math.sqrt(2))                    # two-sided, normal approximation
    eq = np.cumsum(net)
    max_dd = float(np.max(np.maximum.accumulate(np.concatenate([[0], eq])) - np.concatenate([[0], eq])))
    streak = best = 0
    for r in tr["result"]:
        streak = streak + 1 if r in ("LOSS", "LOSS_TIE") else 0
        best = max(best, streak)
    avg_p = float(tr["payout"].mean()) / 100
    lo, hi = wilson(direct, settled)
    has_mtg = bool(tr["result"].isin(["WIN1", "LOSS_TIE"]).any())
    return {"n": n, "has_mtg": has_mtg, "wins": wins, "losses": losses, "ties": ties, "direct": direct,
            "win": wins / settled, "direct_rate": direct / settled, "win_lo": lo, "win_hi": hi,
            "be": 1 / (1 + avg_p), "ev": mean, "ev_lo": mean - 1.96 * se if n > 1 else float("nan"),
            "ev_hi": mean + 1.96 * se if n > 1 else float("nan"), "p": p, "net": float(net.sum()),
            "max_dd": max_dd, "max_streak": best, "avg_payout": avg_p * 100}


def verdict(s: dict) -> str:
    if s.get("n", 0) < 100:
        return "too few trades to judge"
    if s["ev_lo"] > 0:
        return "positive EV (95% CI above 0): confirm on fresh data before trusting"
    if s["ev_hi"] < 0:
        return "NEGATIVE EV: loses money"
    if s["ev_hi"] - s["ev_lo"] > 0.15:
        return "inconclusive: the interval is still too wide, needs more trades (more pairs or more days)"
    return "no detectable edge"


# ======================================================================================
# Running strategies over many pairs, with IS/OOS split and sweeps
# ======================================================================================
def split_time(dfs: dict, frac: float) -> pd.Timestamp:
    lo = min(df.index.min() for df in dfs.values())
    hi = max(df.index.max() for df in dfs.values())
    return (lo + (hi - lo) * frac).normalize()


def all_trades(name: str, params: dict, dfs: dict, o: Opts) -> pd.DataFrame:
    fn = STRATEGIES[name][0]
    parts = []
    for pair, df in dfs.items():
        t = run_trades(df, fn(df, **params), o)
        t["pair"] = pair
        parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=EMPTY_TRADES)


def evaluate(name: str, dfs: dict, o: Opts) -> dict:
    split = split_time(dfs, o.is_frac)
    default, grid = STRATEGIES[name][1], STRATEGIES[name][2]
    combos = [default]
    if o.sweep:
        keys = list(grid)
        combos = [dict(default, **dict(zip(keys, vals))) for vals in itertools.product(*(grid[k] for k in keys))]
    best = None
    for params in combos:
        tr = all_trades(name, params, dfs, o)
        is_tr, oos_tr = tr[tr["entry"] < split], tr[tr["entry"] >= split]
        s_is = summarize(is_tr)
        if o.sweep and s_is.get("n", 0) < o.min_is_trades:
            continue
        if best is None or s_is.get("ev", -9) > best["is"].get("ev", -9):
            best = {"params": params, "is": s_is, "oos": summarize(oos_tr), "trades": tr}
    if best is None:                                         # nothing met the minimum: report defaults anyway
        tr = all_trades(name, default, dfs, o)
        best = {"params": default, "is": summarize(tr[tr["entry"] < split]),
                "oos": summarize(tr[tr["entry"] >= split]), "trades": tr}
    best.update(name=name, k=len(combos), split=split)
    best["p_adj_is"] = min(1.0, best["is"]["p"] * len(combos)) if best["is"].get("n") else float("nan")
    return best


def suite(dfs: dict, o: Opts) -> list[dict]:
    return [evaluate(n, dfs, o) for n in o.names]


# ======================================================================================
# Reporting
# ======================================================================================
def _win_text(s: dict) -> str:
    if s.get("has_mtg"):
        return (f"win {s['direct_rate'] * 100:5.1f}% direct / {s['win'] * 100:5.1f}% incl. MTG1 "
                f"(direct break-even {s['be'] * 100:4.1f}%)")
    return f"win {s['win'] * 100:5.1f}% (break-even {s['be'] * 100:4.1f}%)"


def _fmt(label: str, s: dict) -> str:
    if s.get("n", 0) == 0:
        return f"  {label:<14} no trades"
    return (f"  {label:<14} n={s['n']:<6} {_win_text(s)}   "
            f"EV {s['ev']:+.3f} [{s['ev_lo']:+.3f}, {s['ev_hi']:+.3f}]  p={s['p']:.3f}  "
            f"net {s['net']:+.1f}  maxDD {s['max_dd']:.1f}  streak {s['max_streak']}")


def report(results: list[dict], o: Opts, dfs: dict) -> str:
    days = max((df.index.max() - df.index.min()).days + 1 for df in dfs.values())
    lines = [f"BACKTEST · {len(dfs)} pairs · ~{days} days · M1 expiry · "
             f"{'MTG1 x' + format(o.mtg_mult, 'g') if o.mtg else 'no martingale'} · min payout {o.min_payout:.0f}% · gap {o.gap}m",
             f"In-sample: before {results[0]['split']:%Y-%m-%d}  |  Out-of-sample: from then on "
             "(only the OUT-OF-SAMPLE rows are an honest estimate)",
             "EV = average result per trade in stake units (win +payout, loss -1). Positive EV is the only thing that matters.", ""]
    for r in results:
        pr = ", ".join(f"{k}={v}" for k, v in r["params"].items())
        lines.append(f"■ {r['name'].upper()}  ({pr})" + (f"   [best of {r['k']} combos by in-sample EV]" if r["k"] > 1 else ""))
        lines.append(_fmt("in-sample", r["is"]))
        lines.append(_fmt("OUT-OF-SAMPLE", r["oos"]))
        if r["k"] > 1 and r["is"].get("n"):
            lines.append(f"  in-sample p-value after correcting for {r['k']} combos tried: {r['p_adj_is']:.3f}")
        lines.append(f"  → {verdict(r['oos'])}")
        lines.append("")
    base = next((r for r in results if r["name"] == "random"), None)
    if base and base["oos"].get("n"):
        lines.append(f"Random-entry baseline EV: {base['oos']['ev']:+.3f} per trade. A strategy that isn't clearly above this has no edge.")
    if o.mtg:
        lines.append("MTG note: even random entries 'win' about 75% of the time with one martingale step, because it gives two tries. "
                     "The misses cost 1 + the multiplier. A win rate that includes MTG1 means nothing on its own: judge only by EV.")
    lines.append("Reminder: a result is only evidence of an edge if EV is positive with the whole 95% interval above 0, "
                 "out-of-sample, on enough trades.")
    return "\n".join(lines)


def quick_suite(dfs: dict, o: Opts | None = None) -> str:
    """Compact version for Telegram."""
    o = o or Opts()
    results = suite(dfs, o)
    days = max((df.index.max() - df.index.min()).days + 1 for df in dfs.values())
    out = [f"📈 BACKTEST · {len(dfs)} pairs · ~{days} days", "Out-of-sample, M1, flat stake, real payouts", ""]
    for r in results:
        s = r["oos"]
        if s.get("n", 0) == 0:
            out.append(f"{r['name'].upper():<7} no trades")
            continue
        wr = (f"win {s['direct_rate'] * 100:.1f}% direct, {s['win'] * 100:.1f}% w/ MTG" if s.get("has_mtg")
              else f"win {s['win'] * 100:.1f}% (BE {s['be'] * 100:.1f}%)")
        out.append(f"{r['name'].upper():<7} n={s['n']}  {wr}  EV {s['ev']:+.3f} [{s['ev_lo']:+.3f},{s['ev_hi']:+.3f}]")
        out.append(f"        → {verdict(s)}")
    return "\n".join(out)


# ======================================================================================
# CLI
# ======================================================================================
def _select_for_fetch(args, allm: dict) -> list[str]:
    if args.pairs and args.pairs.upper() != "ALL":
        return [p.strip() for p in args.pairs.split(",") if p.strip()]
    syms = [s for s, m in allm.items() if float(m.get("payout_percent", 0)) >= args.min_payout]
    return pick_market(syms, args.market)


async def _fetch(args) -> None:
    import aiohttp
    import signals

    async with aiohttp.ClientSession() as session:
        broker = args.broker
        allm = await feed.get_all_markets(session, broker)
        pairs = _select_for_fetch(args, allm)
        print(f"Fetching {len(pairs)} pairs ({args.days} days each)...")
        done = 0

        async def one(pair):
            nonlocal done
            try:
                df = await signals.load_history(session, pair, args.days, broker)
                total = save_store(pair, df) if df is not None else 0
            except Exception as e:
                total = f"failed ({e})"
            done += 1
            print(f"  [{done}/{len(pairs)}] {pair}: {total} candles stored")

        await asyncio.gather(*[one(p) for p in pairs])
    print(f"Done. Data in ./{DATA_DIR}. Run this daily to build a longer history.")


async def _fetch_pattern_data(args) -> None:
    import aiohttp
    import signals
    async with aiohttp.ClientSession() as session:
        allm = await feed.get_all_markets(session, args.broker)
        pairs = _select_for_fetch(args, allm)
        semaphore = asyncio.Semaphore(8)
        async def one(pair):
            async with semaphore:
                try:
                    df = await signals.load_history(session, pair, 14, args.broker, full_refresh=True)
                    return pair, save_store(pair, df) if df is not None else 0
                except Exception as exc:
                    return pair, f"failed ({exc})"
        results = await asyncio.gather(*(one(pair) for pair in pairs))
    print(f"Fetched 14-day history for {len(pairs)} eligible pairs")
    for pair, result in results:
        print(f"{pair}: {result} candles")


def _run(args) -> None:
    global DATA_DIR
    DATA_DIR = PO_DATA_DIR if args.broker == "pocket_option" else storage.directory_path("BT_DATA_DIR", "bt_data")
    if args.fetch and args.cmd == "pattern-backtest":
        asyncio.run(_fetch_pattern_data(args))
    elif args.fetch:
        asyncio.run(_fetch(args))
    pairs = local_pairs()
    if args.pairs and args.pairs.upper() != "ALL":
        pairs = [p for p in args.pairs.split(",") if p in pairs]
    pairs = pick_market(pairs, args.market)
    dfs = {p: load_store(p) for p in pairs}
    dfs = {p: d for p, d in dfs.items() if d is not None and len(d) > 500}
    if args.cmd == "pattern-backtest":
        import signals
        strategies = ("time", "trend", "meanrev", "stoch", "cci", "adx")
        rows = []
        for pair, df in dfs.items():
            days = signals.history_days(df)
            for strategy in strategies:
                for train_days in range(5, 15):
                    if days <= train_days:
                        rows.append((pair, strategy, train_days, 0, None, "insufficient history"))
                        continue
                    score = signals.rolling_same_minute_backtest(df, strategy, train_days)
                    rows.append((pair, strategy, train_days, score["trades"], score["win_rate"], "ok"))
        print(f"Same-minute rolling pattern backtest · {len(dfs)} pairs · strategies={len(strategies)} · train windows=5–14 days")
        print("Pair          Strategy  Train  Trades  WinRate  Status")
        for pair, strategy, train, n, rate, status in rows:
            rate_text = f"{rate:.1%}" if rate is not None else "n/a"
            print(f"{pair:<13} {strategy:<8} {train:>5} {n:>7} {rate_text:>8}  {status}")
        return
    if not dfs:
        sys.exit("No stored data. Run:  python backtest.py fetch --market otc")
    names = tuple(STRATEGIES) if args.strategy == "all" else tuple(args.strategy.split(","))
    o = Opts(gap=args.gap, mtg=args.mtg, mtg_mult=args.mtg_mult, min_payout=args.min_payout,
             default_payout=args.payout, is_frac=args.is_frac, sweep=args.sweep, names=names)
    results = suite(dfs, o)
    print(report(results, o, dfs))
    if args.trades_out:
        pd.concat([r["trades"].assign(strategy=r["name"]) for r in results]).to_csv(args.trades_out, index=False)
        print(f"Trades written to {args.trades_out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--market", choices=["otc", "real", "both"], default="otc")
    common.add_argument("--pairs", default="ALL", help="ALL or comma-separated symbols, e.g. EURUSD_otc,GBPUSD_otc")
    common.add_argument("--min-payout", type=float, default=75.0)
    common.add_argument("--broker", choices=["quotex", "pocket_option"], default="quotex")
    f = sub.add_parser("fetch", parents=[common], help="download candles and merge them into the local store")
    f.add_argument("--days", type=int, default=8)
    imp = sub.add_parser("import-po", help="import a Pocket Option all-pairs JSON export")
    imp.add_argument("file", help="path to the Pocket Option JSON export")
    r = sub.add_parser("run", parents=[common], help="backtest the stored data")
    r.add_argument("--strategy", default="all", help="all or a comma list of: " + ",".join(STRATEGIES))
    r.add_argument("--sweep", action="store_true", help="search parameters in-sample, report out-of-sample")
    r.add_argument("--mtg", action="store_true", help="add 1 martingale step")
    r.add_argument("--mtg-mult", type=float, default=2.0)
    r.add_argument("--gap", type=int, default=1, help="minimum minutes between entries")
    r.add_argument("--payout", type=float, default=DEFAULT_PAYOUT, help="payout %% used when the data has none")
    r.add_argument("--is-frac", type=float, default=0.5)
    r.add_argument("--trades-out", default="")
    r.add_argument("--fetch", action="store_true", help="fetch before running")
    r.add_argument("--days", type=int, default=8)
    pr = sub.add_parser("pattern-backtest", parents=[common], help="rolling same-minute evaluation over 5–14 day training windows")
    pr.add_argument("--fetch", action="store_true", help="fetch before running")
    pr.add_argument("--days", type=int, default=14, help="fixed 14-day fetch is used for this report")
    args = ap.parse_args(argv)
    if args.cmd == "import-po":
        pairs, candles = import_pocket_option_export(args.file)
        print(f"Imported {candles} candles for {pairs} Pocket Option pairs into ./{PO_DATA_DIR}")
    elif args.cmd == "fetch":
        DATA_DIR = PO_DATA_DIR if args.broker == "pocket_option" else storage.directory_path("BT_DATA_DIR", "bt_data")
        asyncio.run(_fetch(args))
    else:
        _run(args)


if __name__ == "__main__":
    main()
