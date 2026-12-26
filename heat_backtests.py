"""Background historical simulations. Pressure uses the last closed candle as a proxy."""

import itertools
import json
import os
import threading

import numpy as np
import pandas as pd

import advance_scan
import backtest
import deep_scan
import storage

FILE = storage.file_path("HEAT_BACKTEST_DB", "heat_backtests.json")
LOCK = threading.RLock()


def load():
    with LOCK:
        try:
            with open(FILE, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}


def save_pair(broker, pair, result):
    with LOCK:
        data = load()
        data.setdefault(broker, {})[pair] = result
        tmp = FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False)
        os.replace(tmp, FILE)


def seed_pairs(entries):
    with LOCK:
        data = load()
        for broker, pair, result in entries:
            old = data.setdefault(broker, {}).get(pair)
            if not old or old.get("stamp") != result["stamp"]:
                data[broker][pair] = result
        tmp = FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False)
        os.replace(tmp, FILE)


def pressure_filter(df, signal):
    span = (df.high - df.low).replace(0, np.nan)
    pressure = (df.close - df.low) / span
    return signal.where(((signal > 0) & (pressure >= .60)) |
                        ((signal < 0) & (pressure <= .40)), 0)


def simulate(df):
    df = df.sort_index().tail(20160).copy()
    if len(df) < 200 or not {"open", "high", "low", "close", "dir"}.issubset(df.columns):
        return []
    split = df.index[max(int(len(df) * .7), len(df) - 1200)]
    opts = backtest.Opts(mtg=True)
    results = []

    def record(label, signal):
        for pressure in (False, True):
            s = pressure_filter(df, signal) if pressure else signal
            # Indicators retain their full warm-up history. Only the held-out
            # window and its preceding signal candle need trade simulation.
            start = max(0, df.index.get_loc(split) - 1)
            trades = backtest.run_trades(df.iloc[start:], s.iloc[start:], opts)
            oos = trades[trades.entry >= split]
            wins = int(oos.result.isin(["WIN", "WIN1"]).sum())
            losses = int(oos.result.isin(["LOSS", "LOSS_TIE"]).sum())
            results.append(dict(setting=label, pressure=pressure, wins=wins, losses=losses,
                                net=round(float(oos.net.sum()), 3)))

    # Include every existing strategy and its available parameter grid.
    for name, (fn, defaults, grid) in backtest.STRATEGIES.items():
        keys = list(grid)
        combos = itertools.product(*(grid[k] for k in keys)) if keys else [()]
        for values in combos:
            params = dict(defaults, **dict(zip(keys, values)))
            label = name + " " + ",".join(f"{k}={v}" for k, v in params.items())
            record(label, fn(df, **params))

    # Historical scan approximations use closed candles only. Entry is next M1.
    trend = backtest.sig_trend(df)
    tod = backtest.sig_tod(df)
    pulse = backtest.sig_supertrend(df)
    fast = trend.where(trend != 0, tod).where(lambda s: s != 0, pulse)
    record("Fast Scan proxy", fast)
    for window in (3, 6):
        # Window is a live scheduling setting. Historical proxy uses the same
        # next-candle decision, so it cannot distinguish scheduling effects.
        record(f"Pro Scan {window}m proxy", trend.where(trend != 0, tod))

    votes = {n: pd.Series(0, index=df.index, dtype=int) for n in (3, 4, 5)}
    deep = pd.Series(0, index=df.index, dtype=int)
    for i in range(max(59, len(df) - 1201), len(df) - 1):
        frame = df.iloc[max(0, i - 99):i + 1]
        _, av = advance_scan.evaluate(frame)
        buys, sells = list(av.values()).count("BUY"), list(av.values()).count("SELL")
        for n in votes:
            votes[n].iloc[i] = 1 if buys >= n else -1 if sells >= n else 0
        side, _ = deep_scan.evaluate(frame)
        deep.iloc[i] = 1 if side == "CALL" else -1 if side == "PUT" else 0
    for n, signal in votes.items():
        record(f"Advance Scan {n}/5", signal)
    record("Deep Scan 2/3", deep)
    return results
