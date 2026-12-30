"""Falcon Eye Scan: replay every candle-based strategy over the last hour, use only a strong setup.

Tested: Fast (Supertrend), Deep, Advance 3/5 4/5 5/5 and Micro Trend, each with pressure OFF and ON.
Pro Scan and Auto Heatmap need days of history, so one hour cannot replay them.
"""

import os

import pandas as pd

import advance_scan
import deep_scan
import micro_scan
import fast_scan
import pro_scan

TEST_CANDLES = 60                                                  # one hour of M1 entries
MIN_TRADES = int(os.getenv("FALCON_MIN_TRADES", "5"))
MIN_WIN_MTG = float(os.getenv("FALCON_MIN_WIN_MTG", "0.80"))       # direct + MTG 1
MIN_WIN_DIRECT = float(os.getenv("FALCON_MIN_WIN_DIRECT", "0.65"))
MIN_HALF = float(os.getenv("FALCON_MIN_HALF", "0.85"))             # must hold in both halves
FLIP_AT = int(os.getenv("LIVE_FLIP_PRESSURE", "65")) / 100


def _directions(window: pd.DataFrame, trend) -> dict:
    """Every strategy's CALL / PUT / None on the last candle of `window`."""
    out = {"Fast": trend, "Deep": deep_scan.evaluate(window)[0], "Micro Trend": micro_scan.evaluate(window)[0]}
    votes = list(advance_scan.evaluate(window, 3)[1].values())
    buys, sells = votes.count("BUY"), votes.count("SELL")
    for need in (3, 4, 5):
        out[f"Advance {need}/5"] = "CALL" if buys >= need else "PUT" if sells >= need else None
    return out


def _pressured(side: str, candle) -> str:
    """Pressure ON: flip when the decision candle shows strong opposite pressure."""
    span = float(candle["high"] - candle["low"])
    if span <= 0:
        return side
    buyers = float(candle["close"] - candle["low"]) / span
    against = 1 - buyers if side == "CALL" else buyers
    return ("PUT" if side == "CALL" else "CALL") if against >= FLIP_AT - 1e-9 else side


def _against(side: str, trend_value) -> bool:
    """True when the Supertrend points the other way."""
    return (side == "CALL" and trend_value < 0) or (side == "PUT" and trend_value > 0)


def _outcome(data: pd.DataFrame, at: int, side: str) -> str | None:
    """WIN, WIN1 or LOSS for an entry on candle `at`; None if it can't be scored (doji entry or gap)."""
    first, second = data.iloc[at], data.iloc[at + 1]
    if data.index[at + 1] - data.index[at] != pd.Timedelta(minutes=1) or first["close"] == first["open"]:
        return None
    up = side == "CALL"
    if (first["close"] > first["open"]) == up:
        return "WIN"
    return "WIN1" if second["close"] != second["open"] and (second["close"] > second["open"]) == up else "LOSS"


def _rate(results: list) -> float:
    return sum(r != "LOSS" for r in results) / len(results) if results else 0.0


def evaluate(frame: pd.DataFrame | None, running: pd.Timestamp, entry, trend_of=None,
             trend_only: bool = False) -> tuple[str | None, dict]:
    """(side, setup) for the candle opening at `entry`, or (None, {}) when nothing is strong enough.

    Only candles closed before `running` are used. `trend_of(closed)` returns the Supertrend series."""
    if frame is None or not {"open", "high", "low", "close"}.issubset(frame.columns):
        return None, {}
    data = frame[["open", "high", "low", "close"]].astype(float).dropna().sort_index()
    data = data[data.index < running]
    if len(data) < 75 or data.index[-1] < running - pd.Timedelta(minutes=1):
        return None, {}
    # candles from the last closed one to the entry candle: 2 for "next candle", more for later slots
    lead = int((pd.Timestamp(entry) - data.index[-1]) / pd.Timedelta(minutes=1))
    if lead < 1:
        return None, {}
    if trend_of is None:
        import backtest
        trend_of = lambda d: backtest.sig_supertrend(d, period=10, multiplier=3)
    trend = trend_of(data)

    def decide(i):
        value = int(trend.iloc[i])
        return _directions(data.iloc[max(0, i - 99):i + 1], "CALL" if value > 0 else "PUT" if value < 0 else None)

    end = len(data) - lead - 1                       # last decision whose entry and MTG candles closed
    history: dict = {}
    for i in range(max(59, end - TEST_CANDLES), end):
        for name, side in decide(i).items():
            if not side or data.index[i + lead] - data.index[i] != pd.Timedelta(minutes=lead):
                continue
            for pressure in (False, True):
                used = _pressured(side, data.iloc[i]) if pressure else side
                if trend_only and _against(used, trend.iloc[i]):
                    continue
                result = _outcome(data, i + lead, used)
                if result:
                    history.setdefault((name, pressure), []).append(result)

    best = None
    for name, side in decide(len(data) - 1).items():
        if not side:
            continue
        for pressure in (False, True):
            if trend_only and _against(_pressured(side, data.iloc[-1]) if pressure else side, trend.iloc[-1]):
                continue
            results = history.get((name, pressure), [])
            n = len(results)
            if n < MIN_TRADES:
                continue
            total, direct = _rate(results), results.count("WIN") / n
            if total < MIN_WIN_MTG or direct < MIN_WIN_DIRECT:
                continue
            if min(_rate(results[:n // 2]), _rate(results[n // 2:])) < MIN_HALF:
                continue
            z = 1.96                                 # Wilson lower bound: more trades count for more
            score = ((total + z * z / (2 * n) - z * ((total * (1 - total) + z * z / (4 * n)) / n) ** 0.5)
                     / (1 + z * z / n), direct)
            if best is None or score > best[0]:
                used = _pressured(side, data.iloc[-1]) if pressure else side
                best = (score, used, {"strategy": name, "pressure": pressure, "trades": n,
                                      "win_mtg": round(total * 100), "win_direct": round(direct * 100)})
    return (best[1], best[2]) if best else (None, {})
