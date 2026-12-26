"""Candle-based pair heat scores and recorded strategy summaries."""

import math

import pandas as pd

import advance_scan
import deep_scan


def scores(frame):
    """Combine indicator agreement, ADX strength, EMA persistence and ATR activity."""
    if frame is None or not {"high", "low", "close"}.issubset(frame.columns):
        return None
    data = frame[["high", "low", "close"]].astype(float).dropna().tail(100)
    if len(data) < 60:
        return None
    _, votes = advance_scan.evaluate(data)
    _, trend_votes = deep_scan.evaluate(data)
    votes["ADX"] = trend_votes.get("ADX 14", "NEUTRAL")
    buys = sum(v == "BUY" for v in votes.values())
    sells = sum(v == "SELL" for v in votes.values())
    agreement = max(buys, sells)

    close = data.close
    spread = close.ewm(span=9, adjust=False).mean() - close.ewm(span=21, adjust=False).mean()
    recent = spread.tail(10)
    stability = round(100 * max((recent > 0).sum(), (recent < 0).sum()) / len(recent))
    up, down = data.high.diff(), -data.low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    previous = data["close"].shift()
    ranges = pd.concat([(data.high - data.low), (data.high - previous).abs(),
                        (data.low - previous).abs()], axis=1).max(axis=1)
    def smooth(series):
        return series.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr = smooth(ranges)
    baseline = float(atr.tail(50).mean())
    if not math.isfinite(baseline) or baseline <= 0:
        return None
    activity = float(atr.iloc[-1]) / baseline
    if not math.isfinite(activity) or activity <= 0:
        return None
    plus_di = 100 * smooth(plus) / atr.replace(0, float("nan"))
    minus_di = 100 * smooth(minus) / atr.replace(0, float("nan"))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, float("nan"))
    adx = float(smooth(dx).iloc[-1])
    strength = min(100, max(0, adx / 35 * 100)) if math.isfinite(adx) else 0
    heat = round(0.50 * (agreement / 6 * 100) + 0.25 * strength +
                 0.15 * stability + 0.10 * min(100, activity * 80))
    return dict(heat=heat, stability=stability, activity=round(activity, 2), agreement=agreement)


def best_strategies(records, broker):
    groups = {}
    for row in records:
        if row["broker"] != broker or row["result"] not in ("WIN", "WIN1", "LOSS", "LOSS_TIE"):
            continue
        counts = groups.setdefault((row["pair"], row["strategy"]), [0, 0])
        counts[0 if row["result"] in ("WIN", "WIN1") else 1] += 1
    best = {}
    for (pair, strategy), (wins, losses) in groups.items():
        total = wins + losses
        if total < 5:
            continue
        rank = (wins / total, total)
        if pair not in best or rank > best[pair][0]:
            best[pair] = (rank, dict(strategy=strategy, wins=wins, total=total))
    return {pair: value[1] for pair, value in best.items()}


def color(score):
    if score is None:
        return "w"
    return "g" if score["heat"] >= 85 else "y" if score["heat"] >= 70 else "r"
