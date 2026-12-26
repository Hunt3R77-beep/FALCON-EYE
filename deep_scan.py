"""MACD, EMA and ADX confirmation for Deep Scan."""

import pandas as pd


def evaluate(frame: pd.DataFrame | None) -> tuple[str | None, dict[str, str]]:
    """Require at least two matching indicator votes on the latest available M1 candle."""
    if frame is None or not {"high", "low", "close"}.issubset(frame.columns):
        return None, {}
    data = frame[["high", "low", "close"]].astype(float).dropna()
    if len(data) < 60:
        return None, {}
    close, high, low = data["close"], data["high"], data["low"]
    fast = close.ewm(span=9, adjust=False).mean()
    slow = close.ewm(span=21, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    up, down = high.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    true_range = pd.concat([(high - low), (high - close.shift()).abs(),
                            (low - close.shift()).abs()], axis=1).max(axis=1)

    def smooth(series):
        return series.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    atr = smooth(true_range).replace(0, float("nan"))
    plus_di, minus_di = 100 * smooth(plus) / atr, 100 * smooth(minus) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, float("nan"))
    adx = smooth(dx).iloc[-1]

    def direction(a, b):
        return "BUY" if a > b else "SELL" if a < b else "NEUTRAL"

    votes = {
        "MACD 12/26/9": direction(macd.iloc[-1], signal.iloc[-1]),
        "EMA 9/21": direction(fast.iloc[-1], slow.iloc[-1]),
        "ADX 14": direction(plus_di.iloc[-1], minus_di.iloc[-1]) if adx >= 20 else "NEUTRAL",
    }
    if sum(v == "BUY" for v in votes.values()) >= 2:
        return "CALL", votes
    if sum(v == "SELL" for v in votes.values()) >= 2:
        return "PUT", votes
    return None, votes
