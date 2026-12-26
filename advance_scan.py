"""M1 indicator voting for Advance Scan."""

import pandas as pd

import feed


def evaluate(frame: pd.DataFrame | None, confirmations: int = 3) -> tuple[str | None, dict[str, str]]:
    """Return a direction when the selected number of indicators agree."""
    if confirmations not in (3, 4, 5):
        raise ValueError("Confirmations must be 3, 4, or 5")
    if frame is None or len(frame) < 60:
        return None, {}
    data = frame[["high", "low", "close"]].astype(float).dropna()
    if len(data) < 60:
        return None, {}
    close = data["close"]
    fast = close.ewm(span=9, adjust=False).mean()
    slow = close.ewm(span=21, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    mean = close.rolling(20).mean()
    deviation = close.rolling(20).std(ddof=0)
    rsi = feed.rsi(close, 14).iloc[-1] if close.diff().abs().tail(14).sum() > 0 else 50
    low = data["low"].rolling(14).min()
    high = data["high"].rolling(14).max()
    stochastic = (100 * (close - low) / (high - low).replace(0, float("nan"))).rolling(3).mean()
    signal = stochastic.rolling(3).mean()

    def compare(a, b):
        return "BUY" if a > b else "SELL" if a < b else "NEUTRAL"

    price = close.iloc[-1]
    upper, lower = mean.iloc[-1] + 2 * deviation.iloc[-1], mean.iloc[-1] - 2 * deviation.iloc[-1]
    band = ("NEUTRAL" if upper <= lower else
            "SELL" if price >= upper else "BUY" if price <= lower else "NEUTRAL")
    votes = {
        "EMA 9/21": compare(fast.iloc[-1], slow.iloc[-1]),
        "BB 20,2": band,
        "RSI": compare(rsi, 50),
        "MACD": compare(macd.iloc[-1], macd_signal.iloc[-1]),
        "Stoch": compare(stochastic.iloc[-1], signal.iloc[-1]),
    }
    buys = sum(v == "BUY" for v in votes.values())
    sells = sum(v == "SELL" for v in votes.values())
    return ("CALL" if buys >= confirmations else "PUT" if sells >= confirmations else None), votes
