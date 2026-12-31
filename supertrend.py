"""Standard Supertrend line. Green (below price) means CALL, red (above price) means PUT."""

import os

import pandas as pd

PERIOD = int(os.getenv("SUPERTREND_PERIOD", "10"))
MULTIPLIER = float(os.getenv("SUPERTREND_MULTIPLIER", "3"))


def compute(frame: pd.DataFrame, period: int = PERIOD, multiplier: float = MULTIPLIER) -> pd.DataFrame:
    """Columns `line` and `direction` (+1 green, -1 red, 0 while warming up) for every candle."""
    high, low, close = (frame[k].astype(float) for k in ("high", "low", "close"))
    true_range = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
                           axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    middle = (high + low) / 2
    upper, lower = (middle + multiplier * atr).to_numpy(), (middle - multiplier * atr).to_numpy()
    price = close.to_numpy()
    line, direction = [float("nan")] * len(frame), [0] * len(frame)
    top = bottom = None
    trend = 1
    for i in range(len(frame)):
        if pd.isna(upper[i]):
            continue
        if top is None:
            top, bottom = upper[i], lower[i]
        else:
            flip_up, flip_down = price[i] > top, price[i] < bottom
            # a band only tightens, unless price closed through it on the previous candle
            top = upper[i] if upper[i] < top or price[i - 1] > top else top
            bottom = lower[i] if lower[i] > bottom or price[i - 1] < bottom else bottom
            if trend < 0 and flip_up:
                trend = 1
            elif trend > 0 and flip_down:
                trend = -1
        line[i], direction[i] = (bottom if trend > 0 else top), trend
    return pd.DataFrame({"line": line, "direction": direction}, index=frame.index)


def side(frame: pd.DataFrame | None) -> str | None:
    """CALL / PUT from the line colour on the latest candle."""
    if frame is None or len(frame) < 40:
        return None
    value = int(compute(frame)["direction"].iloc[-1])
    return "CALL" if value > 0 else "PUT" if value < 0 else None
