"""Micro Trend Scan: direction from the colour of the last 10 closed M1 candles."""

import pandas as pd

CANDLES = 10


def evaluate(frame: pd.DataFrame | None, running: pd.Timestamp | None = None) -> tuple[str | None, int, int]:
    """(CALL / PUT / None, green count, red count). The candle still forming is left out.

    Dojis (open == close) count for neither side; an equal count gives no signal."""
    if frame is None or not {"open", "close"}.issubset(frame.columns):
        return None, 0, 0
    data = frame[["open", "close"]].astype(float).dropna().sort_index()
    if running is not None:
        data = data[data.index < running]
    if len(data) < CANDLES:
        return None, 0, 0
    last = data.tail(CANDLES)
    green = int((last["close"] > last["open"]).sum())
    red = int((last["close"] < last["open"]).sum())
    return ("CALL" if green > red else "PUT" if red > green else None), green, red
