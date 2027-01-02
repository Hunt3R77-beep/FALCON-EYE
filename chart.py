"""Connects the bot to the Falcon Eye chart design. Used as chart.render_signal_chart(candles, item, session, result)."""

import os
from datetime import datetime, timedelta
from io import BytesIO

import pandas as pd

import falcon_chart
import signals
import supertrend

LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
OWNER = os.getenv("OWNER_HANDLE", "@FALCONTRAD3R")
THEMES = falcon_chart.THEMES
DEFAULT_THEME = "midnight"


def _epoch(value) -> int:
    """The shown wall-clock time as seconds, so the chart prints exactly that time."""
    shown = signals.feed_to_display(pd.Timestamp(value).to_pydatetime())
    return int((shown.replace(tzinfo=None) - datetime(1970, 1, 1)).total_seconds())


def render_signal_chart(candles: pd.DataFrame, item: dict, session: dict | None = None,
                        result: bool = False) -> BytesIO:
    meta = (session or {}).get("meta") or {}
    data = candles[["open", "high", "low", "close"]].astype(float).dropna().sort_index()
    data = data[~data.index.duplicated(keep="last")]
    shift = timedelta(0) if signals.CANDLE_TIME_IS_OPEN else timedelta(minutes=1)
    data.index = data.index - shift                              # index = the minute each candle opens
    entry = datetime.fromisoformat(item["entry"])
    side = 1 if str(item["side"]).upper() == "CALL" else -1
    mtg_side = 1 if str(item.get("mtg_side") or item["side"]).upper() == "CALL" else -1
    code = None
    if result:
        raw = str(item.get("result") or "")
        code = {"WIN": "WIN", "WIN1": "MTG", "LOSS": "LOSS", "DOJI": "DOJI", "TIE": "DOJI", "LOSS_TIE": "LOSS"}.get(raw)
        deciding = entry + timedelta(minutes=1 if raw in ("WIN1", "LOSS", "LOSS_TIE") else 0)
        data = data[data.index <= deciding]                      # up to the candle that decided the trade
    else:
        data = data[data.index < entry]
    if data.empty:
        raise ValueError("no candles to draw")
    data = data.tail(150)
    rows = [(_epoch(t), r.open, r.high, r.low, r.close) for t, r in zip(data.index, data.itertuples())]
    recent = data[data.index < entry].tail(26)
    line = None
    if meta.get("trend_check") and len(data) >= 20:
        trend = supertrend.compute(data)
        line = {_epoch(t): (float(v), int(d)) for t, v, d in zip(trend.index, trend["line"], trend["direction"]) if d}
    png = falcon_chart.falcon_png(
        rows, str(item.get("name") or item["pair"]) if "_otc" not in item["pair"].lower() else item["pair"],
        side, float(item.get("payout") or 0), _epoch(entry), _epoch(signals.now_feed()), 0,
        mood=None if result else item.get("buy_pct"), result=code,
        support=float(recent["low"].min()) if len(recent) else None,
        resistance=float(recent["high"].max()) if len(recent) else None,
        brand="FALCON EYE BOT", owner=OWNER, logo=LOGO, theme=meta.get("chart_theme") or DEFAULT_THEME,
        zone=signals.tz_label(), mtg_side=mtg_side, trend_line=line)
    return BytesIO(png)
