"""Render the Falcon Eye VIP signal-card chart for live channel posts."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import signals


W, H = 2000, 1125
BG = "#090b15"
PANEL = "#111323"
CHART = "#090c15"
GRID = "#25243a"
TEXT = "#f4f5ff"
MUTED = "#969db3"
TEAL = "#13e6b0"
PINK = "#ff4381"
CYAN = "#20d9ed"
GOLD = "#f2d17d"
PURPLE = "#a977ff"


def _font(size: int, bold: bool = False):
    candidates = (["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
                  if bold else ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _price(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def render_signal_chart(df: pd.DataFrame, item: dict, session: dict, result: bool = False) -> BytesIO:
    """Render a VIP-branded chart with the entry/result candle centered in view."""
    full_data = df.dropna(subset=["open", "close"]).copy()
    if full_data.empty:
        raise ValueError("No OHLC candles available to draw")

    entry = datetime.fromisoformat(item["entry"])
    shift = pd.Timedelta(0) if signals.CANDLE_TIME_IS_OPEN else pd.Timedelta(minutes=1)
    entry_time = pd.Timestamp(entry) + shift
    result_code = item.get("result")
    mtg_result = result_code in ("WIN1", "LOSS", "LOSS_TIE")
    target_time = entry_time + pd.Timedelta(minutes=1 if result and mtg_result else 0)
    if result:
        target_indexes = [i for i, stamp in enumerate(full_data.index) if pd.Timestamp(stamp) == target_time]
    else:
        target_indexes = [i for i, stamp in enumerate(full_data.index) if pd.Timestamp(stamp) < target_time]
    target_i = target_indexes[-1] if target_indexes else len(full_data) - 1
    left_i = max(0, target_i - 22)
    right_i = min(len(full_data), left_i + 45)
    left_i = max(0, right_i - 45)
    data = full_data.iloc[left_i:right_i].copy()
    if data.empty:
        raise ValueError("No candles around the signal time")

    opens, closes = data["open"].astype(float), data["close"].astype(float)
    bodies_low = pd.concat([opens, closes], axis=1).min(axis=1)
    bodies_high = pd.concat([opens, closes], axis=1).max(axis=1)
    lows = data["low"].astype(float) if "low" in data else bodies_low.copy()
    highs = data["high"].astype(float) if "high" in data else bodies_high.copy()
    lows = pd.concat([lows, bodies_low], axis=1).min(axis=1)
    highs = pd.concat([highs, bodies_high], axis=1).max(axis=1)
    lo, hi = float(lows.min()), float(highs.max())
    span = max(hi - lo, abs(hi) * 0.00001, 1e-8)
    lo -= span * 0.11
    hi += span * 0.11

    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image)
    f_brand = _font(44, True)
    f_title = _font(34, True)
    f_sub = _font(25)
    f_section = _font(22, True)
    f_body = _font(26)
    f_small = _font(21)
    f_direction = _font(48, True)

    side = str(item.get("side", "CALL")).upper()
    accent = TEAL if side == "CALL" else PINK
    broker = "POCKET OPTION" if item.get("broker") == "pocket_option" else "QUOTEX"
    pair = str(item.get("name") or item.get("pair") or "PAIR").upper()
    entry_display = signals.feed_to_display(entry)
    result_label, result_color = {
        "WIN": ("DIRECT WIN", TEAL), "WIN1": ("MTG WIN · STEP 1", TEAL),
        "LOSS": ("LOSS", PINK), "LOSS_TIE": ("MTG TIE · REFUND", GOLD),
        "TIE": ("TIE · REFUND", GOLD), "NO DATA": ("RESULT UNAVAILABLE", MUTED),
    }.get(result_code, ("RESULT PENDING", MUTED))

    # VIP border and compact branded header, based on the selected reference.
    d.rounded_rectangle((5, 5, W - 6, H - 6), radius=30, outline=GOLD, width=5)
    d.rounded_rectangle((14, 14, W - 15, H - 15), radius=25, outline=PURPLE, width=2)
    d.text((52, 38), "FALCON EYE  /  VIP MARKET INTELLIGENCE", font=f_section,
           fill=GOLD, spacing=8)
    d.text((52, 82), pair, font=f_brand, fill=TEXT)
    pair_width = d.textbbox((52, 82), pair, font=f_brand)[2] - 52
    d.text((65 + pair_width, 95), f"· {broker} · M1", font=f_sub, fill=MUTED)
    d.rounded_rectangle((1200, 42, 1515, 124), radius=20,
                        fill="#281326" if side == "PUT" else "#09291f", outline=accent, width=3)
    d.text((1358, 51), "▼ PUT" if side == "PUT" else "▲ CALL", anchor="mt",
           font=f_direction, fill=accent)
    d.text((1940, 55), f"PAYOUT {float(item.get('payout') or 0):.0f}%", anchor="rt",
           font=f_title, fill=GOLD)
    d.text((1940, 98), f"ENTRY {entry_display:%H:%M} {signals.tz_label()}", anchor="rt",
           font=f_small, fill=MUTED)

    # Full-width chart, with clear price scale and entry/result marker.
    d.rounded_rectangle((36, 154, 1964, 850), radius=22, fill=CHART, outline="#39304c", width=2)
    plot_left, plot_right, plot_top, plot_bottom = 92, 1870, 208, 740
    for i in range(5):
        y = plot_top + (plot_bottom - plot_top) * i / 4
        value = hi - (hi - lo) * i / 4
        d.line((plot_left, y, plot_right, y), fill=GRID, width=2)
        d.text((plot_right + 16, y - 13), _price(value), font=f_small, fill=MUTED)
    for i in range(9):
        x = plot_left + (plot_right - plot_left) * i / 8
        d.line((x, plot_top, x, plot_bottom), fill="#191c2a", width=1)

    n = len(data)
    step = (plot_right - plot_left) / max(n, 1)
    candle_width = max(10, min(30, int(step * 0.66)))

    def y_at(price):
        return plot_bottom - (price - lo) / (hi - lo) * (plot_bottom - plot_top)

    ema9 = closes.ewm(span=9, adjust=False).mean().tolist()
    ema21 = closes.ewm(span=21, adjust=False).mean().tolist()
    for values, color in ((ema21, CYAN), (ema9, GOLD)):
        points = [(plot_left + (i + .5) * step, y_at(value)) for i, value in enumerate(values)]
        if len(points) > 1:
            d.line(points, fill=color, width=4, joint="curve")

    for i, (open_price, close_price, high, low) in enumerate(zip(opens, closes, highs, lows)):
        x = plot_left + (i + .5) * step
        color = TEAL if close_price >= open_price else PINK
        d.line((x, y_at(float(high)), x, y_at(float(low))), fill=color, width=3)
        y1, y2 = sorted((y_at(float(open_price)), y_at(float(close_price))))
        if y2 - y1 < 5:
            y2 = y1 + 5
        d.rectangle((x - candle_width / 2, y1, x + candle_width / 2, y2), fill=color)

    outcome_candles = {"WIN": 1, "TIE": 1, "WIN1": 2, "LOSS_TIE": 2, "LOSS": 2}
    marker_candidates = []
    if result:
        marker_time = entry_time + pd.Timedelta(minutes=outcome_candles.get(result_code, 1) - 1)
        marker_candidates = [i for i, stamp in enumerate(data.index) if pd.Timestamp(stamp) == marker_time]
        marker_label = result_label
        marker_color = result_color
    else:
        marker_candidates = [i for i, stamp in enumerate(data.index) if pd.Timestamp(stamp) < entry_time]
        marker_label, marker_color = "ENTRY ZONE", CYAN
    marker_i = marker_candidates[-1] if marker_candidates else min(max(target_i - left_i, 0), n - 1)
    marker_x = plot_left + (marker_i + .5) * step
    d.line((marker_x, plot_top, marker_x, plot_bottom), fill=marker_color, width=3)
    label_width = d.textbbox((0, 0), marker_label, font=f_small)[2]
    label_left = min(max(plot_left + 8, marker_x - label_width / 2 - 18), plot_right - label_width - 30)
    d.rounded_rectangle((label_left, plot_top + 12, label_left + label_width + 34, plot_top + 54),
                        radius=12, fill=PANEL, outline=marker_color, width=2)
    d.text((label_left + 17, plot_top + 19), marker_label, font=f_small, fill=marker_color)

    # Range bars and time axis keep context without crowding the candles.
    range_top, range_bottom = 766, 817
    d.line((plot_left, range_bottom, plot_right, range_bottom), fill=GRID, width=2)
    ranges = (highs - lows).tolist()
    max_range = max(max(ranges), 1e-9)
    for i, (candle_range, open_price, close_price) in enumerate(zip(ranges, opens, closes)):
        x = plot_left + (i + .5) * step
        bar_h = max(2, float(candle_range) / max_range * (range_bottom - range_top))
        d.rectangle((x - candle_width / 2, range_bottom - bar_h, x + candle_width / 2, range_bottom),
                    fill=TEAL if close_price >= open_price else PINK)
    d.text((plot_left, 820), f"{data.index[0]:%H:%M}", font=f_small, fill=MUTED)
    d.text((plot_right, 820), f"{data.index[-1]:%H:%M}  ·  CANDLE RANGE", anchor="rt", font=f_small, fill=MUTED)

    # VIP information strip; direct/result outcomes remain explicit and readable.
    d.rounded_rectangle((36, 878, 1964, 1076), radius=22, fill=PANEL, outline="#39304c", width=2)
    columns = [70, 470, 870, 1270, 1645]
    labels = ["ENTRY", "PAYOUT", "MARKET READ", "BROKER", "FALCON EYE VIP"]
    values = [f"{entry_display:%H:%M} {signals.tz_label()}", f"{float(item.get('payout') or 0):.0f}%",
              "BULLISH" if ema9[-1] >= ema21[-1] else "BEARISH", broker,
              result_label if result else "SIGNAL CARD"]
    colors = [TEXT, GOLD, TEAL if ema9[-1] >= ema21[-1] else PINK, PURPLE, result_color if result else GOLD]
    for i, (x, label, value, color) in enumerate(zip(columns, labels, values, colors)):
        if i:
            d.line((x - 32, 905, x - 32, 1048), fill="#38334a", width=2)
        d.text((x, 910), label, font=f_small, fill=MUTED)
        d.text((x, 960), value, font=f_section, fill=color)
    session_items = session.get("items", []) if isinstance(session, dict) else []
    if session_items:
        import live
        tally = live.tally(session)
        d.text((70, 1024), f"SESSION  {tally['wins']} W  ·  {tally['losses']} L  ·  {tally['done']}/{len(session_items)} settled",
               font=f_small, fill=TEXT)
    footer = "FALCON EYE VIP  ·  TRADE SETUP"
    d.text((1940, 1040), footer, anchor="rt", font=f_small, fill=GOLD)

    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    output.seek(0)
    return output
