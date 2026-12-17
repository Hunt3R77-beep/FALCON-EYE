"""Render the Falcon Eye VIP signal-card chart for live channel posts."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO

import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import signals


SCALE = 2
W, H = 2000 * SCALE, 1125 * SCALE
BG = "#07101f"
PANEL = "#101c31"
CHART = "#07101f"
GRID = "#1b2b43"
TEXT = "#eef5ff"
MUTED = "#8296b5"
TEAL = "#08d6a1"
PINK = "#fa3e77"
CYAN = "#28c9f2"
GOLD = "#f4d47c"
PURPLE = "#8757f2"
BLUE = "#285eea"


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


def _scaled_font(size: int, bold: bool = False):
    return _font(size * SCALE, bold)


class _ScaledDraw:
    """PIL drawing adapter for coordinates authored at the logical resolution."""
    def __init__(self, draw, scale: int):
        self._draw = draw
        self._scale = scale

    def _xy(self, value):
        if isinstance(value, (tuple, list)):
            return tuple(v * self._scale if isinstance(v, (int, float)) else v for v in value)
        return value

    def __getattr__(self, name):
        attr = getattr(self._draw, name)
        if name == "textbbox":
            return lambda xy, *a, **kw: tuple(v // self._scale for v in attr(self._xy(xy), *a, **kw))
        return attr

    def text(self, xy, text, **kwargs):
        anchor = kwargs.get("anchor")
        # PIL applies anchor offsets itself after receiving scaled coordinates.
        self._draw.text(self._xy(xy), text, **kwargs)

    def line(self, xy, fill=None, width=0, **kwargs):
        self._draw.line(self._xy(xy), fill=fill, width=max(1, width * self._scale), **kwargs)

    def rounded_rectangle(self, xy, radius=0, fill=None, outline=None, width=1):
        self._draw.rounded_rectangle(self._xy(xy), radius=radius * self._scale, fill=fill,
                                     outline=outline, width=max(1, width * self._scale))

    def rectangle(self, xy, fill=None, outline=None, width=1):
        self._draw.rectangle(self._xy(xy), fill=fill, outline=outline, width=max(1, width * self._scale))

    def polygon(self, xy, fill=None, outline=None):
        self._draw.polygon([self._xy(p) for p in xy], fill=fill, outline=outline)


def render_signal_chart(df: pd.DataFrame, item: dict, session: dict, result: bool = False) -> BytesIO:
    """Render a branded split-panel live signal card inspired by the supplied reference."""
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
    visible_candles = 36
    left_i = max(0, target_i - visible_candles // 2)
    right_i = min(len(full_data), left_i + visible_candles)
    left_i = max(0, right_i - visible_candles)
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
    lo -= span * 0.06
    hi += span * 0.06

    image = Image.new("RGB", (W, H), BG)
    f_brand = _scaled_font(38, True)
    f_title = _scaled_font(32, True)
    f_sub = _scaled_font(23)
    f_section = _scaled_font(21, True)
    f_body = _scaled_font(25, True)
    f_small = _scaled_font(18)
    f_direction = _scaled_font(34, True)

    # Keep the layout authored in 2000x1125 logical coordinates while drawing
    # at double resolution for crisp Telegram image scaling.
    d = _ScaledDraw(ImageDraw.Draw(image), SCALE)

    side = str(item.get("side", "CALL")).upper()
    accent = TEAL if side == "CALL" else PINK
    broker = "POCKET OPTION" if item.get("broker") == "pocket_option" else "QUOTEX"
    pair = str(item.get("name") or item.get("pair") or "PAIR").upper()
    entry_display = signals.feed_to_display(entry)
    meta = (session.get("meta") or {}) if isinstance(session, dict) else {}
    confidence = meta.get("conf") or item.get("confidence") or item.get("model_score")
    strategy_name = str(item.get("strategy") or meta.get("strategy") or "FALCON AI").upper()
    strategy_name = {"TIME": "TIME OF DAY", "MEANREV": "MEAN REVERSION", "TREND": "TREND"}.get(
        strategy_name, strategy_name)
    result_label, result_color = {
        "WIN": ("DIRECT WIN", TEAL), "WIN1": ("MTG WIN · STEP 1", TEAL),
        "LOSS": ("LOSS", PINK), "LOSS_TIE": ("MTG TIE · REFUND", GOLD),
        "TIE": ("TIE · REFUND", GOLD), "NO DATA": ("RESULT UNAVAILABLE", MUTED),
    }.get(result_code, ("RESULT PENDING", MUTED))

    # Two-panel card: brand and candle-pressure summary at left, large chart at right.
    d.rounded_rectangle((5, 5, W - 6, H - 6), radius=28, outline=CYAN, width=4)
    d.rounded_rectangle((20, 20, 585, 580), radius=24, fill=PANEL, outline="#20506b", width=2)
    d.rounded_rectangle((20, 600, 585, 1105), radius=24, fill=PANEL, outline="#20506b", width=2)
    d.rounded_rectangle((610, 20, 1980, 1105), radius=24, fill=CHART, outline="#20506b", width=2)

    # Branded header strip with a blue-to-violet gradient.
    for x in range(38, 568, 3):
        ratio = (x - 38) / 530
        color = (int(40 + 95 * ratio), int(91 - 25 * ratio), int(232 - 12 * ratio))
        d.line((x, 38, x, 107), fill=color, width=3)
    d.rounded_rectangle((38, 38, 568, 107), radius=16, outline=CYAN, width=2)
    d.text((62, 51), "⬡", font=f_title, fill=TEXT)
    d.text((109, 50), "FALCON EYE", font=f_brand, fill=TEXT)

    def info_card(y, left_label, left_value, right_label=None, right_value=None,
                  right_color=TEAL, left_color=TEXT):
        d.rounded_rectangle((38, y, 568, y + 74), radius=14, fill="#12223a", outline="#23405e", width=1)
        d.rounded_rectangle((39, y + 12, 45, y + 62), radius=3, fill=CYAN)
        d.text((58, y + 8), left_label, font=f_small, fill=MUTED)
        d.text((58, y + 34), str(left_value)[:24], font=f_section, fill=left_color)
        if right_label:
            d.line((330, y + 12, 330, y + 62), fill="#263b57", width=2)
            d.text((350, y + 8), right_label, font=f_small, fill=MUTED)
            d.text((350, y + 34), str(right_value)[:17], font=f_section, fill=right_color)

    info_card(124, "PAIR", pair, "PAYOUT", f"{float(item.get('payout') or 0):.0f}%", GOLD)
    info_card(207, "TRADE TIME", f"{entry_display:%H:%M}  ({signals.tz_label()})")
    info_card(290, "DIRECTION", "CALL" if side == "CALL" else "PUT", "CONFIDENCE",
              f"{float(confidence):.0f}%" if confidence is not None else "—", accent, accent)
    info_card(373, "STRATEGY", strategy_name, "STATUS", result_label if result else "LIVE SIGNAL",
              result_color if result else accent, PURPLE)
    d.rounded_rectangle((38, 466, 568, 550), radius=14, fill="#162447", outline=PURPLE, width=2)
    d.text((303, 477), "FALCON EYE  ·  M1 LIVE SIGNAL", font=f_section, fill=TEXT, anchor="mt")
    session_items = session.get("items", []) if isinstance(session, dict) else []
    if session_items:
        import live
        tally = live.tally(session)
        d.text((303, 516), f"SESSION  {tally['wins']:02d} WIN  ·  {tally['losses']:02d} LOSS",
               font=f_small, fill=GOLD, anchor="mt")

    # Calculate directional body pressure over the visible candles.
    bodies = (closes - opens).abs()
    buy_weight = float(bodies[closes >= opens].sum())
    sell_weight = float(bodies[closes < opens].sum())
    total_weight = max(buy_weight + sell_weight, 1e-12)
    buyers = round(buy_weight / total_weight * 100)
    sellers = 100 - buyers
    pressure = buyers - sellers
    d.text((42, 625), "CANDLE PRESSURE", font=f_section, fill=CYAN)
    d.text((303, 663), f"{abs(pressure)}% {'BUY' if pressure >= 0 else 'SELL'} PRESSURE",
           font=f_section, fill=TEAL if pressure >= 0 else PINK, anchor="mt")
    d.line((60, 704, 548, 704), fill=GRID, width=1)
    d.text((62, 722), "BUYERS", font=f_small, fill=MUTED)
    d.text((548, 722), "SELLERS", font=f_small, fill=MUTED, anchor="ra")
    bar_y, bar_h = 770, 215
    center_x, bar_w = 303, 92
    # Tall paired bars match the reference while exposing the calculation basis.
    for x, pct, color in ((center_x - 136, buyers, TEAL), (center_x + 44, sellers, PINK)):
        d.rounded_rectangle((x, bar_y, x + bar_w, bar_y + bar_h), radius=14, fill="#0a1526", outline=color, width=3)
        fill_h = max(5, int((bar_h - 8) * pct / 100))
        d.rounded_rectangle((x + 5, bar_y + bar_h - fill_h - 4, x + bar_w - 5, bar_y + bar_h - 4),
                            radius=10, fill=color)
    d.text((center_x - 90, 1000), f"{buyers}%", font=f_title, fill=TEAL, anchor="mt")
    d.text((center_x + 90, 1000), f"{sellers}%", font=f_title, fill=PINK, anchor="mt")
    d.text((center_x - 90, 1043), "BUY", font=f_small, fill=MUTED, anchor="mt")
    d.text((center_x + 90, 1043), "SELL", font=f_small, fill=MUTED, anchor="mt")

    # Chart area and price scale.
    plot_left, plot_right, plot_top, plot_bottom = 650, 1815, 92, 1015
    for i in range(6):
        y = plot_top + (plot_bottom - plot_top) * i / 5
        value = hi - (hi - lo) * i / 5
        d.line((plot_left, y, plot_right, y), fill=GRID, width=2 if i in (0, 5) else 1)
        d.text((1865, y - 12), _price(value), font=f_small, fill=MUTED)
    for i in range(11):
        x = plot_left + (plot_right - plot_left) * i / 10
        d.line((x, plot_top, x, plot_bottom), fill="#142238", width=1)

    n = len(data)
    step = (plot_right - plot_left) / max(n, 1)
    candle_width = max(9, min(25, int(step * 0.64)))

    def y_at(price):
        return plot_bottom - (price - lo) / (hi - lo) * (plot_bottom - plot_top)

    # Regression channel with residual bands, plus short and medium EMAs.
    x_values = np.arange(n, dtype=float)
    prices = closes.to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_values, prices, 1) if n > 1 else (0.0, float(prices[0]))
    baseline = intercept + slope * x_values
    residual = prices - baseline
    band = max(float(np.std(residual)), span * 0.08)
    for offset in (-1, 1):
        points = [(plot_left + (i + .5) * step, y_at(float(baseline[i] + offset * band))) for i in range(n)]
        for a, b in zip(points, points[1:]):
            d.line((a[0], a[1], b[0], b[1]), fill="#2879a5", width=2)
    ema9 = closes.ewm(span=9, adjust=False).mean().tolist()
    ema21 = closes.ewm(span=21, adjust=False).mean().tolist()
    ema50 = closes.ewm(span=50, adjust=False).mean().tolist()
    for values, color, width in ((ema50, PURPLE, 3), (ema21, "#5796f5", 3), (ema9, CYAN, 4)):
        points = [(plot_left + (i + .5) * step, y_at(value)) for i, value in enumerate(values)]
        if len(points) > 1:
            d.line(points, fill=color, width=width, joint="curve")

    watermark = "FALCON EYE"
    d.text(((plot_left + plot_right) // 2, (plot_top + plot_bottom) // 2), watermark,
           font=_scaled_font(108, True), fill="#111d32", anchor="mm")
    for i, (open_price, close_price, high, low) in enumerate(zip(opens, closes, highs, lows)):
        x = plot_left + (i + .5) * step
        color = TEAL if close_price >= open_price else PINK
        d.line((x, y_at(float(high)), x, y_at(float(low))), fill=color, width=3)
        y1, y2 = sorted((y_at(float(open_price)), y_at(float(close_price))))
        if y2 - y1 < 5:
            y2 = y1 + 5
        d.rounded_rectangle((x - candle_width / 2, y1, x + candle_width / 2, y2), radius=3, fill=color)

    # Direction chip and entry/result marker.
    d.rounded_rectangle((635, 38, 790, 84), radius=15, fill="#09291f" if side == "CALL" else "#321527",
                        outline=accent, width=2)
    d.text((712, 48), "▲ CALL" if side == "CALL" else "▼ PUT", font=f_section, fill=accent, anchor="mt")
    if result:
        outcome_candles = {"WIN": 1, "TIE": 1, "WIN1": 2, "LOSS_TIE": 2, "LOSS": 2}
        marker_time = entry_time + pd.Timedelta(minutes=outcome_candles.get(result_code, 1) - 1)
        marker_candidates = [i for i, stamp in enumerate(data.index) if pd.Timestamp(stamp) == marker_time]
        marker_label, marker_color = result_label, result_color
    else:
        marker_candidates = [i for i, stamp in enumerate(data.index) if pd.Timestamp(stamp) < entry_time]
        marker_label, marker_color = "ENTRY  ·  " + entry_display.strftime("%H:%M"), CYAN
    marker_i = marker_candidates[-1] if marker_candidates else min(max(target_i - left_i, 0), n - 1)
    marker_x = plot_left + (marker_i + .5) * step
    d.rounded_rectangle((marker_x - step / 2, plot_top, marker_x + step / 2, plot_bottom),
                        radius=5, fill="#10233a")
    d.line((marker_x, plot_top, marker_x, plot_bottom), fill=marker_color, width=2)
    marker_y = y_at(float(closes.iloc[marker_i]))
    d.line((marker_x, marker_y - 55, marker_x, marker_y - 12), fill=accent, width=5)
    d.polygon([(marker_x, marker_y - 5), (marker_x - 12, marker_y - 20),
               (marker_x + 12, marker_y - 20)], fill=accent)
    label_w = d.textbbox((0, 0), marker_label, font=f_small)[2] + 24
    label_left = min(max(plot_left + 6, marker_x - label_w / 2), plot_right - label_w - 6)
    label_y = max(plot_top + 8, marker_y - 102)
    d.rounded_rectangle((label_left, label_y, label_left + label_w, label_y + 38), radius=12,
                        fill=PANEL, outline=marker_color, width=2)
    d.text((label_left + 12, label_y + 9), marker_label, font=f_small, fill=marker_color)

    last_price = float(closes.iloc[-1])
    price_y = min(max(y_at(last_price) - 18, plot_top + 5), plot_bottom - 40)
    d.line((plot_left, y_at(last_price), plot_right, y_at(last_price)), fill="#36769a", width=1)
    d.rounded_rectangle((plot_right + 5, price_y, 1970, price_y + 36), radius=9,
                        fill="#0c2035", outline=CYAN, width=2)
    d.text((1938, price_y + 7), _price(last_price), font=f_small, fill=TEXT, anchor="rt")
    countdown = max(0, int((datetime.fromisoformat(item["entry"]) - signals.now_feed()).total_seconds()))
    countdown_text = f"{countdown // 60:02d}:{countdown % 60:02d}" if not result else result_label
    d.text((1940, 66), countdown_text, font=f_small, fill=accent, anchor="rt")
    d.text((plot_left, 1045), f"{data.index[0]:%H:%M}", font=f_small, fill=MUTED)
    d.text((plot_right, 1045), f"{data.index[-1]:%H:%M}  ·  CANDLE TIME {signals.tz_label()}",
           font=f_small, fill=MUTED, anchor="rt")

    output = BytesIO()
    image.save(output, format="PNG", optimize=True, dpi=(192, 192))
    output.seek(0)
    return output
