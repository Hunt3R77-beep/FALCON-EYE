"""Signal and result chart images (Pillow). Used as chart.render_signal_chart(candles, item, session, result)."""

from datetime import datetime, timedelta
from io import BytesIO

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import signals
import supertrend

W, H, S = 1280, 800, 2                       # drawn at 2x and scaled down for smooth edges
BG, PANEL, GRID = (11, 15, 23), (17, 23, 34), (33, 42, 58)
TEXT, MUTED = (235, 240, 248), (128, 140, 162)
UP, DOWN, GOLD = (22, 199, 132), (234, 57, 67), (240, 185, 11)
FAST, SLOW = (78, 161, 255), (178, 123, 255)
SHOWN = 36                                   # candles on screen


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size * S)
    except OSError:
        return ImageFont.load_default(size=size * S)


class Canvas:
    def __init__(self):
        self.image = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.image, "RGBA")

    def box(self, x0, y0, x1, y1, fill, radius=0, outline=None):
        self.d.rounded_rectangle([x0 * S, y0 * S, max(x1, x0 + 1) * S, max(y1, y0 + 1) * S], radius * S,
                                 fill=fill, outline=outline, width=S if outline else 1)

    def line(self, points, color, width=1):
        self.d.line([(x * S, y * S) for x, y in points], fill=color, width=max(1, int(width * S)), joint="curve")

    def text(self, x, y, value, size=15, color=TEXT, bold=False, anchor="la"):
        self.d.text((x * S, y * S), str(value), font=_font(size, bold), fill=color, anchor=anchor)

    def width(self, value, size=15, bold=False):
        return self.d.textlength(str(value), font=_font(size, bold)) / S

    def badge(self, x, y, value, color, size=15, right=False):
        w = self.width(value, size, True) + 24
        x = x - w if right else x
        self.box(x, y, x + w, y + size + 17, color + (38,), 8, color)
        self.text(x + w / 2, y + (size + 17) / 2, value, size, color, True, "mm")
        return w

    def arrow(self, x, y, side):
        """Arrow with its tip pointing the trade direction; y is the edge next to the candle."""
        up = side == "CALL"
        tip, base = (y + 4, y + 22) if up else (y - 4, y - 22)
        self.d.polygon([(x * S, tip * S), ((x - 10) * S, base * S), ((x + 10) * S, base * S)],
                       fill=UP if up else DOWN)


STRATEGIES = {"time": "Time of Day", "trend": "Trend", "meanrev": "Mean Reversion", "pulse": "Fast Scan",
              "advance": "Advance Scan", "deep": "Deep Scan", "micro": "Micro Trend", "falcon": "Falcon Eye",
              "autoheat": "Auto Heatmap"}


def _summary(item: dict, session: dict | None) -> str:
    """Strategy, confidence and session score, as the earlier card showed them."""
    session = session or {}
    meta = session.get("meta") or {}
    name = str(item.get("strategy") or meta.get("strategy") or "").lower()
    parts = [f"STRATEGY  {STRATEGIES.get(name, name.title() or 'Falcon AI')}"]
    confidence = meta.get("conf") or item.get("confidence") or item.get("model_score")
    if confidence:
        parts.append(f"CONFIDENCE  {float(confidence):.0f}%")
    if session.get("items"):
        try:
            import live
            tally = live.tally(session)
            parts.append(f"SESSION  {tally['wins']} WIN · {tally['losses']} LOSS")
        except Exception:
            pass                             # the chart is still useful without the score
    return "     ".join(parts)


def render_signal_chart(candles: pd.DataFrame, item: dict, session: dict | None = None,
                        result: bool = False) -> BytesIO:
    data = candles[["open", "high", "low", "close"]].astype(float).dropna().sort_index()
    data = data[~data.index.duplicated(keep="last")]
    if data.empty:
        raise ValueError("no candles to draw")

    shift = pd.Timedelta(0) if signals.CANDLE_TIME_IS_OPEN else pd.Timedelta(minutes=1)
    entry = pd.Timestamp(datetime.fromisoformat(item["entry"])) + shift
    minute = pd.Timedelta(minutes=1)
    outcome = str(item.get("result") or "") if result else ""
    side = str(item["side"]).upper()
    mtg_side = str(item.get("mtg_side") or side).upper()
    took_mtg = outcome in ("WIN1", "LOSS", "LOSS_TIE")

    # time slots: recent history, then the entry and MTG candles (drawn empty until they exist)
    last = entry + minute * (2 if not result else (1 if took_mtg else 0))
    first = last - minute * (SHOWN - 1)
    slots = pd.date_range(first, last + minute * 2, freq="min")
    view = data.reindex(slots)
    if result:
        view[view.index > last] = float("nan")
    known = view.dropna()
    if known.empty:                          # entry far ahead of the data: show the latest candles
        known = data.tail(SHOWN - 4)
        slots = known.index.append(pd.date_range(entry, periods=4, freq="min"))
        view = data.reindex(slots)

    c = Canvas()
    left, right, top, bottom = 24, W - 112, 128, H - 118
    step = (right - left) / len(view)
    show_trend = bool(((session or {}).get("meta") or {}).get("trend_check"))
    trend = supertrend.compute(data).reindex(view.index) if show_trend else None
    ema_fast = data["close"].ewm(span=9, adjust=False).mean().reindex(view.index)
    ema_slow = data["close"].ewm(span=21, adjust=False).mean().reindex(view.index)
    hi, lo = known["high"].max(), known["low"].min()
    pad = (hi - lo) * 0.16 or max(abs(hi) * 1e-4, 1e-5)
    hi, lo = hi + pad, lo - pad
    decimals = 3 if hi >= 20 else 5

    def px(i):
        return left + step * (i + 0.5)

    def py(price):
        return top + (hi - price) / (hi - lo) * (bottom - top)

    # ---- header
    c.text(24, 20, str(item.get("name") or item["pair"]).upper(), 32, TEXT, True)
    broker = "POCKET OPTION" if item.get("broker") == "pocket_option" else "QUOTEX"
    details = f"{broker}  ·  M1  ·  PAYOUT {float(item.get('payout') or 0):.0f}%"
    c.text(24, 66, details, 15, MUTED)
    c.text(24, 92, _summary(item, session), 15, GOLD)
    main_side = mtg_side if took_mtg else side
    action = "CALL  /  BUY" if main_side == "CALL" else "PUT  /  SELL"
    c.badge(W - 24, 18, action, UP if main_side == "CALL" else DOWN, 24, right=True)
    if result:
        label, color = {"WIN": ("DIRECT WIN", UP), "WIN1": ("MTG 1 WIN", UP), "LOSS": ("LOSS", DOWN),
                        "DOJI": ("DOJI", GOLD), "TIE": ("DOJI", GOLD),
                        "LOSS_TIE": ("MTG DOJI", GOLD)}.get(outcome, ("RESULT PENDING", MUTED))
    else:
        label, color = "NEW SIGNAL", GOLD
    c.badge(W - 24, 70, label, color, 17, right=True)

    # ---- grid and price axis
    c.box(left - 8, top - 8, W - 16, bottom + 34, PANEL, 14)
    for k in range(6):
        price = lo + (hi - lo) * k / 5
        y = py(price)
        c.line([(left, y), (right, y)], GRID)
        c.text(right + 10, y, f"{price:.{decimals}f}", 13, MUTED, anchor="lm")

    c.text((left + right) / 2, (top + bottom) / 2, signals.BOT_NAME.upper(), 84, (26, 35, 52), True, "mm")

    # ---- entry and MTG columns
    def column(stamp, title, color):
        if stamp not in view.index:
            return None
        i = view.index.get_loc(stamp)
        c.box(px(i) - step / 2, top, px(i) + step / 2, bottom, color + (30,))
        c.line([(px(i) - step / 2, top), (px(i) - step / 2, bottom)], color + (150,))
        x = px(i) - step / 2 - 4 if title == "ENTRY" else px(i) + step / 2 + 4   # keep the two apart
        c.text(x, top + 6, title, 12, color, True, "ra" if title == "ENTRY" else "la")
        return i

    entry_i = column(entry, "ENTRY", GOLD)
    mtg_i = column(entry + minute, "MTG", FAST) if (not result or took_mtg) else None

    # ---- candles and averages
    body = max(3.0, step * 0.64)
    for i, row in enumerate(view.itertuples()):
        if pd.isna(row.close):
            continue
        color = UP if row.close >= row.open else DOWN
        c.line([(px(i), py(row.high)), (px(i), py(row.low))], color, 1.6)
        y0, y1 = sorted((py(row.open), py(row.close)))
        c.box(px(i) - body / 2, y0, px(i) + body / 2, max(y1, y0 + 1.5), color, 2)
    if show_trend:                                       # Supertrend replaces the averages
        for i in range(1, len(view)):
            a, b = trend.iloc[i - 1], trend.iloc[i]
            if pd.notna(a["line"]) and pd.notna(b["line"]) and a["direction"] == b["direction"] \
                    and lo <= a["line"] <= hi and lo <= b["line"] <= hi:
                c.line([(px(i - 1), py(a["line"])), (px(i), py(b["line"]))], UP if b["direction"] > 0 else DOWN, 3)
    for series, color in (() if show_trend else ((ema_fast, FAST), (ema_slow, SLOW))):
        points = [(px(i), py(v)) for i, v in enumerate(series) if pd.notna(v) and lo <= v <= hi]
        if len(points) > 1:
            c.line(points, color + (220,), 1.6)

    # ---- trade arrows, each in its own direction
    def mark(i, direction):
        if i is None:
            return
        row = view.iloc[i]
        if pd.notna(row["close"]):
            y = py(row["low"]) + 2 if direction == "CALL" else py(row["high"]) - 2
        else:
            y = py(known["close"].iloc[-1]) + (8 if direction == "CALL" else -8)
        c.arrow(px(i), y, direction)

    mark(entry_i, side)
    if result and took_mtg:
        mark(mtg_i, mtg_side)

    last_price = known["close"].iloc[-1]
    y = py(last_price)
    for x in range(left, int(right), 12):
        c.line([(x, y), (min(x + 6, right), y)], GOLD + (170,))
    c.box(right + 4, y - 12, W - 22, y + 12, GOLD, 5)
    c.text(right + 10, y, f"{last_price:.{decimals}f}", 13, BG, True, "lm")

    # ---- time axis
    for i, stamp in enumerate(view.index):
        if stamp.minute % 5 == 0:
            shown = signals.feed_to_display((stamp - shift).to_pydatetime())
            c.text(px(i), bottom + 10, f"{shown:%H:%M}", 13, MUTED, anchor="ma")
    if show_trend:
        green = supertrend.compute(data.loc[:known.index[-1]])["direction"].iloc[-1] > 0
        c.text(left + 4, top + 4, f"SUPERTREND {supertrend.PERIOD}, {supertrend.MULTIPLIER:g}  ·  "
               + ("GREEN" if green else "RED"), 13, UP if green else DOWN, True)
    else:
        c.text(left + 4, top + 4, "EMA 9", 13, FAST, True)
        c.text(left + 70, top + 4, "EMA 21", 13, SLOW, True)

    # ---- footer
    when = signals.feed_to_display(datetime.fromisoformat(item["entry"]))
    base = H - 68
    c.text(24, base, "ENTRY TIME", 12, MUTED, True)
    c.text(24, base + 18, f"{when:%H:%M}  {signals.tz_label()}", 20, TEXT, True)
    c.text(290, base, "MTG 1" if not (result and took_mtg) else "MTG 1 TAKEN", 12, MUTED, True)
    mtg_time = f"{when + timedelta(minutes=1):%H:%M}"
    if mtg_side != side:
        c.text(290, base + 18, f"{mtg_time}  {mtg_side}  ·  DIRECTION CHANGED", 20, GOLD, True)
    else:
        c.text(290, base + 18, f"{mtg_time}  {mtg_side}", 20, TEXT, True)
    buyers = item.get("buy_pct")
    if buyers is not None and not result:
        c.text(730, base, f"BUYERS {buyers}%", 12, UP, True)
        c.text(990, base, f"SELLERS {100 - buyers}%", 12, DOWN, True, "ra")
        split = 730 + 260 * buyers / 100
        c.box(730, base + 24, 990, base + 34, DOWN, 5)
        if buyers > 0:
            c.box(730, base + 24, split, base + 34, UP, 5)
    c.text(W - 24, base + 18, signals.BOT_NAME.upper(), 20, GOLD, True, "ra")

    out = BytesIO()
    c.image.resize((W, H), Image.LANCZOS).save(out, "PNG", optimize=True)
    out.seek(0)
    return out
