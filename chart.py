"""Signal and result chart images (Pillow). Used as chart.render_signal_chart(candles, item, session, result)."""

import threading
from datetime import datetime, timedelta
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import signals
import supertrend

W, H, S = 1280, 800, 2                       # drawn at 2x and scaled down for smooth edges
WATERMARK = "FALCON EYE"
_BASE = dict(BG=(7, 10, 18), PANEL=(13, 19, 32), GRID=(38, 50, 72), TEXT=(244, 247, 252), MUTED=(142, 156, 182),
             UP=(0, 224, 146), DOWN=(255, 70, 92), GOLD=(255, 196, 46), FAST=(72, 172, 255), SLOW=(186, 128, 255),
             SKY=((17, 26, 48), (3, 5, 10)), HEAD=((24, 36, 62), (11, 17, 32)), PLOT=((17, 25, 44), (7, 11, 20)),
             EDGE=(60, 80, 120), SHINE=1.0, NAME=(90, 160, 255))
THEMES = {
    "midnight": ("🌌 Midnight Blue", {}),
    "gold": ("👑 Black Gold", dict(SKY=((34, 27, 10), (2, 2, 2)), HEAD=((44, 35, 14), (14, 11, 5)),
                                   PLOT=((20, 17, 10), (5, 4, 3)), GRID=(62, 52, 28), EDGE=(140, 112, 40),
                                   MUTED=(182, 166, 124), UP=(255, 196, 46), DOWN=(176, 184, 200),
                                   FAST=(255, 240, 190), SLOW=(190, 140, 50), NAME=(255, 196, 46))),
    "emerald": ("💚 Emerald", dict(SKY=((6, 46, 40), (1, 10, 10)), HEAD=((10, 62, 52), (4, 28, 26)),
                                  PLOT=((7, 38, 34), (2, 15, 15)), GRID=(28, 82, 70), EDGE=(46, 140, 112),
                                  MUTED=(148, 196, 180), UP=(76, 255, 172), DOWN=(255, 112, 88), NAME=(76, 255, 172))),
    "purple": ("💜 Royal Purple", dict(SKY=((44, 18, 74), (8, 3, 18)), HEAD=((60, 28, 98), (28, 12, 50)),
                                      PLOT=((34, 16, 60), (13, 6, 27)), GRID=(72, 46, 112), EDGE=(134, 90, 200),
                                      MUTED=(186, 164, 220), UP=(46, 232, 220), DOWN=(255, 76, 172),
                                      FAST=(120, 200, 255), SLOW=(255, 150, 240), NAME=(200, 130, 255))),
    "light": ("☀️ Clean White", dict(SKY=((236, 241, 249), (214, 222, 236)), HEAD=((255, 255, 255), (238, 242, 250)),
                                    PLOT=((255, 255, 255), (244, 247, 252)), GRID=(220, 227, 238),
                                    EDGE=(150, 166, 196), TEXT=(18, 26, 44), MUTED=(86, 98, 122), BG=(255, 255, 255),
                                    UP=(0, 158, 104), DOWN=(222, 44, 70), GOLD=(176, 122, 0), FAST=(20, 110, 220),
                                    SLOW=(128, 60, 204), SHINE=0.0, NAME=(120, 160, 230))),
}
DEFAULT_THEME = "midnight"
_lock = threading.Lock()                     # charts are drawn in worker threads; one theme at a time


def _use(theme: str | None) -> None:
    globals().update(_BASE)
    globals().update(THEMES.get(theme or DEFAULT_THEME, THEMES[DEFAULT_THEME])[1])


_use(DEFAULT_THEME)
SHOWN = 36                                   # candles on screen


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size * S)
    except OSError:
        return ImageFont.load_default(size=size * S)


def _mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def _gradient(w: int, h: int, top, bottom) -> Image.Image:
    ramp = np.linspace(0, 1, max(h, 1))[:, None]
    column = (np.array(top) * (1 - ramp) + np.array(bottom) * ramp).astype("uint8")
    return Image.fromarray(np.repeat(column[:, None, :], max(w, 1), axis=1), "RGB")


def _font_scaled(size: int, k: float):
    """Bold font at k pixels per unit, for glow layers."""
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", max(1, int(size * k)))
    except OSError:
        return ImageFont.load_default(size=max(1, int(size * k)))


class Canvas:
    def __init__(self):
        self.image = _gradient(W * S, H * S, *SKY)
        self.d = ImageDraw.Draw(self.image, "RGBA")

    def glow(self, paint, radius=10, strength=1.0):
        """Soft neon light: paint(draw, k) draws the shape at k pixels per unit; it is blurred and laid on."""
        k = S / 4                                             # blur small, then scale up: fast and smooth
        layer = Image.new("RGBA", (int(W * k), int(H * k)))
        paint(ImageDraw.Draw(layer), k)
        layer = layer.filter(ImageFilter.GaussianBlur(radius * k)).resize(self.image.size, Image.BILINEAR)
        strength *= 1.0 if SHINE else 0.25                  # glow smudges a white card
        if strength != 1.0:
            layer.putalpha(layer.getchannel("A").point(lambda v: min(255, int(v * strength))))
        self.image.paste(layer, (0, 0), layer)

    def panel(self, x0, y0, x1, y1, top, bottom, radius=10, outline=None, alpha=255):
        """Rounded box with a vertical gradient."""
        px0, py0 = int(x0 * S), int(y0 * S)
        w, h = max(1, int(x1 * S) - px0), max(1, int(y1 * S) - py0)
        mask = Image.new("L", (w, h))
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], min(radius * S, w / 2, h / 2), fill=alpha)
        self.image.paste(_gradient(w, h, top, bottom), (px0, py0), mask)
        if outline:
            self.d.rounded_rectangle([px0, py0, px0 + w - 1, py0 + h - 1], min(radius * S, w / 2, h / 2),
                                     outline=outline, width=S)

    def faded_text(self, x, y, value, size, color):
        """Centred see-through text (drawn on its own layer so the alpha is honoured)."""
        layer = Image.new("RGBA", self.image.size)
        ImageDraw.Draw(layer).text((x * S, y * S), value, font=_font(size, True), fill=color, anchor="mm")
        self.image.paste(layer, (0, 0), layer)

    def shine(self):
        """A faint diagonal sheen across the whole card."""
        layer = Image.new("L", (W // 2, H // 2))
        d = ImageDraw.Draw(layer)
        for x, width, value in ((170, 90, 11), (300, 26, 15), (520, 60, 7)):
            d.polygon([(x, 0), (x + width, 0), (x + width - 150, H // 2), (x - 150, H // 2)], fill=value)
        layer = layer.filter(ImageFilter.GaussianBlur(14)).resize(self.image.size, Image.BILINEAR)
        if SHINE:
            self.image.paste(Image.new("RGB", self.image.size, (255, 255, 255)), (0, 0), layer)

    def emblem(self, cx, cy, size, alpha=70):
        """The falcon watermark: swept wings with pointed feathers, hooked beak and fanned tail."""
        wing = [(0.07, -0.16), (0.30, -0.36), (0.62, -0.55), (1.02, -0.66), (1.55, -0.62), (1.18, -0.46),
                (1.42, -0.36), (1.02, -0.25), (1.20, -0.11), (0.82, -0.06), (0.94, 0.09), (0.58, 0.07),
                (0.62, 0.22), (0.34, 0.16), (0.12, 0.28)]
        head = [(-0.10, -0.20), (-0.11, -0.38), (-0.05, -0.49), (0.06, -0.52), (0.15, -0.46), (0.27, -0.42),
                (0.29, -0.33), (0.23, -0.27), (0.21, -0.35), (0.13, -0.31), (0.10, -0.18)]
        body = [(-0.13, -0.18), (0.13, -0.18), (0.16, 0.08), (0.08, 0.36), (-0.08, 0.36), (-0.16, 0.08)]
        tail = [(-0.08, 0.30), (0.08, 0.30), (0.27, 0.74), (0.13, 0.66), (0.07, 0.80), (0.0, 0.69),
                (-0.07, 0.80), (-0.13, 0.66), (-0.27, 0.74)]
        layer = Image.new("RGBA", self.image.size)
        d = ImageDraw.Draw(layer)
        for shape in (wing, [(-x, y) for x, y in wing], tail, body, head):
            d.polygon([((cx + size * x) * S, (cy + size * y) * S) for x, y in shape], fill=GOLD + (alpha,))
        r = max(size * 0.022, 0.8)
        ex, ey = cx + size * 0.06, cy - size * 0.41
        d.ellipse([(ex - r) * S, (ey - r) * S, (ex + r) * S, (ey + r) * S], fill=(0, 0, 0, min(255, alpha + 120)))
        self.image.paste(layer, (0, 0), layer)

    def box(self, x0, y0, x1, y1, fill, radius=0, outline=None):
        self.d.rounded_rectangle([x0 * S, y0 * S, max(x1, x0 + 1) * S, max(y1, y0 + 1) * S], radius * S,
                                 fill=fill, outline=outline, width=S if outline else 1)

    def line(self, points, color, width=1):
        self.d.line([(x * S, y * S) for x, y in points], fill=color, width=max(1, int(width * S)), joint="curve")

    def text(self, x, y, value, size=15, color=None, bold=False, anchor="la"):
        self.d.text((x * S, y * S), str(value), font=_font(size, bold), fill=color or TEXT, anchor=anchor)

    def width(self, value, size=15, bold=False):
        return self.d.textlength(str(value), font=_font(size, bold)) / S

    def badge(self, x, y, value, color, size=15, right=False):
        w = self.width(value, size, True) + 34
        x = x - w if right else x
        h = size + 20
        self.glow(lambda d, k: d.rounded_rectangle([x * k, y * k, (x + w) * k, (y + h) * k], 12 * k,
                                                   fill=color + (170,)), 11)
        self.panel(x, y, x + w, y + h, _mix(color, (255, 255, 255), 0.18), _mix(color, (0, 0, 0), 0.34), 11,
                   _mix(color, (255, 255, 255), 0.45))
        self.panel(x + 4, y + 3, x + w - 4, y + h * 0.46, (255, 255, 255), _mix(color, (255, 255, 255), 0.5), 8,
                   alpha=48)                                                  # gloss
        self.text(x + w / 2 + 1, y + h / 2 + 2, value, size, (0, 0, 0, 150), True, "mm")
        self.text(x + w / 2, y + h / 2, value, size, (255, 255, 255), True, "mm")
        return w

    def arrow(self, x, y, side):
        """Arrow with its tip pointing the trade direction; y is the edge next to the candle."""
        up = side == "CALL"
        tip, base = (y + 4, y + 22) if up else (y - 4, y - 22)
        color, wide = UP if up else DOWN, 13
        tip, base = (y + 4, y + 27) if up else (y - 4, y - 27)
        self.glow(lambda d, k: d.ellipse([(x - 22) * k, ((tip + base) / 2 - 22) * k, (x + 22) * k,
                                          ((tip + base) / 2 + 22) * k], fill=color + (190,)), 10)
        self.d.polygon([(x * S, tip * S), ((x - wide) * S, base * S), ((x + wide) * S, base * S)],
                       fill=color, outline=(255, 255, 255))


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
    """The chart in the session's theme (meta["chart_theme"])."""
    with _lock:
        _use(((session or {}).get("meta") or {}).get("chart_theme"))
        return _draw(candles, item, session, result)


def _draw(candles: pd.DataFrame, item: dict, session: dict | None = None,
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
    c.panel(12, 10, W - 12, 118, *HEAD, 16, GOLD + (110,))
    title = str(item.get("name") or item["pair"]).upper()
    c.glow(lambda d, k: d.text((28 * k, 20 * k), title, font=_font_scaled(34, k), fill=NAME + (150,)), 8)
    c.text(28, 19, title, 34, TEXT, True)
    broker = "POCKET OPTION" if item.get("broker") == "pocket_option" else "QUOTEX"
    details = f"{broker}  ·  M1  ·  PAYOUT {float(item.get('payout') or 0):.0f}%"
    c.text(28, 66, details, 16, MUTED, True)
    c.text(28, 92, _summary(item, session), 15, GOLD, True)
    c.emblem(W / 2 + 175, 56, 40, 235)
    c.text(W / 2 + 175, 96, WATERMARK, 15, GOLD, True, "ma")
    main_side = mtg_side if took_mtg else side
    action = "▲  CALL / BUY" if main_side == "CALL" else "▼  PUT / SELL"
    c.badge(W - 28, 18, action, UP if main_side == "CALL" else DOWN, 25, right=True)
    if result:
        label, color = {"WIN": ("DIRECT WIN", UP), "WIN1": ("MTG 1 WIN", UP), "LOSS": ("LOSS", DOWN),
                        "DOJI": ("DOJI", GOLD), "TIE": ("DOJI", GOLD),
                        "LOSS_TIE": ("MTG DOJI", GOLD)}.get(outcome, ("RESULT PENDING", MUTED))
    else:
        label, color = "NEW SIGNAL", GOLD
    c.badge(W - 28, 72, label, color if color != GOLD else (214, 152, 0), 17, right=True)

    # ---- grid and price axis
    c.panel(left - 12, top - 4, W - 12, bottom + 36, *PLOT, 16, EDGE + (160,))
    for k in range(6):
        price = lo + (hi - lo) * k / 5
        y = py(price)
        c.line([(left, y), (right, y)], GRID)
        c.text(right + 10, y, f"{price:.{decimals}f}", 13, MUTED, anchor="lm")

    mid_x, mid_y = (left + right) / 2, (top + bottom) / 2
    c.emblem(mid_x, mid_y - 40, 150, 46)
    c.faded_text(mid_x, mid_y + 62, " ".join(WATERMARK), 58, GOLD + (42,))

    # ---- entry and MTG columns
    def column(stamp, title, color):
        if stamp not in view.index:
            return None
        i = view.index.get_loc(stamp)
        c.glow(lambda d, k: d.rectangle([(px(i) - step / 2) * k, top * k, (px(i) + step / 2) * k, bottom * k],
                                        fill=color + (80,)), 9)
        c.line([(px(i) - step / 2, top), (px(i) - step / 2, bottom)], color + (150,))
        x = px(i) - step / 2 - 4 if title == "ENTRY" else px(i) + step / 2 + 4   # keep the two apart
        c.text(x, top + 8, title, 14, color, True, "ra" if title == "ENTRY" else "la")
        return i

    entry_i = column(entry, "ENTRY", GOLD)
    mtg_i = column(entry + minute, "MTG", FAST) if (not result or took_mtg) else None

    # ---- candles and averages
    body = max(3.0, step * 0.66)
    drawn = [(i, row, UP if row.close >= row.open else DOWN)
             for i, row in enumerate(view.itertuples()) if not pd.isna(row.close)]

    def candle_light(d, k):
        for i, row, color in drawn:
            y0, y1 = sorted((py(row.open), py(row.close)))
            d.rectangle([(px(i) - body / 2) * k, y0 * k, (px(i) + body / 2) * k, max(y1, y0 + 2) * k],
                        fill=color + (150,))

    c.glow(candle_light, 7, 0.9)
    for i, row, color in drawn:
        c.line([(px(i), py(row.high)), (px(i), py(row.low))], color, 2)
        y0, y1 = sorted((py(row.open), py(row.close)))
        y1 = max(y1, y0 + 2)
        c.panel(px(i) - body / 2, y0, px(i) + body / 2, y1, _mix(color, (255, 255, 255), 0.28),
                _mix(color, (0, 0, 0), 0.28), 3)
        c.line([(px(i) - body / 4, y0 + 2), (px(i) - body / 4, max(y0 + 2, y1 - 2))], (255, 255, 255, 60), 2)

    def neon(points, color, width):
        c.glow(lambda d, k: d.line([(x * k, y * k) for x, y in points], fill=color + (220,),
                                   width=max(1, int(width * 3 * k))), 6)
        c.line(points, color, width)

    if show_trend:                                       # Supertrend replaces the averages
        for i in range(1, len(view)):
            a, b = trend.iloc[i - 1], trend.iloc[i]
            if pd.notna(a["line"]) and pd.notna(b["line"]) and a["direction"] == b["direction"] \
                    and lo <= a["line"] <= hi and lo <= b["line"] <= hi:
                neon([(px(i - 1), py(a["line"])), (px(i), py(b["line"]))], UP if b["direction"] > 0 else DOWN, 3)
    for series, color in (() if show_trend else ((ema_fast, FAST), (ema_slow, SLOW))):
        points = [(px(i), py(v)) for i, v in enumerate(series) if pd.notna(v) and lo <= v <= hi]
        if len(points) > 1:
            neon(points, color, 2)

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
    c.glow(lambda d, k: d.rounded_rectangle([(right + 4) * k, (y - 13) * k, (W - 20) * k, (y + 13) * k], 7 * k,
                                            fill=GOLD + (200,)), 8)
    c.panel(right + 4, y - 13, W - 20, y + 13, (255, 220, 110), (224, 160, 0), 6)
    c.text(right + 11, y, f"{last_price:.{decimals}f}", 14, (20, 14, 0), True, "lm")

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
    base = H - 66
    c.panel(12, H - 76, W - 12, H - 10, *HEAD, 14, GOLD + (110,))
    c.text(30, base, "ENTRY TIME", 13, MUTED, True)
    c.text(30, base + 20, f"{when:%H:%M}  {signals.tz_label()}", 24, TEXT, True)
    c.text(290, base, "MTG 1" if not (result and took_mtg) else "MTG 1 TAKEN", 13, MUTED, True)
    mtg_time = f"{when + timedelta(minutes=1):%H:%M}"
    if mtg_side != side:
        c.text(290, base + 20, f"{mtg_time}  {mtg_side}  ·  DIRECTION CHANGED", 22, GOLD, True)
    else:
        c.text(290, base + 20, f"{mtg_time}  {mtg_side}", 24, TEXT, True)
    buyers = item.get("buy_pct")
    if buyers is not None and not result:
        c.text(730, base, f"BUYERS {buyers}%", 12, UP, True)
        c.text(990, base, f"SELLERS {100 - buyers}%", 12, DOWN, True, "ra")
        split = 730 + 260 * buyers / 100
        c.box(730, base + 24, 990, base + 34, DOWN, 5)
        if buyers > 0:
            c.box(730, base + 24, split, base + 34, UP, 5)
    c.glow(lambda d, k: d.text(((W - 30) * k, (base + 12) * k), WATERMARK, font=_font_scaled(28, k),
                               fill=GOLD + (200,), anchor="ra"), 7)
    c.text(W - 30, base + 12, WATERMARK, 28, GOLD, True, "ra")
    c.shine()

    out = BytesIO()
    c.image.resize((W, H), Image.LANCZOS).save(out, "PNG", optimize=True)
    out.seek(0)
    return out
