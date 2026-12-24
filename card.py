"""Falcon Eye signal card. Drop-in for chart.render_signal_chart. The result comes from the candles."""
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import signals

UP, DOWN, GOLD, BG, PANEL, GRID, TEXT, MUTED = "#1fd1a0", "#f0556a", "#f2c46d", "#080b14", "#121827", "#222b3f", "#f4f7ff", "#8793ad"

HERE = Path(__file__).resolve().parent

def font(size, bold=True):
    return ImageFont.truetype(str(HERE / "fonts" / "DejaVuSans-Bold.ttf"), size)

def render_signal_chart(df, item, session=None, result=False):
    entry = datetime.fromisoformat(item["entry"])
    first = pd.Timestamp(entry) + pd.Timedelta(minutes=0 if signals.CANDLE_TIME_IS_OPEN else 1)
    po = item.get("broker") == "pocket_option"
    # (up, down, background, panel, grid, muted, brand)
    UP, DOWN, BG, PANEL, GRID, MUTED, BRAND = (
        ("#2ee6d6", "#ff7a59", "#120a1f", "#1f1433", "#372654", "#a996c9", "#a970ff") if po else
        ("#1fd1a0", "#f0556a", "#080b14", "#121827", "#222b3f", "#8793ad", "#3d8bff"))
    side = str(item["side"]).upper()
    want = 1 if side == "CALL" else -1
    label, used = side, 0
    if result:
        def direction(t):
            if t not in df.index:
                return None
            r = df.loc[t]
            return int(r.close > r.open) - int(r.close < r.open)
        a, used = direction(first), 1
        if a is None: label = "NO DATA"
        elif a == 0: label = "DOJI"
        elif a == want: label = "WIN"
        else:
            b, used = direction(first + pd.Timedelta(minutes=1)), 2
            label = "PENDING" if b is None else "MTG WIN" if b == want else "REFUND" if b == 0 else "LOSS"
    accent = {"CALL": UP, "PUT": DOWN, "WIN": GOLD, "MTG WIN": GOLD, "LOSS": DOWN, "DOJI": "#8fb8ff", "REFUND": "#8fb8ff"}.get(label, MUTED)
    end = first + pd.Timedelta(minutes=max(used - 1, 0))
    data = (df[df.index <= end] if result else df[df.index < first]).tail(10)
    if data.empty:
        raise ValueError("No candles around the signal time")

    im = Image.new("RGB", (1080, 1350), BG)
    d = ImageDraw.Draw(im)
    for row in range(420):
        k = (1 - row / 420) * 0.22
        rgb = tuple(int(int(BG[i:i+2], 16) * (1-k) + int(BRAND[i:i+2], 16) * k) for i in (1, 3, 5))
        d.line((0, row, 1080, row), fill=rgb)
    def text(x, y, s, size, fill=TEXT, anchor="lm", bold=True):
        d.text((x, y), s, font=font(size, bold), fill=fill, anchor=anchor)
    broker = "POCKET OPTION" if item.get("broker") == "pocket_option" else "QUOTEX"
    logo = Image.open(HERE / "falcon_eye_logo.png").convert("RGBA").resize((100, 100), Image.LANCZOS)
    im.paste(logo, (28, 10), logo)
    text(144, 42, "FALCON EYE", 40); text(144, 86, f"SIGNALS FOR {broker}", 23, MUTED)
    d.rounded_rectangle((904, 36, 1048, 84), 24, fill=PANEL, outline=BRAND, width=2); text(976, 60, "1 MIN", 25, anchor="mm")
    d.rounded_rectangle((32, 116, 1048, 420), 28, fill=PANEL, outline=BRAND, width=2)
    text(62, 156, str(item.get("name") or item.get("pair")), 40)
    shown = signals.feed_to_display(entry)
    when = f"{shown:%H:%M}" + (f" → {shown + timedelta(minutes=used or 1):%H:%M}" if result else "")
    text(62, 232, when, 64 if result else 92)
    d.rounded_rectangle((688, 140, 1024, 246), 22, fill=accent)
    text(856, 193, label, 54 if len(label) > 5 else 76, BG, "mm")
    note = {"MTG WIN": "Won on MTG step 1", "DOJI": "Flat candle · refunded", "REFUND": "1st lost · MTG refunded"}.get(label, "")
    text(856, 272, note, 20, MUTED, "mm")
    d.line((62, 306, 1018, 306), fill=GRID, width=2)
    opening = f"{df.loc[first].open:.5f}" if result and first in df.index else "—"
    last_time = first + pd.Timedelta(minutes=max(used - 1, 0))
    closing = f"{df.loc[last_time].close:.5f}" if result and last_time in df.index else "—"
    for x, k, v in ((62, "DIRECTION", side), (290, "ENTRY OPEN", opening), (570, "EXIT CLOSE", closing), (860, "TIMEZONE", signals.tz_label())):
        text(x, 340, k, 22, MUTED); text(x, 385, v, 36, (UP if side == "CALL" else DOWN) if k == "DIRECTION" else TEXT)
    d.rounded_rectangle((32, 440, 1048, 1290), 28, fill=PANEL, outline=GRID, width=2)
    lows, highs = data[["open", "close"]].min(axis=1), data[["open", "close"]].max(axis=1)
    if "low" in data: lows = data.low.fillna(lows)
    if "high" in data: highs = data.high.fillna(highs)
    lo, hi = lows.min(), highs.max()
    pad = max((hi - lo) * 0.08, 1e-5); lo -= pad; hi += pad
    y = lambda p: 1125 - (p - lo) / (hi - lo) * 600
    for i in range(6):
        p = lo + (hi - lo) * i / 5
        d.line((45, y(p), 865, y(p)), fill=GRID, width=2); text(878, y(p), f"{p:.5f}", 25, MUTED)
    step = 820 / 12
    for i, (t, r) in enumerate(data.iterrows()):
        x = 45 + step * (i + .5); color = UP if r.close >= r.open else DOWN
        d.line((x, y(highs[t]), x, y(lows[t])), fill=color, width=4)
        top, bottom = sorted((y(r.open), y(r.close)))
        d.rounded_rectangle((x - 25, top, x + 25, max(bottom, top + 4)), 4, fill=color)
        if i % 2 == 0:
            text(x, 1255, f"{signals.feed_to_display(t):%H:%M}", 24, MUTED, "mm")
        if result and t >= first:
            d.rectangle((x - 32, y(highs[t]) - 10, x + 32, y(lows[t]) + 10), outline=accent, width=5)
    last = data.close.iloc[-1]
    for x in range(45, 865, 18):
        d.line((x, y(last), x + 9, y(last)), fill=MUTED)
    d.rounded_rectangle((870, y(last) - 24, 1042, y(last) + 24), 8, fill=BRAND); text(956, y(last), f"{last:.5f}", 25, anchor="mm")
    def tag(i, high, low, words, color, below):
        x = 45 + step * (i + .5)
        width = font(26).getlength(words) + 32
        top, bottom = y(high), y(low)
        ly = 1180
        left = x - 30 if below else x + 30 - width
        left = min(max(left, 45), 865 - width)
        if used == 2 and not below:  # keep clear of the MTG label
            word = {"MTG WIN": "WON", "REFUND": "REFUND"}.get(label, "LOST")
            mtg_left = min(x + step - 30, 865 - font(26).getlength(f"MTG · {word}") - 32)
            left = min(left, mtg_left - 8 - width)
        d.line((x, bottom + 14, x, ly - 24), fill=color, width=3)
        d.rounded_rectangle((left, ly - 24, left + width, ly + 24), 10, fill=color)
        text(left + width / 2, ly, words, 26, BG, "mm")
    arrow = "▲" if side == "CALL" else "▼"
    if not result:
        n = len(data)
        for k in range(520, 1200, 16):
            d.line((45 + step * (n + .5), k, 45 + step * (n + .5), k + 8), fill=accent, width=2)
        spot = lo + (hi - lo) * (0.15 if data.close.iloc[-1] > (lo + hi) / 2 else 0.8)
        tag(n, spot, spot, f"{arrow} {side} ENTRY", accent, False)
    elif first in data.index:
        i = data.index.get_loc(first)
        second = used == 2 and i + 1 < len(data)
        if second:
            tag(i, highs.iloc[i], lows.iloc[i], f"{arrow} ENTRY · LOST", DOWN, False)
            tag(i + 1, highs.iloc[i+1], lows.iloc[i+1], f"MTG · {'WON' if label == 'MTG WIN' else 'REFUND' if label == 'REFUND' else 'LOST'}", accent, True)
        else:
            tag(i, highs.iloc[i], lows.iloc[i], f"{arrow} ENTRY · {label}", accent, False)
    text(540, 1322, "Chart drawn by Falcon Eye · not a broker screenshot", 21, MUTED, "mm")
    out = BytesIO(); im.save(out, "PNG"); out.seek(0)
    return out
