"""Falcon Eye signal card. Drop-in for chart.render_signal_chart. The result comes from the candles."""
from datetime import datetime, timedelta
from io import BytesIO
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import signals

UP, DOWN, GOLD, BG, PANEL, GRID, TEXT, MUTED = "#1fd1a0", "#f0556a", "#f2c46d", "#080b14", "#121827", "#222b3f", "#f4f7ff", "#8793ad"

def font(size, bold=True):
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)
    except OSError:
        return ImageFont.load_default(size)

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
    data = (df[df.index <= end] if result else df[df.index < first]).tail(14)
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
    d.rounded_rectangle((32, 28, 96, 92), 32 if po else 18, fill=BRAND); text(64, 60, "FE", 28, BG, "mm")
    text(114, 46, "FALCON EYE", 32); text(114, 80, f"SIGNALS FOR {broker}", 18, MUTED, bold=False)
    d.rounded_rectangle((904, 36, 1048, 84), 24, fill=PANEL, outline=BRAND, width=2); text(976, 60, "1 MIN", 21, anchor="mm")
    d.rounded_rectangle((32, 116, 1048, 344), 28, fill=PANEL, outline=BRAND, width=2)
    text(62, 156, str(item.get("name") or item.get("pair")), 30)
    shown = signals.feed_to_display(entry)
    when = f"{shown:%H:%M}" + (f" → {shown + timedelta(minutes=used or 1):%H:%M}" if result else "")
    text(62, 226, when, 58 if result else 78)
    d.rounded_rectangle((688, 140, 1024, 246), 22, fill=accent)
    text(856, 193, label, 46 if len(label) > 5 else 62, BG, "mm")
    note = {"MTG WIN": "Won on MTG step 1", "DOJI": "Flat candle · refunded", "REFUND": "1st lost · MTG refunded"}.get(label, "")
    text(856, 268, note, 18, MUTED, "mm", False)
    d.line((62, 288, 1018, 288), fill=GRID, width=2)
    opening = f"{df.loc[first].open:.5f}" if result and first in df.index else "—"
    last_time = first + pd.Timedelta(minutes=max(used - 1, 0))
    closing = f"{df.loc[last_time].close:.5f}" if result and last_time in df.index else "—"
    for x, k, v in ((62, "DIRECTION", side), (330, "ENTRY OPEN", opening), (610, "EXIT CLOSE", closing), (870, "TIMEZONE", signals.tz_label())):
        text(x, 307, k, 14, MUTED, bold=False); text(x, 329, v, 20, (UP if side == "CALL" else DOWN) if k == "DIRECTION" else TEXT)
    d.rounded_rectangle((32, 364, 1048, 1290), 28, fill=PANEL, outline=GRID, width=2)
    lows, highs = data[["open", "close"]].min(axis=1), data[["open", "close"]].max(axis=1)
    if "low" in data: lows = data.low.fillna(lows)
    if "high" in data: highs = data.high.fillna(highs)
    lo, hi = lows.min(), highs.max()
    pad = max((hi - lo) * 0.08, 1e-5); lo -= pad; hi += pad
    y = lambda p: 1220 - (p - lo) / (hi - lo) * 830
    for i in range(6):
        p = lo + (hi - lo) * i / 5
        d.line((45, y(p), 915, y(p)), fill=GRID, width=1); text(930, y(p), f"{p:.5f}", 20, MUTED)
    step = 870 / 16
    for i, (t, r) in enumerate(data.iterrows()):
        x = 45 + step * (i + .5); color = UP if r.close >= r.open else DOWN
        d.line((x, y(highs[t]), x, y(lows[t])), fill=color, width=2)
        top, bottom = sorted((y(r.open), y(r.close)))
        d.rounded_rectangle((x - 19, top, x + 19, max(bottom, top + 4)), 4, fill=color)
        if i % 2 == 0:
            text(x, 1255, f"{signals.feed_to_display(t):%H:%M}", 19, MUTED, "mm")
        if result and t >= first:
            d.rectangle((x - 26, y(highs[t]) - 10, x + 26, y(lows[t]) + 10), outline=accent, width=3)
    last = data.close.iloc[-1]
    for x in range(45, 915, 18):
        d.line((x, y(last), x + 9, y(last)), fill=MUTED)
    d.rounded_rectangle((922, y(last) - 20, 1052, y(last) + 20), 8, fill=BRAND); text(987, y(last), f"{last:.5f}", 20, anchor="mm")
    def tag(i, high, low, words, color, below):
        x = 45 + step * (i + .5)
        width = font(18).getlength(words) + 26
        top, bottom = y(high), y(low)
        ly = bottom + 46 if below else top - 46
        if ly < 432: ly = bottom + 46
        if ly > 1210: ly = top - 46
        left = min(max(x - width / 2, 45), 915 - width)
        d.line((x, ly, x, top - 12 if ly < top else bottom + 12), fill=color, width=2)
        d.rounded_rectangle((left, ly - 18, left + width, ly + 18), 10, fill=color)
        text(left + width / 2, ly, words, 18, BG, "mm")
    arrow = "▲" if side == "CALL" else "▼"
    if not result:
        n = len(data)
        for k in range(470, 1200, 16):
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
    text(540, 1322, "Chart drawn by Falcon Eye · not a broker screenshot", 19, MUTED, "mm")
    out = BytesIO(); im.save(out, "PNG"); out.seek(0)
    return out
