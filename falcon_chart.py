"""FALCON EYE chart: one full-width chart in the lights of the logo. Header, big solid candles, averages, trend lines, support and resistance,
activity bars below. Its own marks: the metal frame of the logo, the feathered arrow on the trade and the eye of the falcon over the entry, whose
pupil counts the seconds and turns into a tick or a cross when the trade is over.
Needs Pillow (10.1 or newer) and numpy. It only draws: every number on it is one that you hand over or that is counted from your candles."""
import io
import math
import threading
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H, S = 1300, 1080, 2
UP, DN = "#14dd8c", "#ff3350"                        # the candles: clear green, clear red
TEAL, PINK, GOLD, ICE, VIOLET = "#2fd6d2", "#e0409f", "#f7bd3e", "#8fd8ff", "#a78bfa"      # the lights of the logo
NIGHT, PANEL, LINE, TXT, MUTED = "#06080e", "#0a0e17", "#18212e", "#f1f6fb", "#8b98aa"
CX0, CX1, CY0, CY1 = 36, 1148, 158, 850              # the field of the chart
BARS = 24
BORDER, OFF, OUTER, WARM, FRAME, LIGHT = "#1d2836", "#33404f", "#020306", "#c89b6a", None, False
_BASE = {k: v for k, v in globals().items() if k in ("UP", "DN", "TEAL", "PINK", "GOLD", "ICE", "VIOLET", "NIGHT", "PANEL",
                                                     "LINE", "TXT", "MUTED", "BORDER", "OFF", "OUTER", "WARM", "FRAME", "LIGHT")}
THEMES = {
    "midnight": ("🦅 Falcon Original", {}),
    "gold": ("👑 Black Gold", dict(UP="#ffc42e", DN="#8793ab", TEAL="#f7bd3e", PINK="#a8741c", ICE="#fff0be", VIOLET="#b98c32", NIGHT="#070603", PANEL="#100d07",
                                  LINE="#2a2314", MUTED="#b6a67c", BORDER="#4a3d1c", OFF="#453a22", OUTER="#030201",
                                  WARM="#f7d27a", FRAME=("#6e4f14", "#ffe9a8", "#b8862a"))),
    "emerald": ("💚 Emerald", dict(UP="#4cffac", DN="#f2704f", TEAL="#3dffb0", PINK="#128a6a", ICE="#b8ffe6", VIOLET="#57c7ff", NIGHT="#02100d", PANEL="#06201b",
                                  LINE="#123a31", MUTED="#94c4b4", BORDER="#1f5546", OFF="#24544a", OUTER="#010706",
                                  WARM="#9dffd8", FRAME=("#0b4b3b", "#d9fff0", "#1fae7f"))),
    "purple": ("💜 Royal Purple", dict(UP="#2ee8dc", DN="#f0409f", TEAL="#8f7bff", PINK="#ff4cc0", ICE="#c9bcff", VIOLET="#ff96f0", NIGHT="#0a0414", PANEL="#150a28",
                                      LINE="#2e1a4e", MUTED="#baa4dc", BORDER="#47306e", OFF="#43305f", OUTER="#05020a",
                                      WARM="#e6a6ff", FRAME=("#3b1670", "#f2e6ff", "#c04ce0"))),
    "light": ("☀️ Clean White", dict(UP="#009e68", DN="#de2c46", TEAL="#0b8f9c", PINK="#c4378c", GOLD="#a87500", ICE="#146edc",
                                    VIOLET="#7a46c8", NIGHT="#ffffff", PANEL="#f6f8fc", LINE="#dde4ef", TXT="#121a2c",
                                    MUTED="#56627a", BORDER="#b9c5da", OFF="#d3dbe8", OUTER="#c9d2e2", WARM="#f1dcae",
                                    FRAME=("#8c99b3", "#ffffff", "#b9a06a"), LIGHT=True)),
}
_THEME = "midnight"


def use_theme(name):
    """Set the colours (call with _LOCK held)."""
    global _THEME
    _THEME = name if name in THEMES else "midnight"
    globals().update(_BASE)
    globals().update(THEMES[_THEME][1])


_LOCK, _FONT, _BACK, _LOGO = threading.Lock(), {}, {}, {}


# ------------------------------------------------------------ small helpers
def rgb(c):
    return tuple(int(c[k:k + 2], 16) for k in (1, 3, 5)) if isinstance(c, str) else tuple(c[:3])


def mix(a, b, t):
    a, b = rgb(a), rgb(b)
    return tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))


def font(size):
    k = int(size * S)
    if k not in _FONT:
        _FONT[k] = ImageFont.load_default(k)
    return _FONT[k]


def ema(v, n):
    k, e, out = 2 / (n + 1), v[0], []
    for x in v:
        e = x * k + e * (1 - k)
        out.append(e)
    return out


def rsi(c, n=14):
    """RSI of the last candle (Wilder), None while there are too few candles."""
    if len(c) < n + 2:
        return None
    d = [b - a for a, b in zip(c, c[1:])]
    g, l = sum(max(x, 0) for x in d[:n]) / n, sum(max(-x, 0) for x in d[:n]) / n
    for x in d[n:]:
        g, l = (g * (n - 1) + max(x, 0)) / n, (l * (n - 1) + max(-x, 0)) / n
    return 100 * g / (g + l) if g + l else 50.0


def places(rows):
    return max(2, min(8, max(len(f"{r[4]:.10f}".rstrip("0").split(".")[-1]) for r in rows[-30:])))


def nice(lo, hi, most):
    raw = (hi - lo) / most
    base = 10 ** math.floor(math.log10(raw))
    step = next(k * base for k in (1, 2, 2.5, 5, 10) if k * base >= raw)
    k = math.ceil(lo / step)
    out = []
    while k * step <= hi:
        out.append(k * step)
        k += 1
    return out


class Pen:
    """Draws in the units of the finished picture on a canvas that is S times as large."""
    def __init__(self, im, s=S):
        self.im, self.d, self.s = im, ImageDraw.Draw(im), s

    def b(self, *v):
        return [x * self.s for x in v]

    def line(self, pts, col, w=1.0):
        self.d.line([x * self.s for p in pts for x in p], fill=col, width=max(1, round(w * self.s)), joint="curve")

    def dash(self, x0, x1, y, col, on=10, off=8, w=1.5):
        while x0 < x1:
            self.line([(x0, y), (min(x1, x0 + on), y)], col, w)
            x0 += on + off

    def box(self, x0, y0, x1, y1, col=None, r=0, line=None, w=1.0):
        self.d.rounded_rectangle(self.b(x0, y0, x1, y1), r * self.s, fill=col, outline=line, width=max(1, round(w * self.s)))

    def dot(self, x, y, r, col=None, line=None, w=1.0):
        self.d.ellipse(self.b(x - r, y - r, x + r, y + r), fill=col, outline=line, width=max(1, round(w * self.s)))

    def poly(self, pts, col):
        self.d.polygon([x * self.s for p in pts for x in p], fill=col)

    def text(self, x, y, s, size, col=None, a="ls", bold=0.0, gap=0.0):
        """a: anchor of Pillow (l, m, r + s = on the baseline, m = middle). bold: share of the size added to the strokes. gap: space between letters."""
        f, st, col = font(size), round(size * bold * self.s), col or TXT
        if not gap:
            self.d.text((x * self.s, y * self.s), s, font=f, fill=col, anchor=a, stroke_width=st, stroke_fill=col)
            return wide(s, size)
        full = wide(s, size) + gap * (len(s) - 1)
        x -= full * {"l": 0, "m": .5, "r": 1}[a[0]]
        for k, ch in enumerate(s):
            self.d.text(((x + wide(s[:k], size) + gap * k) * self.s, y * self.s), ch, font=f, fill=col, anchor="l" + a[1], stroke_width=st, stroke_fill=col)
        return full


def wide(s, size):
    return font(size).getlength(s) / S


# ------------------------------------------------------------ what every chart shares: drawn once, then kept
def load_logo(path):
    if path not in _LOGO:
        im = None
        if path:
            try:
                im = Image.open(path).convert("RGB")
                q = min(im.size)
                im = im.crop(((im.width - q) // 2, (im.height - q) // 2, (im.width + q) // 2, (im.height + q) // 2))
            except Exception as ex:  # noqa: BLE001  no logo is better than no chart
                print("chart logo:", type(ex).__name__, flush=True)
        _LOGO[path] = im
    return _LOGO[path]



def metal(ang):
    """The colours of the logo's ring around the picture: teal upper left, white light on top, magenta to the right, warm light lower right."""
    stops = [(0, "#8e2770"), (30, "#6b5148"), (44, "#ffe9c8"), (58, "#4a3c3c"), (95, "#14505a"), (128, "#7a1f63"), (152, "#e0409f"), (180, "#4a2d63"), (200, "#1d9a9f"), (224, "#7ff3ee"), (244, "#e9ffff"),
             (262, "#7fc4dd"), (288, "#b27fd6"), (318, "#ff63bd"), (342, "#c23a93"), (360, "#8e2770")]
    if FRAME:
        dark, shine, tint = FRAME
        stops = [(0, dark), (44, shine), (95, dark), (152, tint), (180, dark), (244, shine), (288, dark), (318, tint), (360, dark)]
    return np.stack([np.interp(ang, [a for a, _ in stops], [rgb(c)[k] for _, c in stops]) for k in range(3)], -1)


def backdrop(path):
    """What every chart shares, drawn once and kept: night, frame, field, the falcon as a shadow behind the candles."""
    key = (path, _THEME)
    if key in _BACK:
        return _BACK[key]
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.ones((h, w, 3)) * np.array(rgb(NIGHT))
    for px, py, col, a in ((0, 0, TEAL, .30), (1, 0, PINK, .28), (0, 1, PINK, .16), (1, 1, WARM, .13)):
        glow = (np.exp(-(((xx / w - px) / .42) ** 2 + ((yy / h - py) / .34) ** 2) * 2))[..., None] * a
        img = img * (1 - glow * .6) + np.array(rgb(col)) * glow * .6 if LIGHT else img + glow * np.array(rgb(col))
    im = Image.fromarray(np.clip(img, 0, 255).astype("uint8")).resize((W * S, H * S), Image.BICUBIC)
    # the frame: a metal tube with the corners of a phone
    yy, xx = (np.mgrid[0:H * S, 0:W * S] + .5) / S
    def edge(inset, r):                                                     # distance to a rounded box, negative inside
        qx, qy = np.abs(xx - W / 2) - (W / 2 - inset - r), np.abs(yy - H / 2) - (H / 2 - inset - r)
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    k = -edge(5, 34)                                                        # 0 at the outer edge of the tube
    tube = np.clip(k / 11, 0, 1)
    ang = np.degrees(np.arctan2((yy - H / 2) / H, (xx - W / 2) / W)) % 360
    col = metal(ang) * (.45 + .75 * np.exp(-((tube - .36) / .22) ** 2))[..., None]
    a = (np.clip(k * S, 0, 1) * np.clip((11 - k) * S, 0, 1))[..., None]
    light = (np.exp(-np.clip(k - 11, 0, None) / 10) * (k > 0) * .30)[..., None]
    img = np.asarray(im) + metal(ang) * light
    img = img * (1 - a) + col * a
    img = np.where((k < 0)[..., None], np.array(rgb(OUTER)), img)
    im = Image.fromarray(np.clip(img, 0, 255).astype("uint8"))
    p = Pen(im)
    n = W - 2 * CX0
    for q in range(n):                                                     # the line under the header
        t = q / n
        p.line([(CX0 + q, 141), (CX0 + q + 1, 141)], mix(mix(TEAL, "#ffffff", .55 * math.exp(-((t - .3) / .1) ** 2)), PINK, min(1, max(0, (t - .35) / .4))), 2.4)
    veil = Image.new("L", im.size)
    Pen(veil).box(CX0, CY0, W - CX0, 1000, 205, 14)
    im.paste(Image.new("RGB", im.size, rgb(PANEL)), mask=veil)
    p.box(CX0, CY0, W - CX0, 1000, None, 14, BORDER, 1.2)
    lg = load_logo(path)
    if lg:
        q = 610 * S
        x, y = int(((CX0 + CX1) / 2 - 305) * S), int(((CY0 + CY1) / 2 - 305) * S)
        r = np.hypot(*np.mgrid[-1:1:q * 1j, -1:1:q * 1j])
        ghost = Image.composite(Image.eval(lg.resize((q, q), Image.BICUBIC), lambda v: int(v * .17)), Image.new("RGB", (q, q)), Image.fromarray((np.clip((1 - r) * 4, 0, 1) * 255).astype("uint8")))
        under = im.crop((x, y, x + q, y + q))
        if LIGHT:                                    # screen blending is invisible on white: fade the logo in instead
            fade = Image.eval(ghost.convert("L"), lambda v: min(255, int(v * 3.2)))
            im.paste(Image.composite(lg.resize((q, q), Image.BICUBIC).point(lambda v: v // 2 + 60), under, fade.point(lambda v: v // 3)), (x, y))
        else:
            im.paste(ImageChops.screen(under, ghost), (x, y))
    _BACK[key] = im
    return im


def prepare(logo=None):
    """Optional, once at the start of your bot: the first chart is then as fast as the others."""
    with _LOCK:
        backdrop(logo)


# ------------------------------------------------------------ pieces
def candle(p, x, w, o, h, l, c, Y):
    """Solid and clear: one colour, a thin lighter edge."""
    col = UP if c >= o else DN
    p.line([(x, Y(h)), (x, Y(l))], col, 3)
    top, bot = min(Y(o), Y(c)), max(Y(o), Y(c))
    if bot - top < 4:
        top, bot = (top + bot) / 2 - 2, (top + bot) / 2 + 2
    p.box(x - w, top, x + w, bot, col, 3, mix(col, "#ffffff", .38), 1.4)


def feather(p, x, tip, side, col):
    """The arrow of the falcon: a sharp head and three pairs of feathers that grow lighter. tip: y of its point. Gives the y of its tail."""
    u = side                                                                # 1: the arrow stands below the price and points up
    edge = mix(col, "#ffffff", .75)
    for k in range(3, 0, -1):
        y, c = tip + u * (34 + 25 * k), mix(NIGHT, col, 1.05 - .2 * k)
        pts = [(x, y - u * 17), (x + 21, y + u * 9), (x + 15, y + u * 25), (x, y + u * 6), (x - 15, y + u * 25), (x - 21, y + u * 9)]
        p.poly(pts, c)
        p.line(pts + pts[:1], mix(c, edge, .45), 1.2)
    pts = [(x, tip), (x + 25, tip + u * 42), (x, tip + u * 31), (x - 25, tip + u * 42)]
    p.poly(pts, col)
    p.line(pts + pts[:1], edge, 1.8)
    return tip + u * 138


def eye(im, x, y, r, left, done, good, col):
    """The eye of the falcon. Around the iris 60 marks, one for every second; the pupil holds the number, later a tick or a cross."""
    Pen(im).dot(x, y, r + 14, NIGHT)
    n = int(r * 2 * S)
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    d, a = np.hypot(xx, yy), np.arctan2(yy, xx)
    rays = .72 + .28 * np.sin(a * 38 + 4 * np.sin(a * 5)) * np.clip((d - .5) * 3, 0, 1)
    iris = np.array(rgb(ICE)) * (rays * np.clip(1.25 - np.abs(d - .72) * 2.1, .25, 1.1))[..., None]
    iris = np.where((d < .60)[..., None], np.array(rgb("#04060b")), iris)
    iris = np.where((d > .90)[..., None], np.array(rgb(GOLD)), iris)
    iris += (np.exp(-np.hypot((xx + .45) / .16, (yy + .52) / .11) ** 2) * 190)[..., None]
    m = Image.fromarray((np.clip((1 - d) * n / 2, 0, 1) * 255).astype("uint8"))
    im.paste(Image.fromarray(np.clip(iris, 0, 255).astype("uint8")), (int((x - r) * S), int((y - r) * S)), m)
    p = Pen(im)
    for k in range(60):
        q = math.radians(-90 + 6 * k)
        on = done or k < min(60, left)
        p.line([(x + math.cos(q) * (r + 4), y + math.sin(q) * (r + 4)), (x + math.cos(q) * (r + 11), y + math.sin(q) * (r + 11))], (col if done else GOLD) if on else OFF, 2)
    if done and good is None:
        p.line([(x - 10, y), (x + 10, y)], col, 5)
    elif done:
        mark(p, x, y, good, col, 30)
    else:
        p.text(x, y, str(min(left, 99)), 27, "#ffffff", "mm", .02)     # the pupil is always dark


def arrow(p, x, y, side, col, s):
    """A broad arrow, s high."""
    u = -side
    p.poly([(x - s * .17, y - u * s * .5), (x + s * .17, y - u * s * .5), (x + s * .17, y + u * s * .02), (x + s * .46, y + u * s * .02), (x, y + u * s * .5), (x - s * .46, y + u * s * .02), (x - s * .17, y + u * s * .02)], col)


def mark(p, x, y, kind, col, s):
    """A tick or a cross, s high."""
    if kind:
        p.line([(x - s * .46, y + s * .02), (x - s * .12, y + s * .36), (x + s * .48, y - s * .36)], col, s * .17)
    else:
        for k in (1, -1):
            p.line([(x - s * .34, y - k * s * .34), (x + s * .34, y + k * s * .34)], col, s * .17)


def swings(v, top, w=3):
    f = max if top else min
    return [k for k in range(w, len(v) - w) if v[k] == f(v[k - w:k + w + 1])]


# ------------------------------------------------------------ the chart
def falcon_png(rows, pair, side, payout, entry, now, tz=5, mood=None, live=None, result=None, support=None, resistance=None, brand="FALCON EYE BOT", owner="", logo=None, digits=None, words=("CALL", "PUT"),
               theme="midnight", zone=None, mtg_side=None, trend_line=None):
    """One finished picture as PNG bytes.

    rows        [(epoch, open, high, low, close)], closed M1 candles, newest last, 60 to 150 of them
    pair        "EURUSD_otc" or "EUR/USD (OTC)"           side     1 = up, -1 = down
    payout      92                                         entry    epoch of the minute of the trade
    now         time.time()                                tz       hours from UTC
    mood        percent of the traders on BUY, or None     live     the running candle (epoch, o, h, l, c), or None
    result      None = signal. "WIN", "MTG", "LOSS", "DOJI" = result: then rows end with the candle that decided the trade
    support, resistance   prices, or None                  logo     path of a square picture
    """
    with _LOCK:
        use_theme(theme)
        side = 1 if side > 0 else -1
        mtg_side = side if mtg_side is None else 1 if mtg_side > 0 else -1
        return _draw([tuple(r[:5]) for r in rows], pair, side, payout, int(entry), int(now), tz, mood, live, result, support,
                     resistance, brand, owner, logo, digits, words, zone or f"UTC{tz:+g}", mtg_side, trend_line)


def _draw(rows, pair, side, payout, entry, now, tz, mood, live, result, support, resistance, brand, owner, logo, digits, words, zone, mtg_side, trend_line):
    done = result is not None
    if live and not done and live[0] > rows[-1][0]:
        rows = rows + [tuple(live[:5])]
    clock = lambda t: time.strftime("%H:%M", time.gmtime(t + tz * 3600))
    closes = [r[4] for r in rows]
    e9, e21, e50 = ({r[0]: v for r, v in zip(rows, ema(closes, n))} for n in (9, 21, 50))
    strength, dig = rsi(closes), places(rows) if digits is None else digits
    last = rows[-1][0]
    trend = "up" if e21[last] > e50[last] and closes[-1] > e21[last] else "down" if e21[last] < e50[last] and closes[-1] < e21[last] else "sideways"
    rows = [r for r in rows if r[0] > last - BARS * 60]                       # a hole in the history never stretches the chart
    first, price = rows[0][0], rows[-1][4]
    by = {r[0]: r for r in rows}
    begin = entry + (60 if done and last > entry else 0)                     # the trade that decided: the first one or the MTG step
    col, word, good = (UP if side > 0 else DN), words[0 if side > 0 else 1], {"WIN": True, "MTG": True, "LOSS": False}.get(result)
    rescol = UP if good else MUTED if good is None else DN
    changed = mtg_side != side
    took_mtg = begin > entry
    side_of = lambda t: mtg_side if t > entry else side                     # each trade is judged by its own direction
    im = backdrop(logo).copy()
    p = Pen(im)

    # ---- scale: room for the eye above the entry and for the arrow on its side
    step = (CX1 - CX0) / ((begin - first) // 60 + 1 + (1.9 if begin == entry else 1.2))
    X = lambda t: CX0 + ((t - first) / 60 + .6) * step
    hi, lo = max(r[2] for r in rows), min(r[3] for r in rows)
    span = (hi - lo) or abs(hi) * 1e-4
    near = lambda v: v and lo0 - span * .25 < v < hi0 + span * .25
    hi0, lo0 = hi, lo
    hi, lo = max([hi] + [v for v in (support, resistance) if near(v)]), min([lo] + [v for v in (support, resistance) if near(v)])
    if hi == lo:
        hi, lo = hi + span / 2, lo - span / 2
    spot = by.get(entry) or (entry, price, price, price, price)
    a, z = CY0 + (88 if done else 44), CY1 - 44
    Y = lambda v: z - (v - lo) / (hi - lo) * (z - a)
    for _ in range(40):
        top = min(Y(r[2]) for r in rows[-3:])
        if side < 0 and Y(spot[2]) < CY0 + 322 or side > 0 and top < CY0 + (184 if begin > entry else 138):
            a += 12
        elif side > 0 and Y(spot[3]) > CY1 - 204:
            z -= 12
        else:
            break
    seen = {f"{price:.{dig}f}"}                                              # no number twice beside the chart
    for v in nice(lo - span * .5, hi + span * .5, 11):
        if CY0 + 16 < Y(v) < CY1 - 10:
            p.line([(CX0 + 1, Y(v)), (CX1, Y(v))], LINE, 1)
            s = f"{v:.{dig}f}"
            if abs(Y(v) - Y(price)) > 30 and s not in seen:
                p.text(CX1 + 14, Y(v), s, 19, MUTED, "lm")
                seen.add(s)
    for r in rows:
        if (r[0] // 60) % 3 == 0:
            p.line([(X(r[0]), CY0 + 1), (X(r[0]), 960)], LINE, 1)
            p.text(X(r[0]), 986, clock(r[0]), 18, MUTED, "ms")

    # ---- soft areas: the column of the trade, the two levels, the cloud of the averages
    soft = Image.new("RGBA", im.size)
    q = Pen(soft)
    for t in range(entry, begin + 60, 60):
        q.box(X(t) - step * .5, CY0 + 1, X(t) + step * .5, 960, rgb(GOLD) + (24 if t == entry else 14,))
    for v, k in ((resistance, DN), (support, UP)):
        if near(v):
            q.box(CX0 + 1, Y(v) - 9, CX1, Y(v) + 9, rgb(k) + (34,))
    for m, n in zip(rows, rows[1:]):
        k = TEAL if e21[n[0]] >= e50[n[0]] else PINK
        q.poly([(X(m[0]), Y(e21[m[0]])), (X(n[0]), Y(e21[n[0]])), (X(n[0]), Y(e50[n[0]])), (X(m[0]), Y(e50[m[0]]))], rgb(k) + (30,))
    im.paste(soft, mask=soft)
    if trend_line:                                   # {epoch: (price, +1 green / -1 red)}
        for m, n in zip(rows, rows[1:]):
            u, v = trend_line.get(m[0]), trend_line.get(n[0])
            if u and v and u[1] == v[1] and all(CY0 + 4 < Y(q[0]) < CY1 for q in (u, v)):
                p.line([(X(m[0]), Y(u[0])), (X(n[0]), Y(v[0]))], UP if v[1] > 0 else DN, 4.5)
    for e, k in (() if trend_line else ((e50, VIOLET), (e21, GOLD), (e9, ICE))):
        pts = [(X(r[0]), Y(e[r[0]])) for r in rows]
        for m, n in zip(pts, pts[1:]):
            if min(m[1], n[1]) > CY0 + 4 and max(m[1], n[1]) < CY1:
                p.line([m, n], k, 2.4)
    for v, k, n in ((resistance, DN, "R"), (support, UP, "S")):
        if near(v):
            p.dash(CX0 + 2, CX1, Y(v), k, 14, 8, 1.8)
            s = f"{n}  {v:.{dig}f}"
            y = Y(v) + (-27 if n == "R" else 27)
            p.box(CX0 + 10, y - 15, CX0 + 30 + wide(s, 19), y + 15, NIGHT, 7, k, 1.4)
            p.text(CX0 + 20, y, s, 19, mix(k, "#ffffff", .3), "lm")
    # ---- trend lines through the last two swings, only before the trade
    known = [r for r in rows if r[0] < entry]
    for top, k in ((True, DN), (False, UP)):
        v = [r[2 if top else 3] for r in known]
        s = swings(v, top)
        if len(s) >= 2 and s[-1] - s[-2] >= 3:
            m, n = s[-2:]
            f = lambda j: v[m] + (v[n] - v[m]) / (n - m) * (j - m)
            j = float(len(known))
            while j > n and not CY0 + 20 < Y(f(j)) < CY1 - 6:
                j -= .25
            xs = lambda j: X(known[0][0]) + j * step
            p.line([(xs(m), Y(v[m])), (xs(j), Y(f(j)))], mix(NIGHT, k, .8), 2.2)
            for g in (m, n):
                p.dot(xs(g), Y(v[g]), 5, TXT, k, 2)
    # ---- candles and activity
    act = max(r[2] - r[3] for r in rows) or 1
    for t, o, h, l, c in rows:
        candle(p, X(t), step * .40, o, h, l, c, Y)
        k = UP if c >= o else DN
        v = 84 * (h - l) / act
        if v > 2:
            p.box(X(t) - step * .40, 960 - v, X(t) + step * .40, 960, mix(NIGHT, k, .45), 3)
            p.box(X(t) - step * .40, 960 - v, X(t) + step * .40, 960 - v + min(v, 5), k, 2)
    # ---- price of now
    k = UP if rows[-1][4] >= rows[-1][1] else DN
    p.dash(CX0 + 2, CX1 + 6, Y(price), mix(NIGHT, k, .7), 4, 6, 1.4)
    s = f"{price:.{dig}f}"
    size = 21 if wide(s, 21) < 98 else 17
    p.box(CX1 + 6, Y(price) - 19, CX1 + 22 + wide(s, size), Y(price) + 19, k, 8)
    p.text(CX1 + 14, Y(price), s, size, NIGHT, "lm", .016)

    # ---- the trade
    ex = X(entry)
    if done:
        for t in range(entry, begin + 60, 60):
            r = by.get(t)
            if r:
                own = side_of(t)
                won, flat = (r[4] - r[1]) * own > 0, r[4] == r[1]
                p.line([(X(t) - step * .56, Y(r[1])), (X(t) + step * .56, Y(r[1]))], GOLD, 3.4)
                if t == begin:
                    p.box(X(t) - step * .5, Y(r[2]) - 7, X(t) + step * .5, Y(r[3]) + 7, None, 7, TXT, 3)
                if begin > entry and not flat:                                 # MTG: a cross at the first trade, a tick or a cross at the second
                    y = Y(r[3]) + 34 if own < 0 else Y(r[2]) - 34
                    p.dot(X(t), y, 17, NIGHT, UP if won else DN, 2.4)
                    mark(p, X(t), y, won, UP if won else DN, 19)
    else:
        p.box(ex - step * .36, Y(price) - 7, ex + step * .36, Y(price) + 7, NIGHT, 4, GOLD, 2.4)
    if changed:
        mx_, mcol = X(entry + 60), UP if mtg_side > 0 else DN
        r = by.get(entry + 60)
        base = Y(r[2] if mtg_side < 0 else r[3]) if r else Y(price)
        cy = min(CY1 - 30, max(CY0 + 130, base - 78 if mtg_side < 0 else base + 78))
        label = f"MTG {words[0 if mtg_side > 0 else 1]}"
        cw = wide(label, 20) / 2 + 30
        cx = min(mx_, CX1 - cw)
        p.box(cx - cw, cy - 18, cx + cw, cy + 18, NIGHT, 10, mcol, 2.4)
        arrow(p, cx - cw + 18, cy, mtg_side, mcol, 22)
        p.text(cx + 14, cy, label, 20, mcol, "mm", .02)
    tip = Y(spot[3]) + 16 if side > 0 else Y(spot[2]) - 16
    tail = feather(p, ex, tip, side, col)
    w = wide(word, 24) + 34
    p.box(ex - w / 2, tail - 19, ex + w / 2, tail + 19, col, 10, "#ffffff", 1.8)
    p.text(ex, tail, word, 24, NIGHT if side > 0 else "#ffffff", "mm", .024)
    eye(im, ex, CY0 + 62, 36, max(0, entry - now), done, good, rescol)
    p = Pen(im)
    if not done:
        p.text(ex, CY0 + 128, "seconds" if entry - now < 100 else "wait", 18, GOLD, "mm", .008)
    if done:
        pts = round((price - by.get(begin, rows[-1])[1]) * side_of(begin) * 10 ** dig)
        s = {"WIN": "DIRECT WIN", "MTG": "MTG WIN", "LOSS": "LOSS", "DOJI": "DRAW, STAKE BACK"}.get(result, result)
        t = f"{pts:+d} points" if pts else ""
        m = 46 if good is not None else 0
        w = wide(s, 34) + m + (wide(t, 22) + 26 if t else 0) + 56
        x = (CX0 + CX1) / 2 - w / 2
        p.box(x, CY0 + 16, x + w, CY0 + 74, NIGHT, 29, rescol, 3)
        if m:
            mark(p, x + 46, CY0 + 45, good, rescol, 30)
        p.text(x + 28 + m, CY0 + 45, s, 34, rescol, "lm", .024)
        if t:
            p.text(x + w - 28, CY0 + 46, t, 22, TXT, "rm")

    # ---- header
    lg, x = load_logo(logo), 46
    if lg:
        n = 96 * S
        m = Image.new("L", (n, n))
        ImageDraw.Draw(m).ellipse([0, 0, n - 1, n - 1], fill=255)
        im.paste(lg.resize((n, n), Image.LANCZOS), (38 * S, 32 * S), m)
        x = 150
    parts = brand.upper().split()
    lead, end = (" ".join(parts[:-1]), parts[-1]) if len(parts) > 1 else (brand.upper(), "")
    size = 34
    while size > 15 and wide(f"{lead} {end}", size) + 2 * len(lead + end) > 480 - x:
        size -= 1
    w = p.text(x, 82, lead, size, TXT, "lm", .026, 1.5)
    p.text(x + w + size * .36, 82, end, size, TEAL, "lm", .026, 1.5)
    otc = "otc" in pair.lower()
    name = pair.replace("_otc", "").replace("(OTC)", "").strip()
    name = f"{name[:3]}/{name[3:]}" if len(name) == 6 and name.isalpha() else name
    mx = 716
    p.text(mx, 66, name + (" (OTC)" if otc else ""), 36 if len(name) < 12 else 27, TXT, "mm", .022)
    p.text(mx, 106, f"{'' if otc else 'LIVE   '}M1   {clock(entry)}   {zone}", 20, MUTED, "mm")
    if took_mtg and changed:                          # the badge shows the direction that decided the result
        side, col, word = mtg_side, (UP if mtg_side > 0 else DN), words[0 if mtg_side > 0 else 1]
        p.text(1051, 138, "MTG DIRECTION CHANGED", 14, GOLD, "mm", .02)
    p.box(962, 42, 1140, 120, mix(NIGHT, col, .16), 16, col, 3)
    arrow(p, 1000, 81, side, col, 40)
    p.text(1030, 81, word, 38 if wide(word, 38) < 98 else 27, col, "lm", .026)
    p.text(1206, 69, f"{payout:.0f}%", 36, GOLD, "mm", .022)
    p.text(1206, 105, "PAYOUT", 16, MUTED, "mm", 0, 1)
    # ---- last line
    y, x = 1031, CX0 + 8
    for s, v, c in (("Trend", trend, {"up": UP, "down": DN}.get(trend, TXT)), ("RSI", f"{strength:.0f}" if strength is not None else "", TXT)):
        if v:
            x += p.text(x, y, s, 20, MUTED, "lm") + 10
            x += p.text(x, y, v, 20, c, "lm", .016) + 34
    if mood is not None:
        buy = max(1, min(99, round(mood)))
        x += p.text(x, y, "Pressure", 20, MUTED, "lm") + 12
        x += p.text(x, y, f"{buy}%", 20, UP, "lm", .016) + 10
        cut = x + 220 * buy / 100
        p.box(x, y - 5, cut - 1.5, y + 5, UP, 2)
        p.box(cut + 1.5, y - 5, x + 220, y + 5, DN, 2)
        p.text(x + 230, y, f"{100 - buy}%", 20, DN, "lm", .016)
    if owner:
        p.text(W - CX0 - 8, y, owner, 21, GOLD, "rm", .012)
    out = io.BytesIO()
    im.resize((W, H), Image.LANCZOS).save(out, "PNG", compress_level=3)
    return out.getvalue()
