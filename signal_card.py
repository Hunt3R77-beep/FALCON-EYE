"""
Signal / result card images for Falcon Eye live signals.

Drop-in replacement for chart.render_signal_chart(candles, item, sess, result=False) -> BytesIO (PNG).
  * result=False : "CALL / PUT" entry card with the candle chart and the upcoming trade zone
  * result=True  : "WIN / MTG WIN / LOSS / TIE" card with the settled candles

Only needs matplotlib + numpy (already in the bot's environment). Uses DejaVu Sans (bundled with matplotlib).
Brand text is configurable:  BRAND_NAME (default "FALCON EYE").
"""

import io
import os
import re
from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

import signals  # noqa: E402

W, H = 1080, 1420
BRAND = os.getenv("BRAND_NAME", "FALCON EYE").upper()          # same name live.py uses
FONT = ["DejaVu Sans"]          # ships with matplotlib, so it works on any server

GREEN, RED = "#34c61b", "#e0503f"
CARD, PANEL, GRID = "#151a29", "#1b1f2d", "#262c3d"
GREY, LIGHT = "#8a94a6", "#b8bfd0"
GOLD, ORANGE, BLUE = "#f6c566", "#f5a623", "#2d8cff"

CCY_COLORS = {"EUR": "#2f5fc4", "USD": "#b22234", "GBP": "#1d3f8f", "JPY": "#e8e8e8", "AUD": "#1f3f8f",
              "NZD": "#1b2f73", "CAD": "#d52b1e", "CHF": "#d52b1e", "BRL": "#1f9d4a", "TRY": "#d52b1e",
              "INR": "#f08c1a", "ZAR": "#1f7a4c", "MXN": "#1f7a4c", "SGD": "#d52b1e", "HKD": "#d52b1e",
              "CNH": "#d52b1e", "NGN": "#1f9d4a", "EGP": "#b22234", "PKR": "#1f7a4c", "BDT": "#1f7a4c"}


def _px(n: float) -> float:
    return n * 72 / 100                              # pixels -> points at dpi=100


def _mix(c1: str, c2: str, t: float) -> np.ndarray:
    a, b = np.array(matplotlib.colors.to_rgb(c1)), np.array(matplotlib.colors.to_rgb(c2))
    return a + (b - a) * t


def _gradient(ax, x0, x1, y0, y1, c1, c2, clip, z=2, vertical=False, mask=None):
    """Linear two-colour gradient image over [x0,x1]x[y0,y1]; mask = optional 2D alpha array."""
    h, w = (int(y1 - y0), int(x1 - x0)) if mask is None else mask.shape
    t = np.linspace(0, 1, h)[:, None] if vertical else np.linspace(0, 1, w)[None, :]
    g = np.broadcast_to(t, (h, w))
    a, b = np.array(matplotlib.colors.to_rgb(c1)), np.array(matplotlib.colors.to_rgb(c2))
    img = np.dstack([a[k] + (b[k] - a[k]) * g for k in range(3)] + [np.ones((h, w)) if mask is None else mask])
    im = ax.imshow(img, extent=[x0, x1, y1, y0], aspect="auto", zorder=z, interpolation="bilinear")
    if clip is not None:
        im.set_clip_path(clip)
    return im


def _slant_mask(x0, x1, y0, y1, top_x, bot_x, card=(20, 1060, 84, 280), r=28):
    """Alpha mask for the slanted colour panel, cut to the card's rounded corners."""
    xs_, ys_ = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    edge = bot_x + (top_x - bot_x) * (1 - (ys_ - y0) / (y1 - y0))
    inside = xs_ >= edge
    cx0, cx1, cy0, cy1 = card
    dx = np.maximum(np.maximum(cx0 + r - xs_, xs_ - (cx1 - r)), 0)
    dy = np.maximum(np.maximum(cy0 + r - ys_, ys_ - (cy1 - r)), 0)
    rounded = np.sqrt(dx ** 2 + dy ** 2) <= r
    return (inside & rounded).astype(float)


def _text(ax, x, y, s, size, color="white", weight="bold", ha="left", va="center", z=10, **kw):
    return ax.text(x, y, s, fontsize=_px(size), color=color, fontweight=weight, ha=ha, va=va, zorder=z,
                   family=FONT, **kw)


def _rr(ax, x, y, w, h, r, fc, ec="none", lw=0, z=3, alpha=1.0):
    p = FancyBboxPatch((x + r, y + r), max(w - 2 * r, 0.1), max(h - 2 * r, 0.1),
                       boxstyle=f"round,pad={r},rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def _hm12(dt: datetime) -> tuple[str, str]:
    return f"{dt.hour % 12 or 12}:{dt.minute:02d}", ("PM" if dt.hour >= 12 else "AM")


def _split_pair(item: dict) -> tuple[str, str, str, bool]:
    raw = str(item.get("name") or item.get("pair") or "")
    otc = bool(re.search(r"otc", raw, re.I)) or str(item.get("pair", "")).lower().endswith("_otc")
    base = re.sub(r"\(.*?\)|_otc", "", raw, flags=re.I).strip()
    if "/" not in base:
        letters = re.sub(r"[^A-Za-z]", "", base).upper()
        base = f"{letters[:3]}/{letters[3:6]}" if len(letters) >= 6 else base.upper()
    a, _, b = base.partition("/")
    return base.upper(), a.upper()[:3], b.upper()[:3], otc


def _flags(ax, cx, cy, r, a, b, z=6):
    for i, code in enumerate((b, a)):                 # draw right circle first, left one on top
        left = i == 1
        x = cx + (0 if left else r * 1.25)
        col = CCY_COLORS.get(code, "#46506b")
        ax.add_patch(Circle((x, cy), r, fc=col, ec="#151a29", lw=3, zorder=z + i * 2))
        if code:
            dark = col.lower() in ("#e8e8e8",)
            _text(ax, x, cy, code[:3], r * 0.52, "#222" if dark else "white", "bold", "center", z=z + i * 2 + 1)


def _right_of(fig, ax, txt, gap=12):
    """x (data px) just right of a text object."""
    fig.canvas.draw()
    bb = txt.get_window_extent(fig.canvas.get_renderer())
    return bb.x1 * W / fig.bbox.width + gap


def _fmt_price(p: float) -> str:
    return f"{p:.5f}" if p < 20 else (f"{p:.3f}" if p < 1000 else f"{p:.2f}")


def _nice_ticks(lo: float, hi: float, n: int = 6) -> list[float]:
    span = hi - lo
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=mag * 10)
    first = np.ceil(lo / step) * step
    return [float(first + k * step) for k in range(int((hi - first) / step) + 1)]


def render_signal_chart(candles: pd.DataFrame, item: dict, sess: dict | None = None, result: bool = False):
    side = str(item.get("side", "CALL")).upper()
    is_call = side != "PUT"
    code = str(item.get("result") or "").upper()
    mtg = result and code in ("WIN1", "LOSS", "LOSS_TIE")      # DOJI / TIE settle on the entry candle
    broker = str(item.get("broker") or "quotex").replace("_", " ").upper()
    pair_txt, ccy_a, ccy_b, otc = _split_pair(item)
    payout = item.get("payout", item.get("payout_percent"))
    tz = signals.tz_label()

    # ---------------------------------------------------------------- outcome styling
    if result:
        if code in ("WIN", "WIN1"):
            badge, big, panel_c = ("+ MTG WIN" if code == "WIN1" else "+ WIN"), ("MTG WIN" if code == "WIN1" else "WIN"), None
            panel = (GOLD, "#d9a94a"); big_col, badge_col, zone_col = "#1b1206", GREEN, GREEN
        elif code == "LOSS":
            badge, big = "- LOSS", "LOSS"
            panel = ("#e0503f", "#b8322a"); big_col, badge_col, zone_col = "white", RED, RED
        else:
            badge, big = "DOJI WIN", "DOJI WIN"
            panel = ("#7686a8", "#46526e"); big_col, badge_col, zone_col = "white", "#6b7a99", "#6b7a99"
        accent = panel[0]
        bg_top, bg_bot = "#0a0f16", "#171309" if code in ("WIN", "WIN1") else "#160d0d"
    else:
        accent = "#1fc98e" if is_call else RED
        panel = ("#1ec58a", "#2ad596") if is_call else ("#b8322a", "#e0503f")
        big, big_col, badge_col, zone_col = side, "white", GREEN, (GREEN if is_call else RED)
        bg_top, bg_bot = "#0a0f16", ("#0b1d18" if is_call else "#1d0f10")

    # ---------------------------------------------------------------- time axis / candle slots
    entry_open = datetime.fromisoformat(str(item["entry"]))                  # feed tz, candle open
    shift = timedelta(0) if signals.CANDLE_TIME_IS_OPEN else timedelta(minutes=1)
    df = candles.copy() if candles is not None else pd.DataFrame(columns=["open", "high", "low", "close"])
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    lookup = {pd.Timestamp(k): r for k, r in zip(df.index, df[["open", "high", "low", "close"]].itertuples(index=False))}
    slots, trade_len = 18, (2 if mtg else 1)
    e = slots - 3 - trade_len if result else slots - 4                          # entry slot index
    drawn_until = e + trade_len - 1 if result else e - 1                      # last slot with a candle

    def candle_at(i):
        key = pd.Timestamp(entry_open + timedelta(minutes=i - e) + shift)
        r = lookup.get(key)
        return None if r is None or any(pd.isna(v) for v in r) else r

    series = {i: candle_at(i) for i in range(0, drawn_until + 1)}
    vis = {i: c for i, c in series.items() if c is not None}

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    full = Rectangle((0, 0), W, H, transform=ax.transData)
    _gradient(ax, 0, W, 0, H, bg_top, bg_bot, None, z=0, vertical=True)

    # header
    ax.add_patch(Circle((53, 41), 24, fc="#10151f", ec=accent, lw=3, zorder=5))
    _text(ax, 53, 41, BRAND[:1], 26, accent, "bold", "center")
    _text(ax, 94, 32, BRAND, 23, "white")
    _text(ax, 94, 58, f"SIGNAL  •  {broker}", 15, GREY, "normal")
    _rr(ax, 962, 20, 90, 44, 22, "none", ec=accent, lw=2.2, z=4)
    _text(ax, 1007, 42, "1 MIN", 19, "white", "bold", "center")

    # pair card
    card = _rr(ax, 20, 84, 1040, 196, 28, CARD, z=2)
    _flags(ax, 78, 124, 28, ccy_a, ccy_b)
    t = _text(ax, 160, 124, pair_txt, 33, "white")
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    tx_end = bb.x1 * W / fig.bbox.width
    if otc:
        _rr(ax, tx_end + 14, 110, 50, 28, 8, "#2a2f40", z=5)
        _text(ax, tx_end + 39, 124, "OTC", 15, "#c4cbdb", "bold", "center")

    entry_disp = signals.feed_to_display(entry_open)
    end_disp = entry_disp + timedelta(minutes=trade_len)
    if result:
        a1, _ = _hm12(entry_disp)
        a2, _ = _hm12(end_disp)
        tt = _text(ax, 46, 214, f"{a1} → {a2}", 56, "white")
        xr = _right_of(fig, ax, tt, 14)
        _text(ax, xr, 198, side, 22, GREEN if is_call else RED, "bold")
        _text(ax, xr, 226, tz, 17, GREY, "normal")
    else:
        hm, ap = _hm12(entry_disp)
        tt = _text(ax, 46, 218, hm, 78, "white")
        xr = _right_of(fig, ax, tt, 14)
        _text(ax, xr, 202, f"{ap} {tz}", 19, "white", "bold")
        _text(ax, xr, 230, "ENTRY TIME", 16, GREY, "normal")

    # coloured slanted panel + stripes, clipped to the card
    _gradient(ax, 575, 1060, 84, 280, panel[0], panel[1], None, z=3,
              mask=_slant_mask(575, 1060, 84, 280, 652, 575))
    sc = _mix(accent, "#0c1118", 0.45)
    for dx in (0, 16):
        ax.add_patch(Polygon([(606 + dx, 84), (618 + dx, 84), (541 + dx, 280), (529 + dx, 280)],
                             fc=sc, ec="none", zorder=3, clip_path=card))
    if result:
        _text(ax, 828, 188, big, 96 if len(big) < 5 else 66, big_col, "bold", "center", z=6)
    else:
        ax.add_patch(Circle((722, 181), 34, fc="white", ec="none", zorder=6))
        yy = 1 if is_call else -1
        ax.add_patch(Polygon([(722, 181 - 22 * yy), (722 - 17, 181 - 2 * yy), (722 - 6, 181 - 2 * yy),
                              (722 - 6, 181 + 18 * yy), (722 + 6, 181 + 18 * yy), (722 + 6, 181 - 2 * yy),
                              (722 + 17, 181 - 2 * yy)], closed=True, fc=panel[1] if is_call else RED, zorder=7))
        _text(ax, 772, 184, side, 94, "white", "bold", z=6)

    # chart panel
    _rr(ax, 20, 300, 1040, 1100, 28, PANEL, z=1)
    X0, X1, Y0, Y1 = 56, 935, 345, 1318
    sw = (X1 - X0) / slots
    xs = lambda i: X0 + i * sw                                                 # left edge of slot i

    vals = [v for c in vis.values() for v in (c[1], c[2])]
    ref = float(item.get("entry_price") or (vis[max(vis)][3] if vis else 1.0))
    vals += [ref]
    if result and item.get("price_close") is not None:
        vals.append(float(item["price_close"]))
    lo, hi = (min(vals), max(vals)) if vals else (0.9, 1.1)
    pad = max((hi - lo) * 0.18, abs(hi) * 0.0004)
    lo, hi = lo - pad, hi + pad
    py = lambda p: Y1 - (p - lo) / (hi - lo) * (Y1 - Y0)

    for tk in _nice_ticks(lo, hi):
        y = py(tk)
        ax.plot([X0, X1 + 4], [y, y], color=GRID, lw=1.2, zorder=2)
        _text(ax, 948, y, _fmt_price(tk), 17, LIGHT, "normal", z=4)
    for i in range(slots + 1):
        ax.plot([xs(i), xs(i)], [Y0 - 20, Y1 + 10], color="#20253a", lw=1, zorder=1)
    for i in range(0, slots, 2):
        lab = signals.feed_to_display(entry_open + timedelta(minutes=i - e)).strftime("%H:%M")
        _text(ax, xs(i) + sw / 2, 1375, lab, 17, LIGHT, "normal", "center", z=4)

    # trade zone
    xb, xe = xs(e), xs(e + trade_len)
    if result and vis:
        end_c = vis.get(e + trade_len - 1)
        entry_p = float(item.get("entry_price") or (vis[e][0] if e in vis else ref))
        end_p = float(end_c[3]) if end_c is not None else entry_p
    else:
        entry_p = end_p = float(vis[max(vis)][3]) if vis else ref
    ztop, zbot = (max(entry_p, end_p), min(entry_p, end_p))
    if result and abs(ztop - zbot) > 0:
        ax.add_patch(Rectangle((xb, py(ztop)), xe - xb, py(zbot) - py(ztop), fc=zone_col, alpha=0.18, ec="none", zorder=3))
    elif not result:
        ax.add_patch(Rectangle((xb, py(entry_p) - (80 if is_call else 0)), xe - xb, 80, fc=zone_col, alpha=0.13,
                               ec="none", zorder=3))
    for xv in (xb, xe):
        ax.plot([xv, xv], [Y0 - 20, Y1 + 20], color="#c4cbdb", lw=1.6, zorder=5,
                ls=(0, (4, 4)) if xv == xb else "-", alpha=0.75 if xv == xb else 0.45)
    _text(ax, xb - 8, 382, "Beginning of trade ▸", 17, GREY, "normal", "right", z=5)
    _text(ax, xe + 8, 382, "◂ End of trade", 17, GREY, "normal", "left", z=5)
    _text(ax, xe + 8, 406, end_disp.strftime("%H:%M"), 17, GREY, "normal", "left", z=5)

    # candles
    for i, (o, h_, l_, c) in vis.items():
        col = GREEN if c >= o else RED
        cx = xs(i) + sw / 2
        ax.plot([cx, cx], [py(h_), py(l_)], color=col, lw=2, zorder=6, solid_capstyle="butt")
        top, bot = py(max(o, c)), py(min(o, c))
        ax.add_patch(Rectangle((cx - sw * 0.4, top), sw * 0.8, max(bot - top, 3), fc=col, ec="none", zorder=7))

    # price line, tag, trade markers
    last_p = end_p
    yl = py(last_p)
    ax.plot([X0, X1 + 4], [yl, yl], color="#c4cbdb", lw=1.4, ls=(0, (5, 4)), zorder=5, alpha=0.8)
    _rr(ax, 941, yl - 17, 99, 34, 8, BLUE, z=8)
    _text(ax, 990, yl, _fmt_price(last_p), 18, "white", "bold", "center", z=9)
    ye = py(entry_p)
    ax.plot([xb, xe], [ye, yl], color=zone_col if result else GREEN, lw=2.5, zorder=8)
    pill_c = GREEN if is_call else RED
    pw = 176 if mtg else 146
    _rr(ax, xb - pw, ye - 18, pw, 36, 18, pill_c, z=9)
    ax.add_patch(Circle((xb - pw + 18, ye), 14, fc="white", zorder=10))
    ay = 1 if is_call else -1
    ax.add_patch(Polygon([(xb - pw + 18, ye - 8 * ay), (xb - pw + 11, ye + 0.5 * ay), (xb - pw + 16, ye + 0.5 * ay),
                          (xb - pw + 16, ye + 7 * ay), (xb - pw + 20, ye + 7 * ay), (xb - pw + 20, ye + 0.5 * ay),
                          (xb - pw + 25, ye + 0.5 * ay)], closed=True, fc=pill_c, zorder=11))
    _text(ax, xb - pw + 40, ye, f"{side}  1M" if not mtg else f"{side}  MTG", 18, "white", "bold", z=11)
    for xx, yy_ in ((xb, ye), (xe, yl)):
        ax.add_patch(Circle((xx, yy_), 7, fc="white" if not result else "#0f1420", ec=zone_col if result else "white",
                            lw=2.4, zorder=12))

    # selector chip, clock, pair information
    _rr(ax, 85, 315, 272, 81, 10, "#11151f", z=8)
    ax.add_patch(Rectangle((85, 315), 4, 81, fc=GREEN, ec="none", zorder=9))
    _flags(ax, 112, 339, 16, ccy_a, ccy_b, z=10)
    _text(ax, 156, 339, pair_txt + (" (OTC)" if otc else ""), 18, "white", z=11)
    _text(ax, 346, 337, "⌄", 20, "white", "normal", "center", z=11)
    if payout is not None:
        try:
            _text(ax, 100, 373, f"{float(payout):.0f}%", 19, ORANGE, z=11)
        except (TypeError, ValueError):
            pass
    if result:
        _rr(ax, 150 if payout is not None else 100, 360, 78 if len(badge) < 8 else 120, 27, 6, badge_col, z=11)
        _text(ax, (150 if payout is not None else 100) + (39 if len(badge) < 8 else 60), 373.5, badge, 15, "white",
              "bold", "center", z=12)
    now_d = signals.feed_to_display(signals.now_feed())
    ax.add_patch(Circle((93, 419), 5, fc=GREEN, ec="none", zorder=9))
    _text(ax, 106, 419, f"{now_d:%H:%M:%S}  {tz}", 15, GREY, "normal", z=9)
    ax.add_patch(Circle((96, 445), 8, fc=BLUE, ec="none", zorder=9))
    _text(ax, 96, 445.5, "i", 12, "white", "bold", "center", z=10)
    _text(ax, 112, 445, "PAIR INFORMATION", 15, BLUE, z=9)
    _rr(ax, 88, 462, 72 if len(broker) < 8 else 120, 24, 6, "#2a2f40", z=8)
    _text(ax, 124 if len(broker) < 8 else 148, 474, broker, 13, "#c4cbdb", "bold", "center", z=9)

    # sentiment bar: share of bullish candles among the most recent ones
    recent = [c for c in df.tail(30)[["open", "close"]].itertuples(index=False)]
    if recent:
        up = round(sum(1 for o, c in recent if c >= o) / len(recent) * 100)
        up = min(max(up, 5), 95)
        ytop, ybot, gap = 402, 1335, 8
        split = ytop + (ybot - ytop) * (100 - up) / 100
        ax.add_patch(Rectangle((46, ytop), 6, split - ytop - gap / 2, fc=RED, ec="none", zorder=6))
        ax.add_patch(Rectangle((46, split + gap / 2), 6, ybot - split - gap / 2, fc=GREEN, ec="none", zorder=6))
        _text(ax, 49, 384, f"{100 - up}%", 15, "#c4cbdb", "bold", "center")
        _text(ax, 49, 1355, f"{up}%", 15, "#c4cbdb", "bold", "center")
    _rr(ax, 88, 1298, 40, 28, 6, "#2a2f40", z=8)
    _text(ax, 108, 1312, "1m", 14, "#c4cbdb", "bold", "center", z=9)

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="#0a0f16")
    plt.close(fig)
    buf.seek(0)
    return buf
