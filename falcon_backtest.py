"""Falcon Eye backtest over 1 hour to 14 days: the live strategies, computed on whole series at once."""

import os

import numpy as np
import pandas as pd

import feed
import supertrend

HOURS = 1                                                       # the test period
MIN_TRADES = int(os.getenv("FALCON_MIN_TRADES", "5"))
MIN_WIN_MTG = float(os.getenv("FALCON_MIN_WIN_MTG", "0.80"))    # direct + MTG 1


def directions(data: pd.DataFrame, trend: pd.Series) -> dict:
    """+1 CALL, -1 PUT, 0 none for every strategy on every candle."""
    o, h, l, c = (data[k].astype(float) for k in ("open", "high", "low", "close"))

    def ema(s, span):
        return s.ewm(span=span, adjust=False).mean()

    def sign(a, b):
        return np.where(a > b, 1, np.where(a < b, -1, 0))

    macd = ema(c, 12) - ema(c, 26)
    ema_vote, macd_vote = sign(ema(c, 9), ema(c, 21)), sign(macd, ema(macd, 9))

    up, down = h.diff(), -l.diff()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)

    def smooth(s):
        return s.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    atr = smooth(tr).replace(0, float("nan"))
    plus = 100 * smooth(up.where((up > down) & (up > 0), 0.0)) / atr
    minus = 100 * smooth(down.where((down > up) & (down > 0), 0.0)) / atr
    adx = smooth(100 * (plus - minus).abs() / (plus + minus).replace(0, float("nan")))
    adx_vote = np.where(adx >= 20, sign(plus, minus), 0)

    mean, dev = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    upper, lower = mean + 2 * dev, mean - 2 * dev
    band = np.where(upper <= lower, 0, np.where(c >= upper, -1, np.where(c <= lower, 1, 0)))
    rsi = feed.rsi(c, 14).where(c.diff().abs().rolling(14).sum() > 0, 50)
    lo, hi = l.rolling(14).min(), h.rolling(14).max()
    stoch = (100 * (c - lo) / (hi - lo).replace(0, float("nan"))).rolling(3).mean()
    votes = np.vstack([ema_vote, band, sign(rsi, 50), macd_vote, sign(stoch, stoch.rolling(3).mean())])
    buys, sells = (votes == 1).sum(axis=0), (votes == -1).sum(axis=0)

    deep = np.vstack([macd_vote, ema_vote, adx_vote])
    colour = pd.Series(np.sign(c - o), index=data.index)
    green, red = (colour > 0).rolling(10).sum(), (colour < 0).rolling(10).sum()

    out = {"Fast": np.sign(trend.to_numpy()).astype(int),
           "Deep": np.where((deep == 1).sum(axis=0) >= 2, 1, np.where((deep == -1).sum(axis=0) >= 2, -1, 0)),
           "Micro Trend": sign(green, red)}
    for need in (3, 4, 5):
        out[f"Advance {need}/5"] = np.where(buys >= need, 1, np.where(sells >= need, -1, 0))
    return out


def _flip(data: pd.DataFrame, i, s, flip_at: float, min_body: float):
    """The live pressure rule: flip only if pressure, colour, body and wick all oppose the signal."""
    o, h, l, c = (data[k].to_numpy()[i] for k in ("open", "high", "low", "close"))
    span = h - l
    safe = np.where(span > 0, span, 1.0)
    call = s == 1
    buyers = (c - l) / safe
    upper, lower = (h - np.maximum(o, c)) / safe, (np.minimum(o, c) - l) / safe
    flip = ((s != 0) & (span > 0) & (np.where(call, 1 - buyers, buyers) >= flip_at - 1e-9)
            & np.where(call, c < o, c > o) & (np.abs(c - o) / safe >= min_body - 1e-9)
            & np.where(call, upper >= lower - 1e-9, lower >= upper - 1e-9))
    return np.where(flip, -s, s)


def run(frame: pd.DataFrame, trend_of, lead: int = 2, extra: dict | None = None, hours: int = HOURS,
        flip_at: float = 0.65, min_body: float = 0.40) -> dict:
    """{(strategy, pressure, trend): [trades, direct, won incl. MTG 1, first-half trades, first-half won]}.

    `lead` is the distance from the last closed candle to the entry candle (2 = next candle)."""
    data = frame[["open", "high", "low", "close"]].astype(float).dropna().sort_index()
    if len(data) < 100:
        return {}
    start = data.index[-1] - pd.Timedelta(hours=hours)
    data = data.iloc[max(0, data.index.searchsorted(start) - 200):]      # warm-up for the indicators
    trend = trend_of(data)
    tv = np.sign(trend.to_numpy())
    colour = np.sign((data["close"] - data["open"]).to_numpy())
    span = (data["high"] - data["low"]).to_numpy()
    buyers = np.divide((data["close"] - data["low"]).to_numpy(), span, out=np.full(len(data), 0.5),
                       where=span > 0)
    times = data.index.to_numpy()
    n, minute = len(data), np.timedelta64(1, "m")
    i = np.arange(59, n - lead - 1)
    i = i[(data.index[i + lead] > start)
          & (times[i + lead] - times[i] == lead * minute) & (times[i + lead + 1] - times[i + lead] == minute)]
    i = i[colour[i + lead] != 0]                                         # doji entries are not scored
    results = {}
    sides = directions(data, trend)
    for name, series in (extra or {}).items():              # other strategies replayed by the caller
        sides[name] = series.reindex(data.index).fillna(0).to_numpy()
    for name, side in sides.items():
        for pressure in (False, True):
            s = side[i].astype(int)
            if pressure:
                s = _flip(data, i, s, flip_at, min_body)
            direct = colour[i + lead] == s
            won = direct | (colour[i + lead + 1] == s)
            for use_trend in (False, True):
                take = s != 0
                if use_trend:
                    take &= tv[i] != -s
                taken = won[take]
                half = len(taken) // 2
                results[(name, pressure, use_trend)] = [len(taken), int((direct & take).sum()),
                                                        int(taken.sum()), half, int(taken[:half].sum())]
    return results


def strong_setups(results: dict, use_trend: bool) -> list:
    """Setups that pass, best first: [(score, strategy, pressure, trades, mtg %, direct %)]."""
    found = []
    for (name, pressure, trend), (n, direct, won, *_) in results.items():
        if trend != use_trend or n < MIN_TRADES or won / n < MIN_WIN_MTG - 1e-9:
            continue
        rate, z = won / n, 1.96                       # Wilson lower bound: more trades count for more
        score = (rate + z * z / (2 * n) - z * ((rate * (1 - rate) + z * z / (4 * n)) / n) ** 0.5) / (1 + z * z / n)
        found.append((score, name, pressure, n, round(rate * 100), round(direct / n * 100)))
    return sorted(found, reverse=True)


def pick(frame: pd.DataFrame | None, running: pd.Timestamp, entry, tables: dict, trend_of, use_trend: bool,
         extra_now: dict | None = None, flip_at: float = 0.65) -> tuple[str | None, dict]:
    """The best strong setup that has a signal now: (side, setup) or (None, {}).

    `tables` is {lead: strong_setups(...)} made by the backtest of this pair."""
    if frame is None or not {"open", "high", "low", "close"}.issubset(frame.columns):
        return None, {}
    data = frame[["open", "high", "low", "close"]].astype(float).dropna().sort_index()
    data = data[data.index < running]
    if len(data) < 60 or data.index[-1] < running - pd.Timedelta(minutes=1):
        return None, {}
    lead = int((pd.Timestamp(entry) - data.index[-1]) / pd.Timedelta(minutes=1))
    if not tables.get(lead):
        return None, {}
    trend = trend_of(data)
    now = directions(data, trend)
    last, t = data.iloc[-1], np.sign(trend.iloc[-1])
    for _, name, pressure, n, total, direct in tables[lead]:
        side = int(now[name][-1]) if name in now else (extra_now or {}).get(name, 0)
        # no flip here: with Pressure ON the live check does it on the running candle as the signal posts
        if not side or (use_trend and t == -side):
            continue
        return ("CALL" if side == 1 else "PUT"), {"strategy": name, "pressure": pressure, "trades": n,
                                                  "win_mtg": total, "win_direct": direct}
    return None, {}


def hour_stats(data: pd.DataFrame, sides: pd.Series, lead: int, pressure: bool, trend_check: bool,
               flip_at: float = 0.65, min_body: float = 0.40) -> tuple[int, int, int]:
    """(trades, direct wins, wins incl. MTG 1) of one strategy over the last hour, with the session's
    own settings. `data` holds closed candles; `sides` is +1 CALL / -1 PUT / 0 on each decision candle."""
    o, h, l, c = (data[k].astype(float).to_numpy() for k in ("open", "high", "low", "close"))
    s = sides.reindex(data.index).fillna(0).to_numpy().astype(int)
    span = h - l
    safe = np.where(span > 0, span, 1.0)
    if pressure:               # the same all-must-agree flip rule as the live pressure check
        call = s == 1
        buyers = (c - l) / safe
        upper, lower = (h - np.maximum(o, c)) / safe, (np.minimum(o, c) - l) / safe
        flip = ((s != 0) & (span > 0) & (np.where(call, 1 - buyers, buyers) >= flip_at - 1e-9)
                & np.where(call, c < o, c > o) & (np.abs(c - o) / safe >= min_body - 1e-9)
                & np.where(call, upper >= lower - 1e-9, lower >= upper - 1e-9))
        s = np.where(flip, -s, s)
    if trend_check:            # against the Supertrend colour, or too close to its line: no trade
        st = supertrend.compute(data)
        d, line = st["direction"].to_numpy(), st["line"].to_numpy()
        prev = np.r_[c[0], c[:-1]]
        atr = pd.Series(np.maximum.reduce([h - l, np.abs(h - prev), np.abs(l - prev)])).ewm(
            alpha=1 / supertrend.PERIOD, adjust=False).mean().to_numpy()
        gap = np.where(d > 0, l - line, line - h)
        s = np.where((d != 0) & ((d == -s) | (gap <= supertrend.NEAR_ATR * atr)), 0, s)
    times, minute = data.index.to_numpy(), np.timedelta64(1, "m")
    n = len(data)
    i = np.arange(max(0, n - lead - 1 - 60), n - lead - 1)
    if not len(i):
        return 0, 0, 0
    entry = i + lead
    colour = np.sign(c - o)
    i = i[(s[i] != 0) & (colour[entry] != 0) & (times[entry] - times[i] == lead * minute)
          & (times[entry + 1] - times[entry] == minute)]
    direct = colour[i + lead] == s[i]
    return len(i), int(direct.sum()), int((direct | (colour[i + lead + 1] == s[i])).sum())
