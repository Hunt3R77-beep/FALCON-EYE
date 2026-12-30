"""Falcon Eye backtest over 1 hour to 14 days: the live strategies, computed on whole series at once."""

import os

import numpy as np
import pandas as pd

import feed

PERIODS = {"1h": ("1 Hour", 1), "3h": ("3 Hours", 3), "6h": ("6 Hours", 6), "12h": ("12 Hours", 12),
           "1d": ("1 Day", 24), "3d": ("3 Days", 72), "5d": ("5 Days", 120), "7d": ("7 Days", 168),
           "14d": ("14 Days", 336)}
MIN_TRADES = int(os.getenv("FALCON_MIN_TRADES", "20"))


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


def run(frame: pd.DataFrame, trend_of, hours: int, lead: int = 2, flip_at: float = 0.65) -> dict:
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
    for name, side in directions(data, trend).items():
        for pressure in (False, True):
            s = side[i].astype(int)
            if pressure:
                against = np.where(s == 1, 1 - buyers[i], buyers[i])
                s = np.where((s != 0) & (span[i] > 0) & (against >= flip_at - 1e-9), -s, s)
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


def thresholds(hours: int) -> tuple[float, float, float]:
    """(min win rate with MTG, min direct, min in each half). Long periods can't hold 90%."""
    total, direct = (0.90, 0.65) if hours <= 1 else (0.87, 0.60) if hours <= 6 else (0.83, 0.56)
    total = float(os.getenv("FALCON_MIN_WIN_MTG", total))
    return total, float(os.getenv("FALCON_MIN_WIN_DIRECT", direct)), total - 0.05


def strong_setups(results: dict, hours: int, use_trend: bool) -> list:
    """Setups that pass, best first: [(score, strategy, pressure, trades, mtg %, direct %)]."""
    need_total, need_direct, need_half = thresholds(hours)
    found = []
    for (name, pressure, trend), (n, direct, won, half, half_won) in results.items():
        if trend != use_trend or n < MIN_TRADES or not half:
            continue
        rate = won / n
        if rate < need_total or direct / n < need_direct:
            continue
        if min(half_won / half, (won - half_won) / (n - half)) < need_half:
            continue
        z = 1.96                                      # Wilson lower bound: more trades count for more
        score = (rate + z * z / (2 * n) - z * ((rate * (1 - rate) + z * z / (4 * n)) / n) ** 0.5) / (1 + z * z / n)
        found.append((score, name, pressure, n, round(rate * 100), round(direct / n * 100)))
    return sorted(found, reverse=True)


def pick(frame: pd.DataFrame | None, running: pd.Timestamp, entry, tables: dict, trend_of, use_trend: bool,
         flip_at: float = 0.65) -> tuple[str | None, dict]:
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
    span = last["high"] - last["low"]
    for _, name, pressure, n, total, direct in tables[lead]:
        side = int(now[name][-1])
        if side and pressure and span > 0:
            buyers = (last["close"] - last["low"]) / span
            if (1 - buyers if side == 1 else buyers) >= flip_at - 1e-9:
                side = -side
        if not side or (use_trend and t == -side):
            continue
        return ("CALL" if side == 1 else "PUT"), {"strategy": name, "pressure": pressure, "trades": n,
                                                  "win_mtg": total, "win_direct": direct}
    return None, {}
