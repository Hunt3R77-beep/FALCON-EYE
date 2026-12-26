"""Future-signal generation and signal checking (no Telegram code here).

Future Signals use an expanding chronological replay of time-of-day patterns. A
slot is eligible only after prior unseen trades pass the sample and positive-EV
filters using payout, entry timing, spacing and recovery rules.
"""

import asyncio
import html
import io
import json
import logging
import os
import re
import unicodedata
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

import pandas as pd
import run_stats
import numpy as np

import feed
import storage

log = logging.getLogger("signals")

FEED_UTC = float(os.getenv("FEED_UTC_OFFSET", "6"))
DISPLAY_UTC = float(os.getenv("DISPLAY_UTC_OFFSET", "6"))   # the clock you see on your platform
HISTORY_DAYS = int(os.getenv("HISTORY_DAYS", "7"))
FUTURE_HOURS = int(os.getenv("FUTURE_HOURS", "2"))
AUTO_MAX_PAIRS = int(os.getenv("AUTO_MAX_PAIRS", "60"))
MAX_LIST = int(os.getenv("MAX_LIST", "30"))
MIN_PAYOUT = float(os.getenv("MIN_PAYOUT", "75"))
MIN_RATE = float(os.getenv("PATTERN_MIN_RATE", "0.70"))     # default historical pattern filter
PATTERN_FILTER_RATES = tuple(sorted({float(x.strip()) / 100 for x in
                                     os.getenv("PATTERN_FILTER_RATES", "70,75,80,85").split(",")
                                     if x.strip()})) or (MIN_RATE,)
DEFAULT_PAYOUT = float(os.getenv("DEFAULT_PAYOUT", "85"))
MAX_WINDOW_MIN = int(os.getenv("MAX_WINDOW_MIN", "240"))
LEAD_MIN = int(os.getenv("SIGNAL_LEAD_MINUTES", "5"))     # first entry starts this far ahead
MIN_GAP_MIN = int(os.getenv("MIN_GAP_MINUTES", "3"))      # min spacing between listed entries
BOT_NAME = os.getenv("BOT_NAME", "Signal Bot")
MIN_HISTORY_DAYS = int(os.getenv("MIN_HISTORY_DAYS", "5"))        # trading days of history needed per pair
PATTERN_MIN_OBS = int(os.getenv("PATTERN_MIN_OBS", "20"))
MIN_OOS_TRADES = int(os.getenv("MIN_OOS_TRADES", "10"))
SHOW_STATS = os.getenv("SHOW_STATS", "false").lower() == "true"   # held-out / checker statistics are hidden unless true
LINE = "━━━━━━━━━━━━━━━━━━━━"
SETTLE_SECONDS = int(os.getenv("SETTLE_SECONDS", "10"))
CANDLE_TIME_IS_OPEN = os.getenv("CANDLE_TIME_IS_OPEN", "true").lower() == "true"
DOJI_BODY_RATIO = max(0.0, min(1.0, float(os.getenv("DOJI_BODY_RATIO", "0.08"))))
MAX_FETCH = int(os.getenv("MAX_FETCH", "1000"))
MAX_HISTORY_DAYS = 30
CACHE_TTL = 3 * 3600
DB_FILE = storage.file_path("SIGNALS_DB", "signals_db.json")
LEARNING_DB_FILE = storage.file_path("LEARNING_DB", "learning_db.json")

MARKET_LABEL = {"otc": "OTC", "real": "Real", "both": "OTC + Real"}
_hist_cache: dict[str, tuple[float, pd.DataFrame]] = {}
_mk_cache = {"t": 0.0, "known": {}, "payout": {}, "names": {}}


# ---------- time helpers (signals are stored in FEED tz, shown in DISPLAY tz) ----------
def now_feed() -> datetime:
    return datetime.utcnow() + timedelta(hours=FEED_UTC)


def feed_to_display(dt: datetime) -> datetime:
    return dt + timedelta(hours=DISPLAY_UTC - FEED_UTC)


def display_to_feed(dt: datetime) -> datetime:
    return dt - timedelta(hours=DISPLAY_UTC - FEED_UTC)


def tz_label() -> str:
    return os.getenv("DISPLAY_TZ_NAME") or f"UTC{DISPLAY_UTC:+g}"


def now_display_str() -> str:
    return feed_to_display(now_feed()).strftime("%H:%M")


@dataclass
class Signal:
    pair: str
    entry: str          # ISO time, FEED tz, entry candle open
    side: str           # CALL / PUT
    hits: int = 0
    days: int = 0
    payout: float = DEFAULT_PAYOUT
    result: str = "PENDING"   # WIN LOSS TIE PENDING NO DATA
    name: str = ""            # display name, e.g. "EUR/AUD (OTC)"
    broker: str = "quotex"
    model_score: float = 0.0
    ta_votes: int = 0
    learner_n: int = 0
    learner_rate: float = 0.0
    oos_ev: float = 0.0
    oos_se: float = 0.0
    oos_n: int = 0
    strategy: str = "time"
    filter_rate: float = 0.0


# ---------- history + patterns ----------
async def load_history(session, pair: str, days: int | None = None, broker: str = "quotex",
                       full_refresh: bool = False) -> pd.DataFrame | None:
    days = days or HISTORY_DAYS
    c = _hist_cache.get((broker, pair, days))
    if not full_refresh and c and time.time() - c[0] < CACHE_TTL:
        return c[1]
    import backtest
    local_dir = backtest.PO_DATA_DIR if broker == "pocket_option" else backtest.DATA_DIR
    try:
        df = backtest.load_store(pair, local_dir)
    except (OSError, ValueError, KeyError):
        log.exception("couldn't read local candle history for %s (%s)", pair, broker)
        df = None
    local_days = history_days(df)
    # Reuse an adequate local store and fetch only recent candles. Backfill with /export
    # only when there is no usable store or it has not yet reached the pattern minimum.
    needs_backfill = df is None or df.empty or local_days < MIN_HISTORY_DAYS
    if not full_refresh and not needs_backfill:
        try:
            payload = await feed.api_get(session, "/candles", timeout=20, broker=broker,
                                         pair=pair, count=1000)
            recent = feed.parse_candles(payload, broker)
            if recent is not None and not recent.empty:
                df = pd.concat([df, recent])
                df = df[~df.index.duplicated(keep="last")].sort_index()
        except Exception as e:
            log.warning("recent candle refresh failed for %s (%s); using local history: %s", pair, broker, e)
        backtest.save_store(pair, df, local_dir)
        _hist_cache[(broker, pair, days)] = (time.time(), df)
        return df
    df = None
    try:
        text = await feed.api_get_text(session, "/export", timeout=30, broker=broker, pair=pair,
                                       days=days, quantity="all", format="csv")
        df = feed.normalize_df(pd.read_csv(io.StringIO(text)), broker)
    except Exception as e:
        log.warning("export failed for %s (%s); falling back to /candles", pair, e)
    if df is None:
        count = min(days * 1440, 50000)
        payload = await feed.api_get(session, "/candles", timeout=60, broker=broker, pair=pair, count=count)
        df = feed.parse_candles(payload, broker)
    if df is not None:
        try:
            stored = backtest.load_store(pair, local_dir)
            if stored is not None and not stored.empty:
                df = pd.concat([stored, df])
                df = df[~df.index.duplicated(keep="last")].sort_index()
        except (OSError, ValueError, KeyError):
            log.exception("couldn't merge local candle history for %s (%s)", pair, broker)
        try:
            backtest.save_store(pair, df, local_dir)
        except (OSError, ValueError, KeyError):
            log.exception("couldn't persist expanded candle history for %s (%s)", pair, broker)
    if df is not None:
        _hist_cache[(broker, pair, days)] = (time.time(), df)
    return df


def history_days(df: pd.DataFrame | None) -> int:
    """Number of distinct trading days that have (non-doji) candles."""
    if df is None or df.empty:
        return 0
    return int(df[df["dir"] != 0].index.normalize().nunique())


def find_patterns(df: pd.DataFrame | None, min_rate: float = MIN_RATE):
    """-> ({minute_of_day: (side, hits, days)}, (oos_wins, oos_total))"""
    if df is None or df.empty:
        return {}, (0, 0)
    d = df[df["dir"] != 0].copy()
    if d.empty:
        return {}, (0, 0)
    d["date"] = d.index.normalize()
    d["mod"] = d.index.hour * 60 + d.index.minute
    dates = sorted(d["date"].unique())
    if len(dates) < MIN_HISTORY_DAYS:
        return {}, (0, 0)
    n_test = 2 if len(dates) >= 7 else 1
    train_dates, test_dates = dates[:-n_test], dates[-n_test:]

    tr = d[d["date"].isin(train_dates)]
    g = tr.groupby("mod")["dir"].agg(n="count", up=lambda s: int((s == 1).sum()))
    min_obs = max(3, min(PATTERN_MIN_OBS, (len(train_dates) + 1) // 2))
    g = g[g["n"] >= min_obs]
    cands = {}
    for m, row in g.iterrows():
        rate_up = row["up"] / row["n"]
        if rate_up + 1e-9 >= min_rate:
            cands[int(m)] = "CALL"
        elif rate_up - 1e-9 <= 1 - min_rate:
            cands[int(m)] = "PUT"
    if not cands:
        return {}, (0, 0)

    te = d[d["date"].isin(test_dates)]
    side = te["mod"].map(cands)
    mask = side.notna()
    wins = int((((side == "CALL") & (te["dir"] == 1)) | ((side == "PUT") & (te["dir"] == -1))).sum())
    oos = (wins, int(mask.sum()))

    a = d[d["mod"].isin(list(cands))]
    grp = a.groupby("mod")["dir"].agg(n="count", up=lambda s: int((s == 1).sum()))
    detail = {}
    for m, r in grp.iterrows():
        s = cands[int(m)]
        detail[int(m)] = (s, int(r["up"]) if s == "CALL" else int(r["n"] - r["up"]), int(r["n"]))
    return detail, oos


def pulse_direction(frame: pd.DataFrame | None, broker: str = "quotex", include_forming: bool = True) -> str | None:
    """Read the latest available Supertrend color, including the forming candle live."""
    import backtest
    if frame is None or frame.empty:
        return None
    cutoff = datetime.utcnow() + timedelta(hours=6 if broker == "pocket_option" else FEED_UTC)
    candle_end = frame.index + (pd.Timedelta(minutes=1) if CANDLE_TIME_IS_OPEN else pd.Timedelta(0))
    limit = cutoff.replace(second=0, microsecond=0) + timedelta(minutes=1) if include_forming else cutoff
    closed = frame.loc[candle_end <= limit]
    if len(closed) < 40:
        return None
    recent = backtest.sig_supertrend(closed, period=10, multiplier=3).tail(10)
    direction = int(recent.iloc[-1])
    return "CALL" if direction > 0 else "PUT" if direction < 0 else None


async def live_pulse_direction(session, pair: str, broker: str, include_forming: bool = True) -> str | None:
    payload = await feed.api_get(session, "/candles", broker=broker, pair=pair, count=100)
    return pulse_direction(feed.parse_candles(payload, broker), broker, include_forming)


def supertrend_target(side: str | None, strategy: str, broker: str) -> str | None:
    if side is None:
        return None
    reverse = strategy == "reversal"
    return ("PUT" if side == "CALL" else "CALL") if reverse else side


def fractal_override_events(frame: pd.DataFrame) -> pd.Series:
    """Confirmed two-left/two-right pivots, indexed by the pivot's open time.

    A high fractal (green/up arrow) gives PUT, a low fractal gives CALL.
    The pivot is usable only after the two right-hand candles close.
    """
    high, low = frame["high"], frame["low"]
    upper = (high > high.shift(1)) & (high > high.shift(2)) & (high > high.shift(-1)) & (high > high.shift(-2))
    lower = (low < low.shift(1)) & (low < low.shift(2)) & (low < low.shift(-1)) & (low < low.shift(-2))
    times = frame.index.to_series()
    contiguous = times.shift(2).eq(times - pd.Timedelta(minutes=2)) & times.shift(-2).eq(times + pd.Timedelta(minutes=2))
    # Check each interval as well, so missing candles cannot create pivots.
    for offset in (-1, 1):
        contiguous &= times.shift(offset).eq(times - pd.Timedelta(minutes=offset))
    result = pd.Series(0, index=frame.index, dtype=int)
    result.loc[upper & ~lower & contiguous] = -1
    result.loc[lower & ~upper & contiguous] = 1
    return result


def override_setups(history, live, broker, start, end):
    """Score prior trading days and enter on candle four, counting the pivot as one."""
    if history is None or live is None or history.empty or live.empty:
        return []
    history, live = history.copy(), live.copy()
    if not CANDLE_TIME_IS_OPEN:
        history.index -= pd.Timedelta(minutes=1)
        live.index -= pd.Timedelta(minutes=1)
    now = datetime.utcnow() + timedelta(hours=6 if broker == "pocket_option" else FEED_UTC)
    past = history.loc[history.index.normalize() < pd.Timestamp(now).normalize()]
    days = past.index.normalize().unique().sort_values()[-14:]
    if len(days) < 5:
        return []
    # Keep earlier candles for pivot context while scoring only the selected dates.
    pivots = fractal_override_events(past)
    scores = {-1: [0, 0], 1: [0, 0]}
    for pivot, direction in pivots[pivots != 0].items():
        entry = pivot + pd.Timedelta(minutes=3)
        if entry.normalize() not in days or entry not in past.index:
            continue
        candle = past.loc[entry]
        values = [candle.get(k) for k in ("open", "high", "low", "close")]
        if not all(pd.notna(v) for v in values):
            continue
        opening, high, low, closing = values
        if high < low:
            continue
        body = abs(closing - opening)
        doji = body <= max(max(abs(opening), abs(closing), 1.0) * 1e-12, (high - low) * DOJI_BODY_RATIO)
        win = doji or (closing > opening if direction == 1 else closing < opening)
        scores[direction][0] += int(win)
        scores[direction][1] += 1
    closed = live.loc[live.index + pd.Timedelta(minutes=1) <= now]
    if len(closed) < 5:
        return []
    events = fractal_override_events(closed)
    setups = []
    for pivot, direction in events[events != 0].tail(2).items():
        entry = pivot + pd.Timedelta(minutes=3)
        wins, total = scores[direction]
        if start <= entry < end and entry > now and total:
            setups.append((entry, "CALL" if direction == 1 else "PUT", wins / total, total))
    return setups


def confirmed_setup(df: pd.DataFrame, live: pd.DataFrame, broker: str, min_rate: float,
                    strategy: str, payout: float):
    """Score confirmed pullbacks or retests across the last 14 trading dates."""
    import backtest
    if live is None or live.empty:
        return None
    # Verify direction against the current Supertrend color before restricting
    # the setup calculation to closed candles.
    side = pulse_direction(live, broker, include_forming=True)
    cutoff = datetime.utcnow() + timedelta(hours=6 if broker == "pocket_option" else FEED_UTC)
    live = live.loc[live.index + pd.Timedelta(minutes=1) <= cutoff]
    if len(live) < 40:
        return None
    if side is None:
        return None
    today = pd.Timestamp(now_feed()).normalize()
    past = df.loc[df.index.normalize() < today]
    dates = past.index.normalize().unique().sort_values()[-14:]
    if len(dates) < 5:
        return None
    trend = backtest.sig_supertrend(past)
    wanted = 1 if side == "CALL" else -1
    best = None
    variants = ((9, 21), (20, 50)) if strategy == "pullback" else ((10,), (15,), (20,))
    for parameters in variants:
        for tolerance in (0.15, 0.30):
            def setup_signal(frame):
                if strategy == "pullback":
                    return backtest.sig_pullback(frame, *parameters, pullback_bars=5, tolerance_atr=tolerance)
                return backtest.sig_breakout_retest(frame, parameters[0], tolerance)
            current = setup_signal(live)
            if int(current.iloc[-1]) != wanted:
                continue
            setups = setup_signal(past)
            # List entries are scheduled for the next full minute after scanning.
            outcome = past["dir"].shift(-2)
            contiguous = past.index.to_series().shift(-2).sub(past.index.to_series()).dt.total_seconds().eq(120)
            mask = (setups.eq(wanted) & trend.eq(wanted) & past.index.normalize().isin(dates)
                    & contiguous & outcome.ne(0))
            total = int(mask.sum())
            wins = int((mask & outcome.eq(wanted)).sum())
            if total < 10 or wins / total < min_rate:
                continue
            if strategy == "pullback":
                # Score later dates only when the preceding dates qualified.
                observed = mask.to_numpy()
                day_index = past.index.normalize()
                checked = correct = 0
                for i in range(5, len(dates)):
                    training = observed & day_index.isin(dates[max(0, i - 14):i])
                    n = int(training.sum())
                    w = int((training & outcome.eq(wanted).to_numpy()).sum())
                    if n < 10 or w / n < min_rate or w * payout / 100 <= n - w:
                        continue
                    unseen = observed & (day_index == dates[i])
                    checked += int(unseen.sum())
                    correct += int((unseen & outcome.eq(wanted).to_numpy()).sum())
                if checked < 10 or correct / checked < min_rate or correct * payout / 100 <= checked - correct:
                    continue
                wins, total = correct, checked
            score = wins / total
            if strategy == "pullback" and wins * payout / 100 <= total - wins:
                continue
            if best is None or (score, total) > (best[1], best[2]):
                best = (side, score, total)
    return best


def _strategy_entry_signals(df: pd.DataFrame, strategy: str) -> pd.Series:
    """Return causal strategy directions indexed by their next-candle entry time."""
    import backtest
    signal_functions = {"trend": backtest.sig_trend, "reversal": backtest.sig_trend, "pullback": backtest.sig_pullback,
                        "breakout": backtest.sig_breakout_retest, "pulse": backtest.sig_supertrend}
    raw = signal_functions[strategy](df)
    if CANDLE_TIME_IS_OPEN:
        entry_signals = raw.shift(1).fillna(0).astype(int)
        contiguous = df.index.to_series().diff().dt.total_seconds().eq(60)
        entry_signals.loc[~contiguous] = 0
    else:
        entry_signals = raw.astype(int)
    return entry_signals


def _pattern_matrix(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if strategy == "time":
        events = df.loc[df["dir"] != 0, ["dir"]].copy()
    else:
        events = _strategy_entry_signals(df, strategy).rename("dir").to_frame()
        events = events.loc[events["dir"] != 0]
    events["date"] = events.index.normalize()
    events["mod"] = events.index.hour * 60 + events.index.minute
    matrix = events.pivot_table(index="date", columns="mod", values="dir", aggfunc="first")
    if strategy != "time":
        all_dates = pd.Index(df.index.normalize().unique()).sort_values()
        matrix = matrix.reindex(all_dates)
    return matrix


def _minimum_pattern_observations(days: int, strategy: str) -> int:
    # Indicator events happen less often than candle colors, so use a lower
    # per-slot occurrence floor while retaining at least three observations.
    divisor = 4 if strategy != "time" else 2
    return max(3, min(PATTERN_MIN_OBS, (days + 1) // divisor))


def future_pattern_sides(df: pd.DataFrame | None, min_rate: float = MIN_RATE,
                         strategy: str = "time", matrix: pd.DataFrame | None = None) -> dict[int, str]:
    """Fit a same-minute direction model for one supported strategy."""
    if df is None or df.empty:
        return {}
    matrix = matrix if matrix is not None else _pattern_matrix(df, strategy)
    days = len(matrix)
    if days < MIN_HISTORY_DAYS:
        return {}
    counts = matrix.notna().sum()
    ups = matrix.eq(1).sum()
    min_obs = 5 if strategy == "time" else max(3, min(PATTERN_MIN_OBS, (days + 1) // 4))
    sides = {}
    for minute in matrix.columns[counts >= min_obs]:
        rate = ups[minute] / counts[minute]
        if rate >= min_rate:
            sides[int(minute)] = "CALL"
        elif rate <= 1 - min_rate:
            sides[int(minute)] = "PUT"
    return sides


TOD_RATES = tuple(x / 100 for x in range(78, 91))
TREND_STRATEGIES = ("trend", "reversal")


def tod_history_matrix(df: pd.DataFrame, strategy: str = "time") -> pd.DataFrame:
    """Use up to 14 completed trading dates for the same-minute pattern."""
    today = pd.Timestamp(now_feed()).normalize()
    past = df.loc[df.index.normalize() < today]
    dates = past.index.normalize().unique().sort_values()[-14:]
    # Calculate indicators before slicing dates so they retain their warmup.
    return _pattern_matrix(past, strategy).reindex(dates)


def tod_walk_forward(df: pd.DataFrame, strategy: str = "time") -> dict:
    """Replay each date using 5–14 earlier trading dates and prior Supertrend."""
    import backtest
    matrix = _pattern_matrix(df, "trend" if strategy in TREND_STRATEGIES else "time")
    trend = backtest.sig_supertrend(df).shift(1)
    scores = {rate: [0, 0] for rate in TOD_RATES}
    for i in range(5, len(matrix)):
        train = matrix.iloc[max(0, i - 14):i]
        counts = train.notna().sum()
        up = train.eq(1).sum().div(counts.where(counts != 0))
        day = matrix.index[i]
        actual = df.loc[df.index.normalize() == day, "dir"]
        minutes = actual.index.hour * 60 + actual.index.minute
        probabilities = up.reindex(minutes).fillna(0.5).to_numpy()
        enough = counts.reindex(minutes).fillna(0).to_numpy() >= 5
        directions = trend.reindex(actual.index).fillna(0).to_numpy()
        outcomes = actual.to_numpy()
        for rate in TOD_RATES:
            predicted = np.where(probabilities >= rate, 1, np.where(probabilities <= 1 - rate, -1, 0))
            valid = enough & (predicted != 0) & (predicted == directions) & (outcomes != 0)
            if strategy == "reversal":
                predicted = -predicted
            scores[rate][0] += int(((predicted == outcomes) & valid).sum())
            scores[rate][1] += int(valid.sum())
    return scores


def rolling_same_minute_backtest(df: pd.DataFrame, strategy: str, train_days: int,
                                 min_rate: float = MIN_RATE) -> dict:
    """Walk-forward score signals using only preceding N calendar days, same minute."""
    matrix = _pattern_matrix(df, strategy)
    actual = df["dir"].astype(int)
    if strategy != "time":
        actual = _strategy_entry_signals(df, strategy)
    wins = losses = ties = 0
    for i in range(train_days, len(matrix)):
        train = matrix.iloc[i-train_days:i]
        counts = train.notna().sum()
        rates = train.eq(1).sum().div(counts.where(counts != 0))
        min_obs = max(3, min(PATTERN_MIN_OBS, (train_days + 1) // (2 if strategy == "time" else 4)))
        call = (counts >= min_obs) & (rates >= min_rate)
        put = (counts >= min_obs) & (rates <= 1 - min_rate)
        date = matrix.index[i]
        day_mask = df.index.normalize() == date
        for ts, direction in actual.loc[day_mask & (actual != 0)].items():
            minute = ts.hour * 60 + ts.minute
            if minute not in matrix.columns or counts.get(minute, 0) < min_obs:
                continue
            if call.get(minute, False):
                predicted = 1
            elif put.get(minute, False):
                predicted = -1
            else:
                continue
            if predicted == direction: wins += 1
            else: losses += 1
    n = wins + losses
    return {"trades": n, "wins": wins, "losses": losses,
            "win_rate": wins / n if n else None}


def walk_forward_ev_profile(df: pd.DataFrame | None, min_rate: float, payout: float,
                            strategy: str = "time", matrix: pd.DataFrame | None = None,
                            candidate_minutes: set[int] | None = None) -> dict[tuple[int, str], tuple[float, float, int]]:
    """Nested chronological replay with payout, entry, spacing and recovery rules."""
    if df is None or df.empty:
        return {}
    matrix = matrix if matrix is not None else _pattern_matrix(df, strategy)
    if candidate_minutes is not None:
        matrix = matrix.reindex(columns=sorted(candidate_minutes))
    if matrix.empty or len(matrix.columns) == 0:
        return {}
    if len(matrix) <= MIN_HISTORY_DAYS:
        return {}
    dirs = df["dir"].astype(int)
    pays = df["payout"] if "payout" in df else pd.Series(float("nan"), index=df.index)
    daily_predictions: list[list[tuple[pd.Timestamp, int, str, float, int]]] = []
    for day_i in range(MIN_HISTORY_DAYS, len(matrix)):
        train = matrix.iloc[:day_i]
        counts = train.notna().sum()
        ups = train.eq(1).sum()
        min_obs = _minimum_pattern_observations(day_i, strategy)
        enough = counts >= min_obs
        rates = ups.div(counts.where(counts != 0))
        call = enough & (rates >= min_rate)
        put = enough & (rates <= 1 - min_rate)
        test_day = pd.Timestamp(matrix.index[day_i])
        candidates = [(test_day + pd.Timedelta(minutes=int(m)), "CALL" if is_call else "PUT")
                      for m, is_call in [(m, True) for m in matrix.columns[call]]
                      + [(m, False) for m in matrix.columns[put]]]
        day_predictions = []
        for entry, side in candidates:
            entry_key = entry if CANDLE_TIME_IS_OPEN else entry + pd.Timedelta(minutes=1)
            first = dirs.get(entry_key)
            if first is None:
                continue
            want = 1 if side == "CALL" else -1
            p1 = pays.get(entry_key)
            p1 = float(p1) if pd.notna(p1) else payout
            p1 /= 100.0
            if first == 0:
                net, used = 0.0, 1
            elif first == want:
                net, used = p1, 1
            else:
                second_key = entry_key + pd.Timedelta(minutes=1)
                second = dirs.get(second_key)
                if second is None:
                    continue
                p2 = pays.get(second_key)
                p2 = float(p2) if pd.notna(p2) else payout
                p2 /= 100.0
                net = -1 + MTG_MULT * p2 if second == want else -1.0 if second == 0 else -(1 + MTG_MULT)
                used = 2
            day_predictions.append((entry, entry.hour * 60 + entry.minute, side, net, used))
        daily_predictions.append(day_predictions)

    # On each test day, only select slots whose earlier validation trades already
    # meet the sample threshold and have positive payout-adjusted EV. Add that day's
    # outcomes to the learning history only after its trades have been selected.
    prior: dict[tuple[int, str], list[float]] = {}
    selected: dict[tuple[int, str], list[float]] = {}
    next_free = None
    for day_predictions in daily_predictions:
        for entry, minute, side, net, used in day_predictions:
            key = (minute, side)
            history = prior.get(key, [])
            if len(history) < MIN_OOS_TRADES or sum(history) / len(history) <= 0:
                continue
            if next_free is not None and entry < next_free:
                continue
            selected.setdefault(key, []).append(net)
            next_free = entry + pd.Timedelta(minutes=max(MIN_GAP_MIN, used))
        for _entry, minute, side, net, _used in day_predictions:
            prior.setdefault((minute, side), []).append(net)
    result = {}
    for key, values in selected.items():
        n = len(values)
        mean = sum(values) / n
        variance = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0.0
        result[key] = (mean, (variance / n) ** 0.5, n)
    return result


def walk_forward_ev_profiles(df: pd.DataFrame | None, rates: tuple[float, ...], payout: float,
                             strategy: str, matrix: pd.DataFrame,
                             candidate_minutes: dict[float, set[int]]) -> dict[float, dict[tuple[int, str], tuple[float, float, int]]]:
    """Evaluate multiple pattern thresholds in one chronological pass per method."""
    if df is None or df.empty or matrix.empty or len(matrix) <= MIN_HISTORY_DAYS:
        return {rate: {} for rate in rates}
    columns = sorted(set().union(*(candidate_minutes.get(rate, set()) for rate in rates)))
    matrix = matrix.reindex(columns=columns)
    if not columns:
        return {rate: {} for rate in rates}
    dirs = df["dir"].astype(int)
    pays = df["payout"] if "payout" in df else pd.Series(float("nan"), index=df.index)
    daily = {rate: [] for rate in rates}
    for day_i in range(MIN_HISTORY_DAYS, len(matrix)):
        train = matrix.iloc[:day_i]
        counts, ups = train.notna().sum(), train.eq(1).sum()
        min_obs = _minimum_pattern_observations(day_i, strategy)
        enough = counts >= min_obs
        direction_rate = ups.div(counts.where(counts != 0))
        test_day = pd.Timestamp(matrix.index[day_i])
        result_cache = {}
        for rate in rates:
            choices = []
            for minute in columns:
                if minute not in candidate_minutes.get(rate, set()) or not enough.get(minute, False):
                    continue
                r = direction_rate.get(minute, float("nan"))
                if r >= rate:
                    choices.append((test_day + pd.Timedelta(minutes=int(minute)), "CALL"))
                elif r <= 1 - rate:
                    choices.append((test_day + pd.Timedelta(minutes=int(minute)), "PUT"))
            day_trades = []
            for entry, side in choices:
                key = (entry, side)
                if key not in result_cache:
                    entry_key = entry if CANDLE_TIME_IS_OPEN else entry + pd.Timedelta(minutes=1)
                    first = dirs.get(entry_key)
                    if first is None:
                        result_cache[key] = None
                    else:
                        want = 1 if side == "CALL" else -1
                        p1 = pays.get(entry_key)
                        p1 = (float(p1) if pd.notna(p1) else payout) / 100.0
                        if first == 0:
                            value = (0.0, 1)
                        elif first == want:
                            value = (p1, 1)
                        else:
                            second_key = entry_key + pd.Timedelta(minutes=1)
                            second = dirs.get(second_key)
                            if second is None:
                                value = None
                            else:
                                p2 = pays.get(second_key)
                                p2 = (float(p2) if pd.notna(p2) else payout) / 100.0
                                net = (-1 + MTG_MULT * p2 if second == want else
                                       -1.0 if second == 0 else -(1 + MTG_MULT))
                                value = (net, 2)
                        result_cache[key] = value
                value = result_cache[key]
                if value is not None:
                    net, used = value
                    day_trades.append((entry, entry.hour * 60 + entry.minute, side, net, used))
            daily[rate].append(day_trades)

    profiles = {}
    for rate in rates:
        prior, selected, next_free = {}, {}, None
        for day_trades in daily[rate]:
            for entry, minute, side, net, used in day_trades:
                key = (minute, side)
                history = prior.get(key, [])
                if len(history) >= MIN_OOS_TRADES and sum(history) / len(history) > 0 \
                        and (next_free is None or entry >= next_free):
                    selected.setdefault(key, []).append(net)
                    next_free = entry + pd.Timedelta(minutes=max(MIN_GAP_MIN, used))
            for _entry, minute, side, net, _used in day_trades:
                prior.setdefault((minute, side), []).append(net)
        profile = {}
        for key, values in selected.items():
            n = len(values)
            mean = sum(values) / n
            variance = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0.0
            profile[key] = (mean, (variance / n) ** 0.5, n)
        profiles[rate] = profile
    return profiles


def indicator_profile(df: pd.DataFrame) -> dict[int, tuple[int, float, int]]:
    """Learn past same-minute confluence from RSI, EMA, MACD, bands, and candle streaks."""
    close = df["close"].astype(float)
    rsi_value = feed.rsi(close, 14)
    rsi_vote = pd.Series(0, index=df.index)
    rsi_vote[(rsi_value <= 30) & (rsi_value.shift(1) > 30)] = 1
    rsi_vote[(rsi_value >= 70) & (rsi_value.shift(1) < 70)] = -1

    fast = close.ewm(span=9, adjust=False).mean()
    slow = close.ewm(span=21, adjust=False).mean()
    ema_vote = pd.Series((fast > slow).astype(int) - (fast < slow).astype(int), index=df.index)

    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_vote = pd.Series((macd_line > macd_signal).astype(int) - (macd_line < macd_signal).astype(int), index=df.index)

    mean = close.rolling(20).mean()
    deviation = close.rolling(20).std(ddof=0)
    band_vote = pd.Series(0, index=df.index)
    band_vote[close <= mean - 2 * deviation] = 1
    band_vote[close >= mean + 2 * deviation] = -1

    direction = df["dir"].astype(int)
    streak = direction.groupby((direction != direction.shift()).cumsum()).cumcount() + 1
    streak_vote = pd.Series(0, index=df.index)
    streak_vote[(streak >= 3) & (direction == 1)] = -1
    streak_vote[(streak >= 3) & (direction == -1)] = 1

    open_price = df["open"].astype(float)
    previous_open, previous_close = open_price.shift(1), close.shift(1)
    bullish_engulfing = (close > open_price) & (previous_close < previous_open) & (open_price <= previous_close) & (close >= previous_open)
    bearish_engulfing = (close < open_price) & (previous_close > previous_open) & (open_price >= previous_close) & (close <= previous_open)
    candle_vote = pd.Series(0, index=df.index)
    candle_vote[bullish_engulfing] = 1
    candle_vote[bearish_engulfing] = -1

    votes = pd.concat([rsi_vote, ema_vote, macd_vote, band_vote, streak_vote, candle_vote], axis=1)
    total = votes.sum(axis=1)
    n_active = votes.ne(0).sum(axis=1)
    minutes = df.index.hour * 60 + df.index.minute
    next_minutes = (minutes + 1) % 1440
    next_direction = df["dir"].shift(-1)
    minute_gap = df.index.to_series().shift(-1).sub(df.index.to_series()).dt.total_seconds().eq(60)
    rows = pd.DataFrame({"minute": next_minutes, "vote": total, "active": n_active,
                         "result": next_direction, "contiguous": minute_gap.to_numpy()}, index=df.index)
    rows = rows[rows["contiguous"] & (rows["vote"] != 0) & (rows["result"] != 0)]
    profile = {}
    for minute, group in rows.groupby("minute"):
        predicted = group["vote"].map(lambda value: 1 if value > 0 else -1)
        side = 1 if group["vote"].sum() > 0 else -1
        accuracy = float((predicted == group["result"]).mean())
        profile[int(minute)] = (side, accuracy, int(len(group)))
    return profile


def _learning_profile(broker: str, strategy: str = "time") -> dict[tuple[str, int, str], tuple[int, int]]:
    """Deduplicated outcomes from all saved signal lists, grouped by pair, 15m slot, and side."""
    try:
        with open(LEARNING_DB_FILE, encoding="utf-8") as file:
            learning_db = json.load(file)
    except (OSError, ValueError):
        learning_db = {"seen": {}}
    seen = learning_db.setdefault("seen", {})
    db = _db()
    changed = False
    for chat in db.values():
        if not isinstance(chat, dict):
            continue
        for saved in chat.get("lists", []):
            for item in saved.get("signals", []):
                if item.get("broker", "quotex") != broker:
                    continue
                if item.get("strategy", "time") != strategy:
                    continue
                result = item.get("result")
                if result not in ("WIN", "WIN1", "LOSS", "LOSS_TIE"):
                    continue
                pair, side, entry = item.get("pair"), item.get("side"), item.get("entry")
                if not pair or not side or not entry:
                    continue
                unique_key = "|".join((broker, pair, entry, side, strategy))
                legacy_key = "|".join((broker, pair, entry, side))
                if unique_key in seen or (strategy == "time" and legacy_key in seen):
                    continue
                seen[unique_key] = "WIN" if result in ("WIN", "WIN1") else "LOSS"
                changed = True
    if changed:
        with open(LEARNING_DB_FILE, "w", encoding="utf-8") as file:
            json.dump(learning_db, file)

    profile = {}
    normalized_seen = set()
    for unique_key, outcome in seen.items():
        parts = unique_key.split("|")
        if len(parts) not in (4, 5):
            continue
        key_broker, pair, entry, side = parts[:4]
        key_strategy = parts[4] if len(parts) == 5 else "time"
        if key_broker != broker:
            continue
        if key_strategy != strategy:
            continue
        normalized_key = (key_broker, pair, entry, side, key_strategy)
        if normalized_key in normalized_seen:
            continue
        normalized_seen.add(normalized_key)
        try:
            entry_time = datetime.fromisoformat(entry)
        except (TypeError, ValueError):
            continue
        minute = entry_time.hour * 60 + entry_time.minute
        bucket = minute // 15
        record = profile.setdefault((pair, bucket, side), [0, 0])
        record[0 if outcome == "WIN" else 1] += 1
    return {key: (values[0], values[1]) for key, values in profile.items()}


def _record_learning(sigs: list[Signal]) -> None:
    """Persist each resolved signal once so learning survives saved-list pruning."""
    try:
        with open(LEARNING_DB_FILE, encoding="utf-8") as file:
            learning_db = json.load(file)
    except (OSError, ValueError):
        learning_db = {"seen": {}}
    seen = learning_db.setdefault("seen", {})
    changed = False
    for sig in sigs:
        if sig.result not in ("WIN", "WIN1", "LOSS", "LOSS_TIE"):
            continue
        key = "|".join((sig.broker or "quotex", sig.pair, sig.entry, sig.side, sig.strategy or "time"))
        legacy_key = "|".join((sig.broker or "quotex", sig.pair, sig.entry, sig.side))
        if key not in seen and not ((sig.strategy or "time") == "time" and legacy_key in seen):
            seen[key] = "WIN" if sig.result in ("WIN", "WIN1") else "LOSS"
            changed = True
    if changed:
        with open(LEARNING_DB_FILE, "w", encoding="utf-8") as file:
            json.dump(learning_db, file)


def pretty_name(m: dict) -> str:
    """Prefer the API's display_name (e.g. 'AUD/CAD (OTC)'); else build one from the symbol."""
    if m.get("display_name"):
        return str(m["display_name"])
    sym = m["symbol"]
    otc = sym.endswith("_otc")
    base = sym[:-4] if otc else sym
    if len(base) == 6 and base.isalpha():
        base = base[:3] + "/" + base[3:]
    return base + (" (OTC)" if otc else "")


def _payout(market: dict, default: float = 0.0) -> float:
    try:
        value = market.get("payout_percent")
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


ASSET_TYPES = ("currencies", "crypto", "commodities", "stocks", "indices")


def asset_type(market: dict) -> str:
    """Classify broker metadata, with symbol fallbacks for feeds without categories."""
    aliases = {"currencies": "currencies", "currency": "currencies", "forex": "currencies", "fx": "currencies",
               "crypto": "crypto", "cryptocurrency": "crypto", "cryptocurrencies": "crypto",
               "commodity": "commodities", "commodities": "commodities", "stock": "stocks", "stocks": "stocks",
               "shares": "stocks", "equities": "stocks", "index": "indices", "indices": "indices"}
    for key in ("category", "asset_type", "asset_class", "type", "group"):
        value = market.get(key)
        if isinstance(value, str) and value.strip().lower() in aliases:
            return aliases[value.strip().lower()]
    symbol = str(market.get("symbol", "")).upper().removesuffix("_OTC")
    compact = re.sub(r"[^A-Z0-9]", "", symbol)
    if compact in {"BTC", "ETH", "LTC", "XRP", "SOL", "DOGE", "BCH"} or any(
            compact.startswith(x) for x in ("BTC", "ETH", "LTC", "XRP", "SOL", "DOGE", "BCH", "ADA", "DOT")):
        return "crypto"
    if any(compact.startswith(x) for x in ("XAU", "XAG", "OIL", "WTI", "BRENT", "GOLD", "SILVER", "NATGAS")):
        return "commodities"
    if any(compact.startswith(x) for x in ("SPX", "SP500", "US30", "US100", "NAS", "DAX", "FTSE", "NIKKEI", "DJI")):
        return "indices"
    if compact in {"AAPL", "MSFT", "AMZN", "GOOG", "GOOGL", "META", "TSLA", "NVDA", "NFLX", "AMD", "INTC", "BABA", "DIS", "BA", "IBM", "JPM", "V", "MA"}:
        return "stocks"
    currencies = {"USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD", "SGD", "HKD", "TRY", "ZAR", "MXN", "INR", "BRL", "IDR", "PHP", "NGN", "PKR", "EGP", "AED", "SAR", "THB", "PLN", "NOK", "SEK", "DKK", "CZK", "HUF", "RON", "KRW", "CNH", "CNY"}
    if len(compact) == 6 and compact[:3] in currencies and compact[3:] in currencies:
        return "currencies"
    return "other"


def eligible_pairs(open_m: dict, market: str = "both", min_payout: float | None = None) -> list[dict]:
    """Return open pairs meeting the selected payout floor and market type."""
    mp = MIN_PAYOUT if min_payout is None else min_payout

    def wanted(sym: str) -> bool:
        return market == "both" or sym.endswith("_otc") == (market == "otc")
    return sorted((m for m in open_m.values()
                   if wanted(m["symbol"]) and _payout(m) >= mp),
                  key=lambda m: (-_payout(m), m["symbol"]))


def no_pairs_message(open_m: dict, market: str, mp: float) -> str:
    label = MARKET_LABEL[market]
    mk = [m for m in open_m.values() if market == "both" or m["symbol"].endswith("_otc") == (market == "otc")]
    if not mk:
        extra = " Real markets trade Monday to Friday only; OTC is open 24/7." if market != "otc" else ""
        return f"No {label} pairs are open right now.{extra}"
    best = max(_payout(m) for m in mk)
    return f"{len(mk)} {label} pairs are open, but none pays >= {mp:.0f}% (best is {best:.0f}%)."


async def generate_future(session, hours: int | None = None, max_pairs: int | None = None,
                          market: str = "both", pairs: list[str] | None = None, progress=None,
                          min_conf: float | None = None, minutes: int | None = None, window=None,
                          min_payout: float | None = None, broker: str = "quotex",
                          strategy_mode: str = "auto", list_limit: int | None = None,
                          history_days_limit: int | None = None, pulse_manual: bool | None = None,
                          all_candidates: bool = False):
    """pairs=None -> Auto (all eligible pairs, up to AUTO_MAX_PAIRS); otherwise only those pairs.
    Window: explicit (start, end) in FEED tz, else the next `minutes` (or `hours`) minutes."""
    hours = hours or FUTURE_HOURS
    max_pairs = max_pairs or AUTO_MAX_PAIRS
    history_days_limit = history_days_limit or MAX_HISTORY_DAYS
    list_limit = max(1, min(int(list_limit or MAX_LIST), 40))
    minimum_gap = max(3, MIN_GAP_MIN)
    strategy_names = ("time", "trend", "reversal", "pullback", "breakout", "pulse", "override")
    if strategy_mode == "auto":
        strategies = strategy_names
    elif isinstance(strategy_mode, (list, tuple)):
        strategies = tuple(dict.fromkeys(strategy_mode))
        if not strategies or any(strategy not in strategy_names for strategy in strategies):
            raise ValueError(f"Unknown strategy mode: {strategy_mode}")
    elif strategy_mode in strategy_names:
        strategies = (strategy_mode,)
    else:
        raise ValueError(f"Unknown strategy mode: {strategy_mode}")
    if pulse_manual is None:
        pulse_manual = pairs is not None
    rates = ((min_conf / 100,) if min_conf is not None
             else PATTERN_FILTER_RATES or (MIN_RATE,))
    open_m = await feed.get_open_markets(session, broker)
    mp = MIN_PAYOUT if min_payout is None else min_payout
    ranked = eligible_pairs(open_m, market, mp)
    if pairs is not None:
        chosen_set = set(pairs)
        ranked = [m for m in ranked if m["symbol"] in chosen_set]
    elif strategies == ("pulse",):
        pass  # Scan every eligible pair for Pulse.
    elif market == "both" and len(ranked) > max_pairs:
        # Preserve real-market coverage: one combined payout sort can let OTC pairs
        # consume the entire auto-scan cap before any real pair is analyzed.
        otc = [m for m in ranked if m["symbol"].endswith("_otc")]
        real = [m for m in ranked if not m["symbol"].endswith("_otc")]
        half = max_pairs // 2
        selected = otc[:max_pairs - half] + real[:half]
        selected_symbols = {m["symbol"] for m in selected}
        if len(selected) < max_pairs:
            remaining = [m for m in ranked if m["symbol"] not in selected_symbols]
            selected.extend(remaining[:max_pairs - len(selected)])
        ranked = sorted(selected, key=lambda m: (-_payout(m), m["symbol"]))
    else:
        ranked = ranked[:max_pairs]
    if strategies == ("pulse",):
        ranked = sorted(ranked, key=lambda item: (-_payout(item), item["symbol"]))
        if not pulse_manual:
            ranked = ranked[:1]
        pulse_pairs = [item["symbol"] for item in ranked]
    else:
        pulse_pairs = []
    if not ranked:
        return no_pairs_message(open_m, market, mp), [], None
    payouts = {m["symbol"]: _payout(m, DEFAULT_PAYOUT) for m in ranked}
    names = {m["symbol"]: pretty_name(m) for m in ranked}
    pairs = [m["symbol"] for m in ranked]

    if window:
        start, end = window
        n_slots = max(0, int((end - start).total_seconds() // 60))
    else:
        start = now_feed().replace(second=0, microsecond=0) + timedelta(minutes=LEAD_MIN)
        if strategies in (("breakout",), ("pullback",), ("override",)):
            start = now_feed().replace(second=0, microsecond=0) + timedelta(minutes=1)
        n_slots = minutes or hours * 60
    slots = [start + timedelta(minutes=i) for i in range(max(n_slots, 1))]
    pulse_slots = [ts for ts in slots if (ts.hour * 60 + ts.minute) % 3 == 0]
    cands, used = [], 0
    tod_scores = {rate: [0, 0] for rate in TOD_RATES}
    trend_scores = {strategy: {rate: [0, 0] for rate in TOD_RATES} for strategy in TREND_STRATEGIES}
    nohist = short = 0
    day_counts: list[int] = []
    strat_diag = {}
    learning_profiles = {strategy: _learning_profile(broker, strategy) for strategy in strategies}

    async def _load(pr):
        try:
            # Allow for weekends when collecting up to 14 trading dates.
            required_days = max(history_days_limit, 21) if "override" in strategies else history_days_limit
            frame = None if strategies == ("pulse",) else await load_history(session, pr, required_days, broker)
            if frame is not None and not frame.empty:
                cutoff = frame.index.max() - pd.Timedelta(days=required_days)
                frame = frame.loc[frame.index >= cutoff]
            live_side = None
            breakout_frame = None
            if any(s in strategies for s in ("breakout", "pullback", "override")):
                try:
                    payload = await feed.api_get(session, "/candles", broker=broker, pair=pr, count=200)
                    breakout_frame = feed.parse_candles(payload, broker)
                except Exception:
                    log.exception("Live breakout candles unavailable for %s", pr)
            if any(s in strategies for s in ("pulse", "time", *TREND_STRATEGIES)):
                try:
                    live_side = await live_pulse_direction(session, pr, broker, include_forming=True)
                except Exception:
                    log.exception("Live Pulse direction unavailable for %s", pr)
            return pr, frame, live_side, breakout_frame
        except Exception as e:
            return pr, e, None, None

    tasks = [asyncio.create_task(_load(pr)) for pr in pairs]
    for i, fut in enumerate(asyncio.as_completed(tasks), 1):
        pr, df, live_side, breakout_frame = await fut
        pulse_side = supertrend_target(live_side, "pulse", broker)
        if strategies == ("pulse",):
            if pulse_side:
                used += 1
                cands.extend(Signal(pr, ts.isoformat(), pulse_side, payout=payouts[pr], name=names[pr],
                                    broker=broker, strategy="pulse", model_score=100, ta_votes=1)
                                    for ts in pulse_slots)
            else:
                nohist += 1
            if progress:
                try:
                    await progress(i, len(pairs), pr, len(cands))
                except Exception:
                    pass
            continue
        if isinstance(df, Exception) or df is None:
            nohist += 1
            if "pulse" in strategies and pulse_side:
                used += 1
                cands.extend(Signal(pr, ts.isoformat(), pulse_side, payout=payouts[pr], name=names[pr],
                                    broker=broker, strategy="pulse", model_score=100, ta_votes=1)
                             for ts in pulse_slots)
        else:
            nd = history_days(df)
            day_counts.append(nd)
            short += nd < MIN_HISTORY_DAYS
            used += 1
            if "override" in strategies:
                override_start = start if window else now_feed().replace(second=0, microsecond=0) + timedelta(minutes=1)
                override_end = end if window else slots[-1] + timedelta(minutes=1)
                for entry, side, score, count in await asyncio.to_thread(
                        override_setups, df, breakout_frame, broker, override_start, override_end):
                    cands.append(Signal(pr, entry.isoformat(), side, payout=payouts[pr], name=names[pr],
                                        broker=broker, strategy="override", model_score=score * 100,
                                        filter_rate=score, ta_votes=1, oos_n=count))
            # Each method contributes a time-of-day pattern vote. We rank
            # candidates by distinct-method agreement and historical direction
            # consistency; no positive-EV or minimum-OOS-trade gate is applied.
            slot_votes: dict[int, dict[str, dict[str, tuple[float, float, int]]]] = {}
            for strategy in strategies:
                if strategy == "override":
                    continue
                if strategy == "pulse":
                    if pulse_side:
                        for ts in pulse_slots:
                            slot_votes.setdefault(ts.hour * 60 + ts.minute, {}).setdefault(pulse_side, {})[strategy] = (1.0, 1.0, 3)
                    continue
                if strategy in ("breakout", "pullback"):
                    setup = await asyncio.to_thread(confirmed_setup, df, breakout_frame, broker, min(rates), strategy, payouts[pr])
                    entry = now_feed().replace(second=0, microsecond=0) + timedelta(minutes=1)
                    in_window = start <= entry < (end if window else slots[-1] + timedelta(minutes=1))
                    if setup and in_window:
                        side, score, count = setup
                        cands.append(Signal(pr, entry.isoformat(), side, payout=payouts[pr], name=names[pr], broker=broker,
                                            strategy=strategy, model_score=score * 100, filter_rate=score,
                                            ta_votes=1, learner_n=count, learner_rate=score * 100,
                                            oos_n=count, oos_ev=score * payouts[pr] / 100 - (1 - score)))
                    continue
                if strategy == "time" or strategy in TREND_STRATEGIES:
                    matrix = await asyncio.to_thread(tod_history_matrix, df, "trend" if strategy in TREND_STRATEGIES else "time")
                    past = df.loc[df.index.normalize() < pd.Timestamp(now_feed()).normalize()]
                    if not past.empty:
                        scores = await asyncio.to_thread(tod_walk_forward, past, strategy)
                        for rate, (wins, total) in scores.items():
                            target = tod_scores if strategy == "time" else trend_scores[strategy]
                            target[rate][0] += wins
                            target[rate][1] += total
                else:
                    matrix = await asyncio.to_thread(_pattern_matrix, df, strategy)
                if strategy in strat_diag:
                    strat_diag[strategy]["raw"] += int(matrix.notna().sum().sum())
                for rate in (TOD_RATES if strategy == "time" or strategy in TREND_STRATEGIES else rates):
                    pattern_strategy = "time" if strategy in TREND_STRATEGIES else strategy
                    sides = await asyncio.to_thread(future_pattern_sides, df, rate, pattern_strategy, matrix)
                    if strategy in strat_diag:
                        strat_diag[strategy]["slots"] = max(strat_diag[strategy]["slots"], len(sides))
                    for minute, side in sides.items():
                        if strategy == "pulse" and live_side is None:
                            continue
                        if (strategy == "time" or strategy in TREND_STRATEGIES) and side != live_side:
                            continue
                        column = matrix.get(minute)
                        observations = column.dropna() if column is not None else pd.Series(dtype=float)
                        if observations.empty:
                            continue
                        wanted = 1 if side == "CALL" else -1
                        consistency = float((observations == wanted).mean())
                        signal_side = side
                        if strategy == "pulse":
                            signal_side = pulse_side
                        if strategy == "reversal":
                            signal_side = "PUT" if side == "CALL" else "CALL"
                        votes = slot_votes.setdefault(minute, {}).setdefault(signal_side, {})
                        if strategy in strat_diag:
                            strat_diag[strategy]["votes"] += 1
                        previous = votes.get(strategy)
                        vote = (rate, consistency, len(observations))
                        if previous is None or (rate, consistency) > (previous[0], previous[1]):
                            votes[strategy] = vote

            for ts in slots:
                sides = slot_votes.get(ts.hour * 60 + ts.minute, {})
                if not sides:
                    continue
                if len(strategies) > 1 and strategy_mode != "auto":
                    for selected_strategy in strategies:
                        strategy_side = next((side for side, votes in sides.items() if selected_strategy in votes), None)
                        if strategy_side is None:
                            continue
                        vote = sides[strategy_side][selected_strategy]
                        learner_wins, learner_losses = learning_profiles[selected_strategy].get(
                            (pr, (ts.hour * 60 + ts.minute) // 15, strategy_side), (0, 0))
                        learner_n = learner_wins + learner_losses
                        cands.append(Signal(
                            pr, ts.isoformat(), strategy_side, payout=payouts[pr], name=names[pr], broker=broker,
                            model_score=vote[1] * 100, ta_votes=1, learner_n=learner_n,
                            learner_rate=(learner_wins + 1) / (learner_n + 2) * 100,
                            strategy=selected_strategy, filter_rate=vote[0], oos_n=vote[2]))
                    continue
                ranked_sides = sorted(
                    sides.items(),
                    key=lambda item: (len(item[1]),
                                      max(v[0] for v in item[1].values()),
                                      sum(v[1] for v in item[1].values()) / len(item[1])),
                    reverse=True,
                )
                if len(ranked_sides) > 1:
                    first_score = (len(ranked_sides[0][1]),
                                   max(v[0] for v in ranked_sides[0][1].values()),
                                   sum(v[1] for v in ranked_sides[0][1].values()) / len(ranked_sides[0][1]))
                    second_score = (len(ranked_sides[1][1]),
                                    max(v[0] for v in ranked_sides[1][1].values()),
                                    sum(v[1] for v in ranked_sides[1][1].values()) / len(ranked_sides[1][1]))
                    if first_score == second_score:
                        continue  # conflicting model votes with no clear rank winner
                side, model_votes = ranked_sides[0]
                best_model = max(model_votes, key=lambda key: (model_votes[key][0], model_votes[key][1]))
                filter_rate = max(v[0] for v in model_votes.values())
                consistency = sum(v[1] for v in model_votes.values()) / len(model_votes)
                learner_results = [learning_profiles[model].get((pr, (ts.hour * 60 + ts.minute) // 15, side), (0, 0))
                                   for model in model_votes]
                learner_wins = sum(value[0] for value in learner_results)
                learner_losses = sum(value[1] for value in learner_results)
                learner_n = learner_wins + learner_losses
                learner_rate = (learner_wins + 1) / (learner_n + 2)
                cands.append(Signal(
                    pr, ts.isoformat(), side, payout=payouts[pr], name=names[pr], broker=broker,
                    model_score=consistency * 100, ta_votes=len(model_votes),
                    learner_n=learner_n, learner_rate=learner_rate * 100,
                    strategy=best_model, filter_rate=filter_rate,
                ))
        if progress:
            try:
                await progress(i, len(pairs), pr, len(cands))   # pairs done, latest pair, signals so far
            except Exception:
                pass
    if used == 0:
        if strategies == ("pulse",):
            return "No eligible Pulse pair has a current Supertrend direction available.", [], None
        return f"Couldn't load {broker.replace('_', ' ').title()} history for any eligible pair (check /diag and the broker feed status).", [], None

    # Rank by model agreement, pattern strength and (when available) prior user
    # outcomes; spacing remains enforced so listed entries can be traded in order.
    unique_candidates = {}
    for candidate in cands:
        key = (candidate.pair, candidate.entry, candidate.strategy) if len(strategies) > 1 and strategy_mode != "auto" else (candidate.pair, candidate.entry)
        current = unique_candidates.get(key)
        candidate_rank = (candidate.ta_votes, candidate.filter_rate,
                          candidate.learner_rate, candidate.learner_n, candidate.model_score)
        current_rank = ((current.ta_votes, current.filter_rate, current.learner_rate,
                         current.learner_n, current.model_score) if current else None)
        if current is None or candidate_rank > current_rank:
            unique_candidates[key] = candidate
    cands = list(unique_candidates.values())
    if all_candidates:   # live "strong pick": the caller applies its own ranking, no list spacing
        return "", cands, None
    cands.sort(key=lambda s: (-s.ta_votes, -s.filter_rate, -s.learner_rate,
                              -s.learner_n, -s.model_score, s.entry, s.pair))
    chosen = []

    def fits(c) -> bool:
        tc = datetime.fromisoformat(c.entry)
        return all(abs((tc - datetime.fromisoformat(x.entry)).total_seconds()) >= minimum_gap * 60 for x in chosen)

    if strategies == ("pulse",):
        # Balance candidates across eligible pairs in payout order.
        by_pair = {pair: [candidate for candidate in cands if candidate.pair == pair]
                   for pair in pulse_pairs}
        cursors = {pair: 0 for pair in pulse_pairs}
        while len(chosen) < list_limit:
            added = False
            for pair in pulse_pairs:
                candidates = by_pair[pair]
                while cursors[pair] < len(candidates):
                    candidate = candidates[cursors[pair]]
                    cursors[pair] += 1
                    if fits(candidate):
                        chosen.append(candidate)
                        added = True
                        break
            if not added:
                break
    elif len(strategies) > 1 and strategy_mode != "auto":
        # Give every manually selected strategy a chance to contribute before
        # filling the remaining quantity with its next strongest candidates.
        by_strategy = {strategy: [candidate for candidate in cands if candidate.strategy == strategy]
                       for strategy in strategies}
        cursors = {strategy: 0 for strategy in strategies}
        while len(chosen) < list_limit:
            added = False
            for strategy in strategies:
                candidates = by_strategy[strategy]
                while cursors[strategy] < len(candidates):
                    candidate = candidates[cursors[strategy]]
                    cursors[strategy] += 1
                    if fits(candidate):
                        chosen.append(candidate)
                        added = True
                        break
            if not added:
                break
    else:
        for candidate in cands:
            if len(chosen) >= list_limit:
                break
            if fits(candidate):
                chosen.append(candidate)

    # Final guard for every strategy path: preserve only entries at least three
    # minutes apart across the whole list, then present accepted entries in time order.
    spaced = []
    for candidate in chosen:
        entry_time = datetime.fromisoformat(candidate.entry)
        if all(abs((entry_time - datetime.fromisoformat(existing.entry)).total_seconds()) >= 180
               for existing in spaced):
            spaced.append(candidate)
    chosen = sorted(spaced, key=lambda signal: signal.entry)

    display_start = start if window else slots[0]
    display_end = end if window else slots[-1] + timedelta(minutes=1)
    w_start = feed_to_display(display_start)
    w_end = feed_to_display(display_end)
    lines = [f"▬▬ {BOT_NAME.upper()} FUTURE SIGNALS ▬▬", f"BROKER: {'POCKET OPTION' if broker == 'pocket_option' else 'QUOTEX'}", LINE,
             f"📅 - {w_start.strftime('%Y-%m-%d')}",
             f"⏱ {w_start.strftime('%H:%M')} - {w_end.strftime('%H:%M')} {tz_label()}",
              f"🎯 STRATEGY: {'AUTO (AI) · ALL STRATEGIES' if strategy_mode == 'auto' else ', '.join(x.upper() for x in strategies)}",
              f"🎯 FILTER SCAN: {('Time/Trend 78–90% · ' if any(s in strategies for s in ('time', *TREND_STRATEGIES)) else '')}{', '.join(f'{x:.0%}' for x in rates) if any(s not in ('time', 'pulse', *TREND_STRATEGIES) for s in strategies) else ''}{'Pulse: current Supertrend' if 'pulse' in strategies else ''}",
             f"🔎 PAIR COVERAGE: {sum(not m['symbol'].endswith('_otc') for m in ranked)} REAL · "
             f"{sum(m['symbol'].endswith('_otc') for m in ranked)} OTC", LINE,
             ]
    for sg in chosen:
        t = feed_to_display(datetime.fromisoformat(sg.entry)).strftime("%H:%M")
        label = (sg.name or sg.pair).upper().replace(" (OTC)", " OTC")
        model = {"time": "TOD", "trend": "TRND", "reversal": "TRREV", "pullback": "PBACK", "breakout": "BRKRT", "pulse": "PULSE"}.get(sg.strategy, sg.strategy[:5].upper())
        lines.append(html.escape(f"{t} {label} {sg.side} · {model}"))
    if not chosen:
        lines += ["No entries matched the configured historical pattern filters in this window.",
                  f"Scanned {', '.join(f'{x:.0%}' for x in rates)} pattern filters; no model direction matched the future slots."]
        med = sorted(day_counts)[len(day_counts) // 2] if day_counts else 0
        lines.append(f"History loaded: {used}/{len(pairs)} pairs · {len(cands)} pattern candidates before spacing.")
        if nohist:
            lines.append(f"ℹ️ {nohist} pair(s) returned no history data from the feed.")
        if short:
            lines.append(f"ℹ️ {short} pair(s) have under {MIN_HISTORY_DAYS} trading days of history (typical: {med}).")
    if strat_diag:
        lines.append("Indicator diagnostics · raw triggers / qualified minute slots / future-slot votes:")
        for strategy, counts in strat_diag.items():
            lines.append(f"{strategy.upper()}: {counts['raw']} / {counts['slots']} / {counts['votes']}")
    lines.append(LINE)
    stat_lines = [f"📊 {used} pairs · {len(cands)} pattern candidates before spacing"]
    lines += ["⚠️ PLACE TRADE AT EXACT 00 SECONDS!", f"🕊 {BOT_NAME}"]
    meta = {"window": [display_start.isoformat(), display_end.isoformat()],
            "conf": round(rates[0] * 100) if len(rates) == 1 else None,
            "filters": [round(x * 100) for x in rates], "market": market,
            "ranking": "model_consensus", "strategy_mode": strategy_mode, "stats": stat_lines}
    return "\n".join(lines), chosen, meta


async def diagnose(session, market: str = "real", sample: int = 6, broker: str = "quotex") -> str:
    """Explains why a market gives no signals: feed health, open pairs, payouts, history length, patterns."""
    broker_label = "POCKET OPTION" if broker == "pocket_option" else "QUOTEX"
    lines = [f"🩺 {broker_label} DIAGNOSIS", LINE]
    try:
        st = await feed.api_get(session, "/status", broker=broker)
        w = st.get("worker", {})
        lines.append(f"Feed: socket {w.get('socket')} · last candle {w.get('last_candle_at')} · oldest stored {st.get('oldest_stored')}")
    except Exception as e:
        lines.append(f"Feed status unavailable ({e})")
    allm = await feed.get_all_markets(session, broker)
    info = {}
    for label, is_otc in (("OTC", True), ("REAL", False)):
        mk = [m for s_, m in allm.items() if s_.endswith("_otc") == is_otc]
        op = [m for m in mk if m.get("open")]
        pays = sorted(_payout(m) for m in op)
        ok = [x for x in pays if x >= MIN_PAYOUT]
        info[label] = (len(mk), len(op), len(ok), pays)
        lines.append(f"{label}: {len(mk)} pairs · {len(op)} open · {len(ok)} pay >= {MIN_PAYOUT:.0f}%"
                     + (f" (best {pays[-1]:.0f}%, lowest open {pays[0]:.0f}%)" if pays else ""))
    open_m = {s_: m for s_, m in allm.items() if m.get("open")}
    label = "REAL" if market == "real" else "OTC" if market == "otc" else "REAL"
    pool = eligible_pairs(open_m, "real" if label == "REAL" else "otc") or [
        m for m in open_m.values() if m["symbol"].endswith("_otc") == (label == "OTC")]
    lines += [LINE, f"History check ({label}, {min(sample, len(pool))} of {len(pool)} pairs):"]
    day_list = []
    for m in pool[:sample]:
        try:
            df = await load_history(session, m["symbol"], MAX_HISTORY_DAYS, broker)
        except Exception as e:
            lines.append(f"• {pretty_name(m)}: history failed ({e})")
            continue
        if df is None or df.empty:
            lines.append(f"• {pretty_name(m)}: no candles returned")
            continue
        nd = history_days(df)
        day_list.append(nd)
        pat = [len(find_patterns(df, c)[0]) for c in (0.75, 0.80, 0.85)]
        lines.append(f"• {pretty_name(m)}: {len(df)} candles · {nd} days · {df.index.min():%m-%d %H:%M} → "
                     f"{df.index.max():%m-%d %H:%M} · patterns {pat[0]}/{pat[1]}/{pat[2]} (75/80/85%)")
    lines.append(LINE)
    total, op, ok, pays = info[label]
    if op == 0:
        lines.append(f"➡️ No {label} pairs are open right now." + (" Real markets trade Monday to Friday only." if label == "REAL" else ""))
    elif ok == 0:
        lines.append(f"➡️ {label} pairs are open but none pays >= {MIN_PAYOUT:.0f}% (best {pays[-1]:.0f}%). "
                     f"In the menu, pick a lower payout filter, or lower MIN_PAYOUT in .env.")
    elif day_list and max(day_list) < MIN_HISTORY_DAYS:
        lines.append(f"➡️ The feed only holds {max(day_list)} trading days for these pairs; {MIN_HISTORY_DAYS} are needed. "
                     "Wait for history to build up (or set MIN_HISTORY_DAYS lower).")
    elif not day_list:
        lines.append("➡️ No history could be loaded for these pairs: check /raw and the feed status above.")
    else:
        lines.append(f"➡️ Data looks usable ({ok} pairs pass the payout filter, {max(day_list)} days of history). "
                     "If the list is empty, check which historical pattern filters matched the requested window.")
    lines.insert(1, f"BROKER: {broker_label}")
    return "\n".join(lines)[:4000]


WINDOW_RE = re.compile(r"^\s*(\d{1,2})[:.](\d{2})\s*(?:-|–|—|to)\s*(\d{1,2})[:.](\d{2})\s*$", re.I)


def parse_window(text: str):
    """Parse a DISPLAY-time interval with an exclusive end into FEED times."""
    m = WINDOW_RE.match(text or "")
    if not m:
        return None, "Couldn't read that. Use START-END, e.g. 22:30-23:10"
    sh, sm, eh, em = map(int, m.groups())
    if sh > 23 or eh > 23 or sm > 59 or em > 59:
        return None, "That isn't a valid time."
    start_minute = sh * 60 + sm
    end_minute = eh * 60 + em
    length = (end_minute - start_minute) % 1440
    if length == 0:
        return None, "Start and end times must be different (maximum one day)."
    if length > MAX_WINDOW_MIN:
        return None, f"Window too long (max {MAX_WINDOW_MIN} minutes)."
    now_d = feed_to_display(now_feed()).replace(second=0, microsecond=0)
    requested_start = now_d.replace(hour=sh, minute=sm)
    if end_minute <= start_minute:
        requested_start += timedelta(days=1)
    start = requested_start
    end = start + timedelta(minutes=length)
    note = ""
    earliest = now_d + timedelta(minutes=LEAD_MIN)
    if end <= earliest:
        start, end = start + timedelta(days=1), end + timedelta(days=1)
        note = "That window has passed or starts too soon, so I used tomorrow's."
    elif start < earliest:
        start = earliest
        note = f"Start moved to {LEAD_MIN} minutes from now; the requested end time was kept."
    if end <= start:
        return None, "Window is too short."
    return (display_to_feed(start), display_to_feed(end)), note


# ---------- storage (several saved lists per chat) ----------
MAX_SAVED = int(os.getenv("MAX_SAVED_LISTS", "10"))
MTG_MULT = float(os.getenv("MTG_MULTIPLIER", "2"))     # stake multiplier on the martingale step (for net P/L)


def _db() -> dict:
    try:
        return json.load(open(DB_FILE))
    except Exception:
        return {}


def _chat(db: dict, chat_id: int) -> dict:
    c = db.get(str(chat_id))
    if isinstance(c, list):          # legacy format: a bare list of signals
        c = {"lists": [{"id": 1, "created": None, "window": None, "conf": None, "market": None,
                        "origin": "bot_generated", "signals": c}], "active": 1}
    if not isinstance(c, dict):
        c = {"lists": [], "active": None}
    # Saved lists predating origin tags came from Future Signals.
    for item in c.get("lists", []):
        if isinstance(item, dict):
            item.setdefault("origin", "bot_generated")
    return c


def _write(db: dict) -> None:
    json.dump(db, open(DB_FILE, "w"))


def save_list(chat_id: int, sigs: list[Signal], meta: dict | None = None,
              activate: bool = True) -> int:
    """Append a saved list; optionally preserve the currently active list."""
    db = _db()
    c = _chat(db, chat_id)
    nid = max([l["id"] for l in c["lists"]], default=0) + 1
    entry = {"id": nid, "created": now_feed().isoformat(), "window": None, "conf": None, "market": None}
    entry.update(meta or {})
    # Durable identity for downstream features such as PnL eligibility.
    entry.setdefault("list_uid", f"{chat_id}-{nid}-{entry['created']}")
    entry["signals"] = [asdict(x) for x in sigs]
    _record_learning(sigs)
    lists = c["lists"] + [entry]
    # Keep generated lists until their group result has been delivered.
    def retain_pending(recent):
        ids = {item["id"] for item in recent}
        pending = [item for item in lists if item.get("auto_results_pending")
                   and not item.get("auto_results_sent") and item["id"] not in ids]
        return pending + recent
    if not activate and c.get("active") is not None:
        # A separate check must not evict the active list just because it is
        # older than the normal saved-list retention window.
        active_entry = next((item for item in lists if item["id"] == c["active"]), None)
        recent = lists[-MAX_SAVED:]
        if active_entry is not None and all(item["id"] != active_entry["id"] for item in recent):
            recent = [active_entry] + recent
        c["lists"] = retain_pending(recent)
    else:
        c["lists"] = retain_pending(lists[-MAX_SAVED:])
    if activate or c.get("active") is None:
        c["active"] = nid
    db[str(chat_id)] = c
    _write(db)
    return nid


def load_active(chat_id: int):
    c = _chat(_db(), chat_id)
    for l in c["lists"]:
        if l["id"] == c["active"]:
            return l, [Signal(**x) for x in l["signals"]]
    return None, []


def load_saved_list(chat_id: int, list_id: int):
    c = _chat(_db(), chat_id)
    for item in c["lists"]:
        if item["id"] == list_id:
            return item, [Signal(**x) for x in item.get("signals", [])]
    return None, []


def update_saved_list_by_id(chat_id: int, list_id: int, sigs: list[Signal], **fields) -> bool:
    db = _db()
    c = _chat(db, chat_id)
    for item in c["lists"]:
        if item["id"] == list_id:
            item["signals"] = [asdict(x) for x in sigs]
            item.update(fields)
            _record_learning(sigs)
            db[str(chat_id)] = c
            _write(db)
            return True
    return False


def update_list_fields(chat_id: int, list_id: int, **fields) -> bool:
    db = _db()
    chat = _chat(db, chat_id)
    for item in chat["lists"]:
        if item["id"] == list_id:
            item.update(fields)
            db[str(chat_id)] = chat
            _write(db)
            return True
    return False


def load_list(chat_id: int) -> list[Signal]:
    return load_active(chat_id)[1]


def update_active(chat_id: int, sigs: list[Signal]) -> None:
    db = _db()
    c = _chat(db, chat_id)
    for l in c["lists"]:
        if l["id"] == c["active"]:
            l["signals"] = [asdict(x) for x in sigs]
    _record_learning(sigs)
    db[str(chat_id)] = c
    _write(db)


def update_saved_list(chat_id: int, list_uid: str, sigs: list[Signal], **fields) -> bool:
    """Update a particular saved list by its durable identity."""
    db = _db()
    c = _chat(db, chat_id)
    for item in c["lists"]:
        if item.get("list_uid") == list_uid:
            item["signals"] = [asdict(x) for x in sigs]
            item.update(fields)
            _record_learning(sigs)
            db[str(chat_id)] = c
            _write(db)
            return True
    return False


def mark_session_report_sent(chat_id: int, list_uid: str) -> None:
    """Persist the one-time channel report marker for a generated list."""
    db = _db()
    c = _chat(db, chat_id)
    for item in c["lists"]:
        if item.get("list_uid") == list_uid:
            item["session_report_sent"] = True
            break
    db[str(chat_id)] = c
    _write(db)


def list_saved(chat_id: int) -> list[dict]:
    return list(reversed(_chat(_db(), chat_id)["lists"]))      # newest first


def pending_group_results():
    for chat_id, chat in _db().items():
        if not str(chat_id).lstrip("-").isdigit() or not isinstance(chat, dict):
            continue
        for item in chat.get("lists", []):
            if (item.get("list_uid") and item.get("origin") == "bot_generated"
                    and not item.get("auto_results_sent")):
                yield int(chat_id), item


def set_active(chat_id: int, list_id: int) -> bool:
    db = _db()
    c = _chat(db, chat_id)
    if not any(l["id"] == list_id for l in c["lists"]):
        return False
    c["active"] = list_id
    db[str(chat_id)] = c
    _write(db)
    return True


def list_label(l: dict) -> str:
    n = len(l["signals"])
    if l.get("window"):
        a = feed_to_display(datetime.fromisoformat(l["window"][0]))
        b = feed_to_display(datetime.fromisoformat(l["window"][1]))
        return f"{a.strftime('%m-%d')} {a.strftime('%H:%M')}-{b.strftime('%H:%M')} · {n} signals"
    return f"List #{l['id']} · {n} signals"


# ---------- checking (direct + 1 martingale step) ----------
ACTIVE_RESULTS = ("PENDING", "NO DATA", "MTG_WAIT")
ICONS = {"WIN": "✅", "WIN1": "✅¹", "LOSS": "❌", "LOSS_TIE": "DOJI 💢✅¹",
         "TIE": "DOJI 💢✅", "DOJI": "DOJI 💢✅", "PENDING": "⏳",
         "MTG_WAIT": "⏳¹", "NO DATA": "❓", "AVOID": "⚠️"}


def _dir_at(df, key):
    if df is None or key not in df.index:
        return None
    candle = df.loc[key]
    try:
        opening, closing = float(candle["open"]), float(candle["close"])
        high, low = float(candle["high"]), float(candle["low"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for v in (opening, closing, high, low)) or high < low:
        return None
    body = abs(closing - opening)
    epsilon = max(abs(opening), abs(closing), 1.0) * 1e-12
    if body <= max(epsilon, (high - low) * DOJI_BODY_RATIO):
        return 0
    return 1 if closing > opening else -1


def evaluate(s: Signal, df, now: datetime) -> str:
    """WIN = won on the entry candle. WIN1 = lost it, won the NEXT candle (MTG 1).
    LOSS = lost both. LOSS_TIE = lost the first, the MTG candle was a doji (refunded).
    MTG_WAIT = lost the first, MTG candle not closed yet. DOJI ends the signal on the entry candle."""
    shift = timedelta(0) if CANDLE_TIME_IS_OPEN else timedelta(minutes=1)
    entry = datetime.fromisoformat(s.entry)
    d0 = _dir_at(df, pd.Timestamp(entry + shift))
    if d0 is None:
        return "NO DATA"
    if d0 == 0:
        return "DOJI"
    want = 1 if s.side == "CALL" else -1
    if d0 == want:
        return "WIN"
    if entry + timedelta(seconds=120 + SETTLE_SECONDS) > now:
        return "MTG_WAIT"
    d1 = _dir_at(df, pd.Timestamp(entry + timedelta(minutes=1) + shift))
    if d1 is None:
        return "NO DATA"
    if d1 == 0:
        return "LOSS_TIE"
    return "WIN1" if d1 == want else "LOSS"


async def check_signals(session, sigs: list[Signal], broker: str | None = None) -> list[Signal]:
    now = now_feed()
    # Older lists stored AVOID as the result. Restore them to pending so checker
    # can record the actual candle outcome while the payout warning stays separate.
    for signal in sigs:
        if signal.result == "TIE":
            signal.result = "DOJI"
        if signal.result == "AVOID":
            signal.result = "PENDING"
    payout_groups: dict[str, list[Signal]] = {}
    for signal in sigs:
        if signal.result not in ACTIVE_RESULTS:
            continue
        source = broker or signal.broker
        signal.broker = source
        payout_groups.setdefault(source, []).append(signal)
    async def update_payouts(source, group):
        markets = await feed.get_all_markets(session, source)
        for signal in group:
            market = markets.get(signal.pair)
            if market and market.get("payout_percent") is not None:
                signal.payout = float(market["payout_percent"])
    await asyncio.gather(*(update_payouts(source, group) for source, group in payout_groups.items()),
                         return_exceptions=True)
    eligible = [s for s in sigs if datetime.fromisoformat(s.entry) <= now]
    by_pair: dict[tuple[str, str], list[Signal]] = {}
    for s in eligible:
        source = broker or s.broker
        s.broker = source
        by_pair.setdefault((source, s.pair), []).append(s)

    async def one(source, pair, group):
        earliest = min(datetime.fromisoformat(s.entry) for s in group)
        count = min(max(int((now - earliest).total_seconds() // 60) + 6, 10), MAX_FETCH)
        df = feed.parse_candles(await feed.api_get(session, "/candles", broker=source, pair=pair, count=count), source)
        for s in group:
            if s.result in ACTIVE_RESULTS and datetime.fromisoformat(s.entry) + timedelta(seconds=60 + SETTLE_SECONDS) <= now:
                s.result = evaluate(s, df, now)

    res = await asyncio.gather(*[one(source, pair, group) for (source, pair), group in by_pair.items()], return_exceptions=True)
    failures = [r for r in res if isinstance(r, Exception)]
    for ((source, p), g), r in zip(by_pair.items(), res):
        if isinstance(r, Exception):
            log.warning("check %s (%s) failed: %s", p, source, r)      # keep the previous results for this pair
    if by_pair and len(failures) == len(by_pair):
        raise RuntimeError(f"feed unavailable ({failures[0]})")
    return sigs


def is_avoided(s: Signal) -> bool:
    """Low payout OTC losses remain in Avoid. Wins count normally."""
    return s.result == "AVOID" or (s.pair.lower().endswith("_otc") and s.payout < 80
                                   and s.result not in ("WIN", "WIN1", "DOJI", "TIE", "LOSS_TIE"))


def net_units(s: Signal) -> float | None:
    if is_avoided(s):
        return None
    p = s.payout / 100
    return {"WIN": p, "WIN1": -1 + MTG_MULT * p, "LOSS": -(1 + MTG_MULT),
            "LOSS_TIE": -1 + MTG_MULT * p, "TIE": p, "DOJI": p}.get(s.result)


def format_summary(meta: dict | None, sigs: list[Signal], extra_lines: tuple | list = ()) -> str:
    entries = sorted(datetime.fromisoformat(s.entry) for s in sigs)
    if meta and meta.get("window"):
        ws, we = (datetime.fromisoformat(x) for x in meta["window"])
    else:
        ws, we = entries[0], entries[-1] + timedelta(minutes=1)
    ws, we = feed_to_display(ws), feed_to_display(we)

    cnt = lambda *codes: sum(s.result in codes for s in sigs)
    wins = sum(s.result in ("WIN", "WIN1", "DOJI", "TIE", "LOSS_TIE") and not is_avoided(s) for s in sigs)
    losses = sum(s.result == "LOSS" and not is_avoided(s) for s in sigs)
    pending, dojis, nodata = cnt("PENDING", "MTG_WAIT"), cnt("DOJI", "TIE", "LOSS_TIE"), cnt("NO DATA")
    avoids = sum(is_avoided(s) for s in sigs)
    totals = f"Total: {len(sigs)}  |  Wins: {wins}  |  Losses: {losses}"
    if avoids:
        totals += f" | Avoid: {avoids}"
    if pending:
        totals += f" | Pending: {pending}"
    if dojis:
        totals += f" | Dojis: {dojis}"
    if nodata:
        totals += f" | No data: {nodata}"

    brokers = {s.broker for s in sigs}
    broker_label = "POCKET OPTION" if brokers == {"pocket_option"} else "QUOTEX" if brokers == {"quotex"} else "MIXED BROKERS"
    lines = [f"▬▬ {BOT_NAME.upper()} SESSION REPORT ▬▬", f"BROKER: {broker_label}", LINE,
             f"📅 - {ws.strftime('%Y-%m-%d')}",
             f"⏱ {ws.strftime('%H:%M')} - {we.strftime('%H:%M')} {tz_label()}",
             LINE, totals, LINE]

    def section(title, items):
        if not items:
            return
        table = [f"{'PAIR':<13} {'PAY%':>4} {'MOD':<4} {'F':>2} {'AG':>4} {'TIME':>5} {'SIDE':<4} {'RES':<3}"]
        for sg in sorted(items, key=lambda x: x.entry):
            t = feed_to_display(datetime.fromisoformat(sg.entry)).strftime("%H:%M")
            pair_label = (sg.name or sg.pair).upper().replace(" (OTC)", " OTC")[:13]
            model = {"time": "TOD", "trend": "TRND", "reversal": "TRREV", "pullback": "PBACK", "breakout": "BRKRT", "pulse": "PULSE"}.get(sg.strategy, sg.strategy[:5].upper())
            filter_text = f"{sg.filter_rate * 100:.0f}" if sg.filter_rate else "-"
            agreement = f"{sg.ta_votes}/3" if sg.ta_votes else "-"
            low_otc_payout = is_avoided(sg)
            result = ICONS.get(sg.result, "❓") + ("⚠️" if low_otc_payout else "")
            payout_label = f"⚠️{sg.payout:.0f}%" if low_otc_payout else f"{sg.payout:.0f}%"
            table.append(f"{pair_label:<13} {payout_label:>5} {model:<4} {filter_text:>2} {agreement:>4} {t:>5} {sg.side:<4} {result:<3}")
        lines.extend([f"⚡ {title} ⚡", LINE, "<pre>" + html.escape("\n".join(table)) + "</pre>", LINE])
        lines.append(LINE)

    section("OTC MARKETS", [s for s in sigs if s.pair.endswith("_otc")])
    section("REAL MARKETS", [s for s in sigs if not s.pair.endswith("_otc")])

    settled = [s for s in sigs if s.result in ("WIN", "WIN1", "LOSS", "LOSS_TIE", "DOJI", "TIE") and not is_avoided(s)]
    if settled and SHOW_STATS:
        direct = sum(s.result == "WIN" and not is_avoided(s) for s in sigs)
        mtg_w = sum(s.result == "WIN1" and not is_avoided(s) for s in sigs)
        settled_losses = sum(s.result == "LOSS" and not is_avoided(s) for s in sigs)
        lines.append(f"Direct wins {direct} · MTG1 wins {mtg_w} · Doji wins {dojis} · losses {settled_losses}")
        lines.append(f"Win rate: {wins / len(settled) * 100:.0f}% with MTG1 · "
                     f"{direct / len(settled) * 100:.0f}% direct only")
        net = sum(net_units(s) for s in sigs if net_units(s) is not None)
        lines.append(f"Net (1 unit, MTG1 at {MTG_MULT:g}x): {net:+.2f} units")
        if mtg_w + settled_losses:
            avg_p = sum(s.payout for s in settled) / len(settled) / 100
            lines.append(f"One double loss costs {1 + MTG_MULT:g} units, about {(1 + MTG_MULT) / avg_p:.1f} direct wins to recover.")
        if len(settled) < 30:
            lines.append("Small sample: too few trades to tell skill from luck.")
    lines.extend(extra_lines)
    if SHOW_STATS:
        lines.append("✅¹ = won on the 1st martingale step")
    if nodata:
        lines.append("❓ = candle not available (too old, pair closed, or feed gap)")
    accuracy = f"{wins / (wins + losses) * 100:.1f}%" if wins + losses else "n/a"
    lines.append(f"🎯 Current list accuracy: {accuracy} ({wins}W / {losses}L)")
    lines.append(f"🕊 {BOT_NAME}")
    return "\n".join(line if line.startswith("<pre>") else html.escape(line) for line in lines)


# ---------- completed future-list reports ----------
def format_session_report(meta: dict | None, sigs: list[Signal]) -> str:
    """Compact channel report for a completed generated Future Signals list."""
    entries = sorted(sigs, key=lambda signal: signal.entry)
    if not entries:
        return ""
    start = datetime.fromisoformat(entries[0].entry)
    end = datetime.fromisoformat(entries[-1].entry) + timedelta(minutes=1)
    eligible = lambda s: not is_avoided(s)
    wins = sum(s.result in ("WIN", "WIN1", "DOJI", "TIE", "LOSS_TIE") and eligible(s) for s in entries)
    losses = sum(s.result == "LOSS" and eligible(s) for s in entries)
    direct = sum(s.result == "WIN" and eligible(s) for s in entries)
    mtg = sum(s.result == "WIN1" and eligible(s) for s in entries)
    dojis = sum(s.result in ("DOJI", "TIE", "LOSS_TIE") and eligible(s) for s in entries)
    avoids = sum(is_avoided(s) for s in entries)
    settled = wins + losses
    brokers = {s.broker for s in entries}
    broker_label = "POCKET OPTION" if brokers == {"pocket_option"} else "QUOTEX" if brokers == {"quotex"} else "MIXED BROKERS"
    lines = [f"▬▬ {BOT_NAME.upper()} SESSION REPORT ▬▬", f"BROKER: {broker_label}", LINE,
             f"📅 - {feed_to_display(start):%Y-%m-%d}",
             f"⏱ {feed_to_display(start):%H:%M} - {feed_to_display(end):%H:%M} {tz_label()}", LINE,
             f"Total: {len(entries)} | Wins: {wins} | Losses: {losses}" + (f" | Avoid: {avoids}" if avoids else "") + (f" | Dojis: {dojis}" if dojis else ""),
             f"🎯 Win rate: {wins / settled * 100:.1f}% incl. MTG 1 · {direct / settled * 100:.1f}% direct" if settled else "🎯 Win rate: n/a",
             f"✅ Direct wins {direct} · ✅¹ MTG 1 wins {mtg}", LINE]
    for signal in entries:
        time_label = feed_to_display(datetime.fromisoformat(signal.entry)).strftime("%H:%M")
        pair = (signal.name or signal.pair).upper()
        low_otc_payout = is_avoided(signal)
        result_icon = ICONS.get(signal.result, "❓") + ("⚠️" if low_otc_payout else "")
        lines.append(f"□ M1 {pair} - {time_label} - {signal.side}  {result_icon}")
    accuracy = f"{wins / settled * 100:.1f}%" if settled else "n/a"
    runs = run_stats.lines(s.result for s in entries if eligible(s))
    lines += [LINE, f"🎯 Session accuracy: {accuracy} ({wins}W / {losses}L)", *runs, f"🕊 {BOT_NAME}"]
    return "\n".join(lines)


# ---------- pasted lists ----------
async def known_symbols(session, broker: str = "quotex"):
    """-> (normalized-name -> symbol sorted longest first, symbol -> payout)"""
    cache = _mk_cache.setdefault(broker, {"t": 0.0, "known": {}, "payout": {}, "names": {}})
    if time.time() - cache["t"] > 300 or not cache["known"]:
        allm = await feed.get_all_markets(session, broker)
        norm = {re.sub(r"[^a-z0-9]", "", s.lower()): s for s in allm}
        for sym, m in allm.items():                      # also match display names, e.g. "BITCOIN (OTC)"
            dn = re.sub(r"[^a-z0-9]", "", str(m.get("display_name") or "").lower())
            if len(dn) >= 4:
                norm.setdefault(dn, sym)
        cache["known"] = dict(sorted(norm.items(), key=lambda kv: -len(kv[0])))
        cache["payout"] = {s: float(m.get("payout_percent") or DEFAULT_PAYOUT) for s, m in allm.items()}
        cache["names"] = {sym: pretty_name(m) for sym, m in allm.items()}
        cache["t"] = time.time()
    return cache["known"], cache["payout"]


TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
CALL_RE = re.compile(r"\b(call|buy|up|higher)\b|🟢|🔼|⬆|📈", re.I)
PUT_RE = re.compile(r"\b(put|sell|down|lower)\b|🔴|🔽|⬇|📉", re.I)
STRATEGY_RE = re.compile(r"\b(?:strategy|strat|model)\s*[:=\-]\s*(time(?:\s+of\s+day)?|trend|mean\s*reversion|meanrev|rsi|ema(?:\s+cross)?|streak|pulse|override)\b", re.I)


def _parse_strategy(text: str) -> str:
    match = STRATEGY_RE.search(unicodedata.normalize("NFKC", text))
    value = re.sub(r"\s+", "", match.group(1).lower()) if match else ""
    if not value:
        normalized = unicodedata.normalize("NFKC", text).lower()
        for token, strategy in (("pulse", "pulse"), ("streak", "streak"), ("meanrev", "meanrev"),
                                ("override", "override"), ("rsi", "rsi"), ("ema", "ema"), ("trend", "trend"),
                                ("timeofday", "time"), ("tod", "time")):
            if re.search(rf"\b{token}\b", normalized):
                return strategy
        return "time"
    return {"timeofday": "time", "meanreversion": "meanrev", "meanrev": "meanrev",
            "emacross": "ema"}.get(value, value)


LIVE_WRAP_HOURS = int(os.getenv("LIVE_WRAP_HOURS", "6"))
ROW_MODELS = {"TOD": "time", "TRND": "trend", "TRREV": "reversal", "PBACK": "pullback",
              "BRKRT": "breakout", "PULSE": "pulse"}


def parse_pasted(text: str, known: dict, payouts: dict, limit: int = 100, live: bool = False,
                 broker: str = "quotex") -> list[Signal]:
    """live=False: times are read as past-or-today (for checking).
    live=True: times are upcoming; a time that already passed stays 'passed' unless the list wraps
    past midnight (next occurrence within LIVE_WRAP_HOURS)."""
    now_d = feed_to_display(now_feed())
    strategy = _parse_strategy(text)
    out = []
    normalized_text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("–", "-")
    for line in normalized_text.splitlines():
        tm = TIME_RE.search(line)
        if not tm:
            continue
        is_call, is_put = bool(CALL_RE.search(line)), bool(PUT_RE.search(line))
        if is_call == is_put:       # neither or ambiguous
            continue
        rest = re.sub(r"[^a-z0-9]", "", (line[:tm.start()] + line[tm.end():]).lower())
        sym = next((s for norm, s in known.items() if norm in rest), None)
        if not sym:
            compact = re.sub(r"[^a-z0-9]", "", line.lower())
            otc = "otc" in compact
            tokens = re.findall(r"[a-z]{3,6}", compact)
            if len(tokens) >= 2:
                pair_norm = "".join(tokens[:2]) + ("otc" if otc else "")
                sym = next((s for norm, s in known.items() if norm == pair_norm or norm.startswith(pair_norm)), None)
        if not sym:
            continue
        entry = now_d.replace(hour=int(tm.group(1)), minute=int(tm.group(2)), second=0, microsecond=0)
        if live:
            if entry < now_d - timedelta(seconds=30) and (entry + timedelta(days=1)) - now_d <= timedelta(hours=LIVE_WRAP_HOURS):
                entry += timedelta(days=1)
        elif entry - now_d > timedelta(hours=12):
            entry -= timedelta(days=1)
        row_model = next((model for code, model in ROW_MODELS.items()
                          if re.search(rf"\b{code}\b", line, re.I)), None)
        row_payout = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*%", line)
        payout = float(row_payout.group(1)) if row_payout else payouts.get(sym, DEFAULT_PAYOUT)
        out.append(Signal(sym, display_to_feed(entry).isoformat(), "CALL" if is_call else "PUT",
                          payout=payout, name=_mk_cache.get(broker, {}).get("names", {}).get(sym, ""),
                          broker=broker, strategy=row_model or strategy))
        if len(out) >= limit:
            break
    return out


def chunks(text: str, size: int = 3900):
    buf = ""
    for line in text.split("\n"):
        if len(buf) + len(line) + 1 > size:
            yield buf
            buf = ""
        buf += line + "\n"
    if buf.strip():
        yield buf
