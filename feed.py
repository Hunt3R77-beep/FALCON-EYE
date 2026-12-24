"""Feed client + candle parsing + indicators (no Telegram code here)."""

import asyncio
import logging
import os

import pandas as pd

log = logging.getLogger("feed")

BASE = os.getenv("API_BASE", "https://qxcandledata.mughalapi.online/api/v1")
PO_BASE = os.getenv("PO_API_BASE", "https://mughalpoapinew.up.railway.app/api/v1")
MAX_PARALLEL = int(os.getenv("MAX_PARALLEL", "6"))   # docs advise 5-8
CANDLES_PER_REQUEST = int(os.getenv("CANDLES_PER_REQUEST", "60"))
FEED_UTC_OFFSET = float(os.getenv("FEED_UTC_OFFSET", "6"))   # API default timezone is UTC+6
EPOCH_IS_UTC = os.getenv("EPOCH_IS_UTC", "true").lower() == "true"
RSI_PERIOD = 14
FAST_EMA, SLOW_EMA = 9, 21
RSI_OVERSOLD = float(os.getenv("RSI_OVERSOLD", "30"))
RSI_OVERBOUGHT = float(os.getenv("RSI_OVERBOUGHT", "70"))
STALE_SECONDS = 180

_sem = asyncio.Semaphore(MAX_PARALLEL)

TIME_KEYS = ("time", "t", "timestamp", "time_utc", "datetime", "date", "open_time", "candle_time")
OPEN_KEYS = ("open", "o")
CLOSE_KEYS = ("close", "c")
HIGH_KEYS = ("high", "h")
LOW_KEYS = ("low", "l")
COLOR_KEYS = ("color", "colour", "candle_color", "direction", "dir")


# ---------- HTTP ----------
async def _request(session, path, params, timeout, as_text, base=None):
    import aiohttp

    last_err = None
    for attempt in range(3):
        try:
            async with _sem:
                async with session.get(
                    f"{base or BASE}{path}", params=params,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as r:
                    r.raise_for_status()
                    if as_text:
                        return await r.text()
                    payload = await r.json(content_type=None)
            if isinstance(payload, dict) and payload.get("success") is False:
                raise RuntimeError(f"API error: {str(payload)[:200]}")
            return payload
        except Exception as e:
            last_err = e
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{path} failed: {last_err}")


async def api_get(session, path: str, timeout: int = 15, *, broker: str = "quotex", **params) -> dict:
    base = PO_BASE if broker == "pocket_option" else BASE
    return await _request(session, path, params, timeout, False, base)


async def api_get_text(session, path: str, timeout: int = 90, *, broker: str = "quotex", **params) -> str:
    base = PO_BASE if broker == "pocket_option" else BASE
    return await _request(session, path, params, timeout, True, base)


async def get_all_markets(session, broker: str = "quotex") -> dict[str, dict]:
    m = await api_get(session, "/markets", broker=broker)
    return {x["symbol"]: x for x in m.get("data", [])}


async def get_open_markets(session, broker: str = "quotex") -> dict[str, dict]:
    return {s: x for s, x in (await get_all_markets(session, broker)).items() if x.get("open")}


async def feed_healthy(session) -> tuple[bool, str]:
    s = await api_get(session, "/status")
    worker = s.get("worker", {})
    if worker.get("socket") != "HEALTHY":
        return False, f"socket={worker.get('socket')}"
    try:
        age = (pd.to_datetime(s.get("server_time")) - pd.to_datetime(worker.get("last_candle_at"))).total_seconds()
        if age > STALE_SECONDS:
            return False, f"last candle {age:.0f}s old"
    except Exception:
        pass
    return True, "ok"


async def get_close_series(session, pair: str, broker: str = "quotex") -> pd.Series | None:
    payload = await api_get(session, "/candles", pair=pair, count=CANDLES_PER_REQUEST, broker=broker)
    return parse_close_series(payload)


# ---------- Parsing (defensive: field names are unverified) ----------
def _find_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in ("data", "candles", "result"):
            v = payload.get(k)
            if isinstance(v, list):
                return v
            if isinstance(v, dict):
                inner = _find_list(v)
                if inner:
                    return inner
    return None


def normalize_df(df: pd.DataFrame | None, broker: str = "quotex") -> pd.DataFrame | None:
    """-> DataFrame indexed by naive candle time (in FEED timezone) with open, close, dir.
    dir: +1 green/up, -1 red/down, 0 doji/unknown. Returns None if no usable time column."""
    if df is None or df.empty:
        return None
    df = df.copy()
    df.columns = [str(c).lower().strip() for c in df.columns]
    tcol = next((k for k in TIME_KEYS if k in df.columns), None)
    if tcol is None:
        return None
    raw = df[tcol]
    if pd.api.types.is_numeric_dtype(raw):
        unit = "ms" if raw.dropna().iloc[0] > 1e12 else "s"
        idx = pd.to_datetime(raw, unit=unit, errors="coerce")
        if EPOCH_IS_UTC:
            idx = idx + pd.Timedelta(hours=6 if broker == "pocket_option" else FEED_UTC_OFFSET)
    else:
        idx = pd.to_datetime(raw, errors="coerce")
        if getattr(idx.dt, "tz", None) is not None:
            offset = 6 if broker == "pocket_option" else FEED_UTC_OFFSET
            idx = idx.dt.tz_convert("UTC").dt.tz_localize(None) + pd.Timedelta(hours=offset)
    df["_t"] = idx
    df = df[df["_t"].notna()].sort_values("_t").drop_duplicates("_t")
    if df.empty:
        return None
    df.index = pd.DatetimeIndex(df["_t"])

    ocol = next((k for k in OPEN_KEYS if k in df.columns), None)
    ccol = next((k for k in CLOSE_KEYS if k in df.columns), None)
    hcol = next((k for k in HIGH_KEYS if k in df.columns), None)
    lcol = next((k for k in LOW_KEYS if k in df.columns), None)
    kcol = next((k for k in COLOR_KEYS if k in df.columns), None)
    o = pd.to_numeric(df[ocol], errors="coerce") if ocol else pd.Series(float("nan"), index=df.index)
    c = pd.to_numeric(df[ccol], errors="coerce") if ccol else pd.Series(float("nan"), index=df.index)
    h = pd.to_numeric(df[hcol], errors="coerce") if hcol else pd.concat([o, c], axis=1).max(axis=1)
    l = pd.to_numeric(df[lcol], errors="coerce") if lcol else pd.concat([o, c], axis=1).min(axis=1)
    if ocol and ccol:
        d = (c > o).astype(int) - (c < o).astype(int)
    elif kcol:
        def m(v):
            v = str(v).lower()
            if any(k in v for k in ("green", "up", "call", "bull")) or v in ("1", "+1"):
                return 1
            if any(k in v for k in ("red", "down", "put", "bear")) or v == "-1":
                return -1
            return 0
        d = df[kcol].map(m)
    else:
        d = pd.Series(0, index=df.index)
    pcol = next((k for k in ("payout", "payout_percent", "payout_pct", "payout%") if k in df.columns), None)
    pay = pd.to_numeric(df[pcol], errors="coerce") if pcol else pd.Series(float("nan"), index=df.index)
    if pay.notna().any() and pay.median() <= 1.5:      # 0.85 -> 85
        pay = pay * 100
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                         "dir": d.astype(int), "payout": pay}, index=df.index)


def parse_candles(payload, broker: str = "quotex") -> pd.DataFrame | None:
    rows = _find_list(payload)
    if not rows or not isinstance(rows[0], dict):
        return None
    return normalize_df(pd.DataFrame(rows), broker)


def parse_close_series(payload) -> pd.Series | None:
    df = parse_candles(payload)
    if df is not None and df["close"].notna().any():
        close = df["close"].dropna()
    else:  # legacy fallback: no time column, trust order
        rows = _find_list(payload)
        if not rows or not isinstance(rows[0], dict):
            return None
        tmp = pd.DataFrame(rows)
        tmp.columns = [str(c).lower() for c in tmp.columns]
        ccol = next((k for k in CLOSE_KEYS if k in tmp.columns), None)
        if ccol is None:
            return None
        close = pd.to_numeric(tmp[ccol], errors="coerce").dropna()
    return close if len(close) >= SLOW_EMA + 5 else None


# ---------- Indicators ----------
def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-12)
    return 100 - (100 / (1 + rs))


def analyze(close: pd.Series) -> list[tuple[str, str, object]]:
    """/candles returns CLOSED candles, so iloc[-1] is the latest closed one."""
    r = rsi(close)
    fast = close.ewm(span=FAST_EMA, adjust=False).mean()
    slow = close.ewm(span=SLOW_EMA, adjust=False).mean()
    t = close.index[-1]
    price = float(close.iloc[-1])
    out = []
    now_r, prev_r = float(r.iloc[-1]), float(r.iloc[-2])
    if now_r <= RSI_OVERSOLD < prev_r:
        out.append(("rsi_low", f"RSI {now_r:.1f} entered oversold (watch for upside) @ {price:.5f}", t))
    elif now_r >= RSI_OVERBOUGHT > prev_r:
        out.append(("rsi_high", f"RSI {now_r:.1f} entered overbought (watch for downside) @ {price:.5f}", t))
    if fast.iloc[-2] <= slow.iloc[-2] and fast.iloc[-1] > slow.iloc[-1]:
        out.append(("ema_up", f"EMA{FAST_EMA} crossed above EMA{SLOW_EMA} @ {price:.5f}", t))
    if fast.iloc[-2] >= slow.iloc[-2] and fast.iloc[-1] < slow.iloc[-1]:
        out.append(("ema_down", f"EMA{FAST_EMA} crossed below EMA{SLOW_EMA} @ {price:.5f}", t))
    return out
