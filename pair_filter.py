"""Blocks pairs that lose money on the signals actually sent, and retests them silently.

Every live result is stored per signal. A pair is blocked while its last WINDOW results (at least
MIN_RESULTS) lose money after payout with a 2x MTG. While blocked, its signals are not posted but
are still scored ("shadow"), so it is unblocked by itself once the results recover.
"""

import json
import os
from datetime import datetime, timedelta

import signals
import storage

DB = storage.file_path("PAIR_STATS_DB", "pair_stats.json")
ENABLED = os.getenv("LIVE_PAIR_FILTER", "1") != "0"
MIN_RESULTS = int(os.getenv("PAIR_MIN_RESULTS", "30"))
WINDOW = int(os.getenv("PAIR_WINDOW", "100"))
KEEP_DAYS = int(os.getenv("PAIR_KEEP_DAYS", "30"))


def _load() -> dict:
    try:
        with open(DB) as handle:
            return json.load(handle)
    except Exception:
        return {"results": {}, "shadow": []}


def _save(db: dict) -> None:
    data = json.dumps(db)
    with open(DB + ".tmp", "w") as handle:
        handle.write(data)
    os.replace(DB + ".tmp", DB)


def _key(it: dict) -> str:
    return f"{it.get('broker', 'quotex')}|{it['pair']}|{it['entry']}|{str(it['side']).upper()}"


def record(it: dict, code: str, mode: str) -> None:
    """Store one scored signal. Only WIN / WIN1 / LOSS count; the same signal is stored once."""
    if code not in ("WIN", "WIN1", "LOSS"):
        return
    db = _load()
    old = (signals.now_feed() - timedelta(days=KEEP_DAYS)).isoformat()
    db["results"] = {k: v for k, v in db["results"].items() if v["entry"] >= old}
    db["results"][_key(it)] = {"broker": it.get("broker", "quotex"), "pair": it["pair"], "entry": it["entry"],
                               "code": code, "mode": mode, "payout": float(it.get("payout") or 80)}
    _save(db)


def summary(rows: list) -> tuple[int, float, float]:
    """(results, win rate with MTG, average profit per signal in base stakes)."""
    if not rows:
        return 0, 0.0, 0.0
    total = 0.0
    for r in rows:
        p = r["payout"] / 100
        total += p if r["code"] == "WIN" else 2 * p - 1 if r["code"] == "WIN1" else -3
    return len(rows), sum(r["code"] != "LOSS" for r in rows) / len(rows), total / len(rows)


def _recent(broker: str, pair: str, db: dict) -> list:
    rows = [r for r in db["results"].values() if r["broker"] == broker and r["pair"] == pair]
    return sorted(rows, key=lambda r: r["entry"])[-WINDOW:]


def blocked(broker: str, pair: str, db: dict | None = None) -> bool:
    if not ENABLED:
        return False
    n, _, profit = summary(_recent(broker, pair, db or _load()))
    return n >= MIN_RESULTS and profit < 0


def add_shadow(it: dict, mode: str) -> None:
    """Remember a signal that was held back, to score it later."""
    db = _load()
    if not any(_key(x) == _key(it) for x in db["shadow"]):
        db["shadow"].append({**{k: it.get(k) for k in ("pair", "entry", "side", "broker", "payout")}, "mode": mode})
        _save(db)


async def score_shadows(session) -> None:
    now = signals.now_feed()
    due = [x for x in _load()["shadow"] if now - datetime.fromisoformat(x["entry"]) > timedelta(minutes=3)]
    if not due:
        return
    objs = [signals.Signal(x["pair"], x["entry"], x["side"], broker=x.get("broker") or "quotex",
                           payout=float(x.get("payout") or 80)) for x in due]
    await signals.check_signals(session, objs)
    finished = set()
    for x, sg in zip(due, objs):
        if sg.result in ("WIN", "WIN1", "LOSS"):
            record(x, sg.result, x["mode"])
            finished.add(_key(x))
        elif sg.result != "PENDING" and now - datetime.fromisoformat(x["entry"]) > timedelta(minutes=10):
            finished.add(_key(x))                              # doji or no data: nothing to learn
        elif now - datetime.fromisoformat(x["entry"]) > timedelta(hours=2):
            finished.add(_key(x))
    db = _load()
    db["shadow"] = [x for x in db["shadow"] if _key(x) not in finished]
    _save(db)


def report() -> str:
    """Which pairs, scan modes and hours are losing."""
    db = _load()
    rows = list(db["results"].values())
    if not rows:
        return "📉 PAIR STATS\nNo live results recorded yet."

    def table(title, key):
        groups: dict = {}
        for r in rows:
            groups.setdefault(key(r), []).append(r)
        ranked = sorted(((summary(v), k) for k, v in groups.items() if len(v) >= 5), key=lambda x: x[0][2])[:8]
        return [f"\n{title} (worst first, 5+ results)"] + [
            f"{name}: {n} · {rate * 100:.0f}% MTG · {profit:+.2f} per signal" for (n, rate, profit), name in ranked]

    n, rate, profit = summary(rows)
    pairs = {(r["broker"], r["pair"]) for r in rows}
    held = sorted(p for b, p in pairs if blocked(b, p, db))
    return "\n".join([f"📉 PAIR STATS · last {KEEP_DAYS} days",
                      f"All: {n} · {rate * 100:.0f}% MTG · {profit:+.2f} per signal",
                      f"Blocked now: {', '.join(held) if held else 'none'}",
                      *table("Pairs", lambda r: r["pair"]), *table("Scan modes", lambda r: r["mode"]),
                      *table("Hours", lambda r: f"{r['entry'][11:13]}:00")])[:4000]
