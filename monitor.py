"""Read-only performance summaries using recorded signal outcomes."""
from datetime import datetime, timedelta

import live
import pnl
import signals

RESULTS = {"WIN", "WIN1", "LOSS", "DOJI", "TIE", "LOSS_TIE"}


def records(days: int) -> list[dict]:
    today = signals.feed_to_display(signals.now_feed()).date()
    first = today - timedelta(days=days - 1)
    rows = {}
    known = set()

    def add(item, created=None, generated=False):
        if item.get("result") not in RESULTS or item.get("ignored"):
            return
        try:
            entry = datetime.fromisoformat(item["entry"])
            if not first <= signals.feed_to_display(entry).date() <= today:
                return
            broker = item.get("broker") or "quotex"
            if broker not in ("quotex", "pocket_option"):
                return
            key = (broker, item["pair"], entry.isoformat(), item["side"])
            strategy = item.get("strategy") or "unknown"
            payout = item.get("payout")
            payout = float(payout) if payout is not None else None
            forward = bool(generated and created and datetime.fromisoformat(created) < entry)
        except (KeyError, TypeError, ValueError):
            return
        full_key = (*key, strategy)
        if strategy == "unknown" and key in known:
            return
        if strategy != "unknown" and (*key, "unknown") in rows:
            old = rows.pop((*key, "unknown"))
            old["strategy"] = strategy
            rows[full_key] = old
        if full_key in rows:
            old = rows[full_key]
            old["forward"] |= forward
            return
        rows[full_key] = dict(broker=broker, pair=key[1], entry=key[2], side=key[3],
                              strategy=strategy, payout=payout, result=item["result"], forward=forward)
        known.add(key)

    db = signals._db()
    for uid in db:
        try:
            chat = signals._chat(db, int(uid))
        except (ValueError, TypeError):
            continue
        for group in chat.get("lists", []):
            for item in group.get("signals", []):
                add(item, group.get("created"), group.get("origin") == "bot_generated")
    for session in live._load().values():
        if isinstance(session, dict):
            for item in session.get("items", []):
                if item.get("status") == "sent":
                    add(item, session.get("created"))
    for ledger in pnl._load().values():
        if isinstance(ledger, dict):
            for group in ledger.get("lists", {}).values():
                for item in group.get("signals", []):
                    add(item)
    return sorted(rows.values(), key=lambda r: r["entry"])


def summarize(rows: list[dict], multiplier: float = 2.0) -> dict:
    direct = mtg = losses = doji = mtg_doji = priced = forward_n = forward_w = 0
    balance = peak = drawdown = 0.0
    for row in rows:
        result = row["result"]
        direct += result == "WIN"
        mtg += result == "WIN1"
        losses += result == "LOSS"
        doji += result in ("DOJI", "TIE")
        mtg_doji += result == "LOSS_TIE"
        if row["forward"] and result not in ("DOJI", "TIE"):
            forward_n += 1
            forward_w += result in ("WIN", "WIN1")
        p = row["payout"]
        if p is None or not 0 < p < 10000:
            continue
        p /= 100
        net = {"WIN": p, "WIN1": -1 + multiplier * p, "LOSS": -(1 + multiplier),
               "DOJI": 0, "TIE": 0, "LOSS_TIE": -1}[result]
        priced += 1
        balance += net
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
    decided = direct + mtg + losses + mtg_doji
    return dict(direct=direct, mtg=mtg, losses=losses, doji=doji, mtg_doji=mtg_doji,
                decided=decided, forward_n=forward_n, forward_w=forward_w,
                priced=priced, net=balance, drawdown=drawdown)


def rate(wins, total):
    return f"{100 * wins / total:.1f}%" if total else "n/a"


def describe(s: dict) -> list[str]:
    return [
        f"Settled decisions: {s['decided']} · Win rate: {rate(s['direct'] + s['mtg'], s['decided'])}",
        f"Direct wins {s['direct']} · MTG wins {s['mtg']} · Losses {s['losses']}",
        f"Entry doji refunds {s['doji']} · MTG dojis {s['mtg_doji']} (entry lost)",
        f"Modeled PNL {s['net']:+.2f} units · Max drawdown {s['drawdown']:.2f} units",
        f"Priced results {s['priced']} · Pre-entry generated signals {s['forward_n']} "
        f"· Recorded win rate {rate(s['forward_w'], s['forward_n'])}",
    ]
