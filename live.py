"""Live broadcasting: signals posted time by time to a connected channel (no Telegram code here)."""

import json
import html
import os
import re
from datetime import datetime, timedelta

import signals
import storage
import run_stats

LIVE_DB = storage.file_path("LIVE_DB", "live_db.json")
LEAD_SECONDS = int(os.getenv("LIVE_LEAD_SECONDS", "60"))   # post this long BEFORE the entry candle opens
LATE_GRACE = int(os.getenv("LIVE_LATE_GRACE", "15"))       # missed post time: still send if entry is >= this far away
KEEP_DAYS = 7
OWNER = os.getenv("OWNER_HANDLE", "@FALCONTRAD3R")
BREAK_AFTER_LOSSES = int(os.getenv("LIVE_BREAK_AFTER_LOSSES", "2"))   # back-to-back losses that start a break
BREAK_MINUTES = int(os.getenv("LIVE_BREAK_MINUTES", "15"))
PAIR_LOCK_MINUTES = int(os.getenv("LIVE_PAIR_LOCK_MINUTES", "30"))    # a losing pair is skipped this long
RESULT_RETRIES = int(os.getenv("LIVE_RESULT_RETRIES", "8"))          # re-checks while the feed catches up
RESULT_RETRY_SECONDS = int(os.getenv("LIVE_RESULT_RETRY_SECONDS", "15"))
SESSION_START_STICKER = os.getenv("LIVE_SESSION_START_STICKER", "").strip()
SESSION_CLOSE_STICKER = os.getenv("LIVE_SESSION_CLOSE_STICKER", "").strip()
LIVE_STICKERS = {
    "call": os.getenv("LIVE_STICKER_CALL", "").strip(),
    "call_mtg": os.getenv("LIVE_STICKER_CALL_MTG", "").strip(),
    "put": os.getenv("LIVE_STICKER_PUT", "").strip(),
    "put_mtg": os.getenv("LIVE_STICKER_PUT_MTG", "").strip(),
    "tie": os.getenv("LIVE_STICKER_TIE", "").strip(),
    "direct_win": os.getenv("LIVE_STICKER_DIRECT_WIN", "").strip(),
    "mtg_win": os.getenv("LIVE_STICKER_MTG_WIN", "").strip(),
    "lose": os.getenv("LIVE_STICKER_LOSE", "").strip(),
    "wait_next": os.getenv("LIVE_STICKER_WAIT_NEXT", "").strip(),
}


def _load() -> dict:
    try:
        return json.load(open(LIVE_DB))
    except Exception:
        return {}


def _save(db: dict) -> None:
    data = json.dumps(db)                     # fails here, before the file is touched
    tmp = f"{LIVE_DB}.tmp"
    with open(tmp, "w") as handle:
        handle.write(data)
    os.replace(tmp, LIVE_DB)                  # never leaves a half-written database


def create_session(user_id: int, channel_id: int, channel_title: str, sigs: list, meta: dict | None = None) -> int:
    db = _load()
    now = signals.now_feed()
    for k in [k for k, v in db.items() if k != "_next" and
              datetime.fromisoformat(v["created"]) < now - timedelta(days=KEEP_DAYS)]:
        del db[k]                                              # tidy old sessions
    sid = db.get("_next", 1)
    db["_next"] = sid + 1
    items = []
    for s in sorted(sigs, key=lambda x: x.entry):
        entry = datetime.fromisoformat(s.entry)
        items.append({"pair": s.pair, "name": s.name or s.pair, "side": s.side, "entry": s.entry,
                      "broker": getattr(s, "broker", "quotex"), "payout": s.payout,
                      "strategy": getattr(s, "strategy", None), "ta_votes": getattr(s, "ta_votes", 0),
                      "model_score": getattr(s, "model_score", 0.0),
                      "post_at": (entry - timedelta(seconds=LEAD_SECONDS)).isoformat(), "status": "pending",
                      "result": None})
    db[str(sid)] = {"id": sid, "user_id": user_id, "channel_id": channel_id,
                    "channel_title": channel_title, "created": now.isoformat(), "items": items, "meta": meta or {},
                    "report_sent": False}
    _save(db)
    return sid


def get(sid: int) -> dict | None:
    return _load().get(str(sid))


def item(sid: int, idx: int) -> dict | None:
    sess = get(sid)
    return sess["items"][idx] if sess and 0 <= idx < len(sess["items"]) else None


def set_status(sid: int, idx: int, status: str) -> None:
    db = _load()
    db[str(sid)]["items"][idx]["status"] = status
    _save(db)


def update_item(sid: int, idx: int, **fields) -> None:
    db = _load()
    db[str(sid)]["items"][idx].update(fields)
    _save(db)


def update_session_meta(sid: int, **fields) -> None:
    db = _load()
    if str(sid) in db:
        db[str(sid)].setdefault("meta", {}).update(fields)
        _save(db)


def break_until(meta: dict, now: datetime | None = None) -> datetime | None:
    """End time of the running break, or None when scanning is allowed."""
    until = meta.get("break_until")
    if not until:
        return None
    until = datetime.fromisoformat(until)
    return until if (now or signals.now_feed()) < until else None


def locked_pairs(meta: dict, now: datetime | None = None) -> set:
    """Pairs still locked after a loss. Expired locks simply stop counting."""
    now = now or signals.now_feed()
    return {pair for pair, until in (meta.get("pair_locks") or {}).items()
            if now < datetime.fromisoformat(until)}


def register_result(sid: int, idx: int, code: str, now: datetime | None = None) -> None:
    """Apply the loss rules to an auto session: lock the losing pair, break after back-to-back losses."""
    db = _load()
    sess = db.get(str(sid))
    if not sess or not (sess.get("meta") or {}).get("auto_session"):
        return
    meta, it = sess["meta"], sess["items"][idx]
    if code in ("WIN", "WIN1", "DOJI", "TIE", "LOSS_TIE"):
        meta["loss_streak"] = 0
    elif code == "LOSS" and not is_ignored(it):          # ignored signals and NO DATA change nothing
        now = now or signals.now_feed()
        meta.setdefault("pair_locks", {})[it["pair"]] = (now + timedelta(minutes=PAIR_LOCK_MINUTES)).isoformat()
        meta["loss_streak"] = meta.get("loss_streak", 0) + 1
        on_break = meta["loss_streak"] >= BREAK_AFTER_LOSSES
        if on_break:
            meta["break_until"] = (now + timedelta(minutes=BREAK_MINUTES)).isoformat()
            meta["loss_streak"] = 0                      # count afresh after the break
        for queued in sess["items"]:                     # drop anything waiting that is now blocked
            if queued["status"] == "pending" and (on_break or queued["pair"] == it["pair"]):
                queued["status"] = "cancelled"
    _save(db)


def append_signals(sid: int, sigs: list) -> list[int]:
    db = _load()
    sess = db.get(str(sid))
    if not sess or sess.get("report_sent") or (sess.get("meta") or {}).get("stopped"):
        return []
    meta = sess.get("meta") or {}
    if break_until(meta):
        return []
    locked = locked_pairs(meta)
    items, indexes = sess["items"], []
    for s in sigs:
        if s.pair in locked:
            continue
        if any(i["entry"] == s.entry and i["pair"] == s.pair for i in items):
            continue
        indexes.append(len(items))
        items.append(dict(pair=s.pair, name=s.name or s.pair, side=s.side, entry=s.entry,
                          broker=s.broker, payout=s.payout, strategy=s.strategy,
                          ta_votes=s.ta_votes, model_score=s.model_score,
                          filter_rate=getattr(s, "filter_rate", 0.0),
                          post_at=(datetime.fromisoformat(s.entry) - timedelta(seconds=LEAD_SECONDS)).isoformat(),
                          status="pending", result=None))
    _save(db)
    return indexes


def is_ignored(it: dict) -> bool:
    return bool(it.get("ignored", False))


def pending_count(sid: int) -> int:
    sess = get(sid)
    return sum(i["status"] == "pending" for i in sess["items"]) if sess else 0


def counts(sid: int) -> dict:
    sess = get(sid) or {"items": []}
    out = {"sent": 0, "missed": 0, "failed": 0, "cancelled": 0, "pending": 0}
    for i in sess["items"]:
        out[i["status"]] += 1
    return out


def active_sessions(user_id: int | None = None) -> list[dict]:
    return [v for k, v in _load().items() if k != "_next" and (user_id is None or v["user_id"] == user_id)
            and v.get("report_sent", True) is False]


def pending_items() -> list[tuple[int, int]]:
    return [(v["id"], idx) for v in active_sessions() for idx, i in enumerate(v["items"]) if i["status"] == "pending"]


def unresolved_items() -> list[tuple[int, int]]:
    """Posted signals whose result has not been recorded yet (used to resume after a restart)."""
    return [(v["id"], idx) for v in active_sessions() for idx, i in enumerate(v["items"])
            if i["status"] == "sent" and not i.get("result")]


def set_result(sid: int, idx: int, code: str) -> None:
    db = _load()
    db[str(sid)]["items"][idx]["result"] = code
    _save(db)


def set_report_sent(sid: int) -> None:
    db = _load()
    db[str(sid)]["report_sent"] = True
    _save(db)


def session_complete(sid: int) -> bool:
    sess = get(sid)
    if not sess:
        return False
    return all(i["status"] in ("missed", "failed", "cancelled") or (i["status"] == "sent" and i.get("result"))
               for i in sess["items"])


def result_delay(it: dict, now: datetime) -> float:
    """Seconds until the entry candle has closed and the feed has had time to publish it."""
    due = datetime.fromisoformat(it["entry"]) + timedelta(seconds=60 + signals.SETTLE_SECONDS + 2)
    return max(0.0, (due - now).total_seconds())


def cancel(sid: int) -> list[int]:
    """Cancel every pending signal; returns the indexes that were cancelled."""
    db = _load()
    idxs = []
    for idx, i in enumerate(db.get(str(sid), {}).get("items", [])):
        if i["status"] == "pending":
            i["status"] = "cancelled"
            idxs.append(idx)
    _save(db)
    return idxs


def classify_entry(entry_iso: str, now: datetime) -> str:
    """'ok' = can still be posted in time; 'missed' = entry is (almost) here or gone."""
    return "ok" if datetime.fromisoformat(entry_iso) - now >= timedelta(seconds=LATE_GRACE) else "missed"


def delay_for(it: dict, now: datetime) -> float:
    return max(0.0, (datetime.fromisoformat(it["post_at"]) - now).total_seconds())


def parse_header_meta(text: str) -> dict:
    """Pull the window, confidence and held-out lines out of a pasted Future Signals message."""
    meta = {}
    m = re.search(r"[⏱⏰]\ufe0f?\s*(\d{1,2}:\d{2})\s*[-–—]\s*(\d{1,2}:\d{2})", text)
    if m:
        meta["window"] = f"{m.group(1)} - {m.group(2)}"
    m = re.search(r"CONFIDENCE:\s*(\d{2,3})\s*%", text, re.I)
    if m:
        meta["conf"] = int(m.group(1))
    stats = [ln.strip() for ln in text.splitlines()
             if "held-out" in ln.lower() or ln.strip().startswith("📊")]
    if stats:
        meta["stats"] = stats[:3]
    return meta


def tally(sess: dict) -> dict:
    settled = [i for i in sess["items"] if i["status"] == "sent" and i.get("result")]
    avoided = [i for i in settled if is_ignored(i) and i["result"] == "LOSS"]
    res = [i["result"] for i in settled if i not in avoided]
    wins = res.count("WIN") + res.count("WIN1") + res.count("DOJI") + res.count("TIE") + res.count("LOSS_TIE")
    losses = res.count("LOSS")
    return {"done": len(settled), "total": sum(i["status"] == "sent" for i in sess["items"]), "avoids": len(avoided),
            "wins": wins, "losses": losses, "direct": res.count("WIN"), "mtg": res.count("WIN1") + res.count("LOSS_TIE"),
            "ties": res.count("TIE") + res.count("DOJI") + res.count("LOSS_TIE"), "nodata": res.count("NO DATA"),
            "skipped": sum(i["status"] in ("missed", "failed", "cancelled") for i in sess["items"])}


def _rate(num: int, den: int) -> str:
    return f"{num / den * 100:.1f}%" if den else "n/a"


def session_run_lines(sess):
    items = sorted((i for i in sess["items"] if i["status"] == "sent" and
                    not (is_ignored(i) and i.get("result") == "LOSS")),
                   key=lambda i: datetime.fromisoformat(i["entry"]))
    return run_stats.lines(i.get("result") for i in items)


RESULT_LABEL = {"WIN": "✅ DIRECT WIN", "WIN1": "✅ MTG WIN · STEP 1", "LOSS": "❌ LOSS · BOTH STEPS",
                "LOSS_TIE": "💢✅ MTG DOJI WIN", "TIE": "💢✅ DOJI WIN",
                "DOJI": "💢✅ DOJI WIN · NO MARTINGALE",
                "NO DATA": "❓ RESULT UNAVAILABLE"}


def _broker_name(it: dict) -> str:
    return "POCKET OPTION" if it.get("broker") == "pocket_option" else "QUOTEX"


def _side_details(side: str) -> tuple[str, str, str]:
    if side.upper() == "PUT":
        return "🔴", "⬇️ SELL", "PUT"
    return "🟢", "⬆️ BUY", "CALL"


def _price(value) -> str:
    try:
        return f"{float(value):.6f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "—"


def client_lines(sess: dict | None) -> list[str]:
    """The session owner's Telegram @username, as one message line (none if they have no username)."""
    try:
        import accounts
        username = (accounts.get((sess or {}).get("user_id")) or {}).get("username")
    except Exception:
        return []
    return [f"👤 @{str(username).lstrip('@')}"] if username else []


def format_result(it: dict, sess: dict, mm_lines: list[str] | None = None) -> str:
    t = tally(sess)
    entry = signals.feed_to_display(datetime.fromisoformat(it["entry"]))
    result = it.get("result", "NO DATA")
    is_mtg = result in ("WIN1", "LOSS", "LOSS_TIE")
    # an MTG result is headlined with the direction the MTG trade was actually taken in
    changed = bool(is_mtg and it.get("mtg_side") and it["mtg_side"] != str(it["side"]).upper())
    icon, action, side = _side_details(it["mtg_side"] if changed else it["side"])
    close_entry = entry + timedelta(minutes=2 if is_mtg else 1)
    title = "🏆 FALCON EYE RESULT"
    sub = "💰 MTG WIN · STEP 1" if result == "WIN1" else RESULT_LABEL.get(result, "❓ RESULT UNAVAILABLE")
    if is_ignored(it):
        sub = (sub + " · AVOID ⚠️") if result in ("WIN", "WIN1", "DOJI", "TIE", "LOSS_TIE") else "⚠️ AVOID · " + sub
    lines = [title, f"╔════════════════════════════╗", f"║  {icon}  {side}  {action}  ║",
             f"╚════════════════════════════╝", sub, signals.LINE,
             f"ASSET    {it['name'].upper()}", f"SIDE     {side} / {action}",
             f"TIME     {entry.strftime('%I:%M %p')} → {close_entry.strftime('%I:%M %p')}",
             f"ZONE     {signals.tz_label()}"]
    if changed:
        first_icon, first_action, first_side = _side_details(it["side"])
        at = next(i for i, line in enumerate(lines) if line.startswith("SIDE "))
        lines[at:at + 1] = [f"ENTRY    {first_side} / {first_action} ❌",
                            f"MTG 1    {side} / {action} {'✅' if result == 'WIN1' else '❌' if result == 'LOSS' else '➖'}"
                            "  🔄 direction changed"]
    if it.get("price_open") is not None or it.get("price_close") is not None:
        lines.append(f"PRICE    {_price(it.get('price_open'))} → {_price(it.get('price_close'))}")
    lines += [f"BROKER   {_broker_name(it)}", f"PAYOUT   {float(it.get('payout') or 0):.0f}%",
              signals.LINE, f"📊 SESSION  {t['done']} settled · {t['wins']} wins · {t['losses']} losses · {t['avoids']} avoid",
              f"🎯 WIN RATE  {_rate(t['wins'], t['wins'] + t['losses'])}", *session_run_lines(sess)]
    if mm_lines:
        lines += [signals.LINE, "💰 FALCON MM · NEXT TRADE", *mm_lines]
    lines += [*client_lines(sess), f"🕊 {signals.BOT_NAME}"]
    return "\n".join(lines)


def partial_pair_name(item: dict) -> str:
    """Format the broker symbol compactly with its market type."""
    symbol = str(item.get("pair") or "").strip().upper()
    name = str(item.get("name") or "").strip().upper()
    otc = symbol.endswith("_OTC") or name.endswith("(OTC)")
    base = symbol.removesuffix("_OTC") if symbol else ""
    if not base:
        base = re.sub(r"\s*\((?:OTC|LIVE)\)$", "", name).strip()
    if "/" not in base:
        for quote in ("USDT", "USDC", "USD", "EUR", "GBP", "JPY", "CHF", "CAD",
                      "AUD", "NZD", "BTC", "ETH"):
            if base.endswith(quote) and base[:-len(quote)].isalnum():
                base = base[:-len(quote)] + "/" + quote
                break
    return f"{base} ({'OTC' if otc else 'LIVE'})"


def partial_tables(items: list) -> list[str]:
    """OTC and real-market tables, laid out like the future signal list report (HTML)."""
    models = {"time": "TOD", "trend": "TRND", "reversal": "TRREV", "pullback": "PBACK", "breakout": "BRKRT",
              "pulse": "PULSE", "advance": "ADV", "deep": "DEEP", "micro": "MICRO", "falcon": "FALCN", "autoheat": "HEAT"}
    out = []
    for title, otc in (("OTC MARKETS", True), ("REAL MARKETS", False)):
        group = [i for i in items if str(i.get("pair", "")).lower().endswith("_otc") == otc]
        if not group:
            continue
        table = [f"{'PAIR':<13} {'PAY%':>4} {'MOD':<4} {'TIME':>5} {'SIDE':<4} {'RES':<3}"]
        for i in group:
            tm = signals.feed_to_display(datetime.fromisoformat(i["entry"])).strftime("%H:%M")
            pair = str(i.get("name") or i.get("pair", "")).upper().replace(" (OTC)", " OTC")[:13]
            strategy = str(i.get("strategy") or "")
            model = models.get(strategy, strategy[:5].upper())
            result = i.get("result") or "PENDING"
            icon = "DOJI" if result in ("DOJI", "TIE", "LOSS_TIE") else signals.ICONS.get(result, "❓")
            payout = f"{float(i.get('payout') or 0):.0f}%"
            if is_ignored(i):
                payout, icon = "⚠️" + payout, icon + "⚠️"
            table.append(f"{pair:<13} {payout:>5} {model:<4} {tm:>5} "
                         f"{str(i['side']).upper():<4} {icon:<3}")
        out += [f"⚡ {title} ⚡", signals.LINE, "<pre>" + html.escape("\n".join(table)) + "</pre>",
                signals.LINE, signals.LINE]
    return out


def _table_report_parts(sess: dict, heading: str, size: int = 25) -> list[str]:
    """Session report in the future-list layout (HTML), at most `size` signals per message."""
    posted = sorted((i for i in sess["items"] if i["status"] == "sent"),
                    key=lambda i: datetime.fromisoformat(i["entry"]))
    if not posted:
        return ["No signals posted yet."]
    t = tally(sess)
    meta = sess.get("meta") or {}
    entries = [signals.feed_to_display(datetime.fromisoformat(i["entry"])) for i in posted]
    window = meta.get("window") or f"{entries[0]:%H:%M} - {entries[-1] + timedelta(minutes=1):%H:%M}"
    brokers = {i.get("broker", "quotex") for i in posted}
    broker = ("POCKET OPTION" if brokers == {"pocket_option"} else
              "QUOTEX" if brokers == {"quotex"} else "MIXED BROKERS")
    totals = f"Total: {t['total']}  |  Wins: {t['wins']}  |  Losses: {t['losses']}"
    for label, key in (("Avoid", "avoids"), ("Dojis", "ties"), ("No data", "nodata")):
        if t[key]:
            totals += f" | {label}: {t[key]}"
    pending = sum(not i.get("result") for i in posted)
    if pending:
        totals += f" | Pending: {pending}"
    header = [f"▬▬ {signals.BOT_NAME.upper()} {heading} ▬▬", f"BROKER: {broker}", signals.LINE,
              f"📅 - {entries[0]:%Y-%m-%d}", f"⏱ {window} {signals.tz_label()}",
              signals.LINE, totals, signals.LINE]
    footer = [f"🎯 Session accuracy: {_rate(t['wins'], t['wins'] + t['losses'])} ({t['wins']}W / {t['losses']}L)",
              *session_run_lines(sess), f"🕊 {signals.BOT_NAME}"]
    total = (len(posted) + size - 1) // size
    parts = []
    for part in range(total):
        content = [html.escape(x) for x in header] if part == 0 else []
        if total > 1:
            content.append(f"📊 PART {part + 1}/{total}")
        content += partial_tables(posted[part * size:(part + 1) * size])
        if part == total - 1:
            content += [html.escape(x) for x in footer]
        parts.append("\n".join(content))
    return parts


def format_partial_report_parts(sess: dict) -> list[str]:
    return _table_report_parts(sess, "PARTIAL REPORT")


def format_partial_report(sess: dict) -> str:
    return "\n\n".join(format_partial_report_parts(sess))


def format_report_parts(sess: dict) -> list[str]:
    return _table_report_parts(sess, "SESSION REPORT")


def format_report(sess: dict) -> str:
    return "\n\n".join(format_report_parts(sess))


def format_message(it: dict, sess: dict | None = None) -> str:
    """Readable live trade card with aligned labels and the selected broker."""
    meta = (sess or {}).get("meta") or {}
    entry = signals.feed_to_display(datetime.fromisoformat(it["entry"]))
    icon, action, side = _side_details(it["side"])
    if is_ignored(it):
        return "\n".join(["⚠️ AVOID SIGNAL", signals.LINE, f"ASSET    {it['name'].upper()}",
                          f"PAYOUT   {float(it.get('payout') or 0):.0f}%",
                          f"ENTRY    {entry.strftime('%I:%M %p')} ({signals.tz_label()})",
                          f"BROKER   {_broker_name(it)}", "Payout below 80%", signals.LINE, *client_lines(sess), f"🕊 {signals.BOT_NAME}"])
    lines = ["👑 FALCON EYE SIGNAL", f"╔════════════════════════════╗",
             f"║  {icon}  {side}  {action}  ║", f"╚════════════════════════════╝",
             ("📥 ENTER AT THE TIME BELOW · 1-STEP MTG" if it.get("advance_scan") or it.get("deep_scan") or it.get("micro_scan")
              or it.get("falcon_scan") or it.get("auto_heat_scan") else "📥 ENTER ON NEXT CANDLE · 1-STEP MTG"), signals.LINE,
             f"ASSET    {it['name'].upper()}", f"PAYOUT   {float(it.get('payout') or 0):.0f}%",
             f"ENTRY    {entry.strftime('%I:%M %p')} ({signals.tz_label()})",
             "EXPIRY   1 MIN · 60 SEC COUNTDOWN",
             f"BROKER   {_broker_name(it)}"]
    if it.get("falcon_setup"):
        f = it["falcon_setup"]
        lines.append(f"SETUP    {f['strategy']} · Pressure {'ON' if f['pressure'] else 'OFF'}")
        lines.append(f"TEST     {f.get('period', '1 Hour')} · {f['trades']} trades · {f['win_mtg']}% "
                     + ("match" if f['win_direct'] is None else f"with MTG · {f['win_direct']}% direct"))
    if it.get("buy_pct") is not None:
        lines.append(f"PRESSURE 🟢 Buyers {it['buy_pct']}% · 🔴 Sellers {100 - it['buy_pct']}%")
    if it.get("setup") and not (it.get("advance_scan") or it.get("deep_scan") or it.get("micro_scan") or it.get("falcon_scan")):
        lines.append(f"SETUP    {it['setup']}")
        if it.get("flipped"):
            lines.append("DIRECTION updated by live checks")
        elif it.get("history_n"):
            lines.append(f"HISTORY  {float(it.get('model_score') or 0):.0f}% match · {it.get('history_n', 0)} samples")
    if meta.get("conf"):
        lines.append(f"CONFIDENCE  {meta['conf']}%+")
    if signals.SHOW_STATS:
        lines += [signals.LINE, *meta.get("stats", [])]
    lines += [signals.LINE, "⚠️ PLACE TRADE AT THE ENTRY TIME", *client_lines(sess), f"🕊 {signals.BOT_NAME}"]
    return "\n".join(lines)
