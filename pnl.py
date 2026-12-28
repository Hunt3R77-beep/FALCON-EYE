"""
Falcon Money Management: a DEMO-account simulator driven by Signal Checker results (no Telegram code).

Rules
  Start balance $100, stake $1, one martingale step at 2x ($2).
  NORMAL mode  : trade $1; if the entry candle loses, trade $2 on the next candle (MTG 1).
                 Any net loss becomes the "recovery amount" (both lose = $3).
  RECOVERY mode: every signal is sized from the payout so a win pays back the recovery amount + profit
                   entry stake  = base stake + recovery / payout             (profit = what a normal $1 win pays)
                   MTG stake    = (recovery + entry stake + profit) / payout  (only if the entry candle loses)
                 so a win on the entry candle OR on the MTG candle clears the recovery and earns the profit,
                 and the account returns to $1 / $2. If both lose, both stakes are added to the recovery amount
                 and the next signal is sized from the larger amount.
  Stakes are capped by the available balance; below one base stake the account counts as busted.

Every checked list is stored in compact form and the WHOLE history is replayed in time order, so
balance and recovery carry across lists, and a result that arrives late updates everything after it.
Results that are still unresolved long after their entry time are skipped instead of blocking the ledger.
This changes position size, not the odds: it makes swings bigger, in both directions.
"""

import json
import math
import os
from datetime import datetime
from functools import lru_cache

import signals
import storage

DB = storage.file_path("PNL_DB", "pnl_db.json")
START = float(os.getenv("PNL_START_BALANCE", "100"))
STAKE = float(os.getenv("PNL_STAKE", "1"))
MULT = float(os.getenv("PNL_MTG_MULT", "2"))
SETTLED = ("WIN", "WIN1", "LOSS", "LOSS_TIE", "TIE", "DOJI")
STALE_MINUTES = int(os.getenv("PNL_STALE_MINUTES", "30"))   # unresolved this long after entry: skip, do not block
EPS = 1e-9


# ------------------------------------------------------------------ storage
def _load() -> dict:
    try:
        return json.load(open(DB))
    except Exception:
        return {}


def _save(db: dict) -> None:
    json.dump(db, open(DB, "w"))


def account(uid: int) -> dict:
    a = _load().get(str(uid)) or {}
    a.setdefault("start", START)
    a.setdefault("stake", STAKE)
    a.setdefault("mult", MULT)
    a.setdefault("lists", {})
    return a


def _put(uid: int, a: dict) -> None:
    db = _load()
    db[str(uid)] = a
    _save(db)


def _window_text(w) -> str | None:
    """Saved lists keep the window as [start_iso, end_iso] (feed time); show it as 'HH:MM - HH:MM'."""
    if isinstance(w, (list, tuple)) and len(w) == 2:
        try:
            return f"{_hm(w[0])} - {_hm(w[1])}"
        except Exception:
            return None
    return w if isinstance(w, str) else None


def sync(uid: int, list_id: int, meta: dict | None, sigs: list) -> None:
    """Store/refresh one checked list (compact). Safe to call on every check."""
    if not meta or meta.get("origin") != "bot_generated":
        return
    a = account(uid)
    a["lists"][str(list_id)] = {
        "id": list_id, "window": _window_text((meta or {}).get("window")),
        "list_uid": (meta or {}).get("list_uid"),
        "origin": (meta or {}).get("origin"),
        "created": (meta or {}).get("created") or signals.now_feed().isoformat(),
        "signals": [{"name": s.name or s.pair, "pair": s.pair, "side": s.side, "entry": s.entry,
                     "broker": getattr(s, "broker", "quotex"), "strategy": s.strategy,
                     "payout": s.payout, "result": s.result, "mtg_side": getattr(s, "mtg_side", "")} for s in sigs],
    }
    _put(uid, a)


def reset(uid: int) -> None:
    a = account(uid)
    a["lists"] = {}
    _put(uid, a)


def apply_setting(uid: int, kind: str, val: float | None) -> tuple[bool, str]:
    a = account(uid)
    if val is None or not math.isfinite(val):
        return False, "Send a number, for example 100"
    if kind == "bal":
        if not (1 <= val <= 1_000_000):
            return False, "Start balance must be between $1 and $1,000,000."
        if val < a["stake"]:
            return False, f"Start balance can't be smaller than the stake ({money(a['stake'])})."
        a["start"] = round(val, 2)
    elif kind == "stake":
        if not (0.1 <= val <= a["start"]):
            return False, f"Stake must be between $0.10 and the start balance ({money(a['start'])})."
        a["stake"] = round(val, 2)
    else:
        return False, "Unknown setting."
    _put(uid, a)
    return True, ""


# ------------------------------------------------------------------ money management systems
SYSTEMS = {"falcon": "Falcon Recovery", "martingale": "Martingale", "fibonacci": "Fibonacci",
           "dalembert": "D'Alembert", "kelly": "Kelly Criterion", "masaniello": "Masaniello"}
KELLY_WIN_RATE = float(os.getenv("PNL_KELLY_WIN_RATE", "0.60"))    # assumed chance that one trade wins
KELLY_FRACTION = float(os.getenv("PNL_KELLY_FRACTION", "0.5"))     # half Kelly
MASA_TRADES = int(os.getenv("PNL_MASANIELLO_TRADES", "10"))        # trades per cycle
MASA_WINS = int(os.getenv("PNL_MASANIELLO_WINS", "6"))             # wins needed per cycle
MASA_BANK = float(os.getenv("PNL_MASANIELLO_BANK", "0.20"))        # share of the balance put into a cycle


def _setup(entry) -> tuple:
    """(system, Masaniello settings) of one history entry [since, system, settings?]."""
    name = entry[1]
    if name != "masaniello":
        return name, None
    return name, tuple(entry[2]) if len(entry) > 2 else (MASA_TRADES, MASA_WINS, MASA_BANK)


def system_at(a: dict, when: str) -> tuple:
    """The setup chosen at that moment, so switching never rewrites earlier trades."""
    setup = ("falcon", None)
    for entry in a.get("systems") or []:
        if entry[0] <= when:
            setup = _setup(entry)
    return setup


def current_setup(a: dict) -> tuple:
    return _setup(a["systems"][-1]) if a.get("systems") else ("falcon", None)


def current_system(a: dict) -> str:
    return current_setup(a)[0]


def masa_settings(a: dict) -> tuple[int, int, float]:
    return tuple(a.get("masa") or (MASA_TRADES, MASA_WINS, MASA_BANK))


def system_label(a: dict) -> str:
    name = current_system(a)
    if name != "masaniello":
        return SYSTEMS[name]
    n, k, bank = masa_settings(a)
    return f"Masaniello · {n} trades · {k} wins · {bank * 100:.0f}% of balance"


def set_system(uid: int, name: str) -> None:
    a = account(uid)
    if name in SYSTEMS and name != current_system(a):
        a.setdefault("systems", []).append([signals.now_feed().isoformat(), name, list(masa_settings(a))])
        _put(uid, a)


def adjust_masaniello(uid: int, field: str, step: int) -> None:
    """One tap on - or +. Trades 2-30, wins 1 to trades-1, balance share 5-100% in steps of 5."""
    a = account(uid)
    n, k, bank = masa_settings(a)
    if field == "trades":
        n = min(30, max(2, n + step))
    elif field == "wins":
        k += step
    elif field == "bank":
        bank = min(100, max(5, round(bank * 100) + 5 * step)) / 100
    new = [n, min(n - 1, max(1, k)), bank]
    if new == list(masa_settings(a)):
        return
    a["masa"] = new
    if current_system(a) == "masaniello":            # applies from now on, with a new cycle
        a.setdefault("systems", []).append([signals.now_feed().isoformat(), "masaniello", new])
    _put(uid, a)


@lru_cache(maxsize=None)
def _masa(n: int, k: int, odds: float) -> float:
    """Masaniello table: how many times the cycle bank grows if k of the last n trades win."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if k == n:
        return odds ** n
    lose, win = _masa(n - 1, k, odds), _masa(n - 1, k - 1, odds)
    return odds * lose * win / (lose + (odds - 1) * win)


def stake_for(system: str, st: dict, base: float, mult: float, p: float, bal: float) -> float:
    """Stake of the next single trade (the direct entry and the MTG entry each count as one trade)."""
    step = st.get("step", 0)
    if system == "martingale":
        x = base * mult ** step
    elif system == "fibonacci":
        f1, f2 = 1, 1
        for _ in range(step):
            f1, f2 = f2, f1 + f2
        x = base * f1
    elif system == "dalembert":
        x = base * (1 + step)
    elif system == "kelly":
        x = bal * max(0.0, KELLY_WIN_RATE - (1 - KELLY_WIN_RATE) / p) * KELLY_FRACTION
    else:                                                          # masaniello
        if "bank" not in st:
            trades, wins, share = st.get("cfg") or (MASA_TRADES, MASA_WINS, MASA_BANK)
            st.update(bank=max(min(base, bal), bal * share), n=trades, k=wins)
        n, k, odds = st["n"], st["k"], round(1 + p, 4)
        x = st["bank"] * (1.0 if k >= n else 1 - _masa(n, k, odds) / _masa(n - 1, k, odds))
    return max(0.0, round(min(x, bal), 2))


def settle(system: str, st: dict, won: bool, stake: float, p: float) -> None:
    """Move the progression on after one placed trade."""
    if stake <= 0:
        return
    step = st.get("step", 0)
    if system == "martingale":
        st["step"] = 0 if won else step + 1
    elif system == "fibonacci":
        st["step"] = max(0, step - 2) if won else step + 1
    elif system == "dalembert":
        st["step"] = max(0, step - 1) if won else step + 1
    elif system == "masaniello":
        st["bank"] = round(st["bank"] + (stake * p if won else -stake), 2)
        st["n"] -= 1
        st["k"] -= int(won)
        if st["k"] <= 0 or st["k"] > st["n"] or st["bank"] < 0.01:  # cycle won or failed: start again
            for key in ("bank", "n", "k"):
                st.pop(key, None)


# ------------------------------------------------------------------ engine
def ceil_cent(x: float) -> float:
    return math.ceil(x * 100 - 1e-7) / 100


def plan(rec: float, base: float, mult: float, p: float, bal: float) -> tuple[float, float]:
    """Stakes for the next signal: (entry stake, MTG stake). MTG stake 0 means it can't be afforded."""
    if rec <= EPS:
        s1 = round(min(base, bal), 2)
        s2 = round(min(mult * s1, bal - s1), 2)
    else:
        s1 = round(min(ceil_cent(base + rec / p), bal), 2)
        s2 = round(min(ceil_cent((rec + s1 + base * p) / p), bal - s1), 2)
    return s1, (s2 if s2 >= 0.01 else 0.0)


async def refresh_all(uid: int, session) -> None:
    """Re-check unresolved signals of ALL stored lists (not just the active one) so an old list can't block newer ones."""
    a = account(uid)
    now = signals.now_feed()
    todo = []
    for lst in a["lists"].values():
        # Older ledger entries are bot-generated: the ledger was only written
        # by Future Signals before external pasted lists were introduced.
        lst.setdefault("origin", "bot_generated")
        if lst.get("origin") != "bot_generated":
            continue
        for sg in lst["signals"]:
            age = (now - datetime.fromisoformat(sg["entry"])).total_seconds()
            otc_low_payout = sg.get("pair", "").lower().endswith("_otc") and float(sg.get("payout") or 0) < 80
            if sg["result"] in ("PENDING", "MTG_WAIT", "NO DATA", "AVOID") and 70 <= age <= 16 * 3600:
                todo.append(sg)
    if not todo:
        return
    objs = [signals.Signal(x["pair"], x["entry"], x["side"], payout=x["payout"], name=x["name"],
                           broker=x.get("broker", "quotex"), result=x["result"], mtg_side=x.get("mtg_side", "")) for x in todo]
    try:
        await signals.check_signals(session, objs)
    except Exception:
        return                                      # feed down: keep what we have
    changed = False
    for x, o in zip(todo, objs):
        if o.result != x["result"]:
            x["result"] = o.result
            changed = True
    if changed:
        _put(uid, a)


def replay(a: dict, payout: float | None = None) -> dict:
    """Replay every stored list in time order and return balances, per-list rows and totals."""
    base, mult = a["stake"], a["mult"]
    bal, rec, last_p = a["start"], 0.0, 0.85
    peak, max_dd, max_stake, recoveries = bal, 0.0, 0.0, 0
    rows, tot = [], {"trades": 0, "wins": 0, "losses": 0, "ties": 0}
    blocked = busted = False
    system, st, setup = "falcon", {}, ("falcon", None)
    high, resets, topup, just_reset = bal, 0, 0.0, False
    now = signals.now_feed()

    def first_entry(lst):
        return min((s["entry"] for s in lst["signals"]), default=lst.get("created") or "")

    queue = []
    for lst in sorted(a["lists"].values(), key=first_entry):
        row = {"id": lst["id"], "window": lst.get("window"), "first": first_entry(lst), "start_balance": bal,
               "start_rec": rec, "trades": [], "pending": 0, "skipped": 0, "wins": 0, "losses": 0,
               "ties": 0, "direct": 0, "mtg": 0, "end_balance": bal, "end_rec": rec, "pnl": 0.0}
        rows.append(row)
        queue += [(s, row) for s in lst["signals"]]

    # One timeline across ALL lists: an unsettled signal only holds back trades that come after it.
    for s, row in sorted(queue, key=lambda q: q[0]["entry"]):
        r = s["result"]
        paid = float(s.get("payout") or 0)
        otc_low_payout = paid < 80 and (paid > 0 or s.get("pair", "").lower().endswith("_otc"))
        if r == "AVOID" or (otc_low_payout and r not in ("WIN", "WIN1", "DOJI", "TIE", "LOSS_TIE")):
            row["skipped"] += 1
            continue
        if blocked:
            row["pending"] += 1
            continue
        if r in ("PENDING", "MTG_WAIT"):
            age = (now - datetime.fromisoformat(s["entry"])).total_seconds()
            if age > STALE_MINUTES * 60:        # long past: unverifiable, don't hold the whole ledger hostage
                row["skipped"] += 1
            else:
                blocked = True                  # a stake depends on the previous outcome, so wait for it
                row["pending"] += 1
            continue
        if r not in SETTLED:                    # NO DATA: no verifiable trade
            row["skipped"] += 1
            continue
        if bal < base - EPS:                    # can't place even one base stake
            busted = True
            row["skipped"] += 1
            continue
        p = s["payout"] / 100.0
        last_p = p
        chosen = system_at(a, s["entry"])
        if chosen != setup:                     # a new system or setting starts fresh
            setup, system, st, rec = chosen, chosen[0], {"cfg": chosen[1]}, 0.0
        in_rec = rec > EPS
        if not row["trades"]:
            row["start_balance"], row["start_rec"] = bal, rec
        won_first = r in ("WIN", "TIE", "DOJI")
        if system == "falcon":
            s1, s2_plan = plan(rec, base, mult, p, bal)
        else:
            s1 = stake_for(system, st, base, mult, p, bal)
            settle(system, st, won_first, s1, p)
            s2_plan = 0.0 if won_first else stake_for(system, st, base, mult, p, round(bal - s1, 2))
            if not won_first:
                settle(system, st, r in ("WIN1", "LOSS_TIE"), s2_plan, p)
        s2 = 0.0
        if r == "WIN":
            net, out, icon = round(s1 * p, 2), "W", "✅"
            row["direct"] += 1
        elif r in ("TIE", "DOJI"):
            # User-configured simulation rule: credit the entry payout as a win.
            net, out, icon = round(s1 * p, 2), "W", "💢✅"
        else:                                   # entry candle lost -> martingale step
            s2 = s2_plan
            if r in ("WIN1", "LOSS_TIE") and s2 > 0:
                net, out, icon = round(-s1 + s2 * p, 2), "W", "💢✅¹" if r == "LOSS_TIE" else "✅¹"
                row["mtg"] += 1
            else:                               # lost both (or could not afford the MTG leg)
                net, out, icon = round(-(s1 + s2), 2), "L", "❌"
        new_rec = max(0.0, round(rec - net, 2)) if system == "falcon" and out != "W" else 0.0   # any win resets the stake  # a loss adds to the recovery amount, a win pays it down
        recovered = in_rec and new_rec <= EPS
        rec = 0.0 if new_rec <= EPS else new_rec
        bal = round(bal + net, 2)
        if recovered:
            recoveries += 1
        peak = max(peak, bal)
        high = max(high, bal)
        max_dd = max(max_dd, high - bal)
        just_reset = False
        max_stake = max(max_stake, s1 + s2)
        row["trades"].append({"name": s["name"], "side": s["side"], "entry": s["entry"], "result": r,
                              "mode": "RECOVERY" if in_rec else "NORMAL", "stake1": s1, "stake2": s2,
                              "net": net, "icon": icon, "recovered": recovered, "balance": bal, "rec": rec})
        key = {"W": "wins", "L": "losses", "T": "ties"}[out]
        row[key] += 1
        tot[key] += 1
        tot["trades"] += 1
        row["end_balance"], row["end_rec"] = bal, rec
        row["pnl"] = round(row["pnl"] + net, 2)
        if bal < base - EPS:                    # can't place another stake: refill the demo account
            topup = round(topup + a["start"] - bal, 2)
            bal, high, rec, st = a["start"], a["start"], 0.0, {"cfg": setup[1]}
            resets, just_reset = resets + 1, True

    if payout:
        last_p = payout / 100.0
    if current_setup(a) != setup:
        setup = current_setup(a)
        system, st, rec = setup[0], {"cfg": setup[1]}, 0.0
    if system == "falcon":
        nxt1, nxt2 = plan(rec, base, mult, last_p, bal)
    else:
        peek = dict(st)
        nxt1 = stake_for(system, peek, base, mult, last_p, bal)
        settle(system, peek, False, nxt1, last_p)
        nxt2 = stake_for(system, peek, base, mult, last_p, round(bal - nxt1, 2))
    return {"system": system,
            "balance": bal, "recovery": rec, "start": a["start"], "pnl": round(bal - a["start"] - topup, 2),
            "resets": resets, "just_reset": just_reset, "rows": rows,
            "peak": peak, "max_dd": round(max_dd, 2), "max_stake": round(max_stake, 2), "recoveries": recoveries,
            "busted": busted or bal < base - EPS, "blocked": blocked, "next_stake": nxt1, "next_mtg": nxt2,
            "last_payout": round(last_p * 100, 1), **tot}


# ------------------------------------------------------------------ text
def money(x: float) -> str:
    return f"${x:,.2f}"


def signed(x: float) -> str:
    return ("+" if x >= 0 else "-") + f"${abs(x):,.2f}"


def _rate(w: int, l: int) -> str:
    return f"{w / (w + l) * 100:.1f}%" if (w + l) else "n/a"


def _hm(iso: str) -> str:
    return signals.feed_to_display(datetime.fromisoformat(iso)).strftime("%H:%M")


def _stake(tr: dict) -> str:
    return money(tr["stake1"]) + (f"+{money(tr['stake2'])}" if tr["stake2"] else "")


def _trade_line(tr: dict) -> str:
    tag = " 🔁" if tr["mode"] == "RECOVERY" else ""
    tail = "  ✔ recovered" if tr["recovered"] else ""
    return (f"❐ {tr['name'].upper()} {_hm(tr['entry'])} {tr['side']}  {tr['icon']}{tag}  "
            f"{_stake(tr)} → {signed(tr['net'])}{tail}")


def _status(a: dict, r: dict) -> str:
    if r["busted"]:
        return f"💀 BUSTED: balance is below one stake ({money(a['stake'])}). Reset to continue."
    if r["system"] != "falcon":
        return f"➡️ Next stake {money(r['next_stake'])} · MTG {money(r['next_mtg'])}"
    if r["recovery"] > EPS:
        return (f"🔁 RECOVERY: {money(r['recovery'])} to recover · next stake {money(r['next_stake'])}"
                + (f" · MTG {money(r['next_mtg'])}" if r["next_mtg"] else ""))
    return f"✅ NORMAL: stake {money(a['stake'])} · MTG {money(a['stake'] * a['mult'])}"


def home_text(uid: int) -> str:
    a = account(uid)
    r = replay(a)
    roi = r["pnl"] / a["start"] * 100
    lines = ["💰 FALCON MONEY MANAGEMENT (demo)", signals.LINE,
             f"🧮 System: {SYSTEMS[r['system']]}",
             f"💵 Balance: {money(r['balance'])}   (start {money(a['start'])})",
             f"📈 Total PNL: {signed(r['pnl'])}  ({roi:+.1f}%)",
             _status(a, r), f"♻️ Auto resets: {r['resets']}", signals.LINE,
             f"📋 Lists: {len(r['rows'])} · Trades: {r['trades']} · Wins {r['wins']} · Losses {r['losses']}"
             + (f" · Ties {r['ties']}" if r["ties"] else ""),
             f"🎯 Win rate: {_rate(r['wins'], r['losses'])}",
             f"⛰ Peak {money(r['peak'])} · Max drawdown {money(r['max_dd'])} · Largest stake {money(r['max_stake'])}"
             f" · Recoveries {r['recoveries']}"]
    if r["blocked"]:
        lines.append("⏳ Some results are still pending and not counted yet. Tap Refresh.")
    lines += [signals.LINE, "A staking system changes the stake size, not the odds: it cannot turn losing signals into profit."]
    return "\n".join(lines)


def list_text(uid: int, list_id: int) -> str:
    a = account(uid)
    r = replay(a)
    row = next((x for x in r["rows"] if x["id"] == list_id), None)
    if row is None:
        return ("💰 FALCON MM · LIST PNL\n" + signals.LINE +
                "\nThis list hasn't been checked yet. Open it in Signal Checker (or tap Refresh) first.")
    first = signals.feed_to_display(datetime.fromisoformat(row["first"])) if row["first"] else None
    lines = ["💰 FALCON MM · LIST PNL", signals.LINE]
    if first:
        lines.append(f"📅 {first:%Y-%m-%d}" + (f" · ⏱ {row['window']} {signals.tz_label()}" if row["window"] else ""))
    lines += [f"💵 Balance: {money(row['start_balance'])} → {money(row['end_balance'])}  ({signed(row['pnl'])})",
              f"📊 Trades {len(row['trades'])} · Wins {row['wins']} · Losses {row['losses']}"
              + (f" · Ties {row['ties']}" if row["ties"] else "") + f" · Win rate {_rate(row['wins'], row['losses'])}"]
    if row["start_rec"] > EPS or row["end_rec"] > EPS:
        lines.append(f"🔁 Recovery: {money(row['start_rec'])} carried in → {money(row['end_rec'])} carried out")
    lines.append(signals.LINE)
    lines += [_trade_line(t) for t in row["trades"]] or ["No settled trades yet."]
    notes = []
    if row["pending"]:
        notes.append(f"⏳ {row['pending']} pending (not counted yet)")
    if row["skipped"]:
        notes.append(f"❓ {row['skipped']} skipped (no result data / balance too low)")
    if notes:
        lines += [signals.LINE] + notes
    lines += [signals.LINE, f"💵 Account now: {money(r['balance'])} · Total PNL {signed(r['pnl'])}"]
    return "\n".join(lines)[:4000]


def lists_text(uid: int) -> str:
    a = account(uid)
    r = replay(a)
    lines = ["📚 BALANCE BY LIST", signals.LINE, f"Start: {money(a['start'])}"]
    for i, row in enumerate(r["rows"], 1):
        d = signals.feed_to_display(datetime.fromisoformat(row["first"])).strftime("%m-%d") if row["first"] else "?"
        w = f" {row['window']}" if row["window"] else ""
        lines.append(f"{i}. {d}{w}\n   {money(row['start_balance'])} → {money(row['end_balance'])} ({signed(row['pnl'])})"
                     f" · {row['wins']}W/{row['losses']}L" + (f" · ⏳{row['pending']}" if row["pending"] else ""))
    if not r["rows"]:
        lines.append("No checked lists yet. Run Signal Checker on a list to add it.")
    lines += [signals.LINE, f"Now: {money(r['balance'])} · Total {signed(r['pnl'])}"]
    return "\n".join(lines)[:4000]


def summary_line(uid: int, list_id: int) -> str:
    r = replay(account(uid))
    row = next((x for x in r["rows"] if x["id"] == list_id), None)
    if row is None or not row["trades"]:
        return f"💰 Falcon MM: balance {money(r['balance'])}" + (" (list pending)" if row and row["pending"] else "")
    return (f"💰 Falcon MM: {signed(row['pnl'])} this list · balance {money(r['balance'])}"
            + (f" · 🔁 recovering {money(r['recovery'])}" if r["recovery"] > EPS else ""))


def next_trade_lines(uid: int, payout: float | None = None) -> list[str]:
    lines = _next_trade_lines(uid, payout)
    a = account(uid)
    if replay(a)["just_reset"]:
        lines.insert(0, f"♻️ Balance ran out: auto reset to {money(a['start'])}")
    return lines


def _next_trade_lines(uid: int, payout: float | None) -> list[str]:
    """What to stake on the NEXT signal under the Falcon plan (shown in Signal Checker under the PNL line)."""
    a = account(uid)
    r = replay(a, payout)
    if r["busted"]:
        return ["➡️ Next trade: balance is below one stake (reset the demo account in 💰 PNL → Settings)"]
    tail = " · updates when pending results settle" if r["blocked"] else ""
    s1, s2 = r["next_stake"], r["next_mtg"]
    title = f"🧮 System: {SYSTEMS[r['system']]}"
    if r["system"] != "falcon":
        if s1 <= 0:
            return [title, "➡️ Next trade: no stake (no edge at this payout)" + tail]
        return [title, f"➡️ Next trade: {money(s1)}" + (f" · if it loses, MTG {money(s2)}" if s2 else "") + tail]
    if r["recovery"] <= EPS:
        return [title, f"➡️ Next trade: {money(s1)}" + (f" · if it loses, MTG {money(s2)}" if s2 else "") + tail]
    rec, p = r["recovery"], r["last_payout"] / 100
    capped = s1 < ceil_cent(a["stake"] + rec / p) - 0.005
    lines = [title, f"➡️ Next trade: {money(s1)} · recovers {money(rec)} + profit (at {p * 100:.0f}% payout)"
             + (" ⚠️ capped by balance" if capped else "") + tail]
    if s2:
        need = ceil_cent((rec + s1 + a["stake"] * p) / p)
        lines.append(f"🔁 If it loses direct: MTG {money(s2)} · a win pays back {money(rec)} + {money(s1)} + profit"
                     + (" ⚠️ capped by balance (won't fully recover)" if s2 < need - 0.005 else ""))
    table = []
    for pp in (80, 85, 90):
        x, y = plan(rec, a["stake"], a["mult"], pp / 100, r["balance"])
        table.append(f"{pp}% {money(x)}+{money(y)}")
    lines.append("📐 By payout (trade + MTG): " + " · ".join(table))
    return lines


def next_trade_line(uid: int) -> str:
    return "\n".join(next_trade_lines(uid))


def settings_text(uid: int) -> str:
    a = account(uid)
    return ("⚙️ FALCON MM SETTINGS\n" + signals.LINE +
            f"\nStart balance: {money(a['start'])}\nStake: {money(a['stake'])}\n"
            f"MTG step: {a['mult']:g}x ({money(a['stake'] * a['mult'])})\n\n"
            "Changing the start balance or stake recalculates every list with the new settings.")
