"""Auto trading on the OWNER'S OWN Quotex DEMO account, through the unofficial pyquotex library.

The login comes only from the QUOTEX_EMAIL / QUOTEX_PASSWORD variables, never from chat.
DEMO by default. REAL needs AUTOTRADE_ALLOW_REAL=1 and a confirmation in the admin panel.
One trade sequence runs at a time, with daily limits kept separately for each account.
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta

import live
import signals
import storage

log = logging.getLogger("autotrade")
DB = storage.file_path("AUTOTRADE_DB", "autotrade.json")
STAKE = float(os.getenv("AUTOTRADE_STAKE", "1"))
MTG_MULT = float(os.getenv("AUTOTRADE_MTG_MULT", "2"))
MAX_TRADES = int(os.getenv("AUTOTRADE_MAX_TRADES", "20"))        # per day, MTG trades included
MAX_LOSS = float(os.getenv("AUTOTRADE_MAX_LOSS", "10"))          # stop for the day at this net loss

_client = None
_busy = asyncio.Lock()
_code: asyncio.Future | None = None
ALLOW_REAL = os.getenv("AUTOTRADE_ALLOW_REAL", "0") == "1"


def mode(db: dict | None = None) -> str:
    """PRACTICE unless REAL was both allowed in Railway and chosen in the panel."""
    db = db or _load()
    return "REAL" if ALLOW_REAL and db.get("mode") == "REAL" else "PRACTICE"


def set_mode(value: str) -> None:
    """Switching accounts always turns trading OFF, so it has to be turned on again on purpose."""
    db = _load()
    if _busy.locked() or value not in ("PRACTICE", "REAL") or (value == "REAL" and not ALLOW_REAL):
        return
    db.update(mode=value, on=False)
    _save(db)


def _counts(db: dict) -> dict:
    return db.setdefault("counts", {}).setdefault(mode(db), {"trades": 0, "net": 0.0})


def _load() -> dict:
    today = f"{signals.now_feed():%Y-%m-%d}"
    try:
        with open(DB) as handle:
            db = json.load(handle)
    except FileNotFoundError:
        db = {"on": False}
    except Exception:
        log.exception("Auto trade file unreadable: switching auto trade off")
        db = {"on": False}
    if db.get("day") != today:
        db.update(day=today, counts={})
    return db


def _save(db: dict) -> None:
    with open(DB + ".tmp", "w") as handle:
        json.dump(db, handle)
    os.replace(DB + ".tmp", DB)


def configured() -> bool:
    return bool(os.getenv("QUOTEX_EMAIL") and os.getenv("QUOTEX_PASSWORD"))


def toggle() -> None:
    db = _load()
    db["on"] = not db.get("on") and configured()
    _save(db)


def status() -> str:
    db = _load()
    used = _counts(db)
    real = mode(db) == "REAL"
    lines = ["🤖 AUTO TRADE · QUOTEX (your own account)",
             f"Account: {'🔴 REAL MONEY' if real else '🟢 DEMO'}",
             f"State: {'ON' if db.get('on') else 'OFF'}",
             f"Stake {STAKE:g} · MTG x{MTG_MULT:g}",
             f"Today: {used['trades']}/{MAX_TRADES} trades · net {used['net']:+.2f} (stops at -{MAX_LOSS:g})",
             "Trades Quotex OTC signals from admin live sessions."]
    if not configured():
        lines.append("⚠️ Set QUOTEX_EMAIL and QUOTEX_PASSWORD in Railway to use it.")
    if not ALLOW_REAL:
        lines.append("Real account is locked. Set AUTOTRADE_ALLOW_REAL=1 in Railway to unlock it.")
    return "\n".join(lines)


def give_code(code: str) -> bool:
    """The emailed login code, sent by the admin with /qxcode."""
    if _code is None or _code.done():
        return False
    _code.set_result(code.strip())
    return True


async def _connect(notify):
    global _client
    from pyquotex.stable_api import Quotex

    account = mode()
    if _client is not None and await _client.check_connect():
        await _client.change_account(account)
        return _client

    async def ask_code(_prompt):
        global _code
        _code = asyncio.get_running_loop().create_future()
        await notify("🔐 Quotex sent a login code to your email. Reply within 3 minutes: /qxcode 123456")
        return await asyncio.wait_for(_code, 180)

    client = Quotex(email=os.environ["QUOTEX_EMAIL"], password=os.environ["QUOTEX_PASSWORD"], lang="en",
                    on_otp_callback=ask_code)
    client.set_account_mode(account)
    ok, reason = await asyncio.wait_for(client.connect(), 240)
    if not ok:
        raise RuntimeError(f"Quotex login failed: {reason}")
    await client.change_account(account)
    _client = client
    return client


async def _place(client, pair: str, side: str, stake: float) -> tuple[str, float]:
    """One 1-minute demo trade: (win / loss / draw / unknown, profit or loss)."""
    db = _load()
    _counts(db)["trades"] += 1
    _counts(db)["net"] = round(_counts(db)["net"] - stake, 2)       # counted as lost until known
    _save(db)
    ok, info = await asyncio.wait_for(client.buy(stake, pair, side.lower(), 60), 20)
    if not ok:                                                     # clearly refused: give it back
        db = _load()
        _counts(db)["trades"] -= 1
        _counts(db)["net"] = round(_counts(db)["net"] + stake, 2)
        _save(db)
        raise RuntimeError(f"order refused: {info}")
    try:
        outcome, profit = await asyncio.wait_for(client.check_win(info["id"]), 100)
    except Exception as exc:
        log.warning("No result for order: %r", exc)
        return "unknown", -stake
    outcome = str(outcome).lower()
    change = abs(float(profit)) if outcome == "win" else 0.0 if outcome in ("draw", "equal") else -stake
    db = _load()
    _counts(db)["net"] = round(_counts(db)["net"] + stake + change, 2)
    _save(db)
    return outcome, change


def _allowed(stake: float) -> str | None:
    db = _load()
    if not db.get("on"):
        return "off"
    if _counts(db)["trades"] >= MAX_TRADES:
        return "daily trade limit reached"
    if _counts(db)["net"] - stake < -MAX_LOSS - 1e-9:                 # this stake could break the loss limit
        return "daily loss limit reached"
    return None


async def trade(bot, sid: int, idx: int, owner: int) -> None:
    """Follow one posted signal: entry at its time, then one MTG if the entry loses."""
    async def notify(text):
        try:
            await bot.send_message(owner, text)
        except Exception:
            log.warning("Couldn't send the auto trade note", exc_info=True)

    it = live.item(sid, idx)
    if not it or it.get("broker", "quotex") != "quotex" or not it["pair"].lower().endswith("_otc"):
        return
    reason = _allowed(STAKE)
    if reason:
        if reason != "off":
            await notify(f"🤖 Not traded: {reason}.")
        return
    if _busy.locked():
        await notify("🤖 Not traded: the previous trade is still running.")
        return
    async with _busy:
        name = it["name"]
        try:
            entry = datetime.fromisoformat(it["entry"])
            label = "REAL" if mode() == "REAL" else "DEMO"
            client = await _connect(notify)
            wait = (entry - signals.now_feed()).total_seconds()
            if wait > 0:
                await asyncio.sleep(wait)
            if signals.now_feed() - entry > timedelta(seconds=5) or _allowed(STAKE):
                await notify(f"🤖 {name}: not traded (too late, or switched off).")
                return
            side = str(it["side"]).upper()
            outcome, change = await _place(client, it["pair"], side, STAKE)
            await notify(f"🤖 {label} {name} {side} {STAKE:g}: {outcome.upper()} {change:+.2f}")
            if outcome != "loss":
                return
            it = live.item(sid, idx) or it                   # the MTG check may have changed direction
            side = str(it.get("mtg_side") or it["side"]).upper()
            stake = round(STAKE * MTG_MULT, 2)
            if signals.now_feed() - entry > timedelta(seconds=75) or _allowed(stake):
                await notify(f"🤖 {name}: MTG not placed (too late, limit reached or switched off).")
                return
            outcome, change = await _place(client, it["pair"], side, stake)
            await notify(f"🤖 {label} MTG {name} {side} {stake:g}: {outcome.upper()} {change:+.2f}")
        except Exception as exc:
            log.warning("Auto trade failed for session %s signal %s", sid, idx, exc_info=True)
            await notify(f"🤖 Auto trade failed: {type(exc).__name__}: {str(exc)[:200]}")
