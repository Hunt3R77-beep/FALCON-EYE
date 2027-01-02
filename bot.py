"""
Telegram signal/alert bot using the MUGHAL QX candle feed (M1, incl. OTC pairs).
Informational alerts only. Not financial advice. Test on a demo account.
"""

import asyncio
import threading
import math
import html
import json
import logging
import os
import re
import time
import tempfile
import uuid
from dataclasses import replace
from datetime import datetime, timedelta

import aiohttp
import pandas as pd
from dotenv import load_dotenv
from telegram import InputFile, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest, NetworkError, RetryAfter
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler,
                          ApplicationHandlerStop, ContextTypes, MessageHandler,
                          TypeHandler, filters)

load_dotenv()
import feed  # noqa: E402  (after load_dotenv so env settings apply)
import heat_backtests  # noqa: E402
import accounts  # noqa: E402
import advance_scan  # noqa: E402
import backup  # noqa: E402
import backtest  # noqa: E402
import chart  # noqa: E402
import deep_scan
import micro_scan
import falcon_backtest
import pair_filter
import labels
import supertrend  # noqa: E402
import live  # noqa: E402
import monitor  # noqa: E402
import pair_heatmap  # noqa: E402
import report_parts  # noqa: E402
import pnl  # noqa: E402
import signals  # noqa: E402
import storage  # noqa: E402

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
MIN_PAYOUT = float(os.getenv("MIN_PAYOUT", "75"))
BOT_NAME = os.getenv("BOT_NAME", "Signal Bot")
PROGRESS_EDIT_SECONDS = float(os.getenv("PROGRESS_EDIT_SECONDS", "1.2"))  # Telegram throttles edits
try:
    AUTO_RESULTS_GROUP_ID = int(os.getenv("AUTO_RESULTS_GROUP_ID", "").strip())
except ValueError:
    AUTO_RESULTS_GROUP_ID = None
MARKETS_TTL = 300  # refresh pair list every 5 min
PO_HISTORY_STATUS_TTL = 30

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
log = logging.getLogger("signal-bot")

watchlist: dict[str, set[int]] = {}   # symbol -> chat ids
watch_all: set[int] = set()           # chats scanning every open pair >= MIN_PAYOUT
last_alert: dict[tuple[str, str], object] = {}
_markets_cache = {
    "quotex": {"t": 0.0, "data": {}},
    "pocket_option": {"t": 0.0, "data": {}},
}
_po_history_status = {"checked": 0.0, "result": None}
_po_history_warmup_task: asyncio.Task | None = None
_store_summary_cache: dict[str, tuple[float, dict]] = {}


async def markets(session, broker: str = "quotex") -> dict:
    cache = _markets_cache[broker]
    if time.time() - cache["t"] > MARKETS_TTL or not cache["data"]:
        cache["data"] = await feed.get_open_markets(session, broker)
        cache["t"] = time.time()
    return cache["data"]


async def pocket_option_history_progress(session, force: bool = False) -> dict:
    """Count Pocket Option market pairs with the five-day history required for release."""
    now = time.monotonic()
    cached = _po_history_status.get("result")
    if not force and cached is not None and now - _po_history_status["checked"] < PO_HISTORY_STATUS_TTL:
        return cached
    try:
        all_markets = await feed.get_all_markets(session, "pocket_option")
    except Exception as exc:
        result = {"available": False, "ready": 0, "total": 0,
                  "required": signals.MIN_HISTORY_DAYS, "missing": [], "error": str(exc)}
        _po_history_status.update(checked=now, result=result)
        return result

    symbols = sorted(all_markets)
    required = max(5, signals.MIN_HISTORY_DAYS)

    def inspect_stores():
        ready, missing = 0, []
        for pair in symbols:
            try:
                frame = backtest.load_store(pair, backtest.PO_DATA_DIR)
                days = signals.history_days(frame)
            except Exception:
                days = 0
            if days >= required:
                ready += 1
            else:
                missing.append((pair, days))
        return ready, missing

    ready, missing = await asyncio.to_thread(inspect_stores)
    result = {"available": True, "ready": ready, "total": len(symbols),
              "required": required, "missing": missing}
    _po_history_status.update(checked=time.monotonic(), result=result)
    return result


async def candle_store_summary(data_dir: str, force: bool = False) -> dict:
    """Return cached totals for pair CSVs in a broker's local candle store."""
    now = time.monotonic()
    cached = _store_summary_cache.get(data_dir)
    if not force and cached and now - cached[0] < 60:
        return cached[1]
    summary = await asyncio.to_thread(backtest.store_summary, data_dir)
    _store_summary_cache[data_dir] = (time.monotonic(), summary)
    return summary


def pocket_option_coming_soon(progress: dict) -> str:
    if not progress.get("available"):
        return "COMING SOON · Pocket Option history status is temporarily unavailable. Please try again shortly."
    return (f"COMING SOON · Pocket Option is locked until every pair has {progress['required']} trading days of history. "
            f"Ready: {progress['ready']}/{progress['total']} pairs.")


def start_pocket_option_history_warmup(session) -> None:
    """Build missing Pocket Option history in the background without blocking signal generation."""
    global _po_history_warmup_task
    if _po_history_warmup_task is not None and not _po_history_warmup_task.done():
        return
    _po_history_warmup_task = asyncio.create_task(
        warm_pocket_option_history(session), name="pocket-option-history-warmup")


async def warm_pocket_option_history(session) -> None:
    try:
        all_markets = await feed.get_all_markets(session, "pocket_option")
    except Exception:
        log.exception("Pocket Option history warmup couldn't load markets")
        return
    required = max(5, signals.MIN_HISTORY_DAYS)
    semaphore = asyncio.Semaphore(feed.MAX_PARALLEL)

    def needs_history(pair: str) -> bool:
        try:
            return signals.history_days(backtest.load_store(pair, backtest.PO_DATA_DIR)) < required
        except Exception:
            return True

    missing = await asyncio.to_thread(lambda: [pair for pair in sorted(all_markets) if needs_history(pair)])
    if not missing:
        await pocket_option_history_progress(session, force=True)
        return
    log.info("Pocket Option background history warmup: %s pairs need history", len(missing))

    async def fetch_pair(pair: str) -> None:
        async with semaphore:
            try:
                frame = await signals.load_history(
                    session, pair, backtest.MAX_HISTORY_DAYS, "pocket_option", full_refresh=True)
                if frame is not None and not frame.empty:
                    await asyncio.to_thread(backtest.save_store, pair, frame, backtest.PO_DATA_DIR)
            except Exception:
                log.exception("Pocket Option history warmup failed for %s", pair)

    await asyncio.gather(*(fetch_pair(pair) for pair in missing))
    await pocket_option_history_progress(session, force=True)


def resolve_symbol(user_text: str, open_markets: dict) -> str | None:
    for sym in open_markets:
        if sym.lower() == user_text.lower():
            return sym
    return None


# ---------- Scanner job (runs ~3s after each minute closes) ----------
async def scan(context: ContextTypes.DEFAULT_TYPE) -> None:
    session = context.application.bot_data["session"]
    if accounts.maintenance_mode():
        return
    try:
        ok, reason = await feed.feed_healthy(session)
        if not ok:
            log.warning("Feed paused: %s", reason)
            return
        open_m = await markets(session)
    except Exception:
        log.exception("Feed/market check failed")
        return

    targets: dict[str, set[int]] = {}
    for sym, chats in watchlist.items():
        if sym in open_m and chats:
            targets.setdefault(sym, set()).update(chats)
    if watch_all:
        for sym, m in open_m.items():
            if float(m.get("payout_percent", 0)) >= MIN_PAYOUT:
                targets.setdefault(sym, set()).update(watch_all)
    if not targets:
        return

    symbols = list(targets)
    results = await asyncio.gather(
        *[feed.get_close_series(session, s) for s in symbols], return_exceptions=True
    )
    for sym, res in zip(symbols, results):
        if isinstance(res, Exception) or res is None:
            if isinstance(res, Exception):
                log.warning("%s: %s", sym, res)
            continue
        payout = open_m[sym].get("payout_percent", "?")
        for sig_type, text, candle_time in feed.analyze(res):
            key = (sym, sig_type)
            if last_alert.get(key) == candle_time:
                continue
            last_alert[key] = candle_time
            msg = f"🔔 {sym}  (payout {payout}%)\n{text}\nCandle: {candle_time}"
            for chat_id in targets[sym]:
                try:
                    await context.bot.send_message(chat_id, msg)
                except Exception:
                    log.exception("send failed to %s", chat_id)


# ---------- Commands ----------
def btn(text: str, data: str, style: str | None = None) -> InlineKeyboardButton:
    """style: 'primary' | 'success' | 'danger' (best-effort colour; older clients ignore it)."""
    extra = {"style": style} if style else {}
    icon = None if data.startswith("adm") else labels.button_icon(style)   # admin buttons never depend on it
    if icon:
        extra["icon_custom_emoji_id"] = icon
    return InlineKeyboardButton(text, callback_data=data, api_kwargs=extra or None)


def parse_grant_request(text: str) -> tuple[list[int], int | None] | None:
    """Parse comma/space/newline separated user IDs followed by days or 'lifetime'."""
    parts = [part for part in re.split(r"[,;\s]+", text.strip()) if part]
    if len(parts) < 2 or parts[-1].lower() != "lifetime" and not parts[-1].isdigit():
        return None
    if any(not part.lstrip("-").isdigit() for part in parts[:-1]):
        return None
    duration = None if parts[-1].lower() == "lifetime" else int(parts[-1])
    if duration is not None and not 1 <= duration <= 3650:
        return None
    return list(dict.fromkeys(int(part) for part in parts[:-1])), duration


def menu_for(uid: int) -> InlineKeyboardMarkup:
    rows = [
        [btn("📡 Live Session", "lsess:start", "success")],
        [btn("🟢 Future Signals", "future", "success"), btn("🟣 Signal Checker", "checker", "primary")],
        [btn("📡 Future Live Signal", "live", "success")],
        [btn("🏆 Top Falcons", "topfalcons", "primary")],
        [btn("🎯 Strategy of the Day", "strategyday", "success")],
        [btn("📊 Performance", "performance", "primary"), btn("💰 PNL", "pnl", "success")],
        [btn("📣 Connected Channel", "chan", "primary")],
        [btn("⭐ VIP Channel", "vipchannel", "success")],
    ]
    if uid in accounts.ADMIN_IDS:
        rows.append([btn("🛠 Admin Panel", "adm", "danger")])
    return InlineKeyboardMarkup(rows)
RESULT_MARKUP = InlineKeyboardMarkup([
    [btn("Check Results", "checker", "primary")],
    [btn("New List", "future", "success"), btn("Back to Home", "home", "danger")],
])
RESULT_MARKUP_EMPTY = InlineKeyboardMarkup([[btn("New List", "future", "success"),
                                            btn("Back to Menu", "home", "danger")]])


def result_markup(chat_id: int, has_sigs: bool) -> InlineKeyboardMarkup:
    if not has_sigs:
        return RESULT_MARKUP_EMPTY
    rows = [[btn("Check Results", "checker", "primary")]]
    if accounts.get(chat_id).get("channel_id"):          # private chat: chat id == user id
        rows.append([btn("📣 Post to Channel", "postch", "success")])
    rows.append([btn("New List", "future", "success"), btn("Back to Home", "home", "danger")])
    return InlineKeyboardMarkup(rows)


def admin_manual_result_markup(chat_id: int, has_nonwinners: bool, list_id: int | None = None) -> InlineKeyboardMarkup:
    data = f"checker:removenonwins:{list_id}" if list_id is not None else "checker:removenonwins"
    rows = [[btn("🧹 Remove Non-Winning Signals", data, "danger")]] if has_nonwinners else []
    rows.append([btn("Back", "checker", "primary")])
    rows.append([btn("New List", "future", "success"), btn("Back to Home", "home", "primary")])
    return InlineKeyboardMarkup(rows)


def summary_markup(chat_id: int) -> InlineKeyboardMarkup:
    n = len(signals.list_saved(chat_id))
    return InlineKeyboardMarkup([
        [btn("Refresh Results", "refresh", "primary")],
        [btn("⚙️ Direction Scan Settings", "cf:menu", "primary")],
        [btn("Change Broker / Paste List", "checker:broker", "primary")],
        [btn(f"All Saved Lists ({n})", "saved", "primary")],
        [btn("💰 PNL Info", "pnl:list", "success")],
        [btn("New List", "future", "success"), btn("Back to Home", "home", "danger")],
    ])


awaiting_paste: set[int] = set()
checker_choice: dict[int, str] = {}
independent_paste: set[int] = set()
checker_watchers: dict[int, asyncio.Task] = {}
history_update_lock = asyncio.Lock()

LINE = "━━━━━━━━━━━━━━━━━━━━"
GEN_HEADER = (
    "▬▬ FUTURE SIGNALS GENERATOR ▬▬\n"
    f"{LINE}\n"
    "🎯 PAYOUT FILTER: choose 70%, 75%, 80%, or 90%\n"
    "🔍 ANALYSIS MODE: DEEP MULTI-DAY CANDLE SCAN\n"
    f"{LINE}\n"
)
MARKET_NAME = {"otc": "OTC", "real": "Real", "both": "OTC + Real"}

STEP1_MARKUP = InlineKeyboardMarkup([
    [btn("💰 Money Management", "mm:menu:future", "primary")],
    [btn("🔵 Quotex", "br:quotex", "primary"), btn("🟣 Pocket Option", "br:pocket_option", "success")],
    [btn("Back to Home", "home", "danger")],
])
STEP_PAYOUT_MARKUP = InlineKeyboardMarkup([
    [btn("70%", "pay:70", "primary"), btn("75%", "pay:75", "primary")],
    [btn("80%", "pay:80", "success"), btn("90%", "pay:90", "success")],
    [btn("Back to Broker", "brokerback", "danger")],
])
STEP_MARKET_MARKUP = InlineKeyboardMarkup([
    [btn("OTC Markets", "fm:otc", "primary"), btn("Real Markets", "fm:real", "success")],
    [btn("Both (OTC + Real)", "fm:both", "primary")],
    [btn("Back", "payoutback", "danger")],
])
def asset_markup(chosen=()):
    """Future Signals category picker: tick one or more, then Continue."""
    def tick(key, name):
        return btn(("✅ " if key in chosen else "") + name, f"asel:{key}", "success" if key in chosen else "primary")
    rows = [[tick("currencies", "Currencies"), tick("crypto", "Crypto")],
            [tick("commodities", "Commodities"), tick("stocks", "Stocks")],
            [tick("indices", "Indices"), btn("All Assets", "asset:all", "success")]]
    if chosen:
        rows.append([btn(f"Continue ({len(chosen)} selected) ▶️", "asset:sel", "success")])
    rows.append([btn("Back to Market", "assetback", "danger")])
    return InlineKeyboardMarkup(rows)


STEP_STRATEGY_MARKUP = InlineKeyboardMarkup([
    [btn("🤖 Auto AI · All Strategies", "strat:auto", "success")],
    [btn("🕒 Time of Day", "strat:time", "primary"), btn("📈 Trend", "strat:trend", "primary")],
    [btn("Trend Reversal", "strat:reversal", "primary")],
    [btn("↩️ Trend Pullback", "strat:pullback", "primary"), btn("🚀 Breakout Retest", "strat:breakout", "primary")],
    [btn("⚡ Pulse", "strat:pulse", "success")],
    [btn("Override", "strat:override", "primary")],
    [btn("Back to Market", "strategyback", "danger")],
])

STEP2_MARKUP = InlineKeyboardMarkup([
    [btn("Auto (All Pairs)", "fa", "success")],
    [btn("⭐ Recommended Pairs", "recommended", "success")],
    [btn("Manual Select Pairs", "fman", "primary")],
    [btn("Back", "future", "danger")],
])
PAGE = 12
flow: dict[int, dict] = {}   # per-chat wizard state (in memory)


def step2_text(st: dict) -> str:
    payout_line = f"🎯 PAYOUT FILTER: >= {st.get('minp', MIN_PAYOUT):.0f}% · ALL PAIRS"
    return (
        "▬▬ PAIR SELECTION MODE ▬▬\n"
        f"{LINE}\n"
        f"🌐 MARKET:  {MARKET_NAME[st['market']].upper().replace('OTC + REAL', 'BOTH (OTC + REAL)')}\n"
        f"{payout_line}\n"
        f"📊 ELIGIBLE PAIRS: {len(st['elig'])} OPEN PAIRS\n"
        f"🧠 STRATEGY: {strategy_label(st.get('strategy', 'auto'))}\n"
        f"{LINE}\n"
        "👉 Step 2: Choose Auto (All) or Manual Pairs:"
    )


def strategy_label(mode: str) -> str:
    if isinstance(mode, list):
        return "MANUAL · " + ", ".join(strategy_label(item) for item in mode)
    return {"auto": "AUTO (AI) · ALL STRATEGIES", "time": "TIME OF DAY",
            "trend": "TREND", "reversal": "TREND REVERSAL", "pullback": "TREND PULLBACK", "breakout": "BREAKOUT RETEST",
            "pulse": "PULSE", "override": "OVERRIDE", "advance": "ADVANCE SCAN",
            "deep": "DEEP SCAN", "micro": "MICRO TREND SCAN", "falcon": "FALCON EYE SCAN", "autoheat": "AUTO HEATMAP"}.get(mode, "AUTO (AI)")


def strategy_text(st: dict) -> str:
    return ("▬▬ STRATEGY SELECTION ▬▬\n" + LINE + "\n"
            f"🌐 MARKET: {mlabel(st['market'])}\n"
            f"🎯 PAYOUT FILTER: >= {st.get('minp', MIN_PAYOUT):.0f}%\n"
            "🧠 Choose a strategy. Pulse uses Supertrend (10, 3).\n"
            "Override uses confirmed 2-period fractals, entering on candle 4 (3 minutes after the pivot opens).")


def manual_text(st: dict) -> str:
    return (
        "▬▬ MANUAL PAIR SELECTION ▬▬\n"
        f"{LINE}\n"
        f"🌐 MARKET:  {MARKET_NAME[st['market']].upper()}\n"
        f"🎯 PAYOUT FILTER: >= {st.get('minp', MIN_PAYOUT):.0f}%\n"
        f"✅ SELECTED: {len(st['sel'])} / {len(st['elig'])}\n"
        f"{LINE}\n"
        "👉 Tap pairs to toggle, then press Done:"
    )


def manual_markup(st: dict) -> InlineKeyboardMarkup:
    elig, page = st["elig"], st["page"]
    pages = max(1, (len(elig) + PAGE - 1) // PAGE)
    rows, row = [], []
    for i in range(page * PAGE, min(len(elig), (page + 1) * PAGE)):
        sym = elig[i]
        mark = "✅" if sym in st["sel"] else "⬜"
        row.append(btn(f"{mark} {sym} {st['pay'][sym]:.0f}%", f"mp:{i}"))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    nav = []
    if page > 0:
        nav.append(btn("⬅️ Prev", f"pg:{page - 1}"))
    nav.append(btn(f"{page + 1}/{pages}", "noop"))
    if page < pages - 1:
        nav.append(btn("Next ➡️", f"pg:{page + 1}"))
    rows.append(nav)
    rows.append([btn("Select All", "msa"), btn("Clear", "mcl")])
    rows.append([btn(f"✔️ Done ({len(st['sel'])})", "mdone", "success")])
    rows.append([btn("Back", f"fp:{st['market']}:{int(st.get('minp', MIN_PAYOUT))}", "danger")])
    return InlineKeyboardMarkup(rows)


def mlabel(market: str) -> str:
    return "BOTH (OTC + REAL)" if market == "both" else MARKET_NAME[market].upper()


def pairs_label(st: dict) -> str:
    n = len(st["elig"]) if st["mode"] == "auto" else len(st["sel"])
    return f"{st['mode'].upper()} ({n} PAIRS)"


def time_window_text(st: dict) -> str:
    return ("▬▬ SELECT TIME WINDOW ▬▬\n" + LINE + "\n"
            f"🌐 PAIRS: {pairs_label(st)}\n"
            f"🧠 STRATEGY: {strategy_label(st.get('strategy', 'auto'))}\n"
            f"🕒 {signals.tz_label()} NOW: {signals.now_display_str()}\n"
            "Choose how far ahead to scan. Qualified signals will be at least 3 minutes apart.")


def time_window_markup() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [btn("15 Minutes", "fh:15", "primary"), btn("20 Minutes", "fh:20", "success")],
        [btn("30 Minutes", "fh:30", "primary"), btn("45 Minutes", "fh:45", "success")],
        [btn("Custom Time Window", "fmt", "primary")],
        [btn("Back", "fsp", "danger")],
    ])


async def show_time_window(q, st: dict) -> None:
    await show(q, time_window_text(st), time_window_markup())


def manual_time_text(st: dict) -> str:
    return ("▬▬ CUSTOM TIME WINDOW ▬▬\n" + LINE + "\n"
            f"🕒 Times use {signals.tz_label()}.\n"
            f"Send START-END, for example: 22:30-23:10\n"
            f"Maximum window: {signals.MAX_WINDOW_MIN} minutes (end time is exclusive).")


def quantity_text(st: dict) -> str:
    return ("▬▬ SIGNAL QUANTITY ▬▬\n" + LINE + "\n"
            f"🧠 SCAN: {st.get('scan_mode', 'NORMAL').upper()}\n"
            "Choose how many qualified signals to include. Signals remain at least 3 minutes apart.")


def quantity_markup() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [btn("5 Signals", "qty:5", "primary"), btn("10 Signals", "qty:10", "success")],
        [btn("15 Signals", "qty:15", "primary"), btn("20 Signals", "qty:20", "success")],
        [btn("25 Signals", "qty:25", "primary"), btn("30 Signals", "qty:30", "success")],
        [btn("Back", "back:quantity", "danger")],
    ])


def confidence_text(st: dict) -> str:
    return ("▬▬ SELECT CONFIDENCE ▬▬\n" + LINE + "\n"
            f"🌐 SELECTED PAIRS: {len(st.get('sel', []))}\n"
            f"🕒 WINDOW: {st.get('window_label', 'Custom')}\n"
            "Choose the minimum historical pattern confidence.")


def confidence_markup() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [btn("70%", "fc:70", "primary"), btn("75%", "fc:75", "success")],
        [btn("80%", "fc:80", "primary"), btn("85%", "fc:85", "success")],
        [btn("Back", "back:confidence", "danger")],
    ])


HELP_TEXT = (
    "Quotex signal bot (M1 candles)\n\n"
    "🟢 Future Signals: build a list of upcoming entries\n"
    "🟣 Signal Checker: grade your last list, or paste any list to check it\n\n"
    "Other commands:\n"
    "/future [hours] · /checker\n"
    "/markets · /watch PAIR · /unwatch PAIR · /watchall · /unwatchall · /list\n"
    "/check PAIR – current RSI/trend · /raw PAIR – raw API output\n"
    "/connect @channel · /disconnect · /help\n\n"
    "Informational only, not financial advice."
)


live_wait: set[int] = set()              # chats currently expected to paste a live signal list
live_preview: dict[int, list] = {}        # chat -> parsed signals awaiting "Start Live"
admin_wait: dict[int, str] = {}           # chat -> "grant" | "revoke" while the admin types an ID

BACK_HOME = InlineKeyboardMarkup([[btn("Back", "home", "primary")]])
async def send_backup(context, admin_id: int, kind: str) -> None:
    """Send saved data to the admin's PRIVATE chat, never to the chat where a button was pressed."""
    try:
        with tempfile.TemporaryDirectory() as folder:
            if kind == "candles":                      # large: keep the bot responsive
                parts, skipped = await asyncio.to_thread(backup.build, backup.candle_files(), folder, kind)
            else:                                      # small: read in one go so no save happens midway
                parts, skipped = backup.build(backup.data_files(), folder, "data")
            if not parts:
                await context.bot.send_message(admin_id, "No saved files found to download.")
            for number, path in enumerate(parts, 1):
                with open(path, "rb") as handle:
                    await context.bot.send_document(
                        admin_id, document=handle, filename=os.path.basename(path),
                        caption=f"💾 {kind.title()} backup · part {number}/{len(parts)}\nPrivate: do not forward.",
                        read_timeout=180, write_timeout=180)
            if skipped:
                await context.bot.send_message(admin_id, "⚠️ Too large to send: " + ", ".join(skipped)[:3500])
    except Exception:
        log.exception("Backup failed for admin %s", admin_id)
        try:
            await context.bot.send_message(admin_id, "⚠️ Backup failed. Open a private chat with the bot, "
                                                     "press Start, and check the logs.")
        except Exception:
            log.warning("Could not tell admin %s that the backup failed", admin_id)


def admin_markup() -> InlineKeyboardMarkup:
    maintenance = accounts.maintenance_mode()
    maintenance_button = btn("▶️ Resume User Access" if maintenance else "🛑 Start Maintenance",
                             "adm:maintenance_off" if maintenance else "adm:maintenance_on",
                             "success" if maintenance else "danger")
    return InlineKeyboardMarkup([
        [btn("👥 Subscribers", "adm:subs", "primary"), btn("🆕 Recent Users", "adm:users", "primary")],
        [btn("➕ Grant Access", "adm:grant", "success"), btn("➖ Revoke Access", "adm:revoke", "danger")],
        [maintenance_button],
        [btn("📉 Pair Stats", "adm:pairs", "primary")],
        [btn("✨ Shining Labels", "adm:labels", "primary")],
        [btn("📡 Feed / Socket Status", "adm:feed", "primary")],
        [btn("🩺 Diagnose Real Market", "adm:diag", "primary")],
        [btn("🔒 Toggle VIP-only", "adm:vip", "primary"), btn("📈 Backtest", "adm:bt", "primary")],
        [btn("🔥 Pair Heat Backtests", "adm:heat", "primary")],
        [btn("💾 Download Data", "adm:backup:data", "success"), btn("🕯 Download Candles", "adm:backup:candles", "primary")],
        [btn("♻️ Restart Bot", "adm:restart", "danger")],
        [btn("Back to Home", "home", "danger")],
    ])

ADMIN_BACK = InlineKeyboardMarkup([[btn("Back", "adm", "primary")]])
FEED_HEALTH_MARKUP = InlineKeyboardMarkup([
    [btn("📥 Build Quotex Candle Store", "adm:qfetch", "primary")],
    [btn("📥 Build Pocket Option Candle Store", "adm:pofetch", "primary")],
    [btn("🔄 Refresh Feed Data", "adm:feedrefresh", "success")],
    [btn("Back", "adm", "primary")],
])


async def run_backtest(msg, session, market: str = "otc", n: int = 10) -> None:
    """Admin tool: pulls history for the top-payout pairs, merges it into the local store (so history keeps
    growing beyond the feed's ~8 days), then runs every strategy out-of-sample. Edits `msg` in place."""
    last = [float("-inf")]

    async def note(text: str, markup=None, force: bool = False) -> None:
        if force or time.monotonic() - last[0] >= PROGRESS_EDIT_SECONDS:
            last[0] = time.monotonic()
            try:
                await msg.edit_text(text, reply_markup=markup)
            except Exception:
                pass

    await note(f"📈 Backtest: preparing {MARKET_NAME[market]} pairs…", force=True)
    syms = [m["symbol"] for m in signals.eligible_pairs(await markets(session), market)[:n]]
    if not syms:
        await note(f"No open {MARKET_NAME[market]} pairs with payout >= {MIN_PAYOUT:.0f}% right now.", ADMIN_BACK, True)
        return

    async def pull(sym):
        try:
            df = await signals.load_history(session, sym, 14)
            if df is not None:
                backtest.save_store(sym, df)
        except Exception as e:
            log.warning("backtest history %s failed: %s", sym, e)
        return sym

    done = 0
    for fut in asyncio.as_completed([asyncio.create_task(pull(x)) for x in syms]):
        await fut
        done += 1
        await note(f"📈 Backtest: loading history… {done}/{len(syms)} pairs")
    dfs = {x: d for x in syms if (d := backtest.load_store(x)) is not None and len(d) > 500}
    if not dfs:
        await note("Couldn't load enough history for a backtest.", ADMIN_BACK, True)
        return
    await note("📈 Backtest: running strategies…", force=True)
    results = await asyncio.to_thread(backtest.suite, dfs, backtest.Opts(min_payout=MIN_PAYOUT))
    text = await asyncio.to_thread(backtest.quick_suite, dfs, backtest.Opts(min_payout=MIN_PAYOUT))
    leaderboard = ["\n📊 OUT-OF-SAMPLE STRATEGY COMPARISON · EV / trades"]
    for row in sorted(results, key=lambda r: r["oos"].get("ev", float("-inf")), reverse=True):
        stats = row["oos"]
        if stats.get("n", 0):
            leaderboard.append(f"{row['name'].upper()}: EV {stats['ev']:+.3f} · n={stats['n']}")
        else:
            leaderboard.append(f"{row['name'].upper()}: no out-of-sample trades")
    text += "\n" + "\n".join(leaderboard)
    stored = max((d.index.max() - d.index.min()).days + 1 for d in dfs.values())
    text += (f"\n\nStored history: ~{stored} days (it grows each time this runs).\n"
             "Full options (sweeps, MTG, CSV export): python backtest.py run --help")
    await note(text[:4000], ADMIN_BACK, True)


async def run_diag(msg, session, market: str = "real", broker: str = "quotex") -> None:
    try:
        await msg.edit_text("🩺 Diagnosing… (loading a few pairs' history)")
    except Exception:
        pass
    try:
        text = await signals.diagnose(session, market, broker=broker)
    except Exception as e:
        text = f"Diagnosis failed: {e}"
    await msg.edit_text(text, reply_markup=ADMIN_BACK)


async def run_feed_status(msg, session, refresh: bool = False) -> None:
    """Admin-only live probe of API reachability, market endpoint, socket, and candle freshness."""
    try:
        await msg.edit_text("📡 Checking feed APIs and socket health…")
    except Exception:
        pass

    async def probe(broker: str) -> list[str]:
        label = "POCKET OPTION" if broker == "pocket_option" else "QUOTEX"
        data_dir = backtest.PO_DATA_DIR if broker == "pocket_option" else backtest.DATA_DIR
        lines = [f"\n{label}"]
        status_payload = {}
        try:
            status = await feed.api_get(session, "/status", broker=broker)
            status_payload = status if isinstance(status, dict) else {}
            lines.append("✅ Status API: responding")
            worker = status.get("worker") or {}
            socket = str(worker.get("socket") or "UNKNOWN")
            lines.append(f"🔌 Socket: {'✅' if socket.upper() == 'HEALTHY' else '❌'} {socket}")
            last = worker.get("last_candle_at")
            server = status.get("server_time")
            candle_fresh = None
            if last and server:
                try:
                    age = (pd.to_datetime(server, utc=True) - pd.to_datetime(last, utc=True)).total_seconds()
                    candle_fresh = 0 <= age <= feed.STALE_SECONDS
                    age_minutes = max(0, age) / 60
                    age_label = (f"clock mismatch ({age:.0f}s)" if age < 0 else
                                 f"{age:.0f}s old" if age < 120 else f"{age_minutes:.1f} min old")
                    lines.append(f"🕯 Last candle age: {'✅' if candle_fresh else '⚠️'} {age_label}")
                except Exception:
                    lines.append("🕯 Last candle age: unavailable")
            else:
                lines.append("🕯 Last candle age: unavailable")
            healthy = socket.upper() == "HEALTHY" and candle_fresh is not False
            lines.append(f"📊 Feed health: {'✅ HEALTHY' if healthy else '❌ UNHEALTHY'}")
        except Exception as e:
            lines += ["❌ Status API: failed", f"   {str(e)[:180]}", "📊 Feed health: ❌ UNHEALTHY"]
        try:
            markets_result = await feed.api_get(session, "/markets", broker=broker)
            count = len(markets_result.get("data", [])) if isinstance(markets_result, dict) else 0
            lines.append(f"🌐 Markets API: ✅ responding · {count} pairs")
        except Exception as e:
            lines.append(f"🌐 Markets API: ❌ failed · {str(e)[:120]}")
        try:
            stored = await candle_store_summary(data_dir, force=refresh)
            lines.append(f"💾 Bot candles stored: {stored['candles']:,} · {stored['pairs']:,} pairs")
            api_latest = status_payload.get("last_candle") or (status_payload.get("worker") or {}).get("last_candle_at")
            if api_latest:
                lines.append(f"🌐 API newest candle: {api_latest}")
            api_candles = status_payload.get("candles_kept")
            if api_candles is None:
                lines.append("🌐 API candles kept: unavailable")
            else:
                try:
                    api_candles = int(api_candles)
                    lines.append(f"🌐 API candles kept: {api_candles:,}")
                except (TypeError, ValueError):
                    lines.append(f"🌐 API candles kept: {api_candles}")
            if stored.get("latest"):
                lines.append(f"🗂 Bot newest stored candle: {stored['latest']} feed time")
        except Exception as e:
            lines.append(f"💾 Stored candle data: unavailable · {str(e)[:100]}")
        return lines

    results = await asyncio.gather(probe("quotex"), probe("pocket_option"))
    po_history = await pocket_option_history_progress(session, force=True)
    if po_history.get("available"):
        missing = po_history["missing"]
        history_lines = [
            "", "📚 POCKET OPTION HISTORY GATE",
            f"Ready: {po_history['ready']}/{po_history['total']} pairs · Required: {po_history['required']} trading days each",
            ("✅ All pairs meet the history requirement" if not missing and po_history["total"]
             else "🟢 Ready pairs can generate signals · remaining history builds in background"),
        ]
        if missing:
            history_lines.append("Pairs needing more history:")
            history_lines.extend(f"• {pair} ({days}/{po_history['required']} days)" for pair, days in missing)
        if not po_history["total"]:
            history_lines.append("No Pocket Option pairs returned; access remains locked.")
    else:
        history_lines = ["", "📚 POCKET OPTION HISTORY", "⚠️ History status unavailable · ready local pairs can still be used"]
    text = "\n".join(["🩺 FEED HEALTH CHECK", LINE, *results[0], *results[1],
                       "ℹ️ Totals cover different scopes; compare a pair's timestamps to verify candle sync.",
                       *history_lines, "", "Checked just now."])
    await msg.edit_text(text, reply_markup=FEED_HEALTH_MARKUP)


async def build_candle_store(msg, session, broker: str) -> None:
    """Download and persist available broker history for every feed pair."""
    label = "Pocket Option" if broker == "pocket_option" else "Quotex"
    data_dir = backtest.PO_DATA_DIR if broker == "pocket_option" else backtest.DATA_DIR
    try:
        await msg.edit_text(f"📥 Building {label} candle store…")
    except Exception:
        pass
    try:
        markets_now = await feed.get_all_markets(session, broker)
    except Exception as exc:
        await msg.edit_text(f"Couldn't load {label} pairs: {exc}", reply_markup=FEED_HEALTH_MARKUP)
        return
    pairs = sorted(markets_now)
    semaphore = asyncio.Semaphore(feed.MAX_PARALLEL)
    done = candles_added = errors = 0
    lock = asyncio.Lock()

    async def update_pair(pair: str) -> None:
        nonlocal done, candles_added, errors
        async with semaphore:
            try:
                df = await signals.load_history(session, pair, backtest.MAX_HISTORY_DAYS,
                                                broker, full_refresh=True)
                n = await asyncio.to_thread(backtest.save_store, pair, df, data_dir) if df is not None and not df.empty else 0
                async with lock:
                    candles_added += n
            except Exception as exc:
                log.warning("%s history fetch failed for %s: %s", label, pair, exc)
                async with lock:
                    errors += 1
            finally:
                async with lock:
                    done += 1
                    if done % 10 == 0 or done == len(pairs):
                        try:
                            await msg.edit_text(f"📥 Building {label} candle store…\n{done}/{len(pairs)} pairs processed · {candles_added:,} stored candle rows")
                        except Exception:
                            pass

    await asyncio.gather(*(update_pair(pair) for pair in pairs))
    _store_summary_cache.pop(data_dir, None)
    stored = await candle_store_summary(data_dir, force=True)
    await msg.edit_text(f"✅ {label} candle store updated\n{LINE}\n"
                        f"Pairs: {stored['pairs']:,}/{len(pairs):,}\nCandles: {stored['candles']:,}\n"
                        f"Fetch errors: {errors}\nNewest stored: {stored.get('latest') or 'unavailable'}",
                        reply_markup=FEED_HEALTH_MARKUP)


async def build_pocket_option_store(msg, session) -> None:
    await build_candle_store(msg, session, "pocket_option")


async def build_quotex_store(msg, session) -> None:
    await build_candle_store(msg, session, "quotex")


async def diag_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/diag [otc|real]   (admins only): why is a market giving no signals?"""
    if not _admin_only(update):
        return
    market = next((a.lower() for a in context.args if a.lower() in ("otc", "real")), "real")
    broker = "pocket_option" if any(a.lower() in ("po", "pocket", "pocket_option") for a in context.args) else "quotex"
    status = await update.message.reply_text("🩺 Diagnosing…")
    await run_diag(status, context.application.bot_data["session"], market, broker)


async def backtest_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/backtest [otc|real|both] [N pairs]   (admins only)"""
    if not _admin_only(update):
        return
    market = next((a.lower() for a in context.args if a.lower() in ("otc", "real", "both")), "otc")
    n = next((min(int(a), 40) for a in context.args if a.isdigit()), 10)
    status = await update.message.reply_text("📈 Backtest starting…")
    await run_backtest(status, context.application.bot_data["session"], market, n)


pnl_wait: dict[int, str] = {}              # chat -> "bal" | "stake" while the user types a number

PNL_MARKUP = InlineKeyboardMarkup([
    [btn("📋 Current List PNL", "pnl:list", "primary"), btn("📚 Balance by List", "pnl:lists", "primary")],
    [btn("🔄 Refresh", "pnl:refresh", "success"), btn("⚙️ Settings", "pnl:set", "primary")],
    [btn("Back to Home", "home", "danger")],
])
PNL_LIST_MARKUP = InlineKeyboardMarkup([
    [btn("🔄 Refresh", "pnl:list", "success")],
    [btn("💰 Account", "pnl", "primary"), btn("📚 All Lists", "pnl:lists", "primary")],
    [btn("Back to Home", "home", "danger")],
])
PNL_BACK = InlineKeyboardMarkup([[btn("Back", "pnl", "primary")]])
PNL_SET_MARKUP = InlineKeyboardMarkup([
    [btn("Set Start Balance", "pnl:bal", "primary"), btn("Set Stake", "pnl:stake", "primary")],
    [btn("Reset Account", "pnl:reset", "danger")],
    [btn("Back", "pnl", "primary")],
])


async def pnl_update(uid: int, list_id: int, meta: dict | None, sigs: list, session) -> list[str]:
    """Record this list's results in the Falcon MM ledger (and re-check unresolved signals of older lists);
    returns the lines to show in the checker summary."""
    if not meta or meta.get("origin") != "bot_generated":
        return []
    try:
        pnl.sync(uid, list_id, meta, sigs)
        await pnl.refresh_all(uid, session)
        return [pnl.summary_line(uid, list_id), *pnl.next_trade_lines(uid)]
    except Exception:
        log.exception("pnl sync failed")
        return []


async def pnl_view(q, chat_id: int, user, session, view: str) -> None:
    """PNL home / current-list screen. Re-checks the active list first so the figures are current."""
    note = ""
    meta, sigs = signals.load_active(chat_id)
    if sigs:
        try:
            await signals.check_signals(session, sigs)
            signals.update_active(chat_id, sigs)
        except Exception as e:
            log.warning("pnl refresh failed: %s", e)
            note = "\n\n⚠️ Couldn't refresh results (feed unavailable). Showing the last known figures."
        if meta.get("origin") == "bot_generated":
            try:
                pnl.sync(user.id, meta["id"], meta, sigs)    # record generated lists only
                await pnl.refresh_all(user.id, session)
            except Exception:
                log.exception("pnl sync failed")
    if view == "list":
        text = pnl.list_text(user.id, meta["id"]) if sigs else "No saved list yet. Generate one in Future Signals first."
        await show(q, (text + note)[:4090], PNL_LIST_MARKUP)
    else:
        await show(q, (pnl.home_text(user.id) + note)[:4090], PNL_MARKUP)


def daily_strategy_stats() -> list[dict]:
    """Collect unique settled signals for the current display date."""
    today = signals.feed_to_display(signals.now_feed()).date()
    outcomes = {}

    def add(item):
        result = item.get("result")
        if result not in ("WIN", "WIN1", "LOSS", "LOSS_TIE"):
            return
        try:
            entry = datetime.fromisoformat(item["entry"])
            if signals.feed_to_display(entry).date() != today:
                return
            key = (item.get("broker") or "quotex", item["pair"], entry.isoformat(),
                   item["side"], item.get("strategy") or "time")
        except (KeyError, TypeError, ValueError):
            return
        outcomes.setdefault(key, result in ("WIN", "WIN1"))

    try:
        with open(signals.LEARNING_DB_FILE, encoding="utf-8") as file:
            seen = json.load(file).get("seen", {})
    except (OSError, ValueError, AttributeError):
        seen = {}
    for key, result in seen.items():
        parts = key.split("|")
        if len(parts) in (4, 5):
            broker, pair, entry, side = parts[:4]
            add(dict(broker=broker, pair=pair, entry=entry, side=side,
                     strategy=parts[4] if len(parts) == 5 else "time", result=result))
    for uid, saved in signals._db().items():
        try:
            chat = signals._chat({uid: saved}, int(uid))
        except (ValueError, TypeError):
            continue
        for group in chat.get("lists", []):
            for item in group.get("signals", []):
                add(item)
    for ledger in pnl._load().values():
        if isinstance(ledger, dict):
            for group in ledger.get("lists", {}).values():
                for item in group.get("signals", []):
                    add(item)
    for session in live._load().values():
        if isinstance(session, dict) and "user_id" in session:
            for item in session.get("items", []):
                if item.get("status") in ("pending", "sent"):
                    add(item)
    grouped = {}
    for (broker, pair, entry, side, strategy), win in outcomes.items():
        counts = grouped.setdefault((broker, pair, strategy), [0, 0])
        counts[0 if win else 1] += 1
    return [dict(broker=b, pair=p, strategy=s, wins=w, losses=l)
            for (b, p, s), (w, l) in grouped.items()]


def rank_counts(rows, keys):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        counts = grouped.setdefault(key, [0, 0])
        counts[0] += row["wins"]
        counts[1] += row["losses"]
    result = [dict(zip(keys, key), wins=w, losses=l) for key, (w, l) in grouped.items()]
    return sorted(result, key=lambda r: (-r["wins"] / (r["wins"] + r["losses"]),
                                         -(r["wins"] + r["losses"]), tuple(r[k] for k in keys)))


def accuracy_text(row):
    w, l = row["wins"], row["losses"]
    return f"{100 * w / (w + l):.1f}% ({w}W / {l}L)"


def strategy_day_text():
    rows = daily_strategy_stats()
    strategies = rank_counts(rows, ("strategy",))
    today = signals.feed_to_display(signals.now_feed()).date()
    lines = [f"🎯 STRATEGY OF THE DAY · {today:%Y-%m-%d}", LINE]
    if not strategies:
        lines.append("No settled trades recorded today.")
    else:
        best = strategies[0]
        lines += [f"🏆 {strategy_label(best['strategy'])}", accuracy_text(best),
                  f"Settled trades: {best['wins'] + best['losses']}", "", "📊 TODAY'S STRATEGY RANKING"]
        for i, row in enumerate(strategies, 1):
            lines.append(f"{i}. {strategy_label(row['strategy'])} · {accuracy_text(row)}")
    for broker, label in (("quotex", "QUOTEX"), ("pocket_option", "POCKET OPTION")):
        lines += ["", f"🔥 TOP 5 PAIRS · {label}"]
        ranked = rank_counts([r for r in rows if r["broker"] == broker], ("pair", "strategy"))
        used = set()
        for row in ranked:
            if row["pair"] in used:
                continue
            used.add(row["pair"])
            lines.append(f"{len(used)}. {row['pair']} · {strategy_label(row['strategy'])} · {accuracy_text(row)}")
            if len(used) == 5:
                break
        if not used:
            lines.append("No settled trades today.")
    lines += ["", "Ranked by win rate, then settled trade count. Small samples can be misleading."]
    return "\n".join(lines)[:4090]


def strategy_day_menu():
    today = signals.feed_to_display(signals.now_feed()).date()
    return (f"🎯 STRATEGY OF THE DAY · {today:%Y-%m-%d}\n{LINE}\n"
            "Choose a signal source to view today's strategy results.")


def strategy_day_rows(source):
    """Rank today's settled signals separately for each source and saved configuration."""
    today = signals.feed_to_display(signals.now_feed()).date()
    groups, seen = {}, set()

    def add(item, settings):
        result = item.get("result")
        if result not in ("WIN", "WIN1", "LOSS", "LOSS_TIE"):
            return
        try:
            entry = datetime.fromisoformat(item["entry"])
            if signals.feed_to_display(entry).date() != today:
                return
            broker = item.get("broker") or "quotex"
            strategy = item.get("strategy") or "unknown"
            identity = (broker, item["pair"], entry, item["side"], strategy)
        except (KeyError, TypeError, ValueError):
            return
        if identity in seen:
            return
        seen.add(identity)
        key = (broker, strategy, *settings)
        counts = groups.setdefault(key, [0, 0])
        counts[0 if result in ("WIN", "WIN1") else 1] += 1

    if source == "live":
        for sess in live._load().values():
            if not isinstance(sess, dict) or "items" not in sess:
                continue
            meta = sess.get("meta") or {}
            mode = ("Falcon Eye Scan" if meta.get("scan_mode") == "falcon" else
                    "Micro Trend Scan" if meta.get("scan_mode") == "micro" else
                    "Deep Scan" if meta.get("scan_mode") == "deep" else
                    "Advance Scan" if meta.get("scan_mode") == "advance" else
                    "Pro Scan" if meta.get("scan_mode") == "pro" else
                    "Fast Scan" if meta.get("scan_mode") == "fast" else "Manual / unknown")
            market = meta.get("market", "both" if meta.get("auto_session") else "unknown")
            payout = "No minimum" if market == "real" else (
                f"OTC ≥ {max(80, meta.get('min_payout') or 80)}%" if market in ("otc", "both") else "Unknown")
            pressure = ("ON" if pressure_on(meta) else "OFF") if meta.get("auto_session") else "Unknown"
            for item in sess["items"]:
                if item.get("status") == "sent":
                    add(item, (mode, market, payout, pressure))
    else:
        for uid, saved in signals._db().items():
            try:
                lists = signals._chat({uid: saved}, int(uid)).get("lists", [])
            except (TypeError, ValueError):
                continue
            for group in lists:
                if group.get("origin") != "bot_generated":
                    continue
                meta = group.get("report_settings") or {}
                mode = {"normal": "Normal Scan", "pro_auto": "Pro Auto", "pro_manual": "Pro Manual"}.get(
                    meta.get("scan_mode"), "Unknown")
                payout = f"≥ {meta['min_payout']:g}%" if meta.get("min_payout") is not None else "Unknown"
                direction = group.get("direction_scan") or {}
                pressure = ("ON" if direction["pressure"] else "OFF") if "pressure" in direction else "Not configured"
                for item in group.get("signals", []):
                    add(item, (mode, group.get("market") or "unknown", payout, pressure))
    rows = [dict(broker=k[0], strategy=k[1], mode=k[2], market=k[3], payout=k[4],
                 pressure=k[5], wins=v[0], losses=v[1]) for k, v in groups.items()]
    return sorted(rows, key=lambda r: (-r["wins"] / (r["wins"] + r["losses"]),
                                      -(r["wins"] + r["losses"]), r["broker"], r["strategy"]))


def strategy_day_view(source, page=0):
    rows = strategy_day_rows(source)
    pages = max(1, (len(rows) + 5) // 6)
    page = max(0, min(page, pages - 1))
    title = "LIVE SESSION" if source == "live" else "FUTURE SIGNALS"
    today = signals.feed_to_display(signals.now_feed()).date()
    lines = [f"🎯 STRATEGY OF THE DAY · {title}", f"📅 {today:%Y-%m-%d}", LINE]
    for index, row in enumerate(rows[page * 6:(page + 1) * 6], page * 6 + 1):
        label = "Unknown strategy" if row["strategy"] == "unknown" else strategy_label(row["strategy"])
        lines += [f"{index}. {label} · {accuracy_text(row)}",
                  f"   {row['broker'].replace('_', ' ').title()} · {row['mode']}",
                  f"   Market: {row['market'].upper()} · Payout: {row['payout']}",
                  f"   Pressure: {row['pressure']}", ""]
    if not rows:
        lines.append("No settled trades recorded today for this source.")
    else:
        lines.append(f"Page {page + 1}/{pages} · Ranked by win rate, then trade count.")
    buttons = []
    if pages > 1:
        buttons.append([btn("‹ Previous", f"strategyday:{source}:{page - 1}", "primary")] if page else [])
        buttons[-1].extend([btn("Next ›", f"strategyday:{source}:{page + 1}", "primary")] if page + 1 < pages else [])
        if not buttons[-1]:
            buttons.pop()
    buttons += [[btn("🔄 Refresh", f"strategyday:{source}:{page}", "success")],
                [btn("Back", "strategyday", "danger")]]
    return "\n".join(lines), InlineKeyboardMarkup(buttons)


def recommended_rows(st):
    strategy = st.get("strategy", "auto")
    rows = [r for r in daily_strategy_stats()
            if r["broker"] == st["broker"] and r["pair"] in st["elig"]
            and (strategy == "auto" or r["strategy"] == strategy)]
    ranked = rank_counts(rows, ("pair", "strategy"))
    unique = {}
    for row in ranked:
        unique.setdefault(row["pair"], row)
    return list(unique.values())[:5]


async def performance_view(q, user, session) -> None:
    """Refresh saved outcomes and present a concise performance overview."""
    note = ""
    try:
        await pnl.refresh_all(user.id, session)
    except Exception as e:
        log.warning("performance refresh failed: %s", e)
        note = "\n\n⚠️ Couldn't refresh unresolved results; showing the last saved figures."
    a = pnl.account(user.id)
    r = pnl.replay(a)
    settled = r["wins"] + r["losses"]
    direct = sum(row["direct"] for row in r["rows"])
    mtg = sum(row["mtg"] for row in r["rows"])
    pending = sum(row["pending"] for row in r["rows"])
    skipped = sum(row["skipped"] for row in r["rows"])
    roi = r["pnl"] / r["start"] * 100 if r["start"] else 0.0
    lines = ["📊 FALCON EYE PERFORMANCE", LINE,
             f"💵 Simulated balance: {pnl.money(r['balance'])}",
             f"📈 Net PNL: {pnl.signed(r['pnl'])} ({roi:+.1f}%)",
             f"🎯 Settled: {r['trades']} · Wins {r['wins']} · Losses {r['losses']} · Ties {r['ties']}",
             f"✅ Direct wins: {direct} · 🔁 MTG wins: {mtg}",
             f"📉 Win rate: {pnl._rate(r['wins'], r['losses'])}",
             f"📚 Saved lists: {len(r['rows'])} · Pending: {pending} · Skipped: {skipped}",
             f"⛰ Peak: {pnl.money(r['peak'])} · Max drawdown: {pnl.money(r['max_dd'])}"]
    if r["blocked"]:
        lines.append("⏳ Pending results may change later figures.")
    lines += [LINE, "Based on checked signal history and demo PNL settings."]
    markup = InlineKeyboardMarkup([
        [btn("🔄 Refresh", "performance", "success"), btn("💰 PNL Details", "pnl", "primary")],
        [btn("📈 Strategy Performance Monitor", "mon:both:14:all", "primary")],
        [btn("📚 Balance by List", "pnl:lists", "primary")],
        [btn("Back to Home", "home", "danger")],
    ])
    await show(q, ("\n".join(lines) + note)[:4090], markup)


async def monitor_view(q, broker="both", days=14, strategy="all"):
    records = monitor.records(days)
    brokers = ("quotex", "pocket_option") if broker == "both" else (broker,)
    lines = [f"📈 STRATEGY PERFORMANCE · {days} DAYS", LINE,
             "Recorded outcomes · flat 1-unit entry · "
             f"{pnl.MULT:g}x MTG", ""]
    buttons = []
    for b in brokers:
        subset = [r for r in records if r["broker"] == b]
        strategies = sorted({r["strategy"] for r in subset})
        if strategy != "all":
            subset = [r for r in subset if r["strategy"] == strategy]
        stats = monitor.summarize(subset, pnl.MULT)
        lines += [b.replace("_", " ").upper() + (f" · {strategy.upper()}" if strategy != "all" else ""),
                  *monitor.describe(stats)]
        if broker != "both" and strategy == "all" and strategies:
            lines += ["", "Strategies"]
            for name in strategies:
                s = monitor.summarize([r for r in subset if r["strategy"] == name], pnl.MULT)
                lines.append(f"{name.upper()} · {monitor.rate(s['direct'] + s['mtg'], s['decided'])} "
                             f"({s['direct'] + s['mtg']}W / {s['losses'] + s['mtg_doji']}L)")
                buttons.append([btn(name.replace("_", " ").title(), f"mon:{b}:{days}:{name}", "primary")])
        lines.append("")
    lines += ["Entry dojis refund the stake. An MTG doji refunds that leg only.",
              "PNL is modeled from recorded payouts. Results without a payout are excluded.",
              "Pre-entry rate uses generated lists timestamped before entry."]
    buttons += [[btn("Quotex", f"mon:quotex:{days}:all", "primary"),
                 btn("Pocket Option", f"mon:pocket_option:{days}:all", "primary")],
                [btn(f"{n} days", f"mon:{broker}:{n}:all", "success" if n == days else "primary")
                 for n in (7, 14, 30)],
                [btn("Both Brokers", f"mon:both:{days}:all", "primary"),
                 btn("🔄 Refresh", f"mon:{broker}:{days}:{strategy}", "success")],
                [btn("Back to Performance", "performance", "danger")]]
    await show(q, "\n".join(lines)[:4090], InlineKeyboardMarkup(buttons))


def top_falcons_text() -> str:
    """Build today's leaderboard from unique saved-checker and posted live signals."""
    today = signals.feed_to_display(signals.now_feed()).date()
    outcomes: dict[str, dict[tuple, str]] = {}

    def add_signal(uid, item, require_sent: bool = False) -> None:
        if require_sent and item.get("status") not in ("pending", "sent"):
            return
        paid = float(item.get("payout") or 0)
        low_payout = paid < 80 and (paid > 0 or item.get("pair", "").lower().endswith("_otc"))
        if item.get("result") == "AVOID" or low_payout:
            return
        try:
            entry = datetime.fromisoformat(item["entry"])
            if signals.feed_to_display(entry).date() != today:
                return
        except (KeyError, TypeError, ValueError):
            return
        broker = item.get("broker", "quotex")
        key = (broker, item.get("pair", ""), entry.isoformat(), item.get("side", ""))
        result = item.get("result") or "PENDING"
        user_outcomes = outcomes.setdefault(str(uid), {})
        settled_codes = {"WIN", "WIN1", "LOSS", "LOSS_TIE", "TIE", "DOJI"}
        if user_outcomes.get(key) in settled_codes and result not in settled_codes:
            return
        user_outcomes[key] = result

    db = signals._db()
    for uid, saved in db.items():
        if str(uid).startswith("_"):
            continue
        try:
            chat = signals._chat(db, int(uid))
        except (TypeError, ValueError):
            continue
        for saved_list in chat.get("lists", []):
            for item in saved_list.get("signals", []):
                add_signal(uid, item)

    # PNL keeps checked lists beyond the shorter Saved Lists window, preserving today's totals.
    for uid, ledger in pnl._load().items():
        if str(uid).startswith("_") or not isinstance(ledger, dict):
            continue
        for saved_list in ledger.get("lists", {}).values():
            for item in saved_list.get("signals", []):
                add_signal(uid, item)

    for session in live._load().values():
        if not isinstance(session, dict) or "user_id" not in session:
            continue
        for item in session.get("items", []):
            add_signal(session["user_id"], item, require_sent=True)

    user_records = {str(uid): rec for uid, rec in accounts.users_summary()["recent"]}
    ranked = []
    for uid, items in outcomes.items():
        codes = list(items.values())
        wins = sum(code in ("WIN", "WIN1", "TIE", "DOJI", "LOSS_TIE") for code in codes)   # doji = win
        losses = sum(code == "LOSS" for code in codes)
        total = len(codes)
        settled = wins + losses
        pending = total - settled
        rate = wins / settled * 100 if settled else 0.0
        record = user_records.get(uid, {})
        name = " ".join(str(record.get("name") or f"User {uid}").split())[:60]
        username = record.get("username")
        ranked.append({"uid": uid, "name": name, "username": username, "total": total,
                       "wins": wins, "losses": losses, "pending": pending, "rate": rate})
    ranked.sort(key=lambda row: (-row["wins"], -row["rate"], -row["total"], row["uid"]))

    lines = [f"🏆 TOP 10 FALCONS · {today:%Y-%m-%d}", LINE,
             "Ranked by today's recorded wins · pending signals shown separately."]
    for rank, row in enumerate(ranked[:10], 1):
        username = "@" + row["username"] if row["username"] else "username not recorded yet"
        lines += [f"\n{rank}. 👻 {row['name']}  {username}",
                  f"📊 Total: {row['total']} · Win rate: {row['rate']:.1f}%",
                  f"✅ Wins: {row['wins']} · ❌ Losses: {row['losses']} · ⏳ Pending: {row['pending']}",
                  f"🆔 Telegram ID: {row['uid']}"]
    if not ranked:
        lines += ["\nNo recorded signals for today yet."]
    return "\n".join(lines)[:3900]


TOP_FALCONS_MARKUP = InlineKeyboardMarkup([
    [btn("🔄 Refresh", "topfalcons", "success")],
    [btn("Back to Home", "home", "danger")],
])


async def refresh_top_falcon_profiles(bot, text: str) -> None:
    """Fill missing usernames from Telegram chat profiles where available."""
    user_ids = [int(x) for x in re.findall(r"🆔 Telegram ID: (\d+)", text)]
    missing = [uid for uid in user_ids if not accounts.get(uid).get("username")]
    if not missing:
        return
    results = await asyncio.gather(
        *(asyncio.wait_for(bot.get_chat(uid), timeout=4) for uid in missing),
        return_exceptions=True)
    for uid, profile in zip(missing, results):
        if isinstance(profile, Exception):
            continue
        name = " ".join(x for x in (profile.first_name, profile.last_name) if x)
        accounts.update_profile(uid, name, profile.username)


async def refresh_subscriber_profiles(bot) -> None:
    """Fetch missing display names for subscribers whose IDs were granted manually."""
    subs = accounts.all_subscribers()
    missing = [int(uid) for uid, rec in subs.items() if not str(rec.get("name") or "").strip()
               or str(rec.get("name") or "").strip() == "?"]
    if not missing:
        return
    results = await asyncio.gather(
        *(asyncio.wait_for(bot.get_chat(uid), timeout=4) for uid in missing),
        return_exceptions=True)
    for uid, profile in zip(missing, results):
        if isinstance(profile, Exception):
            log.info("Could not fetch Telegram profile for subscriber %s: %s", uid, profile)
            continue
        name = " ".join(x for x in (profile.first_name, profile.last_name) if x).strip()
        accounts.update_profile(uid, name, profile.username)


def admin_text() -> str:
    sm = accounts.users_summary()
    running = live.active_sessions()
    pend = sum(live.pending_count(x["id"]) for x in running)
    mode = "VIP ONLY" if accounts.require_vip() else "OPEN (everyone)"
    maintenance = "🔴 ON · regular users blocked" if accounts.maintenance_mode() else "🟢 OFF · user access enabled"
    persistent = bool(os.getenv("BOT_DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH"))
    storage_status = ("✅ Persistent data volume detected" if persistent else
                      "⚠️ No persistent volume · Railway redeploys can reset member access")
    return ("🛠 ADMIN PANEL\n" + LINE + "\n"
            f"👥 Users seen: {sm['total']}\n"
            f"⭐ Active subscribers: {sm['active']} · Expired: {sm['expired']}\n"
            f"🔒 Access mode: {mode}\n"
            f"🧰 Maintenance: {maintenance}\n"
            f"💾 Member database: {storage_status}\n"
            f"📡 Live sessions: {len(running)} ({pend} signals pending)\n" + LINE)


def subs_text() -> str:
    subs = accounts.all_subscribers()
    rows = []
    for u, r in list(subs.items())[:40]:
        plan, st, exp = accounts.status(int(u))
        rows.append(f"{r.get('name') or 'Name unavailable'} · {u}\n   {plan} · {st} · {exp}")
    return "👥 SUBSCRIBERS\n" + LINE + "\n" + ("\n".join(rows) or "No subscribers yet.")


def users_text() -> str:
    rec = accounts.users_summary()["recent"][:15]
    rows = [f"{r.get('name', '?')} · {u} · {accounts.status(int(u))[0]}" for u, r in rec]
    return "🆕 RECENT USERS\n" + LINE + "\n" + ("\n".join(rows) or "Nobody yet.") + "\n\nTap ➕ Grant Access and send: USER_ID lifetime"


def live_preview_text(sigs: list, channel_title: str) -> tuple[str, int]:
    now = signals.now_feed()
    ok = [x for x in sigs if live.classify_entry(x.entry, now) == "ok"]
    lines = ["📡 LIVE PREVIEW", LINE,
             f"📣 {channel_title} · {len(ok)} to post · {len(sigs) - len(ok)} already passed",
             f"⏱ Each signal is posted {live.LEAD_SECONDS}s before its entry ({signals.tz_label()})", LINE]
    for x in sorted(sigs, key=lambda y: y.entry):
        t = signals.feed_to_display(datetime.fromisoformat(x.entry)).strftime("%H:%M")
        mark = "✅" if live.classify_entry(x.entry, now) == "ok" else "⏭"
        lines.append(f"{mark} {t}  {(x.name or x.pair).upper()}  {x.side}")
    return "\n".join(lines)[:3900], len(ok)


def report_user_name(user_id, saved_name=None):
    if saved_name and str(saved_name).strip() == str(user_id):
        saved_name = None
    name = saved_name or accounts.get(user_id).get("name") or "Unknown user"
    return " ".join(str(name).split())[:60] or "Unknown user"


def report_user_line(user_id, saved_name=None):
    return f"👤 {report_user_name(user_id, saved_name)}"


def matching_generated_list(user_id: int, sigs: list) -> dict | None:
    """Find a saved generated list containing the live-session signals, to avoid double-counting PNL."""
    keys = {(s.pair, s.entry, s.side.upper()) for s in sigs}
    if not keys:
        return None
    matches = []
    for saved in signals.list_saved(user_id):
        if saved.get("origin") != "bot_generated" or not saved.get("list_uid"):
            continue
        saved_keys = {(x.get("pair"), x.get("entry"), str(x.get("side", "")).upper())
                      for x in saved.get("signals", [])}
        if keys.issubset(saved_keys):
            matches.append(saved)
    return min(matches, key=lambda item: len(item.get("signals", []))) if matches else None


async def sync_live_pnl(sid: int, session) -> list[str]:
    """Record live-session outcomes in the user's Falcon MM ledger and return next-stake guidance."""
    sess = live.get(sid)
    if not sess:
        return []
    user_id = int(sess["user_id"])
    live_items = [item for item in sess.get("items", [])
                  if item.get("status") in ("sent", "pending")]
    live_signals = [signals.Signal(
        item["pair"], item["entry"], item["side"], name=item.get("name", ""),
        broker=item.get("broker", "quotex"), payout=float(item.get("payout") or signals.DEFAULT_PAYOUT),
        result=item.get("result") or "PENDING", mtg_side=item.get("mtg_side", "")) for item in live_items]
    if not live_signals:
        return []

    meta = sess.get("meta") or {}
    source_uid = meta.get("pnl_source_list_uid")
    source = next((row for row in signals.list_saved(user_id)
                   if source_uid and row.get("list_uid") == source_uid), None)
    if source:
        source_signals = [signals.Signal(**row) for row in source.get("signals", [])]
        live_results = {(item["pair"], item["entry"], str(item["side"]).upper()): item
                        for item in live_items}
        for signal in source_signals:
            linked = live_results.get((signal.pair, signal.entry, signal.side.upper()))
            if linked and linked.get("result"):
                signal.result = linked["result"]
                if linked.get("payout") is not None:
                    signal.payout = float(linked["payout"])
        signals.update_saved_list(user_id, source_uid, source_signals)
        pnl.sync(user_id, int(source["id"]), source, source_signals)
    else:
        entries = sorted(datetime.fromisoformat(item.entry) for item in live_signals)
        meta = {"id": -int(sid), "origin": "bot_generated", "list_uid": f"live-session-{sid}",
                "window": [entries[0].isoformat(), (entries[-1] + timedelta(minutes=1)).isoformat()]}
        pnl.sync(user_id, -int(sid), meta, live_signals)
    try:
        await pnl.refresh_all(user_id, session)
    except Exception:
        log.exception("Falcon MM refresh failed for live session %s", sid)
    balance = pnl.replay(pnl.account(user_id))["balance"]      # includes the result just recorded
    return [f"💵 Balance: {pnl.money(balance)}", *pnl.next_trade_lines(user_id)]


def schedule_live(app, sid: int, idx: int) -> None:
    """Schedule the post. The result check is scheduled after delivery succeeds."""
    it = live.item(sid, idx)
    if not it or it["status"] != "pending":
        return
    app.job_queue.run_once(live_job, when=live.delay_for(it, signals.now_feed()),
                           data={"sid": sid, "idx": idx}, name=f"live:{sid}:{idx}",
                           job_kwargs={"misfire_grace_time": None})   # run late rather than never
    prepare_live_chart(app, sid, idx)
    if it.get("pressure_only"):
        app.job_queue.run_repeating(pressure_watch_job, interval=PRESSURE_SECONDS, first=1,
                                    data={"sid": sid, "idx": idx}, name=f"pressure:{sid}:{idx}")


def schedule_result(app, sid: int, idx: int, attempt: int = 0, delay: float | None = None) -> None:
    it = live.item(sid, idx)
    if not it:
        return
    when = live.result_delay(it, signals.now_feed()) if delay is None else delay
    app.job_queue.run_once(result_job, when=when, data={"sid": sid, "idx": idx, "attempt": attempt},
                           name=f"liveres:{sid}:{idx}:{attempt}",
                           job_kwargs={"misfire_grace_time": None})


class AdvanceNoticeExpired(Exception):
    pass


def check_advance_notice(item):
    if (item.get("advance_scan") or item.get("deep_scan") or item.get("micro_scan")
            or item.get("falcon_scan") or item.get("auto_heat_scan")) and (
            datetime.fromisoformat(item["entry"]) - signals.now_feed()).total_seconds() < 25:     # posting starts at 37 s: allow for checks and sending
        raise AdvanceNoticeExpired


def add_first_trade_amount(caption: str, sess: dict, it: dict) -> str:
    """The first tradable signal of a session also says how much to stake."""
    if it.get("ignored") or any(x.get("status") == "sent" and not live.is_ignored(x) for x in sess["items"]):
        return caption
    try:
        uid = sess["user_id"]
        payout = float(it.get("payout") or 0) or None
        balance = pnl.replay(pnl.account(uid))["balance"]
        lines = [line.replace("Next trade", "Trade amount") for line in pnl.next_trade_lines(uid, payout)]
        extra = "\n".join([caption, "", "💰 FIRST TRADE", f"💵 Balance: {pnl.money(balance)}", *lines])
        return extra if len(extra.encode("utf-16-le")) // 2 <= 1024 else caption   # photo caption limit
    except Exception:
        log.exception("Couldn't add the first trade amount for user %s", sess.get("user_id"))
        return caption


MTG_CHECK_SECOND = 55       # read the entry candle ~5 seconds before it closes


def schedule_mtg_check(app, sid: int, idx: int, it: dict) -> None:
    due = datetime.fromisoformat(it["entry"]) + timedelta(seconds=MTG_CHECK_SECOND)
    delay = (due - signals.now_feed()).total_seconds()
    if delay > 0 and not it.get("ignored"):      # nothing to advise on an AVOID signal
        app.job_queue.run_once(mtg_direction_job, delay, data={"sid": sid, "idx": idx},
                               name=f"mtgdir:{sid}:{idx}", job_kwargs={"misfire_grace_time": 5})


async def mtg_direction_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Pressure against the signal at second 55: MTG goes the other way. Otherwise it stays."""
    sid, idx = context.job.data["sid"], context.job.data["idx"]
    sess = live.get(sid)
    it = sess["items"][idx] if sess else None
    if not it or it.get("status") != "sent" or it.get("result") or it.get("ignored"):
        return
    entry = datetime.fromisoformat(it["entry"])
    close = entry + timedelta(minutes=1)
    broker = it.get("broker", "quotex")
    side = str(it["side"]).upper()
    report = "no fresh running candle from /tick, so nothing could be checked"
    try:
        while entry <= signals.now_feed() < close - timedelta(seconds=1):
            candle = await asyncio.wait_for(forming_candle(context.application.bot_data["session"],
                                                           broker, it["pair"]), 3)
            if candle is None:
                await asyncio.sleep(1)
                continue
            agrees, detail = candle_agrees(candle, side)
            pressure = ("PUT" if side == "CALL" else "CALL") if agrees else side
            values = " ".join(f"{n[0].upper()} {float(candle[n]):.5f}" for n in ("open", "high", "low", "close"))
            report = f"pressure {pressure}, signal {side} ({values})"
            if pressure not in ("CALL", "PUT") or pressure == side:
                report += " → no change"
                if signals.now_feed() < close:
                    await context.bot.send_message(
                        sess["channel_id"],
                        f"🔎 MTG CHECK · {it['name'].upper()}\n{detail}\n"
                        f"✅ MTG stays {side} {'⬆️' if side == 'CALL' else '⬇️'}")
            elif signals.now_feed() >= close:
                report += " → too late, candle already closed"
            else:
                arrow = "⬆️" if pressure == "CALL" else "⬇️"
                await context.bot.send_message(
                    sess["channel_id"],
                    f"🔄 MTG DIRECTION CHANGE\n{signals.LINE}\nASSET    {it['name'].upper()}\n"
                    f"ENTRY    {side}\nMTG      {pressure} {arrow}\n{detail}\n"
                    f"TIME     {signals.feed_to_display(close):%H:%M}\n{signals.LINE}\n"
                    f"Only if the entry loses: take MTG as {pressure}.")
                live.update_item(sid, idx, mtg_side=pressure)   # result is scored with the direction sent
                report += f" → MTG changed to {pressure}"
            break
    except Exception as e:
        report = f"check failed ({type(e).__name__}: {e})"
        log.warning("MTG direction check failed for session %s signal %s", sid, idx, exc_info=True)
    log.info("MTG check session %s signal %s %s: %s", sid, idx, it["pair"], report)


async def current_trend(session, pair: str, broker: str) -> tuple[str | None, bool, bool]:
    """(1-minute Supertrend direction, candle close to the line, running candle included).

    /candles returns closed candles only, so the running one is added from /tick."""
    payload = await feed.api_get(session, "/candles", broker=broker, pair=pair, count=100)
    frame = feed.parse_candles(payload, broker)
    if frame is None or frame.empty:
        return None, False, False
    included = False
    try:
        running = await forming_candle(session, broker, pair)
        if running is not None and running.name == frame.index.max() + pd.Timedelta(minutes=1):
            row = pd.DataFrame([running.to_dict()], index=[running.name])
            frame, included = pd.concat([frame, row]), True
    except Exception as exc:
        log.warning("Trend check: no running candle for %s: %r", pair, exc)
    return (*supertrend.state(frame.sort_index()), included)


async def against_trend(context, sess: dict, it: dict) -> bool:
    """Trend Check ON: skip a signal that goes against the 1-minute Supertrend. Tells the channel."""
    side = str(it["side"]).upper()
    try:
        trend, near, running = await asyncio.wait_for(current_trend(
            context.application.bot_data["session"], it["pair"], it.get("broker", "quotex")), 5)
    except Exception as exc:
        log.warning("Trend check failed for %s: %r", it["pair"], exc)
        trend, near, running = None, False, False
    skip = trend is not None and (trend != side or near)
    note = ("trend could not be read → posted" if trend is None else
            f"signal {side}, Supertrend {'🟢 GREEN' if trend == 'CALL' else '🔴 RED'}{'' if running else ' (closed candles only)'} "
            f"{'near the line ' if near else ''}→ {'skipped' if skip else 'posted'}")
    log.info("Trend check %s: %s", it["pair"], note)
    if trend is not None:                                   # channel only; an unread trend is just logged
        colour = "🟢 GREEN" if trend == "CALL" else "🔴 RED"
        reason = "against trend" if trend != side else "candle too close to Supertrend line"
        verdict = f"❌ {side} signal skipped ({reason})" if skip else f"✅ {side} signal confirmed"
        try:
            await asyncio.wait_for(context.bot.send_message(
                sess["channel_id"],
                f"📈 TREND CHECK\n{signals.LINE}\nASSET    {it['name'].upper()}\n"
                f"SUPERTREND  {colour}\n{verdict}\n{signals.LINE}"), 2)
        except Exception:
            log.warning("Couldn't send the trend check", exc_info=True)
    return skip


_posting_signals = set()
_live_charts = {}
_chart_render_slot = asyncio.Semaphore(1)
_background_posts = set()


def background_post(coro):
    task = asyncio.create_task(coro)
    _background_posts.add(task)

    def finished(done):
        _background_posts.discard(done)
        if not done.cancelled() and done.exception():
            log.warning("Background channel task failed: %s", done.exception())

    task.add_done_callback(finished)
    return task


def live_chart_key(item, sess):
    return (item.get("side"), item.get("payout"), item.get("mtg_side"),
            (sess.get("meta") or {}).get("chart_theme"),
            bool((sess.get("meta") or {}).get("trend_check")))


def prepare_live_chart(app, sid, idx):
    """Start chart work ahead of the scheduled post without blocking it."""
    sess, item = live.get(sid), live.item(sid, idx)
    if not sess or not item or (sess.get("meta") or {}).get("message_mode") == "text":
        return None
    if item.get("ignored"):
        return None
    key = (sid, idx)
    signature = live_chart_key(item, sess)
    cached = _live_charts.get(key)
    if cached and cached[0] == signature:
        return cached[1]

    async def render():
        try:
            broker = item.get("broker", "quotex")
            payload = await asyncio.wait_for(
                feed.api_get(app.bot_data["session"], "/candles",
                             pair=item["pair"], count=60, broker=broker), 8)
            candles = feed.parse_candles(payload, broker)
            if candles is None or candles[["open", "close"]].dropna().empty:
                raise ValueError("feed returned no usable OHLC candles")
            async with _chart_render_slot:
                return await asyncio.to_thread(chart.render_signal_chart, candles, item, sess)
        except Exception:
            log.exception("Chart preparation failed for session %s signal %s", sid, idx)
            return None

    task = background_post(render())
    _live_charts[key] = (signature, task)

    def expire():
        if _live_charts.get(key, (None, None))[1] is task:
            _live_charts.pop(key, None)

    asyncio.get_running_loop().call_later(300, expire)
    return task


async def send_chart_reply(bot, channel, message_id, task, entry, sid, idx):
    photo = await asyncio.shield(task)
    if photo is None or signals.now_feed() >= datetime.fromisoformat(entry):
        return
    photo.seek(0)
    await bot.send_photo(channel, photo=InputFile(photo, filename="falcon-eye.png"),
                         caption="📊 Signal chart", reply_to_message_id=message_id,
                         allow_sending_without_reply=False)
    log.info("Chart reply posted for session %s signal %s", sid, idx)


class DeliveryUnconfirmed(Exception):
    """Telegram may have accepted the message before the connection failed."""


async def hide_post_banner(bot, sid):
    await update_banner(bot, sid, hide=True)


async def send_post_details(bot, sess, item, sticker):
    """Send optional notices after the signal itself has been delivered."""
    try:
        if sticker:
            await bot.send_sticker(sess["channel_id"], sticker)
        if not item.get("pressure_done"):
            return
        buyers, side, original = item.get("buy_pct"), str(item["side"]).upper(), item.get("checked_side")
        if buyers is None:
            await bot.send_message(sess["user_id"], f"🔎 Pressure check · {item['name']}: {item.get('pressure_report')}")
            return
        against = 100 - buyers if original == "CALL" else buyers
        result = (f"🔄 FLIPPED  {original} → {side}" if side != original
                  else f"✅ DIRECTION  {side} (unchanged)")
        if side == original and against >= FLIP_PRESSURE_PERCENT:
            result += "\nNot flipped: candle colour, body and wick did not all agree"
        await bot.send_message(
            sess["channel_id"],
            f"🔎 PRESSURE CHECK\n{signals.LINE}\nASSET    {item['name'].upper()}\n"
            f"🟢 Buyers {buyers}%  ·  🔴 Sellers {100 - buyers}%\n"
            f"{item.get('candle_detail') or ''}\n{result}\n{signals.LINE}")
    except Exception:
        log.warning("Could not send optional signal details", exc_info=True)


async def announce_queued_signal(bot, sid, idx):
    """Tell channel members when the next signal is scheduled to be posted."""
    sess, item = live.get(sid), live.item(sid, idx)
    if not sess or not item:
        return
    when = signals.feed_to_display(datetime.fromisoformat(item["post_at"]))
    try:
        await asyncio.wait_for(bot.send_message(
            sess["channel_id"], f"📡 Next signal queued.\nPosting at {when:%H:%M:%S} ({signals.tz_label()}).",
            disable_notification=True), 3)
    except Exception:
        log.warning("Could not announce queued signal %s/%s", sid, idx, exc_info=True)


async def send_live_signal(bot, channel, caption, item, photo=None):
    deadline = datetime.fromisoformat(item["entry"]) - timedelta(seconds=live.LATE_GRACE)
    for attempt in range(3):
        remaining = (deadline - signals.now_feed()).total_seconds()
        if remaining <= 0:
            raise AdvanceNoticeExpired
        try:
            return await asyncio.wait_for(
                labels.send(bot, "signal", channel, caption, item, photo), min(10, remaining))
        except RetryAfter as exc:
            delay = exc.retry_after
            seconds = delay.total_seconds() if isinstance(delay, timedelta) else float(delay)
            if attempt == 2 or seconds + 1 >= (deadline - signals.now_feed()).total_seconds():
                raise
            await asyncio.sleep(seconds + 0.5)
        except BadRequest:
            raise
        except (NetworkError, asyncio.TimeoutError) as exc:
            raise DeliveryUnconfirmed("Telegram delivery could not be confirmed") from exc


async def live_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    sid, idx = context.job.data["sid"], context.job.data["idx"]
    key = (sid, idx)
    if key in _posting_signals:
        return
    _posting_signals.add(key)
    try:
        await post_live_signal(context)
    except Exception:
        log.exception("Live posting checks failed for session %s signal %s", sid, idx)
        item = live.item(sid, idx)
        if item and item["status"] == "pending":
            live.set_status(sid, idx, "failed")
            sess = live.get(sid)
            if sess:
                try:
                    await asyncio.wait_for(context.bot.send_message(
                        sess["user_id"], f"⚠️ Posting checks failed for {item['name']}. "
                        "The signal was not posted. Check the bot logs for details."), 3)
                except Exception:
                    log.warning("Could not notify owner of failed posting checks", exc_info=True)
    finally:
        _posting_signals.discard(key)
        await finish_check(context.bot, sid)


async def post_live_signal(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Posts one signal to the connected channel at its scheduled time."""
    sid, idx = context.job.data["sid"], context.job.data["idx"]
    sess, it = live.get(sid), live.item(sid, idx)
    if not sess or not it or it["status"] != "pending":
        return                                       # cancelled or already handled
    background_post(hide_post_banner(context.bot, sid))
    if it.get("pressure_only") and not it.get("pressure_done"):
        if not await wait_for_open_result(sid, idx):
            await finish_check(context.bot, sid)
            return
        sess = live.get(sid)
        await apply_pressure(context, sid, idx)
        it = live.item(sid, idx)
        if it["status"] != "pending":
            return
        live.update_item(sid, idx, locked=True)      # direction is final from here
    if str(it.get("strategy", "")).lower() == "pulse" and not it.get("pressure_only") and not it.get("pressure_done"):
        try:
            pulse_session = context.application.bot_data["session"]
            pulse_broker = it.get("broker", "quotex")
            raw_side = await asyncio.wait_for(
                signals.live_pulse_direction(pulse_session, it["pair"], pulse_broker, include_forming=True), 4)
            refreshed_side = signals.supertrend_target(raw_side, "pulse", pulse_broker)
            if refreshed_side and refreshed_side != it["side"].upper():
                it["side"] = refreshed_side
                db = live._load()
                db[str(sid)]["items"][idx]["side"] = refreshed_side
                live._save(db)
                log.info("Pulse live direction refreshed for %s: %s", it["pair"], refreshed_side)
        except Exception:
            # Keep the already scheduled direction if the latest feed check fails.
            log.exception("Pulse Supertrend refresh failed before live post for session %s signal %s", sid, idx)
    if (sess.get("meta") or {}).get("trend_check") and not it.get("pressure_done"):
        if await against_trend(context, sess, it):   # checked first: pressure may still flip a confirmed signal
            live.set_status(sid, idx, "cancelled")   # scanning carries on for the next slot
            return
    if it.get("confirm_pressure") and not it.get("pressure_done"):     # latest reading, as it posts
        original = str(it["side"]).upper()
        side, buyers, report = await pressure_check(context, it)
        log.info("Pressure check session %s signal %s %s: %s", sid, idx, it["pair"], report)
        post_at = datetime.fromisoformat(it["entry"]) - timedelta(seconds=SIGNAL_LEAD)
        live.update_item(sid, idx, side=side, buy_pct=buyers, pressure_done=True, checked_side=original,
                         pressure_report=report, post_at=post_at.isoformat(),
                         candle_detail=it.get("candle_detail"))
        it = live.item(sid, idx)
        if (post_at - signals.now_feed()).total_seconds() > 1:
            schedule_live(context.application, sid, idx)
            return
    meta = sess.get("meta") or {}
    if meta.get("auto_session") and pair_filter.blocked(it.get("broker", "quotex"), it["pair"]):
        pair_filter.add_shadow(it, meta.get("scan_mode") or "list")     # scored silently, not posted
        live.set_status(sid, idx, "cancelled")                          # scanning carries on
        log.info("Pair filter held back %s for session %s", it["pair"], sid)
        return
    if live.classify_entry(it["entry"], signals.now_feed()) == "missed":
        live.set_status(sid, idx, "missed")          # too late to be useful (e.g. bot was down)
    else:
        try:
            broker = it.get("broker", "quotex")
            try:
                current = await asyncio.wait_for(
                    feed.get_all_markets(context.application.bot_data["session"], broker), 2)
                payout = current.get(it["pair"], {}).get("payout_percent")
                if payout is not None:
                    it["payout"] = float(payout)
            except Exception:
                log.exception("Live payout refresh failed for %s", it["pair"])
            payout_now = float(it.get("payout") or 0)
            ignored = payout_now < 80 and (payout_now > 0 or it["pair"].lower().endswith("_otc"))
            it["ignored"] = ignored
            live.update_item(sid, idx, payout=it.get("payout"), ignored=ignored)
            side = it["side"].upper()
            trade_sticker = live.LIVE_STICKERS.get(side.lower())
            if ignored or it.get("advance_scan"):
                trade_sticker = None
            caption = live.format_message(it, sess)
            caption = add_first_trade_amount(caption, sess, it)
            chart_task = None if ignored else prepare_live_chart(context.application, sid, idx)
            # Deliver the time-sensitive signal before uploading any chart image.
            message = await send_live_signal(context.bot, sess["channel_id"], caption, it)
            live.set_status(sid, idx, "sent")
            schedule_result(context.application, sid, idx)
            background_post(send_post_details(context.bot, sess, it, trade_sticker))
            if chart_task:
                background_post(send_chart_reply(context.bot, sess["channel_id"], message.message_id,
                                                 chart_task, it["entry"], sid, idx))
            if (sess.get("meta") or {}).get("mtg_check"):      # optional, chosen before Start
                schedule_mtg_check(context.application, sid, idx, it)
        except AdvanceNoticeExpired:
            live.set_status(sid, idx, "missed")
            log.info("Advance signal skipped for insufficient notice: %s/%s", sid, idx)
        except DeliveryUnconfirmed:
            live.update_item(sid, idx, delivery_unconfirmed=True, status="failed")
            log.exception("Signal delivery unconfirmed for session %s signal %s", sid, idx)
            try:
                await context.bot.send_message(
                    sess["user_id"], f"⚠️ Telegram delivery of {it['name']} is unconfirmed. "
                    "Check the channel before relying on this signal.")
            except Exception:
                log.warning("Could not notify owner of unconfirmed delivery", exc_info=True)
        except Exception as e:
            if live.item(sid, idx)["status"] == "pending":
                live.set_status(sid, idx, "failed")
            log.exception("live post failed")
            try:
                await context.bot.send_message(sess["user_id"], f"⚠️ Couldn't post the {it['name']} signal: {e}")
            except Exception:
                pass


async def result_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """After the entry candle (and the MTG 1 candle, if needed) has closed: post that signal's result."""
    d = context.job.data
    sid, idx, attempt = d["sid"], d["idx"], d.get("attempt", 0)
    sess, it = live.get(sid), live.item(sid, idx)
    if not sess or not it or it["status"] != "sent" or it.get("result"):
        return                                       # not posted (or cancelled), or already has a result
    sg = signals.Signal(it["pair"], it["entry"], it["side"], name=it["name"], payout=float(it.get("payout") or signals.DEFAULT_PAYOUT))
    sg.mtg_side = it.get("mtg_side", "")
    sg.broker = it.get("broker", "quotex")
    try:
        await signals.check_signals(context.application.bot_data["session"], [sg])
        code = sg.result
    except Exception as e:
        log.warning("live result check failed: %s", e)
        code = "NO DATA"
    if code in ("PENDING", "MTG_WAIT", "NO DATA"):
        if attempt < live.RESULT_RETRIES:            # feed still catching up, or MTG candle not closed yet
            if code == "MTG_WAIT" and not it.get("mtg_posted") and not live.is_ignored(it):
                mtg_side = str(it.get("mtg_side") or it["side"]).upper()    # the direction the MTG check sent
                side = mtg_side.lower()
                mtg_sticker = live.LIVE_STICKERS.get(f"{side}_mtg")
                try:
                    if mtg_sticker:
                        await context.bot.send_sticker(sess["channel_id"], mtg_sticker)
                    await context.bot.send_message(
                        sess["channel_id"],
                        f"🔁 MTG 1 ENTRY · {it['name'].upper()} · {mtg_side} · "
                        f"{signals.tz_label()} {signals.feed_to_display(datetime.fromisoformat(it['entry']) + timedelta(minutes=1)):%H:%M} · "
                        "60 SEC COUNTDOWN")
                    it["mtg_posted"] = True
                    db = live._load()
                    db[str(sid)]["items"][idx]["mtg_posted"] = True
                    live._save(db)
                except Exception:
                    log.exception("live MTG notification failed for session %s signal %s", sid, idx)
            now = signals.now_feed()
            wait = live.RESULT_RETRY_SECONDS
            if code == "MTG_WAIT":
                mtg_ready = datetime.fromisoformat(it["entry"]) + timedelta(seconds=120 + signals.SETTLE_SECONDS + 2)
                wait = max(5.0, (mtg_ready - now).total_seconds())
            schedule_result(context.application, sid, idx, attempt + 1, wait)
            return
        code = "NO DATA"                             # gave up: say so honestly instead of guessing
    # Retain the exact settled candle prices so the channel result can show open → close.
    result_candles = None
    try:
        shift = timedelta(0) if signals.CANDLE_TIME_IS_OPEN else timedelta(minutes=1)
        entry_key = datetime.fromisoformat(it["entry"]) + shift
        payload = await feed.api_get(context.application.bot_data["session"], "/candles",
                                     pair=it["pair"], count=60, broker=it.get("broker", "quotex"))
        px_df = feed.parse_candles(payload, it.get("broker", "quotex"))
        result_candles = px_df
        result_key = entry_key + (pd.Timedelta(minutes=1) if code in ("WIN1", "LOSS", "LOSS_TIE") else pd.Timedelta(0))
        result_key = pd.Timestamp(result_key)
        if px_df is not None and result_key in px_df.index:
            entry_key = pd.Timestamp(entry_key)
            if entry_key in px_df.index:
                it["entry_price"] = float(px_df.loc[entry_key, "open"])
            it["result_open"] = float(px_df.loc[result_key, "open"])
            it["price_open"] = float(px_df.loc[result_key, "open"])
            it["price_close"] = float(px_df.loc[result_key, "close"])
    except Exception:
        log.debug("Could not attach candle prices to live result", exc_info=True)
    if it.get("price_open") is not None or it.get("price_close") is not None:
        db = live._load()
        db[str(sid)]["items"][idx].update({k: it.get(k) for k in
                                           ("entry_price", "result_open", "price_open", "price_close")})
        live._save(db)
    _banner_hold[sid] = time.monotonic() + 40
    live.set_result(sid, idx, code)
    live.register_result(sid, idx, code)             # pair lock / loss break
    try:
        done = live.item(sid, idx)
        pair_filter.record(done, code, (live.get(sid).get("meta") or {}).get("scan_mode") or "list")
    except Exception:
        log.warning("Couldn't store the pair result for session %s", sid, exc_info=True)
    sess = live.get(sid)
    try:
        mm_lines = await sync_live_pnl(sid, context.application.bot_data["session"])
    except Exception:
        log.exception("Falcon MM failed for session %s signal %s", sid, idx)
        mm_lines = []
    try:
        result_sticker_key = {
            "WIN": "direct_win", "WIN1": "mtg_win", "TIE": "tie",
            "DOJI": "tie", "LOSS_TIE": "tie", "LOSS": "lose",
        }.get(code)
        result_sticker = (None if live.is_ignored(it) and code not in ("WIN", "WIN1")
                          else live.LIVE_STICKERS.get(result_sticker_key or ""))
        if result_sticker:
            try:
                await context.bot.send_sticker(sess["channel_id"], result_sticker)
            except Exception:
                log.exception("live result sticker failed for session %s signal %s", sid, idx)
        result_item = live.item(sid, idx)
        caption = live.format_result(result_item, sess, mm_lines)
        if (not live.is_ignored(it) and (sess.get("meta") or {}).get("message_mode") != "text" and result_candles is not None
                and not result_candles[["open", "close"]].dropna().empty):
            try:
                photo = await asyncio.to_thread(chart.render_signal_chart, result_candles, result_item, sess, True)
                await labels.send(context.bot, "result", sess["channel_id"], caption, result_item, photo)
            except Exception:
                log.exception("live result chart unavailable; sending text result for session %s signal %s", sid, idx)
                await labels.send(context.bot, "result", sess["channel_id"], caption, result_item)
        else:
            await labels.send(context.bot, "result", sess["channel_id"], caption, result_item)
        wait_sticker = live.LIVE_STICKERS.get("wait_next")
        session_continues = not live.session_complete(sid)
        if wait_sticker and session_continues:
            try:
                await context.bot.send_sticker(sess["channel_id"], wait_sticker)
            except Exception:
                log.exception("live wait-for-next-signal sticker failed for session %s signal %s", sid, idx)
    except Exception as e:
        log.exception("live result post failed")
        try:
            await context.bot.send_message(sess["user_id"], f"⚠️ Couldn't post a result ({it['name']}): {e}")
        except Exception:
            pass
    await finish_check(context.bot, sid)
    _banner_hold.pop(sid, None)                      # result is up: scanning (and the banner) may return
    sess = live.get(sid)
    meta = (sess or {}).get("meta") or {}
    if meta.get("auto_session") and not meta.get("stopped"):
        context.application.job_queue.run_once(auto_live_session_job, when=2, data={"sid": sid},
                                               name=f"autosession-next:{sid}")


async def finish_check(tg_bot, sid: int) -> None:
    """When every signal is posted and resolved: send the session report (channel) and a short note (owner)."""
    sess = live.get(sid)
    if sess and (sess.get("meta") or {}).get("auto_session") and not sess["meta"].get("stopped"):
        return
    if not sess or sess.get("report_sent", True) or not live.session_complete(sid):
        return
    live.set_report_sent(sid)                        # first, so two jobs finishing together can't double-post
    meta = sess.get("meta") or {}
    if (not meta.get("auto_session") and meta.get("progress_chat") == sess["user_id"]
            and meta.get("progress_message")):
        try:
            await tg_bot.edit_message_text(chat_id=meta["progress_chat"], message_id=meta["progress_message"],
                                           text="✅ Live session completed.", reply_markup=BACK_HOME)
        except Exception:
            log.debug("Could not unlock completed session menu", exc_info=True)
    t = live.tally(sess)
    parts = live.format_report_parts(sess) if t["total"] else []
    report_posted = not parts
    if parts:
        try:
            for part in parts:
                await tg_bot.send_message(sess["channel_id"],
                                          html.escape(report_user_line(sess["user_id"])) + "\n\n" + part,
                                          parse_mode="HTML")
            report_posted = True
        except Exception:
            log.exception("session report post failed")
    if report_posted and live.SESSION_CLOSE_STICKER:
        try:
            await tg_bot.send_sticker(sess["channel_id"], live.SESSION_CLOSE_STICKER)
        except Exception:
            log.exception("live session close sticker failed for session %s", sid)
    if t["total"] and AUTO_RESULTS_GROUP_ID is not None and AUTO_RESULTS_GROUP_ID != sess["channel_id"]:
        try:
            for part in parts:
                await tg_bot.send_message(AUTO_RESULTS_GROUP_ID, "🏁 FINAL LIVE SESSION REPORT\n" +
                                          report_user_line(sess["user_id"]) + "\n\n" + part)
        except Exception:
            log.exception("Final live report to the group failed for session %s", sid)
    settled = t["wins"] + t["losses"]
    note = (f"📡 Live session finished: {t['total']} posted · {t['wins']}W · {t['losses']}L"
            + (f" · win rate {t['wins'] / settled * 100:.1f}%" if settled else "")
            + (f" · {t['skipped']} skipped" if t["skipped"] else ""))
    try:
        await tg_bot.send_message(sess["user_id"], note)
        if not report_posted:
            for part in parts:
                await tg_bot.send_message(sess["user_id"], part)
    except Exception:
        pass


def dash(user) -> str:
    return (accounts.dashboard_text(user.id, user.full_name or "Trader", BOT_NAME)
            + f"\n\n👤 Owner: {live.OWNER}")


async def guard(update: Update) -> bool:
    """True if this user may use the bot (always true unless REQUIRE_VIP=true)."""
    if accounts.maintenance_mode() and update.effective_user.id not in accounts.ADMIN_IDS:
        await update.effective_message.reply_text(
            f"🧰 The bot is temporarily unavailable for maintenance. Please try again later or contact {accounts.ADMIN_CONTACT}.")
        return False
    if accounts.has_access(update.effective_user.id):
        return True
    await update.effective_message.reply_text(
        f"🔒 A subscription is required. Contact {accounts.ADMIN_CONTACT}.\nYour ID: {update.effective_user.id}")
    return False


async def maintenance_gate(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Stop every non-admin message/callback while maintenance mode is on."""
    user = update.effective_user
    if user is None:
        return
    if not accounts.maintenance_mode() or user.id in accounts.ADMIN_IDS:
        accounts.touch(user.id, user.full_name or "", user.username)
        return
    message = "🧰 The bot is temporarily unavailable for maintenance. Please try again later or contact " + accounts.ADMIN_CONTACT + "."
    if update.callback_query:
        await update.callback_query.answer("Bot is under maintenance. Please try again later.", show_alert=True)
    elif update.effective_message:
        await update.effective_message.reply_text(message)
    raise ApplicationHandlerStop


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(dash(update.effective_user), reply_markup=menu_for(update.effective_user.id), parse_mode="HTML")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT, reply_markup=menu_for(update.effective_user.id))


def _admin_only(update: Update) -> bool:
    return update.effective_user.id in accounts.ADMIN_IDS


async def grant_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _admin_only(update):
        return
    parsed = parse_grant_request(" ".join(context.args))
    if not parsed:
        await update.message.reply_text("Usage: /grant ID1,ID2,... DAYS\nExample: /grant 123456789,987654321 30\nFor lifetime: /grant 123456789,987654321 lifetime")
        return
    uids, days = parsed
    count = accounts.grant_many(uids, days)
    await update.message.reply_text(f"✅ Access granted to {count} member(s) for {'lifetime' if days is None else f'{days} days'}.")


async def revoke_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _admin_only(update):
        return
    if not context.args or not context.args[0].lstrip("-").isdigit():
        await update.message.reply_text("Usage: /revoke USER_ID")
        return
    ok = accounts.revoke(int(context.args[0]))
    await update.message.reply_text("Revoked." if ok else "That user had no plan.")


async def subs_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _admin_only(update):
        return
    await refresh_subscriber_profiles(context.bot)
    subs = accounts.all_subscribers()
    lines = [f"{r.get('name') or 'Name unavailable'} · {u} · "
             f"{accounts.status(int(u))[0]} · {accounts.status(int(u))[1]} · {accounts.status(int(u))[2]}"
             for u, r in subs.items()]
    await update.message.reply_text("\n".join(lines) or "No subscribers yet.")


connect_wait: set[int] = set()            # chats expected to send a channel (forward / ID / @username)

CONNECT_HELP = (
    "1) Add this bot to your channel as an admin with permission to post messages.\n"
    "2) Then do ONE of these:\n"
    "   • forward any post from your channel to me (easiest)\n"
    "   • send the channel ID (looks like -1001234567890)\n"
    "   • send the @username of a public channel"
)


def id_candidates(raw: str) -> list:
    """Accepts @username, username, -1001234567890, or the short forms 1234567890 / -1234567890."""
    raw = raw.strip()
    if re.fullmatch(r"-?\d+", raw):
        n = int(raw)
        out = [n]
        if not str(n).startswith("-100"):
            out.append(int("-100" + str(abs(n))))          # Telegram's channel/supergroup form
        return out
    if re.fullmatch(r"@?[A-Za-z][A-Za-z0-9_]{3,}", raw):
        return [raw if raw.startswith("@") else "@" + raw]
    return []


def forwarded_chat_id(msg):
    """Chat id of the channel/group a message was forwarded from (PTB 21+ and older versions)."""
    origin = getattr(msg, "forward_origin", None)
    chat = getattr(origin, "chat", None) if origin is not None else None
    if chat is None:
        chat = getattr(msg, "forward_from_chat", None)
    return chat.id if chat is not None else None


async def try_connect(tg_bot, uid: int, raw: str) -> tuple[bool, str]:
    cands = id_candidates(raw)
    if not cands:
        return False, "That doesn't look like a channel.\n\n" + CONNECT_HELP
    chat, last_err = None, None
    for c in cands:
        try:
            chat = await tg_bot.get_chat(c)
            break
        except Exception as e:
            last_err = e
    if chat is None:
        return False, (f"❌ Telegram couldn't find that chat ({last_err}).\n\n"
                       "Check that:\n• the bot was added to the channel as an ADMIN\n"
                       "• the ID is the full ID starting with -100\n"
                       "• it is YOUR channel's ID (not the example from a screenshot)\n\n"
                       "Easiest fix: forward any post from your channel to me.")
    # the person must own/admin the channel (checked first, so nothing about the channel leaks to others)
    try:
        um = await tg_bot.get_chat_member(chat.id, uid)
    except Exception as e:
        return False, (f"❌ I couldn't confirm you're an admin there ({e}).\n"
                       "I can only see a channel's admins once the bot itself is an admin of it. Add the bot as an admin, then try again.")
    if um.status not in ("creator", "administrator"):
        return False, "❌ Only an admin of that channel can connect it."
    title = chat.title or str(chat.id)
    try:
        me = await tg_bot.get_me()
        bm = await tg_bot.get_chat_member(chat.id, me.id)
    except Exception as e:
        return False, f"❌ I found “{title}” but can't read my own role there ({e}). Add the bot as an admin."
    if getattr(chat, "type", "channel") == "channel":
        if bm.status != "administrator" or getattr(bm, "can_post_messages", True) is False:
            return False, f"❌ I'm in “{title}” but not allowed to post. Make me an admin with “Post messages” turned on."
    elif bm.status not in ("administrator", "member"):
        return False, f"❌ I'm not a member of “{title}”. Add me first."
    accounts.set_channel(uid, chat.id, title)
    return True, (f"✅ Connected: {title}\nID: {chat.id}\n"
                  "After generating a list, tap 📣 Post to Channel, or use 📡 Future Live Signal.")


async def connect_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/connect (then forward a post / send ID) or /connect <id|@username>."""
    if not await guard(update):
        return
    chat_id = update.effective_chat.id
    if not context.args:
        connect_wait.add(chat_id)
        await update.message.reply_text("To connect a channel:\n" + CONNECT_HELP)
        return
    ok, msg = await try_connect(context.bot, update.effective_user.id, context.args[0])
    if ok:
        connect_wait.discard(chat_id)
    await update.message.reply_text(msg, reply_markup=menu_for(update.effective_user.id) if ok else None)


async def disconnect_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    accounts.clear_channel(update.effective_user.id)
    await update.message.reply_text("Channel disconnected.")


async def markets_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    open_m = await markets(context.application.bot_data["session"])
    rows = sorted(open_m.values(), key=lambda m: -float(m.get("payout_percent", 0)))
    lines = [f"{m['symbol']}  {m.get('payout_percent')}%" for m in rows if
             float(m.get("payout_percent", 0)) >= MIN_PAYOUT]
    text = f"{len(open_m)} pairs open. Showing payout >= {MIN_PAYOUT:.0f}%:\n" + "\n".join(lines)
    await update.message.reply_text(text[:4000])


async def watch(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Usage: /watch EURUSD_otc")
        return
    open_m = await markets(context.application.bot_data["session"])
    sym = resolve_symbol(context.args[0], open_m)
    if not sym:
        await update.message.reply_text("Pair not found or closed. See /markets.")
        return
    watchlist.setdefault(sym, set()).add(update.effective_chat.id)
    await update.message.reply_text(f"Watching {sym} ✅")


async def unwatch(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Usage: /unwatch EURUSD_otc")
        return
    for sym in list(watchlist):
        if sym.lower() == context.args[0].lower():
            watchlist[sym].discard(update.effective_chat.id)
    await update.message.reply_text("Done.")


async def watchall(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    watch_all.add(update.effective_chat.id)
    await update.message.reply_text(
        f"Scanning all open pairs with payout >= {MIN_PAYOUT:.0f}% ✅\n"
        "This can be busy. Raise MIN_PAYOUT in .env to narrow it."
    )


async def unwatchall(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    watch_all.discard(update.effective_chat.id)
    await update.message.reply_text("Stopped scanning all pairs.")


async def list_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cid = update.effective_chat.id
    mine = [s for s, c in watchlist.items() if cid in c]
    extra = " + ALL open pairs" if cid in watch_all else ""
    await update.message.reply_text("Watching: " + (", ".join(mine) or "nothing") + extra)


async def check(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Usage: /check EURUSD_otc")
        return
    session = context.application.bot_data["session"]
    open_m = await markets(session)
    sym = resolve_symbol(context.args[0], open_m)
    if not sym:
        await update.message.reply_text("Pair not found or closed. See /markets.")
        return
    close = await feed.get_close_series(session, sym)
    if close is None:
        await update.message.reply_text("Couldn't parse candles. Try /raw to inspect the response.")
        return
    r = feed.rsi(close)
    fast = close.ewm(span=feed.FAST_EMA, adjust=False).mean()
    slow = close.ewm(span=feed.SLOW_EMA, adjust=False).mean()
    trend = "up" if fast.iloc[-1] > slow.iloc[-1] else "down"
    await update.message.reply_text(
        f"{sym} (M1)\nPrice: {close.iloc[-1]:.5f}\nRSI: {r.iloc[-1]:.1f}\n"
        f"EMA{feed.FAST_EMA}/{feed.SLOW_EMA} trend: {trend}\n"
        f"Payout: {open_m[sym].get('payout_percent')}%"
    )


async def raw(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show raw API output so you can verify the real field names."""
    if not context.args:
        await update.message.reply_text("Usage: /raw EURUSD_otc   (add po for Pocket Option)")
        return
    session = context.application.bot_data["session"]
    pair = context.args[0]
    broker = "pocket_option" if context.args[-1].lower() == "po" else "quotex"
    try:
        c = await feed.api_get(session, "/candles", broker=broker, pair=pair, count=2)
        t = await feed.api_get(session, "/tick", broker=broker, pair=pair)
        await update.message.reply_text(
            "CANDLES:\n" + json.dumps(c, indent=1)[:1800] +
            "\n\nTICK:\n" + json.dumps(t, indent=1)[:1800]
        )
    except Exception as e:
        await update.message.reply_text(f"Error: {e}")


# ---------- Future Signals / Signal Checker ----------
def deep_analysis_text(done: int, total: int, pair: str | None, found: int, note: str = "") -> str:
    pct = int(done / total * 100) if total else 0
    filled = min(8, pct * 8 // 100)
    bar = "▰" * filled + "▱" * (8 - filled)
    name = pair.replace("_otc", " OTC") if pair else "Preparing…"
    return (
        "⚡ DEEP ANALYSIS ⚡\n"
        f"🔄 {BOT_NAME} · {pct}%\n"
        f"📊 {bar}\n"
        f"🎯 {name} · {done}/{total} · 🚀 {found}\n"
        "↳ Scanning Multi-Day History" + (f"\n{note}" if note else "")
    )


def pro_ai_progress_text(done: int, total: int, pair: str | None, found: int) -> str:
    pct = int(done / total * 100) if total else 0
    filled = min(10, pct * 10 // 100)
    bar = "◼" * filled + "▱" * (10 - filled)
    return (
        "🤖 PRO AUTO AI SCAN\n"
        f"💎 {total or 8} pairs · OTC + Real\n"
        f"⏳ Scanning pair heatmap · {done}/{total}\n"
        "✅ Same-minute patterns across 5–14 past days\n"
        "✅ Trend, momentum and AI model scoring\n"
        "✅ Keeping only the strongest lines\n"
        "✅ Enforcing at least 3-minute spacing\n"
        f"{bar} {pct}% · {found} candidates" +
        (f"\nLatest pair: {pair.replace('_otc', ' OTC')}" if pair else "")
    )


async def run_future(message, chat_id: int, session, hours: int | None = None,
                     market: str = "both", status_msg=None, pairs: list[str] | None = None,
                     min_conf: float | None = None, minutes: int | None = None, window=None,
                     min_payout: float | None = None, broker: str = "quotex",
                     strategy_mode: str = "auto", application=None, owner_id: int | None = None,
                     max_list: int | None = None, max_pairs: int | None = None,
                     pro_auto: bool = False, history_days_limit: int | None = None,
                     pulse_manual: bool | None = None, report_settings: dict | None = None) -> None:
    if broker == "pocket_option" and strategy_mode not in ("pulse", ["pulse"], ("pulse",)):
        start_pocket_option_history_warmup(session)
        try:
            open_markets = await feed.get_open_markets(session, broker)
            eligible = signals.eligible_pairs(open_markets, market, min_payout)
            if pairs is not None:
                selected = set(pairs)
                eligible = [item for item in eligible if item["symbol"] in selected]
            def ready_pairs_from_store():
                return [item["symbol"] for item in eligible
                        if signals.history_days(backtest.load_store(item["symbol"], backtest.PO_DATA_DIR))
                        >= signals.MIN_HISTORY_DAYS]
            ready_pairs = await asyncio.to_thread(ready_pairs_from_store)
            if not ready_pairs:
                text = (f"Pocket Option history is still building. No selected pairs have the "
                        f"{signals.MIN_HISTORY_DAYS} trading days needed yet. History checks are running in the background.")
                target = status_msg or message
                try:
                    await target.edit_text(text, reply_markup=RESULT_MARKUP_EMPTY)
                except Exception:
                    await message.reply_text(text, reply_markup=RESULT_MARKUP_EMPTY)
                return
            pair_cap = max_pairs or signals.AUTO_MAX_PAIRS
            if pairs is None and len(ready_pairs) > pair_cap:
                all_ready = ready_pairs
                half = pair_cap // 2
                otc_ready = [pair for pair in ready_pairs if pair.endswith("_otc")]
                real_ready = [pair for pair in ready_pairs if not pair.endswith("_otc")]
                if market == "both":
                    ready_pairs = otc_ready[:pair_cap - half] + real_ready[:half]
                    selected_ready = set(ready_pairs)
                    if len(ready_pairs) < pair_cap:
                        remaining = [pair for pair in all_ready if pair not in selected_ready]
                        ready_pairs.extend(remaining[:pair_cap - len(ready_pairs)])
                else:
                    ready_pairs = ready_pairs[:pair_cap]
            pairs = ready_pairs
        except Exception:
            log.exception("Pocket Option ready-history check failed")
            text = "Couldn't check Pocket Option candle history right now. Please try again shortly."
            target = status_msg or message
            try:
                await target.edit_text(text, reply_markup=RESULT_MARKUP_EMPTY)
            except Exception:
                await message.reply_text(text, reply_markup=RESULT_MARKUP_EMPTY)
            return
    wait = (pro_ai_progress_text(0, 0, None, 0) if pro_auto else
            deep_analysis_text(0, 0, None, 0,
                               "Loading history only for selected pairs; first fetch may take longer."))
    if status_msg is not None:
        await status_msg.edit_text(wait)
        status = status_msg
    else:
        status = await message.reply_text(wait)
    last_edit = [float("-inf")]
    progress_state = {"done": 0, "total": 0, "pair": None, "found": 0, "updated": time.monotonic()}

    async def progress_heartbeat() -> None:
        while True:
            await asyncio.sleep(8)
            try:
                heartbeat_text = (pro_ai_progress_text(progress_state["done"], progress_state["total"],
                                                       progress_state["pair"], progress_state["found"])
                                  if pro_auto else deep_analysis_text(
                                      progress_state["done"], progress_state["total"], progress_state["pair"],
                                      progress_state["found"], "Still fetching selected-pair history and analyzing candles."))
                await status.edit_text(heartbeat_text)
            except Exception:
                pass

    heartbeat = asyncio.create_task(progress_heartbeat(), name="future-progress-heartbeat")

    async def progress(done: int, total: int, pair: str, found: int) -> None:
        progress_state.update(done=done, total=total, pair=pair, found=found, updated=time.monotonic())
        now_t = time.monotonic()
        if done < total and now_t - last_edit[0] < PROGRESS_EDIT_SECONDS:
            return                                   # skip: avoid Telegram flood limits
        last_edit[0] = now_t
        await status.edit_text(pro_ai_progress_text(done, total, pair, found) if pro_auto else
                               deep_analysis_text(done, total, pair, found))

    try:
        text, sigs, meta = await signals.generate_future(session, hours, market=market, pairs=pairs,
                                                         progress=progress, min_conf=min_conf,
                                                         minutes=minutes, window=window, min_payout=min_payout,
                                                         broker=broker, strategy_mode=strategy_mode,
                                                         list_limit=max_list, max_pairs=max_pairs,
                                                         history_days_limit=history_days_limit, pulse_manual=pulse_manual)
        if sigs:
            owner_id = owner_id or chat_id
            owner_name = report_user_name(owner_id)
            list_meta = dict(meta or {}, text=text, origin="bot_generated", owner_id=owner_id,
                             owner_name=owner_name, list_uid=f"future-{chat_id}-{uuid.uuid4().hex}")
            list_meta["report_settings"] = dict(report_settings or {},
                                                min_payout=signals.MIN_PAYOUT if min_payout is None else min_payout)
            if AUTO_RESULTS_GROUP_ID is not None:
                list_meta["auto_results_pending"] = True
            saved_id = signals.save_list(chat_id, sigs, list_meta)
            if AUTO_RESULTS_GROUP_ID is not None and application is not None:
                if application.job_queue:
                    saved_meta, _ = signals.load_saved_list(chat_id, saved_id)
                    schedule_auto_results(application, chat_id, saved_meta or list_meta)
                group_post_text = (f"📥 <b>NEW FUTURE SIGNAL LIST</b>\n"
                                   f"👤 {html.escape(report_user_name(owner_id, owner_name))}\n\n" + text)
                try:
                    for part in signals.chunks(group_post_text):
                        await application.bot.send_message(AUTO_RESULTS_GROUP_ID, part, parse_mode="HTML")
                except Exception:
                    log.exception("Generated signal group post failed for %s", list_meta["list_uid"])
    except Exception as e:
        log.exception("future failed")
        await status.edit_text(f"Couldn't build the list: {e}", reply_markup=RESULT_MARKUP_EMPTY)
        return
    finally:
        heartbeat.cancel()
        try:
            await heartbeat
        except asyncio.CancelledError:
            pass
    await status.delete()
    parts = list(signals.chunks(text))
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        markup = (result_markup(chat_id, True) if sigs else RESULT_MARKUP_EMPTY) if last else None
        await message.reply_text(part, reply_markup=markup,
                                 parse_mode="HTML")




def schedule_auto_results(application, chat_id: int, meta: dict, attempt: int = 0,
                           delay: float | None = None) -> None:
    """Check each list as entries settle, then publish its completed results."""
    if AUTO_RESULTS_GROUP_ID is None or not application.job_queue:
        return
    if delay is None:
        try:
            entries = [datetime.fromisoformat(item["entry"]) for item in meta.get("signals", [])]
            if not entries:
                return
            delay = max(1.0, (min(entries) - signals.now_feed()).total_seconds() + 120 + signals.SETTLE_SECONDS)
        except (KeyError, IndexError, TypeError, ValueError):
            log.warning("Couldn't schedule group results for list %s: invalid time window", meta.get("list_uid"))
            return
    application.job_queue.run_once(
        auto_results_job, when=delay,
        data={"chat_id": chat_id, "list_uid": meta["list_uid"], "attempt": attempt},
        name=f"auto-results:{meta['list_uid']}:{attempt}")


async def auto_results_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Check a saved generated list and publish its results to the configured group."""
    d = context.job.data
    chat_id, list_uid, attempt = d["chat_id"], d["list_uid"], d.get("attempt", 0)
    rows = signals.list_saved(chat_id)
    meta = next((item for item in rows if item.get("list_uid") == list_uid), None)
    if not meta or meta.get("auto_results_sent") or AUTO_RESULTS_GROUP_ID is None:
        return
    sigs = [signals.Signal(**item) for item in meta.get("signals", [])]
    if not sigs:
        return
    try:
        await signals.check_signals(context.application.bot_data["session"], sigs)
        signals.update_saved_list(chat_id, list_uid, sigs)
    except Exception:
        log.exception("Automatic result check failed for list %s", list_uid)
    settled = {"WIN", "WIN1", "LOSS", "LOSS_TIE", "TIE", "DOJI"}
    if any(item.result not in settled for item in sigs):
        future = [datetime.fromisoformat(item.entry) for item in sigs
                  if item.result not in settled and datetime.fromisoformat(item.entry) > signals.now_feed()]
        delay = min(300, max(30, (min(future) - signals.now_feed()).total_seconds() + 120)) if future else 30
        schedule_auto_results(context.application, chat_id, meta, attempt + 1, delay=delay)
        return
    owner_id = meta.get("owner_id", chat_id)
    owner_name = meta.get("owner_name") or accounts.get(owner_id).get("name") or str(owner_id)
    text = (f"📊 <b>AUTO SIGNAL RESULTS</b>\n"
            f"👤 {html.escape(report_user_name(owner_id, owner_name))}\n\n"
            + signals.format_summary(meta, sigs))
    try:
        for part in signals.chunks(text):
            await context.bot.send_message(AUTO_RESULTS_GROUP_ID, part, parse_mode="HTML")
        signals.update_saved_list(chat_id, list_uid, sigs, auto_results_sent=True)
    except Exception:
        log.exception("Automatic group result post failed for list %s", list_uid)
        schedule_auto_results(context.application, chat_id, meta, attempt + 1, delay=min(300, 30 * (attempt + 1)))


async def send_summary(message, chat_id: int, text: str, controls: bool = True) -> list:
    markup = summary_markup(chat_id) if controls else None
    parts = list(signals.chunks(text))
    messages = []
    for i, part in enumerate(parts):
        messages.append(await message.reply_text(part, reply_markup=markup if i == len(parts) - 1 else None,
                                                 parse_mode="HTML"))
    return messages


def stop_checker_watch(chat_id: int) -> None:
    task = checker_watchers.pop(chat_id, None)
    if task and task is not asyncio.current_task():
        task.cancel()


def watch_checker(application, chat_id: int, uid: int, list_id: int, messages: list,
                  extra_lines: list | None = None, markup=None) -> None:
    """Refresh the open checker message as this list's candles close."""
    stop_checker_watch(chat_id)
    if not messages:
        return

    async def monitor():
        current_messages = list(messages)
        def fingerprint(items):
            return [(s.entry, s.side, s.result, s.payout) for s in items]
        _, initial = signals.load_active(chat_id)
        displayed = fingerprint(initial)
        last_scanned = None
        try:
            while True:
                await asyncio.sleep(15)
                meta, sigs = signals.load_active(chat_id)
                if not meta or meta["id"] != list_id or not sigs:
                    return
                upcoming = next_direction_signal(sigs)
                key = (upcoming.entry, upcoming.pair, upcoming.strategy, upcoming.side) if upcoming else None
                if any(scan_settings(meta)) and key and key != last_scanned:
                    try:
                        changes, _ = await sync_list_supertrend(application.bot_data["session"], chat_id, meta, sigs)
                    except Exception:
                        log.exception("Next-signal direction scan failed for chat %s", chat_id)
                        changes = []
                    meta, sigs = signals.load_active(chat_id)
                    if not meta or meta["id"] != list_id:
                        return
                    upcoming = next_direction_signal(sigs)
                    last_scanned = (upcoming.entry, upcoming.pair, upcoming.strategy, upcoming.side) if upcoming else None
                    if changes:
                        await publish_supertrend_changes(application.bot, chat_id, list_id)
                elif not key:
                    last_scanned = None
                now = signals.now_feed()
                due = [s for s in sigs if s.result in signals.ACTIVE_RESULTS
                       and datetime.fromisoformat(s.entry) + timedelta(seconds=60 + signals.SETTLE_SECONDS) <= now
                       and now < datetime.fromisoformat(s.entry) + timedelta(minutes=30)]
                future = any(s.result in signals.ACTIVE_RESULTS
                             and datetime.fromisoformat(s.entry) + timedelta(minutes=30) > now for s in sigs)
                external_change = fingerprint(sigs) != displayed
                if not future and not external_change:
                    return
                if not due and not external_change:
                    continue
                before = [(s.result, s.payout) for s in sigs]
                try:
                    if due:
                        await signals.check_signals(application.bot_data["session"], due)
                    active, latest = signals.load_active(chat_id)
                    if not active or active["id"] != list_id:
                        return
                    # Preserve edits made while the candle feed was being queried.
                    checked = {(s.entry, s.pair, s.side, s.strategy): s for s in due}
                    for s in latest:
                        match = checked.get((s.entry, s.pair, s.side, s.strategy))
                        if match and s.result in signals.ACTIVE_RESULTS:
                            s.result, s.payout, s.broker = match.result, match.payout, match.broker
                    sigs = latest
                    if not external_change and before == [(s.result, s.payout) for s in sigs]:
                        continue
                    signals.update_saved_list_by_id(chat_id, list_id, sigs)
                    extra = list(extra_lines or [])
                    if meta.get("origin") == "bot_generated":
                        pnl.sync(uid, list_id, meta, sigs)
                        extra += [pnl.summary_line(uid, list_id), *pnl.next_trade_lines(uid)]
                    parts = list(signals.chunks(signals.format_summary(meta, sigs, extra)))
                    buttons = markup if markup is not None else summary_markup(chat_id)
                    for i, part in enumerate(parts):
                        keyboard = buttons if i == len(parts) - 1 else None
                        if i < len(current_messages):
                            try:
                                await current_messages[i].edit_text(part, parse_mode="HTML", reply_markup=keyboard)
                            except BadRequest as exc:
                                if "not modified" not in str(exc).lower():
                                    raise
                        else:
                            current_messages.append(await application.bot.send_message(
                                chat_id, part, parse_mode="HTML", reply_markup=keyboard))
                    for old in current_messages[len(parts):]:
                        await old.delete()
                    current_messages = current_messages[:len(parts)]
                    displayed = fingerprint(sigs)
                except BadRequest as exc:
                    if "message to edit not found" in str(exc).lower():
                        return
                    log.exception("Automatic checker message edit failed for chat %s", chat_id)
                except Exception:
                    log.exception("Automatic checker refresh failed for chat %s list %s", chat_id, list_id)
        finally:
            if checker_watchers.get(chat_id) is asyncio.current_task():
                checker_watchers.pop(chat_id, None)

    checker_watchers[chat_id] = asyncio.create_task(monitor(), name=f"checker-{chat_id}-{list_id}")


async def maybe_send_future_session_report(bot, chat_id: int, meta: dict | None,
                                          sigs: list, session) -> bool:
    """Post a generated-list report once, after every signal has a final result."""
    if not meta or meta.get("origin") != "bot_generated" or not meta.get("list_uid"):
        return False
    settled = {"WIN", "WIN1", "LOSS", "LOSS_TIE", "TIE", "DOJI"}
    if not sigs or any(signal.result not in settled for signal in sigs):
        return False
    acct = accounts.get(chat_id)
    channel_id = acct.get("channel_id")
    if not channel_id:
        return False
    if meta.get("session_report_sent"):
        return False
    try:
        owner_id = meta.get("owner_id", chat_id)
        parts = report_parts.split(signals.format_session_report(meta, sigs), "□ M1 ")
        for part in parts:
            await bot.send_message(channel_id, report_user_line(owner_id, meta.get("owner_name")) + "\n\n" + part)
        signals.mark_session_report_sent(chat_id, meta["list_uid"])
        meta["session_report_sent"] = True
        return True
    except Exception:
        log.exception("future list session report post failed for list %s", meta["list_uid"])
        return False


async def edit_summary(q, chat_id: int, session, application) -> None:
    user_id = q.from_user.id if getattr(q, "from_user", None) else chat_id
    """Refresh Results / open a saved list: edit the summary IN PLACE. Never posts a new message.
    Problems and 'nothing changed' are shown as a small popup instead."""
    msg = q.message
    meta, sigs = signals.load_active(chat_id)
    if not sigs:
        await q.answer("No saved list yet.", show_alert=True)
        return
    try:
        changes = []
        meta, sigs = signals.load_saved_list(chat_id, meta["id"])
        await signals.check_signals(session, sigs)
        signals.update_active(chat_id, sigs)
    except Exception as e:
        await q.answer(f"Check failed: {e}"[:190], show_alert=True)
        return
    extra = await pnl_update(user_id, meta["id"], meta, sigs, session)
    if changes:
        await publish_supertrend_changes(q.get_bot(), chat_id, meta["id"])
    await maybe_send_future_session_report(q.get_bot(), chat_id, meta, sigs, session)
    text = signals.format_summary(meta, sigs, extra)[:4090]
    watch_checker(application, chat_id, user_id, meta["id"], [msg])
    visible_text = html.unescape(re.sub(r"</?pre>", "", text))
    if visible_text.strip() == (msg.text or "").strip():
        await q.answer("No new results yet")        # identical text: Telegram would reject the edit anyway
        return
    try:
        await msg.edit_text(text, reply_markup=summary_markup(chat_id), parse_mode="HTML")
    except Exception as e:                           # e.g. "message is not modified"
        log.info("summary edit skipped: %s", e)
    await q.answer()


async def run_checker(message, chat_id: int, session, application, uid: int) -> None:
    independent_paste.discard(chat_id)
    meta, sigs = signals.load_active(chat_id)
    if not sigs:
        checker_choice.pop(chat_id, None)
        independent_paste.discard(chat_id)
        awaiting_paste.add(chat_id)
        await message.reply_text("Choose broker, then paste signals to check:", reply_markup=InlineKeyboardMarkup([
            [btn("🔵 Quotex", "cb:quotex", "primary"), btn("🟣 Pocket Option", "cb:pocket_option", "success")]
        ]))
        return
    await run_checker_for_broker(message, chat_id, session, sigs[0].broker, application, uid)


async def choose_checker_broker(message) -> None:
    await message.reply_text("Select a broker to check the current list, or paste another list separately:", reply_markup=InlineKeyboardMarkup([
        [btn("🔵 Check with Quotex", "cb:quotex", "primary"), btn("🟣 Check with Pocket Option", "cb:pocket_option", "success")],
        [btn("📋 Paste a Separate List", "checker:paste", "success")],
    ]))


async def run_checker_for_broker(message, chat_id: int, session, broker: str, application, uid: int) -> None:
    meta, sigs = signals.load_active(chat_id)
    if not sigs:
        await message.reply_text(
            "No saved list yet. Tap Future Signals first, or paste a list to check, one per line:\n"
            "14:05 EURUSD_otc CALL\n14:09 GBPUSD_otc PUT", reply_markup=menu_for(chat_id))
        return
    try:
        await signals.check_signals(session, sigs, broker=broker)
        for signal in sigs:
            signal.broker = broker
        signals.update_active(chat_id, sigs)
    except Exception as e:
        await message.reply_text(f"Check failed: {e}")
        return
    extra = await pnl_update(chat_id, meta["id"], meta, sigs, session)
    await maybe_send_future_session_report(message.get_bot(), chat_id, meta, sigs, session)
    label = "POCKET OPTION" if broker == "pocket_option" else "QUOTEX"
    availability = await checker_pair_availability(session, sigs, broker)
    messages = await send_summary(message, chat_id, signals.format_summary(meta, sigs, [f"BROKER: {label}", *availability, *extra]))
    watch_checker(application, chat_id, uid, meta["id"], messages, [f"BROKER: {label}", *availability])


async def checker_pair_availability(session, sigs, broker):
    try:
        markets = await feed.get_all_markets(session, broker)
        lines = ["PAIR AVAILABILITY:"]
        for pair in dict.fromkeys(signal.pair for signal in sigs):
            market = markets.get(pair)
            if market is None:
                status = "⚠️ unavailable"
            elif market.get("open"):
                status = "✅ available now"
            else:
                status = "⛔ unavailable right now"
            lines.append(f"{pair}: {status}")
        return lines
    except Exception as exc:
        log.warning("Signal checker market availability lookup failed: %s", exc)
        return ["PAIR AVAILABILITY: ⚠️ couldn't refresh market status"]


def scan_settings(meta):
    settings = (meta or {}).get("direction_scan") or {}
    return bool(settings.get("supertrend")), bool(settings.get("pressure"))


def direction_scan_menu(meta):
    trend, pressure = scan_settings(meta)
    text = ("⚙️ DIRECTION SCAN SETTINGS\n" + LINE +
            f"\nAuto Supertrend: {'ON' if trend else 'OFF'}"
            f"\nAuto candle pressure: {'ON' if pressure else 'OFF'}\n\n"
            "Auto scans check only the next upcoming signal every 5 seconds, then move to the next entry.\n"
            "Manual scans also check only the next signal and work when auto is off.\n"
            "Pressure uses the previous closed candle's close position in its range (60% threshold).\n"
            "When both are enabled, direction changes only when both agree.")
    buttons = [
        [btn(f"Auto Supertrend · {'ON' if trend else 'OFF'}", "cf:toggletrend", "success" if trend else "primary")],
        [btn(f"Auto Pressure · {'ON' if pressure else 'OFF'}", "cf:togglepressure", "success" if pressure else "primary")],
        [btn("Scan Supertrend", "cf:trend", "primary"), btn("Scan Pressure", "cf:pressure", "primary")],
        [btn("Scan Both", "cf:both", "primary")],
        [btn("Back to Checker", "cf:back", "danger")],
    ]
    return text, InlineKeyboardMarkup(buttons)


async def read_direction_indicators(session, broker, pair):
    try:
        async with supertrend_scan_limit:
            payload = await feed.api_get(session, "/candles", broker=broker, pair=pair, count=100)
        frame = feed.parse_candles(payload, broker)
        trend = signals.pulse_direction(frame, broker, include_forming=True)
        pressure = None
        if frame is not None and not frame.empty:
            now = datetime.utcnow() + timedelta(hours=6 if broker == "pocket_option" else signals.FEED_UTC)
            ends = frame.index + (pd.Timedelta(minutes=1) if signals.CANDLE_TIME_IS_OPEN else pd.Timedelta(0))
            closed = frame.loc[ends <= now]
            if not closed.empty:
                candle = closed.iloc[-1]
                span = float(candle["high"] - candle["low"])
                if span > 0:
                    buy = (float(candle["close"]) - float(candle["low"])) / span
                    if 0 <= buy <= 1:
                        pressure = "CALL" if buy >= 0.60 else "PUT" if buy <= 0.40 else "NEUTRAL"
        return trend, pressure
    except Exception:
        log.exception("Direction scan failed for %s %s", broker, pair)
        return None, None


def next_direction_signal(sigs):
    now = signals.now_feed()
    upcoming = [s for s in sigs if s.result in ("PENDING", "NO DATA")
                and datetime.fromisoformat(s.entry) > now]
    return min(upcoming, key=lambda s: (s.entry, s.pair, s.strategy), default=None)


async def sync_list_supertrend(session, chat_id, meta, sigs, cache=None, mode=None):
    """Scan only enabled indicators, or the explicitly requested manual mode."""
    if not meta:
        return [], []
    trend_on, pressure_on = scan_settings(meta) if mode is None else (mode in ("trend", "both"), mode in ("pressure", "both"))
    if not trend_on and not pressure_on:
        return [], []
    cache = {} if cache is None else cache
    upcoming = next_direction_signal(sigs)
    if upcoming is None:
        return [], []
    keys = {(upcoming.broker or "quotex", upcoming.pair)}
    for key in keys:
        if key not in cache:
            cache[key] = asyncio.create_task(read_direction_indicators(session, *key))
    readings = {key: await cache[key] for key in keys}
    latest, current = signals.load_saved_list(chat_id, meta["id"])
    if not latest or (mode is None and scan_settings(latest) != (trend_on, pressure_on)):
        return [], []
    changes = []
    for signal in current:
        if (signal.entry, signal.pair, signal.strategy, signal.side) != (upcoming.entry, upcoming.pair, upcoming.strategy, upcoming.side):
            continue
        if signal.result not in ("PENDING", "NO DATA") or datetime.fromisoformat(signal.entry) <= signals.now_feed():
            continue
        trend, pressure = readings.get((signal.broker or "quotex", signal.pair), (None, None))
        votes = ([trend] if trend_on else []) + ([pressure] if pressure_on else [])
        # Neutral, missing or conflicting readings leave the original direction intact.
        if not votes or any(v not in ("CALL", "PUT") for v in votes) or len(set(votes)) != 1:
            continue
        target = signals.supertrend_target(votes[0], signal.strategy, signal.broker or "quotex")
        if signal.side != target:
            entry = signals.feed_to_display(datetime.fromisoformat(signal.entry)).strftime("%H:%M")
            stamp = signals.feed_to_display(signals.now_feed()).strftime("%m-%d %H:%M")
            source = "Supertrend + pressure" if trend_on and pressure_on else "Supertrend" if trend_on else "Pressure"
            changes.append(f"{stamp} · {entry} · {signal.name or signal.pair} · {signal.side} → {target} ({source})")
            signal.side = target
    if changes:
        history = (latest.get("supertrend_changes", []) + changes)[-50:]
        signals.update_saved_list_by_id(chat_id, meta["id"], current, supertrend_changes=history)
    errors = [pair for (_, pair), (trend, pressure) in readings.items()
              if (trend_on and trend is None) or (pressure_on and pressure is None)]
    return changes, errors


async def direction_scan_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    if not accounts.maintenance_mode():
        await scan_generated_supertrends(context.application.bot_data["session"], context.bot)


live_session_setup = {}


def scan_name(meta) -> str:
    return {"pro": "Pro Scan", "advance": "Advance Scan", "deep": "Deep Scan", "micro": "Micro Trend Scan", "falcon": "Falcon Eye Scan", "autoheat": "Auto Heatmap"}.get(
        meta.get("scan_mode"), "Fast Scan")


def pressure_on(meta) -> bool:
    return meta.get("pressure", meta.get("scan_mode") != "pro")   # sessions started before this option


def pressure_label(meta) -> str:
    return f"Pressure {'ON' if pressure_on(meta) else 'OFF'}"


def partial_label(meta) -> str:
    minutes = meta.get("partial_minutes")
    return f"Partial report every {minutes} minutes." if minutes else "Automatic partial report: OFF."


def window_label(meta) -> str:
    if entry_gap(meta) == 1:
        return " · next candle entry"
    return f" · {entry_gap(meta)} min entry window"


async def show_live_pair_options(q, state):
    selected = state.get("scan_pairs")
    selection = ("Auto Heat · ≥80 or top 8" if state.get("pair_mode") == "heat_auto" else
                 "All eligible pairs" if selected is None else f"{len(selected)} pairs selected")
    await show(q, f"📡 Live Session · {live_market_label(state)}\n{selection}\nSelect pair options",
               InlineKeyboardMarkup([
        [btn("🎯 Payout", "lsess:payout", "primary"), btn("🔥 Heatmap Auto", "lsess:heat:0", "primary")],
        [btn("Auto · Continue", "lsess:auto", "success")],
        [btn("Back", f"lsess:broker:{state['broker']}", "danger")]]))


async def mm_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Pick the money management system, from Live Session or Future Signals."""
    q = update.callback_query
    user = update.effective_user
    if not user or q.message.chat_id != user.id or not accounts.has_access(user.id):
        await q.answer("Use your private bot chat with an active subscription.", show_alert=True)
        return
    parts = q.data.split(":")
    where = parts[-1]
    if parts[1] == "set":
        pnl.set_system(user.id, parts[2])
    elif parts[1] == "masa":
        pnl.adjust_masaniello(user.id, parts[2], 1 if parts[3] == "up" else -1)
    await q.answer()
    chosen = pnl.current_system(pnl.account(user.id))
    rows = [[btn(("✅ " if key == chosen else "") + name, f"mm:set:{key}:{where}",
                 "success" if key == chosen else "primary")] for key, name in pnl.SYSTEMS.items()]
    if chosen == "masaniello":
        n, k, bank = pnl.masa_settings(pnl.account(user.id))
        for field, label in (("trades", f"Trades: {n}"), ("wins", f"Target wins: {k}"),
                             ("bank", f"Balance used: {bank * 100:.0f}%")):
            rows.append([btn("➖", f"mm:masa:{field}:down:{where}", "danger"), btn(label, "noop", "primary"),
                         btn("➕", f"mm:masa:{field}:up:{where}", "success")])
    if where == "confirm":                       # back to the screen with the Start button
        mode = live_session_setup.get(q.message.chat_id, {}).get("message_mode")
        back = f"lsess:msg:{mode}" if mode else "lsess:start"
        if mode == "chart":                      # straight back to the start screen, theme kept
            back = f"lsess:theme:{live_session_setup[q.message.chat_id].get('chart_theme') or chart.DEFAULT_THEME}"
    else:
        back = "lsess:auto" if where == "live" else "future"
    rows.append([btn("Back", back, "danger")])
    await show(q, "💰 MONEY MANAGEMENT\n"
                  f"Selected: {pnl.system_label(pnl.account(user.id))}\n\n"
                  "Applies to your whole demo balance (live sessions and future lists), "
                  "for trades from now on.", InlineKeyboardMarkup(rows))


LIVE_CATEGORIES = (("currencies", "💱 Currencies"), ("crypto", "🪙 Crypto"), ("commodities", "🛢 Commodities"),
                   ("stocks", "📈 Stocks"), ("indices", "📊 Indices"))


FALCON_REFRESH_MINUTES = int(os.getenv("FALCON_REFRESH_MINUTES", "10"))
_falcon_cache: dict[int, dict] = {}      # session id -> {"built", "running", "done", "total", "pairs"}


def falcon_trend(frame):
    return supertrend.compute(frame)["direction"]          # the same line the Trend Check reads


def ensure_falcon_backtest(context, sid: int, meta: dict) -> dict:
    """Start (or refresh) the background backtest of every pair in this Falcon Eye session."""
    cache = _falcon_cache.setdefault(sid, {"built": None, "running": False, "done": 0, "total": 0,
                                        "pairs": {}, "pro": {}, "heat": {}})
    due = cache["built"] is None or time.monotonic() - cache["built"] > FALCON_REFRESH_MINUTES * 60
    if not cache["running"] and due:
        cache.update(running=True, done=0)
        context.application.create_task(build_falcon_backtest(context, sid, dict(meta), cache))
    return cache


def heat_sides(broker: str, pair: str, frame, results) -> pd.Series:
    """Auto Heatmap replayed candle by candle over the test hour: +1 CALL, -1 PUT, 0 none."""
    directory = backtest.PO_DATA_DIR if broker == "pocket_option" else backtest.DATA_DIR
    history = backtest.load_store(pair, directory)
    data = pd.concat([history, frame]) if history is not None else frame.copy()
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data["dir"] = (data.close > data.open).astype(int) - (data.close < data.open).astype(int)
    sides = {}
    for stamp in data.index[-75:]:
        match = heat_backtests.current_setup(data.loc[:stamp].tail(20160), results, forming=False)
        sides[stamp] = 0 if not match else 1 if match[0] == "CALL" else -1
    return pd.Series(sides)


async def pro_candidates(session, broker: str, pair: str, min_payout) -> dict:
    """Pro Scan setups (80%+ on 5+ samples of its own history) for the next minutes, by entry time."""
    start = next_entry_minute(signals.now_feed())
    _, found, _ = await signals.generate_future(
        session, pairs=[pair], broker=broker, min_payout=max(80, min_payout or 80), strategy_mode=("trend", "time"),
        window=(start, start + timedelta(minutes=FALCON_REFRESH_MINUTES + 10)), all_candidates=True)
    best: dict = {}
    for c in found:
        if c.model_score >= falcon_backtest.MIN_WIN_MTG * 100 and c.oos_n >= falcon_backtest.MIN_TRADES:
            key = datetime.fromisoformat(c.entry)
            if key not in best or (c.model_score, c.oos_n) > (best[key][1], best[key][2]):
                best[key] = (c.side, c.model_score, c.oos_n)
    return best


async def build_falcon_backtest(context, sid: int, meta: dict, cache: dict) -> None:
    """Test all pairs at the selected payout; a pair can be scanned as soon as its own test is done."""
    try:
        session, broker = context.application.bot_data["session"], meta["broker"]
        use_trend, gap, pressure = bool(meta.get("trend_check")), entry_gap(meta), bool(meta.get("pressure"))
        markets = await feed.get_open_markets(session, broker)
        pairs = [m["symbol"] for m in live_market_pairs(markets, meta)]
        cache["total"] = len(pairs)
        try:
            heat = (await asyncio.to_thread(heat_backtests.load)).get(broker, {})
        except Exception:
            log.warning("Falcon: no Auto Heatmap results", exc_info=True)
            heat = {}

        def test(pair, frame):        # one table for every distance the entry window can produce
            extra, results = {}, heat.get(pair, {})
            if results.get("status") == "complete":
                cache["heat"][pair] = results.get("results", [])
                try:
                    extra["Auto Heatmap"] = heat_sides(broker, pair, frame, cache["heat"][pair])
                except Exception:
                    log.warning("Falcon: heatmap replay failed for %s", pair, exc_info=True)
            return {lead: [row for row in falcon_backtest.strong_setups(
                        falcon_backtest.run(frame, falcon_trend, lead, extra, flip_at=FLIP_PRESSURE_PERCENT / 100,
                                            min_body=FLIP_MIN_BODY), use_trend) if row[2] == pressure]
                    for lead in range(2, gap + 2)}

        for pair in pairs:
            sess = live.get(sid)
            if not sess or sess["meta"].get("stopped"):
                _falcon_cache.pop(sid, None)
                return
            try:
                frame = await asyncio.wait_for(signals.load_history(session, pair, 1, broker), 90)
                tables = {} if frame is None or frame.empty else await asyncio.to_thread(test, pair, frame)
                cache["pairs"][pair] = tables if any(tables.values()) else {}
            except Exception:
                log.warning("Falcon backtest failed for %s", pair, exc_info=True)
            try:
                cache["pro"][pair] = await asyncio.wait_for(
                    pro_candidates(session, broker, pair, meta.get("min_payout")), 90)
            except Exception:
                log.warning("Falcon: Pro Scan history failed for %s", pair, exc_info=True)
            cache["done"] += 1
        cache["built"] = time.monotonic()
        log.info("Falcon session %s: %s of %s pairs passed the 1-hour test", sid,
                 sum(bool(v) for v in cache["pairs"].values()), len(pairs))
    except Exception:
        log.exception("Falcon backtest build failed for session %s", sid)
        cache["built"] = time.monotonic() - FALCON_REFRESH_MINUTES * 60 + 60     # retry in a minute
    finally:
        cache["running"] = False


def falcon_choose(cache: dict, broker: str, pair: str, frame, minute, entry, use_trend: bool):
    """The strongest signal for this entry from the 1-hour setups or Pro Scan's history."""
    side, setup = None, {}
    tables = cache["pairs"].get(pair)
    if tables:
        extra = {}
        if pair in cache["heat"]:
            try:
                match = evaluate_heat_candidate(broker, pair, frame[frame.index < minute], minute,
                                                cache["heat"][pair])
                if match:
                    extra["Auto Heatmap"] = 1 if match[0] == "CALL" else -1
            except Exception:
                log.debug("Falcon: heatmap check failed for %s", pair, exc_info=True)
        side, setup = falcon_backtest.pick(frame, minute, entry, tables, falcon_trend, use_trend, extra)
        if side:
            setup["period"] = "1 Hour"
    pro = cache["pro"].get(pair, {}).get(entry)
    if pro and use_trend:
        now = falcon_trend(frame[frame.index < minute]).iloc[-1]
        if (pro[0] == "CALL" and now < 0) or (pro[0] == "PUT" and now > 0):
            pro = None
    if pro and (not side or pro[1] > setup["win_mtg"]):
        return pro[0], {"strategy": "Pro Scan", "pressure": False, "trades": pro[2], "win_mtg": round(pro[1]),
                        "win_direct": None, "period": "History"}
    return side, setup


HOUR_TEST = os.getenv("LIVE_HOUR_TEST", "1") != "0"


async def hour_test(context, meta: dict, pair: str, entry, name: str, heat_results=None) -> dict | None:
    """Last hour of this strategy on this pair with the session's settings. None if under 80% with MTG."""
    try:
        broker = meta["broker"]
        frame, minute = await asyncio.wait_for(
            candle_frame(context.application.bot_data["session"], broker, pair, 220), 4)
        if frame is None:
            return None

        def replay():
            data = frame[frame.index < minute][["open", "high", "low", "close"]].astype(float).dropna().sort_index()
            if len(data) < 100:
                return None
            lead = int((pd.Timestamp(entry) - data.index[-1]) / pd.Timedelta(minutes=1))
            if heat_results is not None:
                sides = heat_sides(broker, pair, data, heat_results)
            else:
                trend = falcon_trend(data)
                sides = pd.Series(falcon_backtest.directions(data, trend)[name], index=data.index)
            return falcon_backtest.hour_stats(data, sides, lead, bool(meta.get("pressure")),
                                              bool(meta.get("trend_check")), FLIP_PRESSURE_PERCENT / 100,
                                              FLIP_MIN_BODY)

        stats = await asyncio.wait_for(asyncio.to_thread(replay), 8)
    except Exception as exc:
        log.warning("1-hour test failed for %s: %r", pair, exc)
        return None
    if not stats:
        return None
    n, direct, won = stats
    passed = n >= falcon_backtest.MIN_TRADES and won / n >= falcon_backtest.MIN_WIN_MTG - 1e-9
    log.info("1-hour test %s %s: %s trades, %s wins with MTG -> %s", name, pair, n, won,
             "signal" if passed else "next pair")
    if not passed:
        return None
    return {"strategy": name, "pressure": bool(meta.get("pressure")), "trades": n, "period": "1 Hour",
            "win_mtg": round(100 * won / n), "win_direct": round(100 * direct / n)}


def theme_markup(prefix: str, back: str) -> InlineKeyboardMarkup:
    """Chart image themes, two to a row."""
    buttons = [btn(name, f"{prefix}:{key}", "primary") for key, (name, _) in chart.THEMES.items()]
    return InlineKeyboardMarkup([*[buttons[i:i + 2] for i in range(0, len(buttons), 2)],
                                 [btn("Back", back, "danger")]])


async def show_live_categories(q, context, state):
    """Pair category, with how many open pairs match the broker, market and payout right now."""
    counts = None
    try:
        markets = await feed.get_open_markets(context.application.bot_data["session"], state["broker"])
        pairs = live_market_pairs(markets, dict(state, asset="all"))
        counts = {key: sum(signals.asset_type(item) == key for item in pairs) for key, _ in LIVE_CATEGORIES}
        counts["all"] = len(pairs)
    except Exception:
        log.warning("Could not count pairs for the live categories", exc_info=True)

    chosen = state.get("cats", ())

    def button(key, name, color):
        label = name if counts is None else f"{name} ({counts[key]})"
        if key in chosen:
            label, color = "✅ " + label, "success"
        return btn(label, f"lsess:cat:{key}", color)

    buttons = [button(key, name, "primary") for key, name in LIVE_CATEGORIES] + [button("all", "All Assets", "success")]
    rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
    if chosen:
        rows.append([btn(f"Continue ({len(chosen)} selected) ▶️", "lsess:catgo", "success")])
    rows.append([btn("Back", "lsess:payout", "danger")])
    broker = "Pocket Option" if state["broker"] == "pocket_option" else "Quotex"
    await show(q, f"{broker} · Select one or more pair categories", InlineKeyboardMarkup(rows))


async def show_live_strategies(q):
    await show(q, "Select scan mode", InlineKeyboardMarkup([
        [btn("🔥 Auto Heatmap", "lsess:bestheat", "success")],
        [btn("⚡ Fast Scan", "lsess:ai", "primary"), btn("💎 Pro Scan", "lsess:pro", "primary")],
        [btn("🔬 Advance Scan", "lsess:advance", "primary"), btn("🔎 Deep Scan", "lsess:deep", "primary")],
        [btn("📶 Micro Trend Scan", "lsess:micro", "primary")],
        [btn("🦅 Falcon Eye Scan", "lsess:falcon", "success")],
        [btn("Back", "lsess:category", "danger")]]))


_pair_heat_cache = {}


async def load_pair_heat(session, broker, pairs):
    semaphore = asyncio.Semaphore(max(1, feed.MAX_PARALLEL))
    result = {}

    async def load(item):
        symbol = item["symbol"]
        key = (broker, symbol)
        cached = _pair_heat_cache.get(key)
        if cached and time.monotonic() - cached[0] < 90:
            result[symbol] = cached[1]
            return
        async with semaphore:
            try:
                frame, minute = await candle_frame(session, broker, symbol)
                if frame is None or frame.empty or frame.index[-1] < minute - pd.Timedelta(minutes=1):
                    return
                score = pair_heatmap.scores(frame)
                if score:
                    result[symbol] = score
                    _pair_heat_cache[key] = (time.monotonic(), score)
            except Exception as exc:
                log.debug("Pair heat unavailable for %s: %r", symbol, exc)

    tasks = [asyncio.create_task(load(item)) for item in pairs]
    if tasks:
        try:
            await asyncio.wait(tasks, timeout=12)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return result


async def show_live_heatmap(q, context, state, page):
    try:
        markets = await feed.get_open_markets(context.application.bot_data["session"], state["broker"])
        pairs = live_market_pairs(markets, state)
        cached = state.get("heat_data")
        if cached and time.monotonic() - cached["loaded"] < 60:
            heat, best = cached["heat"], cached["best"]
        else:
            records = await asyncio.to_thread(monitor.records, 7)
            best = pair_heatmap.best_strategies(records, state["broker"])
            heat = await load_pair_heat(context.application.bot_data["session"], state["broker"], pairs)
            state["heat_data"] = dict(loaded=time.monotonic(), heat=heat, best=best)
    except Exception:
        log.exception("Live Session heatmap lookup failed")
        await show(q, "Couldn't load the heatmap. Please try again.", InlineKeyboardMarkup([
            [btn("Retry", "lsess:heat:0", "primary")], [btn("Back", "lsess:pairs", "danger")]]))
        return
    pairs.sort(key=lambda item: (item["symbol"] not in heat,
                                 -heat.get(item["symbol"], {}).get("heat", 0), item["symbol"]))
    pages = max(1, (len(pairs) + 14) // 15)
    page = max(0, min(page, pages - 1))
    now = signals.now_feed()
    seconds = 60 - now.second
    lines = ["💎 PAIR HEATMAP 💎", live_market_label(state),
             "🟢 Heat ≥85   🟡 70–84   🔴 <70   ⚪ Unavailable",
             f"Mode: {'Auto Heat · ≥80 or top 8' if state.get('pair_mode') == 'heat_auto' else 'Manual Pairs'}",
             f"⏱ Next M1 open in {seconds}s", ""]
    snapshot = []
    selected = state.get("scan_pairs")
    for item in pairs:
        snapshot.append(dict(symbol=item["symbol"], color=pair_heatmap.color(heat.get(item["symbol"])),
                             name=signals.pretty_name(item)))
    state["heat_snapshot"] = snapshot
    auto_symbols = auto_heat_symbols(heat, [item["symbol"] for item in pairs])
    for index in range(page * 15, min((page + 1) * 15, len(pairs))):
        item = pairs[index]
        payout = signals._payout(item) if item.get("payout_percent") is not None else None
        score = heat.get(item["symbol"])
        strategy = best.get(item["symbol"])
        icon = {"w": "⚪", "g": "🟢", "y": "🟡", "r": "🔴"}[snapshot[index]["color"]]
        name = live.partial_pair_name(dict(pair=item["symbol"], name=signals.pretty_name(item)))
        payout_text = f"{payout:g}%" if payout is not None else "N/A"
        checked = (item["symbol"] in auto_symbols if state.get("pair_mode") == "heat_auto" else
                   selected is None or item["symbol"] in selected)
        metrics = (f"heat {score['heat']} · stab {score['stability']} · act {score['activity']:.2f}"
                   f" · agree {score['agreement']}/6"
                   if score else "heat N/A")
        lines.append(f"{index + 1}. {'✅' if checked else '☐'} {icon} {name} · {metrics}")
        if strategy:
            label = strategy_label(strategy["strategy"]) if strategy["strategy"] != "unknown" else "Unknown"
            lines.append(f"   Best {label} · {strategy['wins']}/{strategy['total']} · Payout {payout_text}")
        else:
            lines.append(f"   Best N/A · Payout {payout_text}")
    if not pairs:
        lines.append("No open pairs match these settings.")
    lines.append(f"Page {page + 1}/{pages} · {len(pairs)} pairs")
    lines.append("Choose Auto Heat or select pairs manually.")
    lines.append("Best strategy uses 7-day records with at least 5 decisions.")
    buttons = [[btn("🔥 Auto Heat", "lsess:pairmode:auto", "success"),
                btn("📝 Manual Pairs", "lsess:pairmode:manual", "primary")],
               [btn(f"Only {icon}", f"lsess:color:{color}", "primary")
                for color, icon in (("g", "🟢"), ("y", "🟡"), ("r", "🔴"), ("w", "⚪"))],
               [btn(f"+ {icon}", f"lsess:addcolor:{color}", "primary")
                for color, icon in (("g", "🟢"), ("y", "🟡"), ("r", "🔴"), ("w", "⚪"))],
               [btn("All pairs", "lsess:allpairs", "success"), btn("Clear", "lsess:clearpairs", "danger")]]
    for start in range(page * 15, min((page + 1) * 15, len(pairs)), 5):
        buttons.append([btn(str(i + 1), f"lsess:pick:{i}", "primary")
                        for i in range(start, min(start + 5, (page + 1) * 15, len(pairs)))])
    navigation = []
    if page:
        navigation.append(btn("‹ Previous", f"lsess:heat:{page - 1}", "primary"))
    if page + 1 < pages:
        navigation.append(btn("Next ›", f"lsess:heat:{page + 1}", "primary"))
    if navigation:
        buttons.append(navigation)
    buttons += [[btn("🔄 Refresh", f"lsess:heatrefresh:{page}", "success")], [btn("Back", "lsess:pairs", "danger")]]
    await show(q, "\n".join(lines), InlineKeyboardMarkup(buttons))


def select_heatmap_pairs(state, action, value=None):
    """Store an explicit symbol selection from the displayed heatmap snapshot."""
    snapshot = state.get("heat_snapshot", [])
    state["pair_mode"] = "manual"
    all_symbols = {item["symbol"] for item in snapshot}
    selected = set(state["scan_pairs"]) if state.get("scan_pairs") is not None else set(all_symbols)
    page = 0
    if action == "color":
        selected = {item["symbol"] for item in snapshot if item["color"] == value}
    elif action == "addcolor":
        if state.get("scan_pairs") is None:
            selected = set()
        selected.update(item["symbol"] for item in snapshot if item["color"] == value)
    elif action == "pick":
        index = int(value)
        if not 0 <= index < len(snapshot):
            return 0
        symbol = snapshot[index]["symbol"]
        selected.symmetric_difference_update({symbol})
        page = index // 15
    elif action == "allpairs":
        state.pop("scan_pairs", None)
        return 0
    elif action == "clearpairs":
        selected = set()
    state["scan_pairs"] = sorted(selected)
    return page


async def live_session_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    user = update.effective_user
    chat_id = q.message.chat_id
    if not user or not accounts.has_access(user.id):
        await q.answer("Subscription required.", show_alert=True)
        return
    acct = accounts.get(user.id)
    if not acct.get("channel_id"):
        await q.answer("Please connect the channel first using Connected Channel.", show_alert=True)
        return
    parts = q.data.split(":")
    action = parts[1]
    state = live_session_setup.setdefault(chat_id, {})
    if action == "start":
        state.clear()
        running = [s for s in live.active_sessions(user.id) if (s.get("meta") or {}).get("auto_session")]
        if running and chat_id == user.id:
            sid = running[0]["id"]
            await show(q, f"📡 Your Live Session #{sid} is running.", InlineKeyboardMarkup([
                [btn("⏹ Stop Live", f"livestop:{sid}", "danger")],
                [btn("📤 Send Partial", f"livepartial:{sid}", "success")],
                [btn("🔒 Back", "lsess:locked", "primary")]]))
            return
        await show(q, "📡 LIVE SESSION · Select broker", InlineKeyboardMarkup([
            [btn("Quotex", "lsess:broker:quotex", "primary"), btn("Pocket Option", "lsess:broker:pocket_option", "success")],
            [btn("Back to Home", "home", "danger")]]))
    elif action == "broker":
        state.clear()
        state["broker"] = parts[2]
        await show(q, "Select market", InlineKeyboardMarkup([
            [btn("OTC", "lsess:market:otc", "primary"), btn("Live", "lsess:market:real", "success"),
             btn("Both", "lsess:market:both", "primary")],
            [btn("Back", "lsess:start", "danger")]]))
    elif action == "market" and state.get("broker"):
        broker = state["broker"]
        state.clear()
        state.update(broker=broker, market=parts[2])
        await show(q, "Select payout", InlineKeyboardMarkup([
            [btn(f"{p}%", f"lsess:pay:{p}", "primary") for p in (80, 90)],
            [btn("Back", f"lsess:broker:{broker}", "danger")]]))
    elif action == "pairs" and state.get("market") in ("otc", "real", "both"):
        await show_live_pair_options(q, state)
    elif action == "payout" and state.get("market") in ("otc", "real", "both"):
        await show(q, "Select payout", InlineKeyboardMarkup([
            [btn(f"{p}%", f"lsess:pay:{p}", "primary") for p in (80, 90)],
            [btn("Back", f"lsess:broker:{state['broker']}", "danger")]]))
    elif action == "heat" and state.get("market") in ("otc", "real", "both"):
        state["pair_mode"] = "heat_auto"
        state.pop("scan_pairs", None)
        await show_live_pair_options(q, state)
    elif action == "heatrefresh" and state.get("market") in ("otc", "real", "both"):
        await show_live_pair_options(q, state)
    elif action == "pairmode" and state.get("market") in ("otc", "real", "both"):
        state["pair_mode"] = "heat_auto" if parts[2] == "auto" else "manual"
        state.pop("scan_pairs", None)
        await show_live_pair_options(q, state)
    elif action in ("color", "addcolor", "pick", "allpairs", "clearpairs") and state.get("market") in ("otc", "real", "both"):
        await show_live_pair_options(q, state)
    elif action == "pay" and state.get("market") in ("otc", "real", "both"):
        if parts[2] not in ("80", "90"):
            await q.answer("Select a valid payout for this market.", show_alert=True)
            return
        state["min_payout"] = int(parts[2])
        state.pop("scan_pairs", None)
        state.pop("heat_snapshot", None)
        state.pop("heat_data", None)
        state.pop("asset", None)
        state.pop("cats", None)
        await show_live_categories(q, context, state)
    elif action in ("category", "cat", "catgo") and "min_payout" in state:
        if action == "category":
            await show_live_categories(q, context, state)
        elif action == "cat" and parts[2] != "all":          # tick or untick one category
            state["cats"] = sorted(set(state.get("cats", ())) ^ {parts[2]})
            await show_live_categories(q, context, state)
        else:
            if action == "cat":
                asset, state["cats"] = "all", []
            else:
                asset = ",".join(k for k, _ in LIVE_CATEGORIES if k in state.get("cats", ()))
            if not asset:
                await show_live_categories(q, context, state)
                return
            try:
                markets = await feed.get_open_markets(context.application.bot_data["session"], state["broker"])
                if not live_market_pairs(markets, dict(state, asset=asset)):
                    await q.message.reply_text("No open pairs in that selection right now. Choose others.")
                    return
            except Exception:
                log.warning("Could not check the live category", exc_info=True)
            state["asset"] = asset
            state.pop("scan_pairs", None)
            state.pop("heat_data", None)
            await show_live_strategies(q)
    elif action == "bestheat" and "min_payout" in state:
        state.update(scan_mode="autoheat", pair_mode="heat_auto")
        for key in ("pressure", "pro_window", "entry_window", "partial_minutes"):
            state.pop(key, None)
        await show(q, "Auto Heatmap · Best tested setup · pressure check\n"
                   "ON: flips CALL/PUT when pressure, colour, body and wick all oppose it before posting.\n"
                   "OFF: the tested setup direction alone.",
                   InlineKeyboardMarkup([
            [btn("Pressure ON", "lsess:pr:on", "success"), btn("Pressure OFF", "lsess:pr:off", "primary")],
            [btn("Back", "lsess:auto", "danger")]]))
    elif action == "auto" and "min_payout" in state:
        if state.get("pair_mode") != "heat_auto" and state.get("scan_pairs") == []:
            await q.answer("Select at least one pair in the heatmap.", show_alert=True)
            return
        await show_live_strategies(q)
    elif action in ("deep", "micro") and "min_payout" in state:
        state.pop("pair_mode", None)
        state.update(scan_mode=action)
        state.pop("entry_window", None)
        state.pop("pressure", None)
        state.pop("pro_window", None)
        state.pop("confirmations", None)
        state.pop("partial_minutes", None)
        await show(q, f"{scan_name(state)} · Select pressure mode\n"
                   "ON: flips CALL/PUT when pressure, colour, body and wick all oppose it.\n"
                   "OFF uses the scan direction alone.",
                   InlineKeyboardMarkup([
            [btn("Pressure ON", "lsess:pr:on", "success"), btn("Pressure OFF", "lsess:pr:off", "primary")],
            [btn("Back", "lsess:auto", "danger")]]))
    elif action == "advance" and "min_payout" in state:
        state.pop("pair_mode", None)
        state.update(scan_mode="advance")
        state.pop("entry_window", None)
        state.pop("pressure", None)
        state.pop("pro_window", None)
        state.pop("confirmations", None)
        state.pop("partial_minutes", None)
        await show(q, "🔬 Advance Scan · Select minimum confirmation",
                   InlineKeyboardMarkup([
            [btn(f"{n}/5 indicators", f"lsess:confirm:{n}", "primary") for n in (3, 4, 5)],
            [btn("Back", "lsess:auto", "danger")]]))
    elif action == "confirm" and state.get("scan_mode") == "advance":
        state["confirmations"] = int(parts[2])
        state.pop("pressure", None)
        await show(q, "Advance Scan · Select pressure mode\n"
                   "ON: flips CALL/PUT when pressure, colour, body and wick all oppose it.\n"
                   "OFF uses the scan direction alone.",
                   InlineKeyboardMarkup([
            [btn("Pressure ON", "lsess:pr:on", "success"), btn("Pressure OFF", "lsess:pr:off", "primary")],
            [btn("Back", "lsess:advance", "danger")]]))
    elif action in ("ai", "pro") and "min_payout" in state:
        state["scan_mode"] = "pro" if action == "pro" else "fast"
        for key in ("pair_mode", "pro_window", "entry_window", "pressure"):
            state.pop(key, None)
        await show(q, f"{scan_name(state)} · pressure check\n"
                   "ON: running-candle pressure can change the direction before posting.\n"
                   "OFF: Trend/Time keep their direction; Pulse follows the Supertrend line.",
                   InlineKeyboardMarkup([
            [btn("Pressure ON", "lsess:pr:on", "success"), btn("Pressure OFF", "lsess:pr:off", "primary")],
            [btn("Back", "lsess:auto", "danger")]]))
    elif action == "falcon" and "min_payout" in state:
        for key in ("pair_mode", "entry_window", "pro_window", "confirmations", "partial_minutes", "pressure"):
            state.pop(key, None)
        state["scan_mode"] = "falcon"
        await show(q, "🦅 Falcon Eye Scan · Select pressure mode\n"
                      "ON: flips CALL/PUT when pressure, colour, body and wick all oppose it.\n"
                      "OFF: the tested setup direction alone.",
                   InlineKeyboardMarkup([
            [btn("Pressure ON", "lsess:pr:on", "success"), btn("Pressure OFF", "lsess:pr:off", "primary")],
            [btn("Back", "lsess:auto", "danger")]]))
    elif action == "pr" and "scan_mode" in state:
        state["pressure"] = parts[2] == "on"
        back = (f"lsess:{state['scan_mode']}" if state["scan_mode"] in ("deep", "micro", "falcon") else
                f"lsess:confirm:{state['confirmations']}" if state["scan_mode"] == "advance" else "lsess:auto")
        def gap_button(n, name):                 # 1 = no gap: the next candle
            on = state.get("entry_window") == n
            return btn(name + (" ✅" if on else ""), f"lsess:gap:{n}", "success" if on else "primary")

        await show(q, f"{scan_name(state)} · Select entry window", InlineKeyboardMarkup([
            [gap_button(1, "⚡ Next Candle")],
            [gap_button(3, "3 min"), gap_button(4, "4 min")],
            [gap_button(5, "5 min"), gap_button(6, "6 min")],
            [btn("Back", back, "danger")]]))
    elif action == "gap" and "pressure" in state:
        state["entry_window"] = int(parts[2])
        await show(q, "Select partial report interval", InlineKeyboardMarkup([
            [btn(f"{n} min", f"lsess:report:{n}", "primary") for n in (15, 30, 60)],
            [btn("🔕 Partial OFF", "lsess:report:0", "danger")],
            [btn("Back", f"lsess:pr:{'on' if state['pressure'] else 'off'}", "danger")]]))
    elif action == "report" and "pressure" in state and (
            state.get("scan_mode") != "advance" or state.get("confirmations") in (3, 4, 5)):
        state["partial_minutes"] = int(parts[2])
        state.pop("message_mode", None)
        await show(q, "Select message mode for signals and results", InlineKeyboardMarkup([
            [btn("🖼 Chart image", "lsess:msg:chart", "primary"), btn("📝 Text only", "lsess:msg:text", "primary")],
            [btn("Back", "lsess:auto", "danger")]]))
    elif action == "msg" and parts[2] == "chart" and "partial_minutes" in state:
        state["message_mode"] = "chart"
        await show(q, "🎨 Choose the chart theme",
                   theme_markup("lsess:theme", f"lsess:report:{state['partial_minutes']}"))
    elif action in ("msg", "mtgp", "trend", "theme") and "partial_minutes" in state and (action == "msg" or "message_mode" in state):
        if action == "msg":
            state["message_mode"] = parts[2]
        elif action == "theme":
            state["chart_theme"] = parts[2]
        elif action == "trend":
            state["trend_check"] = parts[2] == "on"
        else:
            state["mtg_check"] = parts[2] == "on"
        mode_label = ("Text only" if state["message_mode"] != "chart" else
                      f"Chart image · {chart.THEMES[state.get('chart_theme') or chart.DEFAULT_THEME][0]}")
        mtg_on = state.get("mtg_check", False)
        trend_on = state.get("trend_check", False)
        await show(q, f"📡 {scan_name(state)} · {state['broker']} · {live_market_label(state)}\n"
                   f"{pressure_label(state)}{window_label(state)}\n"
                   f"{partial_label(state)}\n"
                   f"Signals and results: {mode_label}\n"
                   f"Money management: {pnl.system_label(pnl.account(user.id))}\n"
                   f"MTG pressure check: {'ON' if mtg_on else 'OFF'}\n"
                   f"Trend check: {'ON' if trend_on else 'OFF'}",
                   InlineKeyboardMarkup([[btn(f"📈 Trend Check: {'ON ✅' if trend_on else 'OFF'}",
                                              f"lsess:trend:{'off' if trend_on else 'on'}",
                                              "success" if trend_on else "primary")],
                                         [btn(f"🔄 MTG Pressure Check: {'ON ✅' if mtg_on else 'OFF'}",
                                              f"lsess:mtgp:{'off' if mtg_on else 'on'}",
                                              "success" if mtg_on else "primary")],
                                         [btn("💰 Money Management", "mm:menu:confirm", "primary")],
                                         [btn("Start Live Session", "lsess:go", "success")],
                                         [btn("Back", f"lsess:report:{state['partial_minutes']}", "danger")]]))
    elif action == "go" and "partial_minutes" in state and state.get("message_mode") in ("chart", "text") and (
            state.get("scan_mode") != "advance" or state.get("confirmations") in (3, 4, 5)):
        if chat_id != user.id:
            await q.answer("Start Live Session in your private bot chat to access the owner-only stop control.",
                           show_alert=True)
            return
        if any((s.get("meta") or {}).get("auto_session") for s in live.active_sessions(user.id)):
            await q.answer("An automatic live session is already running.", show_alert=True)
            return
        try:
            await context.bot.send_message(acct["channel_id"],
                f"📡 LIVE SESSION CONNECTED\nBroker: {state['broker'].replace('_', ' ').upper()}\n"
                f"Market: {live_market_label(state)}\n{scan_name(state)} started · {pressure_label(state)}{window_label(state)}.")
        except Exception:
            log.exception("Could not connect live session channel for user %s", user.id)
            await q.answer("Cannot post to the channel. Connect the channel and check bot permissions first.", show_alert=True)
            return
        now = signals.now_feed().isoformat()
        state.pop("heat_snapshot", None)
        state.pop("heat_data", None)
        sid = live.create_session(user.id, acct["channel_id"], acct.get("channel_title") or "", [],
                                  dict(state, auto_session=True, last_partial=now,
                                       progress_chat=chat_id, progress_message=q.message.message_id))
        schedule_auto_live_session(context.application, sid)
        state.clear()
        await show(q, f"📡 Live Session #{sid} connected\n\n🔎 Scanner starting…\n░░░░░░░░░░ 0%",
                   InlineKeyboardMarkup([[btn("⏹ Stop Live", f"livestop:{sid}", "danger")],
                                         [btn("📤 Send Partial", f"livepartial:{sid}", "success")],
                                         [btn("🔒 Back to Home", "lsess:locked", "primary")]]))
    elif action == "locked":
        await q.answer("Stop the live session to unlock Back.", show_alert=True)
    else:
        await q.answer("Please restart Live Session setup.", show_alert=True)


async def live_scan_progress(bot, sid, percent, detail):
    _scan_percent[sid] = (max(0, min(100, int(percent))), time.monotonic())   # also drives the channel banner
    sess = live.get(sid)
    if not sess:
        return
    meta = sess.get("meta") or {}
    if meta.get("stopped") or not meta.get("progress_message") or meta.get("progress_chat") != sess["user_id"]:
        return
    percent = max(0, min(100, percent))
    filled = percent // 10
    bar = "🟩" * filled + "⬜" * (10 - filled)
    text = f"📡 LIVE SESSION #{sid} · {scan_name((live.get(sid) or {}).get('meta') or {})}\n{bar} {percent}%\n{detail}"
    try:
        await bot.edit_message_text(chat_id=meta["progress_chat"], message_id=meta["progress_message"],
            text=text, reply_markup=InlineKeyboardMarkup([
                [btn("⏹ Stop Live", f"livestop:{sid}", "danger")],
                [btn("📤 Send Partial", f"livepartial:{sid}", "success")],
                [btn("🔒 Back to Home", "lsess:locked", "primary")]]))
    except BadRequest as exc:
        if "not modified" not in str(exc).lower():
            log.debug("Live scanner progress edit failed for %s: %s", sid, exc)
    except Exception:
        log.debug("Live scanner progress unavailable for %s", sid, exc_info=True)


def live_market_label(meta):
    market = meta.get("market", "both")
    floor = max(80, meta.get("min_payout") or 80)
    name = {"real": "Live", "otc": "OTC"}.get(market, "OTC + Live")
    asset = meta.get("asset", "all")
    category = "" if asset == "all" else " · " + " + ".join(k.title() for k in asset.split(","))
    return f"{name} · payout ≥ {floor}%{category}"


def live_market_pairs(markets, meta):
    """The selected payout applies to every pair, OTC and Live alike (never below 80%)."""
    market = meta.get("market", "both")
    floor = max(80, meta.get("min_payout") or 80)
    asset = meta.get("asset", "all")
    selected = []
    for item in markets.values():
        otc = item["symbol"].lower().endswith("_otc")
        if (market == "otc" and not otc) or (market == "real" and otc):
            continue
        if signals._payout(item) < floor or (asset != "all" and signals.asset_type(item) not in asset.split(",")):
            continue
        selected.append(item)
    return sorted(selected, key=lambda item: (-signals._payout(item), item["symbol"]))


def live_scan_pairs(markets, meta):
    pairs = live_market_pairs(markets, meta)
    selected = meta.get("scan_pairs")
    if selected is None:
        return pairs
    allowed = set(selected)
    return [item for item in pairs if item["symbol"] in allowed]


_auto_heat_sets = {}


def auto_heat_symbols(heat, symbols):
    ranked = sorted((symbol for symbol in symbols if symbol in heat),
                    key=lambda symbol: (-heat[symbol]["heat"], symbol))
    return set(ranked[:8]) | {symbol for symbol in ranked if heat[symbol]["heat"] >= 80}


async def get_live_scan_pairs(session, markets, meta):
    """Pairs to scan now, leaving out the ones locked after a loss."""
    locked = live.locked_pairs(meta)
    return [item for item in await _live_scan_candidates(session, markets, meta) if item["symbol"] not in locked]


async def _live_scan_candidates(session, markets, meta):
    if meta.get("pair_mode") != "heat_auto":
        return live_scan_pairs(markets, meta)
    pairs = live_market_pairs(markets, meta)
    key = (meta["broker"], tuple(sorted(item["symbol"] for item in pairs)))
    cached = _auto_heat_sets.get(key)
    if cached and time.monotonic() - cached[0] < 60:
        heat = cached[1]
    else:
        heat = await load_pair_heat(session, meta["broker"], pairs)
        _auto_heat_sets[key] = (time.monotonic(), heat)
    selected = auto_heat_symbols(heat, [item["symbol"] for item in pairs])
    return sorted((item for item in pairs if item["symbol"] in selected),
                  key=lambda item: (-heat[item["symbol"]]["heat"], item["symbol"]))


# Same generation method as the Future Signal list, each strategy evaluated on its own.
LIVE_STRATEGIES = ("trend", "time", "pulse")
LIVE_MIN_SCORE = 80         # Trend or Time of Day must have matched at least this % of past samples
LIVE_MIN_SAMPLES = 5        # so that 1 of 1 cannot count as 100%
LIVE_GAP_MINUTES = 3        # minimum time between two entries
LIVE_HORIZON_MINUTES = 3    # a setup must start within this many minutes of the earliest free one
PRESSURE_SECONDS = 5        # how often a waiting signal's direction is re-read
SIGNAL_LEAD = 40             # start sending here, so it lands in the channel about 35 s before entry
POST_LEAD = SIGNAL_LEAD
STRONG_MIN_NOTICE = max(int(os.getenv("LIVE_STRONG_MIN_NOTICE", "20")), live.LATE_GRACE + 5)  # seconds
_auto_scan_locks: dict[int, asyncio.Lock] = {}


def candle_pressure(candle) -> str:
    span = float(candle["high"] - candle["low"])
    if not span > 0:
        return "NEUTRAL"
    buy = (float(candle["close"]) - float(candle["low"])) / span
    return "CALL" if buy >= 0.60 else "PUT" if buy <= 0.40 else "NEUTRAL"


async def candle_frame(session, broker, pair, count=100):
    """(frame indexed by candle OPEN time, current feed minute) or (None, None)."""
    payload = await feed.api_get(session, "/candles", broker=broker, pair=pair, count=count)
    frame = feed.parse_candles(payload, broker)
    if frame is None or frame.empty:
        return None, None
    if not signals.CANDLE_TIME_IS_OPEN:
        frame = frame.set_axis(frame.index - pd.Timedelta(minutes=1))
    now = datetime.utcnow() + timedelta(hours=6 if broker == "pocket_option" else signals.FEED_UTC)
    return frame, pd.Timestamp(now).floor("min")


def timed_pressure(frame, minute) -> str | None:
    """Pressure for Advance/Deep Scan. They run seconds after a candle opens, when the running candle is
    often missing or still flat, so fall back to the candle that has just closed."""
    for stamp in (minute, minute - pd.Timedelta(minutes=1)):
        if stamp in frame.index:
            side = candle_pressure(frame.loc[[stamp]].iloc[-1])
            if side != "NEUTRAL":
                return side
    return None


async def running_pressure(session, broker, pair):
    frame, minute = await candle_frame(session, broker, pair)
    if frame is None or minute not in frame.index:
        return None
    return candle_pressure(frame.loc[[minute]].iloc[-1])


async def current_supertrend(session, broker, pair):
    """Pulse direction from the Supertrend as it is right now, forming candle included."""
    raw = await signals.live_pulse_direction(session, pair, broker, include_forming=True)
    side = signals.supertrend_target(raw, "pulse", broker)
    return side if side in ("CALL", "PUT") else None


def rank_setups(candidates, entry):
    """Setups for one entry minute: measured 100% -> 80% first, then pulse-only ones (by payout)."""
    groups = {}
    for c in candidates:
        if datetime.fromisoformat(c.entry) == entry:
            groups.setdefault((c.pair, c.side), {})[c.strategy] = c
    ranked = []
    for votes in groups.values():
        history = [votes[n] for n in ("trend", "time") if n in votes
                   and votes[n].model_score >= LIVE_MIN_SCORE and votes[n].oos_n >= LIVE_MIN_SAMPLES]
        if history:
            best = max(history, key=lambda c: (c.model_score, c.oos_n))
            score = (1, best.model_score, best.oos_n, len(votes), best.payout)
        elif "pulse" in votes:
            best = votes["pulse"]
            score = (0, 0, 0, len(votes), best.payout)
        else:
            continue
        ranked.append((score, best, [n.upper() for n in LIVE_STRATEGIES if n in votes]))
    ranked.sort(key=lambda r: r[0], reverse=True)
    return ranked


def has_queued_signal(sess) -> bool:
    """Block scanning while a post is pending or its delivery is uncertain."""
    now = signals.now_feed()
    return any(i["status"] == "pending" or
               (i.get("delivery_unconfirmed") and now < datetime.fromisoformat(i["entry"]) + timedelta(minutes=1))
               for i in sess["items"])


def next_entry_minute(now):
    """First candle open that still leaves enough time to place the trade."""
    soonest = now + timedelta(seconds=STRONG_MIN_NOTICE)
    floor = soonest.replace(second=0, microsecond=0)
    return floor if floor == soonest else floor + timedelta(minutes=1)


SCAN_TIMEOUT_SECONDS = int(os.getenv("LIVE_SCAN_TIMEOUT_SECONDS", "300"))


async def auto_live_session_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    if context.job.data and context.job.data.get("sid") is not None:
        start_banner(context.application, context.job.data["sid"])
    if accounts.maintenance_mode():
        return
    sid = context.job.data["sid"]
    lock = _auto_scan_locks.setdefault(sid, asyncio.Lock())
    if lock.locked():
        return
    async with lock:
        try:
            await asyncio.wait_for(_auto_live_scan(context, sid), SCAN_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            log.warning("Stuck scan for session %s cancelled after %ss", sid, SCAN_TIMEOUT_SECONDS,
                        exc_info=True)


def awaiting_result(sess) -> list[dict]:
    return [i for i in sess["items"] if i["status"] == "sent" and not i.get("result")]


async def queue_best_setup(context, sid, pool, pulse_pair: str | None = None,
                           horizon: int = LIVE_HORIZON_MINUTES) -> None:
    """Queue one signal: Trend/Time of Day 80%+ first; Pulse on pulse_pair only when nothing is open."""
    sess = live.get(sid)
    if not sess or sess["meta"].get("stopped") or has_queued_signal(sess):
        return
    broker = sess["meta"]["broker"]
    session = context.application.bot_data["session"]
    earliest = next_entry_minute(signals.now_feed() + timedelta(seconds=POST_LEAD + 10 - STRONG_MIN_NOTICE))
    taken = [datetime.fromisoformat(i["entry"]) for i in sess["items"] if i["status"] in ("sent", "pending")]
    if taken:
        earliest = max(earliest, max(taken) + timedelta(minutes=1))
    open_pairs = {i["pair"] for i in awaiting_result(sess)}
    everything = [c for candidates in pool.values() for c in candidates if c.pair not in open_pairs]
    minutes = [grid_entry(earliest, entry_gap(sess["meta"]))]     # only the next slot on the pattern
    choices = [(e, r) for e in minutes for r in rank_setups(everything, e) if r[0][0] == 1]
    if pulse_pair and not open_pairs:            # fallback, only after every Trend/Time choice
        choices += [(e, r) for e in minutes for r in rank_setups(pool.get(pulse_pair, []), e) if r[0][0] == 0]
    for entry, (score, best, names) in choices:
        if score[0] == 0:                        # pulse: direction is the current Supertrend line
            try:
                side = await current_supertrend(session, broker, best.pair)
                if side is None:
                    continue
                best = replace(best, side=side)
            except Exception as exc:
                log.warning("Pulse check failed for %s: %r", best.pair, exc)
                continue
        tested = None
        if HOUR_TEST and score[0] == 0:
            tested = await hour_test(context, sess["meta"], best.pair, entry, "Fast")
            if not tested:
                continue
        current = live.get(sid)
        if not current or current["meta"].get("stopped") or has_queued_signal(current):
            return
        if entry < signals.now_feed() + timedelta(seconds=POST_LEAD):
            continue
        for idx in live.append_signals(sid, [replace(best)]):
            if tested:
                live.update_item(sid, idx, falcon_setup=tested)
            live.update_item(sid, idx, setup="+".join(names), history_n=best.oos_n if score[0] else 0,
                             original_side=best.side, flipped=False, pressure_only=True, pulse_only=not score[0],
                             use_pressure=False, confirm_pressure=pressure_on(sess["meta"]),
                             post_at=(entry - timedelta(seconds=SIGNAL_LEAD)).isoformat())
            schedule_live(context.application, sid, idx)
            await announce_queued_signal(context.bot, sid, idx)
            await live_scan_progress(context.bot, sid, 100,
                                     f"Next signal queued for {signals.feed_to_display(entry):%H:%M}. "
                                     "Watching its pressure until it posts.")
            return


async def wait_for_open_result(sid, idx) -> bool:
    """Hold a queued signal while an earlier one has no result. False if it got too late to trade."""
    while True:
        sess, it = live.get(sid), live.item(sid, idx)
        if not sess or not it or it["status"] != "pending":
            return False
        if not awaiting_result(sess):
            return True
        left = datetime.fromisoformat(it["entry"]) - signals.now_feed()
        if left < timedelta(seconds=live.LATE_GRACE + 3):
            live.set_status(sid, idx, "cancelled")
            return False
        await asyncio.sleep(2)


async def apply_pressure(context, sid, idx) -> None:
    """Running-candle pressure decides the direction. If it is neutral or missing, Pulse follows the
    Supertrend line colour (green = CALL, red = PUT) and other signals keep their direction."""
    sess, it = live.get(sid), live.item(sid, idx)
    if not sess or not it or it["status"] != "pending" or it.get("locked"):
        return
    session = context.application.bot_data["session"]
    try:
        side = None
        if it.get("use_pressure", True):
            side = await running_pressure(session, it["broker"], it["pair"])
        if side not in ("CALL", "PUT") and it.get("pulse_only"):
            side = await current_supertrend(session, it["broker"], it["pair"])
    except Exception as exc:
        log.warning("Direction read failed for %s: %r", it["pair"], exc)
        return
    it = live.item(sid, idx)                     # it may have been posted while we were reading
    if side in ("CALL", "PUT") and it["status"] == "pending" and not it.get("locked"):
        live.update_item(sid, idx, side=side, flipped=side != it.get("original_side"))


async def pressure_watch_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    sid, idx = context.job.data["sid"], context.job.data["idx"]
    it = live.item(sid, idx)
    if not it or it["status"] != "pending" or it.get("locked"):
        context.job.schedule_removal()
        return
    await apply_pressure(context, sid, idx)


BREAK_TIMER_SECONDS = 10    # how often the channel countdown is edited (faster risks Telegram limits)


def break_timer_text(until, now) -> str:
    left = max(0, math.ceil((until - now).total_seconds()))
    total = max(1, live.BREAK_MINUTES * 60)
    done = max(0, min(10, int(10 * (total - left) / total)))
    return (f"☕ BREAK TIME\n{'🟩' * done}{'⬜' * (10 - done)}\n"
            f"⏳ Time left: {left // 60:02d}:{left % 60:02d}\n"
            f"Scanning resumes at {signals.feed_to_display(until):%H:%M} ({signals.tz_label()})")


async def break_timer_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Post one countdown message in the channel and keep editing it until the break ends."""
    sid = context.job.data["sid"]
    sess = live.get(sid)
    meta = (sess or {}).get("meta") or {}
    if not meta.get("break_until"):
        context.job.schedule_removal()
        return
    until = live.break_until(meta)
    message_id = meta.get("break_message")
    if meta.get("stopped"):
        text = "⏹ Break ended. Live session stopped."
    elif until:
        text = break_timer_text(until, signals.now_feed())
    else:
        text = "✅ Break over. Scanning again."
    try:
        if message_id:
            await context.bot.edit_message_text(chat_id=sess["channel_id"], message_id=message_id, text=text)
        elif until and not meta.get("stopped"):
            sent = await context.bot.send_message(sess["channel_id"], text)
            live.update_session_meta(sid, break_message=sent.message_id)
    except Exception:
        log.warning("Break timer update failed for session %s", sid, exc_info=True)
    if meta.get("stopped") or not until:
        live.update_session_meta(sid, break_until=None, break_message=None)
        context.job.schedule_removal()


# ---- channel banner while the session is scanning: progress bar + animation -------------------------
BANNER_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "falcon_analyzing.mp4")
BANNER_SECONDS = 15                      # leave channel capacity for scheduled signal posts
_banner_locks: dict[int, asyncio.Lock] = {}
_banner_hold: dict[int, float] = {}      # session id -> do not show until (a result is being posted)
_scan_percent: dict[int, tuple[int, float]] = {}
_banner_file_id: str | None = None


def banner_caption(sid: int, meta: dict) -> str:
    percent, at = _scan_percent.get(sid, (0, -100.0))
    if time.monotonic() - at > 20 or percent >= 100:       # no fresh figure from the scanner: keep it moving
        percent = int(time.monotonic() * 4) % 90 + 5
    filled = max(0, min(10, percent // 10))
    return (f"🦅 FALCON EYE · AI SCANNING\n{'▰' * filled}{'▱' * (10 - filled)}  {percent}%\n"
            f"🔎 {scan_name(meta)} is analyzing the market…")


def banner_wanted(sid: int, sess: dict) -> bool:
    meta = sess.get("meta") or {}
    return bool(meta.get("auto_session") and not meta.get("stopped") and not live.break_until(meta)
                and not has_queued_signal(sess) and not awaiting_result(sess)
                and time.monotonic() >= _banner_hold.get(sid, 0))


async def _send_banner(bot, channel_id, caption: str):
    """Progress above, animation below. Falls back to plain text if the file can't be sent."""
    global _banner_file_id
    if not _banner_file_id and not os.path.exists(BANNER_FILE):
        return await bot.send_message(channel_id, caption, disable_notification=True), False

    async def send(**extra):
        if _banner_file_id:
            return await bot.send_animation(channel_id, _banner_file_id, caption=caption,
                                            disable_notification=True, **extra)
        with open(BANNER_FILE, "rb") as handle:
            return await bot.send_animation(channel_id, handle, caption=caption, width=1280, height=400,
                                            duration=3, disable_notification=True, **extra)

    try:
        message = await send(show_caption_above_media=True)
    except TypeError:                                      # older python-telegram-bot
        message = await send()
    media = message.animation or message.document
    if media:
        _banner_file_id = media.file_id                    # upload once, reuse afterwards
    return message, True


async def update_banner(bot, sid: int, hide: bool = False) -> None:
    async with _banner_locks.setdefault(sid, asyncio.Lock()):
        sess = live.get(sid)
        if not sess:
            return
        meta = sess.get("meta") or {}
        message_id, channel = meta.get("banner_message"), sess["channel_id"]
        try:
            if hide or not banner_wanted(sid, sess):
                if message_id:
                    live.update_session_meta(sid, banner_message=None)
                    await bot.delete_message(channel, message_id)
                return
            caption = banner_caption(sid, meta)
            if not message_id:
                message, is_media = await _send_banner(bot, channel, caption)
                current = live.get(sid)
                if not current or not banner_wanted(sid, current):
                    await bot.delete_message(channel, message.message_id)
                    return
                live.update_session_meta(sid, banner_message=message.message_id, banner_media=is_media)
            elif meta.get("banner_media"):
                try:
                    await bot.edit_message_caption(chat_id=channel, message_id=message_id, caption=caption,
                                                   show_caption_above_media=True)
                except TypeError:
                    await bot.edit_message_caption(chat_id=channel, message_id=message_id, caption=caption)
            else:
                await bot.edit_message_text(chat_id=channel, message_id=message_id, text=caption)
        except BadRequest as exc:
            if "not found" in str(exc).lower():             # removed by hand: send a new one next time
                live.update_session_meta(sid, banner_message=None)
            elif "not modified" not in str(exc).lower():
                log.warning("Scan banner failed for session %s: %s", sid, exc)
        except Exception:
            log.warning("Scan banner failed for session %s", sid, exc_info=True)


async def banner_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    sid = context.job.data["sid"]
    await update_banner(context.bot, sid)
    sess = live.get(sid)
    if not sess or (sess.get("meta") or {}).get("stopped"):
        context.job.schedule_removal()


def start_banner(app, sid: int) -> None:
    name = f"banner:{sid}"
    if not app.job_queue.get_jobs_by_name(name):
        app.job_queue.run_repeating(banner_job, interval=BANNER_SECONDS, first=3, data={"sid": sid}, name=name,
                                    job_kwargs={"max_instances": 1, "coalesce": True})


def start_break_timer(app, sid) -> None:
    name = f"breaktimer:{sid}"
    if not app.job_queue.get_jobs_by_name(name):
        app.job_queue.run_repeating(break_timer_job, interval=BREAK_TIMER_SECONDS, first=1,
                                    data={"sid": sid}, name=name,
                                    job_kwargs={"max_instances": 1, "coalesce": True})


STUCK_POST_SECONDS = 60       # pending this long after its entry: it will never post
STUCK_RESULT_MINUTES = 6      # no result this long after entry and no check queued: check again
GIVE_UP_RESULT_MINUTES = 15   # still nothing: record NO DATA so the session can move on


def recover_stuck_signals(app, sid: int) -> None:
    """One signal at a time means a single lost job would freeze the session, so repair leftovers."""
    sess = live.get(sid)
    if not sess:
        return
    now = signals.now_feed()
    for idx, it in enumerate(sess["items"]):
        age = (now - datetime.fromisoformat(it["entry"])).total_seconds()
        if it["status"] == "pending" and (sid, idx) in _posting_signals:
            continue
        if it["status"] == "pending" and age > STUCK_POST_SECONDS:
            log.warning("Stuck signal %s/%s was never posted; marking missed", sid, idx)
            live.set_status(sid, idx, "missed")
        elif it["status"] == "pending" and now >= datetime.fromisoformat(it["post_at"]) + timedelta(seconds=5):
            if live.classify_entry(it["entry"], now) == "missed":
                live.set_status(sid, idx, "missed")
                log.warning("Signal %s/%s missed its posting deadline", sid, idx)
            elif not app.job_queue.get_jobs_by_name(f"live:{sid}:{idx}"):
                log.warning("Restoring missing post job for signal %s/%s", sid, idx)
                schedule_live(app, sid, idx)
        elif it["status"] == "sent" and not it.get("result") and age > STUCK_RESULT_MINUTES * 60:
            if age > GIVE_UP_RESULT_MINUTES * 60:
                log.warning("Stuck signal %s/%s has no result; recording NO DATA", sid, idx)
                live.set_result(sid, idx, "NO DATA")
            elif not any((job.name or "").startswith(f"liveres:{sid}:{idx}:") for job in app.job_queue.jobs()):
                log.warning("Stuck signal %s/%s lost its result check; queuing it again", sid, idx)
                schedule_result(app, sid, idx, delay=0)


async def _auto_live_scan(context, sid) -> None:
    sess = live.get(sid)
    if not sess or sess.get("meta", {}).get("stopped"):
        context.job.schedule_removal()
        return
    recover_stuck_signals(context.application, sid)
    sess = live.get(sid)
    if has_queued_signal(sess) or awaiting_result(sess):
        return                                   # one signal at a time: wait for its result
    meta = sess["meta"]
    if meta.get("break_until"):                  # also finishes the countdown after a restart
        start_break_timer(context.application, sid)
    until = live.break_until(meta)
    if until:                                    # this job keeps running, so scanning resumes by itself
        await live_scan_progress(context.bot, sid, 100,
                                 f"☕ Break after {live.BREAK_AFTER_LOSSES} losses in a row. "
                                 f"Scanning resumes at {signals.feed_to_display(until):%H:%M}.")
        return
    broker = meta["broker"]
    if meta.get("scan_mode") == "autoheat":
        await best_heat_live_scan(context, sid, meta)
        return
    if meta.get("scan_mode") in ("advance", "deep", "micro", "falcon"):
        await timed_live_scan(context, sid, meta)
        return
    pro = scan_name(meta) == "Pro Scan"         # measured history only: no Pulse
    horizon = entry_gap(meta)
    session = context.application.bot_data["session"]
    try:
        markets_now = await feed.get_open_markets(session, broker)
        pairs = [m["symbol"] for m in await get_live_scan_pairs(session, markets_now, meta)]
        if not pairs:
            await live_scan_progress(context.bot, sid, 100, "No open pairs meet the selected market settings. Retrying.")
            return
        first = meta.get("cursor", 0)
        for offset in range(len(pairs)):
            current = live.get(sid)
            if not current or current["meta"].get("stopped") or has_queued_signal(current) \
                    or awaiting_result(current):
                return
            number = (first + offset) % len(pairs)
            pair = pairs[number]
            live.update_session_meta(sid, cursor=first + offset + 1)
            await live_scan_progress(context.bot, sid, int(100 * number / len(pairs)),
                                     f"Scanning {pair} · pair {number + 1}/{len(pairs)}")
            try:                                 # one failing pair must not stop the scan
                start = next_entry_minute(signals.now_feed())
                _, candidates, _ = await asyncio.wait_for(signals.generate_future(
                    session, pairs=[pair], broker=broker,
                    min_payout=max(80, meta["min_payout"]),
                    strategy_mode=("trend", "time") if pro else LIVE_STRATEGIES,
                    window=(start, start + timedelta(minutes=horizon + 2)),
                    all_candidates=True), timeout=120)
                # this pair only: Trend/Time of Day first, then Pulse
                await queue_best_setup(context, sid, {pair: candidates},
                                       pulse_pair=None if pro else pair, horizon=horizon)
            except Exception as exc:
                log.warning("Live scan skipped %s: %r", pair, exc)
    except Exception as exc:
        log.exception("Auto live session scan failed for %s", sid)
        await live_scan_progress(context.bot, sid, 100,
                                 f"Scan error: {type(exc).__name__}: {str(exc)[:150]}. Retrying.")


_timed_progress_tasks = {}
_timed_progress_last = {}
_heat_results_cache = None


def evaluate_heat_candidate(broker, pair, frame, minute, results):
    directory = backtest.PO_DATA_DIR if broker == "pocket_option" else backtest.DATA_DIR
    history = backtest.load_store(pair, directory)
    data = pd.concat([history, frame]) if history is not None else frame.copy()
    data = data[~data.index.duplicated(keep="last")].sort_index().tail(20160)
    data["dir"] = (data.close > data.open).astype(int) - (data.close < data.open).astype(int)
    return heat_backtests.current_setup(data, results, forming=minute in frame.index)


async def best_heat_live_scan(context, sid, meta):
    global _heat_results_cache
    now = signals.now_feed()
    next_open = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
    entry = grid_entry(next_open, entry_gap(meta))
    if (next_open - now).total_seconds() < 48:
        return
    session = context.application.bot_data["session"]
    broker = meta["broker"]
    try:
        markets = await asyncio.wait_for(feed.get_open_markets(session, broker), timeout=4)
        pairs = await get_live_scan_pairs(session, markets, meta)
        if not _heat_results_cache or time.monotonic() - _heat_results_cache[0] > 60:
            data = await asyncio.to_thread(heat_backtests.load)
            _heat_results_cache = (time.monotonic(), data)
        saved = _heat_results_cache[1].get(broker, {})
    except Exception:
        log.exception("Auto Heatmap lookup failed for session %s", sid)
        return
    pairs = [p for p in pairs if saved.get(p["symbol"], {}).get("status") == "complete"]
    ceilings = {}
    for pair in pairs:
        ranked = heat_backtests.ranked_setups(saved[pair["symbol"]].get("results", []))
        ceilings[pair["symbol"]] = ranked[0][0] if ranked else 0
    pairs = sorted((p for p in pairs if ceilings[p["symbol"]] > 0),
                   key=lambda p: (-ceilings[p["symbol"]], p["symbol"]))
    if not pairs:
        return
    cursor = meta.get("cursor", 0) % len(pairs)
    candidates = []
    for _ in range(len(pairs)):
        remaining = (next_open - signals.now_feed()).total_seconds() - 43
        if remaining < 1:
            break
        current = live.get(sid)
        if not current or current["meta"].get("stopped") or has_queued_signal(current) or awaiting_result(current):
            return
        market = pairs[cursor]
        cursor = (cursor + 1) % len(pairs)
        live.update_session_meta(sid, cursor=cursor)
        try:
            frame, minute = await asyncio.wait_for(candle_frame(session, broker, market["symbol"]),
                                                   timeout=min(3, remaining))
            if frame is None or frame.empty or frame.index[-1] < minute - pd.Timedelta(minutes=1):
                continue
            remaining = (next_open - signals.now_feed()).total_seconds() - 40
            if remaining < 1:
                break
            match = await asyncio.wait_for(asyncio.to_thread(
                evaluate_heat_candidate, broker, market["symbol"], frame, minute,
                saved[market["symbol"]].get("results", [])), timeout=min(3, remaining))
            if match:
                side, strength, setting = match
                candidates.append((strength, market, side, setting))
        except Exception as exc:
            log.debug("Auto Heatmap skipped %s: %r", market["symbol"], exc)
    if not candidates or (next_open - signals.now_feed()).total_seconds() < 40:
        return
    current = live.get(sid)
    if not current or current["meta"].get("stopped") or has_queued_signal(current) or awaiting_result(current):
        return
    tested = None
    for _, market, side, setting in sorted(candidates, key=lambda c: c[0], reverse=True):
        if not HOUR_TEST:
            break
        tested = await hour_test(context, meta, market["symbol"], entry, "Auto Heatmap",
                                 saved[market["symbol"]].get("results", []))
        if tested or (next_open - signals.now_feed()).total_seconds() < 40:
            break
    if (HOUR_TEST and not tested) or (next_open - signals.now_feed()).total_seconds() < 40:
        return
    current = live.get(sid)
    if not current or current["meta"].get("stopped") or has_queued_signal(current) or awaiting_result(current):
        return
    signal = signals.Signal(market["symbol"], entry.isoformat(), side, name=signals.pretty_name(market),
                            broker=broker, payout=signals._payout(market), strategy="autoheat")
    for idx in live.append_signals(sid, [signal]):
        wait = bool(meta.get("pressure"))
        live.update_item(sid, idx, auto_heat_scan=True, tested_setting=setting, confirm_pressure=wait,
                         **({"falcon_setup": tested} if tested else {}),
                         post_at=(entry - timedelta(seconds=SIGNAL_LEAD)).isoformat())
        schedule_live(context.application, sid, idx)
        await announce_queued_signal(context.bot, sid, idx)
        await live_scan_progress(context.bot, sid, 100, f"Next signal queued for {signals.feed_to_display(entry):%H:%M}. "
                                 + ("Pressure is checked before it posts." if wait else "Waiting for its result."))


def timed_pair_progress(bot, sid, pair, number, total):
    now = time.monotonic()
    task = _timed_progress_tasks.get(sid)
    if (task and not task.done()) or now - _timed_progress_last.get(sid, -100) < 2:
        return
    _timed_progress_last[sid] = now
    _timed_progress_tasks[sid] = asyncio.create_task(
        live_scan_progress(bot, sid, int(100 * number / total),
                           f"Scanning {pair} · pair {number}/{total}"))


async def finish_timed_progress(bot, sid, detail):
    task = _timed_progress_tasks.pop(sid, None)
    if task:
        await task
    _timed_progress_last.pop(sid, None)
    await live_scan_progress(bot, sid, 100, detail)


TIMED_GAP_MINUTES = max(1, int(os.getenv("LIVE_TIMED_GAP_MINUTES", "3")))   # entries at :00, :03, :06 ...


def entry_gap(meta: dict) -> int:
    """The session's entry window in minutes (3, 4, 5 or 6)."""
    return int(meta.get("entry_window") or meta.get("pro_window") or TIMED_GAP_MINUTES)


def grid_entry(next_open: datetime, gap: int) -> datetime:
    """First entry time on the gap pattern (:00, :00+gap ...) at or after the given candle."""
    return next_open + timedelta(minutes=-next_open.minute % gap)


FLIP_PRESSURE_PERCENT = int(os.getenv("LIVE_FLIP_PRESSURE", "65"))   # opposite pressure needed to flip


async def forming_candle(session, broker: str, pair: str):
    """The running M1 candle from /tick (/candles only returns closed ones). None if missing or stale."""
    tick = await feed.api_get(session, "/tick", broker=broker, pair=pair)
    candle = (tick or {}).get("forming")
    if not candle or float(tick.get("age_seconds") or 0) > 5 or not 0 <= tick["epoch"] - candle["epoch"] < 60:
        return None
    return pd.Series({k: float(candle[k]) for k in ("open", "high", "low", "close")},
                     name=pd.Timestamp(candle["time"]) if candle.get("time") else None)


FLIP_MIN_BODY = float(os.getenv("LIVE_FLIP_MIN_BODY", "0.40"))   # body as a share of the candle's range


def candle_agrees(candle, side: str) -> tuple[bool, str]:
    """(flip it?, what the candle shows). Flipping needs ALL of these against the signal:
    pressure of FLIP_PRESSURE_PERCENT or more, candle colour, a real body, and the longer wick on the
    side the price was pushed back from (upper wick for a flip to PUT, lower wick for a flip to CALL)."""
    o, h, l, c = (float(candle[k]) for k in ("open", "high", "low", "close"))
    span = h - l
    if span <= 0:
        return False, "CANDLE   flat"
    buyers = (c - l) / span
    body, upper, lower = abs(c - o) / span, (h - max(o, c)) / span, (min(o, c) - l) / span
    call = side == "CALL"
    against = 1 - buyers if call else buyers
    agrees = (against >= FLIP_PRESSURE_PERCENT / 100 - 1e-9 and (c < o if call else c > o)
              and body >= FLIP_MIN_BODY - 1e-9 and (upper >= lower - 1e-9 if call else lower >= upper - 1e-9))
    colour = "🟢 GREEN" if c > o else "🔴 RED" if c < o else "⚪ DOJI"
    return agrees, (f"CANDLE   {colour} · Body {body * 100:.0f}%\n"
                    f"WICKS    Upper {upper * 100:.0f}% · Lower {lower * 100:.0f}%")


async def pressure_check(context, it: dict) -> tuple[str, int | None, str]:
    """(direction to post, buyer %, what was seen) for an Advance, Deep or Heatmap signal about to post.

    Only opposite pressure of FLIP_PRESSURE_PERCENT or more flips CALL/PUT. Otherwise, and when there
    is no candle data, the original direction is kept."""
    side = str(it["side"]).upper()
    try:
        session, broker = context.application.bot_data["session"], it.get("broker", "quotex")
        current = signals.now_feed().replace(second=0, microsecond=0)
        wanted = datetime.fromisoformat(it["entry"]) - timedelta(minutes=1)    # running as the signal posts
        candle = None
        if wanted >= current:
            candle = await asyncio.wait_for(forming_candle(session, broker, it["pair"]), 3)
        if candle is None:                     # already closed, or no fresh tick: last closed candle
            frame, minute = await asyncio.wait_for(candle_frame(session, broker, it["pair"]), 3)
            if frame is not None:
                back = max(current - wanted, timedelta(minutes=1))
                stamp = minute - back
                if stamp in frame.index:
                    candle = frame.loc[[stamp]].iloc[-1]
        buyers = None
        if candle is not None:
            span = float(candle["high"] - candle["low"])
            if span > 0:
                buyers = round(100 * float(candle["close"] - candle["low"]) / span)
    except Exception as exc:
        log.warning("Pressure check failed for %s: %r", it["pair"], exc)
        return side, None, f"pressure check failed ({type(exc).__name__}) → original {side} kept"
    if buyers is None:
        return side, None, f"no usable candle from the feed → original {side} kept"
    agrees, it["candle_detail"] = candle_agrees(candle, side)
    final = ("PUT" if side == "CALL" else "CALL") if agrees else side
    outcome = f"flipped {side} → {final}" if final != side else f"{side} unchanged"
    return final, buyers, f"buyers {buyers}% / sellers {100 - buyers}% → {outcome}"


async def timed_live_scan(context, sid, meta):
    """Scan as a candle opens and schedule the signal on the next gap slot."""
    deep = meta.get("scan_mode") == "deep"
    micro = meta.get("scan_mode") == "micro"
    falcon = meta.get("scan_mode") == "falcon"
    now = signals.now_feed()
    next_open = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
    entry = grid_entry(next_open, entry_gap(meta))
    if (next_open - now).total_seconds() < 48:
        return
    session = context.application.bot_data["session"]
    broker = meta["broker"]
    try:
        markets = await asyncio.wait_for(feed.get_open_markets(session, broker), timeout=4)
    except Exception as exc:
        log.warning("Timed scan market lookup failed for %s: %r", sid, exc)
        return
    pairs = await get_live_scan_pairs(session, markets, meta)
    if meta.get("pair_mode") != "heat_auto":
        pairs = sorted(pairs, key=lambda item: item["symbol"])
    if not pairs or (next_open - signals.now_feed()).total_seconds() < 40:
        return
    tested_pairs = ensure_falcon_backtest(context, sid, meta) if falcon else {}
    cursor = meta.get("cursor", 0) % len(pairs)
    for _ in range(len(pairs)):
        remaining = (next_open - signals.now_feed()).total_seconds() - 40
        if remaining < 1:
            break
        current = live.get(sid)
        if not current or current["meta"].get("stopped") or has_queued_signal(current) or awaiting_result(current):
            return
        number = cursor + 1
        market = pairs[cursor]
        timed_pair_progress(context.bot, sid, market["symbol"], number, len(pairs))
        cursor = (cursor + 1) % len(pairs)
        live.update_session_meta(sid, cursor=cursor)
        if falcon and not (tested_pairs["pairs"].get(market["symbol"]) or tested_pairs["pro"].get(market["symbol"])):
            continue                 # backtest not passed (or not finished) for this pair: next one
        try:
            frame, minute = await asyncio.wait_for(
                candle_frame(session, broker, market["symbol"], 160 if falcon else 100), timeout=min(3, remaining))
            if frame is None or frame.empty or frame.index[-1] < minute - pd.Timedelta(minutes=1):
                continue
            tested = {}
            if falcon:                       # off the event loop: it replays an hour of candles
                side, tested = await asyncio.to_thread(
                    falcon_choose, tested_pairs, broker, market["symbol"], frame, minute, entry,
                    bool(meta.get("trend_check")))
                votes = {}
            elif micro:
                side, green, red = micro_scan.evaluate(frame, minute)
                votes = {"Green candles": str(green), "Red candles": str(red)}
            else:
                side, votes = (deep_scan.evaluate(frame) if deep else
                               advance_scan.evaluate(frame, meta.get("confirmations", 3)))
        except Exception as exc:
            log.debug("Timed scan skipped %s: %r", market["symbol"], exc)
            continue
        if not side:
            continue
        if HOUR_TEST and not falcon:
            name = "Micro Trend" if micro else "Deep" if deep else f"Advance {meta.get('confirmations', 3)}/5"
            tested = await hour_test(context, meta, market["symbol"], entry, name)
            if not tested:
                continue                                  # not eligible: check the next pair
        if (next_open - signals.now_feed()).total_seconds() < 40:
            return
        current = live.get(sid)
        if not current or current["meta"].get("stopped") or has_queued_signal(current) or awaiting_result(current):
            return
        direction = "BUY" if side == "CALL" else "SELL"
        signal = signals.Signal(market["symbol"], entry.isoformat(), side, name=signals.pretty_name(market),
                                broker=broker, payout=signals._payout(market), strategy="falcon" if falcon else "micro" if micro else "deep" if deep else "advance",
                                ta_votes=sum(v == direction for v in votes.values()))
        for idx in live.append_signals(sid, [signal]):
            live.update_item(sid, idx, **({"falcon_scan": True, "falcon_setup": tested} if falcon else {"micro_scan": True} if micro else {"deep_scan": True} if deep else {"advance_scan": True}),
                             confirm_pressure=bool(meta.get("pressure")), indicator_votes=votes,
                             **({"falcon_setup": tested} if tested and not falcon else {}),
                             post_at=(entry - timedelta(seconds=SIGNAL_LEAD)).isoformat())
            schedule_live(context.application, sid, idx)
            await announce_queued_signal(context.bot, sid, idx)
            note = ("Pressure is checked before it posts." if meta.get("pressure")
                    else f"{scan_name(meta)} is waiting for its result.")
            await finish_timed_progress(context.bot, sid,
                                        f"Next signal queued for {signals.feed_to_display(entry):%H:%M}. {note}")
            return


async def send_partial_report(bot, sess: dict) -> int:
    """Post the partial report to the channel (and results group). Returns how many sends failed."""
    chunks = live.format_partial_report_parts(sess)
    user_line = html.escape(report_user_line(sess["user_id"]))
    targets = [sess["channel_id"]] + ([AUTO_RESULTS_GROUP_ID] if AUTO_RESULTS_GROUP_ID is not None else [])
    failed = 0
    for destination in targets:
        for chunk in chunks:
            try:
                await bot.send_message(destination, user_line + "\n" + chunk, parse_mode="HTML")
            except Exception:
                failed += 1
                log.exception("Partial live report delivery failed for session %s", sess["id"])
    return failed


_manual_partial_last: dict[int, float] = {}


async def manual_partial(bot, chat_id: int, user_id: int, sid: int) -> None:
    """The owner tapped Send Partial. The automatic timer is left as it is."""
    sess = live.get(sid)
    if not sess or sess["user_id"] != user_id:
        note = "Session not found."
    elif (sess.get("meta") or {}).get("stopped"):
        note = "This session has already stopped."
    elif not any(item["status"] == "sent" for item in sess["items"]):
        note = "No signals have been posted yet, so there is nothing to report."
    elif time.monotonic() - _manual_partial_last.get(sid, -100) < 10:
        note = "A partial report was just sent. Wait a few seconds before sending another."
    else:
        _manual_partial_last[sid] = time.monotonic()
        try:
            failed = await send_partial_report(bot, sess)
            note = ("📤 Partial report sent." if not failed else
                    "The partial report could not be fully delivered. Check the bot's channel permission.")
        except Exception:
            log.exception("Manual partial report failed for session %s", sid)
            note = "The partial report failed. Please try again."
    await bot.send_message(chat_id, note)


async def auto_live_partial_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    for sess in live.active_sessions():
        meta = sess.get("meta") or {}
        if not meta.get("auto_session") or meta.get("stopped"):
            continue
        now = signals.now_feed()
        if not meta.get("partial_minutes"):
            continue                                 # automatic partial reports are OFF
        if (now - datetime.fromisoformat(meta["last_partial"])).total_seconds() < meta["partial_minutes"] * 60:
            continue
        try:
            await send_partial_report(context.bot, sess)
            live.update_session_meta(sess["id"], last_partial=now.isoformat())
        except Exception:
            log.exception("Partial live report failed for session %s", sess["id"])


def schedule_auto_live_session(app, sid):
    meta = (live.get(sid) or {}).get("meta") or {}
    interval = 5 if meta.get("scan_mode") in ("advance", "deep", "micro", "falcon", "autoheat") else 20
    app.job_queue.run_repeating(auto_live_session_job, interval=interval, first=1,
                               data={"sid": sid}, name=f"autosession:{sid}",
                               job_kwargs={"max_instances": 1, "coalesce": True})


async def scan_generated_supertrends(session, bot):
    cache = {}
    try:
        for raw_id in signals._db():
            if not str(raw_id).lstrip("-").isdigit():
                continue
            chat_id = int(raw_id)
            active, _ = signals.load_active(chat_id)
            if not active or not any(scan_settings(active)):
                continue
            for meta in [active]:
                if not any(scan_settings(meta)):
                    continue
                sigs = [signals.Signal(**item) for item in meta.get("signals", [])]
                changes, _ = await sync_list_supertrend(session, chat_id, meta, sigs, cache)
                if changes:
                    await publish_supertrend_changes(bot, chat_id, meta["id"])
    except Exception:
        log.exception("Periodic Supertrend scan failed")


supertrend_scan_limit = asyncio.Semaphore(feed.MAX_PARALLEL)


def supertrend_change_lines(meta):
    changes = (meta or {}).get("supertrend_changes", [])
    return ["DIRECTION SCAN CHANGES", *changes[-10:]] if changes else []


async def publish_supertrend_changes(bot, chat_id: int, list_id: int):
    active, _ = signals.load_active(chat_id)
    if not active or active["id"] != list_id:
        return
    meta, _ = signals.load_saved_list(chat_id, list_id)
    lines = supertrend_change_lines(meta)
    if not lines:
        return
    text = f"List #{list_id}\n" + "\n".join(lines)
    if text == meta.get("supertrend_notice_text"):
        return
    message_id = meta.get("supertrend_notice_id")
    try:
        if message_id:
            try:
                await bot.edit_message_text(chat_id=chat_id, message_id=message_id, text=text)
            except BadRequest as exc:
                reason = str(exc).lower()
                if "message is not modified" not in reason:
                    if "not found" not in reason and "can't be edited" not in reason:
                        raise
                    message_id = None
        if not message_id:
            sent = await bot.send_message(chat_id=chat_id, text=text)
            message_id = sent.message_id
        signals.update_list_fields(chat_id, list_id, supertrend_notice_id=message_id, supertrend_notice_text=text)
    except Exception:
        log.exception("Couldn't update Supertrend notice for chat %s list %s", chat_id, list_id)


async def future_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    hours = int(context.args[0]) if context.args and context.args[0].isdigit() else None
    await run_future(update.message, update.effective_chat.id, context.application.bot_data["session"], hours,
                     application=context.application, owner_id=update.effective_user.id)


async def checker_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    await run_checker(update.message, update.effective_chat.id, context.application.bot_data["session"],
                      context.application, update.effective_user.id)


async def show(q, text: str, markup, parse_mode: str | None = None) -> None:
    try:
        await q.message.edit_text(text, reply_markup=markup, parse_mode=parse_mode)
    except Exception:
        await q.message.reply_text(text, reply_markup=markup, parse_mode=parse_mode)


async def generate_from_state(q, session, st: dict, application, owner_id: int,
                              hours: int | None = None, minutes: int | None = None, window=None) -> None:
    pairs = (st["elig"] if st.get("asset", "all") != "all" else None) if st["mode"] == "auto" else sorted(st["sel"])
    pro_auto = st.get("scan_mode") == "pro_auto"
    await run_future(q.message, q.message.chat_id, session, hours, st["market"],
                     status_msg=q.message, pairs=pairs, minutes=minutes,
                      min_payout=st.get("minp"), broker=st.get("broker", "quotex"),
                      strategy_mode=st.get("strategy", "auto"),
                       application=application, owner_id=owner_id, window=window,
                       min_conf=st.get("confidence"), max_list=st.get("quantity"),
                       max_pairs=8 if pro_auto else None, pro_auto=pro_auto,
                      history_days_limit=14 if pro_auto else None, pulse_manual=st["mode"] == "manual",
                      report_settings={"scan_mode": st.get("scan_mode", "normal")})


async def button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    session = context.application.bot_data["session"]
    data, chat_id = q.data, q.message.chat_id
    st = flow.get(chat_id)
    user = update.effective_user
    if user is None:
        await q.answer("Please open this menu from your personal bot chat.", show_alert=True)
        return
    if (data in ("live", "livego") or data.startswith(("livestop:", "livepartial:"))) and chat_id != user.id:
        await q.answer("Use your private bot chat to control your Live Session.", show_alert=True)
        return
    accounts.touch(user.id, user.full_name or "", user.username)

    if (data == "adm" or data.startswith("adm:")) and user.id not in accounts.ADMIN_IDS:
        await q.answer("Admins only", show_alert=True)       # enforced here, not just by hiding the button
        return
    if data not in ("home", "noop", "chan", "chdis", "vipchannel") and not accounts.has_access(user.id):
        await q.answer(f"Subscription required. Contact {accounts.ADMIN_CONTACT}.", show_alert=True)
        return
    if data not in ("refresh", "checker:supertrend", "noop") and not data.startswith("sl:"):
        stop_checker_watch(chat_id)
    if data == "postch":                              # post the active list to the connected channel
        meta, _ = signals.load_active(chat_id)
        acct = accounts.get(user.id)
        if not acct.get("channel_id"):
            await q.answer("No channel connected. Use /connect.", show_alert=True)
        elif not (meta or {}).get("text"):
            await q.answer("Generate a Future Signals list first.", show_alert=True)
        else:
            try:
                await context.bot.send_message(acct["channel_id"], meta["text"])
                await q.answer(f"Posted to {acct.get('channel_title') or 'channel'} ✅")
            except Exception as e:
                await q.answer(f"Couldn't post: {e}"[:190], show_alert=True)
        return

    if data == "mdone" and st and not st["sel"]:
        await q.answer("Select at least one pair first", show_alert=True)
        return
    if data == "refresh" or data.startswith("sl:"):   # edit in place, no new messages
        if data.startswith("sl:"):
            signals.set_active(chat_id, int(data.split(":")[1]))
        await edit_summary(q, chat_id, session, context.application)
        return
    await q.answer()

    if data == "noop":
        return
    if data != "live":
        live_wait.discard(chat_id)
    if data != "chan":
        connect_wait.discard(chat_id)
    if not data.startswith("adm:"):
        admin_wait.pop(chat_id, None)
    if not data.startswith("pnl:"):
        pnl_wait.pop(chat_id, None)
    if st and data != "fmt":
        st["await_window"] = False
    if data == "home":
        await show(q, dash(user), menu_for(user.id), parse_mode="HTML")
    elif data == "topfalcons":
        board = top_falcons_text()
        await refresh_top_falcon_profiles(context.bot, board)
        await show(q, top_falcons_text(), TOP_FALCONS_MARKUP)
    elif data == "strategyday":
        await show(q, strategy_day_menu(), InlineKeyboardMarkup([
            [btn("📡 Live Session", "strategyday:live:0", "success"),
             btn("🔮 Future Signals", "strategyday:future:0", "primary")],
            [btn("🔄 Refresh", "strategyday", "success")],
            [btn("Back to Home", "home", "danger")],
        ]))
    elif data.startswith("strategyday:"):
        _, source, page = data.split(":")
        text, markup = strategy_day_view(source, int(page))
        await show(q, text, markup)
    elif data == "performance":
        await performance_view(q, user, session)
    elif data.startswith("mon:"):
        _, broker, days, strategy = data.split(":")
        await monitor_view(q, broker, int(days), strategy)
    elif data == "chan":
        connected = bool(accounts.get(user.id).get("channel_id"))
        if connected:
            acct = accounts.get(user.id)
            text = (f"📣 Connected channel\n{LINE}\n{acct.get('channel_title') or ''} ({acct['channel_id']})\n\n"
                    "After generating a list, tap 📣 Post to Channel, or use 📡 Future Live Signal.\n"
                    "To switch channels, forward a post from the new one.")
        else:
            text = "📣 Connect a channel\n" + LINE + "\n" + CONNECT_HELP
        connect_wait.add(chat_id)
        rows = ([[btn("Disconnect", "chdis", "danger")]] if connected else []) + [[btn("Back", "home", "primary")]]
        await show(q, text, InlineKeyboardMarkup(rows))
    elif data == "chdis":
        accounts.clear_channel(user.id)
        await show(q, dash(user), menu_for(user.id), parse_mode="HTML")
    elif data == "pnl":
        await show(q, pnl.home_text(user.id), PNL_MARKUP)
    elif data in ("pnl:list", "pnl:refresh"):
        await pnl_view(q, chat_id, user, session, "list" if data == "pnl:list" else "home")
    elif data == "pnl:lists":
        await show(q, pnl.lists_text(user.id), PNL_BACK)
    elif data == "pnl:set":
        await show(q, pnl.settings_text(user.id), PNL_SET_MARKUP)
    elif data in ("pnl:bal", "pnl:stake"):
        pnl_wait[chat_id] = data.split(":")[1]
        await show(q, "Send the new start balance in $ (for example 100):" if data == "pnl:bal"
                   else "Send the new base stake in $ (for example 1):", InlineKeyboardMarkup([[btn("Back", "pnl:set", "primary")]]))
    elif data == "pnl:reset":
        await show(q, "Reset the demo account? All checked lists are removed from the ledger and the balance returns to the start balance.",
                   InlineKeyboardMarkup([[btn("Yes, reset", "pnl:resetok", "danger"), btn("Cancel", "pnl:set", "primary")]]))
    elif data == "pnl:resetok":
        pnl.reset(user.id)
        await show(q, pnl.home_text(user.id), PNL_MARKUP)
    elif data == "adm":
        await show(q, admin_text(), admin_markup())
    elif data == "adm:pairs":
        await show(q, pair_filter.report(), ADMIN_BACK)
    elif data.startswith("adm:labels"):
        await labels_panel(context, q, user.id, data)
    elif data == "adm:restart":
        await show(q, "♻️ Restart the bot?\nIt goes offline for a short time. Live sessions resume after it starts.",
                   InlineKeyboardMarkup([[btn("Yes, restart", "adm:restartok", "danger"), btn("Cancel", "adm", "primary")]]))
    elif data == "adm:restartok":
        if time.monotonic() - BOOTED_AT < 30:          # a repeated tap must not cause a restart loop
            await show(q, "The bot has only just started. Try again in a moment.", ADMIN_BACK)
            return
        log.warning("Restart requested by admin %s", user.id)
        await show(q, "♻️ Restarting now. Press /start in about a minute.")
        restart_bot(context.application)
    elif data in ("adm:maintenance_on", "adm:maintenance_off"):
        enabled = data == "adm:maintenance_on"
        accounts.set_maintenance_mode(enabled)
        state = "ON: regular users are blocked; admins retain access." if enabled else "OFF: user access is restored."
        await show(q, f"🧰 Maintenance mode {state}\n\n{admin_text()}", admin_markup())
    elif data in ("adm:backup:data", "adm:backup:candles"):
        await show(q, "💾 Preparing the backup. It will arrive in your private chat with this bot.", ADMIN_BACK)
        await send_backup(context, user.id, data.rsplit(":", 1)[1])
    elif data == "adm:subs":
        await refresh_subscriber_profiles(context.bot)
        await show(q, subs_text(), ADMIN_BACK)
    elif data == "adm:users":
        await show(q, users_text(), ADMIN_BACK)
    elif data == "adm:heat":
        await admin_heat_view(q)
    elif data.startswith("adm:heat:"):
        _, _, broker, pair_page, config_page = data.split(":")
        await admin_heat_view(q, broker, int(pair_page), int(config_page))
    elif data in ("adm:grant", "adm:revoke"):
        kind = data.split(":")[1]
        admin_wait[chat_id] = kind
        await show(q, ("➕ GRANT ACCESS TO MULTIPLE MEMBERS\n" + LINE + "\nSend IDs separated by commas, spaces, or new lines, then the duration as the final value.\n\n"
                       "Example: 123456789, 987654321 30\nOr: 123456789\n987654321\nlifetime") if kind == "grant"
                   else ("➖ REVOKE ACCESS\n" + LINE + "\nSend the USER_ID to revoke."), ADMIN_BACK)
    elif data == "adm:diag":
        await run_diag(q.message, session)
    elif data == "adm:feed":
        await run_feed_status(q.message, session)
    elif data == "adm:feedrefresh":
        await run_feed_status(q.message, session, refresh=True)
    elif data == "adm:pofetch":
        await build_pocket_option_store(q.message, session)
    elif data == "adm:qfetch":
        await build_quotex_store(q.message, session)
    elif data == "vipchannel":
        await show(q, "⭐ FALCON EYE VIP CHANNEL\n" + LINE + "\nJoin the official VIP channel:",
                   InlineKeyboardMarkup([[InlineKeyboardButton("⭐ Join VIP Channel", url="https://t.me/+apsmxoVwa0BiNTNk")],
                                         [btn("Back to Home", "home", "danger")]]))
    elif data == "adm:bt":
        await run_backtest(q.message, session)
    elif data == "adm:vip":
        accounts.set_require_vip(not accounts.require_vip())
        await show(q, admin_text(), admin_markup())
    elif data == "live":
        acct = accounts.get(user.id)
        running = live.active_sessions(user.id)
        if not acct.get("channel_id"):
            connect_wait.add(chat_id)
            await show(q, "📡 FUTURE LIVE SIGNAL\n" + LINE + "\nConnect a channel first:\n" + CONNECT_HELP, BACK_HOME)
        elif running:
            n = sum(live.pending_count(x["id"]) for x in running)
            await show(q, f"📡 A live session is already running ({n} signals pending).\n"
                          "Stop it before starting another.",
                       InlineKeyboardMarkup([[btn("⏹ Stop Live", f"livestop:{running[0]['id']}", "danger")],
                                             [btn("📤 Send Partial", f"livepartial:{running[0]['id']}", "success")],
                                             [btn("🔒 Back", "lsess:locked", "primary")]]))
        else:
            live_wait.add(chat_id)
            await show(q, "📡 FUTURE LIVE SIGNAL\n" + LINE + f"\n📣 Channel: {acct.get('channel_title') or acct['channel_id']}\n\n"
                       "Paste your signal list, one per line:\n22:30 TON/USD OTC PUT\n22:33 USD/NGN OTC CALL\n\n"
                       f"Each signal is posted to your channel {live.LEAD_SECONDS}s before its entry time.\n"
                       "After pasting, choose Chart image mode or Text only mode.", BACK_HOME)
    elif data == "livecancel":
        live_preview.pop(chat_id, None)
        await show(q, dash(user), menu_for(user.id), parse_mode="HTML")
    elif data.startswith("livemode:") or data.startswith("livetheme:"):
        mode = data.split(":", 1)[1]
        pv = live_preview.get(chat_id)
        if data.startswith("livetheme:") and pv and mode in chart.THEMES:
            pv["chart_theme"], mode = mode, "themed"
        if mode == "chart" and pv:
            pv["message_mode"] = "chart"
            await show(q, "🎨 Choose the chart theme", theme_markup("livetheme", "livemode:text"))
            return
        if mode == "themed":
            mode = "chart_ready"
        if mode not in ("chart_ready", "text") or not pv:
            await show(q, "Paste a signal list first to choose its message mode.", BACK_HOME)
        else:
            pv["message_mode"] = "chart" if mode == "chart_ready" else mode
            channel = accounts.get(user.id).get("channel_title") or "your channel"
            preview, n_ok = live_preview_text(pv["sigs"], channel)
            mode_label = ("Text only" if mode == "text" else
                          f"Chart image · {chart.THEMES[pv.get('chart_theme') or chart.DEFAULT_THEME][0]}")
            rows = ([[btn(f"▶️ Start Live ({n_ok})", "livego", "success")]] if n_ok else []) + [
                [btn("Chart image", "livemode:chart", "primary"), btn("Text only", "livemode:text", "primary")],
                [btn("Cancel", "livecancel", "danger")],
            ]
            await show(q, f"{preview}\n\n✉️ Message mode: {mode_label}", InlineKeyboardMarkup(rows))
    elif data == "livego":
        pv, acct = live_preview.get(chat_id), accounts.get(user.id)
        sigs = pv["sigs"] if pv else None
        now = signals.now_feed()
        ok = [x for x in (sigs or []) if live.classify_entry(x.entry, now) == "ok"]
        if not ok or not acct.get("channel_id"):
            await show(q, "Nothing to start. Paste a list with upcoming times.", BACK_HOME)
        else:
            if pv.get("message_mode") not in ("chart", "text"):
                await show(q, "Choose Chart image mode or Text only mode before starting.",
                           InlineKeyboardMarkup([[btn("Chart image", "livemode:chart", "primary"),
                                                  btn("Text only", "livemode:text", "primary")],
                                                [btn("Cancel", "livecancel", "danger")]]))
                return
            session_meta = dict(pv["meta"])
            session_meta["message_mode"] = pv["message_mode"]
            session_meta["chart_theme"] = pv.get("chart_theme")
            session_meta.update(progress_chat=chat_id, progress_message=q.message.message_id)
            source_list = matching_generated_list(user.id, ok)
            if source_list:
                session_meta["pnl_source_list_uid"] = source_list["list_uid"]
            live_preview.pop(chat_id, None)
            sid = live.create_session(user.id, acct["channel_id"], acct.get("channel_title") or "", ok, session_meta)
            for idx in range(len(ok)):
                schedule_live(context.application, sid, idx)
            if live.SESSION_START_STICKER:
                try:
                    await context.bot.send_sticker(acct["channel_id"], live.SESSION_START_STICKER)
                except Exception:
                    log.exception("live session start sticker failed for session %s", sid)
            first = signals.feed_to_display(datetime.fromisoformat(live.item(sid, 0)["post_at"]))
            await show(q, f"📡 LIVE STARTED\n{LINE}\n{len(ok)} signals scheduled for {acct.get('channel_title') or 'your channel'}.\n"
                          f"First post at {first.strftime('%H:%M:%S')} {signals.tz_label()}.\n"
                          "Each signal's result and a final session report are posted automatically.",
                       InlineKeyboardMarkup([[btn("⏹ Stop Live", f"livestop:{sid}", "danger")],
                                             [btn("📤 Send Partial", f"livepartial:{sid}", "success")],
                                             [btn("🔒 Back to Home", "lsess:locked", "primary")]]))
    elif data.startswith("livepartial:"):
        await manual_partial(context.bot, chat_id, user.id, int(data.split(":")[1]))
    elif data.startswith("livestop:"):
        sid = int(data.split(":")[1])
        sess = live.get(sid)
        if not sess or sess["user_id"] != user.id:
            await show(q, "Session not found.", BACK_HOME)
        else:
            if (sess.get("meta") or {}).get("auto_session"):
                live.update_session_meta(sid, stopped=True)
                for job in context.application.job_queue.get_jobs_by_name(f"autosession:{sid}"):
                    job.schedule_removal()
            names = [f"live:{sid}:{i}" for i, it in enumerate(sess["items"]) if it["status"] == "pending"]
            n = len(live.cancel(sid))
            for name in names:
                for job in context.application.job_queue.get_jobs_by_name(name):
                    job.schedule_removal()
            await show(q, f"⏹ Live stopped. {n} pending signals cancelled.\n"
                          "Results for signals already posted will still be sent, followed by the session report.", BACK_HOME)
            meta = sess.get("meta") or {}
            if (meta.get("progress_chat") == user.id and meta.get("progress_message") and
                    meta["progress_message"] != q.message.message_id):
                try:
                    await context.bot.edit_message_text(chat_id=user.id, message_id=meta["progress_message"],
                        text="⏹ Live session stopped.", reply_markup=BACK_HOME)
                except Exception:
                    log.debug("Could not unlock the original session menu", exc_info=True)
            await finish_check(context.bot, sid)
    elif data == "future":
        await show(q, GEN_HEADER + "👉 Step 1: Select Broker:", STEP1_MARKUP)
    elif data == "checker":                           # from a signal list: summary as a NEW message
        await run_checker(q.message, chat_id, session, context.application, user.id)
    elif data == "checker:broker":
        await choose_checker_broker(q.message)
    elif data.startswith("cf:"):
        meta, sigs = signals.load_active(chat_id)
        if not meta or not sigs:
            await q.answer("Open a signal list first.", show_alert=True)
            return
        action = data.split(":", 1)[1]
        if action in ("toggletrend", "togglepressure"):
            trend, pressure = scan_settings(meta)
            if action == "toggletrend":
                trend = not trend
            else:
                pressure = not pressure
            signals.update_list_fields(chat_id, meta["id"], direction_scan={"supertrend": trend, "pressure": pressure})
            meta, _ = signals.load_active(chat_id)
            text, markup = direction_scan_menu(meta)
            await show(q, text, markup)
        elif action == "menu":
            text, markup = direction_scan_menu(meta)
            await show(q, text, markup)
        elif action == "back":
            await show(q, signals.format_summary(meta, sigs), summary_markup(chat_id), parse_mode="HTML")
            watch_checker(context.application, chat_id, user.id, meta["id"], [q.message])
        elif action in ("trend", "pressure", "both"):
            changes, errors = await sync_list_supertrend(session, chat_id, meta, sigs, mode=action)
            meta, sigs = signals.load_active(chat_id)
            text, markup = direction_scan_menu(meta)
            text += f"\n\nManual scan · {len(changes)} direction change(s)."
            if errors:
                text += f"\nUnavailable readings: {len(errors)} pair(s)."
            await show(q, text, markup)
            if changes:
                await publish_supertrend_changes(q.get_bot(), chat_id, meta["id"])
    elif data == "checker:supertrend":
        meta, sigs = signals.load_active(chat_id)
        if not sigs or not meta or meta.get("origin") != "bot_generated":
            await q.answer("Open a generated signal list first.", show_alert=True)
            return
        changes, errors = await sync_list_supertrend(session, chat_id, meta, sigs, mode="trend")
        meta, sigs = signals.load_saved_list(chat_id, meta["id"])
        note = f"Supertrend refreshed · {len(changes)} pending direction(s) changed."
        if errors:
            note += " · Data unavailable: " + ", ".join(dict.fromkeys(errors))
        await q.answer(note[:190], show_alert=True)
        await show(q, signals.format_summary(meta, sigs), summary_markup(chat_id), parse_mode="HTML")
        if changes:
            await publish_supertrend_changes(q.get_bot(), chat_id, meta["id"])
    elif data.startswith("checker:removenonwins"):
        if user.id not in accounts.ADMIN_IDS:
            await q.answer("This action is available for admin manual lists only.", show_alert=True)
            return
        parts = data.split(":")
        list_id = int(parts[2]) if len(parts) > 2 else None
        meta, saved = signals.load_saved_list(chat_id, list_id) if list_id is not None else signals.load_active(chat_id)
        if not meta or not saved:
            await q.answer("That pasted list is empty or no longer available.", show_alert=True)
            return
        kept = [s for s in saved if s.result in ("WIN", "WIN1")]
        if list_id is not None:
            signals.update_saved_list_by_id(chat_id, list_id, kept)
        else:
            signals.update_active(chat_id, kept)
        removed = len(saved) - len(kept)
        await q.answer(f"Removed {removed} non-winning signal(s).")
        markup = admin_manual_result_markup(chat_id, False, list_id)
        if kept:
            text = signals.format_summary(meta, kept, [f"Removed {removed} non-winning signal(s)."])
        else:
            text = ("🧹 NON-WINNING SIGNALS REMOVED\n" + LINE +
                    f"\nRemoved {removed} signal(s).\nNo winning signals remain in this list.")
        try:
            await q.message.edit_text(text, reply_markup=markup, parse_mode="HTML")
        except Exception:
            await q.message.reply_text(text, reply_markup=markup, parse_mode="HTML")
    elif data == "checker:paste":
        independent_paste.add(chat_id)
        checker_choice.pop(chat_id, None)
        awaiting_paste.discard(chat_id)
        await show(q, "📋 PASTE A SEPARATE LIST\n" + LINE + "\nChoose the broker for this list:",
                   InlineKeyboardMarkup([
                       [btn("🔵 Quotex", "cb:quotex", "primary"),
                        btn("🟣 Pocket Option", "cb:pocket_option", "success")],
                       [btn("Cancel", "checker", "danger")],
                   ]))
    elif data.startswith("cb:"):
        broker = data.split(":", 1)[1]
        if broker not in ("quotex", "pocket_option"):
            await q.answer("Unknown broker", show_alert=True)
        elif signals.load_active(chat_id)[1] and chat_id not in independent_paste:
            await run_checker_for_broker(q.message, chat_id, session, broker, context.application, user.id)
        else:
            checker_choice[chat_id] = broker
            awaiting_paste.add(chat_id)
            purpose = "This list will be checked and saved separately; your current active list and results stay unchanged.\n\n" \
                if chat_id in independent_paste else ""
            change_data = "checker:paste" if chat_id in independent_paste else "checker"
            await show(q, f"Broker: {'POCKET OPTION' if broker == 'pocket_option' else 'QUOTEX'}\n{purpose}"
                       "Paste signals, one per line:\n14:05 EURUSD_otc CALL",
                       InlineKeyboardMarkup([[btn("Change Broker", change_data, "primary")]]))
    elif data.startswith("br:"):
        broker = data.split(":", 1)[1]
        if broker not in ("quotex", "pocket_option"):
            await q.answer("Unknown broker", show_alert=True)
            return
        flow[chat_id] = {"broker": broker}
        await show(q, GEN_HEADER + f"BROKER: {'POCKET OPTION' if broker == 'pocket_option' else 'QUOTEX'}\n"
                   "NORMAL SCAN\n👉 Step 2: Select minimum payout:", STEP_PAYOUT_MARKUP)
    elif data.startswith("pay:"):
        try:
            minp = float(data.split(":", 1)[1])
        except ValueError:
            await q.answer("Invalid payout filter", show_alert=True)
            return
        if minp not in (70, 75, 80, 90) or not st or st.get("broker") not in ("quotex", "pocket_option"):
            await q.answer("Select a broker and a valid payout filter first.", show_alert=True)
            return
        st["minp"] = minp
        broker = st["broker"]
        st["scan_mode"] = "normal"
        await show(q, GEN_HEADER + f"BROKER: {'POCKET OPTION' if broker == 'pocket_option' else 'QUOTEX'}\n"
                   f"PAYOUT FILTER: >= {minp:.0f}% · applies to OTC and Real pairs\n"
                   "👉 Step 3: Select Market Type:", STEP_MARKET_MARKUP)
    elif data == "payoutback":
        broker = (st or {}).get("broker")
        if broker not in ("quotex", "pocket_option"):
            await show(q, GEN_HEADER + "👉 Step 1: Select Broker:", STEP1_MARKUP)
        else:
            await show(q, GEN_HEADER + f"BROKER: {'POCKET OPTION' if broker == 'pocket_option' else 'QUOTEX'}\n"
                       "NORMAL SCAN\n👉 Step 2: Select minimum payout:", STEP_PAYOUT_MARKUP)
    elif data == "brokerback":
        flow.pop(chat_id, None)
        await show(q, GEN_HEADER + "👉 Step 1: Select Broker:", STEP1_MARKUP)
    elif data == "saved":
        items = signals.list_saved(chat_id)
        rows = [[btn(signals.list_label(l), f"sl:{l['id']}", "primary")] for l in items]
        rows.append([btn("Back", "refresh", "danger")])
        await show(q, "▬▬ SAVED LISTS ▬▬\n" + LINE + "\n👉 Tap a list to open it:" if items
                   else "No saved lists yet.", InlineKeyboardMarkup(rows))
    elif data == "strategyback":
        state = st or {}
        if state.get("selected_market"):
            await show(q, f"{MARKET_NAME[state['selected_market']].upper()} · Select one or more categories:", asset_markup((st or {}).get("cats", ())))
            return
        await show(q, GEN_HEADER + f"BROKER: {'POCKET OPTION' if state.get('broker') == 'pocket_option' else 'QUOTEX'}\n"
                   f"PAYOUT FILTER: >= {state.get('minp', MIN_PAYOUT):.0f}%\n👉 Step 3: Select Market Type:",
                   STEP_MARKET_MARKUP)
    elif data.startswith("strat:"):
        strategy = data.split(":", 1)[1]
        if not st or strategy not in ("auto", "time", "trend", "reversal", "pullback", "breakout", "pulse", "override"):
            await q.answer("Unknown strategy", show_alert=True)
            return
        st["strategy"] = strategy
        await show(q, step2_text(st), STEP2_MARKUP)
    elif data.startswith("fm:"):
        market = data.split(":", 1)[1]
        if not st or market not in MARKET_NAME:
            await q.answer("Select a broker and market first.", show_alert=True)
            return
        st["selected_market"] = market
        await show(q, f"{MARKET_NAME[market].upper()} · Select one or more categories:", asset_markup((st or {}).get("cats", ())))
    elif data == "assetback":
        await show(q, "Select market type:", STEP_MARKET_MARKUP)
    elif data.startswith("asel:"):
        key = data.split(":")[1]
        market = (st or {}).get("selected_market")
        if market not in MARKET_NAME or key not in signals.ASSET_TYPES:
            await show(q, GEN_HEADER + "Session expired.\n👉 Step 1: Select Broker:", STEP1_MARKUP)
            return
        st["cats"] = sorted(set(st.get("cats", ())) ^ {key})
        await show(q, f"{MARKET_NAME[market].upper()} · Select one or more categories:", asset_markup(st["cats"]))
    elif data.startswith("asset:") or data.startswith("fp:"):
        parts = data.split(":")
        asset = parts[1] if data.startswith("asset:") else "all"
        market = (st or {}).get("selected_market") if data.startswith("asset:") else parts[1]
        if asset == "sel":
            asset = ",".join(k for k in signals.ASSET_TYPES if k in (st or {}).get("cats", ()))
        if not asset or any(k not in (*signals.ASSET_TYPES, "all") for k in asset.split(",")):
            await q.answer("Unknown asset category", show_alert=True)
            return
        minp = float(parts[2]) if data.startswith("fp:") else (st or {}).get("minp", MIN_PAYOUT)
        if market not in MARKET_NAME:
            await q.answer("Unknown market type", show_alert=True)
            return
        broker = (st or {}).get("broker", "quotex")
        await q.answer("Loading pairs…")
        await show(q, f"Loading {broker.replace('_', ' ').title()} {MARKET_NAME[market]} pairs…", STEP_MARKET_MARKUP)
        try:
            open_m = await markets(session, broker)
        except Exception as e:
            log.warning("market list failed for %s: %s", broker, e)
            await show(q, GEN_HEADER + f"Couldn't load {broker.replace('_', ' ').title()} markets. Please try again.", STEP_MARKET_MARKUP)
            return
        elig = signals.eligible_pairs(open_m, market, minp)
        if asset != "all":
            elig = [item for item in elig if signals.asset_type(item) in asset.split(",")]
        scan_mode = (st or {}).get("scan_mode", "normal")
        flow[chat_id] = st = {"broker": broker, "market": market, "asset": asset, "selected_market": market,
                              "mode": "auto", "page": 0, "sel": set(), "minp": minp,
                              "strategy": "auto", "scan_mode": scan_mode,
                              "elig": [m["symbol"] for m in elig],
                              "pay": {m["symbol"]: signals._payout(m) for m in elig}}
        if elig:
            if scan_mode == "pro_manual":
                st["mode"] = "manual"
                st["sel"] = set()
                await show(q, manual_text(st), manual_markup(st))
            else:
                await show(q, strategy_text(st), STEP_STRATEGY_MARKUP)
        else:
            rows = [[btn("Change Payout Filter", "payoutback", "primary")],
                    [btn("Back", "future", "danger")]]
            await show(q, GEN_HEADER + signals.no_pairs_message(open_m, market, minp), InlineKeyboardMarkup(rows))
    elif st is None:                                  # state lost (e.g. bot restarted)
        await show(q, GEN_HEADER + "Session expired.\n👉 Step 1: Select Broker:", STEP1_MARKUP)
    elif data == "fa":                                # Auto -> time window, scan all filter rates
        st["mode"] = "auto"
        await show_time_window(q, st)
    elif data == "recommended":
        rows = recommended_rows(st)
        lines = ["⭐ RECOMMENDED PAIRS", LINE,
                 f"Broker: {st['broker'].replace('_', ' ').title()}",
                 f"Strategy: {strategy_label(st.get('strategy', 'auto'))}", ""]
        for i, row in enumerate(rows, 1):
            lines.append(f"{i}. {row['pair']} · {strategy_label(row['strategy'])} · {accuracy_text(row)}")
        if not rows:
            lines.append("No settled trades today for this selection. Choose pairs manually or use all pairs.")
        buttons = []
        if rows:
            buttons.append([btn("✅ Select Recommended", "recuse", "success")])
        buttons += [[btn("Manual Select Pairs", "fman", "primary")],
                    [btn("Back", "recback", "danger")]]
        await show(q, "\n".join(lines), InlineKeyboardMarkup(buttons))
    elif data == "recuse":
        rows = recommended_rows(st)
        if not rows:
            await show(q, step2_text(st), STEP2_MARKUP)
            return
        st["mode"] = "manual"
        st["sel"] = {row["pair"] for row in rows}
        st["page"] = 0
        await show(q, manual_text(st), manual_markup(st))
    elif data == "recback":
        await show(q, step2_text(st), STEP2_MARKUP)
    elif data == "fman":                              # Manual -> picker
        st["mode"] = "manual"
        await show(q, manual_text(st), manual_markup(st))
    elif data.startswith("pg:"):
        st["page"] = int(data.split(":")[1])
        await show(q, manual_text(st), manual_markup(st))
    elif data.startswith("mp:"):
        sym = st["elig"][int(data.split(":")[1])]
        st["sel"] ^= {sym}
        await show(q, manual_text(st), manual_markup(st))
    elif data == "msa":
        st["sel"] = set(st["elig"])
        await show(q, manual_text(st), manual_markup(st))
    elif data == "mcl":
        st["sel"] = set()
        await show(q, manual_text(st), manual_markup(st))
    elif data == "mdone":
        await show_time_window(q, st)
    elif data in ("fsp", "fs3"):
        if st["mode"] == "manual":
            await show(q, manual_text(st), manual_markup(st))
        else:
            await show(q, step2_text(st), STEP2_MARKUP)
    elif data.startswith("fc:"):                      # confidence chosen
        if st.get("scan_mode") == "pro_manual":
            st["confidence"] = int(data.split(":", 1)[1])
            await show(q, "💎 PRO MANUAL\nChoose the number of signals:", quantity_markup())
        else:
            await show_time_window(q, st)
    elif data == "fmt":                               # custom start-end
        st["await_window"] = True
        await show(q, manual_time_text(st), InlineKeyboardMarkup([[btn("Back", "fsp", "danger")]]))
    elif data.startswith("fh:"):
        minutes = int(data.split(":", 1)[1])
        st["window_minutes"] = minutes
        st.pop("window", None)
        st["window_label"] = f"{minutes} minutes"
        if st.get("scan_mode") == "pro_manual":
            await show(q, confidence_text(st), confidence_markup())
        else:
            await generate_from_state(q, session, st, context.application, user.id,
                                      minutes=minutes)
    elif data.startswith("qty:"):
        st["quantity"] = int(data.split(":", 1)[1])
        if st.get("scan_mode") == "pro_auto":
            await generate_from_state(q, session, st, context.application, user.id,
                                      hours=2)
        else:
            await generate_from_state(q, session, st, context.application, user.id,
                                      minutes=st.get("window_minutes"), window=st.get("window"))
    elif data == "back:quantity":
        if st.get("scan_mode") == "pro_auto":
            await show(q, "PRO SCAN\nChoose Auto AI or Manual:", PRO_MODE_MARKUP)
        elif st.get("scan_mode") == "pro_manual":
            await show(q, confidence_text(st), confidence_markup())
        else:
            await show_time_window(q, st)
    elif data == "back:confidence":
        await show_time_window(q, st)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Manual time window input, or any pasted signal list (checked against real candles)."""
    session = context.application.bot_data["session"]
    chat_id = update.effective_chat.id
    if not accounts.has_access(update.effective_user.id):
        return                                       # stay quiet on ordinary messages from non-subscribers
    text_in = (update.message.text or "").strip()
    if chat_id in connect_wait:
        fid = forwarded_chat_id(update.message)
        target = str(fid) if fid is not None else text_in
        if not target:
            await update.message.reply_text("I couldn't read a channel from that. Forward a post FROM your channel, "
                                            "or send its ID or @username.")
            return
        ok, msg = await try_connect(context.bot, update.effective_user.id, target)
        if ok:
            connect_wait.discard(chat_id)
        await update.message.reply_text(msg, reply_markup=menu_for(update.effective_user.id) if ok else None)
        return
    if chat_id in pnl_wait:
        try:
            val = float(text_in.replace("$", "").replace(",", "").strip())
        except ValueError:
            val = None
        uid = update.effective_user.id
        ok, why = pnl.apply_setting(uid, pnl_wait[chat_id], val)
        if ok:
            pnl_wait.pop(chat_id, None)
            await update.message.reply_text(pnl.home_text(uid), reply_markup=PNL_MARKUP)
        else:
            await update.message.reply_text("❌ " + why)
        return
    if chat_id in admin_wait and update.effective_user.id in accounts.ADMIN_IDS:
        kind, parts = admin_wait[chat_id], text_in.split()
        if kind == "grant":
            parsed = parse_grant_request(text_in)
            if parsed:
                uids, days = parsed
                count = accounts.grant_many(uids, days)
                admin_wait.pop(chat_id, None)
                await update.message.reply_text(
                    f"✅ Access granted to {count} member(s) for {'lifetime' if days is None else f'{days} days'}.\n"
                    "Existing unexpired days were retained and extended.", reply_markup=admin_markup())
            else:
                await update.message.reply_text("Couldn't read that. Send IDs separated by commas/spaces/new lines, followed by days or lifetime. Days: 1–3650.")
        elif kind == "revoke" and len(parts) == 1 and parts[0].lstrip("-").isdigit():
            ok = accounts.revoke(int(parts[0]))
            admin_wait.pop(chat_id, None)
            await update.message.reply_text("Revoked." if ok else "That user had no plan.", reply_markup=admin_markup())
        elif kind != "grant":
            await update.message.reply_text("Couldn't read that. " + ("Send: USER_ID lifetime  or  USER_ID 30" if kind == "grant" else "Send the numeric USER_ID."))
        return
    if chat_id in live_wait:
        acct = accounts.get(update.effective_user.id)
        live_broker = "pocket_option" if re.search(r"BROKER\s*:\s*POCKET\s*OPTION", text_in, re.I) else "quotex"
        known, payouts = await signals.known_symbols(session, live_broker)
        sigs = signals.parse_pasted(text_in, known, payouts, live=True, broker=live_broker)
        if not sigs:
            await update.message.reply_text("I couldn't find signals in that. One per line, e.g.\n22:30 TON/USD OTC PUT")
            return
        live_wait.discard(chat_id)
        live_preview[chat_id] = {"sigs": sigs, "meta": live.parse_header_meta(text_in), "message_mode": None}
        text, _ = live_preview_text(sigs, acct.get("channel_title") or str(acct.get("channel_id")))
        rows = [[btn("🖼 Chart image mode", "livemode:chart", "primary"),
                 btn("📝 Text only mode", "livemode:text", "primary")],
                [btn("Cancel", "livecancel", "danger")]]
        await update.message.reply_text(f"{text}\n\nChoose how this session's signal and result messages should be sent:",
                                        reply_markup=InlineKeyboardMarkup(rows))
        return
    st = flow.get(chat_id)
    if st and st.get("await_window"):
        win, note = signals.parse_window(text_in)
        if win is None:
            await update.message.reply_text(f"❌ {note}")
            return
        st["await_window"] = False
        if note:
            await update.message.reply_text(f"ℹ️ {note}")
        st["window"] = win
        st["window_label"] = text_in
        if st.get("scan_mode") == "pro_manual":
            await update.message.reply_text(confidence_text(st), reply_markup=confidence_markup())
        else:
            pairs = (st["elig"] if st.get("asset", "all") != "all" else None) if st["mode"] == "auto" else sorted(st["sel"])
            await run_future(update.message, chat_id, session, None, st["market"], pairs=pairs,
                             window=win, min_payout=st.get("minp"),
                             broker=st.get("broker", "quotex"), strategy_mode=st.get("strategy", "auto"),
                             application=context.application, owner_id=update.effective_user.id,
                             pulse_manual=st["mode"] == "manual",
                             report_settings={"scan_mode": st.get("scan_mode", "normal")})
        return
    if chat_id in awaiting_paste and chat_id not in checker_choice:
        await update.message.reply_text("Choose the broker first using /checker.")
        return
    checker_broker = checker_choice.get(chat_id, "quotex")
    preserve_active = chat_id in independent_paste and bool(signals.load_active(chat_id)[1])
    try:
        known, payouts = await signals.known_symbols(session, checker_broker)
        sigs = signals.parse_pasted(update.message.text or "", known, payouts, broker=checker_broker)
        if not sigs:
            if chat_id in awaiting_paste:
                await update.message.reply_text(
                    "I couldn't find signals in that. Use one per line, e.g.\n14:05 EURUSD_otc CALL")
            return
        await signals.check_signals(session, sigs, broker=checker_broker)
    except Exception as e:
        await update.message.reply_text(f"Check failed: {e}")
        return
    admin_manual_list = update.effective_user.id in accounts.ADMIN_IDS
    has_nonwinners = admin_manual_list
    extra = []
    awaiting_paste.discard(chat_id)
    checker_choice.pop(chat_id, None)
    entries = sorted(datetime.fromisoformat(x.entry) for x in sigs)
    if entries:
        window = [entries[0].isoformat(), (entries[-1] + timedelta(minutes=1)).isoformat()]
    else:
        now = signals.now_feed()
        window = [now.isoformat(), (now + timedelta(minutes=1)).isoformat()]
    meta = {"window": window}
    imported_meta = dict(meta, origin="pasted_external",
                         list_uid=f"external-{chat_id}-{uuid.uuid4().hex}",
                         admin_manual_list=admin_manual_list)
    lid = signals.save_list(chat_id, sigs, imported_meta, activate=not preserve_active)
    extra.extend(await pnl_update(update.effective_user.id, lid, imported_meta, sigs, session))
    label = "POCKET OPTION" if sigs[0].broker == "pocket_option" else "QUOTEX"
    summary_text = signals.format_summary(imported_meta, sigs, [f"BROKER: {label}", *extra])
    availability = await checker_pair_availability(session, sigs, checker_broker)
    summary_text = signals.format_summary(imported_meta, sigs, [f"BROKER: {label}", *availability, *extra])
    if admin_manual_list:
        markup = admin_manual_result_markup(chat_id, has_nonwinners, lid)
        messages = [await update.message.reply_text(summary_text, reply_markup=markup, parse_mode="HTML")]
    else:
        messages = await send_summary(update.message, chat_id, summary_text, controls=not preserve_active)
        markup = None
    if not preserve_active:
        watch_checker(context.application, chat_id, update.effective_user.id, lid, messages,
                      [f"BROKER: {label}", *availability], markup)
    independent_paste.discard(chat_id)


# ---------- Lifecycle ----------
async def pair_shadow_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        await pair_filter.score_shadows(context.application.bot_data["session"])
    except Exception:
        log.warning("Couldn't score held-back signals", exc_info=True)


async def labels_panel(context, q, uid: int, data: str) -> None:
    """Admin screen for the animated custom-emoji labels."""
    note = ""
    try:
        if data == "adm:labelsinstall":
            await labels.install(context.bot, uid)
            note = "✅ Label pack installed."
        elif data == "adm:labelschan" and labels.installed():
            labels.save(channel=not labels.state().get("channel"))
        elif data == "adm:labelsbtn" and labels.installed():
            if not labels.state().get("buttons"):           # prove Telegram accepts an icon before using it
                await context.bot.send_message(uid, "Button icon test", reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("Test", callback_data="noop", api_kwargs={
                        "style": "success", "icon_custom_emoji_id": labels.state()["ids"]["success"][0]})]]))
            labels.save(buttons=not labels.state().get("buttons"))
        elif data == "adm:labelstest" and labels.installed():
            sample = {"side": "PUT", "name": "EUR/AUD (OTC)", "strategy": "trend", "result": "WIN"}
            for kind in ("signal", "result"):
                value, entities = labels.compose(kind, "Entry: 10:15 · Expiry: 1 min", sample)
                await context.bot.send_message(uid, value, entities=entities)
    except Exception as exc:
        log.warning("Labels action failed", exc_info=True)
        note = f"⚠️ Telegram refused: {html.escape(str(exc))[:200]}"
    on = lambda key: "ON" if labels.state().get(key) else "OFF"
    await show(q, "✨ SHINING LABELS\n"
                  f"Pack: {'installed' if labels.installed() else 'not installed'}\n"
                  f"Channel messages: {on('channel')} (needs a Fragment username for the bot)\n"
                  f"Button icons: {on('buttons')} (needs your Telegram Premium)\n{note}",
               InlineKeyboardMarkup([
                   [btn("1. Install pack", "adm:labelsinstall", "success")],
                   [btn("2. Send me a test", "adm:labelstest", "primary")],
                   [btn(f"Channel messages: {on('channel')}", "adm:labelschan", "primary")],
                   [btn(f"Button icons: {on('buttons')}", "adm:labelsbtn", "primary")],
                   [btn("Back", "adm", "danger")]]))


async def post_init(app: Application) -> None:
    app.bot_data["session"] = aiohttp.ClientSession()
    asyncio.create_task(compress_candle_stores(), name="candle-store-compression")
    if app.job_queue:
        app.job_queue.run_repeating(heat_seed_job, interval=15, first=1,
                                    name="heat-seed", job_kwargs={"max_instances": 1, "coalesce": True})
        app.job_queue.run_repeating(pair_shadow_job, interval=60, first=30,
                                    name="pair-shadows", job_kwargs={"max_instances": 1, "coalesce": True})
        app.job_queue.run_repeating(heat_backtest_job, interval=15, first=5,
                                    name="heat-backtests", job_kwargs={"max_instances": 1, "coalesce": True})
        for sess in live.active_sessions():
            if (sess.get("meta") or {}).get("auto_session") and not sess["meta"].get("stopped"):
                schedule_auto_live_session(app, sess["id"])
        if AUTO_RESULTS_GROUP_ID is not None:
            for chat_id, meta in signals.pending_group_results():
                sigs = [signals.Signal(**item) for item in meta.get("signals", [])]
                if not sigs:
                    continue
                signals.update_saved_list(chat_id, meta["list_uid"], sigs, auto_results_pending=True)
                schedule_auto_results(app, chat_id, meta)
        app.job_queue.run_daily(update_candle_history, time=datetime.strptime("00:05", "%H:%M").time(),
                                name="daily-candle-history", job_kwargs={"max_instances": 2})
    # Keep startup responsive: candle history is loaded lazily for requested pairs
    # and cached by signals.load_history. The scheduled daily refresh still builds
    # the broader local store after the bot is online.
    asyncio.create_task(warm_market_caches(app.bot_data["session"]), name="market-cache-warmup")
    start_pocket_option_history_warmup(app.bot_data["session"])
    for sid, idx in live.pending_items():          # survive restarts
        schedule_live(app, sid, idx)
    for sid, idx in live.unresolved_items():       # posted before the restart, result still owed
        schedule_result(app, sid, idx)
    for sess in live.active_sessions():
        await finish_check(app.bot, sess["id"])


async def compress_candle_stores() -> None:
    for directory in (backtest.DATA_DIR, backtest.PO_DATA_DIR):
        result = await asyncio.to_thread(backtest.migrate_candle_store, directory)
        log.info("Candle compression %s: %s migrated, %s failed", directory, result["migrated"], result["failed"])


async def warm_market_caches(session) -> None:
    results = await asyncio.gather(markets(session, "quotex"), markets(session, "pocket_option"),
                                   return_exceptions=True)
    for broker, result in zip(("quotex", "pocket_option"), results):
        if isinstance(result, Exception):
            log.warning("Startup market cache failed for %s: %s", broker, result)


def heat_store_pairs():
    for broker, directory in (("quotex", backtest.DATA_DIR), ("pocket_option", backtest.PO_DATA_DIR)):
        if not os.path.isdir(directory):
            continue
        pairs = sorted({f[:-7] if f.endswith(".csv.gz") else f[:-4]
                        for f in os.listdir(directory) if f.endswith((".csv", ".csv.gz"))})
        for pair in pairs:
            paths = [os.path.join(directory, pair + ext) for ext in (".csv", ".csv.gz")]
            stamp = max((os.stat(path).st_mtime_ns for path in paths if os.path.isfile(path)), default=0)
            yield broker, directory, pair, stamp


def heat_seed_step():
    saved = heat_backtests.load()
    entries = []
    for broker, directory, pair, stamp in heat_store_pairs():
        if saved.get(broker, {}).get(pair, {}).get("stamp") == stamp:
            continue
        try:
            frame = backtest.load_store(pair, directory)
            score = pair_heatmap.scores(frame)
            entries.append((broker, pair, dict(stamp=stamp, heat=score, status="pending", results=[])))
        except Exception:
            log.exception("Heat seed failed for %s %s", broker, pair)
        if len(entries) >= 20:
            break
    if entries:
        heat_backtests.seed_pairs(entries)


async def heat_seed_job(context):
    if not accounts.maintenance_mode():
        await asyncio.to_thread(heat_seed_step)


def heat_backtest_step():
    """Process one changed local candle store per run."""
    saved = heat_backtests.load()
    for broker, directory in (("quotex", backtest.DATA_DIR), ("pocket_option", backtest.PO_DATA_DIR)):
        if not os.path.isdir(directory):
            continue
        pairs = sorted({f[:-7] if f.endswith(".csv.gz") else f[:-4]
                        for f in os.listdir(directory) if f.endswith((".csv", ".csv.gz"))})
        for pair in pairs:
            paths = [os.path.join(directory, pair + ext) for ext in (".csv", ".csv.gz")]
            stamp = max((os.stat(path).st_mtime_ns for path in paths if os.path.isfile(path)), default=0)
            old = saved.get(broker, {}).get(pair, {})
            if old.get("stamp") == stamp and old.get("status") != "pending":
                continue
            try:
                frame = backtest.load_store(pair, directory)
                score = pair_heatmap.scores(frame)
                heat_backtests.save_pair(broker, pair, dict(stamp=stamp, heat=score, status="pending", results=[]))
                results = heat_backtests.simulate(frame) if frame is not None else []
                heat_backtests.save_pair(broker, pair, dict(stamp=stamp, heat=score, results=results,
                                          status="complete",
                                          updated=signals.now_feed().isoformat()))
            except Exception:
                log.exception("Heat backtest failed for %s %s", broker, pair)
                heat_backtests.save_pair(broker, pair, dict(stamp=stamp, error=True, results=[]))
            return


async def heat_backtest_job(context):
    if not accounts.maintenance_mode():
        await asyncio.to_thread(heat_backtest_step)


async def admin_heat_view(q, broker=None, pair_page=0, config_page=0):
    if broker is None:
        await show(q, "🔥 Pair Heat Backtests · Admin", InlineKeyboardMarkup([
            [btn("Quotex", "adm:heat:quotex:0:0", "primary"),
             btn("Pocket Option", "adm:heat:pocket_option:0:0", "primary")],
            [btn("Back", "adm", "danger")]]))
        return
    data = heat_backtests.load().get(broker, {})
    pairs = sorted(data, key=lambda p: (data[p].get("status") == "pending",
                                       -(data[p].get("heat") or {}).get("heat", 0), p))
    if not pairs:
        await show(q, "No background results yet. Local candle history is required.", ADMIN_BACK)
        return
    pair_page = max(0, min(pair_page, len(pairs) - 1))
    pair = pairs[pair_page]
    row = data[pair]
    results = sorted(row.get("results", []), key=lambda r: (
        -(r["wins"] + r["losses"] >= 10),
        -r["wins"] / (r["wins"] + r["losses"]) if r["wins"] + r["losses"] else 0,
        -(r["wins"] + r["losses"])))
    pages = max(1, (len(results) + 7) // 8)
    config_page = max(0, min(config_page, pages - 1))
    heat = row.get("heat") or {}
    lines = [f"🔥 ADMIN HEAT BACKTEST · {broker}", f"{pair} · Pair {pair_page + 1}/{len(pairs)}",
             f"Heat {heat.get('heat', 'N/A')} · Stab {heat.get('stability', 'N/A')} · Act {heat.get('activity', 'N/A')}",
             f"Backtest status: {row.get('status', 'failed' if row.get('error') else 'complete')}",
             "Historical next-candle simulations · pressure uses closed-candle proxy.",
             "Fast/Pro are proxies. Pro windows share next-candle decisions.", ""]
    for r in results[config_page * 8:(config_page + 1) * 8]:
        n = r["wins"] + r["losses"]
        rate = f"{100 * r['wins'] / n:.1f}%" if n else "n/a"
        lines.append(f"{r['setting']} · Pressure {'ON' if r['pressure'] else 'OFF'}\n"
                     f"{rate} · {r['wins']}W/{r['losses']}L")
    if not results:
        lines.append("No results available for this pair.")
    lines.append(f"Settings {config_page + 1}/{pages} · Sorted by held-out win rate, ≥10 first.")
    buttons = []
    if pages > 1:
        buttons.append([btn("‹ Settings", f"adm:heat:{broker}:{pair_page}:{max(0, config_page - 1)}", "primary"),
                        btn("Settings ›", f"adm:heat:{broker}:{pair_page}:{min(pages - 1, config_page + 1)}", "primary")])
    buttons.append([btn("‹ Pair", f"adm:heat:{broker}:{max(0, pair_page - 1)}:0", "primary"),
                    btn("Pair ›", f"adm:heat:{broker}:{min(len(pairs) - 1, pair_page + 1)}:0", "primary")])
    buttons.append([btn("Refresh", f"adm:heat:{broker}:{pair_page}:{config_page}", "success"),
                    btn("Back", "adm:heat", "danger")])
    await show(q, "\n".join(lines), InlineKeyboardMarkup(buttons))


async def update_candle_history(context) -> None:
    if history_update_lock.locked():
        log.info("Candle history update already running; skipping overlapping run")
        return
    async with history_update_lock:
        await _update_candle_history(context)


async def _update_candle_history(context) -> None:
    app = context if isinstance(context, Application) else context.application
    session = app.bot_data["session"]
    semaphore = asyncio.Semaphore(feed.MAX_PARALLEL)
    async def update_broker(broker: str, data_dir: str) -> None:
        try:
            markets_now = await feed.get_all_markets(session, broker)
        except Exception as e:
            log.warning("Daily %s history update couldn't load markets: %s", broker, e)
            return
        pairs = sorted(markets_now)
        log.info("Updating %s candle history for %s pairs", broker, len(pairs))

        async def update_pair(pair: str) -> None:
            async with semaphore:
                try:
                    candles = await signals.load_history(session, pair, backtest.MAX_HISTORY_DAYS, broker,
                                                         full_refresh=True)
                    if candles is not None and not candles.empty:
                        count = await asyncio.to_thread(backtest.save_store, pair, candles, data_dir)
                        log.info("Updated %s candle history for %s (%s candles)", broker, pair, count)
                except Exception as e:
                    log.warning("%s candle history update failed for %s: %s", broker, pair, e)

        await asyncio.gather(*(update_pair(pair) for pair in pairs))

    await asyncio.gather(update_broker("quotex", backtest.DATA_DIR),
                         update_broker("pocket_option", backtest.PO_DATA_DIR))


BOOTED_AT = time.monotonic()


def restart_bot(app: Application) -> None:
    """Stop with an error code so Railway's restart policy starts a fresh process."""
    app.bot_data["restart"] = True
    force = threading.Timer(15, os._exit, args=(1,))   # in case a stuck task blocks the clean stop
    force.daemon = True
    force.start()
    app.stop_running()


async def post_shutdown(app: Application) -> None:
    await app.bot_data["session"].close()


def main() -> None:
    if not BOT_TOKEN:
        raise SystemExit("Set BOT_TOKEN in your .env file (get it from @BotFather).")
    if os.getenv("RAILWAY_ENVIRONMENT_NAME") and not (
            os.getenv("BOT_DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")):
        log.warning("Railway volume not detected; bot state will be stored on ephemeral disk and may be lost on redeploy")
    else:
        log.info("Bot state directory: %s", storage.DATA_ROOT)
    app = Application.builder().token(BOT_TOKEN).concurrent_updates(True).post_init(post_init).post_shutdown(post_shutdown).build()
    app.add_handler(TypeHandler(Update, maintenance_gate), group=-1)
    for name, fn in [("start", start), ("markets", markets_cmd), ("watch", watch),
                     ("unwatch", unwatch), ("watchall", watchall), ("unwatchall", unwatchall),
                     ("list", list_cmd), ("check", check), ("raw", raw), ("help", help_cmd),
                     ("grant", grant_cmd), ("revoke", revoke_cmd), ("subs", subs_cmd),
                     ("connect", connect_cmd), ("disconnect", disconnect_cmd), ("backtest", backtest_cmd), ("diag", diag_cmd)]:
        app.add_handler(CommandHandler(name, fn))
    app.add_handler(CommandHandler("future", future_cmd))
    app.add_handler(CommandHandler("checker", checker_cmd))
    app.add_handler(CallbackQueryHandler(button, pattern=r"^strategyday:(live|future):\d+$"))
    app.add_handler(CallbackQueryHandler(button, pattern=r"^adm:heat:(quotex|pocket_option):\d+:\d+$"))
    app.add_handler(CallbackQueryHandler(
        mm_button, pattern=r"^mm:(menu|set:(falcon|martingale|fibonacci|dalembert|kelly|masaniello)|masa:(trades|wins|bank):(up|down)):(live|future|confirm)$"))
    app.add_handler(CallbackQueryHandler(live_session_button, pattern=r"^lsess:(start|locked|broker:(quotex|pocket_option)|market:(otc|real|both)|pairs|payout|heat:\d+|heatrefresh:\d+|pairmode:(auto|manual)|color:[gyrw]|addcolor:[gyrw]|pick:\d+|allpairs|clearpairs|pay:(0|70|75|80|90)|category|cat:(currencies|crypto|commodities|stocks|indices|all)|catgo|auto|bestheat|ai|pro|advance|deep|micro|falcon|confirm:(3|4|5)|pr:(on|off)|win:(3|4|5|6)|gap:(1|3|4|5|6)|report:(0|15|30|60)|msg:(chart|text)|theme:(midnight|gold|emerald|purple|light)|mtgp:(on|off)|trend:(on|off)|go)$"))
    app.add_handler(CallbackQueryHandler(button, pattern=r"^(future|checker(:broker|:paste|:supertrend|:removenonwins(:\d+)?)?|cb:(quotex|pocket_option)|br:(quotex|pocket_option)|pay:(70|75|80|90)|back:confidence|payoutback|brokerback|strategyback|strat:(auto|time|trend|reversal|pullback|breakout|pulse|override)|home|noop|topfalcons|strategyday|recommended|recuse|recback|performance|cf:(menu|back|toggletrend|togglepressure|trend|pressure|both)|mon:(both|quotex|pocket_option):(7|14|30):\w+|vipchannel|fm:(otc|real|both)|asset:(currencies|crypto|commodities|stocks|indices|all)|asel:(currencies|crypto|commodities|stocks|indices)|asset:sel|assetback|fa|fman|pg:\d+|mp:\d+|msa|mcl|mdone|fsp|fs3|fc:(70|75|80|85)|fmt|fh:(15|20|30|45)|refresh|saved|sl:\d+|chan|chdis|postch|adm|adm:\w+|adm:backup:(data|candles)|live|livego|livecancel|livemode:(chart|text)|livetheme:(midnight|gold|emerald|purple|light)|livestop:\d+|livepartial:\d+|pnl|pnl:\w+|fp:(otc|real|both):\d+|adm:diag)$"))
    app.add_handler(MessageHandler((filters.TEXT | filters.FORWARDED) & ~filters.COMMAND, on_text))
    # First scan ~3s after the next minute boundary, then every 60s
    first = 60 - (time.time() % 60) + 3
    app.job_queue.run_repeating(scan, interval=60, first=first)
    app.job_queue.run_repeating(direction_scan_job, interval=5, first=5,
                                name="direction-scan", job_kwargs={"max_instances": 1, "coalesce": True})
    app.job_queue.run_repeating(auto_live_partial_job, interval=60, first=60,
                                name="auto-live-partial", job_kwargs={"max_instances": 1, "coalesce": True})
    log.info("Bot started")
    app.run_polling()
    if app.bot_data.get("restart"):
        os._exit(1)


if __name__ == "__main__":
    main()
