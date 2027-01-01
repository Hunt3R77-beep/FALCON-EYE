"""Read-only signal feed for client companion apps. It holds no broker logins and places no trades.

Each user gets a personal key with /companion. The key returns signals from that user's own live
sessions only, and stops working when their bot access ends. Starts only when SIGNAL_FEED=1.
"""

import hashlib
import json
import logging
import os
import secrets
from datetime import datetime

from aiohttp import web

import accounts
import live
import signals
import storage

log = logging.getLogger("signal_feed")
DB = storage.file_path("COMPANION_KEYS_DB", "companion_keys.json")    # key hashes only
ENABLED = os.getenv("SIGNAL_FEED", "0") == "1"


def _load() -> dict:
    try:
        with open(DB) as handle:
            return json.load(handle)
    except FileNotFoundError:
        return {}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_key(uid: int) -> str:
    """A fresh personal key. The user's previous key stops working."""
    keys = {h: u for h, u in _load().items() if u != uid}
    key = secrets.token_urlsafe(32)
    keys[_hash(key)] = uid
    with open(DB + ".tmp", "w") as handle:
        json.dump(keys, handle)
    os.replace(DB + ".tmp", DB)
    return key


def owner_of(key: str) -> int | None:
    uid = _load().get(_hash(key)) if key else None
    return uid if uid is not None and accounts.has_access(uid) else None


def current_signals(uid: int) -> list[dict]:
    """This user's posted Quotex OTC signals around now. Times are sent as 'seconds from now' to avoid time zones."""
    now, out = signals.now_feed(), []
    for sess in live.active_sessions():
        if sess.get("user_id") != uid:
            continue
        for it in sess["items"]:
            wait = (datetime.fromisoformat(it["entry"]) - now).total_seconds()
            if (it.get("status") != "sent" or it.get("ignored") or not -180 <= wait <= 600
                    or it.get("broker", "quotex") != "quotex" or not it["pair"].lower().endswith("_otc")):
                continue
            side = str(it["side"]).upper()
            out.append({"id": f"{it['pair']}|{it['entry']}", "pair": it["pair"], "side": side,
                        "mtg_side": str(it.get("mtg_side") or side).upper(), "starts_in": round(wait, 1)})
    return out


async def _handle(request: web.Request) -> web.Response:
    uid = owner_of(request.headers.get("X-Feed-Key", ""))
    if uid is None:
        return web.json_response({"error": "bad key or no access"}, status=401)
    return web.json_response({"signals": current_signals(uid)})


async def start() -> None:
    if not ENABLED:
        return
    app = web.Application()
    app.router.add_get("/signals", _handle)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    port = int(os.getenv("PORT", "8080"))
    await web.TCPSite(runner, "0.0.0.0", port).start()
    log.info("Signal feed listening on port %s", port)
