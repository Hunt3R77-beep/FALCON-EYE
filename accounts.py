"""Subscriber accounts: plan/status/expiry, connected channel, dashboard text (no Telegram code)."""

import html
import json
import os
from datetime import datetime, timedelta, timezone

import storage

FILE = storage.file_path("USERS_DB", "users_db.json")
ADMIN_IDS = {int(x) for x in os.getenv("ADMIN_IDS", "").replace(" ", "").split(",")
             if x.strip().lstrip("-").isdigit()}
_ENV_REQUIRE_VIP = os.getenv("REQUIRE_VIP", "false").lower() == "true"   # default; admins can toggle it in the panel
ADMIN_CONTACT = os.getenv("ADMIN_CONTACT", "the admin")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _load() -> dict:
    try:
        return json.load(open(FILE))
    except Exception:
        return {}


def _save(db: dict) -> None:
    json.dump(db, open(FILE, "w"))


def get(uid: int) -> dict:
    return _load().get(str(uid), {})


def _update(uid: int, **fields) -> None:
    db = _load()
    rec = db.get(str(uid), {})
    rec.update(fields)
    db[str(uid)] = rec
    _save(db)


def grant(uid: int, days: int | None) -> None:
    """Grant access; finite grants extend from an existing unexpired expiry."""
    if days is None:
        _update(uid, plan="LIFETIME", expires=None)
    else:
        now = _utcnow()
        rec = get(uid)
        expires = None
        try:
            previous = datetime.fromisoformat(rec.get("expires") or "")
            if previous > now:
                expires = previous
        except ValueError:
            pass
        expires = (expires or now) + timedelta(days=days)
        _update(uid, plan="LIFETIME" if rec.get("plan") == "LIFETIME" else f"{days}-DAY",
                expires=None if rec.get("plan") == "LIFETIME" else expires.isoformat())


def grant_many(uids: list[int], days: int | None) -> int:
    """Grant a batch and persist it as one database update."""
    db = _load()
    now = _utcnow()
    for uid in dict.fromkeys(uids):
        rec = db.get(str(uid), {})
        if days is None or rec.get("plan") == "LIFETIME":
            rec.update(plan="LIFETIME", expires=None)
        else:
            expiry = now
            try:
                previous = datetime.fromisoformat(rec.get("expires") or "")
                if previous > now:
                    expiry = previous
            except ValueError:
                pass
            rec.update(plan=f"{days}-DAY", expires=(expiry + timedelta(days=days)).isoformat())
        db[str(uid)] = rec
    _save(db)
    return len(set(uids))


def revoke(uid: int) -> bool:
    db = _load()
    existed = db.get(str(uid), {}).pop("plan", None) is not None
    if str(uid) in db:
        db[str(uid)].pop("expires", None)
    _save(db)
    return existed


def require_vip() -> bool:
    return bool(_load().get("_settings", {}).get("require_vip", _ENV_REQUIRE_VIP))


def set_require_vip(value: bool) -> None:
    db = _load()
    db.setdefault("_settings", {})["require_vip"] = bool(value)
    _save(db)


def maintenance_mode() -> bool:
    """Whether regular users are temporarily blocked while the owner maintains the bot."""
    return bool(_load().get("_settings", {}).get("maintenance", False))


def set_maintenance_mode(value: bool) -> None:
    db = _load()
    db.setdefault("_settings", {})["maintenance"] = bool(value)
    _save(db)


def touch(uid: int, name: str, username: str | None = None) -> None:
    """Remember who has used the bot (written at most once an hour per user)."""
    db = _load()
    rec = db.get(str(uid), {})
    now = _utcnow()
    username = username.lstrip("@") if username else None
    last = rec.get("last_seen")
    if (rec.get("name") == name and rec.get("username") == username and last
            and now - datetime.fromisoformat(last) < timedelta(hours=1)):
        return
    rec.setdefault("first_seen", now.isoformat())
    if name:
        rec["name"] = name
    rec["last_seen"] = now.isoformat()
    if username is not None:
        rec["username"] = username
    db[str(uid)] = rec
    _save(db)


def update_profile(uid: int, name: str | None, username: str | None) -> None:
    """Refresh a Telegram display name/username without changing last_seen."""
    db = _load()
    rec = db.get(str(uid), {})
    if name:
        rec["name"] = name
    if username:
        rec["username"] = username.lstrip("@")
    db[str(uid)] = rec
    _save(db)


def users_summary() -> dict:
    users = [(u, r) for u, r in _load().items() if not u.startswith("_")]
    active = expired = 0
    for u, r in users:
        if r.get("plan"):
            st = status(int(u))[1]
            active += st == "ACTIVE"
            expired += st == "EXPIRED"
    recent = sorted(users, key=lambda x: x[1].get("last_seen", ""), reverse=True)
    return {"total": len(users), "active": active, "expired": expired, "recent": recent}


def all_subscribers() -> dict:
    return {u: r for u, r in _load().items() if not u.startswith("_") and r.get("plan")}


def set_channel(uid: int, channel_id: int, title: str) -> None:
    _update(uid, channel_id=channel_id, channel_title=title)


def clear_channel(uid: int) -> None:
    _update(uid, channel_id=None, channel_title=None)


def status(uid: int) -> tuple[str, str, str]:
    """-> (plan, status, expires_text)"""
    if uid in ADMIN_IDS:
        return "LIFETIME", "ACTIVE", "Permanent (Lifetime)"
    rec = get(uid)
    plan = rec.get("plan")
    if not plan:
        return "FREE", ("NOT SUBSCRIBED" if require_vip() else "ACTIVE"), "—"
    if not rec.get("expires"):
        return plan, "ACTIVE", "Permanent (Lifetime)"
    exp = datetime.fromisoformat(rec["expires"])
    left = (exp - _utcnow()).days
    if exp > _utcnow():
        return plan, "ACTIVE", f"{exp:%Y-%m-%d} ({left + 1} days left)"
    return plan, "EXPIRED", f"{exp:%Y-%m-%d} (expired)"


def has_access(uid: int) -> bool:
    if not require_vip() or uid in ADMIN_IDS:
        return True
    return status(uid)[1] == "ACTIVE"


def dashboard_text(uid: int, name: str, bot_name: str) -> str:
    """HTML (send with parse_mode='HTML')."""
    plan, st, exp = status(uid)
    rec = get(uid)
    if rec.get("channel_id"):
        chan = f"{html.escape(rec.get('channel_title') or 'Channel')} (<code>{rec['channel_id']}</code>)"
    else:
        chan = "Not connected"
    return (
        f"👑 {html.escape(bot_name.upper())} CLIENT DASHBOARD\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"
        f"👤 Subscriber: {html.escape(name)} (<code>{uid}</code>)\n"
        f"⭐ VIP Plan: {html.escape(plan)}\n"
        f"⏳ Status: {st}\n"
        f"📅 Expires: {exp}\n"
        f"📣 Connected Channel: {chan}"
    )
