"""Animated shining labels as Telegram custom emoji.

Telegram's rule: channels show a bot's custom emoji only if the bot has an extra username bought on
Fragment. Private chats and groups also work when the bot's owner has Telegram Premium.
"""

import json
import logging
import os

from telegram import InputFile, InputSticker, MessageEntity
from telegram.error import BadRequest

import storage

log = logging.getLogger("labels")
DB = storage.file_path("LABELS_DB", "labels.json")
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels")
# name: (tiles, placeholder emoji)
PACK = {"signal": (5, "🟪"), "call": (2, "🟩"), "put": (2, "🟥"), "win": (2, "🟩"), "mtgwin": (3, "🟩"),
        "loss": (2, "🟥"), "doji": (2, "🟨"), "avoid": (2, "🟨"), "why": (2, "🟩"), "risk": (2, "🟥"),
        "success": (1, "🟢"), "danger": (1, "🔴"), "primary": (1, "🔵")}
_state: dict | None = None


def state() -> dict:
    global _state
    if _state is None:
        try:
            with open(DB) as handle:
                _state = json.load(handle)
        except Exception:
            _state = {"ids": {}, "channel": False, "buttons": False}
    return _state


def save(**changes) -> None:
    state().update(changes)
    with open(DB + ".tmp", "w") as handle:
        json.dump(state(), handle)
    os.replace(DB + ".tmp", DB)


def installed() -> bool:
    return all(len(state()["ids"].get(name, [])) == count for name, (count, _) in PACK.items())


def button_icon(style: str | None) -> str | None:
    if not state().get("buttons") or style not in ("success", "danger", "primary"):
        return None
    ids = state()["ids"].get(style)
    return ids[0] if ids else None


async def install(bot, owner_id: int) -> None:
    """Upload the label pack (once) and remember the emoji ids."""
    username = (await bot.get_me()).username
    set_name = f"falconlabels2_by_{username}"          # new artwork needs a new pack name
    stickers, order = [], []
    for name, (count, emoji) in PACK.items():
        for i in range(count):
            with open(os.path.join(FOLDER, f"{name}_{i}.webm"), "rb") as handle:
                stickers.append(InputSticker(InputFile(handle.read(), filename=f"{name}_{i}.webm", attach=True),
                                             [emoji], "video"))
            order.append(name)
    try:
        found = await bot.get_sticker_set(set_name)
    except Exception:
        found = None
    if found is None:
        await bot.create_new_sticker_set(owner_id, set_name, "Falcon Eye Labels", stickers,
                                         sticker_type="custom_emoji")
    else:
        for sticker in stickers[len(found.stickers):]:          # finish a half-made pack
            await bot.add_sticker_to_set(owner_id, set_name, sticker)
    found = await bot.get_sticker_set(set_name)
    ids: dict = {}
    for name, sticker in zip(order, found.stickers):
        ids.setdefault(name, []).append(sticker.custom_emoji_id)
    save(ids=ids)


class _Builder:
    def __init__(self):
        self.text, self.entities, self.offset = "", [], 0

    def add(self, value: str) -> None:
        self.text += value
        self.offset += len(value.encode("utf-16-le")) // 2

    def label(self, name: str) -> None:
        count, emoji = PACK[name]
        for custom_id in state()["ids"][name]:
            self.entities.append(MessageEntity(MessageEntity.CUSTOM_EMOJI, self.offset,
                                               len(emoji.encode("utf-16-le")) // 2, custom_emoji_id=custom_id))
            self.add(emoji)


def compose(kind: str, text: str, item: dict) -> tuple[str, list]:
    """`kind` is "signal" or "result". Puts the labels on top of the normal message text."""
    body = "\n".join(x for x in text.split("\n") if not x.startswith(("╔", "║", "╚")))
    out = _Builder()
    side = str(item.get("side", "")).upper()
    result = item.get("result")
    if kind == "result" and result in ("WIN1", "LOSS", "LOSS_TIE") and item.get("mtg_side"):
        side = item["mtg_side"]
    if kind == "signal":
        out.label("avoid" if item.get("ignored") else "signal")
        out.add("\n\n")
    else:
        out.label({"WIN": "win", "WIN1": "mtgwin", "LOSS": "loss"}.get(result, "doji"))
        out.add("\n\n")
    out.label("call" if side == "CALL" else "put")
    out.add(f"  {str(item.get('name') or item.get('pair', '')).upper()}\n{body}")
    if kind == "signal" and not item.get("ignored"):
        why = [str((item.get("falcon_setup") or {}).get("strategy") or item.get("strategy") or "Scan").title()]
        test = item.get("falcon_setup")
        if test:
            why.append(f"{test['win_mtg']}% with MTG on {test['trades']} past trades")
        if item.get("buy_pct") is not None:
            why.append(f"buyers {item['buy_pct']}%")
        out.add("\n\n")
        out.label("why")
        out.add("  " + " · ".join(why) + "\n")
        out.label("risk")
        out.add("  Signals can lose. MTG doubles your stake.")
    return out.text, out.entities


async def send(bot, kind: str, chat_id, text: str, item: dict, photo=None, plain_only: bool = False):
    """Send a signal or result, with labels when they are switched on and Telegram accepts them."""
    async def post(value, entities):
        if photo is None:
            return await bot.send_message(chat_id, value, entities=entities)
        if hasattr(photo, "seek"):
            photo.seek(0)
        return await bot.send_photo(chat_id, photo=InputFile(photo, filename="falcon-eye.png"), caption=value,
                                    caption_entities=entities)

    if plain_only or not state().get("channel") or not installed():
        return await post(text, None)
    try:
        value, entities = compose(kind, text, item)
        if photo is not None and len(value.encode("utf-16-le")) // 2 > 1024:
            return await post(text, None)
        message = await post(value, entities)
    except BadRequest:
        log.warning("Labelled message refused; sending plain text", exc_info=True)
        return await post(text, None)
    kept = message.caption_entities if photo is not None else message.entities
    if not any(e.type == MessageEntity.CUSTOM_EMOJI for e in kept or ()):
        log.warning("Telegram removed the custom emoji (no Fragment username?): labels switched off")
        save(channel=False)
        try:
            edit = bot.edit_message_text if photo is None else bot.edit_message_caption
            await edit(**({"text": text} if photo is None else {"caption": text}),
                       chat_id=chat_id, message_id=message.message_id)
        except Exception:
            log.warning("Couldn't restore the plain message", exc_info=True)
    return message
