"""Zip the bot's saved data for an admin download. Only listed files are read, so .env and code never get in."""

import os
import zipfile
import zlib
from datetime import datetime

import accounts
import backtest
import live
import pnl
import signals

PART_LIMIT = 45 * 1024 * 1024      # bots can upload at most 50 MB per file


def data_files() -> list[tuple[str, str]]:
    paths = (accounts.FILE, live.LIVE_DB, pnl.DB, signals.DB_FILE, signals.LEARNING_DB_FILE)
    return [(p, os.path.basename(p)) for p in paths if os.path.isfile(p)]


def candle_files() -> list[tuple[str, str]]:
    found = []
    for folder in (backtest.DATA_DIR, backtest.PO_DATA_DIR):
        for root, _, names in os.walk(folder):
            for name in sorted(names):
                path = os.path.join(root, name)
                if not os.path.islink(path):
                    found.append((path, os.path.join(os.path.basename(folder), os.path.relpath(path, folder))))
    return found


def build(files, out_dir: str, label: str) -> tuple[list[str], list[str]]:
    """Returns (zip part paths, names too large to send). Each part is a normal zip that opens on its own."""
    stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    groups, skipped, size = [[]], [], 0
    for path, name in files:
        with open(path, "rb") as handle:
            data = handle.read()
        packed = len(zlib.compress(data, 6)) + 512          # 512: zip headers
        if packed > PART_LIMIT:
            skipped.append(name)
            continue
        if groups[-1] and size + packed > PART_LIMIT:
            groups.append([])
            size = 0
        groups[-1].append((name, data if label == "data" else path))   # data: snapshot taken right now
        size += packed
    parts = []
    for number, group in enumerate(g for g in groups if g):
        target = os.path.join(out_dir, f"falcon-{label}-{stamp}-part{number + 1}.zip")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, content in group:
                if isinstance(content, bytes):
                    archive.writestr(name, content)
                else:
                    archive.write(content, name)
        parts.append(target)
    return parts, skipped
