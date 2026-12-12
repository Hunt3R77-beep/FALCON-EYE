"""Resolve bot state paths onto a persistent Railway volume when one is attached."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


DATA_ROOT = Path(
    os.getenv("BOT_DATA_DIR")
    or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    or "."
).expanduser()


def _resolve(raw: str | None, default: str, *, is_dir: bool) -> str:
    path = Path(raw).expanduser() if raw else DATA_ROOT / default
    if raw and not path.is_absolute():
        path = DATA_ROOT / path
    target = path.resolve()
    # On the first deployment with a volume, seed it once from legacy files
    # present in the app image. Never overwrite data already on the volume.
    legacy = Path(default).resolve()
    if not raw and target != legacy and not target.exists() and legacy.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        if is_dir and legacy.is_dir():
            shutil.copytree(legacy, target)
        elif not is_dir and legacy.is_file():
            shutil.copy2(legacy, target)
        print(f"Migrated legacy bot data: {legacy.name} -> {target}")
    (target if is_dir else target.parent).mkdir(parents=True, exist_ok=True)
    return str(target)


def file_path(env_name: str, default: str) -> str:
    """Resolve a state file, honoring explicit path overrides."""
    return _resolve(os.getenv(env_name), default, is_dir=False)


def directory_path(env_name: str, default: str) -> str:
    """Resolve a data directory, honoring explicit path overrides."""
    return _resolve(os.getenv(env_name), default, is_dir=True)
