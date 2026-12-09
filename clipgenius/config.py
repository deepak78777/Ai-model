from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def get_setting(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def get_ffmpeg_path() -> str | None:
    configured = get_setting("FFMPEG_PATH")
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return str(path)
        return None
    return shutil.which("ffmpeg")
