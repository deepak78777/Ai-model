from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import get_ffmpeg_path

logger = logging.getLogger(__name__)
MAX_CLIP_SECONDS = 180


def _srt_time(seconds: float) -> str:
    millis = max(round(seconds * 1000), 0)
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def write_srt(entries: list[dict[str, Any]], path: str | Path) -> Path:
    output = Path(path)
    blocks = []
    for index, entry in enumerate(entries, start=1):
        text = (
            str(entry["text"])
            .replace("\r", " ")
            .replace("\n", " ")
            .replace("-->", "—>")
        )
        blocks.append(
            f"{index}\n{_srt_time(entry['start'])} --> {_srt_time(entry['end'])}\n{text}"
        )
    output.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return output


def create_vertical_clip(
    video_path: str | Path,
    start: float,
    end: float,
    subtitle_entries: list[dict[str, Any]],
    output_path: str | Path,
    width: int = 1080,
    height: int = 1920,
    title: str = "",
    fade: bool = False,
    burn_subtitles: bool = True,
) -> Path:
    """Trim and crop an authorized local video, optionally burning captions."""
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg and add it to PATH, or set FFMPEG_PATH."
        )
    duration = end - start
    if start < 0 or duration <= 0 or duration > MAX_CLIP_SECONDS:
        raise ValueError("Choose a clip between 0 and 180 seconds long.")
    source, output = Path(video_path), Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Uploaded source video was not found: {source.name}")
    if title.strip() and not burn_subtitles:
        raise ValueError("Title overlays require subtitle rendering to be enabled.")
    output.parent.mkdir(parents=True, exist_ok=True)
    subtitle_path = output.with_suffix(".srt")
    if burn_subtitles:
        entries = list(subtitle_entries)
        clean_title = " ".join(title.replace("{", "(").replace("}", ")").split())
        if clean_title:
            entries.insert(
                0,
                {
                    "start": 0.0,
                    "end": min(duration, 3.0),
                    "text": "{\\an8}{\\b1}" + clean_title,
                },
            )
        write_srt(entries, subtitle_path)
    else:
        subtitle_path.unlink(missing_ok=True)

    filters = []
    if fade:
        fade_duration = min(0.35, duration / 2)
        filters.extend(
            [
                f"fade=t=in:st=0:d={fade_duration:.3f}",
                f"fade=t=out:st={duration - fade_duration:.3f}:d={fade_duration:.3f}",
            ]
        )
    filters.extend(
        [
            f"scale={width}:{height}:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
            "setsar=1",
        ]
    )
    if burn_subtitles:
        subtitle_filter_path = subtitle_path.resolve().as_posix().replace(":", r"\:")
        filters.append(
            f"subtitles='{subtitle_filter_path}':"
            "force_style='FontName=Arial,FontSize=22,PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,"
            "Alignment=2,MarginV=100'"
        )
    filter_graph = ",".join(filters)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source),
        "-t",
        f"{duration:.3f}",
        "-vf",
        filter_graph,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=max(180, int(duration * 5))
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg took too long to render this clip.") from exc
    if result.returncode:
        logger.error("FFmpeg clip generation failed: %s", result.stderr[-2000:])
        raise RuntimeError(f"FFmpeg could not create the clip: {result.stderr[-1000:]}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("FFmpeg completed without producing a video file.")
    return output


def validate_upload(name: str, size: int, max_bytes: int = 500 * 1024 * 1024) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
        raise ValueError("Upload an MP4, MOV, MKV, WEBM, or M4V video.")
    if size <= 0 or size > max_bytes:
        raise ValueError("The uploaded video must be between 1 byte and 500 MB.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return safe_name or "uploaded_video.mp4"
