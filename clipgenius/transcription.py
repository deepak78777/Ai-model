from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from .config import get_ffmpeg_path

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model(model_size: str) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Faster-Whisper is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    logger.info("Loading cached Faster-Whisper %s model on CPU", model_size)
    return WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
    )


def _run_transcription(
    audio_path: str | Path, model_size: str, retry_without_vad: bool = False
) -> list[dict[str, Any]]:
    model = _load_model(model_size)

    def transcribe(vad_filter: bool) -> list[dict[str, Any]]:
        segments, _info = model.transcribe(
            str(audio_path),
            beam_size=1,
            vad_filter=vad_filter,
            word_timestamps=False,
        )
        return [
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
            }
            for segment in segments
            if segment.text.strip()
        ]

    result = transcribe(vad_filter=True)
    if not result and retry_without_vad:
        logger.info("Quick preview detected no speech with VAD; retrying without VAD")
        result = transcribe(vad_filter=False)
    return result


def transcribe_video(
    video_path: str | Path,
    model_size: str = "tiny",
    max_duration_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """Transcribe a local video, optionally extracting only its opening preview."""
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video was not found: {source.name}")
    if max_duration_seconds is None:
        return _run_transcription(source, model_size)
    if max_duration_seconds <= 0:
        raise ValueError("Preview duration must be greater than zero.")

    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg to create a quick audio preview."
        )
    with tempfile.TemporaryDirectory(prefix="clipgenius-audio-preview-") as directory:
        audio_path = Path(directory) / "preview.wav"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-t",
            f"{max_duration_seconds:.3f}",
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(audio_path),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=max(30, int(max_duration_seconds * 3)),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Preparing the quick audio preview took too long.") from exc
        if result.returncode:
            details = result.stderr[-700:].strip()
            raise RuntimeError(
                "Could not extract preview audio. Check that the selected video has "
                f"an audio track. {details}"
            )
        if not audio_path.is_file() or audio_path.stat().st_size == 0:
            raise RuntimeError("No audio was found in the selected video.")
        return _run_transcription(audio_path, model_size, retry_without_vad=True)


def split_sentences(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split model segments into sentence-sized spans with proportional timestamps."""
    sentences: list[dict[str, Any]] = []
    for segment in segments:
        text = segment["text"].strip()
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        if not parts:
            continue
        weights = [max(len(part.split()), 1) for part in parts]
        total_weight = sum(weights)
        duration = max(float(segment["end"]) - float(segment["start"]), 0)
        cursor = float(segment["start"])
        for index, (part, weight) in enumerate(zip(parts, weights)):
            end = (
                float(segment["end"])
                if index == len(parts) - 1
                else cursor + duration * weight / total_weight
            )
            sentences.append({"start": cursor, "end": end, "text": part})
            cursor = end
    return sentences


def find_matching_span(
    query: str, sentences: list[dict[str, Any]], threshold: float = 0.55
) -> dict[str, Any] | None:
    """Find the closest spoken sentence for custom text, or no match if confidence is low."""
    normalized_query = " ".join(re.findall(r"\w+", query.lower()))
    if not normalized_query:
        return None
    best: tuple[float, dict[str, Any]] | None = None
    for sentence in sentences:
        normalized_text = " ".join(re.findall(r"\w+", sentence["text"].lower()))
        if not normalized_text:
            continue
        ratio = SequenceMatcher(None, normalized_query, normalized_text).ratio()
        if normalized_query in normalized_text or normalized_text in normalized_query:
            ratio = max(ratio, min(len(normalized_query), len(normalized_text)) / max(
                len(normalized_query), len(normalized_text)
            ))
        if best is None or ratio > best[0]:
            best = (ratio, sentence)
    return best[1] if best and best[0] >= threshold else None


def subtitle_entries(
    sentences: list[dict[str, Any]], start: float, end: float
) -> list[dict[str, Any]]:
    entries = []
    for sentence in sentences:
        left, right = max(sentence["start"], start), min(sentence["end"], end)
        if right > left:
            entries.append(
                {"start": left - start, "end": right - start, "text": sentence["text"]}
            )
    return entries
