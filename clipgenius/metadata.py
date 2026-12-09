from __future__ import annotations

import logging

from .config import get_setting

logger = logging.getLogger(__name__)


def generate_metadata(text: str, api_key: str | None = None) -> tuple[str, str, str]:
    """Generate an AI title and description with Gemini; never substitute a local guess."""
    key = api_key or get_setting("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "Gemini is not configured. Set GEMINI_API_KEY in .env or Streamlit secrets."
        )

    try:
        from google import genai

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=(
                "Return exactly two lines for a short educational video. "
                "Line 1: a concise engaging title. Line 2: a useful 1-2 sentence "
                f"description. No labels or markdown.\nTranscript:\n{text[:4000]}"
            ),
        )
        lines = [line.strip() for line in (response.text or "").splitlines() if line.strip()]
        if len(lines) < 2:
            raise ValueError("Gemini did not return a title and description.")
        return lines[0][:120], lines[1][:500], "gemini"
    except Exception as exc:
        logger.warning("Gemini metadata generation failed: %s", exc)
        raise RuntimeError(f"Gemini metadata generation failed: {exc}") from exc
