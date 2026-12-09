from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from .config import get_setting

logger = logging.getLogger(__name__)
MAX_GENERATION_ATTEMPTS = 3


def get_topics(api_key: str | None = None) -> tuple[list[str], str]:
    """Generate educational topic ideas with Gemini; never substitute sample data."""
    key = api_key or get_setting("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "Gemini is not configured. Set GEMINI_API_KEY in .env or Streamlit secrets."
        )

    try:
        from google import genai
        from google.genai import errors

        client = genai.Client(api_key=key)
        prompt = (
            "Create exactly 100 distinct, timely educational video topic ideas "
            "across science, technology, health, finance, history, and practical "
            "skills. Focus on current public-interest subjects, but do not invent "
            "trend statistics or claim real-time ranking. Return only a JSON array "
            "of 100 short strings. No markdown."
        )
        for attempt in range(MAX_GENERATION_ATTEMPTS):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                )
                break
            except errors.APIError as exc:
                if exc.code != 503 and exc.status != "UNAVAILABLE":
                    raise
                if attempt == MAX_GENERATION_ATTEMPTS - 1:
                    raise RuntimeError(
                        "Gemini is still temporarily unavailable after several retries. "
                        "Wait briefly, then try generating topics again."
                    ) from exc
                delay = 2**attempt
                logger.info(
                    "Gemini is temporarily unavailable; retrying in %s seconds "
                    "(attempt %s/%s)",
                    delay,
                    attempt + 1,
                    MAX_GENERATION_ATTEMPTS,
                )
                time.sleep(delay)
        text = response.text or ""
        match = re.search(r"\[[\s\S]*\]", text)
        if not match:
            raise ValueError("Gemini did not return a JSON array.")
        values: Any = json.loads(match.group(0))
        if not isinstance(values, list):
            raise ValueError("Gemini response is not a list.")
        topics = list(
            dict.fromkeys(
                item.strip()
                for item in values
                if isinstance(item, str) and item.strip()
            )
        )[:100]
        if len(topics) != 100:
            raise ValueError(
                f"Gemini returned {len(topics)} distinct topics instead of 100."
            )
        return topics, "gemini"
    except Exception as exc:
        logger.warning("Gemini topic generation failed: %s", exc)
        raise RuntimeError(f"Gemini topic generation failed: {exc}") from exc
