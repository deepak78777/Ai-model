from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any

import requests

from .config import get_setting

logger = logging.getLogger(__name__)
API_ROOT = "https://www.googleapis.com/youtube/v3"
TIMEOUT = 15


def _api_error_message(response: requests.Response) -> str:
    try:
        error = response.json().get("error", {})
    except (ValueError, AttributeError):
        error = {}
    message = str(error.get("message") or response.reason)
    reasons = {
        str(item.get("reason", "")).upper()
        for item in error.get("errors", [])
        if isinstance(item, dict)
    }
    reasons.update(
        str(item.get("reason", "")).upper()
        for item in error.get("details", [])
        if isinstance(item, dict)
    )

    if "ACCESSNOTCONFIGURED" in reasons or "SERVICE_DISABLED" in reasons:
        guidance = (
            " Enable YouTube Data API v3 in the same Google Cloud project as this key, "
            "then wait a few minutes and retry."
        )
    elif any("QUOTA" in reason or "RATE_LIMIT" in reason for reason in reasons):
        guidance = (
            " The YouTube API quota or rate limit was reached. Check the project's "
            "YouTube Data API quotas and retry after they reset."
        )
    elif any("API_KEY" in reason and "BLOCKED" in reason for reason in reasons):
        guidance = (
            " The API key's restrictions are blocking this request. Allow YouTube Data "
            "API v3 under API restrictions and use an application restriction suitable "
            "for a server-side app."
        )
    elif response.status_code == 403:
        guidance = (
            " Check that YouTube Data API v3 is enabled in the key's Google Cloud "
            "project, and that the key's API and application restrictions allow this "
            "server-side request."
        )
    else:
        guidance = ""
    return message + guidance


def _request(path: str, params: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(f"{API_ROOT}/{path}", params=params, timeout=TIMEOUT)
    if not response.ok:
        detail = _api_error_message(response)
        raise requests.HTTPError(
            f"YouTube API returned HTTP {response.status_code}: {detail}",
            response=response,
        )
    return response.json()


def _trend_score(view_count: int, like_count: int, published_at: str) -> float:
    try:
        published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        age_days = max((datetime.now(timezone.utc) - published).total_seconds() / 86400, 0)
    except (ValueError, TypeError):
        age_days = 365
    freshness = 1 / (1 + age_days / 30)
    popularity = math.log1p(max(view_count, 0))
    engagement = like_count / max(view_count, 1)
    return round(popularity * 0.55 + min(engagement * 100, 10) * 0.2 + freshness * 10 * 0.25, 2)


def search_videos(
    topic: str, max_results: int = 10, api_key: str | None = None
) -> tuple[list[dict[str, Any]], str]:
    """Search and rank live YouTube results; report setup and API failures."""
    key = api_key or get_setting("YOUTUBE_API_KEY")
    if not key:
        raise RuntimeError(
            "YouTube search is not configured. Set YOUTUBE_API_KEY in .env or "
            "Streamlit secrets, and enable YouTube Data API v3 for that key."
        )
    if not topic.strip():
        raise ValueError("Enter a topic to search for YouTube videos.")
    try:
        search = _request(
            "search",
            {
                "key": key,
                "part": "snippet",
                "q": topic,
                "type": "video",
                "videoCategoryId": "27",
                "maxResults": max(1, min(int(max_results), 25)),
                "order": "relevance",
            },
        )
        items = search.get("items", [])
        ids = [item["id"]["videoId"] for item in items if item.get("id", {}).get("videoId")]
        if not ids:
            return [], "youtube"
        details = _request(
            "videos",
            {
                "key": key,
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(ids),
            },
        )
        by_id = {item["id"]: item for item in details.get("items", [])}
        videos: list[dict[str, Any]] = []
        for item in items:
            video_id = item.get("id", {}).get("videoId")
            detail = by_id.get(video_id, {})
            snippet = detail.get("snippet", item.get("snippet", {}))
            stats = detail.get("statistics", {})
            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            published = snippet.get("publishedAt", "")
            videos.append(
                {
                    "videoId": video_id,
                    "title": snippet.get("title", "Untitled video"),
                    "channel": snippet.get("channelTitle", "Unknown channel"),
                    "publishedAt": published,
                    "thumbnail": (
                        snippet.get("thumbnails", {}).get("high", {}).get("url")
                        or snippet.get("thumbnails", {}).get("medium", {}).get("url", "")
                    ),
                    "viewCount": views,
                    "likeCount": likes,
                    "description": snippet.get("description", ""),
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "score": _trend_score(views, likes, published),
                }
            )
        videos.sort(key=lambda video: video["score"], reverse=True)
        return videos, "youtube"
    except (requests.RequestException, ValueError, KeyError) as exc:
        logger.warning("YouTube search failed: %s", exc)
        raise RuntimeError(f"YouTube search failed: {exc}") from exc
