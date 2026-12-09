from __future__ import annotations

from difflib import SequenceMatcher
import html
import logging
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlparse

import requests

from .config import get_ffmpeg_path

logger = logging.getLogger(__name__)
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_HOST = "upload.wikimedia.org"
MAX_DOWNLOAD_BYTES = 250 * 1024 * 1024
ALLOWED_EXTENSIONS = {".webm", ".mp4", ".ogv", ".ogg", ".mkv", ".mov"}
USER_AGENT = (
    "ClipGeniusAI/1.0 "
    "(+https://github.com/deepak78777/Ai-model; educational video curator)"
)
MAX_AUTOMATIC_RETRIES = 1
MAX_AUTOMATIC_RETRY_DELAY = 3.0
_COMMONS_QUERY_STOPWORDS = {
    "a", "about", "after", "all", "an", "and", "are", "as", "at", "be", "been",
    "before", "being", "but", "by", "can", "could", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "if", "in", "into", "is", "it", "its",
    "may", "more", "most", "of", "on", "or", "our", "should", "that", "the",
    "their", "this", "through", "to", "under", "up", "using", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would", "your",
    "explained", "exploring", "impact", "impacts", "transform", "transformed",
    "transforming", "transforms", "workflow", "workflows",
}


def _plain_text(value: Any) -> str:
    text = html.unescape(str(value))
    return re.sub(r"<[^>]*>", " ", text).strip()


def _is_reusable_license(name: str) -> bool:
    normalized = re.sub(r"\s+", " ", name.strip().lower())
    restricted_terms = (
        "noncommercial",
        "non-commercial",
        "cc by-nc",
        "cc-by-nc",
        "no derivatives",
        "no-derivatives",
        "cc by-nd",
        "cc-by-nd",
    )
    if any(term in normalized for term in restricted_terms):
        return False
    if "public domain" in normalized or "cc0" in normalized or "cc zero" in normalized:
        return True
    return bool(re.match(r"cc[- ]by(?:[- ]sa)?(?=\s|$|\d)", normalized))


def _is_video_media(image: dict[str, Any]) -> bool:
    mime = str(image.get("mime", "")).lower()
    if mime.startswith("video/"):
        return True
    if mime not in {"application/ogg", "application/x-ogg"}:
        return False
    try:
        return int(image.get("width", 0)) > 0 and int(image.get("height", 0)) > 0
    except (TypeError, ValueError):
        return False


def _search_commons_videos(query: str, result_limit: int) -> list[dict[str, Any]]:
    search_params: dict[str, Any] = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:video",
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    }

    results: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    continuation: dict[str, Any] = {}
    for _ in range(3):
        response = requests.get(
            COMMONS_API,
            params={**search_params, **continuation},
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        pages = payload.get("query", {}).get("pages", {}).values()
        for page in pages:
            title = page.get("title", "Licensed video")
            if title in seen_titles:
                continue
            seen_titles.add(title)
            images = page.get("imageinfo", [])
            if not images:
                continue
            image = images[0]
            if not _is_video_media(image):
                continue
            size = int(image.get("size", 0))
            if size <= 0 or size > MAX_DOWNLOAD_BYTES:
                continue
            metadata = image.get("extmetadata", {})
            license_name = _plain_text(
                metadata.get("LicenseShortName", {}).get("value", "")
            )
            if not _is_reusable_license(license_name):
                continue
            download_url = image.get("url", "")
            if urlparse(download_url).hostname != COMMONS_HOST:
                continue
            results.append(
                {
                    "title": title.removeprefix("File:"),
                    "file_title": title,
                    "download_url": download_url,
                    "page_url": image.get("descriptionurl", ""),
                    "mime": image.get("mime", ""),
                    "size": size,
                    "license": license_name,
                    "license_url": _plain_text(
                        metadata.get("LicenseUrl", {}).get("value", "")
                    ),
                    "artist": _plain_text(metadata.get("Artist", {}).get("value", "")),
                    "credit": _plain_text(metadata.get("Credit", {}).get("value", "")),
                }
            )
            if len(results) >= result_limit:
                break
        if len(results) >= result_limit:
            break
        next_page = payload.get("continue")
        if not isinstance(next_page, dict):
            break
        continuation = next_page
    return results


def _suggest_commons_query(query: str) -> str | None:
    response = requests.get(
        COMMONS_API,
        params={
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srnamespace": 6,
            "srlimit": 1,
        },
        headers={"User-Agent": USER_AGENT},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    query_data = payload.get("query", {})
    if not isinstance(query_data, dict):
        return None
    searchinfo = query_data.get("searchinfo", {})
    if not isinstance(searchinfo, dict):
        return None
    suggestion = searchinfo.get("suggestion")
    if not isinstance(suggestion, str):
        return None
    suggestion = " ".join(suggestion.split())
    if (
        not suggestion
        or len(suggestion) > 160
        or suggestion.casefold() == query.casefold()
        or SequenceMatcher(
            None,
            " ".join(query.casefold().split()),
            " ".join(suggestion.casefold().split()),
        ).ratio()
        < 0.6
    ):
        return None
    return suggestion


def _broader_commons_queries(topic: str) -> list[str]:
    words = [
        word
        for word in re.findall(r"[A-Za-z0-9]+", topic)
        if word.casefold() not in _COMMONS_QUERY_STOPWORDS
    ]
    if len(words) < 2:
        return []

    candidates = []
    if len(words) > 2:
        candidates.append(words[:4])
    candidates.extend((words[:2], words[-2:]))

    original = " ".join(topic.split()).casefold()
    queries: list[str] = []
    seen: set[str] = set()
    for candidate_words in candidates:
        candidate = " ".join(candidate_words)
        normalized = candidate.casefold()
        if normalized == original or normalized in seen:
            continue
        seen.add(normalized)
        queries.append(candidate)
    return queries


def search_licensed_videos(topic: str, limit: int = 8) -> list[dict[str, Any]]:
    """Find reusable Commons videos with spelling and bounded keyword fallbacks."""
    query = topic.strip()
    if not query:
        raise ValueError("Enter a topic to search for reusable videos.")
    if len(query) > 160:
        raise ValueError("Search topic must be 160 characters or fewer.")
    result_limit = max(1, min(int(limit), 15))
    results = _search_commons_videos(query, result_limit)
    if results:
        return results

    suggested_query = _suggest_commons_query(query)
    if suggested_query:
        logger.info("Commons suggested a spelling correction for the search topic")
        results = _search_commons_videos(suggested_query, result_limit)
        for result in results:
            result["search_query"] = suggested_query
            result["search_strategy"] = "spelling"
        if results:
            return results

    fallback_seed = suggested_query or query
    for broader_query in _broader_commons_queries(fallback_seed):
        logger.info("Trying a broader Commons search for: %s", broader_query)
        results = _search_commons_videos(broader_query, result_limit)
        if results:
            for result in results:
                result["search_query"] = broader_query
                result["search_strategy"] = "broader"
            return results
    return []


def probe_video_duration(video: dict[str, Any]) -> float:
    """Read the duration of a trusted Commons video URL without downloading its full file."""
    download_url = str(video.get("download_url", ""))
    if urlparse(download_url).scheme != "https" or urlparse(download_url).hostname != COMMONS_HOST:
        raise ValueError("Only Wikimedia Commons video files can be checked.")

    ffmpeg = get_ffmpeg_path()
    ffprobe_name = "ffprobe.exe" if Path(ffmpeg or "").suffix.lower() == ".exe" else "ffprobe"
    ffprobe = (
        str(Path(ffmpeg).with_name(ffprobe_name))
        if ffmpeg
        else shutil.which(ffprobe_name)
    )
    if not ffprobe or not Path(ffprobe).is_file():
        raise RuntimeError("FFprobe was not found. Install FFmpeg and restart ClipGenius.")

    command = [
        ffprobe,
        "-v",
        "error",
        "-user_agent",
        USER_AGENT,
        "-rw_timeout",
        "15000000",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        download_url,
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=30, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Checking this video's length took too long. Try another result."
        ) from exc
    if result.returncode:
        if "429" in result.stderr:
            raise RuntimeError(
                "Wikimedia is temporarily rate-limiting video checks. Wait for the "
                "cooldown, then try again."
            )
        if any(
            marker in result.stderr.lower()
            for marker in ("error number -138", "tls", "error reading http response")
        ):
            raise RuntimeError(
                "Wikimedia's media server did not respond while checking this video's "
                "length. You can continue without the length check; this is not an "
                "API-key issue."
            )
        raise RuntimeError(
            f"Could not check this video's length: {result.stderr[-500:].strip()}"
        )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("FFprobe did not return a valid video duration.") from exc
    if duration <= 0:
        raise RuntimeError("The Commons result has no readable video duration.")
    return duration


def _request_commons_download(
    redirect_url: str, extra_headers: dict[str, str] | None = None
) -> requests.Response:
    for attempt in range(MAX_AUTOMATIC_RETRIES + 1):
        headers = {"User-Agent": USER_AGENT}
        if extra_headers:
            headers.update(extra_headers)
        response = requests.get(
            redirect_url,
            headers=headers,
            stream=True,
            timeout=(15, 30),
        )
        if response.status_code != 429:
            return response

        retry_after = response.headers.get("Retry-After", "").strip()
        try:
            retry_delay = float(retry_after)
        except ValueError:
            retry_delay = float(attempt + 1)

        if attempt < MAX_AUTOMATIC_RETRIES and retry_delay <= MAX_AUTOMATIC_RETRY_DELAY:
            response.close()
            time.sleep(max(retry_delay, 0.1))
            continue

        response.close()
        wait_message = (
            f" Try again in about {retry_after} seconds."
            if retry_after.isdigit()
            else " Wait a few minutes, then try again."
        )
        raise RuntimeError(
            "Wikimedia is temporarily rate-limiting video downloads."
            + wait_message
            + " This is not an API-key issue."
        )
    raise RuntimeError("Wikimedia did not allow the video download after retries.")


def download_licensed_video(
    video: dict[str, Any],
    output_dir: str | Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """Download a Commons-hosted source only after rechecking its reusable license and host."""
    if not _is_reusable_license(str(video.get("license", ""))):
        raise ValueError("This video does not have a supported reuse license.")
    download_url = str(video.get("download_url", ""))
    if urlparse(download_url).scheme != "https" or urlparse(download_url).hostname != COMMONS_HOST:
        raise ValueError("Only direct Wikimedia Commons video files are supported.")

    title = Path(str(video.get("file_title", "licensed-video.webm"))).name
    if title.lower().startswith("file:"):
        title = title[5:]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("._")
    destination = Path(output_dir) / safe_name
    if destination.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("The Commons result is not a supported video file.")

    file_name = title.removeprefix("File:")
    redirect_url = (
        "https://commons.wikimedia.org/wiki/Special:Redirect/file/"
        + quote(file_name, safe="")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    expected_size = int(video.get("size", 0))
    if destination.is_file() and (
        not expected_size or destination.stat().st_size == expected_size
    ):
        logger.info("Using already downloaded Commons source: %s", destination.name)
        if progress_callback:
            progress_callback(destination.stat().st_size, destination.stat().st_size)
        return destination

    for attempt in range(MAX_AUTOMATIC_RETRIES + 1):
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset > MAX_DOWNLOAD_BYTES:
            temporary.unlink(missing_ok=True)
            raise ValueError("The partial video exceeds the 250 MB download limit.")
        extra_headers = {"Range": f"bytes={offset}-"} if offset else None
        try:
            response = _request_commons_download(redirect_url, extra_headers)
        except requests.RequestException as exc:
            if attempt >= MAX_AUTOMATIC_RETRIES:
                raise RuntimeError(
                    "Wikimedia timed out before the video finished downloading. "
                    "Any partial download has been kept; click again to resume it."
                ) from exc
            logger.warning(
                "Commons video request timed out; retrying (attempt %s/%s)",
                attempt + 1,
                MAX_AUTOMATIC_RETRIES,
            )
            time.sleep(attempt + 1)
            continue
        retry_error: requests.RequestException | None = None
        try:
            response.raise_for_status()
            if urlparse(response.url).hostname != COMMONS_HOST:
                raise ValueError("The video download redirected outside Wikimedia Commons.")
            if response.status_code == 206:
                content_range = response.headers.get("Content-Range", "")
                range_match = re.match(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
                if not range_match or int(range_match.group(1)) != offset:
                    raise ValueError("Wikimedia returned an invalid partial video range.")
                total_size = (
                    int(range_match.group(3))
                    if range_match.group(3) != "*"
                    else expected_size
                )
                mode = "ab"
            else:
                offset = 0
                total_size = expected_size or int(response.headers.get("Content-Length", 0))
                mode = "wb"
            if total_size > MAX_DOWNLOAD_BYTES:
                raise ValueError("The video exceeds the 250 MB download limit.")

            downloaded = offset
            try:
                with temporary.open(mode) as file:
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_DOWNLOAD_BYTES:
                            raise ValueError("The video exceeded the 250 MB download limit.")
                        file.write(chunk)
                        if progress_callback:
                            progress_callback(downloaded, total_size)
            except requests.RequestException as exc:
                retry_error = exc
            else:
                if downloaded == 0:
                    raise ValueError("The Commons video download was empty.")
                if expected_size and downloaded != expected_size:
                    retry_error = requests.ConnectionError(
                        f"Download ended at {downloaded} of {expected_size} bytes."
                    )
                else:
                    temporary.replace(destination)
                    if progress_callback:
                        progress_callback(downloaded, downloaded)
                    return destination
        finally:
            response.close()

        if retry_error is None:
            raise RuntimeError("The licensed video download did not complete.")
        if attempt >= MAX_AUTOMATIC_RETRIES:
            raise RuntimeError(
                "The video download stalled. Its partial download has been kept; "
                "click the download button again to resume it."
            ) from retry_error
        logger.warning(
            "Commons video download stalled at %s bytes; resuming (attempt %s/%s)",
            temporary.stat().st_size if temporary.exists() else 0,
            attempt + 1,
            MAX_AUTOMATIC_RETRIES,
        )
        time.sleep(attempt + 1)

    raise RuntimeError("The video download did not complete.")
