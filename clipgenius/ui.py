from __future__ import annotations

import logging
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import requests
import streamlit as st

from .clip_builder import create_vertical_clip, validate_upload
from .config import get_setting
from .licensed_media import (
    download_licensed_video,
    probe_video_duration,
    search_licensed_videos,
)
from .metadata import generate_metadata
from .topics import get_topics
from .transcription import (
    find_matching_span,
    split_sentences,
    subtitle_entries,
    transcribe_video,
)
from .youtube import search_videos

logger = logging.getLogger(__name__)
PAGES = [
    "Dashboard",
    "Topic Generator",
    "Video Explorer",
    "Transcription Studio",
    "Clip Editor",
    "Export Studio",
]


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "topics": [],
        "topic_source": None,
        "videos": [],
        "licensed_videos": [],
        "selected_video": None,
        "source_video": None,
        "source_attribution": None,
        "transcript_segments": [],
        "transcript_sentences": [],
        "original_transcript_sentences": [],
        "transcript_revision": 0,
        "clip_path": None,
        "clip_start": None,
        "clip_end": None,
        "clip_text": "",
        "clip_subtitles": [],
        "clip_replacement_text": "",
        "clip_title": "",
        "clip_description": "",
        "clip_fade": True,
        "clip_export_mode": "burned_subtitles",
        "workdir": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if (
        not st.session_state.original_transcript_sentences
        and st.session_state.transcript_sentences
    ):
        st.session_state.original_transcript_sentences = [
            dict(sentence) for sentence in st.session_state.transcript_sentences
        ]
    if st.session_state.clip_export_mode != "clean_video":
        st.session_state.clip_path = None
        st.session_state.clip_export_mode = "clean_video"
    if st.session_state.get("topic_source") == "demo":
        st.session_state.topics = []
        st.session_state.topic_source = None
    if st.session_state.get("video_source") == "demo" or any(
        video.get("demo") for video in st.session_state.videos
    ):
        st.session_state.videos = []
        st.session_state.video_source = None


def _get_streamlit_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "")).strip()
    except st.errors.StreamlitSecretNotFoundError:
        return ""


def _api_key(name: str) -> str | None:
    return get_setting(name) or _get_streamlit_secret(name) or None


def _workdir() -> Path:
    existing = st.session_state.get("workdir")
    if existing and Path(existing).is_dir():
        return Path(existing)
    root = Path(tempfile.gettempdir()) / "clipgenius"
    root.mkdir(parents=True, exist_ok=True)
    folder = root / uuid.uuid4().hex
    folder.mkdir()
    st.session_state["workdir"] = str(folder)
    return folder


def _use_licensed_video(selected_media: dict[str, Any]) -> None:
    download_progress = st.progress(0, text="Connecting to Wikimedia Commons...")
    last_percent = [-1]

    def report_download_progress(downloaded: int, total: int) -> None:
        percent = min(int(downloaded * 100 / total), 99) if total else 0
        if percent != last_percent[0]:
            last_percent[0] = percent
            progress_text = (
                f"Downloading licensed video: "
                f"{downloaded / (1024 * 1024):.1f} / "
                f"{total / (1024 * 1024):.1f} MB"
                if total
                else f"Downloaded {downloaded / (1024 * 1024):.1f} MB"
            )
            download_progress.progress(percent, text=progress_text)

    try:
        source = download_licensed_video(
            selected_media,
            _workdir(),
            progress_callback=report_download_progress,
        )
        download_progress.progress(100, text="Download complete")
        st.session_state.source_video = str(source)
        st.session_state.source_attribution = {
            "title": selected_media["title"],
            "page_url": selected_media["page_url"],
            "license": selected_media["license"],
            "license_url": selected_media["license_url"],
            "artist": selected_media["artist"],
            "credit": selected_media["credit"],
        }
        st.session_state.transcript_segments = []
        st.session_state.transcript_sentences = []
        st.session_state.original_transcript_sentences = []
        st.session_state.transcript_revision += 1
        st.session_state.clip_start = None
        st.session_state.clip_end = None
        st.session_state.clip_path = None
        st.session_state.clip_subtitles = []
        st.session_state.clip_replacement_text = ""
        st.session_state.clip_title = ""
        st.session_state.clip_description = ""
        st.success(f"Ready to transcribe: {source.name}")
    except RuntimeError as exc:
        logger.warning("Licensed source download failed: %s", exc)
        st.warning(str(exc))
    except requests.Timeout:
        logger.warning("Licensed source download timed out")
        st.error(
            "Wikimedia did not respond before the download timed out. "
            "Try a smaller video or retry later; this is not an API-key problem."
        )
    except (requests.RequestException, OSError, ValueError) as exc:
        logger.exception("Licensed source download failed")
        st.error(f"Could not prepare this licensed video: {exc}")


def _notice() -> None:
    st.caption(
        "ClipGenius processes video you upload and are authorized to use, or public-domain/"
        "Creative Commons videos with a verified reusable license."
    )


def render_dashboard() -> None:
    _init_state()
    st.title("ClipGenius AI")
    st.subheader("Your educational video idea, from discovery to vertical clip.")
    st.markdown(
        "Find learning topics, explore YouTube discovery signals, transcribe your own "
        "video, select a moment, and export a subtitled 9:16 MP4."
    )
    a, b, c = st.columns(3)
    a.metric("Generated topics", len(st.session_state.topics))
    b.metric("Current transcript", len(st.session_state.transcript_sentences))
    c.metric("Ready clip", "Yes" if st.session_state.clip_path else "No")
    st.divider()
    st.subheader("Your workflow")
    st.markdown(
        "1. **Topic Generator** — generate current educational ideas with Gemini.\n"
        "2. **Video Explorer & Clip Studio** — search and play educational videos in the app, "
        "then upload a video you are authorized to edit.\n"
        "3. Transcribe the upload, select a spoken moment, and render a subtitled vertical MP4 "
        "without leaving the page."
    )
    st.info(
        "Configure GEMINI_API_KEY and YOUTUBE_API_KEY for live discovery. Local video "
        "rendering requires FFmpeg; transcription downloads the selected Faster-Whisper "
        "model the first time."
    )
    _notice()


def render_topic_generator() -> None:
    _init_state()
    st.title("Topic Generator")
    st.write("Generate up to 100 timely educational video ideas with Gemini.")
    if st.button("Generate 100 topics", type="primary"):
        with st.spinner("Generating topics..."):
            try:
                topics, source = get_topics(_api_key("GEMINI_API_KEY"))
                st.session_state.topics = topics
                st.session_state.topic_source = source
            except RuntimeError as exc:
                logger.warning("Topic generation unavailable: %s", exc)
                st.error(str(exc))
    if st.session_state.topics:
        st.caption(
            f"{len(st.session_state.topics)} generated ideas · "
            f"source: {st.session_state.topic_source}"
        )
    else:
        st.info("Generate topics to see live Gemini results here.")
    query = st.text_input("Filter topics", placeholder="Try Python, health, or climate")
    selected_topics = [
        topic for topic in st.session_state.topics if query.lower() in topic.lower()
    ]
    if selected_topics:
        st.dataframe(
            [
                {"#": index, "Educational topic": topic}
                for index, topic in enumerate(selected_topics, 1)
            ],
            width="stretch",
            hide_index=True,
        )
    elif st.session_state.topics:
        st.info("No generated topic matches that filter.")
    if selected_topics and st.button("Search the first matching topic on YouTube"):
        st.session_state.topic_search = selected_topics[0]
        st.switch_page("pages/02_Video_Explorer.py")


def render_video_explorer() -> None:
    _init_state()
    st.title("Video Explorer & Clip Studio")
    st.write(
        "Discover videos, play YouTube results here, and automatically find openly licensed "
        "video sources to transcribe and clip. Everything happens on this page."
    )
    topics = st.session_state.topics
    default_topic = st.session_state.pop("topic_search", topics[0] if topics else "")
    topic = st.text_input("Search topic", value=default_topic)
    limit = st.slider("Number of results", 3, 15, 8)
    if st.button("Find videos", type="primary"):
        st.session_state.videos = []
        st.session_state.video_source = None
        try:
            with st.spinner("Searching and ranking live YouTube results..."):
                videos, source = search_videos(topic, limit, _api_key("YOUTUBE_API_KEY"))
            st.session_state.videos = videos
            st.session_state.video_source = source
        except (RuntimeError, ValueError) as exc:
            logger.warning("Live video search unavailable: %s", exc)
            st.error(str(exc))
        st.session_state.selected_video = None
    videos = st.session_state.videos
    if not videos:
        st.info("Search for a topic to load current YouTube results.")
    else:
        st.caption(f"{len(videos)} live results · source: {st.session_state.video_source}")
        for video in videos:
            with st.container(border=True):
                left, right = st.columns([1, 3], vertical_alignment="center")
                if video["thumbnail"]:
                    left.image(video["thumbnail"], width="stretch")
                else:
                    left.markdown("### ▶")
                right.markdown(f"**{video['title']}**")
                right.caption(
                    f"{video['channel']} · {int(video['viewCount']):,} views · "
                    f"Trend score {video['score']}"
                )
                if right.button("Play this video", key=f"play_video_{video['videoId']}"):
                    st.session_state.selected_video = video["videoId"]

        selected_video = next(
            (
                video for video in videos
                if video["videoId"] == st.session_state.selected_video
            ),
            None,
        )
        if selected_video:
            st.subheader(f"Now playing: {selected_video['title']}")
            st.iframe(
                f"https://www.youtube-nocookie.com/embed/{selected_video['videoId']}",
                height=480,
            )

    st.divider()
    st.header("Find a reusable video source")
    st.write(
        "Search Wikimedia Commons for public-domain or Creative Commons BY/BY-SA videos. "
        "ClipGenius checks the listed license and downloads only files hosted by Wikimedia Commons."
    )
    commons_query = topic.strip()
    if not commons_query:
        st.caption("Enter a topic above to search for reusable videos.")
    else:
        st.caption(f"Reusable-video search uses the topic above: {commons_query}")
    if st.button("Find open-licensed videos", disabled=not commons_query):
        try:
            with st.spinner("Searching reusable video sources..."):
                st.session_state.licensed_videos = search_licensed_videos(commons_query)
            if not st.session_state.licensed_videos:
                st.info(
                    "No matching reusable videos were found in the Commons results "
                    "checked. Check the spelling, try a short, broad search such as "
                    "“space” or “science”, or use an authorized video upload."
                )
        except ValueError as exc:
            st.warning(str(exc))
        except requests.RequestException as exc:
            logger.exception("Licensed video search failed")
            st.error(f"Could not search Wikimedia Commons: {exc}")

    licensed_videos = st.session_state.licensed_videos
    if licensed_videos:
        if licensed_videos[0].get("search_query"):
            if licensed_videos[0].get("search_strategy") == "spelling":
                st.caption(
                    "Wikimedia suggested a spelling correction: "
                    f"{licensed_videos[0]['search_query']}"
                )
            else:
                st.caption(
                    "No exact matches; showing results from a broader Commons search: "
                    f"{licensed_videos[0]['search_query']}"
                )
        commons_by_title = {item["file_title"]: item for item in licensed_videos}
        selected_title = st.selectbox(
            "Preview a reusable video",
            options=list(commons_by_title),
            format_func=lambda title: commons_by_title[title]["title"],
            key="licensed_video_selection",
        )
        selected_media = commons_by_title[selected_title]
        st.video(selected_media["download_url"])
        st.caption(
            f"License: {selected_media['license']} · "
            f"{selected_media['size'] / (1024 * 1024):.1f} MB download"
        )
        st.markdown(f"[View source and license details]({selected_media['page_url']})")
        if selected_media["artist"]:
            st.caption(f"Creator: {selected_media['artist']}")
        if st.button("Check video length before downloading"):
            try:
                with st.spinner("Checking video length without downloading the full file..."):
                    duration = probe_video_duration(selected_media)
                st.session_state.licensed_duration = duration
                st.session_state.licensed_duration_title = selected_title
            except RuntimeError as exc:
                logger.warning("Licensed video duration check failed: %s", exc)
                st.warning(str(exc))
            except (requests.RequestException, OSError, ValueError) as exc:
                logger.exception("Licensed video duration check failed")
                st.error(f"Could not check this video's length: {exc}")

        duration = (
            st.session_state.get("licensed_duration")
            if st.session_state.get("licensed_duration_title") == selected_title
            else None
        )
        if duration is not None:
            st.info(f"Video length: **{duration / 60:.1f} minutes**.")
            if selected_media["size"] > 50 * 1024 * 1024:
                st.caption(
                    "This source is over 50 MB and may take a while to download. "
                    "For testing, search for a smaller video such as “Jezero Crater Formation”."
                )
            if duration > 180:
                st.warning(
                    "This is longer than the 3-minute test recommendation. "
                    "Whisper transcribes the entire video, so this may take a while."
                )
                accept_long_video = st.checkbox(
                    "I understand this long video may take several minutes to transcribe",
                    key="accept_long_video",
                )
            else:
                accept_long_video = True
                st.caption("Good length for a quick first transcription test.")
        else:
            st.warning(
                "Video length is unverified. It may be long; the source is still subject "
                "to the 250 MB limit. You can use Quick preview after it is prepared."
            )
            accept_long_video = st.checkbox(
                "Proceed without a verified video length",
                key="accept_unverified_video_length",
            )

        if st.button(
            "Use this licensed video for transcript and clip",
            disabled=not accept_long_video,
        ):
            _use_licensed_video(selected_media)

    st.divider()
    st.header("Transcribe and create your clip")
    st.caption(
        "A reusable source found above can be transcribed without uploading a file. "
        "Alternatively, upload a video you own or are authorized to edit."
    )
    render_transcription_studio()
    render_clip_editor()
    render_export_studio()


def render_transcription_studio() -> None:
    _init_state()
    st.title("Transcription Studio")
    st.write("Use a reusable source found above, or optionally upload your own authorized video.")
    _notice()
    uploaded = st.file_uploader(
        "Optional: choose your own video",
        type=["mp4", "mov", "mkv", "webm", "m4v"],
        help="Maximum upload size: 500 MB.",
    )
    if uploaded is not None and st.button("Save uploaded video"):
        try:
            safe_name = validate_upload(uploaded.name, uploaded.size)
            source = _workdir() / safe_name
            source.write_bytes(uploaded.getvalue())
            st.session_state.source_video = str(source)
            st.session_state.source_attribution = None
            st.session_state.transcript_segments = []
            st.session_state.transcript_sentences = []
            st.session_state.original_transcript_sentences = []
            st.session_state.transcript_revision += 1
            st.session_state.clip_start = None
            st.session_state.clip_end = None
            st.session_state.clip_path = None
            st.session_state.clip_subtitles = []
            st.session_state.clip_replacement_text = ""
            st.session_state.clip_title = ""
            st.session_state.clip_description = ""
            st.success(f"Saved {safe_name} for this session.")
        except (ValueError, OSError) as exc:
            st.error(str(exc))

    source = st.session_state.source_video
    if not source or not Path(source).is_file():
        st.info("Choose a reusable source above or upload an authorized video to begin.")
        return

    video_column, transcript_column = st.columns([1, 1], gap="medium")
    with video_column:
        st.subheader("Source video")
        st.video(source)
        st.caption(Path(source).name)
        attribution = st.session_state.get("source_attribution")
        if attribution:
            st.caption(
                f"Reusable source: {attribution['title']} · "
                f"{attribution['license']}"
            )

    with transcript_column:
        st.subheader("Transcribe")
        model = st.selectbox("Whisper model", ["tiny", "base", "small"], index=0)
        st.caption(
            "The `tiny` model is quickest for testing. The model stays loaded between "
            "transcriptions; its first use may download model weights."
        )
        transcription_mode = st.radio(
            "Transcription range",
            ["Quick preview — first 15 seconds", "Full video"],
            help=(
                "Quick preview transcribes only the opening 15 seconds so you can test "
                "the workflow quickly. Choose Full video for a complete transcript."
            ),
            horizontal=True,
        )
        if st.button("Transcribe video", type="primary"):
            quick_preview = transcription_mode.startswith("Quick preview")
            progress = st.progress(
                0,
                text=(
                    "Preparing the first 15 seconds..."
                    if quick_preview
                    else "Loading Faster-Whisper model..."
                ),
            )
            try:
                progress.progress(
                    15,
                    text=(
                        "Preparing a 15-second audio preview..."
                        if quick_preview
                        else "Transcribing the full video..."
                    ),
                )
                segments = transcribe_video(
                    source,
                    model,
                    max_duration_seconds=15 if quick_preview else None,
                )
                sentences = split_sentences(segments)
                st.session_state.transcript_segments = segments
                st.session_state.original_transcript_sentences = [
                    dict(sentence) for sentence in sentences
                ]
                st.session_state.transcript_sentences = sentences
                st.session_state.transcript_revision += 1
                st.session_state.clip_start = None
                st.session_state.clip_end = None
                st.session_state.clip_subtitles = []
                st.session_state.clip_path = None
                st.session_state.clip_text = ""
                st.session_state.clip_replacement_text = ""
                if sentences:
                    progress.progress(100, text="Transcript ready")
                    st.success(f"Transcribed {len(sentences)} timestamped sentences.")
                else:
                    progress.progress(100, text="No speech detected")
                    if quick_preview:
                        st.warning(
                            "No speech was detected in the first 15 seconds, even after "
                            "retrying without voice-activity filtering. The video may start "
                            "with silence or speech may begin later. Choose Full video to "
                            "search the entire audio track."
                        )
                    else:
                        st.warning(
                            "No speech was detected in this video. Check that it contains "
                            "audible speech, then try another source or model."
                        )
            except (RuntimeError, OSError, ValueError) as exc:
                logger.exception("Transcription failed")
                st.error(str(exc))
            finally:
                progress.empty()

        if st.session_state.transcript_sentences:
            st.subheader("Edit transcript and captions")
            rows = [
                {
                    "Start (s)": sentence["start"],
                    "End (s)": sentence["end"],
                    "Caption text": sentence["text"],
                }
                for sentence in st.session_state.transcript_sentences
            ]
            edited_rows = st.data_editor(
                rows,
                width="stretch",
                height=360,
                hide_index=True,
                num_rows="fixed",
                key=f"transcript_editor_{st.session_state.transcript_revision}",
                column_config={
                    "Start (s)": st.column_config.NumberColumn(
                        "Start (s)", format="%.2f", disabled=True
                    ),
                    "End (s)": st.column_config.NumberColumn(
                        "End (s)", format="%.2f", disabled=True
                    ),
                    "Caption text": st.column_config.TextColumn(
                        "Caption text",
                        help="Edit a sentence to replace its subtitle; original audio remains unchanged.",
                    ),
                },
            )
            updated_sentences = [
                {
                    "start": float(row["Start (s)"]),
                    "end": float(row["End (s)"]),
                    "text": str(row["Caption text"]).strip(),
                }
                for row in edited_rows
            ]
            if updated_sentences != st.session_state.transcript_sentences:
                st.session_state.transcript_sentences = updated_sentences
                st.session_state.clip_start = None
                st.session_state.clip_end = None
                st.session_state.clip_subtitles = []
                st.session_state.clip_path = None
                st.session_state.clip_replacement_text = ""
            else:
                st.session_state.transcript_sentences = updated_sentences
            st.caption(
                "Edits change the exported captions only. The original video speech is kept."
            )


def render_clip_editor() -> None:
    _init_state()
    st.title("Clip Editor")
    source = st.session_state.source_video
    sentences = st.session_state.transcript_sentences
    if not source or not Path(source).is_file():
        st.warning("Choose a reusable source above or upload an authorized video first.")
        return
    if not sentences:
        st.warning("Transcribe your uploaded video in Transcription Studio first.")
        return
    labels = [
        f"{index + 1}. {item['start']:.1f}s — {item['text'] or '[caption removed]'}"
        for index, item in enumerate(sentences)
    ]
    sentence_selection_key = (
        f"clip_sentence_selection_all_{st.session_state.transcript_revision}"
    )
    if sentence_selection_key not in st.session_state:
        st.session_state[sentence_selection_key] = labels
    chosen_labels = st.multiselect(
        "Select spoken sentences",
        labels,
        key=sentence_selection_key,
    )
    st.caption(
        "All transcript sentences are selected by default. Deselect sentences for a "
        "shorter clip, then choose only the caption line(s) you want to replace."
    )
    custom_text = st.text_input(
        "Or enter a phrase to locate in the transcript",
        help="A close spoken match is used; invented words cannot be cut from the source audio.",
    )
    selected = [
        sentence for label, sentence in zip(labels, sentences) if label in chosen_labels
    ]
    if custom_text.strip():
        match = find_matching_span(
            custom_text, [sentence for sentence in sentences if sentence["text"]]
        )
        if match:
            if len(chosen_labels) == len(labels):
                selected = [match]
            else:
                selected.append(match)
            st.caption(f"Closest spoken match: “{match['text']}”")
        else:
            st.warning("No close timestamp match. Select transcript sentences or try a shorter phrase.")
    if not selected:
        st.info("Select transcript sentences or enter a matching spoken phrase to set clip timing.")
        return
    start = min(sentence["start"] for sentence in selected)
    end = max(sentence["end"] for sentence in selected)
    st.write(f"Selected range: **{start:.2f}s – {end:.2f}s** ({end - start:.1f} seconds)")
    if end - start > 180:
        st.error("Choose a selection no longer than 180 seconds.")
        return
    clip_sentence_by_label = {
        label: sentence
        for label, sentence in zip(labels, sentences)
        if sentence["text"] and sentence["end"] > start and sentence["start"] < end
    }
    replacement_target_key = (
        f"caption_replacement_targets_{st.session_state.transcript_revision}_"
        f"{start:.3f}_{end:.3f}"
    )
    replacement_labels = st.multiselect(
        "Select caption line(s) to replace",
        options=list(clip_sentence_by_label),
        key=replacement_target_key,
        help=(
            "Only these caption lines will change. Other captions in the selected clip "
            "stay unchanged; the same replacement text is used for each selected line."
        ),
    )
    replacement_text = st.text_area(
        "Replacement text for selected caption line(s) (optional)",
        key="clip_replacement_text",
        help=(
            "This changes only the caption lines selected above. The original source "
            "audio remains unchanged."
        ),
    )
    if replacement_text.strip() and not replacement_labels:
        st.info("Choose the caption line(s) to replace; all other lines will be kept.")
    if st.button(
        "Apply selection and caption",
        type="primary",
        disabled=bool(replacement_text.strip() and not replacement_labels),
    ):
        st.session_state.clip_start = start
        st.session_state.clip_end = end
        clip_subtitles = subtitle_entries(
            [sentence for sentence in sentences if sentence["text"]],
            start,
            end,
        )
        if replacement_text.strip():
            target_ranges = [
                (
                    max(sentence["start"], start) - start,
                    min(sentence["end"], end) - start,
                )
                for label, sentence in clip_sentence_by_label.items()
                if label in replacement_labels
            ]
            for entry in clip_subtitles:
                if any(
                    abs(entry["start"] - target_start) < 0.001
                    and abs(entry["end"] - target_end) < 0.001
                    for target_start, target_end in target_ranges
                ):
                    entry["text"] = replacement_text.strip()
        st.session_state.clip_subtitles = clip_subtitles
        st.session_state.clip_text = " ".join(
            entry["text"] for entry in clip_subtitles if entry["text"].strip()
        )
        st.session_state.clip_path = None
        st.success(
            "Selection saved. Only chosen caption lines were replaced; all other captions "
            "and the original audio are preserved."
        )
    if st.session_state.clip_start is not None:
        st.info(
            f"Saved selection: {st.session_state.clip_start:.2f}s – "
            f"{st.session_state.clip_end:.2f}s"
        )


def render_export_studio() -> None:
    _init_state()
    st.title("Export Studio")
    if st.session_state.clip_start is None:
        st.warning("Choose and prepare a transcript selection in Clip Editor first.")
        return
    clip_duration = st.session_state.clip_end - st.session_state.clip_start
    st.write(
        f"Ready to render **{clip_duration:.1f}s** as a clean vertical 9:16 MP4. "
        "Original and replacement captions stay beside the video, not on it."
    )
    settings_column, metadata_column = st.columns([1, 2], gap="medium")
    with settings_column:
        st.checkbox("Add subtle fade in/out", key="clip_fade")
        if st.button("Render clean vertical MP4", type="primary"):
            source = st.session_state.source_video
            if not source or not Path(source).is_file():
                st.error("The original uploaded video is no longer available. Upload it again.")
            else:
                try:
                    with st.spinner("Rendering a clean video with FFmpeg..."):
                        output = _workdir() / "clipgenius_vertical.mp4"
                        clip_path = create_vertical_clip(
                            source,
                            st.session_state.clip_start,
                            st.session_state.clip_end,
                            [],
                            output,
                            fade=st.session_state.clip_fade,
                            burn_subtitles=False,
                        )
                    st.session_state.clip_path = str(clip_path)
                    st.success("Your clean video is ready.")
                except (RuntimeError, OSError, ValueError) as exc:
                    logger.exception("Clip rendering failed")
                    st.error(str(exc))
    with metadata_column:
        if st.button("Suggest title and description"):
            try:
                title, description, source = generate_metadata(
                    st.session_state.clip_text, _api_key("GEMINI_API_KEY")
                )
                st.session_state.clip_title = title
                st.session_state.clip_description = description
                st.session_state.metadata_source = source
            except RuntimeError as exc:
                logger.warning("AI metadata generation unavailable: %s", exc)
                st.error(str(exc))
        st.text_input("Clip title", key="clip_title")
        st.text_area("Clip description", key="clip_description", height=100)
        st.caption(
            "Title and description are metadata only; they are not added to the video. "
            f"Metadata source: {st.session_state.get('metadata_source', 'not generated')}"
        )

    st.divider()
    video_column, original_column, replacement_column = st.columns(
        [1.2, 1, 1], gap="medium"
    )
    clip_path = st.session_state.clip_path
    preview_path = (
        clip_path
        if clip_path and Path(clip_path).is_file()
        else st.session_state.source_video
    )
    with video_column:
        st.subheader("Video")
        if preview_path and Path(preview_path).is_file():
            st.video(preview_path)
            if clip_path and Path(clip_path).is_file():
                with Path(clip_path).open("rb") as file:
                    st.download_button(
                        "Download clean MP4",
                        file,
                        file_name="clipgenius_vertical.mp4",
                        mime="video/mp4",
                        type="primary",
                    )
                st.caption(
                    "For content you are authorized to edit. ClipGenius does not download "
                    "or grant rights to third-party material."
                )
            else:
                st.caption("Source preview. Render to preview the selected clean clip.")
        else:
            st.info("The source video is no longer available. Upload it again.")

        attribution = st.session_state.get("source_attribution")
        if attribution:
            artist = attribution.get("artist") or attribution.get("credit") or "Creator not listed"
            attribution_text = (
                f"Title: {attribution['title']}\n"
                f"Creator: {artist}\n"
                f"Source: {attribution['page_url']}\n"
                f"License: {attribution['license']}\n"
                f"License details: {attribution['license_url']}\n"
                "Changes: trimmed and cropped to vertical 9:16 by ClipGenius AI.\n"
            )
            st.download_button(
                "Download source attribution",
                data=attribution_text,
                file_name="clipgenius_attribution.txt",
                mime="text/plain",
            )

    original_entries = subtitle_entries(
        st.session_state.original_transcript_sentences,
        st.session_state.clip_start,
        st.session_state.clip_end,
    )
    replacement_entries = st.session_state.get("clip_subtitles", [])

    def format_caption_entries(entries: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"{entry['start']:.2f}s–{entry['end']:.2f}s  {entry['text']}"
            for entry in entries
            if str(entry.get("text", "")).strip()
        )

    original_text = format_caption_entries(original_entries)
    replacement_text = format_caption_entries(replacement_entries)
    with original_column:
        st.text_area(
            "Original captions",
            value=original_text,
            placeholder="No original captions in this selection.",
            height=440,
            disabled=True,
            key=(
                f"original_captions_{st.session_state.transcript_revision}_"
                f"{abs(hash(original_text))}"
            ),
        )
    with replacement_column:
        st.text_area(
            "Replacement captions",
            value=replacement_text,
            placeholder="No replacement captions in this selection.",
            height=440,
            disabled=True,
            key=(
                f"replacement_captions_{abs(hash(replacement_text))}"
            ),
        )


def render_cleanup() -> None:
    _init_state()
    if st.sidebar.button(
        "Clear session media and reset",
        help="Permanently remove temporary uploaded/rendered files.",
    ):
        workdir = st.session_state.get("workdir")
        if workdir:
            path = Path(workdir)
            if path.exists() and path.parent == Path(tempfile.gettempdir()) / "clipgenius":
                for attempt in range(3):
                    try:
                        shutil.rmtree(path)
                        break
                    except PermissionError as exc:
                        if attempt < 2:
                            time.sleep(0.25 * (attempt + 1))
                            continue
                        logger.warning("Temporary media cleanup was blocked: %s", exc)
                        st.sidebar.warning(
                            "Windows still has a temporary video file open. Close any "
                            "video preview, wait a moment, then try clearing again."
                        )
                        return
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


def render_sidebar() -> None:
    _init_state()
    st.sidebar.markdown("## ClipGenius AI")
    st.sidebar.caption("Discover · Transcribe · Create")
    render_cleanup()
    st.sidebar.divider()
