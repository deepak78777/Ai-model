import json
import shutil
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock, call, patch

import av
import requests
from streamlit.testing.v1 import AppTest

from clipgenius.clip_builder import validate_upload, write_srt
from clipgenius.licensed_media import (
    _is_reusable_license,
    download_licensed_video,
    probe_video_duration,
    search_licensed_videos,
)
from clipgenius.metadata import generate_metadata
from clipgenius.topics import get_topics
from clipgenius.transcription import (
    _run_transcription,
    find_matching_span,
    split_sentences,
    subtitle_entries,
    transcribe_video,
)
from clipgenius.youtube import _request, _trend_score, search_videos


class TopicTests(unittest.TestCase):
    @patch("clipgenius.topics.get_setting", return_value="")
    def test_topic_generation_requires_gemini_key(self, get_setting):
        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            get_topics()

    @patch("clipgenius.metadata.get_setting", return_value="")
    def test_metadata_generation_requires_gemini_key(self, get_setting):
        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            generate_metadata("A transcript")

    @patch("google.genai.Client")
    def test_topic_generation_returns_one_hundred_live_topics(self, client_class):
        topics = [f"Live educational topic {index}" for index in range(100)]
        client = client_class.return_value
        client.models.generate_content.return_value.text = json.dumps(topics)

        result, source = get_topics(api_key="test-key")

        self.assertEqual(result, topics)
        self.assertEqual(source, "gemini")
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "gemini-3.5-flash-lite",
        )

    @patch("clipgenius.topics.time.sleep")
    @patch("google.genai.Client")
    def test_topic_generation_retries_temporary_gemini_unavailable(
        self, client_class, sleep
    ):
        from google.genai import errors

        topics = [f"Live educational topic {index}" for index in range(100)]
        client = client_class.return_value
        unavailable = errors.APIError(
            503,
            {
                "error": {
                    "code": 503,
                    "status": "UNAVAILABLE",
                    "message": "Service is temporarily busy.",
                }
            },
        )
        client.models.generate_content.side_effect = [
            unavailable,
            unavailable,
            Mock(text=json.dumps(topics)),
        ]

        result, source = get_topics(api_key="test-key")

        self.assertEqual(result, topics)
        self.assertEqual(source, "gemini")
        self.assertEqual(client.models.generate_content.call_count, 3)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    @patch("clipgenius.topics.time.sleep")
    @patch("google.genai.Client")
    def test_topic_generation_reports_outage_after_retry_limit(
        self, client_class, sleep
    ):
        from google.genai import errors

        unavailable = errors.APIError(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE"}},
        )
        client_class.return_value.models.generate_content.side_effect = [
            unavailable,
            unavailable,
            unavailable,
        ]

        with self.assertRaisesRegex(RuntimeError, "temporarily unavailable"):
            get_topics(api_key="test-key")

        self.assertEqual(
            client_class.return_value.models.generate_content.call_count, 3
        )
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    @patch("google.genai.Client")
    def test_topic_generation_rejects_incomplete_api_results(self, client_class):
        client_class.return_value.models.generate_content.return_value.text = json.dumps(
            ["Only one returned topic"]
        )
        with self.assertRaisesRegex(RuntimeError, "instead of 100"):
            get_topics(api_key="test-key")

    @patch("google.genai.Client")
    def test_metadata_uses_available_gemini_model(self, client_class):
        client_class.return_value.models.generate_content.return_value.text = (
            "A live title\nA live description."
        )

        title, description, source = generate_metadata(
            "A transcript", api_key="test-key"
        )

        self.assertEqual((title, description, source), (
            "A live title",
            "A live description.",
            "gemini",
        ))
        self.assertEqual(
            client_class.return_value.models.generate_content.call_args.kwargs["model"],
            "gemini-3.5-flash-lite",
        )

    def test_metadata_keeps_gemini_client_alive_during_request(self):
        class FakeModels:
            def __init__(self, client):
                self.client = weakref.ref(client)

            def generate_content(self, **_kwargs):
                if self.client() is None:
                    raise RuntimeError("Cannot send a request, as the client has been closed.")
                return Mock(text="A live title\nA live description.")

        class FakeClient:
            def __init__(self, **_kwargs):
                self.models = FakeModels(self)

        with patch("google.genai.Client", new=FakeClient):
            title, description, source = generate_metadata(
                "A transcript", api_key="test-key"
            )

        self.assertEqual((title, description, source), (
            "A live title",
            "A live description.",
            "gemini",
        ))


class YouTubeTests(unittest.TestCase):
    @patch("clipgenius.youtube.get_setting", return_value="")
    def test_video_search_requires_youtube_key(self, get_setting):
        with self.assertRaisesRegex(RuntimeError, "YOUTUBE_API_KEY"):
            search_videos("Python")

    @patch("clipgenius.youtube._request", side_effect=requests.HTTPError("quota exceeded"))
    def test_video_search_surfaces_api_failure_without_sample_results(self, request):
        with self.assertRaisesRegex(RuntimeError, "quota exceeded"):
            search_videos("Python", api_key="configured")

    @patch("clipgenius.youtube._request")
    def test_video_search_returns_live_ranked_results(self, request):
        request.side_effect = [
            {
                "items": [
                    {
                        "id": {"videoId": "live-video"},
                        "snippet": {"title": "Live result"},
                    }
                ]
            },
            {
                "items": [
                    {
                        "id": "live-video",
                        "snippet": {
                            "title": "Live result",
                            "channelTitle": "Live channel",
                            "publishedAt": "2026-12-01T12:00:00Z",
                            "thumbnails": {},
                            "description": "Fetched from the API",
                        },
                        "statistics": {"viewCount": "1200", "likeCount": "100"},
                    }
                ]
            },
        ]

        videos, source = search_videos("Python", api_key="test-key")

        self.assertEqual(source, "youtube")
        self.assertEqual(videos[0]["title"], "Live result")
        self.assertNotIn("demo", videos[0])

    @patch("clipgenius.youtube.requests.get")
    def test_service_disabled_error_explains_how_to_enable_youtube_api(self, get):
        response = Mock(
            ok=False,
            status_code=403,
            reason="Forbidden",
        )
        response.json.return_value = {
            "error": {
                "message": "Permission denied on service.",
                "errors": [{"reason": "accessNotConfigured"}],
            }
        }
        get.return_value = response

        with self.assertRaisesRegex(requests.HTTPError, "Enable YouTube Data API v3"):
            _request("search", {})

    @patch("clipgenius.youtube.requests.get")
    def test_blocked_key_error_explains_restriction_settings(self, get):
        response = Mock(
            ok=False,
            status_code=403,
            reason="Forbidden",
        )
        response.json.return_value = {
            "error": {
                "message": "Permission denied on service.",
                "details": [{"reason": "API_KEY_SERVICE_BLOCKED"}],
            }
        }
        get.return_value = response

        with self.assertRaisesRegex(
            requests.HTTPError, "key's restrictions are blocking"
        ):
            _request("search", {})


class LicensedMediaTests(unittest.TestCase):
    def test_only_supported_reuse_licenses_are_accepted(self):
        self.assertTrue(_is_reusable_license("Public domain"))
        self.assertTrue(_is_reusable_license("CC BY-SA 4.0"))
        self.assertFalse(_is_reusable_license("CC BY-NC 4.0"))
        self.assertFalse(_is_reusable_license("CC BY-ND 4.0"))
        self.assertFalse(_is_reusable_license("All rights reserved"))

    @patch("clipgenius.licensed_media.requests.get")
    def test_search_filters_to_small_reusable_video_files(self, get):
        response = Mock()
        response.json.return_value = {
            "query": {
                "pages": {
                    "1": {
                        "title": "File:Public domain lesson.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/video.webm",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Public_domain_lesson.webm",
                            "mime": "video/webm",
                            "size": 1024,
                            "extmetadata": {
                                "LicenseShortName": {"value": "Public domain"},
                                "LicenseUrl": {"value": "https://creativecommons.org/publicdomain/zero/1.0/"},
                            },
                        }],
                    },
                    "2": {
                        "title": "File:Noncommercial video.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/noncommercial.webm",
                            "mime": "video/webm",
                            "size": 1024,
                            "extmetadata": {"LicenseShortName": {"value": "CC BY-NC 4.0"}},
                        }],
                    },
                    "3": {
                        "title": "File:Public domain poster.jpg",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/poster.jpg",
                            "mime": "image/jpeg",
                            "size": 1024,
                            "extmetadata": {"LicenseShortName": {"value": "Public domain"}},
                        }],
                    },
                }
            }
        }
        get.return_value = response
        videos = search_licensed_videos("science")
        self.assertEqual(len(videos), 1)
        self.assertEqual(videos[0]["license"], "Public domain")

    @patch("clipgenius.licensed_media.requests.get")
    def test_search_accepts_video_ogg_but_skips_audio_only_ogg(self, get):
        response = Mock()
        reusable_metadata = {
            "LicenseShortName": {"value": "CC BY-SA 4.0"},
            "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0/"},
        }
        response.json.return_value = {
            "query": {
                "pages": {
                    "1": {
                        "title": "File:Bangalore traffic.ogg",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/Bangalore_traffic.ogg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Bangalore_traffic.ogg",
                            "mime": "application/ogg",
                            "width": 1920,
                            "height": 1080,
                            "size": 1024,
                            "extmetadata": reusable_metadata,
                        }],
                    },
                    "2": {
                        "title": "File:Bangalore audio.ogg",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/Bangalore_audio.ogg",
                            "mime": "application/ogg",
                            "size": 1024,
                            "extmetadata": reusable_metadata,
                        }],
                    },
                }
            }
        }
        get.return_value = response

        videos = search_licensed_videos("Bangalore")

        self.assertEqual([video["title"] for video in videos], ["Bangalore traffic.ogg"])

    @patch("clipgenius.licensed_media.requests.get")
    def test_search_retries_with_commons_spelling_suggestion(self, get):
        initial_search = Mock()
        initial_search.json.return_value = {"query": {"pages": {}}}
        spelling_suggestion = Mock()
        spelling_suggestion.json.return_value = {
            "query": {"searchinfo": {"suggestion": "about hyderabad"}}
        }
        corrected_search = Mock()
        corrected_search.json.return_value = {
            "query": {
                "pages": {
                    "1": {
                        "title": "File:Hyderabad, India.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/Hyderabad_India.webm",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Hyderabad_India.webm",
                            "mime": "video/webm",
                            "size": 1024,
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                "LicenseUrl": {
                                    "value": "https://creativecommons.org/licenses/by-sa/4.0/"
                                },
                            },
                        }],
                    }
                }
            }
        }
        get.side_effect = [initial_search, spelling_suggestion, corrected_search]

        videos = search_licensed_videos("about hyderbad")

        self.assertEqual([video["title"] for video in videos], ["Hyderabad, India.webm"])
        self.assertEqual(videos[0]["search_query"], "about hyderabad")
        self.assertEqual(get.call_count, 3)
        self.assertEqual(
            get.call_args_list[0].kwargs["params"]["gsrsearch"],
            "about hyderbad filetype:video",
        )
        self.assertEqual(
            get.call_args_list[2].kwargs["params"]["gsrsearch"],
            "about hyderabad filetype:video",
        )

    @patch("clipgenius.licensed_media.requests.get")
    def test_long_generated_topic_falls_back_to_broader_terms(self, get):
        exact_search = Mock()
        exact_search.json.return_value = {"query": {"pages": {}}}
        unrelated_suggestion = Mock()
        unrelated_suggestion.json.return_value = {
            "query": {"searchinfo": {"suggestion": "software engineering"}}
        }
        narrow_fallback = Mock()
        narrow_fallback.json.return_value = {"query": {"pages": {}}}
        broader_fallback = Mock()
        broader_fallback.json.return_value = {
            "query": {
                "pages": {
                    "1": {
                        "title": "File:Generative AI lesson.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/Generative_AI_lesson.webm",
                            "descriptionurl": (
                                "https://commons.wikimedia.org/wiki/"
                                "File:Generative_AI_lesson.webm"
                            ),
                            "mime": "video/webm",
                            "size": 1024,
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                "LicenseUrl": {
                                    "value": "https://creativecommons.org/licenses/by-sa/4.0/"
                                },
                            },
                        }],
                    }
                }
            }
        }
        get.side_effect = [
            exact_search,
            unrelated_suggestion,
            narrow_fallback,
            broader_fallback,
        ]

        videos = search_licensed_videos(
            "How Generative AI Is Transforming Software Engineering Workflows"
        )

        self.assertEqual(len(videos), 1)
        self.assertEqual(videos[0]["title"], "Generative AI lesson.webm")
        self.assertEqual(videos[0]["search_query"], "Generative AI")
        self.assertEqual(videos[0]["search_strategy"], "broader")
        self.assertEqual(
            get.call_args_list[2].kwargs["params"]["gsrsearch"],
            "Generative AI Software Engineering filetype:video",
        )
        self.assertEqual(
            get.call_args_list[3].kwargs["params"]["gsrsearch"],
            "Generative AI filetype:video",
        )

    @patch("clipgenius.licensed_media.requests.get")
    def test_search_paginates_past_unlicensed_matches(self, get):
        first_page = Mock()
        first_page.json.return_value = {
            "query": {
                "pages": {
                    "1": {
                        "title": "File:Restricted lesson.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/restricted.webm",
                            "mime": "video/webm",
                            "size": 1024,
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY-NC 4.0"}
                            },
                        }],
                    }
                }
            },
            "continue": {"continue": "||", "gsroffset": 50},
        }
        second_page = Mock()
        second_page.json.return_value = {
            "query": {
                "pages": {
                    "2": {
                        "title": "File:Reusable lesson.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/reusable.webm",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Reusable_lesson.webm",
                            "mime": "video/webm",
                            "size": 2048,
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY 4.0"},
                                "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/4.0/"},
                            },
                        }],
                    }
                }
            }
        }
        get.side_effect = [first_page, second_page]

        videos = search_licensed_videos("science", limit=1)

        self.assertEqual(len(videos), 1)
        self.assertEqual(videos[0]["title"], "Reusable lesson.webm")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args_list[1].kwargs["params"]["gsroffset"], 50)

    @patch("clipgenius.licensed_media.requests.get")
    def test_download_rejects_non_commons_hosts_before_request(self, get):
        video = {
            "license": "Public domain",
            "download_url": "https://example.com/video.webm",
            "file_title": "File:video.webm",
        }
        with self.assertRaises(ValueError):
            download_licensed_video(video, tempfile.gettempdir())
        get.assert_not_called()

    @patch("clipgenius.licensed_media.requests.get")
    def test_existing_complete_source_is_reused_without_network(self, get):
        video = {
            "license": "Public domain",
            "download_url": "https://upload.wikimedia.org/video.webm",
            "file_title": "File:video.webm",
            "size": 4,
        }
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder) / "video.webm"
            existing.write_bytes(b"data")
            result = download_licensed_video(video, folder)
            self.assertEqual(result, existing)
        get.assert_not_called()

    @patch("clipgenius.licensed_media.requests.get")
    def test_download_reports_wikimedia_rate_limit_and_retry_after(self, get):
        response = Mock()
        response.status_code = 429
        response.headers = {"Retry-After": "60"}
        response.url = "https://upload.wikimedia.org/video.webm"
        get.return_value = response
        video = {
            "license": "CC BY-SA 4.0",
            "download_url": "https://upload.wikimedia.org/video.webm",
            "file_title": "File:video.webm",
        }
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "Try again in about 60 seconds"):
                download_licensed_video(video, folder)
        get.assert_called_once()
        response.close.assert_called_once()

    @patch("clipgenius.licensed_media.time.sleep")
    @patch("clipgenius.licensed_media.requests.get")
    def test_download_retries_brief_rate_limit(self, get, sleep):
        limited = Mock()
        limited.status_code = 429
        limited.headers = {"Retry-After": "1"}
        allowed = Mock()
        allowed.status_code = 200
        allowed.url = "https://upload.wikimedia.org/video.webm"
        allowed.headers = {"Content-Length": "4"}
        allowed.iter_content.return_value = [b"data"]
        get.side_effect = [limited, allowed]
        video = {
            "license": "Public domain",
            "download_url": "https://upload.wikimedia.org/video.webm",
            "file_title": "File:video.webm",
        }
        with tempfile.TemporaryDirectory() as folder:
            output = download_licensed_video(video, folder)
            self.assertEqual(output.read_bytes(), b"data")
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(1.0)

    @patch("clipgenius.licensed_media.time.sleep")
    @patch("clipgenius.licensed_media.requests.get")
    def test_timed_out_download_resumes_from_partial_file(self, get, sleep):
        first = Mock()
        first.status_code = 200
        first.url = "https://upload.wikimedia.org/video.webm"
        first.headers = {"Content-Length": "8"}

        def partial_chunks(chunk_size):
            yield b"1234"
            raise requests.ReadTimeout("connection stalled")

        first.iter_content.side_effect = partial_chunks
        second = Mock()
        second.status_code = 206
        second.url = "https://upload.wikimedia.org/video.webm"
        second.headers = {
            "Content-Length": "4",
            "Content-Range": "bytes 4-7/8",
        }
        second.iter_content.return_value = iter([b"5678"])
        get.side_effect = [first, second]
        video = {
            "license": "Public domain",
            "download_url": "https://upload.wikimedia.org/video.webm",
            "file_title": "File:video.webm",
            "size": 8,
        }
        progress = []
        with tempfile.TemporaryDirectory() as folder:
            output = download_licensed_video(
                video, folder, progress_callback=lambda done, total: progress.append((done, total))
            )
            self.assertEqual(output.read_bytes(), b"12345678")
        self.assertIn("Range", get.call_args_list[1].kwargs["headers"])
        self.assertEqual(get.call_args_list[1].kwargs["headers"]["Range"], "bytes=4-")
        self.assertTrue(progress)
        first.close.assert_called_once()
        second.close.assert_called_once()
        sleep.assert_called_once_with(1)

    @patch("clipgenius.licensed_media.subprocess.run")
    @patch("clipgenius.licensed_media.get_ffmpeg_path")
    @patch("clipgenius.licensed_media.Path.is_file", return_value=True)
    def test_video_duration_is_probed_without_downloading(
        self, is_file, get_ffmpeg, run
    ):
        get_ffmpeg.return_value = r"C:\ffmpeg\bin\ffmpeg.exe"
        run.return_value = Mock(returncode=0, stdout="61.421\n", stderr="")
        duration = probe_video_duration(
            {"download_url": "https://upload.wikimedia.org/video.webm"}
        )
        self.assertAlmostEqual(duration, 61.421)
        command = run.call_args.args[0]
        self.assertEqual(command[0], r"C:\ffmpeg\bin\ffprobe.exe")
        self.assertIn("https://upload.wikimedia.org/video.webm", command)

    @patch("clipgenius.licensed_media.subprocess.run")
    @patch("clipgenius.licensed_media.get_ffmpeg_path")
    @patch("clipgenius.licensed_media.Path.is_file", return_value=True)
    def test_video_duration_tls_failure_is_actionable(
        self, is_file, get_ffmpeg, run
    ):
        get_ffmpeg.return_value = r"C:\ffmpeg\bin\ffmpeg.exe"
        run.return_value = Mock(
            returncode=1,
            stdout="",
            stderr="[tls] IO error: Error number -138 occurred",
        )
        with self.assertRaisesRegex(
            RuntimeError, "continue without the length check"
        ):
            probe_video_duration(
                {"download_url": "https://upload.wikimedia.org/video.webm"}
            )


class TranscriptionTests(unittest.TestCase):
    @patch("clipgenius.transcription._load_model")
    def test_quick_preview_retries_without_vad_when_no_speech_is_found(self, load_model):
        segment = Mock(start=0.0, end=1.5, text=" Quiet speech found.")
        model = load_model.return_value
        model.transcribe.side_effect = [
            (iter(()), Mock()),
            (iter([segment]), Mock()),
        ]

        transcript = _run_transcription(
            "preview.wav", "tiny", retry_without_vad=True
        )

        self.assertEqual(transcript[0]["text"], "Quiet speech found.")
        self.assertEqual(model.transcribe.call_count, 2)
        self.assertTrue(model.transcribe.call_args_list[0].kwargs["vad_filter"])
        self.assertFalse(model.transcribe.call_args_list[1].kwargs["vad_filter"])

    @patch("clipgenius.transcription._load_model")
    @patch("clipgenius.transcription.get_ffmpeg_path", return_value="ffmpeg")
    @patch("clipgenius.transcription.subprocess.run")
    def test_quick_preview_extracts_only_requested_audio(
        self, run, get_ffmpeg, load_model
    ):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "source.mp4"
            video.write_bytes(b"video")

            def create_preview(command, **_kwargs):
                Path(command[-1]).write_bytes(b"wav")
                return Mock(returncode=0, stderr="")

            run.side_effect = create_preview
            segment = Mock(start=0.0, end=1.0, text=" Quick test.")
            model = Mock()
            model.transcribe.return_value = ([segment], Mock())
            load_model.return_value = model
            transcript = transcribe_video(video, "tiny", max_duration_seconds=15)

        self.assertIn("-t", run.call_args.args[0])
        self.assertIn("15.000", run.call_args.args[0])
        model.transcribe.assert_called_once()
        self.assertEqual(transcript[0]["text"], "Quick test.")

    @patch("faster_whisper.WhisperModel")
    def test_cached_model_is_reused_between_transcriptions(self, model_class):
        from clipgenius.transcription import _load_model

        _load_model.cache_clear()
        try:
            first = _load_model("tiny")
            second = _load_model("tiny")
            self.assertIs(first, second)
            model_class.assert_called_once()
        finally:
            _load_model.cache_clear()

    def test_pyav_accepts_faster_whisper_decode_option(self):
        missing_file = Path(tempfile.gettempdir()) / "clipgenius-missing-media-file.mp4"
        with self.assertRaises(FileNotFoundError):
            av.open(str(missing_file), metadata_errors="ignore")

    def test_sentences_get_proportional_timestamps_and_match(self):
        sentences = split_sentences(
            [{"start": 2.0, "end": 6.0, "text": "Python is useful. It automates work."}]
        )
        self.assertEqual(len(sentences), 2)
        self.assertAlmostEqual(sentences[0]["start"], 2.0)
        self.assertAlmostEqual(sentences[-1]["end"], 6.0)
        self.assertEqual(find_matching_span("It automates work", sentences)["text"], "It automates work.")
        self.assertIsNone(find_matching_span("unrelated sentence", sentences))

    def test_subtitles_are_relative_to_clip_start(self):
        entries = subtitle_entries(
            [{"start": 8.0, "end": 10.0, "text": "A spoken sentence."}], 9.0, 12.0
        )
        self.assertEqual(entries[0]["start"], 0.0)
        self.assertEqual(entries[0]["end"], 1.0)


class ClipTests(unittest.TestCase):
    def test_upload_validation_and_subtitle_creation(self):
        self.assertEqual(validate_upload("my video.MP4", 10), "my_video.MP4")
        with self.assertRaises(ValueError):
            validate_upload("notes.txt", 10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.srt"
            write_srt([{"start": 0, "end": 1.5, "text": "Hello"}], path)
            self.assertIn("00:00:00,000 --> 00:00:01,500", path.read_text(encoding="utf-8"))

    def test_vertical_render_adds_title_and_video_fades_without_removing_audio(self):
        from clipgenius.clip_builder import create_vertical_clip

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            output = Path(folder) / "output.mp4"
            source.write_bytes(b"source")

            def fake_run(command, **_kwargs):
                Path(command[-1]).write_bytes(b"rendered")
                return Mock(returncode=0, stderr="")

            with (
                patch("clipgenius.clip_builder.get_ffmpeg_path", return_value="ffmpeg"),
                patch("clipgenius.clip_builder.subprocess.run", side_effect=fake_run) as run,
            ):
                result = create_vertical_clip(
                    source,
                    2.0,
                    5.0,
                    [{"start": 0.0, "end": 3.0, "text": "Caption"}],
                    output,
                    title="Lesson {1}",
                    fade=True,
                )

            command = run.call_args.args[0]
            filter_graph = command[command.index("-vf") + 1]
            self.assertEqual(result, output)
            self.assertIn("fade=t=in", filter_graph)
            self.assertIn("fade=t=out", filter_graph)
            self.assertIn("subtitles=", filter_graph)
            self.assertIn("0:a?", command)
            subtitle_text = output.with_suffix(".srt").read_text(encoding="utf-8")
            self.assertIn(r"{\an8}{\b1}Lesson (1)", subtitle_text)
            self.assertIn("Caption", subtitle_text)

    def test_clean_render_does_not_burn_captions_into_video(self):
        from clipgenius.clip_builder import create_vertical_clip

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            output = Path(folder) / "output.mp4"
            source.write_bytes(b"source")
            output.with_suffix(".srt").write_text("stale captions", encoding="utf-8")

            def fake_run(command, **_kwargs):
                Path(command[-1]).write_bytes(b"rendered")
                return Mock(returncode=0, stderr="")

            with (
                patch("clipgenius.clip_builder.get_ffmpeg_path", return_value="ffmpeg"),
                patch("clipgenius.clip_builder.subprocess.run", side_effect=fake_run) as run,
            ):
                create_vertical_clip(
                    source,
                    2.0,
                    5.0,
                    [{"start": 0.0, "end": 3.0, "text": "Panel caption only"}],
                    output,
                    burn_subtitles=False,
                )

            filter_graph = run.call_args.args[0][
                run.call_args.args[0].index("-vf") + 1
            ]
            self.assertNotIn("subtitles=", filter_graph)
            self.assertFalse(output.with_suffix(".srt").exists())

    def test_trend_score_is_finite(self):
        self.assertGreater(_trend_score(1000, 25, "2025-01-01T00:00:00Z"), 0)


class CleanupTests(unittest.TestCase):
    def test_previous_demo_results_are_removed_from_session(self):
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=30,
        )
        app.session_state["topics"] = ["Old sample topic"]
        app.session_state["topic_source"] = "demo"
        app.session_state["videos"] = [{"demo": True, "title": "Old sample video"}]
        app.session_state["video_source"] = "demo"

        app.run()

        self.assertEqual(app.session_state["topics"], [])
        self.assertIsNone(app.session_state["topic_source"])
        self.assertEqual(app.session_state["videos"], [])
        self.assertIsNone(app.session_state["video_source"])
        self.assertFalse(app.exception)

    def test_locked_temp_media_shows_warning_without_resetting_session(self):
        root = Path(tempfile.gettempdir()) / "clipgenius"
        root.mkdir(parents=True, exist_ok=True)
        workdir = Path(tempfile.mkdtemp(prefix="cleanup-test-", dir=root))
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=30,
        )
        app.session_state["workdir"] = str(workdir)
        app.session_state["cleanup_probe"] = "preserved"
        try:
            with patch(
                "clipgenius.ui.shutil.rmtree",
                side_effect=PermissionError("file is in use"),
            ) as remove:
                app.run()
                app.sidebar.button[0].click().run()
            self.assertEqual(remove.call_count, 3)
            self.assertEqual(app.session_state["cleanup_probe"], "preserved")
            self.assertTrue(app.sidebar.warning)
            self.assertFalse(app.exception)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


class VideoExplorerUiTests(unittest.TestCase):
    def test_every_youtube_result_has_its_own_player_action(self):
        page = Path(__file__).resolve().parents[1] / "pages" / "02_Video_Explorer.py"
        app = AppTest.from_file(str(page), default_timeout=30).run()
        app.text_input[0].set_value("Bangalore").run()
        video = {
            "videoId": "science-video",
            "title": "Science lesson",
            "channel": "Learning channel",
            "viewCount": 1200,
            "score": 8.5,
            "thumbnail": "",
            "url": "https://www.youtube.com/watch?v=science-video",
        }
        with patch(
            "clipgenius.ui.search_videos", return_value=([video], "youtube")
        ):
            next(button for button in app.button if button.label == "Find videos").click().run()

        self.assertTrue(
            any(button.label == "Play this video" for button in app.button)
        )
        self.assertFalse(
            any(selectbox.label == "Choose a video to play here" for selectbox in app.selectbox)
        )
        next(button for button in app.button if button.label == "Play this video").click().run()

        self.assertEqual(app.session_state["selected_video"], "science-video")
        self.assertTrue(
            any("Now playing: Science lesson" in heading.value for heading in app.subheader)
        )
        self.assertFalse(app.exception)

    def test_empty_licensed_search_is_disabled_and_uses_main_topic(self):
        page = Path(__file__).resolve().parents[1] / "pages" / "02_Video_Explorer.py"
        app = AppTest.from_file(str(page), default_timeout=30).run()
        search_button = next(
            button for button in app.button
            if button.label == "Find open-licensed videos"
        )
        self.assertTrue(search_button.disabled)

        app.text_input[0].set_value("Bangalore").run()
        search_button = next(
            button for button in app.button
            if button.label == "Find open-licensed videos"
        )
        self.assertFalse(search_button.disabled)
        with patch("clipgenius.ui.search_licensed_videos", return_value=[]) as search:
            search_button.click().run()

        search.assert_called_once_with("Bangalore")
        self.assertFalse(app.exception)


class TranscriptionUiTests(unittest.TestCase):
    def test_editing_transcript_updates_caption_and_clears_stale_clip(self):
        page = Path(__file__).resolve().parents[1] / "pages" / "03_Transcription_Studio.py"
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            source.write_bytes(b"placeholder")
            app = AppTest.from_file(str(page), default_timeout=30)
            app.session_state["source_video"] = str(source)
            app.session_state["transcript_sentences"] = [
                {"start": 1.0, "end": 2.0, "text": "Original words."}
            ]
            app.session_state["clip_start"] = 1.0
            app.session_state["clip_end"] = 2.0
            app.run()

            app.session_state["transcript_editor_0"] = {
                "edited_rows": {"0": {"Caption text": "Replacement caption."}},
                "added_rows": [],
                "deleted_rows": [],
            }
            app.run()

        self.assertEqual(
            app.session_state["transcript_sentences"][0]["text"],
            "Replacement caption.",
        )
        self.assertEqual(
            app.session_state["original_transcript_sentences"][0]["text"],
            "Original words.",
        )
        self.assertIsNone(app.session_state["clip_start"])
        self.assertFalse(app.exception)

    def test_clip_editor_replaces_only_targeted_caption_and_keeps_other_lines(self):
        page = Path(__file__).resolve().parents[1] / "pages" / "04_Clip_Editor.py"
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            source.write_bytes(b"placeholder")
            app = AppTest.from_file(str(page), default_timeout=30)
            app.session_state["source_video"] = str(source)
            app.session_state["transcript_sentences"] = [
                {"start": 1.0, "end": 2.0, "text": "First sentence."},
                {"start": 2.0, "end": 3.0, "text": "Second sentence."},
                {"start": 3.0, "end": 4.0, "text": "Third sentence."},
            ]
            app.run()

            self.assertEqual(
                app.multiselect[0].value,
                list(app.multiselect[0].options),
            )
            app.multiselect[1].select(app.multiselect[1].options[1]).run()
            app.text_area[0].set_value("Replacement words").run()
            next(
                button for button in app.button
                if button.label == "Apply selection and caption"
            ).click().run()

        self.assertEqual(app.session_state["clip_start"], 1.0)
        self.assertEqual(app.session_state["clip_end"], 4.0)
        self.assertEqual(
            app.session_state["clip_text"],
            "First sentence. Replacement words Third sentence.",
        )
        self.assertEqual(
            app.session_state["clip_subtitles"],
            [
                {"start": 0.0, "end": 1.0, "text": "First sentence."},
                {"start": 1.0, "end": 2.0, "text": "Replacement words"},
                {"start": 2.0, "end": 3.0, "text": "Third sentence."},
            ],
        )
        self.assertFalse(app.exception)

    def test_empty_transcript_shows_no_speech_message_not_success(self):
        page = Path(__file__).resolve().parents[1] / "pages" / "03_Transcription_Studio.py"
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "silent.mp4"
            source.write_bytes(b"placeholder")
            app = AppTest.from_file(str(page), default_timeout=30)
            app.session_state["source_video"] = str(source)
            app.run()
            transcribe_button = next(
                button for button in app.button if button.label == "Transcribe video"
            )
            with patch("clipgenius.ui.transcribe_video", return_value=[]):
                transcribe_button.click().run()

        self.assertTrue(
            any("No speech was detected" in warning.value for warning in app.warning)
        )
        self.assertFalse(
            any("Transcribed 0" in item.value for item in app.success)
        )
        self.assertFalse(app.exception)


class ExportStudioUiTests(unittest.TestCase):
    def test_export_shows_both_caption_versions_and_renders_clean_video(self):
        page = Path(__file__).resolve().parents[1] / "pages" / "05_Export_Studio.py"
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            source.write_bytes(b"placeholder")
            app = AppTest.from_file(str(page), default_timeout=30)
            app.session_state["source_video"] = str(source)
            app.session_state["clip_start"] = 1.0
            app.session_state["clip_end"] = 4.0
            app.session_state["original_transcript_sentences"] = [
                {"start": 1.0, "end": 2.0, "text": "Original first."},
                {"start": 2.0, "end": 3.0, "text": "Original second."},
                {"start": 3.0, "end": 4.0, "text": "Original third."},
            ]
            app.session_state["transcript_sentences"] = [
                {"start": 1.0, "end": 2.0, "text": "Edited first."},
                {"start": 2.0, "end": 3.0, "text": "Replacement caption."},
                {"start": 3.0, "end": 4.0, "text": "Edited third."},
            ]
            app.session_state["clip_subtitles"] = [
                {"start": 0.0, "end": 1.0, "text": "Edited first."},
                {"start": 1.0, "end": 2.0, "text": "Replacement caption."},
                {"start": 2.0, "end": 3.0, "text": "Edited third."},
            ]
            app.session_state["clip_text"] = (
                "Edited first. Replacement caption. Edited third."
            )
            app.run()

            captions = {area.label: area.value for area in app.text_area}
            original_captions = captions["Original captions"]
            replacement_captions = captions["Replacement captions"]
            self.assertEqual(len(original_captions.splitlines()), 3)
            self.assertEqual(len(replacement_captions.splitlines()), 3)
            self.assertIn("Original first.", original_captions)
            self.assertIn("Original second.", original_captions)
            self.assertIn("Original third.", original_captions)
            self.assertIn("Edited first.", replacement_captions)
            self.assertIn("Replacement caption.", replacement_captions)
            self.assertIn("Edited third.", replacement_captions)
            self.assertTrue(any(text.value == "Video" for text in app.subheader))

            def fake_render(_source, _start, _end, subtitle_entries, output, **kwargs):
                Path(output).write_bytes(b"rendered clean video")
                return Path(output)

            with (
                patch("clipgenius.ui.create_vertical_clip", side_effect=fake_render) as render,
                patch("clipgenius.ui._workdir", return_value=Path(folder)),
            ):
                next(
                    button for button in app.button
                    if button.label == "Render clean vertical MP4"
                ).click().run()

        self.assertEqual(render.call_args.args[3], [])
        self.assertFalse(render.call_args.kwargs["burn_subtitles"])
        self.assertEqual(app.session_state["clip_path"], str(Path(folder) / "clipgenius_vertical.mp4"))
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
