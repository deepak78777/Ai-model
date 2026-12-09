# ClipGenius AI

ClipGenius is a Streamlit app for educational topic discovery and vertical clip creation.
It can process public-domain and supported Creative Commons videos from Wikimedia
Commons, or videos you upload and are authorized to edit. YouTube search results can
be played in-app but are not downloaded.

## What it does

- Generates 100 educational topic ideas with Gemini when requested.
- Searches YouTube's Data API for educational videos and ranks live results with a
  transparent heuristic based on popularity, engagement, and recency.
- Shows every live YouTube result with its own play action and embeds the chosen result
  inside the Video Explorer page.
- Searches Wikimedia Commons for reusable public-domain / CC BY / CC BY-SA video files,
  verifies the license metadata, previews them, and downloads them directly for processing.
- Uploads local MP4, MOV, MKV, WEBM, or M4V files (maximum 500 MB).
- Transcribes uploaded media with CPU-friendly Faster-Whisper and displays editable
  text alongside timestamped sentences.
- Finds the corresponding spoken sentence for a selection or close custom phrase.
- Uses FFmpeg to trim and crop a clean 9:16 MP4; Export Studio compares the video,
  original captions, and replacement captions side by side without burning captions
  into the video.
- Generates titles and descriptions with Gemini.
- Shows clear setup/API errors instead of substituting hardcoded topic, video, or
  metadata examples when a service is unavailable.

## Project layout

```text
.
├── app.py
├── clipgenius/
│   ├── clip_builder.py
│   ├── config.py
│   ├── licensed_media.py
│   ├── metadata.py
│   ├── topics.py
│   ├── transcription.py
│   ├── ui.py
│   └── youtube.py
├── pages/
├── tests/
├── .streamlit/config.toml
├── .env.example
├── packages.txt
└── requirements.txt
```

## Requirements

- Python 3.12 (tested; Faster-Whisper's native runtime dependencies may not yet
  provide wheels for every newer Python version).
- FFmpeg installed and discoverable on `PATH`.
- Internet access for optional Gemini/YouTube APIs and the first Faster-Whisper model
  download.
- For Streamlit Community Cloud, note the resource limitations below.

## Run locally (Windows PowerShell)

From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `py -3.12` is unavailable, install Python 3.12 first. On Windows, install an
FFmpeg build and add its `bin` folder to PATH. Confirm setup:

```powershell
ffmpeg -version
python --version
```

Alternatively, set `FFMPEG_PATH` to the full executable path in your environment.
Copy `.env.example` to `.env` and add keys if desired (see API configuration below).
Then start the app:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

### Run the tests

```powershell
python -m unittest discover -s tests -v
```

The unit tests cover live API result handling, per-result YouTube playback controls,
editable transcript and replacement-caption behavior, topic-count validation, sentence
timing and matching, subtitle timing, upload validation, SRT formatting, and the
trend-score helper. Rendering a real video additionally requires FFmpeg and an
authorized sample video.

## API configuration

The app reads API keys from environment variables / `.env`, or from Streamlit secrets.
Gemini and YouTube discovery require their respective keys. Commons search and local
video processing do not require these API keys.

### Gemini (optional)

1. Create a key in Google AI Studio and check the current Gemini API free-tier terms
   and model availability for your account.
2. Set `GEMINI_API_KEY` in `.env`, the process environment, or Streamlit secrets.
3. Use **Topic Generator** for fresh topic ideas; **Export Studio** can also use Gemini
   for optional title and description suggestions.

If Gemini is unset or unavailable, the app displays an actionable error instead of
showing generated-looking sample content. Errors are logged without logging the key.
Topic generation retries temporary Gemini 503 overload responses up to three times
with a short backoff; if the service remains unavailable, wait briefly and try again.

### YouTube Data API (optional)

1. Create or select a project in Google Cloud Console.
2. Enable **YouTube Data API v3** and create an API key.
3. Restrict the key to the YouTube Data API and set suitable application restrictions.
4. Set `YOUTUBE_API_KEY` in `.env`, the process environment, or Streamlit secrets.

YouTube API quota applies. Live results use a search request and a details request.
If the key is missing, invalid, restricted, or over quota, the app displays the API
error rather than sample cards. Live videos can be played in the app's embedded player;
they are **not** downloaded or made available for MP4 clip processing. A Data API key
does not grant download, transcript, or editing permission.

For HTTP 403 errors, confirm **YouTube Data API v3** is enabled in the same Google
Cloud project that owns the key. Since ClipGenius calls the API from Python on the
server, browser-referrer application restrictions are not suitable for local/server
calls; use an appropriate server IP restriction or temporarily remove application
restrictions while testing. Restrict the key by API to YouTube Data API v3.

### Reusable video sources (no upload required)

The Video Explorer also searches Wikimedia Commons without an API key. It uses
Commons' file metadata to find video files labelled **Public domain**, **CC0**,
**CC BY**, or **CC BY-SA**, filters out unsupported licenses and files over 250 MB,
and shows the file's source page and license. If an exact topic returns no videos,
ClipGenius accepts close spelling corrections and tries a few shorter keyword searches
for long topics. Select **Use this licensed video** to download it for Faster-Whisper
transcription and clip rendering. The Export Studio provides a source-attribution text
file; retain it and comply with the applicable license, including ShareAlike terms
where required.

The app only downloads direct files hosted on `upload.wikimedia.org`; it does not
download YouTube videos or accept arbitrary media URLs. Search can return no results
for some topics. You can still process your own authorized video using the optional
uploader. Wikimedia may temporarily rate-limit downloads; the app displays the
requested retry delay when that happens. Wait before retrying or choose another result.
Video downloads show progress and resume from a partial file after a connection timeout.
For a quick, small test source, search **Jezero Crater Formation asteroid impact**
(about one minute and 11 MB).
If Wikimedia's media server itself times out, retry later or use an authorized local
video; API keys cannot resolve a network/CDN timeout.

### Streamlit secrets

For local use, `.env` is convenient. Alternatively create
`.streamlit/secrets.toml` (ignored by Git):

```toml
GEMINI_API_KEY = "your-key"
YOUTUBE_API_KEY = "your-key"
```

Never commit `.env`, `secrets.toml`, or API credentials. `.env.example` contains only
empty placeholders.

## Transcription and clip creation

1. Open **Video Explorer** and search for YouTube videos to play in the embedded player.
2. On the same page, search the reusable video library. Preview a Commons result and
   choose **Use this licensed video**, or optionally upload a video you own or have
   permission to edit.
   Check its duration first when Wikimedia responds. If the check fails, acknowledge
   the unverified length to continue; the download remains limited to 250 MB. For a
   quick first test, select a video around one minute long.
3. Keep **Quick preview — first 15 seconds** selected and use the `tiny` model, then
   click **Transcribe video**. The app extracts just 15 seconds of audio and caches the
   model between runs. With weights already downloaded, the development PC took about
   8 seconds on the first preview run and 3 seconds on the next. Actual time varies by
   computer; the initial model download can take longer. Choose **Full video** when you need
   a complete transcript; long videos take longer to process.
4. In **Video Explorer**, use **Play this video** on any result to open its embedded
   YouTube player; playback remains in YouTube and does not make the video editable.
5. Review the source video and timestamped transcript side by side in **Transcription Studio**.
   Edit any sentence's **Caption text** directly; those edits update subtitles only and
   keep the original speech/audio unchanged.
6. In **Clip Editor**, select one or more spoken sentences, or enter a phrase that
   closely matches the spoken transcript. The match maps to the closest spoken
   sentence; invented text cannot be cut from source audio. Optionally enter replacement
   subtitle text to replace the captions for the selected clip while keeping its source
   audio.
7. In **Export Studio**, compare the clean video, original captions, and replacement
   captions side by side. Optionally generate metadata and add a subtle fade, then render
   and download the clean vertical MP4. Captions are not burned into the video.
8. Use **Clear session media and reset** when finished to remove this session's
   temporary source and render files.

The YouTube embedded player may show captions using its own CC control when available.
The editable Faster-Whisper transcript and downloadable MP4 are made from the chosen
Commons-licensed video or authorized local upload, not from arbitrary YouTube results.

Whisper sentence boundaries inside a model segment receive proportional timestamps,
so those intra-segment boundaries are approximate. Subtitles are made from the
transcribed speech or your replacement caption; neither editing transcript text nor
replacing a caption alters source audio.

If transcription raises `TypeError: open() got an unexpected keyword argument
'metadata_errors'`, update the environment from the project directory and restart
Streamlit. The requirements pin PyAV to the API version Faster-Whisper expects:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## GitHub upload

Review the changed files and confirm no credentials or private videos are staged:

```powershell
git status --short
git diff --check
git add app.py clipgenius pages tests requirements.txt packages.txt runtime.txt .streamlit/config.toml .env.example .gitignore README.md
git diff --cached --stat
git commit -m "Build ClipGenius AI video curator"
```

If this local repository does not already have the intended GitHub remote, create an
empty repository on GitHub (do not initialize it with another README), then connect
and push it:

```powershell
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin HEAD
```

If `origin` is already configured, verify it with `git remote -v` and push the current
branch using `git push -u origin HEAD`. Never push `.env`, `secrets.toml`, uploads, or
generated videos.

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository accessible to your Streamlit account.
2. In Streamlit Community Cloud, create an app from that repository and select
   `app.py` as the entry point.
3. Add `GEMINI_API_KEY` and/or `YOUTUBE_API_KEY` under the app's **Settings → Secrets**
   in TOML format:

   ```toml
   GEMINI_API_KEY = "your-key"
   YOUTUBE_API_KEY = "your-key"
   ```

4. Deploy. `requirements.txt` installs Python dependencies and `packages.txt`
   requests the system FFmpeg package.
5. Smoke-test topic generation and YouTube search with/without keys, then try a small,
   authorized sample video if the deployment has sufficient memory and CPU.

Cloud instances are resource-limited and ephemeral. Faster-Whisper downloads model
weights at first use, CPU transcription can be slow, and large uploads may exceed
available memory or request limits. Start with a short, small video and the `tiny`
or `base` model. For reliable production media processing, use a dedicated worker and
object storage rather than relying on a free Streamlit instance.

## Known MVP limitations

- Gemini topic suggestions are model-generated, not a guarantee of real-time trend
  analysis or independently verified trends.
- YouTube ranking uses public search results and view/like counts plus publish
  recency; it is a lightweight heuristic, not a personalized trend prediction.
- YouTube content is not downloaded or processed by this app. Use a reusable Commons
  source or an authorized local upload for transcription and clipping.
- Custom phrase matching is approximate and clips a matched transcript sentence.
- Whisper's sentence timestamp splitting is approximate; review the transcript before
  export. Burned subtitles use FFmpeg's `subtitles` filter (provided by standard
  FFmpeg builds with libass enabled).
- Session media is temporary and can be cleared in the app. A disconnected browser
  session may leave files in the server's temporary directory until the host cleans
  them up.
- This is an MVP, not a rights-management or copyright-clearance system.
