# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

Take Splitter is a video processing tool that splits recordings into individual phrase/take attempts. It extracts audio, transcribes with OpenAI Whisper, detects phrase boundaries via silence gaps, optionally analyzes take quality with GPT, and splits the video into numbered clips.

## Prerequisites

- Python 3.10+
- FFmpeg (`brew install ffmpeg` on macOS)
- `OPENAI_API_KEY` environment variable (for API transcription mode and take analysis)

## Commands

```bash
# Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run web GUI (Flask, http://localhost:5000)
python app.py

# Run CLI
python -m take_splitter input_video.mp4
python -m take_splitter input_video.mp4 --analyze --verbose

# Install as package (adds `take-splitter` command)
pip install -e .
```

There are no tests, linter, or type checker configured.

## Architecture

**Two entry points:**
- `app.py` — Flask web GUI with drag-and-drop upload. Uses inline HTML template (no separate templates). Processing runs in background threads with polling-based status updates (`/process` POST -> `/status/<task_id>` GET).
- `take_splitter/cli.py` — CLI via argparse. Also accessible as `python -m take_splitter` (through `__main__.py`).

Both entry points execute the same 5-step pipeline sequentially:

1. **`video.extract_audio()`** — FFmpeg extracts mono 16kHz MP3 from video
2. **`transcribe.transcribe()`** — Gets word-level timestamps via OpenAI Whisper API or local whisper model. Returns `list[TranscriptSegment]`
3. **`segment.detect_phrases()`** — Groups words into `Phrase` objects by detecting silence gaps above a threshold
4. **`analyze.analyze_takes()`** *(optional)* — Sends full transcript + phrases to GPT, returns `list[AnalyzedTake]` with good/bad/neutral quality ratings
5. **`video.split_video()`** — FFmpeg re-encodes each phrase as a separate clip (libx264/aac, not stream copy, for frame-accurate cuts)

**Key data types:**
- `TranscriptSegment(text, start, end)` — single word with timestamps
- `Phrase(text, start, end)` — grouped words representing one take
- `AnalyzedTake(text, start, end, quality, reason)` — phrase with GPT quality rating
- `TakeQuality` enum — GOOD, BAD, NEUTRAL

**Output:** Numbered clips go to `./output/<video_name>/` (web) or `./clips/` (CLI default), alongside a `manifest.json` with metadata.

## Key Details

- The web GUI stores all HTML/CSS/JS inline in `app.py` as `HTML_TEMPLATE` — there are no separate template files.
- Video splitting uses re-encoding (`-c:v libx264 -crf 18`) rather than stream copy to ensure frame-accurate cuts.
- Audio is extracted at 16kHz mono, which is what Whisper expects.
- The `analyze_takes` GPT prompt requests `json_object` response format and handles both direct arrays and wrapped object responses.
- Filename generation sanitizes phrase text and prepends quality prefix for analyzed takes (e.g., `001_good_hello_world.mp4`). Neutral takes get no prefix.
