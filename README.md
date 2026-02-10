# Take Splitter

A video processing tool that automatically splits recordings into individual phrase/take attempts. Built for content creators who record multiple takes of the same line — common in dubbing, podcasting, voice-over work, YouTube production, and practice sessions.

Upload a video, and Take Splitter will transcribe it, detect where each take starts and stops, optionally rate take quality with GPT, and let you curate your best clips in a visual review UI before exporting.

## Features

### Automatic Phrase Detection
Extracts audio from your video, transcribes it with OpenAI Whisper (word-level timestamps), and groups words into phrases based on silence gaps. Configurable silence threshold and minimum phrase duration let you tune detection for your recording style.

### AI-Powered Take Analysis
When enabled, GPT analyzes your transcript to rate each take:

- **Good** — Speaker gives positive self-feedback afterward ("that was good", "nailed it")
- **Bad** — Incomplete sentence, garbled words, or negative self-feedback ("let me try again")
- **Neutral** — No clear signal either way

Meta-commentary phrases (the speaker reacting to their own take) are detected and marked neutral automatically — they won't pollute your clip list.

### Two-Stack Curation UI
After analysis, a review interface presents all detected clips in two side-by-side columns:

- **All Clips** (left) — Every detected take starts here
- **Approved** (right) — Move your best takes here for export

Each clip card shows:
- Transcript text and quality badge (good/bad/neutral)
- Audio waveform visualization with draggable start/end handles (triangle markers) for fine-tuning clip boundaries
- Play button to preview the clip inline

### Clip Editing Tools
- **Split** — Toggle split mode on a stack to see word-level tokens on each clip. Click between any two words to split a clip into two at that boundary.
- **Merge** — Toggle merge mode to see merge affordances between adjacent clips. Click to combine two clips into one.
- **Drag-and-drop reordering** — Rearrange clips in the Approved stack by dragging them to a new position.
- **Trim handles** — Drag the triangle handles on any clip's waveform to adjust its start/end time.

### Play All Preview
Click "Play All" on the Approved stack to preview your curated clips back-to-back with seamless transitions and an animated playhead.

### Export
"Export Stack" saves all clips in the Approved stack as individual video files to an output folder. A toast notification shows the full output path with an "Open Folder" button to jump straight to your files in Finder/Explorer.

### Session Persistence
Your work is saved automatically. Reload the page or close your browser — when you come back, your clip adjustments, stack assignments, and ordering are restored exactly where you left off. Stale sessions are cleaned up after 24 hours.

### CLI
A command-line interface provides the same processing pipeline without the visual review step. Useful for batch processing or scripting.

## Prerequisites

- **Python 3.10+**
- **FFmpeg** — Required for all video/audio processing
  ```bash
  # macOS
  brew install ffmpeg

  # Ubuntu/Debian
  sudo apt install ffmpeg

  # Windows (via Chocolatey)
  choco install ffmpeg
  ```
- **OpenAI API key** — Required for Whisper API transcription and GPT take analysis

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/find-best-takes.git
cd find-best-takes
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For local Whisper transcription (runs on your machine instead of calling the API):
```bash
pip install openai-whisper
```

### 4. Set up your API key

Create a `.env` file in the project root (or export the variable in your shell):

```bash
# .env
OPENAI_API_KEY=sk-your-api-key-here
```

Or export directly:

```bash
export OPENAI_API_KEY=sk-your-api-key-here
```

You can get an API key from [platform.openai.com/api-keys](https://platform.openai.com/api-keys).

> **Note:** The `.env` file is not auto-loaded by the app. Either export the variable in your shell before running, or use a tool like `python-dotenv` if you prefer file-based configuration.

### 5. Verify FFmpeg is installed

```bash
ffmpeg -version
```

## Usage

### Web GUI (Recommended)

```bash
source venv/bin/activate
python3 app.py
```

Open **http://localhost:5001** in your browser. Then:

1. Drag and drop a video file (or click to browse)
2. Adjust settings — silence threshold, Whisper mode, GPT analysis toggle
3. Click **Process** and wait for transcription + analysis
4. Review detected clips in the two-stack curation UI
5. Move your best takes to the Approved stack, trim/split/merge as needed
6. Click **Export Stack** to save your curated clips

### Command Line

```bash
source venv/bin/activate

# Basic — split by silence, no quality analysis
python3 -m take_splitter input_video.mp4

# With GPT take analysis
python3 -m take_splitter input_video.mp4 --analyze

# Full options
python3 -m take_splitter input_video.mp4 \
  --output-dir ./my_clips \
  --silence-threshold 1.2 \
  --min-phrase-duration 0.5 \
  --padding 0.1 \
  --whisper-mode api \
  --analyze \
  --gpt-model gpt-4o-mini \
  --verbose
```

### As an Installed Package

```bash
pip install -e .
take-splitter input_video.mp4 --analyze
```

## Configuration

| Option | Default | Description |
|---|---|---|
| `--silence-threshold` / `-s` | `1.5` | Seconds of silence that indicate a new phrase |
| `--min-phrase-duration` / `-m` | `0.5` | Minimum clip duration in seconds |
| `--padding` / `-p` | `0.1` | Buffer added before/after each cut (seconds) |
| `--whisper-mode` / `-w` | `api` | `api` (OpenAI cloud) or `local` (on-device Whisper) |
| `--whisper-model` | `base` | Local Whisper model size: `tiny`, `base`, `small`, `medium`, `large` |
| `--output-dir` / `-o` | `./clips` | Output directory for exported clips |
| `--analyze` | off | Enable GPT-based take quality analysis |
| `--gpt-model` | `gpt-4o-mini` | OpenAI model used for take analysis |
| `--verbose` / `-v` | off | Print detailed progress information |

## Output

Exported clips are saved as individually numbered video files:

```
output/my_video/
├── 001_good_hello_world.mp4
├── 002_bad_hello_world.mp4
├── 003_hello_world.mp4          # neutral (no prefix)
└── manifest.json
```

The `manifest.json` contains metadata for every exported clip:

```json
{
  "source": "my_video.mp4",
  "clips": [
    {
      "file": "001_good_hello_world.mp4",
      "start": 0.5,
      "end": 2.3,
      "text": "hello world",
      "quality": "good",
      "quality_reason": "Speaker said 'that was perfect' afterward"
    },
    {
      "file": "002_bad_hello_world.mp4",
      "start": 4.1,
      "end": 5.8,
      "text": "hello worl-",
      "quality": "bad",
      "quality_reason": "Incomplete phrase, speaker restarted immediately"
    }
  ]
}
```

## How It Works

The processing pipeline has five steps, shared by both the web UI and CLI:

1. **Audio extraction** — FFmpeg extracts mono 16kHz MP3 from the video (what Whisper expects)
2. **Transcription** — OpenAI Whisper API (or local model) produces word-level timestamps
3. **Phrase detection** — Words are grouped into phrases based on silence gaps between them. Phrases exceeding a max duration are recursively split at their largest internal gap to separate back-to-back takes.
4. **Take analysis** *(optional)* — GPT receives the full transcript and phrase list, then rates each take as good/bad/neutral based on textual context clues (meta-commentary detection, sentence completeness). Long phrases that may contain merged takes are re-segmented by GPT using word timestamps.
5. **Video splitting** — FFmpeg re-encodes each phrase as a separate clip using `libx264`/`aac` for frame-accurate cuts (stream copy would cause black frames at non-keyframe boundaries)

## Project Structure

```
find-best-takes/
├── app.py                  # Flask web GUI (all HTML/CSS/JS inline)
├── requirements.txt        # Python dependencies
├── setup.py                # Package configuration
├── take_splitter/
│   ├── __init__.py
│   ├── __main__.py         # python -m take_splitter entry point
│   ├── cli.py              # Command-line interface
│   ├── video.py            # FFmpeg operations (extract, split, waveform)
│   ├── transcribe.py       # Whisper transcription (API & local)
│   ├── segment.py          # Silence-based phrase detection
│   └── analyze.py          # GPT take quality analysis
├── sessions/               # Web UI session persistence (auto-created)
└── output/                 # Default export directory (auto-created)
```

## Troubleshooting

**"ffmpeg not found"**
Make sure FFmpeg is installed and on your PATH. Run `ffmpeg -version` to verify.

**"OPENAI_API_KEY not set" or authentication errors**
Export your API key before running: `export OPENAI_API_KEY=sk-...`

**Port 5000 already in use (macOS)**
The app runs on port 5001 by default to avoid conflicts with macOS AirPlay Receiver which occupies port 5000.

**Local Whisper mode fails**
Install the local Whisper package: `pip install openai-whisper`. The `base` model is a good starting point — larger models are more accurate but slower and require more RAM/VRAM.

**Clips have black frames at the start**
This shouldn't happen with the current setup (clips are re-encoded, not stream-copied). If you see this, file an issue.

## License

MIT
