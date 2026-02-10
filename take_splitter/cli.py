"""CLI entry point for take_splitter."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .video import check_ffmpeg, extract_audio, split_video
from .transcribe import transcribe
from .segment import detect_phrases, generate_clip_filename
from .analyze import analyze_takes, generate_analyzed_filename, TakeQuality


def main():
    parser = argparse.ArgumentParser(
        description="Split video recordings into individual phrase attempts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Input video file"
    )

    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=None,
        help="Output directory for clips (default: ./clips)"
    )

    parser.add_argument(
        "--silence-threshold", "-s",
        type=float,
        default=1.5,
        help="Seconds of silence to split on"
    )

    parser.add_argument(
        "--whisper-mode", "-w",
        choices=["api", "local"],
        default="api",
        help="Whisper mode: 'api' for OpenAI API, 'local' for local model"
    )

    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model for local mode (tiny, base, small, medium, large)"
    )

    parser.add_argument(
        "--min-phrase-duration", "-m",
        type=float,
        default=0.5,
        help="Minimum phrase duration in seconds"
    )

    parser.add_argument(
        "--padding", "-p",
        type=float,
        default=0.1,
        help="Padding to add around cuts in seconds"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print verbose output"
    )

    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Use GPT to analyze take quality (good/bad/neutral)"
    )

    parser.add_argument(
        "--gpt-model",
        default="gpt-4o-mini",
        help="GPT model for take analysis (default: gpt-4o-mini)"
    )

    args = parser.parse_args()

    # Validate input file
    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    # Check ffmpeg
    if not check_ffmpeg():
        print("Error: ffmpeg not found. Please install ffmpeg.", file=sys.stderr)
        sys.exit(1)

    # Set output directory
    output_dir = args.output_dir or Path("./clips")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.verbose:
        print(f"Input: {args.input}")
        print(f"Output directory: {output_dir}")
        print(f"Silence threshold: {args.silence_threshold}s")
        print(f"Whisper mode: {args.whisper_mode}")
        print()

    # Step 1: Extract audio
    print("Extracting audio...")
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "audio.mp3"
        extract_audio(args.input, audio_path)

        if args.verbose:
            print(f"  Audio extracted to: {audio_path}")

        # Step 2: Transcribe
        print("Transcribing audio...")
        segments = transcribe(
            audio_path,
            mode=args.whisper_mode,
            model_name=args.whisper_model
        )

        if args.verbose:
            print(f"  Found {len(segments)} word segments")

    # Step 3: Detect phrases
    print("Detecting phrases...")
    phrases = detect_phrases(
        segments,
        silence_threshold=args.silence_threshold,
        min_phrase_duration=args.min_phrase_duration
    )

    if not phrases:
        print("No phrases detected. Try adjusting --silence-threshold or --min-phrase-duration")
        sys.exit(0)

    print(f"Found {len(phrases)} phrases")

    if args.verbose:
        for i, phrase in enumerate(phrases, 1):
            print(f"  {i}: [{phrase.start:.2f}s - {phrase.end:.2f}s] {phrase.text[:50]}...")

    # Step 4: Analyze takes with GPT (optional)
    analyzed_takes = None
    if args.analyze:
        print("Analyzing takes with GPT...")
        full_transcript = " ".join(seg.text for seg in segments)
        analyzed_takes = analyze_takes(
            full_transcript,
            phrases,
            model=args.gpt_model,
            segments=segments
        )
        if args.verbose:
            good_count = sum(1 for t in analyzed_takes if t.quality == TakeQuality.GOOD)
            bad_count = sum(1 for t in analyzed_takes if t.quality == TakeQuality.BAD)
            neutral_count = sum(1 for t in analyzed_takes if t.quality == TakeQuality.NEUTRAL)
            print(f"  Analysis: {good_count} good, {bad_count} bad, {neutral_count} neutral")

    # Step 5: Split video into clips
    # When analysis re-segments, use analyzed takes (may have more clips than phrases)
    if analyzed_takes:
        clip_items = analyzed_takes
    else:
        clip_items = phrases

    print(f"Splitting video into {len(clip_items)} clips...")
    manifest = {
        "source": str(args.input),
        "clips": []
    }

    for i, item in enumerate(clip_items, 1):
        if analyzed_takes:
            filename = generate_analyzed_filename(i, item)
            quality = item.quality.value
            reason = item.reason
        else:
            filename = generate_clip_filename(i, item)
            quality = None
            reason = None

        output_path = output_dir / filename

        if args.verbose:
            quality_str = f" [{quality}]" if quality else ""
            print(f"  Creating: {filename}{quality_str}")

        split_video(
            args.input,
            output_path,
            item.start,
            item.end,
            padding=args.padding
        )

        clip_info = {
            "file": filename,
            "start": item.start,
            "end": item.end,
            "text": item.text
        }
        if quality:
            clip_info["quality"] = quality
            clip_info["quality_reason"] = reason

        manifest["clips"].append(clip_info)

    # Write manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone! Created {len(clip_items)} clips in {output_dir}")
    print(f"Manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
