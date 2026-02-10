"""Transcription using Whisper API or local whisper."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TranscriptSegment:
    """A segment of transcribed audio with timing information."""
    text: str
    start: float
    end: float


def transcribe_api(audio_path: Path) -> list[TranscriptSegment]:
    """
    Transcribe audio using OpenAI's Whisper API.

    Args:
        audio_path: Path to audio file (WAV format)

    Returns:
        List of TranscriptSegment with word-level timestamps
    """
    from openai import OpenAI

    client = OpenAI()

    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json",
            timestamp_granularities=["word"]
        )

    segments = []

    # Extract word-level timestamps
    if hasattr(response, 'words') and response.words:
        for word in response.words:
            segments.append(TranscriptSegment(
                text=word.word,
                start=word.start,
                end=word.end
            ))
    elif hasattr(response, 'segments') and response.segments:
        # Fall back to segment-level if word-level not available
        for seg in response.segments:
            segments.append(TranscriptSegment(
                text=seg.text.strip(),
                start=seg.start,
                end=seg.end
            ))

    return segments


def transcribe_local(audio_path: Path, model_name: str = "base") -> list[TranscriptSegment]:
    """
    Transcribe audio using local Whisper model.

    Args:
        audio_path: Path to audio file
        model_name: Whisper model size (tiny, base, small, medium, large)

    Returns:
        List of TranscriptSegment with word-level timestamps
    """
    import whisper

    model = whisper.load_model(model_name)
    result = model.transcribe(
        str(audio_path),
        word_timestamps=True
    )

    segments = []

    for segment in result["segments"]:
        if "words" in segment:
            for word in segment["words"]:
                segments.append(TranscriptSegment(
                    text=word["word"].strip(),
                    start=word["start"],
                    end=word["end"]
                ))
        else:
            # Fall back to segment level
            segments.append(TranscriptSegment(
                text=segment["text"].strip(),
                start=segment["start"],
                end=segment["end"]
            ))

    return segments


def transcribe(
    audio_path: Path,
    mode: str = "api",
    model_name: str = "base"
) -> list[TranscriptSegment]:
    """
    Transcribe audio file using specified mode.

    Args:
        audio_path: Path to audio file
        mode: "api" for OpenAI API, "local" for local whisper
        model_name: Model name for local mode

    Returns:
        List of TranscriptSegment with timestamps
    """
    if mode == "api":
        return transcribe_api(audio_path)
    elif mode == "local":
        return transcribe_local(audio_path, model_name)
    else:
        raise ValueError(f"Unknown whisper mode: {mode}. Use 'api' or 'local'")
