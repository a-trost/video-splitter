"""Video processing operations using ffmpeg."""

import struct
import subprocess
import shutil
from pathlib import Path


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available on the system."""
    return shutil.which("ffmpeg") is not None


def extract_audio(video_path: Path, output_path: Path) -> Path:
    """
    Extract audio from video file as MP3 for transcription.

    Args:
        video_path: Path to input video file
        output_path: Path for output MP3 file

    Returns:
        Path to the extracted audio file
    """
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vn",                    # No video
        "-acodec", "libmp3lame",  # MP3 codec
        "-ar", "16000",           # 16kHz sample rate (Whisper expects this)
        "-ac", "1",               # Mono
        "-b:a", "32k",            # 32kbps - sufficient for speech
        "-y",                     # Overwrite output
        str(output_path)
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr}")

    return output_path


def split_video(
    video_path: Path,
    output_path: Path,
    start_time: float,
    end_time: float,
    padding: float = 0.1
) -> Path:
    """
    Extract a clip from a video file.

    Args:
        video_path: Path to input video file
        output_path: Path for output clip
        start_time: Start time in seconds
        end_time: End time in seconds
        padding: Buffer to add around cuts (seconds)

    Returns:
        Path to the output clip
    """
    # Apply padding, ensuring we don't go negative
    padded_start = max(0, start_time - padding)
    padded_end = end_time + padding
    duration = padded_end - padded_start

    # Use -ss before -i for fast seeking, then re-encode for frame-accurate cuts
    # Stream copy (-c copy) causes black frames/missing video when cuts don't align with keyframes
    cmd = [
        "ffmpeg",
        "-ss", str(padded_start),     # Seek before input (fast)
        "-i", str(video_path),
        "-t", str(duration),          # Duration instead of -to (since we seeked)
        "-c:v", "libx264",            # Re-encode video for accurate cuts
        "-preset", "fast",            # Balance speed vs compression
        "-crf", "18",                 # High quality
        "-c:a", "aac",                # Re-encode audio
        "-b:a", "192k",               # Good audio quality
        "-y",
        str(output_path)
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg video split failed: {result.stderr}")

    return output_path


def concatenate_clips(clip_paths: list[Path], output_path: Path) -> Path:
    """
    Concatenate multiple video clips into a single video using FFmpeg concat demuxer.

    All clips must have identical encoding parameters (codec, resolution, etc.),
    which is guaranteed when they come from the same split_video() call.

    Args:
        clip_paths: Ordered list of clip file paths to concatenate
        output_path: Path for the assembled output video

    Returns:
        Path to the assembled video file
    """
    if not clip_paths:
        raise ValueError("No clips to concatenate")

    # Write concat list file next to the output
    list_file = output_path.parent / f'.concat_list_{output_path.stem}.txt'
    try:
        with open(list_file, 'w') as f:
            for clip in clip_paths:
                # Use absolute paths and escape single quotes for FFmpeg
                safe_path = str(clip.resolve()).replace("'", "'\\''")
                f.write(f"file '{safe_path}'\n")

        cmd = [
            "ffmpeg",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            "-y",
            str(output_path)
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {result.stderr}")

        return output_path
    finally:
        if list_file.exists():
            list_file.unlink()


def generate_waveform_peaks(audio_path: Path, peaks_per_second: int = 100) -> dict:
    """
    Generate waveform peak data from an audio file.

    Decodes audio to raw 16-bit PCM via ffmpeg, then computes peak amplitudes
    at the given resolution.

    Args:
        audio_path: Path to audio file (MP3, 16kHz mono expected)
        peaks_per_second: Number of peak samples per second of audio

    Returns:
        Dict with 'peaks' (list of 0.0-1.0 floats), 'peaks_per_second', 'duration'
    """
    sample_rate = 16000
    samples_per_peak = sample_rate // peaks_per_second  # 160 for 100 pps

    cmd = [
        "ffmpeg",
        "-i", str(audio_path),
        "-f", "s16le",   # Raw 16-bit signed little-endian
        "-ac", "1",      # Mono
        "-ar", str(sample_rate),
        "-v", "quiet",
        "pipe:1"
    ]

    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg waveform decode failed: {proc.stderr.decode()}")

    raw = proc.stdout
    num_samples = len(raw) // 2  # 2 bytes per 16-bit sample
    duration = num_samples / sample_rate

    peaks = []
    offset = 0
    while offset + samples_per_peak * 2 <= len(raw):
        chunk = raw[offset:offset + samples_per_peak * 2]
        samples = struct.unpack(f'<{samples_per_peak}h', chunk)
        peak = max(abs(s) for s in samples)
        peaks.append(peak)
        offset += samples_per_peak * 2

    # Handle remaining samples
    remaining = (len(raw) - offset) // 2
    if remaining > 0:
        chunk = raw[offset:offset + remaining * 2]
        samples = struct.unpack(f'<{remaining}h', chunk)
        peak = max(abs(s) for s in samples)
        peaks.append(peak)

    # Normalize to 0.0-1.0
    max_peak = max(peaks) if peaks else 1
    if max_peak > 0:
        peaks = [round(p / max_peak, 3) for p in peaks]

    return {
        'peaks': peaks,
        'peaks_per_second': peaks_per_second,
        'duration': round(duration, 3),
    }


def get_video_duration(video_path: Path) -> float:
    """
    Get the duration of a video file in seconds.

    Args:
        video_path: Path to video file

    Returns:
        Duration in seconds
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    return float(result.stdout.strip())
