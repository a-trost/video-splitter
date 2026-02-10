"""Silence detection and phrase grouping."""

import re
from dataclasses import dataclass

from .transcribe import TranscriptSegment


@dataclass
class Phrase:
    """A phrase (one or more words) representing a single take attempt."""
    text: str
    start: float
    end: float


def detect_phrases(
    segments: list[TranscriptSegment],
    silence_threshold: float = 1.5,
    min_phrase_duration: float = 0.5,
    max_phrase_duration: float = 10.0
) -> list[Phrase]:
    """
    Group transcript segments into phrases based on silence gaps.

    After initial grouping, any phrase exceeding max_phrase_duration is
    recursively split at its largest internal gap. This prevents back-to-back
    takes (e.g. someone repeating the same sentence with only a short pause)
    from being merged into a single phrase.

    Args:
        segments: List of transcript segments with timestamps
        silence_threshold: Gap in seconds that indicates a new phrase
        min_phrase_duration: Minimum duration for a phrase to be included
        max_phrase_duration: Max duration before a phrase is force-split at
                            its largest internal gap (0 to disable)

    Returns:
        List of Phrase objects representing distinct takes
    """
    if not segments:
        return []

    # First pass: group segments by silence_threshold
    groups = [[segments[0]]]

    for i in range(1, len(segments)):
        gap = segments[i].start - groups[-1][-1].end
        if gap >= silence_threshold:
            groups.append([segments[i]])
        else:
            groups[-1].append(segments[i])

    # Second pass: split any group that exceeds max_phrase_duration
    if max_phrase_duration > 0:
        groups = _split_long_groups(groups, max_phrase_duration)

    # Convert groups to Phrases
    phrases = []
    for group in groups:
        start = group[0].start
        end = group[-1].end
        if end - start >= min_phrase_duration:
            text = " ".join(seg.text for seg in group)
            phrases.append(Phrase(text=text, start=start, end=end))

    return phrases


def _split_long_groups(
    groups: list[list],
    max_duration: float,
    min_split_gap: float = 0.3
) -> list[list]:
    """
    Recursively split segment groups that exceed max_duration.

    Finds the largest internal gap (between consecutive words) and splits
    there, provided the gap is at least min_split_gap seconds. Recurses
    on both halves until all groups are under the limit or unsplittable.
    """
    result = []
    for group in groups:
        duration = group[-1].end - group[0].start
        if duration <= max_duration or len(group) < 2:
            result.append(group)
            continue

        # Find the largest internal gap
        best_gap = 0.0
        best_idx = -1
        for i in range(1, len(group)):
            gap = group[i].start - group[i - 1].end
            if gap > best_gap:
                best_gap = gap
                best_idx = i

        if best_gap < min_split_gap or best_idx < 0:
            # No meaningful gap to split at — keep as-is
            result.append(group)
            continue

        # Split at best_idx and recurse on both halves
        left = group[:best_idx]
        right = group[best_idx:]
        result.extend(_split_long_groups([left], max_duration, min_split_gap))
        result.extend(_split_long_groups([right], max_duration, min_split_gap))

    return result


def sanitize_filename(text: str, max_length: int = 50) -> str:
    """
    Convert phrase text to a safe filename component.

    Args:
        text: The phrase text
        max_length: Maximum length for the filename component

    Returns:
        Sanitized string safe for use in filenames
    """
    # Convert to lowercase
    text = text.lower()

    # Replace spaces and special chars with underscores
    text = re.sub(r'[^a-z0-9]+', '_', text)

    # Remove leading/trailing underscores
    text = text.strip('_')

    # Truncate if too long
    if len(text) > max_length:
        text = text[:max_length].rstrip('_')

    return text or "untitled"


def generate_clip_filename(index: int, phrase: Phrase) -> str:
    """
    Generate a filename for a clip.

    Args:
        index: Clip index (1-based)
        phrase: The phrase for this clip

    Returns:
        Filename like "001_i_am_a_good_boy.mp4"
    """
    sanitized = sanitize_filename(phrase.text)
    return f"{index:03d}_{sanitized}.mp4"
