"""LLM-based take analysis using OpenAI GPT."""

import json
from dataclasses import dataclass
from enum import Enum

from openai import OpenAI


class TakeQuality(Enum):
    """Quality rating for a take."""
    GOOD = "good"
    BAD = "bad"
    NEUTRAL = "neutral"


@dataclass
class AnalyzedTake:
    """A take with quality analysis."""
    text: str
    start: float
    end: float
    quality: TakeQuality
    reason: str  # Why this quality was assigned


def resegment_long_phrases(
    phrases: list,
    segments: list,
    duration_threshold: float = 6.0,
    model: str = "gpt-4o-mini"
) -> list:
    """
    Find suspiciously long phrases that likely contain multiple takes
    merged together, and use GPT to split them.

    Only phrases exceeding duration_threshold are sent to the LLM.
    The word-level timestamps for those phrases are included so GPT
    can determine where to split.

    Args:
        phrases: List of Phrase objects from detect_phrases()
        segments: List of TranscriptSegment objects (word-level)
        duration_threshold: Phrases longer than this (seconds) get checked
        model: OpenAI model to use

    Returns:
        Updated list of Phrase objects (same as input if nothing was split)
    """
    from .segment import Phrase

    # Find suspicious phrases
    suspicious = []
    for i, phrase in enumerate(phrases):
        if (phrase.end - phrase.start) > duration_threshold:
            suspicious.append(i)

    if not suspicious:
        return phrases

    # Collect word-level segments for each suspicious phrase
    phrase_word_data = {}
    for idx in suspicious:
        phrase = phrases[idx]
        words = []
        for seg in segments:
            # Include words that overlap with this phrase's time range
            if seg.end > phrase.start - 0.05 and seg.start < phrase.end + 0.05:
                words.append({
                    "word": seg.text,
                    "start": seg.start,
                    "end": seg.end
                })
        if len(words) >= 4:  # Need at least a few words to consider splitting
            phrase_word_data[idx] = {
                "phrase_index": idx,
                "text": phrase.text,
                "start": phrase.start,
                "end": phrase.end,
                "duration": round(phrase.end - phrase.start, 2),
                "words": words
            }

    if not phrase_word_data:
        return phrases

    client = OpenAI()

    prompt = f"""You are analyzing a recording session where someone does multiple takes of phrases/sentences.

Some detected phrases are suspiciously long and may actually contain TWO OR MORE separate takes merged together. Your job is to determine if each phrase below should be SPLIT into multiple takes, and if so, WHERE to split.

IMPORTANT — FUZZY MATCHING:
The speaker may say slightly different versions of the same sentence across takes. These are STILL separate takes and should be split. Examples of variations that are the SAME take attempt:
- "That's why React is the best" vs "That is why React is the best"
- "We need to focus on growth" vs "We need to be focusing on growth"
- "I think this is really important" vs "I think this is important"

HOW TO DETECT MULTIPLE TAKES:
- Look for repeated/similar content within one phrase — the speaker says roughly the same thing twice
- Look for false starts followed by a restart
- Look for a complete thought followed by the same thought rephrased
- A phrase with only ONE take (even if long) should NOT be split

For each phrase below, return either:
- "keep" — if it's a single take (don't split)
- A list of split points — word indices where new takes begin

{json.dumps(list(phrase_word_data.values()), indent=2)}

Return a JSON object mapping phrase_index to the result:
{{
  "results": [
    {{
      "phrase_index": 0,
      "action": "keep"
    }},
    {{
      "phrase_index": 1,
      "action": "split",
      "split_after_word_indices": [5]
    }}
  ]
}}

"split_after_word_indices" contains the 0-based indices of the LAST word in each take BEFORE the split point. For example, if words 0-5 are take 1 and words 6-11 are take 2, use [5].
Multiple splits are allowed: [3, 7] means words 0-3, 4-7, 8-end.

Return ONLY the JSON object, no other text."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that analyzes recording takes. Always respond with valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        response_format={"type": "json_object"}
    )

    try:
        content = response.choices[0].message.content
        result = json.loads(content)

        # Extract results list
        results = result.get("results", [])
        if isinstance(result, list):
            results = result

        # Build a map of phrase_index -> split instructions
        split_map = {}
        for r in results:
            pidx = r.get("phrase_index")
            if pidx is not None and r.get("action") == "split":
                indices = r.get("split_after_word_indices", [])
                if indices:
                    split_map[pidx] = indices

        if not split_map:
            return phrases

        # Rebuild phrase list with splits applied
        new_phrases = []
        for i, phrase in enumerate(phrases):
            if i not in split_map:
                new_phrases.append(phrase)
                continue

            # Get the words for this phrase
            words = phrase_word_data[i]["words"]
            split_indices = sorted(split_map[i])

            # Create sub-phrases from split points
            boundaries = [-1] + split_indices + [len(words) - 1]
            for j in range(len(boundaries) - 1):
                start_word_idx = boundaries[j] + 1
                end_word_idx = boundaries[j + 1]

                if start_word_idx > end_word_idx or start_word_idx >= len(words):
                    continue

                sub_words = words[start_word_idx:end_word_idx + 1]
                if not sub_words:
                    continue

                sub_text = " ".join(w["word"] for w in sub_words)
                sub_start = sub_words[0]["start"]
                sub_end = sub_words[-1]["end"]

                new_phrases.append(Phrase(
                    text=sub_text,
                    start=sub_start,
                    end=sub_end
                ))

        # Sort by start time (splits may have shifted order within a phrase group)
        new_phrases.sort(key=lambda p: p.start)
        return new_phrases

    except (json.JSONDecodeError, KeyError, TypeError):
        # If parsing fails, return original phrases unchanged
        return phrases


def analyze_takes(
    full_transcript: str,
    phrases: list,
    model: str = "gpt-4o-mini",
    segments: list = None
) -> list[AnalyzedTake]:
    """
    Analyze takes using GPT to determine quality.

    Args:
        full_transcript: The complete transcript text
        phrases: List of Phrase objects with text, start, end times
        model: OpenAI model to use for analysis
        segments: Unused, kept for backward compatibility

    Returns:
        List of AnalyzedTake objects with quality ratings (one per input phrase).
    """
    client = OpenAI()

    # Build the phrase list for the prompt
    phrase_list = []
    for i, phrase in enumerate(phrases):
        phrase_list.append({
            "index": i,
            "text": phrase.text,
            "start": phrase.start,
            "end": phrase.end
        })

    prompt = f"""You are analyzing a recording session where someone is doing multiple takes of phrases or sentences for a video.
Your job is to rate the quality of each detected phrase as good, bad, or neutral.

CRITICAL — META-COMMENTARY DETECTION:
Some phrases are NOT script takes — they are the speaker commenting on the previous take. You MUST detect these and handle them correctly:
- Meta-commentary phrases (e.g. "that was good", "I think that one's probably the best", "felt good in my gut", "I didn't like that one", "let me try again", "nailed it", "ugh") should ALWAYS be rated NEUTRAL — they are not usable takes themselves.
- POSITIVE meta-commentary ("that was good", "I like that one", "felt good", "that's the one", "perfect", "nailed it") means the PREVIOUS phrase should be rated GOOD.
- NEGATIVE meta-commentary ("that was bad", "I didn't like that", "let me redo that", "no", "ugh", "let me try again") means the PREVIOUS phrase should be rated BAD.
- The meta-commentary phrase itself is ALWAYS NEUTRAL regardless of whether the feedback is positive or negative.

Example:
  Phrase 5: "And that's why React is the best framework" → BAD (negative feedback follows in phrase 6)
  Phrase 6: "I don't like how I said that" → NEUTRAL (meta-commentary, not a take)
  Phrase 7: "And that's why React is the best framework" → GOOD (positive feedback follows in phrase 8)
  Phrase 8: "That was better" → NEUTRAL (meta-commentary, not a take)

IMPORTANT — YOU ONLY HAVE TEXT, NOT AUDIO:
You are reading a text transcript. You CANNOT hear tone, delivery, confidence, pacing, or intonation. NEVER judge quality based on how something "sounds" — you have no audio signal. Only judge based on the textual content and context clues (meta-commentary, completeness of the sentence, etc.).

QUALITY RULES (for non-commentary phrases):
- GOOD: Followed by positive meta-commentary from the speaker
- BAD: Clearly incomplete sentence (cut off mid-thought), wrong/garbled words, or followed by negative meta-commentary
- NEUTRAL: Complete sentence with no clear signal either way

CRITICAL — REPETITION IS NOT A QUALITY SIGNAL:
The speaker intentionally records the same line many times to try different deliveries. Repeating a phrase does NOT mean any take was bad. A phrase that is repeated 5, 6, 7+ times is normal — each take should be judged on its own merits (completeness, meta-commentary), NOT on whether it was repeated.

ADDITIONAL RULES:
- "okay" or "alright" before a phrase is preparation, not quality feedback
- When in doubt, ALWAYS rate as NEUTRAL

Here is the full transcript for context:
{full_transcript}

Here are the detected phrases with timestamps:
{json.dumps(phrase_list, indent=2)}

Analyze each phrase and return a JSON array with this structure:
[
  {{
    "index": 0,
    "quality": "good" | "bad" | "neutral",
    "reason": "brief explanation"
  }},
  ...
]

Return ONLY the JSON array, no other text."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that analyzes recording takes. Always respond with valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        response_format={"type": "json_object"}
    )

    # Parse the response
    try:
        content = response.choices[0].message.content
        # Handle both direct array and wrapped object responses
        result = json.loads(content)
        if isinstance(result, dict):
            # GPT might wrap it in an object like {"takes": [...]}
            for key in result:
                if isinstance(result[key], list):
                    result = result[key]
                    break

        quality_map = {
            "good": TakeQuality.GOOD,
            "bad": TakeQuality.BAD,
            "neutral": TakeQuality.NEUTRAL
        }

        analyzed = []
        for i, phrase in enumerate(phrases):
            analysis = next(
                (a for a in result if a.get("index") == i),
                {"quality": "neutral", "reason": "No analysis available"}
            )
            quality_str = analysis.get("quality", "neutral").lower()
            quality = quality_map.get(quality_str, TakeQuality.NEUTRAL)
            analyzed.append(AnalyzedTake(
                text=phrase.text,
                start=phrase.start,
                end=phrase.end,
                quality=quality,
                reason=analysis.get("reason", "")
            ))
        return analyzed

    except (json.JSONDecodeError, KeyError, TypeError) as e:
        # If parsing fails, return all as neutral
        return [
            AnalyzedTake(
                text=phrase.text,
                start=phrase.start,
                end=phrase.end,
                quality=TakeQuality.NEUTRAL,
                reason=f"Analysis failed: {str(e)}"
            )
            for phrase in phrases
        ]


def generate_analyzed_filename(index: int, take: AnalyzedTake) -> str:
    """
    Generate a filename for an analyzed take with quality indicator.

    Args:
        index: Clip index (1-based)
        take: The analyzed take

    Returns:
        Filename like "001_good_hello_world.mp4" or "002_bad_i_messed_up.mp4"
    """
    import re

    # Sanitize text for filename
    text = take.text.lower()
    text = re.sub(r'[^a-z0-9]+', '_', text)
    text = text.strip('_')

    # Truncate if too long
    max_length = 40
    if len(text) > max_length:
        text = text[:max_length].rstrip('_')

    text = text or "untitled"

    # Add quality prefix (skip for neutral)
    if take.quality == TakeQuality.GOOD:
        return f"{index:03d}_good_{text}.mp4"
    elif take.quality == TakeQuality.BAD:
        return f"{index:03d}_bad_{text}.mp4"
    else:
        return f"{index:03d}_{text}.mp4"
