"""Transcript quality guard protecting downstream TextLLM from garbled or incomplete ASR."""

from __future__ import annotations

from dataclasses import dataclass
import re

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_SINGLE_WORD_ALLOWLIST = frozenset(
    {
        "hi",
        "hey",
        "hello",
        "yes",
        "yeah",
        "yep",
        "no",
        "nope",
        "stop",
        "wait",
        "cancel",
        "help",
        "what",
        "why",
        "how",
        "when",
        "where",
        "who",
        "thanks",
        "okay",
        "ok",
        "repeat",
        "start",
        "quit",
    }
)


@dataclass(frozen=True, slots=True)
class TranscriptQualityResult:
    accepted: bool
    raw_transcript: str
    normalized_transcript: str
    reason: str
    clarification_prompt: str | None = None


def evaluate_transcript_quality(
    raw_transcript: str,
    *,
    incomplete: bool = False,
) -> TranscriptQualityResult:
    """Validate an ASR final transcript before sending it to the TextLLM.

    Never rewrites words or invents missing content; either accepts the
    cleaned whitespace-normalized transcript or rejects with an explicit
    clarification prompt while preserving ``raw_transcript`` for debugging.
    """
    normalized = " ".join(raw_transcript.split()).strip()
    if not normalized:
        return TranscriptQualityResult(
            accepted=False,
            raw_transcript=raw_transcript,
            normalized_transcript="",
            reason="empty_transcript",
            clarification_prompt=None,
        )

    words = _WORD_RE.findall(normalized)
    if not words:
        return TranscriptQualityResult(
            accepted=False,
            raw_transcript=raw_transcript,
            normalized_transcript=normalized,
            reason="non_lexical_noise",
            clarification_prompt="Sorry, I didn't catch that clearly. Could you please repeat?",
        )

    alnum_count = sum(len(w) for w in words)
    if alnum_count < 2:
        return TranscriptQualityResult(
            accepted=False,
            raw_transcript=raw_transcript,
            normalized_transcript=normalized,
            reason="too_short_fragment",
            clarification_prompt="Sorry, I didn't catch that clearly. Could you please repeat?",
        )

    if len(words) == 1 and words[0].lower() not in _SINGLE_WORD_ALLOWLIST and len(words[0]) < 3:
        return TranscriptQualityResult(
            accepted=False,
            raw_transcript=raw_transcript,
            normalized_transcript=normalized,
            reason="unclear_short_token",
            clarification_prompt="Sorry, I didn't catch that clearly. Could you please repeat?",
        )

    if incomplete and len(words) < 3:
        return TranscriptQualityResult(
            accepted=False,
            raw_transcript=raw_transcript,
            normalized_transcript=normalized,
            reason="incomplete_short_utterance",
            clarification_prompt="Your audio cut off briefly. Could you please repeat that?",
        )

    return TranscriptQualityResult(
        accepted=True,
        raw_transcript=raw_transcript,
        normalized_transcript=normalized,
        reason="ok",
    )
