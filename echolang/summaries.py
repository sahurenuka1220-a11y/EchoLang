"""Conversation transcript summarization and key-point extraction."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from echolang.config import EchoLangConfig
from echolang.languages import is_hf_model_cached
from echolang.utils import get_logger

logger = get_logger("echolang.summaries")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "am", "be", "to", "of", "and",
    "or", "in", "on", "at", "for", "with", "that", "this", "it", "i", "you", "we",
    "they", "he", "she", "my", "your", "our", "me", "do", "did", "can", "will",
    "would", "could", "should", "have", "has", "had", "not", "no", "yes", "so",
}

_ACTION_CUES = (
    "need", "please", "call", "meet", "send", "help", "doctor", "hospital",
    "tomorrow", "today", "urgent", "important", "address", "schedule", "bring",
    "pay", "book", "confirm", "remember", "must", "should",
)


@dataclass
class ConversationSummary:
    summary_text: str
    key_points: list[str] = field(default_factory=list)
    questions_asked: list[str] = field(default_factory=list)
    speaker_stats: dict[str, int] = field(default_factory=dict)
    method: str = "extractive"


def summarize_conversation(
    turns: list[dict[str, Any]],
    *,
    config: EchoLangConfig | None = None,
    use_abstractive_if_cached: bool = True,
) -> ConversationSummary:
    """Summarize saved bilingual conversation turns and extract key points."""
    if not turns:
        return ConversationSummary(
            summary_text="No conversation turns recorded yet.",
            key_points=[],
            questions_asked=[],
            speaker_stats={},
            method="empty",
        )

    speaker_counts: Counter[str] = Counter()
    english_or_primary_lines: list[str] = []
    questions: list[str] = []
    action_points: list[str] = []

    for idx, turn in enumerate(turns, start=1):
        speaker = str(turn.get("speaker", "Speaker"))
        speaker_counts[speaker] += 1
        src_lang = str(turn.get("source_lang", "")).lower()
        tgt_lang = str(turn.get("target_lang", "")).lower()
        src_txt = str(turn.get("source_text", "")).strip()
        tgt_txt = str(turn.get("translated_text", "")).strip()

        # Prefer the English representation if available for uniform cross-turn extraction
        if src_lang == "en" and src_txt:
            rep = src_txt
        elif tgt_lang == "en" and tgt_txt:
            rep = tgt_txt
        else:
            rep = src_txt or tgt_txt

        if not rep:
            continue

        labeled = f"{speaker}: {rep}"
        english_or_primary_lines.append(labeled)

        if "?" in rep:
            questions.append(f"Turn {idx} ({speaker}): {rep}")

        lower_rep = rep.lower()
        if any(cue in lower_rep for cue in _ACTION_CUES) or re.search(r"\b\d{1,4}\b", rep):
            action_points.append(f"Turn {idx} ({speaker}): {rep}")

    joined_transcript = "\n".join(english_or_primary_lines)
    abstractive_summary = ""
    method = "extractive"

    if (
        use_abstractive_if_cached
        and config is not None
        and len(joined_transcript) >= 180
        and is_hf_model_cached(config.summarizer_model, config.models_dir)
    ):
        try:
            abstractive_summary = _run_local_hf_summarizer(joined_transcript, config)
            if abstractive_summary:
                method = "hf_abstractive"
        except Exception as exc:
            logger.warning("Local HF summarizer fallback to extractive: %s", exc)

    if not abstractive_summary:
        abstractive_summary = _extractive_summary(english_or_primary_lines, max_sentences=3)

    # Deduplicate key points while preserving order
    seen: set[str] = set()
    key_points: list[str] = []
    for point in action_points + questions:
        if point not in seen:
            key_points.append(point)
            seen.add(point)
    if not key_points and english_or_primary_lines:
        key_points = english_or_primary_lines[:3]

    return ConversationSummary(
        summary_text=abstractive_summary,
        key_points=key_points[:8],
        questions_asked=questions[:6],
        speaker_stats=dict(speaker_counts),
        method=method,
    )


def _extractive_summary(lines: list[str], max_sentences: int = 3) -> str:
    if len(lines) <= max_sentences:
        return " ".join(lines)

    word_freq: Counter[str] = Counter()
    for line in lines:
        for word in re.findall(r"[A-Za-z0-9']+", line.lower()):
            if word not in _STOPWORDS and len(word) > 2:
                word_freq[word] += 1

    scored: list[tuple[float, int, str]] = []
    for idx, line in enumerate(lines):
        words = re.findall(r"[A-Za-z0-9']+", line.lower())
        if not words:
            continue
        score = sum(word_freq[w] for w in words) / max(len(words), 1)
        if "?" in line:
            score += 0.5
        scored.append((score, idx, line))

    top = sorted(sorted(scored, key=lambda x: x[0], reverse=True)[:max_sentences], key=lambda x: x[1])
    return " ".join(item[2] for item in top)


def _run_local_hf_summarizer(text: str, config: EchoLangConfig) -> str:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.summarizer_model,
        cache_dir=str(config.models_dir),
        local_files_only=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        config.summarizer_model,
        cache_dir=str(config.models_dir),
        local_files_only=True,
    )
    inputs = tokenizer([text[:2000]], max_length=512, truncation=True, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=110, min_length=25, num_beams=3)
    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()


def format_summary_markdown(
    *,
    title: str,
    lang_a: str,
    lang_b: str,
    summary: ConversationSummary,
    turns: list[dict[str, Any]],
) -> str:
    """Create a downloadable Markdown report of a conversation and its summary."""
    lines = [
        f"# EchoLang 2.0 Conversation Summary: {title}",
        f"- **Languages:** {lang_a} <-> {lang_b}",
        f"- **Turns:** {len(turns)} | **Summary Method:** {summary.method}",
        "",
        "## Summary",
        summary.summary_text,
        "",
        "## Key Points & Action Items",
    ]
    if summary.key_points:
        lines.extend(f"- {kp}" for kp in summary.key_points)
    else:
        lines.append("- No specific action items extracted.")
    lines.extend(["", "## Full Transcript"])
    for idx, t in enumerate(turns, start=1):
        lines.append(
            f"{idx}. **{t.get('speaker', 'Speaker')}** ({t.get('source_lang')} -> {t.get('target_lang')}): "
            f"{t.get('source_text')}  \n   *Translation:* {t.get('translated_text')}"
        )
    return "\n".join(lines)
