"""Automatic language detection with Unicode script heuristics and langdetect."""

from __future__ import annotations

import re
from dataclasses import dataclass

try:
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 42
    _HAS_LANGDETECT = True
except ImportError:
    _HAS_LANGDETECT = False


# Unicode script blocks for Indian & major global languages
_SCRIPT_RANGES: list[tuple[str, re.Pattern[str], str]] = [
    ("bn", re.compile(r"[\u0980-\u09FF]"), "Bengali"),
    ("ta", re.compile(r"[\u0B80-\u0BFF]"), "Tamil"),
    ("te", re.compile(r"[\u0C00-\u0C7F]"), "Telugu"),
    ("gu", re.compile(r"[\u0A80-\u0AFF]"), "Gujarati"),
    ("pa", re.compile(r"[\u0A00-\u0A7F]"), "Gurmukhi (Punjabi)"),
    ("kn", re.compile(r"[\u0C80-\u0CFF]"), "Kannada"),
    ("ml", re.compile(r"[\u0D00-\u0D7F]"), "Malayalam"),
    ("hi_or_mr", re.compile(r"[\u0900-\u097F]"), "Devanagari"),
    ("ar_or_ur", re.compile(r"[\u0600-\u06FF]"), "Arabic/Perso-Arabic"),
    ("ja", re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"), "Japanese/CJK"),
]

# Simple lexical disambiguation for Devanagari (Hindi vs Marathi)
_MARATHI_MARKERS = {"आहे", "आहेत", "नाही", "तुम्ही", "मला", "काय", "कुठे", "धन्यवाद", "कृपया", "माझे", "होते"}
_HINDI_MARKERS = {"है", "हैं", "नहीं", "मैं", "आप", "क्या", "कहाँ", "कैसे", "धन्यवाद", "कृपया", "मेरा", "और"}

# Urdu vs Arabic lexical/character clues (Urdu uses ے, ٹ, ڈ, ڑ, پ, چ, گ, ہ)
_URDU_CHARS_RE = re.compile(r"[ٹڈڑپچگںھہئے]")


@dataclass
class DetectionResult:
    lang_code: str
    confidence: float
    method: str
    alternatives: list[tuple[str, float]]
    notes: str = ""


def _script_hint(text: str) -> tuple[str | None, float, str]:
    """Infer language from non-Latin Unicode scripts if dominant."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return None, 0.0, ""
    total_alpha = len(letters)

    best_tag = None
    best_ratio = 0.0
    best_name = ""
    for tag, pattern, name in _SCRIPT_RANGES:
        matches = len(pattern.findall(text))
        ratio = matches / max(total_alpha, 1)
        if ratio > best_ratio:
            best_ratio = ratio
            best_tag = tag
            best_name = name

    if best_tag is None or best_ratio < 0.25:
        return None, 0.0, ""

    if best_tag == "hi_or_mr":
        words = set(re.findall(r"[\u0900-\u097F]+", text))
        mr_hits = len(words & _MARATHI_MARKERS)
        hi_hits = len(words & _HINDI_MARKERS)
        if "ळ" in text or mr_hits > hi_hits:
            return "mr", round(min(0.95, 0.65 + best_ratio * 0.3), 3), "Devanagari script + Marathi markers"
        return "hi", round(min(0.95, 0.65 + best_ratio * 0.3), 3), "Devanagari script"

    if best_tag == "ar_or_ur":
        if _URDU_CHARS_RE.search(text):
            return "ur", round(min(0.95, 0.7 + best_ratio * 0.25), 3), "Perso-Arabic script + Urdu characters"
        return "ar", round(min(0.90, 0.6 + best_ratio * 0.25), 3), "Arabic script"

    return best_tag, round(min(0.98, 0.65 + best_ratio * 0.32), 3), f"{best_name} Unicode script"


def detect_language(text: str, default_lang: str = "en") -> DetectionResult:
    """Detect the language of input text honestly, reporting confidence and method."""
    cleaned = (text or "").strip()
    if not cleaned:
        return DetectionResult(
            lang_code=default_lang,
            confidence=0.0,
            method="empty_fallback",
            alternatives=[],
            notes="Empty text; defaulted to configured source language.",
        )

    script_lang, script_conf, script_note = _script_hint(cleaned)
    if script_lang is not None:
        alts: list[tuple[str, float]] = [(script_lang, script_conf)]
        if script_lang == "hi":
            alts.append(("mr", round(max(0.1, script_conf - 0.35), 3)))
        elif script_lang == "mr":
            alts.append(("hi", round(max(0.1, script_conf - 0.35), 3)))
        return DetectionResult(
            lang_code=script_lang,
            confidence=script_conf,
            method="unicode_script",
            alternatives=alts,
            notes=script_note,
        )

    if _HAS_LANGDETECT:
        try:
            candidates = detect_langs(cleaned)
            if candidates:
                top = candidates[0]
                code = str(top.lang).split("-")[0].lower()
                conf = round(float(top.prob), 3)
                alts = [(str(c.lang).split("-")[0].lower(), round(float(c.prob), 3)) for c in candidates[:4]]
                # Very short English strings can sometimes confuse langdetect
                if len(cleaned.split()) <= 2 and cleaned.isascii() and conf < 0.75:
                    return DetectionResult(
                        lang_code="en",
                        confidence=0.55,
                        method="short_ascii_heuristic",
                        alternatives=alts,
                        notes="Short ASCII text; low certainty, override manually if needed.",
                    )
                return DetectionResult(
                    lang_code=code,
                    confidence=conf,
                    method="langdetect",
                    alternatives=alts,
                    notes="Statistical n-gram language detection.",
                )
        except Exception:
            pass

    if cleaned.isascii():
        return DetectionResult(
            lang_code="en",
            confidence=0.5,
            method="ascii_fallback",
            alternatives=[("en", 0.5)],
            notes="ASCII text heuristic (langdetect unavailable or inconclusive).",
        )

    return DetectionResult(
        lang_code=default_lang,
        confidence=0.25,
        method="default_fallback",
        alternatives=[],
        notes="Could not reliably detect language; please select manually.",
    )
