"""Automatic language detection with Unicode script heuristics and langdetect.

Improvements in 2.1:
- Short Latin-script words (e.g. French "marcher") are no longer forced to English
  when langdetect is uncertain.
- Lexical marker sets for FR/ES/DE/IT help disambiguate short inputs.
- Low-confidence results surface alternatives and explicit uncertainty notes
  so the UI can ask the user to pick a source language.
"""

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

_MARATHI_MARKERS = {
    "आहे", "आहेत", "नाही", "तुम्ही", "मला", "काय", "कुठे", "धन्यवाद", "कृपया", "माझे", "होते",
}
_HINDI_MARKERS = {
    "है", "हैं", "नहीं", "मैं", "आप", "क्या", "कहाँ", "कैसे", "धन्यवाद", "कृपया", "मेरा", "और",
}

_URDU_CHARS_RE = re.compile(r"[ٹڈڑپچگںھہئے]")

# High-signal Latin-script lexical markers for short inputs.
# Prevents pure-ASCII foreign words (e.g. "marcher") from being forced to English.
_LATIN_LEXICAL: dict[str, set[str]] = {
    "fr": {
        "marcher", "parler", "manger", "bonjour", "merci", "vous", "nous",
        "avec", "pour", "dans", "chez", "etre", "avoir", "faire", "aller", "venir",
        "aujourd'hui", "demain", "hier", "oui", "non", "comment", "pourquoi",
        "parce", "tres", "beaucoup", "aussi", "encore", "francais", "france",
        "paris", "excusez", "pardon", "s'il", "plait", "plaisir",
    },
    "es": {
        "hablar", "caminar", "comer", "hola", "gracias", "usted",
        "nosotros", "con", "para", "desde", "estar", "tener", "hacer", "ir",
        "venir", "hoy", "manana", "ayer", "si", "como", "porque",
        "muy", "mucho", "tambien", "todavia", "espanol", "espana", "madrid",
        "disculpe", "perdon", "favor",
    },
    "de": {
        "gehen", "sprechen", "essen", "hallo", "danke", "bitte", "sie", "wir",
        "mit", "fur", "sein", "haben", "machen", "kommen", "heute",
        "morgen", "gestern", "ja", "nein", "ich", "du", "er", "wie",
        "warum", "weil", "sehr", "viel", "auch", "noch", "deutsch", "deutschland",
        "berlin", "entschuldigung",
    },
    "it": {
        "camminare", "parlare", "mangiare", "ciao", "grazie", "voi", "noi",
        "con", "per", "essere", "avere", "fare", "andare", "venire", "oggi",
        "domani", "ieri", "si", "io", "tu", "lui", "lei", "come", "perche",
        "molto", "anche", "ancora", "italiano", "italia", "roma",
    },
}

_FR_ORTHO = re.compile(r"\b(je|tu|nous|vous|ils|elles|c'est|qu'est|n'est|s'il)\b", re.I)
_ES_ORTHO = re.compile(r"\b(esta|estan|tambien|quien|donde|como|porque)\b", re.I)
_DE_ORTHO = re.compile(r"\b(ich|nicht|auch|schon|noch|uber|fur|schon)\b", re.I)
_ACCENT_CHARS = re.compile(r"[àâäéèêëïîôùûüçñáíóúüöß]")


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


def _latin_lexical_hint(text: str) -> tuple[str | None, float, str]:
    """Match short Latin-script inputs against high-signal foreign word lists."""
    lowered = text.strip().lower()
    tokens = re.findall(r"[a-zàâäéèêëïîôùûüçñáíóúüöß']+", lowered)
    if not tokens:
        return None, 0.0, ""

    scores: dict[str, int] = {}
    for lang, vocab in _LATIN_LEXICAL.items():
        hits = sum(1 for t in tokens if t in vocab)
        for phrase in vocab:
            if " " in phrase and phrase in lowered:
                hits += 2
        if hits:
            scores[lang] = hits

    if not scores:
        if _ACCENT_CHARS.search(text):
            if _FR_ORTHO.search(text) or any(c in text for c in "àâçéèêëïîôùûü"):
                return "fr", 0.62, "Accent/orthography suggests French"
            if _ES_ORTHO.search(text) or any(c in text for c in "ñáéíóúü"):
                return "es", 0.62, "Accent/orthography suggests Spanish"
            if _DE_ORTHO.search(text) or any(c in text for c in "äöüß"):
                return "de", 0.62, "Accent/orthography suggests German"
        return None, 0.0, ""

    best_lang = max(scores, key=scores.get)
    best_hits = scores[best_lang]
    conf = round(min(0.92, 0.55 + 0.12 * best_hits), 3)
    return best_lang, conf, f"Latin lexical markers matched for {best_lang}"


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

    # 1) Non-Latin scripts (strong signal)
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

    # 2) Short Latin-script lexical markers (fixes "marcher" -> French)
    word_count = len(cleaned.split())
    if word_count <= 6:
        lex_lang, lex_conf, lex_note = _latin_lexical_hint(cleaned)
        if lex_lang is not None and lex_conf >= 0.55:
            return DetectionResult(
                lang_code=lex_lang,
                confidence=lex_conf,
                method="latin_lexical",
                alternatives=[(lex_lang, lex_conf), ("en", round(max(0.15, 1.0 - lex_conf), 3))],
                notes=lex_note + ". Short text; confirm source language if this looks wrong.",
            )

    # 3) Statistical detection (langdetect)
    if _HAS_LANGDETECT:
        try:
            candidates = detect_langs(cleaned)
            if candidates:
                top = candidates[0]
                code = str(top.lang).split("-")[0].lower()
                conf = round(float(top.prob), 3)
                alts = [
                    (str(c.lang).split("-")[0].lower(), round(float(c.prob), 3))
                    for c in candidates[:4]
                ]

                # Short ASCII with low confidence: do NOT force English
                if word_count <= 2 and cleaned.isascii() and conf < 0.80:
                    lex_lang, lex_conf, lex_note = _latin_lexical_hint(cleaned)
                    if lex_lang and lex_conf >= conf:
                        return DetectionResult(
                            lang_code=lex_lang,
                            confidence=lex_conf,
                            method="latin_lexical",
                            alternatives=alts,
                            notes=lex_note + " Short word; detection is uncertain.",
                        )
                    return DetectionResult(
                        lang_code=code if conf >= 0.45 else "en",
                        confidence=max(conf, 0.35),
                        method="short_uncertain",
                        alternatives=alts,
                        notes=(
                            f"Short text detection is uncertain (top={code} ~{conf:.0%}). "
                            "Please select the source language manually if the result looks wrong."
                        ),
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

    # 4) Fallbacks
    if cleaned.isascii():
        return DetectionResult(
            lang_code="en",
            confidence=0.45,
            method="ascii_fallback",
            alternatives=[("en", 0.45)],
            notes="ASCII text heuristic (langdetect unavailable or inconclusive). Override if needed.",
        )

    return DetectionResult(
        lang_code=default_lang,
        confidence=0.25,
        method="default_fallback",
        alternatives=[],
        notes="Could not reliably detect language; please select manually.",
    )
