"""Accessibility settings, ARIA helpers, and voice-assisted navigation command parser."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


PAGE_LABELS: list[str] = [
    "Dashboard",
    "Text Translator",
    "Voice Studio",
    "Camera Translator",
    "Document Translator",
    "Conversation Mode",
    "Language Learning",
    "Emergency Mode",
    "Translation History",
    "Favorites",
    "Settings",
]

_VOICE_NAV_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("dashboard", "home", "overview", "stats"), "Dashboard"),
    (("text translator", "translate text", "text mode"), "Text Translator"),
    (("voice studio", "voice translator", "speak", "microphone", "speech"), "Voice Studio"),
    (("camera", "image", "ocr", "photo", "picture"), "Camera Translator"),
    (("document", "pdf", "docx", "file"), "Document Translator"),
    (("conversation", "two way", "two-way", "chat", "summary"), "Conversation Mode"),
    (("learning", "learn", "quiz", "vocabulary", "pronunciation"), "Language Learning"),
    (("emergency", "urgent", "sos", "ambulance", "doctor"), "Emergency Mode"),
    (("history", "recent", "past"), "Translation History"),
    (("favorite", "favourite", "bookmark", "saved"), "Favorites"),
    (("setting", "preference", "voice setting", "accessibility"), "Settings"),
]


@dataclass
class VoiceCommandOutcome:
    matched: bool
    action_type: str  # "navigate", "accessibility", "unknown"
    target_value: Any = None
    announcement: str = ""


def parse_voice_command(transcript: str) -> VoiceCommandOutcome:
    """Interpret spoken navigation or accessibility commands reliably."""
    cleaned = (transcript or "").strip().lower()
    if not cleaned:
        return VoiceCommandOutcome(
            matched=False,
            action_type="unknown",
            announcement="No speech command detected.",
        )

    if "high contrast" in cleaned:
        turn_off = any(w in cleaned for w in ("off", "disable", "normal", "standard"))
        return VoiceCommandOutcome(
            matched=True,
            action_type="accessibility",
            target_value={"high_contrast": not turn_off},
            announcement=f"High contrast mode {'disabled' if turn_off else 'enabled'}.",
        )

    if any(p in cleaned for p in ("larger text", "increase font", "bigger font", "zoom in")):
        return VoiceCommandOutcome(
            matched=True,
            action_type="accessibility",
            target_value={"font_delta": 0.15},
            announcement="Increased text size.",
        )

    if any(p in cleaned for p in ("smaller text", "decrease font", "normal font", "reset font")):
        return VoiceCommandOutcome(
            matched=True,
            action_type="accessibility",
            target_value={"font_delta": -0.15},
            announcement="Decreased text size.",
        )

    if "large button" in cleaned:
        turn_off = any(w in cleaned for w in ("off", "disable", "normal"))
        return VoiceCommandOutcome(
            matched=True,
            action_type="accessibility",
            target_value={"large_buttons": not turn_off},
            announcement=f"Large button mode {'disabled' if turn_off else 'enabled'}.",
        )

    for keywords, page_name in _VOICE_NAV_KEYWORDS:
        if any(kw in cleaned for kw in keywords):
            return VoiceCommandOutcome(
                matched=True,
                action_type="navigate",
                target_value=page_name,
                announcement=f"Navigated to {page_name}.",
            )

    return VoiceCommandOutcome(
        matched=False,
        action_type="unknown",
        announcement=f"Unrecognized voice command: '{transcript.strip()}'. Try 'Open Emergency Mode' or 'Go to Text Translator'.",
    )


def aria_live_region(message: str, politeness: str = "polite") -> str:
    """Return an HTML screen-reader live-region snippet for status updates."""
    safe = (
        message.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return (
        f'<div role="status" aria-live="{politeness}" '
        f'style="padding:8px 12px;border-radius:8px;border-left:4px solid #38bdf8;'
        f'background:rgba(56,189,248,0.08);font-size:0.92rem;">{safe}</div>'
    )
