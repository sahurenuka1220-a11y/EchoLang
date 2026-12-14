"""Tests for language registry, compatibility checks, and automatic language detection."""

from __future__ import annotations

from echolang.detector import detect_language
from echolang.languages import (
    LANGUAGES,
    check_gtts_compatibility,
    verify_target_script_presence,
)


def test_required_languages_mapped() -> None:
    for code in ("hi", "es", "fr", "de", "bn", "mr", "ta", "te", "gu", "pa"):
        assert code in LANGUAGES
        spec = LANGUAGES[code]
        assert spec.opus_from_en is not None
        assert spec.nllb_code
        ok, _ = check_gtts_compatibility(code)
        assert ok is True


def test_unicode_script_detection() -> None:
    assert detect_language("नमस्ते, आप कैसे हैं?").lang_code == "hi"
    assert detect_language("तुम्ही कसे आहात? मला मदत हवी आहे.").lang_code == "mr"
    assert detect_language("আপনি কেমন আছেন?").lang_code == "bn"
    assert detect_language("நீங்கள் எப்படி இருக்கிறீர்கள்?").lang_code == "ta"
    assert detect_language("మీరు ఎలా ఉన్నారు?").lang_code == "te"
    assert detect_language("તમે કેમ છો?").lang_code == "gu"
    assert detect_language("ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?").lang_code == "pa"


def test_target_script_validation() -> None:
    ok_hi, ratio_hi = verify_target_script_presence("मुझे डॉक्टर की ज़रूरत है।", "hi")
    assert ok_hi is True
    assert ratio_hi > 0.8

    ok_bad, ratio_bad = verify_target_script_presence("I need a doctor immediately.", "hi")
    assert ok_bad is False
    assert ratio_bad == 0.0
