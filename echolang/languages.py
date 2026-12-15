"""Language registry, model mappings, and runtime compatibility checks for EchoLang 2.0."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name: str
    native_name: str
    is_indian_regional: bool
    script_name: str
    script_pattern: str
    opus_from_en: str | None
    opus_from_en_prefix: str
    opus_to_en: str | None
    nllb_code: str
    argos_code: str
    gtts_code: str | None
    whisper_code: str
    easyocr_code: str | None
    tesseract_code: str | None
    rtl: bool = False


LANGUAGES: dict[str, LanguageSpec] = {
    "en": LanguageSpec(
        code="en",
        name="English",
        native_name="English",
        is_indian_regional=False,
        script_name="Latin",
        script_pattern=r"[A-Za-z]",
        opus_from_en=None,
        opus_from_en_prefix="",
        opus_to_en=None,
        nllb_code="eng_Latn",
        argos_code="en",
        gtts_code="en",
        whisper_code="en",
        easyocr_code="en",
        tesseract_code="eng",
    ),
    "hi": LanguageSpec(
        code="hi",
        name="Hindi",
        native_name="हिन्दी",
        is_indian_regional=True,
        script_name="Devanagari",
        script_pattern=r"[\u0900-\u097F]",
        opus_from_en="Helsinki-NLP/opus-mt-en-hi",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-hi-en",
        nllb_code="hin_Deva",
        argos_code="hi",
        gtts_code="hi",
        whisper_code="hi",
        easyocr_code="hi",
        tesseract_code="hin",
    ),
    "es": LanguageSpec(
        code="es",
        name="Spanish",
        native_name="Español",
        is_indian_regional=False,
        script_name="Latin",
        script_pattern=r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]",
        opus_from_en="Helsinki-NLP/opus-mt-en-es",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-es-en",
        nllb_code="spa_Latn",
        argos_code="es",
        gtts_code="es",
        whisper_code="es",
        easyocr_code="es",
        tesseract_code="spa",
    ),
    "fr": LanguageSpec(
        code="fr",
        name="French",
        native_name="Français",
        is_indian_regional=False,
        script_name="Latin",
        script_pattern=r"[A-Za-zÀÂÇÉÈÊËÎÏÔÙÛÜŸàâçéèêëîïôùûüÿ]",
        opus_from_en="Helsinki-NLP/opus-mt-en-fr",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-fr-en",
        nllb_code="fra_Latn",
        argos_code="fr",
        gtts_code="fr",
        whisper_code="fr",
        easyocr_code="fr",
        tesseract_code="fra",
    ),
    "de": LanguageSpec(
        code="de",
        name="German",
        native_name="Deutsch",
        is_indian_regional=False,
        script_name="Latin",
        script_pattern=r"[A-Za-zÄÖÜßäöü]",
        opus_from_en="Helsinki-NLP/opus-mt-en-de",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-de-en",
        nllb_code="deu_Latn",
        argos_code="de",
        gtts_code="de",
        whisper_code="de",
        easyocr_code="de",
        tesseract_code="deu",
    ),
    "bn": LanguageSpec(
        code="bn",
        name="Bengali",
        native_name="বাংলা",
        is_indian_regional=True,
        script_name="Bengali",
        script_pattern=r"[\u0980-\u09FF]",
        opus_from_en="Helsinki-NLP/opus-mt-en-inc",
        opus_from_en_prefix=">>ben<< ",
        opus_to_en="Helsinki-NLP/opus-mt-bn-en",
        nllb_code="ben_Beng",
        argos_code="bn",
        gtts_code="bn",
        whisper_code="bn",
        easyocr_code="bn",
        tesseract_code="ben",
    ),
    "mr": LanguageSpec(
        code="mr",
        name="Marathi",
        native_name="मराठी",
        is_indian_regional=True,
        script_name="Devanagari",
        script_pattern=r"[\u0900-\u097F]",
        opus_from_en="Helsinki-NLP/opus-mt-en-mr",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-mr-en",
        nllb_code="mar_Deva",
        argos_code="mr",
        gtts_code="mr",
        whisper_code="mr",
        easyocr_code="mr",
        tesseract_code="mar",
    ),
    "ta": LanguageSpec(
        code="ta",
        name="Tamil",
        native_name="தமிழ்",
        is_indian_regional=True,
        script_name="Tamil",
        script_pattern=r"[\u0B80-\u0BFF]",
        opus_from_en="Helsinki-NLP/opus-mt-en-dra",
        opus_from_en_prefix=">>tam<< ",
        opus_to_en="Helsinki-NLP/opus-mt-dra-en",
        nllb_code="tam_Taml",
        argos_code="ta",
        gtts_code="ta",
        whisper_code="ta",
        easyocr_code="ta",
        tesseract_code="tam",
    ),
    "te": LanguageSpec(
        code="te",
        name="Telugu",
        native_name="తెలుగు",
        is_indian_regional=True,
        script_name="Telugu",
        script_pattern=r"[\u0C00-\u0C7F]",
        opus_from_en="Helsinki-NLP/opus-mt-en-dra",
        opus_from_en_prefix=">>tel<< ",
        opus_to_en="Helsinki-NLP/opus-mt-dra-en",
        nllb_code="tel_Telu",
        argos_code="te",
        gtts_code="te",
        whisper_code="te",
        easyocr_code="te",
        tesseract_code="tel",
    ),
    "gu": LanguageSpec(
        code="gu",
        name="Gujarati",
        native_name="ગુજરાતી",
        is_indian_regional=True,
        script_name="Gujarati",
        script_pattern=r"[\u0A80-\u0AFF]",
        opus_from_en="Helsinki-NLP/opus-mt-en-inc",
        opus_from_en_prefix=">>guj<< ",
        opus_to_en="Helsinki-NLP/opus-mt-inc-en",
        nllb_code="guj_Gujr",
        argos_code="gu",
        gtts_code="gu",
        whisper_code="gu",
        easyocr_code=None,
        tesseract_code="guj",
    ),
    "pa": LanguageSpec(
        code="pa",
        name="Punjabi",
        native_name="ਪੰਜਾਬੀ",
        is_indian_regional=True,
        script_name="Gurmukhi",
        script_pattern=r"[\u0A00-\u0A7F]",
        opus_from_en="Helsinki-NLP/opus-mt-en-inc",
        opus_from_en_prefix=">>pan_Guru<< ",
        opus_to_en="Helsinki-NLP/opus-mt-pa-en",
        nllb_code="pan_Guru",
        argos_code="pa",
        gtts_code="pa",
        whisper_code="pa",
        easyocr_code=None,
        tesseract_code="pan",
    ),
    "kn": LanguageSpec(
        code="kn",
        name="Kannada",
        native_name="ಕನ್ನಡ",
        is_indian_regional=True,
        script_name="Kannada",
        script_pattern=r"[\u0C80-\u0CFF]",
        opus_from_en="Helsinki-NLP/opus-mt-en-dra",
        opus_from_en_prefix=">>kan<< ",
        opus_to_en="Helsinki-NLP/opus-mt-dra-en",
        nllb_code="kan_Knda",
        argos_code="kn",
        gtts_code="kn",
        whisper_code="kn",
        easyocr_code="kn",
        tesseract_code="kan",
    ),
    "ml": LanguageSpec(
        code="ml",
        name="Malayalam",
        native_name="മലയാളം",
        is_indian_regional=True,
        script_name="Malayalam",
        script_pattern=r"[\u0D00-\u0D7F]",
        opus_from_en="Helsinki-NLP/opus-mt-en-dra",
        opus_from_en_prefix=">>mal<< ",
        opus_to_en="Helsinki-NLP/opus-mt-ml-en",
        nllb_code="mal_Mlym",
        argos_code="ml",
        gtts_code="ml",
        whisper_code="ml",
        easyocr_code=None,
        tesseract_code="mal",
    ),
    "ur": LanguageSpec(
        code="ur",
        name="Urdu",
        native_name="اردو",
        is_indian_regional=True,
        script_name="Perso-Arabic",
        script_pattern=r"[\u0600-\u06FF]",
        opus_from_en="Helsinki-NLP/opus-mt-en-ur",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-ur-en",
        nllb_code="urd_Arab",
        argos_code="ur",
        gtts_code="ur",
        whisper_code="ur",
        easyocr_code="ur",
        tesseract_code="urd",
        rtl=True,
    ),
    "ar": LanguageSpec(
        code="ar",
        name="Arabic",
        native_name="العربية",
        is_indian_regional=False,
        script_name="Arabic",
        script_pattern=r"[\u0600-\u06FF]",
        opus_from_en="Helsinki-NLP/opus-mt-en-ar",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-ar-en",
        nllb_code="arb_Arab",
        argos_code="ar",
        gtts_code="ar",
        whisper_code="ar",
        easyocr_code="ar",
        tesseract_code="ara",
        rtl=True,
    ),
    "ja": LanguageSpec(
        code="ja",
        name="Japanese",
        native_name="日本語",
        is_indian_regional=False,
        script_name="Japanese",
        script_pattern=r"[\u3040-\u30FF\u4E00-\u9FFF]",
        opus_from_en="Helsinki-NLP/opus-mt-en-jap",
        opus_from_en_prefix="",
        opus_to_en="Helsinki-NLP/opus-mt-jap-en",
        nllb_code="jpn_Jpan",
        argos_code="ja",
        gtts_code="ja",
        whisper_code="ja",
        easyocr_code="ja",
        tesseract_code="jpn",
    ),
}


TARGET_LANGUAGE_CODES: list[str] = list(LANGUAGES.keys())  # includes English as target
ALL_LANGUAGE_CODES: list[str] = list(LANGUAGES.keys())


def get_language(code: str) -> LanguageSpec | None:
    """Return LanguageSpec for an ISO-639-1 code (case-insensitive)."""
    if not code:
        return None
    normalized = code.strip().lower().split("-")[0]
    return LANGUAGES.get(normalized)


def format_language_label(code: str) -> str:
    """Return user-friendly display label such as 'Hindi (हिन्दी) [hi]'."""
    spec = get_language(code)
    if not spec:
        return code
    if spec.name == spec.native_name:
        return f"{spec.name} [{spec.code}]"
    return f"{spec.name} ({spec.native_name}) [{spec.code}]"


def verify_target_script_presence(text: str, target_lang: str) -> tuple[bool, float]:
    """Check what fraction of alphabetic characters match the expected target script."""
    spec = get_language(target_lang)
    if not spec or not text.strip():
        return True, 1.0
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return True, 1.0
    matches = len(re.findall(spec.script_pattern, text))
    ratio = min(1.0, matches / len(alpha))
    return ratio >= 0.25, round(ratio, 3)


@lru_cache(maxsize=1)
def get_gtts_supported_languages() -> dict[str, str]:
    """Return live gTTS language code map, or empty dict if gTTS unavailable."""
    try:
        from gtts.lang import tts_langs

        return {k.lower(): v for k, v in tts_langs().items()}
    except Exception:
        return {}


def check_gtts_compatibility(lang_code: str) -> tuple[bool, str]:
    """Verify whether gTTS actually supports the requested language code."""
    spec = get_language(lang_code)
    if not spec or not spec.gtts_code:
        return False, f"No gTTS mapping configured for '{lang_code}'."
    supported = get_gtts_supported_languages()
    if not supported:
        return False, "gTTS package not available or failed to enumerate languages."
    if spec.gtts_code.lower() in supported:
        return True, f"Supported by gTTS ({supported[spec.gtts_code.lower()]})."
    return False, (
        f"gTTS does not support code '{spec.gtts_code}' in this gTTS version. "
        "Use Piper or pyttsx3 if a compatible local voice is installed."
    )


def get_installed_argos_pairs(argos_data_dir: Path | None = None) -> set[tuple[str, str]]:
    """Inspect locally installed Argos Translate language pairs without heavy startup if empty."""
    import os

    if argos_data_dir is not None:
        argos_data_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("XDG_DATA_HOME", str(argos_data_dir))
    # Avoid importing argostranslate (stanza/spacy/torch) if no argos packages directory has files
    xdg = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    pkg_dir = Path(os.environ.get("ARGOS_PACKAGES_DIR", str(xdg / "argos-translate" / "packages")))
    try:
        if not pkg_dir.exists() or not any(pkg_dir.iterdir()):
            return set()
    except OSError:
        return set()
    try:
        import argostranslate.translate as argos_translate

        pairs: set[tuple[str, str]] = set()
        for pkg in argos_translate.get_installed_languages():
            for trans in pkg.translations_from:
                pairs.add((pkg.code, trans.to_lang.code))
        return pairs
    except Exception:
        return set()


def get_installed_piper_voices(piper_dir: Path) -> list[Path]:
    """Return .onnx voice model files found inside piper_dir."""
    if not piper_dir.exists():
        return []
    return sorted(piper_dir.glob("*.onnx"))


def is_piper_available(piper_binary: str = "piper") -> bool:
    """Check whether the Piper CLI binary exists on PATH or as an explicit path."""
    if Path(piper_binary).is_file():
        return True
    return shutil.which(piper_binary) is not None


def is_hf_model_cached(model_id: str, cache_dir: Path | None = None) -> bool:
    """Check whether a Hugging Face model is present in the local cache."""
    if not model_id:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache

        kwargs: dict[str, Any] = {"repo_id": model_id, "filename": "config.json"}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        result = try_to_load_from_cache(**kwargs)
        return result is not None and isinstance(result, (str, Path))
    except Exception:
        return False


def get_language_compatibility_report(
    *,
    models_dir: Path,
    piper_dir: Path,
    piper_binary: str = "piper",
    nllb_model: str = "facebook/nllb-200-distilled-600M",
) -> list[dict[str, Any]]:
    """Build a truthful per-language compatibility matrix for UI display."""
    argos_pairs = get_installed_argos_pairs(models_dir / "argos")
    piper_voices = get_installed_piper_voices(piper_dir)
    piper_bin_ok = is_piper_available(piper_binary)
    nllb_cached = is_hf_model_cached(nllb_model, models_dir)

    report: list[dict[str, Any]] = []
    for code, spec in LANGUAGES.items():
        if code == "en":
            continue
        gtts_ok, gtts_note = check_gtts_compatibility(code)
        opus_cached = bool(spec.opus_from_en and is_hf_model_cached(spec.opus_from_en, models_dir))
        argos_ok = ("en", spec.argos_code) in argos_pairs
        piper_lang_ok = piper_bin_ok and any(
            v.stem.lower().startswith(f"{code}_") or v.stem.lower().startswith(f"{code}-")
            for v in piper_voices
        )
        report.append(
            {
                "code": code,
                "name": spec.name,
                "native_name": spec.native_name,
                "indian_regional": spec.is_indian_regional,
                "script": spec.script_name,
                "opus_model": spec.opus_from_en or "N/A",
                "opus_prefix": spec.opus_from_en_prefix.strip() or "(none)",
                "opus_cached_offline": opus_cached,
                "nllb_code": spec.nllb_code,
                "nllb_cached_offline": nllb_cached,
                "argos_offline_installed": argos_ok,
                "gtts_supported": gtts_ok,
                "gtts_note": gtts_note,
                "piper_offline_ready": piper_lang_ok,
                "easyocr_code": spec.easyocr_code or "fallback",
                "tesseract_code": spec.tesseract_code or "eng",
            }
        )
    return report
