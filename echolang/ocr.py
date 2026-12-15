"""OCR engine supporting EasyOCR (primary for photos/signs) and Tesseract.

2.1.2 accuracy fixes:
- Stronger preprocessing for outdoor signs (contrast, grayscale, mild sharpen).
- Prefer EasyOCR for natural-scene photos (signs, menus, camera); Tesseract for
  clean scanned documents when weights are missing.
- French/Spanish/German tess language packs used when lang_hint matches.
- Reject near-empty / nonsense extractions so the UI can ask the user to retry.
"""

from __future__ import annotations

import io
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from echolang.config import EchoLangConfig
from echolang.languages import get_language
from echolang.utils import (
    ALLOWED_IMAGE_EXTENSIONS,
    check_internet_connectivity,
    get_logger,
    validate_upload,
)

logger = get_logger("echolang.ocr")

_MAX_OCR_SIDE = 1600
_MIN_OCR_SIDE = 800  # signs benefit from a bit more resolution


@dataclass
class OCRResult:
    success: bool
    extracted_text: str
    backend: str = ""
    blocks: list[dict[str, Any]] = field(default_factory=list)
    average_confidence: float | None = None
    error: str = ""


def _preprocess_variants(image: Image.Image) -> list[tuple[str, Image.Image]]:
    """Produce a few enhanced versions; OCR engines try them in order."""
    base = ImageOps.exif_transpose(image).convert("RGB")
    w, h = base.size
    longest = max(w, h)
    if longest < _MIN_OCR_SIDE:
        scale = _MIN_OCR_SIDE / float(longest)
        base = base.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    elif longest > _MAX_OCR_SIDE:
        scale = _MAX_OCR_SIDE / float(longest)
        base = base.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    gray = ImageOps.grayscale(base)
    # Boost contrast for faded outdoor signs
    contrast = ImageEnhance.Contrast(gray).enhance(1.8)
    sharp = contrast.filter(ImageFilter.SHARPEN)
    # Auto-contrast stretch
    autocon = ImageOps.autocontrast(gray, cutoff=2)

    return [
        ("color", base),
        ("contrast_gray", sharp.convert("RGB")),
        ("autocontrast", autocon.convert("RGB")),
    ]


class OCREngine:
    """Thread-safe image text extractor with graceful backend fallbacks."""

    def __init__(self, config: EchoLangConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._easyocr_readers: dict[tuple[str, ...], Any] = {}

    def _easyocr_model_dir(self) -> Path:
        path = self.config.models_dir / "easyocr"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _is_tesseract_available(self) -> bool:
        if self.config.tesseract_cmd and Path(self.config.tesseract_cmd).is_file():
            return True
        return shutil.which("tesseract") is not None

    def extract_text(
        self,
        image_bytes: bytes,
        *,
        filename: str = "upload.png",
        lang_hint: str = "en",
        backend_override: str | None = None,
        offline_override: bool | None = None,
    ) -> OCRResult:
        ok, safe_name, err = validate_upload(
            filename, len(image_bytes), ALLOWED_IMAGE_EXTENSIONS, self.config.max_upload_mb
        )
        if not ok:
            return OCRResult(success=False, extracted_text="", error=err)

        try:
            raw = Image.open(io.BytesIO(image_bytes))
            variants = _preprocess_variants(raw)
        except Exception as exc:
            return OCRResult(
                success=False,
                extracted_text="",
                error=f"Invalid or corrupted image file: {exc}",
            )

        pref = (backend_override or self.config.ocr_backend).lower()
        offline_only = self.config.offline_mode if offline_override is None else offline_override
        model_dir = self._easyocr_model_dir()
        easyocr_cached = any(model_dir.glob("*.pth"))
        tesseract_ok = self._is_tesseract_available()

        # Natural photos / signs: EasyOCR is usually better than Tesseract.
        if pref == "tesseract":
            order = ["tesseract", "easyocr"]
        elif pref == "easyocr":
            order = ["easyocr", "tesseract"]
        elif easyocr_cached:
            order = ["easyocr", "tesseract"]
        elif tesseract_ok and not easyocr_cached:
            # Weights missing: try Tesseract, then EasyOCR download
            order = ["tesseract", "easyocr"]
        else:
            order = ["easyocr", "tesseract"]

        errors: list[str] = []
        best_weak: OCRResult | None = None

        for backend in order:
            for variant_name, img in variants:
                try:
                    if backend == "easyocr":
                        res = self._run_easyocr(img, lang_hint=lang_hint, offline_only=offline_only)
                    else:
                        res = self._run_tesseract(img, lang_hint=lang_hint)
                except MemoryError:
                    errors.append(f"{backend}/{variant_name}: out of memory")
                    continue
                except Exception as exc:
                    errors.append(f"{backend}/{variant_name}: {exc}")
                    continue

                if not res.success:
                    errors.append(f"{backend}/{variant_name}: {res.error}")
                    continue

                # Prefer results that look like real words
                if self._looks_plausible(res.extracted_text):
                    logger.info(
                        "OCR ok via %s/%s (%d chars) for %s",
                        backend,
                        variant_name,
                        len(res.extracted_text),
                        safe_name,
                    )
                    res.backend = f"{backend}"
                    return res

                # Keep best weak result as last resort
                if best_weak is None or len(res.extracted_text) > len(best_weak.extracted_text):
                    best_weak = res
                    best_weak.backend = backend

        if best_weak is not None and best_weak.extracted_text.strip():
            # Return weak text but warn via error? Better return success with note in backend label
            best_weak.backend = f"{best_weak.backend} (low-quality — please edit)"
            return best_weak

        tip = (
            " Tips: set Image Text Language Hint to the sign language (e.g. French). "
            "Use OCR Engine = EasyOCR for photos of signs. "
            "Crop the image to just the text if possible. "
            "Edit the extracted text box before translating if OCR is wrong."
        )
        return OCRResult(
            success=False,
            extracted_text="",
            error=(" | ".join(errors[:6]) if errors else "No OCR engine available.") + tip,
        )

    @staticmethod
    def _looks_plausible(text: str) -> bool:
        """Heuristic: real OCR should have letters and not mostly digits/noise."""
        cleaned = (text or "").strip()
        if len(cleaned) < 3:
            return False
        letters = sum(1 for c in cleaned if c.isalpha())
        digits = sum(1 for c in cleaned if c.isdigit())
        alpha_words = [w for w in cleaned.replace("\n", " ").split() if any(ch.isalpha() for ch in w)]
        if letters < 4:
            return False
        if digits >= letters:
            return False  # e.g. "99 juin 2019" style noise
        if len(alpha_words) < 1:
            return False
        # Reject if most "words" are 1-2 chars (fragment noise)
        if alpha_words and sum(1 for w in alpha_words if len(w) <= 2) > max(1, len(alpha_words) * 0.5):
            return False
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if lines and sum(1 for ln in lines if len(ln) <= 2) > len(lines) * 0.5:
            return False
        return True

    def _run_easyocr(
        self, image: Image.Image, *, lang_hint: str, offline_only: bool
    ) -> OCRResult:
        try:
            import easyocr
            import numpy as np
        except ImportError:
            return OCRResult(
                success=False,
                extracted_text="",
                error="easyocr is not installed.",
            )

        spec = get_language(lang_hint)
        ocr_lang = spec.easyocr_code if (spec and spec.easyocr_code) else "en"
        # EasyOCR language codes that are known to work
        supported = {
            "en", "fr", "es", "de", "hi", "bn", "ta", "te", "kn", "mr", "ur", "ar", "ja",
        }
        if ocr_lang not in supported:
            ocr_lang = "en"
        langs = ["en"] if ocr_lang == "en" else [ocr_lang, "en"]
        key = tuple(langs)
        model_dir = self._easyocr_model_dir()

        if offline_only and not any(model_dir.glob("*.pth")):
            return OCRResult(
                success=False,
                extracted_text="",
                error="Offline mode on and EasyOCR weights missing.",
            )
        if not offline_only and not any(model_dir.glob("*.pth")):
            if not check_internet_connectivity("github.com", 443, timeout=3.0):
                return OCRResult(
                    success=False,
                    extracted_text="",
                    error="Cannot download EasyOCR models (no network).",
                )

        try:
            with self._lock:
                reader = self._easyocr_readers.get(key)
                if reader is None:
                    reader = easyocr.Reader(
                        list(langs),
                        gpu=False,
                        model_storage_directory=str(model_dir),
                        download_enabled=not offline_only,
                        verbose=False,
                    )
                    self._easyocr_readers[key] = reader

            arr = np.array(image)
            raw_results = reader.readtext(arr, detail=1, paragraph=False)
            blocks: list[dict[str, Any]] = []
            lines: list[str] = []
            confs: list[float] = []
            for bbox, text, conf in raw_results:
                cleaned = str(text).strip()
                if cleaned:
                    lines.append(cleaned)
                    c_val = round(float(conf), 3)
                    confs.append(c_val)
                    blocks.append({"text": cleaned, "confidence": c_val})

            joined = "\n".join(lines).strip()
            if not joined:
                return OCRResult(
                    success=False,
                    extracted_text="",
                    backend="easyocr",
                    error="No readable text detected.",
                )
            avg_conf = round(sum(confs) / len(confs), 3) if confs else None
            return OCRResult(
                success=True,
                extracted_text=joined,
                backend="easyocr",
                blocks=blocks,
                average_confidence=avg_conf,
            )
        except MemoryError:
            return OCRResult(
                success=False,
                extracted_text="",
                backend="easyocr",
                error="Out of memory running EasyOCR.",
            )
        except Exception as exc:
            return OCRResult(
                success=False,
                extracted_text="",
                backend="easyocr",
                error=str(exc),
            )

    def _run_tesseract(self, image: Image.Image, *, lang_hint: str) -> OCRResult:
        if not self._is_tesseract_available():
            return OCRResult(
                success=False,
                extracted_text="",
                error=(
                    "Tesseract not installed. Add packages.txt with tesseract-ocr "
                    "and language packs, then reboot the Streamlit app."
                ),
            )
        try:
            import pytesseract

            if self.config.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.config.tesseract_cmd

            spec = get_language(lang_hint)
            tess_lang = spec.tesseract_code if (spec and spec.tesseract_code) else "eng"
            # For mixed/unknown, try eng+lang
            configs = [
                (tess_lang, "--psm 6"),   # assume a block of text
                (tess_lang, "--psm 11"),  # sparse text (signs)
                ("eng", "--psm 6"),
            ]
            if tess_lang != "eng":
                configs.insert(0, (f"eng+{tess_lang}", "--psm 6"))

            best_text = ""
            for lang, cfg in configs:
                try:
                    text = pytesseract.image_to_string(image, lang=lang, config=cfg).strip()
                except Exception:
                    continue
                if self._looks_plausible(text) and len(text) > len(best_text):
                    best_text = text
                elif not best_text and text:
                    best_text = text

            if not best_text:
                return OCRResult(
                    success=False,
                    extracted_text="",
                    backend="tesseract",
                    error="No readable text detected by Tesseract.",
                )
            return OCRResult(
                success=True,
                extracted_text=best_text,
                backend="tesseract",
            )
        except Exception as exc:
            return OCRResult(
                success=False,
                extracted_text="",
                backend="tesseract",
                error=str(exc),
            )
