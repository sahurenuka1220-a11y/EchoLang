"""OCR engine supporting EasyOCR (primary) and Tesseract (optional fallback).

2.1 cloud hardening:
- Downscale very large images before OCR (Streamlit Cloud RAM limits).
- Clear, actionable errors when models cannot download or Tesseract is missing.
- Prefer lighter Tesseract first when EasyOCR weights are not cached (cloud-friendly).
- Never crash the app on OOM / missing DLLs; return structured OCRResult errors.
"""

from __future__ import annotations

import io
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from echolang.config import EchoLangConfig
from echolang.languages import get_language
from echolang.utils import (
    ALLOWED_IMAGE_EXTENSIONS,
    check_internet_connectivity,
    get_logger,
    validate_upload,
)

logger = get_logger("echolang.ocr")

# Streamlit Cloud / low-RAM: keep longest side under this before OCR
_MAX_OCR_SIDE = 1600
_MIN_OCR_SIDE = 600


@dataclass
class OCRResult:
    success: bool
    extracted_text: str
    backend: str = ""
    blocks: list[dict[str, Any]] = field(default_factory=list)
    average_confidence: float | None = None
    error: str = ""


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

    def _preprocess_image(self, image_bytes: bytes) -> Image.Image:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        longest = max(w, h)
        # Upscale tiny images for accuracy
        if longest < _MIN_OCR_SIDE:
            scale = _MIN_OCR_SIDE / float(longest)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        # Downscale huge images to avoid OOM on Streamlit Cloud
        elif longest > _MAX_OCR_SIDE:
            scale = _MAX_OCR_SIDE / float(longest)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            logger.info("Downscaled OCR image from %dx%d to %dx%d", w, h, img.size[0], img.size[1])
        return img

    def extract_text(
        self,
        image_bytes: bytes,
        *,
        filename: str = "upload.png",
        lang_hint: str = "en",
        backend_override: str | None = None,
        offline_override: bool | None = None,
    ) -> OCRResult:
        """Validate image and extract readable text using EasyOCR or Tesseract."""
        ok, safe_name, err = validate_upload(
            filename, len(image_bytes), ALLOWED_IMAGE_EXTENSIONS, self.config.max_upload_mb
        )
        if not ok:
            return OCRResult(success=False, extracted_text="", error=err)

        try:
            pil_img = self._preprocess_image(image_bytes)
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

        # Cloud-friendly order:
        # - If user forces a backend, honor it (with fallback).
        # - If EasyOCR weights are not cached yet, try Tesseract first (lighter), then EasyOCR.
        # - If weights are cached, EasyOCR first.
        if pref == "easyocr":
            order = ["easyocr", "tesseract"]
        elif pref == "tesseract":
            order = ["tesseract", "easyocr"]
        elif not easyocr_cached and tesseract_ok:
            order = ["tesseract", "easyocr"]
        else:
            order = ["easyocr", "tesseract"]

        errors: list[str] = []
        for backend in order:
            try:
                if backend == "easyocr":
                    res = self._run_easyocr(pil_img, lang_hint=lang_hint, offline_only=offline_only)
                elif backend == "tesseract":
                    res = self._run_tesseract(pil_img, lang_hint=lang_hint)
                else:
                    continue
            except MemoryError:
                errors.append(
                    f"{backend}: Out of memory. Use a smaller image or choose OCR Engine = Tesseract."
                )
                continue
            except Exception as exc:
                errors.append(f"{backend}: {exc}")
                continue

            if res.success:
                logger.info(
                    "OCR extracted %d chars from %s via %s",
                    len(res.extracted_text),
                    safe_name,
                    backend,
                )
                return res
            errors.append(f"{backend}: {res.error}")

        tip = (
            " Tips: (1) Try a clearer, well-lit photo of printed text. "
            "(2) In the OCR Engine dropdown choose Tesseract if available. "
            "(3) On Streamlit Cloud, first EasyOCR run must download models — wait and retry once. "
            "(4) Avoid very large images (over ~4 MP)."
        )
        return OCRResult(
            success=False,
            extracted_text="",
            error=(" | ".join(errors) if errors else "No OCR engine is available.") + tip,
        )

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
                error="easyocr is not installed. Add easyocr to requirements.txt and redeploy.",
            )

        spec = get_language(lang_hint)
        ocr_lang = spec.easyocr_code if (spec and spec.easyocr_code) else "en"
        # EasyOCR needs at least one language; keep English as helper for mixed signs
        langs = ["en"] if ocr_lang == "en" else [ocr_lang, "en"]
        # Some Indian languages are not in EasyOCR — fall back to English only
        if ocr_lang not in {
            "en", "hi", "bn", "ta", "te", "kn", "mr", "ur", "ar", "ja", "es", "fr", "de",
        }:
            langs = ["en"]
            logger.info("EasyOCR has no code for hint=%s; using English reader", lang_hint)

        key = tuple(langs)
        model_dir = self._easyocr_model_dir()

        if offline_only and not any(model_dir.glob("*.pth")):
            return OCRResult(
                success=False,
                extracted_text="",
                error="Offline mode is on and EasyOCR weights are not downloaded locally.",
            )

        if not offline_only and not any(model_dir.glob("*.pth")):
            if not check_internet_connectivity("github.com", 443, timeout=3.0):
                return OCRResult(
                    success=False,
                    extracted_text="",
                    error=(
                        "EasyOCR models are not cached and the app cannot reach github.com "
                        "to download them. Disable Offline Mode, or install Tesseract on the host."
                    ),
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
                    error="No readable text detected in the image. Try a sharper photo with higher contrast.",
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
                error="Out of memory while running EasyOCR. Use a smaller image or Tesseract.",
            )
        except Exception as exc:
            msg = str(exc)
            if "CUDA" in msg or "cuda" in msg:
                msg = "GPU/CUDA error (cloud hosts are CPU-only). Retry with gpu disabled path."
            return OCRResult(
                success=False,
                extracted_text="",
                backend="easyocr",
                error=msg,
            )

    def _run_tesseract(self, image: Image.Image, *, lang_hint: str) -> OCRResult:
        if not self._is_tesseract_available():
            return OCRResult(
                success=False,
                extracted_text="",
                error=(
                    "Tesseract binary is not installed on this host "
                    "(common on Streamlit Community Cloud). "
                    "Use EasyOCR, or add packages.txt with 'tesseract-ocr' for Cloud builds."
                ),
            )
        try:
            import pytesseract

            if self.config.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.config.tesseract_cmd

            spec = get_language(lang_hint)
            tess_lang = spec.tesseract_code if (spec and spec.tesseract_code) else "eng"
            try:
                text = pytesseract.image_to_string(image, lang=tess_lang).strip()
            except Exception:
                # Language pack may be missing; fall back to English
                text = pytesseract.image_to_string(image, lang="eng").strip()

            if not text:
                return OCRResult(
                    success=False,
                    extracted_text="",
                    backend="tesseract",
                    error="No readable text detected by Tesseract.",
                )
            return OCRResult(
                success=True,
                extracted_text=text,
                backend="tesseract",
            )
        except Exception as exc:
            return OCRResult(
                success=False,
                extracted_text="",
                backend="tesseract",
                error=str(exc),
            )
