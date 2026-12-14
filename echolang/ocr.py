"""OCR engine supporting EasyOCR (primary) and Tesseract (optional fallback)."""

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
from echolang.utils import ALLOWED_IMAGE_EXTENSIONS, check_internet_connectivity, get_logger, validate_upload

logger = get_logger("echolang.ocr")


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
        # Upscale very small images for better OCR accuracy
        w, h = img.size
        if max(w, h) < 600:
            scale = 2
            img = img.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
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
            return OCRResult(success=False, extracted_text="", error=f"Invalid image file: {exc}")

        pref = (backend_override or self.config.ocr_backend).lower()
        offline_only = self.config.offline_mode if offline_override is None else offline_override

        order = ["easyocr", "tesseract"] if pref == "auto" else [pref]
        if pref == "easyocr":
            order = ["easyocr", "tesseract"]
        elif pref == "tesseract":
            order = ["tesseract", "easyocr"]

        errors: list[str] = []
        for backend in order:
            if backend == "easyocr":
                res = self._run_easyocr(pil_img, lang_hint=lang_hint, offline_only=offline_only)
            elif backend == "tesseract":
                res = self._run_tesseract(pil_img, lang_hint=lang_hint)
            else:
                continue
            if res.success:
                logger.info("OCR extracted %d chars from %s via %s", len(res.extracted_text), safe_name, backend)
                return res
            errors.append(f"{backend}: {res.error}")

        return OCRResult(
            success=False,
            extracted_text="",
            error=" | ".join(errors) if errors else "No OCR engine is available.",
        )

    def _run_easyocr(
        self, image: Image.Image, *, lang_hint: str, offline_only: bool
    ) -> OCRResult:
        try:
            import easyocr
            import numpy as np
        except ImportError:
            return OCRResult(success=False, extracted_text="", error="easyocr is not installed.")

        spec = get_language(lang_hint)
        ocr_lang = spec.easyocr_code if (spec and spec.easyocr_code) else "en"
        langs = ["en"] if ocr_lang == "en" else [ocr_lang, "en"]
        key = tuple(langs)
        model_dir = self._easyocr_model_dir()

        if offline_only and not any(model_dir.glob("*.pth")):
            return OCRResult(
                success=False,
                extracted_text="",
                error="Offline mode active and EasyOCR weights are not downloaded locally.",
            )

        if not offline_only and not any(model_dir.glob("*.pth")):
            if not check_internet_connectivity("github.com", 443, timeout=3.0):
                return OCRResult(
                    success=False,
                    extracted_text="",
                    error="Cannot download EasyOCR models without internet connectivity.",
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
                    error="No readable text detected in the image.",
                )
            avg_conf = round(sum(confs) / len(confs), 3) if confs else None
            return OCRResult(
                success=True,
                extracted_text=joined,
                backend="easyocr",
                blocks=blocks,
                average_confidence=avg_conf,
            )
        except Exception as exc:
            return OCRResult(success=False, extracted_text="", backend="easyocr", error=str(exc))

    def _run_tesseract(self, image: Image.Image, *, lang_hint: str) -> OCRResult:
        if not self._is_tesseract_available():
            return OCRResult(
                success=False,
                extracted_text="",
                error="Tesseract binary is not installed or not configured in ECHOLANG_TESSERACT_CMD.",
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
            return OCRResult(success=False, extracted_text="", backend="tesseract", error=str(exc))
