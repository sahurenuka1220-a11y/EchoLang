"""Safe QR code generation for translated text and local or configured audio sharing."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from urllib.parse import urlencode

from echolang.config import EchoLangConfig


@dataclass
class QRShareResult:
    success: bool
    png_bytes: bytes = b""
    payload_text: str = ""
    mode: str = ""
    notice: str = ""
    error: str = ""


def build_qr_payload(
    *,
    translated_text: str,
    source_text: str = "",
    source_lang: str = "en",
    target_lang: str = "hi",
    audio_filename: str = "",
    config: EchoLangConfig | None = None,
    include_source: bool = False,
) -> tuple[str, str, str]:
    """Construct an honest QR payload without ever inventing fake public URLs.

    Returns (payload_string, mode_label, user_notice).
    """
    base_url = config.public_base_url.rstrip("/") if (config and config.public_base_url) else ""
    cleaned_translation = translated_text.strip()

    if base_url and audio_filename:
        params = urlencode(
            {
                "file": audio_filename,
                "src": source_lang,
                "tgt": target_lang,
            }
        )
        url = f"{base_url}/audio?{params}"
        payload = f"{cleaned_translation}\n\nAudio: {url}"
        if len(payload) > 900:
            payload = url
        return (
            payload,
            "hosted_url",
            f"QR encodes your configured public host link ({base_url}).",
        )

    if include_source and source_text.strip():
        packet = {
            "app": "EchoLang 2.0",
            "src_lang": source_lang,
            "tgt_lang": target_lang,
            "source": source_text.strip()[:350],
            "translation": cleaned_translation[:550],
        }
        if audio_filename:
            packet["local_audio_file"] = audio_filename
        return (
            json.dumps(packet, ensure_ascii=False),
            "bilingual_card",
            "QR encodes the bilingual text directly (no public URL generated because ECHOLANG_PUBLIC_BASE_URL is not configured).",
        )

    text_payload = cleaned_translation[:900]
    if audio_filename:
        note = (
            f"QR encodes the translated text directly. Local audio file '{audio_filename}' "
            "is saved on this device; configure ECHOLANG_PUBLIC_BASE_URL to embed a hosted audio link."
        )
    else:
        note = "QR encodes the translated text directly for offline scanning."
    return text_payload, "text_only", note


def generate_qr_code(
    *,
    translated_text: str,
    source_text: str = "",
    source_lang: str = "en",
    target_lang: str = "hi",
    audio_filename: str = "",
    config: EchoLangConfig | None = None,
    include_source: bool = False,
) -> QRShareResult:
    """Render a high-contrast PNG QR code in memory."""
    if not translated_text or not translated_text.strip():
        return QRShareResult(success=False, error="No translated text available to encode.")

    try:
        import qrcode
        from qrcode.constants import ERROR_CORRECT_M
    except ImportError:
        return QRShareResult(success=False, error="qrcode / Pillow packages are not installed.")

    payload, mode, notice = build_qr_payload(
        translated_text=translated_text,
        source_text=source_text,
        source_lang=source_lang,
        target_lang=target_lang,
        audio_filename=audio_filename,
        config=config,
        include_source=include_source,
    )

    try:
        qr = qrcode.QRCode(
            version=None,
            error_correction=ERROR_CORRECT_M,
            box_size=8,
            border=3,
        )
        qr.add_data(payload)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0B1226", back_color="#FFFFFF").convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return QRShareResult(
            success=True,
            png_bytes=buf.getvalue(),
            payload_text=payload,
            mode=mode,
            notice=notice,
        )
    except Exception as exc:
        return QRShareResult(success=False, error=f"Failed to generate QR code: {exc}")
