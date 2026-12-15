"""Document extraction (PDF, DOCX, TXT) and translated document export."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from echolang.config import EchoLangConfig
from echolang.utils import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    get_logger,
    safe_temp_file,
    sanitize_filename,
    validate_upload,
)

logger = get_logger("echolang.documents")


@dataclass
class DocumentExtractionResult:
    success: bool
    filename: str
    file_type: str
    text: str
    page_or_section_count: int = 0
    char_count: int = 0
    error: str = ""


def extract_document_text(
    file_bytes: bytes,
    filename: str,
    config: EchoLangConfig,
) -> DocumentExtractionResult:
    """Validate and extract plain text from PDF, DOCX, or TXT files."""
    ok, safe_name, err = validate_upload(
        filename, len(file_bytes), ALLOWED_DOCUMENT_EXTENSIONS, config.max_upload_mb
    )
    if not ok:
        return DocumentExtractionResult(
            success=False, filename=safe_name, file_type="", text="", error=err
        )

    ext = Path(safe_name).suffix.lower()
    try:
        if ext == ".txt":
            text = _decode_txt_bytes(file_bytes)
            if not text.strip():
                return DocumentExtractionResult(
                    success=False,
                    filename=safe_name,
                    file_type="txt",
                    text="",
                    error="TXT document contains no readable text.",
                )
            return DocumentExtractionResult(
                success=True,
                filename=safe_name,
                file_type="txt",
                text=text.strip(),
                page_or_section_count=max(1, text.count("\n\n") + 1),
                char_count=len(text.strip()),
            )

        if ext == ".pdf":
            return _extract_pdf(file_bytes, safe_name, config.temp_dir)

        if ext == ".docx":
            return _extract_docx(file_bytes, safe_name)

        return DocumentExtractionResult(
            success=False,
            filename=safe_name,
            file_type=ext.lstrip("."),
            text="",
            error=f"Unsupported extension: {ext}",
        )
    except Exception as exc:
        logger.warning("Document extraction error for %s: %s", safe_name, exc)
        return DocumentExtractionResult(
            success=False,
            filename=safe_name,
            file_type=ext.lstrip("."),
            text="",
            error=f"Failed to parse document: {exc}",
        )


def _decode_txt_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_pdf(file_bytes: bytes, safe_name: str, temp_dir: Path) -> DocumentExtractionResult:
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[no-redef]
        except ImportError:
            return DocumentExtractionResult(
                success=False,
                filename=safe_name,
                file_type="pdf",
                text="",
                error="PyMuPDF (pymupdf) is not installed.",
            )

    with safe_temp_file(temp_dir, suffix=".pdf", initial_bytes=file_bytes) as tmp_pdf:
        doc = pymupdf.open(str(tmp_pdf))
        try:
            pages_text: list[str] = []
            for page in doc:
                txt = page.get_text("text").strip()
                if txt:
                    pages_text.append(txt)
            page_count = len(doc)
        finally:
            doc.close()

    combined = "\n\n".join(pages_text).strip()
    if not combined:
        return DocumentExtractionResult(
            success=False,
            filename=safe_name,
            file_type="pdf",
            text="",
            page_or_section_count=page_count,
            error="PDF contains no extractable text (it may be a scanned image PDF — try Camera/Image OCR).",
        )
    return DocumentExtractionResult(
        success=True,
        filename=safe_name,
        file_type="pdf",
        text=combined,
        page_or_section_count=page_count,
        char_count=len(combined),
    )


def _extract_docx(file_bytes: bytes, safe_name: str) -> DocumentExtractionResult:
    try:
        from docx import Document
    except ImportError:
        return DocumentExtractionResult(
            success=False,
            filename=safe_name,
            file_type="docx",
            text="",
            error="python-docx is not installed.",
        )

    doc = Document(io.BytesIO(file_bytes))
    blocks: list[str] = []

    # Headers / footers (often contain real content)
    try:
        for section in doc.sections:
            for hdr in (section.header, section.footer):
                for para in hdr.paragraphs:
                    txt = para.text.strip()
                    if txt:
                        blocks.append(txt)
    except Exception:
        pass

    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            blocks.append(txt)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if row_cells:
                blocks.append(" | ".join(row_cells))

    # Deduplicate consecutive identical lines while preserving order
    deduped: list[str] = []
    for b in blocks:
        if not deduped or deduped[-1] != b:
            deduped.append(b)
    blocks = deduped

    combined = "\n\n".join(blocks).strip()
    if not combined:
        return DocumentExtractionResult(
            success=False,
            filename=safe_name,
            file_type="docx",
            text="",
            error="DOCX document contains no readable paragraphs or tables.",
        )
    return DocumentExtractionResult(
        success=True,
        filename=safe_name,
        file_type="docx",
        text=combined,
        page_or_section_count=len(blocks),
        char_count=len(combined),
    )


def build_translated_txt_bytes(
    *,
    original_filename: str,
    source_lang: str,
    target_lang: str,
    source_text: str,
    translated_text: str,
    bilingual: bool = True,
) -> tuple[bytes, str]:
    """Build downloadable UTF-8 TXT bytes and sanitized filename."""
    stem = sanitize_filename(Path(original_filename).stem, "document")
    out_name = f"{stem}_translated_{target_lang}.txt"
    if bilingual:
        content = (
            f"EchoLang 2.0 Translated Document\n"
            f"Source File: {original_filename}\n"
            f"Languages: {source_lang} -> {target_lang}\n"
            f"{'=' * 60}\n\n"
            f"[TRANSLATED TEXT ({target_lang.upper()})]\n\n"
            f"{translated_text}\n\n"
            f"{'=' * 60}\n\n"
            f"[ORIGINAL TEXT ({source_lang.upper()})]\n\n"
            f"{source_text}\n"
        )
    else:
        content = translated_text
    return content.encode("utf-8"), out_name


def build_translated_docx_bytes(
    *,
    original_filename: str,
    source_lang: str,
    target_lang: str,
    source_text: str,
    translated_text: str,
    bilingual: bool = True,
) -> tuple[bytes, str]:
    """Build downloadable DOCX bytes with translated (and optional source) sections."""
    from docx import Document

    stem = sanitize_filename(Path(original_filename).stem, "document")
    out_name = f"{stem}_translated_{target_lang}.docx"

    doc = Document()
    doc.add_heading("EchoLang 2.0 — Translated Document", level=1)
    doc.add_paragraph(f"Original File: {original_filename} | Direction: {source_lang} -> {target_lang}")
    doc.add_heading(f"Translated Content ({target_lang.upper()})", level=2)
    for para in translated_text.split("\n"):
        if para.strip():
            doc.add_paragraph(para.strip())

    if bilingual:
        doc.add_heading(f"Original Content ({source_lang.upper()})", level=2)
        for para in source_text.split("\n"):
            if para.strip():
                doc.add_paragraph(para.strip())

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue(), out_name
