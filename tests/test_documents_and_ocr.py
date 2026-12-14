"""Tests for document extraction/export (PDF, DOCX, TXT) and OCR validation."""

from __future__ import annotations

from pathlib import Path

from echolang.config import EchoLangConfig
from echolang.documents import (
    build_translated_docx_bytes,
    build_translated_txt_bytes,
    extract_document_text,
)
from echolang.ocr import OCREngine


def test_extract_sample_documents(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    samples = cfg.base_dir / "data" / "samples"

    for fname, expected_type in (
        ("sample_document.txt", "txt"),
        ("sample_document.docx", "docx"),
        ("sample_document.pdf", "pdf"),
    ):
        fpath = samples / fname
        res = extract_document_text(fpath.read_bytes(), fname, cfg)
        assert res.success is True, res.error
        assert res.file_type == expected_type
        assert len(res.text) > 30


def test_export_translated_txt_and_docx(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    cfg = EchoLangConfig()
    cfg.ensure_directories()

    txt_bytes, txt_name = build_translated_txt_bytes(
        original_filename="notice.pdf",
        source_lang="en",
        target_lang="hi",
        source_text="Platform 3 departure",
        translated_text="प्लेटफ़ॉर्म 3 प्रस्थान",
    )
    assert txt_name == "notice_translated_hi.txt"
    assert "प्लेटफ़ॉर्म 3 प्रस्थान" in txt_bytes.decode("utf-8")

    docx_bytes, docx_name = build_translated_docx_bytes(
        original_filename="notice.pdf",
        source_lang="en",
        target_lang="hi",
        source_text="Platform 3 departure",
        translated_text="प्लेटफ़ॉर्म 3 प्रस्थान",
    )
    assert docx_name == "notice_translated_hi.docx"
    ext = extract_document_text(docx_bytes, docx_name, cfg)
    assert ext.success is True
    assert "प्लेटफ़ॉर्म 3 प्रस्थान" in ext.text


def test_ocr_rejects_invalid_file_and_handles_offline(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    ocr = OCREngine(cfg)

    bad = ocr.extract_text(b"not-an-image", filename="bad.exe")
    assert bad.success is False
    assert "Unsupported file type" in bad.error

    sample_png = cfg.base_dir / "data" / "samples" / "sample_signage.png"
    res_off = ocr.extract_text(
        sample_png.read_bytes(),
        filename="sample_signage.png",
        backend_override="easyocr",
        offline_override=True,
    )
    # Without pre-downloaded weights in tmp storage, offline easyocr reports an honest error
    assert res_off.success is False
