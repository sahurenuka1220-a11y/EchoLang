"""Tests for configuration, validation, sanitization, chunking, and temp cleanup."""

from __future__ import annotations

import os
import time
from pathlib import Path

from echolang.config import EchoLangConfig
from echolang.utils import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    build_meaningful_audio_filename,
    chunk_text,
    cleanup_stale_temp_files,
    normalized_text_similarity,
    safe_temp_file,
    sanitize_filename,
    validate_upload,
)


def test_config_directories_and_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "custom_storage"))
    monkeypatch.setenv("ECHOLANG_OFFLINE_MODE", "true")
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    assert cfg.offline_mode is True
    assert cfg.audio_dir.exists()
    assert cfg.temp_dir.exists()
    assert cfg.models_dir.exists()


def test_sanitize_and_validate_upload() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("   ") == "file"

    ok, name, err = validate_upload("report.pdf", 1024, ALLOWED_DOCUMENT_EXTENSIONS, max_mb=5)
    assert ok is True
    assert name == "report.pdf"
    assert err == ""

    ok_bad_ext, _, err_ext = validate_upload("script.exe", 512, ALLOWED_DOCUMENT_EXTENSIONS, max_mb=5)
    assert ok_bad_ext is False
    assert "Unsupported file type" in err_ext

    ok_big, _, err_big = validate_upload("big.txt", 10 * 1024 * 1024, ALLOWED_DOCUMENT_EXTENSIONS, max_mb=2)
    assert ok_big is False
    assert "maximum allowed size" in err_big


def test_chunk_text_long_input() -> None:
    sentence = "Accessibility empowers people across every language and community. "
    long_text = sentence * 20
    chunks = chunk_text(long_text, max_chars=200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_safe_temp_file_and_cleanup(tmp_path: Path) -> None:
    with safe_temp_file(tmp_path, suffix=".txt", initial_bytes=b"hello") as tmp:
        assert tmp.exists()
        assert tmp.read_bytes() == b"hello"
    assert not tmp.exists()

    stale = tmp_path / "stale.tmp"
    stale.write_text("old", encoding="utf-8")
    old_time = time.time() - 7200
    os.utime(stale, (old_time, old_time))
    removed = cleanup_stale_temp_files(tmp_path, max_age_minutes=30)
    assert removed == 1
    assert not stale.exists()


def test_audio_filename_and_similarity() -> None:
    fname = build_meaningful_audio_filename("en", "hi", "Namaste world", ext="mp3")
    assert fname.startswith("echolang_en_to_hi_")
    assert fname.endswith(".mp3")
    assert normalized_text_similarity("hello world", "hello world") == 1.0
    assert normalized_text_similarity("good morning", "completely unrelated") < 0.3
