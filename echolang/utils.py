"""Shared utility helpers for validation, sanitization, chunking, and safe logging."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import socket
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Sequence


ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured logger that avoids emitting raw user text."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def sanitize_filename(name: str, fallback: str = "file") -> str:
    """Sanitize a filename to prevent path traversal and invalid OS characters."""
    base = Path(name).name.strip()
    cleaned = _FILENAME_SAFE_RE.sub("_", base).strip("._")
    if not cleaned:
        return fallback
    return cleaned[:120]


def sha256_text(text: str) -> str:
    """Return a deterministic SHA-256 hex digest for text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_hash(text: str, length: int = 10) -> str:
    """Return a short hash prefix suitable for filenames."""
    return sha256_text(text)[:length]


def validate_upload(
    filename: str,
    size_bytes: int,
    allowed_extensions: Iterable[str],
    max_mb: int = 20,
) -> tuple[bool, str, str]:
    """Validate uploaded file extension and size.

    Returns (is_valid, sanitized_name, error_message).
    """
    safe_name = sanitize_filename(filename or "upload")
    ext = Path(safe_name).suffix.lower()
    allowed = {e.lower() for e in allowed_extensions}
    if ext not in allowed:
        return (
            False,
            safe_name,
            f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(sorted(allowed))}.",
        )
    if size_bytes <= 0:
        return False, safe_name, "Uploaded file is empty."
    max_bytes = max_mb * 1024 * 1024
    if size_bytes > max_bytes:
        return (
            False,
            safe_name,
            f"File exceeds maximum allowed size of {max_mb} MB.",
        )
    return True, safe_name, ""


@contextmanager
def safe_temp_file(
    temp_dir: Path,
    suffix: str = "",
    initial_bytes: bytes | None = None,
) -> Iterator[Path]:
    """Create a temporary file inside temp_dir and delete it on exit."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(suffix=suffix, dir=str(temp_dir))
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as handle:
            if initial_bytes is not None:
                handle.write(initial_bytes)
        yield path
    finally:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass


def cleanup_stale_temp_files(temp_dir: Path, max_age_minutes: int = 60) -> int:
    """Delete leftover temporary files older than max_age_minutes."""
    if not temp_dir.exists():
        return 0
    cutoff = time.time() - (max_age_minutes * 60)
    removed = 0
    for item in temp_dir.iterdir():
        try:
            if item.is_file() and item.stat().st_mtime < cutoff:
                item.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def chunk_text(text: str, max_chars: int = 420) -> list[str]:
    """Split long text into sentence-aligned chunks under max_chars."""
    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]
    chunks: list[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        current = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                words = sent.split()
                word_buf = ""
                for word in words:
                    if len(word) > max_chars:
                        if word_buf:
                            chunks.append(word_buf)
                            word_buf = ""
                        for i in range(0, len(word), max_chars):
                            chunks.append(word[i : i + max_chars])
                    elif not word_buf:
                        word_buf = word
                    elif len(word_buf) + 1 + len(word) <= max_chars:
                        word_buf = f"{word_buf} {word}"
                    else:
                        chunks.append(word_buf)
                        word_buf = word
                if word_buf:
                    chunks.append(word_buf)
                continue

            candidate = sent if not current else f"{current} {sent}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sent
        if current:
            chunks.append(current)

    return chunks


def check_internet_connectivity(host: str = "huggingface.co", port: int = 443, timeout: float = 2.0) -> bool:
    """Check TCP connectivity to a public endpoint without transferring sensitive data."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def build_meaningful_audio_filename(
    source_lang: str,
    target_lang: str,
    text_sample: str,
    ext: str = "mp3",
) -> str:
    """Generate a descriptive, collision-resistant filename for synthesized speech."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    digest = short_hash(f"{source_lang}:{target_lang}:{text_sample}", length=8)
    src_clean = sanitize_filename(source_lang, "auto")
    tgt_clean = sanitize_filename(target_lang, "lang")
    ext_clean = ext.lstrip(".").lower() or "mp3"
    return f"echolang_{src_clean}_to_{tgt_clean}_{stamp}_{digest}.{ext_clean}"


def normalized_text_similarity(a: str, b: str) -> float:
    """Compute token Jaccard + character overlap similarity in [0.0, 1.0]."""
    a_norm = re.sub(r"[^\w\s]", "", a.lower()).strip()
    b_norm = re.sub(r"[^\w\s]", "", b.lower()).strip()
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    tokens_a = set(a_norm.split())
    tokens_b = set(b_norm.split())
    if not tokens_a or not tokens_b:
        return 0.0
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    # Character bigram Dice for short phrases
    def bigrams(s: str) -> Sequence[str]:
        return [s[i : i + 2] for i in range(max(len(s) - 1, 0))] or [s]

    bg_a = set(bigrams(a_norm))
    bg_b = set(bigrams(b_norm))
    dice = (2.0 * len(bg_a & bg_b)) / (len(bg_a) + len(bg_b))
    return round(0.55 * jaccard + 0.45 * dice, 4)
