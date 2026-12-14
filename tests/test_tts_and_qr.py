"""Tests for TTS offline guards, PyAV playback speed adjustment, and safe QR generation."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.qr_share import generate_qr_code
from echolang.tts import TTSEngine, adjust_audio_playback_speed


def _write_test_wav(path: Path, duration_sec: float = 1.0, sr: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(int(sr * duration_sec)):
            sample = int(10000 * math.sin(2.0 * math.pi * 440.0 * (i / sr)))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))


def test_gtts_refuses_offline_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    db = DatabaseManager(cfg.db_path)
    tts = TTSEngine(cfg, db)

    res = tts.synthesize(
        "नमस्ते",
        lang_code="hi",
        engine_pref="gtts",
        offline_override=True,
    )
    assert res.success is False
    assert "offline" in res.error.lower() or "internet" in res.error.lower()


def test_playback_speed_adjustment_with_pyav_or_wav_fallback(tmp_path: Path) -> None:
    src_wav = tmp_path / "input.wav"
    out_wav = tmp_path / "fast.wav"
    _write_test_wav(src_wav, duration_sec=1.2)

    ok, err = adjust_audio_playback_speed(src_wav, out_wav, speed=1.5)
    assert ok is True, err
    assert out_wav.exists()
    assert out_wav.stat().st_size > 0
    with wave.open(str(out_wav), "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    assert 0.7 <= dur <= 0.9


def test_qr_code_never_invents_fake_urls(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("ECHOLANG_PUBLIC_BASE_URL", "")
    cfg_no_url = EchoLangConfig()
    qr1 = generate_qr_code(
        translated_text="नमस्ते दुनिया",
        source_text="Hello world",
        source_lang="en",
        target_lang="hi",
        audio_filename="local_sample.mp3",
        config=cfg_no_url,
    )
    assert qr1.success is True
    assert qr1.mode == "text_only"
    assert "http://" not in qr1.payload_text and "https://" not in qr1.payload_text
    assert qr1.png_bytes.startswith(b"\x89PNG")

    monkeypatch.setenv("ECHOLANG_PUBLIC_BASE_URL", "https://echolang.example.org")
    cfg_with_url = EchoLangConfig()
    qr2 = generate_qr_code(
        translated_text="नमस्ते दुनिया",
        source_text="Hello world",
        source_lang="en",
        target_lang="hi",
        audio_filename="local_sample.mp3",
        config=cfg_with_url,
    )
    assert qr2.success is True
    assert qr2.mode == "hosted_url"
    assert "https://echolang.example.org/audio" in qr2.payload_text
