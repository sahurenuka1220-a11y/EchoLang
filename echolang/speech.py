"""Whisper speech recognition engine with pure-Python audio decoding fallback."""

from __future__ import annotations

import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from echolang.config import EchoLangConfig
from echolang.utils import check_internet_connectivity, get_logger, safe_temp_file

logger = get_logger("echolang.speech")

WHISPER_SAMPLE_RATE = 16000


@dataclass
class SpeechRecognitionResult:
    success: bool
    text: str
    detected_lang: str = ""
    language_confidence: float | None = None
    duration_sec: float = 0.0
    segments: list[dict[str, Any]] = field(default_factory=list)
    model_size: str = ""
    error: str = ""


def load_audio_mono_16k(audio_path: Path) -> tuple[np.ndarray, float]:
    """Decode WAV/MP3/M4A/OGG/WEBM into 16kHz mono float32 waveform without requiring system ffmpeg."""
    # Fast path for standard uncompressed PCM WAV
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
            if sampwidth == 2:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            elif sampwidth == 1:
                samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)
            duration = len(samples) / float(framerate or WHISPER_SAMPLE_RATE)
            if framerate != WHISPER_SAMPLE_RATE and len(samples) > 0:
                from scipy.signal import resample_poly
                from math import gcd

                g = gcd(WHISPER_SAMPLE_RATE, framerate)
                samples = resample_poly(samples, WHISPER_SAMPLE_RATE // g, framerate // g).astype(
                    np.float32
                )
            return np.clip(samples, -1.0, 1.0), round(duration, 2)
        except Exception:
            pass

    # General path using PyAV (bundles FFmpeg codecs in Python wheel)
    try:
        import av

        resampler = av.AudioResampler(format="flt", layout="mono", rate=WHISPER_SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        with av.open(str(audio_path)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise RuntimeError("No audio stream found in uploaded file.")
            for frame in container.decode(stream):
                out_frames = resampler.resample(frame)
                for out_frame in out_frames:
                    arr = out_frame.to_ndarray().reshape(-1).astype(np.float32)
                    chunks.append(arr)
        if not chunks:
            return np.zeros(0, dtype=np.float32), 0.0
        waveform = np.concatenate(chunks)
        duration = len(waveform) / float(WHISPER_SAMPLE_RATE)
        return np.clip(waveform, -1.0, 1.0), round(duration, 2)
    except ImportError:
        # Fallback to whisper's built-in loader (requires system ffmpeg)
        import whisper

        waveform = whisper.load_audio(str(audio_path))
        duration = len(waveform) / float(WHISPER_SAMPLE_RATE)
        return waveform, round(duration, 2)


class SpeechRecognizer:
    """Whisper-based automatic speech recognition with safe model caching."""

    def __init__(self, config: EchoLangConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}

    def _whisper_cache_dir(self) -> Path:
        path = self.config.models_dir / "whisper"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def is_model_cached(self, model_size: str) -> bool:
        cache_dir = self._whisper_cache_dir()
        return any(cache_dir.glob(f"{model_size}*.pt"))

    def _load_model(self, model_size: str, offline_only: bool) -> Any:
        with self._lock:
            if model_size in self._models:
                return self._models[model_size]

        try:
            import torch
            import whisper
        except ImportError as exc:
            raise RuntimeError(
                "openai-whisper / torch is not installed. Run: pip install -r requirements.txt"
            ) from exc

        cache_dir = self._whisper_cache_dir()
        if offline_only and not self.is_model_cached(model_size):
            raise RuntimeError(
                f"Offline mode is enabled and Whisper '{model_size}' model is not cached locally."
            )
        if not offline_only and not self.is_model_cached(model_size):
            if not check_internet_connectivity("openaipublic.azureedge.net", 443, timeout=3.0):
                raise RuntimeError(
                    f"Cannot download Whisper '{model_size}' model without internet access."
                )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = whisper.load_model(model_size, device=device, download_root=str(cache_dir))
        with self._lock:
            self._models[model_size] = model
        return model

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "recording.wav",
        language_hint: str | None = None,
        model_size: str | None = None,
        offline_override: bool | None = None,
    ) -> SpeechRecognitionResult:
        """Transcribe uploaded/recorded audio bytes safely using a temporary file."""
        if not audio_bytes:
            return SpeechRecognitionResult(
                success=False, text="", error="Audio input is empty."
            )

        suffix = Path(filename).suffix.lower() or ".wav"
        chosen_size = (model_size or self.config.whisper_model_size).strip()
        offline_only = (
            self.config.offline_mode if offline_override is None else offline_override
        )

        try:
            with safe_temp_file(self.config.temp_dir, suffix=suffix, initial_bytes=audio_bytes) as tmp:
                waveform, duration_sec = load_audio_mono_16k(tmp)
                if len(waveform) == 0:
                    return SpeechRecognitionResult(
                        success=False,
                        text="",
                        duration_sec=0.0,
                        error="Decoded audio contains no samples.",
                    )
                model = self._load_model(chosen_size, offline_only=offline_only)
                kwargs: dict[str, Any] = {"fp16": False}
                if language_hint and language_hint != "auto":
                    kwargs["language"] = language_hint

                # Detect language probability honestly from the first 30s spectrogram when auto
                lang_conf: float | None = None
                try:
                    import torch
                    import whisper

                    padded = whisper.pad_or_trim(waveform)
                    mel = whisper.log_mel_spectrogram(padded).to(model.device)
                    _, probs = model.detect_language(mel)
                    if probs:
                        top_lang = max(probs, key=probs.get)
                        lang_conf = round(float(probs[top_lang]), 3)
                except Exception:
                    lang_conf = None

                result = model.transcribe(waveform, **kwargs)
                text = (result.get("text") or "").strip()
                detected_lang = (result.get("language") or language_hint or "").strip().lower()
                segments = [
                    {
                        "start": round(float(seg.get("start", 0.0)), 2),
                        "end": round(float(seg.get("end", 0.0)), 2),
                        "text": str(seg.get("text", "")).strip(),
                    }
                    for seg in result.get("segments", [])
                ]
                if not text:
                    return SpeechRecognitionResult(
                        success=False,
                        text="",
                        detected_lang=detected_lang,
                        language_confidence=lang_conf,
                        duration_sec=duration_sec,
                        model_size=chosen_size,
                        error="No speech could be recognized from the audio.",
                    )
                logger.info(
                    "Whisper transcription complete (lang=%s, duration=%.2fs, model=%s)",
                    detected_lang or "unknown",
                    duration_sec,
                    chosen_size,
                )
                return SpeechRecognitionResult(
                    success=True,
                    text=text,
                    detected_lang=detected_lang,
                    language_confidence=lang_conf,
                    duration_sec=duration_sec,
                    segments=segments,
                    model_size=chosen_size,
                )
        except Exception as exc:
            logger.warning("Whisper transcription failed: %s", exc)
            return SpeechRecognitionResult(
                success=False,
                text="",
                model_size=chosen_size,
                error=str(exc),
            )
