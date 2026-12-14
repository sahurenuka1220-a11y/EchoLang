"""Text-to-Speech engine supporting gTTS (online), Piper & pyttsx3 (offline), and speed control."""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.languages import (
    check_gtts_compatibility,
    get_installed_piper_voices,
    get_language,
    is_piper_available,
)
from echolang.utils import (
    build_meaningful_audio_filename,
    check_internet_connectivity,
    get_logger,
    safe_temp_file,
    sha256_text,
)

logger = get_logger("echolang.tts")


@dataclass
class TTSResult:
    success: bool
    audio_id: int | None = None
    file_path: Path | None = None
    filename: str = ""
    engine: str = ""
    voice_name: str = "default"
    playback_speed: float = 1.0
    tts_slow: bool = False
    duration_sec: float | None = None
    file_size_bytes: int = 0
    is_offline_capable: bool = False
    error: str = ""


def _estimate_duration_sec(audio_path: Path) -> float | None:
    """Measure audio duration without external tools."""
    try:
        if audio_path.suffix.lower() == ".wav":
            with wave.open(str(audio_path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                return round(frames / float(rate), 2) if rate else None
        import av

        with av.open(str(audio_path)) as container:
            if container.duration:
                return round(float(container.duration) / 1_000_000.0, 2)
    except Exception:
        pass
    return None


def adjust_audio_playback_speed(
    source_path: Path, output_path: Path, speed: float = 1.0
) -> tuple[bool, str]:
    """Create a pitch-preserving speed-adjusted audio file using PyAV atempo filter.

    Clearly separate from regenerating TTS: this post-processes an existing audio file.
    """
    clamped = max(0.5, min(2.0, float(speed)))
    if abs(clamped - 1.0) < 0.02:
        if source_path != output_path:
            shutil.copyfile(source_path, output_path)
        return True, ""

    try:
        import av

        with av.open(str(source_path)) as in_container:
            in_stream = next((s for s in in_container.streams if s.type == "audio"), None)
            if in_stream is None:
                return False, "No audio stream found for speed adjustment."

            sample_rate = in_stream.codec_context.sample_rate or 24000
            layout = in_stream.codec_context.layout.name if in_stream.codec_context.layout else "mono"

            graph = av.filter.Graph()
            abuffer = graph.add(
                "abuffer",
                args=f"time_base=1/{sample_rate}:sample_rate={sample_rate}:sample_fmt=fltp:channel_layout={layout}",
            )
            atempo = graph.add("atempo", args=f"{clamped:.2f}")
            abuffersink = graph.add("abuffersink")
            abuffer.link_to(atempo)
            atempo.link_to(abuffersink)
            graph.configure()

            codec_name = "libmp3lame" if output_path.suffix.lower() == ".mp3" else "pcm_s16le"
            with av.open(str(output_path), mode="w") as out_container:
                out_stream = out_container.add_stream(codec_name, rate=sample_rate)
                if hasattr(out_stream, "layout"):
                    out_stream.layout = layout

                resampler = av.AudioResampler(format="fltp", layout=layout, rate=sample_rate)
                for frame in in_container.decode(in_stream):
                    for r_frame in resampler.resample(frame):
                        graph.push(r_frame)
                        while True:
                            try:
                                filtered = graph.pull()
                            except Exception:
                                break
                            for packet in out_stream.encode(filtered):
                                out_container.mux(packet)
                graph.push(None)
                while True:
                    try:
                        filtered = graph.pull()
                    except Exception:
                        break
                    for packet in out_stream.encode(filtered):
                        out_container.mux(packet)
                for packet in out_stream.encode(None):
                    out_container.mux(packet)
        return True, ""
    except Exception as exc:
        # Pure-Python WAV fallback using wave + numpy + scipy when PyAV DLLs are unavailable/blocked
        if source_path.suffix.lower() == ".wav" and output_path.suffix.lower() == ".wav":
            try:
                import numpy as np
                from scipy.signal import resample

                with wave.open(str(source_path), "rb") as wf:
                    channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    rate = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                if sampwidth == 2 and rate > 0 and len(raw) > 0:
                    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                    if channels > 1:
                        data = data.reshape(-1, channels).mean(axis=1)
                    target_len = max(1, int(round(len(data) / clamped)))
                    stretched = np.clip(resample(data, target_len), -32768, 32767).astype(np.int16)
                    with wave.open(str(output_path), "wb") as out_wf:
                        out_wf.setnchannels(1)
                        out_wf.setsampwidth(2)
                        out_wf.setframerate(rate)
                        out_wf.writeframes(stretched.tobytes())
                    return True, ""
            except Exception as wav_exc:
                return False, f"Playback speed adjustment failed ({exc}; WAV fallback: {wav_exc})"
        return False, f"Playback speed adjustment failed: {exc}"


def _convert_wav_to_mp3(wav_path: Path, mp3_path: Path) -> bool:
    """Convert a WAV file to MP3 using PyAV so offline engines also produce downloadable MP3s."""
    try:
        import av

        with av.open(str(wav_path)) as in_c:
            in_s = next((s for s in in_c.streams if s.type == "audio"), None)
            if in_s is None:
                return False
            rate = in_s.codec_context.sample_rate or 22050
            layout = in_s.codec_context.layout.name if in_s.codec_context.layout else "mono"
            with av.open(str(mp3_path), mode="w") as out_c:
                out_s = out_c.add_stream("libmp3lame", rate=rate)
                if hasattr(out_s, "layout"):
                    out_s.layout = layout
                resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
                for frame in in_c.decode(in_s):
                    for rf in resampler.resample(frame):
                        for pkt in out_s.encode(rf):
                            out_c.mux(pkt)
                for pkt in out_s.encode(None):
                    out_c.mux(pkt)
        return mp3_path.exists() and mp3_path.stat().st_size > 0
    except Exception:
        return False


class TTSEngine:
    """Unified Text-to-Speech coordinator supporting online gTTS and offline Piper / pyttsx3."""

    def __init__(self, config: EchoLangConfig, db: DatabaseManager) -> None:
        self.config = config
        self.db = db

    def list_available_voices(self) -> dict[str, Any]:
        """Inspect currently available TTS backends and local offline voices."""
        piper_voices = [v.name for v in get_installed_piper_voices(self.config.piper_dir)]
        pyttsx3_voices: list[dict[str, str]] = []
        try:
            import pyttsx3

            engine = pyttsx3.init()
            for v in engine.getProperty("voices") or []:
                pyttsx3_voices.append({"id": str(v.id), "name": str(v.name)})
            engine.stop()
        except Exception:
            pass

        return {
            "gtts_accents": {
                "com": "Standard Global (com)",
                "co.in": "India English / Regional (co.in)",
                "co.uk": "United Kingdom (co.uk)",
                "es": "Spanish Accent (es)",
                "fr": "French Accent (fr)",
                "de": "German Accent (de)",
            },
            "piper_installed": is_piper_available(self.config.piper_binary),
            "piper_voices": piper_voices,
            "pyttsx3_voices": pyttsx3_voices,
        }

    def synthesize(
        self,
        text: str,
        *,
        lang_code: str,
        source_lang: str = "en",
        engine_pref: str | None = None,
        offline_override: bool | None = None,
        accent_tld: str = "com",
        tts_slow: bool = False,
        playback_speed: float = 1.0,
        piper_voice: str = "",
        pyttsx3_voice: str = "",
    ) -> TTSResult:
        """Generate speech, optionally adjust playback speed, save MP3/WAV, and record metadata."""
        cleaned = (text or "").strip()
        if not cleaned:
            return TTSResult(success=False, error="No text provided for speech synthesis.")

        spec = get_language(lang_code)
        if not spec:
            return TTSResult(success=False, error=f"Unsupported TTS language '{lang_code}'.")

        offline_only = (
            self.config.offline_mode if offline_override is None else offline_override
        )
        pref = (engine_pref or self.config.tts_backend).lower()

        if pref == "auto":
            order = ["piper", "pyttsx3"] if offline_only else ["gtts", "piper", "pyttsx3"]
        elif pref == "gtts":
            order = ["gtts"]
        elif pref == "piper":
            order = ["piper"]
        elif pref == "pyttsx3":
            order = ["pyttsx3"]
        else:
            order = ["gtts", "piper", "pyttsx3"]

        errors: list[str] = []
        for engine_name in order:
            if engine_name == "gtts":
                if offline_only:
                    errors.append("gTTS requires an active internet connection (cannot run in offline mode).")
                    continue
                res = self._synth_gtts(
                    cleaned,
                    lang_code=spec.code,
                    source_lang=source_lang,
                    accent_tld=accent_tld,
                    tts_slow=tts_slow,
                    playback_speed=playback_speed,
                )
            elif engine_name == "piper":
                res = self._synth_piper(
                    cleaned,
                    lang_code=spec.code,
                    source_lang=source_lang,
                    piper_voice=piper_voice,
                    tts_slow=tts_slow,
                    playback_speed=playback_speed,
                )
            elif engine_name == "pyttsx3":
                res = self._synth_pyttsx3(
                    cleaned,
                    lang_code=spec.code,
                    source_lang=source_lang,
                    pyttsx3_voice=pyttsx3_voice,
                    tts_slow=tts_slow,
                    playback_speed=playback_speed,
                )
            else:
                continue

            if res.success and res.file_path is not None:
                audio_id = self.db.insert_audio_metadata(
                    filename=res.filename,
                    file_path=str(res.file_path),
                    lang_code=spec.code,
                    tts_engine=res.engine,
                    voice_name=res.voice_name,
                    playback_speed=res.playback_speed,
                    tts_slow=res.tts_slow,
                    file_size_bytes=res.file_size_bytes,
                    duration_sec=res.duration_sec,
                    text_hash=sha256_text(cleaned),
                )
                res.audio_id = audio_id
                logger.info(
                    "TTS generated: lang=%s engine=%s size=%dB",
                    spec.code,
                    res.engine,
                    res.file_size_bytes,
                )
                return res
            errors.append(f"{engine_name}: {res.error}")

        return TTSResult(
            success=False,
            error=" | ".join(errors) if errors else "No compatible TTS engine available.",
        )

    def _synth_gtts(
        self,
        text: str,
        *,
        lang_code: str,
        source_lang: str,
        accent_tld: str,
        tts_slow: bool,
        playback_speed: float,
    ) -> TTSResult:
        ok, msg = check_gtts_compatibility(lang_code)
        if not ok:
            return TTSResult(success=False, error=msg)
        if not check_internet_connectivity("translate.google.com", 443, timeout=3.0):
            return TTSResult(
                success=False,
                error="gTTS could not reach translate.google.com (network offline or blocked).",
            )
        try:
            from gtts import gTTS

            spec = get_language(lang_code)
            assert spec is not None and spec.gtts_code is not None
            filename = build_meaningful_audio_filename(source_lang, lang_code, text, ext="mp3")
            out_path = self.config.audio_dir / filename

            with safe_temp_file(self.config.temp_dir, suffix=".mp3") as tmp_mp3:
                tts = gTTS(
                    text=text,
                    lang=spec.gtts_code,
                    tld=accent_tld or "com",
                    slow=tts_slow,
                )
                tts.save(str(tmp_mp3))
                if abs(playback_speed - 1.0) >= 0.02:
                    adj_ok, adj_err = adjust_audio_playback_speed(tmp_mp3, out_path, playback_speed)
                    if not adj_ok:
                        shutil.copyfile(tmp_mp3, out_path)
                        playback_speed = 1.0
                        logger.warning("Playback speed fallback to 1.0x: %s", adj_err)
                else:
                    shutil.copyfile(tmp_mp3, out_path)

            size = out_path.stat().st_size
            duration = _estimate_duration_sec(out_path)
            return TTSResult(
                success=True,
                file_path=out_path,
                filename=filename,
                engine="gtts",
                voice_name=f"gTTS ({accent_tld or 'com'})",
                playback_speed=playback_speed,
                tts_slow=tts_slow,
                duration_sec=duration,
                file_size_bytes=size,
                is_offline_capable=False,
            )
        except Exception as exc:
            return TTSResult(success=False, error=f"gTTS synthesis error: {exc}")

    def _synth_piper(
        self,
        text: str,
        *,
        lang_code: str,
        source_lang: str,
        piper_voice: str,
        tts_slow: bool,
        playback_speed: float,
    ) -> TTSResult:
        if not is_piper_available(self.config.piper_binary):
            return TTSResult(
                success=False,
                error="Piper binary is not installed or not on PATH.",
            )
        voices = get_installed_piper_voices(self.config.piper_dir)
        selected: Path | None = None
        if piper_voice:
            candidate = self.config.piper_dir / piper_voice
            if candidate.exists():
                selected = candidate
        if selected is None:
            for v in voices:
                if v.stem.lower().startswith(f"{lang_code}_") or v.stem.lower().startswith(f"{lang_code}-"):
                    selected = v
                    break
        if selected is None:
            return TTSResult(
                success=False,
                error=f"No Piper .onnx voice model found in {self.config.piper_dir} for '{lang_code}'.",
            )

        length_scale = 1.25 if tts_slow else 1.0
        try:
            with safe_temp_file(self.config.temp_dir, suffix=".wav") as tmp_wav:
                cmd = [
                    self.config.piper_binary,
                    "--model",
                    str(selected),
                    "--output_file",
                    str(tmp_wav),
                    "--length_scale",
                    f"{length_scale:.2f}",
                ]
                proc = subprocess.run(
                    cmd,
                    input=text.encode("utf-8"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size == 0:
                    err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
                    return TTSResult(success=False, error=f"Piper failed: {err_msg or 'unknown error'}")

                mp3_name = build_meaningful_audio_filename(source_lang, lang_code, text, ext="mp3")
                mp3_path = self.config.audio_dir / mp3_name
                if abs(playback_speed - 1.0) >= 0.02:
                    adj_ok, _ = adjust_audio_playback_speed(tmp_wav, mp3_path, playback_speed)
                    if adj_ok and mp3_path.exists():
                        out_path, out_name = mp3_path, mp3_name
                    else:
                        wav_name = build_meaningful_audio_filename(source_lang, lang_code, text, ext="wav")
                        out_path = self.config.audio_dir / wav_name
                        out_name = wav_name
                        shutil.copyfile(tmp_wav, out_path)
                        playback_speed = 1.0
                elif _convert_wav_to_mp3(tmp_wav, mp3_path):
                    out_path, out_name = mp3_path, mp3_name
                else:
                    wav_name = build_meaningful_audio_filename(source_lang, lang_code, text, ext="wav")
                    out_path = self.config.audio_dir / wav_name
                    out_name = wav_name
                    shutil.copyfile(tmp_wav, out_path)

            return TTSResult(
                success=True,
                file_path=out_path,
                filename=out_name,
                engine="piper",
                voice_name=selected.stem,
                playback_speed=playback_speed,
                tts_slow=tts_slow,
                duration_sec=_estimate_duration_sec(out_path),
                file_size_bytes=out_path.stat().st_size,
                is_offline_capable=True,
            )
        except Exception as exc:
            return TTSResult(success=False, error=f"Piper execution error: {exc}")

    def _synth_pyttsx3(
        self,
        text: str,
        *,
        lang_code: str,
        source_lang: str,
        pyttsx3_voice: str,
        tts_slow: bool,
        playback_speed: float,
    ) -> TTSResult:
        try:
            import pyttsx3
        except ImportError:
            return TTSResult(success=False, error="pyttsx3 is not installed.")

        try:
            engine = pyttsx3.init()
            if pyttsx3_voice:
                engine.setProperty("voice", pyttsx3_voice)
            base_rate = int(engine.getProperty("rate") or 180)
            if tts_slow:
                engine.setProperty("rate", max(100, int(base_rate * 0.72)))

            with safe_temp_file(self.config.temp_dir, suffix=".wav") as tmp_wav:
                engine.save_to_file(text, str(tmp_wav))
                engine.runAndWait()
                engine.stop()

                if not tmp_wav.exists() or tmp_wav.stat().st_size == 0:
                    return TTSResult(success=False, error="pyttsx3 produced an empty audio file.")

                mp3_name = build_meaningful_audio_filename(source_lang, lang_code, text, ext="mp3")
                mp3_path = self.config.audio_dir / mp3_name
                if abs(playback_speed - 1.0) >= 0.02:
                    adj_ok, _ = adjust_audio_playback_speed(tmp_wav, mp3_path, playback_speed)
                    if adj_ok and mp3_path.exists():
                        out_path, out_name = mp3_path, mp3_name
                    else:
                        wav_name = build_meaningful_audio_filename(source_lang, lang_code, text, ext="wav")
                        out_path = self.config.audio_dir / wav_name
                        out_name = wav_name
                        shutil.copyfile(tmp_wav, out_path)
                        playback_speed = 1.0
                elif _convert_wav_to_mp3(tmp_wav, mp3_path):
                    out_path, out_name = mp3_path, mp3_name
                else:
                    wav_name = build_meaningful_audio_filename(source_lang, lang_code, text, ext="wav")
                    out_path = self.config.audio_dir / wav_name
                    out_name = wav_name
                    shutil.copyfile(tmp_wav, out_path)

            return TTSResult(
                success=True,
                file_path=out_path,
                filename=out_name,
                engine="pyttsx3",
                voice_name=pyttsx3_voice or "system-default",
                playback_speed=playback_speed,
                tts_slow=tts_slow,
                duration_sec=_estimate_duration_sec(out_path),
                file_size_bytes=out_path.stat().st_size,
                is_offline_capable=True,
            )
        except Exception as exc:
            return TTSResult(success=False, error=f"pyttsx3 error: {exc}")
