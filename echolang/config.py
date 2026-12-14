"""Environment-driven configuration for EchoLang 2.0."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class EchoLangConfig:
    """Immutable runtime configuration loaded from environment variables."""

    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = field(init=False)
    storage_dir: Path = field(init=False)
    audio_dir: Path = field(init=False)
    exports_dir: Path = field(init=False)
    temp_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    piper_dir: Path = field(init=False)
    db_path: Path = field(init=False)

    offline_mode: bool = field(default_factory=lambda: _env_bool("ECHOLANG_OFFLINE_MODE", False))
    translation_backend: str = field(
        default_factory=lambda: os.getenv("ECHOLANG_TRANSLATION_BACKEND", "auto").strip().lower()
    )
    tts_backend: str = field(
        default_factory=lambda: os.getenv("ECHOLANG_TTS_BACKEND", "auto").strip().lower()
    )
    ocr_backend: str = field(
        default_factory=lambda: os.getenv("ECHOLANG_OCR_BACKEND", "auto").strip().lower()
    )
    whisper_model_size: str = field(
        default_factory=lambda: os.getenv("ECHOLANG_WHISPER_MODEL", "base").strip()
    )
    nllb_fallback_model: str = field(
        default_factory=lambda: os.getenv(
            "ECHOLANG_NLLB_MODEL", "facebook/nllb-200-distilled-600M"
        ).strip()
    )
    summarizer_model: str = field(
        default_factory=lambda: os.getenv(
            "ECHOLANG_SUMMARIZER_MODEL", "sshleifer/distilbart-cnn-12-6"
        ).strip()
    )
    piper_binary: str = field(
        default_factory=lambda: os.getenv("ECHOLANG_PIPER_BIN", "piper").strip()
    )
    tesseract_cmd: str = field(
        default_factory=lambda: os.getenv("ECHOLANG_TESSERACT_CMD", "").strip()
    )
    public_base_url: str = field(
        default_factory=lambda: os.getenv("ECHOLANG_PUBLIC_BASE_URL", "").strip()
    )
    max_upload_mb: int = field(default_factory=lambda: _env_int("ECHOLANG_MAX_UPLOAD_MB", 50))
    max_text_chars: int = field(default_factory=lambda: _env_int("ECHOLANG_MAX_TEXT_CHARS", 100000))
    chunk_max_chars: int = field(default_factory=lambda: _env_int("ECHOLANG_CHUNK_MAX_CHARS", 420))
    request_timeout_sec: float = field(
        default_factory=lambda: _env_float("ECHOLANG_TIMEOUT_SEC", 15.0)
    )
    compute_roundtrip_default: bool = field(
        default_factory=lambda: _env_bool("ECHOLANG_ROUNDTRIP_CONFIDENCE", False)
    )
    temp_ttl_minutes: int = field(default_factory=lambda: _env_int("ECHOLANG_TEMP_TTL_MIN", 60))
    log_level: str = field(default_factory=lambda: os.getenv("ECHOLANG_LOG_LEVEL", "INFO").strip())

    def __post_init__(self) -> None:
        base = self.base_dir
        data_dir = Path(os.getenv("ECHOLANG_DATA_DIR", str(base / "data")))
        storage_dir = Path(os.getenv("ECHOLANG_STORAGE_DIR", str(base / "storage")))
        models_dir = Path(os.getenv("ECHOLANG_MODELS_DIR", str(storage_dir / "models")))

        object.__setattr__(self, "data_dir", data_dir)
        object.__setattr__(self, "storage_dir", storage_dir)
        object.__setattr__(self, "audio_dir", storage_dir / "audio")
        object.__setattr__(self, "exports_dir", storage_dir / "exports")
        object.__setattr__(self, "temp_dir", storage_dir / "tmp")
        object.__setattr__(self, "models_dir", models_dir)
        object.__setattr__(self, "piper_dir", Path(os.getenv("ECHOLANG_PIPER_DIR", str(models_dir / "piper"))))
        object.__setattr__(
            self,
            "db_path",
            Path(os.getenv("ECHOLANG_DB_PATH", str(storage_dir / "echolang.db"))),
        )

    def ensure_directories(self) -> None:
        """Create required writable directories if they do not exist."""
        for directory in (
            self.storage_dir,
            self.audio_dir,
            self.exports_dir,
            self.temp_dir,
            self.models_dir,
            self.piper_dir,
            self.db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_config() -> EchoLangConfig:
    """Return a freshly loaded configuration with directories initialized."""
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    return cfg
