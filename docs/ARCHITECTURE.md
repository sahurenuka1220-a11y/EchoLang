# EchoLang 2.0 — System Architecture & Technical Design

## 1. Architectural Overview

EchoLang 2.0 follows a clean, layered modular architecture that separates the Streamlit presentation layer from domain engines, persistence, caching, and security utilities.

```mermaid
flowchart TD
    UI["Streamlit UI Layer (app.py, echolang/ui/)"]
    A11Y["Accessibility & Voice Nav (accessibility.py)"]
    CORE["Domain Engines"]
    DET["Language Detector (detector.py)"]
    TR["Translation Engine (translator.py)"]
    ASR["Whisper Speech (speech.py)"]
    TTS["TTS & Speed Engine (tts.py)"]
    OCR["OCR Engine (ocr.py)"]
    DOC["Document Processor (documents.py)"]
    QR["QR Share (qr_share.py)"]
    FEAT["Feature Managers (learning.py, emergency.py, summaries.py)"]
    DATA["Persistence & Caching (database.py, cache.py)"]
    SQLITE[("SQLite DB (echolang.db)")]
    FILES[("Local Audio & Model Storage")]

    UI --> A11Y
    UI --> CORE
    UI --> FEAT
    CORE --> DET
    CORE --> TR
    CORE --> ASR
    CORE --> TTS
    CORE --> OCR
    CORE --> DOC
    CORE --> QR
    TR --> DATA
    TTS --> DATA
    FEAT --> DATA
    DATA --> SQLITE
    TTS --> FILES
    TR --> FILES
```

## 2. Module Responsibilities

| Module | Responsibility | Key Interfaces |
| :--- | :--- | :--- |
| `echolang/config.py` | Environment-based configuration (`ECHOLANG_*`) and directory bootstrap | `EchoLangConfig`, `get_config()` |
| `echolang/utils.py` | File validation, filename sanitization, temp file lifecycle, text chunking, network checks | `validate_upload()`, `safe_temp_file()`, `chunk_text()` |
| `echolang/languages.py` | ISO-639-1 to OPUS-MT / NLLB / Argos / gTTS / OCR mappings & live compatibility checks | `LANGUAGES`, `check_gtts_compatibility()`, `get_language_compatibility_report()` |
| `echolang/detector.py` | Automatic language detection via Unicode script analysis + `langdetect` | `detect_language()` -> `DetectionResult` |
| `echolang/cache.py` | Model-version-aware SQLite translation cache preventing stale entries | `TranslationCache.get()`, `TranslationCache.put()`, `invalidate_model()` |
| `echolang/translator.py` | OPUS-MT, NLLB-200, and Argos Translate orchestration, beam alternatives, idiom insights, honest confidence | `TranslationEngine.translate()`, `analyze_context()` |
| `echolang/speech.py` | Whisper ASR with PyAV/SciPy pure-Python 16kHz mono audio decoding | `SpeechRecognizer.transcribe_bytes()` |
| `echolang/tts.py` | gTTS (online), Piper & pyttsx3 (offline), PyAV pitch-preserving speed adjustment | `TTSEngine.synthesize()`, `adjust_audio_playback_speed()` |
| `echolang/ocr.py` | Image preprocessing, EasyOCR primary extraction, Tesseract fallback | `OCREngine.extract_text()` |
| `echolang/documents.py` | PDF (PyMuPDF), DOCX (python-docx), TXT extraction & bilingual export | `extract_document_text()`, `build_translated_docx_bytes()` |
| `echolang/qr_share.py` | Safe QR PNG generation (direct text/bilingual packet or configured `ECHOLANG_PUBLIC_BASE_URL`) | `generate_qr_code()` |
| `echolang/emergency.py` | Offline-accessible emergency phrase packs & JSON pack exporter | `EmergencyPackManager` |
| `echolang/learning.py` | Vocabulary decks, quizzes, and Whisper pronunciation similarity scoring | `LanguageLearningManager` |
| `echolang/summaries.py` | Extractive + optional local HF abstractive conversation summarization | `summarize_conversation()` |
| `echolang/accessibility.py` | Voice navigation parser, ARIA live status regions, WCAG helpers | `parse_voice_command()`, `aria_live_region()` |
| `echolang/database.py` | Parameterized SQLite CRUD across 7 tables | `DatabaseManager` |

## 3. SQLite Database Schema

1. `translation_history` — Stores source/translated text, language codes, detected language, model ID, backend, confidence metadata, input mode, timestamp, and optional `audio_id` FK.
2. `audio_metadata` — Tracks generated MP3/WAV filenames, paths, TTS engine, voice name, playback speed, slow-cadence flag, file size, duration, and text SHA-256 hash.
3. `favorite_phrases` — Stores bookmarked phrases, categories, notes, usage counters, and timestamps.
4. `translation_cache` — Keyed by `SHA-256(source_lang | target_lang | model_id | model_version | source_text)`. Automatically invalidates stale results if model weights or version change.
5. `user_preferences` — Persists voice, offline mode, default target language, and accessibility settings.
6. `conversations` & `conversation_turns` — Stores two-way bilingual conversation turns, audio paths, and generated summaries/key points.
7. `learning_progress` — Tracks quiz and pronunciation exercise scores.

## 4. Reliability, Honest Diagnostics & Security

- **No Silent Untranslated Returns**: Outputs matching source text or lacking expected target script characters (for non-Latin scripts) are rejected and reported as errors or routed to fallback backends.
- **Honest Confidence Signals**: Reliability scores combine real Hugging Face `sequences_scores`, language detection probability, script coverage, length sanity, and optional round-trip similarity, explicitly labeled as an estimate rather than guaranteed semantic accuracy.
- **Online vs. Offline Transparency**: `gTTS` strictly requires internet access and is disabled when `offline_mode=True`. Offline operation uses cached OPUS-MT/NLLB weights or Argos Translate, bundled emergency packs, and Piper/pyttsx3.
- **Input & Temp Hygiene**: Uploads are extension- and size-validated; filenames are sanitized; temporary files live inside `storage/tmp/` via `safe_temp_file` and are automatically deleted after processing. User text is omitted from application logs.
