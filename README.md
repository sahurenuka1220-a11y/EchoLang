# EchoLang 2.0 — Your Voice, Every Language, Zero Barriers

EchoLang 2.0 is a production-structured multilingual translation, speech recognition, OCR, document accessibility, and communication platform built in Python and Streamlit.

## Core Capabilities

- **Multimodal Translation**: Translate **text**, **live/uploaded speech** (OpenAI Whisper), **images/camera captures** (EasyOCR / Tesseract), and **documents** (PDF via PyMuPDF, DOCX via python-docx, TXT).
- **15 Target Languages**: Hindi (`hi`), Spanish (`es`), French (`fr`), German (`de`), Bengali (`bn`), Marathi (`mr`), Tamil (`ta`), Telugu (`te`), Gujarati (`gu`), Punjabi (`pa`), Kannada (`kn`), Malayalam (`ml`), Urdu (`ur`), Arabic (`ar`), and Japanese (`ja`).
- **Automatic Language Detection**: Combines Unicode script heuristics (including Devanagari disambiguation for Hindi vs. Marathi and Perso-Arabic disambiguation for Urdu vs. Arabic) with `langdetect` and manual override.
- **Honest Confidence Diagnostics**: Surfaces sequence probability estimates, detection confidence, target-script validation, length sanity, and optional round-trip consistency—clearly labeled as an estimate, never fabricated.
- **Context-Aware Translation**: Detects English idioms and ambiguous words, explains literal-translation pitfalls, offers paraphrased translation, and extracts alternative beam candidates.
- **Speech Synthesis & Speed Control**: Synthesizes speech via `gTTS` (online) or `Piper` / `pyttsx3` (offline), saves MP3/WAV files with meaningful filenames, and separates **post-processed playback speed** (`0.75x–1.5x` via PyAV `atempo`) from **regenerated TTS slow cadence**.
- **QR Code Sharing**: Encodes translated text directly (or links to a real configured `ECHOLANG_PUBLIC_BASE_URL`), never generating fake public URLs.
- **Persistent SQLite Storage & Model-Versioned Cache**: Stores translation history, audio metadata, favorite phrases, conversation transcripts/summaries, learning scores, user preferences, and cache entries keyed by model ID and version.
- **Two-Way Conversation Mode & Summaries**: Turn-based bilingual conversation recorder with automated summary and key-point extraction.
- **Language Learning & Emergency Mode**: Vocabulary flashcards, quizzes, Whisper pronunciation scoring, and offline-ready emergency communication packs.
- **Accessibility Mode**: High-contrast WCAG palette, scalable typography (`0.85x–1.5x`), large buttons, keyboard navigation hints, ARIA live regions, and voice-assisted navigation.

---

## Architecture & Project Structure

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full architecture diagram, module interface table, and SQLite schema.

```text
EchoLang/
├── app.py                     # Main Streamlit entrypoint & sidebar router
├── requirements.txt           # Python dependencies
├── .env.example               # Environment configuration template
├── data/
│   ├── context_idioms.json    # Idioms & polysemous word guidance
│   ├── emergency_phrases.json # Offline-bundled emergency packs
│   ├── language_learning.json # Vocabulary & sentence decks
│   └── samples/               # Generated sample TXT, DOCX, PDF, PNG, WAV
├── docs/
│   ├── ARCHITECTURE.md
│   ├── PRESENTATION_OUTLINE.md
│   └── SCREENSHOT_GUIDE.md
├── echolang/                  # Modular Python backend & UI package
├── scripts/                   # DB init, sample generator & ZIP packager
└── tests/                     # Automated pytest suite
```

---

## Installation & Startup

### Windows (PowerShell)

```powershell
# 1. Navigate to the project root
cd EchoLang

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Copy environment template (optional customization)
Copy-Item .env.example .env

# 5. Initialize SQLite database & sample test files
python scripts\init_db.py
python scripts\generate_samples.py

# 6. Launch EchoLang 2.0
streamlit run app.py
```

### Linux / macOS (Bash)

```bash
cd EchoLang
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

cp .env.example .env
python scripts/init_db.py
python scripts/generate_samples.py

streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## Online vs. Offline Mode (Honest Boundaries)

| Feature | Requires Internet? | Offline Alternative |
| :--- | :--- | :--- |
| **gTTS Speech Synthesis** | **Yes (always)** | Disabled in Offline Mode; use **Piper** (`.onnx` voices) or **pyttsx3** |
| **OPUS-MT / NLLB Translation** | First download only | Works offline once cached in `storage/models/`, or install **Argos Translate** language packages |
| **Whisper Speech Recognition** | First download only | Works offline once `.pt` model is cached in `storage/models/whisper/` |
| **EasyOCR / Tesseract** | EasyOCR first download only | Works offline once `.pth` weights are cached, or use local **Tesseract** binary |
| **Emergency Phrase Packs** | **No** | Pre-bundled offline JSON packs + offline TTS |
| **History, Favorites, Cache, QR, Docs** | **No** | Fully local SQLite, PyMuPDF, python-docx, qrcode |

### Setting Up Optional Offline Backends

1. **Pre-cache Hugging Face OPUS-MT / Whisper models while online**, or install **Argos Translate** pairs:
   ```python
   import argostranslate.package
   argostranslate.package.update_package_index()
   available = argostranslate.package.get_available_packages()
   pkg = next(p for p in available if p.from_code == "en" and p.to_code == "hi")
   argostranslate.package.install_from_path(pkg.download())
   ```
2. **Optional Piper Offline Neural TTS**:
   - Download the `piper` binary for Windows/Linux from the Piper releases page and place it on `PATH` (or set `ECHOLANG_PIPER_BIN`).
   - Place `.onnx` + `.onnx.json` voice models (e.g., `hi_IN-rohan-medium.onnx`) into `storage/models/piper/` (or `ECHOLANG_PIPER_DIR`).
3. Toggle **Strict Offline Mode** in **Settings** or set `ECHOLANG_OFFLINE_MODE=true` in `.env`.

---

## Running Tests & Creating the ZIP Archive

```powershell
# Run full automated test suite
pytest -v

# Build clean ZIP archive in dist/EchoLang_2.0.zip
python scripts\package_zip.py
```

---

## Troubleshooting Guide

- **gTTS fails with connection error**: `gTTS` requires internet access to `translate.google.com`. Switch to `pyttsx3` or `piper` in **Settings -> Voice & Offline Mode**, or verify network connectivity.
- **Model download fails or times out**: Check internet access to `huggingface.co`, or enable **Offline Mode** after downloading Argos Translate packages or caching OPUS-MT weights.
- **Tesseract not found**: EchoLang uses **EasyOCR** by default (no external binary required). To use Tesseract, install Tesseract OCR and set `ECHOLANG_TESSERACT_CMD` in `.env`.
- **PDF returns empty text error**: Scanned PDFs contain images rather than embedded text. Convert or screenshot the page and run it through **Camera Translator** (OCR).
- **Audio upload / Whisper fails**: EchoLang decodes WAV/MP3/M4A/OGG/WEBM via bundled `av` (PyAV) so system `ffmpeg` is not strictly required; ensure `av` is installed (`pip install av`).
- **Windows Hugging Face symlink warning**: Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` in your environment if desired; caching works cleanly without Developer Mode.

---

## Documentation Links

- [Architecture & Database Design](docs/ARCHITECTURE.md)
- [UI Screenshot Capture Guide](docs/SCREENSHOT_GUIDE.md)
- [Project Presentation Outline](docs/PRESENTATION_OUTLINE.md)
