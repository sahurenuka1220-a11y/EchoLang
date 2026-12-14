# EchoLang 2.0 — UI Screenshot Capture Guide

Follow these steps to capture high-resolution screenshots of the live EchoLang 2.0 interface for documentation, demos, and project evaluation.

## Prerequisites

1. Start the application:
   ```bash
   streamlit run app.py
   ```
2. Open `http://localhost:8501` in Chrome, Edge, or Firefox at `1440x900` (or fullscreen `F11`).

## Recommended Shots to Capture

1. **Dashboard Overview (`01_dashboard.png`)**
   - Show the dark navy/purple/blue hero banner, live SQLite statistics cards, Quick Translation widget, Recent Activity, and Favorite Phrases.
2. **Text Translator & Confidence Diagnostics (`02_text_translator.png`)**
   - Enter an idiomatic sentence such as `"I am feeling under the weather today."`, translate to Hindi (`hi`), expand **Confidence & Quality Estimate**, **Context Insights & Alternative Translations**, and **QR Code Share**, and generate audio to show the waveform header and MP3 download button.
3. **Voice Studio & Conversation Mode (`03_voice_and_conversation.png`)**
   - Open **Conversation Mode**, display the Sample Clinic Visit transcript, click **Summarize Conversation**, and capture the summary + key-point extraction card.
4. **Camera & Document Translator (`04_camera_and_docs.png`)**
   - Upload `data/samples/sample_signage.png` in **Camera Translator** (or `data/samples/sample_document.pdf` in **Document Translator**) and capture the side-by-side extracted and translated preview.
5. **Emergency Mode & Accessibility (`05_emergency_high_contrast.png`)**
   - Toggle **High Contrast** in the sidebar and increase font scale in **Settings -> Accessibility Mode**, then navigate to **Emergency Mode** to demonstrate accessible large one-tap cards.
6. **Language Compatibility & Settings (`06_settings_compat.png`)**
   - Open **Settings -> Language Compatibility** to show live verification across all Indian regional and global languages.
