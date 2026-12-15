"""All 11 interactive Streamlit pages for EchoLang 2.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from echolang.accessibility import aria_live_region
from echolang.cache import TranslationCache
from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.detector import detect_language
from echolang.documents import (
    build_translated_docx_bytes,
    build_translated_txt_bytes,
    extract_document_text,
)
from echolang.emergency import EmergencyPackManager
from echolang.languages import (
    ALL_LANGUAGE_CODES,
    TARGET_LANGUAGE_CODES,
    format_language_label,
    get_language_compatibility_report,
)
from echolang.learning import LanguageLearningManager
from echolang.ocr import OCREngine
from echolang.speech import SpeechRecognizer
from echolang.summaries import format_summary_markdown, summarize_conversation
from echolang.translator import TranslationEngine, TranslationResult
from echolang.tts import TTSEngine
from echolang.ui.components import render_translation_output_block
from echolang.ui.styles import chips_html, render_empty_state, render_hero, render_steps, stat_tile_html
from echolang.utils import check_internet_connectivity


def _record_translation_history(
    db: DatabaseManager, res: TranslationResult, input_mode: str
) -> int | None:
    if not res.success:
        return None
    conf = res.confidence
    return db.add_history(
        source_text=res.source_text,
        translated_text=res.translated_text,
        source_lang=res.source_lang,
        target_lang=res.target_lang,
        detected_lang=res.detected_lang,
        model_id=res.model_id,
        backend=res.backend,
        confidence_score=conf.score if conf else None,
        confidence_label=conf.label if conf else None,
        confidence_notes=conf.explanation if conf else None,
        input_mode=input_mode,
    )


def _lang_selector_options(include_auto: bool = False) -> list[str]:
    return (["auto"] + ALL_LANGUAGE_CODES) if include_auto else TARGET_LANGUAGE_CODES


def _lang_format(code: str) -> str:
    if code == "auto":
        return "Auto-Detect Language"
    return format_language_label(code)


def _go_to_page(page: str) -> None:
    """Button callback: jump to another page."""
    st.session_state["nav_page"] = page


def _swap_tt_langs() -> None:
    """Button callback: swap source/target languages in the Text Translator."""
    src = st.session_state.get("tt_src", "auto")
    tgt = st.session_state.get("tt_tgt")
    if src == "auto" or tgt is None:
        st.toast("Choose a specific source language to swap.", icon="ℹ️")
        return
    if src in TARGET_LANGUAGE_CODES:
        st.session_state["tt_src"], st.session_state["tt_tgt"] = tgt, src


# ---------------------------------------------------------------------------
# 1. Dashboard
# ---------------------------------------------------------------------------
def render_dashboard(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    cache: TranslationCache,
    translator: TranslationEngine,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    offline = bool(prefs.get("offline_mode", False))
    render_hero(
        "EchoLang 2.0 — Command Center",
        "Your Voice, Every Language, Zero Barriers. Translate text, speech, images, and documents with accessibility built in.",
        badges=[
            "Offline Mode" if offline else "Online + Local Models",
            f"TTS: {prefs.get('tts_engine', 'auto').upper()}",
            f"10+ Indian & Global Languages",
        ],
    )
    render_steps(['Pick a tool from Jump In', 'Translate quickly or review recent work', 'Reuse favorite phrases in one click'])

    stats = db.get_dashboard_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        stat_tile_html("Translations", stats["total_translations"], "🌐", "", "All time"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        stat_tile_html("Favorite Phrases", stats["total_favorites"], "⭐", "cyan", "Ready to reuse"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        stat_tile_html("Saved Audio Files", stats["total_audio_files"], "🔊", "emerald", "In your local library"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        stat_tile_html(
            "Cache Entries / Hits", f"{stats['cache_entries']} / {stats['cache_hits']}", "⚡", "violet", "Faster repeat results"
        ),
        unsafe_allow_html=True,
    )

    st.markdown("### Jump In")
    with st.container(key="dash_quick_nav"):
        n1, n2, n3, n4 = st.columns(4)
        n1.button("✍️  Translate text", key="dash_go_text", width="stretch", on_click=_go_to_page, args=("Text Translator",))
        n2.button("🎙️  Voice Studio", key="dash_go_voice", width="stretch", on_click=_go_to_page, args=("Voice Studio",))
        n3.button("📷  Camera Translator", key="dash_go_cam", width="stretch", on_click=_go_to_page, args=("Camera Translator",))
        n4.button("🚨  Emergency phrases", key="dash_go_emg", width="stretch", on_click=_go_to_page, args=("Emergency Mode",))

    st.markdown("### Quick Translation")
    q_col1, q_col2 = st.columns([2.2, 1.0])
    with q_col1:
        quick_text = st.text_area(
            "Enter text for instant translation",
            height=105,
            placeholder="Type English or any supported language (e.g., 'Hello, where is the nearest train station?')",
            key="dash_quick_text",
        )
    with q_col2:
        quick_src = st.selectbox(
            "Source Language",
            options=_lang_selector_options(include_auto=True),
            index=0,
            format_func=_lang_format,
            key="dash_quick_src",
        )
        default_tgt = str(prefs.get("default_target_lang", "hi"))
        tgt_opts = TARGET_LANGUAGE_CODES
        quick_tgt = st.selectbox(
            "Target Language",
            options=tgt_opts,
            index=tgt_opts.index(default_tgt) if default_tgt in tgt_opts else 0,
            format_func=_lang_format,
            key="dash_quick_tgt",
        )
        quick_btn = st.button("Translate Now", key="dash_quick_go", type="primary", width="stretch")

    if quick_btn:
        with st.spinner("Translating..."):
            res = translator.translate(
                quick_text,
                source_lang=quick_src,
                target_lang=quick_tgt,
                offline_override=offline,
            )
            hid = _record_translation_history(db, res, "text")
            st.session_state["dash_last_res"] = (res, hid)

    if "dash_last_res" in st.session_state:
        res, hid = st.session_state["dash_last_res"]
        render_translation_output_block(
            result=res,
            key_prefix="dash_out",
            config=config,
            db=db,
            tts_engine=tts_engine,
            prefs=prefs,
            history_id=hid,
        )

    left, right = st.columns(2)
    with left:
        st.markdown("### Recent Activity")
        recent = db.list_history(limit=5)
        if not recent:
            render_empty_state("💬", "No translations yet", "Use Quick Translation above or open Text Translator.")
        else:
            for item in recent:
                with st.container(key=f"card_recent_{item['id']}"):
                    st.markdown(
                        chips_html(
                            [
                                (f"{item['source_lang'].upper()} → {item['target_lang'].upper()}", ""),
                                (str(item["input_mode"]), "cyan"),
                                (str(item["created_at"]), "amber"),
                            ]
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(item["source_text"][:110])
                    st.write(item["translated_text"][:140])

    with right:
        st.markdown("### Favorite Phrases")
        favs = db.list_favorites()[:5]
        if not favs:
            render_empty_state("⭐", "No favorites yet", "Bookmark phrases you use often for one-click playback.")
        else:
            for fav in favs:
                with st.container(key=f"card_dfav_{fav['id']}"):
                    st.markdown(chips_html([(str(fav["category"]), "emerald")]), unsafe_allow_html=True)
                    st.markdown(f"{fav['source_text'][:90]}  \n→ **{fav['translated_text'][:110]}**")
                    if st.button(
                        f"🔊 Speak ({fav['target_lang'].upper()})",
                        key=f"dash_fav_speak_{fav['id']}",
                    ):
                        db.increment_favorite_use(fav["id"])
                        tts_res = tts_engine.synthesize(
                            fav["translated_text"],
                            lang_code=fav["target_lang"],
                            source_lang=fav["source_lang"],
                            engine_pref=str(prefs.get("tts_engine", "auto")),
                            offline_override=offline,
                            accent_tld=str(prefs.get("tts_accent", "com")),
                        )
                        if tts_res.success and tts_res.file_path:
                            st.audio(Path(tts_res.file_path).read_bytes())
                        else:
                            st.error(tts_res.error)


# ---------------------------------------------------------------------------
# 2. Text Translator
# ---------------------------------------------------------------------------
def render_text_translator(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    translator: TranslationEngine,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Text Translator",
        "Context-aware neural translation with automatic language detection, idiom insights, confidence diagnostics, and MP3/QR sharing.",
    )
    render_steps(['Choose source and target languages', 'Type or paste your text', 'Translate, then listen, copy or share'])
    offline = bool(prefs.get("offline_mode", False))

    # Allow prefilling from Favorites page
    prefill = st.session_state.pop("prefill_text_translator", None)
    if prefill:
        st.session_state["tt_input"] = prefill.get("source_text", "")
        if prefill.get("target_lang") in TARGET_LANGUAGE_CODES:
            st.session_state["tt_tgt"] = prefill["target_lang"]

    c1, c_swap, c2, c3 = st.columns([1.2, 0.35, 1.2, 1.2])
    with c1:
        src_lang = st.selectbox(
            "Source Language",
            options=_lang_selector_options(include_auto=True),
            index=0,
            format_func=_lang_format,
            key="tt_src",
        )
    with c_swap:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        st.button("⇄", key="tt_swap", on_click=_swap_tt_langs, help="Swap source and target languages", width="stretch")
    with c2:
        default_tgt = str(prefs.get("default_target_lang", "hi"))
        tgt_lang = st.selectbox(
            "Target Language",
            options=TARGET_LANGUAGE_CODES,
            index=TARGET_LANGUAGE_CODES.index(default_tgt)
            if default_tgt in TARGET_LANGUAGE_CODES
            else 0,
            format_func=_lang_format,
            key="tt_tgt",
        )
    with c3:
        context_hint = st.selectbox(
            "Context Domain",
            options=["General", "Medical / Healthcare", "Travel & Transit", "Workplace", "Legal / Official"],
            key="tt_context_domain",
        )

    input_text = st.text_area(
        "Source Text",
        height=150,
        placeholder="Enter English or multilingual text. Long passages are automatically chunked safely.",
        key="tt_input",
    )

    if input_text.strip():
        st.caption(f"{len(input_text):,} characters · {len(input_text.split()):,} words")

    if input_text.strip() and src_lang == "auto":
        det = detect_language(input_text)
        label = format_language_label(det.lang_code)
        if det.confidence < 0.55:
            st.warning(
                f"Language detection is uncertain: **{label}** "
                f"(~{det.confidence * 100:.0f}%, {det.method}). "
                f"{det.notes} "
                "Set **Source Language** manually (do not leave Auto) before translating."
            )
        else:
            st.info(
                f"Detected source: **{label}** "
                f"(~{det.confidence * 100:.0f}%, method: {det.method}). "
                "Change Source Language above if this is wrong."
            )

    opt1, opt2, opt3 = st.columns(3)
    with opt1:
        paraphrase_idioms = st.checkbox(
            "Paraphrase idioms before translating",
            value=False,
            key="tt_paraphrase",
            help="Replaces recognized English idioms with clear paraphrases for accurate cross-language meaning.",
        )
    with opt2:
        roundtrip = st.checkbox(
            "Run round-trip consistency check",
            value=bool(prefs.get("compute_roundtrip_confidence", False)),
            key="tt_roundtrip",
            help="Translates short outputs back to English to estimate semantic consistency (requires reverse model).",
        )
    with opt3:
        use_cache = st.checkbox("Use translation cache", value=True, key="tt_cache")

    if st.button("Translate Text", key="tt_submit", type="primary"):
        with st.spinner("Running translation pipeline..."):
            res = translator.translate(
                input_text,
                source_lang=src_lang,
                target_lang=tgt_lang,
                offline_override=offline,
                compute_roundtrip=roundtrip,
                context_hint=context_hint,
                paraphrase_idioms=paraphrase_idioms,
                use_cache=use_cache,
            )
            hid = _record_translation_history(db, res, "text")
            st.session_state["tt_result"] = (res, hid)
            if res.success:
                st.markdown(aria_live_region("Translation completed successfully."), unsafe_allow_html=True)
                st.toast("Translation ready", icon="✅")

    if "tt_result" in st.session_state:
        res, hid = st.session_state["tt_result"]
        render_translation_output_block(
            result=res,
            key_prefix="tt_out",
            config=config,
            db=db,
            tts_engine=tts_engine,
            prefs=prefs,
            history_id=hid,
        )


# ---------------------------------------------------------------------------
# 3. Voice Studio
# ---------------------------------------------------------------------------
def render_voice_studio(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    translator: TranslationEngine,
    speech: SpeechRecognizer,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Voice Studio",
        "Record live speech or upload audio, transcribe with Whisper, detect spoken language, translate, and synthesize spoken output.",
    )
    render_steps(['Record or upload speech', 'Check the transcript', 'Translate and play it back'])
    offline = bool(prefs.get("offline_mode", False))

    col1, col2 = st.columns(2)
    with col1:
        spoken_hint = st.selectbox(
            "Spoken Language Hint",
            options=_lang_selector_options(include_auto=True),
            index=0,
            format_func=_lang_format,
            key="vs_src_hint",
        )
    with col2:
        tgt_lang = st.selectbox(
            "Target Translation Language",
            options=TARGET_LANGUAGE_CODES,
            index=0,
            format_func=_lang_format,
            key="vs_tgt",
        )

    whisper_size = st.selectbox(
        "Whisper Recognition Model",
        options=["tiny", "base", "small"],
        index=["tiny", "base", "small"].index(config.whisper_model_size)
        if config.whisper_model_size in {"tiny", "base", "small"}
        else 1,
        key="vs_whisper_size",
    )

    tab_rec, tab_up = st.tabs(["Record Microphone", "Upload Audio File"])
    audio_bytes: bytes | None = None
    audio_name = "recording.wav"

    with tab_rec:
        recorded = st.audio_input("Record your voice message", key="vs_audio_input")
        if recorded is not None:
            audio_bytes = recorded.getvalue()
            audio_name = getattr(recorded, "name", "mic_recording.wav")

    with tab_up:
        uploaded = st.file_uploader(
            "Upload WAV, MP3, M4A, OGG, FLAC, or WEBM",
            type=["wav", "mp3", "m4a", "ogg", "flac", "webm"],
            key="vs_audio_upload",
        )
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            audio_name = uploaded.name

    if audio_bytes:
        st.audio(audio_bytes)
        if st.button("Transcribe & Translate Speech", key="vs_run", type="primary"):
            with st.spinner("Transcribing audio with Whisper..."):
                asr_res = speech.transcribe_bytes(
                    audio_bytes,
                    filename=audio_name,
                    language_hint=None if spoken_hint == "auto" else spoken_hint,
                    model_size=whisper_size,
                    offline_override=offline,
                )
            st.session_state["vs_asr"] = asr_res
            if asr_res.success:
                effective_src = (
                    asr_res.detected_lang
                    if spoken_hint == "auto" and asr_res.detected_lang
                    else spoken_hint
                )
                with st.spinner("Translating recognized speech..."):
                    tr_res = translator.translate(
                        asr_res.text,
                        source_lang=effective_src or "auto",
                        target_lang=tgt_lang,
                        offline_override=offline,
                    )
                    hid = _record_translation_history(db, tr_res, "voice")
                    st.session_state["vs_tr"] = (tr_res, hid)

    asr_res = st.session_state.get("vs_asr")
    if asr_res is not None:
        if not asr_res.success:
            st.error(f"Speech recognition failed: {asr_res.error}")
        else:
            st.success(
                f"Recognized ({asr_res.detected_lang or 'unknown'}, {asr_res.duration_sec}s): "
                f"{asr_res.text}"
            )

    if "vs_tr" in st.session_state:
        tr_res, hid = st.session_state["vs_tr"]
        render_translation_output_block(
            result=tr_res,
            key_prefix="vs_out",
            config=config,
            db=db,
            tts_engine=tts_engine,
            prefs=prefs,
            history_id=hid,
        )


# ---------------------------------------------------------------------------
# 4. Camera Translator
# ---------------------------------------------------------------------------
def render_camera_translator(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    translator: TranslationEngine,
    ocr_engine: OCREngine,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Camera & Image Translator",
        "Capture or upload signs, menus, forms, and notices — extract text with OCR, verify or edit, translate, and listen.",
    )
    render_steps(['Upload or capture an image', 'Check the extracted text', 'Translate and listen'])
    offline = bool(prefs.get("offline_mode", False))

    c1, c2, c3 = st.columns(3)
    with c1:
        ocr_lang = st.selectbox(
            "Image Text Language Hint",
            options=ALL_LANGUAGE_CODES,
            index=0,
            format_func=_lang_format,
            key="cam_ocr_lang",
            help="Language written ON the image (e.g. French for a Bienvenue sign). Not the translation target.",
        )
    with c2:
        tgt_lang = st.selectbox(
            "Translate To",
            options=TARGET_LANGUAGE_CODES,
            index=0,
            format_func=_lang_format,
            key="cam_tgt_lang",
        )
    with c3:
        ocr_backend = st.selectbox(
            "OCR Engine",
            options=["easyocr", "auto", "tesseract"],
            index=0,
            key="cam_ocr_backend",
            help="Use EasyOCR for photos of signs/menus. Tesseract is better for clean scans.",
        )

    t_up, t_cam = st.tabs(["Upload Image", "Use Camera"])
    img_bytes: bytes | None = None
    img_name = "capture.png"

    with t_up:
        up = st.file_uploader(
            "Upload PNG, JPG, JPEG, BMP, WEBP, or TIFF",
            type=["png", "jpg", "jpeg", "bmp", "webp", "tiff"],
            key="cam_upload",
        )
        if up is not None:
            img_bytes = up.getvalue()
            img_name = up.name

    with t_cam:
        cam = st.camera_input("Take a photo of printed text", key="cam_snap")
        if cam is not None:
            img_bytes = cam.getvalue()
            img_name = "camera_capture.jpg"

    if img_bytes:
        st.image(img_bytes, caption=f"Input Image: {img_name}", width=420)
        if st.button("Extract Text (OCR)", key="cam_extract", type="primary"):
            st.session_state.pop("cam_tr_res", None)
            with st.spinner("Running OCR (EasyOCR may take a minute on first run)..."):
                ocr_res = ocr_engine.extract_text(
                    img_bytes,
                    filename=img_name,
                    lang_hint=ocr_lang,
                    backend_override=ocr_backend,
                    offline_override=offline,
                )
            st.session_state["cam_ocr_res"] = ocr_res
            if ocr_res.success:
                st.session_state["cam_extracted_edit"] = ocr_res.extracted_text
            else:
                st.session_state.pop("cam_extracted_edit", None)

    ocr_res = st.session_state.get("cam_ocr_res")
    if ocr_res is not None:
        if not ocr_res.success:
            st.error(f"OCR failed: {ocr_res.error}")
            with st.expander("How to fix Camera / Image OCR on Streamlit Cloud", expanded=True):
                st.markdown(
                    """
1. **First run downloads models** — EasyOCR needs a one-time download. Wait 1–2 minutes and click **Extract Text** again.
2. **Add system packages** — commit a `packages.txt` in the repo root with:
   `tesseract-ocr`, `tesseract-ocr-eng`, `libgl1` (and language packs you need).
3. **OCR Engine dropdown** — try **Tesseract** after packages.txt is deployed, or **EasyOCR** if models already cached.
4. **Image quality** — use a sharp, well-lit photo; avoid huge camera images (the app now auto-downscales past 1600px).
5. **Offline Mode** — turn it **off** in Settings if models are not cached locally.
                    """
                )
        else:
            conf_msg = (
                f" (avg OCR confidence: {ocr_res.average_confidence * 100:.0f}%)"
                if ocr_res.average_confidence is not None
                else ""
            )
            st.success(f"Extracted via {ocr_res.backend}{conf_msg}.")
            if "low-quality" in str(ocr_res.backend).lower():
                st.warning(
                    "OCR quality looks weak. Edit the text box to match the image "
                    "before translating — wrong OCR text produces wrong translations."
                )
            st.caption(
                "Always check the extracted text against the image. "
                "For French/Spanish/Hindi signs, set **Image Text Language Hint** to that language "
                "and prefer **OCR Engine = EasyOCR** for photos."
            )
            edited_text = st.text_area(
                "Extracted Text (editable before translation)",
                height=130,
                key="cam_extracted_edit",
            )
            if st.button("Translate Extracted Text", key="cam_translate", type="primary"):
                with st.spinner("Translating OCR text..."):
                    tr_res = translator.translate(
                        edited_text,
                        source_lang="auto",
                        target_lang=tgt_lang,
                        offline_override=offline,
                    )
                    hid = _record_translation_history(db, tr_res, "camera")
                    st.session_state["cam_tr_res"] = (tr_res, hid)

    if "cam_tr_res" in st.session_state:
        tr_res, hid = st.session_state["cam_tr_res"]
        render_translation_output_block(
            result=tr_res,
            key_prefix="cam_out",
            config=config,
            db=db,
            tts_engine=tts_engine,
            prefs=prefs,
            history_id=hid,
        )


# ---------------------------------------------------------------------------
# 5. Document Translator
# ---------------------------------------------------------------------------
def render_document_translator(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    translator: TranslationEngine,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Document Translator",
        "Extract text from PDF, DOCX, and TXT files, translate safely in chunks, and export translated TXT or DOCX files.",
    )
    render_steps(['Upload a PDF, DOCX or TXT file', 'Choose the target language', 'Translate and review the result'])
    offline = bool(prefs.get("offline_mode", False))

    col1, col2 = st.columns(2)
    with col1:
        src_lang = st.selectbox(
            "Document Source Language",
            options=_lang_selector_options(include_auto=True),
            index=0,
            format_func=_lang_format,
            key="doc_src",
        )
    with col2:
        tgt_lang = st.selectbox(
            "Target Language",
            options=TARGET_LANGUAGE_CODES,
            index=0,
            format_func=_lang_format,
            key="doc_tgt",
        )

    doc_file = st.file_uploader(
        "Upload PDF, DOCX, or TXT document",
        type=["pdf", "docx", "txt"],
        key="doc_uploader",
    )

    if doc_file is not None:
        if st.button("Extract & Translate Document", key="doc_go", type="primary"):
            with st.spinner("Extracting document text..."):
                ext_res = extract_document_text(doc_file.getvalue(), doc_file.name, config)
            st.session_state["doc_ext"] = ext_res
            if ext_res.success:
                with st.spinner("Translating document chunks..."):
                    tr_res = translator.translate(
                        ext_res.text,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        offline_override=offline,
                    )
                    hid = _record_translation_history(db, tr_res, "document")
                    st.session_state["doc_tr"] = (tr_res, hid)

    ext_res = st.session_state.get("doc_ext")
    if ext_res is not None and not ext_res.success:
        st.error(ext_res.error)

    if "doc_tr" in st.session_state:
        tr_res, hid = st.session_state["doc_tr"]
        if ext_res and ext_res.success:
            st.info(
                f"Parsed **{ext_res.filename}** ({ext_res.file_type.upper()}, "
                f"{ext_res.page_or_section_count} page(s)/section(s), {ext_res.char_count} chars)."
            )
            if tr_res.success and ext_res.char_count and len(tr_res.translated_text) < max(20, ext_res.char_count * 0.15):
                st.warning(
                    "Translated output is much shorter than the extracted text. "
                    "Scroll the translated preview / download the file to verify completeness, "
                    "or retry with Source Language set manually (not Auto)."
                )
            if tr_res.success:
                st.caption(
                    f"Translation: {len(tr_res.translated_text)} chars · "
                    f"backend {tr_res.backend} · chunks {tr_res.chunks_processed} · "
                    f"model {tr_res.model_id or 'n/a'}"
                )
            st.caption(
                f"Extracted **{len(ext_res.text)}** characters · "
                f"Translated **{len(tr_res.translated_text) if tr_res.success else 0}** characters · "
                f"Chunks processed: **{getattr(tr_res, 'chunks_processed', 0)}**"
            )
            p1, p2 = st.columns(2)
            with p1:
                st.text_area(
                    "Original (full extracted text)",
                    value=ext_res.text,
                    height=260,
                    key="doc_full_original",
                )
            with p2:
                st.text_area(
                    "Translated (full text)",
                    value=tr_res.translated_text if tr_res.success else "",
                    height=260,
                    key="doc_full_translated",
                )

        render_translation_output_block(
            result=tr_res,
            key_prefix="doc_out",
            config=config,
            db=db,
            tts_engine=tts_engine,
            prefs=prefs,
            history_id=hid,
        )

        if tr_res.success and ext_res:
            bilingual = st.checkbox("Include original text in exported file", value=True, key="doc_bilingual")
            txt_bytes, txt_name = build_translated_txt_bytes(
                original_filename=ext_res.filename,
                source_lang=tr_res.source_lang,
                target_lang=tr_res.target_lang,
                source_text=tr_res.source_text,
                translated_text=tr_res.translated_text,
                bilingual=bilingual,
            )
            docx_bytes, docx_name = build_translated_docx_bytes(
                original_filename=ext_res.filename,
                source_lang=tr_res.source_lang,
                target_lang=tr_res.target_lang,
                source_text=tr_res.source_text,
                translated_text=tr_res.translated_text,
                bilingual=bilingual,
            )
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    f"Download Translated TXT ({txt_name})",
                    data=txt_bytes,
                    file_name=txt_name,
                    mime="text/plain",
                    width="stretch",
                )
            with d2:
                st.download_button(
                    f"Download Translated DOCX ({docx_name})",
                    data=docx_bytes,
                    file_name=docx_name,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )


# ---------------------------------------------------------------------------
# 6. Conversation Mode + Summaries
# ---------------------------------------------------------------------------
def render_conversation_mode(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    translator: TranslationEngine,
    speech: SpeechRecognizer,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Two-Way Conversation Mode & Summaries",
        "Hold live bilingual conversations via voice or text, play instant audio responses, and extract structured conversation summaries.",
    )
    render_steps(["Set each person's language", 'Speak or type for each side', 'Review the conversation'])
    offline = bool(prefs.get("offline_mode", False))

    convs = db.list_conversations()
    with st.expander("Create or Select Conversation Session", expanded=not bool(convs)):
        nc1, nc2, nc3, nc4 = st.columns([1.8, 1.0, 1.0, 1.0])
        with nc1:
            new_title = st.text_input("Session Title", value="Clinic / Travel Conversation", key="conv_new_title")
        with nc2:
            lang_a_new = st.selectbox("Speaker A Lang", ALL_LANGUAGE_CODES, index=0, format_func=_lang_format, key="conv_new_la")
        with nc3:
            lang_b_new = st.selectbox("Speaker B Lang", TARGET_LANGUAGE_CODES, index=0, format_func=_lang_format, key="conv_new_lb")
        with nc4:
            st.write("")
            if st.button("Start New Session", key="conv_create_btn", type="primary", width="stretch"):
                cid = db.create_conversation(new_title, lang_a_new, lang_b_new)
                st.session_state["active_conv_id"] = cid
                st.rerun()

    convs = db.list_conversations()
    if not convs:
        st.info("Create a conversation session above to start two-way translation.")
        return

    conv_map = {c["id"]: c for c in convs}
    active_id = st.session_state.get("active_conv_id", convs[0]["id"])
    if active_id not in conv_map:
        active_id = convs[0]["id"]

    sel_id = st.selectbox(
        "Active Conversation",
        options=list(conv_map.keys()),
        index=list(conv_map.keys()).index(active_id),
        format_func=lambda cid: f"#{cid}: {conv_map[cid]['title']} ({conv_map[cid]['lang_a']} <-> {conv_map[cid]['lang_b']}, {conv_map[cid]['turn_count']} turns)",
        key="conv_select_box",
    )
    st.session_state["active_conv_id"] = sel_id
    active_conv = conv_map[sel_id]
    lang_a = active_conv["lang_a"]
    lang_b = active_conv["lang_b"]

    col_a, col_b = st.columns(2)
    for col, speaker_label, src_c, tgt_c, key_tag in (
        (col_a, f"Speaker A ({lang_a.upper()} → {lang_b.upper()})", lang_a, lang_b, "spA"),
        (col_b, f"Speaker B ({lang_b.upper()} → {lang_a.upper()})", lang_b, lang_a, "spB"),
    ):
        with col:
            st.markdown(f"#### {speaker_label}")
            mic_audio = st.audio_input(f"Speak ({speaker_label})", key=f"conv_mic_{key_tag}_{sel_id}")
            typed_msg = st.text_input(f"Or type message", key=f"conv_txt_{key_tag}_{sel_id}")
            if st.button(f"Send & Translate", key=f"conv_send_{key_tag}_{sel_id}", type="primary", width="stretch"):
                msg_text = typed_msg.strip()
                if not msg_text and mic_audio is not None:
                    with st.spinner("Transcribing speaker audio..."):
                        asr = speech.transcribe_bytes(
                            mic_audio.getvalue(),
                            filename="conv_turn.wav",
                            language_hint=src_c,
                            offline_override=offline,
                        )
                    if not asr.success:
                        st.error(asr.error)
                        msg_text = ""
                    else:
                        msg_text = asr.text
                if msg_text:
                    with st.spinner("Translating turn..."):
                        tr = translator.translate(
                            msg_text,
                            source_lang=src_c,
                            target_lang=tgt_c,
                            offline_override=offline,
                        )
                    if not tr.success:
                        st.error(tr.error)
                    else:
                        audio_path_str = ""
                        tts_res = tts_engine.synthesize(
                            tr.translated_text,
                            lang_code=tgt_c,
                            source_lang=src_c,
                            engine_pref=str(prefs.get("tts_engine", "auto")),
                            offline_override=offline,
                            accent_tld=str(prefs.get("tts_accent", "com")),
                        )
                        if tts_res.success and tts_res.file_path:
                            audio_path_str = str(tts_res.file_path)
                        db.add_conversation_turn(
                            conversation_id=sel_id,
                            speaker="Speaker A" if key_tag == "spA" else "Speaker B",
                            source_lang=src_c,
                            target_lang=tgt_c,
                            source_text=msg_text,
                            translated_text=tr.translated_text,
                            audio_path=audio_path_str,
                        )
                        _record_translation_history(db, tr, "conversation")
                        st.rerun()

    turns = db.get_conversation_turns(sel_id)
    st.markdown("### Conversation Transcript")
    if not turns:
        st.info("No turns yet. Record or type a message for Speaker A or Speaker B above.")
    else:
        for turn in turns:
            with st.container():
                st.markdown(
                    f"**{turn['speaker']}** (`{turn['source_lang']} -> {turn['target_lang']}` · {turn['created_at']})"
                )
                st.write(f"Original: {turn['source_text']}")
                st.success(f"Translated: {turn['translated_text']}")
                if turn["audio_path"] and Path(turn["audio_path"]).exists():
                    st.audio(Path(turn["audio_path"]).read_bytes())

    st.markdown("### Conversation Summary & Key Points")
    sum_c1, sum_c2 = st.columns([1.4, 1.0])
    with sum_c1:
        if st.button("Summarize Conversation", key=f"conv_sum_btn_{sel_id}", type="primary"):
            summary = summarize_conversation(turns, config=config)
            db.save_conversation_summary(sel_id, summary.summary_text, summary.key_points)
            st.session_state[f"conv_sum_obj_{sel_id}"] = summary
            st.rerun()
    with sum_c2:
        if st.button("Delete Conversation", key=f"conv_del_btn_{sel_id}"):
            db.delete_conversation(sel_id)
            st.rerun()

    saved_summary_text = active_conv.get("summary_text", "")
    try:
        saved_kps = json.loads(active_conv.get("key_points_json", "[]"))
    except json.JSONDecodeError:
        saved_kps = []

    if saved_summary_text:
        st.markdown("#### Generated Summary")
        st.info(saved_summary_text)
        if saved_kps:
            st.markdown("**Key Points & Action Items:**")
            for kp in saved_kps:
                st.markdown(f"- {kp}")
        summary_obj = summarize_conversation(turns, config=config, use_abstractive_if_cached=False)
        summary_obj.summary_text = saved_summary_text
        summary_obj.key_points = saved_kps
        md_report = format_summary_markdown(
            title=active_conv["title"],
            lang_a=lang_a,
            lang_b=lang_b,
            summary=summary_obj,
            turns=turns,
        )
        st.download_button(
            "Download Summary & Transcript (.md)",
            data=md_report.encode("utf-8"),
            file_name=f"echolang_conversation_{sel_id}_summary.md",
            mime="text/markdown",
        )


# ---------------------------------------------------------------------------
# 7. Language Learning
# ---------------------------------------------------------------------------
def render_language_learning(
    *,
    db: DatabaseManager,
    learning: LanguageLearningManager,
    speech: SpeechRecognizer,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Language Learning Studio",
        "Master vocabulary, sentences, pronunciation (scored via Whisper), and interactive quizzes across supported languages.",
    )
    render_steps(['Pick a language to practice', 'Use cards, sentences or speech', 'Take a quiz and track progress'])
    offline = bool(prefs.get("offline_mode", False))
    deck_langs = learning.supported_deck_languages()
    if not deck_langs:
        st.warning("No language learning decks found in data/language_learning.json.")
        return

    chosen_lang = st.selectbox(
        "Select Language to Practice",
        options=deck_langs,
        format_func=format_language_label,
        key="learn_lang",
    )

    t_vocab, t_sent, t_pron, t_quiz = st.tabs(
        ["Vocabulary", "Sentence Practice", "Pronunciation Practice", "Quiz & Progress"]
    )

    vocab = learning.get_vocabulary(chosen_lang)
    sentences = learning.get_sentences(chosen_lang)

    with t_vocab:
        if not vocab:
            st.info("No vocabulary entries for this language.")
        for idx, item in enumerate(vocab):
            c1, c2, c3 = st.columns([2, 2, 1.2])
            c1.markdown(f"**{item['en']}** · `{item.get('category', 'General')}`")
            c2.markdown(f"**{item['target']}** ({item.get('transliteration', '')})")
            if c3.button("Listen", key=f"learn_v_{chosen_lang}_{idx}", width="stretch"):
                res = tts_engine.synthesize(
                    item["target"],
                    lang_code=chosen_lang,
                    source_lang="en",
                    engine_pref=str(prefs.get("tts_engine", "auto")),
                    offline_override=offline,
                    tts_slow=True,
                )
                if res.success and res.file_path:
                    st.audio(Path(res.file_path).read_bytes())
                else:
                    st.error(res.error)

    with t_sent:
        if not sentences:
            st.info("No sentence exercises for this language yet.")
        for idx, s in enumerate(sentences):
            st.markdown(f"**English:** {s['en']}")
            st.markdown(f"**Target:** {s['target']} — *{s.get('transliteration', '')}*")
            if st.button("Hear Native Pronunciation (Slow)", key=f"learn_s_{chosen_lang}_{idx}"):
                res = tts_engine.synthesize(
                    s["target"],
                    lang_code=chosen_lang,
                    source_lang="en",
                    engine_pref=str(prefs.get("tts_engine", "auto")),
                    offline_override=offline,
                    tts_slow=True,
                )
                if res.success and res.file_path:
                    st.audio(Path(res.file_path).read_bytes())
                else:
                    st.error(res.error)
            st.divider()

    with t_pron:
        all_items = vocab + sentences
        if not all_items:
            st.info("No phrases available for pronunciation practice.")
        else:
            sel_phrase_idx = st.selectbox(
                "Choose Phrase to Pronounce",
                options=list(range(len(all_items))),
                format_func=lambda i: f"{all_items[i]['en']} -> {all_items[i]['target']} ({all_items[i].get('transliteration', '')})",
                key="pron_phrase_idx",
            )
            target_item = all_items[sel_phrase_idx]
            if st.button("Play Reference Audio", key="pron_ref_play"):
                ref_tts = tts_engine.synthesize(
                    target_item["target"],
                    lang_code=chosen_lang,
                    source_lang="en",
                    engine_pref=str(prefs.get("tts_engine", "auto")),
                    offline_override=offline,
                    tts_slow=True,
                )
                if ref_tts.success and ref_tts.file_path:
                    st.audio(Path(ref_tts.file_path).read_bytes())
                else:
                    st.error(ref_tts.error)

            attempt = st.audio_input("Record your pronunciation", key=f"pron_rec_{chosen_lang}_{sel_phrase_idx}")
            if attempt is not None and st.button("Evaluate Pronunciation", key="pron_eval_btn", type="primary"):
                with st.spinner("Evaluating with Whisper..."):
                    asr = speech.transcribe_bytes(
                        attempt.getvalue(),
                        filename="pronunciation.wav",
                        language_hint=chosen_lang,
                        offline_override=offline,
                    )
                if not asr.success:
                    st.error(asr.error)
                else:
                    ev = learning.evaluate_pronunciation(
                        recognized_text=asr.text,
                        expected_target=target_item["target"],
                        transliteration=target_item.get("transliteration", ""),
                    )
                    learning.save_score(
                        target_lang=chosen_lang,
                        activity_type="pronunciation",
                        score=ev.score_pct,
                        total=100,
                        details={"expected": ev.expected_text, "recognized": ev.recognized_text},
                    )
                    st.metric("Similarity Score", f"{ev.score_pct}%")
                    st.write(f"Recognized: `{ev.recognized_text}` | Expected: `{ev.expected_text}`")
                    st.info(ev.feedback)

    with t_quiz:
        questions = learning.build_quiz(chosen_lang, num_questions=4, seed=42)
        if not questions:
            st.info("Not enough vocabulary items to build a quiz for this language.")
        else:
            answers: dict[int, str] = {}
            for idx, q in enumerate(questions):
                answers[idx] = st.radio(
                    f"Q{idx + 1}: How do you say '{q.prompt_en}'?",
                    options=q.options,
                    key=f"quiz_{chosen_lang}_{idx}",
                )
            if st.button("Submit Quiz", key=f"quiz_submit_{chosen_lang}", type="primary"):
                correct = sum(
                    1 for idx, q in enumerate(questions) if answers.get(idx) == q.correct_target
                )
                learning.save_score(
                    target_lang=chosen_lang,
                    activity_type="quiz",
                    score=correct,
                    total=len(questions),
                )
                st.success(f"Quiz Score: {correct} / {len(questions)}")
                for idx, q in enumerate(questions):
                    picked = answers.get(idx)
                    if picked == q.correct_target:
                        st.caption(f"Q{idx + 1}: Correct ({q.correct_target})")
                    else:
                        st.caption(f"Q{idx + 1}: Selected '{picked}', correct answer is '{q.correct_target}'")

        st.markdown("#### Recent Learning Progress")
        prog = db.list_learning_progress(limit=10)
        if prog:
            st.dataframe(
                [
                    {
                        "Language": p["target_lang"],
                        "Activity": p["activity_type"],
                        "Score": f"{p['score']} / {p['total']}",
                        "Date": p["created_at"],
                    }
                    for p in prog
                ],
                width="stretch",
            )


# ---------------------------------------------------------------------------
# 8. Emergency Mode
# ---------------------------------------------------------------------------
def render_emergency_mode(
    *,
    db: DatabaseManager,
    emergency: EmergencyPackManager,
    translator: TranslationEngine,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Emergency Communication Mode",
        "Large one-tap offline phrase packs for urgent medical, safety, and accessibility situations.",
        badges=["Offline Phrase Pack Ready"],
    )
    render_steps(['Choose a category', 'Find the phrase you need', 'Play it aloud'])
    offline = bool(prefs.get("offline_mode", False))

    col1, col2, col3 = st.columns([1.3, 1.3, 1.4])
    with col1:
        tgt_lang = st.selectbox(
            "Target Language",
            options=TARGET_LANGUAGE_CODES,
            index=0,
            format_func=_lang_format,
            key="emg_tgt",
        )
    with col2:
        cats = [{"id": "all", "title": "All Categories", "icon": "🌐"}] + emergency.list_categories()
        sel_cat = st.selectbox(
            "Category",
            options=[c["id"] for c in cats],
            format_func=lambda cid: next(
                (f"{c['icon']} {c['title']}" for c in cats if c["id"] == cid), cid
            ),
            key="emg_cat",
        )
    with col3:
        search_q = st.text_input("Filter phrases", placeholder="doctor, police, allergy...", key="emg_search")

    pack_bytes = emergency.export_offline_pack_json(tgt_lang)
    st.download_button(
        f"Download Offline Emergency Pack ({tgt_lang.upper()} JSON)",
        data=pack_bytes,
        file_name=f"echolang_emergency_pack_{tgt_lang}.json",
        mime="application/json",
    )

    phrases = emergency.list_phrases(category_id=sel_cat, search=search_q)
    if not phrases:
        render_empty_state("🔎", "No phrases matched", "Try a different category or clear the filter.")
        return

    for p in phrases:
        bundled = p.get_translation(tgt_lang)
        with st.container(key=f"card_emg_{p.phrase_id}"):
            st.markdown(f"### {p.icon} {p.english_text}")
            if bundled:
                st.markdown(f"<div class='echo-translation-box'>{bundled}</div>", unsafe_allow_html=True)
                text_to_speak = bundled
            else:
                st.caption("Not in static offline pack — click Translate & Speak to use translation engine.")
                text_to_speak = ""

            b_col1, b_col2 = st.columns([1.4, 2.6])
            with b_col1:
                if st.button(
                    "🔊 SPEAK NOW",
                    key=f"emg_speak_{p.phrase_id}_{tgt_lang}",
                    type="primary",
                    width="stretch",
                ):
                    speak_txt = text_to_speak
                    if not speak_txt:
                        tr = translator.translate(
                            p.english_text,
                            source_lang="en",
                            target_lang=tgt_lang,
                            offline_override=offline,
                        )
                        if tr.success:
                            speak_txt = tr.translated_text
                        else:
                            st.error(tr.error)
                    if speak_txt:
                        tts = tts_engine.synthesize(
                            speak_txt,
                            lang_code=tgt_lang,
                            source_lang="en",
                            engine_pref=str(prefs.get("tts_engine", "auto")),
                            offline_override=offline,
                            accent_tld=str(prefs.get("tts_accent", "com")),
                        )
                        if tts.success and tts.file_path:
                            st.session_state[f"emg_audio_{p.phrase_id}"] = (
                                Path(tts.file_path).read_bytes(),
                                speak_txt,
                            )
                        else:
                            st.error(tts.error)
            with b_col2:
                if f"emg_audio_{p.phrase_id}" in st.session_state:
                    aud_bytes, spoken_txt = st.session_state[f"emg_audio_{p.phrase_id}"]
                    st.audio(aud_bytes, autoplay=True)
                    st.caption(f"Playing: {spoken_txt}")


# ---------------------------------------------------------------------------
# 9. Translation History
# ---------------------------------------------------------------------------
def render_translation_history(
    *,
    db: DatabaseManager,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Translation History",
        "Search, filter, replay saved audio, bookmark, or delete past translations stored in SQLite.",
    )
    render_steps(['Search or filter past translations', 'Replay audio or bookmark', 'Delete what you no longer need'])
    offline = bool(prefs.get("offline_mode", False))

    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    with f1:
        search = st.text_input("Search history", placeholder="Search source or translated text...", key="hist_search")
    with f2:
        tgt_filter = st.selectbox(
            "Target Lang",
            options=["all"] + TARGET_LANGUAGE_CODES,
            format_func=lambda x: "All Languages" if x == "all" else format_language_label(x),
            key="hist_tgt",
        )
    with f3:
        mode_filter = st.selectbox(
            "Input Mode",
            options=["all", "text", "voice", "camera", "document", "conversation"],
            key="hist_mode",
        )
    with f4:
        st.write("")
        if st.button("Clear All History", key="hist_clear_all", width="stretch"):
            removed = db.clear_history()
            st.success(f"Removed {removed} history item(s).")
            st.rerun()

    items = db.list_history(search=search, target_lang=tgt_filter, input_mode=mode_filter, limit=100)
    if not items:
        render_empty_state("🕘", "No matching history", "Translate something, or loosen the filters above.")
        return

    for item in items:
        with st.container(key=f"card_hist_{item['id']}"):
            st.markdown(
                chips_html(
                    [
                        (f"#{item['id']}", ""),
                        (f"{item['source_lang']} → {item['target_lang']}", "cyan"),
                        (f"Mode: {item['input_mode']}", "emerald"),
                        (f"Backend: {item.get('backend') or 'N/A'}", "amber"),
                        (str(item["created_at"]), ""),
                    ]
                ),
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.write(f"**Original:** {item['source_text']}")
            c2.write(f"**Translated:** {item['translated_text']}")

            b1, b2, b3 = st.columns(3)
            with b1:
                if item.get("audio_path") and Path(item["audio_path"]).exists():
                    audio_bytes = Path(item["audio_path"]).read_bytes()
                    st.audio(audio_bytes)
                    st.download_button(
                        "Download Audio",
                        data=audio_bytes,
                        file_name=item.get("audio_filename") or f"echolang_{item['id']}.mp3",
                        key=f"hist_dl_{item['id']}",
                    )
                else:
                    if st.button("Generate Audio", key=f"hist_gen_{item['id']}"):
                        tts = tts_engine.synthesize(
                            item["translated_text"],
                            lang_code=item["target_lang"],
                            source_lang=item["source_lang"],
                            engine_pref=str(prefs.get("tts_engine", "auto")),
                            offline_override=offline,
                        )
                        if tts.success and tts.audio_id:
                            db.attach_audio_to_history(item["id"], tts.audio_id)
                            st.rerun()
                        else:
                            st.error(tts.error)
            with b2:
                if st.button("Save to Favorites", key=f"hist_fav_{item['id']}"):
                    db.add_favorite(
                        source_text=item["source_text"],
                        translated_text=item["translated_text"],
                        source_lang=item["source_lang"],
                        target_lang=item["target_lang"],
                        category="From History",
                    )
                    st.success("Bookmarked!")
            with b3:
                if st.button("Delete", key=f"hist_del_{item['id']}"):
                    db.delete_history_item(item["id"])
                    st.rerun()


# ---------------------------------------------------------------------------
# 10. Favorites
# ---------------------------------------------------------------------------
def render_favorites(
    *,
    db: DatabaseManager,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Favorite Phrases",
        "Organize, search, edit, speak, and reuse your saved multilingual phrases.",
    )
    render_steps(['Add or search phrases', 'Speak or reuse them', 'Edit and organize by category'])
    offline = bool(prefs.get("offline_mode", False))

    with st.expander("Add New Favorite Phrase"):
        a1, a2 = st.columns(2)
        with a1:
            new_src_txt = st.text_input("Source Phrase", key="fav_add_src")
            new_src_lang = st.selectbox("Source Lang", ALL_LANGUAGE_CODES, index=0, format_func=_lang_format, key="fav_add_sl")
            new_cat = st.text_input("Category", value="Travel", key="fav_add_cat")
        with a2:
            new_tgt_txt = st.text_input("Translated Phrase", key="fav_add_tgt")
            new_tgt_lang = st.selectbox("Target Lang", TARGET_LANGUAGE_CODES, index=0, format_func=_lang_format, key="fav_add_tl")
            new_notes = st.text_input("Notes", key="fav_add_notes")
        if st.button("Add Favorite", key="fav_add_btn", type="primary"):
            if new_src_txt.strip() and new_tgt_txt.strip():
                db.add_favorite(
                    source_text=new_src_txt.strip(),
                    translated_text=new_tgt_txt.strip(),
                    source_lang=new_src_lang,
                    target_lang=new_tgt_lang,
                    category=new_cat,
                    notes=new_notes,
                )
                st.success("Favorite added!")
                st.rerun()
            else:
                st.warning("Both source and translated phrases are required.")

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        q = st.text_input("Search favorites", key="fav_search")
    with f2:
        cats = ["All"] + db.list_favorite_categories()
        sel_cat = st.selectbox("Category", options=cats, key="fav_cat_filter")
    with f3:
        sel_tgt = st.selectbox(
            "Target Lang",
            options=["all"] + TARGET_LANGUAGE_CODES,
            format_func=lambda x: "All" if x == "all" else format_language_label(x),
            key="fav_tgt_filter",
        )

    favs = db.list_favorites(search=q, category=sel_cat, target_lang=sel_tgt)
    if not favs:
        render_empty_state("⭐", "No saved phrases match", "Add one with the panel above, or bookmark from any translation.")
        return

    for fav in favs:
        with st.container(key=f"card_fav_{fav['id']}"):
            st.markdown(
                chips_html(
                    [
                        (str(fav["category"]), "emerald"),
                        (f"{fav['source_lang']} → {fav['target_lang']}", "cyan"),
                        (f"Used {fav['use_count']}×", "amber"),
                    ]
                ),
                unsafe_allow_html=True,
            )
            st.write(f"**Original:** {fav['source_text']}")
            st.write(f"**Translation:** {fav['translated_text']}")
            if fav["notes"]:
                st.caption(f"Notes: {fav['notes']}")

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                if st.button("Speak", key=f"fav_spk_{fav['id']}", width="stretch"):
                    db.increment_favorite_use(fav["id"])
                    tts = tts_engine.synthesize(
                        fav["translated_text"],
                        lang_code=fav["target_lang"],
                        source_lang=fav["source_lang"],
                        engine_pref=str(prefs.get("tts_engine", "auto")),
                        offline_override=offline,
                    )
                    if tts.success and tts.file_path:
                        st.audio(Path(tts.file_path).read_bytes())
                    else:
                        st.error(tts.error)
            with c2:
                if st.button("Reuse in Translator", key=f"fav_reuse_{fav['id']}", width="stretch"):
                    db.increment_favorite_use(fav["id"])
                    st.session_state["prefill_text_translator"] = {
                        "source_text": fav["source_text"],
                        "target_lang": fav["target_lang"],
                    }
                    st.session_state["nav_page"] = "Text Translator"
                    st.rerun()
            with c3:
                with st.popover("Edit"):
                    ed_src = st.text_input("Source", value=fav["source_text"], key=f"ed_src_{fav['id']}")
                    ed_tgt = st.text_input("Translation", value=fav["translated_text"], key=f"ed_tgt_{fav['id']}")
                    ed_cat = st.text_input("Category", value=fav["category"], key=f"ed_cat_{fav['id']}")
                    ed_note = st.text_input("Notes", value=fav["notes"], key=f"ed_note_{fav['id']}")
                    if st.button("Save Changes", key=f"ed_save_{fav['id']}"):
                        db.update_favorite(
                            fav["id"],
                            source_text=ed_src,
                            translated_text=ed_tgt,
                            category=ed_cat,
                            notes=ed_note,
                        )
                        st.rerun()
            with c4:
                if st.button("Delete", key=f"fav_del_{fav['id']}", width="stretch"):
                    db.delete_favorite(fav["id"])
                    st.rerun()


# ---------------------------------------------------------------------------
# 11. Settings (Voice, Offline, Cache, Accessibility & Compatibility)
# ---------------------------------------------------------------------------
def render_settings(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    cache: TranslationCache,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
) -> None:
    render_hero(
        "Settings, Voice & Accessibility",
        "Configure speech voices, speed defaults, offline/online backends, translation cache, accessibility mode, and verify language support.",
    )
    render_steps(['Set voices and offline mode', 'Adjust accessibility', 'Manage cache and data'])

    voices = tts_engine.list_available_voices()
    online_reachable = check_internet_connectivity(timeout=1.5)
    st.info(
        f"Network Probe: **{'Internet Reachable' if online_reachable else 'Offline / Restricted'}**. "
        "Note: gTTS requires an active internet connection and never works offline. "
        "Offline mode relies on locally cached OPUS-MT/NLLB/Argos translation models and Piper/pyttsx3 TTS."
    )

    tab_voice, tab_a11y, tab_cache, tab_compat = st.tabs(
        ["Voice & Offline Mode", "Accessibility Mode", "Translation Cache", "Language Compatibility"]
    )

    with tab_voice:
        offline_mode = st.checkbox(
            "Enable Strict Offline Mode",
            value=bool(prefs.get("offline_mode", False)),
            help="Prevents network model downloads and disables online gTTS; uses locally cached models, Argos Translate, Piper, and pyttsx3.",
        )
        tts_choice = st.selectbox(
            "Preferred TTS Engine",
            options=["auto", "gtts", "piper", "pyttsx3"],
            index=["auto", "gtts", "piper", "pyttsx3"].index(
                str(prefs.get("tts_engine", "auto"))
            )
            if str(prefs.get("tts_engine", "auto")) in {"auto", "gtts", "piper", "pyttsx3"}
            else 0,
        )
        accent_map = voices["gtts_accents"]
        accent_keys = list(accent_map.keys())
        tts_accent = st.selectbox(
            "gTTS Accent / Region TLD",
            options=accent_keys,
            index=accent_keys.index(str(prefs.get("tts_accent", "com")))
            if str(prefs.get("tts_accent", "com")) in accent_keys
            else 0,
            format_func=lambda k: accent_map[k],
        )

        piper_opts = [""] + voices["piper_voices"]
        piper_sel = st.selectbox(
            f"Piper Offline Voice ({'binary found' if voices['piper_installed'] else 'binary not installed'})",
            options=piper_opts,
            index=piper_opts.index(str(prefs.get("piper_voice", "")))
            if str(prefs.get("piper_voice", "")) in piper_opts
            else 0,
            format_func=lambda v: "Auto-select by language" if not v else v,
        )

        pyttsx3_list = voices["pyttsx3_voices"]
        pyttsx3_ids = [""] + [v["id"] for v in pyttsx3_list]
        pyttsx3_names = {"": "System Default"} | {v["id"]: v["name"] for v in pyttsx3_list}
        pyttsx3_sel = st.selectbox(
            "Offline pyttsx3 System Voice",
            options=pyttsx3_ids,
            index=pyttsx3_ids.index(str(prefs.get("pyttsx3_voice", "")))
            if str(prefs.get("pyttsx3_voice", "")) in pyttsx3_ids
            else 0,
            format_func=lambda vid: pyttsx3_names.get(vid, vid),
        )

        c1, c2 = st.columns(2)
        with c1:
            playback_spd = st.select_slider(
                "Default Post-Processed Playback Speed",
                options=[0.75, 1.0, 1.25, 1.5],
                value=float(prefs.get("playback_speed", 1.0))
                if float(prefs.get("playback_speed", 1.0)) in {0.75, 1.0, 1.25, 1.5}
                else 1.0,
            )
        with c2:
            tts_slow = st.checkbox(
                "Default Regenerated TTS Slow Cadence",
                value=bool(prefs.get("tts_slow", False)),
            )
            auto_play = st.checkbox(
                "Auto-play generated audio",
                value=bool(prefs.get("auto_play_audio", False)),
            )

        default_tgt = st.selectbox(
            "Default Target Language",
            options=TARGET_LANGUAGE_CODES,
            index=TARGET_LANGUAGE_CODES.index(str(prefs.get("default_target_lang", "hi")))
            if str(prefs.get("default_target_lang", "hi")) in TARGET_LANGUAGE_CODES
            else 0,
            format_func=_lang_format,
        )

        if st.button("Save Voice & Offline Settings", type="primary", key="save_voice_prefs"):
            db.set_preferences(
                {
                    "offline_mode": offline_mode,
                    "tts_engine": tts_choice,
                    "tts_accent": tts_accent,
                    "piper_voice": piper_sel,
                    "pyttsx3_voice": pyttsx3_sel,
                    "playback_speed": playback_spd,
                    "tts_slow": tts_slow,
                    "auto_play_audio": auto_play,
                    "default_target_lang": default_tgt,
                }
            )
            st.success("Voice and offline preferences saved!")
            st.rerun()

    with tab_a11y:
        high_contrast = st.checkbox(
            "High Contrast Mode (WCAG high-visibility palette)",
            value=bool(prefs.get("high_contrast", False)),
        )
        font_scale = st.slider(
            "Font Size Multiplier",
            min_value=0.85,
            max_value=1.50,
            step=0.05,
            value=float(prefs.get("font_scale", 1.0)),
        )
        large_buttons = st.checkbox(
            "Large Touch/Pointer Buttons",
            value=bool(prefs.get("large_buttons", False)),
        )
        keyboard_hints = st.checkbox(
            "Show Keyboard Navigation Shortcuts",
            value=bool(prefs.get("keyboard_hints", True)),
        )
        voice_nav = st.checkbox(
            "Enable Voice-Assisted Navigation in Sidebar",
            value=bool(prefs.get("voice_navigation", False)),
        )
        if st.button("Save Accessibility Settings", type="primary", key="save_a11y_prefs"):
            db.set_preferences(
                {
                    "high_contrast": high_contrast,
                    "font_scale": font_scale,
                    "large_buttons": large_buttons,
                    "keyboard_hints": keyboard_hints,
                    "voice_navigation": voice_nav,
                }
            )
            st.success("Accessibility settings updated!")
            st.rerun()

    with tab_cache:
        cstats = cache.stats()
        st.metric("Cached Translations", cstats["entries"])
        st.metric("Total Cache Hits", cstats["total_hits"])
        if cstats["by_model"]:
            st.dataframe(cstats["by_model"], width="stretch")
        if st.button("Clear Translation Cache", key="clear_cache_btn"):
            cleared = cache.clear_all()
            st.success(f"Cleared {cleared} cached translation(s).")
            st.rerun()

    with tab_compat:
        st.markdown("Live verification of model mappings, local offline caches, and gTTS speech support:")
        report = get_language_compatibility_report(
            models_dir=config.models_dir,
            piper_dir=config.piper_dir,
            piper_binary=config.piper_binary,
            nllb_model=config.nllb_fallback_model,
        )
        st.dataframe(report, width="stretch")
