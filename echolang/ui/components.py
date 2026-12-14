"""Reusable Streamlit UI components for translation output, confidence, audio, and QR sharing."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.languages import check_gtts_compatibility, format_language_label, get_language
from echolang.qr_share import generate_qr_code
from echolang.translator import TranslationResult
from echolang.tts import TTSEngine, TTSResult
from echolang.ui.styles import chips_html, render_waveform_header


def render_confidence_card(result: TranslationResult) -> None:
    """Display an honest translation reliability indicator without fabricating accuracy."""
    conf = result.confidence
    if conf is None:
        return

    score_text = f"{conf.score * 100:.1f}%" if conf.score is not None else "Unavailable"
    badge_color = {
        "High": "#2F6B4A",
        "Moderate": "#8A5A12",
        "Low": "#9B2C2C",
    }.get(conf.label, "#5C554C")

    meter_cls = {"High": "high", "Moderate": "mid", "Low": "low"}.get(conf.label, "na")
    meter_w = 0 if conf.score is None else max(0.0, min(100.0, conf.score * 100))

    with st.expander(f"Confidence & Quality Estimate: {conf.label} ({score_text})", expanded=False):
        st.markdown(
            f"<div class='echo-meter-wrap'><div style='font-size:.82rem;opacity:.9;'>Reliability meter</div>"
            f"<div class='echo-meter-track' role='progressbar' aria-valuemin='0' aria-valuemax='100' "
            f"aria-valuenow='{meter_w:.0f}'><div class='echo-meter-fill {meter_cls}' style='width:{meter_w:.1f}%;'></div></div></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<span style='display:inline-block;padding:4px 10px;border-radius:999px;"
            f"background:{badge_color}22;border:1px solid {badge_color};color:{badge_color};font-weight:700;'>"
            f"{conf.label} — {score_text}</span>",
            unsafe_allow_html=True,
        )
        st.caption(conf.explanation)
        st.json(conf.signals)


def render_context_and_alternatives(result: TranslationResult, key_prefix: str) -> None:
    """Display context-aware idiom notes, ambiguous term tips, and alternative translations."""
    ci = result.context_insight
    has_insights = bool(ci and (ci.matched_idioms or ci.ambiguous_terms or ci.context_note))
    has_alts = bool(result.alternatives)
    if not has_insights and not has_alts:
        return

    with st.expander("Context Insights & Alternative Translations", expanded=has_insights):
        if ci:
            if ci.context_note:
                st.info(ci.context_note)
            if ci.applied_paraphrase:
                st.caption(f"Idiom-paraphrased input used: \"{ci.applied_paraphrase}\"")
            for idiom in ci.matched_idioms:
                st.markdown(
                    f"- **Idiom `{idiom['phrase']}`**: {idiom['meaning']}. "
                    f"*{idiom['literal_warning']}* Guidance: {idiom['guidance']}"
                )
            for amb in ci.ambiguous_terms:
                senses = "; ".join(amb.get("senses", []))
                st.markdown(
                    f"- **Ambiguous word `{amb['term']}`**: {senses}. Tip: {amb.get('tip', '')}"
                )

        if result.alternatives:
            st.markdown("**Alternative Beam Candidates:**")
            for idx, alt in enumerate(result.alternatives, start=1):
                st.code(alt, language=None)


def render_translation_output_block(
    *,
    result: TranslationResult,
    key_prefix: str,
    config: EchoLangConfig,
    db: DatabaseManager,
    tts_engine: TTSEngine,
    prefs: dict[str, Any],
    history_id: int | None = None,
) -> None:
    """Render translated text, confidence, context insights, TTS audio, download, QR, and favorite save."""
    if not result.success:
        st.error(f"Translation failed: {result.error}")
        return

    src_label = format_language_label(result.source_lang)
    tgt_label = format_language_label(result.target_lang)
    tgt_spec = get_language(result.target_lang)
    dir_attr = "rtl" if (tgt_spec and tgt_spec.rtl) else "ltr"

    meta_parts = [f"{src_label} -> {tgt_label}"]
    if result.detected_lang:
        det_pct = (
            f" ({result.detection_confidence * 100:.0f}%)"
            if result.detection_confidence is not None
            else ""
        )
        meta_parts.append(f"Detected: {result.detected_lang}{det_pct}")
    meta_parts.append(f"Backend: {result.backend} ({result.model_id})")
    if result.from_cache:
        meta_parts.append("Served from cache")
    if result.chunks_processed > 1:
        meta_parts.append(f"Chunks: {result.chunks_processed}")

    chip_items: list[tuple[str, str]] = [(meta_parts[0], "")]
    for part in meta_parts[1:]:
        tone = "emerald" if part.startswith("Served") else "amber" if part.startswith("Chunks") else "cyan"
        chip_items.append((part, tone))
    st.markdown(chips_html(chip_items), unsafe_allow_html=True)
    safe_translation = html.escape(result.translated_text)
    st.markdown(
        f'<div class="echo-translation-box" dir="{dir_attr}" aria-label="Translated text">{safe_translation}</div>',
        unsafe_allow_html=True,
    )

    render_confidence_card(result)
    render_context_and_alternatives(result, key_prefix=key_prefix)

    # --- Audio Synthesis & Speed Controls ---
    st.markdown("#### Speech & Sharing")
    gtts_ok, gtts_note = check_gtts_compatibility(result.target_lang)
    if not gtts_ok:
        st.warning(f"TTS Compatibility Notice: {gtts_note}")

    speed_col1, speed_col2, speed_col3 = st.columns([1.2, 1.2, 1.3])
    with speed_col1:
        playback_speed = st.select_slider(
            "Playback Speed (post-processed)",
            options=[0.75, 1.0, 1.25, 1.5],
            value=float(prefs.get("playback_speed", 1.0))
            if float(prefs.get("playback_speed", 1.0)) in {0.75, 1.0, 1.25, 1.5}
            else 1.0,
            key=f"{key_prefix}_playback_speed",
            help="Time-stretches the generated audio without changing pitch.",
        )
    with speed_col2:
        tts_slow = st.checkbox(
            "Regenerate TTS Slow Cadence",
            value=bool(prefs.get("tts_slow", False)),
            key=f"{key_prefix}_tts_slow",
            help="Asks gTTS (slow=True) or Piper (length_scale=1.25) to synthesize slower speech directly.",
        )
    with speed_col3:
        gen_audio_btn = st.button(
            "Generate & Play Audio",
            key=f"{key_prefix}_gen_audio",
            width="stretch",
            type="primary",
        )

    audio_state_key = f"{key_prefix}_last_tts"
    if gen_audio_btn:
        with st.spinner("Synthesizing speech..."):
            tts_res = tts_engine.synthesize(
                result.translated_text,
                lang_code=result.target_lang,
                source_lang=result.source_lang,
                engine_pref=str(prefs.get("tts_engine", "auto")),
                offline_override=bool(prefs.get("offline_mode", False)),
                accent_tld=str(prefs.get("tts_accent", "com")),
                tts_slow=tts_slow,
                playback_speed=float(playback_speed),
                piper_voice=str(prefs.get("piper_voice", "")),
                pyttsx3_voice=str(prefs.get("pyttsx3_voice", "")),
            )
            st.session_state[audio_state_key] = tts_res
            if tts_res.success and history_id and tts_res.audio_id:
                db.attach_audio_to_history(history_id, tts_res.audio_id)

    tts_res: TTSResult | None = st.session_state.get(audio_state_key)
    audio_filename = ""
    if tts_res is not None:
        if tts_res.success and tts_res.file_path and Path(tts_res.file_path).exists():
            audio_filename = tts_res.filename
            render_waveform_header(
                f"Engine: {tts_res.engine} | Voice: {tts_res.voice_name} | "
                f"Playback Speed: {tts_res.playback_speed:.2f}x | "
                f"Slow TTS: {'Yes' if tts_res.tts_slow else 'No'}"
            )
            audio_bytes = Path(tts_res.file_path).read_bytes()
            mime = "audio/mp3" if tts_res.filename.endswith(".mp3") else "audio/wav"
            st.audio(audio_bytes, format=mime, autoplay=bool(prefs.get("auto_play_audio", False)))

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label=f"Download Audio ({tts_res.filename})",
                    data=audio_bytes,
                    file_name=tts_res.filename,
                    mime=mime,
                    key=f"{key_prefix}_dl_audio",
                    width="stretch",
                )
            with dl_col2:
                st.caption(
                    f"Saved in local audio library ({tts_res.file_size_bytes / 1024:.1f} KB"
                    + (f", {tts_res.duration_sec}s" if tts_res.duration_sec else "")
                    + ")."
                )
        elif not tts_res.success:
            st.error(f"Audio generation failed: {tts_res.error}")

    # --- Save to Favorites & QR Share ---
    act_col1, act_col2 = st.columns(2)
    with act_col1:
        with st.expander("Save to Favorites"):
            fav_cat = st.text_input("Category", value="General", key=f"{key_prefix}_fav_cat")
            fav_notes = st.text_input("Notes (optional)", value="", key=f"{key_prefix}_fav_notes")
            if st.button("Bookmark Phrase", key=f"{key_prefix}_save_fav", use_container_width=True):
                db.add_favorite(
                    source_text=result.source_text,
                    translated_text=result.translated_text,
                    source_lang=result.source_lang,
                    target_lang=result.target_lang,
                    category=fav_cat,
                    notes=fav_notes,
                )
                st.success("Saved to Favorite Phrases!")
                st.toast("Saved to favorites", icon="⭐")

    with act_col2:
        with st.expander("QR Code Share"):
            include_src = st.checkbox(
                "Include source text in QR",
                value=False,
                key=f"{key_prefix}_qr_bilingual",
            )
            qr_res = generate_qr_code(
                translated_text=result.translated_text,
                source_text=result.source_text,
                source_lang=result.source_lang,
                target_lang=result.target_lang,
                audio_filename=audio_filename,
                config=config,
                include_source=include_src,
            )
            if qr_res.success:
                st.image(qr_res.png_bytes, width=210, caption="Scan with any QR reader")
                st.caption(qr_res.notice)
                st.download_button(
                    "Download QR PNG",
                    data=qr_res.png_bytes,
                    file_name=f"echolang_qr_{result.target_lang}.png",
                    mime="image/png",
                    key=f"{key_prefix}_dl_qr",
                    width="stretch",
                )
            else:
                st.warning(qr_res.error)
