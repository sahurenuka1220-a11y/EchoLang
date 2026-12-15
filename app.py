"""EchoLang 2.0 — Main Streamlit Application Entrypoint."""

from __future__ import annotations

import html

import streamlit as st

# Defined here so the app starts even if the package name conflicts with the
# GitHub repo folder name "echolang" on Streamlit Cloud.
__app_name__ = "EchoLang"
__tagline__ = "Your Voice, Every Language, Zero Barriers"
__version__ = "2.2.3"

try:
    from echolang import __app_name__ as _n, __tagline__ as _t, __version__ as _v
    __app_name__, __tagline__, __version__ = _n, _t, _v
except Exception:
    pass

from echolang.accessibility import PAGE_LABELS, parse_voice_command
from echolang.cache import TranslationCache
from echolang.config import EchoLangConfig, get_config
from echolang.database import DatabaseManager
from echolang.emergency import EmergencyPackManager
from echolang.learning import LanguageLearningManager
from echolang.ocr import OCREngine
from echolang.speech import SpeechRecognizer
from echolang.translator import TranslationEngine
from echolang.tts import TTSEngine
from echolang.ui.pages import (
    render_camera_translator,
    render_conversation_mode,
    render_dashboard,
    render_document_translator,
    render_emergency_mode,
    render_favorites,
    render_language_learning,
    render_settings,
    render_text_translator,
    render_translation_history,
    render_voice_studio,
)
from echolang.ui.landing import render_landing
from echolang.ui.styles import LOGO_SVG, inject_theme_css
from echolang.utils import cleanup_stale_temp_files


_PAGE_ICONS = {
    "Dashboard": "🏠",
    "Text Translator": "✍️",
    "Voice Studio": "🎙️",
    "Camera Translator": "📷",
    "Document Translator": "📄",
    "Conversation Mode": "💬",
    "Language Learning": "🎓",
    "Emergency Mode": "🚨",
    "Translation History": "🕘",
    "Favorites": "⭐",
    "Settings": "⚙️",
}


@st.cache_resource
def _get_services() -> tuple[
    EchoLangConfig,
    DatabaseManager,
    TranslationCache,
    TranslationEngine,
    SpeechRecognizer,
    TTSEngine,
    OCREngine,
    EmergencyPackManager,
    LanguageLearningManager,
]:
    config = get_config()
    cleanup_stale_temp_files(config.temp_dir, config.temp_ttl_minutes)
    db = DatabaseManager(config.db_path)
    cache = TranslationCache(db)
    translator = TranslationEngine(config, cache=cache)
    speech = SpeechRecognizer(config)
    tts_engine = TTSEngine(config, db)
    ocr_engine = OCREngine(config)
    emergency = EmergencyPackManager(config)
    learning = LanguageLearningManager(config, db)
    return config, db, cache, translator, speech, tts_engine, ocr_engine, emergency, learning


def main() -> None:
    st.set_page_config(
        page_title=f"{__app_name__} — {__tagline__}",
        page_icon="🔊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    (
        config,
        db,
        cache,
        translator,
        speech,
        tts_engine,
        ocr_engine,
        emergency,
        learning,
    ) = _get_services()

    prefs = db.get_preferences()

    inject_theme_css(
        high_contrast=bool(prefs.get("high_contrast", False)),
        font_scale=float(prefs.get("font_scale", 1.0)),
        large_buttons=bool(prefs.get("large_buttons", False)),
    )

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGE_LABELS:
        st.session_state["nav_page"] = "Dashboard"

    # Immersive landing page first; "Start Translating" switches to the application.
    st.session_state.setdefault("show_landing", True)
    if st.session_state["show_landing"]:
        render_landing(
            config=config,
            db=db,
            translator=translator,
            speech=speech,
            tts_engine=tts_engine,
            ocr_engine=ocr_engine,
            learning=learning,
            prefs=prefs,
        )
        return

    with st.sidebar:
        st.markdown(
            f"<div class='echo-brand-box'><div class='echo-brand-logo'>{LOGO_SVG}</div>"
            f"<div><div class='echo-brand-title'>{html.escape(__app_name__)}</div>"
            f"<div class='echo-brand-sub'>{html.escape(__tagline__)} · v{html.escape(str(__version__))}</div></div></div>",
            unsafe_allow_html=True,
        )
        _offline_now = bool(prefs.get("offline_mode", False))
        st.markdown(
            f"<div class='echo-status'><span class='echo-dot{' off' if _offline_now else ''}'></span>"
            f"{'Offline mode' if _offline_now else 'Online + local models'}</div>",
            unsafe_allow_html=True,
        )

        # Keep the radio in sync when other pages change nav_page programmatically.
        if st.session_state.get("sidebar_nav_radio") != st.session_state["nav_page"]:
            st.session_state["sidebar_nav_radio"] = st.session_state["nav_page"]

        def _on_nav_change() -> None:
            st.session_state["nav_page"] = st.session_state["sidebar_nav_radio"]

        st.radio(
            "Navigation",
            options=PAGE_LABELS,
            format_func=lambda label: f"{_PAGE_ICONS.get(label, '•')}  {label}",
            key="sidebar_nav_radio",
            on_change=_on_nav_change,
        )

        st.button(
            "🏠 Home",
            key="sb_home",
            width="stretch",
            on_click=lambda: st.session_state.__setitem__("show_landing", True),
        )
        st.divider()
        st.markdown("**Quick Accessibility & Mode**")
        hc_toggle = st.checkbox(
            "High Contrast",
            value=bool(prefs.get("high_contrast", False)),
            key="sb_hc",
        )
        off_toggle = st.checkbox(
            "Offline Mode",
            value=bool(prefs.get("offline_mode", False)),
            key="sb_offline",
        )
        if hc_toggle != bool(prefs.get("high_contrast", False)) or off_toggle != bool(
            prefs.get("offline_mode", False)
        ):
            db.set_preferences({"high_contrast": hc_toggle, "offline_mode": off_toggle})
            st.rerun()

        if bool(prefs.get("voice_navigation", False)):
            st.divider()
            st.markdown("**Voice-Assisted Navigation**")
            nav_audio = st.audio_input("Speak a command (e.g. 'Open Emergency Mode')", key="sb_voice_nav")
            if nav_audio is not None and st.button("Run Voice Command", key="sb_voice_go"):
                asr = speech.transcribe_bytes(
                    nav_audio.getvalue(),
                    filename="voice_nav.wav",
                    language_hint="en",
                    offline_override=bool(prefs.get("offline_mode", False)),
                )
                if asr.success:
                    outcome = parse_voice_command(asr.text)
                    st.info(outcome.announcement)
                    if outcome.matched and outcome.action_type == "navigate":
                        st.session_state["nav_page"] = outcome.target_value
                        st.rerun()
                    elif outcome.matched and outcome.action_type == "accessibility":
                        updates = dict(outcome.target_value)
                        if "font_delta" in updates:
                            cur_scale = float(prefs.get("font_scale", 1.0))
                            new_scale = max(0.85, min(1.5, round(cur_scale + updates["font_delta"], 2)))
                            db.set_preference("font_scale", new_scale)
                        else:
                            db.set_preferences(updates)
                        st.rerun()
                else:
                    st.error(asr.error)

        if bool(prefs.get("keyboard_hints", True)):
            st.divider()
            st.caption(
                "Keyboard Tip: Press `Tab` / `Shift+Tab` to move across controls, "
                "`Space` or `Enter` to activate buttons, and arrow keys inside menus."
            )

    page = st.session_state["nav_page"]

    if page == "Dashboard":
        render_dashboard(
            config=config,
            db=db,
            cache=cache,
            translator=translator,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Text Translator":
        render_text_translator(
            config=config,
            db=db,
            translator=translator,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Voice Studio":
        render_voice_studio(
            config=config,
            db=db,
            translator=translator,
            speech=speech,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Camera Translator":
        render_camera_translator(
            config=config,
            db=db,
            translator=translator,
            ocr_engine=ocr_engine,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Document Translator":
        render_document_translator(
            config=config,
            db=db,
            translator=translator,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Conversation Mode":
        render_conversation_mode(
            config=config,
            db=db,
            translator=translator,
            speech=speech,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Language Learning":
        render_language_learning(
            db=db,
            learning=learning,
            speech=speech,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Emergency Mode":
        render_emergency_mode(
            db=db,
            emergency=emergency,
            translator=translator,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Translation History":
        render_translation_history(
            db=db,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Favorites":
        render_favorites(
            db=db,
            tts_engine=tts_engine,
            prefs=prefs,
        )
    elif page == "Settings":
        render_settings(
            config=config,
            db=db,
            cache=cache,
            tts_engine=tts_engine,
            prefs=prefs,
        )


if __name__ == "__main__":
    main()
