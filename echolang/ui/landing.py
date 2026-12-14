"""Immersive landing experience for EchoLang 2.0 (UI only).

Design notes
------------
* Interactive visuals (globe, language network, feature explorer) are self-contained
  HTML/JS/canvas blocks rendered with ``st.components.v1.html``. They use no external
  libraries and only read real data passed in from Python (supported languages, TTS
  compatibility, RTL flags, page descriptions).
* Everything that *does* something (translate, record, OCR, document extraction, TTS,
  vocabulary) is a native Streamlit widget wired to the existing engines, so results
  are real and history / favorites / cache keep working.
* Scroll-reveal uses pure CSS ``animation-timeline: view()`` where supported and
  gracefully shows content immediately elsewhere.
"""

from __future__ import annotations

import html
import io
import json
import wave
from array import array
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from echolang import __app_name__, __version__
from echolang.cache import TranslationCache  # noqa: F401  (kept for signature parity)
from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.documents import extract_document_text
from echolang.languages import (
    ALL_LANGUAGE_CODES,
    TARGET_LANGUAGE_CODES,
    check_gtts_compatibility,
    format_language_label,
    get_language,
)
from echolang.learning import LanguageLearningManager
from echolang.ocr import OCREngine
from echolang.speech import SpeechRecognizer
from echolang.translator import TranslationEngine
from echolang.tts import TTSEngine
from echolang.ui.components import render_translation_output_block
from echolang.ui.pages import _lang_format, _lang_selector_options, _record_translation_history
from echolang.ui.styles import LOGO_SVG, stat_tile_html

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
DOC_EXTS = {".pdf", ".docx", ".txt"}

# slug, page label (must match PAGE_LABELS), title, description, icon key
FEATURES: list[tuple[str, str, str, str, str]] = [
    ("dashboard", "Dashboard", "Dashboard",
     "Your command center: live stats, quick translation, recent activity and favorite phrases at a glance.", "dashboard"),
    ("text", "Text Translator", "Text Translator",
     "Context-aware translation with auto language detection, idiom insights, confidence diagnostics, MP3 and QR sharing.", "text"),
    ("voice", "Voice Studio", "Voice Studio",
     "Record or upload speech, transcribe it with Whisper, detect the language, translate and speak it back.", "voice"),
    ("camera", "Camera Translator", "Camera Translator",
     "Point at signs, menus and forms. OCR extracts the text, you verify it, then translate and listen.", "camera"),
    ("document", "Document Translator", "Document Translator",
     "Upload PDF, DOCX or TXT files and get translated documents back, chunked safely for long passages.", "document"),
    ("conversation", "Conversation Mode", "Conversation Mode",
     "A two-person live dialogue where each side speaks their language and sees theirs, with a summary at the end.", "conversation"),
    ("learning", "Language Learning", "Language Learning",
     "Vocabulary, sentence practice, pronunciation scored through Whisper, and quizzes with saved progress.", "learning"),
    ("emergency", "Emergency Mode", "Emergency Mode",
     "Large one-tap offline phrase packs for urgent medical and safety situations. Downloadable as JSON.", "emergency"),
    ("history", "Translation History", "Translation History",
     "Search, filter, replay audio, bookmark or delete every past translation stored locally in SQLite.", "history"),
    ("favorites", "Favorites", "Favorites",
     "Organize, edit, speak and reuse the phrases you rely on most, in one click.", "favorites"),
    ("settings", "Settings", "Settings",
     "Voices and accents, offline mode, accessibility (contrast, text size, big buttons), cache and compatibility.", "settings"),
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _md(markup: str) -> None:
    """Render HTML via st.markdown, stripping indentation so it is never parsed as a code block."""
    cleaned = "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _json_for_script(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


def _language_payload(limit: int = 24) -> list[dict[str, Any]]:
    """Real language data for the interactive visuals."""
    out: list[dict[str, Any]] = []
    for code in ALL_LANGUAGE_CODES[:limit]:
        try:
            spec = get_language(code)
            ok, note = check_gtts_compatibility(code)
            label = format_language_label(code)
        except Exception:  # keep the landing page alive if one entry is odd
            continue
        out.append(
            {
                "code": code,
                "label": label,
                "short": label.split(" (")[0],
                "rtl": bool(getattr(spec, "rtl", False)),
                "tts": bool(ok),
                "note": str(note or "")[:160],
                "target": code in TARGET_LANGUAGE_CODES,
            }
        )
    return out


def _wave_heights(data: bytes, bars: int = 56) -> list[int] | None:
    """Real amplitude envelope of a recorded WAV (None if it cannot be decoded)."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            width, ch, frames = wf.getsampwidth(), wf.getnchannels(), wf.getnframes()
            raw = wf.readframes(frames)
        if width == 2:
            samples = array("h"); samples.frombytes(raw[: len(raw) // 2 * 2]); peak_ref = 32768
        elif width == 1:
            samples = array("b", [b - 128 for b in raw]); peak_ref = 128
        else:
            return None
        samples = samples[::ch] if ch > 1 else samples
        if not len(samples):
            return None
        step = max(1, len(samples) // bars)
        peaks = [max(abs(v) for v in samples[i * step:(i + 1) * step] or [0]) / peak_ref for i in range(bars)]
        top = max(peaks) or 1.0
        return [int(8 + (p / top) ** 0.7 * 52) for p in peaks]
    except Exception:
        return None


def _activity_days(rows: list[dict[str, Any]]) -> Counter:
    days: Counter = Counter()
    for row in rows or []:
        try:
            days[date.fromisoformat(str(row["created_at"])[:10])] += 1
        except Exception:
            continue
    return days


def _streaks(days: Counter) -> tuple[int, int]:
    """Return (current streak, best streak) from active dates."""
    if not days:
        return 0, 0
    today = date.today()
    cur, d = 0, today if today in days else today - timedelta(days=1)
    while d in days:
        cur, d = cur + 1, d - timedelta(days=1)
    best = run = 0
    prev = None
    for d in sorted(days):
        run = run + 1 if prev and (d - prev).days == 1 else 1
        best, prev = max(best, run), d
    return cur, best


def _go_app(page: str = "Dashboard") -> None:
    """Callback: leave the landing page and open an application page."""
    st.session_state["show_landing"] = False
    st.session_state["nav_page"] = page


def _apply_pair_bridge() -> None:
    """Callback: the language-universe visual sends 'src|tgt' through a hidden input."""
    raw = str(st.session_state.get("land_pair_bridge", ""))
    st.session_state["land_pair_bridge"] = ""
    if "|" not in raw:
        return
    a, b = raw.split("|", 1)
    if a in ALL_LANGUAGE_CODES and b in TARGET_LANGUAGE_CODES:
        st.session_state["land_src"], st.session_state["land_tgt"] = a, b
        st.toast(f"Language pair set: {format_language_label(a)} → {format_language_label(b)}", icon="🌐")


def _swap_demo_langs() -> None:
    src = st.session_state.get("land_src", "auto")
    tgt = st.session_state.get("land_tgt")
    if src == "auto" or tgt is None:
        st.toast("Choose a specific source language to swap.", icon="ℹ️")
        return
    if src in TARGET_LANGUAGE_CODES:
        st.session_state["land_src"], st.session_state["land_tgt"] = tgt, src


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
LANDING_CSS = r"""
<style>
header[data-testid="stHeader"],
section[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1320px; padding-top: 0 !important; padding-bottom: 2rem; }

/* ---------- nav ---------- */
.land-nav { position: fixed; top: 0; left: 0; right: 0; z-index: 1000000; display: flex; align-items: center; justify-content: space-between;
  padding: .85rem clamp(1rem, 4vw, 3rem); background: linear-gradient(180deg, rgba(237,232,224,.97), rgba(237,232,224,0)); backdrop-filter: blur(6px); }
.land-brand { display: flex; align-items: center; gap: .6rem; font-family: 'Playfair Display', Georgia, serif; font-weight: 700; font-size: 1.3rem;
  color: var(--ink); letter-spacing: -.01em; text-decoration: none; }
.land-brand svg { width: 34px; height: 34px; }
.land-links { display: flex; gap: clamp(.7rem, 2vw, 1.7rem); }
.land-links a { color: var(--ink-2); text-decoration: none; font-size: .88rem; font-weight: 600; position: relative; padding: .2rem 0; }
.land-links a::after { content: ""; position: absolute; left: 0; bottom: -2px; height: 2px; width: 0; background: var(--ink); transition: width .25s ease; }
.land-links a:hover { color: var(--ink); } .land-links a:hover::after { width: 100%; }
@media (max-width: 760px) { .land-links { display: none; } }

/* ---------- hero ---------- */
.land-hero-left { padding-top: clamp(5.5rem, 14vh, 8rem); }
.land-eyebrow { display: inline-flex; align-items: center; gap: .55rem; padding: .35rem .9rem; border-radius: 999px; border: 1px solid var(--line-strong);
  background: var(--surface); font-size: .8rem; font-weight: 600; color: var(--ink-2); }
.land-h1 { font-family: 'Playfair Display', Georgia, serif; font-weight: 700; margin: 1.1rem 0 1.2rem; font-size: clamp(2.7rem, 6.2vw, 5.6rem);
  line-height: 1.03; letter-spacing: -.02em; color: var(--ink); }
.land-h1 .w { display: inline-block; opacity: 0; transform: translateY(46px) rotate(2deg); animation: landWord .95s cubic-bezier(.2,.8,.2,1) forwards;
  animation-delay: calc(var(--i) * .13s + .15s); }
.land-h1 .grad, .land-grad { font-style: italic; color: var(--taupe); }
@keyframes landWord { to { opacity: 1; transform: none; } }
.land-lead { color: var(--ink-2); font-size: clamp(1.02rem, 1.5vw, 1.2rem); max-width: 52ch; line-height: 1.75; margin-bottom: 1.5rem; }
.land-scroll { display: flex; align-items: center; gap: .7rem; color: var(--muted); font-size: .78rem; letter-spacing: .18em; text-transform: uppercase; margin-top: 1.6rem; }
.land-scroll b { width: 22px; height: 36px; border: 2px solid var(--taupe-2); border-radius: 12px; position: relative; display: block; }
.land-scroll b::after { content: ""; position: absolute; left: 50%; top: 6px; width: 4px; height: 8px; margin-left: -2px; border-radius: 3px; background: var(--taupe);
  animation: landWheel 1.6s ease-in-out infinite; }
@keyframes landWheel { 0% { opacity: 0; transform: translateY(0); } 40% { opacity: 1; } 100% { opacity: 0; transform: translateY(14px); } }

/* ---------- buttons ---------- */
.st-key-land_start button, .st-key-land_final button { min-height: 58px !important; padding: 0 2rem !important; font-size: 1.05rem !important; border-radius: 12px !important;
  background: var(--noir) !important; color: var(--on-noir) !important; font-weight: 700 !important; border: 1px solid var(--noir) !important; box-shadow: 0 12px 28px rgba(14,14,14,.28); }
.st-key-land_start button p, .st-key-land_final button p { color: var(--on-noir) !important; }
.st-key-land_start button:hover, .st-key-land_final button:hover { background: var(--taupe) !important; border-color: var(--taupe) !important; transform: translateY(-2px); }
.land-cta { display: inline-flex; align-items: center; justify-content: center; min-height: 58px; padding: 0 1.8rem; border-radius: 12px; text-decoration: none !important;
  font-weight: 700; font-size: 1.05rem; color: var(--ink) !important; width: 100%; border: 1px solid var(--ink); background: transparent; transition: all .2s ease; box-sizing: border-box; }
.land-cta:hover { background: var(--noir); color: var(--on-noir) !important; transform: translateY(-2px); }

/* ---------- sections ---------- */
.land-sec { margin-top: clamp(4.5rem, 10vw, 8rem); }
.land-kicker { display: flex; align-items: center; gap: .8rem; font-size: .8rem; letter-spacing: .2em; text-transform: uppercase; color: var(--taupe); font-weight: 700; }
.land-kicker::before { content: ""; width: 42px; height: 2px; background: var(--taupe); }
.land-title { font-family: 'Playfair Display', Georgia, serif; font-weight: 700; font-size: clamp(2.1rem, 5.2vw, 4.4rem); line-height: 1.06; letter-spacing: -.015em;
  margin: .8rem 0 .9rem; color: var(--ink); max-width: 18ch; }
.land-title.wide { max-width: 26ch; }
.land-sub { color: var(--ink-2); font-size: clamp(1rem, 1.4vw, 1.15rem); line-height: 1.75; max-width: 62ch; margin-bottom: 1.4rem; }

@supports (animation-timeline: view()) {
  [data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:not(:has(.land-nav)):not(:has(.land-h1)) {
    animation: landReveal linear both; animation-timeline: view(); animation-range: entry 0% entry 28%; }
}
@supports not (animation-timeline: view()) {
  [data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:not(:has(.land-nav)):not(:has(.land-h1)) { animation: landReveal .7s cubic-bezier(.2,.8,.2,1) both; }
}
@keyframes landReveal { from { opacity: 0; transform: translateY(36px); } to { opacity: 1; transform: none; } }

/* ---------- loaders ---------- */
.land-scan { position: relative; overflow: hidden; border: 1px solid var(--line-strong); border-radius: 14px; padding: 1.4rem 1.5rem; background: var(--surface); }
.land-scan::after { content: ""; position: absolute; left: 0; right: 0; height: 3px; top: 0; background: linear-gradient(90deg, transparent, var(--taupe), transparent);
  box-shadow: 0 0 22px 3px rgba(84,70,58,.5); animation: landScan 1.7s ease-in-out infinite; }
@keyframes landScan { 0%, 100% { top: 0; } 50% { top: calc(100% - 3px); } }
.land-scan span { display: block; height: 11px; margin: 12px 0; border-radius: 6px;
  background: linear-gradient(90deg, rgba(84,70,58,.10), rgba(84,70,58,.28), rgba(84,70,58,.10)); background-size: 200% 100%; animation: landShimmer 1.3s linear infinite; }
.land-scan span:nth-child(2) { width: 82%; } .land-scan span:nth-child(3) { width: 64%; } .land-scan span:nth-child(4) { width: 90%; }
@keyframes landShimmer { to { background-position: -200% 0; } }
.land-scan-label { font-size: .8rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--taupe); }
.st-key-land_result .echo-translation-box { animation: landType .8s cubic-bezier(.2,.8,.2,1) both; }
@keyframes landType { from { clip-path: inset(0 100% 0 0); opacity: .2; } to { clip-path: inset(0 0 0 0); opacity: 1; } }

/* ---------- voice ---------- */
.land-wave { display: flex; align-items: center; gap: 4px; height: 64px; padding: 0 .4rem; }
.land-wave i { flex: 1; min-width: 3px; max-width: 10px; border-radius: 6px; background: linear-gradient(180deg, var(--taupe), var(--noir)); height: var(--h);
  transform-origin: center; animation: echoPulse 2.2s ease-in-out infinite; animation-delay: var(--d); opacity: .85; }
.land-wave.live i { animation-duration: .55s; opacity: 1; }
.land-status { display: inline-flex; align-items: center; gap: .5rem; padding: .3rem .85rem; border-radius: 999px; font-size: .82rem; font-weight: 700;
  border: 1px solid var(--line-strong); background: var(--surface); color: var(--ink-2); }
.land-status.busy { border-color: var(--warn); color: var(--warn); } .land-status.ok { border-color: var(--ok); color: var(--ok); }
.land-bubble { border-left: 4px solid var(--taupe); background: var(--surface); border-radius: 0 12px 12px 0; padding: 1rem 1.2rem; font-family: 'Noto Sans','Inter',sans-serif; font-size: 1.1rem; color: var(--ink); }

/* ---------- flip cards ---------- */
.land-card-wrap { perspective: 1400px; max-width: 560px; margin: .6rem auto 1rem; }
.land-card { position: relative; height: 270px; transform-style: preserve-3d; }
.land-card.enter { animation: landEnter .5s cubic-bezier(.2,.8,.2,1) both; }
.land-card.flipped { animation: landFlip .75s cubic-bezier(.3,.7,.2,1) forwards; }
@keyframes landFlip { from { transform: rotateY(0); } to { transform: rotateY(180deg); } }
@keyframes landEnter { from { opacity: 0; transform: translateX(34px) rotate(1.5deg); } to { opacity: 1; transform: none; } }
.land-face { position: absolute; inset: 0; border-radius: 20px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 1.5rem;
  -webkit-backface-visibility: hidden; backface-visibility: hidden; box-shadow: 0 22px 44px rgba(14,14,14,.3); color: var(--on-noir); }
.land-face.front { background: linear-gradient(145deg, #0E0E0E, #2A241F); }
.land-face.back { transform: rotateY(180deg); background: linear-gradient(145deg, #54463A, #2A211A); }
.land-face .big { font-family: 'Playfair Display', 'Noto Sans', serif; font-weight: 700; font-size: clamp(1.9rem, 4vw, 2.9rem); line-height: 1.15; }
.land-face .small { margin-top: .6rem; color: var(--taupe-2); font-size: .9rem; letter-spacing: .08em; text-transform: uppercase; }
.land-face.back .small { color: #E4DACB; }
.land-progress { height: 8px; border-radius: 999px; background: var(--bg-2); overflow: hidden; max-width: 560px; margin: 0 auto .4rem; }
.land-progress div { height: 100%; border-radius: 999px; background: var(--noir); transition: width .5s ease; }

/* ---------- final + footer ---------- */
.land-final { text-align: center; padding: clamp(3rem, 8vw, 6rem) 1rem 1rem; position: relative; }
.land-final::before { content: ""; position: absolute; inset: 0; z-index: -1; background: radial-gradient(60% 60% at 50% 40%, rgba(84,70,58,.16), transparent 70%); }
.land-final .land-title { margin-left: auto; margin-right: auto; max-width: 20ch; font-size: clamp(2.2rem, 6vw, 5.2rem); }
.land-footer { margin-top: 5rem; padding: 2rem 0 1rem; border-top: 1px solid var(--line-strong); display: grid; gap: 1.5rem; grid-template-columns: 1.4fr 1fr 1fr; color: var(--muted); font-size: .92rem; line-height: 1.7; }
.land-footer h4 { color: var(--ink); font-size: .8rem; letter-spacing: .16em; text-transform: uppercase; margin: 0 0 .7rem; }
.land-footer a { display: block; color: var(--ink-2); text-decoration: none; padding: .15rem 0; }
.land-footer a:hover { color: var(--taupe); text-decoration: underline; }
@media (max-width: 760px) { .land-footer { grid-template-columns: 1fr; } }

/* hidden bridge between visuals and Streamlit state */
.st-key-land_pair_bridge_wrap { position: absolute !important; width: 1px; height: 1px; overflow: hidden; opacity: 0; pointer-events: none; }

/* streak calendar + score ring */
.land-cal { display: grid; grid-template-columns: repeat(14, 1fr); gap: 5px; max-width: 520px; }
.land-cal i { aspect-ratio: 1; border-radius: 5px; background: var(--bg-2); display: block; transition: transform .15s; }
.land-cal i:hover { transform: scale(1.25); }
.land-cal i.l1 { background: rgba(84,70,58,.4); } .land-cal i.l2 { background: var(--taupe); } .land-cal i.l3 { background: var(--noir); }
.land-cal i.today { outline: 2px solid var(--ink); outline-offset: 1px; }
.land-ring { --p: 0; width: 120px; height: 120px; border-radius: 50%; display: grid; place-items: center; margin: .4rem auto;
  background: conic-gradient(var(--noir) calc(var(--p) * 1%), var(--bg-2) 0); animation: landRing .9s ease both; }
.land-ring::before { content: attr(data-label); display: grid; place-items: center; width: 92px; height: 92px; border-radius: 50%; background: var(--surface);
  font-family: 'Playfair Display', serif; font-weight: 700; font-size: 1.5rem; color: var(--ink); }
@keyframes landRing { from { transform: scale(.7) rotate(-90deg); opacity: 0; } to { transform: none; opacity: 1; } }
.land-q { border: 1px solid var(--line); border-radius: 12px; padding: .65rem .95rem; margin: .4rem 0; background: var(--surface); color: var(--ink); }
.land-q.ok { border-color: var(--ok); background: rgba(47,107,74,.10); } .land-q.bad { border-color: var(--bad); background: rgba(155,44,44,.08); }
.st-key-land_open_strip .stButton > button { min-height: 44px !important; }
</style>
"""


# ---------------------------------------------------------------------------
# Self-contained interactive visuals (iframes)
# ---------------------------------------------------------------------------
_IFRAME_BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&family=Noto+Sans:wght@400;600;700&display=swap');
html,body{margin:0;height:100%;background:transparent;overflow:hidden;color:#0E0E0E;
 font-family:'Inter','Noto Sans',-apple-system,'Segoe UI',system-ui,sans-serif}
*{box-sizing:border-box}
"""

GLOBE_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>__BASE__
#wrap{position:relative;width:100%;height:100%}
canvas{position:absolute;inset:0;width:100%;height:100%;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.lab{position:absolute;transform:translate(-50%,-50%);padding:4px 11px;border-radius:999px;font-size:12px;font-weight:700;white-space:nowrap;
 border:1px solid #A49A87;background:rgba(248,245,240,.94);backdrop-filter:blur(6px);color:#0E0E0E;cursor:pointer;
 transition:opacity .25s,box-shadow .2s,border-color .2s;will-change:left,top}
.lab:hover,.lab.on{border-color:#0E0E0E;background:#0E0E0E;color:#F4EFE7;box-shadow:0 8px 20px rgba(14,14,14,.35);z-index:9}
.hint{position:absolute;left:50%;bottom:8px;transform:translateX(-50%);font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:#5C554C}
</style></head><body><div id="wrap"><canvas id="c" aria-label="Interactive globe of supported languages" role="img"></canvas><div id="labs"></div>
<div class="hint">Drag to spin · hover a language</div></div>
<script>
const LANGS=__LANGS__;
const COORD={en:[52,-1],hi:[22,78],es:[40,-4],fr:[46,2],ja:[36,138],bn:[24,90],ta:[11,78],te:[17,79],mr:[19,75],gu:[22,72],kn:[13,76],
 ml:[10,76],pa:[31,75],ur:[30,70],ar:[24,45],zh:[35,104],de:[51,10],ru:[56,38],pt:[-10,-52],it:[42,12],ko:[37,127],tr:[39,35],
 id:[-2,113],vi:[16,107],th:[15,101],sw:[-6,35],fa:[32,53],nl:[52,5],pl:[52,19],uk:[49,31],or:[20,85],as:[26,92],ne:[28,84]};
function hash(s){let h=7;for(const ch of s)h=(h*31+ch.charCodeAt(0))>>>0;return h}
LANGS.forEach(l=>{const c=COORD[l.code];if(c){l.lat=c[0];l.lon=c[1]}else{const h=hash(l.code);l.lat=(h%100)-50;l.lon=((h>>3)%340)-170}});
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),labsEl=document.getElementById('labs');
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
let W=0,H=0,R=0,cx=0,cy=0,rot=0,vel=reduce?0:0.0028,tilt=-0.38,drag=false,lx=0,ly=0,active=null,t0=performance.now();
const dots=[];const N=720;for(let i=0;i<N;i++){const y=1-2*(i+.5)/N,r=Math.sqrt(1-y*y),a=i*2.399963;dots.push([Math.asin(y),a])}
const labEls=LANGS.map((l,i)=>{const e=document.createElement('div');e.className='lab';e.textContent=l.short;e.title=l.label;
 e.onmouseenter=()=>{active=i;e.classList.add('on')};e.onmouseleave=()=>{active=null;e.classList.remove('on')};labsEl.appendChild(e);return e});
function vec(lat,lon){const p=lat*Math.PI/180,l=lon*Math.PI/180+rot;let x=Math.cos(p)*Math.sin(l),y=Math.sin(p),z=Math.cos(p)*Math.cos(l);
 const c=Math.cos(tilt),s=Math.sin(tilt);return[x,y*c-z*s,y*s+z*c]}
function resize(){const d=devicePixelRatio||1;W=cv.clientWidth;H=cv.clientHeight;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0);
 R=Math.min(W,H)*0.34;cx=W/2;cy=H/2-6}
addEventListener('resize',resize);resize();
cv.addEventListener('pointerdown',e=>{drag=true;lx=e.clientX;ly=e.clientY;cv.setPointerCapture(e.pointerId)});
addEventListener('pointerup',()=>drag=false);
addEventListener('pointermove',e=>{if(!drag)return;rot+=(e.clientX-lx)*0.008;tilt=Math.max(-1,Math.min(.4,tilt+(e.clientY-ly)*0.004));lx=e.clientX;ly=e.clientY});
const pairs=[];LANGS.forEach((l,i)=>{pairs.push([i,(i+1)%LANGS.length]);if(i>0)pairs.push([0,i]);if(LANGS.length>5)pairs.push([i,(i+3)%LANGS.length])});
function arc(a,b,t){const A=vec(a.lat,a.lon),B=vec(b.lat,b.lon);let dot=A[0]*B[0]+A[1]*B[1]+A[2]*B[2];dot=Math.max(-1,Math.min(1,dot));
 const om=Math.acos(dot)||.001,s=Math.sin(om);const k1=Math.sin((1-t)*om)/s,k2=Math.sin(t*om)/s;
 let p=[A[0]*k1+B[0]*k2,A[1]*k1+B[1]*k2,A[2]*k1+B[2]*k2];const lift=1+0.28*Math.sin(Math.PI*t)*(om/Math.PI);return[p[0]*lift,p[1]*lift,p[2]*lift]}
function frame(now){const T=(now-t0)/1000;if(!drag)rot+=vel;ctx.clearRect(0,0,W,H);
 let g=ctx.createRadialGradient(cx,cy,R*.2,cx,cy,R*1.5);g.addColorStop(0,'rgba(84,70,58,.24)');g.addColorStop(.55,'rgba(164,154,135,.10)');g.addColorStop(1,'rgba(0,0,0,0)');
 ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
 g=ctx.createRadialGradient(cx-R*.3,cy-R*.35,R*.1,cx,cy,R);g.addColorStop(0,'rgba(66,57,49,.98)');g.addColorStop(1,'rgba(14,14,14,.98)');
 ctx.beginPath();ctx.arc(cx,cy,R,0,7);ctx.fillStyle=g;ctx.fill();ctx.lineWidth=1.2;ctx.strokeStyle='rgba(164,154,135,.85)';ctx.stroke();
 for(const d of dots){const v=vec(d[0]*180/Math.PI,d[1]*180/Math.PI);if(v[2]<=0)continue;ctx.fillStyle='rgba(222,212,196,'+(0.15+v[2]*0.55)+')';
  ctx.fillRect(cx+v[0]*R,cy-v[1]*R,1.6,1.6)}
 pairs.forEach((p,k)=>{const a=LANGS[p[0]],b=LANGS[p[1]];if(a===b)return;const hi=active!==null&&(p[0]===active||p[1]===active);
  ctx.beginPath();let started=false;for(let i=0;i<=28;i++){const v=arc(a,b,i/28);if(v[2]<-.05){started=false;continue}
   const x=cx+v[0]*R,y=cy-v[1]*R;if(!started){ctx.moveTo(x,y);started=true}else ctx.lineTo(x,y)}
  if(hi){ctx.strokeStyle='rgba(14,14,14,.85)';ctx.lineWidth=4;ctx.stroke()}ctx.strokeStyle=hi?'#F4EFE7':'rgba(196,184,164,.55)';ctx.lineWidth=hi?1.8:1;ctx.stroke();
  const tt=((T*.22+k*.137)%1),v=arc(a,b,tt);if(v[2]>0){ctx.beginPath();ctx.arc(cx+v[0]*R,cy-v[1]*R,hi?3.2:2,0,7);ctx.fillStyle=hi?'#FFFFFF':'#E9DFCC';ctx.fill();ctx.lineWidth=1;ctx.strokeStyle='rgba(14,14,14,.6)';ctx.stroke()}});
 LANGS.forEach((l,i)=>{const v=vec(l.lat,l.lon),e=labEls[i],front=v[2]>0.02,bob=1.16+Math.sin(T*1.3+i)*.02;
  e.style.left=(cx+v[0]*R*bob)+'px';e.style.top=(cy-v[1]*R*bob)+'px';e.style.opacity=front?Math.min(1,.35+v[2]*1.2):0;e.style.pointerEvents=front?'auto':'none';
  if(front){ctx.beginPath();ctx.arc(cx+v[0]*R,cy-v[1]*R,i===active?5:3.2,0,7);ctx.fillStyle=i===active?'#FFFFFF':'#C9BBA3';ctx.fill()}});
 requestAnimationFrame(frame)}
requestAnimationFrame(frame);
</script></body></html>"""

UNIVERSE_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>__BASE__
#wrap{position:relative;width:100%;height:100%;border:1px solid #2B2723;border-radius:20px;overflow:hidden;color:#F4EFE7;
 background:radial-gradient(70% 90% at 50% 50%,#2A241F,#0E0E0E)}
canvas{position:absolute;inset:0;width:100%;height:100%;cursor:pointer}
#tip{position:absolute;pointer-events:none;opacity:0;transform:translate(-50%,-110%);padding:10px 13px;border-radius:14px;min-width:170px;max-width:260px;
 background:#0E0E0E;border:1px solid #A49A87;box-shadow:0 14px 34px rgba(0,0,0,.5);font-size:12px;line-height:1.5;transition:opacity .15s}
#tip b{display:block;font-size:14px;margin-bottom:3px}
#tip em{color:#CFC6B8;font-style:normal}
#panel{position:absolute;left:16px;bottom:14px;right:16px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:14px;color:#CFC6B8}
.pill{padding:6px 14px;border-radius:999px;border:1px solid rgba(164,154,135,.6);background:rgba(244,239,231,.06);font-weight:700}
.pill.hot{border-color:#F4EFE7;color:#fff;background:rgba(244,239,231,.16)}
button{cursor:pointer;font:inherit;font-weight:700;color:#0E0E0E;border:0;border-radius:10px;padding:9px 18px;background:#EDE8E0}
button:hover{background:#fff}
</style></head><body><div id="wrap"><canvas id="c" role="img" aria-label="Network of connected languages"></canvas><div id="tip"></div>
<div id="panel"><span class="pill" id="pa">Pick a language</span><span id="arrow">→</span><span class="pill" id="pb">then another</span>
<span id="msg" style="flex:1 1 200px"></span><button id="go" style="display:none">Try this pair ↓</button></div></div>
<script>
const LANGS=__LANGS__;const cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip');
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;let W,H,nodes=[],hover=-1,A=-1,B=-1,t0=performance.now(),pulse=0;
function layout(){const d=devicePixelRatio||1;W=cv.clientWidth;H=cv.clientHeight;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0);
 const rx=W*.4,ry=(H-70)*.4,n=LANGS.length;nodes=LANGS.map((l,i)=>{const a=i/n*Math.PI*2-Math.PI/2;return{l,i,bx:W/2+Math.cos(a)*rx,by:(H-60)/2+Math.sin(a)*ry,ph:i*1.7,r:7}})}
addEventListener('resize',layout);layout();
function pos(n,T){return reduce?[n.bx,n.by]:[n.bx+Math.sin(T*.8+n.ph)*6,n.by+Math.cos(T*.7+n.ph)*6]}
function curve(a,b,c){return ctx.quadraticCurveTo(c[0],c[1],b[0],b[1])}
function frame(now){const T=(now-t0)/1000;ctx.clearRect(0,0,W,H);const P=nodes.map(n=>pos(n,T)),C=[W/2,(H-60)/2];
 for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++){const on=(hover===i||hover===j),sel=(A===i&&B===j)||(A===j&&B===i),link=(A===i||A===j)&&B<0;
  if(!on&&!sel&&!link&&((i+j)%3))continue;ctx.beginPath();ctx.moveTo(P[i][0],P[i][1]);
  const m=[(P[i][0]+P[j][0])/2*.55+C[0]*.45,(P[i][1]+P[j][1])/2*.55+C[1]*.45];curve(P[i],P[j],m);
  ctx.strokeStyle=sel?'#F4EFE7':(on||link)?'rgba(237,232,224,.8)':'rgba(164,154,135,.18)';ctx.lineWidth=sel?3:(on||link)?1.5:.8;ctx.stroke();
  if(sel||on||link){const t=(T*.5+i*.07)%1,x=(1-t)*(1-t)*P[i][0]+2*(1-t)*t*m[0]+t*t*P[j][0],y=(1-t)*(1-t)*P[i][1]+2*(1-t)*t*m[1]+t*t*P[j][1];
   ctx.beginPath();ctx.arc(x,y,sel?5:3,0,7);ctx.fillStyle='#FFFFFF';ctx.fill()}}
 const g=ctx.createRadialGradient(C[0],C[1],4,C[0],C[1],70);g.addColorStop(0,'rgba(164,154,135,.55)');g.addColorStop(1,'rgba(164,154,135,0)');
 ctx.fillStyle=g;ctx.beginPath();ctx.arc(C[0],C[1],70,0,7);ctx.fill();ctx.fillStyle='#fff';ctx.font='700 17px Playfair Display,serif';ctx.textAlign='center';
 ctx.fillText('EchoLang',C[0],C[1]+5);
 nodes.forEach((n,i)=>{const p=P[i],sel=(i===A||i===B),hot=(i===hover);const r=n.r+(sel?5:hot?3:0)+(sel?Math.sin(T*4)*1.2:0);
  ctx.beginPath();ctx.arc(p[0],p[1],r+8,0,7);ctx.fillStyle=sel?'rgba(244,239,231,.28)':'rgba(164,154,135,.14)';ctx.fill();
  ctx.beginPath();ctx.arc(p[0],p[1],r,0,7);ctx.fillStyle=sel?'#F4EFE7':hot?'#E9DFCC':'#A49A87';ctx.fill();
  ctx.fillStyle=sel||hot?'#FFFFFF':'#CFC6B8';ctx.font=(sel||hot?'700 ':'600 ')+'13px Inter,Noto Sans,sans-serif';ctx.textAlign='center';
  ctx.fillText(n.l.short,p[0],p[1]+(p[1]>C[1]?r+20:-r-12))});
 nodes.forEach((n,i)=>n._p=P[i]);requestAnimationFrame(frame)}
requestAnimationFrame(frame);
function hit(e){const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let best=-1,bd=28;
 nodes.forEach((n,i)=>{if(!n._p)return;const d=Math.hypot(n._p[0]-x,n._p[1]-y);if(d<bd){bd=d;best=i}});return[best,x,y]}
cv.addEventListener('mousemove',e=>{const[i,x,y]=hit(e);hover=i;cv.style.cursor=i>=0?'pointer':'default';
 if(i>=0){const l=LANGS[i];tip.innerHTML='<b>'+l.label+'</b><em>Code:</em> '+l.code+'<br><em>Direction:</em> '+(l.rtl?'Right-to-left':'Left-to-right')+
  '<br><em>Translate to:</em> '+(l.target?'Supported':'Source only')+'<br><em>Speech:</em> '+(l.tts?'Voice available':'Limited')+(l.note?'<br><em>'+l.note+'</em>':'');
  tip.style.left=Math.min(Math.max(x,120),W-120)+'px';tip.style.top=y+'px';tip.style.opacity=1}else tip.style.opacity=0});
cv.addEventListener('mouseleave',()=>{hover=-1;tip.style.opacity=0});
const pa=document.getElementById('pa'),pb=document.getElementById('pb'),msg=document.getElementById('msg'),go=document.getElementById('go');
function ui(){pa.textContent=A>=0?LANGS[A].short:'Pick a language';pa.className='pill'+(A>=0?' hot':'');
 pb.textContent=B>=0?LANGS[B].short:'then another';pb.className='pill'+(B>=0?' hot':'');
 msg.textContent=A<0?'Click a node to light up every connection.':B<0?LANGS[A].short+' connects to all '+(LANGS.length-1)+' other languages. Choose a second one.':
  LANGS[A].short+' ⇄ '+LANGS[B].short+(LANGS[B].target?'':' (second language is source-only)')+'.';go.style.display=B>=0?'inline-block':'none'}
cv.addEventListener('click',e=>{const[i]=hit(e);if(i<0){A=B=-1}else if(A<0||B>=0){A=i;B=-1}else if(i!==A){B=i}ui()});
go.onclick=()=>{if(A<0||B<0)return;let a=LANGS[A],b=LANGS[B];if(!b.target&&a.target){const t=a;a=b;b=t}
 if(!b.target){msg.textContent='Neither language can be a translation target yet. Pick another pair.';return}
 try{const d=window.parent.document,inp=d.querySelector('.st-key-land_pair_bridge input');
  if(inp){const P=window.parent,set=Object.getOwnPropertyDescriptor(P.HTMLInputElement.prototype,'value').set;set.call(inp,a.code+'|'+b.code);
   inp.dispatchEvent(new P.Event('input',{bubbles:true}));inp.dispatchEvent(new P.KeyboardEvent('keydown',{key:'Enter',code:'Enter',keyCode:13,which:13,bubbles:true}));inp.blur()}
  setTimeout(()=>d.getElementById('land-demo').scrollIntoView({behavior:'smooth'}),350)}catch(e){}};ui();
</script></body></html>"""

FEATURES_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>__BASE__
body{overflow:auto}
#root{display:grid;grid-template-columns:1.1fr 1fr;gap:clamp(18px,4vw,56px);align-items:start;padding:6px 4px 10px}
#list{display:flex;flex-direction:column}
.it{all:unset;box-sizing:border-box;cursor:pointer;display:flex;align-items:baseline;gap:16px;padding:9px 0;border-bottom:1px solid rgba(84,70,58,.22);
 font-family:'Playfair Display',Georgia,serif;font-weight:700;font-size:clamp(22px,3.1vw,38px);letter-spacing:-.01em;color:#8A8174;
 transition:color .25s,padding-left .3s cubic-bezier(.2,.8,.2,1);line-height:1.1}
.it small{font:600 12px 'Inter',sans-serif;letter-spacing:.14em;color:#8A8174;min-width:24px;transition:color .25s}
.it:hover,.it:focus-visible,.it.on{color:#0E0E0E;padding-left:16px}
.it.on small{color:#54463A}
.it.on{background:linear-gradient(90deg,rgba(84,70,58,.12),transparent)}
#panel{position:sticky;top:6px;border:1px solid #2B2723;border-radius:18px;padding:26px;min-height:380px;overflow:hidden;color:#F4EFE7;
 background:linear-gradient(150deg,#2A241F,#0E0E0E);box-shadow:0 24px 50px rgba(14,14,14,.3)}
#panel::before{content:"";position:absolute;width:260px;height:260px;right:-80px;top:-80px;border-radius:50%;background:radial-gradient(circle,rgba(164,154,135,.35),transparent 70%)}
svg{width:92px;height:92px;stroke:#EDE8E0;fill:none;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round;position:relative;filter:none}
svg path{stroke-dasharray:1;stroke-dashoffset:1;animation:draw 1.1s ease forwards}
@keyframes draw{to{stroke-dashoffset:0}}
h3{font:700 clamp(26px,3vw,36px) 'Playfair Display',Georgia,serif;letter-spacing:-.01em;margin:14px 0 8px;position:relative;color:#F4EFE7}
p{color:#D9D0C2;line-height:1.75;font-size:16px;margin:0 0 18px;position:relative;animation:fade .45s ease both}
@keyframes fade{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
button.open{cursor:pointer;font:700 15px 'Inter',sans-serif;color:#0E0E0E;border:0;border-radius:10px;padding:12px 22px;position:relative;
 background:#EDE8E0;box-shadow:0 10px 26px rgba(0,0,0,.4);transition:transform .15s,box-shadow .2s}
button.open:hover{transform:translateY(-2px);background:#fff;box-shadow:0 16px 34px rgba(0,0,0,.5)}
@media(max-width:760px){#root{grid-template-columns:1fr}#panel{position:relative;min-height:0;order:-1}}
</style></head><body><div id="root"><div id="list" role="tablist"></div>
<div id="panel" aria-live="polite"><div id="ico"></div><h3 id="t"></h3><p id="d"></p><button class="open" id="o">Open page →</button></div></div>
<script>
const F=__FEATURES__;
const ICON={dashboard:'M3 3h8v8H3z M13 3h8v5h-8z M13 10h8v11h-8z M3 13h8v8H3z',text:'M4 6h16 M12 6v14 M8 20h8',
voice:'M12 3a3 3 0 0 1 3 3v6a3 3 0 0 1-6 0V6a3 3 0 0 1 3-3z M5 11a7 7 0 0 0 14 0 M12 18v3',camera:'M4 8h3l2-3h6l2 3h3v11H4z M12 17a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7z',
document:'M6 3h8l4 4v14H6z M14 3v4h4 M9 12h6 M9 16h6',conversation:'M4 5h11v8H9l-3 3v-3H4z M17 9h3v8h-2v3l-3-3h-4v-2',
learning:'M2 9l10-5 10 5-10 5z M6 11v5c0 1.5 3 3 6 3s6-1.5 6-3v-5',emergency:'M12 3l10 18H2z M12 10v5 M12 18v.5',
history:'M3 12a9 9 0 1 0 3-6.7 M3 4v5h5 M12 7v5l3 2',favorites:'M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1-5.4-2.9-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z',
settings:'M4 7h10 M18 7h2 M4 17h2 M10 17h10 M16 5v4 M8 15v4'};
const list=document.getElementById('list');let cur=0;
F.forEach((f,i)=>{const b=document.createElement('button');b.className='it';b.setAttribute('role','tab');b.innerHTML='<small>'+String(i+1).padStart(2,'0')+'</small>'+f.title;
 b.onmouseenter=()=>show(i);b.onfocus=()=>show(i);b.onclick=()=>show(i);list.appendChild(b)});
function show(i){cur=i;const f=F[i];[...list.children].forEach((c,k)=>c.classList.toggle('on',k===i));
 document.getElementById('ico').innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true">'+ICON[f.icon].split(' M').map((d,k)=>'<path pathLength="1" d="'+(k?'M':'')+d+'"/>').join('')+'</svg>';
 document.getElementById('t').textContent=f.title;const p=document.getElementById('d');p.textContent=f.desc;p.style.animation='none';void p.offsetWidth;p.style.animation=''}
document.getElementById('o').onclick=()=>{const f=F[cur];try{const b=window.parent.document.querySelector('.st-key-land_open_'+f.slug+' button');
 if(b){b.click();return}}catch(e){}try{window.parent.document.getElementById('land-open').scrollIntoView({behavior:'smooth'})}catch(e){}};
show(0);
</script></body></html>"""


def _iframe(template: str, height: int, **subs: str) -> None:
    doc = template.replace("__BASE__", _IFRAME_BASE_CSS)
    for key, value in subs.items():
        doc = doc.replace(f"__{key}__", value)
    if hasattr(st, "iframe"):  # newer Streamlit replaces components.html
        st.iframe(doc, height=height)
    else:
        components.html(doc, height=height, scrolling=False)


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------
def _section_head(num: str, kicker: str, title: str, sub: str, anchor: str, wide: bool = False) -> None:
    _md(
        f"""
        <div id="{anchor}" class="land-sec">
        <div class="land-kicker">{num} · {html.escape(kicker)}</div>
        <h2 class="land-title{' wide' if wide else ''}">{title}</h2>
        <p class="land-sub">{html.escape(sub)}</p>
        </div>
        """
    )


def _nav_and_hero(langs: list[dict[str, Any]]) -> None:
    _md(
        f"""
        <div class="land-nav" id="land-top">
        <a class="land-brand" href="#land-top">{LOGO_SVG}{html.escape(__app_name__)}</a>
        <div class="land-links">
        <a href="#land-top">Home</a><a href="#land-universe">Universe</a><a href="#land-demo">Try it</a><a href="#land-features">Features</a>
        <a href="#land-voice">Voice</a><a href="#land-docs">Documents</a><a href="#land-learn">Learn</a>
        </div></div>
        """
    )
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        _md(
            """
            <div class="land-hero-left">
            <div class="land-eyebrow"><span class="echo-dot"></span>EchoLang 2.0 · Your Voice, Every Language, Zero Barriers.</div>
            <h1 class="land-h1"><span class="w" style="--i:0">Every</span> <span class="w" style="--i:1">Language.</span><br>
            <span class="w grad" style="--i:2">One</span> <span class="w grad" style="--i:3">Connection.</span></h1>
            <p class="land-lead">EchoLang turns text, speech, photos and documents into any supported language, then speaks it back to you.
            Translate online or fully offline, learn as you go, and keep every phrase that matters.</p>
            </div>
            """
        )
        b1, b2 = st.columns(2)
        with b1:
            st.button("Start Translating →", key="land_start", on_click=_go_app, args=("Dashboard",), width="stretch")
        with b2:
            _md('<a class="land-cta" href="#land-features">Explore Features</a>')
        _md('<div class="land-scroll"><b></b>Scroll to explore</div>')
    with right:
        _iframe(GLOBE_HTML, 640, LANGS=_json_for_script(langs))


def _universe(langs: list[dict[str, Any]]) -> None:
    _section_head(
        "01", "Language universe",
        'Every voice is a <span class="land-grad">node</span> in one network.',
        "Hover a language to see what EchoLang can do with it. Click one to light up its connections, then pick a second to form a pair.",
        "land-universe",
    )
    _iframe(UNIVERSE_HTML, 620, LANGS=_json_for_script(langs))


def _demo(*, config, db, translator, tts_engine, prefs) -> None:
    offline = bool(prefs.get("offline_mode", False))
    _section_head(
        "02", "Experience EchoLang", 'Say it once. <span class="land-grad">Hear it anywhere.</span>',
        "This is the real translation engine, not a mock-up. Results are saved to your history and can be played, downloaded or shared.",
        "land-demo",
    )
    with st.container(key="land_pair_bridge_wrap"):
        st.text_input("pair bridge", key="land_pair_bridge", label_visibility="collapsed", on_change=_apply_pair_bridge)
    c1, cs, c2 = st.columns([1.2, 0.3, 1.2])
    with c1:
        src = st.selectbox("From", _lang_selector_options(include_auto=True), format_func=_lang_format, key="land_src")
    with cs:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        st.button("⇄", key="land_swap", on_click=_swap_demo_langs, help="Swap languages", width="stretch")
    with c2:
        default_tgt = str(prefs.get("default_target_lang", "hi"))
        tgt = st.selectbox(
            "To", TARGET_LANGUAGE_CODES,
            index=TARGET_LANGUAGE_CODES.index(default_tgt) if default_tgt in TARGET_LANGUAGE_CODES else 0,
            format_func=_lang_format, key="land_tgt",
        )
    text = st.text_area("Type something to translate", height=130, key="land_in",
                        placeholder="Hello, where is the nearest train station?")
    if text.strip():
        st.caption(f"{len(text):,} characters · {len(text.split()):,} words")

    if st.button("Translate", key="land_go", type="primary"):
        if not text.strip():
            st.warning("Type or paste some text first.")
        else:
            slot = st.empty()
            slot.markdown(
                '<div class="land-scan"><div class="land-scan-label">Translating…</div><span></span><span></span><span></span><span></span></div>',
                unsafe_allow_html=True,
            )
            res = translator.translate(text, source_lang=src, target_lang=tgt, offline_override=offline)
            slot.empty()
            hid = _record_translation_history(db, res, "text")
            st.session_state["land_res"] = (res, hid)
            if res.success:
                st.toast("Translation ready", icon="✅")

    if "land_res" in st.session_state:
        res, hid = st.session_state["land_res"]
        with st.container(key="land_result"):
            render_translation_output_block(
                result=res, key_prefix="land_out", config=config, db=db,
                tts_engine=tts_engine, prefs=prefs, history_id=hid,
            )
            if res.success:
                st.caption("Copy translation")
                st.code(res.translated_text, language=None)


def _features() -> None:
    _section_head(
        "03", "Explore features", 'Eleven tools. <span class="land-grad">One workspace.</span>',
        "Move over a feature to see what it does, then open it.", "land-features",
    )
    payload = [{"slug": s, "title": t, "desc": d, "icon": i} for s, _p, t, d, i in FEATURES]
    _iframe(FEATURES_HTML, 780, FEATURES=_json_for_script(payload))
    _md('<div id="land-open"></div>')
    st.caption("Jump straight into any page")
    with st.container(key="land_open_strip"):
        cols = st.columns(4)
        for idx, (slug, page, title, _d, _i) in enumerate(FEATURES):
            cols[idx % 4].button(title, key=f"land_open_{slug}", on_click=_go_app, args=(page,), width="stretch")


def _voice(*, config, db, translator, speech, tts_engine, prefs) -> None:
    offline = bool(prefs.get("offline_mode", False))
    _section_head(
        "04", "Voice experience", 'Speak. <span class="land-grad">Be understood.</span>',
        "Record your voice, get a Whisper transcript, translate it, and play it back at your speed.", "land-voice",
    )
    default_h = [10 + (i * 37) % 52 for i in range(56)]
    wave_slot = st.empty()
    status_slot = st.empty()
    real_h: list[int] | None = None

    def paint(state: str) -> None:
        heights = real_h or default_h
        bars = "".join(f"<i style='--h:{h}px;--d:{(i % 9) * 0.12:.2f}s'></i>" for i, h in enumerate(heights))
        label, cls, live = {
            "idle": ("Waiting for a recording", "", ""),
            "ready": ("Recording captured · ready to transcribe", "ok", ""),
            "busy": ("Transcribing and translating…", "busy", "live"),
            "done": ("Transcript ready", "ok", ""),
        }[state]
        wave_slot.markdown(f'<div class="land-wave {live}" aria-hidden="true">{bars}</div>', unsafe_allow_html=True)
        status_slot.markdown(f'<span class="land-status {cls}" role="status">● {label}</span>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        hint = st.selectbox("Spoken language", _lang_selector_options(include_auto=True), format_func=_lang_format, key="land_v_src")
    with c2:
        tgt = st.selectbox("Translate to", TARGET_LANGUAGE_CODES, format_func=_lang_format, key="land_v_tgt")
    rec = st.audio_input("Press the mic and speak", key="land_v_audio")
    if rec is not None:
        real_h = _wave_heights(rec.getvalue())  # waveform of your actual recording
    has_asr = "land_v_tr" in st.session_state
    paint("done" if has_asr and rec is None else "ready" if rec is not None else "idle")

    if rec is not None and st.button("Transcribe & Translate", key="land_v_run", type="primary"):
        paint("busy")
        asr = speech.transcribe_bytes(
            rec.getvalue(), filename="land_voice.wav",
            language_hint=None if hint == "auto" else hint, offline_override=offline,
        )
        if not asr.success:
            st.session_state.pop("land_v_tr", None)
            st.error(asr.error)
        else:
            eff = asr.detected_lang if hint == "auto" and asr.detected_lang else hint
            tr = translator.translate(asr.text, source_lang=eff or "auto", target_lang=tgt, offline_override=offline)
            hid = _record_translation_history(db, tr, "voice")
            st.session_state["land_v_tr"] = (asr.text, tr, hid)
            paint("done")

    if "land_v_tr" in st.session_state:
        said, tr, hid = st.session_state["land_v_tr"]
        st.markdown("**You said**")
        st.markdown(f'<div class="land-bubble">{html.escape(said)}</div>', unsafe_allow_html=True)
        render_translation_output_block(
            result=tr, key_prefix="land_v_out", config=config, db=db,
            tts_engine=tts_engine, prefs=prefs, history_id=hid,
        )


def _docs_and_camera(*, config, db, translator, ocr_engine, prefs) -> None:
    offline = bool(prefs.get("offline_mode", False))
    _section_head(
        "05", "Documents & camera", 'Turn any page into <span class="land-grad">your language.</span>',
        "Drop in a photo of a sign or a PDF, DOCX or TXT file. Text is extracted, shown to you, then translated.",
        "land-docs", wide=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        hint = st.selectbox("Text language hint (images)", ALL_LANGUAGE_CODES, format_func=_lang_format, key="land_d_hint")
    with c2:
        tgt = st.selectbox("Translate to", TARGET_LANGUAGE_CODES, format_func=_lang_format, key="land_d_tgt")
    up = st.file_uploader(
        "Drag & drop an image (PNG, JPG, WEBP…) or a document (PDF, DOCX, TXT)",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tiff", "pdf", "docx", "txt"], key="land_d_up",
    )
    if up is None:
        return
    ext = Path(up.name).suffix.lower()
    data = up.getvalue()
    is_image = ext in IMAGE_EXTS
    if is_image:
        st.image(data, caption=f"Preview: {up.name}", width=420)

    if st.button("Extract & Translate", key="land_d_go", type="primary"):
        slot = st.empty()
        label = "Reading text from image…" if is_image else "Extracting document text…"
        slot.markdown(
            f'<div class="land-scan"><div class="land-scan-label">{label}</div><span></span><span></span><span></span><span></span></div>',
            unsafe_allow_html=True,
        )
        text, backend, err = "", "", ""
        if is_image:
            ocr = ocr_engine.extract_text(data, filename=up.name, lang_hint=hint, backend_override="auto", offline_override=offline)
            if ocr.success:
                text, backend = ocr.extracted_text, f"OCR · {ocr.backend}"
            else:
                err = f"OCR failed: {ocr.error}"
        else:
            ext_res = extract_document_text(data, up.name, config)
            if ext_res.success:
                text, backend = ext_res.text, "Document extraction"
            else:
                err = str(ext_res.error)
        if err:
            slot.empty()
            st.session_state.pop("land_d_res", None)
            st.error(err)
        elif not text.strip():
            slot.empty()
            st.session_state.pop("land_d_res", None)
            st.warning("No text was found in this file.")
        else:
            tr = translator.translate(text, source_lang="auto", target_lang=tgt, offline_override=offline)
            slot.empty()
            hid = _record_translation_history(db, tr, "camera" if is_image else "document")
            st.session_state["land_d_res"] = (text, backend, tr, hid)

    if "land_d_res" in st.session_state:
        text, backend, tr, hid = st.session_state["land_d_res"]
        st.markdown(f'<span class="land-status ok">● Extracted via {html.escape(backend)}</span>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.markdown("**Extracted text**")
            st.markdown(
                f'<div class="echo-card" style="white-space:pre-wrap;max-height:340px;overflow:auto">{html.escape(text[:4000])}</div>',
                unsafe_allow_html=True,
            )
        with right:
            st.markdown("**Translation**")
            if tr.success:
                st.markdown(
                    f'<div class="echo-translation-box" style="max-height:340px;overflow:auto">{html.escape(tr.translated_text[:6000])}</div>',
                    unsafe_allow_html=True,
                )
                st.code(tr.translated_text[:6000], language=None)
            else:
                st.error(tr.error)


def _learning(*, db, learning, speech, tts_engine, prefs) -> None:
    offline = bool(prefs.get("offline_mode", False))
    _section_head(
        "06", "Language learning", 'Flip it. Say it. <span class="land-grad">Keep it.</span>',
        "Real vocabulary from your learning decks, pronunciation scored with Whisper, quizzes, and a streak built from your saved practice.",
        "land-learn",
    )
    decks = learning.supported_deck_languages()
    if not decks:
        st.info("No learning decks found in data/language_learning.json.")
        return
    lang = st.selectbox("Practice language", decks, format_func=format_language_label, key="land_l_lang")
    vocab = learning.get_vocabulary(lang)
    sentences = learning.get_sentences(lang)
    if not vocab:
        st.info("No vocabulary entries for this language yet.")
        return
    streak_slot = st.empty()  # filled after the tabs so today's practice counts immediately

    t_cards, t_pron, t_quiz = st.tabs(["Flashcards", "Pronunciation", "Quiz"])

    # ---- flashcards ----
    with t_cards:
        idx_key, flip_key, seen_key = f"land_l_idx_{lang}", f"land_l_flip_{lang}", f"land_l_seen_{lang}"
        st.session_state.setdefault(idx_key, 0)
        st.session_state.setdefault(flip_key, False)
        st.session_state.setdefault(seen_key, set())
        n = len(vocab)

        def _step(delta: int) -> None:
            st.session_state[idx_key] = (st.session_state[idx_key] + delta) % n
            st.session_state[flip_key] = False

        def _flip() -> None:
            st.session_state[flip_key] = not st.session_state[flip_key]
            st.session_state[seen_key].add(st.session_state[idx_key])

        i = st.session_state[idx_key] % n
        item = vocab[i]
        flipped = st.session_state[flip_key]
        translit = html.escape(str(item.get("transliteration", "") or ""))
        _md(
            f"""
            <div class="land-card-wrap"><div class="land-card {'flipped' if flipped else 'enter'}">
            <div class="land-face front"><div class="big">{html.escape(str(item['en']))}</div><div class="small">{html.escape(str(item.get('category', 'General')))}</div></div>
            <div class="land-face back"><div class="big">{html.escape(str(item['target']))}</div><div class="small">{translit}</div></div>
            </div></div>
            """
        )
        _md(f'<div class="land-progress" role="progressbar" aria-valuemin="0" aria-valuemax="{n}" aria-valuenow="{i + 1}"><div style="width:{(i + 1) / n * 100:.0f}%"></div></div>')
        st.caption(f"Card {i + 1} of {n} · {len(st.session_state[seen_key])} flipped this session")
        b1, b2, b3, b4 = st.columns(4)
        b1.button("◀ Previous", key="land_l_prev", on_click=_step, args=(-1,), width="stretch")
        b2.button("Flip card", key="land_l_flip", on_click=_flip, type="primary", width="stretch")
        b3.button("Next ▶", key="land_l_next", on_click=_step, args=(1,), width="stretch")
        if b4.button("🔊 Listen", key="land_l_listen", width="stretch"):
            res = tts_engine.synthesize(
                item["target"], lang_code=lang, source_lang="en",
                engine_pref=str(prefs.get("tts_engine", "auto")), offline_override=offline, tts_slow=True,
            )
            if res.success and res.file_path:
                st.audio(Path(res.file_path).read_bytes(), autoplay=True)
            else:
                st.error(res.error)

    # ---- pronunciation ----
    with t_pron:
        items = vocab + sentences
        pick = st.selectbox(
            "Choose a phrase", list(range(len(items))),
            format_func=lambda k: f"{items[k]['en']} → {items[k]['target']} ({items[k].get('transliteration', '')})",
            key="land_p_idx",
        )
        target = items[pick]
        if st.button("▶ Play reference audio", key="land_p_ref"):
            ref = tts_engine.synthesize(
                target["target"], lang_code=lang, source_lang="en",
                engine_pref=str(prefs.get("tts_engine", "auto")), offline_override=offline, tts_slow=True,
            )
            if ref.success and ref.file_path:
                st.audio(Path(ref.file_path).read_bytes())
            else:
                st.error(ref.error)
        attempt = st.audio_input("Record your pronunciation", key=f"land_p_rec_{lang}_{pick}")
        if attempt is not None and st.button("Evaluate pronunciation", key="land_p_eval", type="primary"):
            with st.spinner("Evaluating with Whisper..."):
                asr = speech.transcribe_bytes(
                    attempt.getvalue(), filename="pronunciation.wav", language_hint=lang, offline_override=offline,
                )
            if not asr.success:
                st.error(asr.error)
            else:
                ev = learning.evaluate_pronunciation(
                    recognized_text=asr.text, expected_target=target["target"],
                    transliteration=target.get("transliteration", ""),
                )
                learning.save_score(
                    target_lang=lang, activity_type="pronunciation", score=ev.score_pct, total=100,
                    details={"expected": ev.expected_text, "recognized": ev.recognized_text},
                )
                pct = max(0, min(100, int(ev.score_pct)))
                _md(f'<div class="land-ring" style="--p:{pct}" data-label="{pct}%" role="img" aria-label="Pronunciation score {pct} percent"></div>')
                st.write(f"Recognized: `{ev.recognized_text}` | Expected: `{ev.expected_text}`")
                st.info(ev.feedback)

    # ---- quiz ----
    with t_quiz:
        questions = learning.build_quiz(lang, num_questions=4, seed=42)
        if not questions:
            st.info("Not enough vocabulary items to build a quiz for this language.")
        else:
            answers = {
                k: st.radio(f"Q{k + 1}: How do you say '{q.prompt_en}'?", options=q.options, key=f"land_quiz_{lang}_{k}")
                for k, q in enumerate(questions)
            }
            if st.button("Submit quiz", key=f"land_quiz_submit_{lang}", type="primary"):
                correct = sum(1 for k, q in enumerate(questions) if answers.get(k) == q.correct_target)
                learning.save_score(target_lang=lang, activity_type="quiz", score=correct, total=len(questions))
                pct = int(correct / len(questions) * 100)
                _md(f'<div class="land-ring" style="--p:{pct}" data-label="{correct}/{len(questions)}" role="img" aria-label="Quiz score {correct} of {len(questions)}"></div>')
                if correct == len(questions):
                    st.balloons()
                for k, q in enumerate(questions):
                    ok = answers.get(k) == q.correct_target
                    note = f"Correct: {q.correct_target}" if ok else f"You chose '{answers.get(k)}'. Correct answer: {q.correct_target}"
                    _md(f'<div class="land-q {"ok" if ok else "bad"}"><b>Q{k + 1}.</b> {html.escape(str(q.prompt_en))}<br>{html.escape(note)}</div>')

    # ---- streak (real saved practice: quizzes + pronunciation) ----
    with streak_slot.container():
        try:
            days = _activity_days(db.list_learning_progress(limit=500))
        except Exception:
            days = Counter()
        cur, best = _streaks(days)
        today = date.today()
        cells = []
        for back in range(27, -1, -1):
            d = today - timedelta(days=back)
            c = days.get(d, 0)
            lvl = "" if c == 0 else "l1" if c == 1 else "l2" if c <= 3 else "l3"
            cells.append(f'<i class="{lvl}{" today" if d == today else ""}" title="{d.isoformat()}: {c} activit{"y" if c == 1 else "ies"}"></i>')
        k1, k2, k3 = st.columns([1, 1, 2])
        k1.markdown(stat_tile_html("Current streak", f"{cur} day{'s' if cur != 1 else ''}", "🔥", "emerald", "Quiz or pronunciation practice"), unsafe_allow_html=True)
        k2.markdown(stat_tile_html("Best streak", f"{best} day{'s' if best != 1 else ''}", "🏆", "violet", "All time"), unsafe_allow_html=True)
        k3.markdown(f'<div class="land-card-note" style="font-size:.78rem;color:var(--muted);font-weight:600;letter-spacing:.1em;margin-bottom:.4rem">LAST 28 DAYS</div><div class="land-cal">{"".join(cells)}</div>', unsafe_allow_html=True)
    st.button("Open full Language Learning Studio →", key="land_l_more", on_click=_go_app, args=("Language Learning",))


def _final_cta() -> None:
    _md(
        """
        <div class="land-final">
        <div class="land-kicker" style="justify-content:center">07 · Begin</div>
        <h2 class="land-title">The World Speaks Many Languages. <span class="land-grad">EchoLang Connects Them.</span></h2>
        <p class="land-sub" style="margin:0 auto 1.6rem">Free to run on your own machine, private by design, and ready the moment you are.</p>
        </div>
        """
    )
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        st.button("Start Your Journey →", key="land_final", on_click=_go_app, args=("Dashboard",), width="stretch")
    _md(
        f"""
        <div class="land-footer">
        <div><h4>{html.escape(__app_name__)}</h4>Your Voice, Every Language, Zero Barriers.<br>Version {html.escape(str(__version__))}<br>
        Translate text, speech, images and documents. Works offline with local models.</div>
        <div><h4>Explore</h4><a href="#land-universe">Language universe</a><a href="#land-demo">Try it</a><a href="#land-features">Features</a></div>
        <div><h4>Experience</h4><a href="#land-voice">Voice</a><a href="#land-docs">Documents &amp; camera</a><a href="#land-learn">Learning</a><a href="#land-top">Back to top ↑</a></div>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------
def render_landing(
    *,
    config: EchoLangConfig,
    db: DatabaseManager,
    translator: TranslationEngine,
    speech: SpeechRecognizer,
    tts_engine: TTSEngine,
    ocr_engine: OCREngine,
    learning: LanguageLearningManager,
    prefs: dict[str, Any],
) -> None:
    """Render the full immersive landing page."""
    st.markdown(LANDING_CSS, unsafe_allow_html=True)
    langs = _language_payload()
    _nav_and_hero(langs)
    _universe(langs)
    _demo(config=config, db=db, translator=translator, tts_engine=tts_engine, prefs=prefs)
    _features()
    _voice(config=config, db=db, translator=translator, speech=speech, tts_engine=tts_engine, prefs=prefs)
    _docs_and_camera(config=config, db=db, translator=translator, ocr_engine=ocr_engine, prefs=prefs)
    _learning(db=db, learning=learning, speech=speech, tts_engine=tts_engine, prefs=prefs)
    _final_cta()
