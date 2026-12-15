"""EchoLang 2.0 design system: "Gothic Noir" (black, charcoal and taupe on a light warm canvas).

Palette (from Figma's colour library):
  * Black        #000000  (Figma "Black")        -> used softened as #0E0E0E for surfaces
  * Charcoal     #4A4A4A  (Figma "Black" page)   -> secondary text and strokes
  * Taupe        #54463A  (Figma "Taupe")        -> accents, links, focus
  * Warm gray    #A49A87  (Figma "Warm Gray")    -> borders and muted UI
  * Light taupe  #EDE8E0                          -> page background (the lightest shade)

Typography: Playfair Display (headings) + Inter (UI/body) + Noto Sans (Indic and other scripts).
All colours are CSS variables, so the whole theme can be re-tuned in one place (``_palette``).
"""

from __future__ import annotations

import html

import streamlit as st

LOGO_SVG = (
    "<svg width='36' height='36' viewBox='0 0 40 40' aria-hidden='true' style='display:block'>"
    "<rect width='40' height='40' rx='10' fill='#0E0E0E' stroke='#A49A87' stroke-opacity='.45'/>"
    "<circle cx='13' cy='20' r='3.4' fill='#F4EFE7'/>"
    "<path d='M20 12.5a10.5 10.5 0 0 1 0 15' fill='none' stroke='#F4EFE7' stroke-width='2.4' stroke-linecap='round'/>"
    "<path d='M26 8a17.5 17.5 0 0 1 0 24' fill='none' stroke='#A49A87' stroke-width='2.4' stroke-linecap='round'/>"
    "<path d='M31.5 4.5a23 23 0 0 1 0 31' fill='none' stroke='#6E6258' stroke-width='2.4' stroke-linecap='round'/></svg>"
)
"""Echo logo: a source dot with sound arcs echoing outward."""

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700;800"
    "&family=Noto+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');"
)


def _palette(high_contrast: bool) -> str:
    """CSS variable block. High-contrast mode swaps to pure black on white."""
    if high_contrast:
        return """
        --bg:#FFFFFF; --bg-2:#F0F0F0; --surface:#FFFFFF; --surface-2:#F5F5F5;
        --ink:#000000; --ink-2:#000000; --muted:#1A1A1A; --taupe:#000000; --taupe-2:#000000;
        --line:#000000; --line-strong:#000000; --noir:#000000; --noir-2:#000000; --on-noir:#FFFFFF; --on-noir-muted:#FFFFFF;
        --ok:#005A1E; --warn:#7A4A00; --bad:#A00000; --focus:#0000EE;
        """
    return """
        --bg:#EDE8E0; --bg-2:#E2DBCF; --surface:#F8F5F0; --surface-2:#FFFFFF;
        --ink:#0E0E0E; --ink-2:#2B2927; --muted:#5C554C; --taupe:#54463A; --taupe-2:#A49A87;
        --line:#D2C9BB; --line-strong:#A49A87; --noir:#0E0E0E; --noir-2:#1C1A18; --on-noir:#F4EFE7; --on-noir-muted:#CFC6B8;
        --ok:#2F6B4A; --warn:#8A5A12; --bad:#9B2C2C; --focus:#54463A;
    """


STATIC_CSS = r"""
html, body, [class*="css"] {
  font-size: var(--fs);
  font-family: 'Inter', 'Noto Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
  -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
}
code, pre, kbd { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important; }
html { scroll-behavior: smooth; }

.stApp {
  color: var(--ink);
  background:
    radial-gradient(900px 500px at 8% -5%, rgba(84,70,58,.10), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(164,154,135,.18), transparent 60%),
    var(--bg);
}
[data-testid="stDeployButton"] { display: none; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1180px; padding: 2rem 2rem 4rem; }

/* ------------------------------ typography ------------------------------ */
.stApp h1, .stApp h2 { font-family: 'Playfair Display', Georgia, serif; font-weight: 700; letter-spacing: -.015em; color: var(--ink); line-height: 1.15; }
.stApp h3 { font-family: 'Inter', 'Noto Sans', sans-serif; font-weight: 700; font-size: 1.28rem; letter-spacing: -.01em; color: var(--ink);
  margin: 1.8rem 0 .8rem; padding-bottom: .5rem; border-bottom: 1px solid var(--line); }
.stApp h4 { font-family: 'Inter', 'Noto Sans', sans-serif; font-weight: 700; font-size: 1.05rem; color: var(--ink-2); margin: 1.2rem 0 .5rem; }
.stApp h5, .stApp h6 { font-weight: 700; color: var(--ink-2); }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color: var(--ink-2); line-height: 1.65; }
[data-testid="stMarkdownContainer"] a { color: var(--taupe); text-underline-offset: 3px; }
[data-testid="stCaptionContainer"], .stApp small { color: var(--muted) !important; font-size: .86rem; line-height: 1.5; }
[data-testid="stWidgetLabel"] p, .stApp label p {
  color: var(--ink) !important; font-weight: 600; font-size: .92rem; letter-spacing: .005em; }
[data-testid="stWidgetLabel"] { margin-bottom: .15rem; }
hr { border-color: var(--line) !important; }
::selection { background: rgba(84,70,58,.28); }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--taupe-2); border-radius: 999px; border: 2px solid transparent; background-clip: padding-box; }
::-webkit-scrollbar-thumb:hover { background: var(--taupe); background-clip: padding-box; border: 2px solid transparent; }

@keyframes echoRise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.block-container { animation: echoRise .4s cubic-bezier(.22,.8,.3,1) both; }

/* -------------------------------- sidebar -------------------------------- */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--noir) 0%, var(--noir-2) 100%); border-right: 1px solid #000; }
section[data-testid="stSidebar"] :is(p, label, span, li, h1, h2, h3, h4, small, [data-testid="stMarkdownContainer"] p) { color: var(--on-noir) !important; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--on-noir-muted) !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(244,239,231,.18) !important; }
section[data-testid="stSidebar"] h3 { border-bottom: 0; }
section[data-testid="stSidebar"] .stRadio > div { gap: .25rem; }
section[data-testid="stSidebar"] .stRadio label {
  width: 100%; cursor: pointer; padding: .55rem .8rem; border-radius: 10px; border: 1px solid transparent;
  transition: background .15s ease, border-color .15s ease, transform .15s ease; }
section[data-testid="stSidebar"] .stRadio label > div:first-child { display: none; }
section[data-testid="stSidebar"] .stRadio label:hover { background: rgba(244,239,231,.08); transform: translateX(2px); }
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
  background: var(--on-noir); border-color: var(--on-noir); box-shadow: inset 4px 0 0 var(--taupe-2); }
section[data-testid="stSidebar"] .stRadio label:has(input:checked) p { color: var(--noir) !important; font-weight: 700; }
section[data-testid="stSidebar"] .stButton > button {
  background: transparent !important; color: var(--on-noir) !important; border: 1px solid rgba(244,239,231,.4) !important; }
section[data-testid="stSidebar"] .stButton > button:hover { background: rgba(244,239,231,.12) !important; border-color: var(--on-noir) !important; }
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"] button { border-radius: 10px; }
/* Sidebar text must beat the generic form-label rules (higher specificity) */
section[data-testid="stSidebar"] .stRadio label p,
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label p,
section[data-testid="stSidebar"] .stCheckbox label p,
section[data-testid="stSidebar"] .stToggle label p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong { color: var(--on-noir) !important; }
section[data-testid="stSidebar"] .stRadio label:has(input:checked) p,
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label:has(input:checked) p { color: var(--noir) !important; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--on-noir-muted) !important; }
/* hide the round radio dots; the highlighted pill already shows the active page */
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child,
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label > div:first-child:not(:has(p)) { display: none !important; }


.echo-brand-box { display: flex; align-items: center; gap: .75rem; padding: .3rem 0 .6rem; }
.echo-brand-logo { width: 44px; height: 44px; flex: none; display: flex; align-items: center; justify-content: center; }
.echo-brand-logo svg { width: 44px; height: 44px; }
.echo-brand-title { font-family: 'Playfair Display', Georgia, serif; font-size: 1.35rem; font-weight: 700; color: var(--on-noir); letter-spacing: -.01em; line-height: 1.1; }
.echo-brand-sub { font-size: .76rem; color: var(--on-noir-muted); margin-top: .2rem; }
.echo-status { display: inline-flex; align-items: center; gap: .45rem; font-size: .78rem; font-weight: 600; color: var(--on-noir-muted); margin: 0 0 .8rem .1rem; }
@keyframes echoDot { 0%,100% { box-shadow: 0 0 0 0 rgba(120,200,150,.55); } 50% { box-shadow: 0 0 0 6px rgba(120,200,150,0); } }
.echo-dot { width: 8px; height: 8px; border-radius: 50%; background: #78C896; animation: echoDot 2s ease-in-out infinite; display: inline-block; }
.echo-dot.off { background: #D9A441; animation: none; }

/* ----------------------------- page hero + steps ----------------------------- */
.echo-hero { position: relative; overflow: hidden; background: linear-gradient(135deg, #0E0E0E 0%, #231F1B 60%, #3A2F26 100%);
  border-radius: 16px; padding: clamp(1.4rem, 3vw, 2.1rem) clamp(1.3rem, 3vw, 2.2rem); margin-bottom: 1rem; box-shadow: 0 16px 36px rgba(14,14,14,.22); }
.echo-hero::before { content: ""; position: absolute; width: 340px; height: 340px; right: -90px; top: -150px; border-radius: 50%;
  background: radial-gradient(circle, rgba(164,154,135,.34), transparent 70%); }
.echo-hero::after { content: ""; position: absolute; left: 0; bottom: 0; height: 3px; width: 100%;
  background: linear-gradient(90deg, transparent, var(--taupe-2), transparent); background-size: 200% 100%; animation: echoLine 6s linear infinite; }
@keyframes echoLine { to { background-position: 200% 0; } }
.echo-hero h1 { position: relative; margin: 0 !important; font-family: 'Playfair Display', Georgia, serif; font-weight: 700;
  font-size: clamp(1.9rem, 4vw, 3rem); line-height: 1.1; letter-spacing: -.015em; color: #F4EFE7 !important; }
.echo-hero p { position: relative; margin: .6rem 0 0 !important; color: #D9D0C2 !important; font-size: clamp(.98rem, 1.3vw, 1.08rem); max-width: 68ch; line-height: 1.65; }

.echo-steps { list-style: none; display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .6rem; padding: 0; margin: 0 0 1.4rem; counter-reset: s; }
.echo-step { display: flex; align-items: center; gap: .7rem; padding: .65rem .85rem; background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
  font-size: .9rem; font-weight: 600; color: var(--ink-2); }
.echo-step-n { flex: none; width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center; background: var(--noir); color: var(--on-noir); font-size: .8rem; font-weight: 700; }

/* ------------------------------ cards and tiles ------------------------------ */
.echo-card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.3rem; margin-bottom: .9rem;
  box-shadow: 0 2px 10px rgba(14,14,14,.05); transition: border-color .16s ease, box-shadow .16s ease, transform .16s ease; }
.echo-card:hover { border-color: var(--taupe-2); box-shadow: 0 10px 24px rgba(14,14,14,.10); transform: translateY(-2px); }
.echo-stat { position: relative; overflow: hidden; background: var(--surface); border: 1px solid var(--line); border-top: 4px solid var(--taupe); border-radius: 14px;
  padding: 1rem 1.15rem; box-shadow: 0 2px 10px rgba(14,14,14,.05); transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease; }
.echo-stat:hover { transform: translateY(-2px); box-shadow: 0 12px 26px rgba(14,14,14,.12); }
.echo-stat.cyan { border-top-color: var(--taupe-2); } .echo-stat.emerald { border-top-color: #4A4A4A; } .echo-stat.violet { border-top-color: var(--noir); }
.echo-stat-top { display: flex; align-items: center; justify-content: space-between; gap: .5rem; }
.echo-stat-icon { width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center; background: var(--bg-2); font-size: 1.05rem; }
.echo-stat-label { color: var(--muted); font-size: .76rem; font-weight: 700; text-transform: uppercase; letter-spacing: .09em; }
.echo-stat-value { color: var(--ink); font-family: 'Playfair Display', Georgia, serif; font-size: 2rem; font-weight: 700; margin-top: .3rem; line-height: 1.1; }
.echo-stat-hint { color: var(--muted); font-size: .8rem; margin-top: .3rem; }

[class*="st-key-card_"] { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: .8rem;
  box-shadow: 0 2px 10px rgba(14,14,14,.05); transition: border-color .16s ease, transform .16s ease, box-shadow .16s ease; }
[class*="st-key-card_"]:hover { border-color: var(--taupe-2); transform: translateY(-2px); box-shadow: 0 12px 26px rgba(14,14,14,.10); }
[class*="st-key-card_emg_"] { border-left: 6px solid var(--bad); }
[class*="st-key-card_emg_"] .stButton > button[kind="primary"] { min-height: 56px !important; font-size: 1.08rem !important; background: var(--bad) !important; border-color: var(--bad) !important; color: #fff !important; }
.st-key-dash_quick_nav .stButton > button { min-height: 64px !important; justify-content: flex-start; text-align: left; background: var(--surface) !important; }
.st-key-dash_quick_nav .stButton > button:hover { background: var(--noir) !important; color: var(--on-noir) !important; }

/* ------------------------------ chips and badges ------------------------------ */
.echo-chiprow { display: flex; flex-wrap: wrap; gap: .15rem; align-items: center; margin-bottom: .4rem; }
.echo-badge { display: inline-flex; align-items: center; gap: .3rem; padding: .22rem .7rem; border-radius: 999px; font-size: .76rem; font-weight: 600;
  border: 1px solid var(--line-strong); background: rgba(84,70,58,.10); color: var(--ink); margin: 0 .35rem .25rem 0; }
.echo-badge.cyan { background: rgba(74,74,74,.10); border-color: #8C8C8C; }
.echo-badge.emerald { background: rgba(47,107,74,.12); border-color: rgba(47,107,74,.55); color: #1F4D35; }
.echo-badge.amber { background: rgba(138,90,18,.12); border-color: rgba(138,90,18,.5); color: #6B4509; }
.echo-hero .echo-badge { background: rgba(244,239,231,.10); border-color: rgba(244,239,231,.35); color: #F4EFE7; position: relative; }

/* ------------------------- translation output + meters ------------------------- */
.echo-translation-box { background: #FFFFFF; border: 1px solid var(--line-strong); border-left: 5px solid var(--taupe); border-radius: 12px; padding: 1.2rem 1.4rem;
  font-family: 'Noto Sans', 'Inter', sans-serif; font-size: 1.28rem; font-weight: 500; line-height: 1.85; color: var(--ink); white-space: pre-wrap;
  box-shadow: 0 8px 22px rgba(14,14,14,.08); margin: .5rem 0 .9rem; }
.echo-meter-wrap { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: .7rem .95rem; margin-bottom: .65rem; color: var(--ink-2); }
.echo-meter-track { width: 100%; height: 9px; background: var(--bg-2); border-radius: 999px; overflow: hidden; margin-top: .45rem; }
.echo-meter-fill { height: 100%; border-radius: 999px; transition: width .4s ease; }
.echo-meter-fill.high { background: var(--ok); } .echo-meter-fill.mid { background: #C8902E; } .echo-meter-fill.low { background: var(--bad); } .echo-meter-fill.na { background: var(--taupe-2); }

@keyframes echoPulse { 0%, 100% { transform: scaleY(.72); opacity: .85; } 50% { transform: scaleY(1.08); opacity: 1; } }
.echo-waveform-box { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: .9rem 1.15rem; margin: .6rem 0; }
.echo-bars { display: flex; align-items: center; gap: 4px; height: 30px; margin-bottom: .45rem; }
.echo-bar { width: 4px; border-radius: 4px; background: linear-gradient(180deg, var(--taupe), var(--noir)); animation: echoPulse 1.8s ease-in-out infinite; }
.echo-waveform-box div[style*="font-size"] { color: var(--ink-2); }

/* ---------------------------- chat, flashcards, emergency ---------------------------- */
.echo-chat-row { display: flex; margin-bottom: .7rem; }
.echo-chat-row.left { justify-content: flex-start; } .echo-chat-row.right { justify-content: flex-end; }
.echo-bubble { max-width: 82%; border-radius: 16px; padding: .9rem 1.15rem; border: 1px solid var(--line); box-shadow: 0 2px 8px rgba(14,14,14,.06); }
.echo-bubble.a { background: var(--surface-2); border-bottom-left-radius: 4px; }
.echo-bubble.b { background: var(--noir); border-color: var(--noir); border-bottom-right-radius: 4px; }
.echo-bubble-meta { font-size: .76rem; color: var(--muted); margin-bottom: .3rem; font-weight: 600; }
.echo-bubble-src { font-size: .95rem; color: var(--muted); margin-bottom: .3rem; }
.echo-bubble-tgt { font-family: 'Noto Sans', 'Inter', sans-serif; font-size: 1.1rem; font-weight: 600; color: var(--ink); }
.echo-bubble.b .echo-bubble-meta, .echo-bubble.b .echo-bubble-src { color: var(--on-noir-muted); }
.echo-bubble.b .echo-bubble-tgt { color: var(--on-noir); }
.echo-flashcard { background: linear-gradient(145deg, #0E0E0E, #2A241F); border-radius: 18px; padding: 2rem 1.6rem; text-align: center; box-shadow: 0 16px 36px rgba(14,14,14,.28); margin: .7rem 0 1rem; }
.echo-flashcard-word { font-family: 'Playfair Display', 'Noto Sans', serif; font-size: 2.1rem; font-weight: 700; color: var(--on-noir); margin: .4rem 0; }
.echo-flashcard-sub { font-size: 1.05rem; color: var(--taupe-2); }
.echo-emg-card { background: var(--surface); border: 1px solid var(--line); border-left: 6px solid var(--bad); border-radius: 12px; padding: 1.1rem 1.25rem; margin-bottom: .85rem; }
.echo-emg-card.safety { border-left-color: var(--warn); } .echo-emg-card.essential { border-left-color: var(--charcoal, #4A4A4A); }

.echo-empty { text-align: center; padding: 1.8rem 1.2rem; border: 1.5px dashed var(--line-strong); border-radius: 14px; background: var(--surface); margin: .5rem 0 1rem; }
.echo-empty-icon { font-size: 2rem; margin-bottom: .3rem; }
.echo-empty-title { font-weight: 700; font-size: 1.05rem; color: var(--ink); }
.echo-empty-hint { color: var(--muted); font-size: .92rem; margin-top: .25rem; }

/* --------------------------------- form controls --------------------------------- */
.stTextArea textarea, .stTextInput input, .stNumberInput input, textarea, input {
  background-color: var(--surface-2) !important; color: var(--ink) !important; border-radius: 10px !important;
  border: 1px solid var(--line-strong) !important; font-family: 'Noto Sans', 'Inter', sans-serif; line-height: 1.6;
  transition: border-color .15s ease, box-shadow .15s ease; }
.stTextArea textarea { font-size: 1.05rem; padding: .8rem .95rem; }
.stTextArea textarea::placeholder, .stTextInput input::placeholder { color: #8A8174 !important; }
.stTextArea textarea:focus, .stTextInput input:focus, .stNumberInput input:focus { border-color: var(--ink) !important; box-shadow: 0 0 0 3px rgba(84,70,58,.22) !important; }
div[data-baseweb="select"] > div { background-color: var(--surface-2) !important; color: var(--ink) !important; border-radius: 10px !important; border: 1px solid var(--line-strong) !important;
  min-height: 44px; transition: border-color .15s ease, box-shadow .15s ease; }
div[data-baseweb="select"] > div:hover { border-color: var(--ink) !important; }
div[data-baseweb="select"] > div:focus-within { box-shadow: 0 0 0 3px rgba(84,70,58,.22); border-color: var(--ink) !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] div { color: var(--ink); }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] [role="listbox"] { background: var(--surface-2) !important; border: 1px solid var(--line-strong); border-radius: 10px; }
div[data-baseweb="popover"] li { color: var(--ink) !important; }
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] { background: var(--bg-2) !important; }
.stCheckbox label, .stToggle label, .stRadio label { cursor: pointer; }
.stRadio [role="radiogroup"] label p, .stCheckbox label p { color: var(--ink) !important; font-weight: 500; }

.stButton > button, .stDownloadButton > button {
  border-radius: 10px !important; padding: var(--btn-pad) !important; min-height: var(--btn-h) !important; font-size: var(--btn-fs) !important; font-weight: 600 !important;
  font-family: 'Inter', 'Noto Sans', sans-serif; letter-spacing: .005em; background: var(--surface-2) !important; color: var(--ink) !important;
  border: 1px solid var(--line-strong) !important; transition: transform .12s ease, background .15s ease, border-color .15s ease, box-shadow .15s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--ink) !important; background: var(--bg-2) !important; transform: translateY(-1px); box-shadow: 0 6px 14px rgba(14,14,14,.12); }
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(1px) scale(.99); }
.stButton > button[kind="primary"] { background: var(--noir) !important; color: var(--on-noir) !important; border-color: var(--noir) !important; box-shadow: 0 8px 20px rgba(14,14,14,.25); }
.stButton > button[kind="primary"] p { color: var(--on-noir) !important; }
.stButton > button[kind="primary"]:hover { background: var(--taupe) !important; border-color: var(--taupe) !important; box-shadow: 0 12px 26px rgba(84,70,58,.35); }
.stButton > button:disabled { opacity: .45; cursor: not-allowed; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible, summary:focus-visible, [role="tab"]:focus-visible {
  outline: 3px solid var(--focus) !important; outline-offset: 2px !important; }

/* tabs: clear underline style */
.stTabs [data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: auto; padding: .6rem 1rem; background: transparent; border: 0; border-radius: 8px 8px 0 0; color: var(--muted); font-weight: 600; transition: color .15s ease, background .15s ease; }
.stTabs [data-baseweb="tab"]:hover { color: var(--ink); background: rgba(84,70,58,.08); }
.stTabs [aria-selected="true"] { color: var(--ink) !important; background: var(--surface) !important; box-shadow: inset 0 -3px 0 var(--noir); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--noir) !important; height: 3px; }
.stTabs [data-baseweb="tab-border"] { background: transparent !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.1rem; }

/* expanders, metrics, alerts */
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--line) !important; border-radius: 12px !important; overflow: hidden; }
[data-testid="stExpander"]:hover { border-color: var(--taupe-2) !important; }
[data-testid="stExpander"] summary { font-weight: 600; padding: .7rem 1rem; color: var(--ink); }
[data-testid="stExpander"] summary:hover { background: var(--bg-2); }
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; }
[data-testid="stMetricValue"] { font-family: 'Playfair Display', serif; font-weight: 700; color: var(--ink); }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600; }
[data-testid="stAlert"] { border-radius: 12px; border: 1px solid var(--line); background: var(--surface); }
[data-testid="stAlert"] p, [data-testid="stAlert"] li { color: var(--ink) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) { border-left: 5px solid var(--taupe); }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { border-left: 5px solid var(--ok); background: rgba(47,107,74,.08); }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { border-left: 5px solid #C8902E; background: rgba(200,144,46,.10); }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { border-left: 5px solid var(--bad); background: rgba(155,44,44,.08); }
[data-testid="stSpinner"] { border: 1px solid var(--line); border-radius: 12px; padding: .7rem 1rem; background: var(--surface); }
[data-testid="stToast"] { background: var(--noir); color: var(--on-noir); border-radius: 12px; }
[data-testid="stCode"] pre, .stCodeBlock pre { background: var(--noir-2) !important; border-radius: 10px; }
[data-testid="stCode"] code, .stCodeBlock code { color: var(--on-noir) !important; }
[data-testid="stFileUploader"] section { border: 1.5px dashed var(--line-strong); border-radius: 14px; background: var(--surface); transition: border-color .18s ease, background .18s ease; }
[data-testid="stFileUploader"] section:hover { border-color: var(--ink); background: var(--bg-2); }
[data-testid="stFileUploader"] section * { color: var(--ink-2); }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--line); }
[data-testid="stImage"] img { border-radius: 12px; }
audio { width: 100%; border-radius: 999px; }
[data-testid="stProgress"] > div > div > div > div { background: var(--noir); }
[data-testid="stForm"] { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1.2rem; }

@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1.2rem .9rem 3rem; }
  .echo-bubble { max-width: 94%; }
  .echo-translation-box { font-size: 1.12rem; padding: 1rem; }
  .echo-stat-value { font-size: 1.6rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .001ms !important; animation-iteration-count: 1 !important; transition-duration: .001ms !important; scroll-behavior: auto !important; }
}
"""


def inject_theme_css(
    *,
    high_contrast: bool = False,
    font_scale: float = 1.0,
    large_buttons: bool = False,
) -> None:
    """Inject the global Gothic Noir theme (with accessibility overrides)."""
    scale = max(0.85, min(1.5, float(font_scale)))
    base_px = int(round(16 * scale))
    btn_pad = "0.9rem 1.45rem" if large_buttons else "0.5rem 1.1rem"
    btn_h = "56px" if large_buttons else "42px"
    btn_fs = f"{1.05 * scale:.2f}rem" if large_buttons else f"{0.95 * scale:.2f}rem"
    root = (
        ":root{" + _palette(high_contrast)
        + f"--fs:{base_px}px; --btn-pad:{btn_pad}; --btn-h:{btn_h}; --btn-fs:{btn_fs};" + "}"
    )
    extra = ""
    if high_contrast:
        extra = (
            ".echo-card,.echo-stat,[class*='st-key-card_'],.echo-step,[data-testid='stExpander']{border-width:2px!important}"
            ".stApp{background:#fff!important}"
        )
    st.markdown(f"<style>{FONT_IMPORT}{root}{STATIC_CSS}{extra}</style>", unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, badges: list[str] | None = None) -> None:
    """Render the page header banner."""
    badge_html = ""
    if badges:
        tones = ("cyan", "emerald", "amber", "")
        pills = [f"<span class='echo-badge {tones[i % 4]}'>{html.escape(b)}</span>" for i, b in enumerate(badges)]
        badge_html = "<div style='margin-top:.8rem;position:relative'>" + "".join(pills) + "</div>"
    st.markdown(
        f'<div class="echo-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def render_steps(steps: list[str]) -> None:
    """Numbered 'how this page works' strip so users always know what to do next."""
    items = "".join(
        f"<li class='echo-step'><span class='echo-step-n'>{i}</span><span>{html.escape(s)}</span></li>"
        for i, s in enumerate(steps, start=1)
    )
    st.markdown(f"<ol class='echo-steps' aria-label='How this page works'>{items}</ol>", unsafe_allow_html=True)


def render_waveform_header(label: str) -> None:
    """Animated equalizer strip above the audio player."""
    heights = [10, 18, 26, 14, 24, 28, 16, 22, 12, 26, 20, 14, 24, 18, 28, 12, 20, 15, 25, 11, 22, 16]
    bars = "".join(
        f"<span class='echo-bar' style='height:{h}px;animation-delay:{(i % 6) * 0.14:.2f}s;'></span>"
        for i, h in enumerate(heights)
    )
    st.markdown(
        f'<div class="echo-waveform-box"><div class="echo-bars" aria-hidden="true">{bars}</div>'
        f'<div style="font-size:0.86rem;font-weight:500;">{html.escape(label)}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Small HTML helpers used by pages (all text is escaped)
# ---------------------------------------------------------------------------
def chips_html(items: list[tuple[str, str]]) -> str:
    """Return a row of badge chips. items = [(text, tone)] with tone in cyan/emerald/amber/''."""
    pills = "".join(
        f"<span class='echo-badge {html.escape(tone)}'>{html.escape(str(text))}</span>" for text, tone in items
    )
    return f"<div class='echo-chiprow'>{pills}</div>"


def stat_tile_html(label: str, value: object, icon: str = "", tone: str = "", hint: str = "") -> str:
    """Return the HTML of a stat tile with icon and optional hint."""
    hint_html = f"<div class='echo-stat-hint'>{html.escape(hint)}</div>" if hint else ""
    icon_html = f"<div class='echo-stat-icon' aria-hidden='true'>{html.escape(icon)}</div>" if icon else ""
    return (
        f"<div class='echo-stat {html.escape(tone)}'>"
        f"<div class='echo-stat-top'><div class='echo-stat-label'>{html.escape(label)}</div>{icon_html}</div>"
        f"<div class='echo-stat-value'>{html.escape(str(value))}</div>{hint_html}</div>"
    )


def render_empty_state(icon: str, title: str, hint: str = "") -> None:
    """Friendly empty state that tells people what to do next."""
    hint_html = f"<div class='echo-empty-hint'>{html.escape(hint)}</div>" if hint else ""
    st.markdown(
        f"<div class='echo-empty'><div class='echo-empty-icon' aria-hidden='true'>{html.escape(icon)}</div>"
        f"<div class='echo-empty-title'>{html.escape(title)}</div>{hint_html}</div>",
        unsafe_allow_html=True,
    )
