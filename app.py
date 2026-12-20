import hashlib
import html as _html
import json
import sys
import urllib.request
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

# Ensure src/ is on sys.path so core modules can be imported seamlessly
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st

import allergen_kb as kb
import additive_detector as ad
import guidance as gd
from accounts import (
    ASTHMA_LABEL_TO_LEVEL,
    allergen_header_html,
    init_account_db,
    load_user_account,
    persist_live_sidebar_state,
    render_login_page,
    render_sidebar_account_header,
    render_sidebar_edit_panel,
    seed_session_from_account,
    side_section_html,
)
from food_fetcher import fetch_general_food_ingredients, parse_off
from model import model_info, predict_severity
from nlp_parser import parse_label
from photo_scanner import build_ingredient_text, merge_scan_results, scan_photo
import spelling_corrector as sc
import term_resolver as tr
from multilingual_parser import detect_language, detect_script, normalize_multilingual_text
from multilingual_fusion import (
    analyze_multilingual_label,
    VerificationState,
    MultilingualAnalysisResult,
    FusedAllergenHit,
)
from multilingual_translator import get_neural_diagnostic
from verification_evidence import (
    DEFAULT_VERIFY_CONFIG,
    SUPPORTED_LANGUAGE_SET,
    assess_evidence,
)

LANGUAGE_OPTIONS = {
    "Auto (Detect)": "auto",
    "English": "en",
    "Bengali (বাংলা)": "bn",
    "Hindi (हिन्दी)": "hi",
    "Urdu (اردو)": "ur",
    "Arabic (العربية)": "ar",
    "French (Français)": "fr",
    "German (Deutsch)": "de",
    "Spanish (Español)": "es",
    "Italian (Italiano)": "it",
    "Portuguese (Português)": "pt",
    "Turkish (Türkçe)": "tr",
    "Russian (Русский)": "ru",
    "Chinese - Simplified (简体中文)": "zh-CN",
    "Chinese - Traditional (繁體中文)": "zh-TW",
    "Japanese (日本語)": "ja",
    "Korean (한국어)": "ko",
    "Thai (ไทย)": "th",
    "Indonesian (Bahasa Indonesia)": "id",
    "Malay (Bahasa Melayu)": "ms",
}

ICON = Path(__file__).parent / "assets" / "favicon.png"
st.set_page_config(page_title="AllerScan", page_icon=str(ICON) if ICON.exists() else None,
                   layout="wide", initial_sidebar_state="auto")

# ------------------------------------------------------------------
# Design tokens
# ------------------------------------------------------------------
INK, INK_SOFT, CLEAR, FOIL = "#1B2A41", "#4B5B73", "#EDF1F5", "#D5DBE2"
RAMP = {1: "#8FD0B1", 2: "#F2A648", 3: "#A8183A"}
ON_RAMP = {1: INK, 2: INK, 3: "#FFFFFF"}
NEUTRAL = "#B7C1CD"
SCALE = {
    1: ("Mild / Localized", "Oral itch, tingling, localized hives or redness"),
    2: ("Moderate / Systemic", "Spreading hives, angioedema, cramps, nausea"),
    3: ("Severe / Anaphylaxis", "Breathing difficulty, wheeze, tight throat, epinephrine needed"),
}
SCALE_HELP = "  \n".join(f"{k}: {v[0]}. {v[1]}." for k, v in SCALE.items())

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&display=swap');
:root {{ --ink:{INK}; --soft:#3D4B5E; --clear:{CLEAR}; --foil:{FOIL}; }}
html, body, .stApp, [data-testid="stAppViewContainer"] {{
  font-family:'Atkinson Hyperlegible', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, system-ui, sans-serif; color:var(--ink); }}
.stApp {{ background:var(--clear); }}
header[data-testid="stHeader"] {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
.block-container {{ padding-top:1.6rem; max-width:1240px; }}
[data-testid="stSidebar"] {{ background:#E4E9F0; }}
[data-testid="stSidebar"] .block-container {{ padding-top:1.4rem; }}
h1, h2, h3 {{ font-family:'Bricolage Grotesque', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; letter-spacing:-0.02em; color:var(--ink); }}
h2.side-title, h2.section-title {{ font-family:'Bricolage Grotesque', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; font-weight:800;
  font-size:1.45rem; letter-spacing:-0.02em; margin:0 0 .6rem 0; line-height:1.2; }}
h2.section-title {{ margin-top:1.2rem; }}

/* wordmark: lowercase type inside scanner corner marks, no icon */
.logo {{ position:relative; display:inline-block; padding:12px 26px 14px; }}
h1.word {{ font-family:'Bricolage Grotesque', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; font-weight:800; font-size:2.7rem;
  letter-spacing:-0.045em; line-height:1; color:var(--ink); margin:0; }}
h1.word b {{ color:#B54708; font-weight:800; }}
.logo .c {{ position:absolute; width:15px; height:15px; border:0 solid #FF7A1A; }}
.logo .tl {{ top:0; left:0; border-top-width:4px; border-left-width:4px; }}
.logo .tr {{ top:0; right:0; border-top-width:4px; border-right-width:4px; }}
.logo .bl {{ bottom:0; left:0; border-bottom-width:4px; border-left-width:4px; }}
.logo .br {{ bottom:0; right:0; border-bottom-width:4px; border-right-width:4px; }}
.lede {{ color:var(--soft); margin:.7rem 0 0 .2rem; max-width:34rem; font-size:1.05rem; line-height:1.5; }}

/* severity legend */
.scale {{ display:grid; grid-template-columns:repeat(3,1fr); background:#C4CCD6; border-radius:22px;
  padding:12px 10px 10px; box-shadow:inset 0 2px 4px rgba(27,42,65,.22); }}
.scale .cell {{ text-align:center; padding:0 4px; }}
.scale .cav {{ width:46px; height:46px; margin:0 auto 6px; }}
.scale .t {{ font-weight:700; font-size:.86rem; line-height:1.15; }}
.scale .d {{ font-size:.74rem; color:var(--soft); line-height:1.25; margin-top:2px; }}

/* blister pieces */
.cav {{ border-radius:50%; background:#E3E8EE; display:grid; place-items:center;
  box-shadow:inset 0 2px 3px rgba(27,42,65,.35); }}
.tab {{ width:76%; height:76%; border-radius:50%; background:var(--c); position:relative; display:grid;
  place-items:center; font-weight:700; font-size:.95rem;
  box-shadow:inset 0 1px 1px rgba(255,255,255,.65), 0 2px 3px rgba(27,42,65,.35); }}
.tab::after {{ content:''; position:absolute; left:14%; right:14%; top:50%; height:1.5px; background:rgba(27,42,65,.18); }}
.tab span {{ position:relative; z-index:1; }}
.strip {{ display:inline-flex; gap:6px; padding:7px 9px; border-radius:999px; background:#C4CCD6;
  box-shadow:inset 0 2px 3px rgba(27,42,65,.25); }}
.strip .cav {{ width:30px; height:30px; }}

/* verdict + cards */
.verdict {{ border-left:10px solid var(--c); background:#fff; padding:18px 22px; margin:6px 0 18px; }}
.verdict .big {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.7rem;
  letter-spacing:-0.025em; line-height:1.15; }}
.verdict .sub {{ color:var(--soft); margin-top:6px; font-size:1.02rem; }}
.card {{ border-left:8px solid var(--c); background:rgba(255,255,255,.75); padding:16px 18px 14px; min-height:218px; }}
.card .name {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.35rem; letter-spacing:-0.02em; }}
.card .src {{ color:var(--soft); font-size:.92rem; margin:2px 0 8px; }}
.card .est {{ margin:10px 0 2px; display:flex; align-items:center; gap:14px; flex-wrap:wrap; }}
.card .lbl {{ font-size:.86rem; color:var(--soft); }}
.card .facts {{ display:flex; gap:22px; margin-top:10px; }}
.card .fact .v {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.6rem; line-height:1; }}
.card .fact .k {{ font-size:.8rem; color:var(--soft); margin-top:3px; }}
.card .plain {{ color:var(--soft); font-size:.95rem; line-height:1.4; margin-top:8px; }}
.tag {{ display:inline-block; font-size:.78rem; padding:2px 10px; border-radius:999px; margin:0 6px 4px 0;
  border:1.5px solid var(--ink); }}
.tag.solid {{ background:var(--ink); color:#fff; }}
.tag.danger {{ background:{RAMP[3]}; border-color:{RAMP[3]}; color:#fff; }}
.bars {{ display:flex; gap:10px; align-items:flex-end; height:84px; margin:4px 0 6px; }}
.bars .b {{ width:34px; text-align:center; font-size:.76rem; color:var(--soft); }}
.bars .b i {{ display:block; width:100%; border-radius:8px 8px 3px 3px; background:var(--c); margin-bottom:3px; }}
.drv {{ display:grid; grid-template-columns:12.5rem 1fr 3.4rem; gap:10px; align-items:center; font-size:.92rem; margin:5px 0; }}
.drv .track {{ background:#D9E0E7; height:10px; border-radius:999px; position:relative; overflow:hidden; }}
.drv .fill {{ position:absolute; top:0; bottom:0; border-radius:999px; }}
.note {{ color:var(--soft); font-size:.86rem; margin-top:26px; max-width:50rem; line-height:1.45; }}

/* additive calm notes and detail cards */
.additive-note {{
  background:#F0F4F8; border-left:4px solid #7B8CA3; padding:9px 14px; border-radius:6px;
  margin:8px 0 14px 0; font-size:0.90rem; color:#1B2A41; display:flex; align-items:center; gap:8px;
}}
.additive-note .icon {{ color:#4B5B73; font-weight:700; font-size:1.05rem; flex-shrink:0; }}
.additive-card {{
  background:#FFFFFF; border:1px solid #D5DBE2; border-radius:8px; padding:12px 16px;
  margin-bottom:10px; font-size:0.88rem; line-height:1.45;
}}
.additive-card .title {{
  font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:1.05rem;
  color:#1B2A41; margin-bottom:4px;
}}
.additive-card .pill {{
  display:inline-block; font-size:0.72rem; padding:1px 7px; border-radius:999px;
  background:#E6ECF2; color:#4B5B73; margin-right:6px;
}}
.additive-card .pill-user {{ background:#1B2A41; color:#FFFFFF; }}
.additive-card .disclaimer {{
  font-size:0.84rem; color:#3D4B5E; margin-top:8px; border-top:1px solid #EDF1F5;
  padding-top:6px; font-style:normal;
}}

/* streamlit parts */
[data-testid="stExpander"] {{ border:0; background:transparent; margin-bottom:10px; }}
[data-testid="stExpander"] summary {{ font-weight:700; }}
button[data-testid="stBaseButton-primary"], button[kind="primary"] {{
  background:var(--ink) !important; color:#fff !important; border:0 !important;
  border-radius:999px !important; padding:.55rem 1.6rem !important; font-weight:700 !important; }}
button[data-testid="stBaseButton-primary"]:hover {{ background:#B54708 !important; color:#FFFFFF !important; }}
button[data-testid="stBaseButton-secondary"] {{ border-radius:999px !important; border:1.5px solid var(--ink) !important; font-weight:700 !important; }}
button:focus-visible, textarea:focus-visible, input:focus-visible, select:focus-visible {{ outline:3px solid #B54708 !important; outline-offset:2px; }}
textarea {{ font-family:'Atkinson Hyperlegible', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important; font-size:1.02rem !important; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
@media (max-width:768px) {{
  .block-container {{ padding-left:0.85rem !important; padding-right:0.85rem !important; }}
  [data-testid="stHorizontalBlock"] {{ flex-direction:column !important; flex-wrap:nowrap !important; gap:0.75rem !important; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
    width:100% !important; flex:1 1 100% !important; min-width:100% !important;
  }}
  .scale .d {{ display:none; }} .scale .cav {{ width:34px; height:34px; }}
  .drv {{ grid-template-columns:8rem 1fr 3rem; }} h1.word {{ font-size:2.1rem; }}
}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------
def h(s: str) -> str:
    return "".join(line.strip() for line in s.splitlines())


def esc(x) -> str:
    return _html.escape(str(x))


_MD_SPECIAL_CHARS = ("\\", "*", "_", "[", "]", "(", ")", "#", ">", "`", "|", "~")


def md_escape(text) -> str:
    """Escape untrusted text before rendering inside Streamlit Markdown strings (B-L3)."""
    s = str(text if text is not None else "")
    for ch in _MD_SPECIAL_CHARS:
        s = s.replace(ch, "\\" + ch)
    return s


def strip_html(level: int) -> str:
    cells = []
    for i in range(1, 4):
        if i <= level:
            cells.append(f'<div class="cav"><div class="tab" style="--c:{RAMP[i]};color:{ON_RAMP[i]}"><span>{i}</span></div></div>')
        else:
            cells.append('<div class="cav"></div>')
    return f'<div class="strip" role="img" aria-label="Severity {level} of 3">{"".join(cells)}</div>'


def scale_html() -> str:
    cells = "".join(
        f'<div class="cell"><div class="cav"><div class="tab" style="--c:{RAMP[i]};color:{ON_RAMP[i]}"><span>{i}</span></div></div>'
        f'<div class="t">{SCALE[i][0]}</div><div class="d">{SCALE[i][1]}</div></div>' for i in range(1, 4))
    return h(f'<div class="scale">{cells}</div>')


# ---- product search (Open Food Facts, free, no key) ---------------------------------
OFF_SEARCH_ENDPOINTS = [
    "https://world.openfoodfacts.net/cgi/search.pl",
    "https://world.openfoodfacts.org/cgi/search.pl",
    "https://us.openfoodfacts.net/cgi/search.pl",
]
OFF_PRODUCT_ENDPOINTS = [
    "https://world.openfoodfacts.net/api/v0/product/{code}.json",
    "https://world.openfoodfacts.org/api/v0/product/{code}.json",
]


# parse_off is provided by food_fetcher (Step 9.5)


@st.cache_data(ttl=3600, show_spinner=False)
def search_products(query: str) -> list:
    q = query.strip()
    headers = {"User-Agent": "AllerScan/1.0 (Student Project; Contact: contact@allerscan.local)"}

    # Direct barcode lookup if query is numeric
    if q.isdigit() and len(q) in (8, 12, 13, 14):
        for ep in OFF_PRODUCT_ENDPOINTS:
            try:
                req = urllib.request.Request(ep.format(code=q), headers=headers)
                with urllib.request.urlopen(req, timeout=6) as resp:
                    d = json.load(resp)
                    if d.get("status") == 1 and d.get("product"):
                        return parse_off({"products": [d["product"]]})
            except Exception:
                continue

    params = {"action": "process", "search_terms": q, "search_simple": 1, "json": 1,
              "sort_by": "unique_scans_n", "page_size": 30,
              "fields": "code,product_name,product_name_en,brands,ingredients_text,ingredients_text_en,traces,unique_scans_n,additives_tags,lang,lc,countries"}
    last_err = None
    for ep in OFF_SEARCH_ENDPOINTS:
        try:
            req = urllib.request.Request(f"{ep}?{urlencode(params)}", headers=headers)
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.load(resp)
                if data and "products" in data:
                    parsed = parse_off(data, limit=24)
                    return parsed
        except Exception as exc:
            last_err = exc
            continue

    if last_err is not None:
        raise last_err
    return []


# ------------------------------------------------------------------
# authentication gate (separate local SQLite database: data/users.sqlite3)
# ------------------------------------------------------------------
init_account_db()
_auth_user_id = st.session_state.get("auth_user_id")
active_account = load_user_account(_auth_user_id) if _auth_user_id is not None else None
if active_account is None:
    st.session_state.pop("auth_user_id", None)
    render_login_page(kb, tr, SCALE_HELP)
    st.stop()

if st.session_state.get("loaded_user_id") != active_account["user_id"]:
    seed_session_from_account(active_account)

# Ensure profile widget keys are seeded cleanly without conflicting defaults
st.session_state.setdefault("profile_age", int((active_account.get("profile") or {}).get("age", 25)))
st.session_state.setdefault("profile_sex", str((active_account.get("profile") or {}).get("sex", "Not specified")))
st.session_state.setdefault("profile_asthma", "No")
st.session_state.setdefault("profile_eczema", False)
st.session_state.setdefault("profile_family", False)
st.session_state.setdefault("show_additive_notes", True)
st.session_state.setdefault("show_weak_additives", False)
st.session_state.setdefault("check_spelling", True)
st.session_state.setdefault("toggle_show_additives", bool(st.session_state["show_additive_notes"]))
st.session_state.setdefault("toggle_show_weak", bool(st.session_state["show_weak_additives"]))
st.session_state.setdefault("toggle_check_spelling", bool(st.session_state["check_spelling"]))
st.session_state.setdefault("known_allergens_select", [])

# ------------------------------------------------------------------
# header
# ------------------------------------------------------------------
head_l, head_r = st.columns([1, 1.45], gap="large")
with head_l:
    st.markdown(h("""
        <div class="logo"><span class="c tl"></span><span class="c tr"></span><span class="c bl"></span>
        <span class="c br"></span><h1 class="word">aller<b>scan</b></h1></div>
        <p class="lede">Search a product or paste its ingredients. AllerScan finds allergens, including
        hidden ones, and estimates how severe a reaction could be for you.</p>"""), unsafe_allow_html=True)
with head_r:
    st.markdown(scale_html(), unsafe_allow_html=True)

# ------------------------------------------------------------------
# sidebar: account + profile
# ------------------------------------------------------------------
ASTHMA_LEVELS = ASTHMA_LABEL_TO_LEVEL
with st.sidebar:
    render_sidebar_account_header(active_account)
    st.divider()

    if st.session_state.get("sidebar_editing", False):
        render_sidebar_edit_panel(active_account, kb, tr, SCALE_HELP)
        age = int(st.session_state["profile_age"])
        sex_choice = str(st.session_state["profile_sex"])
        asthma_choice = str(st.session_state["profile_asthma"])
        asthma_val = ASTHMA_LEVELS[asthma_choice]
        eczema = bool(st.session_state["profile_eczema"])
        family = bool(st.session_state["profile_family"])
        show_additives = bool(st.session_state["show_additive_notes"])
        show_weak = bool(st.session_state["show_weak_additives"]) if show_additives else False
        check_spelling = bool(st.session_state["check_spelling"])
        chosen = list(st.session_state["known_allergens_select"])
        chosen_ratings = {
            r["allergen_key"]: int(r["rating"])
            for r in (active_account.get("allergens") or [])
            if r.get("source") == "known"
        }
        structured_profile, profile, _ = tr.assemble_profile(
            chosen=chosen_ratings,
            other_matched=st.session_state.get("other_matched", {}),
            other_groups=st.session_state.get("other_groups", {}),
            other_pending=st.session_state.get("other_pending", []),
        )
        custom_allergens = dict(st.session_state.get("other_custom", {}))
    else:
        st.markdown('<h2 class="side-title">Your profile</h2>', unsafe_allow_html=True)
        st.markdown(side_section_html("Health profile"), unsafe_allow_html=True)
        age = st.number_input("Age", min_value=0, max_value=110, step=1, key="profile_age")
        sex_choice = st.radio("Sex", ["Female", "Male", "Not specified"], horizontal=True, key="profile_sex")
        asthma_choice = st.selectbox(
            "Asthma",
            ["No", "Mild", "Moderate", "Severe", "Not sure"],
            key="profile_asthma",
            help=(
                "Asthma severity tiers:\n"
                "• No: No asthma history or breathing symptoms.\n"
                "• Mild: Occasional symptoms or reliever inhaler (e.g. albuterol) only as needed.\n"
                "• Moderate: Regular daily controller medication or frequent symptoms.\n"
                "• Severe: High-dose daily controller medicine or past hospital/ER visits.\n"
                "• Not sure: Unspecified or uncertain.\n\n"
                "Note: Co-factor estimation only; this is not a clinical diagnosis."
            )
        )
        asthma_val = ASTHMA_LEVELS[asthma_choice]
        hf1, hf2 = st.columns(2)
        with hf1:
            eczema = st.toggle("Eczema", key="profile_eczema")
        with hf2:
            family = st.toggle("Family allergies", key="profile_family")

        st.divider()
        st.markdown(
            side_section_html("Known allergens", "Rate each allergen separately from 1 (Mild) to 3 (Severe)."),
            unsafe_allow_html=True,
        )
        chosen = st.multiselect(
            "Known allergens",
            kb.all_allergens(),
            format_func=kb.pretty,
            key="known_allergens_select",
            label_visibility="collapsed",
        )

        # Session state for typed allergen input
        st.session_state.setdefault("other_matched", {})      # key -> {"name": str, "rating": int}
        st.session_state.setdefault("other_groups", {})       # group_id -> {"display_name": str, "all_members": list, "members": list, "rating": int, "message": str}
        st.session_state.setdefault("other_custom", {})       # custom_key -> {"key": str, "display_name": str, "clean_term": str, "rating": int}
        st.session_state.setdefault("other_additives", {})    # additive_id -> {"id": str, "name": str, "clean_term": str}
        st.session_state.setdefault("other_pending", [])      # list of dicts for suggestions / clarifications
        st.session_state.setdefault("other_messages", [])     # list of {"type": "info"|"warning", "text": str}

        # Render EVERY standalone known allergen with its OWN separate 1–3 severity slider
        chosen_ratings = {}
        standalone_chosen = [k for k in sorted(chosen) if k not in st.session_state["other_matched"]]
        if standalone_chosen:
            for key in standalone_chosen:
                st.session_state.setdefault(f"sev_{key}", 2)
                cur_r = int(st.session_state[f"sev_{key}"])
                st.markdown(allergen_header_html(kb.pretty(key), cur_r), unsafe_allow_html=True)
                chosen_ratings[key] = int(
                    st.slider(
                        kb.pretty(key),
                        1, 3,
                        key=f"sev_{key}",
                        label_visibility="collapsed",
                        help=SCALE_HELP,
                    )
                )
        else:
            st.markdown(
                '<div class="alg-empty">Pick allergens above to give each one its own severity rating (1–3).</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            side_section_html("Other allergens & additives", "Add groups, custom foods, or additives — each gets its own rating."),
            unsafe_allow_html=True,
        )

        with st.form("other_allergens_form", clear_on_submit=True):
            other_input = st.text_input(
                "Other allergens, separated by commas",
                placeholder="e.g. tree nuts, mushroom, fava bean",
                help=(
                    "What can be typed:\n"
                    "• Specific foods: e.g. peanuts, sesame, cow's milk\n"
                    "• Group terms: e.g. tree nuts (expands to 10 nuts), shellfish (15 crustaceans & molluscs), seafood, fish, legumes, gluten\n"
                    "• Clarifications: typing 'nuts' asks if you mean peanuts, tree nuts, or both\n"
                    "• Misspellings: conservative suggestions (e.g. 'penut' -> Did you mean Peanut?)\n"
                    "• Custom allergens: foods outside the model (e.g. jackfruit, mushroom) are kept as custom allergens with your own rating slider\n"
                    "• Limitation: Custom allergens are matched on labels, but have no model estimate for related foods.\n"
                    "Press Enter or click Add to commit."
                )
            )
            add_clicked = st.form_submit_button("Add", use_container_width=True)

        if add_clicked and other_input.strip():
            existing_model = set(chosen) | set(st.session_state["other_matched"].keys())
            for g_data in st.session_state["other_groups"].values():
                existing_model.update(g_data["members"])
            existing_custom = set(st.session_state["other_custom"].keys())
            existing_additives = set(st.session_state["other_additives"].keys())

            resolved = tr.resolve_terms(
                other_input,
                existing_model_keys=existing_model,
                existing_custom_keys=existing_custom,
                current_custom_count=len(st.session_state["other_custom"]),
                max_custom=15,
                existing_additive_keys=existing_additives,
            )

            st.session_state["other_messages"] = []
            for item in resolved:
                if item.status == "matched":
                    for k in item.matched_keys:
                        tr.add_matched_entry_safe(st.session_state["other_matched"], k, kb.pretty(k))
                elif item.status == "group":
                    g_key = item.group_name or item.display_name
                    tr.merge_group_entry(
                        st.session_state["other_groups"],
                        g_key=g_key,
                        display_name=item.display_name,
                        members=list(item.matched_keys),
                        all_members=list(item.all_members or item.matched_keys),
                        message=item.message,
                    )
                elif item.status in ("suggestions", "ask_which", "over_broad"):
                    added = tr.add_pending_item(st.session_state["other_pending"], item.to_dict(), max_pending=10)
                    if not added and len(st.session_state["other_pending"]) >= 10:
                        st.session_state["other_messages"].append({
                            "type": "warning",
                            "text": "You already have 10 pending suggestions. Please confirm or dismiss some first.",
                        })
                elif item.status == "additive":
                    a_id = item.matched_keys[0]
                    st.session_state["other_additives"][a_id] = {
                        "id": a_id,
                        "name": item.display_name,
                        "clean_term": item.clean_term,
                    }
                    st.session_state["other_messages"].append({
                        "type": "info",
                        "text": f"Added '{item.display_name}' as an additive sensitivity. (Additives are monitored separately from allergen severity estimates)."
                    })
                elif item.status == "custom":
                    ok_c, err_c = tr.add_custom_entry_safe(
                        st.session_state["other_custom"],
                        ck=item.custom_key,
                        display_name=item.display_name,
                        clean_term=item.clean_term,
                        max_custom=15,
                    )
                    if not ok_c and err_c:
                        st.session_state["other_messages"].append({"type": "warning", "text": err_c})
                elif item.status == "already_added":
                    st.session_state["other_messages"].append({"type": "info", "text": md_escape(item.message)})
                elif item.status == "rejected":
                    st.session_state["other_messages"].append({"type": "warning", "text": f"'{md_escape(item.original)}': {md_escape(item.message)}"})
            st.rerun()

        # Show messages
        for msg in st.session_state["other_messages"]:
            if msg["type"] == "warning":
                st.warning(msg["text"])
            else:
                st.info(msg["text"])

        # Show pending items (Tier 3 suggestions & Tier 2 clarifications)
        if st.session_state["other_pending"]:
            pending_list = list(st.session_state["other_pending"])
            for idx, p in enumerate(pending_list):
                if p["status"] == "suggestions":
                    st.markdown(f"**Suggestion for '{esc(p.get('clean_term') or p.get('original'))}':**")
                    if p.get("suggestions"):
                        st.caption(
                            f"Provisional protection active for {p['suggestions'][0]['name']} "
                            f"(unconfirmed — treated as your allergen until you answer)."
                        )
                    for sug in p.get("suggestions", []):
                        if st.button(f"Did you mean {sug['name']}?", key=f"sug_acc_{idx}_{sug['key']}"):
                            if sug.get("is_group"):
                                g_disp = sug.get("display_name") or sug["name"]
                                tr.merge_group_entry(
                                    st.session_state["other_groups"],
                                    g_key=g_disp,
                                    display_name=g_disp,
                                    members=list(sug.get("members") or []),
                                    all_members=list(sug.get("all_members") or sug.get("members") or []),
                                    message=sug.get("message", ""),
                                )
                            else:
                                # C-M3: preserve existing rating if already present in other_matched
                                tr.add_matched_entry_safe(st.session_state["other_matched"], sug["key"], sug["name"])
                            st.session_state["other_pending"].pop(idx)
                            st.rerun()
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("Keep as custom", key=f"sug_custom_{idx}"):
                            ck = p["custom_key"]
                            # C-M3: enforce max_custom=15 and preserve existing rating
                            ok_c, err_c = tr.add_custom_entry_safe(
                                st.session_state["other_custom"],
                                ck=ck,
                                display_name=p["display_name"],
                                clean_term=p["clean_term"],
                                max_custom=15,
                            )
                            if not ok_c and err_c:
                                st.session_state["other_messages"].append({"type": "warning", "text": err_c})
                            else:
                                st.session_state["other_pending"].pop(idx)
                            st.rerun()
                    with col2:
                        if st.button("Dismiss", key=f"sug_dismiss_{idx}"):
                            st.session_state["other_pending"].pop(idx)
                            st.rerun()

                elif p["status"] == "ask_which":
                    st.markdown(f"**{esc(p['message'])}**")
                    if p.get("matched_keys"):
                        prov_names = ", ".join(kb.pretty(k) for k in p["matched_keys"])
                        st.caption(f"Provisional protection active for {prov_names} (unconfirmed — treated as your allergen until you answer).")
                    for opt_idx, opt in enumerate(p.get("options", [])):
                        if st.button(opt["label"], key=f"ask_{idx}_{opt_idx}"):
                            if "keys" in opt:
                                for k in opt["keys"]:
                                    tr.add_matched_entry_safe(st.session_state["other_matched"], k, kb.pretty(k))
                            if "group" in opt:
                                g_name = opt["group"]
                                g_members = list(kb.GROUPS.get(g_name, []))
                                disp_name = "Tree nuts" if g_name == "tree_nut" else kb.pretty(g_name)
                                tr.merge_group_entry(
                                    st.session_state["other_groups"],
                                    g_key=disp_name,
                                    display_name=disp_name,
                                    members=g_members,
                                    all_members=g_members,
                                    message=f"{disp_name}: {len(g_members)} foods added.",
                                )
                            st.session_state["other_pending"].pop(idx)
                            st.rerun()
                    if st.button("Dismiss", key=f"ask_dismiss_{idx}"):
                        st.session_state["other_pending"].pop(idx)
                        st.rerun()

                elif p["status"] == "over_broad":
                    st.info(p["message"])
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button(f"Keep as custom '{p['display_name']}'", key=f"ob_custom_{idx}"):
                            ck = p["custom_key"]
                            # C-M3: enforce max_custom=15 and preserve existing rating
                            ok_c, err_c = tr.add_custom_entry_safe(
                                st.session_state["other_custom"],
                                ck=ck,
                                display_name=p["display_name"],
                                clean_term=p["clean_term"],
                                max_custom=15,
                            )
                            if not ok_c and err_c:
                                st.session_state["other_messages"].append({"type": "warning", "text": err_c})
                            else:
                                st.session_state["other_pending"].pop(idx)
                            st.rerun()
                    with col2:
                        if st.button("Dismiss", key=f"ob_dismiss_{idx}"):
                            st.session_state["other_pending"].pop(idx)
                            st.rerun()

        # Groups display (clean card header + live badge + separate slider + editable member list)
        for g_key in list(st.session_state["other_groups"].keys()):
            g_info = st.session_state["other_groups"][g_key]
            st.session_state.setdefault(f"sev_group_{g_key}", int(g_info.get("rating", 2)))
            cur_gr = int(st.session_state[f"sev_group_{g_key}"])
            col_g1, col_g2 = st.columns([5, 1])
            with col_g1:
                st.markdown(
                    allergen_header_html(
                        f"Group: {g_info['display_name']}",
                        cur_gr,
                        tag=f"{len(g_info['members'])} foods",
                    ),
                    unsafe_allow_html=True,
                )
            with col_g2:
                if st.button("✕", key=f"rm_group_{g_key}", help=f"Remove {g_info['display_name']}"):
                    del st.session_state["other_groups"][g_key]
                    st.session_state.pop(f"sev_group_{g_key}", None)
                    st.session_state.pop(f"members_group_{g_key}", None)
                    st.rerun()

            g_rating = st.slider(
                f"{g_info['display_name']} severity",
                1, 3,
                key=f"sev_group_{g_key}",
                label_visibility="collapsed",
                help=SCALE_HELP,
            )
            g_info["rating"] = int(g_rating)

            active_members = st.multiselect(
                f"Active {g_info['display_name']} members",
                options=g_info["all_members"],
                default=g_info["members"],
                format_func=kb.pretty,
                key=f"members_group_{g_key}",
            )
            g_info["members"] = active_members
            if g_info.get("message"):
                st.caption(g_info["message"])

        # Typed matched chips (clean card header + live badge + separate slider)
        for m_key in list(st.session_state["other_matched"].keys()):
            m_info = st.session_state["other_matched"][m_key]
            st.session_state.setdefault(f"sev_{m_key}", int(m_info.get("rating", 2)))
            cur_mr = int(st.session_state[f"sev_{m_key}"])
            col_m1, col_m2 = st.columns([5, 1])
            with col_m1:
                st.markdown(
                    allergen_header_html(m_info["name"], cur_mr, tag="Other"),
                    unsafe_allow_html=True,
                )
            with col_m2:
                if st.button("✕", key=f"rm_matched_{m_key}", help=f"Remove {m_info['name']}"):
                    del st.session_state["other_matched"][m_key]
                    st.session_state.pop(f"sev_{m_key}", None)
                    st.rerun()
            m_rating = st.slider(
                m_info["name"],
                1, 3,
                key=f"sev_{m_key}",
                label_visibility="collapsed",
                help=SCALE_HELP,
            )
            m_info["rating"] = int(m_rating)

        # Custom allergen chips (clean card header + live badge + separate slider)
        for c_key in list(st.session_state["other_custom"].keys()):
            c_info = st.session_state["other_custom"][c_key]
            st.session_state.setdefault(f"sev_{c_key}", int(c_info.get("rating", 2)))
            cur_cr = int(st.session_state[f"sev_{c_key}"])
            col_c1, col_c2 = st.columns([5, 1])
            with col_c1:
                st.markdown(
                    allergen_header_html(c_info["display_name"], cur_cr, tag="custom, not in the model"),
                    unsafe_allow_html=True,
                )
            with col_c2:
                if st.button("✕", key=f"rm_custom_{c_key}", help=f"Remove {c_info['display_name']}"):
                    del st.session_state["other_custom"][c_key]
                    st.session_state.pop(f"sev_{c_key}", None)
                    st.rerun()
            c_rating = st.slider(
                f"{c_info['display_name']} (custom)",
                1, 3,
                key=f"sev_{c_key}",
                label_visibility="collapsed",
                help=SCALE_HELP,
            )
            c_info["rating"] = int(c_rating)

        # Additive sensitivity chips (monitored calmly, no model rating slider)
        for a_id in list(st.session_state["other_additives"].keys()):
            a_info = st.session_state["other_additives"][a_id]
            col_a1, col_a2 = st.columns([5, 1])
            with col_a1:
                st.markdown(
                    allergen_header_html(a_info["name"], None, tag="additive sensitivity"),
                    unsafe_allow_html=True,
                )
            with col_a2:
                if st.button("✕", key=f"rm_additive_{a_id}", help=f"Remove {a_info['name']}"):
                    del st.session_state["other_additives"][a_id]
                    st.rerun()

        # Sync ratings for any allergen selected in both known multiselect & other_matched
        for k in chosen:
            if k in st.session_state["other_matched"]:
                chosen_ratings[k] = int(st.session_state["other_matched"][k]["rating"])

        st.divider()
        st.markdown(side_section_html("Scan & display options"), unsafe_allow_html=True)
        show_additives = st.toggle("Show additive notes", key="toggle_show_additives")
        st.session_state["show_additive_notes"] = show_additives
        if show_additives:
            show_weak = st.toggle(
                "Also show additives with weak evidence",
                key="toggle_show_weak",
                help="Includes additives like MSG, aspartame, BHA/BHT, and azo dyes whose reported reactions have not been confirmed in blinded clinical trials."
            )
            st.session_state["show_weak_additives"] = show_weak
        else:
            show_weak = False
            st.session_state["show_weak_additives"] = False
        check_spelling = st.toggle(
            "Check spelling",
            key="toggle_check_spelling",
            help="Detects and fixes spelling mistakes (e.g. 'mlik' -> 'milk', 'peenut' -> 'peanut') and flags unclear spellings as possible allergens."
        )
        st.session_state["check_spelling"] = check_spelling

        # Unified profile assembly with source tracking, higher-rating overlap resolution, and provisional protection (A-M8, A-M9, B-M18)
        structured_profile, profile, profile_merge_notes = tr.assemble_profile(
            chosen=chosen_ratings,
            other_matched=st.session_state["other_matched"],
            other_groups=st.session_state["other_groups"],
            other_pending=st.session_state["other_pending"],
        )
        for m_note in profile_merge_notes:
            st.caption(m_note)

        custom_allergens = dict(st.session_state["other_custom"])


        persist_live_sidebar_state(
            active_account,
            profile_payload={
                "age": int(age),
                "sex": sex_choice,
                "asthma_level": asthma_val,
                "eczema": bool(eczema),
                "family_history_allergy": bool(family),
                "show_additive_notes": bool(show_additives),
                "show_weak_additives": bool(show_weak),
                "check_spelling": bool(check_spelling),
            },
            chosen_keys=list(chosen),
            chosen_ratings=chosen_ratings,
            other_matched=st.session_state["other_matched"],
            other_groups=st.session_state["other_groups"],
            other_custom=st.session_state["other_custom"],
            other_additives=st.session_state["other_additives"],
            pretty_fn=kb.pretty,
        )

    # Global Label Language picker (Phase 5, 9.10: applies to Food, Search, and Scan tabs)
    st.divider()
    st.markdown(side_section_html("Label language", "Applies to Food, Search, and Scan."), unsafe_allow_html=True)
    selected_lang_name = st.selectbox(
        "Label language",
        list(LANGUAGE_OPTIONS.keys()),
        index=0,
        key="label_lang_select",
        label_visibility="collapsed",
        help="Auto detects all 19 supported languages across Food, Search, and Scan tabs. Pick a language manually if detection is unsure.",
    )
    selected_lang_code = LANGUAGE_OPTIONS[selected_lang_name]

    # A-H11: Visible Help / About expander replacing hidden Streamlit menu
    st.markdown("---")
    with st.expander(":material/help: Help & About"):
        st.markdown(
            "**How to use AllerScan**\n"
            "1. Add your known allergens and usual reaction ratings (1–3) in this sidebar.\n"
            "2. Choose a tab: search a dish, search a packaged product on Open Food Facts, "
            "scan a photo of the ingredient list, or paste ingredients directly.\n"
            "3. Press **Check this label** to review matched allergens, cross-reaction risk, "
            "and action guidance.\n\n"
            "**Label language**\n"
            "Leave **Label language** on *Auto (Detect)* for 19 supported languages, or select "
            "the pack's language manually if auto-detection is unsure.\n\n"
            "**Emergency guidance summary**\n"
            f"- **Level 1:** {gd.LEVEL_ACTIONS[1]}\n"
            f"- **Level 2:** {gd.LEVEL_ACTIONS[2]}\n"
            f"- **Level 3:** {gd.LEVEL_ACTIONS[3]}\n\n"
            "*General information, not medical advice. Model trained on synthetic data; "
            "always check the physical pack and follow your doctor's emergency plan.*"
        )

SEX = {"Female": 0, "Male": 1, "Not specified": None}[sex_choice]

if "error" in model_info():
    train_script = Path("training") / "train_model.py"
    st.error(f"The model has not been trained yet. Run `python {train_script.as_posix()}` in this folder, then reload.")
    st.stop()


# ------------------------------------------------------------------
# input sources: General Food / Product Search / Photo Scan
#
# Every source is its own workspace. It owns its ingredient text, its list of
# matching products, its additive tags, its "checked" flag, the user's decisions
# on "possible allergen" prompts, and its own result. Switching tabs therefore
# never overwrites or erases what another source is holding.
# ------------------------------------------------------------------
SRC_FOOD, SRC_SEARCH, SRC_SCAN = "food", "search", "scan"
SOURCES = (SRC_FOOD, SRC_SEARCH, SRC_SCAN)


def _text_key(src: str) -> str:
    return f"label_text_{src}"


def _norm_text_hash(text: str) -> str:
    return hashlib.sha256(normalize_multilingual_text(text or "").lower().encode("utf-8")).hexdigest()


def _state(src: str) -> dict:
    store = st.session_state.setdefault("source_state", {})
    return store.setdefault(src, {
        "hits": [], "tags": [], "checked": False,
        "confirmed": set(), "ignored": set(), "confirmed_hash": None,
        "last_q": "", "error": None, "note": None, "loaded_lang": "auto",
        "scan_res": None, "scan_id": 0, "multi_memo": None,
        "scan_text_hash": None, "scan_verification_state": None,
        "scan_safe_verdict_allowed": None, "scan_state_reason": "",
        "scan_warnings": [], "scan_multilingual": None,
    })


for _src in SOURCES:
    _state(_src)
    st.session_state.setdefault(_text_key(_src), "")


def reset_source_state(src: str):
    """Clear stale text, results, additive tags, hits, and scan state for ONE source (B-H10, B-M19)."""
    S = _state(src)
    st.session_state[_text_key(src)] = ""
    S["hits"] = []
    S["tags"] = []
    S["checked"] = False
    S["confirmed"] = set()
    S["ignored"] = set()
    S["confirmed_hash"] = None
    S["multi_memo"] = None
    S["error"] = None
    S["note"] = None
    S["loaded_lang"] = "auto"
    S["scan_res"] = None
    S["scan_text_hash"] = None
    S["scan_verification_state"] = None
    S["scan_safe_verdict_allowed"] = None
    S["scan_state_reason"] = ""
    S["scan_warnings"] = []
    S["scan_multilingual"] = None
    S["last_no_match_q"] = ""
    st.session_state.pop(f"hit_pick_{src}", None)
    st.session_state.pop(f"show_all_hits_{src}", None)
    st.session_state["current_additive_tags"] = []


def _on_text_edit(src: str):
    """A-M7: Clear confirmed/ignored spelling decisions when the user edits the ingredient text."""
    S = _state(src)
    cur_hash = _norm_text_hash(st.session_state.get(_text_key(src), ""))
    if cur_hash != S.get("confirmed_hash"):
        S["confirmed"] = set()
        S["ignored"] = set()
        S["confirmed_hash"] = cur_hash
        S["multi_memo"] = None


def _load_text(src: str, text: str, tags=None):
    """Put freshly fetched ingredients into ONE source and reset only that source's per-text state."""
    S = _state(src)
    st.session_state[_text_key(src)] = text
    clean_tags = list(tags or [])
    S["tags"] = clean_tags
    st.session_state["current_additive_tags"] = clean_tags
    S["checked"] = True
    S["confirmed"], S["ignored"], S["multi_memo"] = set(), set(), None
    S["confirmed_hash"] = _norm_text_hash(text)


# ---- small inline SVG icons (Material Design paths) for HTML banners ---------------
_ICON_PATHS = {
    "warning": "M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z",
    "info": "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z",
    "check_circle": "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z",
    "spellcheck": "M12.45 16h2.09L9.43 3H7.57L2.46 16h2.09l1.12-3h5.64l1.14 3zm-6.02-5L8.5 5.48 10.57 11H6.43zm15.16.59l-8.09 8.09L9.83 16l-1.41 1.41 5.09 5.09L23 13l-1.41-1.41z",
}


def svg_icon(name: str, size: int = 18) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="{size}" height="{size}" '
            f'fill="currentColor" aria-hidden="true" style="vertical-align:-3px;margin-right:6px">'
            f'<path d="{_ICON_PATHS[name]}"/></svg>')



# ------------------------------------------------------------------
# results
# ------------------------------------------------------------------
def tags_html(r):
    t, info, mode = [], r["info"], r["pred"]["mode"]
    kind = {"direct": "Named in the ingredients", "derived": "Possible hidden source",
            "trace": "Precautionary label"}.get(info.get("kind", "direct"), "Ingredient")
    prov = r.get("provenance") or info.get("provenance")
    # A-L1: High-contrast provenance badges (>= 4.5:1 WCAG AA)
    if prov == "both_independent":
        t.append('<span class="tag solid" style="background:#146C43;border-color:#146C43;color:#FFFFFF;">✓ Dict &amp; Neural Translation (2 sources)</span>')
    elif prov in ("both", "glossary"):
        t.append('<span class="tag solid" style="background:#196F3D;border-color:#196F3D;color:#FFFFFF;">Dictionary match (1 source)</span>')
    elif prov == "translation":
        t.append('<span class="tag warn" style="background:#8A4B08;border-color:#8A4B08;color:#FFFFFF;">Translation only (1 source)</span>')
    elif prov == "possible":
        t.append('<span class="tag warn">Possible match</span>')
    if mode in ("profile", "profile_match_only"):
        t.append('<span class="tag solid">In your profile</span>')
    elif mode == "cross":
        t.append('<span class="tag solid">Possible cross-reaction</span>')
        if r["pred"].get("limited_evidence"):
            t.append('<span class="tag">Limited evidence</span>')
    elif mode == "unrelated":
        t.append('<span class="tag">Not linked to your profile</span>')
    else:
        t.append('<span class="tag">General estimate</span>')
    t.append(f'<span class="tag">{kind}</span>')
    if r["pred"].get("severe_flag") and mode not in ("unrelated", "general"):
        t.append('<span class="tag danger">Severe reaction possible</span>' if mode != "cross"
                 else '<span class="tag danger">Could be severe if you react</span>')
    return "".join(t)


def card_html(r):
    p, info, mode = r["pred"], r["info"], r["pred"]["mode"]
    lvl = p["severity_score"]
    src = ", ".join(esc(s) for s in info["sources"][:3])
    mh = r.get("multilingual_hit") or info.get("multilingual_hit")
    if mh:
        if hasattr(mh, "original_matched_term") and mh.original_matched_term:
            if hasattr(mh, "translated_matched_term") and mh.translated_matched_term:
                src = f"{esc(mh.original_matched_term)} (translated: {esc(mh.translated_matched_term)})"
            else:
                src = f"{esc(mh.original_matched_term)} ({getattr(mh, 'source_language', 'local')})"
    color = NEUTRAL if mode == "unrelated" else RAMP.get(lvl, RAMP[3])
    rel = p.get("related")
    rel_name = kb.pretty(rel["name"]) if rel else ""
    display_title = r.get("display_override") or kb.pretty(r["allergen"])
    head = (f'<div class="name">{esc(display_title)}</div><div class="src">Found in: {src}</div>'
            f'{tags_html(r)}')
    extra_notes = []
    if info.get("note"):
        extra_notes.append(f'<div class="plain" style="margin-top:6px;font-size:12px;color:#3D4B5E;">{esc(info["note"])}</div>')
    if info.get("brand_line"):
        extra_notes.append(
            '<div class="plain" style="margin-top:6px;font-size:12px;color:#3D4B5E;">'
            'Matched inside a brand or manufacturer line. Check the ingredient list to confirm.</div>'
        )
    if p.get("cross_disclaimer"):
        extra_notes.append(f'<div class="plain" style="margin-top:6px;font-size:12px;color:#3D4B5E;">{esc(p["cross_disclaimer"])}</div>')
    notes_html = "".join(extra_notes)
    if mode == "unrelated":
        p_react_pct = round(100 * (p.get("p_react") or 0))
        if p.get("weak_link_text"):
            rel_txt = esc(p["weak_link_text"])
        elif p.get("no_known_cross_note"):
            rel_txt = esc(p["no_known_cross_note"])
        else:
            rel_txt = f"No meaningful link to the allergies you listed. Chance you react: about {p_react_pct}%."
        body = f'<div class="plain">{rel_txt}</div>{notes_html}'
    elif mode == "profile_match_only":
        unrated_txt = " (unrated, default 2)" if p.get("unrated") else ""
        facts = f'<div class="fact"><div class="v">{int(lvl)}</div><div class="k">Your rating{unrated_txt}</div></div>'
        pmo_note = esc(p.get("note") or "Matched your listed allergen. Severity uses your own rating (no model estimate).")
        body = (f'<div class="est">{strip_html(lvl)}<div class="lbl">Your rating: {lvl}</div></div>'
                f'<div class="facts">{facts}</div>'
                f'<div class="plain" style="margin-top:6px;font-size:12px;color:#3D4B5E;">{pmo_note}</div>'
                f'{gd.action_block_html(lvl)}{notes_html}')
    else:
        label = {"profile": f"Model estimate, level {lvl}", "cross": f"If you react: level {lvl}",
                 "general": f"If you were allergic: level {lvl}"}[mode]
        facts = ""
        if mode == "profile":
            if p.get("rating") is not None:
                facts = f'<div class="fact"><div class="v">{int(p["rating"])}</div><div class="k">You rated</div></div>'
            else:
                facts = '<div class="fact"><div class="v">–</div><div class="k">You rated: not set</div></div>'
        elif mode == "cross":
            facts = (f'<div class="fact"><div class="v">{round(100 * (p.get("p_react") or 0))}%</div>'
                     f'<div class="k">chance you also react</div></div>')
            if rel and rel.get("rating") is not None:
                facts += (f'<div class="fact"><div class="v">{int(rel["rating"])}</div>'
                          f'<div class="k">your {esc(rel_name)} rating</div></div>')
        body = (f'<div class="est">{strip_html(lvl)}<div class="lbl">{label}</div></div>'
                f'<div class="facts">{facts}</div>{gd.action_block_html(lvl)}{notes_html}')
    return h(f'<div class="card" style="--c:{color}">{head}{body}</div>')


def error_card_html(allergen: str, err_msg: str) -> str:
    """A-M3: Isolated per-allergen error card so other allergen & custom cards always render."""
    return h(
        f'<div class="card" style="--c:#A8183A">'
        f'<div class="name">{esc(kb.pretty(allergen))}</div>'
        f'<div class="src">Could not estimate severity for this allergen</div>'
        f'<div class="plain" style="color:#78281F;">{esc(err_msg)}</div>'
        f'</div>'
    )


def detail_html(r):
    p = r["pred"]
    if not p.get("probabilities"):
        return ""
    pcts = p.get("probabilities_pct") or [round(pr * 100) for pr in p["probabilities"]]
    bars = "".join(
        f'<div class="b" style="--c:{RAMP.get(i + 1, INK)}"><i style="height:{max(4, round(pr * 70))}px"></i>'
        f'{pcts[i]}%<br>L{i + 1}</div>'
        for i, pr in enumerate(p["probabilities"])
    )
    mx = max([abs(d["impact"]) for d in p["drivers"]] + [0.01])
    drv = ""
    for d in p["drivers"]:
        w = round(abs(d["impact"]) / mx * 50)
        val_pct = min(100, w * 2)
        color = RAMP.get(3, "#A8183A") if d["impact"] > 0 else RAMP.get(1, "#8FD0B1")
        direction = "raises" if d["impact"] > 0 else "lowers"
        drv += (
            f'<div class="drv"><div>{esc(d["label"])}</div>'
            f'<div class="track" role="meter" aria-label="{esc(d["label"])} ({direction})" '
            f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{val_pct}">'
            f'<div class="fill" style="left:{50 if d["impact"] > 0 else 50 - w}%;width:{w}%;background:{color}"></div></div>'
            f'<div>{direction}</div></div>'
        )
    return h(f'<div><div style="font-weight:700;margin-bottom:2px">Chance of each level</div><div class="bars">{bars}</div>'
             f'<div style="font-weight:700;margin:14px 0 4px">What moves the estimate for level {p["severity_score"]}</div>{drv}</div>')


def custom_card_html(hit):
    lvl = hit["rating"]
    color = RAMP.get(lvl, RAMP[3])
    src = esc(hit["matched_phrase"])
    possible_tag = '<span class="tag warn">Possible match, check label</span>' if hit.get("is_possible") else ""
    head = (f'<div class="name">{esc(hit["name"])}</div>'
            f'<div class="src">Found in: {src}</div>'
            f'<div class="tags"><span class="tag profile">Your custom allergen</span>{possible_tag}</div>')
    facts = f'<div class="fact"><div class="v">{int(lvl)}</div><div class="k">Your rating</div></div>'
    body = (f'<div class="est">{strip_html(lvl)}<div class="lbl">Your rating: {lvl}</div></div>'
            f'<div class="facts">{facts}</div>'
            f'{gd.action_block_html(lvl)}'
            f'<div class="plain" style="margin-top:8px;font-size:12px;color:#3D4B5E;">'
            f'Not covered by the AllerScan model, so there is no estimate for related foods.</div>')
    return h(f'<div class="card" style="--c:{color}">{head}{body}</div>')


def verdict_html(rows, custom_hits=None, safe_verdict_allowed: bool = True, state_reason: str = ""):
    if custom_hits is None:
        custom_hits = []
    mine = [r for r in rows if r["pred"]["mode"] in ("profile", "profile_match_only")]
    cross = [r for r in rows if r["pred"]["mode"] == "cross"]
    general = [r for r in rows if r["pred"]["mode"] == "general"]
    names = lambda rs: esc(", ".join(kb.pretty(r["allergen"]) for r in rs))

    unverified_extra = ""
    if not safe_verdict_allowed:
        reason_txt = f" Reason: {esc(state_reason)}" if state_reason else ""
        unverified_extra = (
            f'<div class="verdict" style="--c:#E74C3C;margin-top:8px;">'
            f'<div class="big">Could Not Verify Full Label</div>'
            f'<div class="sub">Parts of this label could not be verified; other allergens may have been missed.{reason_txt} Check the physical pack.</div></div>'
        )

    total_mine = len(mine) + len(custom_hits)
    if total_mine > 0:
        c_lvls = [c["rating"] for c in custom_hits]
        m_lvls = [r["pred"]["severity_score"] for r in mine]
        lvl = max(m_lvls + c_lvls)

        all_mine_labels = [kb.pretty(r["allergen"]) for r in mine] + [c["name"] for c in custom_hits]
        # B-L2: Proper English plural ("1 of your allergens", "2 of your allergens", "5 of your allergens")
        big = f"Contains {total_mine} of your allergens"
        # A-C4: For custom-only matches, use "Your rating: N" rather than "Highest estimated reaction"
        if not mine and custom_hits:
            sub = f"{esc(', '.join(all_mine_labels))}. Your rating: {lvl} ({SCALE[lvl][0].lower()})."
        else:
            sub = f"{esc(', '.join(all_mine_labels))}. Highest estimated reaction: level {lvl}, {SCALE[lvl][0].lower()}."
        if cross:
            sub += f" Possible cross-reaction: {names(cross)}."
        color = RAMP.get(lvl, RAMP[3])
        return h(f'<div class="verdict" style="--c:{color}"><div class="big">{big}</div><div class="sub">{sub}</div></div>{unverified_extra}')
    elif cross:
        top = max(cross, key=lambda r: r["pred"]["p_react"])
        big = "None of your allergens, but a possible cross-reaction"
        sub = (f"{names(cross)} is related to something you listed. Highest chance you react: "
               f"{round(100 * top['pred']['p_react'])}%.")
        color = RAMP.get(max(r["pred"]["severity_score"] for r in cross), RAMP[3])
        return h(f'<div class="verdict" style="--c:{color}"><div class="big">{big}</div><div class="sub">{sub}</div></div>{unverified_extra}')
    elif general:
        big = f"{len(general)} common {'allergen' if len(general) == 1 else 'allergens'} detected"
        sub = "You have not listed any allergens, so these are general estimates. Add yours in the sidebar for a personal result."
        color = NEUTRAL
        return h(f'<div class="verdict" style="--c:{color}"><div class="big">{big}</div><div class="sub">{sub}</div></div>{unverified_extra}')
    elif not safe_verdict_allowed:
        reason_txt = f" ({esc(state_reason)})" if state_reason else ""
        big = "Could Not Verify Label Ingredients"
        sub = f"Parts of this label could not be verified; do not assume it is safe{reason_txt}. Check the physical pack."
        color = "#E74C3C"
        return h(f'<div class="verdict" style="--c:{color}"><div class="big">{big}</div><div class="sub">{sub}</div></div>')
    else:
        big = "None of your allergens found"
        sub = "The allergens detected have no meaningful link to the ones you listed."
        color = "#8FD0B1"
        return h(f'<div class="verdict" style="--c:{color}"><div class="big">{big}</div><div class="sub">{sub}</div></div>')



def _reconstruct_multi_res(d: dict) -> Optional[MultilingualAnalysisResult]:
    """Reconstruct a MultilingualAnalysisResult from scanner's serialized dict."""
    if not isinstance(d, dict) or not d.get("verification_state"):
        return None
    try:
        vstate = VerificationState(d["verification_state"])
    except Exception:
        vstate = VerificationState.COULD_NOT_VERIFY
    allergens = {}
    for k, v in (d.get("allergens") or {}).items():
        if isinstance(v, FusedAllergenHit):
            allergens[k] = v
        elif isinstance(v, dict):
            allergens[k] = FusedAllergenHit(
                canonical_key=v.get("canonical_key", k),
                display_name=v.get("display_name", kb.pretty(k)),
                provenance=v.get("provenance", "glossary"),
                confidence=v.get("confidence", "medium"),
                kind=v.get("kind", "direct"),
                original_matched_term=v.get("original_matched_term"),
                translated_matched_term=v.get("translated_matched_term"),
                source_language=v.get("source_language", "en"),
                is_reviewed=bool(v.get("is_reviewed", False)),
                evidence_notes=list(v.get("evidence_notes") or []),
                uncertain=bool(v.get("uncertain", False)),
            )
    return MultilingualAnalysisResult(
        original_text=d.get("original_text", ""),
        normalized_original_text=d.get("normalized_original_text", ""),
        selected_language=d.get("selected_language"),
        detected_language=d.get("detected_language", "unknown"),
        language_confidence=float(d.get("language_confidence", 0.0)),
        verification_state=vstate,
        state_reason=d.get("state_reason", ""),
        safe_verdict_allowed=bool(d.get("safe_verdict_allowed", False)),
        translated_text=d.get("translated_text", ""),
        translation_engine=d.get("translation_engine", "GlossaryTranslationEngine (Offline)"),
        allergens=allergens,
        additives=list(d.get("additives") or []),
        possible_allergens=list(d.get("possible_allergens") or []),
        spelling_corrections=list(d.get("spelling_corrections") or []),
        notes=list(d.get("notes") or []),
        recognition_score=float(d.get("recognition_score", 0.0)),
    )


def render_results(src: str, text: str, lang_code: str = "auto"):
    """Result block for ONE source. Reads only that source's state."""
    S = _state(src)
    if not (S["checked"] and text.strip()):
        return
    st.markdown('<h2 class="section-title">Result</h2>', unsafe_allow_html=True)

    # A-M7: Key confirmed/ignored spelling sets to normalized text hash (clear if text changed)
    cur_text_hash = _norm_text_hash(text)
    if S.get("confirmed_hash") != cur_text_hash:
        S["confirmed"] = set()
        S["ignored"] = set()
        S["confirmed_hash"] = cur_text_hash

    selected_lang_code = lang_code
    script = detect_script(text)
    detected_iso, detected_conf = detect_language(text)

    # B-C3: Check if this Scan text matches the scanner's output or was edited after scanning
    using_scanner_state = False
    scanner_edited = False
    if src == SRC_SCAN and S.get("scan_text_hash"):
        if _norm_text_hash(text) == S["scan_text_hash"]:
            using_scanner_state = True
        else:
            scanner_edited = True
            for w in S.get("scan_warnings") or []:
                st.warning(w)
            st.info("Text was edited after scanning. Analysing the edited text as typed input.")

    is_foreign = (
        (script != "latin" and script != "unknown")
        or (selected_lang_code not in ("auto", "en"))
        or (detected_iso not in ("en", "unknown") and detected_conf >= 0.70)
    )

    multi_res: Optional[MultilingualAnalysisResult] = None
    parse_input_text = text
    spelling_res = None
    check_spelling = st.session_state.get("check_spelling", True)
    safe_verdict_allowed = True
    state_reason = ""
    verification_state = VerificationState.VERIFIED

    if is_foreign:
        # Step 8: Multi-route multilingual analysis
        user_add_sens = set(st.session_state.get("other_additives", {}).keys())
        user_has_asthma = (asthma_choice in ("Mild", "Moderate", "Severe"))

        reused_scan_multi = None
        if using_scanner_state and S.get("scan_multilingual"):
            reused_scan_multi = _reconstruct_multi_res(S["scan_multilingual"])

        if reused_scan_multi is not None:
            multi_res = reused_scan_multi
        else:
            scan_conf = S.get("scan_ocr_confidence") if using_scanner_state else None
            scan_read = S.get("scan_readability") if using_scanner_state else None
            _memo_key = (
                text, selected_lang_code, frozenset(user_add_sens), user_has_asthma,
                check_spelling, scan_conf, scan_read, tuple(S.get("tags") or ()),
            )
            _memo = S.get("multi_memo")
            if _memo and _memo[0] == _memo_key:
                multi_res = _memo[1]
            else:
                multi_res = analyze_multilingual_label(
                    text,
                    selected_language=selected_lang_code if selected_lang_code != "auto" else None,
                    ocr_confidence=scan_conf,
                    user_add_sens=user_add_sens,
                    user_has_asthma=user_has_asthma,
                    source="photo" if using_scanner_state else "typed",
                    readability=scan_read,
                    spelling_enabled=check_spelling,
                    structured_tags=list(S.get("tags") or []),
                )
                S["multi_memo"] = (_memo_key, multi_res)

        # B-C3: Scanner refusal / non-VERIFIED state must never be upgraded to VERIFIED
        if using_scanner_state and S.get("scan_verification_state"):
            scan_vstate = S["scan_verification_state"]
            if scan_vstate == VerificationState.COULD_NOT_VERIFY.value or S.get("scan_safe_verdict_allowed") is False:
                multi_res.verification_state = VerificationState.COULD_NOT_VERIFY
                multi_res.safe_verdict_allowed = False
                if S.get("scan_state_reason"):
                    multi_res.state_reason = S["scan_state_reason"]
            elif scan_vstate == VerificationState.PARTLY_VERIFIED.value and multi_res.verification_state == VerificationState.VERIFIED:
                multi_res.verification_state = VerificationState.PARTLY_VERIFIED
                if S.get("scan_state_reason"):
                    multi_res.state_reason = S["scan_state_reason"]

        verification_state = multi_res.verification_state
        safe_verdict_allowed = multi_res.safe_verdict_allowed
        state_reason = multi_res.state_reason

        lang_display_names = {v: k for k, v in LANGUAGE_OPTIONS.items()}
        shown_lang = multi_res.detected_language if multi_res.detected_language != "unknown" else (multi_res.selected_language or "unknown")
        det_name = lang_display_names.get(shown_lang, shown_lang.upper())
        conf_word = "high" if multi_res.language_confidence >= 0.85 else ("medium" if multi_res.language_confidence >= 0.65 else "low")
        st.caption(f"Detected: **{det_name}** ({conf_word}, {int(round(multi_res.language_confidence * 100))}%)")
        if getattr(multi_res, "ambiguous_language", False):
            st.info("Not sure which language this is. Pick one for a better check.")

        # Render Verification State Banner (Step 8.5)
        if multi_res.verification_state == VerificationState.COULD_NOT_VERIFY:
            st.markdown(
                f'<div style="background-color: #FDEDEC; border-left: 5px solid #E74C3C; color: #78281F; '
                f'padding: 14px 18px; border-radius: 8px; margin: 12px 0;">'
                f'<h4 style="margin:0 0 6px 0; color:#922B21;">{svg_icon("warning", 20)}Could Not Verify Label Ingredients</h4>'
                f'<p style="margin:0 0 6px 0;"><strong>Reason:</strong> {esc(multi_res.state_reason)}</p>'
                f'<p style="margin:0; font-size:13px;"><strong>AllerScan Safety Guarantee:</strong> Recognition or translation '
                f'confidence is insufficient to verify safety. <em>No safe verdict is permitted.</em> Please retake a clear photo, '
                f'select the label language manually from the dropdown, or enter ingredients manually.</p></div>',
                unsafe_allow_html=True
            )
        elif multi_res.verification_state == VerificationState.PARTLY_VERIFIED:
            st.markdown(
                f'<div style="background-color: #FEF9E7; border-left: 5px solid #F39C12; color: #7D6608; '
                f'padding: 12px 16px; border-radius: 8px; margin: 12px 0;">'
                f'<strong>{svg_icon("info")}Partially Verified:</strong> {esc(multi_res.state_reason)} Some ingredients could not be verified across '
                f'both routes. Please compare with the physical packaging.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div style="background-color: #EAFAF1; border-left: 5px solid #2ECC71; color: #145A32; '
                f'padding: 10px 14px; border-radius: 6px; margin: 10px 0; font-size: 13px;">'
                f'{svg_icon("check_circle")}<strong>Verified Multilingual Detection:</strong> Identified as <strong>{esc(det_name)}</strong> '
                f'({int(multi_res.language_confidence * 100)}% confidence). Cross-referenced via Route A (Multilingual Glossary) '
                f'and Route B ({esc(multi_res.translation_engine)}).</div>',
                unsafe_allow_html=True
            )

        # Side-by-side Layout (B-L1: single merged style attribute for RTL and LTR)
        c_orig, c_trans = st.columns(2, gap="medium")
        with c_orig:
            st.markdown(f"**Original Text ({md_escape(det_name)}):**")
            dir_attr = ' dir="rtl"' if script == "arabic" else ""
            align_css = "text-align: right; " if script == "arabic" else ""
            st.markdown(
                f'<div{dir_attr} style="{align_css}background:#F8F9FA; border:1px solid #D5DBE2; border-radius:6px; '
                f'padding:10px 14px; min-height:80px; font-size:14px; font-family: sans-serif;">{esc(multi_res.original_text)}</div>',
                unsafe_allow_html=True
            )
        with c_trans:
            st.markdown(f"**English Translation ({md_escape(multi_res.translation_engine)}):**")
            st.markdown(
                f'<div style="background:#F8F9FA; border:1px solid #D5DBE2; border-radius:6px; '
                f'padding:10px 14px; min-height:80px; font-size:14px; font-family: sans-serif;">{esc(multi_res.translated_text or "No translation available.")}</div>',
                unsafe_allow_html=True
            )

        st.caption(":material/warning: **Notice:** Translated labels can contain mistakes. Always compare with the physical pack.")

        parse_input_text = multi_res.translated_text or ""
        found = {}
        for can_k, hit in multi_res.allergens.items():
            src_desc = hit.original_matched_term or hit.display_name
            if hit.translated_matched_term and hit.translated_matched_term != hit.original_matched_term:
                src_desc += f" (translated: {hit.translated_matched_term})"
            found[can_k] = {
                "sources": [src_desc],
                "confidence": hit.confidence,
                "kind": hit.kind,
                # C-H8: Foreign traces & derived hits pass is_hidden_allergen=True (not hardcoded False)
                "hidden": (hit.kind != "direct"),
                "provenance": hit.provenance,
                "multilingual_hit": hit,
            }

        # C-H8: Match custom allergens on BOTH original foreign text and translated text, deduped by key
        custom_hits_map = {}
        for _ch in tr.match_custom_allergens(custom_allergens, multi_res.original_text):
            custom_hits_map[_ch["key"]] = _ch
        for _ch in tr.match_custom_allergens(custom_allergens, parse_input_text):
            custom_hits_map.setdefault(_ch["key"], _ch)
        custom_hits = list(custom_hits_map.values())
        detected_additives = multi_res.additives

    else:
        # Standard English Pipeline
        if check_spelling:
            spelling_res = sc.correct_text(text, mode="typed")
            parse_input_text = spelling_res.corrected_text

            if spelling_res.corrections:
                # C-L1: Proper HTML <strong>/<em> inside raw HTML <div> (zero raw Markdown **)
                fixes_summary = ", ".join(
                    f"<strong>{esc(c.original)}</strong> &rarr; <strong>{esc(c.corrected)}</strong>"
                    for c in spelling_res.corrections[:5]
                )
                if len(spelling_res.corrections) > 5:
                    fixes_summary += f" <em>(+{len(spelling_res.corrections) - 5} more)</em>"

                st.markdown(
                    f'<div style="background-color: #E8F4FD; border-left: 4px solid #2B78C5; color: #1B2A41; '
                    f'padding: 10px 14px; border-radius: 6px; margin-bottom: 12px; font-size: 14px;">'
                    f'{svg_icon("spellcheck")}<strong>Spelling fixed:</strong> {fixes_summary}</div>',
                    unsafe_allow_html=True
                )

                with st.expander(":material/spellcheck: View all spelling corrections & diagnostics"):
                    st.markdown("**Applied Corrections:**")
                    for c in spelling_res.corrections:
                        st.write(f"- `{c.original}` &rarr; **`{c.corrected}`** ({c.kind}, confidence {int(c.confidence*100)}%)")
                    if spelling_res.protected_tokens:
                        st.markdown("**Protected Tokens (never altered into allergens):**")
                        st.write(", ".join(f"`{t}`" for t in sorted(set(spelling_res.protected_tokens))))

        found = parse_label(parse_input_text)
        custom_hits = tr.match_custom_allergens(custom_allergens, parse_input_text)

        user_add_sens = set(st.session_state.get("other_additives", {}).keys())
        user_has_asthma = (asthma_choice in ("Mild", "Moderate", "Severe"))
        current_tags = list(S.get("tags") or st.session_state.get("current_additive_tags") or [])
        add_source = "photo" if using_scanner_state else "typed"
        detected_additives = ad.detect_additives(
            text,
            structured_tags=current_tags,
            user_sensitivities=user_add_sens,
            user_has_asthma=user_has_asthma,
            source=add_source,
        )
        if check_spelling and parse_input_text != text:
            additives_from_corrected = ad.detect_additives(
                parse_input_text,
                structured_tags=current_tags,
                user_sensitivities=user_add_sens,
                user_has_asthma=user_has_asthma,
                source=add_source,
            )
            existing_ids = {m.additive_id for m in detected_additives}
            for m in additives_from_corrected:
                if m.additive_id not in existing_ids:
                    detected_additives.append(m)
                    existing_ids.add(m.additive_id)

        # C-C2 & B-C3: Always run vocabulary-backed verification gate on English & unknown-script inputs
        ev_en = assess_evidence(parse_input_text, "en", source="photo" if using_scanner_state else "typed")
        if using_scanner_state and (
            S.get("scan_verification_state") == VerificationState.COULD_NOT_VERIFY.value
            or S.get("scan_safe_verdict_allowed") is False
        ):
            verification_state = VerificationState.COULD_NOT_VERIFY
            safe_verdict_allowed = False
            state_reason = S.get("scan_state_reason") or "Image recognition confidence was too low."
        elif ev_en.unsupported_language:
            verification_state = VerificationState.COULD_NOT_VERIFY
            safe_verdict_allowed = False
            state_reason = f"{ev_en.unsupported_language} is not supported yet."
        elif ev_en.letter_count < DEFAULT_VERIFY_CONFIG.min_letters and not ev_en.is_single_exact_known and not detected_additives:
            verification_state = VerificationState.COULD_NOT_VERIFY
            safe_verdict_allowed = False
            state_reason = "Text contains insufficient readable words or characters."
        elif (
            ev_en.recognition_score < DEFAULT_VERIFY_CONFIG.min_recognition_score
            or (len(ev_en.recognised_tokens) < DEFAULT_VERIFY_CONFIG.min_recognised_tokens
                and not ev_en.is_single_exact_known
                and not found
                and not detected_additives)
        ):
            verification_state = VerificationState.COULD_NOT_VERIFY
            safe_verdict_allowed = False
            state_reason = (
                f"Not enough recognised ingredient words to verify "
                f"({int(round(ev_en.recognition_score * 100))}% recognised)."
            )

        if not safe_verdict_allowed:
            st.markdown(
                f'<div style="background-color: #FDEDEC; border-left: 5px solid #E74C3C; color: #78281F; '
                f'padding: 14px 18px; border-radius: 8px; margin: 12px 0;">'
                f'<h4 style="margin:0 0 6px 0; color:#922B21;">{svg_icon("warning", 20)}Could Not Verify Label Ingredients</h4>'
                f'<p style="margin:0 0 6px 0;"><strong>Reason:</strong> {esc(state_reason)}</p>'
                f'<p style="margin:0; font-size:13px;"><strong>AllerScan Safety Guarantee:</strong> Text could not be verified '
                f'as readable ingredients. <em>No safe verdict is permitted.</em> Check the physical packaging.</p></div>',
                unsafe_allow_html=True
            )

    # Session state for user decisions on possible items (keyed to current text hash, A-M7)
    confirmed, ignored = S["confirmed"], S["ignored"]

    # Add any user-confirmed allergens into found
    for can_k in confirmed:
        if can_k not in found:
            found[can_k] = {
                "sources": ["User-confirmed spelling"],
                "confidence": "high",
                "kind": "direct",
                "hidden": False,
            }

    # C-L2: NEVER let `ignored` pop a directly parsed allergen out of `found`.
    # `ignored` suppresses ONLY unconfirmed possible_allergens prompts below.

    # B-M17 & C-L2: Render possible allergens from BOTH English spelling_res AND foreign multi_res,
    # deduplicated by canonical_key so repeated typos (e.g. "cashw, cashw") show ONE prompt.
    raw_possibles = []
    if spelling_res and spelling_res.possible_allergens:
        raw_possibles.extend(spelling_res.possible_allergens)
    if multi_res and multi_res.possible_allergens:
        raw_possibles.extend(multi_res.possible_allergens)

    unhandled_possibles = []
    seen_poss_keys = set()
    for p in raw_possibles:
        if isinstance(p, dict):
            p_key = p.get("canonical_key")
            p_tok = p.get("original_token", "")
            p_conf = float(p.get("confidence", 0.75))
        else:
            p_key = getattr(p, "canonical_key", None)
            p_tok = getattr(p, "original_token", "")
            p_conf = float(getattr(p, "confidence", 0.75))
        if (
            not p_key
            or p_key in seen_poss_keys
            or p_key in confirmed
            or p_key in ignored
            or p_key in found
        ):
            continue
        seen_poss_keys.add(p_key)
        unhandled_possibles.append({"canonical_key": p_key, "original_token": p_tok, "confidence": p_conf})

    if unhandled_possibles:
        st.markdown(
            '<div style="background-color: #FFF9E6; border-left: 4px solid #E0A800; color: #1B2A41; '
            'padding: 12px 16px; border-radius: 6px; margin: 12px 0; font-size: 14px;">'
            f'{svg_icon("warning")}<strong>Possible allergen (spelling unclear):</strong> The text contains word(s) that may be allergens. '
            'Please verify each below (never confirmed without your explicit choice):</div>',
            unsafe_allow_html=True
        )
        for idx, p in enumerate(unhandled_possibles):
            p_key = p["canonical_key"]
            p_tok = p["original_token"]
            p_conf = p["confidence"]
            c_lbl, c_y, c_no = st.columns([4, 1.2, 1])
            with c_lbl:
                st.markdown(f"Did you mean **{kb.pretty(p_key)}** for `{md_escape(p_tok)}`? *(spelling unclear, {int(p_conf*100)}% match)*")
            with c_y:
                if st.button(f"Yes, it is {kb.pretty(p_key)}", key=f"btn_yes_poss_{src}_{idx}_{p_key}"):
                    confirmed.add(p_key)
                    st.rerun()
            with c_no:
                if st.button("No, ignore", key=f"btn_no_poss_{src}_{idx}_{p_key}"):
                    ignored.add(p_key)
                    st.rerun()

    show_notes = st.session_state.get("show_additive_notes", True)
    show_weak = st.session_state.get("show_weak_additives", False)
    displayable_additives = [
        m for m in detected_additives
        if (m.tier < 3 or show_weak or m.is_user_listed)
    ] if show_notes else []

    # Filter Decision 3 (palm_oil only if user listed it) & only_if_in_profile hits (cocoa butter)
    filtered_found = {}
    for _ak, _ainfo in found.items():
        if _ak == "palm_oil" and "palm_oil" not in profile:
            continue
        if _ainfo.get("only_if_in_profile") and _ak not in profile:
            continue
        filtered_found[_ak] = _ainfo
    found = filtered_found

    if not found and not custom_hits:
        if not safe_verdict_allowed:
            reason_line = f" Reason: {esc(state_reason)}" if state_reason else ""
            st.markdown(h(f'<div class="verdict" style="--c:#E74C3C"><div class="big">Could Not Verify Label Ingredients</div>'
                          f'<div class="sub">Parts of this label could not be verified; do not assume it is safe.{reason_line} Check physical packaging.</div></div>'), unsafe_allow_html=True)
        elif displayable_additives:
            sub_msg = "No common allergens detected. See the additive note below."
            st.markdown(h(f'<div class="verdict" style="--c:#8FD0B1"><div class="big">No common allergens detected</div>'
                          f'<div class="sub">{sub_msg}</div></div>'), unsafe_allow_html=True)
        else:
            if profile or custom_allergens:
                sub_msg = "Nothing in this text matched your allergen list. Check the printed allergy advice on the pack."
            else:
                sub_msg = "Nothing in this text matched the allergen list. Check the printed allergy advice on the pack."
            st.markdown(h(f'<div class="verdict" style="--c:#8FD0B1"><div class="big">No common allergens detected</div>'
                          f'<div class="sub">{sub_msg}</div></div>'), unsafe_allow_html=True)
        if displayable_additives:
            calm_line = ad.format_additive_line(displayable_additives, show_weak=show_weak)
            st.markdown(
                f'<div class="additive-note"><span class="icon">&#9432;</span><span>{esc(calm_line)}</span></div>',
                unsafe_allow_html=True
            )
            with st.expander(":material/info: View additive details & evidence"):
                for m in displayable_additives:
                    st.markdown(ad.render_additive_card_html(m), unsafe_allow_html=True)
    else:
        # A-M3: Per-allergen try/except so one bad prediction renders an isolated error card
        # and NEVER blanks out other allergens (e.g. peanut) or custom allergen cards.
        rows, error_cards = [], []
        seen_model_warnings = []
        for allergen, info in found.items():
            try:
                pred = predict_severity({
                    "age": age, "sex": SEX, "asthma_flag": asthma_val, "eczema_flag": int(eczema),
                    "family_history_flag": int(family), "known_allergens": profile,
                    "detected_allergen": allergen, "is_hidden_allergen": info.get("hidden", False),
                })
            except Exception as exc:                                    # noqa: BLE001
                pred = {"error": f"Prediction failed: {exc}"}
            if "error" in pred:
                error_cards.append({
                    "html": error_card_html(allergen, str(pred["error"])),
                    "detail": None,
                    "title": None,
                })
                continue
            for mw in pred.get("warnings") or []:
                if mw not in seen_model_warnings:
                    seen_model_warnings.append(mw)
            rows.append({
                "allergen": allergen,
                "info": info,
                "pred": pred,
                "provenance": info.get("provenance"),
                "multilingual_hit": info.get("multilingual_hit"),
            })

        for mw in seen_model_warnings:
            st.warning(md_escape(mw))

        order = {"profile": 0, "profile_match_only": 0, "cross": 1, "general": 2, "unrelated": 3}
        rows.sort(key=lambda r: (order.get(r["pred"]["mode"], 4),
                                 -(r["pred"]["p_react"] or 0) if r["pred"]["mode"] == "cross" else 0,
                                 -r["pred"]["severity_score"]))
        # B-C1: In general (no-profile) mode, collapse cards sharing the same via_group into ONE card
        if not profile:
            collapsed_rows = []
            seen_groups = set()
            for r in rows:
                vg = r["info"].get("via_group")
                if vg:
                    if vg in seen_groups:
                        continue
                    seen_groups.add(vg)
                    r = dict(r)
                    r["display_override"] = kb.UMBRELLA_DISPLAY_NAMES.get(vg, f"{vg.replace('_', ' ').title()} (any species)")
                collapsed_rows.append(r)
            rows = collapsed_rows

        # A-C4: Show top red Level 3 emergency action banner whenever any displayed card has level 3
        has_level_3 = any(
            r["pred"]["severity_score"] == 3 and r["pred"]["mode"] != "unrelated"
            for r in rows
        ) or any(c["rating"] == 3 for c in custom_hits)
        if has_level_3:
            st.markdown(gd.level3_banner_html(), unsafe_allow_html=True)

        if rows or custom_hits:
            st.markdown(
                verdict_html(
                    rows,
                    custom_hits=custom_hits,
                    safe_verdict_allowed=safe_verdict_allowed,
                    state_reason=state_reason,
                ),
                unsafe_allow_html=True,
            )

        if displayable_additives:
            calm_line = ad.format_additive_line(displayable_additives, show_weak=show_weak)
            st.markdown(
                f'<div class="additive-note"><span class="icon">&#9432;</span><span>{esc(calm_line)}</span></div>',
                unsafe_allow_html=True
            )
            with st.expander(":material/info: View additive details & evidence"):
                for m in displayable_additives:
                    st.markdown(ad.render_additive_card_html(m), unsafe_allow_html=True)

        # A-C4: Asthma banner triggers ONLY for Moderate/Severe asthma + real level-3 row (never general/unrelated)
        if gd.should_show_asthma_banner(asthma_choice, rows, custom_hits):
            st.markdown(gd.asthma_banner_html(), unsafe_allow_html=True)

        all_cards = []
        for chit in custom_hits:
            all_cards.append({
                "html": custom_card_html(chit),
                "detail": None,
                "title": None,
            })
        for r in rows:
            detail = detail_html(r) if r["pred"]["mode"] not in ("unrelated", "profile_match_only") and r["pred"].get("probabilities") else None
            title = f"Why level {r['pred']['severity_score']} for {r.get('display_override') or kb.pretty(r['allergen'])}" if detail else None
            all_cards.append({
                "html": card_html(r),
                "detail": detail,
                "title": title,
            })
        all_cards.extend(error_cards)

        for i in range(0, len(all_cards), 2):
            cols = st.columns(2, gap="medium")
            for col, card in zip(cols, all_cards[i:i + 2]):
                with col:
                    st.markdown(card["html"], unsafe_allow_html=True)
                    if card["detail"]:
                        with st.expander(card["title"]):
                            st.markdown(card["detail"], unsafe_allow_html=True)



# ------------------------------------------------------------------
# input: general food / product search / photo scan (one workspace per tab)
# ------------------------------------------------------------------
def _pick_hit(src: str):
    S = _state(src)
    i = st.session_state.get(f"hit_pick_{src}")
    if i is not None and 0 <= i < len(S["hits"]):
        hit = S["hits"][i]
        S["loaded_lang"] = hit.get("lang", "auto")
        _load_text(src, hit["text"], hit.get("additives_tags", []))


def _store_scan_verification(S: dict, res: dict, ing_text: str):
    """Store scanner verification state so render_results preserves scanner refusals (B-C3)."""
    S["scan_text_hash"] = _norm_text_hash(ing_text)
    S["scan_warnings"] = list(res.get("warnings") or [])
    S["scan_multilingual"] = res.get("multilingual")
    S["scan_ocr_confidence"] = res.get("ocr_confidence")
    S["scan_readability"] = res.get("readability_score")

    vstate = res.get("verification_state")
    safe_ok = res.get("safe_verdict_allowed")
    reason = res.get("state_reason") or ""

    # Also detect low-confidence refusal from warnings if a mocked/partial scanner result omitted fields
    if vstate is None or safe_ok is None:
        for w in S["scan_warnings"]:
            wl = str(w).lower()
            if "could not verify" in wl or "confidence too low" in wl or "unreliable reading" in wl:
                vstate = VerificationState.COULD_NOT_VERIFY.value
                safe_ok = False
                if not reason:
                    reason = str(w)
                break
    S["scan_verification_state"] = vstate
    S["scan_safe_verdict_allowed"] = safe_ok
    S["scan_state_reason"] = reason


def _apply_scan_result(res: dict):
    """Show what the scanner found and copy the right text into the Scan tab's ingredient box (B-H1, B-H3, B-M19, B-L3, A-M15)."""
    S = _state(SRC_SCAN)
    # B-M19: Always clear stale product hits & dropdown on EVERY new scan result
    S["hits"] = []
    st.session_state.pop(f"hit_pick_{SRC_SCAN}", None)
    st.session_state.pop(f"show_all_hits_{SRC_SCAN}", None)

    for w in res.get("warnings", []):
        st.warning(md_escape(w))
    if not res.get("success"):
        st.error(md_escape(res.get("error", "Could not read text from this image.")))
        return
    if res.get("mode") in ("ingredient_list", "merged"):
        ing_text = build_ingredient_text(res)
        if not ing_text:
            st.warning("Text was detected, but no ingredient list could be isolated. Open the scanner details below.")
            return
        S["hits"] = list(res.get("matched_products") or [])
        merged_tags: list = []
        for mp in S["hits"]:
            for t in (mp.get("additives_tags") or []):
                if t not in merged_tags:
                    merged_tags.append(t)
        _load_text(SRC_SCAN, ing_text, merged_tags)
        _store_scan_verification(S, res, ing_text)
        notes = res.get("pipeline_notes") or []
        label_kind = "merged photos" if res.get("mode") == "merged" else "ingredient list"
        st.success(f"Read the {label_kind} ({res.get('boxes_count', 0)} text blocks)"
                   + (f" - {md_escape('; '.join(notes))}" if notes else "") + ". Please compare it with the pack before relying on it.")
        if res.get("low_confidence_words"):
            st.info("Words the scanner was unsure about: " + md_escape(", ".join(res["low_confidence_words"])))
        return
    matches = res.get("matched_products", [])
    S["hits"] = matches
    if matches:
        m = matches[0]
        if res.get("auto_load_product", res.get("match_source") == "barcode"):
            st.session_state[f"hit_pick_{SRC_SCAN}"] = 0
            combined_text = build_ingredient_text(res) or str(m.get("text") or "")
            _load_text(SRC_SCAN, combined_text, m.get("additives_tags", []))
            _store_scan_verification(S, res, combined_text)
            safe_name = md_escape(m.get("name", "Product"))
            safe_brand = md_escape(m.get("brand", ""))
            if res.get("match_source") == "barcode":
                st.success(f"Barcode {md_escape(res.get('best_query', ''))} matched **{safe_name}** ({safe_brand}) on Open Food Facts.")
            else:
                st.success(f"Front of pack matched **{safe_name}** ({safe_brand}), match score {md_escape(m.get('match_score', '?'))}.")
                st.warning("This match comes from the product name, not a barcode. Check that it is your exact product "
                           "(pick another one in the list below, or scan the ingredient list on the back).")
        else:
            st.info(f"Found {len(matches)} possible product match(es) by name (top score: {md_escape(m.get('match_score', '?'))}). "
                    "Pick your exact product below, or scan the ingredient list on the back.")
    else:
        cands = res.get("product_candidates", [])
        cand_str = ", ".join(f"'{md_escape(c)}'" for c in cands) if cands else "nothing readable"
        st.info(f"Front-of-pack text read: {cand_str}. No matching product was found. "
                "Scan the ingredient list on the back of the pack, or use the Search tab.")


def matching_products(src: str):
    S = _state(src)
    hits = S["hits"]
    if hits:
        show_all_key = f"show_all_hits_{src}"
        show_all = bool(st.session_state.get(show_all_key, False))
        visible = hits if show_all else hits[:8]

        def _fmt_hit(i: int) -> str:
            h = visible[i]
            parts = [h["name"]]
            if h.get("brand"):
                parts.append(f"({h['brand']})")
            meta = []
            if h.get("lang") and h["lang"] != "auto":
                meta.append(h["lang"].upper())
            if h.get("countries"):
                meta.append(h["countries"])
            if meta:
                parts.append(f"[{' / '.join(meta)}]")
            return " ".join(parts)

        c_sel, c_load = st.columns([4, 1], gap="small")
        with c_sel:
            st.selectbox("Matching products", list(range(len(visible))), key=f"hit_pick_{src}",
                         on_change=_pick_hit, args=(src,), format_func=_fmt_hit)
        with c_load:
            st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
            if st.button("Load product", key=f"btn_load_hit_{src}", use_container_width=True):
                _pick_hit(src)
        if len(hits) > 8 and not show_all:
            if st.button(f"Show more ({len(hits) - 8} more products)", key=f"btn_more_hits_{src}"):
                st.session_state[show_all_key] = True
                st.rerun()
        st.caption("English & most scanned matches first. Confirm the product and language, then click Load product.")


def ingredients_and_results(src: str):
    """Ingredient box, Check button and result, all bound to this source only."""
    S = _state(src)
    text = st.text_area(
        "Ingredients",
        key=_text_key(src),
        height=150,
        on_change=_on_text_edit,
        args=(src,),
        placeholder="Wheat flour, skimmed milk powder, soy lecithin, almonds. May contain traces of peanuts.",
    )
    if not text.strip():
        st.caption("Type or paste ingredients, then press Check.")
    if st.button("Check this label", type="primary", key=f"btn_check_{src}"):
        S["checked"] = True
        S["multi_memo"] = None
    # Global sidebar Label language picker applies across Food, Search, and Scan tabs (9.10, 12.5)
    lang = LANGUAGE_OPTIONS.get(st.session_state.get("label_lang_select", "Auto (Detect)"), "auto")
    if lang == "auto" and S.get("loaded_lang") in SUPPORTED_LANGUAGE_SET and S.get("loaded_lang") != "en":
        lang = S["loaded_lang"]
    render_results(src, text, lang)


st.markdown('<h2 class="section-title">Scan a photo, search a product, or paste a label</h2>', unsafe_allow_html=True)

tab_food, tab_search, tab_scan = st.tabs([
    ":material/restaurant: General Food / Dish (Internet Recipe)",
    ":material/search: Search Product Name (Open Food Facts)",
    ":material/photo_camera: Scan Photo (Label / Pack)",
])

# ---- tab 1: general food ------------------------------------------------------------
with tab_food:
    S_food = _state(SRC_FOOD)
    st.caption("Enter any general food or dish (e.g. **chicken biriyani**, **beef biriyani**, **chicken chow mein**, **granola bar**, **cream soup**, **pad thai**). AllerScan automatically fetches and parses typical ingredients from internet sources (Wikibooks Cookbook, TheMealDB, Wikipedia, Open Food Facts).")

    c_fq, c_fgo = st.columns([5, 1], gap="small")
    f_query = c_fq.text_input("General food or recipe name", key="food_q",
                              placeholder="Type a general food, e.g. chicken biriyani, beef biriyani, chow mein, granola bar, cream soup")
    c_fgo.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
    f_go = c_fgo.button("Search again", use_container_width=True, key="btn_fetch_food")
    fq = f_query.strip()
    if not fq and S_food["last_q"]:
        # B-H10: Clearing the query resets stale dish results
        reset_source_state(SRC_FOOD)
        S_food["last_q"] = ""
    elif fq and (f_go or fq != S_food["last_q"]):
        # B-H10: Reset stale state at the start of every dish search
        reset_source_state(SRC_FOOD)
        S_food["last_q"] = fq
        with st.spinner(f"Searching internet for '{fq}' ingredients..."):
            res = fetch_general_food_ingredients(fq)
            if res.get("success"):
                _load_text(SRC_FOOD, res["ingredients_text"], [])
                safe_fname = md_escape(res.get("food_name", fq))
                safe_src = md_escape(res.get("source", ""))
                if res.get("unverified_online"):
                    S_food["note"] = f"Online recipe (unverified) for **{safe_fname}** — *{safe_src}*"
                else:
                    S_food["note"] = f"Found typical ingredients for **{safe_fname}** from *{safe_src}*."
            else:
                S_food["error"] = md_escape(res.get("error", f"I couldn't find reliable ingredients for '{fq}'. Type the ingredients in the box."))

    if S_food["error"]:
        st.warning(S_food["error"])
    elif S_food["note"]:
        st.info(S_food["note"])

    ingredients_and_results(SRC_FOOD)

# ---- tab 2: product search ----------------------------------------------------------
with tab_search:
    S_search = _state(SRC_SEARCH)
    c_q, c_go = st.columns([5, 1], gap="small")
    query = c_q.text_input("Product name", key="product_q",
                           placeholder="Type a product name, e.g. Nutella, Maggi noodles, Oreo")
    c_go.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
    go = c_go.button("Search again", use_container_width=True, key="btn_search_product")
    q = query.strip()
    if not q and S_search["last_q"]:
        # B-H10: Clearing the product query resets stale results
        reset_source_state(SRC_SEARCH)
        S_search["last_q"] = ""
    elif q and (go or q != S_search["last_q"]):
        # B-H10: Reset stale state at the start of every product search
        reset_source_state(SRC_SEARCH)
        S_search["last_q"] = q
        with st.spinner("Searching Open Food Facts"):
            try:
                hits = search_products(q)
            except Exception as exc:                                    # noqa: BLE001
                hits, S_search["error"] = [], str(exc)
        S_search["hits"] = hits
        if hits:
            st.session_state[f"hit_pick_{SRC_SEARCH}"] = 0
            S_search["last_no_match_q"] = ""
        else:
            S_search["last_no_match_q"] = q

    if S_search["error"]:
        st.warning("Could not reach Open Food Facts. Check your internet connection, or paste the "
                   "ingredients below.")
    elif not S_search["hits"] and (S_search.get("last_no_match_q") or (q and q == S_search["last_q"])):
        failed_q = S_search.get("last_no_match_q") or q
        safe_fq = md_escape(failed_q)
        suggs = sc.suggest_name(failed_q, max_suggestions=2)
        if suggs:
            sug_names = ", ".join(f"**{md_escape(s['display_name'])}**" for s in suggs)
            st.info(f"No product with a readable English ingredient list found for '{safe_fq}'. Did you mean {sug_names}? "
                    "Try another name, or paste the ingredients below.")
        else:
            st.info(f"No product with a readable English ingredient list found for '{safe_fq}'. Try another name, or paste "
                    "the ingredients below.")

    matching_products(SRC_SEARCH)
    ingredients_and_results(SRC_SEARCH)

# ---- tab 3: photo scan --------------------------------------------------------------
with tab_scan:
    S_scan = _state(SRC_SCAN)
    st.caption("Photograph the **ingredient list** (back of pack), or the **barcode / front** of the product. "
               "You can add several photos of the same pack (for example both sides).")
    with st.expander(":material/photo_camera: How to get a good scan"):
        st.markdown(
            "- Use the **Upload photo(s)** option with your phone's own camera for small print; the browser webcam option gives much lower resolution.\n"
            "- Do not photograph a phone or computer screen.\n"
            "- Fill the frame with the ingredient list, tap to focus, use daylight, and tilt the pack slightly to avoid glare.\n"
            "- For curved cans or bottles, take two or three photos while turning the pack and upload all of them.\n"
            "- Very small image files (longest side under 900 pixels) cannot be read reliably; a photo of a screen or a downloaded thumbnail is not a valid test."
        )
    c_source, c_mode = st.columns([1, 1], gap="medium")
    with c_source:
        photo_source = st.radio("Image input", ["Upload photo(s)", "Use webcam / camera"], horizontal=True, key="photo_source")
    with c_mode:
        scan_mode_label = st.radio("Scanner mode", [":material/auto_fix_high: Smart Auto-Detect", ":material/receipt_long: Ingredient Label", ":material/inventory_2: Product Pack Front"], horizontal=True, key="scan_target")

    st.caption(":material/photo_camera: **Guidance:** Photograph the ingredient list in the local language; add a second photo for the English text if the pack has one. Change **Label language** in the sidebar if detection is unsure. Translated labels can contain mistakes; compare with the pack.")
    with st.expander(":material/translate: Translation engine status"):
        _diag = get_neural_diagnostic()
        st.caption(_diag.get("status_text", "Offline glossary translation active."))
        if _diag.get("loaded_models"):
            st.caption("Loaded neural models: " + ", ".join(_diag["loaded_models"]))
        if _diag.get("failed_models"):
            st.caption("Unavailable neural models: " + ", ".join(_diag["failed_models"].keys()))

    mode_map = {
        ":material/auto_fix_high: Smart Auto-Detect": "auto",
        ":material/receipt_long: Ingredient Label": "ingredient",
        ":material/inventory_2: Product Pack Front": "product_front"
    }

    photos = []
    if photo_source == "Upload photo(s)":
        files = st.file_uploader("Upload product packaging photo(s)", type=["png", "jpg", "jpeg", "webp"],
                                 key="file_upload", accept_multiple_files=True)
        raw_files = list(files or [])
        if len(raw_files) > 8:
            st.warning("Only the first 8 photos are used.")
        photos = raw_files[:8]
    else:
        st.session_state.setdefault("webcam_shots", [])
        shot = st.camera_input("Take a photo of product or label", key="cam_upload")
        c_wb1, c_wb2 = st.columns([1, 1])
        with c_wb1:
            if shot is not None and st.button("Add capture to pack", key="btn_add_cam_shot"):
                if len(st.session_state["webcam_shots"]) < 8:
                    st.session_state["webcam_shots"].append(shot.getvalue())
                else:
                    st.warning("Only the first 8 photos are used.")
        with c_wb2:
            if st.session_state["webcam_shots"] and st.button("Clear captures", key="btn_clear_cam_shots"):
                st.session_state["webcam_shots"] = []
                st.rerun()
        photos = list(st.session_state["webcam_shots"])
        if shot is not None and not photos:
            photos = [shot]

    if photos:
        c_prev, c_act = st.columns([1, 2], gap="medium")
        with c_prev:
            for ph in photos:
                st.image(ph, use_container_width=True)
        with c_act:
            if st.button(":material/document_scanner: Scan photo(s)", type="primary", key="btn_scan_photo"):
                # B-H10 & B-M19: Reset stale scan results & assign a fresh scan_id at the start of every scan
                reset_source_state(SRC_SCAN)
                new_scan_id = int(st.session_state.get("scan_seq", 0)) + 1
                st.session_state["scan_seq"] = new_scan_id
                S_scan["scan_id"] = new_scan_id
                with st.spinner("Checking photo quality, finding orientation, zooming in and reading text (first-time OCR models ~40-100 MB may download once)..."):
                    results = []
                    for ph in photos:
                        try:
                            results.append(scan_photo(
                                ph,
                                mode=mode_map[scan_mode_label],
                                search_fn=search_products,
                                label_lang=selected_lang_code,
                                spelling_enabled=st.session_state.get("check_spelling", True),
                            ))
                        except Exception as exc:                                # noqa: BLE001
                            results.append({"success": False, "error": f"Error during scanning: {exc}"})
                    scan_res = results[0] if len(results) == 1 else merge_scan_results(results)
                    S_scan["scan_res"] = scan_res
                    _apply_scan_result(scan_res)

    matching_products(SRC_SCAN)

    if S_scan["scan_res"] and S_scan["scan_res"].get("success"):
        s_res = S_scan["scan_res"]
        cur_scan_id = S_scan.get("scan_id", 0)
        with st.expander(":material/manage_search: View OCR Scanner Details & Diagnostic Text"):
            qual = s_res.get("quality") or {}
            st.caption(f"**Detected mode:** `{md_escape(s_res.get('mode'))}` | **Text blocks:** {s_res.get('boxes_count', 0)} | "
                       f"**Rotation:** `{s_res.get('rotation_applied', 0)}°` | **Straightened:** `{s_res.get('skew_applied', 0)}°` | "
                       f"**Time:** {s_res.get('scan_seconds', '?')} s")
            if qual:
                st.caption(f"Photo: {qual.get('width')}x{qual.get('height')} px | sharpness {qual.get('blur_var')} | "
                           f"brightness {qual.get('brightness')} | contrast {qual.get('contrast')} | glare {qual.get('glare_fraction')}")
            if s_res.get("barcodes"):
                st.caption("**Barcode(s) read:** " + md_escape(", ".join(s_res["barcodes"])))
            if s_res.get("engine_candidates"):
                st.caption("**Readings compared:** " + md_escape(" | ".join(
                    f"{c['engine']}/{c['variant']}: {c['vocab_words']} food words, score {c['score']}" for c in s_res["engine_candidates"])))
            if s_res.get("corrections"):
                st.caption("**Auto-corrected words:** " + md_escape(", ".join(f"{c['read']} -> {c['healed_to']}" for c in s_res["corrections"])))
            if s_res.get("uncertain_allergens"):
                st.caption("**Seen in only one reading (verify):** " + md_escape(", ".join(s_res["uncertain_allergens"])))
            if s_res.get("product_candidates"):
                st.caption(f"**Front Pack Title Candidates:** {md_escape(', '.join(s_res['product_candidates']))}")

            readings = s_res.get("readings") or []
            if len(readings) >= 2:
                st.markdown("**Other readings:**")
                chosen_idx = next((i for i, r in enumerate(readings) if r.get("is_chosen")), 0)

                def _fmt_reading(i: int) -> str:
                    r = readings[i]
                    tag = " (chosen)" if r.get("is_chosen") else ""
                    return f"{r.get('label', '')} — {r.get('boxes_count', 0)} boxes, score {r.get('score', 0)}{tag}"

                # B-M19: Key reading radio by scan_id so every new scan starts at its own chosen_idx
                pick_idx = st.radio(
                    "Select a reading to preview:",
                    list(range(len(readings))),
                    index=chosen_idx,
                    format_func=_fmt_reading,
                    key=f"ocr_reading_choice_{cur_scan_id}",
                )
                sel_text = build_ingredient_text(s_res, reading_index=pick_idx)
                st.code(sel_text if sel_text else "(No text detected)", language="text")
                if st.button("Use this reading in the ingredient box", key=f"btn_use_reading_{cur_scan_id}"):
                    # B-M19: Switching to an alternate reading clears stale product binding
                    S_scan["hits"] = []
                    st.session_state.pop(f"hit_pick_{SRC_SCAN}", None)
                    _load_text(SRC_SCAN, sel_text, [])
                    _store_scan_verification(S_scan, s_res, sel_text)
            else:
                # B-M19: Key diagnostic box by scan_id so it never shows the previous scan's text
                st.text_area(
                    "Extracted / Healed Text",
                    s_res.get("cleaned_text") or s_res.get("raw_text", ""),
                    height=100,
                    disabled=True,
                    key=f"ocr_raw_disp_{cur_scan_id}",
                )

    ingredients_and_results(SRC_SCAN)


info = model_info()
st.markdown(
    f'<div class="note" id="guidance-footer">Prototype. The model is trained on {info["n_rows"]:,} synthetic records '
    f'(synthetic data, not patient data) shaped by published allergy statistics. Real reaction severity is hard to '
    f'predict, even from past reactions. Estimates are not medical advice. If you have an emergency plan, follow it. '
    f'<a href="#emergency-guidance" style="color:#1B2A41;font-weight:700;">Emergency action guidance</a> · '
    f'Product data: Open Food Facts.</div>',
    unsafe_allow_html=True,
)
