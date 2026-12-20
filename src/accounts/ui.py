"""Theme factory, login/signup gate, and sidebar profile UI for AllerScan."""
from __future__ import annotations

import html as _html
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import streamlit as st

from .service import (
    ASTHMA_LABEL_TO_LEVEL,
    ASTHMA_LEVEL_TO_LABEL,
    MAX_CUSTOM_ALLERGENS,
    AccountValidationError,
    DuplicateUsernameError,
    authenticate_user,
    create_user,
    load_user_account,
    update_user_account,
)

# ---------------------------------------------------------------------------
# AllerScan Theme Factory (shared clinical-label visual language with app.py)
# ---------------------------------------------------------------------------
THEME_TOKENS: Dict[str, str] = {
    "ink": "#1B2A41",
    "ink_soft": "#3D4B5E",
    "clear": "#EDF1F5",
    "foil": "#D5DBE2",
    "sidebar_bg": "#E4E9F0",
    "surface": "#FFFFFF",
    "accent": "#B54708",
    "accent_bright": "#FF7A1A",
    "border": "#C4CCD6",
    "mild": "#8FD0B1",
    "mild_ink": "#123C2D",
    "moderate": "#F2A648",
    "moderate_ink": "#4A2B04",
    "severe": "#A8183A",
    "severe_ink": "#FFFFFF",
    "font_display": "'Bricolage Grotesque', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif",
    "font_body": "'Atkinson Hyperlegible', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, system-ui, sans-serif",
}

SEVERITY_META: Dict[int, Tuple[str, str, str]] = {
    1: ("Mild", THEME_TOKENS["mild"], THEME_TOKENS["mild_ink"]),
    2: ("Moderate", THEME_TOKENS["moderate"], THEME_TOKENS["moderate_ink"]),
    3: ("Severe", THEME_TOKENS["severe"], THEME_TOKENS["severe_ink"]),
}

SEX_OPTIONS = ["Female", "Male", "Not specified"]
ASTHMA_OPTIONS = ["No", "Mild", "Moderate", "Severe", "Not sure"]

AUTH_SESSION_KEYS = (
    "auth_user_id",
    "loaded_user_id",
    "sidebar_editing",
    "sidebar_edit_error",
    "sidebar_edit_success",
    "edit_initialized_for",
    "edit_name",
    "edit_age",
    "edit_sex",
    "edit_asthma",
    "edit_eczema",
    "edit_family",
    "edit_show_additive_notes",
    "edit_show_weak_additives",
    "edit_check_spelling",
    "edit_known_allergens",
    "edit_other_matched",
    "edit_other_groups",
    "edit_other_custom",
    "edit_other_additives",
    "edit_other_pending",
    "edit_other_messages",
    "edit_add_more",
    "profile_age",
    "profile_sex",
    "profile_asthma",
    "profile_eczema",
    "profile_family",
    "show_additive_notes",
    "show_weak_additives",
    "check_spelling",
    "toggle_show_additives",
    "toggle_show_weak",
    "toggle_check_spelling",
    "known_allergens_select",
    "other_matched",
    "other_groups",
    "other_custom",
    "other_additives",
    "other_pending",
    "other_messages",
    "signup_other_matched",
    "signup_other_groups",
    "signup_other_custom",
    "signup_other_additives",
    "signup_other_pending",
    "signup_other_messages",
    "signup_other_allergens",
    "signup_known_allergens",
    "signup_error",
)


def auth_theme_css(tokens: Mapping[str, str] = THEME_TOKENS) -> str:
    """Build cohesive CSS for the login gate, signup sections, and left sidebar."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&display=swap');
:root {{
  --ink: {tokens['ink']};
  --soft: {tokens['ink_soft']};
  --clear: {tokens['clear']};
  --foil: {tokens['foil']};
  --sidebar-bg: {tokens['sidebar_bg']};
  --surface: {tokens['surface']};
  --accent: {tokens['accent']};
  --accent-bright: {tokens['accent_bright']};
  --border: {tokens['border']};
}}

/* Auth shell */
.auth-shell {{
  max-width: 820px;
  margin: 0.4rem auto 1.1rem;
  padding: 26px 28px 22px;
  background: var(--surface);
  border: 1.5px solid var(--border);
  border-top: 6px solid var(--ink);
  border-radius: 14px;
  box-shadow: 0 10px 26px rgba(27, 42, 65, 0.08);
}}
.auth-hero {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 10px;
}}
.auth-kicker {{
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--accent);
  margin-bottom: 6px;
}}
.auth-sub {{
  color: var(--soft);
  font-size: 0.98rem;
  line-height: 1.48;
  margin: 6px 0 0;
  max-width: 36rem;
}}
.auth-pills {{
  display: inline-flex;
  gap: 6px;
  padding: 7px 10px;
  border-radius: 999px;
  background: #C4CCD6;
  box-shadow: inset 0 2px 3px rgba(27, 42, 65, 0.22);
}}
.auth-pills .dot {{
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  font-weight: 700;
  font-size: 0.76rem;
  box-shadow: inset 0 1px 1px rgba(255,255,255,.6), 0 1px 2px rgba(27,42,65,.3);
}}
.auth-trust {{
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid #E3E8EE;
  color: var(--soft);
  font-size: 0.84rem;
  line-height: 1.4;
}}

/* Signup section headings */
.signup-section {{
  margin: 1.15rem 0 0.55rem 0;
  padding-bottom: 0.35rem;
  border-bottom: 1.5px solid #D5DBE2;
}}
.signup-section h3 {{
  font-family: {tokens['font_display']};
  font-size: 1.08rem;
  font-weight: 800;
  color: var(--ink);
  margin: 0;
  line-height: 1.25;
}}
.signup-section p {{
  font-size: 0.84rem;
  color: var(--soft);
  margin: 2px 0 0 0;
  line-height: 1.35;
}}

/* Left sidebar polish */
[data-testid="stSidebar"] {{
  background: var(--sidebar-bg) !important;
  border-right: 1px solid #C4CCD6;
}}
[data-testid="stSidebar"] > div:first-child {{
  padding-top: 0.9rem;
}}
[data-testid="stSidebar"] .stElementContainer {{
  margin-bottom: 0.4rem;
}}
[data-testid="stSidebar"] hr {{
  margin: 0.75rem 0 0.65rem 0;
  border-color: #C7D0DB;
}}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{
  background: rgba(255, 255, 255, 0.82) !important;
  border: 1.5px solid #9AA8B8 !important;
  color: var(--ink) !important;
  border-radius: 10px !important;
  padding: 0.28rem 0.6rem !important;
  font-weight: 700 !important;
}}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {{
  border-color: var(--ink) !important;
  background: #FFFFFF !important;
}}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
  border-radius: 10px !important;
  padding: 0.35rem 0.85rem !important;
}}
[data-testid="stSidebar"] div[data-baseweb="input"],
[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
  background: rgba(255, 255, 255, 0.92);
  border-radius: 8px;
}}

/* Account card */
.acct-card {{
  background: var(--surface);
  border: 1px solid #BFC9D5;
  border-left: 5px solid var(--ink);
  border-radius: 12px;
  padding: 12px 13px;
  margin: 0 0 8px 0;
  box-shadow: 0 2px 6px rgba(27, 42, 65, 0.06);
}}
.acct-top {{
  display: flex;
  align-items: center;
  gap: 10px;
}}
.acct-avatar {{
  width: 38px;
  height: 38px;
  border-radius: 50%;
  background: var(--ink);
  color: #FFFFFF;
  display: grid;
  place-items: center;
  font-family: {tokens['font_display']};
  font-weight: 800;
  font-size: 0.95rem;
  flex-shrink: 0;
}}
.acct-name {{
  font-family: {tokens['font_display']};
  font-weight: 800;
  font-size: 1.08rem;
  color: var(--ink);
  line-height: 1.15;
}}
.acct-handle {{
  font-size: 0.80rem;
  color: var(--soft);
  margin-top: 1px;
}}
.acct-chips {{
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 9px;
}}
.acct-chip {{
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--ink);
  background: #EDF1F5;
  border: 1px solid #D0D8E2;
  border-radius: 999px;
  padding: 2px 8px;
  line-height: 1.3;
}}

/* Sidebar section header */
.side-sec {{
  margin: 0.35rem 0 0.45rem 0;
  padding-bottom: 4px;
  border-bottom: 1.5px solid #C6CFD9;
}}
.side-sec-title {{
  font-family: {tokens['font_display']};
  font-weight: 800;
  font-size: 0.98rem;
  color: var(--ink);
  line-height: 1.2;
  margin: 0;
}}
.side-sec-sub {{
  font-size: 0.78rem;
  color: var(--soft);
  margin: 2px 0 0 0;
  line-height: 1.3;
}}

/* Per-allergen severity card header */
.alg-head {{
  background: rgba(255, 255, 255, 0.92);
  border: 1px solid #C8D1DC;
  border-left: 5px solid var(--sev-c, #C8D1DC);
  border-radius: 9px;
  padding: 7px 10px 6px 10px;
  margin: 4px 0 2px 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}}
.alg-title-wrap {{
  min-width: 0;
  flex: 1 1 auto;
}}
.alg-title {{
  font-family: {tokens['font_display']};
  font-weight: 700;
  font-size: 0.92rem;
  color: var(--ink);
  line-height: 1.2;
  word-break: break-word;
}}
.alg-tag {{
  display: inline-block;
  font-size: 0.70rem;
  font-weight: 700;
  color: var(--soft);
  background: #EDF1F5;
  border: 1px solid #CFD7E0;
  border-radius: 999px;
  padding: 0px 6px;
  margin-left: 5px;
  vertical-align: middle;
}}
.alg-sub {{
  font-size: 0.74rem;
  color: var(--soft);
  margin-top: 2px;
  line-height: 1.25;
}}
.sev-pill {{
  display: inline-flex;
  align-items: center;
  font-size: 0.72rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  white-space: nowrap;
  flex-shrink: 0;
  line-height: 1.25;
}}

.alg-empty {{
  font-size: 0.80rem;
  color: var(--soft);
  background: rgba(255, 255, 255, 0.55);
  border: 1px dashed #BFC9D5;
  border-radius: 9px;
  padding: 8px 10px;
  margin: 4px 0 6px 0;
  line-height: 1.35;
}}

@media (max-width: 768px) {{
  .auth-shell {{ padding: 20px 18px 18px; }}
}}
</style>
"""


def _esc(val: Any) -> str:
    return _html.escape(str(val if val is not None else ""))


def _initials(name: str, username: str) -> str:
    parts = [p for p in str(name or "").strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    if parts:
        return parts[0][:2].upper()
    return (str(username or "U")[:2]).upper()


def severity_badge_html(rating: int) -> str:
    """Return a high-contrast pill badge for severity level 1–3."""
    lvl = max(1, min(3, int(rating or 2)))
    label, bg, fg = SEVERITY_META[lvl]
    return f'<span class="sev-pill" style="background:{bg};color:{fg}">{lvl} · {label}</span>'


def severity_accent_color(rating: Optional[int]) -> str:
    """Return the border accent color for a severity level."""
    if rating is None:
        return "#7B8CA3"
    lvl = max(1, min(3, int(rating)))
    return SEVERITY_META[lvl][1]


def side_section_html(title: str, subtitle: Optional[str] = None) -> str:
    """Render a clean, scannable left-sidebar section heading."""
    sub_html = f'<p class="side-sec-sub">{_esc(subtitle)}</p>' if subtitle else ""
    return f'<div class="side-sec"><div class="side-sec-title">{_esc(title)}</div>{sub_html}</div>'


def signup_section_html(title: str, subtitle: Optional[str] = None) -> str:
    """Render a clean section heading on the signup page."""
    sub_html = f"<p>{_esc(subtitle)}</p>" if subtitle else ""
    return f'<div class="signup-section"><h3>{_esc(title)}</h3>{sub_html}</div>'


def allergen_header_html(
    title: str,
    rating: Optional[int] = None,
    *,
    tag: Optional[str] = None,
    subtitle: Optional[str] = None,
    raw_title_html: Optional[str] = None,
) -> str:
    """Render a compact per-allergen card header with live severity badge."""
    border_col = severity_accent_color(rating)
    tag_html = f'<span class="alg-tag">{_esc(tag)}</span>' if tag else ""
    sub_html = f'<div class="alg-sub">{_esc(subtitle)}</div>' if subtitle else ""
    pill_html = severity_badge_html(rating) if rating is not None else '<span class="sev-pill" style="background:#E6ECF2;color:#3D4B5E">Additive</span>'
    title_inner = raw_title_html if raw_title_html is not None else _esc(title)
    return (
        f'<div class="alg-head" style="--sev-c:{border_col}">'
        f'  <div class="alg-title-wrap">'
        f'    <div class="alg-title">{title_inner}{tag_html}</div>'
        f'    {sub_html}'
        f'  </div>'
        f'  {pill_html}'
        f'</div>'
    )


def _clear_user_session_keys() -> None:
    """Remove all authenticated user state and dynamic widget keys on logout."""
    prefixes = (
        "sev_",
        "rm_group_",
        "rm_matched_",
        "rm_custom_",
        "rm_additive_",
        "members_group_",
        "edit_sev_",
        "edit_members_",
        "edit_rm_",
        "edit_sug_",
        "edit_ask_",
        "edit_ob_",
        "signup_sev_",
        "signup_members_",
        "signup_rm_",
        "signup_sug_",
        "signup_ask_",
        "signup_ob_",
    )
    for key in list(st.session_state.keys()):
        if key in AUTH_SESSION_KEYS or key.startswith(prefixes):
            st.session_state.pop(key, None)


def _clear_edit_session_keys() -> None:
    prefixes = ("edit_sev_", "edit_members_", "edit_rm_", "edit_sug_", "edit_ask_", "edit_ob_")
    for key in list(st.session_state.keys()):
        if key.startswith("edit_") and (key in AUTH_SESSION_KEYS or key.startswith(prefixes)):
            st.session_state.pop(key, None)


def logout_current_user() -> None:
    """Log out the current user and clear their session data."""
    _clear_user_session_keys()
    st.session_state.pop("auth_user_id", None)
    st.session_state.pop("source_state", None)


def seed_session_from_account(account: Mapping[str, Any]) -> None:
    """Populate Streamlit session state from a persisted account record."""
    prof = account.get("profile") or {}
    st.session_state["loaded_user_id"] = int(account["user_id"])
    st.session_state["profile_age"] = int(prof.get("age", 25))
    sex = str(prof.get("sex", "Not specified"))
    st.session_state["profile_sex"] = sex if sex in SEX_OPTIONS else "Not specified"
    asthma_lbl = ASTHMA_LEVEL_TO_LABEL.get(prof.get("asthma_level"), "Not sure")
    st.session_state["profile_asthma"] = asthma_lbl
    st.session_state["profile_eczema"] = bool(prof.get("eczema", 0))
    st.session_state["profile_family"] = bool(prof.get("family_history_allergy", 0))
    st.session_state["show_additive_notes"] = bool(prof.get("show_additive_notes", 1))
    st.session_state["toggle_show_additives"] = bool(prof.get("show_additive_notes", 1))
    st.session_state["show_weak_additives"] = bool(prof.get("show_weak_additives", 0))
    st.session_state["toggle_show_weak"] = bool(prof.get("show_weak_additives", 0))
    st.session_state["check_spelling"] = bool(prof.get("check_spelling", 1))
    st.session_state["toggle_check_spelling"] = bool(prof.get("check_spelling", 1))

    known_keys: List[str] = []
    other_matched: Dict[str, Dict[str, Any]] = {}
    for row in account.get("allergens") or []:
        key = row["allergen_key"]
        rating = int(row["rating"])
        src = row.get("source", "known")
        if src == "known":
            known_keys.append(key)
            st.session_state[f"sev_{key}"] = rating
        elif src == "other":
            other_matched[key] = {"name": row["display_name"], "rating": rating}
            st.session_state[f"sev_{key}"] = rating

    other_groups: Dict[str, Dict[str, Any]] = {}
    for g in account.get("groups") or []:
        gk = g["group_key"]
        other_groups[gk] = {
            "display_name": g["display_name"],
            "all_members": list(g.get("all_members") or []),
            "members": list(g.get("members") or []),
            "rating": int(g.get("rating", 2)),
            "message": g.get("message", ""),
        }
        st.session_state[f"sev_group_{gk}"] = int(g.get("rating", 2))
        st.session_state[f"members_group_{gk}"] = list(g.get("members") or [])

    other_custom: Dict[str, Dict[str, Any]] = {}
    for c in account.get("custom_allergens") or []:
        ck = c["custom_key"]
        other_custom[ck] = {
            "key": ck,
            "display_name": c["display_name"],
            "clean_term": c["clean_term"],
            "rating": int(c.get("rating", 2)),
        }
        st.session_state[f"sev_{ck}"] = int(c.get("rating", 2))

    other_additives: Dict[str, Dict[str, Any]] = {}
    for a in account.get("additive_sensitivities") or []:
        aid = a["additive_id"]
        other_additives[aid] = {
            "id": aid,
            "name": a["additive_name"],
            "clean_term": a["clean_term"],
        }

    st.session_state["known_allergens_select"] = sorted(known_keys)
    st.session_state["other_matched"] = other_matched
    st.session_state["other_groups"] = other_groups
    st.session_state["other_custom"] = other_custom
    st.session_state["other_additives"] = other_additives
    st.session_state["other_pending"] = []
    st.session_state["other_messages"] = []


def _init_edit_session_from_account(account: Mapping[str, Any], kb_mod: Any) -> None:
    """Seed dedicated edit_* session keys once when opening the Edit panel."""
    prof = account.get("profile") or {}
    uid = int(account["user_id"])
    _clear_edit_session_keys()
    st.session_state["edit_initialized_for"] = uid
    st.session_state["edit_name"] = str(account.get("name", ""))
    st.session_state["edit_age"] = int(prof.get("age", 25))
    sex_cur = str(prof.get("sex", "Not specified"))
    st.session_state["edit_sex"] = sex_cur if sex_cur in SEX_OPTIONS else "Not specified"
    st.session_state["edit_asthma"] = ASTHMA_LEVEL_TO_LABEL.get(prof.get("asthma_level"), "Not sure")
    st.session_state["edit_eczema"] = bool(prof.get("eczema", 0))
    st.session_state["edit_family"] = bool(prof.get("family_history_allergy", 0))
    st.session_state["edit_show_additive_notes"] = bool(prof.get("show_additive_notes", 1))
    st.session_state["edit_show_weak_additives"] = bool(prof.get("show_weak_additives", 0))
    st.session_state["edit_check_spelling"] = bool(prof.get("check_spelling", 1))

    all_kb = set(kb_mod.all_allergens())
    known_keys = []
    other_matched: Dict[str, Dict[str, Any]] = {}
    for row in account.get("allergens") or []:
        key = row["allergen_key"]
        rating = int(row["rating"])
        src = row.get("source", "known")
        if src == "known" and key in all_kb:
            known_keys.append(key)
            st.session_state[f"edit_sev_{key}"] = rating
        elif src == "other":
            other_matched[key] = {"name": row["display_name"], "rating": rating}
            st.session_state[f"edit_sev_other_{key}"] = rating

    other_groups: Dict[str, Dict[str, Any]] = {}
    for g in account.get("groups") or []:
        gk = g["group_key"]
        other_groups[gk] = {
            "display_name": g["display_name"],
            "all_members": list(g.get("all_members") or []),
            "members": list(g.get("members") or []),
            "rating": int(g.get("rating", 2)),
            "message": g.get("message", ""),
        }
        st.session_state[f"edit_sev_group_{gk}"] = int(g.get("rating", 2))
        st.session_state[f"edit_members_{gk}"] = list(g.get("members") or [])

    other_custom: Dict[str, Dict[str, Any]] = {}
    for c in account.get("custom_allergens") or []:
        ck = c["custom_key"]
        other_custom[ck] = {
            "key": ck,
            "display_name": c["display_name"],
            "clean_term": c["clean_term"],
            "rating": int(c.get("rating", 2)),
        }
        st.session_state[f"edit_sev_custom_{ck}"] = int(c.get("rating", 2))

    other_additives: Dict[str, Dict[str, Any]] = {}
    for a in account.get("additive_sensitivities") or []:
        aid = a["additive_id"]
        other_additives[aid] = {
            "id": aid,
            "name": a["additive_name"],
            "clean_term": a["clean_term"],
        }

    st.session_state["edit_known_allergens"] = sorted(known_keys)
    st.session_state["edit_other_matched"] = other_matched
    st.session_state["edit_other_groups"] = other_groups
    st.session_state["edit_other_custom"] = other_custom
    st.session_state["edit_other_additives"] = other_additives
    st.session_state["edit_other_pending"] = []
    st.session_state["edit_other_messages"] = []
    st.session_state["edit_add_more"] = ""


def _build_allergen_rows(
    chosen_keys: List[str],
    chosen_ratings: Mapping[str, int],
    other_matched: Mapping[str, Mapping[str, Any]],
    other_groups: Mapping[str, Mapping[str, Any]],
    pretty_fn: Callable[[str], str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen = set()
    for k in chosen_keys:
        if k not in seen:
            rows.append({
                "allergen_key": k,
                "display_name": pretty_fn(k),
                "rating": int(chosen_ratings.get(k, 2)),
                "source": "known",
            })
            seen.add(k)
    for k, info in other_matched.items():
        if k not in seen:
            rows.append({
                "allergen_key": k,
                "display_name": info["name"],
                "rating": int(info.get("rating", 2)),
                "source": "other",
            })
            seen.add(k)
    for g in other_groups.values():
        g_rating = int(g.get("rating", 2))
        for mk in g.get("members") or []:
            if mk not in seen:
                rows.append({
                    "allergen_key": mk,
                    "display_name": pretty_fn(mk),
                    "rating": g_rating,
                    "source": "group_member",
                })
                seen.add(mk)
    return rows


def _groups_dict_to_list(groups_map: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "group_key": gk,
            "display_name": g["display_name"],
            "rating": int(g.get("rating", 2)),
            "message": g.get("message", ""),
            "all_members": list(g.get("all_members") or []),
            "members": list(g.get("members") or []),
        }
        for gk, g in groups_map.items()
    ]


def _custom_dict_to_list(custom_map: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "custom_key": ck,
            "display_name": c["display_name"],
            "clean_term": c["clean_term"],
            "rating": int(c.get("rating", 2)),
        }
        for ck, c in custom_map.items()
    ]


def _additives_dict_to_list(additives_map: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "additive_id": aid,
            "additive_name": a["name"],
            "clean_term": a["clean_term"],
        }
        for aid, a in additives_map.items()
    ]


def _resolve_into_interactive_state(
    raw_text: str,
    *,
    existing_model: set,
    matched_map: Dict[str, Dict[str, Any]],
    groups_map: Dict[str, Dict[str, Any]],
    custom_map: Dict[str, Dict[str, Any]],
    additives_map: Dict[str, Dict[str, Any]],
    pending_list: List[Dict[str, Any]],
    kb_mod: Any,
    tr_mod: Any,
) -> List[Dict[str, str]]:
    """Resolve comma-separated typed terms into interactive profile buckets & pending prompts."""
    messages: List[Dict[str, str]] = []
    if not raw_text or not raw_text.strip():
        return messages
    resolved = tr_mod.resolve_terms(
        raw_text,
        existing_model_keys=existing_model,
        existing_custom_keys=set(custom_map.keys()),
        current_custom_count=len(custom_map),
        max_custom=MAX_CUSTOM_ALLERGENS,
        existing_additive_keys=set(additives_map.keys()),
    )
    for item in resolved:
        if item.status == "matched":
            for k in item.matched_keys:
                tr_mod.add_matched_entry_safe(matched_map, k, kb_mod.pretty(k))
        elif item.status == "group":
            g_key = item.group_name or item.display_name
            tr_mod.merge_group_entry(
                groups_map,
                g_key=g_key,
                display_name=item.display_name,
                members=list(item.matched_keys),
                all_members=list(item.all_members or item.matched_keys),
                message=item.message,
            )
        elif item.status in ("suggestions", "ask_which", "over_broad"):
            added = tr_mod.add_pending_item(pending_list, item.to_dict(), max_pending=10)
            if not added and len(pending_list) >= 10:
                messages.append({
                    "type": "warning",
                    "text": "You already have 10 pending suggestions. Please confirm or dismiss some first.",
                })
        elif item.status == "additive":
            a_id = item.matched_keys[0]
            additives_map[a_id] = {
                "id": a_id,
                "name": item.display_name,
                "clean_term": item.clean_term,
            }
            messages.append({
                "type": "info",
                "text": f"Added '{item.display_name}' as an additive sensitivity (monitored separately from severity estimates).",
            })
        elif item.status == "custom":
            ok_c, err_c = tr_mod.add_custom_entry_safe(
                custom_map,
                ck=item.custom_key,
                display_name=item.display_name,
                clean_term=item.clean_term,
                max_custom=MAX_CUSTOM_ALLERGENS,
            )
            if not ok_c and err_c:
                messages.append({"type": "warning", "text": err_c})
        elif item.status == "already_added":
            messages.append({"type": "info", "text": item.message})
        elif item.status == "rejected":
            messages.append({"type": "warning", "text": f"'{item.original}': {item.message}"})
    return messages


def _render_pending_prompts(
    *,
    prefix: str,
    pending_list: List[Dict[str, Any]],
    matched_map: Dict[str, Dict[str, Any]],
    groups_map: Dict[str, Dict[str, Any]],
    custom_map: Dict[str, Dict[str, Any]],
    messages_list: List[Dict[str, str]],
    kb_mod: Any,
    tr_mod: Any,
) -> None:
    """Render pending spelling suggestions and group clarifications with live buttons."""
    if not pending_list:
        return
    for idx, p in enumerate(list(pending_list)):
        if p["status"] == "suggestions":
            st.markdown(f"**Suggestion for '{_esc(p.get('clean_term') or p.get('original'))}'**")
            for sug in p.get("suggestions", []):
                if st.button(f"Did you mean {sug['name']}?", key=f"{prefix}sug_acc_{idx}_{sug['key']}", use_container_width=True):
                    if sug.get("is_group"):
                        g_disp = sug.get("display_name") or sug["name"]
                        tr_mod.merge_group_entry(
                            groups_map,
                            g_key=g_disp,
                            display_name=g_disp,
                            members=list(sug.get("members") or []),
                            all_members=list(sug.get("all_members") or sug.get("members") or []),
                            message=sug.get("message", ""),
                        )
                    else:
                        tr_mod.add_matched_entry_safe(matched_map, sug["key"], sug["name"])
                    pending_list.pop(idx)
                    st.rerun()
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Keep as custom", key=f"{prefix}sug_custom_{idx}", use_container_width=True):
                    ok_c, err_c = tr_mod.add_custom_entry_safe(
                        custom_map,
                        ck=p["custom_key"],
                        display_name=p["display_name"],
                        clean_term=p["clean_term"],
                        max_custom=MAX_CUSTOM_ALLERGENS,
                    )
                    if not ok_c and err_c:
                        messages_list.append({"type": "warning", "text": err_c})
                    else:
                        pending_list.pop(idx)
                    st.rerun()
            with c2:
                if st.button("Dismiss", key=f"{prefix}sug_dismiss_{idx}", use_container_width=True):
                    pending_list.pop(idx)
                    st.rerun()
        elif p["status"] == "ask_which":
            st.markdown(f"**{_esc(p['message'])}**")
            for opt_idx, opt in enumerate(p.get("options", [])):
                if st.button(opt["label"], key=f"{prefix}ask_{idx}_{opt_idx}", use_container_width=True):
                    if "keys" in opt:
                        for k in opt["keys"]:
                            tr_mod.add_matched_entry_safe(matched_map, k, kb_mod.pretty(k))
                    if "group" in opt:
                        g_name = opt["group"]
                        g_members = list(kb_mod.GROUPS.get(g_name, []))
                        disp_name = "Tree nuts" if g_name == "tree_nut" else kb_mod.pretty(g_name)
                        tr_mod.merge_group_entry(
                            groups_map,
                            g_key=disp_name,
                            display_name=disp_name,
                            members=g_members,
                            all_members=g_members,
                            message=f"{disp_name}: {len(g_members)} foods added.",
                        )
                    pending_list.pop(idx)
                    st.rerun()
            if st.button("Dismiss", key=f"{prefix}ask_dismiss_{idx}", use_container_width=True):
                pending_list.pop(idx)
                st.rerun()
        elif p["status"] == "over_broad":
            st.info(p["message"])
            c1, c2 = st.columns(2)
            with c1:
                if st.button(f"Keep '{p['display_name']}'", key=f"{prefix}ob_custom_{idx}", use_container_width=True):
                    ok_c, err_c = tr_mod.add_custom_entry_safe(
                        custom_map,
                        ck=p["custom_key"],
                        display_name=p["display_name"],
                        clean_term=p["clean_term"],
                        max_custom=MAX_CUSTOM_ALLERGENS,
                    )
                    if not ok_c and err_c:
                        messages_list.append({"type": "warning", "text": err_c})
                    else:
                        pending_list.pop(idx)
                    st.rerun()
            with c2:
                if st.button("Dismiss", key=f"{prefix}ob_dismiss_{idx}", use_container_width=True):
                    pending_list.pop(idx)
                    st.rerun()


def _render_bucket_rating_cards(
    *,
    prefix: str,
    groups_map: Dict[str, Dict[str, Any]],
    matched_map: Dict[str, Dict[str, Any]],
    custom_map: Dict[str, Dict[str, Any]],
    additives_map: Dict[str, Dict[str, Any]],
    kb_mod: Any,
    scale_help: str,
) -> None:
    """Render each group, matched, custom, and additive item with its own separate 1–3 slider."""
    # Groups
    for g_key in list(groups_map.keys()):
        g_info = groups_map[g_key]
        sk = f"{prefix}sev_group_{g_key}"
        mk = f"{prefix}members_{g_key}"
        st.session_state.setdefault(sk, int(g_info.get("rating", 2)))
        cur_rating = int(st.session_state[sk])
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                allergen_header_html(
                    f"Group: {g_info['display_name']}",
                    cur_rating,
                    tag=f"{len(g_info.get('members') or [])} foods",
                ),
                unsafe_allow_html=True,
            )
        with c2:
            if st.button("✕", key=f"{prefix}rm_group_{g_key}", help=f"Remove {g_info['display_name']}"):
                del groups_map[g_key]
                st.session_state.pop(sk, None)
                st.session_state.pop(mk, None)
                st.rerun()
        g_rating = st.slider(
            f"{g_info['display_name']} severity",
            1, 3,
            key=sk,
            label_visibility="collapsed",
            help=scale_help,
        )
        g_info["rating"] = int(g_rating)
        active_members = st.multiselect(
            f"Active {g_info['display_name']} members",
            options=g_info["all_members"],
            default=[m for m in g_info.get("members", []) if m in g_info["all_members"]],
            format_func=kb_mod.pretty,
            key=mk,
        )
        g_info["members"] = list(active_members)
        if g_info.get("message"):
            st.caption(g_info["message"])

    # Matched KB allergens from "Other allergens"
    for m_key in list(matched_map.keys()):
        m_info = matched_map[m_key]
        sk = f"{prefix}sev_other_{m_key}"
        st.session_state.setdefault(sk, int(m_info.get("rating", 2)))
        cur_rating = int(st.session_state[sk])
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                allergen_header_html(m_info["name"], cur_rating, tag="Other"),
                unsafe_allow_html=True,
            )
        with c2:
            if st.button("✕", key=f"{prefix}rm_matched_{m_key}", help=f"Remove {m_info['name']}"):
                del matched_map[m_key]
                st.session_state.pop(sk, None)
                st.rerun()
        m_rating = st.slider(
            f"{m_info['name']} severity",
            1, 3,
            key=sk,
            label_visibility="collapsed",
            help=scale_help,
        )
        m_info["rating"] = int(m_rating)

    # Custom allergens
    for c_key in list(custom_map.keys()):
        c_info = custom_map[c_key]
        sk = f"{prefix}sev_custom_{c_key}"
        st.session_state.setdefault(sk, int(c_info.get("rating", 2)))
        cur_rating = int(st.session_state[sk])
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                allergen_header_html(c_info["display_name"], cur_rating, tag="custom, not in model"),
                unsafe_allow_html=True,
            )
        with c2:
            if st.button("✕", key=f"{prefix}rm_custom_{c_key}", help=f"Remove {c_info['display_name']}"):
                del custom_map[c_key]
                st.session_state.pop(sk, None)
                st.rerun()
        c_rating = st.slider(
            f"{c_info['display_name']} (custom) severity",
            1, 3,
            key=sk,
            label_visibility="collapsed",
            help=scale_help,
        )
        c_info["rating"] = int(c_rating)

    # Additives (calm monitor, no severity slider)
    for a_id in list(additives_map.keys()):
        a_info = additives_map[a_id]
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                allergen_header_html(a_info["name"], None, tag="additive sensitivity"),
                unsafe_allow_html=True,
            )
        with c2:
            if st.button("✕", key=f"{prefix}rm_additive_{a_id}", help=f"Remove {a_info['name']}"):
                del additives_map[a_id]
                st.rerun()


def render_login_page(kb_mod: Any, tr_mod: Any, scale_help: str) -> None:
    """Render the full-page authentication gate (Login + Create new account)."""
    st.markdown(auth_theme_css(), unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="auth-shell">
          <div class="auth-hero">
            <div>
              <div class="auth-kicker">Personal food safety</div>
              <div class="logo"><span class="c tl"></span><span class="c tr"></span><span class="c bl"></span>
              <span class="c br"></span><h1 class="word">aller<b>scan</b></h1></div>
              <p class="auth-sub">Sign in to load your allergen profile, or create a private local account
              with separate severity ratings (1–3) for every allergen.</p>
            </div>
            <div class="auth-pills" aria-hidden="true">
              <div class="dot" style="background:{THEME_TOKENS['mild']};color:{THEME_TOKENS['mild_ink']}">1</div>
              <div class="dot" style="background:{THEME_TOKENS['moderate']};color:{THEME_TOKENS['moderate_ink']}">2</div>
              <div class="dot" style="background:{THEME_TOKENS['severe']};color:{THEME_TOKENS['severe_ink']}">3</div>
            </div>
          </div>
          <div class="auth-trust">
            Stored locally on this device. Works offline. Passwords use salted PBKDF2 hashing.
            General information, not medical advice.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([0.45, 4.1, 0.45])
    with center:
        tab_login, tab_signup = st.tabs(["Login", "Create new account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                login_username = st.text_input("Username", key="login_username", autocomplete="username")
                login_password = st.text_input(
                    "Password", type="password", key="login_password", autocomplete="current-password"
                )
                submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)
            if submitted:
                uid = authenticate_user(login_username, login_password)
                if uid is None:
                    st.error("Invalid username or password")
                else:
                    acct = load_user_account(uid)
                    if acct is None:
                        st.error("Invalid username or password")
                    else:
                        _clear_user_session_keys()
                        st.session_state["auth_user_id"] = uid
                        seed_session_from_account(acct)
                        st.rerun()

        with tab_signup:
            st.session_state.setdefault("signup_other_matched", {})
            st.session_state.setdefault("signup_other_groups", {})
            st.session_state.setdefault("signup_other_custom", {})
            st.session_state.setdefault("signup_other_additives", {})
            st.session_state.setdefault("signup_other_pending", [])
            st.session_state.setdefault("signup_other_messages", [])

            if st.session_state.get("signup_error"):
                st.error(st.session_state.pop("signup_error"))

            # 1. Account details
            st.markdown(signup_section_html("Account details", "Your login stays on this device."), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                signup_name = st.text_input("Full name", key="signup_name", placeholder="e.g. Maya Rahman")
            with c2:
                signup_username = st.text_input("Username", key="signup_username", placeholder="3–64 characters, no spaces")
            p1, p2 = st.columns(2)
            with p1:
                signup_password = st.text_input(
                    "Password", type="password", key="signup_password", help="Choose at least 6 characters."
                )
            with p2:
                signup_password_confirm = st.text_input("Confirm password", type="password", key="signup_password_confirm")

            # 2. Health & display profile
            st.markdown(signup_section_html("Health and display preferences"), unsafe_allow_html=True)
            pr1, pr2 = st.columns([1, 2])
            with pr1:
                signup_age = st.number_input("Age", min_value=0, max_value=110, value=25, step=1, key="signup_age")
            with pr2:
                signup_sex = st.radio("Sex", SEX_OPTIONS, index=2, horizontal=True, key="signup_sex")
            pr3, pr4, pr5 = st.columns([1.4, 1, 1.2])
            with pr3:
                signup_asthma = st.selectbox("Asthma", ASTHMA_OPTIONS, index=0, key="signup_asthma")
            with pr4:
                signup_eczema = st.toggle("Eczema", value=False, key="signup_eczema")
            with pr5:
                signup_family = st.toggle("Allergies in the family", value=False, key="signup_family")

            tg1, tg2, tg3 = st.columns(3)
            with tg1:
                signup_show_additives = st.toggle("Show additive notes", value=True, key="signup_show_additive_notes")
            with tg2:
                signup_show_weak = (
                    st.toggle("Show weak-evidence additives", value=False, key="signup_show_weak_additives")
                    if signup_show_additives else False
                )
            with tg3:
                signup_check_spelling = st.toggle("Check spelling", value=True, key="signup_check_spelling")

            # 3. Known allergens (EACH gets its own separate 1–3 severity slider immediately)
            st.markdown(
                signup_section_html(
                    "Known allergens",
                    "Select each allergen, then set its own reaction severity (1 = Mild, 2 = Moderate, 3 = Severe).",
                ),
                unsafe_allow_html=True,
            )
            signup_known = st.multiselect(
                "Known allergens",
                kb_mod.all_allergens(),
                format_func=kb_mod.pretty,
                key="signup_known_allergens",
            )
            known_rating_map: Dict[str, int] = {}
            standalone_signup_known = [
                k for k in sorted(signup_known) if k not in st.session_state["signup_other_matched"]
            ]
            if standalone_signup_known:
                for k in standalone_signup_known:
                    sk = f"signup_sev_{k}"
                    st.session_state.setdefault(sk, 2)
                    cur_r = int(st.session_state[sk])
                    st.markdown(
                        allergen_header_html(kb_mod.pretty(k), cur_r),
                        unsafe_allow_html=True,
                    )
                    known_rating_map[k] = int(
                        st.slider(
                            f"{kb_mod.pretty(k)} severity",
                            1, 3,
                            key=sk,
                            label_visibility="collapsed",
                            help=scale_help,
                        )
                    )
            else:
                st.markdown(
                    '<div class="alg-empty">No known allergens selected yet. Pick any above to rate each one separately from 1 to 3.</div>',
                    unsafe_allow_html=True,
                )

            # 4. Other allergens, groups, custom foods & additives (live Add + separate 1–3 sliders)
            st.markdown(
                signup_section_html(
                    "Other allergens, groups, and additives",
                    "Add comma-separated items, then set each item's own reaction severity (1–3).",
                ),
                unsafe_allow_html=True,
            )

            def _handle_signup_add() -> None:
                raw = st.session_state.get("signup_other_allergens", "")
                if not raw or not raw.strip():
                    return
                known_now = list(st.session_state.get("signup_known_allergens", []))
                existing_model = set(known_now) | set(st.session_state["signup_other_matched"].keys())
                for g in st.session_state["signup_other_groups"].values():
                    existing_model.update(g.get("members") or [])
                st.session_state["signup_other_messages"] = _resolve_into_interactive_state(
                    raw,
                    existing_model=existing_model,
                    matched_map=st.session_state["signup_other_matched"],
                    groups_map=st.session_state["signup_other_groups"],
                    custom_map=st.session_state["signup_other_custom"],
                    additives_map=st.session_state["signup_other_additives"],
                    pending_list=st.session_state["signup_other_pending"],
                    kb_mod=kb_mod,
                    tr_mod=tr_mod,
                )
                st.session_state["signup_other_allergens"] = ""

            in_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
            with in_col:
                signup_other_text = st.text_input(
                    "Other allergens, groups, custom foods, or additives",
                    placeholder="e.g. tree nuts, jackfruit, sulfite",
                    key="signup_other_allergens",
                    label_visibility="collapsed",
                )
            with btn_col:
                st.button("Add", key="signup_add_other", on_click=_handle_signup_add, use_container_width=True)

            for msg in st.session_state["signup_other_messages"]:
                if msg["type"] == "warning":
                    st.warning(msg["text"])
                else:
                    st.info(msg["text"])

            _render_pending_prompts(
                prefix="signup_",
                pending_list=st.session_state["signup_other_pending"],
                matched_map=st.session_state["signup_other_matched"],
                groups_map=st.session_state["signup_other_groups"],
                custom_map=st.session_state["signup_other_custom"],
                messages_list=st.session_state["signup_other_messages"],
                kb_mod=kb_mod,
                tr_mod=tr_mod,
            )

            has_any_other = any([
                st.session_state["signup_other_groups"],
                st.session_state["signup_other_matched"],
                st.session_state["signup_other_custom"],
                st.session_state["signup_other_additives"],
            ])
            if has_any_other:
                _render_bucket_rating_cards(
                    prefix="signup_",
                    groups_map=st.session_state["signup_other_groups"],
                    matched_map=st.session_state["signup_other_matched"],
                    custom_map=st.session_state["signup_other_custom"],
                    additives_map=st.session_state["signup_other_additives"],
                    kb_mod=kb_mod,
                    scale_help=scale_help,
                )

            # Sync ratings for any allergen present in both known & other_matched
            for k in signup_known:
                if k in st.session_state["signup_other_matched"]:
                    known_rating_map[k] = int(st.session_state["signup_other_matched"][k]["rating"])

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            create_clicked = st.button("Create account", type="primary", use_container_width=True)

            if create_clicked:
                if signup_other_text.strip():
                    st.error("Click 'Add' next to your other allergens first so you can set each item's severity level (1–3).")
                elif signup_password != signup_password_confirm:
                    st.error("Passwords do not match.")
                else:
                    profile_payload = {
                        "age": int(signup_age),
                        "sex": signup_sex,
                        "asthma_level": ASTHMA_LABEL_TO_LEVEL[signup_asthma],
                        "eczema": bool(signup_eczema),
                        "family_history_allergy": bool(signup_family),
                        "show_additive_notes": bool(signup_show_additives),
                        "show_weak_additives": bool(signup_show_weak_if_enabled(signup_show_additives, signup_show_weak)),
                        "check_spelling": bool(signup_check_spelling),
                    }
                    try:
                        new_uid = create_user(
                            signup_username,
                            signup_name,
                            signup_password,
                            profile_payload,
                            allergens=_build_allergen_rows(
                                list(signup_known),
                                known_rating_map,
                                st.session_state["signup_other_matched"],
                                st.session_state["signup_other_groups"],
                                kb_mod.pretty,
                            ),
                            groups=_groups_dict_to_list(st.session_state["signup_other_groups"]),
                            custom_allergens=_custom_dict_to_list(st.session_state["signup_other_custom"]),
                            additive_sensitivities=_additives_dict_to_list(st.session_state["signup_other_additives"]),
                        )
                    except (DuplicateUsernameError, AccountValidationError) as exc:
                        st.error(str(exc))
                    else:
                        acct = load_user_account(new_uid)
                        _clear_user_session_keys()
                        st.session_state["auth_user_id"] = new_uid
                        if acct is not None:
                            seed_session_from_account(acct)
                        st.rerun()


def signup_show_weak_if_enabled(show_additives: bool, show_weak: bool) -> bool:
    return bool(show_weak) if show_additives else False


def render_sidebar_account_header(account: Mapping[str, Any]) -> None:
    """Render the logged-in user card with avatar, summary chips, Edit and Logout."""
    st.markdown(auth_theme_css(), unsafe_allow_html=True)
    prof = account.get("profile") or {}
    asthma_lbl = ASTHMA_LEVEL_TO_LABEL.get(prof.get("asthma_level"), "Not sure")
    n_allergens = len(account.get("allergens") or [])
    n_custom = len(account.get("custom_allergens") or [])
    n_additives = len(account.get("additive_sensitivities") or [])
    chips = [f"Age {prof.get('age', 25)}", f"Asthma: {asthma_lbl}"]
    if n_allergens:
        chips.append(f"{n_allergens} allergen{'s' if n_allergens != 1 else ''}")
    if n_custom:
        chips.append(f"{n_custom} custom")
    if n_additives:
        chips.append(f"{n_additives} additive{'s' if n_additives != 1 else ''}")
    chips_html = "".join(f'<span class="acct-chip">{_esc(c)}</span>' for c in chips)

    st.markdown(
        f"""
        <div class="acct-card">
          <div class="acct-top">
            <div class="acct-avatar" aria-hidden="true">{_esc(_initials(account.get('name', ''), account.get('username', '')))}</div>
            <div style="min-width:0">
              <div class="acct-name">{_esc(account.get('name', ''))}</div>
              <div class="acct-handle">@{_esc(account.get('username', ''))}</div>
            </div>
          </div>
          <div class="acct-chips">{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns(2)
    with b1:
        edit_label = "Close edit" if st.session_state.get("sidebar_editing", False) else "Edit"
        if st.button(edit_label, key="sidebar_edit_profile", use_container_width=True):
            now_editing = not st.session_state.get("sidebar_editing", False)
            st.session_state["sidebar_editing"] = now_editing
            if not now_editing:
                _clear_edit_session_keys()
            st.session_state.pop("sidebar_edit_error", None)
            st.session_state.pop("sidebar_edit_success", None)
            st.rerun()
    with b2:
        if st.button("Logout", key="sidebar_logout", use_container_width=True):
            logout_current_user()
            st.rerun()
    if st.session_state.get("sidebar_edit_success"):
        st.success(st.session_state.pop("sidebar_edit_success"))


def render_sidebar_edit_panel(
    account: Mapping[str, Any],
    kb_mod: Any,
    tr_mod: Any,
    scale_help: str,
) -> None:
    """Render the live sidebar Edit panel with separate 1–3 sliders, Save, and Cancel."""
    uid = int(account["user_id"])
    if st.session_state.get("edit_initialized_for") != uid:
        _init_edit_session_from_account(account, kb_mod)

    st.markdown(
        side_section_html("Edit account and profile", f"Username: @{account['username']} (fixed)"),
        unsafe_allow_html=True,
    )
    if st.session_state.get("sidebar_edit_error"):
        st.error(st.session_state["sidebar_edit_error"])

    edit_name = st.text_input("Name", key="edit_name")
    edit_age = st.number_input("Age", min_value=0, max_value=110, step=1, key="edit_age")
    edit_sex = st.radio("Sex", SEX_OPTIONS, horizontal=True, key="edit_sex")
    edit_asthma = st.selectbox("Asthma", ASTHMA_OPTIONS, key="edit_asthma")
    t1, t2 = st.columns(2)
    with t1:
        edit_eczema = st.toggle("Eczema", key="edit_eczema")
    with t2:
        edit_family = st.toggle("Family allergies", key="edit_family")

    st.markdown(side_section_html("Display preferences"), unsafe_allow_html=True)
    edit_show_additives = st.toggle("Show additive notes", key="edit_show_additive_notes")
    edit_show_weak = (
        st.toggle("Also show weak-evidence additives", key="edit_show_weak_additives")
        if edit_show_additives else False
    )
    edit_check_spelling = st.toggle("Check spelling", key="edit_check_spelling")

    st.markdown(
        side_section_html("Known allergens", "Rate each allergen separately (1–3)."),
        unsafe_allow_html=True,
    )
    edit_known = st.multiselect(
        "Known allergens",
        kb_mod.all_allergens(),
        format_func=kb_mod.pretty,
        key="edit_known_allergens",
        label_visibility="collapsed",
    )
    known_rating_map: Dict[str, int] = {}
    edit_other_matched = st.session_state["edit_other_matched"]
    for k in sorted(edit_known):
        if k in edit_other_matched:
            continue
        sk = f"edit_sev_{k}"
        st.session_state.setdefault(sk, 2)
        cur_r = int(st.session_state[sk])
        st.markdown(allergen_header_html(kb_mod.pretty(k), cur_r), unsafe_allow_html=True)
        known_rating_map[k] = int(
            st.slider(
                f"{kb_mod.pretty(k)} rating",
                1, 3,
                key=sk,
                label_visibility="collapsed",
                help=scale_help,
            )
        )

    st.markdown(
        side_section_html("Other allergens & additives", "Add items, then set each rating (1–3)."),
        unsafe_allow_html=True,
    )

    def _handle_edit_add() -> None:
        raw = st.session_state.get("edit_add_more", "")
        if not raw or not raw.strip():
            return
        known_now = list(st.session_state.get("edit_known_allergens", []))
        existing_model = set(known_now) | set(st.session_state["edit_other_matched"].keys())
        for g in st.session_state["edit_other_groups"].values():
            existing_model.update(g.get("members") or [])
        st.session_state["edit_other_messages"] = _resolve_into_interactive_state(
            raw,
            existing_model=existing_model,
            matched_map=st.session_state["edit_other_matched"],
            groups_map=st.session_state["edit_other_groups"],
            custom_map=st.session_state["edit_other_custom"],
            additives_map=st.session_state["edit_other_additives"],
            pending_list=st.session_state["edit_other_pending"],
            kb_mod=kb_mod,
            tr_mod=tr_mod,
        )
        st.session_state["edit_add_more"] = ""

    in_col, btn_col = st.columns([3.2, 1.1], vertical_alignment="bottom")
    with in_col:
        add_more_text = st.text_input(
            "Add more allergens or additives",
            placeholder="e.g. sesame, mushroom, sulfite",
            key="edit_add_more",
            label_visibility="collapsed",
        )
    with btn_col:
        st.button("Add", key="edit_add_btn", on_click=_handle_edit_add, use_container_width=True)

    for msg in st.session_state["edit_other_messages"]:
        if msg["type"] == "warning":
            st.warning(msg["text"])
        else:
            st.info(msg["text"])

    _render_pending_prompts(
        prefix="edit_",
        pending_list=st.session_state["edit_other_pending"],
        matched_map=edit_other_matched,
        groups_map=st.session_state["edit_other_groups"],
        custom_map=st.session_state["edit_other_custom"],
        messages_list=st.session_state["edit_other_messages"],
        kb_mod=kb_mod,
        tr_mod=tr_mod,
    )

    _render_bucket_rating_cards(
        prefix="edit_",
        groups_map=st.session_state["edit_other_groups"],
        matched_map=edit_other_matched,
        custom_map=st.session_state["edit_other_custom"],
        additives_map=st.session_state["edit_other_additives"],
        kb_mod=kb_mod,
        scale_help=scale_help,
    )

    for k in edit_known:
        if k in edit_other_matched:
            known_rating_map[k] = int(edit_other_matched[k]["rating"])

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    s_col, c_col = st.columns(2)
    with s_col:
        save_clicked = st.button("Save", type="primary", key="edit_save_btn", use_container_width=True)
    with c_col:
        cancel_clicked = st.button("Cancel", key="edit_cancel_btn", use_container_width=True)

    if cancel_clicked:
        st.session_state["sidebar_editing"] = False
        st.session_state.pop("sidebar_edit_error", None)
        _clear_edit_session_keys()
        seed_session_from_account(account)
        st.rerun()

    if save_clicked:
        if add_more_text.strip():
            st.session_state["sidebar_edit_error"] = (
                "Click 'Add' next to your new allergens first so you can set each item's severity level (1–3)."
            )
            st.rerun()
        profile_payload = {
            "age": int(edit_age),
            "sex": edit_sex,
            "asthma_level": ASTHMA_LABEL_TO_LEVEL[edit_asthma],
            "eczema": bool(edit_eczema),
            "family_history_allergy": bool(edit_family),
            "show_additive_notes": bool(edit_show_additives),
            "show_weak_additives": bool(signup_show_weak_if_enabled(edit_show_additives, edit_show_weak)),
            "check_spelling": bool(edit_check_spelling),
        }
        try:
            update_user_account(
                uid,
                name=edit_name,
                profile=profile_payload,
                allergens=_build_allergen_rows(
                    list(edit_known),
                    known_rating_map,
                    edit_other_matched,
                    st.session_state["edit_other_groups"],
                    kb_mod.pretty,
                ),
                groups=_groups_dict_to_list(st.session_state["edit_other_groups"]),
                custom_allergens=_custom_dict_to_list(st.session_state["edit_other_custom"]),
                additive_sensitivities=_additives_dict_to_list(st.session_state["edit_other_additives"]),
            )
        except AccountValidationError as exc:
            st.session_state["sidebar_edit_error"] = str(exc)
            st.rerun()
        else:
            refreshed = load_user_account(uid)
            st.session_state["sidebar_editing"] = False
            st.session_state.pop("sidebar_edit_error", None)
            _clear_edit_session_keys()
            if refreshed is not None:
                seed_session_from_account(refreshed)
            st.session_state["sidebar_edit_success"] = "Saved your profile."
            st.rerun()


def persist_live_sidebar_state(
    account: Mapping[str, Any],
    *,
    profile_payload: Mapping[str, Any],
    chosen_keys: List[str],
    chosen_ratings: Mapping[str, int],
    other_matched: Mapping[str, Mapping[str, Any]],
    other_groups: Mapping[str, Mapping[str, Any]],
    other_custom: Mapping[str, Mapping[str, Any]],
    other_additives: Mapping[str, Mapping[str, Any]],
    pretty_fn: Callable[[str], str],
) -> None:
    """Persist live sidebar edits back to SQLite when any tracked value changes."""
    uid = int(account["user_id"])
    new_allergens = _build_allergen_rows(chosen_keys, chosen_ratings, other_matched, other_groups, pretty_fn)
    new_groups = _groups_dict_to_list(other_groups)
    new_custom = _custom_dict_to_list(other_custom)
    new_additives = _additives_dict_to_list(other_additives)

    cur_prof = account.get("profile") or {}
    prof_changed = any(
        cur_prof.get(k) != (int(v) if isinstance(v, bool) else v)
        for k, v in profile_payload.items()
    )
    allergens_changed = sorted(
        (r["allergen_key"], r["display_name"], int(r["rating"]), r["source"])
        for r in (account.get("allergens") or [])
    ) != sorted(
        (r["allergen_key"], r["display_name"], int(r["rating"]), r["source"])
        for r in new_allergens
    )
    groups_changed = sorted(
        (g["group_key"], g["display_name"], int(g["rating"]), tuple(g["members"]), tuple(g["all_members"]))
        for g in (account.get("groups") or [])
    ) != sorted(
        (g["group_key"], g["display_name"], int(g["rating"]), tuple(g["members"]), tuple(g["all_members"]))
        for g in new_groups
    )
    custom_changed = sorted(
        (c["custom_key"], c["display_name"], c["clean_term"], int(c["rating"]))
        for c in (account.get("custom_allergens") or [])
    ) != sorted(
        (c["custom_key"], c["display_name"], c["clean_term"], int(c["rating"]))
        for c in new_custom
    )
    additives_changed = sorted(
        (a["additive_id"], a["additive_name"], a["clean_term"])
        for a in (account.get("additive_sensitivities") or [])
    ) != sorted(
        (a["additive_id"], a["additive_name"], a["clean_term"])
        for a in new_additives
    )
    if prof_changed or allergens_changed or groups_changed or custom_changed or additives_changed:
        update_user_account(
            uid,
            profile=profile_payload,
            allergens=new_allergens,
            groups=new_groups,
            custom_allergens=new_custom,
            additive_sensitivities=new_additives,
        )
