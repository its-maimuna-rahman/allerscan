"""
Single source of truth for severity-tier action guidance and emergency banners (Phase 11 / A-C4).

Used by app.py on every card that shows a severity level (profile, profile_match_only,
cross, general, and custom allergen) and for top-of-results Level 3 and asthma alerts.
"""
from __future__ import annotations

import html as _html
from typing import Any, Dict, Sequence

LEVEL_ACTIONS: Dict[int, str] = {
    1: "Oral antihistamine. Monitor.",
    2: "Antihistamine. Close supervision. Oral hydration.",
    3: "Use epinephrine (EpiPen) now and call emergency services: 911 / 999 / 112.",
}

ACTION_FOOTER = (
    "General information, not medical advice. Follow your own doctor's emergency plan."
)

ASTHMA_BANNER_TEXT = (
    "Asthma raises the risk of a severe reaction. If symptoms start, use your epinephrine "
    "and call emergency services. Talk to your doctor about your emergency plan."
)


def action_for_level(level: int) -> str:
    """Return the emergency/action text for severity level 1, 2, or 3."""
    try:
        lvl = int(level)
    except (TypeError, ValueError):
        lvl = 2
    lvl = max(1, min(3, lvl))
    return LEVEL_ACTIONS[lvl]


def action_block_html(level: int) -> str:
    """HTML action block rendered inside every card that displays a severity level."""
    lvl = max(1, min(3, int(level)))
    action = _html.escape(action_for_level(lvl))
    footer = _html.escape(ACTION_FOOTER)
    border = "#A8183A" if lvl == 3 else ("#B5650D" if lvl == 2 else "#1F6F50")
    bg = "#FDF0F3" if lvl == 3 else ("#FEF7EC" if lvl == 2 else "#EEF7F2")
    return (
        f'<div class="guidance-box" style="margin-top:10px;padding:8px 10px;'
        f'border-left:4px solid {border};background:{bg};border-radius:4px;'
        f'font-size:0.86rem;line-height:1.38;color:#1B2A41;">'
        f'<div><strong>Action (Level {lvl}):</strong> {action}</div>'
        f'<div style="font-size:0.78rem;color:#3D4B5E;margin-top:4px;">{footer}</div>'
        f'</div>'
    )


def level3_banner_html() -> str:
    """Top-of-results red emergency banner shown whenever any Level 3 result is present."""
    action = _html.escape(LEVEL_ACTIONS[3])
    footer = _html.escape(ACTION_FOOTER)
    return (
        f'<div id="emergency-guidance" role="alert" style="background-color:#A8183A;color:#FFFFFF;'
        f'padding:14px 18px;border-radius:8px;margin:10px 0 14px 0;line-height:1.45;">'
        f'<div style="font-weight:800;font-size:1.05rem;margin-bottom:4px;">'
        f'Severe Reaction Guidance (Level 3)</div>'
        f'<div style="font-size:0.98rem;">{action}</div>'
        f'<div style="font-size:0.82rem;margin-top:6px;opacity:0.95;">{footer}</div>'
        f'</div>'
    )


def asthma_banner_html() -> str:
    """Asthma safety banner shown only for Moderate/Severe asthma + real Level 3 match."""
    text = _html.escape(ASTHMA_BANNER_TEXT)
    return (
        f'<div role="alert" style="background-color:#FDF3E7;border-left:5px solid #B54708;'
        f'color:#1B2A41;padding:12px 16px;border-radius:6px;margin:12px 0;font-size:0.92rem;line-height:1.45;">'
        f'<strong>Asthma safety note:</strong> {text}</div>'
    )


def should_show_asthma_banner(
    asthma_choice: str,
    rows: Sequence[Dict[str, Any]],
    custom_hits: Sequence[Dict[str, Any]],
) -> bool:
    """
    A-C4: Trigger ONLY when the user has Moderate/Severe asthma AND a REAL level-3 row
    (direct match, profile_match_only, cross >= threshold in user's profile, or custom rating 3).
    Never triggers for hypothetical 'general' or 'unrelated' rows.
    """
    if asthma_choice not in ("Moderate", "Severe"):
        return False
    for r in rows or ():
        pred = r.get("pred") or {}
        if pred.get("mode") in ("profile", "profile_match_only", "cross") and pred.get("severity_score") == 3:
            return True
    for c in custom_hits or ():
        if c.get("rating") == 3:
            return True
    return False
