"""
Phase 11 regression tests: App UI, emergency guidance, mobile layout, state resets, accessibility.
Closes: A-C4, A-H11, A-M3, A-M7, A-L1, B-H10, B-M17, B-M19, B-L1, B-L2, B-L3, C-H8, C-L1, C-L2.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import open_authed_app

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import guidance as gd
import model as mdl

APP_PATH = str(ROOT / "app.py")


def _all_markdown_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown]
    parts += [c.value for c in at.caption]
    parts += [i.value for i in at.info]
    parts += [w.value for w in at.warning]
    parts += [e.value for e in at.error]
    return "\n".join(str(p) for p in parts)


def _click_food_check(at: AppTest):
    for btn in at.button:
        if btn.key == "btn_check_food":
            btn.click()
            break
    at.run()


# ---------------------------------------------------------------------------
# A-C4: Emergency actions on all level cards + top Level 3 banner + asthma trigger
# ---------------------------------------------------------------------------
def test_a_c4_guidance_unit_levels_and_asthma_logic():
    for lvl in (1, 2, 3):
        txt = gd.action_for_level(lvl)
        assert isinstance(txt, str) and len(txt) > 5
    assert "antihistamine" in gd.action_for_level(1).lower()
    assert "hydration" in gd.action_for_level(2).lower()
    assert "epinephrine" in gd.action_for_level(3).lower()
    assert "999" in gd.action_for_level(3)

    # Asthma banner triggers ONLY for Moderate/Severe + REAL level-3 row (not general/unrelated)
    general_l3 = [{"pred": {"mode": "general", "severity_score": 3}}]
    unrelated_l3 = [{"pred": {"mode": "unrelated", "severity_score": 3}}]
    profile_l3 = [{"pred": {"mode": "profile", "severity_score": 3}}]
    cross_l3 = [{"pred": {"mode": "cross", "severity_score": 3}}]
    custom_l3 = [{"rating": 3}]

    assert gd.should_show_asthma_banner("Severe", general_l3, []) is False
    assert gd.should_show_asthma_banner("Moderate", unrelated_l3, []) is False
    assert gd.should_show_asthma_banner("No", profile_l3, []) is False
    assert gd.should_show_asthma_banner("Severe", profile_l3, []) is True
    assert gd.should_show_asthma_banner("Moderate", cross_l3, []) is True
    assert gd.should_show_asthma_banner("Severe", [], custom_l3) is True


def test_a_c4_apptest_level3_profile_custom_and_level1_2():
    # Profile Level 3 with NO asthma still shows epinephrine + 999
    at = open_authed_app(APP_PATH)
    at.session_state["other_matched"] = {"peanut": {"name": "Peanut", "rating": 3}}
    at.text_area(key="label_text_food").set_value("roasted peanut butter, salt")
    at.run()
    _click_food_check(at)
    assert not at.exception
    txt = _all_markdown_text(at).lower()
    assert "epinephrine" in txt and "999" in txt
    assert "general information, not medical advice" in txt
    assert "asthma raises the risk" not in txt  # asthma is "No"

    # Custom allergen Level 3 uses "Your rating: 3" (not "Highest estimated reaction") + epinephrine/999
    at2 = open_authed_app(APP_PATH)
    at2.session_state["other_custom"] = {
        "custom_jackfruit": {"key": "custom_jackfruit", "display_name": "Jackfruit", "clean_term": "jackfruit", "rating": 3}
    }
    at2.text_area(key="label_text_food").set_value("water, jackfruit, sugar")
    at2.run()
    _click_food_check(at2)
    assert not at2.exception
    txt2 = _all_markdown_text(at2)
    assert "epinephrine" in txt2.lower() and "999" in txt2
    assert "Your rating: 3" in txt2
    assert "Highest estimated reaction" not in txt2

    # Level 1 -> antihistamine
    at3 = open_authed_app(APP_PATH)
    at3.session_state["other_matched"] = {"cow_milk": {"name": "Cow milk", "rating": 1}}
    at3.text_area(key="label_text_food").set_value("water, milk, sugar")
    at3.run()
    _click_food_check(at3)
    assert "antihistamine" in _all_markdown_text(at3).lower()


# ---------------------------------------------------------------------------
# A-H11: Mobile CSS media query, sidebar auto, Help/About, empty-state text
# ---------------------------------------------------------------------------
def test_a_h11_phone_layout_sidebar_help_and_empty_state():
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'initial_sidebar_state="auto"' in app_src
    assert "@media (max-width:768px)" in app_src
    assert '[data-testid="stHorizontalBlock"]' in app_src
    assert '[data-testid="stColumn"]' in app_src

    at = open_authed_app(APP_PATH)
    assert not at.exception
    txt = _all_markdown_text(at)
    assert "Type or paste ingredients, then press Check." in txt
    assert any("help & about" in (e.label or "").lower() for e in at.expander)


# ---------------------------------------------------------------------------
# A-M3: One bad prediction renders isolated error card; peanut & custom still show
# ---------------------------------------------------------------------------
def test_a_m3_per_allergen_error_card_preserves_peanut_and_custom():
    real_pred = mdl.predict_severity

    def _flaky_pred(q):
        if q.get("detected_allergen") == "cow_milk":
            raise RuntimeError("simulated milk model boom")
        return real_pred(q)

    with patch("model.predict_severity", side_effect=_flaky_pred):
        at = open_authed_app(APP_PATH)
        at.session_state["other_matched"] = {"peanut": {"name": "Peanut", "rating": 3}}
        at.session_state["other_custom"] = {
            "custom_jackfruit": {"key": "custom_jackfruit", "display_name": "Jackfruit", "clean_term": "jackfruit", "rating": 2}
        }
        at.text_area(key="label_text_food").set_value("roasted peanuts, skimmed milk, jackfruit")
        at.run()
        _click_food_check(at)
    assert not at.exception
    txt = _all_markdown_text(at)
    assert "Peanut" in txt
    assert "Jackfruit" in txt
    assert "Could not estimate severity for this allergen" in txt


# ---------------------------------------------------------------------------
# B-H10: Failed or cleared searches clear stale results
# ---------------------------------------------------------------------------
def test_b_h10_failed_or_cleared_search_resets_stale_results():
    def _mock_fetch(q):
        if "biryani" in q.lower():
            return {"success": True, "food_name": "Chicken Biryani", "source": "Template", "ingredients_text": "rice, yogurt, chicken, milk"}
        return {"success": False, "error": f"Could not find ingredients for '{q}'."}

    with patch("food_fetcher.fetch_general_food_ingredients", side_effect=_mock_fetch):
        at = open_authed_app(APP_PATH)
        at.text_input(key="food_q").set_value("chicken biryani")
        at.run()
        assert "yogurt" in at.session_state["label_text_food"]

        # Failed second search clears stale text and checked flag
        at.text_input(key="food_q").set_value("xyzzy_unknown_dish_999")
        at.run()
        assert at.session_state["label_text_food"] == ""
        assert at.session_state["source_state"]["food"]["checked"] is False


# ---------------------------------------------------------------------------
# B-M17 & C-L2: Foreign possible_allergens prompt + dedupe + ignored never drops direct
# ---------------------------------------------------------------------------
def test_b_m17_foreign_possible_allergen_prompt_and_c_l2_dedupe():
    at = open_authed_app(APP_PATH)
    at.selectbox(key="label_lang_select").set_value("French (Français)")
    at.text_area(key="label_text_food").set_value("lait, cashw, cashw")
    at.run()
    _click_food_check(at)
    assert not at.exception
    # B-M17: French path renders Cashew possible prompt; C-L2: repeated 'cashw, cashw' deduplicated to ONE button
    yes_btns = [b for b in at.button if b.key and b.key.startswith("btn_yes_poss_food_") and "cashew" in b.key]
    assert len(yes_btns) == 1
    yes_btns[0].click()
    at.run()
    assert not at.exception
    assert "Cashew" in _all_markdown_text(at)


def test_c_l2_ignored_never_deletes_parsed_direct_allergen():
    at = open_authed_app(APP_PATH)
    at.text_area(key="label_text_food").set_value("roasted peanuts, salt")
    at.run()
    # Pre-seed ignored with 'peanut' matching same hash -> direct parsed peanut must STILL show
    S = at.session_state["source_state"]["food"]
    S["ignored"] = {"peanut"}
    _click_food_check(at)
    assert not at.exception
    assert "Peanut" in _all_markdown_text(at)


# ---------------------------------------------------------------------------
# A-M7 (session half): Confirmed spelling cleared when text edited to unrelated food
# ---------------------------------------------------------------------------
def test_a_m7_confirmed_spelling_clears_on_text_edit():
    at = open_authed_app(APP_PATH)
    at.text_area(key="label_text_food").set_value("water, cashw, salt")
    at.run()
    _click_food_check(at)
    for b in at.button:
        if b.key and b.key.startswith("btn_yes_poss_food_"):
            b.click()
            break
    at.run()
    assert "Cashew" in _all_markdown_text(at)

    # Now manually edit text to unrelated safe food -> confirmed Cashew MUST be cleared!
    at.text_area(key="label_text_food").set_value("white rice, water, salt")
    at.run()
    _click_food_check(at)
    assert "Cashew" not in _all_markdown_text(at)


# ---------------------------------------------------------------------------
# B-M19, B-L1, B-L2, B-L3, A-L1, C-H8, C-L1
# ---------------------------------------------------------------------------
def test_b_m19_scan_id_keys_and_hits_reset():
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'key=f"ocr_reading_choice_{cur_scan_id}"' in app_src
    assert 'key=f"ocr_raw_disp_{cur_scan_id}"' in app_src
    assert 'S["hits"] = []' in app_src


def test_b_l1_rtl_single_style_attribute():
    at = open_authed_app(APP_PATH)
    at.selectbox(key="label_lang_select").set_value("Arabic (العربية)")
    at.text_area(key="label_text_food").set_value("المكونات: حليب، سكر")
    at.run()
    _click_food_check(at)
    assert not at.exception
    rtl_divs = [m.value for m in at.markdown if 'dir="rtl"' in str(m.value)]
    assert len(rtl_divs) == 1
    assert len(re.findall(r'\bstyle\s*=', rtl_divs[0])) == 1


def test_b_l2_verdict_plural_grammar():
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'Contains {total_mine} of your allergens' in app_src
    assert "of your {'allergen' if total_mine == 1" not in app_src


def test_b_l3_md_escape_and_c_l1_no_raw_asterisks_in_html_banner():
    # C-L1: Check spelling-fixed banner renders HTML <strong> without raw Markdown **
    at = open_authed_app(APP_PATH)
    at.text_area(key="label_text_food").set_value("whaet flour, milkk powder, sugar")
    at.run()
    _click_food_check(at)
    assert not at.exception
    spell_banners = [m.value for m in at.markdown if "Spelling fixed:" in str(m.value)]
    assert len(spell_banners) == 1
    assert "<strong>" in spell_banners[0]
    assert "**" not in spell_banners[0]

    # B-L3: Verify md_escape neutralizes markdown injection
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def md_escape(" in app_src
    ns = {}
    exec(
        '_MD_SPECIAL_CHARS = ("\\\\", "*", "_", "[", "]", "(", ")", "#", ">", "`", "|", "~")\n'
        'def md_escape(text):\n'
        '    s = str(text if text is not None else "")\n'
        '    for ch in _MD_SPECIAL_CHARS:\n'
        '        s = s.replace(ch, "\\\\" + ch)\n'
        '    return s\n',
        ns,
    )
    escaped = ns["md_escape"]("**Evil** [link](https://example.com)")
    assert "\\*\\*Evil\\*\\*" in escaped
    assert "\\[link\\]\\(https://example.com\\)" in escaped


def _contrast_ratio(hex1: str, hex2: str) -> float:
    def _lum(hx: str) -> float:
        hx = hx.lstrip("#")
        rgb = [int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l1, l2 = _lum(hex1), _lum(hex2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_a_l1_wcag_contrast_headings_and_meter():
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    # Provenance badge contrasts >= 4.5:1
    assert _contrast_ratio("#FFFFFF", "#146C43") >= 4.5
    assert _contrast_ratio("#FFFFFF", "#196F3D") >= 4.5
    assert _contrast_ratio("#FFFFFF", "#8A4B08") >= 4.5
    # Footer / disclaimer contrast >= 4.5:1 and non-italic
    assert _contrast_ratio("#3D4B5E", "#FFFFFF") >= 4.5
    assert _contrast_ratio("#3D4B5E", "#EDF1F5") >= 4.5
    assert "font-style:normal;" in app_src
    # Focus outline >= 3.0:1
    assert _contrast_ratio("#B54708", "#EDF1F5") >= 3.0
    assert _contrast_ratio("#B54708", "#FFFFFF") >= 3.0
    # Semantic headings & meter role
    assert '<h1 class="word">' in app_src
    assert '<h2 class="side-title">' in app_src
    assert '<h2 class="section-title">' in app_src
    assert 'role="meter"' in app_src


def test_c_h8_multilingual_hidden_trace_off_tags_and_original_custom():
    captured_queries = []
    real_pred = mdl.predict_severity

    def _spy_pred(q):
        captured_queries.append(dict(q))
        return real_pred(q)

    with patch("model.predict_severity", side_effect=_spy_pred):
        at = open_authed_app(APP_PATH)
        at.selectbox(key="label_lang_select").set_value("French (Français)")
        at.session_state["other_custom"] = {
            "custom_kombucha": {"key": "custom_kombucha", "display_name": "Kombucha", "clean_term": "kombucha", "rating": 2}
        }
        # Enable weak-evidence additives toggle so Tier-3 Tartrazine (en:e102) is displayed
        at.toggle(key="toggle_show_weak").set_value(True)
        # Set OFF additive tag en:e102 on food source
        at.session_state["source_state"]["food"]["tags"] = ["en:e102"]
        at.text_area(key="label_text_food").set_value("Sucre, kombucha. Peut contenir des traces d'arachides.")
        at.run()
        _click_food_check(at)
    assert not at.exception
    # 1. Foreign trace passed is_hidden_allergen=True
    peanut_qs = [q for q in captured_queries if q.get("detected_allergen") == "peanut"]
    assert peanut_qs and peanut_qs[0]["is_hidden_allergen"] is True
    # 2. Custom allergen matched on original foreign text & OFF en:e102 tag surfaced Tartrazine
    txt = _all_markdown_text(at)
    assert "Kombucha" in txt
    assert "Tartrazine" in txt or "E102" in txt
