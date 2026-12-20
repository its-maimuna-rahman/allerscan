"""
Phase 10 regression tests: Profile entry, term resolver, group assembly, provisional protection.
Closes: A-M8, A-M9, B-M12, B-M13, B-M14, B-M18, B-L19, C-M2, C-M3.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import allergen_kb as kb
import pipeline as pl
import spelling_corrector as sc
import term_resolver as tr


# ---------------------------------------------------------------------------
# B-M12: Balanced brackets stripped BEFORE comma split and length check
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw_text", [
    "peanut (contains milk, egg)",
    "peanut (milk, egg)",
    "peanut [note, x]",
    "peanut (severe)",
    "peanut (this is a very long parenthetical allergy note exceeding forty characters easily)",
])
def test_b_m12_bracketed_input_preserves_allergen(raw_text):
    res = tr.resolve_terms(raw_text)
    assert len(res) == 1, f"Expected 1 item for {raw_text!r}, got {res}"
    assert res[0].status == "matched"
    assert res[0].matched_keys == ["peanut"]


# ---------------------------------------------------------------------------
# B-M13: Accented, non-Latin, smart-quote terms normalized & routed to glossary
# ---------------------------------------------------------------------------
def test_b_m13_accented_smart_quotes_and_non_latin():
    # Accented Latin & smart quotes resolve (not rejected!)
    for term in ["café", "sésame", "lácteos", "crème fraîche", "devil\u2019s food"]:
        res = tr.resolve_terms(term)
        assert len(res) == 1
        assert res[0].status != "rejected", f"{term!r} was unexpectedly rejected: {res[0].message}"

    assert tr.resolve_terms("sésame")[0].matched_keys == ["sesame_seed"]
    assert tr.resolve_terms("lácteos")[0].matched_keys == ["cow_milk"]
    assert tr.resolve_terms("crème fraîche")[0].matched_keys == ["cow_milk"]

    # Non-Latin terms routed through multilingual glossary
    zh = tr.resolve_terms("牛奶")
    assert zh[0].status == "matched" and zh[0].matched_keys == ["cow_milk"]
    ru = tr.resolve_terms("арахис")
    assert ru[0].status == "matched" and ru[0].matched_keys == ["peanut"]

    # Digits and symbols are still rejected
    for bad in ["peanut123", "milk!", "@@@"]:
        res = tr.resolve_terms(bad)
        assert all(r.status == "rejected" for r in res)


# ---------------------------------------------------------------------------
# B-M14 & B-L19: Custom matcher rating=None, multi-word glued/hyphen, fractional rating
# ---------------------------------------------------------------------------
def test_b_m14_custom_matcher_none_rating_and_multiword():
    customs = {"custom_peanut_butter": {"key": "custom_peanut_butter", "display_name": "Peanut Butter", "clean_term": "peanut_butter", "rating": None}}
    for label in ["peanut butter", "peanut-butter", "peanutbutter", "Peanut  Butter", "peannt butter"]:
        hits = tr.match_custom_allergens(customs, f"water, {label}, salt")
        assert len(hits) == 1, f"Missed {label!r}"
        assert hits[0]["rating"] == 2


def test_b_l19_fractional_rating_consistent_across_pipeline():
    assert pl.parse_profile("peanut:2.9") == {"peanut": 3.0}
    assert pl._clean_profile("peanut:2.9") == "peanut:3"

    p_sci = pl.parse_profile("peanut:1e2")
    assert np.isnan(p_sci["peanut"])
    assert pl._clean_profile("peanut:1e2") == "peanut:"

    p_neg = pl.parse_profile("peanut:-1")
    assert np.isnan(p_neg["peanut"])
    assert pl._clean_profile("peanut:-1") == "peanut:"


# ---------------------------------------------------------------------------
# C-M2: US colour additive names protected from '&' split & resolved as additive
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("colour", [
    "Yellow 5",
    "Red 40",
    "FD&C Yellow No. 5",
    "FD&C Red No. 40",
    "Blue 1",
])
def test_c_m2_us_colour_additives_resolve(colour):
    res = tr.resolve_terms(colour)
    assert len(res) == 1, f"Expected 1 item for {colour!r}, got {res}"
    assert res[0].status == "additive", f"Expected additive for {colour!r}, got {res[0]}"


# ---------------------------------------------------------------------------
# A-M8 & B-M18: Group/profile assembly, overlapping groups, uncheck keeps individual
# ---------------------------------------------------------------------------
def test_a_m8_and_b_m18_group_assembly_and_enrolment():
    # Repeated group deduplicated to one group
    r_dup = tr.resolve_terms("tree nuts, tree nuts")
    assert sum(1 for item in r_dup if item.status == "group") == 1

    # Enrolment: milk / dairy checks cow/goat/sheep/buffalo and lists camel/mare/donkey/yak unchecked
    for term in ("milk", "dairy"):
        rm = tr.resolve_terms(term)[0]
        assert rm.status == "group"
        assert set(rm.matched_keys) == {"cow_milk", "goat_milk", "sheep_milk", "buffalo_milk"}
        assert {"camel_milk", "mare_milk", "donkey_milk", "yak_milk"}.issubset(set(rm.all_members))

    # Enrolment: beans -> legume group with all 7 members
    rb = tr.resolve_terms("beans")[0]
    assert rb.status == "group"
    assert set(rb.matched_keys) == set(kb.GROUPS["legume"])

    # Re-adding a group merges without wiping existing rating or unchecks
    groups = {}
    tr.merge_group_entry(groups, "Tree nuts", "Tree nuts", ["almond", "cashew"], ["almond", "cashew", "walnut"], default_rating=3)
    groups["Tree nuts"]["members"] = ["almond"]  # user unchecked cashew
    tr.merge_group_entry(groups, "Tree nuts", "Tree nuts", ["almond", "cashew", "walnut"], ["almond", "cashew", "walnut"], default_rating=2)
    assert groups["Tree nuts"]["rating"] == 3
    assert groups["Tree nuts"]["members"] == ["almond"]

    # Overlapping groups (seafood=1 vs shellfish=3) take HIGHER rating + emit note
    overlap_groups = {
        "Seafood": {"display_name": "Seafood", "members": ["shrimp", "salmon"], "all_members": ["shrimp", "salmon"], "rating": 1},
        "Shellfish": {"display_name": "Shellfish", "members": ["shrimp", "crab"], "all_members": ["shrimp", "crab"], "rating": 3},
    }
    structured, flat, notes = tr.assemble_profile({}, {}, overlap_groups)
    assert flat["shrimp"] == 3
    assert {"group:Seafood", "group:Shellfish"}.issubset(structured["shrimp"]["sources"])
    assert any("Shrimp" in n and "3" in n for n in notes)

    # B-M18: cashew selected in Known allergens + tree nuts group -> uncheck cashew in group -> cashew STAYS!
    tree_group = {
        "Tree nuts": {
            "display_name": "Tree nuts",
            "all_members": list(kb.GROUPS["tree_nut"]),
            "members": [m for m in kb.GROUPS["tree_nut"] if m != "cashew"],
            "rating": 2,
        }
    }
    structured_b, flat_b, _ = tr.assemble_profile({"cashew": 3}, {}, tree_group)
    assert "cashew" in flat_b
    assert flat_b["cashew"] == 3
    assert structured_b["cashew"]["sources"] == {"individual"}


# ---------------------------------------------------------------------------
# A-M9: Provisional protection, multi-word typos, fuzzy group, protected words, dedupe/cap
# ---------------------------------------------------------------------------
def test_a_m9_multiword_fuzzy_group_protected_words_and_dedupe():
    # Multi-word typos & chocolate typo get suggestions
    assert tr.resolve_terms("peannt butter")[0].status == "suggestions"
    assert tr.resolve_terms("peannt butter")[0].suggestions[0]["key"] == "peanut"

    assert tr.resolve_terms("egg whte")[0].status == "suggestions"
    assert tr.resolve_terms("egg whte")[0].suggestions[0]["key"] == "chicken_egg"

    r_choc = tr.resolve_terms("choclate")[0]
    assert r_choc.status == "suggestions"
    assert r_choc.suggestions[0]["key"] == "cocoa"

    # Fuzzy group lookup: shellfih -> Shellfish group (not shrimp!)
    r_sh = tr.resolve_terms("shellfih")[0]
    assert r_sh.status == "suggestions"
    assert r_sh.suggestions[0].get("is_group") is True
    assert "shellfish" in r_sh.suggestions[0]["name"].lower()

    # Protected / real words NEVER suggested in suggest_name
    for innocent in ("pearl", "mild", "bean", "been", "core", "code", "oath"):
        assert sc.suggest_name(innocent) == [], f"Unexpected suggestion for {innocent!r}: {sc.suggest_name(innocent)}"

    # Provisional protection: penut, milkk, sesami active BEFORE any click!
    pending = []
    for typo in ("penut", "milkk", "sesami"):
        item = tr.resolve_terms(typo)[0]
        assert item.status == "suggestions"
        tr.add_pending_item(pending, item.to_dict(), max_pending=10)
    structured, flat, _ = tr.assemble_profile({}, {}, {}, other_pending=pending)
    assert "peanut" in flat and structured["peanut"]["provisional"] is True
    assert "cow_milk" in flat and structured["cow_milk"]["provisional"] is True
    assert "sesame_seed" in flat and structured["sesame_seed"]["provisional"] is True

    # Dedupe & cap at 10: adding 'penut' 20x produces 1 prompt
    p_list = []
    penut_dict = tr.resolve_terms("penut")[0].to_dict()
    for _ in range(20):
        tr.add_pending_item(p_list, penut_dict, max_pending=10)
    assert len(p_list) == 1

    # Cap at 10 distinct pending items
    for i in range(15):
        tr.add_pending_item(p_list, {"status": "suggestions", "clean_term": f"item_{i}", "suggestions": [{"key": f"k_{i}"}]}, max_pending=10)
    assert len(p_list) == 10


# ---------------------------------------------------------------------------
# C-M3: max_custom=15 enforcement and rating preservation (unit + AppTest)
# ---------------------------------------------------------------------------
def test_c_m3_custom_cap_and_preserve_existing_rating():
    customs = {f"custom_f{i}": {"key": f"custom_f{i}", "display_name": f"F{i}", "clean_term": f"f{i}", "rating": 3} for i in range(15)}
    ok_new, err_new = tr.add_custom_entry_safe(customs, "custom_extra", "Extra", "extra", max_custom=15)
    assert ok_new is False and "15" in (err_new or "")
    assert "custom_extra" not in customs

    # Re-adding existing custom preserves rating 3
    ok_ex, _ = tr.add_custom_entry_safe(customs, "custom_f0", "F0", "f0", default_rating=2, max_custom=15)
    assert ok_ex is True and customs["custom_f0"]["rating"] == 3

    # Existing matched rating 3 preserved on pending accept
    matched = {"peanut": {"name": "Peanut", "rating": 3}}
    tr.add_matched_entry_safe(matched, "peanut", "Peanut", default_rating=2)
    assert matched["peanut"]["rating"] == 3


def test_app_provisional_protection_and_c_m3_in_apptest():
    from tests.conftest import open_authed_app

    at = open_authed_app(ROOT / "app.py")
    assert not at.exception

    # Inject pending suggestion for 'penut' (simulating user typing 'penut' without clicking Yes yet)
    penut_item = tr.resolve_terms("penut")[0].to_dict()
    at.session_state["other_pending"] = [penut_item]
    # Also test C-M3 rating preservation when peanut is already rated 3
    at.session_state["other_matched"] = {"peanut": {"name": "Peanut", "rating": 3}}
    at.run()
    assert not at.exception

    # Click 'Did you mean Peanut?' -> rating must stay 3, not reset to 2
    for btn in at.button:
        if btn.key and btn.key.startswith("sug_acc_"):
            btn.click()
            break
    at.run()
    assert not at.exception
    assert at.session_state["other_matched"]["peanut"]["rating"] == 3
