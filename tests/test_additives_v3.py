"""
Phase 6 regression & verification tests for Food Additives (closes A-H5, A-L5,
B-M5, B-M6, B-M9, B-M10, B-M11, B-L15, B-L18, C-H3, C-H4, C-M1; A-M3 & C-H8 tags halves).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import additive_detector as ad
from multilingual_fusion import analyze_multilingual_label
from verification_evidence import SUPPORTED_LANGUAGES


# ===========================================================================
# 1. A-H5 — E-number + space + next word must not eat next word's first letter
# ===========================================================================
@pytest.mark.parametrize("text,expected_id", [
    ("E220 preservative, sugar", "sulfites"),
    ("E102 sugar", "tartrazine"),
    ("INS 102 colour", "tartrazine"),
    ("e102 sugar", "tartrazine"),
    ("E621 and flavour", "msg"),
    ("E102, sugar", "tartrazine"),
    ("E160b", "annatto"),
    ("E150a", "caramel_plain"),
    ("E 102", "tartrazine"),
    ("E-102", "tartrazine"),
])
def test_a_h5_e_number_followed_by_word(text, expected_id):
    res = ad.detect_additives(text)
    ids = {m.additive_id for m in res}
    assert expected_id in ids, f"A-H5 missed {expected_id} in {text!r}: got {ids}"


# ===========================================================================
# 2. A-L5 — Negation reorder, SO2, CI19140, E322 lecithin, fake codes rejected
# ===========================================================================
def test_a_l5_negation_reorder_so2_ci19140_e322_and_controls():
    assert ad.detect_additives("This product does not contain tartrazine.") == []
    assert ad.detect_additives("This product never contains tartrazine.") == []

    assert "sulfites" in {m.additive_id for m in ad.detect_additives("SO2")}
    assert "sulfites" in {m.additive_id for m in ad.detect_additives("sulphur dioxide")}
    assert "sulfites" in {m.additive_id for m in ad.detect_additives("sulfur dioxide")}
    assert "tartrazine" in {m.additive_id for m in ad.detect_additives("CI19140")}

    # E322 / lecithin record (tier 2, source depends note)
    r_e322 = ad.detect_additives("E322")
    assert [m.additive_id for m in r_e322] == ["lecithin"]
    assert r_e322[0].tier == 2
    assert "source depends" in (r_e322[0].data.get("note", "") + " " + r_e322[0].data.get("description", "")).lower()
    assert "lecithin" in {m.additive_id for m in ad.detect_additives("lecithin")}

    # Fake codes still rejected
    assert ad.detect_additives("E12, E1234, XE102") == []
    # Existing US colour & OCR controls still work
    assert "tartrazine" in {m.additive_id for m in ad.detect_additives("Yellow #5")}
    assert "allura_red" in {m.additive_id for m in ad.detect_additives("Red 40")}
    assert "tartrazine" in {m.additive_id for m in ad.detect_additives("FD&C Yellow No. 5")}
    assert "tartrazine" in {m.additive_id for m in ad.detect_additives("E1O2")}


# ===========================================================================
# 3. B-M5 — Native additive names across all 19 languages
# ===========================================================================
def test_b_m5_names_i18n_schema_and_native_detection():
    data = ad.load_additive_data(force_reload=True)
    for item in data["additives"]:
        assert item.get("names_i18n_review") == "needs_native_review"
        i18n = item.get("names_i18n")
        assert isinstance(i18n, dict)
        for lg in SUPPORTED_LANGUAGES:
            assert lg in i18n, f"{item['id']} missing names_i18n[{lg}]"

    # Native names without any E-number
    for native_txt, exp_id in [
        ("Zutaten: Wasser, Natriumbenzoat", "benzoates"),
        ("Ingrédients: eau, benzoate de sodium", "benzoates"),
        ("Ingredientes: agua, benzoato de sodio", "benzoates"),
        ("المكونات: ماء، بنزوات الصوديوم", "benzoates"),
        ("सामग्री: पानी, सोडियम बेंजोएट", "benzoates"),
        ("উপকরণ: গরুর দুধ, চিনি, সোডিয়াম বেনজয়েট, চিনাবাদাম।", "benzoates"),
    ]:
        res = ad.detect_additives(native_txt)
        assert exp_id in {m.additive_id for m in res}, f"B-M5 missed {exp_id} in {native_txt!r}"

    # End-to-end multilingual Bengali label WITHOUT (E211)
    mres = analyze_multilingual_label(
        "উপকরণ: গরুর দুধ, চিনি, সোডিয়াম বেনজয়েট, চিনাবাদাম।",
        selected_language="bn",
        ocr_confidence=0.85,
    )
    assert "benzoates" in {a.additive_id for a in mres.additives}


# ===========================================================================
# 4. B-M6 — Foreign negation & trace for additives + English controls
# ===========================================================================
@pytest.mark.parametrize("neg_txt", [
    "sans E211",
    "ohne E220",
    "sin E211",
    "senza E211",
    "بدون E211",
    "without E211",
    "E211 free",
])
def test_b_m6_foreign_and_english_additive_negation(neg_txt):
    assert ad.detect_additives(neg_txt) == [], f"B-M6 failed to negate {neg_txt!r}"


def test_b_m6_foreign_and_english_additive_trace():
    r_fr = ad.detect_additives("peut contenir des traces de E211")
    assert len(r_fr) == 1 and r_fr[0].additive_id == "benzoates" and r_fr[0].is_trace is True

    r_en = ad.detect_additives("may contain traces of E211")
    assert len(r_en) == 1 and r_en[0].additive_id == "benzoates" and r_en[0].is_trace is True


# ===========================================================================
# 5. B-M9 — Fuzzy near-collision guard & OCR-only fuzzy matching
# ===========================================================================
def test_b_m9_distinct_chemicals_never_fuzzy_match_and_ocr_only():
    for safe_txt in ("sulphates", "sulfates", "aspartate", "water, sugar, sulfates"):
        assert ad.detect_additives(safe_txt, source="typed") == []
        assert ad.detect_additives(safe_txt, source="photo") == []

    # True exact additives still match
    assert "sulfites" in {m.additive_id for m in ad.detect_additives("sulphites")}
    assert "sulfites" in {m.additive_id for m in ad.detect_additives("sulfites")}

    # 1-edit OCR typo matches ONLY on source="photo" (not typed)
    assert "aspartame" in {m.additive_id for m in ad.detect_additives("aspartamx", source="photo")}
    assert ad.detect_additives("aspartamx", source="typed") == []
    assert "erythritol" in {m.additive_id for m in ad.detect_additives("erythritl", source="photo")}
    assert ad.detect_additives("erythritl", source="typed") == []


# ===========================================================================
# 6. B-M10 — Structured-tag-only is_trace=False & primary position sorting
# ===========================================================================
def test_b_m10_structured_tag_trace_and_position_order():
    r_tag = ad.detect_additives("Water, sugar", structured_tags=["en:e102"])
    assert len(r_tag) == 1
    assert r_tag[0].additive_id == "tartrazine"
    assert r_tag[0].is_trace is False

    r_both = ad.detect_additives("Water, E102, sugar", structured_tags=["en:e102"])
    assert len(r_both) == 1
    assert r_both[0].position[0] >= 0  # real text span, NOT (-1, -1)
    assert r_both[0].match_kind == "e_number"

    r_multi = ad.detect_additives_multi_text(["Water, sugar"], structured_tags=["en:e102"])
    assert len(r_multi) == 1 and r_multi[0].is_trace is False


# ===========================================================================
# 7. B-M11 — Colon trace forms
# ===========================================================================
@pytest.mark.parametrize("txt", [
    "May contain: sulphites",
    "May contain traces of: sulphites",
])
def test_b_m11_colon_may_contain_trace(txt):
    res = ad.detect_additives(txt)
    assert len(res) == 1
    assert res[0].additive_id == "sulfites"
    assert res[0].is_trace is True


# ===========================================================================
# 8. B-L15 — Validator catches display_name, ins_numbers, names_i18n collisions
# ===========================================================================
def test_b_l15_validator_catches_display_name_ins_and_i18n_collisions():
    base = ad.load_additive_data(force_reload=True)
    assert ad.validate_additive_data(base) == []

    # display_name colliding with another additive's synonym
    d1 = copy.deepcopy(base)
    d1["additives"][0]["display_name"] = d1["additives"][1]["synonyms"][0]
    errs1 = ad.validate_additive_data(d1)
    assert any("collision" in e.lower() for e in errs1)

    # duplicate ins_numbers
    d2 = copy.deepcopy(base)
    d2["additives"][1]["ins_numbers"] = list(d2["additives"][0]["ins_numbers"][:1])
    errs2 = ad.validate_additive_data(d2)
    assert any("ins number collision" in e.lower() for e in errs2)

    # duplicate names_i18n
    d3 = copy.deepcopy(base)
    d3["additives"][1]["names_i18n"]["fr"].append(d3["additives"][0]["names_i18n"]["fr"][0])
    errs3 = ad.validate_additive_data(d3)
    assert any("names_i18n collision" in e.lower() for e in errs3)


# ===========================================================================
# 9. B-L18 — user_sensitivities E-number / INS / US colour normalisation
# ===========================================================================
@pytest.mark.parametrize("sens", ["e102", "E-102", "E 102", "INS 102", "Yellow 5", "FD&C Yellow No. 5"])
def test_b_l18_user_sensitivities_normalised(sens):
    res = ad.detect_additives("water, E102", user_sensitivities={sens})
    assert len(res) == 1
    assert res[0].additive_id == "tartrazine"
    assert res[0].is_user_listed is True


# ===========================================================================
# 10. C-H3 — Parenthesized/Roman codes, sulfite_caramel, CI self-match invariant
# ===========================================================================
@pytest.mark.parametrize("code,expected_id", [
    ("E160b(i)", "annatto"),
    ("E160b(ii)", "annatto"),
    ("INS 160b(i)", "annatto"),
    ("INS 440(i)", "pectin"),
    ("E440(I)", "pectin"),
    ("E440(II)", "pectin"),
    ("INS 421(i)", "mannitol"),
    ("INS 100(i)", "curcumin"),
    ("E100(II)", "curcumin"),
    ("Caramel color (sulfite-treated)", "sulfite_caramel"),
])
def test_c_h3_roman_paren_codes_and_sulfite_caramel(code, expected_id):
    res = ad.detect_additives(code)
    ids = {m.additive_id for m in res}
    assert expected_id in ids, f"C-H3 missed {expected_id} for {code!r}: got {ids}"


def test_c_h3_ci_self_match_invariant_every_additive_entry():
    data = ad.load_additive_data(force_reload=True)
    failures = []
    for item in data["additives"]:
        aid = item["id"]
        probes = (
            [item["display_name"]]
            + list(item.get("e_numbers", []))
            + [f"INS {x}" for x in item.get("ins_numbers", [])]
            + list(item.get("us_names", []))
            + list(item.get("synonyms", []))
        )
        for p in probes:
            found_ids = {m.additive_id for m in ad.detect_additives(p)}
            if aid not in found_ids:
                failures.append((aid, p, found_ids))
    assert failures == [], f"C-H3 self-match failures ({len(failures)}): {failures[:10]}"


# ===========================================================================
# 11. C-H4 — Multi-item, parenthesized & postfix additive negations
# ===========================================================================
@pytest.mark.parametrize("neg_text", [
    "Free from E220 and E120",
    "No added sulphites or benzoates",
    "No added sulphites, nitrites, or sorbates",
    "Without E102, E110, E129",
    "Contains no tartrazine, sunset yellow, or carmine",
    "Free from artificial colours (E102, E110, E129)",
    "Sulphite and benzoate free",
    "Sulfite- and nitrite-free",
])
def test_c_h4_multi_item_and_postfix_negations(neg_text):
    res = ad.detect_additives(neg_text)
    assert res == [], f"C-H4 failed to negate {neg_text!r}: got {[m.additive_id for m in res]}"


def test_c_h4_non_additive_negation_does_not_suppress_subsequent_additive():
    r1 = ad.detect_additives("No added sugar, E220")
    assert "sulfites" in {m.additive_id for m in r1}

    r2 = ad.detect_additives("Sugar free, E951")
    assert "aspartame" in {m.additive_id for m in r2}


# ===========================================================================
# 12. C-M1 — Ordinary words "Equal" and "PES" never fire false warnings
# ===========================================================================
def test_c_m1_equal_and_pes_false_positives_eliminated():
    assert ad.detect_additives("Equal parts sugar and flour") == []
    assert ad.detect_additives("Mix equal amounts of water and flour") == []
    assert ad.detect_additives("PES") == []

    # True forms still match
    assert "aspartame" in {m.additive_id for m in ad.detect_additives("Equal sweetener")}
    assert "aspartame" in {m.additive_id for m in ad.detect_additives("aspartame")}
    assert "aspartame" in {m.additive_id for m in ad.detect_additives("E951")}
    assert "carrageenan" in {m.additive_id for m in ad.detect_additives("E407a")}
    assert "carrageenan" in {m.additive_id for m in ad.detect_additives("PES (E407a)")}
    assert "carrageenan" in {m.additive_id for m in ad.detect_additives("processed eucheuma seaweed")}


# ===========================================================================
# 13. C-H8 (tags half) — structured_tags wired through analyze_multilingual_label
# ===========================================================================
def test_c_h8_multilingual_structured_tags_detected():
    res = analyze_multilingual_label(
        "Ingrédients: eau, sucre",
        selected_language="fr",
        structured_tags=["en:e102"],
    )
    assert "tartrazine" in {a.additive_id for a in res.additives}
