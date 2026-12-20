"""
Phase 2 regression tests: Clause-Scoped Negation, Trace, and Direct Logic.
Closes: A-C2, A-M1, A-M2, B-M15, A-L4, C-C5, C-H7 (and C-H6 trace boundary).
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import clause_logic as cl
import multilingual_fusion as mf
import multilingual_parser as mp
import nlp_parser as nlp


# ---------------------------------------------------------------------------
# A-C2: Free-from never deletes a real direct allergen elsewhere
# ---------------------------------------------------------------------------
def test_a_c2_negation_never_subtracts_direct_label_wide():
    for text in ("free from milk, contains milk", "milk, free from milk"):
        p = nlp.parse_label(text)
        assert "cow_milk" in p and p["cow_milk"]["kind"] == "direct", f"nlp failed on {text!r}: {p}"
        f = mf.analyze_multilingual_label(text, selected_language="en")
        assert "cow_milk" in f.allergens and f.allergens["cow_milk"].kind == "direct", f"fusion failed on {text!r}: {f.allergens}"

    # Contrast words preserve direct allergen after negation
    p_but = nlp.parse_label("free from milk but contains peanut")
    assert "cow_milk" not in p_but
    assert "peanut" in p_but and p_but["peanut"]["kind"] == "direct"
    f_but = mf.analyze_multilingual_label("free from milk but contains peanut", selected_language="en")
    assert "cow_milk" not in f_but.allergens
    assert "peanut" in f_but.allergens and f_but.allergens["peanut"].kind == "direct"


@pytest.mark.parametrize("text,lang,expected_direct,expected_absent", [
    ("sans lait mais arachide", "fr", "peanut", "cow_milk"),
    ("sans lait et arachide, contient lait", "fr", "cow_milk", "peanut"),
    ("ohne Milch aber Erdnuss", "de", "peanut", "cow_milk"),
    ("sin leche pero cacahuete", "es", "peanut", "cow_milk"),
    ("بدون حليب لكن فول سوداني", "ar", "peanut", "cow_milk"),
])
def test_a_c2_multilingual_contrast_clauses(text, lang, expected_direct, expected_absent):
    res = mf.analyze_multilingual_label(text, selected_language=lang)
    assert expected_direct in res.allergens, f"{text!r} ({lang}) missed {expected_direct}: {res.allergens}"
    assert res.allergens[expected_direct].kind == "direct"
    assert expected_absent not in res.allergens, f"{text!r} ({lang}) should negate {expected_absent}: {res.allergens}"


# ---------------------------------------------------------------------------
# A-M1: "Contains no X" & multi-item negation in English + 5 foreign languages
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "free from milk, peanut",
    "contains no peanuts",
    "no peanut traces",
    "free of peanut",
    "made without peanuts",
    "does not contain egg",
    "no milk, no egg, no soy",
    "free from milk, egg, soy and peanuts",
    "milk and egg free",
])
def test_a_m1_english_negation_phrases(text):
    p = nlp.parse_label(text)
    assert p == {}, f"Expected all negated for {text!r}, got {p}"
    f = mf.analyze_multilingual_label(text, selected_language="en")
    assert f.allergens == {}, f"Fusion expected all negated for {text!r}, got {f.allergens}"


@pytest.mark.parametrize("text,lang", [
    ("ne contient pas de lait", "fr"),
    ("enthält keine Erdnüsse", "de"),
    ("no contiene leche", "es"),
    ("لا يحتوي على حليب", "ar"),
    ("اس مصنوع میں دودھ نہیں ہے", "ur"),
])
def test_a_m1_foreign_negation_phrases(text, lang):
    res = mf.analyze_multilingual_label(text, selected_language=lang)
    assert res.allergens == {}, f"Expected negated for {text!r} ({lang}), got {res.allergens}"


def test_a_m1_direct_plus_separate_free_from():
    p = nlp.parse_label("contains milk. free from soy.")
    assert "cow_milk" in p and p["cow_milk"]["kind"] == "direct"
    assert "soybean" not in p


# ---------------------------------------------------------------------------
# A-M2: May-contain precedence independent of punctuation & strongest-wins
# ---------------------------------------------------------------------------
def test_a_m2_direct_vs_trace_precedence():
    p1 = nlp.parse_label("contains milk and may contain peanut")
    assert p1["cow_milk"]["kind"] == "direct"
    assert p1["peanut"]["kind"] == "trace"

    p2 = nlp.parse_label("milk, may contain milk")
    assert p2["cow_milk"]["kind"] == "direct"
    f2 = mf.analyze_multilingual_label("milk, may contain milk", selected_language="en")
    assert f2.allergens["cow_milk"].kind == "direct"


@pytest.mark.parametrize("lang,with_commas,without_commas,expected_keys", [
    ("fr", "peut contenir du lait, arachide et soja", "peut contenir du lait arachide et soja", {"cow_milk", "peanut", "soybean"}),
    ("en", "may contain milk, peanut and soy", "may contain milk peanut and soy", {"cow_milk", "peanut", "soybean"}),
    ("de", "kann Spuren von Milch, Erdnuss und Soja enthalten", "kann Spuren von Milch Erdnuss und Soja enthalten", {"cow_milk", "peanut", "soybean"}),
    ("es", "puede contener leche, cacahuete y soja", "puede contener leche cacahuete y soja", {"cow_milk", "peanut", "soybean"}),
    ("it", "può contenere latte, arachide e soia", "può contenere latte arachide e soia", {"cow_milk", "peanut", "soybean"}),
    ("pt", "pode conter leite, amendoim e soja", "pode conter leite amendoim e soja", {"cow_milk", "peanut", "soybean"}),
    ("ru", "может содержать молоко, арахис и соя", "может содержать молоко арахис и соя", {"cow_milk", "peanut", "soybean"}),
])
def test_a_m2_trace_punctuation_invariance_7_languages(lang, with_commas, without_commas, expected_keys):
    r1 = mf.analyze_multilingual_label(with_commas, selected_language=lang)
    r2 = mf.analyze_multilingual_label(without_commas, selected_language=lang)
    for key in expected_keys:
        assert key in r1.allergens and r1.allergens[key].kind == "trace", f"with_commas ({lang}) {key}: {r1.allergens}"
        assert key in r2.allergens and r2.allergens[key].kind == "trace", f"without_commas ({lang}) {key}: {r2.allergens}"


# ---------------------------------------------------------------------------
# B-M15: Multiline trace statements
# ---------------------------------------------------------------------------
def test_b_m15_multiline_trace_statements():
    p1 = nlp.parse_label("May contain traces of peanuts\nand milk")
    assert p1["peanut"]["kind"] == "trace"
    assert p1["cow_milk"]["kind"] == "trace"

    p2 = nlp.parse_label("May contain traces of\npeanuts")
    assert p2["peanut"]["kind"] == "trace"

    p3 = nlp.parse_label("May contain traces of peanuts, tree\nnuts and sesame.")
    assert p3["peanut"]["kind"] == "trace"
    assert p3["sesame_seed"]["kind"] == "trace"
    assert p3["almond"]["kind"] == "trace"


# ---------------------------------------------------------------------------
# A-L4: Trace vocabulary, milk thistle, egg plant, brand line flag
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "packed in a plant that processes peanuts",
    "lines that also handle peanuts",
    "equipment also used for peanuts",
])
def test_a_l4_extended_trace_phrases(text):
    p = nlp.parse_label(text)
    assert "peanut" in p and p["peanut"]["kind"] == "trace", f"Expected peanut trace for {text!r}: {p}"


def test_a_l4_milk_thistle_eggplant_and_brand_line():
    assert "cow_milk" not in nlp.parse_label("milk thistle extract")
    assert "cow_milk" not in nlp.parse_label("milk thistle")
    assert "chicken_egg" not in nlp.parse_label("roasted egg plant, olive oil")

    # Brand line still flags by design, with brand_line=True note
    b = nlp.parse_label("Soyboy Tofu Co")
    assert "soybean" in b
    assert b["soybean"].get("brand_line") is True


# ---------------------------------------------------------------------------
# C-C5: 0 self-negating & 0 self-missing entries in multilingual_glossary.json
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lang,term,expected_key", [
    ("bn", "ননীমুক্ত দুধ", "cow_milk"),
    ("ru", "Обезжиренное молоко", "cow_milk"),
    ("pt", "sementes de sésamo", "sesame_seed"),
    ("pt", "sementes de mostarda", "mustard_seed"),
    ("pt", "Semente de mostarda", "mustard_seed"),
    ("pt", "amendoim sem casca", "peanut"),
    ("pt", "amêndoa sem pele", "almond"),
    ("de", "Mandeln ohne Haut", "almond"),
    ("en", "almond without skin", "almond"),
    ("en", "gluten free oats", "oats"),
    ("fr", "avoine sans gluten", "oats"),
    ("de", "glutenfreier Hafer", "oats"),
    ("es", "avena sin gluten", "oats"),
    ("it", "avena senza glutine", "oats"),
    ("de", "Sojabohne", "soybean"),
    ("de", "Sojabohnen", "soybean"),
    ("ja", "ロールド・オーツ", "oats"),
    ("ja", "タブ・ガーナード", "fish"),
])
def test_c_c5_previously_self_negating_or_missing_entries(lang, term, expected_key):
    m = mp.get_glossary_matcher()
    hits = m.match_item(term, lang)
    matched = [h for h in hits if h.canonical_key == expected_key]
    assert matched, f"Missed {expected_key} for ({lang}, {term!r}): got {hits}"
    assert any(h.kind == "direct" for h in matched), f"Self-negated ({lang}, {term!r}): got {matched}"


def test_c_c5_ci_invariant_zero_self_negating_or_self_missing_in_entire_glossary():
    m = mp.get_glossary_matcher()
    records = json.loads((ROOT / "data" / "translation" / "multilingual_glossary.json").read_text(encoding="utf-8"))
    self_neg = []
    self_miss = []
    for r in records:
        ck = r.get("canonical_key")
        if not ck or ck == "ingredient_not_allergen":
            continue
        lang = r["language"]
        term = r["term"]
        hits = m.match_item(term, lang)
        matched = [h for h in hits if h.canonical_key == ck]
        if not matched:
            self_miss.append((lang, term, ck))
        elif all(h.kind == "negated" for h in matched):
            self_neg.append((lang, term, ck))
    assert self_neg == [], f"Found {len(self_neg)} self-negating glossary entries: {self_neg[:10]}"
    assert self_miss == [], f"Found {len(self_miss)} self-missing glossary entries: {self_miss[:10]}"


# ---------------------------------------------------------------------------
# C-H6 (trace boundary): `;`, ` - `, `, Ingredients:` terminate trace scope
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "May contain traces of peanuts; Ingredients: wheat flour, milk, egg.",
    "May contain traces of peanuts - Ingredients: wheat flour, milk, egg.",
    "Allergy advice: may contain peanuts, Ingredients: wheat flour, milk, egg.",
])
def test_c_h6_trace_boundary_does_not_swallow_ingredients(text):
    p = nlp.parse_label(text)
    assert p["peanut"]["kind"] == "trace"
    assert p["wheat"]["kind"] == "direct"
    assert p["cow_milk"]["kind"] == "direct"
    assert p["chicken_egg"]["kind"] == "direct"


# ---------------------------------------------------------------------------
# C-H7: Vegan/non-dairy substitutes & multi-word X-free
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,forbidden", [
    ("vegan cheese", "cow_milk"),
    ("vegan butter", "cow_milk"),
    ("vegan mayonnaise", "chicken_egg"),
    ("non-dairy creamer", "cow_milk"),
    ("plant-based milk", "cow_milk"),
    ("egg-free mayonnaise", "chicken_egg"),
    ("egg replacer", "chicken_egg"),
])
def test_c_h7_vegan_and_nondairy_substitutes(text, forbidden):
    p = nlp.parse_label(text)
    assert forbidden not in p, f"Expected no {forbidden} for {text!r}, got {p}"


def test_c_h7_vegan_substitute_preserves_named_plant_allergen():
    p = nlp.parse_label("vegan almond cheese")
    assert "cow_milk" not in p
    assert "almond" in p


@pytest.mark.parametrize("text,forbidden", [
    ("peanut butter-free", "peanut"),
    ("sesame seed-free", "sesame_seed"),
    ("wheat flour-free", "wheat"),
    ("soy milk-free", "soybean"),
    ("egg white-free", "chicken_egg"),
    ("mustard seed-free", "mustard_seed"),
])
def test_c_h7_multiword_hyphen_free(text, forbidden):
    p = nlp.parse_label(text)
    assert forbidden not in p, f"Expected no {forbidden} for {text!r}, got {p}"
