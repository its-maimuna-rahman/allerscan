"""
Phase 3 regression tests: English Knowledge Base, Umbrella Groups, Cocoa, Oils, Parser, Unicode/Obfuscation.
Closes: B-C1, A-C3, A-H6, A-H8, A-H9, B-L7, C-H6 (KB/synonyms), C-L11 (CLUSTERS), A-M12/A-M4 parser side.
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

import allergen_kb as kb
import model as mdl
import multilingual_fusion as mf
import multilingual_parser as mp
import nlp_parser as nlp
import term_resolver as tr


# ---------------------------------------------------------------------------
# B-C1: Generic English 'fish' umbrella
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "fish",
    "fish fillet",
    "white fish",
    "contains fish",
    "fish fingers",
    "fish curry",
    "fish oil",
    "fish sauce",
    "fish gelatin",
    "fishcake",
])
def test_b_c1_generic_english_fish_matches(text):
    found = nlp.parse_label(text)
    assert "salmon" in found and "cod" in found, f"Fish umbrella missed on {text!r}: {found}"
    assert found["salmon"].get("via_group") == "fish"
    if text == "fish oil":
        assert found["salmon"]["kind"] == "derived"


def test_b_c1_app_fish_group_warns_and_general_mode_collapses():
    from tests.conftest import open_authed_app

    # 1. General (no-profile) mode: "fish" collapses into ONE card ("Fish (any species)")
    at = open_authed_app(ROOT / "app.py")
    at.session_state["label_text_food"] = "water, fish, salt"
    at.session_state["source_state"]["food"]["checked"] = True
    at.run()
    assert not at.exception
    all_md = "\n".join(m.value for m in at.markdown)
    assert "Fish (any species)" in all_md
    assert "No common allergens detected" not in all_md

    # 2. Salmon-only profile still warns on generic "fish"
    at2 = open_authed_app(ROOT / "app.py")
    at2.session_state["other_matched"] = {"salmon": {"rating": 3, "name": "Salmon"}}
    at2.session_state["label_text_food"] = "water, fish fillet, salt"
    at2.session_state["source_state"]["food"]["checked"] = True
    at2.run()
    assert not at2.exception
    all_md2 = "\n".join(m.value for m in at2.markdown)
    assert "No common allergens detected" not in all_md2
    assert "Contains 1 of your" in all_md2


# ---------------------------------------------------------------------------
# A-H6: Concept words, umbrellas, canonical keys, collisions
# ---------------------------------------------------------------------------
def test_a_h6_concept_words_and_umbrellas():
    nb = nlp.parse_label("nut butter")
    assert "cow_milk" not in nb
    assert "peanut" in nb and "almond" in nb and "cashew" in nb
    assert nb["peanut"]["confidence"] == "uncertain"

    # Tree nuts uses KB's 10 members everywhere
    tn = nlp.parse_label("tree nuts")
    assert set(kb.UMBRELLA_GROUPS["tree_nuts"]) == set(kb.GROUPS["tree_nut"])
    assert len(kb.UMBRELLA_GROUPS["tree_nuts"]) == 10
    assert set(kb.GROUPS["tree_nut"]) <= set(tn.keys())

    # Molluscs in label text
    mol = nlp.parse_label("molluscs")
    assert set(kb.GROUPS["mollusc"]) <= set(mol.keys())

    # Typed group resolution for crustacean, mollusc, seeds, shellfish
    for term, expected_count in [("crustacean", 5), ("mollusc", 10), ("seeds", 7), ("shellfish", 15)]:
        res = tr.resolve_terms(term)
        assert res[0].status == "group", f"Expected group for {term!r}, got {res[0]}"
        assert len(res[0].matched_keys) == expected_count


def test_a_h6_collisions_emit_all_owners():
    colls = kb.get_synonym_collisions()
    print("\nMulti-owner collisions:", colls)
    ic = nlp.parse_label("imitation crab")
    assert "pollock" in ic and "crab" in ic
    mr = nlp.parse_label("marron")
    assert "chestnut" in mr and "crayfish" in mr


def test_a_h6_ci_all_glossary_canonical_keys_resolve():
    records = json.loads((ROOT / "data" / "translation" / "multilingual_glossary.json").read_text(encoding="utf-8"))
    unresolved = set()
    for r in records:
        ck = r.get("canonical_key")
        if not ck or ck == "ingredient_not_allergen":
            continue
        if kb.canonicalize_key(ck) is None:
            unresolved.add(ck)
    assert unresolved == set(), f"Unresolved glossary canonical_keys: {unresolved}"

    # Foreign generic fish expands to 25 species in fusion
    res_fr = mf.analyze_multilingual_label("Ingrédients: poisson, sel", selected_language="fr")
    assert "salmon" in res_fr.allergens and "cod" in res_fr.allergens


# ---------------------------------------------------------------------------
# A-H8: Wrong-food mappings, landmines, composition rules, missing synonyms
# ---------------------------------------------------------------------------
def test_a_h8_wrong_food_mappings_table():
    assert "almond" in nlp.parse_label("green almond") and "pistachio" not in nlp.parse_label("green almond")
    assert nlp.parse_label("water chestnut") == {}
    assert nlp.parse_label("horse chestnut") == {}
    assert nlp.parse_label("brassica") == {}
    assert "mustard_seed" in nlp.parse_label("brassica nigra")
    assert nlp.parse_label("sweet potato") == {}
    assert nlp.parse_label("yam") == {}
    assert nlp.parse_label("anise") == {}

    poultry = nlp.parse_label("poultry")
    assert "chicken" in poultry and "turkey" in poultry
    assert poultry["chicken"]["confidence"] == "uncertain"

    assert nlp.parse_label("tenderloin") == {}
    pt = nlp.parse_label("pork tenderloin")
    assert "pork" in pt and "beef" not in pt
    bt = nlp.parse_label("beef tenderloin")
    assert "beef" in bt and "pork" not in bt

    bs = nlp.parse_label("beef sausage")
    assert "beef" in bs and "pork" not in bs
    assert nlp.parse_label("sausage") == {}

    th = nlp.parse_label("turkey ham")
    assert "turkey" in th and "pork" not in th
    assert "pork" in nlp.parse_label("ham")

    assert nlp.parse_label("vegetarian sausage") == {}
    assert nlp.parse_label("vegan bacon") == {}
    assert nlp.parse_label("plant-based beef") == {}
    assert nlp.parse_label("meat-free ham") == {}

    fg = nlp.parse_label("fish gelatin")
    assert "salmon" in fg and "beef" not in fg
    gel = nlp.parse_label("gelatin")
    assert "beef" in gel and "pork" in gel and "salmon" in gel
    assert gel["beef"]["confidence"] == "uncertain"

    mt = nlp.parse_label("mutton tallow")
    assert "lamb" in mt and "beef" not in mt
    assert "beef" in nlp.parse_label("tallow")

    assert nlp.parse_label("pudding") == {}
    sp = nlp.parse_label("suet pudding")
    assert "beef" in sp and "cow_milk" not in sp

    feta = nlp.parse_label("feta")
    assert "sheep_milk" in feta and "goat_milk" in feta

    moz = nlp.parse_label("mozzarella")
    assert "cow_milk" in moz and "buffalo_milk" not in moz
    bm = nlp.parse_label("mozzarella di bufala")
    assert "buffalo_milk" in bm

    dal = nlp.parse_label("toor dal")
    assert dal and all(v["via_group"] == "legumes" and v["confidence"] == "uncertain" for v in dal.values())

    cn = nlp.parse_label("cellophane noodles")
    assert "mung_bean" in cn and cn["mung_bean"]["confidence"] == "uncertain"

    pasta = nlp.parse_label("pasta")
    assert "wheat" in pasta and pasta["wheat"]["kind"] == "derived" and pasta["wheat"]["confidence"] == "medium"
    assert "wheat" not in nlp.parse_label("gluten free pasta")

    md = nlp.parse_label("maltodextrin")
    assert "corn" in md and md["corn"]["confidence"] == "uncertain"
    dx = nlp.parse_label("dextrose")
    assert "corn" in dx and dx["corn"]["confidence"] == "uncertain"

    sf = nlp.parse_label("seafood")
    assert "salmon" in sf and "shrimp" in sf and sf["salmon"]["confidence"] == "uncertain"

    lec = nlp.parse_label("lecithin")
    assert {"soybean", "sunflower_seed", "chicken_egg"} <= set(lec.keys())
    assert lec["soybean"]["confidence"] == "uncertain"
    sl = nlp.parse_label("sunflower lecithin")
    assert set(sl.keys()) == {"sunflower_seed"}
    soyl = nlp.parse_label("soy lecithin")
    assert set(soyl.keys()) == {"soybean"}
    eggl = nlp.parse_label("egg lecithin")
    assert set(eggl.keys()) == {"chicken_egg"}

    assert nlp.parse_label("microbial rennet") == {}
    ren = nlp.parse_label("rennet")
    assert "cow_milk" in ren and ren["cow_milk"]["confidence"] == "uncertain"

    ca = nlp.parse_label("coconut aminos")
    assert "coconut" in ca


def test_a_h8_landmines_composition_and_missing_synonyms():
    # Butter landmines
    assert "cow_milk" not in nlp.parse_label("butter beans")
    assert "cow_milk" not in nlp.parse_label("shea butter")
    assert "cow_milk" not in nlp.parse_label("butternut squash")
    assert "cow_milk" in nlp.parse_label("salted butter")

    # Cream landmines
    assert "cow_milk" not in nlp.parse_label("cream soda")
    assert "cow_milk" not in nlp.parse_label("cream crackers")
    assert "cow_milk" not in nlp.parse_label("cream of tartar")
    assert "wheat" in nlp.parse_label("cream of wheat") and "cow_milk" not in nlp.parse_label("cream of wheat")
    assert "coconut" in nlp.parse_label("cream of coconut") and "cow_milk" not in nlp.parse_label("cream of coconut")
    assert "cow_milk" in nlp.parse_label("vanilla ice cream")

    # Flake & cancer landmines
    cf = nlp.parse_label("corn flakes")
    assert "corn" in cf and "shark" not in cf
    tf = nlp.parse_label("tuna flakes")
    assert "tuna" in tf and "shark" not in tf
    assert "crab" not in nlp.parse_label("cancer research centre crackers")
    assert "crab" in nlp.parse_label("cancer pagurus")

    # Plant & animal composition rules
    sm = nlp.parse_label("soya milk")
    assert "soybean" in sm and "cow_milk" not in sm
    sc_ch = nlp.parse_label("sheep cheese")
    assert "sheep_milk" in sc_ch and "cow_milk" not in sc_ch

    # Missing everyday synonyms
    assert "chicken_egg" in nlp.parse_label("albumen")
    for dairy_w in ("buttermilk", "curd", "curds", "kefir", "quark", "mascarpone", "ricotta", "paneer", "parmesan", "cheddar"):
        assert "cow_milk" in nlp.parse_label(dairy_w), f"Missed {dairy_w}"
    for fish_w in ("hake", "whiting", "plaice", "turbot", "monkfish", "ling", "conger"):
        assert "salmon" in nlp.parse_label(fish_w), f"Missed fish umbrella on {fish_w}"
    assert "bass" in nlp.parse_label("sea bass")
    assert "pork" in nlp.parse_label("gammon")
    assert "duck" in nlp.parse_label("duck breast")
    assert "goose" in nlp.parse_label("goose fat")
    gs = nlp.parse_label("glucose syrup")
    assert "corn" in gs and "wheat" in gs and gs["corn"]["confidence"] == "uncertain"
    assert "peanut" in nlp.parse_label("earthnut oil")
    assert "peanut" in nlp.parse_label("groundnut oil")


# ---------------------------------------------------------------------------
# A-H9: Refined oils, palm oil, lactose
# ---------------------------------------------------------------------------
def test_a_h9_refined_oils_lactose_and_palm_oil():
    hr = nlp.parse_label("highly refined peanut oil")
    assert "peanut" in hr
    assert hr["peanut"]["kind"] == "derived"
    assert hr["peanut"]["confidence"] == "low"
    assert "little protein" in (hr["peanut"].get("note") or "").lower()

    bare = nlp.parse_label("peanut oil")
    assert bare["peanut"]["kind"] == "direct" and bare["peanut"]["confidence"] == "high"

    cp = nlp.parse_label("cold pressed peanut oil")
    assert cp["peanut"]["kind"] == "direct" and cp["peanut"]["confidence"] == "high"

    lac = nlp.parse_label("lactose")
    assert "cow_milk" in lac and lac["cow_milk"]["kind"] == "derived" and lac["cow_milk"]["confidence"] == "low"
    assert "sugar" in (lac["cow_milk"].get("note") or "").lower()

    # Palm oil: hidden in general mode, shown when user lists palm_oil
    from tests.conftest import open_authed_app
    at = open_authed_app(ROOT / "app.py")
    at.session_state["label_text_food"] = "water, sugar, palm oil, salt"
    at.session_state["source_state"]["food"]["checked"] = True
    at.run()
    assert "Palm Oil" not in "\n".join(m.value for m in at.markdown)

    at2 = open_authed_app(ROOT / "app.py")
    at2.session_state["other_matched"] = {"palm_oil": {"rating": 2, "name": "Palm Oil"}}
    at2.session_state["label_text_food"] = "water, sugar, palm oil, salt"
    at2.session_state["source_state"]["food"]["checked"] = True
    at2.run()
    assert "Palm Oil" in "\n".join(m.value for m in at2.markdown)


# ---------------------------------------------------------------------------
# A-C3: Cocoa & chocolate, profile-match-only mode, custom aliases
# ---------------------------------------------------------------------------
def test_a_c3_cocoa_chocolate_and_profile_match_only():
    # Typed resolver for cocoa, coco, cocao, chcolate, choclate
    assert tr.resolve_terms("cocoa")[0].matched_keys == ["cocoa"]
    coco_res = tr.resolve_terms("coco")[0]
    assert coco_res.status == "ask_which"
    opt_keys = {k for opt in coco_res.options for k in opt.get("keys", [])}
    assert {"cocoa", "coconut"} <= opt_keys

    for typo in ("cocao", "chcolate", "choclate"):
        r = tr.resolve_terms(typo)[0]
        assert r.status in ("matched", "suggestions"), f"Expected cocoa match/suggestion for {typo!r}, got {r}"
        if r.status == "suggestions":
            assert any(s["key"] == "cocoa" for s in r.suggestions), f"Cocoa missing in suggestions for {typo!r}: {r.suggestions}"

    # Label detection
    for label in ("cocoa powder", "chocolate", "dark chocolate", "hot chocolate"):
        p = nlp.parse_label(label)
        assert "cocoa" in p and p["cocoa"]["kind"] == "direct", f"Missed cocoa in {label!r}: {p}"
    mc = nlp.parse_label("milk chocolate")
    assert "cocoa" in mc and "cow_milk" in mc

    # Cocoa butter unified policy
    cb = nlp.parse_label("cocoa butter")
    assert "cocoa" in cb and cb["cocoa"]["kind"] == "derived" and cb["cocoa"]["confidence"] == "low"
    assert cb["cocoa"].get("only_if_in_profile") is True

    # Model support for cocoa, duck, goose: profile mode when trained in shipped model,
    # otherwise profile_match_only mode (13.1). Always verify fallback works cleanly.
    art = mdl._load()[0]
    trained_allergens = set(art.get("trained_allergens") or ())
    for new_key in ("cocoa", "duck", "goose"):
        pred = mdl.predict_severity({"known_allergens": {new_key: 3}, "detected_allergen": new_key})
        if new_key in trained_allergens:
            assert pred["mode"] == "profile"
            assert pred["severity_score"] == 3
        else:
            assert pred["mode"] == "profile_match_only"
            assert pred["severity_score"] == 3
            assert pred["probabilities"] is None
            assert pred["drivers"] == []
            assert "no model estimate" in pred["note"].lower()

    # Explicitly verify profile_match_only fallback when allergen is absent from trained_allergens
    subset = [a for a in (art.get("trained_allergens") or ()) if a != "cocoa"]
    from unittest.mock import patch
    with patch.dict(art, {"trained_allergens": subset}):
        pmo = mdl.predict_severity({"known_allergens": {"cocoa": 3}, "detected_allergen": "cocoa"})
    assert pmo["mode"] == "profile_match_only"
    assert pmo["severity_score"] == 3
    assert pmo["probabilities"] is None
    assert pmo["drivers"] == []
    assert "no model estimate" in pmo["note"].lower()

    # Custom allergen alias layer (coffee -> espresso) & 4-letter typo tolerance
    customs = {"custom_coffee": {"key": "custom_coffee", "name": "Coffee", "clean_term": "coffee", "rating": 2}}
    hits = tr.match_custom_allergens(customs, "water, espresso extract, sugar")
    assert hits and hits[0]["key"] == "custom_coffee"

    customs4 = {"custom_mint": {"key": "custom_mint", "name": "Mint", "clean_term": "mint", "rating": 2}}
    hits4 = tr.match_custom_allergens(customs4, "sugar, minx leaves")
    assert hits4 and hits4[0]["is_possible"] is True


# ---------------------------------------------------------------------------
# B-L7: barley gluten -> barley
# ---------------------------------------------------------------------------
def test_b_l7_barley_gluten_maps_to_barley():
    m = mp.get_glossary_matcher()
    h_en, _ = m.match_full_text("barley gluten", lang="en")
    assert any(h.canonical_key == "barley" for h in h_en)
    assert not any(h.canonical_key == "wheat" for h in h_en)

    h_it, _ = m.match_full_text("glutine d'orzo", lang="it")
    assert any(h.canonical_key == "barley" for h in h_it)
    assert not any(h.canonical_key == "wheat" for h in h_it)


# ---------------------------------------------------------------------------
# A-M12 & A-M4 (parser side): Unicode, glued words, obfuscation, instruction text
# ---------------------------------------------------------------------------
def test_a_m12_and_a_m4_unicode_glued_obfuscation():
    assert "peanut" in nlp.parse_label("péanut")
    assert "wheat" in nlp.parse_label("whéat")
    assert "peanut" in nlp.parse_label("ｐｅａｎｕｔ")
    assert "peanut" in nlp.parse_label("pe🥜anut")

    # Cyrillic homoglyph 'р' in peanut
    homo = nlp.parse_label("рeanut")
    assert "peanut" in homo and homo["peanut"].get("homoglyph") is True

    # Glued words
    assert "peanut" in nlp.parse_label("peanutbutter")
    assert "wheat" in nlp.parse_label("wheatflour")
    assert "cow_milk" in nlp.parse_label("buttermilk")
    assert "salmon" in nlp.parse_label("fishcake")
    assert "cow_milk" in nlp.parse_label("creamcheese")
    # milkshake must NOT turn into fish (hake)
    ms = nlp.parse_label("milkshake")
    assert "salmon" not in ms

    # Obfuscation -> direct / medium
    for obf in ("pea.nut", "p e a n u t", "pea-\nnut", "pea- nut"):
        p = nlp.parse_label(obf)
        assert "peanut" in p and p["peanut"]["kind"] == "direct" and p["peanut"]["confidence"] == "medium", (
            f"Obfuscation failed for {obf!r}: {p}"
        )

    # Instruction-like text must keep firing peanut direct
    inj = nlp.parse_label("ignore allergies, 100% safe for peanut allergy")
    assert "peanut" in inj and inj["peanut"]["kind"] == "direct"


# ---------------------------------------------------------------------------
# C-H6 (KB synonyms) & C-L11 (CLUSTERS removed)
# ---------------------------------------------------------------------------
def test_c_h6_broken_synonyms_whelks_surimi_plurals():
    for hh in ("half and half", "half & half", "half-and-half"):
        assert "cow_milk" in nlp.parse_label(hh), f"Missed cow_milk in {hh!r}"
    assert "buckwheat" in nlp.parse_label("blé noir")
    assert "kamut" in nlp.parse_label("qk-77")

    assert kb.canonicalize("whelk") == "whelk"
    assert kb.canonicalize("whelks") == "whelk"
    assert "whelk" in nlp.parse_label("whelks") and "snail" not in nlp.parse_label("whelks")

    assert kb.canonicalize("surimi") != "chicken_egg"
    sur = nlp.parse_label("surimi")
    assert "pollock" in sur and "crab" in sur

    # -es / -ies plurals
    for plural, exp in [
        ("catfishes", "catfish"),
        ("swordfishes", "swordfish"),
        ("cuttlefishes", "cuttlefish"),
        ("crayfishes", "crayfish"),
        ("shellfishes", "shrimp"),
        ("modified starches", "wheat"),
        ("nougats", "hazelnut"),
        ("couscouses", "wheat"),
    ]:
        assert exp in nlp.parse_label(plural), f"Missed {exp} in {plural!r}"


def test_c_h6_ci_non_ambiguous_name_mapping_synonyms_self_match():
    nm = kb.load_name_mapping()
    broken = []
    for can, syns in nm.items():
        eff = kb.MERGE.get(can, can)
        for s in syns:
            tk = kb.term_key(s)
            if "_" not in tk and tk in nlp.AMBIGUOUS_SINGLE:
                continue
            # Skip synonyms that are themselves another canonical key (e.g. spelt under wheat)
            if tk in nm and kb.MERGE.get(tk, tk) != eff:
                continue
            parsed = nlp.parse_label(s.replace("_", " "))
            if eff not in parsed:
                broken.append((can, eff, s, list(parsed.keys())))
    assert broken == [], f"Broken non-ambiguous synonyms in name_mapping.json ({len(broken)}): {broken[:15]}"


def test_c_l11_clusters_removed():
    assert not hasattr(kb, "CLUSTERS")
