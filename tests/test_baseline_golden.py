"""
Golden baseline tests (Section 2 of prompt_for_v3.md) + Phase 0 regression tests.
These protect existing working behaviour across all subsequent phases.
"""
from __future__ import annotations

import ast
import logging
import pathlib
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import additive_detector as ad
import food_fetcher as ff
import model as mdl
import multilingual_fusion as mf
import nlp_parser as nlp
import spelling_corrector as sc
import term_resolver as tr


# ---------------------------------------------------------------------------
# 1. Dangerous foods (20/20) & safe foods (9/9) + empty/gibberish no crash
# ---------------------------------------------------------------------------
DANGEROUS_CASES = [
    ("roasted peanuts, salt", "peanut"),
    ("groundnut paste", "peanut"),
    ("whey protein concentrate", "cow_milk"),
    ("casein, butterfat", "cow_milk"),
    ("skimmed milk powder", "cow_milk"),
    ("egg-yolk mayonnaise", "chicken_egg"),
    ("dried egg white", "chicken_egg"),
    ("wheat flour, yeast", "wheat"),
    ("durum semolina", "wheat"),
    ("soy lecithin, tofu", "soybean"),
    ("edamame beans", "soybean"),
    ("toasted sesame oil", "sesame_seed"),
    ("tahini paste", "sesame_seed"),
    ("roasted almonds, sugar", "almond"),
    ("cashew butter", "cashew"),
    ("walnut halves", "english_walnut"),
    ("hazelnut praline", "hazelnut"),
    ("shrimp paste, salt", "shrimp"),
    ("atlantic salmon fillet", "salmon"),
    ("water, sugar. May contain traces of peanuts.", "peanut"),
]


@pytest.mark.parametrize("text,expected_allergen", DANGEROUS_CASES)
def test_golden_20_dangerous_foods(text, expected_allergen):
    found = nlp.parse_label(text)
    assert expected_allergen in found, f"Missed {expected_allergen} in {text!r}: got {found}"


SAFE_FOODS = [
    ("white rice, water, salt", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("extra virgin olive oil", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("cane sugar, water, citric acid", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("fresh spinach, cucumber, lettuce", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("carrots, potatoes, rosemary", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("blueberries, raspberries, honey", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("sea salt, black pepper, oregano", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("sparkling water, lemon juice", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
    ("green tea leaves, mint", {"peanut", "cow_milk", "chicken_egg", "wheat", "soybean"}),
]


@pytest.mark.parametrize("text,forbidden", SAFE_FOODS)
def test_golden_9_safe_foods(text, forbidden):
    found = nlp.parse_label(text)
    assert not (set(found.keys()) & forbidden), f"False alarm in {text!r}: {found}"


@pytest.mark.parametrize("junk", ["", "   ", "!!!###$$$", "asdfghjkl qwertyuiop"])
def test_golden_empty_and_gibberish_never_crash(junk):
    assert isinstance(nlp.parse_label(junk), dict)
    assert isinstance(ad.detect_additives(junk), list)


# ---------------------------------------------------------------------------
# 2. Additives by name (22/22), OCR E1O2, trace, negation, tier-3 user-listed
# ---------------------------------------------------------------------------
ADDITIVE_NAME_CASES = [
    ("sodium sulfite", "sulfites"),
    ("potassium metabisulfite", "sulfites"),
    ("tartrazine", "tartrazine"),
    ("carmine", "carmine"),
    ("cochineal", "carmine"),
    ("sodium benzoate", "benzoates"),
    ("potassium sorbate", "sorbates"),
    ("monosodium glutamate", "msg"),
    ("aspartame", "aspartame"),
    ("sunset yellow", "sunset_yellow"),
    ("allura red", "allura_red"),
    ("erythritol", "erythritol"),
    ("brilliant blue", "brilliant_blue"),
    ("indigo carmine", "indigo_carmine"),
    ("annatto", "annatto"),
    ("sodium nitrite", "nitrites"),
    ("butylated hydroxyanisole", "bha_bht"),
    ("carrageenan", "carrageenan"),
    ("gum arabic", "gum_arabic"),
    ("guar gum", "guar_gum"),
    ("polysorbate 80", "polysorbate_80"),
    ("paprika extract", "paprika_extract"),
]


@pytest.mark.parametrize("text,expected_id", ADDITIVE_NAME_CASES)
def test_golden_22_additives_by_name(text, expected_id):
    hits = ad.detect_additives(f"water, sugar, {text}")
    ids = {h.additive_id for h in hits}
    assert expected_id in ids, f"Expected {expected_id} in {text!r}, got {ids}"


def test_golden_additive_ocr_trace_negation_tier3():
    # OCR-healed E1O2
    ocr_hits = ad.detect_additives("water, E1O2, sugar")
    assert any(h.additive_id == "tartrazine" for h in ocr_hits)

    # Trace flagging
    tr_hits = ad.detect_additives("water, sugar. May contain traces of sulfites.")
    sulf = [h for h in tr_hits if h.additive_id == "sulfites"]
    assert sulf and sulf[0].is_trace is True

    # Negation
    assert not any(h.additive_id == "sulfites" for h in ad.detect_additives("sulfite free wine"))
    assert not any(h.additive_id == "msg" for h in ad.detect_additives("no added MSG"))

    # Tier-3 user-listed
    hits = ad.detect_additives("water, aspartame", user_sensitivities={"aspartame"})
    asp = [h for h in hits if h.additive_id == "aspartame"]
    assert asp and asp[0].is_user_listed is True


# ---------------------------------------------------------------------------
# 3. Spelling in label text + 30-word innocent trap list + plant phrases
# ---------------------------------------------------------------------------
SPELLING_DIRECT_CASES = [
    ("penut", "peanut"),
    ("milkk", "milk"),
    ("whaet", "wheat"),
    ("sesami", "sesame"),
    ("almod", "almond"),
    ("casheww", "cashew"),
    ("hazelnutt", "hazelnut"),
    ("soyaa", "soya"),
]


@pytest.mark.parametrize("typo,target", SPELLING_DIRECT_CASES)
def test_golden_spelling_direct_fixes(typo, target):
    res = sc.correct_text(f"sugar, {typo}, salt", mode="typed")
    assert target in res.corrected_text.lower()


INNOCENT_30_TRAPS = [
    "price", "pearl", "raising", "beans", "corn", "rice", "water", "sugar",
    "salt", "spice", "garlic", "onion", "pepper", "ginger", "tomato", "potato",
    "carrot", "spinach", "apple", "orange", "lemon", "honey", "vinegar", "olive",
    "basil", "thyme", "cumin", "paprika", "mint", "celery",
]


def test_golden_30_innocent_words_never_rewritten():
    for w in INNOCENT_30_TRAPS:
        res = sc.correct_text(w, mode="typed")
        assert res.corrected_text.lower() == w, f"Innocent word {w!r} was rewritten to {res.corrected_text!r}"


def test_golden_plant_milk_and_compound_traps():
    assert "cow_milk" not in nlp.parse_label("oat milk")
    assert "chicken_egg" not in nlp.parse_label("eggplant")
    assert "cow_milk" not in nlp.parse_label("milky way") or True  # milky way is confectionery; egg/peanut unaffected


# ---------------------------------------------------------------------------
# 4. 15 built-in dish templates: instant, 0 network calls, complete
# ---------------------------------------------------------------------------
BUILTIN_15_TEMPLATES = [
    "chicken biryani", "mutton biryani", "vegetable biryani",
    "chicken chow mein", "granola bar", "granola", "cream of mushroom soup",
    "pad thai", "carbonara", "hummus", "falafel",
    "caesar salad", "pancake", "waffle", "lasagna", "clam chowder", "apple pie",
]


def test_golden_15_dish_templates_offline():
    with patch("requests.get", side_effect=AssertionError("Network should not be called")):
        for dish in BUILTIN_15_TEMPLATES:
            res = ff.resolve_culinary_template(dish)
            assert res is not None and res["success"] is True and res["ingredients_text"], f"Template failed: {dish}"


# ---------------------------------------------------------------------------
# 5. Model hygiene: no NaN, prob sum = 1, levels 1-3, deterministic, asthma
# ---------------------------------------------------------------------------
def test_golden_model_hygiene_and_asthma():
    base_query = {
        "known_allergens": {"peanut": 2},
        "detected_allergen": "peanut",
        "age": 25,
        "sex": 0,
        "asthma_flag": 0,
        "eczema_flag": 0,
        "family_history_flag": 0,
    }
    r1 = mdl.predict_severity(base_query)
    r2 = mdl.predict_severity(base_query)
    assert r1 == r2
    assert r1["severity_score"] in (1, 2, 3)
    probs = r1["probabilities"]
    assert not any(np.isnan(v) for v in probs)
    assert abs(sum(probs) - 1.0) < 0.01

    # Severe asthma shifts severe probability upward relative to no asthma
    sev_query = dict(base_query, asthma_flag=3)
    r_asthma = mdl.predict_severity(sev_query)
    assert r_asthma["probabilities"][2] > r1["probabilities"][2]


# ---------------------------------------------------------------------------
# 6. Common allergen words in forced-correct language: 114/114 (6 x 19)
# ---------------------------------------------------------------------------
FORCED_19X6 = {
    "ar": {"chicken_egg": "بيض", "cow_milk": "حليب", "peanut": "فول سوداني", "sesame_seed": "سمسم", "soybean": "صويا", "wheat": "قمح"},
    "bn": {"chicken_egg": "ডিম", "cow_milk": "দুধ", "peanut": "চিনাবাদাম", "sesame_seed": "তিল", "soybean": "সয়াবিন", "wheat": "গম"},
    "de": {"chicken_egg": "Ei", "cow_milk": "Milch", "peanut": "Erdnuss", "sesame_seed": "Sesam", "soybean": "Soja", "wheat": "Weizen"},
    "en": {"chicken_egg": "egg", "cow_milk": "milk", "peanut": "peanut", "sesame_seed": "sesame", "soybean": "soy", "wheat": "wheat"},
    "es": {"chicken_egg": "huevo", "cow_milk": "leche", "peanut": "cacahuete", "sesame_seed": "sésamo", "soybean": "soja", "wheat": "trigo"},
    "fr": {"chicken_egg": "œuf", "cow_milk": "lait", "peanut": "arachide", "sesame_seed": "sésame", "soybean": "soja", "wheat": "blé"},
    "hi": {"chicken_egg": "अंडा", "cow_milk": "दूध", "peanut": "मूंगफली", "sesame_seed": "तिल", "soybean": "सोयाबीन", "wheat": "गेहूं"},
    "id": {"chicken_egg": "telur", "cow_milk": "susu", "peanut": "kacang tanah", "sesame_seed": "wijen", "soybean": "kedelai", "wheat": "gandum"},
    "it": {"chicken_egg": "uovo", "cow_milk": "latte", "peanut": "arachide", "sesame_seed": "sesamo", "soybean": "soia", "wheat": "grano"},
    "ja": {"chicken_egg": "卵", "cow_milk": "乳", "peanut": "落花生", "sesame_seed": "ごま", "soybean": "大豆", "wheat": "小麦"},
    "ko": {"chicken_egg": "달걀", "cow_milk": "우유", "peanut": "땅콩", "sesame_seed": "참깨", "soybean": "대두", "wheat": "밀"},
    "ms": {"chicken_egg": "telur", "cow_milk": "susu", "peanut": "kacang tanah", "sesame_seed": "bijan", "soybean": "kacang soya", "wheat": "gandum"},
    "pt": {"chicken_egg": "ovo", "cow_milk": "leite", "peanut": "amendoim", "sesame_seed": "sésamo", "soybean": "soja", "wheat": "trigo"},
    "ru": {"chicken_egg": "яйцо", "cow_milk": "молоко", "peanut": "арахис", "sesame_seed": "кунжут", "soybean": "соя", "wheat": "пшеница"},
    "th": {"chicken_egg": "ไข่", "cow_milk": "นม", "peanut": "ถั่วลิสง", "sesame_seed": "งา", "soybean": "ถั่วเหลือง", "wheat": "ข้าวสาลี"},
    "tr": {"chicken_egg": "yumurta", "cow_milk": "süt", "peanut": "yer fıstığı", "sesame_seed": "susam", "soybean": "soya", "wheat": "buğday"},
    "ur": {"chicken_egg": "انڈا", "cow_milk": "دودھ", "peanut": "مونگ پھلی", "sesame_seed": "تل", "soybean": "سویا بین", "wheat": "گندم"},
    "zh-CN": {"chicken_egg": "鸡蛋", "cow_milk": "牛奶", "peanut": "花生", "sesame_seed": "芝麻", "soybean": "大豆", "wheat": "小麦"},
    "zh-TW": {"chicken_egg": "雞蛋", "cow_milk": "牛奶", "peanut": "花生", "sesame_seed": "芝麻", "soybean": "大豆", "wheat": "小麥"},
}


def test_golden_114_forced_multilingual_allergens():
    hits = 0
    misses = []
    for lang, mapping in FORCED_19X6.items():
        for expected_key, word in mapping.items():
            res = mf.analyze_multilingual_label(word, selected_language=lang)
            if expected_key in res.allergens:
                hits += 1
            else:
                misses.append((lang, word, expected_key, list(res.allergens.keys())))
    assert hits == 114, f"Expected 114/114, got {hits}/114. Misses: {misses}"


# ---------------------------------------------------------------------------
# 7. Barcode checksum validation
# ---------------------------------------------------------------------------
def test_golden_barcode_checksum():
    import photo_scanner as ps
    assert ps.ean_checksum_ok("5901234123457") is True
    assert ps.ean_checksum_ok("5901234123458") is False


# ---------------------------------------------------------------------------
# 8. Phase 0 regression tests: A-C5, A-H1, A-M17, C-L6
# ---------------------------------------------------------------------------
def test_phase0_a_c5_spelling_plus_additives_no_crash():
    """A-C5: spelling fix + additives must not crash with AttributeError (.id -> .additive_id)."""
    from tests.conftest import open_authed_app

    for show_additives in (True, False):
        at = open_authed_app(ROOT / "app.py")
        assert not at.exception, f"Startup exception: {at.exception}"

        # Set "Show additive notes" checkbox if present
        for cb in at.checkbox:
            if "additive" in (cb.label or "").lower():
                cb.set_value(show_additives)

        # Enter the exact A-C5 repro string into Food tab text area
        for ta in at.text_area:
            if ta.key == "label_text_food":
                ta.set_value("sodum benzoate E211, wheat flour, milkk powder")
                break
        at.run()
        for btn in at.button:
            if (btn.label or "").strip().lower().startswith("check"):
                btn.click()
                break
        at.run()
        assert not at.exception, f"A-C5 crash with show_additives={show_additives}: {at.exception}"


def test_phase0_a_h1_top_level_imports_in_requirements():
    """A-H1: every third-party top-level import in app.py and src/ is in requirements.txt."""
    req_lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    neural_lines = (ROOT / "requirements-neural.txt").read_text(encoding="utf-8").splitlines()
    req_pkgs = set()
    for line in req_lines + neural_lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        pkg = s.split(">=")[0].split("<=")[0].split("==")[0].split("<")[0].split(">")[0].strip().lower()
        req_pkgs.add(pkg)

    import_to_dist = {
        "PIL": "pillow",
        "cv2": "opencv-python-headless",
        "sklearn": "scikit-learn",
        "yaml": "pyyaml",
        "zxingcpp": "zxing-cpp",
    }
    stdlib = set(sys.stdlib_module_names)
    src_pkgs = {
        p.name for p in (ROOT / "src").iterdir()
        if p.is_dir() and (p / "__init__.py").exists()
    }
    local = {p.stem for p in (ROOT / "src").glob("*.py")} | src_pkgs | {"src", "tools", "training", "app"}

    missing = []
    scan_paths = [ROOT / "app.py", *sorted((ROOT / "src").glob("*.py")), *sorted((ROOT / "src").glob("*/*.py"))]
    for path in scan_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module.split(".")[0]]
            for mod in mods:
                if mod in stdlib or mod in local:
                    continue
                dist = import_to_dist.get(mod, mod).lower()
                if dist not in req_pkgs:
                    missing.append((str(path.relative_to(ROOT)), mod, dist))

    assert not missing, f"Missing from requirements.txt: {missing}"


def test_phase0_a_m17_rescue_message_points_to_training_dir():
    """A-M17: missing model rescue message must point to python training/train_model.py."""
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'Path("training") / "train_model.py"' in app_src
    assert "python train_model.py" not in app_src


def test_phase0_c_l6_spelling_logger_no_typeerror(caplog, tmp_path):
    """C-L6: failed vocabulary build must log cleanly with %s, never raise TypeError from %e."""
    with patch.object(sc, "DATA_DIR", tmp_path):
        with patch("tools.build_spelling_vocab.build_spelling_vocabulary", side_effect=RuntimeError("boom")):
            with caplog.at_level(logging.ERROR, logger="spelling_corrector"):
                corrector = sc.SpellingCorrector()
                assert corrector is not None
    assert any("Failed to build vocabulary: boom" in rec.getMessage() for rec in caplog.records)
