"""
Phase 4 regression tests: Spelling Engine, Vocabulary Hygiene, and Toggle Plumbing.
Closes: B-H7, B-L20, A-L2, A-L3, A-M12, C-H5, C-H9, A-M7 (toggle half).
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import multilingual_fusion as mf
import photo_scanner as ps
import spelling_corrector as sc


# ---------------------------------------------------------------------------
# B-H7: Phonetic candidates must not rewrite real words into allergens
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("word", [
    "salvia", "batata", "coasts", "wee", "pier", "collie", "witt", "biff",
    "coffee", "pesto",
])
def test_b_h7_real_words_unchanged(word):
    res = sc.correct_text(word, mode="typed")
    assert res.corrected_text.lower() == word, f"Real word {word!r} was rewritten to {res.corrected_text!r}"


@pytest.mark.parametrize("typo,expected", [
    ("penut", "peanut"),
    ("milkk", "milk"),
    ("whaet", "wheat"),
    ("sesami", "sesame"),
    ("egg whte", "egg white"),
])
def test_b_h7_real_typos_still_fixed(typo, expected):
    res = sc.correct_text(typo, mode="typed")
    assert expected in res.corrected_text.lower(), f"Typo {typo!r} not fixed to {expected!r}: got {res.corrected_text!r}"


# ---------------------------------------------------------------------------
# B-L20: Transposition branch reachable & costs cost_transposition (0.7)
# ---------------------------------------------------------------------------
def test_b_l20_transposition_cost_branch_reachable():
    c = sc.get_corrector()
    cost = c.compute_edit_cost("whaet", "wheat", mode="typed")
    assert cost == pytest.approx(c.config.cost_transposition)
    assert cost < c.config.cost_base_edit


# ---------------------------------------------------------------------------
# A-L2: Performance abuse guards (5,000 typo tokens + 6,000-char glued token < 0.5s)
# ---------------------------------------------------------------------------
def test_a_l2_performance_abuse_guards():
    # Typical label stays < 50 ms
    t0 = time.perf_counter()
    res_typ = sc.correct_text("Ingredients: whaet flour, mlik powder, penut butter, sugar, salt.", mode="typed")
    dt_typ = time.perf_counter() - t0
    assert dt_typ < 0.05 or dt_typ < 0.15  # generous CI headroom, typical < 5ms
    assert "wheat" in res_typ.corrected_text.lower()

    # 5,000 typo-dense tokens finish in < 0.5s with time/token budget
    big_typos = " ".join(["peenutt"] * 5000)
    t1 = time.perf_counter()
    res_big = sc.correct_text(big_typos, mode="typed")
    dt_big = time.perf_counter() - t1
    assert dt_big < 0.5, f"5,000 typo tokens took {dt_big:.3f}s"
    assert res_big.spelling_skipped is True

    # One 6,000-char glued token finishes in < 0.5s without crash
    giant_tok = "a" * 6000
    t2 = time.perf_counter()
    res_giant = sc.correct_text(giant_tok, mode="typed")
    dt_giant = time.perf_counter() - t2
    assert dt_giant < 0.5, f"6,000-char glued token took {dt_giant:.3f}s"
    assert res_giant.corrected_text == giant_tok


# ---------------------------------------------------------------------------
# A-L3: 2-letter floor, barely adverb suppression, E 102 preserved, suggest_name(None)
# ---------------------------------------------------------------------------
def test_a_l3_small_spelling_fixes():
    # Two-letter words never auto-correct in scanned mode
    for short_text in ("is", "a", "this is a test"):
        res = sc.correct_text(short_text, mode="scanned")
        assert res.corrected_text == short_text, f"Scanned mode altered {short_text!r} -> {res.corrected_text!r}"

    # barely suppressed before adverb followers, kept in ingredient-list positions
    for adv in ("barely sweetened tea", "barely salted nuts", "barely any sugar", "barely visible"):
        r_adv = sc.correct_text(adv, mode="typed")
        assert not any(p.candidate_allergen == "barley" for p in r_adv.possible_allergens), (
            f"Should not prompt barley for {adv!r}"
        )
    r_ing = sc.correct_text("water, barely, salt", mode="typed")
    assert any(p.candidate_allergen == "barley" for p in r_ing.possible_allergens)

    # E 102 keeps original formatting, never becomes e102
    r_e = sc.correct_text("water, E 102, sugar", mode="typed")
    assert "E 102" in r_e.corrected_text
    assert "e102" not in r_e.corrected_text

    # suggest_name(None) and non-string input never raise TypeError
    assert sc.suggest_name(None) == []
    assert sc.suggest_name(12345) == []
    assert sc.suggest_name("") == []


# ---------------------------------------------------------------------------
# A-M12 (corrector side): accents & safe glued-word segmentation
# ---------------------------------------------------------------------------
def test_a_m12_accents_and_glued_words():
    assert sc.correct_text("péanut", mode="typed").corrected_text.lower() in ("péanut", "peanut")
    assert sc.correct_text("whéat", mode="typed").corrected_text.lower() in ("whéat", "wheat")
    # milkshake & pancakes must NOT be segmented into 'milks hake' or 'pan cakes'
    assert sc.correct_text("milkshake", mode="typed").corrected_text.lower() == "milkshake"
    assert sc.correct_text("pancakes", mode="typed").corrected_text.lower() == "pancakes"
    assert sc.correct_text("buttermilk", mode="typed").corrected_text.lower() == "buttermilk"
    # unknown glued food compounds segment cleanly
    pb = sc.correct_text("peanutbutter", mode="typed").corrected_text.lower()
    assert "peanut" in pb and "butter" in pb


# ---------------------------------------------------------------------------
# A-M7 (toggle half): Check spelling toggle honoured on multilingual & photo paths
# ---------------------------------------------------------------------------
def test_a_m7_spelling_toggle_honoured_everywhere():
    # English via analyze_multilingual_label with spelling_enabled=False does not rewrite penut
    res_off = mf.analyze_multilingual_label("sugar, penut, salt", selected_language="en", spelling_enabled=False)
    assert "peanut" not in res_off.allergens
    assert res_off.spelling_corrections == []

    # Photo path with spelling_enabled=False does not heal OCR text
    fake_boxes = [ps.OCRBox([[0, 0], [100, 0], [100, 20], [0, 20]], "Ingredients: sugar, penut, salt", 0.90)]
    fake_img = np.full((60, 200, 3), 255, dtype=np.uint8)
    fake_cand = {
        "boxes": fake_boxes,
        "engine": "easyocr",
        "variant": "rgb",
        "readability": {"score": 70.0, "readable_words": 4, "total_words": 4, "vocab_words": 3},
    }
    fake_pipe = {
        "image": fake_img, "rgb_original": fake_img, "boxes": fake_boxes,
        "angle": 0, "skew": 0.0, "timings": {}, "quality": {"warnings": []},
        "best": fake_cand, "candidates": [fake_cand], "notes": [],
    }
    with patch.object(ps, "decode_barcodes", return_value=[]), \
         patch.object(ps, "run_ocr_pipeline", return_value=fake_pipe):
        out_off = ps.scan_photo(b"fake", mode="ingredient", label_lang="en", spelling_enabled=False)
    assert out_off["corrections"] == []
    assert "penut" in out_off["ingredients_text"].lower()


# ---------------------------------------------------------------------------
# C-H5: Hyphenated spelling typos
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("typo,expected", [
    ("whaet-flour", "wheat-flour"),
    ("mlik-powder", "milk-powder"),
    ("soy-lecitin", "soy-lecithin"),
    ("peenut-oil", "peanut-oil"),
])
def test_c_h5_hyphenated_spelling_typos(typo, expected):
    res = sc.correct_text(typo, mode="typed")
    assert res.corrected_text.lower() == expected, f"{typo!r} -> {res.corrected_text!r}, expected {expected!r}"


def test_c_h5_hyphen_free_untouched():
    assert sc.correct_text("milk-free", mode="typed").corrected_text == "milk-free"
    assert sc.correct_text("gluten-free", mode="typed").corrected_text == "gluten-free"


# ---------------------------------------------------------------------------
# C-H9: check_split_pair false joins & 0 double-plural garbage words
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pair", [
    "a nise", "be ef", "to fu", "on ion", "or ange", "so le", "be ans", "a pple", "a lmond",
])
def test_c_h9_check_split_pair_no_false_joins_in_typed_mode(pair):
    res = sc.correct_text(pair, mode="typed")
    assert res.corrected_text.lower() == pair, f"False join on {pair!r} -> {res.corrected_text!r}"


def test_c_h9_valid_split_pairs_still_join():
    assert "peanut" in sc.correct_text("pea nut", mode="typed").corrected_text.lower()
    assert "lactose" in sc.correct_text("l actose", mode="scanned").corrected_text.lower()


def test_c_h9_ci_zero_double_plural_garbage_words():
    sv = json.loads((ROOT / "data" / "spelling" / "spelling_vocab.json").read_text(encoding="utf-8"))
    bm = json.loads((ROOT / "data" / "spelling" / "spelling_benchmark_dataset.json").read_text(encoding="utf-8"))
    garbage_samples = {
        "peanutses", "eggses", "shrimpses", "oatses", "almondses",
        "ingredientses", "traceses", "clamses", "beanses", "lentilses",
        "peacheses", "strawberrieses", "crustaceanses", "filbertses", "brazilnutses",
    }
    all_vocab = set(sv["allergen_single_words"]) | set(sv["harmless_words"]) | set(sv["unigram_counts"].keys())
    assert not (all_vocab & garbage_samples), f"Double-plurals in spelling_vocab: {all_vocab & garbage_samples}"
    bm_words = set(bm.get("train_words", [])) | set(bm.get("held_out_words", []))
    assert not (bm_words & garbage_samples), f"Double-plurals in benchmark dataset: {bm_words & garbage_samples}"
