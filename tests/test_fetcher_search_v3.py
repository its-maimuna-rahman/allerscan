"""
Phase 8 regression & verification tests for Dish Fetcher & Product Search
(closes A-H7, B-M16, B-L9, C-M8).
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import food_fetcher as ff
from multilingual_fusion import analyze_multilingual_label
from nlp_parser import parse_label


@pytest.fixture(autouse=True)
def _clean_cache():
    ff.clear_fetch_cache()
    yield
    ff.clear_fetch_cache()


# ===========================================================================
# 1. 12.1 A-H7 — No fabricated "General Ingredient Estimate" fallback
# ===========================================================================
@pytest.mark.parametrize("bad_query", [
    "xyzzy_nonexistent_dish_999",
    "a" * 200,
    "a",
    "xyz",
    "   ",
])
def test_a_h7_unknown_dishes_fail_honestly_never_fabricated(bad_query):
    with patch.object(ff, "_fetch_json", return_value=None):
        res = ff.fetch_general_food_ingredients(bad_query)
    assert res["success"] is False
    assert res["ingredients_text"] == ""
    assert "General Ingredient Estimate" not in res.get("source", "")
    assert "couldn't find reliable ingredients" in res.get("error", "").lower()


# ===========================================================================
# 2. 12.2 — Relevance check & EXPECTED_CORE on online hits
# ===========================================================================
def test_12_2_online_relevance_and_expected_core_rejects_bad_hits():
    # Bad hit 1: margherita pizza -> cassava chorizo pizza with no wheat/flour/dough -> rejected
    assert ff.is_relevant_online_hit("margherita pizza", "Cassava Margherita Pizza", "cassava, chorizo, tomato, mozzarella") is False
    # Bad hit 2: sushi -> fish-free & rice-free -> rejected
    assert ff.is_relevant_online_hit("sushi", "Sushi Bowl", "avocado, cucumber, tofu, sesame oil") is False
    # Bad hit 3: single-char query 'a' -> flan -> rejected
    assert ff.is_relevant_online_hit("a", "Flan", "milk, eggs, sugar") is False
    # Good hit: margherita pizza with wheat flour -> accepted
    assert ff.is_relevant_online_hit("margherita pizza", "Classic Margherita Pizza", "wheat flour, mozzarella cheese, tomato sauce, olive oil, basil") is True

    # Mocked TheMealDB returning a bad hit followed by a good hit
    def fake_fetch(url, **kwargs):
        if "themealdb" in url:
            return {
                "meals": [
                    {
                        "strMeal": "Cassava Pizza",
                        "strIngredient1": "cassava", "strMeasure1": "200g",
                        "strIngredient2": "chorizo", "strMeasure2": "100g",
                    },
                    {
                        "strMeal": "Margherita Pizza",
                        "strIngredient1": "wheat flour", "strMeasure1": "300g",
                        "strIngredient2": "mozzarella", "strMeasure2": "150g",
                        "strIngredient3": "tomato", "strMeasure3": "100g",
                    },
                ]
            }
        return None

    with patch.object(ff, "_fetch_json", side_effect=fake_fetch):
        res = ff.fetch_general_food_ingredients("margherita pizza")
    assert res["success"] is True
    assert "wheat flour" in res["ingredients_text"].lower()
    assert "online recipe (unverified)" in res["source"].lower()


# ===========================================================================
# 3. 12.3 — Protein variants in templates (biryani, pad thai, chow mein)
# ===========================================================================
def test_12_3_protein_variants_never_silently_default_to_chicken():
    egg_b = ff.resolve_culinary_template("egg biryani")
    assert egg_b and "egg" in egg_b["ingredients_text"].lower()
    assert "chicken," not in egg_b["ingredients_text"].lower()

    paneer_b = ff.resolve_culinary_template("paneer biryani")
    assert paneer_b and "paneer" in paneer_b["ingredients_text"].lower()

    fish_b = ff.resolve_culinary_template("fish biryani")
    assert fish_b and "fish" in fish_b["ingredients_text"].lower()

    prawn_b = ff.resolve_culinary_template("prawn biryani")
    assert prawn_b and "prawn" in prawn_b["ingredients_text"].lower()

    veg_b = ff.resolve_culinary_template("veg biryani")
    assert veg_b and "chicken" not in veg_b["ingredients_text"].lower()

    tofu_pt = ff.resolve_culinary_template("tofu pad thai")
    assert tofu_pt and "tofu" in tofu_pt["ingredients_text"].lower()
    assert "shrimp" not in tofu_pt["ingredients_text"].lower()
    assert "chicken" not in tofu_pt["ingredients_text"].lower()

    shrimp_pt = ff.resolve_culinary_template("shrimp pad thai")
    assert shrimp_pt and "shrimp" in shrimp_pt["ingredients_text"].lower()

    # Unknown protein word -> included dynamically, never silently chicken
    duck_b = ff.resolve_culinary_template("duck biryani")
    assert duck_b and "duck" in duck_b["ingredients_text"].lower()
    rabbit_b = ff.resolve_culinary_template("rabbit biryani")
    assert rabbit_b and "rabbit" in rabbit_b["ingredients_text"].lower() and "chicken" not in rabbit_b["ingredients_text"].lower()


# ===========================================================================
# 4. 12.4 — Network hygiene: deadline, 1MB cap, caching (0 calls on 2nd fetch)
# ===========================================================================
def test_12_4_deadline_cache_and_streaming_size_cap():
    calls = 0

    def slow_fetch(url, **kwargs):
        nonlocal calls
        calls += 1
        time.sleep(0.25)
        return None

    t0 = time.monotonic()
    with patch.object(ff, "_fetch_json", side_effect=slow_fetch):
        res = ff.fetch_general_food_ingredients("unknown_slow_dish", deadline_seconds=0.4)
    dt = time.monotonic() - t0
    assert res["success"] is False
    assert dt < 1.2

    # Second call hits cache -> 0 network calls!
    calls_before = calls
    with patch.object(ff, "_fetch_json", side_effect=slow_fetch):
        res2 = ff.fetch_general_food_ingredients("unknown_slow_dish", deadline_seconds=0.4)
    assert res2["success"] is False
    assert calls == calls_before

    # Streaming response > 1 MB is aborted cleanly and returns None
    class HugeResp:
        def __init__(self):
            self.sent = 0
        def read(self, n):
            if self.sent > 2_000_000:
                return b""
            self.sent += n
            return b"x" * n
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    with patch("urllib.request.urlopen", return_value=HugeResp()):
        assert ff._fetch_json("https://example.invalid/huge") is None


# ===========================================================================
# 5. 12.5 & 12.7 — B-L9 parse_off & English-first ranking + French routing
# ===========================================================================
def test_b_l9_and_12_5_parse_off_fixes():
    payload = {
        "products": [
            # French product with high scans, no English text
            {
                "code": "3017620422003",
                "product_name": "Pâte à tartiner",
                "brands": "Skippy FR",
                "lang": "fr",
                "countries": "France",
                "ingredients_text_en": "   ",  # whitespace-only must fall through to ingredients_text!
                "ingredients_text": "Sucre, arachides, lait écrémé",
                "traces": "en:gluten,fr:lait,gluten: wheat",
                "unique_scans_n": 5000,
                "additives_tags": ["en:e322"],
            },
            # English product with lower scans -> MUST rank first for English query!
            {
                "code": "0037600105170",
                "product_name_en": "Skippy Peanut Butter",
                "brands": "Skippy",
                "lang": "en",
                "countries": "United States",
                "ingredients_text_en": "Roasted peanuts, sugar, hydrogenated vegetable oil, salt",
                "traces": ["en:milk", "fr:soja"],  # list traces!
                "unique_scans_n": 200,
                "additives_tags": [],
            },
            # None traces
            {
                "code": "1111111111116",
                "product_name": "Plain Salt",
                "ingredients_text": "Salt",
                "traces": None,
                "unique_scans_n": 10,
            },
        ]
    }
    hits = ff.parse_off(payload, limit=10, query_lang="en")
    assert len(hits) == 3
    # English product ranked first despite fewer scans
    assert hits[0]["code"] == "0037600105170"
    assert "May contain traces of milk, soja." in hits[0]["text"]

    # French product fell through whitespace-only ingredients_text_en AND preserved "gluten: wheat" (not "glut wheat"!)
    fr_hit = next(h for h in hits if h["code"] == "3017620422003")
    assert fr_hit["lang"] == "fr"
    assert "arachides" in fr_hit["text"]
    assert "glut wheat" not in fr_hit["text"]
    assert "gluten: wheat" in fr_hit["text"]
    assert "en:gluten" not in fr_hit["text"] and "fr:lait" not in fr_hit["text"]

    # Routing French product through multilingual analysis in French detects peanut & cow_milk
    mres = analyze_multilingual_label(fr_hit["text"], selected_language=fr_hit["lang"])
    assert "peanut" in mres.allergens and "cow_milk" in mres.allergens


# ===========================================================================
# 6. 12.6 B-M16 & 12.8 C-M8 — Template boundaries, blocklist, dietary override, query_themealdb("   ")
# ===========================================================================
@pytest.mark.parametrize("non_dish", [
    "cream of tartar",
    "cream of rice",
    "cream of coconut",
    "apple pie spice",
    "pancake mix",
    "waffle fries",
    "pancake syrup",
    "vegan lasagna",
    "vegan carbonara",
    "dairy free pancakes",
    "non-dairy cream soup",
    "gluten free lasagna",
])
def test_b_m16_and_c_m8_blocked_and_dietary_override_never_match_templates(non_dish):
    assert ff.resolve_culinary_template(non_dish) is None, f"Should NOT match template: {non_dish!r}"


@pytest.mark.parametrize("real_dish", [
    "cream soup",
    "cream of mushroom",
    "apple pie",
    "pancakes",
])
def test_b_m16_real_dish_controls_still_match_templates(real_dish):
    res = ff.resolve_culinary_template(real_dish)
    assert res is not None and res["success"] is True


def test_c_m8_query_themealdb_whitespace_no_indexerror():
    assert ff.query_themealdb("   ") is None
    assert ff.query_themealdb("") is None
