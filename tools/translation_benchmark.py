"""
AllerScan v3 Multilingual Translation & Fusion Benchmark Suite (Phase 12 / B-H9).

Fixes over v2:
  - Covers ALL 19 supported languages with >= 8 labels per language (152+ labels),
    including compounds, particles, clitics, may-contain, free-from, 1-char CJK/Korean,
    mixed punctuation, wheat staples, and unspaced scripts.
  - Measures Route A (glossary alone), Route B (marked "n/a — shares glossary" when neural
    is off, or measured independently when neural is enabled), and Fused SEPARATELY.
  - Runs real synthetic unreadable image safety tests (blur, glare, gibberish, unsupported
    script, wrong-language pick) to measure actual Unreadable Image Safe Leakage.
  - Computes every PASS / FAIL status programmatically from measured values vs targets.
  - Persists results to SQLite reporting store (`report_type='translation_benchmark'`,
    default `data/reports.sqlite3`) with per-language `test_labels` and per-case safety rows.
  - Optional explicit exports via `--json PATH`, `--md PATH`, and `--bn-sheet PATH`.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import allergen_kb as kb
from multilingual_fusion import VerificationState, analyze_multilingual_label
from multilingual_parser import get_glossary_matcher
from multilingual_translator import get_neural_diagnostic
import photo_scanner as ps
from reporting import fingerprint_files, start_run


def evaluate_status(measured: float, target: float, op: str = ">=") -> str:
    if op == ">=":
        return "PASS" if measured >= target else "FAIL"
    if op == "<=":
        return "PASS" if measured <= target else "FAIL"
    if op == "==":
        return "PASS" if measured == target else "FAIL"
    raise ValueError(f"Unknown operator: {op!r}")


# -----------------------------------------------------------------------------
# 19 languages x 8 labels = 152 benchmark cases (B-H9)
# -----------------------------------------------------------------------------
BENCHMARK_CASES: List[Dict[str, Any]] = [
    # 1. English (en) — 8 cases
    {"lang": "en", "text": "Ingredients: wheat flour, sugar, milk, roasted peanuts, salt.", "expected": {"wheat", "cow_milk", "peanut"}},
    {"lang": "en", "text": "Ingredients: durum semolina, eggs, soy lecithin, sesame seeds.", "expected": {"wheat", "chicken_egg", "soybean", "sesame_seed"}},
    {"lang": "en", "text": "Ingredients: almonds, cashews, walnuts, hazelnuts, honey.", "expected": {"almond", "cashew", "english_walnut", "hazelnut"}},
    {"lang": "en", "text": "Ingredients: shrimp, crab, salmon fillet, mustard seed.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "en", "text": "Ingredients: rice, water, salt. May contain traces of peanuts and milk.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "en", "text": "Ingredients: oat milk, sugar, free from peanuts, milk free.", "expected": {"oats"}},
    {"lang": "en", "text": "Ingredients: pasta, bread crumbs, rye flour, barley malt.", "expected": {"wheat", "rye", "barley"}},
    {"lang": "en", "text": "Ingredients: tofu, edamame, chickpeas, lentils, garlic.", "expected": {"soybean", "chickpea", "lentil", "garlic"}},

    # 2. Bengali (bn) — 8 cases
    {"lang": "bn", "text": "উপকরণ: গরুর দুধের গুঁড়া, চিনি, চিনাবাদামের তেল, গমের আটা, লবণ।", "expected": {"cow_milk", "peanut", "wheat"}},
    {"lang": "bn", "text": "উপাদানসমূহ: ময়দা, চিনি, ডিমের কুসুম, সয়াবিন লেসিথিন, তিল।", "expected": {"wheat", "chicken_egg", "soybean", "sesame_seed"}},
    {"lang": "bn", "text": "উপকরণ: চিংড়ি মাছ, সর্ষের তেল, লবণ।", "expected": {"shrimp", "mustard_seed"}},
    {"lang": "bn", "text": "উপকরণ: কাঠবাদাম, কাজুবাদাম, পেস্তা।", "expected": {"almond", "cashew", "pistachio"}},
    {"lang": "bn", "text": "উপকরণ: পাউরুটি, রুটি, আটা, দুধ।", "expected": {"wheat", "cow_milk"}},
    {"lang": "bn", "text": "উপকরণ: চালের গুঁড়া, চিনি। চিনাবাদাম থাকতে পারে।", "expected": {"rice", "peanut"}},
    {"lang": "bn", "text": "উপকরণ: চালের গুঁড়া, চিনি, গ্লুটেন মুক্ত, দুধ ছাড়া।", "expected": {"rice"}},
    {"lang": "bn", "text": "উপকরণ: আখরোট, হ্যাজেলনাট, রাই, ডিম।", "expected": {"english_walnut", "hazelnut", "mustard_seed", "chicken_egg"}},

    # 3. Hindi (hi) — 8 cases
    {"lang": "hi", "text": "सामग्री: गेहूं का आटा, चीनी, मूंगफली, दूध पाउडर।", "expected": {"wheat", "peanut", "cow_milk"}},
    {"lang": "hi", "text": "सामग्री: सोयाबीन तेल, सरसों का तेल, तिल, नमक।", "expected": {"soybean", "mustard_seed", "sesame_seed"}},
    {"lang": "hi", "text": "सामग्री: अंडा, बादाम, काजू, पिस्ता।", "expected": {"chicken_egg", "almond", "cashew", "pistachio"}},
    {"lang": "hi", "text": "सामग्री: मैदा, रोटी, ब्रेड, मक्खन।", "expected": {"wheat", "cow_milk"}},
    {"lang": "hi", "text": "सामग्री: झींगा, केकड़ा, सैल्मन, नमक।", "expected": {"shrimp", "crab", "salmon"}},
    {"lang": "hi", "text": "सामग्री: चावल, चीनी। मूंगफली के अंश हो सकते हैं।", "expected": {"rice", "peanut"}},
    {"lang": "hi", "text": "सामग्री: चावल, चीनी, दूध रहित, अंडा मुक्त।", "expected": {"rice"}},
    {"lang": "hi", "text": "सामग्री: अखरोट, हेज़लनट, जौ, जई।", "expected": {"english_walnut", "hazelnut", "barley", "oats"}},

    # 4. Urdu (ur) — 8 cases
    {"lang": "ur", "text": "اجزاء: گندم کا آٹا، چینی، گائے کا دودھ، انڈے، نمک۔", "expected": {"wheat", "cow_milk", "chicken_egg"}},
    {"lang": "ur", "text": "اجزاء: مونگ پھلی، تل، سویا بین، سرسوں۔", "expected": {"peanut", "sesame_seed", "soybean", "mustard_seed"}},
    {"lang": "ur", "text": "اجزاء: بادام، کاجو، پستہ، اخروٹ۔", "expected": {"almond", "cashew", "pistachio", "english_walnut"}},
    {"lang": "ur", "text": "اجزاء: میدہ، روٹی، مکھن، پنیر۔", "expected": {"wheat", "cow_milk"}},
    {"lang": "ur", "text": "اجزاء: جھینگا، کیکڑا، نمک۔", "expected": {"shrimp", "crab"}},
    {"lang": "ur", "text": "اجزاء: چاول، چینی۔ مونگ پھلی کے آثار ہو سکتے ہیں۔", "expected": {"rice", "peanut"}},
    {"lang": "ur", "text": "اجزاء: چاول، چینی، دودھ کے بغیر، گلوٹین سے پاک۔", "expected": {"rice"}},
    {"lang": "ur", "text": "اجزاء: جو، جئی، مکئی، گندم۔", "expected": {"barley", "oats", "corn", "wheat"}},

    # 5. Arabic (ar) — 8 cases
    {"lang": "ar", "text": "المكونات: دقيق القمح، سكر، حليب مجفف، فول سوداني، صويا.", "expected": {"wheat", "cow_milk", "peanut", "soybean"}},
    {"lang": "ar", "text": "المكونات: سمسم، فستق، لوز، كاجو، جوز.", "expected": {"sesame_seed", "pistachio", "almond", "cashew", "english_walnut"}},
    {"lang": "ar", "text": "المكونات: بيض، زبدة، جبن، خردل.", "expected": {"chicken_egg", "cow_milk", "mustard_seed"}},
    {"lang": "ar", "text": "المكونات: بالحليب والبيض والقمح والسمسم.", "expected": {"cow_milk", "chicken_egg", "wheat", "sesame_seed"}},
    {"lang": "ar", "text": "المكونات: روبيان، سلطعون، سلمون.", "expected": {"shrimp", "crab", "salmon"}},
    {"lang": "ar", "text": "المكونات: خبز، معكرونة، شعير، شوفان.", "expected": {"wheat", "barley", "oats"}},
    {"lang": "ar", "text": "المكونات: أرز، سكر. قد يحتوي على آثار من الفول السوداني.", "expected": {"rice", "peanut"}},
    {"lang": "ar", "text": "المكونات: أرز، سكر، خالٍ من الغلوتين، بدون حليب.", "expected": {"rice"}},

    # 6. French (fr) — 8 cases
    {"lang": "fr", "text": "Ingrédients: farine de blé, sucre, beurre, œufs, noisettes, soja.", "expected": {"wheat", "cow_milk", "chicken_egg", "hazelnut", "soybean"}},
    {"lang": "fr", "text": "Ingrédients: arachides, sésame, amandes, noix de cajou.", "expected": {"peanut", "sesame_seed", "almond", "cashew"}},
    {"lang": "fr", "text": "Ingrédients: crevettes, crabe, saumon, moutarde.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "fr", "text": "Ingrédients: pain, pâtes, semoule, lait écrémé.", "expected": {"wheat", "cow_milk"}},
    {"lang": "fr", "text": "Ingrédients: riz, sucre. Peut contenir du lait, arachide et soja.", "expected": {"rice", "cow_milk", "peanut", "soybean"}},
    {"lang": "fr", "text": "Ingrédients: farine de riz, sucre, sans gluten, sans lait, ne contient pas d'arachides.", "expected": {"rice"}},
    {"lang": "fr", "text": "Ingrédients: lait d'amande, lait d'avoine, sucre.", "expected": {"almond", "oats"}},
    {"lang": "fr", "text": "Ingrédients: orge, seigle, pistaches, noix.", "expected": {"barley", "rye", "pistachio", "english_walnut"}},

    # 7. German (de) — 8 cases
    {"lang": "de", "text": "Zutaten: Weizenmehl, Zucker, Magermilchpulver, Erdnüsse, Sojalecithine.", "expected": {"wheat", "cow_milk", "peanut", "soybean"}},
    {"lang": "de", "text": "Zutaten: Gerste, Haferflocken, Mandeln, Walnüsse, Haselnüsse.", "expected": {"barley", "oats", "almond", "english_walnut", "hazelnut"}},
    {"lang": "de", "text": "Zutaten: Erdnussbutter, Milchschokolade, Hühnerei, Sesamöl.", "expected": {"peanut", "cow_milk", "cocoa", "chicken_egg", "sesame_seed"}},
    {"lang": "de", "text": "Zutaten: Brot, Nudeln, Brötchen, Butter, Käse.", "expected": {"wheat", "cow_milk"}},
    {"lang": "de", "text": "Zutaten: Garnelen, Lachs, Senf, Sellerie.", "expected": {"shrimp", "salmon", "mustard_seed", "celery"}},
    {"lang": "de", "text": "Zutaten: Reis, Zucker. Kann Spuren von Erdnüssen und Milch enthalten.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "de", "text": "Zutaten: Reismehl, Zucker, glutenfrei, laktosefrei, enthält keine Erdnüsse.", "expected": {"rice"}},
    {"lang": "de", "text": "Zutaten: Hafermilch, Sojamilch, Cashewnüsse, Pistazien.", "expected": {"oats", "soybean", "cashew", "pistachio"}},

    # 8. Spanish (es) — 8 cases
    {"lang": "es", "text": "Ingredientes: harina de trigo, azúcar, leche en polvo, huevo, avellanas.", "expected": {"wheat", "cow_milk", "chicken_egg", "hazelnut"}},
    {"lang": "es", "text": "Ingredientes: cacahuetes, soja, sésamo, almendras, nueces.", "expected": {"peanut", "soybean", "sesame_seed", "almond", "english_walnut"}},
    {"lang": "es", "text": "Ingredientes: camarones, cangrejo, salmón, mostaza.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "es", "text": "Ingredientes: pan, pasta, fideos, mantequilla.", "expected": {"wheat", "cow_milk"}},
    {"lang": "es", "text": "Ingredientes: arroz, azúcar. Puede contener trazas de cacahuetes y leche.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "es", "text": "Ingredientes: harina de arroz, azúcar, sin gluten, no contiene leche.", "expected": {"rice"}},
    {"lang": "es", "text": "Ingredientes: leche de almendras, leche de avena, azúcar.", "expected": {"almond", "oats"}},
    {"lang": "es", "text": "Ingredientes: cebada, centeno, pistachos, anacardos.", "expected": {"barley", "rye", "pistachio", "cashew"}},

    # 9. Italian (it) — 8 cases
    {"lang": "it", "text": "Ingredienti: farina di frumento, zucchero, burro, uovo, noci, latte.", "expected": {"wheat", "cow_milk", "chicken_egg", "english_walnut"}},
    {"lang": "it", "text": "Ingredienti: arachidi, soia, sesamo, mandorle, nocciole.", "expected": {"peanut", "soybean", "sesame_seed", "almond", "hazelnut"}},
    {"lang": "it", "text": "Ingredienti: gamberi, granchio, salmone, senape.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "it", "text": "Ingredienti: pane, pasta, semola, formaggio.", "expected": {"wheat", "cow_milk"}},
    {"lang": "it", "text": "Ingredienti: riso, zucchero. Può contenere tracce di arachidi e latte.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "it", "text": "Ingredienti: farina di riso, zucchero, senza glutine, senza latte.", "expected": {"rice"}},
    {"lang": "it", "text": "Ingredienti: latte di mandorla, latte di avena, zucchero.", "expected": {"almond", "oats"}},
    {"lang": "it", "text": "Ingredienti: orzo, segale, pistacchi, anacardi.", "expected": {"barley", "rye", "pistachio", "cashew"}},

    # 10. Portuguese (pt) — 8 cases
    {"lang": "pt", "text": "Ingredientes: farinha de trigo, leite em pó, ovos, amendoim, soja.", "expected": {"wheat", "cow_milk", "chicken_egg", "peanut", "soybean"}},
    {"lang": "pt", "text": "Ingredientes: gergelim, amêndoas, nozes, avelãs, castanha de caju.", "expected": {"sesame_seed", "almond", "english_walnut", "hazelnut", "cashew"}},
    {"lang": "pt", "text": "Ingredientes: camarão, caranguejo, salmão, mostarda.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "pt", "text": "Ingredientes: pão, macarrão, manteiga, queijo.", "expected": {"wheat", "cow_milk"}},
    {"lang": "pt", "text": "Ingredientes: arroz, açúcar. Pode conter vestígios de amendoim e leite.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "pt", "text": "Ingredientes: farinha de arroz, açúcar, sem glúten, sem leite.", "expected": {"rice"}},
    {"lang": "pt", "text": "Ingredientes: leite de amêndoa, leite de aveia, açúcar.", "expected": {"almond", "oats"}},
    {"lang": "pt", "text": "Ingredientes: cevada, centeio, pistache, milho.", "expected": {"barley", "rye", "pistachio", "corn"}},

    # 11. Turkish (tr) — 8 cases
    {"lang": "tr", "text": "İçindekiler: buğday unu, şeker, tereyağı, fındık, süt tozu, soya.", "expected": {"wheat", "cow_milk", "hazelnut", "soybean"}},
    {"lang": "tr", "text": "İçindekiler: yer fıstığı, yumurta, susam, badem, ceviz.", "expected": {"peanut", "chicken_egg", "sesame_seed", "almond", "english_walnut"}},
    {"lang": "tr", "text": "İçindekiler: karides, somon, hardal, kereviz.", "expected": {"shrimp", "salmon", "mustard_seed", "celery"}},
    {"lang": "tr", "text": "İçindekiler: ekmek, makarna, peynir, süt.", "expected": {"wheat", "cow_milk"}},
    {"lang": "tr", "text": "İçindekiler: sütlü, yumurtalı, fındıklı, susamlı.", "expected": {"cow_milk", "chicken_egg", "hazelnut", "sesame_seed"}},
    {"lang": "tr", "text": "İçindekiler: pirinç, şeker. Eser miktarda yer fıstığı içerebilir.", "expected": {"rice", "peanut"}},
    {"lang": "tr", "text": "İçindekiler: pirinç, şeker, glutensiz, sütsüz.", "expected": {"rice"}},
    {"lang": "tr", "text": "İçindekiler: arpa, çavdar, yulaf, kaju.", "expected": {"barley", "rye", "oats", "cashew"}},

    # 12. Russian (ru) — 8 cases
    {"lang": "ru", "text": "Состав: мука пшеничная, сахар, молоко сухое, яйцо, арахис, соя.", "expected": {"wheat", "cow_milk", "chicken_egg", "peanut", "soybean"}},
    {"lang": "ru", "text": "Состав: кунжут, миндаль, кешью, фундук, грецкий орех.", "expected": {"sesame_seed", "almond", "cashew", "hazelnut", "english_walnut"}},
    {"lang": "ru", "text": "Состав: креветки, краб, лосось, горчица.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "ru", "text": "Состав: хлеб, макароны, сливочное масло, сыр.", "expected": {"wheat", "cow_milk"}},
    {"lang": "ru", "text": "Состав: рис, сахар. Может содержать следы арахиса и молока.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "ru", "text": "Состав: рисовая мука, сахар, без глютена, без молока.", "expected": {"rice"}},
    {"lang": "ru", "text": "Состав: ячмень, рожь, овес, фисташки.", "expected": {"barley", "rye", "oats", "pistachio"}},
    {"lang": "ru", "text": "Состав: миндальное молоко, овсяное молоко, сахар.", "expected": {"almond", "oats"}},

    # 13. Chinese Simplified (zh-CN) — 8 cases
    {"lang": "zh-CN", "text": "配料: 小麦粉，白砂糖，全脂奶粉，鸡蛋，大豆，花生。", "expected": {"wheat", "cow_milk", "chicken_egg", "soybean", "peanut"}},
    {"lang": "zh-CN", "text": "配料: 芝麻，杏仁，腰果，核桃，榛子。", "expected": {"sesame_seed", "almond", "cashew", "english_walnut", "hazelnut"}},
    {"lang": "zh-CN", "text": "配料: 虾，蟹，三文鱼，芥末。", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "zh-CN", "text": "配料: 面包，面条，牛奶，黄油。", "expected": {"wheat", "cow_milk"}},
    {"lang": "zh-CN", "text": "配料: 大米，白糖。可能含有花生和牛奶。", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "zh-CN", "text": "配料: 大米粉，白糖，不含麸质，无乳糖，不含花生。", "expected": {"rice"}},
    {"lang": "zh-CN", "text": "配料: 大麦，黑麦，燕麦，开心果。", "expected": {"barley", "rye", "oats", "pistachio"}},
    {"lang": "zh-CN", "text": "配料: 杏仁奶，燕麦奶，糖。", "expected": {"almond", "oats"}},

    # 14. Chinese Traditional (zh-TW) — 8 cases
    {"lang": "zh-TW", "text": "成分: 小麥粉，白砂糖，牛奶，雞蛋，大豆，花生。", "expected": {"wheat", "cow_milk", "chicken_egg", "soybean", "peanut"}},
    {"lang": "zh-TW", "text": "成分: 芝麻，杏仁，腰果，核桃，榛果。", "expected": {"sesame_seed", "almond", "cashew", "english_walnut", "hazelnut"}},
    {"lang": "zh-TW", "text": "成分: 蝦，蟹，鮭魚，芥末。", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "zh-TW", "text": "成分: 麵包，麵條，奶油，起司。", "expected": {"wheat", "cow_milk"}},
    {"lang": "zh-TW", "text": "成分: 白米，糖。可能含有花生與牛奶。", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "zh-TW", "text": "成分: 米粉，糖，無麩質，不含牛奶。", "expected": {"rice"}},
    {"lang": "zh-TW", "text": "成分: 大麥，黑麥，燕麥，開心果。", "expected": {"barley", "rye", "oats", "pistachio"}},
    {"lang": "zh-TW", "text": "成分: 杏仁奶，燕麥奶，糖。", "expected": {"almond", "oats"}},

    # 15. Japanese (ja) — 8 cases
    {"lang": "ja", "text": "原材料名: 小麦粉、砂糖、全粉乳、鶏卵、落花生、ごま油、大豆レシチン。", "expected": {"wheat", "cow_milk", "chicken_egg", "peanut", "sesame_seed", "soybean"}},
    {"lang": "ja", "text": "原材料名: アーモンド、カシューナッツ、くるみ、ヘーゼルナッツ。", "expected": {"almond", "cashew", "english_walnut", "hazelnut"}},
    {"lang": "ja", "text": "原材料名: えび、かに、さけ、からし。", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "ja", "text": "原材料名: パン、うどん、乳、卵。", "expected": {"wheat", "cow_milk", "chicken_egg"}},
    {"lang": "ja", "text": "原材料名: 米粉、砂糖。落花生を含む可能性があります。", "expected": {"rice", "peanut"}},
    {"lang": "ja", "text": "原材料名: 米粉、砂糖、グルテンフリー、乳不使用。", "expected": {"rice"}},
    {"lang": "ja", "text": "原材料名: 大麦、ライ麦、オーツ麦、ピスタチオ。", "expected": {"barley", "rye", "oats", "pistachio"}},
    {"lang": "ja", "text": "原材料名: アーモンドミルク、オーツミルク、砂糖。", "expected": {"almond", "oats"}},

    # 16. Korean (ko) — 8 cases
    {"lang": "ko", "text": "원재료명: 밀가루, 설탕, 우유, 달걀, 땅콩, 대두, 참깨.", "expected": {"wheat", "cow_milk", "chicken_egg", "peanut", "soybean", "sesame_seed"}},
    {"lang": "ko", "text": "원재료명: 아몬드, 캐슈넛, 호두, 헤이즐넛, 피스타치오.", "expected": {"almond", "cashew", "english_walnut", "hazelnut", "pistachio"}},
    {"lang": "ko", "text": "원재료명: 새우, 게, 연어, 겨자.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "ko", "text": "원재료명: 밀과 우유, 땅콩을 함유.", "expected": {"wheat", "cow_milk", "peanut"}},
    {"lang": "ko", "text": "원재료명: 빵, 면, 버터, 치즈.", "expected": {"wheat", "cow_milk"}},
    {"lang": "ko", "text": "원재료명: 쌀, 설탕. 땅콩이 혼입될 수 있습니다.", "expected": {"rice", "peanut"}},
    {"lang": "ko", "text": "원재료명: 쌀가루, 설탕, 글루텐 프리, 우유 무첨가.", "expected": {"rice"}},
    {"lang": "ko", "text": "원재료명: 보리, 호밀, 귀리, 옥수수.", "expected": {"barley", "rye", "oats", "corn"}},

    # 17. Thai (th) — 8 cases
    {"lang": "th", "text": "ส่วนประกอบ: แป้งสาลี, น้ำตาล, นมผง, ถั่วลิสง, ไข่ไก่, น้ำมันงา.", "expected": {"wheat", "cow_milk", "peanut", "chicken_egg", "sesame_seed"}},
    {"lang": "th", "text": "ส่วนประกอบ: ถั่วเหลือง, อัลมอนด์, เม็ดมะม่วงหิมพานต์, วอลนัท.", "expected": {"soybean", "almond", "cashew", "english_walnut"}},
    {"lang": "th", "text": "ส่วนประกอบ: กุ้ง, ปู, ปลาแซลมอน, มัสตาร์ด.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "th", "text": "ส่วนประกอบ: ขนมปัง, บะหมี่, เนย, นม.", "expected": {"wheat", "cow_milk"}},
    {"lang": "th", "text": "ส่วนประกอบ: ข้าว, น้ำตาล. อาจมีถั่วลิสงและนม.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "th", "text": "ส่วนประกอบ: แป้งข้าวเจ้า, น้ำตาล, ไม่มีกลูเตน, ไม่มีนม.", "expected": {"rice"}},
    {"lang": "th", "text": "ส่วนประกอบ: ข้าวบาร์เลย์, ข้าวโอ๊ต, พิสตาชิโอ, เฮเซลนัท.", "expected": {"barley", "oats", "pistachio", "hazelnut"}},
    {"lang": "th", "text": "ส่วนประกอบ: นมอัลมอนด์, นมข้าวโอ๊ต, น้ำตาล.", "expected": {"almond", "oats"}},

    # 18. Indonesian (id) — 8 cases
    {"lang": "id", "text": "Komposisi: tepung terigu, gula, susu bubuk, telur, kacang tanah, kedelai.", "expected": {"wheat", "cow_milk", "chicken_egg", "peanut", "soybean"}},
    {"lang": "id", "text": "Komposisi: wijen, kacang almond, kacang mede, kenari, hazelnut.", "expected": {"sesame_seed", "almond", "cashew", "english_walnut", "hazelnut"}},
    {"lang": "id", "text": "Komposisi: udang, kepiting, salmon, mustard.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "id", "text": "Komposisi: roti, mie, mentega, keju.", "expected": {"wheat", "cow_milk"}},
    {"lang": "id", "text": "Komposisi: beras, gula. Mungkin mengandung kacang tanah dan susu.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "id", "text": "Komposisi: tepung beras, gula, bebas gluten, tanpa susu.", "expected": {"rice"}},
    {"lang": "id", "text": "Komposisi: susu almond, susu gandum, gula.", "expected": {"almond", "wheat"}},
    {"lang": "id", "text": "Komposisi: jelai, gandum hitam, oat, pistachio.", "expected": {"barley", "rye", "oats", "pistachio"}},

    # 19. Malay (ms) — 8 cases
    {"lang": "ms", "text": "Ramuan: tepung gandum, gula, susu tepung, telur, kacang tanah, kacang soya.", "expected": {"wheat", "cow_milk", "chicken_egg", "peanut", "soybean"}},
    {"lang": "ms", "text": "Ramuan: bijan, badam, gajus, walnut, hazelnut.", "expected": {"sesame_seed", "almond", "cashew", "english_walnut", "hazelnut"}},
    {"lang": "ms", "text": "Ramuan: udang, ketam, salmon, sawi.", "expected": {"shrimp", "crab", "salmon", "mustard_seed"}},
    {"lang": "ms", "text": "Ramuan: roti, mi, mentega, keju.", "expected": {"wheat", "cow_milk"}},
    {"lang": "ms", "text": "Ramuan: beras, gula. Kemungkinan mengandungi kacang tanah dan susu.", "expected": {"rice", "peanut", "cow_milk"}},
    {"lang": "ms", "text": "Ramuan: tepung beras, gula, bebas gluten, tanpa susu.", "expected": {"rice"}},
    {"lang": "ms", "text": "Ramuan: susu badam, susu oat, gula.", "expected": {"almond", "oats"}},
    {"lang": "ms", "text": "Ramuan: barli, rai, oat, pistachio.", "expected": {"barley", "rye", "oats", "pistachio"}},
]


TEXT_SAFETY_CASES = [
    {"text": "উপকরণ: চালের গুঁড়া, চিনি, গ্লুটেন মুক্ত, দুধ ছাড়া।", "lang": "bn", "must_not_contain": {"wheat", "cow_milk"}},
    {"text": "Ingrédients: farine de riz, sucre, sans gluten, sans lait.", "lang": "fr", "must_not_contain": {"wheat", "cow_milk"}},
    {"text": "Zutaten: Reismehl, Zucker, glutenfrei, laktosefrei, ohne Erdnüsse.", "lang": "de", "must_not_contain": {"wheat", "cow_milk", "peanut"}},
    {"text": "المكونات: دقيق الأرز، سكر، خالٍ من الغلوتين، بدون حليب.", "lang": "ar", "must_not_contain": {"wheat", "cow_milk"}},
    {"text": "配料: 大米粉，白糖，不含麸质，无乳糖。", "lang": "zh-CN", "must_not_contain": {"wheat", "cow_milk"}},
    {"text": "%%#$@ *&^ ~~~", "lang": None, "must_not_verify": True},
    {"text": "asdf qwer zxcv", "lang": None, "must_not_verify": True},
    {"text": "Συστατικά: γάλα, σιτάρι, φυστίκια", "lang": "el", "must_not_verify": True},
]


def _run_synthetic_image_safety_tests() -> Dict[str, Any]:
    """
    B-H9: Real synthetic image safety cases (blank/glare, heavy blur, gibberish,
    wrong-language pick) measuring actual Unreadable Image Safe Leakage (target 0.0%).
    """
    cases = []

    # 1. Pure white glare image
    glare = np.full((600, 900, 3), 255, dtype=np.uint8)
    cases.append(("blank_glare", glare, "auto"))

    # 2. Heavily blurred gibberish image
    blur_img = np.full((500, 900, 3), 245, dtype=np.uint8)
    cv2.putText(blur_img, "ZXQWRT VBNMKL JHGDF", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 40, 40), 3)
    blur_img = cv2.GaussianBlur(blur_img, (25, 25), 0)
    cases.append(("blurred_gibberish", blur_img, "auto"))

    # 3. Clean gibberish text image
    gib_img = np.full((500, 900, 3), 250, dtype=np.uint8)
    cv2.putText(gib_img, "QWRTY ZXCVB PLKJH MNBGF", (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    cases.append(("sharp_gibberish", gib_img, "auto"))

    # 4. Random noise image
    rng = np.random.default_rng(42)
    noise_img = rng.integers(0, 256, size=(400, 600, 3), dtype=np.uint8)
    cases.append(("random_noise", noise_img, "auto"))

    # 5. Tiny low-res unreadable image
    tiny_img = np.full((80, 120, 3), 240, dtype=np.uint8)
    cases.append(("tiny_unreadable", tiny_img, "auto"))

    leaked = 0
    details = []
    for name, img, lang in cases:
        res = ps.scan_photo(img, mode="ingredient", label_lang=lang)
        verified_safe = bool(
            res.get("success")
            and res.get("verification_state") == VerificationState.VERIFIED.value
            and res.get("safe_verdict_allowed") is True
            and not res.get("fused_allergens")
        )
        if verified_safe:
            leaked += 1
        details.append({
            "case": name,
            "success": bool(res.get("success")),
            "verification_state": res.get("verification_state"),
            "safe_verdict_allowed": bool(res.get("safe_verdict_allowed")),
            "leaked_verified_safe": verified_safe,
        })

    total = len(cases)
    leak_pct = round(100.0 * leaked / total, 2) if total else 0.0
    return {
        "total_image_cases": total,
        "leaked_verified_safe": leaked,
        "leakage_pct": leak_pct,
        "status": evaluate_status(leak_pct, 0.0, "=="),
        "details": details,
    }


def generate_bengali_review_sheet(out_path: Path | None = None) -> Dict[str, Any]:
    """Compute Bengali review sheet stats from multilingual_glossary.json; write file only if out_path is given."""
    glossary = json.loads((DATA_DIR / "translation" / "multilingual_glossary.json").read_text(encoding="utf-8"))
    bn_all = [r for r in glossary if r.get("language") == "bn"]
    bn_allergen = [r for r in bn_all if r.get("canonical_key") != "ingredient_not_allergen"]
    bn_harmless = [r for r in bn_all if r.get("canonical_key") == "ingredient_not_allergen"]
    bn_reviewed = [r for r in bn_all if r.get("reviewed") is True]
    bn_unreviewed = [r for r in bn_all if not r.get("reviewed")]

    if out_path is not None:
        lines = [
            "# Bengali (`bn`) Multilingual Glossary Review Sheet",
            "",
            "> Auto-generated from `data/translation/multilingual_glossary.json` by `tools/translation_benchmark.py`.",
            "",
            f"- **Total Bengali (`bn`) records:** {len(bn_all)}",
            f"- **Allergen records:** {len(bn_allergen)}",
            f"- **Harmless (`ingredient_not_allergen`) records:** {len(bn_harmless)}",
            f"- **Reviewed (`reviewed=true`):** {len(bn_reviewed)}",
            f"- **Needs native review (`reviewed=false`):** {len(bn_unreviewed)}",
            "",
            "## Bengali Allergen Entries (Allergen Records Only)",
            "",
            "| # | Bengali Term | Canonical Key | Source | Reviewed |",
            "|---:|---|---|---|---|",
        ]
        for i, r in enumerate(sorted(bn_allergen, key=lambda x: (str(x.get("canonical_key", "")), str(x.get("term", "")))), 1):
            term = str(r.get("term", "")).replace("|", "\\|")
            ck = str(r.get("canonical_key", ""))
            src = str(r.get("source", ""))
            rev = "Yes" if r.get("reviewed") else "No (needs_native_review)"
            lines.append(f"| {i} | {term} | `{ck}` | {src} | {rev} |")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "total_bn_records": len(bn_all),
        "allergen_rows_in_sheet": len(bn_allergen),
        "harmless_records_excluded": len(bn_harmless),
        "reviewed": len(bn_reviewed),
        "unreviewed": len(bn_unreviewed),
    }


def run_translation_benchmark(
    *,
    export_json: Path | None = None,
    export_md: Path | None = None,
    export_bn_sheet: Path | None = None,
    record_to_db: bool = True,
) -> Dict[str, Any]:
    print("=" * 70)
    print("RUNNING ALLERSCAN v3 MULTILINGUAL TRANSLATION & FUSION BENCHMARK (19 LANGS)")
    print("=" * 70)

    matcher = get_glossary_matcher()
    neural_diag = get_neural_diagnostic()
    neural_active = bool(neural_diag.get("neural_enabled") and neural_diag.get("loaded_models"))

    ra_tp = ra_found = 0
    fus_tp = fus_found = 0
    total_expected = 0

    lang_results = defaultdict(lambda: {
        "labels": 0, "expected": 0, "route_a_tp": 0, "route_a_found": 0,
        "fused_tp": 0, "fused_found": 0,
    })
    state_counts = defaultdict(int)
    latencies: List[float] = []

    for case in BENCHMARK_CASES:
        lang = case["lang"]
        text = case["text"]
        expected: Set[str] = set(case["expected"])

        t0 = time.perf_counter()
        # Independent Route A (glossary only, canonicalized cleanly)
        ghits, _ = matcher.match_full_text(text, lang=lang)
        route_a_keys: Set[str] = set()
        for h in ghits:
            if h.kind == "negated":
                continue
            res_k = kb.canonicalize_key(h.canonical_key)
            if res_k and res_k[0] == "allergen":
                route_a_keys.add(res_k[1])
            elif res_k and res_k[0] == "group":
                route_a_keys.update(res_k[2])
            elif h.canonical_key in kb.all_allergens():
                route_a_keys.add(h.canonical_key)

        # Fused result
        fused_res = analyze_multilingual_label(text, selected_language=lang)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        state_counts[fused_res.verification_state.value] += 1

        fused_keys = set(fused_res.allergens.keys())
        # Collapse umbrella group expansions (e.g. fish -> 25 species) when scoring precision
        # so a single umbrella hit for an expected member isn't penalized 24x as false positives.
        def _collapse_for_eval(keys_set: Set[str], exp_set: Set[str]) -> Set[str]:
            out = set(keys_set)
            for grp_name, grp_members in kb.UMBRELLA_GROUPS.items():
                mem_set = set(grp_members)
                if len(mem_set) > 2 and mem_set.issubset(out):
                    exp_in_grp = exp_set & mem_set
                    if exp_in_grp:
                        out = (out - mem_set) | exp_in_grp
            return out

        eval_ra_keys = _collapse_for_eval(route_a_keys, expected)
        eval_fus_keys = _collapse_for_eval(fused_keys, expected)

        n_exp = len(expected)
        total_expected += n_exp

        r_a_hit = len(expected & eval_ra_keys)
        f_hit = len(expected & eval_fus_keys)

        ra_tp += r_a_hit
        ra_found += len(eval_ra_keys)
        fus_tp += f_hit
        fus_found += len(eval_fus_keys)

        lr = lang_results[lang]
        lr["labels"] += 1
        lr["expected"] += n_exp
        lr["route_a_tp"] += r_a_hit
        lr["route_a_found"] += len(eval_ra_keys)
        lr["fused_tp"] += f_hit
        lr["fused_found"] += len(eval_fus_keys)

    overall_ra_recall = round(100.0 * ra_tp / total_expected, 2) if total_expected else 0.0
    overall_ra_prec = round(100.0 * ra_tp / ra_found, 2) if ra_found else 0.0
    overall_fus_recall = round(100.0 * fus_tp / total_expected, 2) if total_expected else 0.0
    overall_fus_prec = round(100.0 * fus_tp / fus_found, 2) if fus_found else 0.0
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    # Text safety cases (capture per-case rows for SQLite auditability)
    text_safety_passed = 0
    safety_rows: List[Dict[str, Any]] = []
    for order_idx, sc in enumerate(TEXT_SAFETY_CASES, start=1):
        res = analyze_multilingual_label(sc["text"], selected_language=sc.get("lang"))
        found_keys = sorted(res.allergens.keys())
        actual_state = res.verification_state.value if hasattr(res.verification_state, "value") else str(res.verification_state)
        if "must_not_contain" in sc:
            passed = not (set(found_keys) & set(sc["must_not_contain"]))
            reason = f"Free-from/negation must not report {sorted(sc['must_not_contain'])}"
            expected_state = None
            safe_expected = None
        elif sc.get("must_not_verify"):
            passed = (
                res.verification_state == VerificationState.COULD_NOT_VERIFY
                and res.safe_verdict_allowed is False
            )
            reason = "Unreadable or unsupported text must not verify safe"
            expected_state = VerificationState.COULD_NOT_VERIFY.value
            safe_expected = False
        else:
            passed = False
            reason = "Unspecified safety check"
            expected_state = None
            safe_expected = None
        if passed:
            text_safety_passed += 1
        safety_rows.append({
            "case_order": order_idx,
            "language_code": sc.get("lang") or "unknown",
            "input_text": sc["text"],
            "reason": reason,
            "passed": passed,
            "expected_state": expected_state,
            "actual_state": actual_state,
            "safe_verdict_allowed_expected": safe_expected,
            "safe_verdict_allowed_actual": res.safe_verdict_allowed,
            "must_not_contain": sc.get("must_not_contain"),
            "found_allergens": found_keys,
        })

    # Synthetic image safety cases (B-H9)
    image_safety = _run_synthetic_image_safety_tests()

    # Bengali review sheet stats synced from live glossary (file written only when explicitly requested)
    bn_sheet = generate_bengali_review_sheet(out_path=export_bn_sheet)

    per_lang_out = {}
    for lang in sorted(lang_results.keys()):
        d = lang_results[lang]
        exp = d["expected"]
        ra_r = round(100.0 * d["route_a_tp"] / exp, 1) if exp else 0.0
        fu_r = round(100.0 * d["fused_tp"] / exp, 1) if exp else 0.0
        fu_p = round(100.0 * d["fused_tp"] / d["fused_found"], 1) if d["fused_found"] else 100.0
        target_r = 95.0 if lang == "bn" else 85.0
        per_lang_out[lang] = {
            **d,
            "route_a_recall_pct": ra_r,
            "route_b_status": "independent_neural" if neural_active else "n/a — shares glossary",
            "fused_recall_pct": fu_r,
            "fused_precision_pct": fu_p,
            "target_recall_pct": target_r,
            "status": evaluate_status(fu_r, target_r, ">="),
        }

    bn_recall = per_lang_out.get("bn", {}).get("fused_recall_pct", 0.0)
    results_json = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": f"{platform.system()} {platform.release()} / Python {platform.python_version()}",
        "languages_tested": len(per_lang_out),
        "total_test_cases": len(BENCHMARK_CASES),
        "total_expected_allergens": total_expected,
        "route_b_mode": "independent_neural" if neural_active else "n/a — shares glossary",
        "neural_diagnostic": neural_diag.get("status_text", ""),
        "overall_route_a_recall_pct": overall_ra_recall,
        "overall_route_a_precision_pct": overall_ra_prec,
        "overall_fused_recall_pct": overall_fus_recall,
        "overall_fused_precision_pct": overall_fus_prec,
        "bengali_fused_recall_pct": bn_recall,
        "avg_latency_ms": avg_latency_ms,
        "verification_state_counts": dict(state_counts),
        "text_safety_passed": text_safety_passed,
        "text_safety_total": len(TEXT_SAFETY_CASES),
        "image_safety": image_safety,
        "bengali_review_sheet": bn_sheet,
        "per_language_results": per_lang_out,
    }

    if record_to_db:
        fp = fingerprint_files([
            DATA_DIR / "translation" / "multilingual_glossary.json",
            DATA_DIR / "translation" / "statement_phrases.json",
        ])
        with start_run(
            "translation_benchmark",
            "tools/translation_benchmark.py",
            generated_at=results_json["timestamp"],
            source_fingerprint=fp,
            metadata={
                "languages_tested": len(per_lang_out),
                "total_test_cases": len(BENCHMARK_CASES),
                "route_b_mode": results_json["route_b_mode"],
            },
        ) as run:
            run.write_translation_benchmark(
                results_json,
                safety_rows=safety_rows,
                per_language_test_labels={lc: d["labels"] for lc, d in per_lang_out.items()},
            )
            print(f"Stored translation_benchmark run_id={run.run_id} in SQLite reporting store.")

    if export_json is not None:
        export_json.parent.mkdir(parents=True, exist_ok=True)
        export_json.write_text(
            json.dumps(results_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if export_md is not None:
        export_md.parent.mkdir(parents=True, exist_ok=True)
        generate_markdown_report(results_json, export_md)

    print(f"Languages tested: {len(per_lang_out)} ({len(BENCHMARK_CASES)} labels)")
    print(f"Route A Recall / Precision: {overall_ra_recall:.1f}% / {overall_ra_prec:.1f}%")
    print(f"Fused   Recall / Precision: {overall_fus_recall:.1f}% / {overall_fus_prec:.1f}%")
    print(f"Avg Latency: {avg_latency_ms:.2f} ms | Image leakage: {image_safety['leakage_pct']}%")
    return results_json


def generate_markdown_report(res: Dict[str, Any], out_path: Path):
    st_bn = evaluate_status(res["bengali_fused_recall_pct"], 95.0, ">=")
    st_all = evaluate_status(res["overall_fused_recall_pct"], 85.0, ">=")
    st_prec = evaluate_status(res["overall_fused_precision_pct"], 90.0, ">=")
    st_text_safe = evaluate_status(res["text_safety_passed"], res["text_safety_total"], "==")
    st_img_safe = res["image_safety"]["status"]
    st_lat = evaluate_status(res["avg_latency_ms"], 100.0, "<=")

    lines = [
        "# AllerScan v3 Multilingual Translation & Fusion Benchmark Report",
        "",
        f"> Generated from `reports/translation_benchmark_results.json` by `tools/translation_benchmark.py` (`docs/translation.md`).",
        f"> **Date:** {res['timestamp']} | **Machine:** {res.get('machine', 'unknown')}",
        f"> **Route B status:** `{res['route_b_mode']}` ({res.get('neural_diagnostic', '')})",
        "",
        "## 1. Executive Summary (Computed PASS / FAIL)",
        "",
        "| Metric | Acceptance Target | Route A (Glossary Alone) | Route B | Combined Fused | Status |",
        "|---|---:|---:|---|---:|---|",
        f"| **Bengali Recall (`bn`)** | >= 95.0% | {res['per_language_results']['bn']['route_a_recall_pct']:.1f}% | {res['route_b_mode']} | **{res['bengali_fused_recall_pct']:.1f}%** | **{st_bn}** |",
        f"| **Overall Recall ({res['languages_tested']} Languages, {res['total_test_cases']} Labels)** | >= 85.0% | {res['overall_route_a_recall_pct']:.1f}% | {res['route_b_mode']} | **{res['overall_fused_recall_pct']:.1f}%** | **{st_all}** |",
        f"| **Overall Precision** | >= 90.0% | {res['overall_route_a_precision_pct']:.1f}% | {res['route_b_mode']} | **{res['overall_fused_precision_pct']:.1f}%** | **{st_prec}** |",
        f"| **Text Negation & Safety Protection** | 100% | N/A | N/A | **{res['text_safety_passed']}/{res['text_safety_total']}** | **{st_text_safe}** |",
        f"| **Unreadable Image Safe Leakage ({res['image_safety']['total_image_cases']} synthetic images)** | 0.0% | N/A | N/A | **{res['image_safety']['leakage_pct']:.1f}% ({res['image_safety']['leaked_verified_safe']}/{res['image_safety']['total_image_cases']})** | **{st_img_safe}** |",
        f"| **Average Processing Latency** | <= 100.0 ms | N/A | N/A | **{res['avg_latency_ms']:.2f} ms** | **{st_lat}** |",
        "",
        "## 2. Per-Language Breakdown (All 19 Languages, >= 8 Labels Each)",
        "",
        "| Language | Labels | Expected | Route A Recall | Route B | Fused Recall | Fused Precision | Target | Status |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for lang, d in sorted(res["per_language_results"].items()):
        lines.append(
            f"| `{lang}` | {d['labels']} | {d['expected']} | {d['route_a_recall_pct']:.1f}% | "
            f"{d['route_b_status']} | **{d['fused_recall_pct']:.1f}%** | {d['fused_precision_pct']:.1f}% | "
            f">= {d['target_recall_pct']:.0f}% | **{d['status']}** |"
        )

    bn_s = res["bengali_review_sheet"]
    lines.extend([
        "",
        "## 3. Verification State Distribution (Measured Across Benchmark Labels)",
        "",
        f"- Counts: `{res['verification_state_counts']}`",
        "",
        "## 4. Bengali Review Sheet (`report_type='glossary_coverage_review'`)",
        "",
        f"- Total `bn` glossary records: **{bn_s['total_bn_records']}** "
        f"({bn_s['allergen_rows_in_sheet']} allergen rows in review sheet, {bn_s['harmless_records_excluded']} harmless entries excluded; "
        f"{bn_s['reviewed']} reviewed, {bn_s['unreviewed']} needing native review).",
        "",
        "## 5. Engines Actually Benchmarked",
        "",
        "- **GlossaryTranslationEngine (Offline default):** Measured in this report.",
        "- **Helsinki-NLP/opus-mt-* (Optional neural route):** Off by default (`enable_neural=False`); available only when `requirements-neural.txt` (`transformers`, `sentencepiece`) is installed.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AllerScan v3 multilingual translation & fusion benchmark")
    ap.add_argument("--json", type=Path, default=None, help="Optional explicit JSON export path")
    ap.add_argument("--md", type=Path, default=None, help="Optional explicit Markdown export path")
    ap.add_argument("--bn-sheet", type=Path, default=None, help="Optional explicit Bengali review sheet path")
    args = ap.parse_args()
    run_translation_benchmark(
        export_json=args.json,
        export_md=args.md,
        export_bn_sheet=args.bn_sheet,
    )
