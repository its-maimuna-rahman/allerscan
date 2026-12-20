"""
Phase 5 regression & verification tests (closes A-H3, A-H4, A-M4, A-M13, B-C2,
B-H4, B-H5, B-H6, B-M3, B-M4, B-M7, B-M8, B-L5, B-L6, B-L8, C-M4, C-M5, C-L11).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import multilingual_parser as mp
import multilingual_translator as mt
from multilingual_fusion import VerificationState, analyze_multilingual_label
from verification_evidence import SUPPORTED_LANGUAGES


# ===========================================================================
# 1. Section 9.1 — Language Detection (A-H3, B-H4, B-H6, B-M3): 114-label battery
# ===========================================================================
AUTO_DETECT_114 = [
    # en (6)
    ("en", "Ingredients: wheat flour, sugar, milk, salt"),
    ("en", "Contains peanuts and soybeans. May contain tree nuts."),
    ("en", "Water, sugar, skimmed milk powder, egg whites"),
    ("en", "Oats, honey, almonds, butter, vanilla extract"),
    ("en", "Ingredients: barley malt, sesame seeds, mustard"),
    ("en", "Shrimp, fish sauce, garlic, salt, vinegar"),
    # fr (6)
    ("fr", "Ingrédients: farine de blé, sucre, lait, sel"),
    ("fr", "Peut contenir des traces d'arachides et de soja."),
    ("fr", "Eau, sucre, beurre, oeufs, noisettes, cacao"),
    ("fr", "Composition: lait écrémé, crème, ferments lactiques"),
    ("fr", "Farine de froment, amandes, graine de sésame, moutarde"),
    ("fr", "Pain, fromage, beurre, sel, levure"),
    # de (6)
    ("de", "Zutaten: Weizenmehl, Zucker, Vollmilch, Salz"),
    ("de", "Kann Spuren von Erdnüssen und Schalenfrüchten enthalten."),
    ("de", "Inhaltsstoffe: Milchschokolade, Haselnüsse, Sojalecithin"),
    ("de", "Wasser, Gerstenmalz, Haferflocken, Butter, Eier"),
    ("de", "Weizenbrot, Käse, Senf, Sellerie, Sesam"),
    ("de", "Kuchen mit Mandeln, Sahne und Kakao"),
    # es (6)
    ("es", "Ingredientes: harina de trigo, azúcar, leche, sal"),
    ("es", "Puede contener trazas de cacahuetes y frutos de cáscara."),
    ("es", "Contenido: leche desnatada, huevo, mantequilla, cacao"),
    ("es", "Agua, azúcar, almendras, avellanas, sésamo, soja"),
    ("es", "Pan, queso, aceite de oliva, levadura, ajo"),
    ("es", "Galleta con harina de trigo, leche y huevo"),
    # it (6)
    ("it", "Ingredienti: farina di grano, zucchero, latte, sale"),
    ("it", "Può contenere tracce di arachidi e frutta a guscio."),
    ("it", "Acqua, zucchero, burro, uova, nocciole, cacao"),
    ("it", "Latte scremato, formaggio, panna, lievito"),
    ("it", "Pane, farina di frumento, mandorle, sesamo, senape"),
    ("it", "Biscotto con latte, uova e soia"),
    # pt (6)
    ("pt", "Ingredientes: farinha de trigo, açúcar, leite, sal"),
    ("pt", "Pode conter vestígios de amendoim e soja."),
    ("pt", "Água, açúcar, manteiga, ovos, amêndoa, cacau"),
    ("pt", "Contém leite, trigo, avelã e gergelim."),
    ("pt", "Pão, queijo, farinha, fermento, sal"),
    ("pt", "Biscoito com amendoim, leite e ovo"),
    # tr (6)
    ("tr", "İçindekiler: buğday unu, şeker, süt, tuz"),
    ("tr", "Eser miktarda yer fıstığı ve fındık içerebilir."),
    ("tr", "Su, şeker, tereyağı, yumurta, badem, kakao"),
    ("tr", "Süt, peynir, yoğurt, susam, hardal"),
    ("tr", "Sütlü çikolata, fındık, soya lesitini"),
    ("tr", "Glutensiz yulaf, süt, ceviz, tuz"),
    # ru (6)
    ("ru", "Состав: пшеничная мука, сахар, молоко, соль"),
    ("ru", "Может содержать следы арахиса и орехов."),
    ("ru", "Вода, сахар, сливочное масло, яйцо, какао"),
    ("ru", "Ингредиенты: молоко, сыр, соя, кунжут"),
    ("ru", "Мука пшеничная, миндаль, фундук, горчица"),
    ("ru", "Рыба, креветки, соль, специи"),
    # ar (6)
    ("ar", "المكونات: دقيق القمح، سكر، حليب، ملح"),
    ("ar", "قد يحتوي على آثار من الفول السوداني والسمسم."),
    ("ar", "ماء، سكر، زبدة، بيض، لوز، كاكاو"),
    ("ar", "يحتوي على حليب، صويا، قمح، خردل"),
    ("ar", "جبن، قشطة، جوز، فستق، بندق"),
    ("ar", "سمك، روبيان، ملح، خل، بهارات"),
    # ur (6)
    ("ur", "اجزاء: گندم کا آٹا، چینی، دودھ، نمک"),
    ("ur", "مونگ پھلی اور بادام کے اثرات ہو سکتے ہیں۔"),
    ("ur", "پانی، چینی، مکھن، انڈے، کاجو، کوکو"),
    ("ur", "دودھ، دہی، ملائی، لسی، سوجی"),
    ("ur", "مچھلی، جھینگا، رائی، تل، بیسن"),
    ("ur", "گندم، جو، جئی، مسور، مٹر، نمک"),
    # bn (6)
    ("bn", "উপকরণ: গমের আটা, চিনি, দুধ, লবণ"),
    ("bn", "চিনাবাদামের উপস্থিতি থাকতে পারে।"),
    ("bn", "পানি, চিনি, মাখন, ডিম, কাজু, কোকো"),
    ("bn", "উপাদান: দুধ, সয়াবিন, তিল, সরিষা"),
    ("bn", "মাছ, চিংড়ি, লবণ, হলুদ, জিরা"),
    ("bn", "আটা, ময়দা, গম, দুধের গুঁড়া, চিনি"),
    # hi (6)
    ("hi", "सामग्री: गेहूं का आटा, चीनी, दूध, नमक"),
    ("hi", "मूंगफली और बादाम के अंश हो सकते हैं।"),
    ("hi", "पानी, चीनी, मक्खन, अंडा, काजू, कोको"),
    ("hi", "घटक: दूध, सोयाबीन, तिल, सरसों"),
    ("hi", "मछली, झींगा, नमक, हल्दी, जीरा"),
    ("hi", "गेहूं, जई, चना, मसूर, पनीर"),
    # th (6)
    ("th", "ส่วนประกอบ: แป้งสาลี น้ำตาล นม เกลือ"),
    ("th", "อาจมีถั่วลิสงและถั่วเหลือง"),
    ("th", "ส่วนผสม: น้ำ น้ำตาล เนย ไข่ โกโก้"),
    ("th", "นม ชีส งา ปลา กุ้ง"),
    ("th", "ขนมปัง แป้งสาลี นม เนย"),
    ("th", "ถั่วเหลือง ถั่วลิสง เมล็ดงา เกลือ"),
    # zh-CN (6)
    ("zh-CN", "配料：小麦粉、白砂糖、牛奶、食盐"),
    ("zh-CN", "可能含有花生、坚果和大豆。"),
    ("zh-CN", "水、白砂糖、黄油、鸡蛋、杏仁、可可粉"),
    ("zh-CN", "配料表：全脂牛奶、乳清粉、大豆磷脂、小麦"),
    ("zh-CN", "黑芝麻、腰果、核桃、燕麦、大麦"),
    ("zh-CN", "三文鱼、虾、蟹、食盐、食用香精"),
    # zh-TW (6)
    ("zh-TW", "成分：小麥粉、砂糖、牛奶、食鹽"),
    ("zh-TW", "可能含有花生、堅果與大豆。"),
    ("zh-TW", "水、砂糖、奶油、雞蛋、杏仁、可可粉"),
    ("zh-TW", "過敏原資訊：全脂牛奶、乳清粉、大豆卵磷脂、小麥"),
    ("zh-TW", "黑芝麻、腰果、核桃、燕麥、大麥、麩質"),
    ("zh-TW", "鮭魚、蝦、蟹、食鹽、天然香料"),
    # ja (6)
    ("ja", "原材料名：小麦粉、砂糖、牛乳、食塩"),
    ("ja", "落花生、そば、えび、かにを含む製品と共通の設備で製造しています。"),
    ("ja", "水、砂糖、バター、卵、アーモンド、ココア"),
    ("ja", "特定原材料：小麦、卵、乳成分、落花生"),
    ("ja", "大豆、ごま、くるみ、カシューナッツ、食塩"),
    ("ja", "原材料：牛乳、卵、小麦粉、植物油脂、香料"),
    # ko (6)
    ("ko", "원재료명: 밀가루, 설탕, 우유, 소금"),
    ("ko", "땅콩이 혼입될 수 있습니다."),
    ("ko", "정제수, 설탕, 버터, 달걀, 아몬드, 코코아"),
    ("ko", "원재료: 우유, 대두, 밀, 참깨, 호두"),
    ("ko", "새우, 게, 고등어, 오징어, 소금"),
    ("ko", "계란, 우유, 밀가루, 땅콩, 설탕"),
    # id (6)
    ("id", "Komposisi: tepung terigu, gula, susu, garam"),
    ("id", "Mungkin mengandung jejak kacang tanah dan kedelai."),
    ("id", "Air, gula pasir, mentega, telur, kacang mede, cokelat"),
    ("id", "Mengandung susu sapi, tepung terigu, wijen, seledri"),
    ("id", "Tahu, tempe, kecap kedelai, bawang, garam"),
    ("id", "Kenari, almond, kacang kedelai, ragi, perisa alami"),
    # ms (6)
    ("ms", "Ramuan: tepung gandum, gula, susu lembu, garam"),
    ("ms", "Kemungkinan mengandungi kesan kacang tanah dan bijan."),
    ("ms", "Air, gula, mentega, telur, gajus, coklat"),
    ("ms", "Mengandungi susu lembu, kacang soya, badam, saderi"),
    ("ms", "Tauhu, sotong, ketam, halia, asid sitrik"),
    ("ms", "Barli, yis, bijan, kekacang, koko"),
]


def test_9_1_auto_detect_114_battery():
    assert len(AUTO_DETECT_114) == 114
    wrong = []
    for expected, text in AUTO_DETECT_114:
        got, conf = mp.detect_language(text)
        if got != expected:
            wrong.append((expected, got, conf, text))
    accuracy = (len(AUTO_DETECT_114) - len(wrong)) / len(AUTO_DETECT_114)
    assert len(AUTO_DETECT_114) - len(wrong) >= 112, (
        f"Auto-detect accuracy {accuracy:.1%} ({len(wrong)} misses): {wrong}"
    )


def test_9_1_turkish_before_german_and_kanji_ja():
    assert mp.detect_language("süt")[0] == "tr"
    assert mp.detect_language("sütlü çikolata")[0] == "tr"
    assert mp.detect_language("sütsüz")[0] == "tr"
    assert mp.detect_language("原材料名：小麦粉、砂糖、鶏卵、食塩")[0] == "ja"
    assert mp.detect_language("成分：小麥粉、砂糖、雞蛋、食鹽")[0] == "zh-TW"
    assert mp.detect_language("配料：小麦粉、白砂糖、鸡蛋、食盐")[0] == "zh-CN"


@pytest.mark.parametrize("word", [
    "دودھ", "بادام", "تل", "جو", "سوجی", "سویا", "اجزاء", "بیسن", "مسور", "شہد", "ناریل",
])
def test_9_1_urdu_11_words_without_urdu_only_letters(word):
    lang, _ = mp.detect_language(word)
    assert lang == "ur", f"Urdu word {word!r} detected as {lang!r}"


# ===========================================================================
# 2. Section 9.2 & B-H5 — Span masking, 1-char CJK/ko, accents, OCR fuzzy
# ===========================================================================
@pytest.mark.parametrize("lang,text,must_have,must_not_have", [
    ("th", "ขนมปัง", {"wheat"}, {"cow_milk"}),
    ("th", "น้ำมันมะกอก", set(), {"cow_milk"}),
    ("ja", "タラゴン", set(), {"cod"}),
    ("ja", "マスカルポーネ", {"cow_milk"}, {"trout"}),
    ("ja", "カカオマス", {"cocoa"}, {"trout"}),
    ("zh-CN", "大豆蛋白粉", {"soybean"}, {"chicken_egg"}),
    ("zh-CN", "酪蛋白酸钠", {"cow_milk"}, {"chicken_egg"}),
])
def test_b_h5_span_masking_no_substring_collisions(lang, text, must_have, must_not_have):
    res = analyze_multilingual_label(text, selected_language=lang)
    found = set(res.allergens.keys())
    for k in must_have:
        assert k in found, f"({lang}, {text!r}) missed {k}; got {found}"
    for bad in must_not_have:
        assert bad not in found, f"({lang}, {text!r}) false positive {bad}; got {found}"


@pytest.mark.parametrize("lang,char,expected", [
    ("ja", "卵", "chicken_egg"),
    ("ja", "乳", "cow_milk"),
    ("ko", "밀", "wheat"),
    ("zh-CN", "蛋", "chicken_egg"),
    ("zh-CN", "奶", "cow_milk"),
])
def test_9_2_single_char_cjk_korean_terms(lang, char, expected):
    res = analyze_multilingual_label(char, selected_language=lang)
    assert expected in res.allergens


def test_9_2_accent_insensitive_and_ocr_fuzzy():
    # Accent-insensitive French
    assert "corn" in analyze_multilingual_label("mais", selected_language="fr").allergens
    assert "wheat" in analyze_multilingual_label("pates, sucre, eau", selected_language="fr").allergens

    # OCR-only fuzzy: Arabic typo فول سودانيء -> peanut uncertain
    res_ar = analyze_multilingual_label("المكونات: سكر، فول سودانيء", selected_language="ar", source="photo")
    assert "peanut" in res_ar.allergens
    assert res_ar.allergens["peanut"].uncertain is True

    # OCR-only fuzzy: French 'blue' -> wheat uncertain on photo, NOT when typed
    res_fr_ocr = analyze_multilingual_label("Ingrédients: blue, sucre, eau", selected_language="fr", source="photo")
    assert "wheat" in res_fr_ocr.allergens
    assert res_fr_ocr.allergens["wheat"].uncertain is True
    res_fr_typed = analyze_multilingual_label("Ingrédients: blue, sucre, eau", selected_language="fr", source="typed")
    assert "wheat" not in res_fr_typed.allergens


# ===========================================================================
# 3. Section 9.3 — B-C2: 29/29 wheat staples + corn flour longest-match
# ===========================================================================
WHEAT_29 = [
    ("fr", "pain"), ("fr", "farine"), ("fr", "pâtes"), ("fr", "baguette"), ("fr", "biscuit"), ("fr", "gâteau"),
    ("de", "Brot"), ("de", "Mehl"), ("de", "Nudeln"), ("de", "Kuchen"), ("de", "Brötchen"), ("de", "Weizenbrot"),
    ("es", "pan"), ("es", "harina"), ("es", "pasta"), ("es", "galleta"), ("es", "pastel"),
    ("it", "pane"), ("it", "farina"), ("it", "pasta"), ("it", "biscotto"), ("it", "torta"),
    ("pt", "pão"), ("pt", "farinha"), ("pt", "massa"), ("pt", "bolo"), ("pt", "biscoito"),
    ("fr", "farine de blé"), ("de", "Weizenmehl"),
]


@pytest.mark.parametrize("lang,word", WHEAT_29)
def test_b_c2_29_wheat_staples_all_find_wheat(lang, word):
    res = analyze_multilingual_label(word, selected_language=lang)
    assert "wheat" in res.allergens, f"({lang}, {word!r}) missed wheat: got {list(res.allergens.keys())}"


@pytest.mark.parametrize("lang,label", [
    ("fr", "Ingrédients: farine, sucre, eau"),
    ("de", "Zutaten: Brot"),
    ("es", "Ingredientes: pan"),
    ("it", "Ingredienti: pane"),
])
def test_b_c2_wheat_labels_never_safe(lang, label):
    res = analyze_multilingual_label(label, selected_language=lang)
    assert "wheat" in res.allergens


@pytest.mark.parametrize("lang,label", [
    ("fr", "farine de maïs"),
    ("de", "Maismehl"),
    ("es", "harina de maíz"),
])
def test_b_c2_corn_flour_maps_to_corn_not_wheat(lang, label):
    res = analyze_multilingual_label(label, selected_language=lang)
    assert "corn" in res.allergens
    assert "wheat" not in res.allergens


def test_b_c2_harmless_audit_csv_exists():
    csv_path = ROOT / "reports" / "harmless_audit.csv"
    assert csv_path.exists()
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 100


# ===========================================================================
# 4. Section 9.4 — Per-language morphology & idioms (A-H4)
# ===========================================================================
def test_a_h4_german_compounds_and_traces():
    assert "hazelnut" in analyze_multilingual_label("Haselnusscreme", selected_language="de").allergens
    ms = analyze_multilingual_label("Milchschokolade", selected_language="de").allergens
    assert "cow_milk" in ms and "cocoa" in ms
    sm = analyze_multilingual_label("Sojamilch", selected_language="de").allergens
    assert "soybean" in sm and "cow_milk" not in sm
    assert "wheat" in analyze_multilingual_label("Weizenvollkornmehl", selected_language="de").allergens
    assert "soybean" in analyze_multilingual_label("Sojabohne", selected_language="de").allergens

    tr1 = analyze_multilingual_label("Zutaten: Zucker. Kann Spuren von Erdnüssen enthalten.", selected_language="de")
    assert "peanut" in tr1.allergens and tr1.allergens["peanut"].kind == "trace"
    tr2 = analyze_multilingual_label("Zutaten: Zucker. Kann Milch enthalten.", selected_language="de")
    assert "cow_milk" in tr2.allergens and tr2.allergens["cow_milk"].kind == "trace"


def test_a_h4_arabic_harakat_clitics_and_no_cod():
    # B-M7 harakat & tatweel
    assert "cow_milk" in analyze_multilingual_label("حَلِيب", selected_language="ar").allergens
    assert "cow_milk" in analyze_multilingual_label("حليــب", selected_language="ar").allergens
    # Bare قد removed (no cod), قد يحتوي على حليب -> milk trace
    res_qad = analyze_multilingual_label("المكونات: سكر. قد يحتوي على حليب", selected_language="ar")
    assert "cow_milk" in res_qad.allergens and res_qad.allergens["cow_milk"].kind == "trace"
    assert "cod" not in res_qad.allergens

    # 6/6 clitic prefix sweep
    ar_prefixes = [
        ("الفول السوداني", "peanut"),
        ("بالحليب", "cow_milk"),
        ("والفول السوداني", "peanut"),
        ("وبيض", "chicken_egg"),
        ("كالقمح", "wheat"),
        ("للسمسم", "sesame_seed"),
    ]
    for phrase, expected in ar_prefixes:
        r = analyze_multilingual_label(phrase, selected_language="ar")
        assert expected in r.allergens, f"Arabic prefix {phrase!r} missed {expected}: {list(r.allergens)}"


def test_a_h4_korean_particles_and_glued_6_of_6():
    tr = analyze_multilingual_label("원재료명: 설탕. 땅콩이 혼입될 수 있습니다.", selected_language="ko")
    assert "peanut" in tr.allergens and tr.allergens["peanut"].kind == "trace"
    assert "wheat" in analyze_multilingual_label("밀가루, 설탕", selected_language="ko").allergens

    glued_cases = [
        ("우유밀가루", {"cow_milk", "wheat"}),
        ("땅콩우유", {"peanut", "cow_milk"}),
        ("대두달걀", {"soybean", "chicken_egg"}),
        ("새우게", {"shrimp", "crab"}),
        ("호두아몬드", {"english_walnut", "almond"}),
        ("참깨밀", {"sesame_seed", "wheat"}),
    ]
    for text, exp in glued_cases:
        r = analyze_multilingual_label(text, selected_language="ko")
        assert exp.issubset(set(r.allergens.keys())), f"Glued KO {text!r} expected {exp}, got {set(r.allergens)}"


def test_a_h4_japanese_turkish_russian_id_ms():
    # Japanese
    for txt, exp in [
        ("ミルク", "cow_milk"),
        ("卵を含む", "chicken_egg"),
        ("乳を含む", "cow_milk"),
        ("小麦を含む", "wheat"),
        ("落花生", "peanut"),
        ("ピーナッツ", "peanut"),
        ("えび", "shrimp"),
        ("かに", "crab"),
    ]:
        assert exp in analyze_multilingual_label(txt, selected_language="ja").allergens

    # Turkish suffixes, privative negation, bare fıstık dual uncertain
    r_fistik = analyze_multilingual_label("fıstıklı çikolata", selected_language="tr")
    assert "peanut" in r_fistik.allergens and "pistachio" in r_fistik.allergens
    assert r_fistik.allergens["peanut"].uncertain and r_fistik.allergens["pistachio"].uncertain
    assert "cow_milk" in analyze_multilingual_label("sütlü kahve", selected_language="tr").allergens
    assert "cow_milk" not in analyze_multilingual_label("sütsüz çikolata", selected_language="tr").allergens

    # Russian case forms
    for form in ("молоко", "молока", "молоку", "молоком", "молоке"):
        assert "cow_milk" in analyze_multilingual_label(form, selected_language="ru").allergens

    # Indonesian / Malay may-contain
    for lang, phrase in [
        ("id", "Komposisi: gula. Mungkin mengandung jejak kacang tanah."),
        ("id", "Komposisi: gula. Dapat mengandung susu."),
        ("ms", "Ramuan: gula. Kemungkinan mengandungi kacang tanah."),
        ("ms", "Ramuan: gula. Mungkin mengandungi susu."),
    ]:
        r = analyze_multilingual_label(phrase, selected_language=lang)
        assert any(h.kind == "trace" for h in r.allergens.values()), f"Expected trace in ({lang}, {phrase!r})"


# ===========================================================================
# 5. Section 9.5 — Statement phrases floor, B-L5 headers, clean 15-ing VERIFIED
# ===========================================================================
def test_9_5_statement_phrases_floor_all_19_languages():
    data = json.loads((ROOT / "data" / "translation" / "statement_phrases.json").read_text(encoding="utf-8"))
    for lang in SUPPORTED_LANGUAGES:
        assert lang in data, f"Missing {lang} in statement_phrases.json"
        block = data[lang]
        assert len(block.get("may_contain", [])) >= 8, f"{lang} has < 8 trace phrases"
        assert len(block.get("free_from", [])) >= 8, f"{lang} has < 8 negation phrases"
        assert len(block.get("contains", [])) >= 3, f"{lang} has < 3 contains phrases"
        assert len(block.get("headers", [])) >= 1, f"{lang} missing headers"


@pytest.mark.parametrize("raw,expected_prefix_gone", [
    ("Composition: lait", "lait"),
    ("원재료명: 우유", "우유"),
    ("原材料: 牛乳", "牛乳"),
    ("ส่วนผสม: นม", "นม"),
    ("Ramuan: susu", "susu"),
    ("Inhaltsstoffe: Milch", "Milch"),
    ("Contenido: leche", "leche"),
    ("Komposisi: susu", "susu"),
    ("İçindekiler: süt", "süt"),
    ("घटक: दूध", "दूध"),
    ("اجزاء: دودھ", "دودھ"),
])
def test_b_l5_dynamic_header_stripping(raw, expected_prefix_gone):
    stripped = mp.strip_ingredient_header(mp.normalize_multilingual_text(raw))
    assert stripped == expected_prefix_gone


CLEAN_15_LABELS = {
    "en": "Ingredients: water, sugar, salt, vinegar, yeast, citric acid, baking soda, vanilla, cinnamon, black pepper, turmeric, cumin, ginger, honey, pectin",
    "fr": "Ingrédients: eau, sucre, sel, vinaigre, levure, acide citrique, vanille, cannelle, poivre noir, curcuma, cumin, gingembre, miel, pectine, arôme naturel",
    "de": "Zutaten: Wasser, Zucker, Salz, Essig, Hefe, Zitronensäure, Natron, Vanille, Zimt, Pfeffer, Kurkuma, Kreuzkümmel, Ingwer, Honig, Pektin",
    "es": "Ingredientes: agua, azúcar, sal, vinagre, levadura, ácido cítrico, vainilla, canela, pimienta negra, cúrcuma, comino, jengibre, miel, pectina, aroma natural",
    "it": "Ingredienti: acqua, zucchero, sale, aceto, lievito, acido citrico, vaniglia, cannella, pepe nero, curcuma, cumino, zenzero, miele, pectina, aroma naturale",
    "pt": "Ingredientes: água, açúcar, sal, vinagre, fermento, ácido cítrico, baunilha, canela, pimenta preta, cúrcuma, cominho, gengibre, mel, pectina, aroma natural",
    "tr": "İçindekiler: su, şeker, tuz, sirke, maya, sitrik asit, vanilya, tarçın, karabiber, zerdeçal, kimyon, zencefil, bal, pektin, baharatlar",
    "ru": "Состав: вода, сахар, соль, уксус, дрожжи, лимонная кислота, ванилин, корица, черный перец, куркума, тмин, имбирь, мёд, пектин, специи",
    "ar": "المكونات: ماء، سكر، ملح، خل، خميرة، حمض الستريك، فانيليا، قرفة، فلفل أسود، كركم، كمون، زنجبيل، عسل، بكتين، بهارات",
    "ur": "اجزاء: پانی، چینی، نمک، سرکہ، خمیر، سائٹرک ایسڈ، ونیلا، دار چینی، کالی مرچ، ہلدی، زیرہ، ادرک، شہد، پیکٹن، مسالے",
    "bn": "উপকরণ: পানি, চিনি, লবণ, ভিনেগার, খামির, সাইট্রিক অ্যাসিড, ভ্যানিলা, দারুচিনি, গোলমরিচ, হলুদ, জিরা, আদা, মধু, পেক্তিন, মসলা",
    "hi": "सामग्री: पानी, चीनी, नमक, सिरका, खमीर, साइट्रिक एसिड, वेनिला, दालचीनी, काली मिर्च, हल्दी, जीरा, अदरक, शहद, पेक्टिन, मसाले",
    "th": "ส่วนประกอบ: น้ำ น้ำตาล เกลือ น้ำส้มสายชู ยีสต์ กรดซิตริก วานิลลา อบเชย พริกไทยดำ ขมิ้น ยี่หร่า ขิง น้ำผึ้ง เพกทิน เครื่องเทศ",
    "zh-CN": "配料：水、白砂糖、食盐、醋、酵母、柠檬酸、香草、肉桂、黑胡椒、姜黄、孜然、生姜、蜂蜜、果胶、香料",
    "zh-TW": "成分：水、白砂糖、食鹽、醋、酵母、檸檬酸、香草、肉桂、黑胡椒、薑黃、孜然、生薑、蜂蜜、果膠、香料",
    "ja": "原材料名：水、砂糖、食塩、食酢、イースト、クエン酸、バニラ、シナモン、黒こしょう、ターメリック、クミン、しょうが、はちみつ、ペクチン、香辛料",
    "ko": "원재료명: 정제수, 설탕, 소금, 식초, 효모, 구연산, 바닐라, 계피, 후추, 강황, 커민, 생강, 꿀, 펙틴, 향신료",
    "id": "Komposisi: air, gula, garam, cuka, ragi, asam sitrat, vanila, kayu manis, lada hitam, kunyit, jintan, jahe, madu, pektin, rempah-rempah",
    "ms": "Ramuan: air, gula, garam, cuka, yis, asid sitrik, vanila, kayu manis, lada hitam, kunyit, jintan putih, halia, madu, pektin, rempah",
}


@pytest.mark.parametrize("lang", sorted(CLEAN_15_LABELS.keys()))
def test_9_5_clean_15_ingredient_label_verifies_in_all_19_languages(lang):
    res = analyze_multilingual_label(CLEAN_15_LABELS[lang], selected_language=lang)
    assert res.verification_state == VerificationState.VERIFIED, (
        f"Clean label for {lang} failed to verify: state={res.verification_state}, "
        f"recog={res.recognition_score:.2f}, reason={res.state_reason}, unrec={res.evidence.unrecognised_tokens[:5]}"
    )
    assert res.safe_verdict_allowed is True
    assert not res.allergens


# ===========================================================================
# 6. Section 9.6 — B-M4, B-M7, A-M13, B-L6
# ===========================================================================
def test_b_m4_cjk_urdu_sentence_terminators():
    r1 = analyze_multilingual_label("配料：牛奶。可能含有花生。", selected_language="zh-CN")
    assert r1.allergens["cow_milk"].kind == "direct"
    assert r1.allergens["peanut"].kind == "trace"

    r2 = analyze_multilingual_label("配料：牛奶。不含花生。", selected_language="zh-CN")
    assert "cow_milk" in r2.allergens and r2.allergens["cow_milk"].kind == "direct"
    assert "peanut" not in r2.allergens

    r3 = analyze_multilingual_label("原材料：牛乳。卵を含む。", selected_language="ja")
    assert "cow_milk" in r3.allergens and "chicken_egg" in r3.allergens

    r4 = analyze_multilingual_label("ส่วนประกอบ: นม。อาจมีถั่วลิสง", selected_language="th")
    assert r4.allergens["cow_milk"].kind == "direct"
    assert r4.allergens["peanut"].kind == "trace"


def test_a_m13_placeholder_injection_decimal_commas_and_native_digits():
    # Placeholder injection must never duplicate E211 or 250g
    r_inj1 = mt.translate_label_text("__ENUM_0__ E211 lait", source_lang="fr")
    assert r_inj1.full_translated_text.count("E211") == 1
    assert "__ENUM_0__" in r_inj1.full_translated_text
    assert all(it.placeholders_restored for it in r_inj1.items)

    r_inj2 = mt.translate_label_text("__UNIT_0__ 250g lait", source_lang="fr")
    assert r_inj2.full_translated_text.count("250g") == 1
    assert "__UNIT_0__" in r_inj2.full_translated_text

    # Decimal commas preserved
    items = mp.split_ingredient_items("lait 12,5%, sucre 5,2%", lang="fr")
    assert any("12,5%" in it for it in items), f"Decimal comma shredded: {items}"
    r_dec = mt.translate_label_text("lait 12,5%, sucre", source_lang="fr")
    assert "12,5%" in r_dec.full_translated_text

    # Native Thai digits, fullwidth digits/%, Arabic decimal ٫ & percent ٪
    thai_norm = mp.normalize_multilingual_text("น้ำตาล ๑๒.๕%")
    assert thai_norm.endswith(" 12.5%") and "๑" not in thai_norm
    assert mp.normalize_multilingual_text("１２．５％") == "12.5%"
    assert mp.normalize_multilingual_text("حليب ١٢٫٥٪") == "حليب 12.5%"


def test_b_l6_bengali_e_prefix_after_colon():
    assert mp.normalize_multilingual_text("উপকরণ:ই১০২") == "উপকরণ:E102"
    assert mp.normalize_multilingual_text("উপকরণ：ই১০২") == "উপকরণ:E102"


# ===========================================================================
# 7. Section 9.7 — B-M8: 9/9 plant milks & non-dairy butters + controls
# ===========================================================================
@pytest.mark.parametrize("lang,text,expected_plant", [
    ("fr", "lait de coco", "coconut"),
    ("fr", "lait d'amande", "almond"),
    ("fr", "beurre de cacao", "cocoa"),
    ("it", "burro di cacao", "cocoa"),
    ("ms", "mentega koko", "cocoa"),
    ("de", "Sojamilch", "soybean"),
    ("de", "Hafermilch", "oats"),
    ("es", "leche de avena", "oats"),
    ("pt", "leite de amêndoa", "almond"),
])
def test_b_m8_plant_milks_9_of_9_never_flag_cow_milk(lang, text, expected_plant):
    res = analyze_multilingual_label(text, selected_language=lang)
    assert "cow_milk" not in res.allergens, f"False cow_milk for ({lang}, {text!r}): {res.allergens}"
    assert expected_plant in res.allergens, f"Missed {expected_plant} for ({lang}, {text!r}): {res.allergens}"


def test_b_m8_dairy_milk_controls_still_cow_milk():
    assert "cow_milk" in analyze_multilingual_label("lait de vache", selected_language="fr").allergens
    assert "cow_milk" in analyze_multilingual_label("lait", selected_language="fr").allergens


# ===========================================================================
# 8. Section 9.8 — A-M4: Mixed-language & romanised labels
# ===========================================================================
def test_a_m4_mixed_en_bn_label_unions_both():
    res = analyze_multilingual_label("Ingredients: wheat, sugar. উপকরণ: দুধ, চিনাবাদাম")
    assert "wheat" in res.allergens
    assert "cow_milk" in res.allergens
    assert "peanut" in res.allergens


def test_a_m4_romanised_6_words_and_no_pork_phantom():
    res = analyze_multilingual_label("samagri: dudh, gehun, moongphali, badam, anda, til hai")
    for expected in ("cow_milk", "wheat", "peanut", "almond", "chicken_egg", "sesame_seed"):
        assert expected in res.allergens, f"Romanised missed {expected}: {list(res.allergens)}"
    assert "pork" not in res.allergens, "False pork phantom from 'hai'!"


# ===========================================================================
# 9. Section 9.9 — B-L8: Neural route mapping, fallback, honest provenance
# ===========================================================================
def test_b_l8_opus_mt_model_map_all_19_languages():
    for lang in SUPPORTED_LANGUAGES:
        assert lang in mt.OPUS_MT_MODEL_MAP
        if lang == "en":
            assert mt.OPUS_MT_MODEL_MAP[lang] is None
        else:
            assert mt.OPUS_MT_MODEL_MAP[lang].startswith("Helsinki-NLP/opus-mt-")
    assert mt.OPUS_MT_MODEL_MAP["zh-CN"] == "Helsinki-NLP/opus-mt-zh-en"
    assert mt.OPUS_MT_MODEL_MAP["zh-TW"] == "Helsinki-NLP/opus-mt-zh-en"
    assert mt.OPUS_MT_MODEL_MAP["ja"] == "Helsinki-NLP/opus-mt-jap-en"


def test_b_l8_neural_fallback_and_both_independent_provenance():
    # Default neural is OFF -> glossary_only -> provenance is 'glossary' (1 source)
    diag = mt.get_neural_diagnostic()
    assert diag["enabled"] is False
    r_gl = analyze_multilingual_label("Ingrédients: lait, sucre", selected_language="fr")
    assert r_gl.allergens["cow_milk"].provenance == "glossary"

    # Enabled neural whose model loader raises -> clean fallback, route_status='unavailable'
    broken = mt.NeuralTranslationEngine(enable_neural=True)
    broken._load_model = MagicMock(side_effect=RuntimeError("offline test"))
    b_res = broken.translate_items(["lait", "sucre"], source_lang="fr")
    assert b_res.route_status == "unavailable"
    assert "cow milk" in b_res.full_translated_text.lower()

    # Mocked working neural engine -> provenance becomes 'both_independent'
    class FakeNeuralEngine(mt.BaseTranslationEngine):
        def translate_items(self, items, source_lang, target_lang="en"):
            t_items = [
                mt.TranslatedItem(
                    original_text=it,
                    translated_text="milk, sugar",
                    source_language=source_lang,
                    target_language="en",
                    placeholders_restored=True,
                    glossary_override_applied=False,
                )
                for it in items
            ]
            return mt.TranslationBatchResult(
                items=t_items,
                full_translated_text="milk, sugar",
                source_language=source_lang,
                engine_name="MarianMT (Helsinki-NLP/opus-mt-fr-en)",
                success=True,
                route_status="neural",
            )

    r_nn = analyze_multilingual_label("Ingrédients: lait, sucre", selected_language="fr", translator=FakeNeuralEngine())
    assert r_nn.allergens["cow_milk"].provenance == "both_independent"


# ===========================================================================
# 10. Section 9.11 — C-M4 & C-M5 & C-L11
# ===========================================================================
@pytest.mark.parametrize("lang,term,expected", [
    ("en", "goat milk", "goat_milk"),
    ("fr", "lait de chèvre", "goat_milk"),
    ("de", "Ziegenmilch", "goat_milk"),
    ("es", "leche de cabra", "goat_milk"),
    ("it", "latte di capra", "goat_milk"),
    ("pt", "leite de cabra", "goat_milk"),
    ("en", "sheep milk", "sheep_milk"),
    ("fr", "lait de brebis", "sheep_milk"),
    ("de", "Schafsmilch", "sheep_milk"),
    ("es", "leche de oveja", "sheep_milk"),
    ("it", "latte di pecora", "sheep_milk"),
    ("en", "buffalo milk", "buffalo_milk"),
    ("fr", "lait de buffle", "buffalo_milk"),
    ("de", "Büffelmilch", "buffalo_milk"),
    ("en", "lobster", "lobster"),
    ("bn", "রাই", "mustard_seed"),
])
def test_c_m4_14_non_cow_milks_lobster_and_bengali_rai(lang, term, expected):
    res = analyze_multilingual_label(term, selected_language=lang)
    assert expected in res.allergens, f"C-M4 ({lang}, {term!r}) expected {expected}, got {list(res.allergens)}"
    if expected in ("goat_milk", "sheep_milk", "buffalo_milk"):
        assert "cow_milk" not in res.allergens, f"C-M4 ({lang}, {term!r}) leaked cow_milk"
    if expected == "lobster":
        assert "shrimp" not in res.allergens, "C-M4 lobster leaked shrimp"


def test_c_m4_bengali_badam_umbrella():
    res = analyze_multilingual_label("বাদাম", selected_language="bn")
    assert "peanut" in res.allergens
    assert "almond" in res.allergens
    assert "cashew" in res.allergens


def test_c_m5_indonesian_kenari_and_full_glossary_zero_cascading_repeats():
    r1 = mt.translate_label_text("kenari", source_lang="id")
    assert "english english" not in r1.full_translated_text.lower()
    assert "english walnut" in r1.full_translated_text.lower()

    r2 = mt.translate_label_text("Kacang kenari", source_lang="id")
    assert "english english" not in r2.full_translated_text.lower()
    assert "english walnut" in r2.full_translated_text.lower()

    # Full-glossary cascade check across all 19 languages: single-pass translation must never
    # double-substitute words like 'english english walnut' or 'cow cow milk'
    eng = mt.GlossaryTranslationEngine()
    repeat_re = re.compile(r"\b(english|cow|chicken|mustard|sesame|brazil|macadamia|black|green)\s+\1\b", re.I)
    corrupted = []
    for lang in SUPPORTED_LANGUAGES:
        if lang == "en":
            continue
        lang_dict = eng.glossary_terms.get(lang, {})
        for norm_term, rec in lang_dict.items():
            if rec.get("canonical_key") == "ingredient_not_allergen":
                continue
            out, _ = eng._translate_single_text(norm_term, lang)
            if repeat_re.search(out):
                corrupted.append((lang, norm_term, out))
    assert corrupted == [], f"Cascading re-substitution detected: {corrupted[:10]}"


def test_c_l11_no_deprecated_utcnow_in_glossary_builder():
    src = (ROOT / "tools" / "build_multilingual_glossary.py").read_text(encoding="utf-8")
    assert "utcnow(" not in src
