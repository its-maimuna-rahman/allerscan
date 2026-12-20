#!/usr/bin/env python3
"""
Expand `data/translation/statement_phrases.json` and `data/translation/multilingual_glossary.json`
for Phase 5 (A-H4, B-L5, 9.5 coverage floor & harmless vocabulary).

- Ensures all 19 languages have >= 8 trace phrases, >= 8 negation phrases, >= 3 contains phrases,
  and complete headers arrays in statement_phrases.json.
- Adds rule-based inflections (German dative plurals, Russian cases, French/Spanish/Italian/Portuguese
  plurals, Japanese/Korean/Turkish/Urdu/Malay/Indonesian/Chinese terms) with `source: generated_inflection`,
  `review: needs_native_review`.
- Raises all 19 languages (especially zh-CN and zh-TW) to the allergen coverage floor (14 EU allergens +
  corn, rice, oats, barley, rye, coconut, cocoa, chickpea, lentil, pea, umbrellas) and >= 500 harmless
  ingredient/process words (from `openfoodfacts_ingredients.json` + common staples).
"""
from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
GLOSSARY_PATH = ROOT / "data" / "translation" / "multilingual_glossary.json"
PHRASES_PATH = ROOT / "data" / "translation" / "statement_phrases.json"
OFF_PATH = ROOT / "data" / "openfoodfacts_ingredients.json"

ALL_19 = [
    "en", "bn", "hi", "ur", "ar", "th", "zh-CN", "zh-TW", "ja", "ko",
    "fr", "de", "es", "it", "pt", "tr", "ru", "id", "ms",
]


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower().strip()


# ---------------------------------------------------------------------------
# 1. Statement phrases (>= 8 trace, >= 8 negation, >= 3 contains, complete headers)
# ---------------------------------------------------------------------------
EXPANDED_STATEMENTS: Dict[str, Dict[str, List[str]]] = {
    "en": {
        "headers": ["ingredients:", "contains:", "allergens:", "composition:", "contents:", "allergy advice:"],
        "contains": ["contains", "contain", "made with", "ingredients:"],
        "may_contain": [
            "may contain traces of", "may contain", "might contain", "can contain",
            "traces of", "produced in a facility that processes", "packed in a plant that processes",
            "lines that also handle", "equipment also used for", "shared equipment", "same facility",
        ],
        "free_from": [
            "free from", "free of", "without", "made without", "contains no",
            "does not contain", "not containing", "no added", "never contains", "gluten free", "dairy free",
        ],
    },
    "fr": {
        "headers": ["ingrédients:", "ingredients:", "composition:", "teneur:", "contient:"],
        "contains": ["contient", "contenant", "ingrédients:", "élaboré avec"],
        "may_contain": [
            "peut contenir des traces de", "peut contenir des traces d'", "peut contenir",
            "traces éventuelles de", "traces de", "fabriqué dans un atelier qui utilise",
            "élaboré dans une usine utilisant", "ligne de production partagée", "équipements partagés",
        ],
        "free_from": [
            "ne contient pas de", "ne contient pas d'", "ne contient pas", "sans traces de",
            "sans ajout de", "sans", "exempt de", "dépourvu de", "sans gluten", "sans lait",
        ],
    },
    "de": {
        "headers": ["zutaten:", "inhaltsstoffe:", "zusammensetzung:", "enthält:"],
        "contains": ["enthält", "zutaten:", "hergestellt mit"],
        "may_contain": [
            "kann spuren von", "kann spuren enthalten", "enthält spuren von", "spuren von",
            "kann enthalten", "in einem betrieb hergestellt", "hergestellt in einem betrieb der",
            "in einem werk hergestellt", "auf derselben anlage verarbeitet",
        ],
        "free_from": [
            "enthält keine", "enthält kein", "frei von", "ohne zusatz von", "ohne",
            "glutenfrei", "laktosefrei", "milchfrei", "nussfrei",
        ],
    },
    "es": {
        "headers": ["ingredientes:", "contenido:", "composición:", "contiene:"],
        "contains": ["contiene", "ingredientes:", "elaborado con"],
        "may_contain": [
            "puede contener trazas de", "puede contener", "trazas de", "posibles trazas de",
            "elaborado en una fábrica que procesa", "producido en una línea que procesa",
            "en instalaciones que procesan", "equipos compartidos",
        ],
        "free_from": [
            "no contiene", "libre de", "exento de", "carente de", "sin trazas de",
            "sin", "sin gluten", "sin lactosa", "sin leche",
        ],
    },
    "it": {
        "headers": ["ingredienti:", "composizione:", "contiene:"],
        "contains": ["contiene", "ingredienti:", "preparato con"],
        "may_contain": [
            "può contenere tracce di", "puo contenere tracce di", "può contenere", "puo contenere",
            "tracce di", "prodotto in uno stabilimento che utilizza", "prodotto su linee che lavorano",
            "stesso stabilimento", "impianti condivisi",
        ],
        "free_from": [
            "non contiene", "privo di", "esente da", "senza tracce di", "senza aggiunta di",
            "senza", "senza glutine", "senza lattosio", "senza latte",
        ],
    },
    "pt": {
        "headers": ["ingredientes:", "composição:", "contém:"],
        "contains": ["contém", "contem", "ingredientes:", "preparado com"],
        "may_contain": [
            "pode conter vestígios de", "pode conter traços de", "pode conter",
            "vestígios de", "traços de", "produzido numa fábrica que processa",
            "fabricado em equipamentos que processam", "mesma linha de produção",
        ],
        "free_from": [
            "não contém", "nao contem", "isento de", "livre de", "sem vestígios de",
            "sem adição de", "sem", "sem glúten", "sem lactose",
        ],
    },
    "ru": {
        "headers": ["состав:", "ингредиенты:", "содержит:"],
        "contains": ["содержит", "состав:", "приготовлено из"],
        "may_contain": [
            "может содержать следы", "может содержать", "следы", "возможны следы",
            "произведено на предприятии, использующем", "на том же оборудовании",
            "на одной линии с", "производится на фабрике",
        ],
        "free_from": [
            "не содержит", "без следов", "без добавления", "без", "отсутствует",
            "без глютена", "без лактозы", "без молока",
        ],
    },
    "tr": {
        "headers": ["içindekiler:", "bileşenler:", "içerik:"],
        "contains": ["içerir", "içindekiler:", "içermektedir"],
        "may_contain": [
            "eser miktarda içerebilir", "iz miktarda içerebilir", "içerebilir", "icerebilir",
            "eser miktarda", "aynı hatta üretilmiştir", "aynı tesiste üretilmiştir",
            "ortak ekipmanda üretilmiştir",
        ],
        "free_from": [
            "içermez", "icermez", "içermemektedir", "katkısız", "glütensiz",
            "glutensiz", "sütsüz", "laktozsuz", "fıstıksız",
        ],
    },
    "ar": {
        "headers": ["المكونات:", "المحتويات:", "عناصر:", "مكونات:"],
        "contains": ["يحتوي على", "تحتوي على", "المكونات:"],
        "may_contain": [
            "قد يحتوي على آثار من", "قد يحتوي على", "قد يحتوي", "آثار من",
            "اثار من", "صنع في منشأة تعالج", "يعالج في نفس الخط", "معدات مشتركة",
        ],
        "free_from": [
            "لا يحتوي على", "لا تحتوي على", "خالٍ من", "خالي من", "خال من",
            "بدون", "من دون", "خالي من الغلوتين", "خالي من الحليب",
        ],
    },
    "ur": {
        "headers": ["اجزاء:", "اجزائے ترکیبی:", "مشتملات:"],
        "contains": ["شامل ہے", "شامل ہیں", "اجزاء:"],
        "may_contain": [
            "کے نشانات ہو سکتے ہیں", "کے اثرات ہو سکتے ہیں", "ہو سکتا ہے", "ہو سکتے ہیں",
            "شامل ہو سکتا ہے", "ایک ہی فیکٹری میں تیار", "اسی لائن پر تیار", "مشترکہ آلات",
        ],
        "free_from": [
            "نہیں ہے", "نہیں ہیں", "نہیں", "کے بغیر", "بغیر", "سے پاک",
            "شامل نہیں", "گلوٹن سے پاک", "دودھ کے بغیر",
        ],
    },
    "bn": {
        "headers": ["উপকরণ:", "উপাদান:", "উপাদানসমূহ:", "উপকরণসমূহ:", "তৈরির উপাদান:", "মিশ্রণ:"],
        "contains": ["আছে", "রয়েছে", "উপকরণ:"],
        "may_contain": [
            "উপস্থিতি থাকতে পারে", "চিহ্ন থাকতে পারে", "থাকতে পারে", "হতে পারে",
            "একই কারখানায় উৎপাদিত", "একই লাইনে তৈরি", "স্পর্শ থাকতে পারে", "কণা থাকতে পারে",
        ],
        "free_from": [
            "মুক্ত", "ছাড়া", "বিহীন", "নেই", "নয়", "অনুপস্থিত",
            "গ্লুটেন মুক্ত", "দুধ ছাড়া", "চিনাবাদাম মুক্ত",
        ],
    },
    "hi": {
        "headers": ["सामग्री:", "घटक:", "अवयव:", "संघटक:", "उपयोग:"],
        "contains": ["शामिल है", "होता है", "सामग्री:"],
        "may_contain": [
            "के अंश हो सकते हैं", "अंश हो सकते हैं", "हो सकता है", "हो सकते हैं",
            "शामिल हो सकते हैं", "उसी संयंत्र में निर्मित", "एक ही कारखाने में", "साझा उपकरण",
        ],
        "free_from": [
            "के बिना", "बिना", "रहित", "मुक्त", "नहीं है", "नहीं",
            "ग्लूटेन मुक्त", "दूध रहित", "शामिल नहीं",
        ],
    },
    "th": {
        "headers": ["ส่วนประกอบ:", "ส่วนประกอบสำคัญ:", "ส่วนผสม:"],
        "contains": ["มีส่วนผสมของ", "ส่วนประกอบ:", "ประกอบด้วย"],
        "may_contain": [
            "อาจมี", "อาจปนเปื้อน", "ผลิตในโรงงานที่มี", "ผลิตในสายการผลิตเดียวกับ",
            "ข้อมูลสำหรับผู้แพ้อาหาร: อาจมี", "อาจมีส่วนผสมของ", "ใช้อุปกรณ์ร่วมกับ", "ร่องรอยของ",
        ],
        "free_from": [
            "ปราศจาก", "ไม่มี", "ไม่ใส่", "ไม่ผสม", "ไม่เติม",
            "ปราศจากกลูเตน", "ไม่มีนม", "ไม่มีถั่ว",
        ],
    },
    "zh-CN": {
        "headers": ["配料:", "配料表:", "成分:", "主要配料:"],
        "contains": ["含有", "配料:", "包含"],
        "may_contain": [
            "可能含有", "含有微量", "微量", "此生产线也加工", "此工厂也处理",
            "共用生产线", "同一生产线", "致敏物质提示: 可能含有",
        ],
        "free_from": [
            "不含", "不含有", "无添加", "无", "未添加", "零添加",
            "不含麸质", "无乳糖", "不含牛奶",
        ],
    },
    "zh-TW": {
        "headers": ["配料:", "成分:", "成份:", "原料:"],
        "contains": ["含有", "成分:", "包含"],
        "may_contain": [
            "可能含有", "含有微量", "微量", "本產品生產製程廠房", "過敏原資訊: 可能含有",
            "共用生產線", "同一產線", "其設備或生產管線有處理",
        ],
        "free_from": [
            "不含", "不含有", "無添加", "無", "未添加", "零添加",
            "無麩質", "無乳糖", "不含牛奶",
        ],
    },
    "ja": {
        "headers": ["原材料名:", "原材料:", "原材料名等:", "原料:"],
        "contains": ["を含む", "含む", "原材料名:"],
        "may_contain": [
            "本品製造工場では", "本製品の製造ラインでは", "含まれる可能性があります",
            "コンタミネーション", "同一ラインで製造", "同じ工場で製造", "微量に含まれる可能性", "製造ラインを共有",
        ],
        "free_from": [
            "不使用", "含まない", "含みません", "無添加", "フリー",
            "グルテンフリー", "乳不使用", "卵不使用",
        ],
    },
    "ko": {
        "headers": ["원재료명:", "원재료명 및 함량:", "원재료:", "성분:"],
        "contains": ["함유", "원재료명:", "포함"],
        "may_contain": [
            "알레르기 유발물질: 같은 제조시설에서", "혼입될 수 있습니다", "함유 가능성 있음",
            "같은 제조시설에서 제조", "동일한 제조시설", "혼입 가능성", "미량 함유", "같은 라인에서 생산",
        ],
        "free_from": [
            "무첨가", "미함유", "불포함", "없음", "들어있지 않음",
            "글루텐프리", "무유당", "우유 없음",
        ],
    },
    "id": {
        "headers": ["komposisi:", "bahan:", "bahan-bahan:"],
        "contains": ["mengandung", "komposisi:", "terbuat dari"],
        "may_contain": [
            "mungkin mengandung jejak", "mungkin mengandung", "dapat mengandung jejak",
            "dapat mengandung", "diproduksi menggunakan peralatan yang juga memproses",
            "fasilitas yang sama", "lini produksi yang sama", "jejak alergen",
        ],
        "free_from": [
            "tidak mengandung", "bebas dari", "bebas", "tanpa", "tanpa tambahan",
            "bebas gluten", "bebas susu", "bebas kacang",
        ],
    },
    "ms": {
        "headers": ["ramuan:", "bahan:", "bahan-bahan:"],
        "contains": ["mengandungi", "ramuan:", "diperbuat daripada"],
        "may_contain": [
            "kemungkinan mengandungi kesan", "kemungkinan mengandungi", "mungkin mengandungi kesan",
            "mungkin mengandungi", "dihasilkan di kilang yang juga memproses",
            "kilang yang sama", "talian pengeluaran yang sama", "peralatan yang sama",
        ],
        "free_from": [
            "tidak mengandungi", "bebas daripada", "bebas", "tanpa", "tanpa tambahan",
            "bebas gluten", "bebas susu", "bebas kacang",
        ],
    },
}

# ---------------------------------------------------------------------------
# 2. Coverage floor & inflections across all 19 languages (especially zh-CN, zh-TW, de, ru, ja, ko, tr, ur, ms)
# ---------------------------------------------------------------------------
EXTRA_ALLERGEN_TERMS: Dict[str, Dict[str, List[str]]] = {
    "de": {
        "peanut": ["erdnüssen", "erdnuss", "erdnüsse", "erdnussöl", "erdnussbutter"],
        "tree_nuts": ["nüssen", "nüsse", "schalenfrüchte", "schalenfrüchten"],
        "hazelnut": ["haselnüssen", "haselnüsse", "haselnuss"],
        "almond": ["mandeln", "mandel"],
        "english_walnut": ["walnüssen", "walnüsse", "walnuss"],
        "cashew": ["cashews", "cashewnüsse", "cashewnüssen", "cashewkernen"],
        "pistachio": ["pistazien", "pistazie"],
        "pecan": ["pekannüsse", "pekannüssen"],
        "brazil_nut": ["paranüsse", "paranüssen"],
        "macadamia_nut": ["macadamianüsse", "macadamia"],
        "chestnut": ["kastanien", "maronen"],
        "chicken_egg": ["eiern", "eier", "ei", "eigelb", "eiweiß", "hühnerei"],
        "cow_milk": ["milch", "vollmilch", "magermilch", "molke", "käse", "butter", "sahne", "rahm", "joghurt"],
        "wheat": ["weizen", "weizenmehl", "weizenstärke", "weizengluten", "dinkel"],
        "barley": ["gerste", "gerstenmalz"],
        "rye": ["roggen", "roggenmehl"],
        "oats": ["hafer", "haferflocken"],
        "soybean": ["soja", "sojabohne", "sojabohnen", "sojalecithin", "tofu"],
        "sesame_seed": ["sesam", "sesamsamen", "sesamöl"],
        "mustard_seed": ["senf", "senfsaat", "senfkörner"],
        "celery": ["sellerie", "knollensellerie"],
        "lupin": ["lupine", "lupinen", "lupinenmehl"],
        "fish": ["fisch", "fische", "fischöl"],
        "crustacean": ["krebstiere", "krebstieren", "garnelen", "krabben"],
        "mollusc": ["weichtiere", "weichtieren", "muscheln", "tintenfisch"],
        "cocoa": ["kakao", "kakaopulver", "schokolade", "vollmilchschokolade"],
        "coconut": ["kokos", "kokosnuss"],
        "corn": ["mais", "maisstärke"],
        "rice": ["reis"],
        "chickpea": ["kichererbsen", "kichererbse"],
        "lentil": ["linsen", "linse"],
        "pea": ["erbsen", "erbse", "erbsenprotein"],
    },
    "ru": {
        "cow_milk": ["молоко", "молока", "молоку", "молоком", "молоке", "молочный", "сливки", "сыр", "сыворотка", "творог"],
        "peanut": ["арахис", "арахиса", "арахису", "арахисом", "арахисе", "арахисовое масло"],
        "wheat": ["пшеница", "пшеницы", "пшенице", "пшеницей", "пшеничная мука", "пшеничный"],
        "chicken_egg": ["яйцо", "яйца", "яиц", "яйцом", "яичный", "желток", "белок"],
        "soybean": ["соя", "сои", "соей", "соевый", "соевый лецитин", "тофу"],
        "sesame_seed": ["кунжут", "кунжута", "кунжутом", "семена кунжута"],
        "mustard_seed": ["горчица", "горчицы", "горчичный"],
        "celery": ["сельдерей", "сельдерея"],
        "almond": ["миндаль", "миндаля", "миндальный"],
        "hazelnut": ["фундук", "фундука", "лесной орех"],
        "english_walnut": ["грецкий орех", "грецких орехов"],
        "cashew": ["кешью"],
        "pistachio": ["фисташки", "фисташек"],
        "fish": ["рыба", "рыбы", "рыбный"],
        "crustacean": ["ракообразные", "креветки", "краб"],
        "mollusc": ["моллюски", "кальмар", "мидии"],
        "lupin": ["люпин", "люпина"],
        "barley": ["ячмень", "ячменя", "ячменный"],
        "rye": ["рожь", "ржи", "ржаная мука"],
        "oats": ["овес", "овёс", "овса", "овсяные хлопья"],
        "corn": ["кукуруза", "кукурузный"],
        "rice": ["рис", "риса", "рисовая мука"],
        "coconut": ["кокос", "кокосовый"],
        "cocoa": ["какао", "шоколад"],
        "chickpea": ["нут", "нута"],
        "lentil": ["чечевица", "чечевицы"],
        "pea": ["горох", "гороха", "гороховый"],
    },
    "ja": {
        "cow_milk": ["牛乳", "乳", "ミルク", "乳成分", "乳製品", "バター", "チーズ", "ホエイ", "カゼイン"],
        "chicken_egg": ["卵", "鶏卵", "玉子", "卵白", "卵黄", "エッグ"],
        "wheat": ["小麦", "小麦粉", "こむぎ", "グルテン"],
        "peanut": ["落花生", "ピーナッツ", "らっかせい"],
        "soybean": ["大豆", "だいず", "しょうゆ", "醤油", "味噌", "豆腐", "豆乳"],
        "sesame_seed": ["ごま", "ゴマ", "胡麻"],
        "shrimp": ["えび", "エビ", "海老"],
        "crab": ["かに", "カニ", "蟹"],
        "almond": ["アーモンド"],
        "english_walnut": ["くるみ", "クルミ", "胡桃"],
        "cashew": ["カシューナッツ"],
        "hazelnut": ["ヘーゼルナッツ"],
        "pistachio": ["ピスタチオ"],
        "chestnut": ["栗", "くり"],
        "fish": ["魚", "魚介", "さかな", "魚油"],
        "mollusc": ["いか", "たこ", "貝", "あわび", "ほたて"],
        "mustard_seed": ["マスタード", "からし"],
        "celery": ["セロリ"],
        "lupin": ["ルピン"],
        "buckwheat": ["そば", "蕎麦"],
        "barley": ["大麦"],
        "rye": ["ライ麦"],
        "oats": ["オーツ麦", "オートミール", "えん麦"],
        "corn": ["とうもろこし", "コーン"],
        "rice": ["米", "米粉"],
        "coconut": ["ココナッツ"],
        "cocoa": ["ココア", "カカオ", "チョコレート"],
        "chickpea": ["ひよこ豆"],
        "lentil": ["レンズ豆"],
        "pea": ["えんどう豆"],
    },
    "ko": {
        "wheat": ["밀", "밀가루", "소맥", "글루텐"],
        "cow_milk": ["우유", "유제품", "버터", "치즈", "유청", "카제인"],
        "chicken_egg": ["달걀", "계란", "난백", "난황"],
        "peanut": ["땅콩", "낙화생"],
        "soybean": ["대두", "콩", "두부", "간장", "대두유"],
        "sesame_seed": ["참깨", "깨", "참기름"],
        "shrimp": ["새우"],
        "crab": ["게"],
        "fish": ["생선", "어류", "고등어", "연어", "참치"],
        "mollusc": ["오징어", "조개류", "굴", "전복", "홍합"],
        "almond": ["아몬드"],
        "english_walnut": ["호두"],
        "cashew": ["캐슈넛"],
        "hazelnut": ["헤이즐넛"],
        "pistachio": ["피스타치오"],
        "mustard_seed": ["겨자", "머스타드"],
        "celery": ["셀러리"],
        "lupin": ["루핀"],
        "barley": ["보리"],
        "rye": ["호밀"],
        "oats": ["귀리"],
        "corn": ["옥수수"],
        "rice": ["쌀"],
        "coconut": ["코코넛"],
        "cocoa": ["코코아", "카카오", "초콜릿"],
        "chickpea": ["병아리콩"],
        "lentil": ["렌틸콩"],
        "pea": ["완두콩"],
    },
    "zh-CN": {
        "cow_milk": ["牛奶", "奶", "乳", "全脂牛奶", "奶粉", "乳粉", "乳清", "酪蛋白", "黄油", "奶酪", "奶油", "酸奶"],
        "chicken_egg": ["鸡蛋", "蛋", "蛋清", "蛋黄", "鸡蛋白", "全蛋粉"],
        "wheat": ["小麦", "小麦粉", "面粉", "麸质", "小麦淀粉", "面筋"],
        "peanut": ["花生", "花生酱", "花生油", "落花生"],
        "soybean": ["大豆", "黄豆", "大豆磷脂", "豆油", "豆浆", "豆腐", "酱油"],
        "sesame_seed": ["芝麻", "黑芝麻", "白芝麻", "芝麻酱", "芝麻油"],
        "almond": ["杏仁", "巴旦木", "扁桃仁"],
        "english_walnut": ["核桃", "核桃仁"],
        "cashew": ["腰果"],
        "hazelnut": ["榛子", "榛果"],
        "pistachio": ["开心果"],
        "pecan": ["碧根果", "山核桃"],
        "brazil_nut": ["巴西坚果"],
        "macadamia_nut": ["夏威夷果", "澳洲坚果"],
        "chestnut": ["栗子", "板栗"],
        "tree_nuts": ["坚果", "树坚果"],
        "fish": ["鱼", "鱼类", "鱼油", "鱼露", "三文鱼", "鳕鱼", "金枪鱼"],
        "crustacean": ["甲壳类", "虾", "蟹", "龙虾"],
        "mollusc": ["软体动物", "贝类", "鱿鱼", "章鱼", "牡蛎", "蛤蜊", "扇贝"],
        "celery": ["芹菜", "西芹"],
        "mustard_seed": ["芥末", "芥菜籽", "芥子"],
        "lupin": ["羽扇豆", "鲁冰豆"],
        "barley": ["大麦", "麦芽"],
        "rye": ["黑麦"],
        "oats": ["燕麦", "燕麦片"],
        "corn": ["玉米", "玉米淀粉", "玉米油"],
        "rice": ["大米", "米粉", "米"],
        "coconut": ["椰子", "椰浆", "椰奶", "椰蓉"],
        "cocoa": ["可可", "可可粉", "可可液块", "巧克力"],
        "chickpea": ["鹰嘴豆"],
        "lentil": ["扁豆", "小扁豆"],
        "pea": ["豌豆", "豌豆蛋白"],
    },
    "zh-TW": {
        "cow_milk": ["牛奶", "奶", "乳", "全脂牛奶", "奶粉", "乳粉", "乳清", "酪蛋白", "奶油", "起司", "鮮奶", "優格"],
        "chicken_egg": ["雞蛋", "蛋", "蛋白", "蛋黃", "全蛋粉"],
        "wheat": ["小麥", "小麥粉", "麵粉", "麩質", "小麥澱粉"],
        "peanut": ["花生", "花生醬", "花生油", "落花生"],
        "soybean": ["大豆", "黃豆", "大豆卵磷脂", "豆漿", "豆腐", "醬油"],
        "sesame_seed": ["芝麻", "黑芝麻", "白芝麻", "芝麻醬", "麻油"],
        "almond": ["杏仁", "扁桃仁"],
        "english_walnut": ["核桃"],
        "cashew": ["腰果"],
        "hazelnut": ["榛果", "榛子"],
        "pistachio": ["開心果"],
        "pecan": ["胡桃", "碧根果"],
        "brazil_nut": ["巴西堅果"],
        "macadamia_nut": ["夏威夷豆", "澳洲堅果"],
        "chestnut": ["栗子"],
        "tree_nuts": ["堅果", "樹堅果"],
        "fish": ["魚", "魚類", "魚油", "魚露", "鮭魚", "鱈魚", "鮪魚"],
        "crustacean": ["甲殼類", "蝦", "蟹", "龍蝦"],
        "mollusc": ["軟體動物", "貝類", "魷魚", "章魚", "牡蠣", "蛤蜊", "干貝"],
        "celery": ["芹菜"],
        "mustard_seed": ["芥末", "芥菜籽"],
        "lupin": ["羽扇豆"],
        "barley": ["大麥", "麥芽"],
        "rye": ["黑麥"],
        "oats": ["燕麥", "燕麥片"],
        "corn": ["玉米", "玉米澱粉"],
        "rice": ["米", "米粉"],
        "coconut": ["椰子", "椰奶", "椰漿"],
        "cocoa": ["可可", "可可粉", "巧克力"],
        "chickpea": ["鷹嘴豆"],
        "lentil": ["扁豆"],
        "pea": ["豌豆"],
    },
    "tr": {
        "peanut": ["fıstık", "yer fıstığı", "yerfıstığı"],
        "cow_milk": ["süt", "süt tozu", "peynir", "tereyağı", "krema", "yoğurt", "peynir altı suyu"],
        "wheat": ["buğday", "buğday unu", "glüten", "gluten"],
        "chicken_egg": ["yumurta", "yumurta akı", "yumurta sarısı"],
        "soybean": ["soya", "soya fasulyesi", "soya lesitini"],
        "sesame_seed": ["susam", "tahin"],
        "hazelnut": ["fındık"],
        "almond": ["badem"],
        "english_walnut": ["ceviz"],
        "pistachio": ["antep fıstığı", "şam fıstığı"],
        "cashew": ["kaju"],
        "mustard_seed": ["hardal"],
        "celery": ["kereviz"],
        "lupin": ["acı bakla", "lüpen"],
        "fish": ["balık", "balık yağı"],
        "crustacean": ["kabuklular", "karides", "yengeç"],
        "mollusc": ["yumuşakçalar", "midye", "kalamar"],
        "barley": ["arpa"],
        "rye": ["çavdar"],
        "oats": ["yulaf"],
        "corn": ["mısır"],
        "rice": ["pirinç"],
        "coconut": ["hindistan cevizi"],
        "cocoa": ["kakao", "çikolata"],
        "chickpea": ["nohut"],
        "lentil": ["mercimek"],
        "pea": ["bezelye"],
    },
    "ur": {
        "almond": ["بادام"],
        "cashew": ["کاجو"],
        "soybean": ["سویا", "سویا بین"],
        "sesame_seed": ["تل"],
        "barley": ["جو"],
        "cow_milk": ["دودھ", "لسی", "ملائی", "مکھن", "پنیر", "دہی", "گھی"],
        "wheat": ["گندم", "سوجی", "آٹا", "میدہ"],
        "mustard_seed": ["رائی", "سرسوں"],
        "hazelnut": ["فندق", "ہیزل نٹ"],
        "oats": ["جئی"],
        "peanut": ["مونگ پھلی"],
        "chicken_egg": ["انڈا", "انڈے"],
        "english_walnut": ["اخروٹ"],
        "pistachio": ["پستہ"],
        "fish": ["مچھلی"],
        "shrimp": ["جھینگا"],
        "celery": ["اجوائن"],
        "lupin": ["لوپن"],
        "mollusc": ["سیپی"],
        "corn": ["مکئی"],
        "rice": ["چاول"],
        "rye": ["رائی اناج"],
        "coconut": ["ناریل"],
        "cocoa": ["کوکو", "چاکلیٹ"],
        "chickpea": ["چنا", "بیسن"],
        "lentil": ["دال", "مسور"],
        "pea": ["مٹر"],
    },
    "ar": {
        "peanut": ["فول سوداني", "الفول السوداني", "فستق سوداني"],
        "cow_milk": ["حليب", "الحليب", "لبن", "زبدة", "جبن", "مصل اللبن", "قشطة"],
        "chicken_egg": ["بيض", "البيض", "بياض البيض", "صفار البيض"],
        "wheat": ["قمح", "القمح", "دقيق القمح", "غلوتين"],
        "soybean": ["صويا", "الصويا", "فول الصويا", "ليسيثين الصويا"],
        "sesame_seed": ["سمسم", "السمسم", "طحينة"],
        "almond": ["لوز", "اللوز"],
        "cashew": ["كاجو", "الكاجو"],
        "hazelnut": ["بندق", "البندق"],
        "english_walnut": ["جوز", "الجوز"],
        "pistachio": ["فستق", "فستق حلبي"],
        "mustard_seed": ["خردل", "الخردل"],
        "celery": ["كرفس", "الكرفس"],
        "lupin": ["ترمس"],
        "fish": ["سمك", "أسماك", "سمك القد"],
        "crustacean": ["قشريات", "روبيان", "جمبري", "سلطعون"],
        "mollusc": ["رخويات", "حبار", "محار"],
        "barley": ["شعير"],
        "rye": ["جاودار"],
        "oats": ["شوفان"],
        "corn": ["ذرة"],
        "rice": ["أرز", "ارز"],
        "coconut": ["جوز الهند"],
        "cocoa": ["كاكاو", "شوكولاتة"],
        "chickpea": ["حمص"],
        "lentil": ["عدس"],
        "pea": ["بازلاء"],
    },
    "ms": {
        "peanut": ["kacang tanah", "mentega kacang"],
        "soybean": ["kacang soya", "soya", "lesitin soya", "tauhu"],
        "cow_milk": ["susu", "susu lembu", "mentega", "keju", "krim", "whey"],
        "chicken_egg": ["telur", "putih telur", "kuning telur"],
        "wheat": ["gandum", "tepung gandum", "gluten"],
        "sesame_seed": ["bijan", "minyak bijan"],
        "almond": ["badam"],
        "cashew": ["gajus"],
        "hazelnut": ["kacang hazel"],
        "english_walnut": ["walnut"],
        "fish": ["ikan", "minyak ikan"],
        "crustacean": ["krustasia", "udang", "ketam"],
        "mollusc": ["moluska", "sotong", "kerang", "tiram"],
        "mustard_seed": ["biji sawi", "mustard"],
        "celery": ["saderi"],
        "cocoa": ["koko", "coklat"],
        "coconut": ["kelapa", "santan"],
        "oats": ["oat"],
        "barley": ["barli"],
        "rye": ["rai"],
        "corn": ["jagung"],
        "rice": ["beras", "nasi"],
    },
    "id": {
        "peanut": ["kacang tanah", "selai kacang"],
        "soybean": ["kedelai", "kacang kedelai", "lesitin kedelai", "tahu", "tempe"],
        "cow_milk": ["susu", "susu sapi", "mentega", "keju", "krim", "whey"],
        "chicken_egg": ["telur", "putih telur", "kuning telur"],
        "wheat": ["gandum", "tepung terigu", "terigu", "gluten"],
        "sesame_seed": ["wijen", "minyak wijen"],
        "almond": ["almond", "kacang almond"],
        "cashew": ["kacang mede", "mete"],
        "hazelnut": ["hazelnut"],
        "english_walnut": ["kenari", "kacang kenari"],
        "fish": ["ikan", "minyak ikan"],
        "crustacean": ["krustasea", "udang", "kepiting"],
        "mollusc": ["moluska", "cumi", "kerang", "tiram"],
        "mustard_seed": ["biji sawi", "mustard"],
        "celery": ["seledri"],
        "cocoa": ["kakao", "cokelat", "coklat"],
        "coconut": ["kelapa", "santan"],
        "oats": ["oat", "gandum utuh"],
        "barley": ["jelai", "barli"],
        "rye": ["gandum hitam"],
        "corn": ["jagung"],
        "rice": ["beras"],
    },
    # Coverage floor fill across all 19 languages (EU-14 + individual tree nuts + umbrellas + staples)
    "en": {
        "macadamia_nut": ["macadamia", "macadamia nut", "macadamia nuts"],
        "nuts": ["nuts", "nut", "mixed nuts"],
        "tree_nuts": ["tree nuts", "tree nut"],
        "shellfish": ["shellfish"],
        "crustacean": ["crustacean", "crustaceans"],
        "seafood": ["seafood"],
        "mollusc": ["mollusc", "molluscs", "mollusk", "mollusks"],
    },
    "fr": {
        "macadamia_nut": ["noix de macadamia", "macadamia"],
        "clam": ["palourde", "palourdes", "clovisse"],
        "nuts": ["noix", "fruits à coque"],
        "tree_nuts": ["fruits à coque"],
        "shellfish": ["fruits de mer", "coquillages et crustacés"],
        "crustacean": ["crustacés", "crustacé"],
        "seafood": ["fruits de mer", "produits de la mer"],
    },
    "es": {
        "macadamia_nut": ["nuez de macadamia", "macadamia"],
        "mustard_seed": ["mostaza", "semilla de mostaza"],
        "nuts": ["frutos secos", "frutos de cáscara"],
        "tree_nuts": ["frutos de cáscara", "frutos secos"],
        "shellfish": ["mariscos", "marisco"],
        "crustacean": ["crustáceos", "crustáceo"],
        "seafood": ["mariscos", "productos del mar"],
    },
    "it": {
        "macadamia_nut": ["noce di macadamia", "noci di macadamia", "macadamia"],
        "nuts": ["frutta a guscio"],
        "tree_nuts": ["frutta a guscio"],
        "shellfish": ["frutti di mare", "crostacei e molluschi"],
        "crustacean": ["crostacei", "crostaceo"],
        "seafood": ["frutti di mare"],
    },
    "pt": {
        "macadamia_nut": ["macadâmia", "noz de macadâmia"],
        "mustard_seed": ["mostarda", "semente de mostarda"],
        "clam": ["amêijoa", "amêijoas", "marisco"],
        "nuts": ["frutos de casca rija", "oleaginosas"],
        "tree_nuts": ["frutos de casca rija"],
        "shellfish": ["frutos do mar", "mariscos"],
        "crustacean": ["crustáceos", "crustáceo"],
        "seafood": ["frutos do mar"],
    },
    "bn": {
        "oats": ["ওটস", "ওট"],
        "tuna": ["টুনা", "টুনা মাছ"],
        "cod": ["কড", "কড মাছ"],
        "pecan": ["পেকান", "পেকান বাদাম"],
        "macadamia_nut": ["ম্যাকাডামিয়া"],
        "brazil_nut": ["ব্রাজিল নাট", "ব্রাজিল বাদাম"],
        "squid": ["স্কুইড"],
        "clam": ["ঝিনুক"],
        "oyster": ["অয়েস্টার", "শুক্তি"],
        "shellfish": ["শেলফিশ", "খোলসযুক্ত মাছ"],
        "crustacean": ["ক্রাস্টেসিয়ান", "চিংড়ি জাতীয়"],
        "seafood": ["সামুদ্রিক মাছ", "সিফুড"],
        "tree_nuts": ["গাছের বাদাম"],
    },
    "hi": {
        "oats": ["ओट्स", "जई"],
        "salmon": ["सैल्मन"],
        "tuna": ["टूना"],
        "cod": ["कॉड"],
        "pecan": ["पीकन"],
        "macadamia_nut": ["मैकाडामिया"],
        "brazil_nut": ["ब्राजील नट"],
        "mustard_seed": ["सरसों", "राई", "सरसों के बीज"],
        "clam": ["क्लैम", "सीपी"],
        "oyster": ["सीप", "ऑयस्टर"],
        "nuts": ["मेवे", "नट्स"],
        "tree_nuts": ["ट्री नट्स", "सूखे मेवे"],
        "shellfish": ["शेलफिश", "कवच मछली"],
        "crustacean": ["क्रस्टेशियन"],
        "seafood": ["समुद्री भोजन", "सीफूड"],
    },
    "th": {
        "oats": ["ข้าวโอ๊ต", "โอ๊ต"],
        "cod": ["ปลาคอด"],
        "pecan": ["พีแคน"],
        "macadamia_nut": ["แมคคาเดเมีย"],
        "brazil_nut": ["บราซิลนัท"],
        "mustard_seed": ["มัสตาร์ด", "เมล็ดมัสตาร์ด"],
        "clam": ["หอยลาย", "หอย"],
        "oyster": ["หอยนางรม"],
        "coconut": ["มะพร้าว", "กะทิ"],
        "lentil": ["ถั่วเลนทิล"],
        "nuts": ["ถั่วเปลือกแข็ง"],
        "tree_nuts": ["ถั่วเปลือกแข็ง"],
        "shellfish": ["สัตว์น้ำที่มีเปลือกแข็ง"],
        "crustacean": ["สัตว์น้ำที่มีเปลือกแข็ง", "ครัสเตเชียน"],
        "seafood": ["อาหารทะเล"],
    },
}

# Add remaining coverage keys to existing language dicts above
_EXTRA_COVERAGE_MERGE = {
    "ar": {
        "pecan": ["بيكان", "جوز البقان"], "macadamia_nut": ["مكاديميا"], "brazil_nut": ["جوز البرازيل"],
        "clam": ["بطلينوس", "محار"], "oyster": ["محار"], "nuts": ["مكسرات", "المكسرات"],
        "tree_nuts": ["مكسرات الشجر", "المكسرات"], "shellfish": ["محاريات", "قشريات"],
        "seafood": ["مأكولات بحرية"],
    },
    "de": {
        "nuts": ["Nüsse", "Schalenfrüchte"], "shellfish": ["Schalentiere", "Meeresfrüchte"],
        "seafood": ["Meeresfrüchte"],
    },
    "ru": {
        "macadamia_nut": ["макадамия"], "clam": ["моллюск", "венерка"],
        "nuts": ["орехи", "орехов"], "tree_nuts": ["древесные орехи"],
        "shellfish": ["моллюски и ракообразные", "морепродукты"], "seafood": ["морепродукты"],
    },
    "ja": {
        "macadamia_nut": ["マカダミアナッツ", "マカダミア"], "clam": ["あさり", "はまぐり"],
        "nuts": ["ナッツ", "ナッツ類"], "tree_nuts": ["木の実", "ナッツ類"],
        "shellfish": ["甲殻類", "貝類"], "crustacean": ["甲殻類"], "seafood": ["魚介類", "シーフード"],
    },
    "ko": {
        "pecan": ["피칸"], "macadamia_nut": ["마카다미아"], "brazil_nut": ["브라질너트"],
        "clam": ["조개", "바지락"], "nuts": ["견과류"], "tree_nuts": ["견과류"],
        "shellfish": ["갑각류", "조개류"], "crustacean": ["갑각류"], "seafood": ["해산물", "어패류"],
    },
    "tr": {
        "lobster": ["ıstakoz"], "pecan": ["pekan cevizi"], "macadamia_nut": ["makadamya"],
        "brazil_nut": ["brezilya cevizi"], "clam": ["kum midyesi"], "nuts": ["kuruyemiş", "sert kabuklu meyveler"],
        "tree_nuts": ["sert kabuklu meyveler"], "shellfish": ["kabuklu deniz ürünleri"],
        "seafood": ["deniz ürünleri"],
    },
    "ur": {
        "salmon": ["سالمن"], "cod": ["کوڈ مچھلی"], "pecan": ["پیکن"], "macadamia_nut": ["میکاڈیمیا"],
        "brazil_nut": ["برازیل نٹ"], "clam": ["کلیم", "سیپی"], "oyster": ["سیپ"],
        "nuts": ["خشک میوہ جات", "میوے"], "tree_nuts": ["خشک میوہ جات"],
        "shellfish": ["شیلفش"], "crustacean": ["کرسٹیشین"], "seafood": ["سمندری غذا"],
    },
    "zh-CN": {
        "lobster": ["龙虾"], "salmon": ["三文鱼", "鲑鱼"], "tuna": ["金枪鱼"], "cod": ["鳕鱼"],
        "squid": ["鱿鱼"], "clam": ["蛤蜊", "花蛤"], "oyster": ["牡蛎", "生蚝"],
        "nuts": ["坚果", "干果"], "shellfish": ["贝类", "海鲜"], "seafood": ["海鲜", "水产品"],
    },
    "zh-TW": {
        "lobster": ["龍蝦"], "salmon": ["鮭魚"], "tuna": ["鮪魚"], "cod": ["鱈魚"],
        "squid": ["魷魚", "花枝"], "clam": ["蛤蜊"], "oyster": ["牡蠣", "蚵"],
        "nuts": ["堅果"], "shellfish": ["貝類", "海鮮"], "seafood": ["海鮮", "水產品"],
    },
    "id": {
        "pecan": ["kemiri pekan", "pekan"], "macadamia_nut": ["makadamia"], "brazil_nut": ["kacang brasil"],
        "clam": ["kerang"], "lentil": ["lentil", "kacang lentil"], "nuts": ["kacang-kacangan"],
        "tree_nuts": ["kacang pohon"], "shellfish": ["kerang-kerangan"], "seafood": ["makanan laut", "hasil laut"],
    },
    "ms": {
        "lobster": ["udang kara", "lobster"], "cod": ["ikan kod"], "pecan": ["pekan"],
        "macadamia_nut": ["makadamia"], "brazil_nut": ["kacang brazil"], "clam": ["kepah", "lala"],
        "nuts": ["kekacang"], "tree_nuts": ["kacang pokok"], "shellfish": ["kerang-kerangan"],
        "seafood": ["makanan laut"],
    },
}
for _lg, _d in _EXTRA_COVERAGE_MERGE.items():
    EXTRA_ALLERGEN_TERMS.setdefault(_lg, {})
    for _ck, _ts in _d.items():
        EXTRA_ALLERGEN_TERMS[_lg].setdefault(_ck, []).extend(_ts)

# Core harmless culinary staples across all 19 languages (strictly non-allergen in KB)
CORE_HARMLESS_BY_LANG: Dict[str, List[Tuple[str, str]]] = {
    "de": [
        ("Salz", "salt"), ("Speisesalz", "table salt"), ("Meersalz", "sea salt"),
        ("Zucker", "sugar"), ("Wasser", "water"), ("Trinkwasser", "water"),
        ("Essig", "vinegar"), ("Branntweinessig", "vinegar"), ("Hefe", "yeast"),
        ("Zitronensäure", "citric acid"), ("Natron", "baking soda"), ("Backpulver", "baking powder"),
        ("Vanille", "vanilla"), ("Zimt", "cinnamon"), ("Pfeffer", "black pepper"),
        ("Kurkuma", "turmeric"), ("Kreuzkümmel", "cumin"), ("Ingwer", "ginger"),
        ("Pflanzenöl", "vegetable oil"), ("Palmöl", "palm oil"), ("Stärke", "starch"),
        ("Tapiokastärke", "tapioca starch"), ("Pektin", "pectin"), ("Honig", "honey"),
        ("Glukosesirup", "glucose syrup"), ("Fruktose", "fructose"), ("Gewürze", "spices"),
        ("Aroma", "flavoring"), ("Natürliches Aroma", "natural flavoring"), ("Kräuter", "herbs"),
        ("Ascorbinsäure", "ascorbic acid"), ("Xanthan", "xanthan gum"), ("Guarkernmehl", "guar gum"),
    ],
    "bn": [
        ("পানি", "water"), ("জল", "water"), ("চিনি", "sugar"), ("লবণ", "salt"), ("নুন", "salt"),
        ("ভিনেগার", "vinegar"), ("সিরকা", "vinegar"), ("খামির", "yeast"), ("ইস্ট", "yeast"),
        ("সাইট্রিক অ্যাসিড", "citric acid"), ("বেকিং সোডা", "baking soda"), ("বেকিং পাউডার", "baking powder"),
        ("ভ্যানিলা", "vanilla"), ("দারুচিনি", "cinnamon"), ("গোলমরিচ", "black pepper"),
        ("হলুদ", "turmeric"), ("জিরা", "cumin"), ("আদা", "ginger"), ("এলাচ", "cardamom"),
        ("লবঙ্গ", "clove"), ("তেজপাতা", "bay leaf"), ("জায়ফল", "nutmeg"), ("ধনে", "coriander"),
        ("উদ্ভিজ্জ তেল", "vegetable oil"), ("পাম তেল", "palm oil"), ("মধু", "honey"),
        ("গ্লুকোজ সিরাপ", "glucose syrup"), ("স্টার্চ", "starch"), ("ট্যাপিওকা", "tapioca"),
        ("পেক্তিন", "pectin"), ("চা", "tea"), ("কফি", "coffee"), ("পুদিনা", "mint"),
        ("তুলসী", "basil"), ("মশলা", "spices"), ("মসলা", "spices"), ("ফ্লেভার", "flavoring"),
        ("রং", "colorant"), ("প্রিজারভেটিভ", "preservative"), ("ভিটামিন সি", "vitamin c"),
        ("অ্যাসকরবিক অ্যাসিড", "ascorbic acid"), ("জ্যান্থান গাম", "xanthan gum"),
        ("গুয়ার গাম", "guar gum"), ("সোডিয়াম বাইকার্বোনেট", "sodium bicarbonate"),
        ("ক্যালসিয়াম কার্বোনেট", "calcium carbonate"), ("গুড়", "jaggery"), ("মিছরি", "rock sugar"),
        ("বিট লবণ", "black salt"), ("সৈন্ধব লবণ", "rock salt"), ("পানীয় জল", "drinking water"),
        ("কার্বনেটেড পানি", "carbonated water"), ("কৃত্রিম ফ্লেভার", "artificial flavor"),
        ("প্রাকৃতিক ফ্লেভার", "natural flavor"), ("খাদ্য রং", "food color"),
        ("অ্যাসিডিটি রেগুলেটর", "acidity regulator"), ("ইমালসিফায়ার", "emulsifier"),
        ("স্ট্যাবিলাইজার", "stabilizer"), ("থিকেনার", "thickener"),
    ],
    "hi": [
        ("पानी", "water"), ("जल", "water"), ("चीनी", "sugar"), ("शक्कर", "sugar"), ("नमक", "salt"),
        ("आयोडीन युक्त नमक", "iodized salt"), ("काला नमक", "black salt"), ("सेंधा नमक", "rock salt"),
        ("सिरका", "vinegar"), ("खमीर", "yeast"), ("साइट्रिक एसिड", "citric acid"),
        ("बेकिंग सोडा", "baking soda"), ("बेकिंग पाउडर", "baking powder"), ("वेनिला", "vanilla"),
        ("दालचीनी", "cinnamon"), ("काली मिर्च", "black pepper"), ("हल्दी", "turmeric"),
        ("जीरा", "cumin"), ("अदरक", "ginger"), ("इलायची", "cardamom"), ("लौंग", "clove"),
        ("तेजपत्ता", "bay leaf"), ("जायफल", "nutmeg"), ("धनिया", "coriander"), ("सौंफ", "fennel"),
        ("वनस्पति तेल", "vegetable oil"), ("पाम तेल", "palm oil"), ("शहद", "honey"),
        ("गुड़", "jaggery"), ("ग्लूकोज सिरप", "glucose syrup"), ("स्टार्च", "starch"),
        ("साबूदाना", "tapioca"), ("पेक्टिन", "pectin"), ("चाय", "tea"), ("कॉफी", "coffee"),
        ("पुदीना", "mint"), ("तुलसी", "basil"), ("मसाले", "spices"), ("स्वाद", "flavoring"),
        ("प्राकृतिक स्वाद", "natural flavor"), ("विटामिन सी", "vitamin c"),
        ("एस्कॉर्बिक एसिड", "ascorbic acid"), ("ज़ैंथन गम", "xanthan gum"), ("ग्वार गम", "guar gum"),
        ("सोडियम बाइकार्बोनेट", "sodium bicarbonate"), ("कैल्शियम कार्बोनेट", "calcium carbonate"),
        ("अम्लता नियामक", "acidity regulator"), ("इमल्सीफायर", "emulsifier"), ("स्टेबलाइजर", "stabilizer"),
    ],
    "ur": [
        ("پانی", "water"), ("چینی", "sugar"), ("نمک", "salt"), ("سرکہ", "vinegar"),
        ("خمیر", "yeast"), ("سائٹرک ایسڈ", "citric acid"), ("بیکنگ سوڈا", "baking soda"),
        ("بیکنگ پاؤڈر", "baking powder"), ("ونیلا", "vanilla"), ("دار چینی", "cinnamon"),
        ("کالی مرچ", "black pepper"), ("ہلدی", "turmeric"), ("زیرہ", "cumin"), ("ادرک", "ginger"),
        ("الائچی", "cardamom"), ("لونگ", "clove"), ("تیز پات", "bay leaf"), ("جائفل", "nutmeg"),
        ("دھنیا", "coriander"), ("سونف", "fennel"), ("نباتاتی تیل", "vegetable oil"),
        ("پام آئل", "palm oil"), ("شہد", "honey"), ("گڑ", "jaggery"), ("گلوکوز سیرپ", "glucose syrup"),
        ("نشاستہ", "starch"), ("پیکٹن", "pectin"), ("چائے", "tea"), ("کافی", "coffee"),
        ("پودینہ", "mint"), ("مسالے", "spices"), ("ذائقہ", "flavoring"), ("قدرتی ذائقہ", "natural flavor"),
        ("وٹامن سی", "vitamin c"), ("اسکوربک ایسڈ", "ascorbic acid"), ("زانتھن گم", "xanthan gum"),
        ("گوار گم", "guar gum"), ("سوڈیم بائی کاربونیٹ", "sodium bicarbonate"),
        ("کیلشیم کاربونیٹ", "calcium carbonate"), ("رنگ", "colorant"), ("پریزرویٹو", "preservative"),
    ],
    "ar": [
        ("ماء", "water"), ("سكر", "sugar"), ("ملح", "salt"), ("خل", "vinegar"), ("خميرة", "yeast"),
        ("حمض الستريك", "citric acid"), ("بيكربونات الصوديوم", "baking soda"), ("فانيليا", "vanilla"),
        ("قرفة", "cinnamon"), ("فلفل أسود", "black pepper"), ("كركم", "turmeric"), ("كمون", "cumin"),
        ("زنجبيل", "ginger"), ("هيل", "cardamom"), ("قرنفل", "clove"), ("زيت نباتي", "vegetable oil"),
        ("زيت النخيل", "palm oil"), ("عسل", "honey"), ("شراب الجلوكوز", "glucose syrup"),
        ("نشا", "starch"), ("بكتين", "pectin"), ("شاي", "tea"), ("قهوة", "coffee"), ("نعناع", "mint"),
        ("ريحان", "basil"), ("زعتر", "thyme"), ("بهارات", "spices"), ("نكهة طبيعية", "natural flavor"),
        ("فيتامين سي", "vitamin c"), ("صمغ الزانثان", "xanthan gum"), ("صمغ الغوار", "guar gum"),
    ],
    "th": [
        ("น้ำ", "water"), ("น้ำตาล", "sugar"), ("เกลือ", "salt"), ("เกลือบริโภคเสริมไอโอดีน", "iodized salt"),
        ("น้ำส้มสายชู", "vinegar"), ("ยีสต์", "yeast"), ("กรดซิตริก", "citric acid"),
        ("เบกกิ้งโซดา", "baking soda"), ("ผงฟู", "baking powder"), ("วานิลลา", "vanilla"),
        ("อบเชย", "cinnamon"), ("พริกไทยดำ", "black pepper"), ("ขมิ้น", "turmeric"), ("ยี่หร่า", "cumin"),
        ("ขิง", "ginger"), ("กระวาน", "cardamom"), ("กานพลู", "clove"), ("ผักชี", "coriander"),
        ("น้ำมันพืช", "vegetable oil"), ("น้ำมันปาล์ม", "palm oil"), ("น้ำผึ้ง", "honey"),
        ("กลูโคสไซรัป", "glucose syrup"), ("แป้งมันสำปะหลัง", "tapioca starch"), ("เพกทิน", "pectin"),
        ("ชาเขียว", "green tea"), ("กาแฟ", "coffee"), ("สะระแหน่", "mint"), ("โหระพา", "basil"),
        ("เครื่องเทศ", "spices"), ("แต่งกลิ่นธรรมชาติ", "natural flavor"), ("วิตามินซี", "vitamin c"),
        ("กรดแอสคอร์บิก", "ascorbic acid"), ("แซนแทนกัม", "xanthan gum"), ("กัวร์กัม", "guar gum"),
        ("โซเดียมไบคาร์บอเนต", "sodium bicarbonate"), ("สารควบคุมความเป็นกรด", "acidity regulator"),
    ],
    "id": [
        ("air", "water"), ("gula", "sugar"), ("gula pasir", "sugar"), ("garam", "salt"),
        ("cuka", "vinegar"), ("ragi", "yeast"), ("asam sitrat", "citric acid"),
        ("soda kue", "baking soda"), ("baking powder", "baking powder"), ("vanila", "vanilla"),
        ("kayu manis", "cinnamon"), ("lada hitam", "black pepper"), ("merica", "black pepper"),
        ("kunyit", "turmeric"), ("jintan", "cumin"), ("jahe", "ginger"), ("kapulaga", "cardamom"),
        ("cengkeh", "clove"), ("pala", "nutmeg"), ("ketumbar", "coriander"), ("daun salam", "bay leaf"),
        ("minyak nabati", "vegetable oil"), ("minyak sawit", "palm oil"), ("madu", "honey"),
        ("sirup glukosa", "glucose syrup"), ("pati tapioka", "tapioca starch"), ("pektin", "pectin"),
        ("teh hijau", "green tea"), ("kopi", "coffee"), ("daun mint", "mint"), ("kemangi", "basil"),
        ("rempah-rempah", "spices"), ("perisa alami", "natural flavor"), ("vitamin c", "vitamin c"),
        ("asam askorbat", "ascorbic acid"), ("gom xanthan", "xanthan gum"), ("gom guar", "guar gum"),
        ("natrium bikarbonat", "sodium bicarbonate"), ("pengatur keasaman", "acidity regulator"),
    ],
    "ms": [
        ("air", "water"), ("gula", "sugar"), ("garam", "salt"), ("cuka", "vinegar"), ("yis", "yeast"),
        ("asid sitrik", "citric acid"), ("soda penaik", "baking soda"), ("serbuk penaik", "baking powder"),
        ("vanila", "vanilla"), ("kayu manis", "cinnamon"), ("lada hitam", "black pepper"),
        ("kunyit", "turmeric"), ("jintan putih", "cumin"), ("halia", "ginger"), ("buah pelaga", "cardamom"),
        ("bunga cengkih", "clove"), ("buah pala", "nutmeg"), ("ketumbar", "coriander"),
        ("minyak sayuran", "vegetable oil"), ("minyak kelapa sawit", "palm oil"), ("madu", "honey"),
        ("sirap glukosa", "glucose syrup"), ("kanji ubi kayu", "tapioca starch"), ("pektin", "pectin"),
        ("teh hijau", "green tea"), ("kopi", "coffee"), ("pudina", "mint"), ("selasih", "basil"),
        ("rempah", "spices"), ("perisa semula jadi", "natural flavor"), ("vitamin c", "vitamin c"),
        ("asid askorbik", "ascorbic acid"), ("gam xanthan", "xanthan gum"), ("gam guar", "guar gum"),
        ("natrium bikarbonat", "sodium bicarbonate"), ("pengawal asid", "acidity regulator"),
    ],
    "tr": [
        ("su", "water"), ("şeker", "sugar"), ("tuz", "salt"), ("sirke", "vinegar"), ("maya", "yeast"),
        ("sitrik asit", "citric acid"), ("kabartma tozu", "baking powder"), ("vanilya", "vanilla"),
        ("tarçın", "cinnamon"), ("karabiber", "black pepper"), ("zerdeçal", "turmeric"),
        ("kimyon", "cumin"), ("zencefil", "ginger"), ("bitkisel yağ", "vegetable oil"),
        ("palm yağı", "palm oil"), ("bal", "honey"), ("glikoz şurubu", "glucose syrup"),
        ("nişasta", "starch"), ("pektin", "pectin"), ("yeşil çay", "green tea"), ("kahve", "coffee"),
        ("nane", "mint"), ("fesleğen", "basil"), ("kekik", "thyme"), ("baharatlar", "spices"),
        ("doğal aroma", "natural flavor"), ("c vitamini", "vitamin c"), ("ksantan gam", "xanthan gum"),
    ],
    "ru": [
        ("вода", "water"), ("питьевая вода", "drinking water"), ("сахар", "sugar"), ("соль", "salt"),
        ("поваренная соль", "table salt"), ("уксус", "vinegar"), ("дрожжи", "yeast"),
        ("лимонная кислота", "citric acid"), ("пищевая сода", "baking soda"), ("разрыхлитель", "baking powder"),
        ("ванилин", "vanilla"), ("корица", "cinnamon"), ("черный перец", "black pepper"),
        ("куркума", "turmeric"), ("тмин", "cumin"), ("имбирь", "ginger"),
        ("растительное масло", "vegetable oil"), ("пальмовое масло", "palm oil"), ("мёд", "honey"),
        ("глюкозный сироп", "glucose syrup"), ("крахмал", "starch"), ("пектин", "pectin"),
        ("зеленый чай", "green tea"), ("кофе", "coffee"), ("мята", "mint"), ("базилик", "basil"),
        ("тимьян", "thyme"), ("специи", "spices"), ("натуральный ароматизатор", "natural flavor"),
        ("аскорбиновая кислота", "ascorbic acid"), ("ксантановая камедь", "xanthan gum"),
    ],
    "ja": [
        ("水", "water"), ("砂糖", "sugar"), ("食塩", "salt"), ("塩", "salt"), ("食酢", "vinegar"),
        ("酢", "vinegar"), ("イースト", "yeast"), ("酵母", "yeast"), ("クエン酸", "citric acid"),
        ("重曹", "baking soda"), ("ベーキングパウダー", "baking powder"), ("バニラ", "vanilla"),
        ("シナモン", "cinnamon"), ("黒こしょう", "black pepper"), ("ターメリック", "turmeric"),
        ("クミン", "cumin"), ("しょうが", "ginger"), ("植物油脂", "vegetable oil"),
        ("パーム油", "palm oil"), ("はちみつ", "honey"), ("水あめ", "glucose syrup"),
        ("でん粉", "starch"), ("ペクチン", "pectin"), ("緑茶", "green tea"), ("コーヒー", "coffee"),
        ("ミント", "mint"), ("バジル", "basil"), ("香辛料", "spices"), ("香料", "flavoring"),
        ("ビタミンC", "vitamin c"), ("キサンタンガム", "xanthan gum"), ("増粘剤", "thickener"),
        ("酸味料", "acidulant"), ("乳化剤", "emulsifier"), ("着色料", "colorant"),
    ],
    "ko": [
        ("정제수", "water"), ("물", "water"), ("설탕", "sugar"), ("백설탕", "sugar"), ("소금", "salt"),
        ("정제소금", "salt"), ("식초", "vinegar"), ("효모", "yeast"), ("이스트", "yeast"),
        ("구연산", "citric acid"), ("베이킹소다", "baking soda"), ("베이킹파우더", "baking powder"),
        ("바닐라", "vanilla"), ("계피", "cinnamon"), ("후추", "black pepper"), ("강황", "turmeric"),
        ("커민", "cumin"), ("생강", "ginger"), ("식물성유지", "vegetable oil"), ("팜유", "palm oil"),
        ("꿀", "honey"), ("물엿", "glucose syrup"), ("전분", "starch"), ("타피오카전분", "tapioca starch"),
        ("펙틴", "pectin"), ("녹차", "green tea"), ("커피", "coffee"), ("민트", "mint"),
        ("바질", "basil"), ("향신료", "spices"), ("천연향료", "natural flavor"), ("비타민C", "vitamin c"),
        ("잔탄검", "xanthan gum"), ("산도조절제", "acidity regulator"), ("유화제", "emulsifier"),
    ],
}

# Common harmless culinary words for Chinese (strictly non-allergen in KB)
COMMON_HARMLESS_ZH_CN = [
    ("水", "water"), ("白砂糖", "white sugar"), ("白糖", "sugar"), ("砂糖", "sugar"), ("食盐", "salt"),
    ("盐", "salt"), ("食用盐", "salt"), ("植物油", "vegetable oil"), ("食用油", "edible oil"),
    ("菜籽油", "canola oil"), ("棕榈油", "palm oil"), ("淀粉", "starch"),
    ("木薯淀粉", "tapioca starch"), ("食用香精", "flavoring"), ("香精", "flavoring"),
    ("香料", "spice"), ("天然香料", "natural flavor"), ("柠檬酸", "citric acid"),
    ("苹果酸", "malic acid"), ("乳酸", "lactic acid"), ("醋酸", "acetic acid"),
    ("碳酸氢钠", "sodium bicarbonate"), ("小苏打", "baking soda"), ("泡打粉", "baking powder"),
    ("酵母", "yeast"), ("干酵母", "dry yeast"), ("醋", "vinegar"), ("蜂蜜", "honey"),
    ("果糖", "fructose"), ("蔗糖", "sucrose"), ("麦芽糖", "maltose"), ("冰糖", "rock sugar"),
    ("红糖", "brown sugar"), ("黑糖", "dark brown sugar"), ("糖浆", "syrup"),
    ("果葡糖浆", "high fructose syrup"), ("维生素", "vitamin"), ("维生素C", "vitamin c"),
    ("抗坏血酸", "ascorbic acid"), ("姜", "ginger"), ("生姜", "ginger"),
    ("黑胡椒", "black pepper"), ("白胡椒", "white pepper"), ("花椒", "sichuan pepper"),
    ("八角", "star anise"), ("桂皮", "cinnamon"), ("肉桂", "cinnamon"), ("丁香", "clove"),
    ("孜然", "cumin"), ("小茴香", "fennel"), ("香叶", "bay leaf"), ("迷迭香", "rosemary"),
    ("百里香", "thyme"), ("牛至", "oregano"), ("罗勒", "basil"), ("欧芹", "parsley"),
    ("薄荷", "mint"), ("香草", "vanilla"), ("香草精", "vanilla extract"), ("绿茶", "green tea"),
    ("红茶", "black tea"), ("抹茶", "matcha"), ("咖啡", "coffee"), ("红枣", "red date"),
    ("枸杞", "goji berry"), ("海带", "kelp"), ("紫菜", "seaweed"), ("瓜尔胶", "guar gum"),
    ("黄原胶", "xanthan gum"), ("果胶", "pectin"), ("琼脂", "agar"), ("甘油", "glycerol"),
    ("山梨糖醇", "sorbitol"), ("木糖醇", "xylitol"), ("赤藓糖醇", "erythritol"),
    ("焦糖色", "caramel color"), ("姜黄", "turmeric"), ("胡萝卜素", "carotene"),
    ("叶绿素", "chlorophyll"), ("碳酸钙", "calcium carbonate"), ("氯化钾", "potassium chloride"),
    ("磷酸氢二钠", "disodium phosphate"), ("柠檬酸钠", "sodium citrate"),
    ("山梨酸钾", "potassium sorbate"), ("苯甲酸钠", "sodium benzoate"), ("食品添加剂", "food additive"),
    ("乳化剂", "emulsifier"), ("稳定剂", "stabilizer"), ("增稠剂", "thickener"),
    ("膨松剂", "leavening agent"), ("酸度调节剂", "acidity regulator"), ("抗氧化剂", "antioxidant"),
    ("防腐剂", "preservative"), ("甜味剂", "sweetener"), ("着色剂", "colorant"),
    ("水分保持剂", "humectant"), ("饮用水", "drinking water"), ("纯净水", "purified water"),
]


def expand_all() -> Dict[str, Any]:
    # 1. Update statement_phrases.json
    PHRASES_PATH.write_text(json.dumps(EXPANDED_STATEMENTS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Load glossary & OFF taxonomy
    import sys
    sys.path.insert(0, str(ROOT))
    from src import allergen_kb as kb
    from src.nlp_parser import parse_label

    records: List[Dict[str, Any]] = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    # Normalize any legacy non-canonical keys (mustard -> mustard_seed, oat -> oats)
    for r in records:
        ck = r.get("canonical_key", "")
        if ck and ck != "ingredient_not_allergen":
            res = kb.canonicalize_key(ck)
            if res is not None:
                r["canonical_key"] = res[1]

    seen: Dict[Tuple[str, str], int] = {}
    for idx, r in enumerate(records):
        seen[(r["language"], _norm(r.get("normalized") or r.get("term") or ""))] = idx

    added_inflections = 0
    added_off_harmless = 0

    def _add(lang: str, term: str, ck: str, *, source: str, gloss: str = "", kind: str = "direct", conf: str = "high"):
        nonlocal added_inflections, added_off_harmless
        nm = _norm(term)
        if not nm:
            return
        key = (lang, nm)
        if key in seen:
            # Never overwrite an existing allergen with harmless
            if ck == "ingredient_not_allergen":
                return
            if records[seen[key]]["canonical_key"] == "ingredient_not_allergen":
                records[seen[key]]["canonical_key"] = ck
                records[seen[key]]["source"] = source
            return
        rec = {
            "language": lang,
            "term": term,
            "normalized": nm,
            "canonical_key": ck,
            "type": "food_name",
            "kind": kind,
            "confidence": conf,
            "source": source,
            "license": "MIT" if source != "off_taxonomy" else "ODbL-1.0",
            "reviewed": False,
            "review": "needs_native_review" if source != "off_taxonomy" else "unreviewed",
        }
        if gloss:
            rec["english_gloss"] = gloss
        seen[key] = len(records)
        records.append(rec)
        if source == "off_taxonomy":
            added_off_harmless += 1
        else:
            added_inflections += 1

    # Add curated inflections & coverage floor allergen terms
    for lang, by_ck in EXTRA_ALLERGEN_TERMS.items():
        for ck, terms in by_ck.items():
            for t in terms:
                _add(lang, t, ck, source="generated_inflection", gloss=ck.replace("_", " "))

    # Rule-based Latin plural inflections for fr/es/it/pt/en existing allergen entries
    existing_snapshot = list(records)
    for r in existing_snapshot:
        lang = r["language"]
        ck = r["canonical_key"]
        term = r["normalized"]
        if ck == "ingredient_not_allergen" or " " in term or len(term) < 4:
            continue
        if lang in ("fr", "es", "pt") and term.isalpha() and not term.endswith(("s", "x", "z")):
            _add(lang, term + "s", ck, source="generated_inflection", gloss=ck.replace("_", " "))
        elif lang == "it" and term.isalpha() and term not in {"sesamo", "grano", "riso", "orzo", "cacao", "burro", "latte", "pesce", "mais", "sedano", "lupino", "farro", "miglio"}:
            if term.endswith("a"):
                _add(lang, term[:-1] + "e", ck, source="generated_inflection", gloss=ck.replace("_", " "))
            elif term.endswith("o"):
                _add(lang, term[:-1] + "i", ck, source="generated_inflection", gloss=ck.replace("_", " "))

    # Add Chinese & core culinary harmless staples across languages
    for zh_t, en_g in COMMON_HARMLESS_ZH_CN:
        _add("zh-CN", zh_t, "ingredient_not_allergen", source="generated_inflection", gloss=en_g)
        _add("zh-TW", zh_t, "ingredient_not_allergen", source="generated_inflection", gloss=en_g)
    for lg, pairs in CORE_HARMLESS_BY_LANG.items():
        for term_s, en_g in pairs:
            _add(lg, term_s, "ingredient_not_allergen", source="generated_inflection", gloss=en_g)

    # Pull additional harmless vocabulary from openfoodfacts_ingredients.json for ALL 19 languages
    if OFF_PATH.exists():
        off = json.loads(OFF_PATH.read_text(encoding="utf-8"))
        # Map OFF language codes -> our 19 codes
        off_lang_map = {
            "en": ["en"], "fr": ["fr"], "de": ["de"], "es": ["es"], "it": ["it"], "pt": ["pt"],
            "tr": ["tr"], "ru": ["ru"], "ar": ["ar"], "ur": ["ur"], "bn": ["bn"], "hi": ["hi"],
            "th": ["th"], "ja": ["ja"], "ko": ["ko"], "id": ["id"], "ms": ["ms"],
            "zh": ["zh-CN", "zh-TW"], "zh-cn": ["zh-CN"], "zh-tw": ["zh-TW"],
        }
        # Only pull entries whose parents AND English gloss do NOT indicate any KB allergen
        allergen_tags = {
            "en:milk", "en:dairy", "en:egg", "en:eggs", "en:peanut", "en:peanuts", "en:wheat",
            "en:gluten", "en:soya", "en:soy", "en:fish", "en:crustacean", "en:mollusc",
            "en:sesame", "en:mustard", "en:celery", "en:lupin", "en:nut", "en:nuts",
            "en:tree-nut", "en:almond", "en:hazelnut", "en:walnut", "en:cashew", "en:pistachio",
            "en:barley", "en:rye", "en:oat", "en:cocoa", "en:chocolate", "en:bread", "en:flour",
            "en:pasta", "en:biscuit", "en:cake", "en:butter", "en:cheese", "en:cream", "en:yogurt",
            "en:mayonnaise", "en:sulfite", "en:sulphite",
        }
        for tag, entry in off.items():
            parents = set(entry.get("parents", [])) | {tag}
            if parents & allergen_tags:
                continue
            names = entry.get("name", {})
            en_gloss = names.get("en", "")
            # Classify English gloss with our parser so KB allergens are mapped accurately (not harmless)
            ck_for_off = "ingredient_not_allergen"
            if en_gloss:
                parsed = parse_label(en_gloss)
                hits = parsed.get("found") or []
                if hits:
                    res = kb.canonicalize_key(hits[0]["allergen"])
                    ck_for_off = res[1] if res is not None else hits[0]["allergen"]
            for off_l, val in names.items():
                if not val or off_l.lower() not in off_lang_map:
                    continue
                for target_l in off_lang_map[off_l.lower()]:
                    _add(
                        target_l, val, ck_for_off,
                        source="off_taxonomy", gloss=en_gloss,
                        kind="direct" if ck_for_off == "ingredient_not_allergen" else "derived",
                        conf="high" if ck_for_off == "ingredient_not_allergen" else "medium",
                    )

    GLOSSARY_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compute summary per language
    per_lang_total = Counter(r["language"] for r in records)
    per_lang_harmless = Counter(r["language"] for r in records if r["canonical_key"] == "ingredient_not_allergen")
    per_lang_unreviewed = Counter(r["language"] for r in records if not r.get("reviewed", False))
    return {
        "total_records": len(records),
        "added_inflections": added_inflections,
        "added_off_harmless": added_off_harmless,
        "per_lang_total": dict(sorted(per_lang_total.items())),
        "per_lang_harmless": dict(sorted(per_lang_harmless.items())),
        "per_lang_unreviewed": dict(sorted(per_lang_unreviewed.items())),
    }


if __name__ == "__main__":
    stats = expand_all()
    print("Expanded glossary & statement phrases:")
    print(f"  Total records: {stats['total_records']} (+{stats['added_inflections']} inflections, +{stats['added_off_harmless']} OFF harmless)")
    for l in ALL_19:
        print(f"  {l:<6} total={stats['per_lang_total'].get(l, 0):<5} harmless={stats['per_lang_harmless'].get(l, 0):<5} needs_review={stats['per_lang_unreviewed'].get(l, 0)}")
