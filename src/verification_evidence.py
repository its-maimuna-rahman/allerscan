"""
AllerScan v3 — Verification Evidence Layer (Phase 1).

Computes vocabulary-backed recognition evidence for every label input
(typed, searched, or OCR photo) across all 19 supported languages so the
verification gate never stamps gibberish, unsupported languages, or damaged
OCR output as "VERIFIED safe".
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"

SUPPORTED_LANGUAGES: Tuple[str, ...] = (
    "en", "bn", "hi", "ur", "ar", "th", "zh-CN", "zh-TW", "ja", "ko",
    "fr", "de", "es", "it", "pt", "tr", "ru", "id", "ms",
)
SUPPORTED_LANGUAGE_SET: Set[str] = set(SUPPORTED_LANGUAGES)
UNSPACED_LANGUAGES: Set[str] = {"th", "zh-CN", "zh-TW", "ja"}

ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\uFEFF\u202A-\u202E\u2060-\u206F]")
ENUM_UNIT_RE = re.compile(
    r"^(?:e[\s\-]?\d{3,4}[a-z]?(?:\([ivx]+\))?|ins[\s\-]?\d{3,4}[a-z]?|"
    r"\d+(?:[.,]\d+)?\s*(?:%|mg|g|kg|ml|l|oz|lb|kcal|kj|mcg|iu)?)$",
    re.I,
)

# Ambiguous single English words that must not verify a lone-word input (e.g., OCR junk "ray.")
AMBIGUOUS_SINGLE_WORDS: Set[str] = {
    "ray", "rays", "sole", "date", "perch", "bass", "hen", "hog", "pig", "cattle",
    "swine", "horse", "broiler", "groats", "tsp", "tvp", "half", "mung", "sepia",
    "helix", "ambrosia", "koi", "dorado", "kasha",
}

# Script patterns for unsupported scripts
UNSUPPORTED_SCRIPT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("Greek", re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")),
    ("Hebrew", re.compile(r"[\u0590-\u05FF]")),
    ("Georgian", re.compile(r"[\u10A0-\u10FF]")),
    ("Armenian", re.compile(r"[\u0530-\u058F]")),
    ("Tamil", re.compile(r"[\u0B80-\u0BFF]")),
    ("Telugu", re.compile(r"[\u0C00-\u0C7F]")),
    ("Kannada", re.compile(r"[\u0C80-\u0CFF]")),
    ("Malayalam", re.compile(r"[\u0D00-\u0D7F]")),
    ("Gujarati", re.compile(r"[\u0A80-\u0AFF]")),
    ("Gurmukhi", re.compile(r"[\u0A00-\u0A7F]")),
    ("Khmer", re.compile(r"[\u1780-\u17FF]")),
    ("Myanmar", re.compile(r"[\u1000-\u109F]")),
    ("Sinhala", re.compile(r"[\u0D80-\u0DFF]")),
]

# Non-Russian Cyrillic detection
UKRAINIAN_LETTERS_RE = re.compile(r"[іїєґІЇЄҐ]")
SERBIAN_LETTERS_RE = re.compile(r"[ђјљњћџѓќѕЂЈЉЊЋЏЃЌЅ]")
RUSSIAN_ONLY_RE = re.compile(r"[ыэёЫЭЁ]")
BULGARIAN_WORDS: Set[str] = {
    "мляко", "брашно", "яйце", "яйца", "съставки", "захар", "сол",
    "фъстъци", "соя", "сусам", "пшеница", "пшенично", "може", "съдържа",
    "следи", "орехи", "бадеми", "лешници", "риба", "млечен", "белтък",
}
UKRAINIAN_WORDS: Set[str] = {
    "борошно", "склад", "цукор", "сіль", "молоко", "яйця", "арахіс", "пшеничне",
}
SERBIAN_WORDS: Set[str] = {
    "састојци", "млеко", "брашно", "јаје", "јаја", "шећер", "со", "кикирики", "пшеница",
}

# Unsupported Latin languages (stopword / label-word sets)
UNSUPPORTED_LATIN_VOCAB: Dict[str, Set[str]] = {
    "Dutch": {
        "ingrediënten", "ingredienten", "melk", "tarwe", "tarwebloem", "suiker",
        "zout", "pinda", "pindas", "sporen", "bevatten", "bevat", "zonder",
        "vrij", "van", "het", "een", "met", "eieren", "noten", "aardnoten",
        "bloem", "boter", "kaas", "room", "kan", "allergenen", "melkpoeder",
        "sojalecithine", "hazelnoten", "amandelen", "walnoten", "sesamzaad",
    },
    "Polish": {
        "składniki", "skladniki", "mleko", "pszenica", "mąka", "pszenna",
        "cukier", "sól", "orzechy", "ziemne", "jajka", "jaja", "może",
        "zawierać", "śladowe", "ilości", "tłuszcz", "bez", "soja", "sezam",
    },
    "Swedish": {
        "ingredienser", "mjölk", "vete", "vetemjöl", "socker", "jordnötter",
        "ägg", "innehålla", "spår", "kan", "utan", "nötter", "soja",
    },
    "Danish": {
        "ingredienser", "mælk", "hvede", "hvedemel", "sukker", "jordnødder",
        "æg", "indeholde", "spor", "af", "uden", "nødder",
    },
    "Finnish": {
        "ainesosat", "maito", "vehnä", "vehnäjauho", "sokeri", "suola",
        "maapähkinä", "kananmuna", "saattaa", "sisältää", "jäämiä", "ilman",
    },
    "Czech": {
        "složení", "mléko", "pšenice", "pšeničná", "mouka", "cukr", "sůl",
        "arašídy", "vejce", "může", "obsahovat", "stopy", "ořechy",
    },
    "Romanian": {
        "ingrediente", "lapte", "grâu", "făină", "zahăr", "sare", "arahide",
        "ouă", "poate", "conține", "urme", "fără", "nuci",
    },
    "Hungarian": {
        "összetevők", "tej", "búza", "búzaliszt", "cukor", "só",
        "földimogyoró", "tojás", "nyomokban", "tartalmazhat", "mentes",
    },
    "Vietnamese": {
        "thành", "phần", "sữa", "lúa", "mì", "đường", "đậu", "phộng",
        "trứng", "muối", "thể", "chứa", "không", "dị", "ứng",
    },
}

# Language-specific stopwords / connectors / common label words for the 19 supported languages
LANGUAGE_STOPWORDS: Dict[str, Set[str]] = {
    "en": {
        "ingredients", "ingredient", "contains", "contain", "containing", "may", "might",
        "could", "can", "traces", "trace", "of", "from", "free", "without", "no", "not",
        "added", "and", "or", "with", "in", "on", "by", "made", "packed", "packaged",
        "produced", "processed", "manufactured", "handled", "facility", "plant", "factory",
        "equipment", "shared", "line", "lines", "same", "that", "also", "processes",
        "handles", "used", "for", "allergy", "advice", "allergen", "allergens", "warning",
        "information", "product", "products", "less", "than", "the", "to", "as", "at", "is",
        "are", "be", "this", "but", "however", "except", "although", "never", "does",
        "sugar", "salt", "water", "oil", "flour", "starch", "syrup", "powder", "extract",
        "natural", "artificial", "flavor", "flavour", "flavors", "flavours", "color",
        "colour", "acid", "citric", "preservative", "emulsifier", "stabilizer", "stabiliser",
        "antioxidant", "vinegar", "spice", "spices", "herb", "herbs", "yeast", "baking",
        "soda", "sodium", "potassium", "calcium", "iron", "vitamin", "vitamins", "modified",
        "refined", "highly", "cold", "pressed", "expeller", "unrefined", "virgin", "extra",
        "organic", "whole", "dried", "roasted", "toasted", "smoked", "cured", "fresh",
        "pure", "cane", "sea", "vegetable", "plant", "based", "vegan", "vegetarian",
        "non", "dairy", "gluten", "free", "protein", "fat", "fiber", "fibre", "concentrate",
        "isolate", "skim", "skimmed", "low", "full", "reduced", "sweetened", "unsweetened",
        "salted", "unsalted", "ground", "crushed", "sliced", "diced", "cooked", "baked",
        "food", "foods", "mix", "blend", "sauce", "paste", "dressing", "seasoning",
    },
    "fr": {
        "ingrédients", "ingredients", "composition", "contient", "peut", "contenir",
        "traces", "sans", "de", "du", "des", "la", "le", "les", "et", "ou", "en", "au",
        "aux", "avec", "pour", "par", "dans", "sur", "atelier", "utilisant", "ne", "pas",
        "mais", "cependant", "sucre", "sel", "eau", "huile", "farine", "beurre", "lait",
        "œuf", "oeuf", "blé", "ble", "soja", "arachide", "arachides", "noix", "noisette",
        "amande", "sésame", "sesame", "moutarde", "céleri", "celeri", "poisson", "crustacés",
        "mollusques", "gluten", "poudre", "extrait", "arôme", "arome", "acidifiant",
        "émulsifiant", "conservateur", "végétale", "vegetale", "tournesol", "colza", "palme",
        "maïs", "mais", "riz", "avoine", "orge", "seigle", "cacao", "chocolat", "pain",
        "pâtes", "pates", "baguette", "biscuit", "gâteau", "gateau", "fromage", "crème",
    },
    "de": {
        "zutaten", "inhaltsstoffe", "enthält", "enthaelt", "kann", "spuren", "von",
        "enthalten", "ohne", "frei", "keine", "kein", "und", "oder", "mit", "in", "aus",
        "einem", "betrieb", "hergestellt", "der", "die", "das", "auch", "verarbeitet",
        "aber", "jedoch", "zucker", "salz", "wasser", "öl", "oel", "mehl", "brot",
        "milch", "ei", "eier", "eiern", "weizen", "weizenmehl", "erdnuss", "erdnüsse",
        "erdnüssen", "soja", "sojabohne", "sojabohnen", "sesam", "senf", "sellerie",
        "fisch", "krebstiere", "weichtiere", "nüsse", "nüssen", "haselnuss", "haselnüsse",
        "haselnüssen", "mandel", "mandeln", "walnuss", "hafer", "gerste", "roggen",
        "gluten", "glutenfrei", "butter", "käse", "sahne", "kuchen", "nudeln", "brötchen",
        "pflanzenöl", "sonnenblumenöl", "palmöl", "stärke", "pulver", "extrakt", "aroma",
    },
    "es": {
        "ingredientes", "contenido", "contiene", "puede", "contener", "trazas", "de",
        "del", "la", "el", "los", "las", "sin", "no", "con", "en", "por", "para", "y", "o",
        "pero", "azúcar", "azucar", "sal", "agua", "aceite", "harina", "pan", "leche",
        "huevo", "huevos", "trigo", "soja", "cacahuete", "cacahuetes", "maní", "mani",
        "sésamo", "sesamo", "mostaza", "apio", "pescado", "crustáceos", "moluscos",
        "almendra", "avellana", "nuez", "nueces", "avena", "cebada", "centeno", "gluten",
        "mantequilla", "queso", "nata", "pasta", "galleta", "pastel", "cacao", "chocolate",
        "polvo", "extracto", "aroma", "emulgente", "conservante", "girasol", "oliva", "maíz",
    },
    "it": {
        "ingredienti", "contiene", "può", "puo", "contenere", "tracce", "di", "del",
        "della", "dei", "delle", "senza", "non", "con", "in", "per", "da", "e", "o", "ma",
        "zucchero", "sale", "acqua", "olio", "farina", "pane", "latte", "uovo", "uova",
        "grano", "frumento", "soia", "arachide", "arachidi", "sesamo", "senape", "sedano",
        "pesce", "crostacei", "molluschi", "mandorla", "mandorle", "nocciola", "nocciole",
        "noce", "noci", "avena", "orzo", "segale", "glutine", "burro", "formaggio", "panna",
        "pasta", "biscotto", "torta", "cacao", "cioccolato", "polvere", "estratto", "aroma",
    },
    "pt": {
        "ingredientes", "contém", "contem", "pode", "conter", "vestígios", "vestigios",
        "traços", "tracos", "de", "do", "da", "dos", "das", "sem", "não", "nao", "com",
        "em", "por", "para", "e", "ou", "mas", "açúcar", "acucar", "sal", "água", "agua",
        "óleo", "oleo", "farinha", "pão", "pao", "leite", "ovo", "ovos", "trigo", "soja",
        "amendoim", "sésamo", "sesamo", "gergelim", "mostarda", "aipo", "peixe", "crustáceos",
        "moluscos", "amêndoa", "avelã", "noz", "nozes", "aveia", "cevada", "centeio",
        "glúten", "gluten", "manteiga", "queijo", "nata", "massa", "bolo", "biscoito",
        "cacau", "chocolate", "sementes", "semente", "casca", "pele", "pó", "extrato",
    },
    "tr": {
        "içindekiler", "icindekiler", "içerir", "icerir", "eser", "miktarda", "içerebilir",
        "icerebilir", "içermez", "icermez", "ve", "veya", "ile", "için", "icin", "fakat",
        "şeker", "seker", "tuz", "su", "yağ", "yag", "un", "unu", "süt", "sut", "yumurta",
        "buğday", "bugday", "soya", "fıstık", "fistik", "fıstığı", "susam", "hardal",
        "kereviz", "balık", "balik", "badem", "fındık", "findik", "ceviz", "yulaf", "arpa",
        "çavdar", "gluten", "tereyağı", "peynir", "krema", "kakao", "çikolata", "ekmek",
    },
    "ru": {
        "состав", "ингредиенты", "содержит", "может", "содержать", "следы", "без", "не",
        "и", "или", "с", "в", "на", "из", "но", "сахар", "соль", "вода", "масло", "мука",
        "молоко", "молока", "яйцо", "яйца", "пшеница", "пшеничная", "арахис", "соя",
        "кунжут", "горчица", "сельдерей", "рыба", "миндаль", "фундук", "орех", "орехи",
        "овес", "ячмень", "рожь", "глютен", "обезжиренное", "сухое", "порошок", "какао",
    },
    "id": {
        "komposisi", "bahan", "mengandung", "mungkin", "dapat", "jejak", "tanpa", "bebas",
        "tidak", "dan", "atau", "dengan", "dari", "dalam", "gula", "garam", "air", "minyak",
        "tepung", "terigu", "susu", "telur", "gandum", "kedelai", "kacang", "tanah", "wijen",
        "mustard", "seledri", "ikan", "udang", "kepiting", "almond", "kenari", "mentega",
        "keju", "krim", "cokelat", "kakao", "roti", "mie", "biskuit", "ekstrak", "bubuk",
    },
    "ms": {
        "ramuan", "bahan", "mengandungi", "kemungkinan", "mungkin", "kesan", "tanpa",
        "bebas", "tidak", "dan", "atau", "dengan", "daripada", "dalam", "gula", "garam",
        "air", "minyak", "tepung", "susu", "telur", "gandum", "kacang", "soya", "tanah",
        "bijan", "sawi", "saderi", "ikan", "udang", "ketam", "badam", "mentega", "keju",
        "krim", "koko", "coklat", "roti", "mi", "biskut", "ekstrak", "serbuk",
    },
    "ar": {
        "المكونات", "مكونات", "يحتوي", "على", "قد", "آثار", "اثار", "من", "بدون", "خال",
        "خالي", "لا", "لكن", "و", "أو", "او", "في", "مع", "سكر", "ملح", "ماء", "زيت",
        "دقيق", "طحين", "حليب", "بيض", "قمح", "فول", "سوداني", "صويا", "سمسم", "خردل",
        "كرفس", "سمك", "لوز", "بندق", "جوز", "كاجو", "شوفان", "شعير", "زبدة", "جبن",
        "كاكاو", "شوكولاتة", "مسحوق", "نباتي", "طبيعي", "بنزوات", "الصوديوم", "مجفف",
    },
    "ur": {
        "اجزاء", "اجزا", "شامل", "ہے", "ہیں", "نہیں", "بغیر", "سے", "پاک", "میں", "کا",
        "کی", "کے", "اور", "یا", "اس", "مصنوع", "ہو", "سکتا", "سکتے", "اثرات", "چینی",
        "نمک", "پانی", "تیل", "آٹا", "میدہ", "دودھ", "انڈا", "انڈے", "گندم", "مونگ",
        "پھلی", "سویا", "بین", "تل", "رائی", "بادام", "کاجو", "اخروٹ", "فندق", "جو",
        "جئی", "لسی", "ملائی", "سوجی", "مکھن", "پنیر", "مچھلی", "جھینگا", "سرسوں",
    },
    "bn": {
        "উপকরণ", "উপাদান", "থাকতে", "পারে", "উপস্থিতি", "মুক্ত", "ছাড়া", "নেই", "নয়",
        "এবং", "ও", "বা", "এর", "থেকে", "তৈরি", "চিনি", "লবণ", "পানি", "জল", "তেল",
        "পাম", "আটা", "ময়দা", "দুধ", "গরুর", "দুধের", "গুঁড়া", "ননীমুক্ত", "ডিম",
        "গম", "গমের", "চিনাবাদাম", "বাদাম", "সয়াবিন", "সয়া", "তিল", "সরিষা", "রাই",
        "মাছ", "চিংড়ি", "কাজু", "কাঠবাদাম", "মাখন", "ঘি", "পনির", "চকোলেট", "কোকো",
        "সোডিয়াম", "বেনজয়েট", "নিরামিষ", "প্রাকৃতিক", "মসলা", "উদ্ভিজ্জ",
    },
    "hi": {
        "सामग्री", "घटक", "उपयोग", "इसमें", "में", "के", "का", "की", "अंश", "हो", "सकते",
        "हैं", "है", "नहीं", "बिना", "मुक्त", "रहित", "और", "या", "से", "चीनी", "नमक",
        "पानी", "तेल", "आटा", "मैदा", "दूध", "अंडा", "अंडे", "गेहूं", "मूंगफली", "सोयाबीन",
        "सोया", "तिल", "सरसों", "राई", "मछली", "झींगा", "बादाम", "काजू", "अखरोट", "मक्खन",
        "घी", "पनीर", "कोको", "चॉकलेट", "सोडियम", "बेंजोएट", "वनस्पति", "पाउडर",
    },
    "th": {
        "ส่วนประกอบ", "ส่วนผสม", "อาจมี", "ไม่มี", "ปราศจาก", "ข้อมูลสำหรับผู้แพ้อาหาร",
        "สารก่อภูมิแพ้", "น้ำตาล", "เกลือ", "น้ำ", "น้ำมัน", "แป้ง", "แป้งสาลี", "ข้าวสาลี",
        "นม", "ไข่", "ถั่วลิสง", "ถั่วเหลือง", "งา", "ปลา", "กุ้ง", "ปู", "ขนมปัง",
        "น้ำมันมะกอก", "เนย", "ชีส", "โกโก้", "ช็อกโกแลต", "และ", "หรือ", "จาก",
    },
    "zh-CN": {
        "配料", "成分", "含有", "可能含有", "不含", "无", "过敏原", "致敏物质", "微量",
        "白砂糖", "白糖", "砂糖", "糖", "食盐", "盐", "水", "植物油", "食用油", "小麦粉",
        "小麦", "面粉", "牛奶", "全脂牛奶", "乳粉", "奶粉", "鸡蛋", "蛋", "花生", "花生酱",
        "大豆", "大豆磷脂", "芝麻", "芥末", "芹菜", "鱼", "虾", "蟹", "坚果", "杏仁",
        "核桃", "腰果", "榛子", "燕麦", "大麦", "黑麦", "麸质", "黄油", "奶酪", "奶油",
        "可可", "巧克力", "淀粉", "香精", "食品添加剂",
    },
    "zh-TW": {
        "成分", "配料", "成份", "含有", "可能含有", "不含", "無", "過敏原", "資訊", "微量",
        "砂糖", "白糖", "糖", "食鹽", "鹽", "水", "植物油", "小麥粉", "小麥", "麵粉",
        "牛奶", "全脂牛奶", "奶粉", "雞蛋", "蛋", "花生", "大豆", "黃豆", "芝麻", "芥末",
        "芹菜", "魚", "蝦", "蟹", "堅果", "杏仁", "核桃", "腰果", "榛果", "燕麥", "大麥",
        "黑麥", "麩質", "奶油", "起司", "可可", "巧克力", "澱粉", "香料",
    },
    "ja": {
        "原材料名", "原材料", "原料", "含む", "を含む", "一部に", "不使用", "含まない",
        "アレルギー", "特定原材料", "砂糖", "食塩", "塩", "水", "植物油脂", "小麦粉",
        "小麦", "こむぎ", "牛乳", "乳", "乳成分", "乳製品", "ミルク", "卵", "鶏卵",
        "落花生", "ピーナッツ", "大豆", "ごま", "そば", "えび", "かに", "くるみ",
        "アーモンド", "カシューナッツ", "魚", "バター", "チーズ", "クリーム", "ココア",
        "チョコレート", "でん粉", "香料", "保存方法",
    },
    "ko": {
        "원재료명", "원재료", "함유", "혼입될", "수", "있습니다", "없음", "불포함", "알레르기",
        "설탕", "소금", "정제수", "물", "식물성유지", "밀가루", "밀", "우유", "달걀", "계란",
        "땅콩", "대두", "콩", "참깨", "호두", "아몬드", "캐슈넛", "새우", "게", "생선",
        "고등어", "오징어", "조개류", "복숭아", "토마토", "메밀", "귀리", "보리", "버터",
        "치즈", "크림", "코코아", "초콜릿", "전분", "향료",
    },
}


@dataclass
class VerifyConfig:
    min_recognition_score: float = 0.60
    min_recognised_tokens: int = 2
    lang_mismatch_margin: float = 0.15
    both_empty_min_recognition: float = 0.80
    untranslated_min_recognition: float = 0.90
    ocr_min_conf: float = 0.40
    ocr_low_conf_floor: float = 0.25
    ocr_high_recog_override: float = 0.80
    min_letters: int = 3
    min_readability: float = 20.0


DEFAULT_VERIFY_CONFIG = VerifyConfig()


@dataclass
class VerificationEvidence:
    recognition_score: float
    recognised_tokens: List[str] = field(default_factory=list)
    content_tokens: List[str] = field(default_factory=list)
    allergen_hits: List[str] = field(default_factory=list)
    harmless_hits: List[str] = field(default_factory=list)
    unrecognised_tokens: List[str] = field(default_factory=list)
    per_language_scores: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    is_single_exact_known: bool = False
    unsupported_language: Optional[str] = None
    letter_count: int = 0
    best_language: str = "unknown"
    best_language_score: float = 0.0


def is_letter_or_mark(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("M")


def count_letters_and_marks(text: str) -> int:
    return sum(1 for c in text if is_letter_or_mark(c))


def normalize_for_evidence(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = ZERO_WIDTH_RE.sub("", s)
    # Strip Arabic harakat & tatweel for consistent matching
    s = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", s)
    return s.lower().strip()


def fold_latin_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn")


def extract_content_tokens(norm_text: str) -> List[str]:
    """Extract Unicode letter+combining-mark tokens of length >= 2, ignoring numbers/units/E-numbers."""
    tokens: List[str] = []
    # First split on whitespace and common separators while keeping E-numbers intact to skip them
    raw_chunks = re.split(r"[\s,;:()\[\]{}\"'/\\|•·・、，。۔।॥!?+&]+", norm_text)
    for chunk in raw_chunks:
        c = chunk.strip(".-_~*@#%^=")
        if not c:
            continue
        if ENUM_UNIT_RE.match(c):
            continue
        # Extract contiguous letter+mark runs inside chunk
        buf: List[str] = []
        for ch in c:
            if is_letter_or_mark(ch):
                buf.append(ch)
            else:
                if buf:
                    tok = "".join(buf)
                    if len(tok) >= 2:
                        tokens.append(tok)
                    buf = []
        if buf:
            tok = "".join(buf)
            if len(tok) >= 2:
                tokens.append(tok)
    return tokens


@lru_cache(maxsize=1)
def _load_vocabularies() -> Dict[str, Dict[str, Set[str]]]:
    """
    Build per-language vocabulary sets:
      - exact_allergen: full allergen phrases/terms
      - exact_harmless: full harmless phrases/terms
      - tokens: all recognised single tokens (words/stems/stopwords/headers/additives)
      - unspaced_terms: sorted terms for character-coverage matching
    """
    vocab: Dict[str, Dict[str, Set[str]]] = {
        lang: {
            "exact_allergen": set(),
            "exact_harmless": set(),
            "tokens": set(),
            "folded_tokens": set(),
        }
        for lang in SUPPORTED_LANGUAGES
    }

    # 1. Seed stopwords
    for lang, sw in LANGUAGE_STOPWORDS.items():
        if lang in vocab:
            for w in sw:
                nw = normalize_for_evidence(w)
                if nw:
                    vocab[lang]["tokens"].add(nw)
                    vocab[lang]["folded_tokens"].add(fold_latin_accents(nw))

    # 2. Multilingual glossary
    glossary_path = DATA_DIR / "translation" / "multilingual_glossary.json"
    if glossary_path.exists():
        try:
            records = json.loads(glossary_path.read_text(encoding="utf-8"))
            for r in records:
                lang = r.get("language")
                if lang not in vocab:
                    continue
                term = normalize_for_evidence(r.get("normalized") or r.get("term") or "")
                if not term:
                    continue
                ck = r.get("canonical_key")
                if ck and ck != "ingredient_not_allergen":
                    if not (lang == "en" and term in AMBIGUOUS_SINGLE_WORDS):
                        vocab[lang]["exact_allergen"].add(term)
                else:
                    vocab[lang]["exact_harmless"].add(term)

                if not (lang == "en" and term in AMBIGUOUS_SINGLE_WORDS):
                    vocab[lang]["tokens"].add(term)
                    vocab[lang]["folded_tokens"].add(fold_latin_accents(term))
                    for tok in extract_content_tokens(term):
                        if not (lang == "en" and tok in AMBIGUOUS_SINGLE_WORDS):
                            vocab[lang]["tokens"].add(tok)
                            vocab[lang]["folded_tokens"].add(fold_latin_accents(tok))
        except Exception:
            pass

    # 3. Statement phrases (headers, may_contain, free_from)
    phrases_path = DATA_DIR / "translation" / "statement_phrases.json"
    if phrases_path.exists():
        try:
            pdata = json.loads(phrases_path.read_text(encoding="utf-8"))
            for lang, sections in pdata.items():
                if lang not in vocab or not isinstance(sections, dict):
                    continue
                for vals in sections.values():
                    if not isinstance(vals, list):
                        continue
                    for ph in vals:
                        nph = normalize_for_evidence(ph)
                        if not nph:
                            continue
                        vocab[lang]["tokens"].add(nph)
                        vocab[lang]["folded_tokens"].add(fold_latin_accents(nph))
                        for tok in extract_content_tokens(nph):
                            vocab[lang]["tokens"].add(tok)
                            vocab[lang]["folded_tokens"].add(fold_latin_accents(tok))
        except Exception:
            pass

    # 4. English parser vocab (name_mapping.json + protected_words.json) — English ONLY
    nm_path = BASE_DIR / "name_mapping.json"
    if nm_path.exists():
        try:
            nm = json.loads(nm_path.read_text(encoding="utf-8"))
            for canonical, syns in nm.items():
                for t in [canonical, *syns]:
                    nt = normalize_for_evidence(t.replace("_", " "))
                    if not nt or nt in AMBIGUOUS_SINGLE_WORDS:
                        continue
                    vocab["en"]["exact_allergen"].add(nt)
                    vocab["en"]["tokens"].add(nt)
                    vocab["en"]["folded_tokens"].add(fold_latin_accents(nt))
                    for tok in extract_content_tokens(nt):
                        if tok not in AMBIGUOUS_SINGLE_WORDS:
                            vocab["en"]["tokens"].add(tok)
                            vocab["en"]["folded_tokens"].add(fold_latin_accents(tok))
        except Exception:
            pass

    pw_path = DATA_DIR / "spelling" / "protected_words.json"
    if pw_path.exists():
        try:
            pw = json.loads(pw_path.read_text(encoding="utf-8"))
            words = pw if isinstance(pw, list) else (pw.get("words", []) if isinstance(pw, dict) else [])
            for w in words:
                nw = normalize_for_evidence(str(w))
                if nw and nw not in AMBIGUOUS_SINGLE_WORDS:
                    vocab["en"]["tokens"].add(nw)
                    vocab["en"]["folded_tokens"].add(fold_latin_accents(nw))
        except Exception:
            pass

    # 5. Additive names (available for en and all languages)
    add_path = DATA_DIR / "additive_warnings.json"
    if add_path.exists():
        try:
            adata = json.loads(add_path.read_text(encoding="utf-8"))
            items = adata.get("additives", adata) if isinstance(adata, dict) else adata
            for item in items:
                names = [item.get("display_name", "")] + list(item.get("synonyms", [])) + list(item.get("us_names", []))
                for name in names:
                    nn = normalize_for_evidence(str(name))
                    if not nn:
                        continue
                    vocab["en"]["exact_harmless"].add(nn)
                    for tok in extract_content_tokens(nn):
                        if tok not in AMBIGUOUS_SINGLE_WORDS:
                            vocab["en"]["tokens"].add(tok)
                            vocab["en"]["folded_tokens"].add(fold_latin_accents(tok))
                # If native names exist (Phase 6), index them too
                names_i18n = item.get("names_i18n") or {}
                if isinstance(names_i18n, dict):
                    for lcode, nlist in names_i18n.items():
                        if lcode in vocab and isinstance(nlist, list):
                            for name in nlist:
                                nn = normalize_for_evidence(str(name))
                                if nn:
                                    vocab[lcode]["exact_harmless"].add(nn)
                                    vocab[lcode]["tokens"].add(nn)
                                    for tok in extract_content_tokens(nn):
                                        vocab[lcode]["tokens"].add(tok)
                                        vocab[lcode]["folded_tokens"].add(fold_latin_accents(tok))
        except Exception:
            pass

    return vocab


def clear_evidence_cache() -> None:
    """Clear cached vocabularies (useful if glossary/vocab files are updated)."""
    _load_vocabularies.cache_clear()


def detect_unsupported_language(text: str) -> Optional[str]:
    """Detect scripts or unsupported languages (Greek, Hebrew, Dutch, non-Russian Cyrillic, etc.)."""
    if not text or not text.strip():
        return None
    norm = normalize_for_evidence(text)
    for lang_name, pat in UNSUPPORTED_SCRIPT_PATTERNS:
        if pat.search(text):
            return lang_name

    # Non-Russian Cyrillic checks
    if re.search(r"[\u0400-\u04FF]", text):
        if UKRAINIAN_LETTERS_RE.search(text):
            return "Ukrainian"
        if SERBIAN_LETTERS_RE.search(text):
            return "Serbian"
        toks = set(extract_content_tokens(norm))
        if toks & UKRAINIAN_WORDS and not RUSSIAN_ONLY_RE.search(text):
            return "Ukrainian"
        if toks & SERBIAN_WORDS and not RUSSIAN_ONLY_RE.search(text):
            return "Serbian"
        # Bulgarian: distinctive words or vowel 'ъ' without Russian-only letters
        bg_hits = len(toks & BULGARIAN_WORDS)
        if bg_hits >= 1 and not RUSSIAN_ONLY_RE.search(text):
            vocab = _load_vocabularies()
            ru_hits = sum(1 for t in toks if t in vocab["ru"]["tokens"])
            if bg_hits >= ru_hits:
                return "Bulgarian"
        if "ъ" in norm and not RUSSIAN_ONLY_RE.search(text):
            # In Russian 'ъ' is rare and only before е/ё/ю/я; in Bulgarian it is a common vowel
            if re.search(r"ъ[^еёюя]", norm):
                return "Bulgarian"

    # Unsupported Latin languages: require multiple hits or distinctive header/word beating supported langs
    toks = extract_content_tokens(norm)
    if toks and re.search(r"[a-zA-Z\u00C0-\u024F]", text):
        tok_set = set(toks)
        folded_set = {fold_latin_accents(t) for t in toks}
        vocab = _load_vocabularies()
        best_sup_hits = 0
        for lang in ("en", "fr", "de", "es", "it", "pt", "tr", "id", "ms"):
            lv = vocab[lang]
            hits = sum(1 for t in toks if t in lv["tokens"] or fold_latin_accents(t) in lv["folded_tokens"])
            if hits > best_sup_hits:
                best_sup_hits = hits

        best_unsup = None
        best_unsup_hits = 0
        for uname, uwords in UNSUPPORTED_LATIN_VOCAB.items():
            uhits = sum(1 for t in tok_set if t in uwords)
            if uhits == 0:
                uwords_folded = {fold_latin_accents(w) for w in uwords}
                uhits = sum(1 for t in folded_set if t in uwords_folded)
            if uhits > best_unsup_hits:
                best_unsup_hits = uhits
                best_unsup = uname

        if best_unsup and best_unsup_hits >= 2 and best_unsup_hits > best_sup_hits:
            return best_unsup
        # Even 1 unmistakable unsupported header word (e.g. ingrediënten, składniki, ingredienser, ainesosat, složení, összetevők)
        distinctive_headers = {
            "ingrediënten": "Dutch", "ingredienten": "Dutch", "tarwebloem": "Dutch", "pinda": "Dutch", "aardnoten": "Dutch",
            "składniki": "Polish", "pszenna": "Polish", "ziemne": "Polish",
            "vetemjöl": "Swedish", "jordnötter": "Swedish",
            "hvedemel": "Danish", "jordnødder": "Danish",
            "ainesosat": "Finnish", "vehnäjauho": "Finnish", "maapähkinä": "Finnish",
            "složení": "Czech", "pšeničná": "Czech",
            "összetevők": "Hungarian", "földimogyoró": "Hungarian",
        }
        for tok in tok_set:
            if tok in distinctive_headers:
                return distinctive_headers[tok]

    return None


def _score_unspaced(norm_text: str, lang: str, lv: Dict[str, Set[str]]) -> Tuple[float, List[str], List[str], List[str], List[str], bool]:
    """Score unspaced scripts (th, zh-CN, zh-TW, ja) by character coverage of known spans."""
    letter_indices = [i for i, ch in enumerate(norm_text) if is_letter_or_mark(ch)]
    total_chars = len(letter_indices)
    if total_chars == 0:
        return 0.0, [], [], [], [], False

    # Check if the whole stripped text (minus trailing punctuation) is one exact known term
    stripped = re.sub(r"^[\s,.:;()\[\]{}!?\"'。、，：；]+|[\s,.:;()\[\]{}!?\"'。、，：；]+$", "", norm_text)
    is_exact = stripped in lv["exact_allergen"] or stripped in lv["exact_harmless"]

    covered = [False] * len(norm_text)
    recognised: List[str] = []
    allergen_hits: List[str] = []
    harmless_hits: List[str] = []

    all_terms = sorted(
        (lv["exact_allergen"] | lv["exact_harmless"] | lv["tokens"]),
        key=len,
        reverse=True,
    )
    for term in all_terms:
        if not term:
            continue
        # Allow 1-char terms if exact known allergen, stopword, or CJK harmless staple (水, 盐, 糖, 醋, 姜)
        if len(term) == 1:
            allow_harmless_1c = lang in ("zh-CN", "zh-TW", "ja") and term in lv["exact_harmless"]
            if term not in lv["exact_allergen"] and term not in LANGUAGE_STOPWORDS.get(lang, set()) and not allow_harmless_1c:
                continue
        start = 0
        while True:
            idx = norm_text.find(term, start)
            if idx == -1:
                break
            end = idx + len(term)
            if not any(covered[idx:end]):
                for k in range(idx, end):
                    covered[k] = True
                recognised.append(term)
                if term in lv["exact_allergen"]:
                    allergen_hits.append(term)
                elif term in lv["exact_harmless"]:
                    harmless_hits.append(term)
            start = end

    covered_letters = sum(1 for i in letter_indices if covered[i])
    score = covered_letters / total_chars if total_chars else 0.0

    # Collect uncovered letter runs as unrecognised
    unrecognised: List[str] = []
    buf: List[str] = []
    for i, ch in enumerate(norm_text):
        if is_letter_or_mark(ch) and not covered[i]:
            buf.append(ch)
        else:
            if buf:
                unrecognised.append("".join(buf))
                buf = []
    if buf:
        unrecognised.append("".join(buf))

    content_toks = recognised + unrecognised
    return score, recognised, content_toks, allergen_hits, harmless_hits, is_exact


def _score_spaced(norm_text: str, lang: str, lv: Dict[str, Set[str]]) -> Tuple[float, List[str], List[str], List[str], List[str], bool]:
    """Score spaced languages by token recognition ratio plus exact-phrase check."""
    stripped = re.sub(r"^[\s,.:;()\[\]{}!?\"'。、，：；]+|[\s,.:;()\[\]{}!?\"'。、，：；]+$", "", norm_text)
    folded_stripped = fold_latin_accents(stripped)
    # Single exact known check: note trailing period in "ray." is stripped, and "ray" is excluded from exact_allergen
    is_exact = (
        stripped in lv["exact_allergen"]
        or stripped in lv["exact_harmless"]
        or (lang in ("en", "fr", "de", "es", "it", "pt", "tr", "id", "ms")
            and (folded_stripped in lv["exact_allergen"] or folded_stripped in lv["exact_harmless"]))
    )

    content_tokens = extract_content_tokens(norm_text)
    if not content_tokens:
        # Handle 1-char known Korean/Indic tokens like Korean '밀'
        if is_exact and stripped:
            ah = [stripped] if stripped in lv["exact_allergen"] else []
            hh = [stripped] if stripped in lv["exact_harmless"] else []
            return 1.0, [stripped], [stripped], ah, hh, True
        return 0.0, [], [], [], [], False

    recognised: List[str] = []
    unrecognised: List[str] = []
    allergen_hits: List[str] = []
    harmless_hits: List[str] = []

    is_latin = lang in ("en", "fr", "de", "es", "it", "pt", "tr", "id", "ms")

    # For Korean, also strip common particles when checking token recognition
    ko_particles = ("입니다", "에서", "으로", "이나", "이라", "이", "가", "은", "는", "을", "를", "의", "와", "과", "도", "만", "에", "로", "나", "라")
    # For Arabic, strip common clitic prefixes
    ar_prefixes = ("وال", "بال", "كال", "لل", "ال", "و", "ف", "ب", "ك", "ل")
    # For Turkish, strip common suffixes
    tr_suffixes = ("sız", "siz", "suz", "süz", "lar", "ler", "dan", "den", "lı", "li", "lu", "lü", "da", "de", "ın", "in", "un", "ün", "ı", "i", "u", "ü")

    for tok in content_tokens:
        ftok = fold_latin_accents(tok) if is_latin else tok
        matched = False
        matched_term = tok

        if tok in lv["tokens"] or (is_latin and ftok in lv["folded_tokens"]):
            matched = True
        elif lang == "en" and tok.endswith("s") and len(tok) > 3 and tok[:-1] in lv["tokens"]:
            matched = True
            matched_term = tok[:-1]
        elif lang == "en" and tok.endswith("es") and len(tok) > 4 and tok[:-2] in lv["tokens"]:
            matched = True
            matched_term = tok[:-2]
        elif lang == "de" and len(tok) >= 6:
            # Recognise German food compounds containing a known >=4-char German food word
            if any(sub in tok for sub in ("milch", "weizen", "erdnuss", "haselnuss", "mandel", "soja", "mehl", "brot", "butter", "käse", "zucker", "salz", "schokolade", "kakao", "stärke", "nuss", "sahne", "hafer", "roggen", "gerste")):
                matched = True
        elif lang == "ko":
            for p in ko_particles:
                if tok.endswith(p) and len(tok) > len(p):
                    stem = tok[:-len(p)]
                    if stem in lv["tokens"] or stem in lv["exact_allergen"]:
                        matched = True
                        matched_term = stem
                        break
        elif lang == "ar":
            for pref in ar_prefixes:
                if tok.startswith(pref) and len(tok) - len(pref) >= 2:
                    stem = tok[len(pref):]
                    if stem in lv["tokens"] or stem in lv["exact_allergen"]:
                        matched = True
                        matched_term = stem
                        break
        elif lang == "tr":
            for suf in tr_suffixes:
                if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                    stem = tok[:-len(suf)]
                    if stem in lv["tokens"] or stem in lv["exact_allergen"]:
                        matched = True
                        matched_term = stem
                        break
        elif lang == "de" and len(tok) >= 6:
            # Compound check: known allergen/food word as prefix or suffix (>=4 chars)
            for term in lv["exact_allergen"]:
                if len(term) >= 4 and (tok.startswith(term) or tok.endswith(term)):
                    matched = True
                    matched_term = term
                    break
        elif lang == "bn" and tok.endswith("মুক্ত") and len(tok) > 4:
            stem = tok[:-4]
            if stem in lv["tokens"] or stem in lv["exact_allergen"]:
                matched = True
                matched_term = stem

        if matched:
            recognised.append(tok)
            if matched_term in lv["exact_allergen"] or tok in lv["exact_allergen"]:
                allergen_hits.append(tok)
            elif matched_term in lv["exact_harmless"] or tok in lv["exact_harmless"]:
                harmless_hits.append(tok)
        else:
            unrecognised.append(tok)

    # Also check if a single-character Korean allergen like "밀" is present inside stripped text
    if lang == "ko" and not recognised and stripped in lv["exact_allergen"]:
        recognised = [stripped]
        allergen_hits = [stripped]
        content_tokens = [stripped]
        unrecognised = []

    score = len(recognised) / len(content_tokens) if content_tokens else 0.0
    return score, recognised, content_tokens, allergen_hits, harmless_hits, is_exact


def assess_evidence(
    text: str,
    lang: str,
    *,
    source: str = "typed",
    ocr_confidence: Optional[float] = None,
    readability: Optional[float] = None,
    selected_language: Optional[str] = None,
    config: VerifyConfig = DEFAULT_VERIFY_CONFIG,
) -> VerificationEvidence:
    """
    Evaluate vocabulary-backed evidence for `text` under target language `lang`,
    plus scores across all 19 supported languages to detect language mismatch
    and unsupported languages.
    """
    norm = normalize_for_evidence(text)
    letter_count = count_letters_and_marks(norm)
    reasons: List[str] = []

    if not norm or letter_count == 0:
        return VerificationEvidence(
            recognition_score=0.0,
            reasons=["Text is empty or contains no readable letters."],
            letter_count=0,
        )

    unsupported = detect_unsupported_language(text)
    vocab = _load_vocabularies()

    # Compute per-language recognition scores across all 19 supported languages
    per_lang_scores: Dict[str, float] = {}
    per_lang_details: Dict[str, Tuple[float, List[str], List[str], List[str], List[str], bool]] = {}

    # Script gating so non-matching scripts get 0.0 fast
    has_latin = bool(re.search(r"[a-zA-Z\u00C0-\u024F]", norm))
    has_arabic = bool(re.search(r"[\u0600-\u06FF\u0750-\u077F]", norm))
    has_bengali = bool(re.search(r"[\u0980-\u09FF]", norm))
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", norm))
    has_thai = bool(re.search(r"[\u0E00-\u0E7F]", norm))
    has_hangul = bool(re.search(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]", norm))
    has_kana = bool(re.search(r"[\u3040-\u309F\u30A0-\u30FF]", norm))
    has_han = bool(re.search(r"[\u4E00-\u9FFF]", norm))
    has_cyrillic = bool(re.search(r"[\u0400-\u04FF]", norm))

    script_compat = {
        "en": has_latin, "fr": has_latin, "de": has_latin, "es": has_latin,
        "it": has_latin, "pt": has_latin, "tr": has_latin, "id": has_latin, "ms": has_latin,
        "ar": has_arabic, "ur": has_arabic,
        "bn": has_bengali, "hi": has_devanagari,
        "th": has_thai, "ko": has_hangul,
        "ja": has_kana or has_han,
        "zh-CN": has_han, "zh-TW": has_han,
        "ru": has_cyrillic,
    }

    for lcode in SUPPORTED_LANGUAGES:
        if not script_compat.get(lcode, False):
            per_lang_scores[lcode] = 0.0
            continue
        lv = vocab[lcode]
        if lcode in UNSPACED_LANGUAGES:
            det = _score_unspaced(norm, lcode, lv)
        else:
            det = _score_spaced(norm, lcode, lv)
        per_lang_scores[lcode] = round(det[0], 4)
        per_lang_details[lcode] = det

    # Determine best supported language
    best_lang = "unknown"
    best_score = 0.0
    for lcode, sc_val in per_lang_scores.items():
        if sc_val > best_score:
            best_score = sc_val
            best_lang = lcode

    # Evaluate target language
    if lang in per_lang_details:
        rec_score, rec_toks, content_toks, all_hits, harm_hits, is_exact = per_lang_details[lang]
    elif lang in SUPPORTED_LANGUAGE_SET:
        # Compatible script was False -> score is 0.0
        content_toks = extract_content_tokens(norm)
        rec_score, rec_toks, all_hits, harm_hits, is_exact = 0.0, [], [], [], False
    else:
        content_toks = extract_content_tokens(norm)
        rec_score, rec_toks, all_hits, harm_hits, is_exact = 0.0, [], [], [], False
        reasons.append(f"Language '{lang}' is not supported.")

    unrec_toks = [t for t in content_toks if t not in set(rec_toks)]

    if unsupported:
        reasons.append(f"{unsupported} is not supported yet.")

    if selected_language and selected_language != "auto":
        if selected_language not in SUPPORTED_LANGUAGE_SET:
            reasons.append(f"Selected language '{selected_language}' is not supported.")
        elif best_lang != "unknown" and best_lang != selected_language:
            if best_score - rec_score > config.lang_mismatch_margin:
                reasons.append(
                    f"Text does not look like {selected_language}; it looks like {best_lang}."
                )

    if rec_score < config.min_recognition_score:
        reasons.append(
            f"Low vocabulary recognition ({int(round(rec_score * 100))}% < {int(config.min_recognition_score * 100)}%)."
        )
    elif len(rec_toks) < config.min_recognised_tokens and not is_exact:
        reasons.append("Too few recognised food or label words to verify.")

    if source == "photo":
        if ocr_confidence is not None:
            conf_ok = (
                ocr_confidence >= config.ocr_min_conf
                or (rec_score >= config.ocr_high_recog_override and ocr_confidence >= config.ocr_low_conf_floor)
            )
            if not conf_ok:
                reasons.append(
                    f"Image recognition confidence too low ({int(round(ocr_confidence * 100))}%). Unreliable reading."
                )
        if readability is not None and readability < config.min_readability:
            reasons.append(
                f"Image readability too low ({readability:.1f} < {config.min_readability:.1f})."
            )

    return VerificationEvidence(
        recognition_score=round(rec_score, 4),
        recognised_tokens=rec_toks,
        content_tokens=content_toks,
        allergen_hits=all_hits,
        harmless_hits=harm_hits,
        unrecognised_tokens=unrec_toks,
        per_language_scores=per_lang_scores,
        reasons=reasons,
        is_single_exact_known=is_exact,
        unsupported_language=unsupported,
        letter_count=letter_count,
        best_language=best_lang,
        best_language_score=round(best_score, 4),
    )
