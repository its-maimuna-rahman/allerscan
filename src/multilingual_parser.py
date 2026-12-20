"""
AllerScan Multilingual Text Normalisation, Script Identification,
and Route A Glossary Matcher (v3 — Phase 5).

Implements:
  - Unicode NFKC normalisation, zero-width & Arabic diacritic/tatweel removal (B-M7, A-M13).
  - Native digit (Bengali, Devanagari, Arabic-Indic, Persian/Urdu, Thai, fullwidth)
    and punctuation mapping including CJK/Urdu sentence terminators (B-M4, A-M13).
  - Bengali E-prefix normalisation after colons & start-of-string (B-L6).
  - Dynamic header loading from statement_phrases.json (B-L5).
  - Decimal-comma protection before item splitting (A-M13).
  - Scoring-based language detector across all 19 languages + candidate list for Decision 10 (A-H3, B-H4, B-H6, B-M3).
  - Route A GlossaryMatcher backed by src/term_matcher.py (span masking, B-H5, B-M8, A-H4, OCR fuzzy).
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "translation"

# -----------------------------------------------------------------------------
# 1. Native Digit & Punctuation Translation Tables (B-M4, B-M7, A-M13)
# -----------------------------------------------------------------------------
DIGIT_MAP = str.maketrans({
    # Bengali (০-৯)
    '০': '0', '১': '1', '২': '2', '৩': '3', '৪': '4',
    '৫': '5', '৬': '6', '৭': '7', '৮': '8', '৯': '9',
    # Devanagari (०-९)
    '०': '0', '१': '1', '२': '2', '३': '3', '४': '4',
    '५': '5', '६': '6', '७': '7', '८': '8', '९': '9',
    # Arabic-Indic (٠-٩)
    '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
    '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
    # Eastern Arabic-Indic / Persian / Urdu (۰-۹)
    '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4',
    '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
    # Thai (๐-๙) — A-M13
    '๐': '0', '๑': '1', '๒': '2', '๓': '3', '๔': '4',
    '๕': '5', '๖': '6', '๗': '7', '๘': '8', '๙': '9',
})

PUNCT_MAP = str.maketrans({
    '।': '.',    # Bengali / Hindi danda
    '॥': '.',    # Double danda
    '。': '.',   # CJK ideographic full stop (B-M4)
    '｡': '.',    # Halfwidth ideographic full stop (B-M4)
    '۔': '.',    # Urdu full stop (B-M4)
    '．': '.',   # Fullwidth full stop (B-M4)
    '！': '!',   # Fullwidth exclamation (B-M4)
    '？': '?',   # Fullwidth question (B-M4)
    '،': ',',    # Arabic comma
    '؛': ';',    # Arabic semicolon
    '؟': '?',    # Arabic question mark
    '٫': '.',    # Arabic decimal separator (A-M13)
    '٪': '%',    # Arabic percent sign (A-M13)
    '％': '%',   # Fullwidth percent sign (A-M13)
    '，': ',',   # Fullwidth comma
    '、': ',',   # Ideographic comma
    '；': ';',   # Fullwidth semicolon
    '：': ':',   # Fullwidth colon
    '・': ',',   # Japanese middle dot separator
    '·': ',',    # Middle dot
    '（': '(',   # Fullwidth left bracket
    '）': ')',   # Fullwidth right bracket
    '【': '[',   # Fullwidth black lenticular bracket
    '】': ']',
    '「': '"',   # Japanese quote marks
    '」': '"',
})

ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\uFEFF\u202A-\u202E]")
# B-M7: Arabic harakat (U+064B..U+065F, U+0670) and tatweel/kashida (U+0640)
ARABIC_HARAKAT_TATWEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def normalize_multilingual_text(text: str) -> str:
    """
    Normalisation across all 19 languages:
      1. Unicode NFKC normalisation (folds fullwidth digits/ASCII, compatibility forms — A-M13).
      2. Strip zero-width, bidi controls, Arabic harakat and tatweel (B-M7).
      3. Map native digits (Bengali, Devanagari, Arabic-Indic, Urdu, Thai) to 0-9.
      4. Map native script punctuation (including CJK 。, Urdu ۔, Arabic ٫/٪) to ASCII separators.
      5. Normalise Bengali E-number prefix after start, space, punctuation, or colon (B-L6).
      6. Collapse extra horizontal whitespace.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = ZERO_WIDTH_RE.sub("", s)
    s = ARABIC_HARAKAT_TATWEEL_RE.sub("", s)
    s = s.translate(DIGIT_MAP)
    s = s.translate(PUNCT_MAP)
    # B-L6: accept :, ：, start-of-string, whitespace, or delimiter before Bengali ই + 3-4 digits
    s = re.sub(r"(?:^|(?<=[\s,;.:：(/]))[ই][\s\-]*(?=[0-9]{3,4})", "E", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s+", "\n", s)
    return s.strip()


# -----------------------------------------------------------------------------
# 2. Dynamic Header Stripping (B-L5 — loaded from statement_phrases.json)
# -----------------------------------------------------------------------------
_HEADER_RE_CACHE: Optional[re.Pattern] = None


def _get_header_regex() -> re.Pattern:
    """Build and cache header-stripping regex from statement_phrases.json `headers` arrays (B-L5)."""
    global _HEADER_RE_CACHE
    if _HEADER_RE_CACHE is not None:
        return _HEADER_RE_CACHE

    headers: Set[str] = {
        "ingredients", "ingredient", "ingrédients", "zutaten", "inhaltsstoffe",
        "ingredientes", "contenido", "ingredienti", "composition", "состав",
        "ингредиенты", "উপকরণ", "উপাদান", "सामग्री", "घटक", "اجزاء", "المكونات",
        "配料", "配料表", "原材料", "原材料名", "원재료", "원재료명",
        "ส่วนประกอบ", "ส่วนผสม", "komposisi", "ramuan", "içindekiler",
    }
    phrases_file = DATA_DIR / "statement_phrases.json"
    if phrases_file.exists():
        try:
            data = json.loads(phrases_file.read_text(encoding="utf-8"))
            for _lang, block in data.items():
                for h in block.get("headers", []):
                    clean_h = normalize_multilingual_text(h).rstrip(":.- ").strip()
                    if clean_h:
                        headers.add(clean_h)
        except Exception as exc:
            logger.warning("Failed to load headers from statement_phrases.json: %s", exc)

    escaped = [re.escape(h) for h in sorted(headers, key=len, reverse=True)]
    _HEADER_RE_CACHE = re.compile(
        r"^(?:" + "|".join(escaped) + r")\s*[:.\-]\s*",
        re.I,
    )
    return _HEADER_RE_CACHE


def strip_ingredient_header(text: str) -> str:
    """Strip a leading ingredient list header in any of the 19 supported languages (B-L5)."""
    if not text:
        return ""
    return _get_header_regex().sub("", text).strip()


# -----------------------------------------------------------------------------
# 3. Script Identification
# -----------------------------------------------------------------------------
SCRIPT_RANGES = {
    "bengali": re.compile(r"[\u0980-\u09FF]"),
    "devanagari": re.compile(r"[\u0900-\u097F]"),
    "arabic": re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]"),
    "thai": re.compile(r"[\u0E00-\u0E7F]"),
    "hangul": re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"),
    "japanese_kana": re.compile(r"[\u3040-\u309F\u30A0-\u30FF]"),
    "han": re.compile(r"[\u4E00-\u9FFF]"),
    "cyrillic": re.compile(r"[\u0400-\u04FF]"),
    "latin": re.compile(r"[a-zA-Z\u00C0-\u024F]"),
}


def detect_script(text: str) -> str:
    """Detect dominant writing script of a text segment."""
    counts = {script: len(pat.findall(text)) for script, pat in SCRIPT_RANGES.items()}
    # Japanese uses Kana + Han together: if any Kana is present alongside Han, classify as japanese_kana
    if counts["japanese_kana"] >= 1 and (counts["japanese_kana"] + counts["han"]) >= counts["latin"]:
        return "japanese_kana"
    top_script, top_count = max(counts.items(), key=lambda x: x[1])
    if top_count == 0:
        return "unknown"
    return top_script


# -----------------------------------------------------------------------------
# 4. Scoring-Based Language Identification (9.1: A-H3, B-H4, B-H6, B-M3)
# -----------------------------------------------------------------------------
# Distinctive Urdu letters (includes Urdu kaf ک U+06A9, Urdu ya ی U+06CC, plus ٹڈڑںےہھپچژگ)
URDU_LETTERS = re.compile(r"[ٹڈڑںےہھپچژگک]")
# Urdu words that may appear using only standard Arabic letters (all 11+ audit Urdu words)
URDU_EXCLUSIVE_WORDS = {
    "دودھ", "گندم", "مونگ", "پھلی", "انڈا", "انڈے", "بادام", "کاجو", "تل", "جو",
    "رائی", "سرسوں", "مکھن", "ملائی", "لسی", "دہی", "گھی", "چاول", "مکئی", "چنا",
    "بیسن", "مسور", "مٹر", "نمک", "چینی", "اجزاء", "نہیں", "بغیر", "سوجی", "میدہ",
    "آٹا", "سویا", "مچھلی", "اخروٹ", "پستہ", "شہد", "ادرک", "زیرہ", "ہلدی",
    "دھنیا", "سونف", "کوکو", "ناریل", "جئی", "جھینگا", "پانی", "سرکہ", "خمیر",
    "پاک", "شامل", "ہو", "سکتا", "سکتی", "سکتے", "موجود", "فندق",
}
ARABIC_EXCLUSIVE_WORDS = {
    "حليب", "الحليب", "المكونات", "مكونات", "قمح", "القمح", "فول", "سوداني", "السوداني",
    "سمسم", "السمسم", "صويا", "الصويا", "بيض", "البيض", "لوز", "اللوز", "جوز", "الجوز",
    "شعير", "شوفان", "خردل", "كرفس", "سكر", "ملح", "ماء", "زبدة", "جبن", "يحتوي",
    "خالي", "بدون", "قد", "آثار", "طحينة", "فستق", "بندق", "كاجو", "سمك", "روبيان",
    "جمبري", "قشطة", "مصل", "لبن", "دقيق", "ذرة", "أرز", "ارز", "حمص", "عدس",
    "بازلاء", "كاكاو", "شوكولاتة", "مكسرات", "المكسرات", "خل", "خميرة",
}

# Strictly disjoint Simplified vs Traditional Han characters (verified empty intersection)
ZH_SIMP_ONLY = set(
    "麦鸡盐酱坚虾鱼贝荞亚氢钠调类浆鹰龙鳕枪鱿蛎麸质淀琼苏枣萝兰产制过资鲜优葱饼壳软体动标签无单双个国经种发业处线设备厂进还这为与对开关点红绿蓝马铃苹柠樱凤莲芦笋谷"
)
ZH_TRAD_ONLY = set(
    "麥麵雞鹽醬堅蝦魚貝蕎亞氫鈉調類漿鷹龍鱈槍魷蠣麩質澱瓊蘇棗蘿蘭產製過資鮮優蔥餅殼軟體動標籤無單雙個國經種發業處線設備廠進還這為與對開關點紅綠藍馬鈴蘋檸櫻鳳蓮蘆筍穀"
)
assert not (ZH_SIMP_ONLY & ZH_TRAD_ONLY), "ZH_SIMP_ONLY and ZH_TRAD_ONLY must be disjoint"

# Japanese kanji-only packaging indicators (distinguish kanji-dominant Japanese from Chinese)
JA_KANJI_CUES = (
    "原材料名", "原材料", "特定原材料", "鶏卵", "乳成分", "食塩", "植物油脂",
    "魚介", "香辛料", "酸味料", "増粘剤", "膨張剤", "酸化防止剤", "甘味料",
    "落花生", "小麦粉", "醤油", "牛乳", "砂糖",
)

# Strictly disjoint Latin language cue sets (NO shared words between ms and id!)
LATIN_CUES: Dict[str, Set[str]] = {
    "en": {
        "ingredients", "contains", "may", "contain", "traces", "wheat", "flour", "milk",
        "sugar", "salt", "water", "butter", "egg", "eggs", "peanut", "peanuts", "soy",
        "soybean", "almond", "almonds", "walnut", "hazelnut", "cashew", "sesame", "mustard",
        "celery", "barley", "oats", "rye", "corn", "rice", "coconut", "cocoa", "cheese",
        "cream", "whey", "yeast", "vinegar", "honey", "oil", "free", "from", "without",
        "manufactured", "facility", "processed", "shared", "equipment", "tree", "nuts",
        "shellfish", "shrimp", "fish", "starch", "spices", "natural", "flavor", "flavour",
    },
    "fr": {
        "ingrédients", "ingredients", "composition", "contient", "peut", "contenir",
        "traces", "lait", "blé", "farine", "sucre", "sel", "eau", "beurre", "oeuf", "oeufs",
        "œuf", "œufs", "arachide", "arachides", "cacahuète", "cacahuètes", "soja", "amande",
        "amandes", "noisette", "noisettes", "noix", "cajou", "pistache", "sésame", "moutarde",
        "céleri", "orge", "avoine", "seigle", "maïs", "riz", "coco", "cacao", "fromage",
        "crème", "crème", "lactosérum", "levure", "vinaigre", "miel", "huile", "sans",
        "pain", "pâtes", "baguette", "gâteau", "biscuit", "graines", "poissons", "crustacés",
        "mollusques", "chocolat", "sel", "de", "du", "des", "aux", "avec", "ou", "et",
    },
    "de": {
        "zutaten", "inhaltsstoffe", "enthält", "enthalten", "kann", "spuren", "von",
        "milch", "vollmilch", "magermilch", "weizen", "weizenmehl", "zucker", "salz",
        "speisesalz", "wasser", "butter", "ei", "eier", "eiern", "eigelb", "eiweiß",
        "erdnuss", "erdnüsse", "erdnüssen", "soja", "sojabohne", "mandel", "mandeln",
        "haselnuss", "haselnüsse", "haselnüssen", "walnuss", "walnüsse", "nüsse", "nüssen",
        "schalenfrüchte", "sesam", "senf", "sellerie", "gerste", "hafer", "roggen", "mais",
        "reis", "kokos", "kakao", "käse", "sahne", "molke", "hefe", "essig", "honig",
        "öl", "ohne", "frei", "brot", "mehl", "nudeln", "kuchen", "brötchen", "fisch",
        "krebstiere", "weichtiere", "schokolade", "stärke", "gewürze", "und", "mit", "aus",
    },
    "es": {
        "ingredientes", "contenido", "contiene", "puede", "contener", "trazas", "leche",
        "trigo", "harina", "azúcar", "azucar", "sal", "agua", "mantequilla", "huevo",
        "huevos", "cacahuete", "cacahuetes", "maní", "mani", "soja", "soya", "almendra",
        "almendras", "avellana", "avellanas", "nuez", "nueces", "anacardo", "pistacho",
        "sésamo", "ajonjolí", "mostaza", "apio", "cebada", "avena", "centeno", "maíz",
        "arroz", "coco", "cacao", "queso", "nata", "suero", "levadura", "vinagre", "miel",
        "aceite", "sin", "libre", "pan", "galleta", "pastel", "pescado", "crustáceos",
        "moluscos", "mariscos", "frutos", "secos", "chocolate", "almidón", "especias", "con", "y",
    },
    "it": {
        "ingredienti", "contiene", "può", "contenere", "tracce", "latte", "grano",
        "frumento", "farina", "zucchero", "sale", "acqua", "burro", "uovo", "uova",
        "arachidi", "arachide", "soia", "mandorla", "mandorle", "nocciola", "nocciole",
        "noce", "noci", "anacardi", "pistacchio", "sesamo", "senape", "sedano", "orzo",
        "avena", "segale", "mais", "riso", "cocco", "cacao", "formaggio", "panna", "siero",
        "lievito", "aceto", "miele", "olio", "senza", "pane", "biscotto", "torta", "pesce",
        "crostacei", "molluschi", "frutta", "guscio", "cioccolato", "amido", "spezie", "di", "con", "e",
    },
    "pt": {
        "ingredientes", "contém", "contem", "pode", "conter", "traços", "tracos", "vestígios",
        "leite", "trigo", "farinha", "açúcar", "acucar", "sal", "água", "agua", "manteiga",
        "ovo", "ovos", "amendoim", "soja", "amêndoa", "amêndoas", "avelã", "avelãs", "noz",
        "nozes", "caju", "castanha", "pistache", "gergelim", "sésamo", "mostarda", "aipo",
        "cevada", "aveia", "centeio", "milho", "arroz", "coco", "cacau", "queijo", "nata",
        "soro", "fermento", "vinagre", "mel", "óleo", "azeite", "sem", "livre", "pão", "pao",
        "massa", "bolo", "biscoito", "peixe", "crustáceos", "moluscos", "mariscos", "chocolate",
        "amido", "especiarias", "com", "ou", "não", "nao",
    },
    "tr": {
        "içindekiler", "icindekiler", "içerir", "içerebilir", "iz", "miktarda", "süt", "sütü",
        "sütlü", "sütsüz", "buğday", "unu", "şeker", "seker", "tuz", "su", "tereyağı",
        "yumurta", "fıstık", "fıstıklı", "yer", "fıstığı", "soya", "badem", "fındık", "ceviz",
        "kaju", "antep", "susam", "tahin", "hardal", "kereviz", "arpa", "yulaf", "çavdar",
        "mısır", "pirinç", "hindistan", "cevizi", "kakao", "çikolata", "peynir", "krema",
        "yoğurt", "maya", "sirke", "bal", "yağ", "yağı", "bitkisel", "balık", "karides",
        "yengeç", "midye", "kalamar", "nişasta", "baharatlar", "alerjen", "içermez", "yoktur",
        "glutensiz", "nohut", "mercimek", "bezelye", "ve", "ile",
    },
    # Strictly DISJOINT Indonesian vs Malay cues (B-H4)
    "id": {
        "komposisi", "mengandung", "jejak", "kedelai", "wijen", "mede", "mete", "kenari",
        "terigu", "seledri", "jahe", "cumi", "kepiting", "tahu", "tempe", "ragi", "cokelat",
        "selai", "kue", "sapi", "perisa", "natrium", "pengatur", "keasaman", "pati", "tapioka",
        "asam", "sitrat", "nabati", "sawit", "pasir", "merica", "kunyit", "jintan", "cengkeh",
        "pala", "ketumbar", "kemangi", "rempah", "alami", "fasilitas", "diproduksi",
        "memproses", "lini", "produksi", "dapat", "tidak", "bebas", "tanpa", "bahan",
        "jelai", "seledri", "gula", "garam",
    },
    "ms": {
        "ramuan", "mengandungi", "kemungkinan", "kilang", "bijan", "gajus", "badam", "barli",
        "yis", "saderi", "halia", "sotong", "tauhu", "kekacang", "asid", "koko", "coklat",
        "mentega", "lembu", "kesan", "talian", "peralatan", "daripada", "diperbuat", "serbuk",
        "pudina", "selasih", "semula", "jadi", "kanji", "ubi", "penaik", "pengawal",
        "cengkih", "pelaga", "sayuran", "tiada", "ketam", "kepah", "lala", "udang",
    },
}

# Remove any overlap between id and ms cue sets defensively
_ID_MS_OVERLAP = LATIN_CUES["id"] & LATIN_CUES["ms"]
if _ID_MS_OVERLAP:
    LATIN_CUES["id"] -= _ID_MS_OVERLAP
    LATIN_CUES["ms"] -= _ID_MS_OVERLAP

# Strong exclusive markers per Latin language (higher weight)
LATIN_STRONG_EXCLUSIVE: Dict[str, Set[str]] = {
    "en": {"ingredients", "contains", "wheat", "peanut", "peanuts", "milk", "eggs", "soybean", "almond", "shellfish", "may"},
    "fr": {"ingrédients", "lait", "blé", "arachide", "arachides", "noisette", "noisettes", "moutarde", "beurre", "farine", "oeufs", "œufs", "peut", "contenir"},
    "de": {"zutaten", "inhaltsstoffe", "milch", "weizen", "weizenmehl", "erdnuss", "erdnüsse", "erdnüssen", "haselnuss", "enthält", "spuren", "kann", "brot", "mehl", "käse", "sahne", "zucker"},
    "es": {"ingredientes", "leche", "trigo", "cacahuete", "cacahuetes", "azúcar", "harina", "huevo", "huevos", "mantequilla", "puede", "contener", "trazas", "queso", "pescado"},
    "it": {"ingredienti", "latte", "frumento", "arachidi", "zucchero", "uovo", "uova", "burro", "può", "contenere", "tracce", "formaggio", "mandorle", "nocciole", "senza"},
    "pt": {"amendoim", "leite", "açúcar", "farinha", "manteiga", "contém", "traços", "vestígios", "pão", "queijo", "gergelim", "avelã", "amêndoa", "biscoito"},
    "tr": {"içindekiler", "süt", "sütü", "sütlü", "sütsüz", "buğday", "fıstık", "fıstıklı", "fındık", "yumurta", "peynir", "susam", "şeker", "içerir", "içerebilir", "alerjen", "hardal", "tereyağı"},
    "id": {"komposisi", "mengandung", "kedelai", "wijen", "terigu", "mede", "mete", "kenari", "seledri", "cokelat", "selai", "jejak", "tahu", "tempe", "ragi", "kepiting", "cumi", "sapi"},
    "ms": {"ramuan", "mengandungi", "bijan", "gajus", "badam", "barli", "yis", "saderi", "halia", "sotong", "tauhu", "kekacang", "asid", "koko", "coklat", "mentega", "lembu", "kemungkinan", "kilang"},
}


def detect_language_candidates(text: str, default_lang: Optional[str] = None) -> List[Tuple[str, float]]:
    """
    Return ranked candidate language codes [(lang, confidence), ...] for `text`.
    When auto-detection is ambiguous (e.g. shared Malay/Indonesian words, ambiguous
    pure Han, or closely tied Latin), returns up to 3 top candidates for Decision 10 union.
    """
    try:
        from .verification_evidence import (
            assess_evidence,
            count_letters_and_marks,
            detect_unsupported_language,
        )
    except ImportError:
        from verification_evidence import (
            assess_evidence,
            count_letters_and_marks,
            detect_unsupported_language,
        )

    clean = normalize_multilingual_text(text)
    if not clean:
        return [(default_lang or "unknown", 0.0)]

    if detect_unsupported_language(clean):
        return [("unknown", 0.0)]

    letter_count = count_letters_and_marks(clean)
    script = detect_script(clean)
    if script == "unknown":
        return [("unknown", 0.0)]

    # Allow 1-2 char exact known non-Latin allergen terms (e.g. 卵, 乳, 밀, 蛋, 奶)
    if letter_count < 3:
        if script == "latin":
            # Allow known 2-3 char Turkish/German/etc. like 'ei' only if exact known? No, short Latin junk like 'ab' must be unknown.
            return [("unknown", 0.0)]
        probe_langs = {
            "bengali": ["bn"],
            "devanagari": ["hi"],
            "arabic": ["ur", "ar"],
            "thai": ["th"],
            "hangul": ["ko"],
            "japanese_kana": ["ja"],
            "han": ["ja", "zh-CN", "zh-TW"],
            "cyrillic": ["ru"],
        }.get(script, [])
        matches = []
        for pl in probe_langs:
            ev = assess_evidence(clean, pl)
            if ev.is_single_exact_known:
                matches.append((pl, 0.90))
        if matches:
            return matches
        return [("unknown", 0.0)]

    if script == "bengali":
        return [("bn", 0.98)]
    if script == "devanagari":
        return [("hi", 0.96)]
    if script == "thai":
        return [("th", 0.99)]
    if script == "hangul":
        return [("ko", 0.99)]
    if script == "japanese_kana":
        return [("ja", 0.99)]

    if script == "han":
        # Distinguish Japanese kanji-dominant, zh-CN, and zh-TW
        ja_hits = sum(1 for cue in JA_KANJI_CUES if cue in clean)
        has_ja_egg = "卵" in clean and "蛋" not in clean
        simp_hits = sum(1 for ch in clean if ch in ZH_SIMP_ONLY)
        trad_hits = sum(1 for ch in clean if ch in ZH_TRAD_ONLY)

        if ja_hits >= 2 or (ja_hits >= 1 and (has_ja_egg or "原材料" in clean or "特定原材料" in clean)):
            if trad_hits == 0 and simp_hits <= 1:
                return [("ja", 0.94)]
        if trad_hits > simp_hits and trad_hits >= 1:
            return [("zh-TW", 0.95)]
        if simp_hits > trad_hits and simp_hits >= 1:
            return [("zh-CN", 0.95)]
        if has_ja_egg or ja_hits >= 1:
            # Ambiguous Han leaning Japanese — include Chinese fallbacks for Decision 10 union
            return [("ja", 0.85), ("zh-CN", 0.80), ("zh-TW", 0.80)]
        # Genuinely ambiguous pure Han (e.g. '牛奶, 花生' or '配料: 牛奶')
        ev_cn = assess_evidence(clean, "zh-CN").recognition_score
        ev_tw = assess_evidence(clean, "zh-TW").recognition_score
        ev_ja = assess_evidence(clean, "ja").recognition_score
        ranked = sorted([("zh-CN", ev_cn), ("zh-TW", ev_tw), ("ja", ev_ja)], key=lambda x: -x[1])
        top_sc = ranked[0][1]
        if top_sc <= 0.0:
            return [("unknown", 0.0)]
        cands = [(l, round(min(0.92, 0.65 + 0.25 * sc), 2)) for l, sc in ranked if sc >= top_sc - 0.10]
        return cands

    if script == "cyrillic":
        ev_ru = assess_evidence(clean, "ru")
        if ev_ru.recognition_score >= 0.35 or ev_ru.is_single_exact_known:
            return [("ru", round(min(0.96, 0.60 + 0.36 * ev_ru.recognition_score), 2))]
        return [("unknown", 0.0)]

    if script == "arabic":
        # Check Urdu distinctive letters first
        if URDU_LETTERS.search(clean):
            return [("ur", 0.95)]
        words = set(re.findall(r"[\u0600-\u06FF]+", clean))
        ur_cue = len(words & URDU_EXCLUSIVE_WORDS)
        ar_cue = len(words & ARABIC_EXCLUSIVE_WORDS)
        ev_ur = assess_evidence(clean, "ur").recognition_score
        ev_ar = assess_evidence(clean, "ar").recognition_score

        ur_total = ur_cue * 0.45 + ev_ur
        ar_total = ar_cue * 0.45 + ev_ar

        if ur_total == 0.0 and ar_total == 0.0:
            return [("unknown", 0.0)]
        if ur_total > ar_total + 0.05:
            return [("ur", round(min(0.95, 0.72 + 0.20 * min(1.0, ur_total)), 2))]
        if ar_total > ur_total + 0.05:
            return [("ar", round(min(0.95, 0.72 + 0.20 * min(1.0, ar_total)), 2))]
        # Tied / ambiguous Arabic vs Urdu -> return both for Decision 10 union
        if ur_total >= ar_total:
            return [("ur", 0.80), ("ar", 0.78)]
        return [("ar", 0.80), ("ur", 0.78)]

    if script == "latin":
        low = clean.lower()
        tokens = re.findall(r"[a-zA-Z\u00C0-\u024F]+", low)
        tok_set = set(tokens)
        n_tok = max(1, len(tokens))

        # Get vocabulary recognition across all Latin languages
        ev = assess_evidence(clean, "en")
        latin_langs = ("en", "fr", "de", "es", "it", "pt", "tr", "id", "ms")

        scores: Dict[str, float] = {}
        for lg in latin_langs:
            vocab_sc = ev.per_language_scores.get(lg, 0.0)
            cue_hits = sum(1 for t in tokens if t in LATIN_CUES[lg])
            strong_hits = sum(1 for t in tokens if t in LATIN_STRONG_EXCLUSIVE[lg])
            cue_ratio = cue_hits / n_tok
            strong_ratio = strong_hits / n_tok

            diac_bonus = 0.0
            if lg == "tr" and (any(c in low for c in "ğış") or "İ" in clean):
                diac_bonus = 0.75
            elif lg == "de":
                if "ß" in low:
                    diac_bonus = 0.75
                elif any(c in low for c in "äöü"):
                    # Only boost German for ä/ö/ü if Turkish isn't strongly indicated
                    if not (any(c in low for c in "ğış") or "İ" in clean or (tok_set & LATIN_STRONG_EXCLUSIVE["tr"])):
                        diac_bonus = 0.40
            elif lg == "es" and ("ñ" in low or "¿" in clean or "¡" in clean):
                diac_bonus = 0.75
            elif lg == "pt" and ("ã" in low or "õ" in low):
                diac_bonus = 0.75
            elif lg == "fr":
                if any(c in low for c in "œæ"):
                    diac_bonus = 0.70
                elif any(c in low for c in "éèêàçîôû") and (tok_set & LATIN_CUES["fr"]):
                    diac_bonus = 0.25
            elif lg == "it" and any(c in low for c in "àèéìòù") and (tok_set & LATIN_CUES["it"]):
                diac_bonus = 0.20

            # Also check Turkish inflected/privative stems like sütlü, sütsüz, fıstıklı, glutensiz
            if lg == "tr":
                if any(t.startswith(("süt", "fıstık", "fındık", "buğday", "yumurta", "peynir", "susam", "yoğurt", "içindek")) for t in tokens):
                    diac_bonus = max(diac_bonus, 0.65)
                if any(t.endswith(("sız", "siz", "suz", "süz", "lı", "li", "lu", "lü")) and len(t) >= 5 for t in tokens):
                    diac_bonus += 0.20

            # German compound indicator (long word containing milch/weizen/nuss/soja/mehl/brot/butter/käse)
            if lg == "de":
                if any(len(t) >= 8 and any(sub in t for sub in ("milch", "weizen", "nuss", "soja", "mehl", "brot", "butter", "schokolad", "kuchen")) for t in tokens):
                    diac_bonus = max(diac_bonus, 0.55)

            # Portuguese indicator for 'ç' + 'õ'/'ã' or 'contém'
            if lg == "pt" and ("contém" in tok_set or "açúcar" in tok_set or "pão" in tok_set or "amendoim" in tok_set):
                diac_bonus = max(diac_bonus, 0.55)

            # Combined score
            scores[lg] = vocab_sc * 0.55 + cue_ratio * 0.45 + strong_ratio * 0.65 + diac_bonus

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        best_lang, best_score = ranked[0]

        # Must have real vocabulary or strong cue evidence (never guess on gibberish/Lorem Ipsum!)
        best_vocab = ev.per_language_scores.get(best_lang, 0.0)
        best_cues = sum(1 for t in tokens if t in LATIN_CUES[best_lang])
        if best_score < 0.35 or (best_vocab < 0.35 and best_cues == 0):
            return [("unknown", 0.0)]

        # Normalize top score to confidence in [0.55, 0.96]
        def _to_conf(sc: float) -> float:
            return round(min(0.96, 0.55 + 0.41 * min(1.0, sc)), 2)

        # Return up to 2 close candidates if within 0.08 (e.g. shared ms/id)
        out: List[Tuple[str, float]] = [(best_lang, _to_conf(best_score))]
        for lg, sc in ranked[1:3]:
            if best_score - sc <= 0.08 and sc >= 0.35:
                out.append((lg, _to_conf(sc)))
        return out

    return [("unknown", 0.0)]


def detect_language(text: str, default_lang: Optional[str] = None) -> Tuple[str, float]:
    """
    Script-first, vocabulary-backed language identification across all 19 languages.
    Never falls back to English 0.80 on unrecognised gibberish.
    Returns: (iso_lang_code, confidence)
    """
    cands = detect_language_candidates(text, default_lang=default_lang)
    return cands[0] if cands else (default_lang or "unknown", 0.0)


# -----------------------------------------------------------------------------
# 5. Item Splitting (Preserving Sub-Ingredient Brackets & Decimal Commas A-M13)
# -----------------------------------------------------------------------------
def split_ingredient_items(text: str, lang: str = "en") -> List[str]:
    """
    Split ingredient lists into items on commas, semicolons, bullets, and newlines,
    while keeping sub-ingredient lists in brackets AND decimal commas (e.g. 12,5%) intact.
    """
    norm = normalize_multilingual_text(text)
    if not norm:
        return []

    # B-L5: dynamic header stripping from statement_phrases.json
    norm = strip_ingredient_header(norm)

    items: List[str] = []
    buf: List[str] = []
    depth = 0
    n = len(norm)

    for i, ch in enumerate(norm):
        if ch in "([{\u3010":
            depth += 1
            buf.append(ch)
        elif ch in ")]}\u3011":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            # A-M13: Protect European decimal commas like 12,5% or 1,25g
            is_decimal_comma = (i > 0 and norm[i - 1].isdigit() and i + 1 < n and norm[i + 1].isdigit())
            if is_decimal_comma:
                buf.append(ch)
            else:
                item_text = "".join(buf).strip()
                if item_text:
                    items.append(item_text)
                buf = []
        elif ch in (";", "\n", "\u2022", "•", "।", "॥") and depth == 0:
            item_text = "".join(buf).strip()
            if item_text:
                items.append(item_text)
            buf = []
        elif ch == "." and depth == 0:
            is_decimal = (i > 0 and norm[i - 1].isdigit() and i + 1 < n and norm[i + 1].isdigit())
            if not is_decimal:
                item_text = "".join(buf).strip()
                if item_text:
                    items.append(item_text)
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)

    if buf:
        item_text = "".join(buf).strip()
        if item_text:
            items.append(item_text)

    if len(items) <= 1 and lang in ("th", "zh-CN", "zh-TW", "ja"):
        raw = items[0] if items else norm
        sub = re.split(r"[,;、，・\s]+", raw)
        clean_sub = [s.strip() for s in sub if s.strip()]
        if len(clean_sub) > 1:
            return clean_sub

    return items


# -----------------------------------------------------------------------------
# 6. Route A Multilingual Glossary Matcher (backed by src/term_matcher.py)
# -----------------------------------------------------------------------------
@dataclass
class GlossaryHit:
    canonical_key: str
    matched_term: str
    language: str
    kind: str  # 'direct', 'trace', 'negated'
    confidence: str  # 'high', 'medium', 'low'
    reviewed: bool
    source: str
    item_text: str
    uncertain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "matched_term": self.matched_term,
            "language": self.language,
            "kind": self.kind,
            "confidence": self.confidence,
            "reviewed": self.reviewed,
            "source": self.source,
            "item_text": self.item_text,
            "uncertain": self.uncertain,
        }


class GlossaryMatcher:
    """
    Route A: Multilingual glossary matcher backed by unified span-masking
    `term_matcher.py` across all 19 supported languages.
    """

    def __init__(self):
        self.glossary_by_lang: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        self.statements_by_lang: Dict[str, Dict[str, List[str]]] = {}
        self._load_data()

    def _load_data(self):
        glossary_file = DATA_DIR / "multilingual_glossary.json"
        phrases_file = DATA_DIR / "statement_phrases.json"

        if not glossary_file.exists() or not phrases_file.exists():
            logger.warning("Glossary data missing at %s. Attempting rebuild...", glossary_file)
            try:
                from tools.build_multilingual_glossary import build_multilingual_glossary
                build_multilingual_glossary()
            except Exception as exc:
                logger.error("Failed to build glossary: %s", exc)

        if glossary_file.exists():
            with open(glossary_file, "r", encoding="utf-8") as f:
                records = json.load(f)
            for r in records:
                l = r.get("language")
                norm = r.get("normalized")
                raw_term = r.get("term") or ""
                if l and norm:
                    self.glossary_by_lang[l][norm] = r
                    # C-C5: also index via normalize_multilingual_text so terms with '・' / harakat match themselves
                    norm2 = normalize_multilingual_text(raw_term).lower()
                    if norm2 and norm2 not in self.glossary_by_lang[l]:
                        self.glossary_by_lang[l][norm2] = r

        if phrases_file.exists():
            with open(phrases_file, "r", encoding="utf-8") as f:
                self.statements_by_lang = json.load(f)

    def _match_clause_terms(
        self,
        clause_text: str,
        lang: str,
        kind: str,
        original_item: str,
        negated_targets: Optional[Set[str]] = None,
        *,
        ocr_mode: bool = False,
    ) -> List[GlossaryHit]:
        """Match glossary terms inside a single pre-classified clause using unified span masking."""
        try:
            from .clause_logic import MULTIWORD_HYPHEN_FREE_RE, NON_ALLERGEN_NEGATED_TARGETS
            from .term_matcher import get_term_index
        except ImportError:
            from clause_logic import MULTIWORD_HYPHEN_FREE_RE, NON_ALLERGEN_NEGATED_TARGETS
            from term_matcher import get_term_index

        norm = normalize_multilingual_text(clause_text).lower()
        if not norm:
            return []

        # Strip inline English X-free (e.g. 'peanut-free cookies') without affecting other ingredients
        if lang == "en" and kind != "negated":
            def _strip_en_free(m: re.Match) -> str:
                words = re.findall(r"[a-z]+", m.group(1))
                if words and (words[-1] in NON_ALLERGEN_NEGATED_TARGETS or words[-1] == "gluten"):
                    return m.group(0)
                return " "
            norm = MULTIWORD_HYPHEN_FREE_RE.sub(_strip_en_free, norm).strip()
            if not norm:
                return []

        lang_dict = self.glossary_by_lang.get(lang, {})
        if not lang_dict:
            return []

        # 1. Exact match on whole clause
        if norm in lang_dict:
            entry = lang_dict[norm]
            can_key = entry.get("canonical_key")
            if can_key and can_key != "ingredient_not_allergen":
                # Turkish bare fıstık still needs dual peanut+pistachio uncertain
                if lang == "tr" and norm in ("fıstık", "fistik"):
                    pass
                else:
                    eff_kind = kind
                    if kind == "negated" and negated_targets is not None and can_key not in negated_targets:
                        eff_kind = "direct"
                    return [GlossaryHit(
                        canonical_key=can_key,
                        matched_term=entry.get("term", norm),
                        language=lang,
                        kind=eff_kind,
                        confidence=entry.get("confidence", "high"),
                        reviewed=entry.get("reviewed", False),
                        source=entry.get("source", "glossary"),
                        item_text=original_item,
                    )]

        # 2. Unified span-masking matcher (allergen + harmless + plant milks + morphology + OCR fuzzy)
        index = get_term_index(lang, lang_dict)
        spans = index.match_spans(norm, ocr_mode=ocr_mode)

        hits: List[GlossaryHit] = []
        seen_keys: Set[Tuple[str, str]] = set()
        for sp in spans:
            if sp.is_harmless or not sp.canonical_key or sp.canonical_key == "ingredient_not_allergen":
                continue
            can_key = sp.canonical_key
            eff_kind = "negated" if sp.negated else kind
            if eff_kind == "negated" and negated_targets is not None and can_key not in negated_targets:
                eff_kind = "direct"
            dedup_k = (can_key, eff_kind)
            if dedup_k in seen_keys:
                continue
            seen_keys.add(dedup_k)
            entry = sp.entry or {}
            hits.append(GlossaryHit(
                canonical_key=can_key,
                matched_term=entry.get("term") or sp.term,
                language=lang,
                kind=eff_kind,
                confidence="low" if sp.uncertain else entry.get("confidence", "high"),
                reviewed=bool(entry.get("reviewed", False)),
                source=entry.get("source", "glossary"),
                item_text=original_item,
                uncertain=sp.uncertain,
            ))
        return hits

    def match_item(self, item_text: str, lang: str, *, ocr_mode: bool = False) -> List[GlossaryHit]:
        """
        Match a single ingredient item text against the glossary in language `lang`
        using clause-scoped negation/trace classification (Phase 2).
        Never self-negates an exact allergen entry in the glossary (C-C5).
        """
        try:
            from .clause_logic import segment_clauses
        except ImportError:
            from clause_logic import segment_clauses

        norm = normalize_multilingual_text(item_text).lower()
        if not norm:
            return []

        lang_dict = self.glossary_by_lang.get(lang, {})

        # C-C5 invariant: if the whole item is an exact allergen entry in the glossary, match directly
        if norm in lang_dict and not (lang == "tr" and norm in ("fıstık", "fistik")):
            entry = lang_dict[norm]
            can_key = entry.get("canonical_key")
            if can_key and can_key != "ingredient_not_allergen":
                return [GlossaryHit(
                    canonical_key=can_key,
                    matched_term=entry.get("term", norm),
                    language=lang,
                    kind="direct",
                    confidence=entry.get("confidence", "high"),
                    reviewed=entry.get("reviewed", False),
                    source=entry.get("source", "glossary"),
                    item_text=item_text,
                )]

        clauses = segment_clauses(norm, lang=lang)
        if not clauses:
            return []

        hits: List[GlossaryHit] = []
        suppress_by_span: Dict[Tuple[int, int], Set[str]] = {}
        for cl in clauses:
            if cl.kind == "negated" and cl.negated_targets:
                suppress_by_span.setdefault(cl.span, set()).update(cl.negated_targets)

        for cl in clauses:
            if cl.kind == "negated" and cl.negated_targets:
                cl_hits = self._match_clause_terms(
                    cl.text, lang, "negated", item_text,
                    negated_targets=cl.negated_targets, ocr_mode=ocr_mode,
                )
                hits.extend(h for h in cl_hits if h.kind == "negated")
                continue
            suppressed = suppress_by_span.get(cl.span, set())
            cl_hits = self._match_clause_terms(cl.text, lang, cl.kind, item_text, ocr_mode=ocr_mode)
            for h in cl_hits:
                if h.canonical_key in suppressed:
                    continue
                hits.append(h)

        return hits

    def match_full_text(
        self,
        text: str,
        lang: Optional[str] = None,
        *,
        ocr_mode: bool = False,
    ) -> Tuple[List[GlossaryHit], str]:
        """
        Match whole ingredient list text using clause-scoped negation/trace engine.
        Automatically detects language if not specified.
        Returns: (hits, detected_language)
        """
        try:
            from .clause_logic import segment_clauses
        except ImportError:
            from clause_logic import segment_clauses

        if not lang or lang == "auto":
            lang, _ = detect_language(text)

        norm = normalize_multilingual_text(text)
        if not norm:
            return [], lang

        # B-L5: Dynamic header stripping loaded from statement_phrases.json
        body = strip_ingredient_header(norm)

        # C-C5: If the whole body is an exact allergen entry, return it directly
        lang_dict = self.glossary_by_lang.get(lang, {})
        low_body = body.lower().strip()
        if low_body in lang_dict and not (lang == "tr" and low_body in ("fıstık", "fistik")):
            entry = lang_dict[low_body]
            can_key = entry.get("canonical_key")
            if can_key and can_key != "ingredient_not_allergen":
                return [GlossaryHit(
                    canonical_key=can_key,
                    matched_term=entry.get("term", low_body),
                    language=lang,
                    kind="direct",
                    confidence=entry.get("confidence", "high"),
                    reviewed=entry.get("reviewed", False),
                    source=entry.get("source", "glossary"),
                    item_text=body,
                )], lang

        clauses = segment_clauses(body, lang=lang)
        all_hits: List[GlossaryHit] = []
        suppress_by_span: Dict[Tuple[int, int], Set[str]] = {}
        for cl in clauses:
            if cl.kind == "negated" and cl.negated_targets:
                suppress_by_span.setdefault(cl.span, set()).update(cl.negated_targets)

        for cl in clauses:
            if cl.kind == "negated" and cl.negated_targets:
                cl_hits = self._match_clause_terms(
                    cl.text, lang, "negated", cl.text,
                    negated_targets=cl.negated_targets, ocr_mode=ocr_mode,
                )
                all_hits.extend(h for h in cl_hits if h.kind == "negated")
                continue
            suppressed = suppress_by_span.get(cl.span, set())
            sub_items = split_ingredient_items(cl.text, lang=lang)
            if not sub_items:
                sub_items = [cl.text]
            for sub in sub_items:
                sub_hits = self._match_clause_terms(sub, lang, cl.kind, sub, ocr_mode=ocr_mode)
                for h in sub_hits:
                    if h.canonical_key in suppressed:
                        continue
                    all_hits.append(h)

        return all_hits, lang


# Global singleton instance
_GLOBAL_GLOSSARY_MATCHER: Optional[GlossaryMatcher] = None


def get_glossary_matcher() -> GlossaryMatcher:
    global _GLOBAL_GLOSSARY_MATCHER
    if _GLOBAL_GLOSSARY_MATCHER is None:
        _GLOBAL_GLOSSARY_MATCHER = GlossaryMatcher()
    return _GLOBAL_GLOSSARY_MATCHER


def reset_glossary_matcher() -> None:
    """Clear cached matcher (useful in tests or after glossary rebuild)."""
    global _GLOBAL_GLOSSARY_MATCHER, _HEADER_RE_CACHE
    _GLOBAL_GLOSSARY_MATCHER = None
    _HEADER_RE_CACHE = None
