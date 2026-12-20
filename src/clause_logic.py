"""
AllerScan v3 — Clause-Scoped Negation, Trace, and Direct Logic Engine (Phase 2).

Shared by English parser (`nlp_parser.py`), multilingual glossary matcher
(`multilingual_parser.py`), fusion (`multilingual_fusion.py`), and additive
detector (`additive_detector.py`).

Key safety invariants:
  - Per-occurrence, clause-scoped kinds: direct > derived > trace > negated.
  - An allergen is dropped as negated ONLY if EVERY occurrence is negated.
  - Never subtracts negated allergens label-wide.
  - Token-boundary cue matching understands Unicode combining marks (L*/M*).
  - Non-allergen modifiers ("without skin/shell", "fat-free", "gluten-free oats")
    never negate the host allergen.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "translation"

KIND_RANK: Dict[str, int] = {
    "direct": 3,
    "derived": 2,
    "trace": 1,
    "negated": 0,
}

GLUTEN_CEREAL_KEYS: Set[str] = {"wheat", "barley", "rye", "gluten", "spelt", "kamut", "triticale"}

# Non-allergen modifier targets whose negation ("without skin", "sem casca", "sugar free", etc.)
# must NOT negate an adjacent allergen.
NON_ALLERGEN_NEGATED_TARGETS: Set[str] = {
    "skin", "skins", "shell", "shells", "peel", "peels", "husk", "husks", "hull", "hulls",
    "fat", "fats", "saturated fat", "trans fat", "cholesterol", "sugar", "sugars",
    "salt", "sodium", "caffeine", "alcohol", "preservative", "preservatives",
    "artificial", "color", "colors", "colour", "colours", "flavor", "flavors", "flavour", "flavours",
    "gmo", "msg", "oil", "oils", "calorie", "calories", "carb", "carbs", "lactose",
    # Foreign equivalents for skin/shell/fat/sugar/salt
    "casca", "pele", "haut", "schale", "fett", "zucker", "salz",
    "peau", "coque", "sucre", "sel", "gras", "graisse",
    "piel", "cáscara", "cascara", "azúcar", "azucar", "sal", "grasa",
    "pelle", "guscio", "zucchero", "sale", "grassi",
    "ননী", "চিনি", "লবণ", "চর্বি",
}

BRAND_LINE_RE = re.compile(
    r"\b(?:manufactured\s+by|produced\s+by|packed\s+by|distributed\s+by|made\s+by|"
    r"co\.?|ltd\.?|inc\.?|llc|corp\.?|foods|bakery|company)\b",
    re.I,
)

# Section headers that terminate a preceding trace/negation clause even after `;`, `,`, or ` - `
SECTION_HEADER_RE = re.compile(
    r"(?:^|(?<=[\s,;\-]))"
    r"(?:ingredients?|ingrédients?|zutaten|inhaltsstoffe|ingredientes|contenido|ingredienti|"
    r"composition|composición|composição|состав|ингредиенты|içindekiler|komposisi|ramuan|"
    r"উপকরণ|উপাদান|सामग्री|घटक|اجزاء|المكونات|配料表?|原材料名?|원재료명?|ส่วนประกอบ|ส่วนผสม|"
    r"contains?|allergy\s+advice|allergens?)\s*:",
    re.I,
)

# Abbreviations whose trailing dot must NOT split a sentence
ABBREV_RE = re.compile(r"\b(?:e\.g|i\.e|u\.s|u\.k|no|approx|ca|vs|co|ltd|inc|dr|mr|mrs|ms|st)\.$", re.I)

# Contrast conjunctions across supported languages (token-bounded)
CONTRAST_WORDS: Dict[str, List[str]] = {
    "en": ["but", "however", "except", "although", "yet"],
    "fr": ["mais", "cependant", "toutefois", "sauf"],
    "de": ["aber", "jedoch", "außer", "ausser", "allerdings"],
    "es": ["pero", "sin embargo", "excepto", "aunque"],
    "it": ["ma", "tuttavia", "eccetto", "però"],
    "pt": ["mas", "porém", "porem", "contudo", "exceto"],
    "ar": ["لكن", "ولكن", "إلا"],
    "ur": ["لیکن", "مگر"],
    "ru": ["но", "однако", "кроме"],
    "tr": ["fakat", "ama", "ancak"],
    "id": ["tetapi", "namun", "kecuali"],
    "ms": ["tetapi", "namun", "kecuali"],
    "bn": ["কিন্তু", "তবে"],
    "hi": ["लेकिन", "परंतु", "मगर"],
    "zh-CN": ["但是", "但"],
    "zh-TW": ["但是", "但"],
    "ja": ["ただし", "しかし"],
    "ko": ["하지만", "그러나"],
    "th": ["แต่"],
}

# Explicit CONTAINS cues (start a new direct scope after negation or contrast)
CONTAINS_CUES: Dict[str, List[str]] = {
    "en": ["contains", "contain", "containing", "ingredients:", "made with"],
    "fr": ["contient", "contenant", "ingrédients:"],
    "de": ["enthält", "enthaelt", "zutaten:"],
    "es": ["contiene", "ingredientes:"],
    "it": ["contiene", "ingredienti:"],
    "pt": ["contém", "contem", "ingredientes:"],
    "ar": ["يحتوي على", "يحتوي", "المكونات:"],
    "ur": ["شامل ہے", "اجزاء:"],
    "ru": ["содержит", "состав:"],
    "tr": ["içerir", "icerir", "içindekiler:"],
    "id": ["mengandung", "komposisi:"],
    "ms": ["mengandungi", "ramuan:"],
    "bn": ["আছে", "রয়েছে", "উপকরণ:"],
    "hi": ["शामिल है", "सामग्री:"],
    "zh-CN": ["含有", "配料:"],
    "zh-TW": ["含有", "成分:"],
    "ja": ["を含む", "含む", "原材料:"],
    "ko": ["함유", "원재료명:"],
    "th": ["ส่วนประกอบ:"],
}

# Comprehensive TRACE cues (in addition to statement_phrases.json)
EXTRA_TRACE_CUES: Dict[str, List[str]] = {
    "en": [
        "may contain traces of", "may contain", "might contain", "could contain", "can contain",
        "traces of", "trace of",
        "produced in a facility that processes", "produced in a facility that handles",
        "produced in a facility", "processed in a facility", "made in a facility",
        "manufactured in a facility", "packed in a facility", "packaged in a facility",
        "packed in a plant that processes", "packed in a plant", "produced in a plant",
        "manufactured in a plant", "processed in a plant",
        "packed in a factory", "made in a factory", "produced in a factory", "manufactured in a factory",
        "lines that also handle", "lines that also process", "line that also handles", "line that also processes",
        "equipment also used for", "equipment that also processes", "equipment that also handles",
        "manufactured on equipment shared with", "made on equipment shared with",
        "processed on equipment shared with", "on equipment shared with",
        "shared equipment", "shared line", "shared lines", "shared facility", "same facility",
        "same factory", "same plant", "same line", "same equipment",
        "facility that also processes", "facility that processes", "facility that handles",
        "factory that also processes", "factory that processes", "plant that processes",
        "plant that handles", "also handles", "also processes",
    ],
    "fr": [
        "peut contenir des traces de", "peut contenir des traces d'", "peut contenir",
        "traces éventuelles de", "traces de", "atelier qui utilise", "atelier utilisant",
        "usine qui utilise", "ligne partagée", "équipements partagés",
    ],
    "de": [
        "kann spuren von", "kann spuren enthalten", "enthält spuren von", "spuren von",
        "kann enthalten", "kann ", "in einem betrieb hergestellt", "hergestellt in einem betrieb",
        "verarbeitet werden", "gleichen anlagen",
    ],
    "es": [
        "puede contener trazas de", "puede contener", "trazas de", "posibles trazas",
        "elaborado en una fábrica que procesa", "producido en una planta que procesa",
        "misma línea", "equipos compartidos",
    ],
    "it": [
        "può contenere tracce di", "puo contenere tracce di", "può contenere", "puo contenere",
        "tracce di", "prodotto in uno stabilimento che utilizza", "stessa linea",
    ],
    "pt": [
        "pode conter vestígios de", "pode conter traços de", "pode conter",
        "vestígios de", "traços de", "produzido numa fábrica que", "mesma linha",
    ],
    "ar": [
        "قد يحتوي على آثار من", "قد يحتوي على", "قد يحتوي", "آثار من", "اثار من",
        "صنع في منشأة", "في نفس الخط", "معدات مشتركة",
    ],
    "ur": [
        "کے نشانات ہو سکتے ہیں", "کے اثرات ہو سکتے ہیں", "ہو سکتا ہے", "ہو سکتے ہیں",
        "ایک ہی فیکٹری میں تیار", "مشترکہ آلات",
    ],
    "ru": [
        "может содержать следы", "может содержать", "следы", "на предприятии, использующем",
        "на том же оборудовании",
    ],
    "tr": [
        "eser miktarda içerebilir", "iz miktarda içerebilir", "içerebilir", "icerebilir",
        "aynı hatta üretilmiştir", "aynı tesiste",
    ],
    "id": [
        "mungkin mengandung jejak", "mungkin mengandung", "dapat mengandung jejak",
        "dapat mengandung", "diproduksi menggunakan peralatan yang juga memproses",
        "fasilitas yang sama",
    ],
    "ms": [
        "kemungkinan mengandungi kesan", "kemungkinan mengandungi", "mungkin mengandungi kesan",
        "mungkin mengandungi", "dihasilkan di kilang yang juga memproses", "kilang yang sama",
    ],
    "bn": [
        "উপস্থিতি থাকতে পারে", "চিহ্ন থাকতে পারে", "থাকতে পারে", "হতে পারে",
        "একই কারখানায় উৎপাদিত", "একই লাইনে তৈরি", "স্পর্শ থাকতে পারে",
    ],
    "hi": [
        "के अंश हो सकते हैं", "अंश हो सकते हैं", "हो सकता है", "हो सकते हैं",
        "शामिल हो सकते हैं", "उसी संयंत्र में निर्मित",
    ],
    "zh-CN": ["可能含有", "含有微量", "微量", "此生产线也加工", "此工厂也处理", "共用生产线"],
    "zh-TW": ["可能含有", "含有微量", "微量", "本產品生產製程廠房", "共用生產線"],
    "ja": ["含まれる可能性があります", "本品製造工場では", "本製品の製造ラインでは", "コンタミネーション"],
    "ko": ["혼입될 수 있습니다", "함유 가능성 있음", "같은 제조시설에서", "동일한 제조시설"],
    "th": ["อาจมี", "ผลิตในโรงงานที่มี", "อาจปนเปื้อน"],
}

# Comprehensive prefix NEGATION cues (in addition to statement_phrases.json)
EXTRA_NEGATION_PREFIX: Dict[str, List[str]] = {
    "en": [
        "free from", "free of", "made without", "prepared without", "without",
        "contains no", "contain no", "does not contain", "do not contain",
        "not containing", "never contains", "never contain", "no added", "no traces of",
        "zero", "no",
    ],
    "fr": [
        "ne contient pas de", "ne contient pas d'", "ne contient pas",
        "sans traces de", "sans ajout de", "exempt de", "dépourvu de", "sans",
    ],
    "de": [
        "enthält keine", "enthält kein", "enthaelt keine", "enthaelt kein",
        "frei von", "ohne zusatz von", "ohne",
    ],
    "es": [
        "no contiene", "libre de", "exento de", "carente de", "sin trazas de", "sin",
    ],
    "it": [
        "non contiene", "privo di", "senza tracce di", "senza",
    ],
    "pt": [
        "não contém", "nao contem", "isento de", "livre de", "sem vestígios de", "sem",
    ],
    "ar": [
        "لا يحتوي على", "لا تحتوي على", "خالٍ من", "خالي من", "خال من", "بدون", "من دون",
    ],
    "ur": [
        "کے بغیر", "بغیر", "سے پاک",
    ],
    "ru": [
        "не содержит", "без следов", "без добавления", "без",
    ],
    "tr": [
        "içermez", "icermez", "katkısız",
    ],
    "id": [
        "tidak mengandung", "bebas dari", "bebas", "tanpa",
    ],
    "ms": [
        "tidak mengandungi", "bebas daripada", "bebas", "tanpa",
    ],
    "bn": [
        "ছাড়া", "বিহীন", "মুক্ত", "নেই", "নয়",
    ],
    "hi": [
        "के बिना", "बिना", "रहित", "मुक्त", "नहीं है", "नहीं",
    ],
    "zh-CN": ["不含", "不含有", "无添加", "无"],
    "zh-TW": ["不含", "不含有", "無添加", "無"],
    "ja": ["不使用", "含まない", "含みません", "無添加", "フリー"],
    "ko": ["불포함", "미함유", "무첨가", "없음", "들어있지 않음"],
    "th": ["ปราศจาก", "ไม่มี", "ไม่ใส่"],
}

# Postfix negation markers (negate items BEFORE them in the clause)
POSTFIX_NEGATION: Dict[str, List[str]] = {
    "en": ["free"],
    "de": ["frei"],
    "ur": ["نہیں ہے", "نہیں ہیں", "نہیں", "سے پاک", "کے بغیر"],
    "bn": ["মুক্ত", "ছাড়া", "বিহীন", "নেই"],
    "hi": ["मुक्त", "रहित", "नहीं है", "नहीं"],
    "ja": ["不使用", "含まない", "含みません", "フリー"],
    "ko": ["없음", "불포함", "미함유", "무첨가", "프리"],
    "tr": ["içermez", "icermez"],
}

# German/Dutch-like pattern for "kann <allergens> enthalten" (split verb frame)
DE_KANN_ENTHALTEN_RE = re.compile(r"\bkann\b.+\benthalten\b", re.I)

# Gluten-free modifier phrases (negate ONLY gluten cereals, never oats or other allergens)
GLUTEN_FREE_RE = re.compile(
    r"(?:gluten[\s\-]?free|free\s+(?:from|of)\s+gluten|sans\s+gluten|glutenfrei(?:er|es|e|em|en)?|"
    r"sin\s+gluten|senza\s+glutine|sem\s+gl[úu]ten|без\s+глютена|خالي\s+من\s+الغلوتين|خالٍ\s+من\s+الغلوتين|"
    r"不含麸质|無麩質|グルテンフリー|글루텐프리|ปราศจากกลูเตน|bebas\s+gluten|gl[üu]tensiz|"
    r"গ্লুটেন\s*মুক্ত|ग्लूटेन\s*मुक्त|گلوٹن\s*سے\s*پاک)",
    re.I,
)

# Multi-word English X-free pattern (C-H7): matches 1 to 3 food words before "-free" or " free"
# e.g. "peanut butter-free", "sesame seed-free", "wheat flour-free", "soy milk-free", "egg white-free"
MULTIWORD_HYPHEN_FREE_RE = re.compile(
    r"\b([a-z]+(?:\s+[a-z]+){0,2})-(free)\b",
    re.I,
)


@dataclass
class Clause:
    text: str
    span: Tuple[int, int]
    kind: str  # "direct" | "trace" | "negated"
    cue: Optional[str] = None
    negated_targets: Optional[Set[str]] = None  # If set, negation applies ONLY to these canonical keys
    is_brand_line: bool = False


@dataclass
class AllergenOccurrence:
    allergen_key: str
    span: Tuple[int, int]
    kind: str  # "direct" | "derived" | "trace" | "negated"
    source: str = ""
    confidence: str = "high"


def is_word_char(ch: str) -> bool:
    """True for letters, digits, and Unicode combining marks (Mn/Mc/Me)."""
    if not ch:
        return False
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def find_phrase_spans(text: str, phrase: str, *, unspaced: bool = False) -> List[Tuple[int, int]]:
    """
    Find all occurrences of `phrase` in `text` (case-insensitive) respecting
    combining-mark-aware word boundaries for spaced scripts.
    """
    if not text or not phrase:
        return []
    low_t = text.lower()
    low_p = phrase.lower()
    spans: List[Tuple[int, int]] = []
    plen = len(low_p)
    start = 0
    while True:
        idx = low_t.find(low_p, start)
        if idx == -1:
            break
        end = idx + plen
        if unspaced:
            spans.append((idx, end))
        else:
            left_ok = (idx == 0) or (not is_word_char(low_t[idx - 1]))
            right_ok = (end >= len(low_t)) or (not is_word_char(low_t[end]))
            if left_ok and right_ok:
                spans.append((min(idx, len(text)), min(end, len(text))))
        start = idx + 1
    return spans


def has_token_phrase(text: str, phrase: str, *, unspaced: bool = False) -> bool:
    return bool(find_phrase_spans(text, phrase, unspaced=unspaced))


@lru_cache(maxsize=1)
def _load_statement_phrases() -> Dict[str, Dict[str, List[str]]]:
    p = DATA_DIR / "statement_phrases.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_cues_for_lang(lang: str) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Return (trace_cues, neg_prefix_cues, contains_cues, contrast_cues) sorted longest-first."""
    stmt = _load_statement_phrases().get(lang, {})
    trace = list(EXTRA_TRACE_CUES.get(lang, [])) + list(stmt.get("may_contain", []))
    neg = list(EXTRA_NEGATION_PREFIX.get(lang, [])) + list(stmt.get("free_from", []))
    # Always include English cues as fallback for bilingual / English-mixed labels
    if lang != "en":
        trace += EXTRA_TRACE_CUES["en"]
        neg += EXTRA_NEGATION_PREFIX["en"]
    contains = list(CONTAINS_CUES.get(lang, []))
    if lang != "en":
        contains += CONTAINS_CUES["en"]
    contrast = list(CONTRAST_WORDS.get(lang, []))
    if lang != "en":
        contrast += CONTRAST_WORDS["en"]

    # Deduplicate and sort longest-first; exclude ultra-short ambiguous phrases from prefix cues
    def _dedup(items: List[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for x in sorted(items, key=len, reverse=True):
            lx = x.strip().lower()
            if lx and lx not in seen:
                seen.add(lx)
                out.append(lx)
        return out

    return _dedup(trace), _dedup(neg), _dedup(contains), _dedup(contrast)


def is_brand_company_line(text: str) -> bool:
    """Return True if a line/segment looks like a brand or manufacturer line."""
    return bool(BRAND_LINE_RE.search(text or ""))


def join_wrapped_lines(text: str, lang: str = "en") -> str:
    """
    Join wrapped lines (B-M15): if a line holds a cue (negation/trace/contains)
    or is an unfinished list line and does not end with a sentence terminator,
    join the following non-empty line to it with a space.
    """
    if not text or "\n" not in text:
        return text or ""
    lines = text.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        cur = lines[i].rstrip()
        if not cur.strip():
            out.append("")
            i += 1
            continue
        while i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if not nxt:
                break
            # Do not join across a clear sentence terminator
            if cur[-1] in ".。۔!?;":
                if not ABBREV_RE.search(cur):
                    break
            # Do not join if the next line starts with a new section header
            if SECTION_HEADER_RE.match(nxt):
                break
            # Join wrapped line!
            cur = f"{cur} {nxt}"
            i += 1
        out.append(cur)
        i += 1
    return "\n".join(out)


def split_sentences(text: str) -> List[Tuple[str, Tuple[int, int]]]:
    """
    Split text into sentences on `. ; 。 ۔ ! ? |` and blank lines,
    protecting decimals (`12.5`) and abbreviations (`e.g.`, `U.S.`),
    and breaking before section headers after `,` or ` - ` (C-H6).
    """
    if not text:
        return []
    n = len(text)
    sentences: List[Tuple[str, Tuple[int, int]]] = []
    start = 0
    depth = 0
    i = 0

    while i < n:
        ch = text[i]
        if ch in "([{\u3010":
            depth += 1
            i += 1
            continue
        if ch in ")]}\u3011":
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0:
            # Blank line split
            if ch == "\n" and i + 1 < n and text[i + 1] == "\n":
                seg = text[start:i].strip()
                if seg:
                    sentences.append((seg, (start, i)))
                i += 2
                while i < n and text[i] in "\r\n ":
                    i += 1
                start = i
                continue

            # Explicit sentence terminators
            if ch in ";。｡۔!?|।॥":
                seg = text[start:i].strip()
                if seg:
                    sentences.append((seg, (start, i)))
                i += 1
                while i < n and text[i] in " \t\r\n":
                    i += 1
                start = i
                continue

            # Period: protect decimals (12.5), obfuscated single dots (pea.nut), and abbreviations (e.g., U.S.)
            if ch == ".":
                is_decimal = (i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit())
                is_midword_dot = (
                    i > 0 and text[i - 1].isascii() and text[i - 1].isalpha()
                    and i + 1 < n and text[i + 1].isascii() and text[i + 1].isalpha()
                )
                is_abbrev = bool(ABBREV_RE.search(text[max(0, i - 10):i + 1]))
                if not (is_decimal or is_midword_dot or is_abbrev):
                    seg = text[start:i].strip()
                    if seg:
                        sentences.append((seg, (start, i)))
                    i += 1
                    while i < n and text[i] in " \t\r\n":
                        i += 1
                    start = i
                    continue

            # C-H6: " - Ingredients:" or ", Ingredients:" terminates preceding trace/statement clause
            if ch in (",", "-") and i > start:
                rest = text[i + 1:].lstrip()
                if rest and SECTION_HEADER_RE.match(rest):
                    # For '-', require whitespace before '-' (avoid splitting hyphenated words)
                    if ch == "," or (i > 0 and text[i - 1].isspace()):
                        seg = text[start:i].strip()
                        if seg:
                            sentences.append((seg, (start, i)))
                        i += 1
                        while i < n and text[i] in " \t\r\n":
                            i += 1
                        start = i
                        continue

        i += 1

    tail = text[start:].strip()
    if tail:
        sentences.append((tail, (start, n)))
    return sentences


def _is_non_allergen_negation_only(clause_text: str, cue_end: int, lang: str) -> bool:
    """
    Return True if the negation cue only modifies a non-allergen word like
    'skin', 'shell', 'pele', 'casca', 'haut', 'sugar', 'fat' (C-C5).
    Example: 'amendoim sem casca', 'almond without skin', 'Mandeln ohne Haut'.
    """
    after = clause_text[cue_end:].strip()
    if not after:
        return False
    # Check first 1-2 words immediately following the negation cue
    words = re.findall(r"[^\W\d_]+", after.lower())
    if not words:
        return False
    # Skip leading articles/prepositions (the, de, del, la, le, der, die, das, da, do)
    idx = 0
    while idx < len(words) and words[idx] in ("the", "a", "an", "de", "del", "la", "le", "les", "du", "der", "die", "das", "da", "do", "any", "added"):
        idx += 1
    if idx >= len(words):
        return False
    first_w = words[idx]
    two_w = " ".join(words[idx:idx + 2]) if idx + 1 < len(words) else first_w
    if first_w in NON_ALLERGEN_NEGATED_TARGETS or two_w in NON_ALLERGEN_NEGATED_TARGETS:
        # Only if there is nothing else after that non-allergen noun (or followed by comma/non-allergen)
        remaining = words[idx + 1:]
        if not remaining:
            return True
    return False


def _has_prefix_negation(clause_text: str, neg_cues: List[str], unspaced: bool, lang: str) -> Optional[Tuple[str, int, int]]:
    """Find earliest valid prefix negation cue in clause_text."""
    best: Optional[Tuple[int, int, str]] = None
    for cue in neg_cues:
        # Skip single-word cues that belong to postfix-only scripts when checking prefix
        if lang in ("bn", "hi", "ur", "ja", "ko", "tr") and cue in POSTFIX_NEGATION.get(lang, []):
            continue
        # Special guard: "no" in Spanish/Italian is only negation in "no contiene"/"non contiene"
        if cue == "no" and lang in ("es", "it"):
            continue
        spans = find_phrase_spans(clause_text, cue, unspaced=unspaced)
        for s, e in spans:
            if _is_non_allergen_negation_only(clause_text, e, lang):
                continue
            if best is None or s < best[0] or (s == best[0] and e > best[1]):
                best = (s, e, cue)
    if best:
        return best[2], best[0], best[1]
    return None


def _has_postfix_negation(clause_text: str, lang: str, unspaced: bool) -> Optional[str]:
    """Check postfix negation markers ('milk and egg free', 'milk-free', Urdu 'نہیں', etc.)."""
    low = clause_text.lower().strip()
    if not low:
        return None

    # English postfix "X and Y free" or "X-free" (only when NOT non-allergen like "fat free", "sugar free")
    if re.search(r"(?:[\s\-]free)\s*$", low):
        prefix = re.sub(r"[\s\-]free\s*$", "", low).strip()
        words = re.findall(r"[a-z]+", prefix)
        if words and words[-1] in NON_ALLERGEN_NEGATED_TARGETS:
            return None
        if words and words[-1] == "gluten":
            return None  # handled by GLUTEN_FREE_RE scoped check
        return "free"

    # Turkish privative suffix: -sız/-siz/-suz/-süz (e.g., sütsüz = milk-free)
    if lang == "tr":
        if re.search(r"\b\w+(?:sız|siz|suz|süz)\b", low):
            if not re.search(r"\b(?:glütensiz|glutensiz|şekersiz|tuzsuz|yağsız)\b", low):
                return "sız/siz"

    # Bengali attached suffix -মুক্ত (e.g. দুধমুক্ত), excluding non-allergen ননীমুক্ত (skimmed)
    if lang == "bn":
        if "ননীমুক্ত" in low:
            # Check if there is any OTHER মুক্ত/ছাড়া/নেই
            cleaned = low.replace("ননীমুক্ত", "")
            for m in POSTFIX_NEGATION["bn"]:
                if m in cleaned and not (m == "মুক্ত" and "গ্লুটেন" in cleaned):
                    return m
            return None
        for m in POSTFIX_NEGATION["bn"]:
            if m in low:
                # Token-boundary check unless attached directly at end of allergen word
                if m == "মুক্ত":
                    if "গ্লুটেন" in low and len(low.split()) <= 3:
                        return None
                    if re.search(r"মুক্ত(?:\s|$|[.,;])", low):
                        return m
                elif has_token_phrase(low, m, unspaced=False):
                    return m

    for m in POSTFIX_NEGATION.get(lang, []):
        if m in ("free",) or lang == "bn":
            continue
        if lang == "de" and m == "frei":
            # Only match -frei suffix when not glutenfrei/fettfrei/zuckerfrei/laktosefrei
            if re.search(r"\b\w+frei\b", low) and not re.search(r"\b(?:glutenfrei\w*|fettfrei\w*|zuckerfrei\w*|laktosefrei\w*)\b", low):
                return "frei"
            continue
        if has_token_phrase(low, m, unspaced=unspaced or lang in ("ja", "ko", "zh-CN", "zh-TW")):
            return m
    return None


def _split_sentence_into_clauses(sent: str, sent_start: int, lang: str) -> List[Clause]:
    """
    Split one sentence into directional sub-clauses on:
      1. Contrast words ('but', 'mais', 'aber', 'pero', 'لكن', ...)
      2. Explicit cue transitions (e.g., 'free from milk, contains milk' or 'contains milk and may contain peanut'
         or 'milk, free from milk' or 'milk, may contain milk')
    """
    unspaced = lang in ("th", "zh-CN", "zh-TW", "ja")
    trace_cues, neg_cues, contains_cues, contrast_cues = get_cues_for_lang(lang)

    # Collect cut points inside the sentence
    cut_points: List[int] = []

    # 1. Cut at contrast words
    for cw in contrast_cues:
        for s, e in find_phrase_spans(sent, cw, unspaced=unspaced):
            if s > 0:
                cut_points.append(s)

    # 2. Cut before a new CONTAINS, TRACE, or NEGATION cue when preceded by content
    # (e.g., "free from milk, contains milk", "milk, free from milk", "contains milk and may contain peanut")
    transition_cues: List[Tuple[str, str]] = []
    for c in contains_cues:
        if not c.endswith(":") and c.lower() not in ("containing", "including"):
            transition_cues.append((c, "contains"))
    # In verb-final (SOV) languages, trace cues appear at the END of the clause after the allergen,
    # so never cut the sentence right before a trace cue in SOV languages.
    sov_langs = {"bn", "hi", "ur", "ja", "ko", "tr"}
    for c in trace_cues:
        if len(c) >= 4 and lang not in sov_langs:
            transition_cues.append((c, "trace"))
    for c in neg_cues:
        # Don't split on bare "no" inside "no milk, no egg, no soy" (all same negation scope)
        if c not in ("no", "free", "sans", "ohne", "sin", "senza", "sem", "без") or len(c) >= 4:
            transition_cues.append((c, "neg"))

    # Also allow splitting before short foreign negation cues (sans/ohne/sin/senza/sem) if preceded by comma/and
    short_neg_cues = [c for c in ("sans", "ohne", "sin", "senza", "sem", "без", "بدون") if c in neg_cues]

    for cue, ctype in transition_cues:
        for s, e in find_phrase_spans(sent, cue, unspaced=unspaced):
            if s <= 1:
                continue
            before = sent[:s].rstrip()
            if not before:
                continue
            # Avoid cutting inside "does not contain" / "ne contient pas" / "no contiene" / "non contiene"
            # / "não contém" / "не содержит" / "لا يحتوي" / "may contain" / "peut contenir"
            if ctype == "contains":
                tail_before = before.lower()[-20:]
                if re.search(r"\b(?:may|might|could|can|not|does\s+not|do\s+not|never|peut|ne|no|non|não|nao|не|لا|قد|puede|può|puo|pode|kann|kemungkinan|mungkin|dapat|tidak)\s*$", tail_before):
                    continue
                if re.search(r"(?:不含|可能|ไม่)$", tail_before):
                    continue
                # Avoid cutting right after "but"/"mais"/etc. (already cut at contrast word)
                if any(re.search(rf"\b{re.escape(cw)}$", tail_before) for cw in contrast_cues if not unspaced):
                    continue
                cut_points.append(s)
            elif ctype == "trace":
                # Cut if preceded by comma, "and"/"et"/"und"/"y"/"e"/"و", or real content (not another trace cue)
                if re.search(r"(?:,|\band\b|\bet\b|\bund\b|\by\b|\be\b|\bو\b)\s*$", before, re.I) or len(before) >= 3:
                    # Don't split inside a longer trace phrase ("may contain traces of")
                    prev_low = before.lower()
                    if any(prev_low.endswith(tc) for tc in ("may contain", "might contain", "can contain", "peut contenir", "peut contenir des", "puede contener", "può contenere", "pode conter", "قد يحتوي على", "может содержать", "kann", "mungkin mengandung", "dapat mengandung", "kemungkinan mengandungi", "mungkin mengandungi")):
                        continue
                    if prev_low.endswith(("allergy advice:", "allergen advice:", "allergens:")):
                        continue
                    cut_points.append(s)
            elif ctype == "neg":
                # Don't split if this negation cue is just modifying a non-allergen word ("almond without skin")
                if _is_non_allergen_negation_only(sent, e, lang):
                    continue
                # Don't split if it's a gluten-free modifier inside an item ("gluten free oats")
                if GLUTEN_FREE_RE.match(sent[s:]):
                    continue
                if re.search(r"(?:,|\band\b|\bet\b|\bund\b|\by\b|\be\b|\bو\b)\s*$", before, re.I):
                    # If the preceding chunk is already a negation with the same cue, keep in one scope
                    cut_points.append(s)

    for cue in short_neg_cues:
        for s, e in find_phrase_spans(sent, cue, unspaced=unspaced):
            if s <= 1:
                continue
            if _is_non_allergen_negation_only(sent, e, lang):
                continue
            if GLUTEN_FREE_RE.match(sent[s:]):
                continue
            before = sent[:s].rstrip()
            if before.endswith(","):
                cut_points.append(s)

    # Deduplicate and sort cut points
    cuts = sorted({0, *cut_points, len(sent)})
    raw_chunks: List[Tuple[str, int, int]] = []
    for a, b in zip(cuts, cuts[1:]):
        chunk = sent[a:b].strip(" ,")
        if chunk:
            raw_chunks.append((chunk, sent_start + a, sent_start + b))

    # Classify each raw chunk
    clauses: List[Clause] = []
    for chunk, c_start, c_end in raw_chunks:
        brand = is_brand_company_line(chunk)
        # Strip leading contrast word for cue classification (keep text intact)
        work = chunk
        for cw in contrast_cues:
            if not unspaced:
                m_cw = re.match(rf"^{re.escape(cw)}\b\s*", work, re.I)
                if m_cw and work[m_cw.end():].strip():
                    work = work[m_cw.end():].strip()
                    break
            elif work.startswith(cw) and work[len(cw):].strip():
                work = work[len(cw):].strip()
                break

        # 1. Check scoped gluten-free modifier when non-gluten words also appear (C-C5)
        gf_match = GLUTEN_FREE_RE.search(work)
        if gf_match:
            remainder = (work[:gf_match.start()] + " " + work[gf_match.end():]).strip(" ,.-:;")
            # If the clause is ONLY "gluten free" / "glutenfrei" / "sans gluten", negate gluten cereals
            # If it also contains another food (e.g. "gluten free oats", "gluten free pasta"):
            #   keep a direct clause for non-gluten foods AND a scoped-negation clause for gluten cereals!
            if remainder:
                clauses.append(Clause(
                    text=remainder,
                    span=(c_start, c_end),
                    kind="direct",
                    cue=None,
                    is_brand_line=brand,
                ))
                clauses.append(Clause(
                    text=work,
                    span=(c_start, c_end),
                    kind="negated",
                    cue=gf_match.group(0),
                    negated_targets=set(GLUTEN_CEREAL_KEYS),
                    is_brand_line=brand,
                ))
                continue
            else:
                clauses.append(Clause(
                    text=work,
                    span=(c_start, c_end),
                    kind="negated",
                    cue=gf_match.group(0),
                    negated_targets=set(GLUTEN_CEREAL_KEYS),
                    is_brand_line=brand,
                ))
                continue

        # 2. Check negation cues FIRST (before trace, so "no peanut traces" is negated, not trace!)
        neg_hit = _has_prefix_negation(work, neg_cues, unspaced=unspaced, lang=lang)
        if neg_hit:
            cue, ns, ne = neg_hit
            # If there is an allergen BEFORE a mid-clause negation (rare fallback), keep it direct
            clauses.append(Clause(
                text=work,
                span=(c_start, c_end),
                kind="negated",
                cue=cue,
                is_brand_line=brand,
            ))
            continue

        post_neg = _has_postfix_negation(work, lang=lang, unspaced=unspaced)
        if post_neg:
            clauses.append(Clause(
                text=work,
                span=(c_start, c_end),
                kind="negated",
                cue=post_neg,
                is_brand_line=brand,
            ))
            continue

        # 3. Check trace cues
        trace_cue_found: Optional[str] = None
        if lang == "de" and DE_KANN_ENTHALTEN_RE.search(work):
            trace_cue_found = "kann ... enthalten"
        if not trace_cue_found:
            for tc in trace_cues:
                if tc == "kann " and lang == "de":
                    continue
                if has_token_phrase(work, tc, unspaced=unspaced):
                    trace_cue_found = tc
                    break

        if trace_cue_found:
            clauses.append(Clause(
                text=work,
                span=(c_start, c_end),
                kind="trace",
                cue=trace_cue_found,
                is_brand_line=brand,
            ))
            continue

        # 4. Default: direct
        clauses.append(Clause(
            text=work,
            span=(c_start, c_end),
            kind="direct",
            cue=None,
            is_brand_line=brand,
        ))

    return clauses


def segment_clauses(text: str, lang: str = "en") -> List[Clause]:
    """
    Main entry point: join wrapped lines, split sentences, and classify every
    clause as 'direct', 'trace', or 'negated'.
    """
    if not text or not text.strip():
        return []
    joined = join_wrapped_lines(text, lang=lang)
    clauses: List[Clause] = []
    for sent, (s_start, _s_end) in split_sentences(joined):
        clauses.extend(_split_sentence_into_clauses(sent, s_start, lang=lang))
    return clauses


def resolve_allergen_kinds(occurrences: Iterable[AllergenOccurrence]) -> Dict[str, AllergenOccurrence]:
    """
    Per-allergen resolution: strongest kind wins (direct > derived > trace > negated).
    An allergen is dropped as negated ONLY if EVERY occurrence is negated.
    """
    best: Dict[str, AllergenOccurrence] = {}
    for occ in occurrences:
        cur = best.get(occ.allergen_key)
        if cur is None or KIND_RANK[occ.kind] > KIND_RANK[cur.kind]:
            best[occ.allergen_key] = occ
    return {k: v for k, v in best.items() if v.kind != "negated"}
