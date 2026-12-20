"""
Unified multilingual longest-match-first term matcher with span masking (Phase 5).

Fixes:
  - B-H5: Cross-canonical substring collisions & harmless host words
          (Thai ขนมปัง / น้ำมันมะกอก, Japanese タラゴン / マスカルポーネ / カカオマス,
          Chinese 大豆蛋白粉 / 酪蛋白酸钠, etc.)
  - B-M8: Plant milks & non-dairy butters flagged as cow_milk
  - A-H4: Morphological handlers (German compounds, Arabic clitics/folding,
          Korean particles & glued text, Turkish suffixes & -sız/-siz negation
          & bare fıstık dual hit, 1-char CJK/Korean terms)
  - C-M5: Non-overlapping span output for single-pass translation without cascading
  - OCR-only within-language 1-edit fuzzy matching (uncertain)
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .clause_logic import is_word_char
except ImportError:
    from clause_logic import is_word_char

UNSPACED_LANGS = {"th", "zh-CN", "zh-TW", "ja"}
CJK_SINGLE_CHAR_LANGS = {"zh-CN", "zh-TW", "ja", "ko"}
LATIN_LANGS = {"en", "fr", "de", "es", "it", "pt", "tr", "id", "ms"}

# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def fold_arabic(text: str) -> str:
    """Strip Arabic harakat/tatweel and fold alef/ya variants for matching."""
    s = ARABIC_DIACRITICS_RE.sub("", text)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    s = s.replace("ى", "ي")
    return s


def strip_latin_accents(text: str) -> str:
    """Fold Latin diacritics to ASCII base letters (preserving length for 1-to-1 letters)."""
    # Special ligatures / letters
    s = text.replace("ß", "ss").replace("œ", "oe").replace("æ", "ae").replace("ı", "i")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _edit_distance_le1(a: str, b: str) -> bool:
    """Fast check whether Levenshtein/Damerau distance(a, b) <= 1."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            return a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]
        return False
    # Insertion / deletion
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


# ---------------------------------------------------------------------------
# Plant-milk / non-dairy butter rules (B-M8)
# ---------------------------------------------------------------------------
# Maps plant words across languages -> canonical allergen key (or None if non-allergen plant)
PLANT_WORDS: Dict[str, Optional[str]] = {
    # Coconut
    "coco": "coconut", "kokos": "coconut", "kokosnuss": "coconut", "coconut": "coconut",
    "cocco": "coconut", "kelapa": "coconut", "hindistan cevizi": "coconut",
    "кокосовое": "coconut", "кокосового": "coconut", "кокос": "coconut",
    "جوز الهند": "coconut", "椰": "coconut", "椰子": "coconut", "ココナッツ": "coconut", "코코넛": "coconut",
    "น้ํามะพร้าว": "coconut", "มะพร้าว": "coconut", "নারকেল": "coconut", "नारियल": "coconut",
    # Almond
    "amande": "almond", "amandes": "almond", "almond": "almond", "almonds": "almond",
    "mandel": "almond", "mandeln": "almond", "almendra": "almond", "almendras": "almond",
    "mandorla": "almond", "mandorle": "almond", "amendoa": "almond", "amendoas": "almond",
    "amêndoa": "almond", "amêndoas": "almond", "badem": "almond", "badam": "almond",
    "миндальное": "almond", "миндаль": "almond", "اللوز": "almond", "لوز": "almond",
    "杏仁": "almond", "アーモンド": "almond", "아몬드": "almond",
    # Oat
    "avoine": "oats", "oat": "oats", "oats": "oats", "hafer": "oats", "avena": "oats",
    "aveia": "oats", "yulaf": "oats", "овсяное": "oats", "овес": "oats",
    "شوفان": "oats", "الشوفان": "oats", "燕麦": "oats", "燕麥": "oats", "オーツ": "oats", "귀리": "oats",
    # Soy
    "soja": "soybean", "soy": "soybean", "soya": "soybean", "kedelai": "soybean",
    "соевое": "soybean", "соя": "soybean", "الصويا": "soybean", "صويا": "soybean",
    "豆": "soybean", "大豆": "soybean", "黄豆": "soybean", "豆乳": "soybean", "두유": "soybean", "두": "soybean",
    # Rice
    "riz": "rice", "rice": "rice", "reis": "rice", "arroz": "rice", "riso": "rice",
    "pirinc": "rice", "pirinç": "rice", "рисовое": "rice", "الأرز": "rice", "أرز": "rice",
    "米": "rice", "ライス": "rice", "쌀": "rice",
    # Hazelnut
    "noisette": "hazelnut", "noisettes": "hazelnut", "hazelnut": "hazelnut", "haselnuss": "hazelnut",
    "avellana": "hazelnut", "nocciola": "hazelnut", "avela": "hazelnut", "avelã": "hazelnut",
    "findik": "hazelnut", "fındık": "hazelnut",
    # Cashew / Peanut / Shea / Cocoa (for non-dairy butters)
    "cajou": "cashew", "cashew": "cashew", "anacardo": "cashew", "anacardio": "cashew",
    "cacahuete": "peanut", "cacahuète": "peanut", "arachide": "peanut", "peanut": "peanut",
    "erdnuss": "peanut", "amendoim": "peanut", "kacang": "peanut", "kacang tanah": "peanut",
    "cacao": "cocoa", "kakao": "cocoa", "cocoa": "cocoa", "cacau": "cocoa", "koko": "cocoa",
    "какао": "cocoa", "الكاكاو": "cocoa", "كاكاو": "cocoa", "可可": "cocoa", "ココア": "cocoa", "カカオ": "cocoa", "코코아": "cocoa",
    "karite": None, "karité": None, "shea": None, "sheabutter": None,
}

# Prepositional pattern: <milk/butter> (de|d'|di|da|do|of|aus) <plant> — preposition REQUIRED (B-M8)
_MILK_WORDS = r"lait|leche|latte|leite|milch|milk|creme|crème|crema|cream|sahne|молоко|حليب|لبن|süt"
_BUTTER_WORDS = r"beurre|burro|mantequilla|manteiga|butter|масло|زبدة|yağı"
_PLANT_MILK_KEYS = [
    k for k, v in PLANT_WORDS.items()
    if len(k) >= 3 and any(ch.isalpha() for ch in k) and v != "peanut"
]
_PLANT_MILK_KEYS_RE = "|".join(re.escape(k) for k in sorted(_PLANT_MILK_KEYS, key=len, reverse=True))
_PLANT_ALL_KEYS_RE = "|".join(
    re.escape(k) for k in sorted(PLANT_WORDS.keys(), key=len, reverse=True)
    if len(k) >= 3 and any(ch.isalpha() for ch in k)
)

# e.g. "lait de coco", "lait d'amande", "leite de amêndoa", "leche de avena" (preposition required!)
PLANT_PREP_RE = re.compile(
    rf"(?<!\w)(?:(?:{_MILK_WORDS})\s+(?:de\s+|d['’]\s*|di\s+|da\s+|do\s+|of\s+|aus\s+)({_PLANT_MILK_KEYS_RE})|"
    rf"(?:{_BUTTER_WORDS})\s+(?:de\s+|d['’]\s*|di\s+|da\s+|do\s+|of\s+|aus\s+)({_PLANT_ALL_KEYS_RE}))(?!\w)",
    re.I,
)
# Malay/Indonesian postpositional ONLY: "mentega koko", "susu kedelai", "susu kacang soya", "susu kelapa", "susu badam"
PLANT_POST_RE = re.compile(
    rf"(?<!\w)(?:susu\s+(?:kacang\s+)?({_PLANT_MILK_KEYS_RE})|mentega\s+(?:kacang\s+)?({_PLANT_ALL_KEYS_RE}))(?!\w)",
    re.I,
)
# e.g. "Sojamilch", "Mandelmilch", "Hafermilch", "Kokosmilch", "Reismilch", "Kakaobutter", "Kokosbutter", "Erdnussbutter", "Sheabutter"
PLANT_COMPOUND_RE = re.compile(
    r"(?<!\w)(soja|mandel|hafer|kokos|kokosnuss|reis|kakao|erdnuss|cashew|haselnuss|shea|karit[eé])"
    r"(milch|butter|sahne|creme|joghurt|drink)(?!\w)",
    re.I,
)
# Russian adjective + milk/butter: "кокосовое молоко", "миндальное молоко", "соевое молоко", "овсяное молоко", "какао масло", "масло какао"
PLANT_RU_RE = re.compile(
    r"(?<!\w)(кокосов\w*|миндальн\w*|соев\w*|овсян\w*|рисов\w*|какао)\s+(?:молоко|молока|масло|масла)(?!\w)",
    re.I,
)
# Turkish: "badem sütü", "soya sütü", "yulaf sütü", "hindistan cevizi sütü", "kakao yağı"
PLANT_TR_RE = re.compile(
    r"(?<!\w)(badem|soya|yulaf|hindistan\s+cevizi|pirinç|fındık|kakao)\s+(?:süt\w*|yağ\w*)(?!\w)",
    re.I,
)
# CJK/Korean plant milks & cocoa butter
PLANT_CJK_PATTERNS: List[Tuple[str, Optional[str], str]] = [
    ("可可脂", "cocoa", "cocoa butter"),
    ("ココアバター", "cocoa", "cocoa butter"),
    ("カカオバター", "cocoa", "cocoa butter"),
    ("코코아버터", "cocoa", "cocoa butter"),
    ("椰奶", "coconut", "coconut milk"),
    ("椰浆", "coconut", "coconut milk"),
    ("椰漿", "coconut", "coconut milk"),
    ("豆浆", "soybean", "soy milk"),
    ("豆漿", "soybean", "soy milk"),
    ("豆奶", "soybean", "soy milk"),
    ("豆乳", "soybean", "soy milk"),
    ("杏仁奶", "almond", "almond milk"),
    ("燕麦奶", "oats", "oat milk"),
    ("燕麥奶", "oats", "oat milk"),
    ("ココナッツミルク", "coconut", "coconut milk"),
    ("アーモンドミルク", "almond", "almond milk"),
    ("オーツミルク", "oats", "oat milk"),
    ("ライスミルク", "rice", "rice milk"),
    ("두유", "soybean", "soy milk"),
    ("코코넛밀크", "coconut", "coconut milk"),
    ("아몬드밀크", "almond", "almond milk"),
    ("귀리우유", "oats", "oat milk"),
    ("حليب جوز الهند", "coconut", "coconut milk"),
    ("حليب اللوز", "almond", "almond milk"),
    ("حليب الصويا", "soybean", "soy milk"),
    ("حليب الشوفان", "oats", "oat milk"),
    ("زبدة الكاكاو", "cocoa", "cocoa butter"),
    ("زبدة كاكاو", "cocoa", "cocoa butter"),
]


# ---------------------------------------------------------------------------
# Korean particle list (A-H4)
# ---------------------------------------------------------------------------
KOREAN_PARTICLES = sorted(
    [
        "입니다", "에서", "으로", "이나", "이라", "함유", "포함",
        "이", "가", "은", "는", "을", "를", "의", "와", "과", "도", "만", "에", "로", "나", "라",
    ],
    key=len,
    reverse=True,
)

# Arabic clitic prefixes (A-H4)
ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")

# Turkish inflectional suffixes & privative negation suffixes (A-H4)
TURKISH_NEG_SUFFIXES = ("sız", "siz", "suz", "süz")
TURKISH_INFLECT_SUFFIXES = sorted(
    [
        "ları", "leri", "lar", "ler", "dan", "den", "tan", "ten",
        "nın", "nin", "nun", "nün", "lı", "li", "lu", "lü",
        "da", "de", "ta", "te", "ın", "in", "un", "ün",
        "ya", "ye", "ı", "i", "u", "ü", "a", "e",
    ],
    key=len,
    reverse=True,
)


@dataclass
class MatchSpan:
    start: int
    end: int
    term: str
    canonical_key: str
    entry: Dict[str, Any]
    is_harmless: bool
    uncertain: bool = False
    negated: bool = False
    via_morphology: bool = False
    english_gloss: str = ""


def _boundary_ok(text: str, start: int, end: int, lang: str) -> bool:
    """Combining-mark-aware boundary check with Korean particle awareness."""
    if lang in UNSPACED_LANGS:
        # For Thai, never cut before a combining vowel/tone mark
        if end < len(text) and unicodedata.category(text[end]) in ("Mn", "Mc"):
            return False
        return True

    if start > 0 and is_word_char(text[start - 1]):
        return False

    if end < len(text) and is_word_char(text[end]):
        # Korean: allow term followed immediately by a known particle + boundary
        if lang == "ko":
            rest = text[end:]
            for p in KOREAN_PARTICLES:
                if rest.startswith(p):
                    after_p = end + len(p)
                    if after_p >= len(text) or not is_word_char(text[after_p]):
                        return True
        return False

    return True


def _has_occupied(mask: List[bool], start: int, end: int) -> bool:
    return any(mask[start:end])


def _mark_occupied(mask: List[bool], start: int, end: int) -> None:
    for i in range(start, end):
        mask[i] = True


def _resolve_plant_key(raw_plant: str) -> Optional[str]:
    low = raw_plant.lower().strip()
    if low in PLANT_WORDS:
        return PLANT_WORDS[low]
    folded = strip_latin_accents(low)
    if folded in PLANT_WORDS:
        return PLANT_WORDS[folded]
    # Russian stems
    if low.startswith("кокос"):
        return "coconut"
    if low.startswith("миндал"):
        return "almond"
    if low.startswith("соев"):
        return "soybean"
    if low.startswith("овсян"):
        return "oats"
    if low.startswith("рисов"):
        return "rice"
    return None


def _match_plant_milks(text: str, mask: List[bool], lang: str) -> List[MatchSpan]:
    """Match plant milks & non-dairy butters first and mask their spans so cow_milk never fires (B-M8)."""
    spans: List[MatchSpan] = []

    def _emit(s: int, e: int, plant_key: Optional[str], gloss_override: str = "") -> None:
        if _has_occupied(mask, s, e):
            return
        _mark_occupied(mask, s, e)
        matched_txt = text[s:e]
        ck = plant_key if plant_key else "ingredient_not_allergen"
        is_h = plant_key is None
        gloss = gloss_override or (f"{plant_key.replace('_', ' ')} product" if plant_key else matched_txt)
        spans.append(MatchSpan(
            start=s,
            end=e,
            term=matched_txt,
            canonical_key=ck,
            entry={
                "term": matched_txt,
                "canonical_key": ck,
                "confidence": "high",
                "reviewed": True,
                "source": "plant_milk_rule",
                "english_gloss": gloss,
            },
            is_harmless=is_h,
            english_gloss=gloss,
        ))

    # 1. CJK / Arabic fixed plant milk phrases
    folded_ar = fold_arabic(text) if lang in ("ar", "ur") else text
    for phrase, pkey, gloss in PLANT_CJK_PATTERNS:
        target = folded_ar if any("\u0600" <= c <= "\u06FF" for c in phrase) else text
        idx = target.find(phrase)
        while idx != -1:
            end_idx = idx + len(phrase)
            if end_idx <= len(text):
                _emit(idx, end_idx, pkey, gloss)
            idx = target.find(phrase, idx + 1)

    # 2. Prepositional / postpositional / compound / Russian / Turkish plant milks
    for rx in (PLANT_PREP_RE, PLANT_POST_RE, PLANT_COMPOUND_RE, PLANT_RU_RE, PLANT_TR_RE):
        for m in rx.finditer(text):
            plant_part = next((g for g in m.groups() if g), "")
            if not plant_part:
                continue
            pkey = _resolve_plant_key(plant_part)
            # Only treat as plant milk/butter if we matched a known plant word
            if pkey is not None or strip_latin_accents(plant_part.lower()) in ("shea", "karite"):
                _emit(m.start(), m.end(), pkey)

    return spans


class LangTermIndex:
    """Pre-indexed glossary for one language supporting fast longest-match with span masking."""

    def __init__(self, lang: str, lang_dict: Dict[str, Dict[str, Any]]):
        self.lang = lang
        self.lang_dict = lang_dict
        self.unspaced = lang in UNSPACED_LANGS
        self.allow_1char = lang in CJK_SINGLE_CHAR_LANGS

        # Build sorted terms list (longest first). Include BOTH allergen and harmless entries!
        # Also keep accent-folded lookup for Latin languages and folded lookup for Arabic.
        self.entries: List[Tuple[str, Dict[str, Any]]] = []
        self.folded_map: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        self.harmless_exact: Set[str] = set()
        self.allergen_single_words: Dict[str, Dict[str, Any]] = {}

        for norm_term, rec in lang_dict.items():
            if not norm_term:
                continue
            min_len = 1 if self.allow_1char else 2
            if len(norm_term) < min_len:
                continue
            ck = rec.get("canonical_key") or "ingredient_not_allergen"
            self.entries.append((norm_term, rec))
            if ck == "ingredient_not_allergen":
                self.harmless_exact.add(norm_term)
                if lang in LATIN_LANGS:
                    self.harmless_exact.add(strip_latin_accents(norm_term))
            else:
                if " " not in norm_term:
                    self.allergen_single_words[norm_term] = rec
                    if lang in LATIN_LANGS:
                        folded_w = strip_latin_accents(norm_term)
                        self.allergen_single_words.setdefault(folded_w, rec)
                    elif lang in ("ar", "ur"):
                        self.allergen_single_words.setdefault(fold_arabic(norm_term), rec)

            if lang in LATIN_LANGS:
                f = strip_latin_accents(norm_term)
                if f and f != norm_term and f not in lang_dict:
                    # Prefer allergen over harmless if collision on folded form
                    if f not in self.folded_map or (
                        self.folded_map[f][1].get("canonical_key") == "ingredient_not_allergen"
                        and ck != "ingredient_not_allergen"
                    ):
                        self.folded_map[f] = (norm_term, rec)
            elif lang in ("ar", "ur"):
                f = fold_arabic(norm_term)
                if f and f != norm_term and f not in lang_dict:
                    self.folded_map.setdefault(f, (norm_term, rec))

        # Sort by length descending, allergen slightly before harmless on exact tie
        self.entries.sort(
            key=lambda kv: (-len(kv[0]), 1 if kv[1].get("canonical_key") == "ingredient_not_allergen" else 0)
        )
        # Partition by first character for fast scanning
        self.by_first: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for term, rec in self.entries:
            self.by_first.setdefault(term[0], []).append((term, rec))

        self.folded_by_first: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for fterm, (_orig, rec) in sorted(self.folded_map.items(), key=lambda kv: -len(kv[0])):
            self.folded_by_first.setdefault(fterm[0], []).append((fterm, rec))

    def match_spans(self, text: str, *, ocr_mode: bool = False) -> List[MatchSpan]:
        """
        Scan `text` and return non-overlapping longest-match spans across BOTH
        allergen and harmless entries, plus morphological & OCR-fuzzy matches.
        """
        if not text:
            return []

        low = text.lower()
        n = len(low)
        mask = [False] * n
        spans: List[MatchSpan] = []

        # Step 1: Plant milks & non-dairy butters (B-M8) — mask before cow_milk can fire
        spans.extend(_match_plant_milks(text, mask, self.lang))

        # Step 2: Exact longest-match-first across all glossary entries (allergen + harmless)
        # Iterate candidate positions using first-char index for O(n * small_k) speed!
        # We collect all valid candidate matches first, then greedily accept longest-first!
        candidates: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for i, ch in enumerate(low):
            if mask[i]:
                continue
            bucket = self.by_first.get(ch)
            if not bucket:
                continue
            for term, rec in bucket:
                tlen = len(term)
                end = i + tlen
                if end > n:
                    continue
                if low[i:end] != term:
                    continue
                if _boundary_ok(low, i, end, self.lang):
                    candidates.append((i, end, term, rec))

        # Also check accent-folded (Latin) or alef/harakat-folded (Arabic) candidates
        if self.folded_by_first and self.lang in LATIN_LANGS:
            folded_low = strip_latin_accents(low)
            if len(folded_low) == n:
                for i, ch in enumerate(folded_low):
                    if mask[i]:
                        continue
                    bucket = self.folded_by_first.get(ch)
                    if not bucket:
                        continue
                    for fterm, rec in bucket:
                        tlen = len(fterm)
                        end = i + tlen
                        if end > n:
                            continue
                        if folded_low[i:end] == fterm and _boundary_ok(folded_low, i, end, self.lang):
                            candidates.append((i, end, fterm, rec))
        elif self.lang in ("ar", "ur") and self.folded_by_first:
            folded_low = fold_arabic(low)
            if len(folded_low) == n:
                for i, ch in enumerate(folded_low):
                    if mask[i]:
                        continue
                    bucket = self.folded_by_first.get(ch)
                    if not bucket:
                        continue
                    for fterm, rec in bucket:
                        tlen = len(fterm)
                        end = i + tlen
                        if end > n:
                            continue
                        if folded_low[i:end] == fterm and _boundary_ok(folded_low, i, end, self.lang):
                            candidates.append((i, end, fterm, rec))

        # Sort candidates by span length descending, then start ascending, then non-harmless before harmless
        candidates.sort(
            key=lambda c: (
                -(c[1] - c[0]),
                c[0],
                1 if c[3].get("canonical_key") == "ingredient_not_allergen" else 0,
            )
        )

        for s, e, term, rec in candidates:
            if _has_occupied(mask, s, e):
                continue
            _mark_occupied(mask, s, e)
            ck = rec.get("canonical_key") or "ingredient_not_allergen"
            # Turkish bare 'fıstık' -> peanut AND pistachio (uncertain)
            if self.lang == "tr" and strip_latin_accents(term) == "fistik":
                spans.append(MatchSpan(
                    start=s, end=e, term=text[s:e], canonical_key="peanut",
                    entry=rec, is_harmless=False, uncertain=True, english_gloss="peanut or pistachio",
                ))
                spans.append(MatchSpan(
                    start=s, end=e, term=text[s:e], canonical_key="pistachio",
                    entry=rec, is_harmless=False, uncertain=True, english_gloss="peanut or pistachio",
                ))
                continue
            spans.append(MatchSpan(
                start=s,
                end=e,
                term=text[s:e],
                canonical_key=ck,
                entry=rec,
                is_harmless=(ck == "ingredient_not_allergen"),
                english_gloss=rec.get("english_gloss") or ("" if ck == "ingredient_not_allergen" else ck.replace("_", " ")),
            ))

        # Step 3: Per-language morphological matching on unmasked tokens (A-H4)
        spans.extend(self._match_morphology(text, low, mask))

        # Step 4: OCR-only within-language 1-edit fuzzy matching on unmasked tokens (9.2)
        if ocr_mode:
            spans.extend(self._match_ocr_fuzzy(text, low, mask))

        spans.sort(key=lambda sp: (sp.start, -sp.end))
        return spans

    def _iter_unmasked_tokens(self, text: str, mask: List[bool]) -> List[Tuple[int, int, str]]:
        """Yield (start, end, token) for contiguous word-char runs that are completely unmasked."""
        out: List[Tuple[int, int, str]] = []
        n = len(text)
        i = 0
        while i < n:
            if not is_word_char(text[i]):
                i += 1
                continue
            j = i + 1
            while j < n and is_word_char(text[j]):
                j += 1
            if not _has_occupied(mask, i, j):
                out.append((i, j, text[i:j]))
            i = j
        return out

    def _match_morphology(self, text: str, low: str, mask: List[bool]) -> List[MatchSpan]:
        out: List[MatchSpan] = []

        if self.lang == "de":
            # German compound matching: prefix, suffix, or linking element (s, n, en, e) for allergen terms >= 4 chars
            de_allergens = [
                (t, r) for t, r in self.allergen_single_words.items()
                if len(t) >= 4 and r.get("canonical_key") != "ingredient_not_allergen"
            ]
            de_allergens.sort(key=lambda kv: -len(kv[0]))
            for s, e, tok in self._iter_unmasked_tokens(low, mask):
                if len(tok) < 6 or tok in self.harmless_exact or strip_latin_accents(tok) in self.harmless_exact:
                    continue
                matched_keys: Set[str] = set()
                # Scan left-to-right for compound parts inside `tok`
                for term, rec in de_allergens:
                    ck = rec.get("canonical_key")
                    if not ck or ck in matched_keys:
                        continue
                    idx = tok.find(term)
                    if idx == -1:
                        continue
                    # Accept prefix (idx == 0), suffix (idx + len == len(tok)), or after valid linking element
                    end_rel = idx + len(term)
                    valid = False
                    if idx == 0 or end_rel == len(tok):
                        valid = True
                    elif idx >= 4:
                        valid = True
                    if valid:
                        matched_keys.add(ck)
                        out.append(MatchSpan(
                            start=s, end=e, term=text[s:e], canonical_key=ck,
                            entry=rec, is_harmless=False, via_morphology=True,
                            english_gloss=ck.replace("_", " "),
                        ))
                if matched_keys:
                    _mark_occupied(mask, s, e)

        elif self.lang == "ar":
            # Arabic clitic prefix stripping on unmasked tokens AND multi-word spans (e.g. والفول السوداني, بالحليب, وبيض)
            tokens = self._iter_unmasked_tokens(low, mask)
            # First check 2-token phrases where first token has clitic prefix (e.g. والفول السوداني -> فول سوداني)
            for idx in range(len(tokens)):
                s1, e1, t1 = tokens[idx]
                if _has_occupied(mask, s1, e1):
                    continue
                f1 = fold_arabic(t1)
                stems1 = [f1]
                for p in ARABIC_PREFIXES:
                    if f1.startswith(p) and len(f1) - len(p) >= 2:
                        stems1.append(f1[len(p):])

                # Try 2-word phrase first (with or without 'ال' on second word)
                matched_2 = False
                if idx + 1 < len(tokens):
                    s2, e2, t2 = tokens[idx + 1]
                    if s2 - e1 <= 2 and not _has_occupied(mask, s2, e2):
                        f2 = fold_arabic(t2)
                        stems2 = [f2]
                        if f2.startswith("ال") and len(f2) > 3:
                            stems2.append(f2[2:])
                        for st1 in stems1:
                            for st2 in stems2:
                                cand = f"{st1} {st2}"
                                rec = self.lang_dict.get(cand) or (self.folded_map.get(cand)[1] if cand in self.folded_map else None)
                                if rec and rec.get("canonical_key") != "ingredient_not_allergen":
                                    _mark_occupied(mask, s1, e2)
                                    ck = rec["canonical_key"]
                                    out.append(MatchSpan(
                                        start=s1, end=e2, term=text[s1:e2], canonical_key=ck,
                                        entry=rec, is_harmless=False, via_morphology=True,
                                        english_gloss=ck.replace("_", " "),
                                    ))
                                    matched_2 = True
                                    break
                            if matched_2:
                                break
                if matched_2:
                    continue

                # Single-word clitic stem match
                for st1 in stems1:
                    rec = self.allergen_single_words.get(st1) or self.lang_dict.get(st1)
                    if rec and rec.get("canonical_key") != "ingredient_not_allergen":
                        _mark_occupied(mask, s1, e1)
                        ck = rec["canonical_key"]
                        out.append(MatchSpan(
                            start=s1, end=e1, term=text[s1:e1], canonical_key=ck,
                            entry=rec, is_harmless=False, via_morphology=True,
                            english_gloss=ck.replace("_", " "),
                        ))
                        break

        elif self.lang == "ko":
            # Glued Korean longest-match across unmasked Hangul runs (e.g. 우유밀가루, 땅콩이함유된)
            ko_allergens = [
                (t, r) for t, r in self.entries
                if r.get("canonical_key") != "ingredient_not_allergen"
            ]
            for s, e, tok in self._iter_unmasked_tokens(low, mask):
                # Strip trailing particle from token if present
                sub_mask = [False] * len(tok)
                for term, rec in ko_allergens:
                    if len(term) < 1:
                        continue
                    pos = tok.find(term)
                    while pos != -1:
                        end_p = pos + len(term)
                        if not any(sub_mask[pos:end_p]):
                            for k in range(pos, end_p):
                                sub_mask[k] = True
                            ck = rec["canonical_key"]
                            out.append(MatchSpan(
                                start=s + pos, end=s + end_p, term=text[s + pos:s + end_p],
                                canonical_key=ck, entry=rec, is_harmless=False, via_morphology=True,
                                english_gloss=ck.replace("_", " "),
                            ))
                        pos = tok.find(term, pos + 1)
                if any(sub_mask):
                    _mark_occupied(mask, s, e)

        elif self.lang == "tr":
            # Turkish suffix stripping & privative -sız/-siz/-suz/-süz negation
            for s, e, tok in self._iter_unmasked_tokens(low, mask):
                if len(tok) < 4 or tok in self.harmless_exact:
                    continue
                # Check privative negation first (e.g. sütsüz -> cow_milk negated, glutensiz -> wheat negated)
                is_neg = False
                stem = tok
                for nsuf in TURKISH_NEG_SUFFIXES:
                    if tok.endswith(nsuf) and len(tok) - len(nsuf) >= 3:
                        cand = tok[:-len(nsuf)]
                        rec = self.lang_dict.get(cand) or self.allergen_single_words.get(strip_latin_accents(cand))
                        if rec and rec.get("canonical_key") != "ingredient_not_allergen":
                            _mark_occupied(mask, s, e)
                            out.append(MatchSpan(
                                start=s, end=e, term=text[s:e], canonical_key=rec["canonical_key"],
                                entry=rec, is_harmless=False, negated=True, via_morphology=True,
                                english_gloss=f"{rec['canonical_key'].replace('_', ' ')} free",
                            ))
                            is_neg = True
                            break
                if is_neg:
                    continue

                # Strip inflectional suffixes (up to 2 layers, e.g. fıstıklar -> fıstık, sütlü -> süt)
                cands = []
                cur = tok
                for _ in range(2):
                    stripped = False
                    for suf in TURKISH_INFLECT_SUFFIXES:
                        if cur.endswith(suf) and len(cur) - len(suf) >= 3:
                            cur = cur[:-len(suf)]
                            cands.append(cur)
                            stripped = True
                            break
                    if not stripped:
                        break
                for cand in cands:
                    # Handle Turkish consonant softening (fıstığı -> fıstık, balığı -> balık)
                    variants = [cand]
                    if cand.endswith("ğ"):
                        variants.append(cand[:-1] + "k")
                    if cand.endswith("d"):
                        variants.append(cand[:-1] + "t")
                    if cand.endswith("b"):
                        variants.append(cand[:-1] + "p")
                    matched_tr = False
                    for v in variants:
                        if strip_latin_accents(v) == "fistik":
                            _mark_occupied(mask, s, e)
                            rec = self.lang_dict.get("fıstık", {"term": "fıstık", "canonical_key": "peanut", "confidence": "low"})
                            out.append(MatchSpan(
                                start=s, end=e, term=text[s:e], canonical_key="peanut",
                                entry=rec, is_harmless=False, uncertain=True, via_morphology=True,
                                english_gloss="peanut or pistachio",
                            ))
                            out.append(MatchSpan(
                                start=s, end=e, term=text[s:e], canonical_key="pistachio",
                                entry=rec, is_harmless=False, uncertain=True, via_morphology=True,
                                english_gloss="peanut or pistachio",
                            ))
                            matched_tr = True
                            break
                        rec = self.lang_dict.get(v) or self.allergen_single_words.get(strip_latin_accents(v))
                        if rec and rec.get("canonical_key") != "ingredient_not_allergen":
                            _mark_occupied(mask, s, e)
                            ck = rec["canonical_key"]
                            out.append(MatchSpan(
                                start=s, end=e, term=text[s:e], canonical_key=ck,
                                entry=rec, is_harmless=False, via_morphology=True,
                                english_gloss=ck.replace("_", " "),
                            ))
                            matched_tr = True
                            break
                    if matched_tr:
                        break

        elif self.lang == "bn":
            # Bengali inflected genitive/plural/case suffixes (e.g. চিনাবাদামের -> চিনাবাদাম, দুধের -> দুধ, গমের -> গম)
            bn_suffixes = ("গুলোর", "গুলির", "গুলো", "গুলি", "দের", "ের", "র", "কে", "তে", "ে")
            for s, e, tok in self._iter_unmasked_tokens(low, mask):
                if len(tok) < 3 or tok in self.harmless_exact:
                    continue
                for suf in bn_suffixes:
                    if tok.endswith(suf) and len(tok) - len(suf) >= 2:
                        stem = tok[:-len(suf)]
                        rec = self.lang_dict.get(stem) or self.allergen_single_words.get(stem)
                        if rec and rec.get("canonical_key") != "ingredient_not_allergen":
                            _mark_occupied(mask, s, e)
                            ck = rec["canonical_key"]
                            out.append(MatchSpan(
                                start=s, end=e, term=text[s:e], canonical_key=ck,
                                entry=rec, is_harmless=False, via_morphology=True,
                                english_gloss=ck.replace("_", " "),
                            ))
                            break

        return out

    def _match_ocr_fuzzy(self, text: str, low: str, mask: List[bool]) -> List[MatchSpan]:
        """OCR-only within-language 1-edit fuzzy match on unmasked tokens -> uncertain."""
        out: List[MatchSpan] = []
        min_len = 5 if self.lang in LATIN_LANGS else 4

        # Special known OCR visual confusion pairs (short foreign words)
        ocr_specials: Dict[str, Dict[str, str]] = {
            "fr": {"blue": "wheat", "ble": "wheat", "la1t": "cow_milk"},
        }
        lang_specials = ocr_specials.get(self.lang, {})

        tokens = self._iter_unmasked_tokens(low, mask)

        # Also check 2-word Arabic OCR typos (e.g. 'فول سودانيء' -> 'فول سوداني', even if 'فول' matched harmless)
        if self.lang in ("ar", "ur"):
            multi_ar = [
                (fold_arabic(t), r) for t, r in self.entries
                if " " in t and r.get("canonical_key") != "ingredient_not_allergen"
            ]
            # Extract all contiguous word-char tokens (not just unmasked)
            all_toks = self._iter_unmasked_tokens(low, [False] * len(low))
            for idx in range(len(all_toks) - 1):
                s1, e1, t1 = all_toks[idx]
                s2, e2, t2 = all_toks[idx + 1]
                if s2 - e1 > 2:
                    continue
                # At least one token must be unmasked (so we don't re-match already-matched allergen phrases)
                if _has_occupied(mask, s1, e1) and _has_occupied(mask, s2, e2):
                    continue
                pair = fold_arabic(f"{t1} {t2}")
                for cand_t, rec in multi_ar:
                    if abs(len(pair) - len(cand_t)) <= 1 and _edit_distance_le1(pair, cand_t):
                        _mark_occupied(mask, s1, e2)
                        ck = rec["canonical_key"]
                        out.append(MatchSpan(
                            start=s1, end=e2, term=text[s1:e2], canonical_key=ck,
                            entry=rec, is_harmless=False, uncertain=True,
                            english_gloss=ck.replace("_", " "),
                        ))
                        break

        for s, e, tok in tokens:
            if _has_occupied(mask, s, e):
                continue
            if tok in self.harmless_exact:
                continue
            if tok in lang_specials:
                ck = lang_specials[tok]
                _mark_occupied(mask, s, e)
                out.append(MatchSpan(
                    start=s, end=e, term=text[s:e], canonical_key=ck,
                    entry={"term": tok, "canonical_key": ck, "confidence": "low", "source": "ocr_fuzzy"},
                    is_harmless=False, uncertain=True, english_gloss=ck.replace("_", " "),
                ))
                continue
            if len(tok) < min_len:
                continue
            norm_tok = fold_arabic(tok) if self.lang in ("ar", "ur") else strip_latin_accents(tok)
            for cand_w, rec in self.allergen_single_words.items():
                if len(cand_w) < min_len:
                    continue
                if abs(len(norm_tok) - len(cand_w)) <= 1 and _edit_distance_le1(norm_tok, cand_w):
                    _mark_occupied(mask, s, e)
                    ck = rec["canonical_key"]
                    out.append(MatchSpan(
                        start=s, end=e, term=text[s:e], canonical_key=ck,
                        entry=rec, is_harmless=False, uncertain=True,
                        english_gloss=ck.replace("_", " "),
                    ))
                    break

        return out


# Cache LangTermIndex instances by (lang, id(lang_dict))
_INDEX_CACHE: Dict[Tuple[str, int], LangTermIndex] = {}


def get_term_index(lang: str, lang_dict: Dict[str, Dict[str, Any]]) -> LangTermIndex:
    key = (lang, id(lang_dict))
    idx = _INDEX_CACHE.get(key)
    if idx is None:
        idx = LangTermIndex(lang, lang_dict)
        _INDEX_CACHE[key] = idx
    return idx


def clear_term_index_cache() -> None:
    _INDEX_CACHE.clear()
