"""
Ingredient-label parser (AllerScan v3 — Phase 2 & Phase 3).

parse_label(text) -> {canonical_allergen: {sources, confidence, kind, hidden, ...}}

  kind = "direct"   allergen is named ("wheat flour", "skim milk powder", "tahini")
         "derived"  hidden-allergen knowledge base ("natural flavour", "lecithin", "refined peanut oil")
         "trace"    precautionary label ("may contain traces of peanuts")
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Set, Tuple

import allergen_kb as kb
from allergen_kb import UMBRELLA_GROUPS, reverse_map, reverse_map_multi, term_key
from clause_logic import GLUTEN_CEREAL_KEYS, KIND_RANK, segment_clauses

# ---------------------------------------------------------------------------
# Homoglyph folding table (Cyrillic/Greek lookalikes mixed into Latin words)
# ---------------------------------------------------------------------------
_HOMOGLYPH_MAP = str.maketrans({
    # Cyrillic
    "а": "a", "А": "A", "е": "e", "Е": "E", "о": "o", "О": "O",
    "р": "p", "Р": "P", "с": "c", "С": "C", "х": "x", "Х": "X",
    "у": "y", "У": "Y", "і": "i", "І": "I", "к": "k", "К": "K",
    "м": "m", "М": "M", "т": "t", "Т": "T", "н": "h", "Н": "H",
    "в": "b", "В": "B",
    # Greek
    "α": "a", "Α": "A", "ε": "e", "Ε": "E", "ο": "o", "Ο": "O",
    "ρ": "p", "Ρ": "P", "κ": "k", "Κ": "K", "ι": "i", "Ι": "I",
    "τ": "t", "Τ": "T", "ν": "v", "Ν": "N",
})

# ---------------------------------------------------------------------------
# Hidden / Derived KB: term -> (allergens, confidence, optional extra metadata)
# ---------------------------------------------------------------------------
HIDDEN_KB: Dict[str, Tuple[List[str], str]] = {
    "natural_flavour": (["wheat", "cow_milk", "shrimp"], "medium"),
    "natural_flavor": (["wheat", "cow_milk", "shrimp"], "medium"),
    "natural_flavours": (["wheat", "cow_milk", "shrimp"], "medium"),
    "natural_flavors": (["wheat", "cow_milk", "shrimp"], "medium"),
    "spice_extract": (["mustard_seed", "celery"], "low"),
    "spice_extracts": (["mustard_seed", "celery"], "low"),
    "lecithin": (["soybean", "sunflower_seed", "chicken_egg"], "uncertain"),
    "lecithins": (["soybean", "sunflower_seed", "chicken_egg"], "uncertain"),
    "vegetable_protein": (["soybean", "wheat"], "medium"),
    "hydrolyzed_vegetable_protein": (["soybean", "wheat"], "medium"),
    "hydrolysed_vegetable_protein": (["soybean", "wheat"], "medium"),
    "malt": (["barley"], "medium"),
    "malt_extract": (["barley"], "medium"),
    "malt_flavouring": (["barley"], "medium"),
    "worcestershire_sauce": (["anchovy", "soybean"], "medium"),
    "caesar_dressing": (["anchovy", "chicken_egg"], "medium"),
    "oyster_sauce": (["oyster", "soybean", "wheat"], "high"),
    "nougat": (["hazelnut", "almond", "chicken_egg"], "medium"),
    "nougats": (["hazelnut", "almond", "chicken_egg"], "medium"),
    "praline": (["hazelnut"], "medium"),
    "marzipan": (["almond"], "high"),
    "tahini": (["sesame_seed"], "high"),
    "halva": (["sesame_seed"], "high"),
    "hummus": (["chickpea", "sesame_seed"], "high"),
    "pesto": (["cashew", "cow_milk"], "low"),
    "modified_starch": (["wheat", "corn"], "low"),
    "modified_starches": (["wheat", "corn"], "low"),
    "modified_food_starch": (["wheat", "corn"], "low"),
    "bouillon": (["celery", "cow_milk"], "low"),
    # A-H8 corrections:
    "poultry": (["chicken", "turkey"], "uncertain"),
    "cellophane_noodles": (["mung_bean"], "uncertain"),
    "glass_noodles": (["mung_bean"], "uncertain"),
    "pasta": (["wheat"], "medium"),
    "noodles": (["wheat"], "medium"),
    "noodle": (["wheat"], "medium"),
    "all_purpose_flour": (["wheat"], "medium"),
    "maltodextrin": (["corn"], "uncertain"),
    "dextrose": (["corn"], "uncertain"),
    "rennet": (["cow_milk"], "uncertain"),
    "glucose_syrup": (["corn", "wheat"], "uncertain"),
    "glucose_fructose_syrup": (["corn", "wheat"], "uncertain"),
}

# Umbrella phrase triggers -> (group_name, kind, confidence)
UMBRELLA_PHRASES: Dict[str, Tuple[str, str, str]] = {
    "fish": ("fish", "direct", "medium"),
    "white_fish": ("fish", "direct", "medium"),
    "fish_fillet": ("fish", "direct", "medium"),
    "fish_fillets": ("fish", "direct", "medium"),
    "fish_fingers": ("fish", "direct", "medium"),
    "fish_finger": ("fish", "direct", "medium"),
    "fish_curry": ("fish", "direct", "medium"),
    "fish_cake": ("fish", "direct", "medium"),
    "fish_cakes": ("fish", "direct", "medium"),
    "fishcake": ("fish", "direct", "medium"),
    "fishcakes": ("fish", "direct", "medium"),
    "fish_gelatin": ("fish", "direct", "medium"),
    "fish_gelatine": ("fish", "direct", "medium"),
    "fish_oil": ("fish", "derived", "medium"),
    "fish_sauce": ("fish", "direct", "medium"),
    # Missing everyday fish species mapped to fish umbrella when not in 25-species KB
    "hake": ("fish", "direct", "medium"),
    "whiting": ("fish", "direct", "medium"),
    "plaice": ("fish", "direct", "medium"),
    "turbot": ("fish", "direct", "medium"),
    "monkfish": ("fish", "direct", "medium"),
    "ling": ("fish", "direct", "medium"),
    "conger": ("fish", "direct", "medium"),
    # Crustaceans / molluscs / shellfish
    "crustacean": ("crustacean", "direct", "medium"),
    "crustaceans": ("crustacean", "direct", "medium"),
    "mollusc": ("mollusc", "direct", "medium"),
    "molluscs": ("mollusc", "direct", "medium"),
    "mollusk": ("mollusc", "direct", "medium"),
    "mollusks": ("mollusc", "direct", "medium"),
    "shellfish": ("shellfish", "direct", "medium"),
    "shellfishes": ("shellfish", "direct", "medium"),
    # Tree nuts / nuts / seeds / seafood / legumes
    "tree_nut": ("tree_nuts", "derived", "medium"),
    "tree_nuts": ("tree_nuts", "derived", "medium"),
    "nuts": ("nuts", "derived", "uncertain"),
    "nut_butter": ("nuts", "derived", "uncertain"),
    "nut_butters": ("nuts", "derived", "uncertain"),
    "seeds": ("seeds", "direct", "medium"),
    "seafood": ("seafood", "derived", "uncertain"),
    "dal": ("legumes", "derived", "uncertain"),
    "toor_dal": ("legumes", "derived", "uncertain"),
    "arhar_dal": ("legumes", "derived", "uncertain"),
    "dhal": ("legumes", "derived", "uncertain"),
    "daal": ("legumes", "derived", "uncertain"),
    "butter_bean": ("legumes", "derived", "uncertain"),
    "butter_beans": ("legumes", "derived", "uncertain"),
}

# Special multi-allergen or annotated phrases
SPECIAL_PHRASES: Dict[str, List[Tuple[str, str, str, Optional[str], bool]]] = {
    # phrase -> list of (allergen_key, kind, confidence, note, only_if_in_profile)
    "milk_chocolate": [
        ("cocoa", "direct", "high", None, False),
        ("cow_milk", "direct", "high", None, False),
    ],
    "white_chocolate": [
        ("cocoa", "direct", "high", None, False),
        ("cow_milk", "direct", "high", None, False),
    ],
    "hazelnut_spread": [
        ("cocoa", "direct", "high", None, False),
        ("hazelnut", "derived", "uncertain", None, False),
    ],
    "chocolate_spread": [
        ("cocoa", "direct", "high", None, False),
        ("hazelnut", "derived", "uncertain", None, False),
    ],
    "cocoa_butter": [
        ("cocoa", "derived", "low", "Cocoa butter is fat; low protein. Ask your doctor.", True),
    ],
    "cacao_butter": [
        ("cocoa", "derived", "low", "Cocoa butter is fat; low protein. Ask your doctor.", True),
    ],
    "surimi": [
        ("pollock", "derived", "high", None, False),
        ("crab", "derived", "high", None, False),
        ("chicken_egg", "derived", "uncertain", "Surimi is sometimes bound with egg white.", False),
    ],
    "lactose": [
        ("cow_milk", "derived", "low", "Lactose is a sugar. Milk allergy is about milk protein. Trace protein is possible.", False),
    ],
    "lactulose": [
        ("cow_milk", "derived", "low", "Lactose is a sugar. Milk allergy is about milk protein. Trace protein is possible.", False),
    ],
    "tagatose": [
        ("cow_milk", "derived", "low", "Lactose is a sugar. Milk allergy is about milk protein. Trace protein is possible.", False),
    ],
    "cream_of_wheat": [
        ("wheat", "direct", "high", None, False),
    ],
    "cream_of_coconut": [
        ("coconut", "direct", "high", None, False),
    ],
    "cream_of_rice": [
        ("rice", "direct", "high", None, False),
    ],
    "egg_plant": [
        ("eggplant", "direct", "high", None, False),
    ],
    "egg_plants": [
        ("eggplant", "direct", "high", None, False),
    ],
}

# Plant & animal composition rules (A-H8)
PLANT_BASES: Dict[str, str] = {
    "soy": "soybean", "soya": "soybean", "soybean": "soybean",
    "almond": "almond", "oat": "oats", "oats": "oats",
    "rice": "rice", "coconut": "coconut", "hazelnut": "hazelnut",
    "cashew": "cashew", "pea": "pea", "hemp": "hemp_seed",
    "macadamia": "macadamia_nut", "walnut": "english_walnut",
    "pistachio": "pistachio", "peanut": "peanut", "sunflower": "sunflower_seed",
    "sesame": "sesame_seed",
}
PLANT_DAIRY_HEADS: Set[str] = {
    "milk", "cream", "butter", "yogurt", "yoghurt", "cheese", "drink", "beverage", "protein",
}
ANIMAL_MILK_BASES: Dict[str, str] = {
    "sheep": "sheep_milk", "sheeps": "sheep_milk", "ewe": "sheep_milk",
    "goat": "goat_milk", "goats": "goat_milk",
    "buffalo": "buffalo_milk", "water_buffalo": "buffalo_milk",
    "camel": "camel_milk", "yak": "yak_milk",
    "mare": "mare_milk", "donkey": "donkey_milk",
    "cow": "cow_milk", "cows": "cow_milk",
}
ANIMAL_DAIRY_HEADS: Set[str] = {"milk", "cheese", "butter", "yogurt", "yoghurt", "cream", "mozzarella"}

# Kept for backwards compatibility with any external caller referencing PLANT_PHRASES
PLANT_PHRASES = {
    "oat_milk": "oats", "oat_drink": "oats", "rice_milk": "rice", "almond_milk": "almond",
    "cashew_milk": "cashew", "hazelnut_milk": "hazelnut", "pea_milk": "pea",
    "pea_protein": "pea", "hemp_milk": "hemp_seed", "macadamia_milk": "macadamia_nut",
    "soy_milk": "soybean", "soya_milk": "soybean", "coconut_milk": "coconut",
}

IGNORE_PHRASES: Set[str] = {
    "shea_butter", "cream_of_tartar", "cream_soda", "cream_cracker", "cream_crackers",
    "nutmeg", "butternut", "butternut_squash", "butter_lettuce", "butter_fruit",
    "egg_free", "milk_free",
    "milk_thistle", "milk_thistle_extract", "milkthistle",
    "egg_replacer", "egg_substitute", "egg_substitutes",
    "water_chestnut", "water_chestnuts", "horse_chestnut", "horse_chestnuts",
    "sweet_potato", "sweet_potatoes", "yam", "yams",
    "anise", "aniseed",
    "microbial_rennet", "vegetable_rennet",
    "milky_way",
}

# One-word terms in the synonym map that are too ambiguous on a food label
AMBIGUOUS_SINGLE: Set[str] = {
    "ray", "rays", "sole", "date", "perch", "bass", "hen", "hog", "pig", "cattle",
    "swine", "horse", "broiler", "groats", "tsp", "tvp", "half", "mung", "sepia",
    "helix", "ambrosia", "koi", "dorado", "kasha",
}

TRIGGER = (
    r"(?:may|might|could|can)\s+contain|traces?\s+of|"
    r"(?:produced|processed|made|manufactured|packed|packaged|handled)\s+(?:in|on)\s+[^.;\n]*?"
    r"(?:facility|factory|plant|equipment|line)|"
    r"lines?\s+that\s+also\s+(?:handle|process)|"
    r"equipment\s+(?:also\s+used\s+for|shared\s+with)|"
    r"(?:shared|same)\s+(?:equipment|line|lines|facility|factory|plant)"
)
TRACE_RE = re.compile(rf"(?:{TRIGGER})[^.;\n]*", re.I)

# C-H7: multi-word X-free
FREE_RE = re.compile(
    r"\b(?:[a-z]+(?:'[a-z]+)?\s+){0,2}[a-z]+(?:'[a-z]+)?-free\b"
    r"|\b[a-z]+(?:'[a-z]+)?\s+free\b",
    re.I,
)

# C-H7 & A-H8: negative-modifier substitutes (dairy/egg & meat)
SUBSTITUTE_DAIRY_EGG_RE = re.compile(
    r"\b(?:vegan|non[\s\-]dairy|dairy[\s\-]free|plant[\s\-]based)\s+"
    r"(?:(?:[a-z]+\s+){0,2})?"
    r"(?:milk|cheese|butter|cream|creamer|yogurt|yoghurt|mayo|mayonnaise|ice\s+cream|whey)\b",
    re.I,
)
SUBSTITUTE_EGG_RE = re.compile(
    r"\b(?:egg[\s\-]free\s+(?:mayo|mayonnaise|noodles|pasta|cake|bread)|egg\s+(?:replacer|substitute)s?)\b",
    re.I,
)
SUBSTITUTE_MEAT_RE = re.compile(
    r"\b(?:vegan|vegetarian|plant[\s\-]based|meat[\s\-]free)\s+"
    r"(?:sausage|sausages|ham|bacon|burger|burgers|beef|pork|chicken|turkey|duck|goose|lamb|mutton|"
    r"meat|mince|steak|nuggets|hot\s+dog|pepperoni|salami)\b",
    re.I,
)

PERCENT_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%")
REFINED_OIL_RE = re.compile(r"\b(?:highly\s+)?refined\b", re.I)
UNREFINED_OIL_RE = re.compile(r"\b(?:cold[\s\-]?pressed|expeller[\s\-]?pressed|expeller|unrefined|extra\s+virgin|virgin)\b", re.I)

# Compound phrases with 'and'/'&' protected before _segments() splits on 'and'/'&' (C-H6)
PROTECTED_AND_PHRASES = [
    (re.compile(r"\bhalf\s*(?:and|&|-and-)\s*half\b", re.I), "half_and_half"),
]

_LEX = dict(reverse_map())
_LEX.update({k: v for k, v in PLANT_PHRASES.items()})
_LEX_MULTI = reverse_map_multi()
_MAX_N = min(
    6,
    max(
        [k.count("_") + 1 for k in _LEX_MULTI]
        + [k.count("_") + 1 for k in HIDDEN_KB]
        + [k.count("_") + 1 for k in UMBRELLA_PHRASES]
        + [k.count("_") + 1 for k in SPECIAL_PHRASES]
        + [3]
    ),
)
_RANK = {"direct": 3, "derived": 2, "trace": 1}
_CONF_RANK = {"high": 3, "medium": 2, "low": 1, "uncertain": 0}

# Known single words for safe glued-word segmentation (A-M12)
_SEGMENT_VOCAB: Set[str] = set()
for _k in _LEX_MULTI:
    if "_" not in _k and len(_k) >= 3:
        _SEGMENT_VOCAB.add(_k)
_SEGMENT_VOCAB.update({
    "butter", "flour", "milk", "cream", "cheese", "cake", "cakes", "oil", "sauce",
    "paste", "powder", "protein", "starch", "syrup", "bread", "fish", "nut", "nuts",
    "seed", "seeds", "bean", "beans", "egg", "eggs", "soy", "soya", "wheat", "corn",
    "rice", "oat", "oats", "peanut", "almond", "cashew", "walnut", "hazelnut", "sesame",
    "mustard", "celery", "cocoa", "chocolate", "sugar", "salt", "water",
})
# Real compound dictionary words that must NEVER be segmented into fake parts
_NO_SEGMENT_WORDS: Set[str] = {
    "milkshake", "milkshakes", "pancake", "pancakes", "eggplant", "eggplants",
    "milkthistle", "butternut", "pineapple", "pineapples", "strawberry", "strawberries",
    "blackberry", "blackberries", "blueberry", "blueberries", "raspberry", "raspberries",
    "buckwheat", "grapefruit", "watermelon", "sunflower", "cornstarch", "buttermilk",
    "groundnut", "groundnuts", "earthnut", "earthnuts", "hazelnut", "hazelnuts",
    "chestnut", "chestnuts", "soybean", "soybeans", "chickpea", "chickpeas",
    "cuttlefish", "swordfish", "crayfish", "catfish", "shellfish", "seafood",
    "flatbread", "sourdough", "shortbread", "gingerbread", "cornbread",
}


def _normalize_text_and_deobfuscate(raw_text: str) -> Tuple[str, bool, bool]:
    """
    Unicode-normalize (NFKC), strip zero-width/variation selectors & inline emoji
    between letters, fold homoglyphs & Latin accents, and de-obfuscate split/dotted
    allergens (A-M12, A-M4).
    Returns: (cleaned_text, had_homoglyph, was_deobfuscated)
    """
    if not raw_text:
        return "", False, False

    s = unicodedata.normalize("NFKC", raw_text)
    # Strip zero-width & variation selectors
    s = re.sub(r"[\u200B-\u200F\uFEFF\u202A-\u202E\u2060-\u206F\uFE00-\uFE0F]", "", s)

    # Strip emoji / symbols embedded directly between letters (e.g. pe🥜anut -> peanut)
    s = re.sub(
        r"(?<=[A-Za-z])[\U0001F000-\U0001FAFF\u2600-\u27BF]+(?=[A-Za-z])",
        "",
        s,
    )

    # Detect and fold Cyrillic/Greek homoglyphs mixed into Latin words
    had_homoglyph = False
    if re.search(r"[A-Za-z]", s) and re.search(r"[\u0400-\u04FF\u0370-\u03FF]", s):
        s_folded = s.translate(_HOMOGLYPH_MAP)
        if s_folded != s:
            had_homoglyph = True
            s = s_folded

    # Accent fold (NFKD strip combining marks)
    nfkd = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")

    # De-obfuscation (A-M4):
    deobf = False
    # 1. Line-break hyphenation ("pea-\nnut") and hyphen+space ("pea- nut")
    s_new = re.sub(r"([A-Za-z]{2,})-\s*\n\s*([A-Za-z]{2,})", r"\1\2", s)
    if s_new != s:
        deobf = True
        s = s_new
    s_new = re.sub(r"\b([A-Za-z]{2,})-\s+([A-Za-z]{2,})\b", lambda m: (
        m.group(1) + m.group(2)
        if term_key(m.group(1) + m.group(2)) in _LEX_MULTI or (m.group(1) + m.group(2)).lower() in _SEGMENT_VOCAB
        else m.group(0)
    ), s)
    if s_new != s:
        deobf = True
        s = s_new

    # 2. Runs of >=4 single letters separated by spaces or dots ("p e a n u t", "p.e.a.n.u.t")
    def _join_spaced_letters(m: re.Match) -> str:
        nonlocal deobf
        joined = re.sub(r"[\s.]+", "", m.group(0))
        if len(joined) >= 4:
            deobf = True
            return joined
        return m.group(0)

    s = re.sub(r"(?<![A-Za-z])(?:[A-Za-z][\s.]){3,}[A-Za-z](?![A-Za-z])", _join_spaced_letters, s)

    # 3. Mid-word dot with no space ("pea.nut" -> "peanut")
    def _join_midword_dot(m: re.Match) -> str:
        nonlocal deobf
        cand = m.group(1) + m.group(2)
        if term_key(cand) in _LEX_MULTI or cand.lower() in _SEGMENT_VOCAB:
            deobf = True
            return cand
        return m.group(0)

    s = re.sub(r"\b([A-Za-z]{2,})\.([A-Za-z]{2,})\b", _join_midword_dot, s)

    return s, had_homoglyph, deobf


def _strip_substitutes(text: str) -> str:
    """
    C-H7 & A-H8: Suppress cow_milk / chicken_egg words inside vegan / non-dairy /
    plant-based substitutes and animal keys inside vegetarian/vegan meat substitutes
    while preserving any named plant allergens.
    """
    def _clean_dairy_egg(m: re.Match) -> str:
        s = m.group(0)
        s = re.sub(r"\b(?:vegan|non[\s\-]dairy|dairy[\s\-]free|plant[\s\-]based)\b", " ", s, flags=re.I)
        s = re.sub(r"\b(?:milk|cheese|butter|cream|creamer|yogurt|yoghurt|mayo|mayonnaise|ice\s+cream|whey)\b", " ", s, flags=re.I)
        return s

    out = SUBSTITUTE_DAIRY_EGG_RE.sub(_clean_dairy_egg, text)
    out = SUBSTITUTE_EGG_RE.sub(" ", out)
    out = SUBSTITUTE_MEAT_RE.sub(" ", out)
    return out


def _segments(text: str) -> List[str]:
    t = PERCENT_RE.sub(" ", text.lower())
    # Protect 'half and half' / 'half & half' BEFORE splitting on 'and'/'&' (C-H6)
    for pat, repl in PROTECTED_AND_PHRASES:
        t = pat.sub(repl, t)
    # C-H7: strip substitutes BEFORE FREE_RE removes 'egg-free'/'dairy-free'
    t = _strip_substitutes(t)

    def _free_sub(m: re.Match) -> str:
        frag = m.group(0).strip().lower()
        head = re.sub(r"[\s\-]free$", "", frag).strip()
        last_w = head.split()[-1] if head.split() else ""
        if last_w in ("fat", "sugar", "salt", "sodium", "oil", "cholesterol", "caffeine", "gmo", "gluten"):
            return re.sub(rf"\b{re.escape(last_w)}[\s\-]free\b", " ", frag)
        return " "

    t = FREE_RE.sub(_free_sub, t)
    t = re.sub(r"\bcontains?\b|\bingredients?\b|\ballergens?\b|\ballergy advice\b", " ", t)
    t = re.sub(r"[()\[\]{}:;/&|•\n]|\band\b|\bor\b|\bwith\b", ",", t)
    return [s.strip() for s in re.split(r"[,.]", t) if s.strip()]


def _singular_candidates(key: str) -> List[str]:
    """Generate singular candidates for -s, -es, -ies plurals (C-H6)."""
    cands = [key]
    if key.endswith("ies") and len(key) > 4:
        cands.append(key[:-3] + "y")
    if key.endswith("es") and len(key) > 3:
        cands.append(key[:-2])
    if key.endswith("s") and len(key) > 2:
        cands.append(key[:-1])
    # Also handle pluralized last word in multi-word keys ("modified_starches" -> "modified_starch")
    if "_" in key:
        parts = key.split("_")
        last = parts[-1]
        prefix = "_".join(parts[:-1]) + "_"
        if last.endswith("ies") and len(last) > 4:
            cands.append(prefix + last[:-3] + "y")
        if last.endswith("es") and len(last) > 3:
            cands.append(prefix + last[:-2])
        if last.endswith("s") and len(last) > 2:
            cands.append(prefix + last[:-1])
    return cands


def _segment_glued_token(tok: str) -> Optional[List[str]]:
    """
    A-M12: Segment an unknown alphabetic glued token >= 8 letters into 2 known
    words (each >= 3 letters) when an exact segmentation exists.
    Never segments known dictionary words (e.g. 'milkshake', 'pancakes').
    """
    if len(tok) < 8 or not tok.isalpha():
        return None
    if tok in _NO_SEGMENT_WORDS or tok in _LEX_MULTI or tok in HIDDEN_KB or tok in UMBRELLA_PHRASES or tok in IGNORE_PHRASES:
        return None
    for split_i in range(3, len(tok) - 2):
        left, right = tok[:split_i], tok[split_i:]
        if left in _SEGMENT_VOCAB and right in _SEGMENT_VOCAB:
            return [left, right]
    return None


def _tokenize_segment(segment: str) -> List[str]:
    """Alphanumeric + underscore-protected tokenization with safe glued-word splitting."""
    raw_toks = re.findall(r"[a-z0-9]+(?:['_][a-z0-9]+)*(?:-[a-z0-9]+)*", segment)
    toks: List[str] = []
    for tok in raw_toks:
        # Preserve protected_and tokens like half_and_half and alphanumeric codes like qk-77
        if "_" in tok or any(c.isdigit() for c in tok):
            toks.append(tok)
            continue
        if "-" in tok:
            tk = term_key(tok)
            if tk in _LEX_MULTI or tk in HIDDEN_KB or tk in IGNORE_PHRASES or tk in SPECIAL_PHRASES or tk in UMBRELLA_PHRASES:
                toks.append(tok)
            else:
                toks.extend(p for p in tok.split("-") if p)
            continue
        seg_parts = _segment_glued_token(tok)
        if seg_parts:
            toks.extend(seg_parts)
        else:
            toks.append(tok)
    return toks


def _check_oil_refinement(toks: List[str], match_start: int, phrase: str) -> Tuple[str, str, Optional[str]]:
    """
    A-H9 Decision 2: Check up to 3 tokens before an oil phrase for '(highly )?refined'
    vs 'cold pressed / expeller / unrefined / virgin'.
    Returns (kind, confidence, note).
    """
    if "oil" not in phrase.split():
        return "direct", "high", None
    window = " ".join(toks[max(0, match_start - 3):match_start + len(phrase.split())])
    if UNREFINED_OIL_RE.search(window):
        return "direct", "high", None
    if REFINED_OIL_RE.search(window):
        return (
            "derived",
            "low",
            "Highly refined oils usually have very little protein. Ask your doctor.",
        )
    return "direct", "high", None


def _scan(segment: str):
    """
    Yield tuples of:
      (kind, allergens, confidence, phrase, via_group, note, only_if_in_profile)
    using longest-phrase-first matching with context rules, umbrellas, and multi-owner collisions.
    """
    toks = _tokenize_segment(segment)
    i = 0
    while i < len(toks):
        step, hits_to_yield = 1, []

        # Composition rules first (2-token plant/animal dairy phrases, e.g. 'soya milk', 'sheep cheese')
        if i + 1 < len(toks):
            w0, w1 = term_key(toks[i]), term_key(toks[i + 1])
            if w0 in PLANT_BASES and w1 in PLANT_DAIRY_HEADS:
                # Special case: peanut_butter is handled normally as peanut direct/high;
                # cocoa_butter is handled in SPECIAL_PHRASES
                phrase = f"{toks[i]} {toks[i + 1]}"
                yield ("direct", [PLANT_BASES[w0]], "high", phrase, None, None, False)
                i += 2
                continue
            if w0 in ANIMAL_MILK_BASES and w1 in ANIMAL_DAIRY_HEADS:
                phrase = f"{toks[i]} {toks[i + 1]}"
                yield ("direct", [ANIMAL_MILK_BASES[w0]], "high", phrase, None, None, False)
                i += 2
                continue

        # Bare 'gelatin' / 'gelatine' (after multi-word 'fish gelatin' gets a chance below)
        matched = False
        for n in range(min(_MAX_N, len(toks) - i), 0, -1):
            phrase = " ".join(toks[i:i + n])
            key = term_key(phrase)

            # 1. Explicit IGNORE phrases
            if key in IGNORE_PHRASES:
                step, matched = n, True
                break

            # 2. Special multi-allergen / annotated phrases (milk chocolate, cocoa butter, lactose, surimi, cream of wheat)
            if key in SPECIAL_PHRASES:
                for ak, akind, aconf, anote, oip in SPECIAL_PHRASES[key]:
                    hits_to_yield.append((akind, [ak], aconf, phrase, None, anote, oip))
                step, matched = n, True
                break

            # 3. Umbrella phrases (fish, fish fillet, shellfish, mollusc, tree nuts, nuts, nut butter, seafood, dal, butter beans)
            for cand in _singular_candidates(key):
                if cand in UMBRELLA_PHRASES:
                    gname, gkind, gconf = UMBRELLA_PHRASES[cand]
                    members = UMBRELLA_GROUPS.get(gname, [])
                    if members:
                        hits_to_yield.append((gkind, list(members), gconf, phrase, gname, None, False))
                        step, matched = n, True
                        break
            if matched:
                break

            # 4. Bare gelatin / gelatine -> beef, pork, and fish umbrella all uncertain (A-H8)
            if n == 1 and key in ("gelatin", "gelatine"):
                hits_to_yield.append(("derived", ["beef", "pork"], "uncertain", phrase, None, None, False))
                hits_to_yield.append(("derived", list(UMBRELLA_GROUPS["fish"]), "uncertain", phrase, "fish", None, False))
                step, matched = 1, True
                break

            # 5. HIDDEN_KB (exact or singularized)
            for cand in _singular_candidates(key):
                if cand in HIDDEN_KB:
                    alls, conf = HIDDEN_KB[cand]
                    hits_to_yield.append(("derived", list(alls), conf, phrase, None, None, False))
                    step, matched = n, True
                    break
            if matched:
                break

            # 6. Multi-owner synonym map (Decision 8: emit ALL owners on collisions)
            found_owners = None
            for cand in _singular_candidates(key):
                if cand in _LEX_MULTI:
                    if n == 1 and cand in AMBIGUOUS_SINGLE:
                        continue
                    found_owners = _LEX_MULTI[cand]
                    break
            if found_owners:
                kind, conf, note = _check_oil_refinement(toks, i, phrase)
                hits_to_yield.append((kind, list(found_owners), conf, phrase, None, note, False))
                step, matched = n, True
                break

        for h_item in hits_to_yield:
            yield h_item
        i += step


def parse_label(raw_text: str) -> dict:
    if not raw_text or not str(raw_text).strip():
        return {}
    text = str(raw_text).replace("_", " ")      # Open Food Facts marks allergens as _milk_
    norm_text, had_homoglyph, was_deobfuscated = _normalize_text_and_deobfuscate(text)
    if not norm_text.strip():
        return {}

    clauses = segment_clauses(norm_text, lang="en")
    found: Dict[str, dict] = {}

    clause_suppress_by_span: Dict[tuple, Set[str]] = {}
    for cl in clauses:
        if cl.kind == "negated" and cl.negated_targets:
            clause_suppress_by_span.setdefault(cl.span, set()).update(cl.negated_targets)

    def add(allergen, kind, conf, source, *, brand_line=False, via_group=None, note=None, only_if_in_profile=False):
        if was_deobfuscated and kind == "direct" and conf == "high":
            conf = "medium"
        cur = found.get(allergen)
        if cur is None:
            entry = {
                "sources": [source],
                "confidence": conf,
                "kind": kind,
                "brand_line": bool(brand_line),
            }
            if via_group:
                entry["via_group"] = via_group
            if note:
                entry["note"] = note
            if only_if_in_profile:
                entry["only_if_in_profile"] = True
            if had_homoglyph:
                entry["homoglyph"] = True
            found[allergen] = entry
            return
        if source not in cur["sources"]:
            cur["sources"].append(source)
        if _RANK[kind] > _RANK[cur["kind"]]:
            cur["kind"] = kind
            cur["sources"] = [source]
            cur["brand_line"] = bool(brand_line)
            if not via_group:
                cur.pop("via_group", None)
        elif _RANK[kind] == _RANK[cur["kind"]] and not brand_line:
            cur["brand_line"] = False
        if _CONF_RANK.get(conf, 0) > _CONF_RANK.get(cur["confidence"], 0):
            cur["confidence"] = conf
        if note and not cur.get("note"):
            cur["note"] = note
        if not only_if_in_profile:
            cur.pop("only_if_in_profile", None)
        if had_homoglyph:
            cur["homoglyph"] = True

    for cl in clauses:
        if cl.kind == "negated":
            continue
        suppressed = clause_suppress_by_span.get(cl.span, set())
        if cl.kind == "trace":
            for seg in _segments(cl.text):
                for kind, allergens, conf, phrase, via_group, note, oip in _scan(seg):
                    for a in allergens:
                        if a in suppressed:
                            continue
                        add(a, "trace", "low", phrase, brand_line=cl.is_brand_line, via_group=via_group, note=note, only_if_in_profile=oip)
        else:
            for seg in _segments(cl.text):
                for kind, allergens, conf, phrase, via_group, note, oip in _scan(seg):
                    source = seg if (kind == "direct" and len(seg) < 40 and not via_group) else phrase
                    for a in allergens:
                        if a in suppressed:
                            continue
                        add(a, kind, conf, source, brand_line=cl.is_brand_line, via_group=via_group, note=note, only_if_in_profile=oip)

    for info in found.values():
        info["hidden"] = info["kind"] != "direct"
    return found
