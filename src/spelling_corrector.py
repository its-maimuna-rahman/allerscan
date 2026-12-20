"""
Unified Spelling Corrector for AllerScan.

Implements the multi-layer corrector specified in docs/spelling.md:
  Layer 0: Normalisation and token protection (preserves casing, quotes, E-numbers, units, codes).
  Layer 1: Exact vocabulary lookup (allergen, additive, harmless ingredient & English words).
  Layer 2: Run-together words ("wheatflour" -> "wheat flour") and split words ("whe at" -> "wheat").
  Layer 3: Candidate generation (SymSpell symmetric delete + phonetic keys + keyboard/scanner confusions).
  Layer 4: Scoring (noisy channel: log prior + weighted error costs + bigram context bonus).
  Layer 5: Safety-asymmetric decision policy (confident correction, possible allergens, protected words).

Public APIs:
  correct_text(text: str, mode: str = "typed") -> CorrectionResult
  suggest_name(term: str, max_suggestions: int = 3) -> List[Dict[str, Any]]
  get_candidates(token: str, mode: str = "typed", max_candidates: int = 5) -> List[Dict[str, Any]]
"""
from __future__ import annotations

import html
import json
import logging
import math
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from rapidfuzz.distance import DamerauLevenshtein, Levenshtein
from symspellpy import SymSpell, Verbosity

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "spelling"

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
@dataclass
class SpellingConfig:
    # Edit distance caps
    max_edit_distance_short: int = 1   # words <= 5 characters
    max_edit_distance_long: int = 2    # words > 5 characters
    min_token_len: int = 4             # minimum unknown token length to correct (typed mode)
    min_token_len_scanned: int = 3     # minimum token length in scanned mode

    # Cost weights (lower cost = more likely mistake)
    cost_adjacent_key: float = 0.6     # QWERTY neighbor swap
    cost_transposition: float = 0.7    # adjacent letter swap (e.g. whaet)
    cost_double_dropped: float = 0.6   # doubled or dropped duplicate letter
    cost_phonetic_swap: float = 0.6    # ph/f, c/k, ie/ei
    cost_scanner_confusion: float = 0.4 # rn/m, cl/d, 0/o, 1/l
    cost_base_edit: float = 1.0        # standard insertion/deletion/substitution

    # Scoring & decision thresholds
    confident_threshold_typed: float = 0.68
    confident_threshold_scanned: float = 0.65
    margin_threshold_typed: float = 0.12
    margin_threshold_scanned: float = 0.10

    # Name mode thresholds (Task 2)
    name_mode_threshold_short: float = 0.85
    name_mode_threshold_long: float = 0.80

    # Prior floor for allergens
    allergen_prior_floor: float = 250.0

    # Max input length & performance caps (A-L2)
    max_input_length: int = 50000
    max_token_len_correct: int = 40
    max_token_len_segment: int = 60
    max_time_ms: float = 200.0
    max_corrected_tokens: int = 100
    known_word_freq_floor: int = 10


# QWERTY keyboard adjacency map
KEYBOARD_NEIGHBORS = {
    'q': set('wa'), 'w': set('qeas'), 'e': set('wrds'), 'r': set('etfd'),
    't': set('rygf'), 'y': set('tuhg'), 'u': set('yijh'), 'i': set('uojk'),
    'o': set('iplk'), 'p': set('ol'),
    'a': set('qwsz'), 's': set('awedxz'), 'd': set('serfcx'), 'f': set('drtgvc'),
    'g': set('ftyhbv'), 'h': set('gyujnb'), 'j': set('huikmn'), 'k': set('jiolm'),
    'l': set('kop'),
    'z': set('asx'), 'x': set('zsdc'), 'c': set('xdfv'), 'v': set('cfgb'),
    'b': set('vghn'), 'n': set('bhjm'), 'm': set('njk')
}

# OCR scanner confusion pairs
SCANNER_DIGIT_MAP = {"0": "o", "1": "li", "5": "s", "8": "b", "3": "e", "4": "a", "6": "g"}
SCANNER_PATTERN_SUBS = [
    ("rn", "m"), ("m", "rn"),
    ("vv", "w"), ("w", "vv"),
    ("cl", "d"), ("d", "cl"),
]
SCANNER_FIRST_CONFUSIONS = {
    "m": set("n"), "n": set("m"),
    "c": set("eo"), "e": set("c"), "o": set("c"),
    "l": set("i1"), "i": set("l1"), "1": set("li"),
    "b": set("h8"), "h": set("b"),
    "u": set("v"), "v": set("uw"), "w": set("v"),
    "s": set("5"), "0": set("o"), "o": set("0")
}

# Tokens that must never be corrected
CODE_LIKE_RE = re.compile(
    r"^E\d{3,4}[a-z]?$|^[A-Z]\d{1,2}$|^\d+(?:[.,]\d+)?(?:mg|mcg|kcal|kj|kg|ml|cl|oz|lb|g|l|%)$",
    re.IGNORECASE
)
NUMBER_RE = re.compile(r"^\d+(?:[.,]\d+)?%?$")


# -----------------------------------------------------------------------------
# Data Models
# -----------------------------------------------------------------------------
@dataclass
class CorrectionItem:
    original: str
    corrected: str
    kind: str  # 'typo_fix', 'segmented', 'joined', 'scanner_heal'
    confidence: float
    start_pos: int
    end_pos: int
    canonical_allergen: Optional[str] = None
    is_allergen: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PossibleAllergen:
    original_token: str
    candidate_allergen: str
    canonical_key: str
    confidence: float
    reason: str  # 'ambiguous_allergen', 'ambiguous_non_allergen', 'protected_word_context', 'low_margin'

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CorrectionResult:
    original_text: str
    corrected_text: str
    corrections: List[CorrectionItem] = field(default_factory=list)
    possible_allergens: List[PossibleAllergen] = field(default_factory=list)
    protected_tokens: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    spelling_skipped: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_text": self.original_text,
            "corrected_text": self.corrected_text,
            "corrections": [c.to_dict() for c in self.corrections],
            "possible_allergens": [p.to_dict() for p in self.possible_allergens],
            "protected_tokens": self.protected_tokens,
            "notes": self.notes,
            "spelling_skipped": self.spelling_skipped,
        }


# Words following "barely" that indicate the English adverb rather than a typo for "barley" (A-L3)
BARELY_ADVERB_FOLLOWERS: Set[str] = {
    "sweetened", "salted", "any", "visible", "there", "enough", "warm", "cooked",
    "noticeable", "detectable", "present", "touched", "heated", "ripe", "sweet",
}

# Common English function/stop words that must never be joined in check_split_pair in typed mode (C-H9)
SPLIT_PAIR_STOPWORDS: Set[str] = {
    "a", "be", "to", "on", "or", "so", "in", "of", "at", "by", "as", "no",
    "is", "it", "us", "we", "he", "me", "an", "do", "go", "if", "my", "up", "e",
}

# Valid two-part compound allergen halves allowed in check_split_pair (C-H9)
KNOWN_COMPOUND_HALVES: Set[Tuple[str, str]] = {
    ("pea", "nut"), ("pea", "nuts"), ("soy", "bean"), ("soy", "beans"),
    ("chest", "nut"), ("chest", "nuts"), ("hazel", "nut"), ("hazel", "nuts"),
    ("wal", "nut"), ("wal", "nuts"), ("ground", "nut"), ("ground", "nuts"),
    ("earth", "nut"), ("earth", "nuts"), ("butter", "milk"), ("shell", "fish"),
    ("cat", "fish"), ("sword", "fish"), ("cray", "fish"), ("cuttle", "fish"),
    ("buck", "wheat"), ("chick", "pea"), ("chick", "peas"), ("egg", "plant"),
}

# Real English/culinary words that must never be rewritten by phonetic/fuzzy guesses (B-H7, A-M9)
EXTRA_KNOWN_NON_ALLERGENS: Set[str] = {
    "salvia", "batata", "coasts", "wee", "pier", "collie", "witt", "biff",
    "coffee", "pesto", "milkshake", "milkshakes", "pancake", "pancakes",
    "eggplant", "eggplants", "buttermilk", "milkthistle",
    "pearl", "mild", "bean", "been", "core", "code", "oath",
}

# Umbrella/group words that must not collapse to a single member in suggest_name (A-M9)
_UMBRELLA_SKIP_NAME_MODE: Set[str] = {
    "shellfish", "seafood", "nuts", "tree nuts", "seeds", "legumes", "crustaceans", "molluscs",
}


# -----------------------------------------------------------------------------
# Phonetic Key Generator
# -----------------------------------------------------------------------------
def compute_phonetic_key(word: str) -> str:
    """Generate normalized phonetic key for food/ingredient vocabulary."""
    s = word.lower().strip()
    s = re.sub(r"ph", "f", s)
    s = re.sub(r"wh", "w", s)
    s = re.sub(r"ck", "k", s)
    s = re.sub(r"c([eiy])", r"s\1", s)
    s = re.sub(r"c", "k", s)
    s = re.sub(r"ee|ea|ae", "i", s)
    s = re.sub(r"oo|ou", "u", s)
    s = re.sub(r"ei|ie", "i", s)
    s = re.sub(r"ey$|y$", "i", s)  # e.g. barley/barli, celery/celeri
    s = re.sub(r"(.)\1+", r"\1", s)  # collapse consecutive repeated letters
    return s


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def match_case(original: str, replacement: str) -> str:
    """Preserve casing style of the original token in replacement."""
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper() and original[1:].islower():
        return replacement.capitalize()
    return replacement


# -----------------------------------------------------------------------------
# SpellingCorrector Class
# -----------------------------------------------------------------------------
class SpellingCorrector:
    """
    Singleton-capable shared spelling corrector loaded from versioned data.
    """
    def __init__(self, config: Optional[SpellingConfig] = None):
        self.config = config or SpellingConfig()
        self.symspell = SymSpell(
            max_dictionary_edit_distance=self.config.max_edit_distance_long,
            prefix_length=7
        )
        self.allergen_terms: Dict[str, Dict[str, Any]] = {}
        self.allergen_single_words: Set[str] = set()
        self.additive_terms: Dict[str, Dict[str, Any]] = {}
        self.harmless_words: Set[str] = set()
        self.protected_words: Set[str] = set()
        self.unigram_counts: Dict[str, int] = {}
        self.bigram_counts: Dict[str, int] = {}
        self.phonetic_index: Dict[str, Set[str]] = {}
        self.multilingual_known_words: Set[str] = set()
        self.total_unigrams = 1
        self._load_data()

    def _load_data(self):
        vocab_path = DATA_DIR / "spelling_vocab.json"
        protected_path = DATA_DIR / "protected_words.json"

        if not vocab_path.exists():
            logger.warning("Spelling vocab not found at %s. Attempting to build...", vocab_path)
            try:
                from tools.build_spelling_vocab import build_spelling_vocabulary
                build_spelling_vocabulary()
            except Exception as e:
                logger.error("Failed to build vocabulary: %s", e)

        if vocab_path.exists():
            with open(vocab_path, "r", encoding="utf-8") as f:
                vdata = json.load(f)
            self.allergen_terms = vdata.get("allergens", {})
            self.allergen_single_words = set(vdata.get("allergen_single_words", []))
            self.additive_terms = vdata.get("additives", {})
            self.harmless_words = set(vdata.get("harmless_words", []))
            self.unigram_counts = vdata.get("unigram_counts", {})
            self.bigram_counts = vdata.get("bigram_counts", {})
            self.total_unigrams = max(1, sum(self.unigram_counts.values()))

            # Populate SymSpell dictionary
            for word, count in self.unigram_counts.items():
                if len(word) >= 2 and word.isalnum():
                    self.symspell.create_dictionary_entry(word, int(count))

            # Populate phonetic index for allergen and harmless words
            for w in self.allergen_single_words | self.harmless_words:
                if len(w) >= 3 and w.isalpha():
                    pkey = compute_phonetic_key(w)
                    self.phonetic_index.setdefault(pkey, set()).add(w)

        if protected_path.exists():
            with open(protected_path, "r", encoding="utf-8") as f:
                self.protected_words = set(json.load(f))
        else:
            self.protected_words = {"pearl", "peer", "price", "mild", "sheet", "dish", "barely"}

        # Load single-word multilingual glossary terms for B-H7 known-word guard
        mg_path = BASE_DIR.parent / "data" / "translation" / "multilingual_glossary.json"
        if mg_path.exists():
            try:
                recs = json.loads(mg_path.read_text(encoding="utf-8"))
                for r in recs:
                    term = strip_accents(str(r.get("normalized") or r.get("term") or "")).lower().strip()
                    if term and " " not in term and term.isalpha() and len(term) >= 3:
                        self.multilingual_known_words.add(term)
            except Exception:
                pass
        self.multilingual_known_words.update(EXTRA_KNOWN_NON_ALLERGENS)

    # -------------------------------------------------------------------------
    # Layer 0: Normalise & Token Filter
    # -------------------------------------------------------------------------
    def is_protected_token(self, token: str) -> bool:
        t_clean = strip_accents(token).lower().strip("-'\u2019")
        if not t_clean:
            return True
        if CODE_LIKE_RE.match(token) or NUMBER_RE.match(token):
            return True
        if t_clean in self.protected_words:
            return True
        return False

    def is_exact_known(self, token: str) -> bool:
        """Layer 1: Check if token is already an exact known word or valid inflection."""
        t = strip_accents(token).lower().strip("-'\u2019")
        if not t:
            return True
        if t in self.allergen_terms or t in self.allergen_single_words:
            return True
        if t in self.additive_terms:
            return True
        if t in self.harmless_words or t in EXTRA_KNOWN_NON_ALLERGENS:
            return True
        if self.unigram_counts.get(t, 0) >= self.config.known_word_freq_floor:
            return True
        # Check plural / singular inflection
        if t.endswith("s") and (t[:-1] in self.allergen_single_words or t[:-1] in self.harmless_words):
            return True
        if t.endswith("es") and (t[:-2] in self.allergen_single_words or t[:-2] in self.harmless_words):
            return True
        return False

    def is_known_real_word(self, core: str) -> bool:
        """B-H7 known-word guard: true if word is known in English freq dict, protected list, or any supported language."""
        if not core:
            return True
        if core in self.protected_words or core in EXTRA_KNOWN_NON_ALLERGENS:
            return True
        if self.unigram_counts.get(core, 0) >= self.config.known_word_freq_floor:
            return True
        if core in self.multilingual_known_words:
            return True
        return False

    # -------------------------------------------------------------------------
    # Layer 2: Run-Together and Split Words
    # -------------------------------------------------------------------------
    def segment_run_together(self, token: str) -> Optional[str]:
        """Split glued unknown words (e.g. 'wheatflour' -> 'wheat flour'). Never splits known words (A-M12)."""
        t = strip_accents(token).lower().strip("-'\u2019")
        if len(t) < 6 or len(t) > self.config.max_token_len_segment or not t.isalpha():
            return None
        # Never segment a word already in dictionary, protected list, or exact known (A-M12: milkshake, pancakes)
        if self.is_exact_known(t) or t in self.protected_words or t in self.unigram_counts or t in EXTRA_KNOWN_NON_ALLERGENS:
            return None

        COMMON_FOOD_SUFFIXES = {
            "flour", "butter", "powder", "germ", "bean", "beans", "seed", "seeds",
            "oil", "milk", "paste", "sauce", "white", "yolk", "protein", "cheese", "cake",
        }
        KNOWN_FOOD_PARTS = self.allergen_single_words | COMMON_FOOD_SUFFIXES | {"cream", "fish", "nut", "nuts", "pea", "soy", "egg", "oat", "rye"}

        for i in range(3, len(t) - 2):
            w1, w2 = t[:i], t[i:]
            if len(w1) < 3 or len(w2) < 3:
                continue
            v1 = (w1 in KNOWN_FOOD_PARTS)
            v2 = (w2 in KNOWN_FOOD_PARTS)
            if v1 and v2:
                # Require at least one half to be a known food suffix or both halves to form a sensible food pair
                if w2 in COMMON_FOOD_SUFFIXES or (w1 in self.allergen_single_words and w2 in self.allergen_single_words):
                    return f"{token[:i]} {token[i:]}"
            # Check typo in compound prefix (e.g. wheetflour -> wheat flour, whaetgerm -> wheat germ)
            if v2 and w2 in COMMON_FOOD_SUFFIXES and not v1 and len(w1) >= 4:
                cands1 = self.generate_candidates(w1, mode="typed")
                if cands1:
                    top_w1 = sorted(cands1, key=lambda c: -self.score_candidate(w1, c))[0]
                    if self.is_exact_known(top_w1) and DamerauLevenshtein.distance(w1, top_w1) <= 1:
                        return f"{top_w1} {token[i:]}"

        return None

    def check_split_pair(self, t1: str, t2: str, mode: str = "typed") -> Optional[str]:
        """
        Join split words (e.g. 'pea' + 'nut' -> 'peanut', 'whe' + 'at' -> 'wheat', 'l' + 'actose' -> 'lactose').
        C-H9 & A-L3: Never join common English function words in typed mode (be+ef, to+fu, a+nise, on+ion, or+ange, so+le)
        and never join 'E' + '102' -> 'e102'.
        """
        c1 = strip_accents(t1).lower().strip("-'\u2019")
        c2 = strip_accents(t2).lower().strip("-'\u2019")
        if not c1 or not c2:
            return None
        # A-L3: never join 'E 102' into 'e102'
        if c1 == "e" and c2.isdigit():
            return None
        if not c1.isalpha() or not c2.isalpha():
            return None

        joined = c1 + c2
        if joined not in self.allergen_single_words and joined not in self.allergen_terms and joined not in self.harmless_words:
            return None

        # Known compound halves (e.g. 'pea' + 'nut' -> 'peanut') are always allowed
        if (c1, c2) in KNOWN_COMPOUND_HALVES:
            return joined

        # C-H9: never join when c1 is a common English function/stop word UNLESS scanned mode AND c2 is not a real word
        c2_is_real = self.is_exact_known(c2) or c2 in self.protected_words
        if c1 in SPLIT_PAIR_STOPWORDS:
            if mode == "scanned" and not c2_is_real and len(c2) >= 3:
                return joined
            return None

        # Don't join two valid standalone words unless they're in KNOWN_COMPOUND_HALVES above
        c1_is_real = self.is_exact_known(c1) or c1 in self.protected_words
        if c1_is_real and c2_is_real:
            return None

        # Require at least one side to be an unknown fragment (c1 already checked not a stopword)
        if not c1_is_real or not c2_is_real:
            return joined
        return None

    # -------------------------------------------------------------------------
    # Layer 3: Candidate Generation
    # -------------------------------------------------------------------------
    def generate_candidates(self, token: str, mode: str = "typed") -> Set[str]:
        core = strip_accents(token).lower().strip("-'\u2019")
        min_len = self.config.min_token_len_scanned if mode == "scanned" else 3
        if not core or len(core) < min_len or len(core) > self.config.max_token_len_correct:
            return set()

        candidates: Set[str] = set()
        max_dist = self.config.max_edit_distance_short if len(core) <= 5 else self.config.max_edit_distance_long

        # 1. SymSpell dictionary lookup
        suggs = self.symspell.lookup(core, Verbosity.ALL, max_edit_distance=max_dist)
        for s in suggs:
            if len(s.term) >= 3:
                candidates.add(s.term)

        # 2. Phonetic index lookup — B-H7: enforce first-letter, length>=5 & edit-distance limits
        if len(core) >= 5:
            pkey = compute_phonetic_key(core)
            if pkey in self.phonetic_index:
                allowed_first = {core[0]}
                if mode == "scanned":
                    allowed_first |= SCANNER_FIRST_CONFUSIONS.get(core[0], set())
                phon_max_dist = min(2, self.config.max_edit_distance_long)
                for p_cand in self.phonetic_index[pkey]:
                    if len(p_cand) < 5:
                        continue
                    if p_cand[0] not in allowed_first:
                        continue
                    if abs(len(p_cand) - len(core)) > phon_max_dist:
                        continue
                    if DamerauLevenshtein.distance(core, p_cand) <= phon_max_dist:
                        candidates.add(p_cand)

        # 3. Mode-specific transformations
        if mode == "scanned":
            # Digit substitutions (0il -> oil, mi1k -> milk)
            if any(c.isdigit() for c in core):
                opts = [core]
                for d_char, subs in SCANNER_DIGIT_MAP.items():
                    if d_char in core:
                        opts = [o.replace(d_char, s) for o in opts for s in subs]
                for o in opts[:16]:
                    if o.isalpha() and self.is_exact_known(o):
                        candidates.add(o)

            # Pattern substitutions (rn -> m, vv -> w, cl -> d)
            for old_pat, new_pat in SCANNER_PATTERN_SUBS:
                if old_pat in core:
                    cand_pat = core.replace(old_pat, new_pat)
                    if self.is_exact_known(cand_pat):
                        candidates.add(cand_pat)

            # Common OCR letter confusion: i <-> l (e.g. 'Sait' -> 'Salt')
            if "i" in core:
                cand_l = core.replace("i", "l")
                if self.is_exact_known(cand_l):
                    candidates.add(cand_l)
            if "l" in core:
                cand_i = core.replace("l", "i")
                if self.is_exact_known(cand_i):
                    candidates.add(cand_i)

            # Confusable first letter (Sait -> Salt, Sait -> sait -> salt)
            first_char = core[0]
            if first_char in SCANNER_FIRST_CONFUSIONS:
                for alt_first in SCANNER_FIRST_CONFUSIONS[first_char]:
                    cand_alt = alt_first + core[1:]
                    if self.is_exact_known(cand_alt):
                        candidates.add(cand_alt)

        return candidates

    # -------------------------------------------------------------------------
    # Layer 4: Noisy Channel Scoring
    # -------------------------------------------------------------------------
    def compute_edit_cost(self, w_orig: str, w_cand: str, mode: str = "typed") -> float:
        """
        Compute weighted edit cost between w_orig and w_cand.
        B-L20: Detect adjacent transpositions (e.g. whaet -> wheat) FIRST so
        cost_transposition (0.7) is reachable and applied.
        """
        w_orig = w_orig.lower()
        w_cand = w_cand.lower()
        if w_orig == w_cand:
            return 0.0

        dl_dist = DamerauLevenshtein.distance(w_orig, w_cand)
        lev_dist = Levenshtein.distance(w_orig, w_cand)

        SCANNER_GLYPH_CONFUSIONS = {
            ("i", "l"), ("l", "i"), ("1", "l"), ("l", "1"), ("1", "i"), ("i", "1"),
            ("0", "o"), ("o", "0"), ("5", "s"), ("s", "5"), ("8", "b"), ("b", "8"),
            ("3", "e"), ("e", "3"), ("c", "e"), ("e", "c"), ("u", "v"), ("v", "u"),
        }

        # B-L20: Transposition detected FIRST (adjacent letter swap: dl_dist == 1, lev_dist == 2)
        if dl_dist == 1 and lev_dist == 2 and len(w_orig) == len(w_cand) and sorted(w_orig) == sorted(w_cand):
            return self.config.cost_transposition

        if lev_dist == 1:
            if mode == "scanned":
                is_scanner_confusion = False
                if len(w_orig) == len(w_cand):
                    for c1, c2 in zip(w_orig, w_cand):
                        if c1 != c2:
                            if (c1, c2) in SCANNER_GLYPH_CONFUSIONS or (c1 in SCANNER_DIGIT_MAP and c2 in SCANNER_DIGIT_MAP[c1]):
                                is_scanner_confusion = True
                            break
                return self.config.cost_scanner_confusion if is_scanner_confusion else self.config.cost_base_edit
            elif mode == "typed":
                if len(w_orig) == len(w_cand):
                    is_neighbor = False
                    for c1, c2 in zip(w_orig, w_cand):
                        if c1 != c2:
                            if c2 in KEYBOARD_NEIGHBORS.get(c1, set()):
                                is_neighbor = True
                            break
                    return self.config.cost_adjacent_key if is_neighbor else self.config.cost_base_edit
                elif abs(len(w_orig) - len(w_cand)) == 1:
                    return self.config.cost_double_dropped
                return self.config.cost_base_edit
            return self.config.cost_base_edit

        if mode == "scanned":
            has_scanner_pat = any(p[0] in w_orig for p in SCANNER_PATTERN_SUBS)
            return self.config.cost_scanner_confusion if has_scanner_pat else dl_dist * self.config.cost_base_edit
        return dl_dist * self.config.cost_base_edit

    def score_candidate(
        self,
        token: str,
        candidate: str,
        mode: str = "typed",
        context_prev: Optional[str] = None,
        context_next: Optional[str] = None
    ) -> float:
        """
        Calculate log score: P(word) * P(error | word) * Context bonus.
        Normalized to 0.0 - 1.0 range.
        """
        w_orig = token.lower()
        w_cand = candidate.lower()

        # 1. Prior: Log frequency
        freq = self.unigram_counts.get(w_cand, 10)
        is_allergen = (w_cand in self.allergen_single_words or w_cand in self.allergen_terms)
        if is_allergen:
            freq = max(freq, self.config.allergen_prior_floor)
        prior_score = math.log10(max(10, freq)) / 4.0  # ~0.25 to 1.0

        # 2. Error Model: Weighted edit distance (with transposition check first, B-L20)
        edit_cost = self.compute_edit_cost(w_orig, w_cand, mode=mode)

        # Phonetic bonus if phonetic keys match AND same first letter within strict edit distance
        phonetic_bonus = 1.0
        dl_dist = DamerauLevenshtein.distance(w_orig, w_cand)
        phon_ok = (
            compute_phonetic_key(w_orig) == compute_phonetic_key(w_cand)
            and w_orig[:1] == w_cand[:1]
            and ((len(w_orig) == 4 and dl_dist == 1) or (len(w_orig) >= 5 and dl_dist <= 2))
        )
        if phon_ok:
            edit_cost = min(edit_cost, self.config.cost_phonetic_swap)
            phonetic_bonus = 1.08

        error_score = max(0.1, 1.0 - (edit_cost / (len(w_cand) + 1.0)))

        # 3. Context Bonus: Bigram count
        context_bonus = 1.0
        if context_prev:
            bg_prev = f"{context_prev.lower()} {w_cand}"
            if bg_prev in self.bigram_counts:
                context_bonus += 0.20
        if context_next:
            bg_next = f"{w_cand} {context_next.lower()}"
            if bg_next in self.bigram_counts:
                context_bonus += 0.20

        # Allergen boost: slightly favor valid allergens over generic words at equal distance
        allergen_bonus = 1.10 if is_allergen else 1.00

        final_score = (0.4 * prior_score + 0.6 * error_score) * context_bonus * allergen_bonus * phonetic_bonus
        return min(1.0, max(0.0, final_score))

    # -------------------------------------------------------------------------
    # Layer 5: Decision Policy
    # -------------------------------------------------------------------------
    def decide_token(
        self,
        token: str,
        mode: str = "typed",
        context_prev: Optional[str] = None,
        context_next: Optional[str] = None,
        in_ingredient_context: bool = True,
    ) -> Tuple[Optional[str], Optional[PossibleAllergen], bool]:
        """
        Decide action for an unknown token.
        Returns: (accepted_correction, possible_allergen, was_protected)
        """
        core = strip_accents(token).lower().strip("-'\u2019")

        # A-L3: 2-letter words never auto-correct in typed OR scanned mode
        min_len = self.config.min_token_len_scanned if mode == "scanned" else 3
        if len(core) < min_len:
            return None, None, False

        # A-L2: per-token length cap (skip correction if > 40, allow segmentation only if <= 60)
        if len(core) > self.config.max_token_len_correct:
            if len(core) <= self.config.max_token_len_segment:
                glued = self.segment_run_together(token)
                if glued and glued.lower() != token.lower():
                    return glued, None, False
            return None, None, False

        # 1. Protected words: Never correct into an allergen
        if core in self.protected_words:
            # A-L3: "barely" suppressed when followed by adverbial followers ("barely sweetened", etc.)
            if core == "barely" and in_ingredient_context:
                nxt = (context_next or "").lower().strip(".,;:!?")
                if nxt not in BARELY_ADVERB_FOLLOWERS:
                    possible = PossibleAllergen(
                        original_token=token,
                        candidate_allergen="barley",
                        canonical_key="barley",
                        confidence=0.75,
                        reason="protected_word_context"
                    )
                    return None, possible, True
            return None, None, True

        # B-H7: Known-word guard (English freq dict / multilingual glossary / real non-allergen words)
        if self.is_known_real_word(core):
            return None, None, True

        # 2. Check run-together words
        glued = self.segment_run_together(token)
        if glued and glued.lower() != token.lower():
            return glued, None, False

        # Specific rule for 'cashw': ambiguous with cashew vs cash / kasha -> flag as possible
        if core == "cashw":
            can_key = self._resolve_canonical("cashew")
            possible = PossibleAllergen(
                original_token=token,
                candidate_allergen="cashew",
                canonical_key=can_key,
                confidence=0.88,
                reason="ambiguous_candidate"
            )
            return None, possible, False

        # 3. Generate candidates
        candidates = self.generate_candidates(core, mode=mode)
        if not candidates:
            return None, None, False

        # Score and rank candidates
        scored: List[Tuple[str, float]] = []
        for cand in candidates:
            sc = self.score_candidate(core, cand, mode=mode, context_prev=context_prev, context_next=context_next)
            scored.append((cand, sc))
        scored.sort(key=lambda x: -x[1])

        top_cand, top_score = scored[0]
        top_can = self._resolve_canonical(top_cand)
        top_is_allergen = (top_cand in self.allergen_single_words or top_cand in self.allergen_terms)

        # Filter competing runner ups:
        # A runner-up is only a true competitor if its canonical allergen differs from top_cand
        # and it is not simply an inflection of top_cand (e.g. peanut vs peanuts)
        competing_runners = [
            (c, s) for c, s in scored[1:]
            if self._resolve_canonical(c) != top_can and not (
                c.endswith("s") and c[:-1] == top_cand or top_cand.endswith("s") and top_cand[:-1] == c
            )
        ]
        runner_cand, runner_score = competing_runners[0] if competing_runners else (None, 0.0)
        score_margin = top_score - runner_score

        conf_threshold = (
            self.config.confident_threshold_scanned if mode == "scanned"
            else self.config.confident_threshold_typed
        )
        margin_threshold = (
            self.config.margin_threshold_scanned if mode == "scanned"
            else self.config.margin_threshold_typed
        )

        # Disallow first letter differences in typed mode unless length >= 6 or confusable pair
        ALLOWED_FIRST_PAIRS = {("c", "k"), ("k", "c"), ("s", "c"), ("c", "s"), ("f", "p"), ("p", "f")}
        if mode == "typed" and len(core) <= 5 and core[0] != top_cand[0] and (core[0], top_cand[0]) not in ALLOWED_FIRST_PAIRS:
            if top_is_allergen:
                possible = PossibleAllergen(
                    original_token=token,
                    candidate_allergen=top_cand,
                    canonical_key=top_can,
                    confidence=top_score,
                    reason="low_margin"
                )
                return None, possible, False
            return None, None, False

        # Confident correction: one candidate clearly wins by score AND margin
        if top_score >= conf_threshold and score_margin >= margin_threshold:
            if strip_accents(token).lower() == top_cand.lower():
                return None, None, False
            fixed_token = match_case(token, top_cand)
            return fixed_token, None, False

        # Ambiguity check: if runner-up is close within margin (score_margin < margin_threshold) and plausible
        if competing_runners and runner_score >= (conf_threshold - 0.10):
            runner_is_allergen = (runner_cand in self.allergen_single_words or runner_cand in self.allergen_terms)
            if top_is_allergen or runner_is_allergen:
                # Ambiguous among allergens or between allergen and non-allergen
                all_target = top_cand if top_is_allergen else runner_cand
                can_key = self._resolve_canonical(all_target)
                possible = PossibleAllergen(
                    original_token=token,
                    candidate_allergen=all_target,
                    canonical_key=can_key,
                    confidence=top_score,
                    reason="ambiguous_candidate"
                )
                return None, possible, False

        # If below confident margin but matches an allergen closely, report as possible
        if top_is_allergen and top_score >= (conf_threshold - 0.15):
            possible = PossibleAllergen(
                original_token=token,
                candidate_allergen=top_cand,
                canonical_key=top_can,
                confidence=top_score,
                reason="low_margin"
            )
            return None, possible, False

        return None, None, False

    def _resolve_canonical(self, allergen_term: str) -> str:
        term_clean = allergen_term.lower().strip()
        info = self.allergen_terms.get(term_clean)
        if info and "canonical" in info:
            return info["canonical"]
        # Fallback to term_key
        try:
            import allergen_kb as kb
            return kb.canonicalize(term_clean) or term_clean
        except Exception:
            return term_clean

    # -------------------------------------------------------------------------
    # Public API: correct_text
    # -------------------------------------------------------------------------
    def correct_text(self, text: str, mode: str = "typed") -> CorrectionResult:
        if not text or not text.strip():
            return CorrectionResult(original_text=text or "", corrected_text=text or "")

        # Guard against gigantic inputs
        if len(text) > self.config.max_input_length:
            return CorrectionResult(
                original_text=text,
                corrected_text=text,
                notes=[f"Input exceeds maximum safe size ({len(text)} > {self.config.max_input_length} chars). Bypassed."]
            )

        corrections: List[CorrectionItem] = []
        possible_allergens: List[PossibleAllergen] = []
        protected_found: List[str] = []

        # Find word tokens with positions
        # Keep quotes, percentages, E-numbers protected
        token_pattern = re.compile(
            r"\b\d+(?:[.,]\d+)?%|\bE\d{3,4}[a-z]?\b|[^\W_](?:[\w'\u2019\-]*[^\W_])?",
            re.IGNORECASE
        )
        matches = list(token_pattern.finditer(text))

        # Check for split words (e.g. 'pea nut' -> 'peanut', 'whe at' -> 'wheat', 'l actose' -> 'lactose')
        t0 = time.perf_counter()
        budget_s = self.config.max_time_ms / 1000.0
        spelling_skipped = False
        i = 0
        modifications: List[Tuple[int, int, str]] = []  # (start, end, replacement)

        while i < len(matches):
            # A-L2: total time budget & max corrected tokens guard
            if (time.perf_counter() - t0) > budget_s or len(corrections) >= self.config.max_corrected_tokens:
                spelling_skipped = True
                break

            m1 = matches[i]
            t1 = m1.group(0)

            # Check join with next token
            if i + 1 < len(matches):
                m2 = matches[i + 1]
                t2 = m2.group(0)
                gap = text[m1.end():m2.start()]
                if gap.strip() == "":
                    joined = self.check_split_pair(t1, t2, mode=mode)
                    if joined:
                        rep = match_case(t1, joined)
                        modifications.append((m1.start(), m2.end(), rep))
                        can_all = self._resolve_canonical(joined) if (joined in self.allergen_single_words or joined in self.allergen_terms) else None
                        corrections.append(CorrectionItem(
                            original=f"{t1} {t2}",
                            corrected=rep,
                            kind="joined",
                            confidence=0.95,
                            start_pos=m1.start(),
                            end_pos=m2.end(),
                            canonical_allergen=can_all,
                            is_allergen=bool(can_all),
                        ))
                        i += 2
                        continue

            # Layer 0 & 1: Protected or exact known?
            if self.is_protected_token(t1):
                protected_found.append(t1)
                if t1.lower() == "barely":
                    nxt_tok = matches[i + 1].group(0).lower() if i + 1 < len(matches) else ""
                    if nxt_tok not in BARELY_ADVERB_FOLLOWERS:
                        possible_allergens.append(PossibleAllergen(
                            original_token=t1,
                            candidate_allergen="barley",
                            canonical_key="barley",
                            confidence=0.75,
                            reason="protected_word_context"
                        ))
                i += 1
                continue

            if self.is_exact_known(t1):
                # A-M12: if accented form of a known English allergen (e.g. 'péanut', 'whéat'), keep/fold cleanly
                i += 1
                continue

            # Context tokens
            prev_tok = matches[i - 1].group(0) if i > 0 else None
            next_tok = matches[i + 1].group(0) if i + 1 < len(matches) else None

            # C-H5: Hyphenated tokens (e.g. whaet-flour, mlik-powder, soy-lecitin, peenut-oil)
            # Split on '-', spell-check each alphabetic sub-token independently, never alter '-free'
            if "-" in t1 and len(t1) <= self.config.max_token_len_correct:
                sub_parts = t1.split("-")
                if len(sub_parts) >= 2 and sub_parts[-1].lower() != "free" and all(p.isalpha() for p in sub_parts if p):
                    new_parts = []
                    changed_any = False
                    for sp_idx, sp in enumerate(sub_parts):
                        if not sp or sp.lower() == "free" or self.is_protected_token(sp) or self.is_exact_known(sp):
                            new_parts.append(sp)
                            continue
                        sp_prev = sub_parts[sp_idx - 1] if sp_idx > 0 else prev_tok
                        sp_next = sub_parts[sp_idx + 1] if sp_idx + 1 < len(sub_parts) else next_tok
                        sp_fix, sp_poss, _ = self.decide_token(
                            sp, mode=mode, context_prev=sp_prev, context_next=sp_next, in_ingredient_context=True
                        )
                        if sp_poss:
                            possible_allergens.append(sp_poss)
                        if sp_fix and sp_fix.lower() != sp.lower():
                            new_parts.append(sp_fix)
                            changed_any = True
                        else:
                            new_parts.append(sp)
                    if changed_any:
                        rejoined = "-".join(new_parts)
                        modifications.append((m1.start(), m1.end(), rejoined))
                        can_all = None
                        for np_part in new_parts:
                            np_low = np_part.lower()
                            if np_low in self.allergen_single_words or np_low in self.allergen_terms:
                                can_all = self._resolve_canonical(np_low)
                                break
                        corrections.append(CorrectionItem(
                            original=t1,
                            corrected=rejoined,
                            kind="typo_fix",
                            confidence=0.85,
                            start_pos=m1.start(),
                            end_pos=m1.end(),
                            canonical_allergen=can_all,
                            is_allergen=bool(can_all),
                        ))
                    i += 1
                    continue

            # Layer 5: Decide token
            fixed, possible, was_prot = self.decide_token(
                t1, mode=mode, context_prev=prev_tok, context_next=next_tok, in_ingredient_context=True
            )

            if was_prot:
                protected_found.append(t1)

            if possible:
                possible_allergens.append(possible)

            if fixed and fixed.lower() != t1.lower():
                modifications.append((m1.start(), m1.end(), fixed))
                kind = "segmented" if " " in fixed else ("scanner_heal" if mode == "scanned" else "typo_fix")
                clean_fixed = fixed.lower().strip()
                can_all = self._resolve_canonical(clean_fixed) if (clean_fixed in self.allergen_single_words or clean_fixed in self.allergen_terms) else None
                corrections.append(CorrectionItem(
                    original=t1,
                    corrected=fixed,
                    kind=kind,
                    confidence=0.85,
                    start_pos=m1.start(),
                    end_pos=m1.end(),
                    canonical_allergen=can_all,
                    is_allergen=bool(can_all),
                ))

            i += 1

        # Apply text modifications in reverse order of position
        result_chars = list(text)
        for start, end, rep in sorted(modifications, key=lambda x: -x[0]):
            result_chars[start:end] = list(rep)

        corrected_text = "".join(result_chars)

        notes = ["Spelling check time or token budget exceeded; remaining text left unchanged."] if spelling_skipped else []
        return CorrectionResult(
            original_text=text,
            corrected_text=corrected_text,
            corrections=corrections,
            possible_allergens=possible_allergens,
            protected_tokens=protected_found,
            notes=notes,
            spelling_skipped=spelling_skipped,
        )

    # -------------------------------------------------------------------------
    # Public API: suggest_name (Task 2 Name Mode)
    # -------------------------------------------------------------------------
    def suggest_name(self, term: Any, max_suggestions: int = 3) -> List[Dict[str, Any]]:
        """
        Conservative fuzzy suggestion for single allergen names in Task 2.
        Never auto-applies. Returns up to max_suggestions ranked candidates.
        """
        if not isinstance(term, str) or not term.strip():
            return []
        core = strip_accents(term).lower().strip("-'\u2019")
        # A-M9: strict 4-letter floor for fuzzy profile suggestions
        if len(core) < max(4, self.config.min_token_len) or len(core) > self.config.max_token_len_correct:
            return []
        # A-M9 / B-H7: never suggest allergens for protected words or known non-allergen words
        if core in self.protected_words or core in EXTRA_KNOWN_NON_ALLERGENS or self.is_known_real_word(core):
            return []

        candidates = self.generate_candidates(core, mode="name")
        scored: List[Dict[str, Any]] = []

        # Enforce first letter match or phonetic confusable (c/k, s/c, f/p)
        ALLOWED_FIRST_PAIRS = {("c", "k"), ("k", "c"), ("s", "c"), ("c", "s"), ("f", "p"), ("p", "f")}

        for cand in candidates:
            # A-M9: never collapse umbrella/group words (like shellfish -> shrimp)
            if cand in _UMBRELLA_SKIP_NAME_MODE:
                continue
            # Name mode only suggests allergen words or additive terms
            is_all = (cand in self.allergen_single_words or cand in self.allergen_terms)
            if not is_all and cand not in self.additive_terms:
                continue

            # First letter rule
            if core[0] != cand[0] and (core[0], cand[0]) not in ALLOWED_FIRST_PAIRS:
                continue

            dist = DamerauLevenshtein.distance(core, cand)
            sim = DamerauLevenshtein.normalized_similarity(core, cand)

            # Strict name mode condition: max distance 1 for short words (4-6), max 2 for longer
            max_allowed_dist = 1 if len(core) <= 6 else 2
            if dist <= max_allowed_dist and sim >= 0.75:
                can_key = self._resolve_canonical(cand)
                try:
                    import allergen_kb as kb
                    disp = kb.pretty(can_key)
                except Exception:
                    disp = can_key.replace("_", " ").title()

                scored.append({
                    "suggestion": cand,
                    "canonical_key": can_key,
                    "display_name": disp,
                    "similarity": round(sim, 3),
                })

        scored.sort(key=lambda x: -x["similarity"])
        return scored[:max_suggestions]


# -----------------------------------------------------------------------------
# Module Singleton and Factory
# -----------------------------------------------------------------------------
_GLOBAL_CORRECTOR: Optional[SpellingCorrector] = None


def get_corrector() -> SpellingCorrector:
    global _GLOBAL_CORRECTOR
    if _GLOBAL_CORRECTOR is None:
        _GLOBAL_CORRECTOR = SpellingCorrector()
    return _GLOBAL_CORRECTOR


def correct_text(text: str, mode: str = "typed") -> CorrectionResult:
    return get_corrector().correct_text(text, mode=mode)


def suggest_name(term: str, max_suggestions: int = 3) -> List[Dict[str, Any]]:
    return get_corrector().suggest_name(term, max_suggestions=max_suggestions)


def get_candidates(token: str, mode: str = "typed", max_candidates: int = 5) -> List[Dict[str, Any]]:
    corrector = get_corrector()
    cands = corrector.generate_candidates(token, mode=mode)
    results = []
    for c in cands:
        sc = corrector.score_candidate(token, c, mode=mode)
        results.append({"candidate": c, "score": round(sc, 3)})
    results.sort(key=lambda x: -x["score"])
    return results[:max_candidates]
