"""
Pure-Python food additive detection and evidence retrieval module for AllerScan (v3 — Phase 6).

Fixes:
  - A-H5: E-number suffix letter allowed ONLY when attached directly (E102 sugar -> e102, not e102s).
  - A-L5: Reordered negation before contains, SO2 / sulphur dioxide / CI19140 / E322 lecithin.
  - B-M5: Native additive names (`names_i18n`) indexed across all 19 languages.
  - B-M6 & C-H4: Clause-scoped English + foreign + multi-item/parenthesized/postfix negation & trace.
  - B-M9: DISTINCT_CHEMICAL_WORDS guard + OCR-only fuzzy matching (`source="photo"`).
  - B-M10: Tag-only matches have `is_trace=False`; synthetic `(-1,-1)` sorts after real text positions.
  - B-M11: `May contain: sulphites` and `May contain traces of: sulphites` colon trace support.
  - B-L15: `validate_additive_data` checks `display_name`, `ins_numbers`, and `names_i18n` collisions.
  - B-L18: `user_sensitivities` normalized for E-numbers, INS numbers, and US colour names.
  - C-H3: Parenthesized/Roman E & INS codes (E160b(i), INS 440(i), E440(I)) self-match; OCR I/l->1
          healing restricted strictly to numeric core; 0 self-match failures across all records.
  - C-M1: Bare "equal" and "pes" removed; context-specific forms only.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from .clause_logic import is_word_char, segment_clauses
except ImportError:
    from clause_logic import is_word_char, segment_clauses

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "additive_warnings.json"

MEDICAL_DISCLAIMER = (
    "If you think you react to this, ask an allergist; "
    "reactions to additives are hard to prove and are rarely confirmed in tests."
)


class AdditiveValidationError(Exception):
    """Raised when additive data fails strict schema or consistency validation."""
    pass


@dataclass
class AdditiveOccurrence:
    matched_text: str
    match_kind: str  # 'e_number', 'name', 'synonym', 'us_colour_name', 'structured_tag', 'i18n_name'
    position: Tuple[int, int]
    is_trace: bool
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AdditiveMatch:
    additive_id: str
    display_name: str
    matched_text: str
    match_kind: str
    position: Tuple[int, int]
    is_trace: bool
    confidence: float
    tier: int
    data: Dict[str, Any]
    all_occurrences: List[AdditiveOccurrence] = field(default_factory=list)
    is_user_listed: bool = False
    asthma_relevant: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["all_occurrences"] = [occ.to_dict() for occ in self.all_occurrences]
        return d


# B-M9: Distinct chemical words that MUST NEVER fuzzy-match an additive
DISTINCT_CHEMICAL_WORDS: Set[str] = {
    "sulfate", "sulfates", "sulphate", "sulphates",
    "bisulfate", "bisulfates", "bisulphate", "bisulphates",
    "persulfate", "persulphate", "thiosulfate", "thiosulphate",
    "aspartate", "aspartates", "aspartic",
    "nitrate", "nitrates", "nitric",
    "phosphate", "phosphates", "phosphoric", "pyrophosphate", "triphosphate", "polyphosphate", "monophosphate", "diphosphate",
    "carbonate", "carbonates", "bicarbonate", "bicarbonates", "carbonic",
    "citrate", "citrates", "citric",
    "acetate", "acetates", "acetic",
    "lactate", "lactates", "lactic",
    "ascorbate", "ascorbates", "ascorbic",
    "benzoyl", "tartrate", "tartrates", "tartaric",
    "malate", "malates", "malic",
    "fumarate", "fumarates", "fumaric",
    "stearate", "stearates", "stearic",
    "palmitate", "palmitates", "palmitic",
    "oleate", "oleates", "oleic",
    "silicate", "silicates", "metasilicate",
    "alginate", "alginates", "gluconate", "gluconates",
    "propionate", "propionates", "propionic",
    "succinate", "succinates", "succinic",
    "chloride", "chlorides", "hydroxide", "peroxide", "monoxide", "trioxide",
    "sulfuric", "sulphuric", "glutamic", "linoleic",
    "caramelized", "caramelised", "caramelization", "caramelisation",
    "potassium", "magnesium", "calcium", "disodium", "trisodium",
    "galactose", "dextrose", "fructose", "sucrose", "maltose", "lactose", "glucose",
}

# Non-additive targets whose negation must NOT swallow subsequent comma-separated additives (C-H4)
NON_ADDITIVE_NEGATED_NOUNS: Set[str] = {
    "sugar", "sugars", "salt", "sodium", "fat", "fats", "oil", "gluten", "wheat",
    "milk", "dairy", "lactose", "egg", "eggs", "soy", "soya", "peanut", "peanuts",
    "nut", "nuts", "cholesterol", "calories", "calorie", "alcohol", "caffeine",
    "yeast", "starch", "water", "gmo", "palm", "trans", "saturated", "sucrose",
    "fructose", "honey", "meat", "animal",
}

# Negation cues (English + foreign B-M6 + multi-item C-H4)
NEGATION_PREFIX_RE = re.compile(
    r"(?:"
    r"\bfree\s+(?:from|of)\b|"
    r"\bno\s+(?:added\s+|artificial\s+)?|"
    r"\bcontains?\s+no\b|"
    r"\bdoes\s+not\s+contain\b|\bdo\s+not\s+contain\b|"
    r"\bnever\s+(?:contains?|uses?)\b|"
    r"\bwithout\b|"
    r"\bzero\s+(?:added\s+|artificial\s+)?|"
    r"\b0%\s+|"
    r"\bnon-|"
    # Foreign negation prefixes (B-M6)
    r"\bsans(?:\s+traces?\s+de|\s+ajout\s+de)?\b|\bne\s+contient\s+pas\b|"
    r"\bohne(?:\s+zusatz\s+von)?\b|\bfrei\s+von\b|\benthält\s+keine?\b|"
    r"\bsin(?:\s+trazas\s+de)?\b|\bno\s+contiene\b|\blibre\s+de\b|"
    r"\bsenza(?:\s+tracce\s+di)?\b|\bnon\s+contiene\b|"
    r"\bsem(?:\s+vestígios\s+de)?\b|\bnão\s+contém\b|"
    r"(?<!\w)(?:بدون|خالٍ?\s+من|خالي\s+من|لا\s+يحتوي\s+على)(?!\w)|"
    r"\bбез\b|\bне\s+содержит\b|"
    r"\btanpa\b|\btidak\s+mengandung\b|\btidak\s+mengandungi\b|\bbebas\b|"
    r"不含|不使用|含まない|불포함|미함유|ปราศจาก|ไม่มี"
    r")",
    re.IGNORECASE,
)

# B-M11 + B-M6: Trace patterns with optional colons and foreign may-contain phrases
TRACE_CLAUSE_RE = re.compile(
    r"(?:"
    r"\bmay\s+contain\s*:?\s*(?:traces?\s+of\s*:?\s*)?|"
    r"\btraces?\s+of\s*:?\s*|"
    r"\bmade\s+in\s+a\s+(?:factory|facility)\s+that\s+(?:also\s+)?(?:handles|processes)\b|"
    r"\bpackaged\s+in\s+a\s+(?:factory|facility)\s+that\s+(?:also\s+)?(?:handles|processes)\b|"
    r"\bproduced\s+on\s+lines\s+that\s+(?:also\s+)?(?:handle|process)\b|"
    # Foreign trace cues (B-M6)
    r"\bpeut\s+contenir(?:\s+des\s+traces?\s+de|\s+des\s+traces?\s+d')?|"
    r"\bkann\s+spuren\s+von\b|\bkann\b.+\benthalten\b|"
    r"\bpuede\s+contener(?:\s+trazas?\s+de)?\b|"
    r"\bpuò\s+contenere(?:\s+tracce\s+di)?\b|"
    r"\bpode\s+conter(?:\s+(?:traços|vestígios)\s+de)?\b|"
    r"\bможет\s+содержать(?:\s+следы)?\b|"
    r"قد\s+يحتوي\s+على|可能含有|อาจมี|혼입될\s*수\s*있습니다|থাকতে\s+পারে"
    r")",
    re.IGNORECASE,
)

# C-H4 postfix free: matches "free", "-free", "and Y free", "- and Y-free"
POSTFIX_FREE_RE = re.compile(r"(?:^|[\s\-])free\s*$", re.IGNORECASE)


def _norm_code_key(code: str) -> str:
    """Canonical lowercase key for E/INS code preserving parens."""
    return re.sub(r"[\s\-]+", "", code.strip().lower())


def _norm_code_key_noparen(code: str) -> str:
    """Canonical lowercase key for E/INS code with parens stripped."""
    return re.sub(r"[\s\-()]+", "", code.strip().lower())


def validate_additive_data(data: Dict[str, Any]) -> List[str]:
    """
    Validate the additive knowledge base data structure (B-L15).
    Checks `id`, `display_name`, `tier`, `sources`, `e_numbers`, `ins_numbers`,
    `us_names`, `synonyms`, and `names_i18n` for schema compliance and collisions.
    Returns a list of error strings (empty if valid).
    """
    errors: List[str] = []

    if not isinstance(data, dict):
        return ["Data root must be a JSON object."]

    if not data.get("version"):
        errors.append("Missing 'version' field.")
    if not data.get("last_reviewed"):
        errors.append("Missing 'last_reviewed' field.")

    additives = data.get("additives")
    if not isinstance(additives, list) or len(additives) == 0:
        errors.append("'additives' must be a non-empty list.")
        return errors

    seen_ids: Set[str] = set()
    alias_to_id: Dict[str, str] = {}
    ins_to_id: Dict[str, str] = {}
    i18n_to_id: Dict[Tuple[str, str], str] = {}
    e_regex = re.compile(r"^E\s*\d{3,4}(?:[a-z]{1,4})?(?:\([a-z0-9]+\))?$", re.IGNORECASE)

    for idx, item in enumerate(additives):
        prefix = f"Additive #{idx}"
        if not isinstance(item, dict):
            errors.append(f"{prefix} is not an object.")
            continue

        a_id = item.get("id")
        if not a_id or not isinstance(a_id, str):
            errors.append(f"{prefix} missing or invalid 'id'.")
        elif a_id in seen_ids:
            errors.append(f"{prefix} duplicate id '{a_id}'.")
        else:
            seen_ids.add(a_id)

        name = item.get("display_name")
        if not name or not isinstance(name, str):
            errors.append(f"{prefix} ('{a_id}') missing 'display_name'.")

        tier = item.get("tier")
        if tier not in (1, 2, 3):
            errors.append(f"{prefix} ('{a_id}') invalid tier '{tier}'. Must be 1, 2, or 3.")

        sources = item.get("sources")
        if not sources or not isinstance(sources, list):
            errors.append(f"{prefix} ('{a_id}') must have a non-empty list of 'sources'.")
        else:
            for s_idx, src in enumerate(sources):
                if isinstance(src, dict):
                    if not src.get("citation"):
                        errors.append(f"{prefix} ('{a_id}') source #{s_idx} missing 'citation'.")
                elif isinstance(src, str):
                    if not src.strip():
                        errors.append(f"{prefix} ('{a_id}') source #{s_idx} empty string.")
                else:
                    errors.append(f"{prefix} ('{a_id}') source #{s_idx} invalid format.")

        e_nums = item.get("e_numbers", [])
        if not isinstance(e_nums, list):
            errors.append(f"{prefix} ('{a_id}') 'e_numbers' must be a list.")
        else:
            for en in e_nums:
                if not isinstance(en, str) or not e_regex.match(en.replace(" ", "")):
                    errors.append(f"{prefix} ('{a_id}') invalid E-number format '{en}'.")

        # B-L15: Check ins_numbers collisions
        ins_nums = item.get("ins_numbers", [])
        if isinstance(ins_nums, list):
            for ins in ins_nums:
                if not isinstance(ins, str) or not ins.strip():
                    continue
                ins_key = _norm_code_key_noparen(ins)
                if ins_key in ins_to_id and ins_to_id[ins_key] != a_id:
                    errors.append(
                        f"INS number collision for '{ins}': shared between '{ins_to_id[ins_key]}' and '{a_id}'."
                    )
                ins_to_id[ins_key] = a_id

        # B-L15: Collect display_name + e_numbers + us_names + synonyms and verify collisions
        all_aliases = []
        if isinstance(name, str) and name.strip():
            all_aliases.append(" ".join(name.lower().split()))
        for en in (e_nums if isinstance(e_nums, list) else []):
            all_aliases.append(_norm_code_key_noparen(en))
        for us_n in item.get("us_names", []):
            all_aliases.append(" ".join(us_n.lower().split()))
        for syn in item.get("synonyms", []):
            all_aliases.append(" ".join(syn.lower().split()))

        for alias in all_aliases:
            if not alias:
                continue
            if alias in alias_to_id and alias_to_id[alias] != a_id:
                errors.append(
                    f"Alias collision for '{alias}': shared between '{alias_to_id[alias]}' and '{a_id}'."
                )
            alias_to_id[alias] = a_id

        # B-L15: Check names_i18n collisions per language
        names_i18n = item.get("names_i18n")
        if isinstance(names_i18n, dict):
            for lang_code, nlist in names_i18n.items():
                if not isinstance(nlist, list):
                    continue
                for nval in nlist:
                    n_norm = " ".join(unicodedata.normalize("NFC", str(nval)).lower().split())
                    if not n_norm:
                        continue
                    ik = (lang_code, n_norm)
                    if ik in i18n_to_id and i18n_to_id[ik] != a_id:
                        errors.append(
                            f"names_i18n collision for ({lang_code}, '{n_norm}'): "
                            f"shared between '{i18n_to_id[ik]}' and '{a_id}'."
                        )
                    i18n_to_id[ik] = a_id

    return errors


_CACHED_DATA: Optional[Dict[str, Any]] = None
_DETECTOR_CACHE: Optional[AdditiveDetector] = None


def load_additive_data(file_path: Optional[Path] = None, force_reload: bool = False) -> Dict[str, Any]:
    """Load and validate the additive knowledge base."""
    global _CACHED_DATA
    if _CACHED_DATA is not None and not force_reload and file_path is None:
        return _CACHED_DATA

    p = Path(file_path) if file_path is not None else DATA_FILE
    if not p.exists():
        raise FileNotFoundError(f"Additive data file not found at: {p}")

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    errors = validate_additive_data(data)
    if errors:
        raise AdditiveValidationError(f"Additive data validation failed ({len(errors)} errors):\n" + "\n".join(errors))

    if file_path is None:
        _CACHED_DATA = data
    return data


def reset_detector_cache() -> None:
    """Clear singleton caches (useful in tests)."""
    global _CACHED_DATA, _DETECTOR_CACHE
    _CACHED_DATA = None
    _DETECTOR_CACHE = None


def _levenshtein_distance(s1: str, s2: str) -> int:
    """Compute exact Levenshtein distance between two short strings."""
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def _make_phrase_pattern(phrase: str) -> str:
    """
    Build a regex pattern for an additive phrase that handles trailing/leading
    punctuation such as parentheses (`Caramel color (sulfite-treated)`, `PES (E407a)`)
    or trademarks (`Equal®`) cleanly (C-H3).
    """
    esc = re.escape(phrase).replace(r"\ ", r"\s+")
    left = r"(?<!\w)" if phrase and (phrase[0].isalnum() or phrase[0] == "_") else ""
    right = r"(?!\w)" if phrase and (phrase[-1].isalnum() or phrase[-1] == "_") else ""
    return f"{left}{esc}{right}"


class AdditiveDetector:
    """
    Pure-Python detector engine for food additives in ingredient texts (v3).
    """

    def __init__(self, data: Optional[Dict[str, Any]] = None):
        if data is None:
            data = load_additive_data()
        self.data = data
        self.additives = {a["id"]: a for a in data.get("additives", [])}
        self._build_indexes()

    def _build_indexes(self):
        # E-number & INS-number map: normalized string (both with and without parens) -> additive_id (C-H3)
        self.e_map: Dict[str, str] = {}
        self.known_e_codes: Set[str] = set()

        for a_id, a in self.additives.items():
            for en in a.get("e_numbers", []):
                k_paren = _norm_code_key(en)
                k_noparen = _norm_code_key_noparen(en)
                self.e_map[k_paren] = a_id
                self.e_map[k_noparen] = a_id
                code = k_noparen.lstrip("e")
                self.known_e_codes.add(code)
            for ins in a.get("ins_numbers", []):
                k_paren = f"ins{_norm_code_key(ins)}"
                k_noparen = f"ins{_norm_code_key_noparen(ins)}"
                self.e_map[k_paren] = a_id
                self.e_map[k_noparen] = a_id
                self.known_e_codes.add(_norm_code_key_noparen(ins))

        # US Colour Names map
        self.us_colour_map: Dict[str, str] = {
            "yellow 5": "tartrazine",
            "yellow no 5": "tartrazine",
            "yellow no. 5": "tartrazine",
            "yellow #5": "tartrazine",
            "fd&c yellow 5": "tartrazine",
            "fd&c yellow no 5": "tartrazine",
            "fd&c yellow no. 5": "tartrazine",
            "yellow 6": "sunset_yellow",
            "yellow no 6": "sunset_yellow",
            "yellow no. 6": "sunset_yellow",
            "yellow #6": "sunset_yellow",
            "fd&c yellow 6": "sunset_yellow",
            "fd&c yellow no 6": "sunset_yellow",
            "fd&c yellow no. 6": "sunset_yellow",
            "red 40": "allura_red",
            "red no 40": "allura_red",
            "red no. 40": "allura_red",
            "red #40": "allura_red",
            "fd&c red 40": "allura_red",
            "fd&c red no 40": "allura_red",
            "fd&c red no. 40": "allura_red",
            "blue 1": "brilliant_blue",
            "blue no 1": "brilliant_blue",
            "blue no. 1": "brilliant_blue",
            "blue #1": "brilliant_blue",
            "fd&c blue 1": "brilliant_blue",
            "fd&c blue no 1": "brilliant_blue",
            "fd&c blue no. 1": "brilliant_blue",
            "blue 2": "indigo_carmine",
            "blue no 2": "indigo_carmine",
            "blue no. 2": "indigo_carmine",
            "blue #2": "indigo_carmine",
            "fd&c blue 2": "indigo_carmine",
            "fd&c blue no 2": "indigo_carmine",
            "fd&c blue no. 2": "indigo_carmine",
        }

        # English names, synonyms, US names & multilingual native names (B-M5)
        self.exact_phrase_map: Dict[str, str] = {}
        self.i18n_latin_map: Dict[str, str] = {}
        self.i18n_nonlatin_terms: List[Tuple[str, str]] = []  # (nfc_lower_term, a_id)
        self.fuzzy_candidates: List[Tuple[str, str]] = []  # (word >= 8 chars, a_id)
        # B-L18: reverse map for user_sensitivities normalization
        self.sensitivity_lookup: Dict[str, str] = {}

        for a_id, a in self.additives.items():
            self.sensitivity_lookup[a_id.lower()] = a_id
            for en in a.get("e_numbers", []):
                self.sensitivity_lookup[_norm_code_key(en)] = a_id
                self.sensitivity_lookup[_norm_code_key_noparen(en)] = a_id
            for ins in a.get("ins_numbers", []):
                self.sensitivity_lookup[f"ins{_norm_code_key(ins)}"] = a_id
                self.sensitivity_lookup[f"ins{_norm_code_key_noparen(ins)}"] = a_id

            names = [a.get("display_name", "")] + a.get("synonyms", []) + a.get("us_names", [])
            for n in names:
                if not n:
                    continue
                n_norm = " ".join(unicodedata.normalize("NFC", n).lower().split())
                self.exact_phrase_map[n_norm] = a_id
                self.sensitivity_lookup[n_norm] = a_id
                if len(n_norm) >= 8 and " " not in n_norm and n_norm.isalpha():
                    self.fuzzy_candidates.append((n_norm, a_id))

            # B-M5: Index names_i18n across all 19 languages
            names_i18n = a.get("names_i18n") or {}
            if isinstance(names_i18n, dict):
                for lg, nlist in names_i18n.items():
                    if not isinstance(nlist, list):
                        continue
                    for nv in nlist:
                        n_norm = " ".join(unicodedata.normalize("NFC", str(nv)).lower().split())
                        if not n_norm:
                            continue
                        self.sensitivity_lookup[n_norm] = a_id
                        # Latin script terms go into phrase regex; non-Latin go into boundary-aware scanner
                        if re.search(r"[a-zA-Z\u00C0-\u024F]", n_norm) and not re.search(
                            r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u09FF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]",
                            n_norm,
                        ):
                            self.i18n_latin_map.setdefault(n_norm, a_id)
                        else:
                            self.i18n_nonlatin_terms.append((n_norm, a_id))

        for us_k, aid in self.us_colour_map.items():
            self.sensitivity_lookup[us_k] = aid

        # Deduplicate & sort non-Latin terms longest-first
        seen_nl: Set[Tuple[str, str]] = set()
        dedup_nl: List[Tuple[str, str]] = []
        for term, aid in sorted(self.i18n_nonlatin_terms, key=lambda kv: -len(kv[0])):
            if (term, aid) not in seen_nl:
                seen_nl.add((term, aid))
                dedup_nl.append((term, aid))
        self.i18n_nonlatin_terms = dedup_nl

        # Combined Latin exact phrases (English + i18n Latin), longest first.
        # Indexed by first lowercase token for O(1) lookup per word (< 5 ms on 5,000 words!).
        self.all_latin_phrase_map: Dict[str, str] = dict(self.i18n_latin_map)
        self.all_latin_phrase_map.update(self.exact_phrase_map)  # English takes priority on tie
        self.latin_by_first_word: Dict[str, List[Tuple[str, str, re.Pattern]]] = {}
        for p in sorted(self.all_latin_phrase_map.keys(), key=lambda x: -len(x)):
            m_fw = re.match(r"[a-zA-Z\u00C0-\u024F0-9]+", p)
            if not m_fw:
                continue
            fw = m_fw.group(0)
            pat = re.compile(_make_phrase_pattern(p), re.IGNORECASE)
            self.latin_by_first_word.setdefault(fw, []).append((p, self.all_latin_phrase_map[p], pat))
        self._latin_word_scan_re = re.compile(r"[a-zA-Z\u00C0-\u024F0-9]+")

        # Regex for US colour patterns
        self.us_colour_regex = re.compile(
            r"\b(?:FD&C\s+)?(Yellow|Red|Blue)\s*(?:No\.?|#)?\s*(\d+)(?:\s+Lake)?\b",
            re.IGNORECASE,
        )

        # A-H5 + C-H3: Candidate E-number / INS-number regex.
        # Case-sensitive numeric core [0-9OoIl] so lowercase 'i' in E440i/E440ii/E100i is NEVER
        # eaten as OCR '1'; suffix letter allowed ONLY when directly attached (no space!).
        self.cand_e_regex = re.compile(
            r"(?<![a-zA-Z0-9])"
            r"(?P<prefix>[Ee]|[Ii][Nn][Ss])"
            r"(?P<sep>[\s\-]*)"
            r"(?P<core>[0-9][0-9OoIl]{2,3}|[OoIl][0-9OoIl]{2})"
            r"(?P<suf>[a-zA-Z]{1,2})?"
            r"(?P<paren>\([a-zA-Z0-9]{1,4}\))?"
            r"(?![a-zA-Z0-9])"
        )

    def _normalize_user_sensitivities(self, user_sensitivities: Optional[Set[str]]) -> Set[str]:
        """Resolve raw user sensitivity strings (IDs, E-numbers, INS, US colour names, synonyms) to canonical IDs (B-L18)."""
        resolved: Set[str] = set()
        for raw in (user_sensitivities or set()):
            if not raw:
                continue
            low = " ".join(unicodedata.normalize("NFC", str(raw)).lower().split())
            if low in self.additives:
                resolved.add(low)
                continue
            if low in self.sensitivity_lookup:
                resolved.add(self.sensitivity_lookup[low])
                continue
            # Normalize E-102 / E 102 / INS 102 / e160b(i)
            code_noparen = _norm_code_key_noparen(low)
            if code_noparen in self.e_map:
                resolved.add(self.e_map[code_noparen])
                continue
            # Normalize US colour name patterns like "Yellow #5" / "FD&C Yellow No. 5"
            m_us = self.us_colour_regex.search(low)
            if m_us:
                us_k = f"{m_us.group(1).lower()} {m_us.group(2)}"
                if us_k in self.us_colour_map:
                    resolved.add(self.us_colour_map[us_k])
                    continue
        return resolved

    def _clause_bounds(self, text: str, start: int, end: int) -> Tuple[int, int]:
        """Find enclosing sentence/clause boundaries (. ; ! ? 。 ۔ \\n) around [start, end)."""
        # Walk backwards to sentence terminator
        c_start = 0
        for idx in range(start - 1, -1, -1):
            ch = text[idx]
            if ch in ";\n!?。｡۔।":
                c_start = idx + 1
                break
            if ch == ".":
                # Protect decimals (12.5) and "No."
                is_dec = idx > 0 and text[idx - 1].isdigit() and idx + 1 < len(text) and text[idx + 1].isdigit()
                is_no = idx >= 2 and text[idx - 2:idx].lower() == "no"
                if not is_dec and not is_no:
                    c_start = idx + 1
                    break

        c_end = len(text)
        for idx in range(end, len(text)):
            ch = text[idx]
            if ch in ";\n!?。｡۔।":
                c_end = idx
                break
            if ch == ".":
                is_dec = idx > 0 and text[idx - 1].isdigit() and idx + 1 < len(text) and text[idx + 1].isdigit()
                is_no = idx >= 2 and text[idx - 2:idx].lower() == "no"
                if not is_dec and not is_no:
                    c_end = idx
                    break

        return c_start, c_end

    def _is_negated(self, text: str, start: int, end: int) -> bool:
        """
        Clause-scoped negation check for additives (A-L5, B-M6, C-H4):
          - Checks negation BEFORE any affirmative 'contains' check (`does not contain tartrazine` -> True).
          - Covers multi-item lists (`Free from E220 and E120`, `Without E102, E110, E129`,
            `No added sulphites, nitrites, or sorbates`, `Contains no tartrazine, sunset yellow, or carmine`).
          - Covers parenthesized lists (`Free from artificial colours (E102, E110, E129)`).
          - Covers postfix compound lists (`Sulphite and benzoate free`, `Sulfite- and nitrite-free`).
          - Covers foreign negation (`sans E211`, `ohne E220`, `sin E211`, `senza E211`, `بدون E211`).
          - Protects non-additive negations followed by a comma (`No added sugar, E220` -> False,
            `Sugar free, E951` -> False).
        """
        c_start, c_end = self._clause_bounds(text, start, end)
        clause = text[c_start:c_end]
        rel_s = start - c_start
        rel_e = end - c_start

        before = clause[:rel_s]
        after = clause[rel_e:]

        # 1. Check for contrast boundary ("but", "however", "mais", "aber", "pero", "ma") between negation and match
        contrast_m = list(re.finditer(r"\b(?:but|however|except|mais|aber|pero|ma|однако|لكن)\b", before, re.I))
        if contrast_m:
            before = before[contrast_m[-1].end():]

        # 2. Check affirmative "contains" ONLY when NOT preceded by negation ("does not contain" / "contains no" / "never contains")
        # Find last negation prefix match in `before`
        neg_matches = list(NEGATION_PREFIX_RE.finditer(before))
        if neg_matches:
            last_neg = neg_matches[-1]
            between = before[last_neg.end():]
            # Check if an affirmative cue (like ", contains ") restarted positive scope after the negation
            if re.search(r",\s*(?:contains|with|includes|contient|enthält|contiene)\b", between, re.I):
                pass
            else:
                # Guard C-H4: "No added sugar, E220" — if the negation's immediate noun before a comma
                # is purely a non-additive word (sugar/salt/fat/gluten/milk...), negation ended at that comma!
                comma_idx = between.find(",")
                if comma_idx != -1:
                    # Only apply non-additive comma break if we are NOT inside open parentheses
                    pre_comma = between[:comma_idx]
                    open_parens = pre_comma.count("(") - pre_comma.count(")")
                    if open_parens <= 0:
                        pre_words = re.findall(r"[a-zA-Z]+", pre_comma.lower())
                        # Filter filler adjectives
                        content_pre = [w for w in pre_words if w not in ("added", "artificial", "any", "all", "refined", "extra")]
                        if content_pre and all(w in NON_ADDITIVE_NEGATED_NOUNS for w in content_pre):
                            # Negation was strictly on sugar/salt/fat; does not negate E220 after the comma!
                            pass
                        else:
                            return True
                    else:
                        return True
                else:
                    return True

        # 3. Check postfix negation ("sulphite free", "sulfite free wine", "E211-free",
        #    "Sulphite and benzoate free", "Sulfite- and nitrite-free sausage")
        post_seg = after
        comma_after = post_seg.find(",")
        if comma_after != -1:
            post_seg = post_seg[:comma_after]
        if re.match(
            r"^(?:[\s\-]+free\b|[\s\-]*(?:and|or|&)\s+[a-zA-Z0-9\-\s]{1,35}?[\s\-]free\b)",
            post_seg,
            re.IGNORECASE,
        ):
            return True

        # Foreign postfix negations (Turkish -sız/-siz/içermez, Bengali মুক্ত/ছাড়া, Japanese 不使用/含まない, Korean 없음/불포함)
        if re.match(r"^\s*(?:içermez|icermez|মুক্ত|ছাড়া|নেই|मुक्त|रहित|نہیں|不使用|含まない|없음|불포함|미함유)", after, re.I):
            return True

        return False

    def _is_trace(self, text: str, start: int, end: int) -> bool:
        """Clause-scoped precautionary trace check (B-M6, B-M11)."""
        c_start, c_end = self._clause_bounds(text, start, end)
        pre_chunk = text[c_start:start]
        if TRACE_CLAUSE_RE.search(pre_chunk):
            return True
        # SOV languages (Japanese/Korean/Bengali/Turkish): trace cue can appear after the additive in the same clause
        post_chunk = text[end:c_end]
        if re.search(r"(?:혼입될\s*수\s*있습니다|থাকতে\s+পারে|içerebilir|含まれる可能性)", post_chunk, re.I):
            return True
        return False

    def _heal_candidate_e_number(self, m: re.Match) -> Tuple[Optional[str], bool]:
        """
        Heal scanner OCR confusions STRICTLY inside the numeric `core` group (C-H3).
        NEVER heal `I`/`l` inside parenthesized Roman numerals `(I)`, `(II)` or suffix letters!
        Returns `(normalized_e_code_noparen, was_healed)`.
        """
        prefix = m.group("prefix").lower()
        sep = m.group("sep") or ""
        core = m.group("core") or ""
        suf = (m.group("suf") or "").lower()
        paren = (m.group("paren") or "").lower()

        healed_core = ""
        was_healed = bool(sep and sep.strip() == "" and len(sep) > 0 and False)
        for ch in core:
            if ch in ("O", "o"):
                healed_core += "0"
                was_healed = True
            elif ch in ("l", "I"):
                healed_core += "1"
                was_healed = True
            else:
                healed_core += ch

        if not healed_core.isdigit():
            return None, False

        # Keep suffix & paren untouched (only lowercased), strip parens for lookup consistency
        norm_key = f"{prefix}{healed_core}{suf}{paren}"
        return norm_key, was_healed

    def detect(
        self,
        text: str,
        structured_tags: Optional[List[str]] = None,
        user_sensitivities: Optional[Set[str]] = None,
        user_has_asthma: bool = False,
        *,
        source: str = "typed",
    ) -> List[AdditiveMatch]:
        """
        Scan ingredient text for additives and return a deduplicated list of AdditiveMatch.
        Fuzzy 1-edit matching runs ONLY when `source == "photo"` (B-M9).
        """
        if not text and not structured_tags:
            return []

        resolved_user_sens = self._normalize_user_sensitivities(user_sensitivities)
        raw_text = text or ""
        # Use NFC (preserves Bengali/Devanagari/accented forms cleanly for native names, B-M5)
        clean_text = unicodedata.normalize("NFC", raw_text)

        hits: Dict[str, List[AdditiveOccurrence]] = {}
        covered_spans: List[Tuple[int, int]] = []

        def _is_covered(s: int, e: int) -> bool:
            return any(cs <= s and e <= ce for cs, ce in covered_spans)

        # -------------------------------------------------------------
        # 1. Candidate E-numbers & INS numbers (A-H5, C-H3)
        # -------------------------------------------------------------
        for m in self.cand_e_regex.finditer(clean_text):
            matched_span = m.span()
            raw_str = m.group(0)

            # Guard 1: Must not be preceded by Vitamin / Vit
            pre_start = max(0, matched_span[0] - 15)
            pre_window = clean_text[pre_start:matched_span[0]]
            if re.search(r"\bvit(?:amin|\.)?\s*$", pre_window, re.IGNORECASE):
                continue

            # Guard 2: Must not be immediately followed by measurement units (e.g. "E 120 g")
            post_end = min(len(clean_text), matched_span[1] + 12)
            post_window = clean_text[matched_span[1]:post_end]
            if re.match(r"^\s*(?:g|mg|kg|ml|l|oz|lb|%|cm|mm)\b", post_window, re.IGNORECASE):
                continue

            norm_key, was_healed = self._heal_candidate_e_number(m)
            if not norm_key:
                continue

            a_id = self.e_map.get(norm_key) or self.e_map.get(_norm_code_key_noparen(norm_key))
            if not a_id:
                continue

            if self._is_negated(clean_text, matched_span[0], matched_span[1]):
                continue

            is_tr = self._is_trace(clean_text, matched_span[0], matched_span[1])
            conf = 0.85 if was_healed else 1.0
            covered_spans.append(matched_span)
            hits.setdefault(a_id, []).append(
                AdditiveOccurrence(
                    matched_text=raw_str,
                    match_kind="e_number",
                    position=matched_span,
                    is_trace=is_tr,
                    confidence=conf,
                )
            )

        # -------------------------------------------------------------
        # 2. US Colour Names
        # -------------------------------------------------------------
        for m in self.us_colour_regex.finditer(clean_text):
            raw_str = m.group(0)
            col_name = m.group(1).lower()
            num_str = m.group(2)
            key = f"{col_name} {num_str}"
            a_id = self.us_colour_map.get(key)
            if not a_id:
                continue

            matched_span = m.span()
            if self._is_negated(clean_text, matched_span[0], matched_span[1]):
                continue

            is_tr = self._is_trace(clean_text, matched_span[0], matched_span[1])
            covered_spans.append(matched_span)
            hits.setdefault(a_id, []).append(
                AdditiveOccurrence(
                    matched_text=raw_str,
                    match_kind="us_colour_name",
                    position=matched_span,
                    is_trace=is_tr,
                    confidence=1.0,
                )
            )

        # -------------------------------------------------------------
        # 3. Names, Synonyms & Latin i18n Names (O(1) first-word indexed, longest-first)
        # -------------------------------------------------------------
        low_clean = clean_text.lower()
        for wm in self._latin_word_scan_re.finditer(low_clean):
            fw = wm.group(0)
            bucket = self.latin_by_first_word.get(fw)
            if not bucket:
                continue
            w_start = wm.start()
            if _is_covered(w_start, wm.end()):
                continue
            for phrase_norm, a_id, pat in bucket:
                m = pat.match(clean_text, pos=w_start)
                if not m:
                    continue
                matched_span = m.span()
                if _is_covered(matched_span[0], matched_span[1]):
                    break
                if self._is_negated(clean_text, matched_span[0], matched_span[1]):
                    covered_spans.append(matched_span)
                    break
                is_tr = self._is_trace(clean_text, matched_span[0], matched_span[1])
                covered_spans.append(matched_span)
                raw_str = m.group(0)
                if phrase_norm == self.additives[a_id]["display_name"].lower():
                    mkind = "name"
                elif phrase_norm in self.exact_phrase_map:
                    mkind = "synonym"
                else:
                    mkind = "i18n_name"
                hits.setdefault(a_id, []).append(
                    AdditiveOccurrence(
                        matched_text=raw_str,
                        match_kind=mkind,
                        position=matched_span,
                        is_trace=is_tr,
                        confidence=1.0,
                    )
                )
                break

        # -------------------------------------------------------------
        # 3b. Non-Latin native additive names (B-M5: Bengali, Hindi, Arabic, CJK, Thai, Korean, Russian)
        # -------------------------------------------------------------
        if re.search(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u09FF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]", clean_text):
            low_nfc = clean_text.lower()
            for term, a_id in self.i18n_nonlatin_terms:
                if term not in low_nfc:
                    continue
                is_cjk_th = bool(re.search(r"[\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF]", term))
                pos = low_nfc.find(term)
                while pos != -1:
                    end_p = pos + len(term)
                    if not _is_covered(pos, end_p):
                        ok_b = True
                        if not is_cjk_th:
                            if pos > 0 and is_word_char(low_nfc[pos - 1]):
                                ok_b = False
                            if end_p < len(low_nfc) and is_word_char(low_nfc[end_p]):
                                ok_b = False
                        if ok_b and not self._is_negated(clean_text, pos, end_p):
                            is_tr = self._is_trace(clean_text, pos, end_p)
                            covered_spans.append((pos, end_p))
                            hits.setdefault(a_id, []).append(
                                AdditiveOccurrence(
                                    matched_text=clean_text[pos:end_p],
                                    match_kind="i18n_name",
                                    position=(pos, end_p),
                                    is_trace=is_tr,
                                    confidence=1.0,
                                )
                            )
                    pos = low_nfc.find(term, pos + 1)

        # -------------------------------------------------------------
        # 4. OCR-only Levenshtein 1-char fuzzy matching for words >= 8 letters (B-M9)
        # -------------------------------------------------------------
        if source == "photo":
            candidate_words = set(re.findall(r"\b[a-zA-Z]{8,}\b", clean_text))
            matched_fuzzy_targets: Dict[str, Tuple[str, str]] = {}

            for raw_token in candidate_words:
                token = raw_token.lower()
                if token in self.all_latin_phrase_map or token in DISTINCT_CHEMICAL_WORDS:
                    continue
                for target_word, a_id in self.fuzzy_candidates:
                    if abs(len(token) - len(target_word)) > 1:
                        continue
                    if _levenshtein_distance(token, target_word) == 1:
                        matched_fuzzy_targets[token] = (target_word, a_id)
                        break

            if matched_fuzzy_targets:
                for w_match in re.finditer(r"\b[a-zA-Z]{8,}\b", clean_text):
                    token = w_match.group(0).lower()
                    if token in matched_fuzzy_targets:
                        target_word, a_id = matched_fuzzy_targets[token]
                        token_span = w_match.span()
                        if not _is_covered(token_span[0], token_span[1]) and not self._is_negated(clean_text, token_span[0], token_span[1]):
                            is_tr = self._is_trace(clean_text, token_span[0], token_span[1])
                            covered_spans.append(token_span)
                            hits.setdefault(a_id, []).append(
                                AdditiveOccurrence(
                                    matched_text=w_match.group(0),
                                    match_kind="synonym",
                                    position=token_span,
                                    is_trace=is_tr,
                                    confidence=0.85,
                                )
                            )

        # -------------------------------------------------------------
        # 5. Merge structured tags (e.g. from Open Food Facts)
        # -------------------------------------------------------------
        if structured_tags:
            for tag in structured_tags:
                clean_tag = re.sub(r"^[a-z]{2,3}:", "", tag.strip().lower())
                k_np = _norm_code_key_noparen(clean_tag)
                a_id = self.e_map.get(k_np) or self.e_map.get(_norm_code_key(clean_tag))
                if a_id:
                    hits.setdefault(a_id, []).append(
                        AdditiveOccurrence(
                            matched_text=tag,
                            match_kind="structured_tag",
                            position=(-1, -1),
                            is_trace=False,
                            confidence=1.0,
                        )
                    )

        # -------------------------------------------------------------
        # 6. Build Deduplicated AdditiveMatch List (B-M10, B-L18)
        # -------------------------------------------------------------
        return self._finalize_matches(hits, resolved_user_sens, user_has_asthma)

    def _finalize_matches(
        self,
        hits: Dict[str, List[AdditiveOccurrence]],
        resolved_user_sens: Set[str],
        user_has_asthma: bool,
    ) -> List[AdditiveMatch]:
        results: List[AdditiveMatch] = []
        for a_id, occurrences in hits.items():
            a_data = self.additives[a_id]
            # B-M10: real text occurrences always sort BEFORE synthetic (-1, -1) structured tags
            occurrences.sort(key=lambda o: (o.match_kind == "structured_tag", -o.confidence, o.position[0]))
            primary = occurrences[0]

            # B-M10: tag-only matches MUST have is_trace=False (never all([]) == True!)
            text_occs = [o for o in occurrences if o.match_kind != "structured_tag"]
            is_all_trace = bool(text_occs) and all(o.is_trace for o in text_occs)

            # B-L18: check normalized user sensitivities
            is_listed = a_id in resolved_user_sens
            asthma_relevant = user_has_asthma and a_id in ("sulfites", "sulfite_caramel")

            results.append(
                AdditiveMatch(
                    additive_id=a_id,
                    display_name=a_data["display_name"],
                    matched_text=primary.matched_text,
                    match_kind=primary.match_kind,
                    position=primary.position,
                    is_trace=is_all_trace,
                    confidence=primary.confidence,
                    tier=a_data["tier"],
                    data=a_data,
                    all_occurrences=occurrences,
                    is_user_listed=is_listed,
                    asthma_relevant=asthma_relevant,
                )
            )

        results.sort(key=lambda r: (not r.is_user_listed, r.tier, r.display_name))
        return results


def get_detector() -> AdditiveDetector:
    """Singleton getter for AdditiveDetector."""
    global _DETECTOR_CACHE
    if _DETECTOR_CACHE is None:
        _DETECTOR_CACHE = AdditiveDetector()
    return _DETECTOR_CACHE


def detect_additives(
    text: str,
    structured_tags: Optional[List[str]] = None,
    user_sensitivities: Optional[Set[str]] = None,
    user_has_asthma: bool = False,
    *,
    source: str = "typed",
) -> List[AdditiveMatch]:
    """Convenience helper to detect additives in an ingredient text."""
    return get_detector().detect(
        text=text,
        structured_tags=structured_tags,
        user_sensitivities=user_sensitivities,
        user_has_asthma=user_has_asthma,
        source=source,
    )


def detect_additives_multi_text(
    texts: List[str],
    structured_tags: Optional[List[str]] = None,
    user_sensitivities: Optional[Set[str]] = None,
    user_has_asthma: bool = False,
    *,
    source: str = "typed",
) -> List[AdditiveMatch]:
    """
    Run detection across multiple ingredient texts (e.g. original OCR text + translated text),
    unioning occurrences so that translations dropping an E-number or name do not miss an additive.
    """
    detector = get_detector()
    combined_hits: Dict[str, List[AdditiveOccurrence]] = {}

    for txt in texts:
        if not txt:
            continue
        sub_matches = detector.detect(
            text=txt,
            structured_tags=None,
            user_sensitivities=user_sensitivities,
            user_has_asthma=user_has_asthma,
            source=source,
        )
        for m in sub_matches:
            combined_hits.setdefault(m.additive_id, []).extend(m.all_occurrences)

    if structured_tags:
        for tag in structured_tags:
            clean_tag = re.sub(r"^[a-z]{2,3}:", "", tag.strip().lower())
            k_np = _norm_code_key_noparen(clean_tag)
            a_id = detector.e_map.get(k_np) or detector.e_map.get(_norm_code_key(clean_tag))
            if a_id:
                combined_hits.setdefault(a_id, []).append(
                    AdditiveOccurrence(
                        matched_text=tag,
                        match_kind="structured_tag",
                        position=(-1, -1),
                        is_trace=False,
                        confidence=1.0,
                    )
                )

    resolved_user_sens = detector._normalize_user_sensitivities(user_sensitivities)
    return detector._finalize_matches(combined_hits, resolved_user_sens, user_has_asthma)


def render_additive_card_html(m: AdditiveMatch) -> str:
    """
    Render a single additive detail card as escaped HTML.
    Never uses red, warning banners, or alarming icons.
    """
    tier_labels = {
        1: "Tier 1: Regulated / well documented",
        2: "Tier 2: Case reports of allergic reactions",
        3: "Tier 3: Commonly blamed (not confirmed in blinded tests)",
    }
    tier_label = tier_labels.get(m.tier, f"Tier {m.tier}")

    pills = [f'<span class="pill">{html.escape(tier_label)}</span>']
    if m.is_user_listed:
        pills.append('<span class="pill pill-user">You listed this</span>')
    if m.is_trace:
        pills.append('<span class="pill">Precautionary trace</span>')

    found_words = sorted(list(set(occ.matched_text for occ in m.all_occurrences)))
    found_str = ", ".join(found_words) if found_words else m.matched_text

    e_nums = m.data.get("e_numbers", [])
    us_names = m.data.get("us_names", [])
    numbers_str = ", ".join(e_nums) if e_nums else ""
    if us_names:
        numbers_str = f"{numbers_str} (US: {', '.join(us_names[:2])})" if numbers_str else f"US: {', '.join(us_names[:2])}"

    cls_str = f"What it is: {html.escape(m.data.get('class', '').capitalize())} ({html.escape(m.data.get('origin', ''))})"
    if numbers_str:
        cls_str += f" &bull; {html.escape(numbers_str)}"

    groups = ", ".join(m.data.get("relevant_groups", []))
    reactions = ", ".join(m.data.get("reactions", []))
    foods = ", ".join(m.data.get("related_foods", []))

    source_links = []
    for s in m.data.get("sources", []):
        if isinstance(s, dict):
            c = html.escape(s.get("citation", "Source"))
            u = html.escape(s.get("url", "#"))
            source_links.append(f'<a href="{u}" target="_blank" rel="noopener noreferrer" style="color:#4B5B73;text-decoration:underline;">{c}</a>')
        elif isinstance(s, str):
            source_links.append(html.escape(s))
    sources_html = " &bull; ".join(source_links) if source_links else "Official additive registers"

    extra_notes = []
    if m.data.get("note"):
        extra_notes.append(
            f'<div style="margin-top:6px;padding:6px 10px;background:#F4F6F9;border-radius:4px;font-size:0.84rem;">'
            f'<strong>Note:</strong> {html.escape(str(m.data["note"]))}</div>'
        )
    if m.asthma_relevant:
        extra_notes.append(
            '<div style="margin-top:6px;padding:6px 10px;background:#EAF0F6;border-radius:4px;font-size:0.84rem;">'
            '<strong>Asthma note:</strong> Sulfites are the additive most often linked to breathing symptoms in people with asthma.</div>'
        )
    if m.tier == 3:
        weak_note = m.data.get("weak_evidence_note") or "Controlled double-blind placebo challenges have not confirmed a causal link."
        extra_notes.append(
            f'<div style="margin-top:6px;padding:6px 10px;background:#F0F4F8;border-radius:4px;font-size:0.84rem;color:#4B5B73;">'
            f'<strong>Clinical evidence:</strong> {html.escape(weak_note)}</div>'
        )

    extra_html = "".join(extra_notes)

    card = f"""<div class="additive-card">
  <div class="title">{html.escape(m.display_name)}</div>
  <div style="margin-bottom:8px;">{"".join(pills)}</div>
  <div style="color:#4B5B73;font-size:0.84rem;margin-bottom:6px;">{cls_str}</div>
  <div style="margin-bottom:4px;"><strong>Words found:</strong> <code>{html.escape(found_str)}</code></div>
  <div style="margin-bottom:4px;"><strong>Overview:</strong> {html.escape(m.data.get("description", ""))}</div>
  <div style="margin-bottom:4px;"><strong>Reported reactions:</strong> {html.escape(reactions)}</div>
  <div style="margin-bottom:4px;"><strong>Mainly relevant for:</strong> {html.escape(groups)}</div>
  <div style="margin-bottom:4px;"><strong>How rare & evidence:</strong> {html.escape(m.data.get("rarity", ""))}</div>
  {f'<div style="margin-bottom:4px;"><strong>Commonly found in:</strong> {html.escape(foods)}</div>' if foods else ''}
  {extra_html}
  <div style="margin-top:6px;font-size:0.80rem;color:#6C7A8E;"><strong>Sources:</strong> {sources_html}</div>
  <div class="disclaimer">{MEDICAL_DISCLAIMER}</div>
</div>"""
    return card


def format_additive_line(matches: List[AdditiveMatch], show_weak: bool = False) -> str:
    """
    Format the single calm note line to display under the main verdict.
    """
    filtered = [m for m in matches if m.tier < 3 or show_weak or m.is_user_listed]
    if not filtered:
        return ""

    names = []
    for m in filtered:
        e_nums = m.data.get("e_numbers", [])
        if e_nums:
            names.append(f"{m.display_name} ({e_nums[0]})")
        else:
            names.append(m.display_name)

    return f"Additives that rarely cause reactions in some people: {', '.join(names)}"
