"""
Pure-Python term resolver for typed allergen input in AllerScan (v3).

Implements input cleaning, splitting, sanitization, and 4-tier matching:
  Tier 1: Exact or normalized match (aliases, singular/plural, possessives, separators, KB & multilingual glossary lookup)
  Tier 2: Group words (tree nuts, shellfish, seafood, fish, legumes/beans, cereals, gluten, dairy/milk, seeds) & clarifications
  Tier 3: Conservative fuzzy suggestions (single-word, multi-word, and fuzzy group lookup; provisional protection in UI)
  Tier 4: Custom allergen for unmodeled foods (slugified key, display name, ingredient scanner support)

Phase 10 fixes:
  - B-M12: Strip balanced ()[]{} BEFORE comma splitting and BEFORE 40-char length check.
  - B-M13: NFKC + smart quote/dash fold + any-script validation + multilingual glossary lookup.
  - B-M14 / B-L19: Shared input_validation.coerce_rating; multi-word/glued/typo custom matching.
  - C-M2: Protect FD&C before '&' split; resolve US colour names (Yellow 5, Red 40, Blue 1, ...) as additive.
  - A-M8 / B-M18: Unified assemble_profile() with source tracking, non-destructive group merge, milk/beans enrolment.
  - A-M9: Fuzzy group lookup (shellfih -> shellfish group), multi-word typo suggestions, pending dedupe/cap=10,
          provisional protection in assemble_profile().

Rules:
- Never imports streamlit or any web app framework.
- Always escapes / sanitizes user text.
- Never mutates knowledge base or model data.
"""
from __future__ import annotations

import difflib
from functools import lru_cache
import html
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rapidfuzz.distance import DamerauLevenshtein

try:
    from . import allergen_kb as kb
    from . import input_validation as iv
except ImportError:
    import allergen_kb as kb
    import input_validation as iv

BASE_DIR = Path(__file__).parent
TYPED_ALIASES_PATH = BASE_DIR / "typed_aliases.json"
CUSTOM_ALIASES_PATH = BASE_DIR.parent / "data" / "custom_allergen_aliases.json"
MULTILINGUAL_GLOSSARY_PATH = BASE_DIR.parent / "data" / "translation" / "multilingual_glossary.json"

_FDC_SENTINEL = "___FDC_COLOUR___"
_FDC_RE = re.compile(r"\bFD\s*&\s*C\b", re.IGNORECASE)
_E_OR_INS_RE = re.compile(r"^(?:E|INS)[\s\-]*\d+[a-z]?(?:\([a-z0-9]+\))?$", re.IGNORECASE)
_US_COLOUR_RE = re.compile(
    r"^(?:FD&C\s+)?(?:Yellow|Red|Blue|Green)\s*(?:No\.?|#)?\s*\d+$",
    re.IGNORECASE,
)
_E_PAREN_PROTECT_RE = re.compile(r"\b((?:E|INS)[\s\-]*\d+[a-z]?)\(([a-z0-9]+)\)", re.IGNORECASE)


def _load_custom_aliases() -> Dict[str, List[str]]:
    if not CUSTOM_ALIASES_PATH.exists():
        return {}
    try:
        return json.loads(CUSTOM_ALIASES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _load_multilingual_lookup() -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Build exact normalized and accent-folded lookups from multilingual_glossary.json
    so non-Latin (牛奶, арахис) and accented foreign terms (lácteos, crème fraîche, sésame)
    resolve cleanly in profile entry (B-M13).
    """
    exact_map: Dict[str, str] = {}
    folded_map: Dict[str, str] = {}
    if not MULTILINGUAL_GLOSSARY_PATH.exists():
        return exact_map, folded_map
    try:
        recs = json.loads(MULTILINGUAL_GLOSSARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return exact_map, folded_map

    for rec in recs:
        ck = str(rec.get("canonical_key") or "").strip()
        if not ck or ck == "ingredient_not_allergen":
            continue
        res = kb.canonicalize_key(ck)
        if not res:
            continue
        kind, canonical_target, _members = res
        if kind != "allergen":
            continue
        for raw_field in (rec.get("term"), rec.get("normalized")):
            if not raw_field:
                continue
            t = unicodedata.normalize("NFKC", str(raw_field)).strip().lower()
            t = re.sub(r"\s+", " ", t)
            if not t:
                continue
            exact_map.setdefault(t, canonical_target)
            folded = "".join(
                c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c)
            )
            if folded and any("a" <= c <= "z" for c in folded):
                folded_map.setdefault(folded, canonical_target)

    # Ensure key everyday foreign dairy/allergen terms resolve reliably (B-M13)
    for k, v in {
        "lacteos": "cow_milk",
        "creme fraiche": "cow_milk",
        "crema": "cow_milk",
        "sesame": "sesame_seed",
    }.items():
        folded_map.setdefault(k, v)

    return exact_map, folded_map


def _levenshtein_distance(a: str, b: str, max_dist: int = 2) -> int:
    """Bounded Levenshtein distance up to max_dist."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[lb]


def _coerce_rating(value: Any, default: int = 2) -> int:
    """Delegate to shared input_validation.coerce_rating (B-M14, B-L19)."""
    res = iv.coerce_rating(value, default=default, round_fractional=True)
    return default if res is None else int(res)


CONFUSABLE_FIRST_PAIRS = {
    ("c", "k"), ("k", "c"),
    ("s", "c"), ("c", "s"),
    ("f", "p"), ("p", "f"),
}


@dataclass
class ResolvedItem:
    original: str
    status: str  # 'matched', 'group', 'suggestions', 'custom', 'rejected', 'already_added', 'ask_which', 'over_broad', 'additive'
    clean_term: str = ""
    matched_keys: List[str] = field(default_factory=list)
    all_members: List[str] = field(default_factory=list)
    display_name: str = ""
    group_name: str = ""
    message: str = ""
    suggestions: List[Dict[str, Any]] = field(default_factory=list)
    options: List[Dict[str, Any]] = field(default_factory=list)
    custom_key: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)


def load_typed_aliases() -> Dict[str, Any]:
    """Load the typed aliases, groups, and clarification prompts from JSON."""
    if not TYPED_ALIASES_PATH.exists():
        return {"typed_aliases": {}, "groups": {}, "ask_which": {}, "over_broad": {}}
    with open(TYPED_ALIASES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def escape_html(text: str) -> str:
    """Safely escape text for raw HTML output."""
    return html.escape(str(text), quote=True)


def slugify_custom_key(term: str) -> str:
    """Generate a collision-free internal key for custom allergens."""
    s = str(term).strip().lower()
    s = unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("utf-8")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return f"custom_{s}" if s else "custom_allergen"


def _strip_balanced_brackets(text: str) -> Tuple[str, List[str]]:
    """
    Strip balanced (), [], {} segments while preserving E-number paren suffixes like E160b(i) (B-M12).
    Returns (cleaned_text, extracted_notes).
    """
    if not text:
        return "", []
    # Temporarily protect E/INS codes with parenthesized sub-tags (e.g. E160b(i))
    protected = _E_PAREN_PROTECT_RE.sub(r"\1__EPAREN_L__\2__EPAREN_R__", text)
    notes: List[str] = []
    out_chars: List[str] = []
    stack: List[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = set(pairs.values())
    note_buf: List[str] = []

    for ch in protected:
        if ch in pairs:
            if not stack:
                note_buf = []
            else:
                note_buf.append(ch)
            stack.append(pairs[ch])
        elif ch in closers and stack and ch == stack[-1]:
            stack.pop()
            if not stack:
                note = "".join(note_buf).strip()
                if note:
                    notes.append(note)
                out_chars.append(" ")
            else:
                note_buf.append(ch)
        else:
            if stack:
                note_buf.append(ch)
            else:
                out_chars.append(ch)

    # If brackets were unclosed, put their content back so malformed input still gets validated/rejected
    if stack:
        out_chars.append("(" + "".join(note_buf))

    cleaned = "".join(out_chars)
    cleaned = cleaned.replace("__EPAREN_L__", "(").replace("__EPAREN_R__", ")")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, notes


def _fold_typography(text: str) -> str:
    """NFKC + fold curly quotes/apostrophes/dashes to ASCII (B-M13)."""
    s = unicodedata.normalize("NFKC", text)
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    return s


def split_raw_input(raw: str) -> List[str]:
    """
    Split on commas, semicolons, slashes, new lines, bullets, words 'and', 'or', '&', and plus signs.
    - B-M12: Strips balanced ()[]{} content BEFORE splitting on commas.
    - C-M2: Protects 'FD&C' before splitting on '&'.
    """
    if not raw or not raw.strip():
        return []
    text = _fold_typography(raw)
    # B-M12: Strip balanced brackets BEFORE splitting on commas
    text, _notes = _strip_balanced_brackets(text)
    if not text:
        return []
    # C-M2: Protect FD&C so '&' split does not break "FD&C Yellow No. 5"
    text = _FDC_RE.sub(_FDC_SENTINEL, text)
    pattern = r"[,;/\n\r\t+&•\u2022\u2023\u25e6\u2043\u2219]+|\b(?:and|or)\b"
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    out = []
    for p in parts:
        restored = p.replace(_FDC_SENTINEL, "FD&C").strip()
        if restored:
            out.append(restored)
    return out


def _is_latin_text(s: str) -> bool:
    """Return True if all alphabetic characters in s are Latin-script."""
    alphas = [c for c in s if c.isalpha()]
    if not alphas:
        return True
    return all("LATIN" in unicodedata.name(c, "") for c in alphas)


def clean_term_piece(piece: str) -> Tuple[str, Optional[str]]:
    """
    Clean and validate an individual input piece.
    Returns (cleaned_text, rejection_error_message).
    - B-M12: Strips brackets BEFORE the 40-char length check.
    - B-M13: NFKC + curly-quote/dash fold + any-script validation BEFORE accent stripping.
    - C-M2: Exempts US colour additive patterns (Yellow 5, FD&C Red No. 40, Blue 1) alongside E/INS codes.
    """
    raw = (piece or "").strip()
    if not raw:
        return "", "Please enter an allergen."

    # B-M13: NFKC + smart quote/dash folding first
    s = _fold_typography(raw).strip()

    # B-M12: Strip balanced brackets BEFORE length check
    s, _notes = _strip_balanced_brackets(s)
    if not s:
        return raw, "Please use plain words (no letters found)."

    # Check maximum length (40 chars) AFTER bracket strip
    if len(s) > 40:
        return s, "Term is too long (maximum 40 characters)."

    # Exempt E/INS numbers and US colour additive names (C-M2)
    is_e_num = bool(_E_OR_INS_RE.match(s))
    is_us_colour = bool(_US_COLOUR_RE.match(s))

    if not (is_e_num or is_us_colour):
        # Reject HTML/script tags, digits, and disallowed punctuation, while allowing any Unicode script (B-M13)
        if not all(c.isalpha() or c in " -'." for c in s):
            return s, "Please use plain words (letters, spaces, and hyphens only)."

    if is_us_colour:
        norm = re.sub(r"\s+", " ", s).strip().lower()
        return norm, None

    if is_e_num:
        norm = re.sub(r"\s+", " ", s).strip().lower()
        return norm, None

    if _is_latin_text(s):
        # Strip accents for Latin matching (café -> cafe, sésame -> sesame, lácteos -> lacteos)
        norm = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
        norm = re.sub(r"[\s\-]+", " ", norm).strip()
        norm = re.sub(
            r"^(?:i am allergic to|allergic to|allergy to|allergy:)\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip()
        norm = re.sub(
            r"\s+(?:allergies|allergy|intolerance|free)$",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip()
        clean = norm.lower()
    else:
        # Non-Latin script (e.g. 牛奶, арахис, চিনাবাদাম): preserve Unicode text for glossary lookup
        clean = re.sub(r"\s+", " ", s).strip().lower()

    if not any(c.isalpha() for c in clean):
        return s, "Please use plain words (no letters found)."

    return clean, None


def _is_first_letter_compatible(term_a: str, term_b: str) -> bool:
    if not term_a or not term_b:
        return False
    a0, b0 = term_a[0].lower(), term_b[0].lower()
    if a0 == b0:
        return True
    if (a0, b0) in CONFUSABLE_FIRST_PAIRS:
        return True
    if (term_a.startswith("ph") and term_b.startswith("f")) or (term_a.startswith("f") and term_b.startswith("ph")):
        return True
    return False


def get_candidate_pool() -> Dict[str, str]:
    """Build candidate pool for fuzzy matching mapping candidate phrases to canonical keys."""
    mapping = kb.load_name_mapping()
    pool: Dict[str, str] = {}
    for canonical, synonyms in mapping.items():
        can = kb.MERGE.get(canonical, canonical)
        pool[canonical] = can
        pool[canonical.replace("_", " ")] = can
        pool[kb.pretty(can).lower()] = can
        for syn in synonyms:
            syn_clean = syn.strip().lower()
            pool[syn_clean] = can
    # Include typed_aliases too (e.g. chocolate -> cocoa, A-M9)
    for alias, can in load_typed_aliases().get("typed_aliases", {}).items():
        pool[alias.strip().lower()] = can
    return pool


def _fuzzy_group_suggestions(term: str, groups_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fuzzy lookup against group names so 'shellfih' suggests the Shellfish group (A-M9)."""
    t = term.strip().lower()
    if len(t) < 4:
        return []
    seen_disp: Set[str] = set()
    hits: List[Dict[str, Any]] = []
    for g_key, g_info in groups_dict.items():
        gk = g_key.strip().lower()
        if len(gk) < 4:
            continue
        if not _is_first_letter_compatible(t, gk):
            continue
        max_d = 1 if len(t) <= 5 else 2
        dist = DamerauLevenshtein.distance(t, gk)
        sim = DamerauLevenshtein.normalized_similarity(t, gk)
        if 1 <= dist <= max_d and sim >= 0.78:
            disp = g_info.get("display_name", g_key.title())
            if disp not in seen_disp:
                seen_disp.add(disp)
                hits.append({
                    "key": g_key,
                    "name": f"{disp} (group)",
                    "display_name": disp,
                    "score": round(float(sim), 3),
                    "is_group": True,
                    "group_key": g_key,
                    "members": list(g_info.get("members", [])),
                    "all_members": list(g_info.get("all_members", g_info.get("members", []))),
                    "message": g_info.get("message", f"{disp}: {len(g_info.get('members', []))} foods added."),
                })
    hits.sort(key=lambda x: -x["score"])
    return hits


def _suggest_multiword_or_alias(
    term: str,
    candidate_pool: Dict[str, str],
    aliases_data: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Multi-word typo suggestions (e.g. 'peannt butter' -> peanut, 'egg whte' -> chicken_egg)
    and typed-alias fuzzy suggestions (e.g. 'choclate' -> cocoa) (A-M9).
    """
    t = term.strip().lower()
    tokens = t.split()
    typed_aliases = aliases_data.get("typed_aliases", {})
    results: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    try:
        from . import spelling_corrector as sc
    except ImportError:
        import spelling_corrector as sc

    corr = sc.get_corrector()

    if len(tokens) >= 2:
        # Correct each token individually, then rebuild the phrase
        fixed_tokens = []
        changed = False
        # Build token vocabulary from candidate_pool phrases
        phrase_words: Set[str] = set()
        for ph in candidate_pool:
            for w in ph.split():
                if len(w) >= 3:
                    phrase_words.add(w)

        for tok in tokens:
            if tok in phrase_words or corr.is_exact_known(tok):
                fixed_tokens.append(tok)
                continue
            # Try spelling corrector first
            cres = corr.correct_text(tok, mode="typed")
            if cres.corrected_text.lower() != tok:
                fixed_tokens.append(cres.corrected_text.lower())
                changed = True
                continue
            # Try direct edit distance <= 1 (or <= 2 for len >= 6) against phrase_words
            best_w = None
            best_sim = 0.0
            max_d = 1 if len(tok) <= 5 else 2
            for pw in phrase_words:
                if abs(len(pw) - len(tok)) > max_d or not _is_first_letter_compatible(tok, pw):
                    continue
                d = DamerauLevenshtein.distance(tok, pw)
                if 1 <= d <= max_d:
                    sim = DamerauLevenshtein.normalized_similarity(tok, pw)
                    if sim >= 0.75 and sim > best_sim:
                        best_sim = sim
                        best_w = pw
            if best_w:
                fixed_tokens.append(best_w)
                changed = True
            else:
                fixed_tokens.append(tok)

        if changed:
            rebuilt = " ".join(fixed_tokens)
            can = typed_aliases.get(rebuilt) or candidate_pool.get(rebuilt) or kb.canonicalize(rebuilt)
            if not can:
                # Try resolving any corrected allergen token within the phrase (e.g. "peanut butter" -> peanut)
                for ft in fixed_tokens:
                    c2 = typed_aliases.get(ft) or kb.canonicalize(ft)
                    if c2:
                        can = c2
                        break
            if can and can not in seen:
                sim_ratio = round(difflib.SequenceMatcher(None, t, rebuilt).ratio(), 3)
                results.append({"key": can, "name": kb.pretty(can), "score": max(0.80, sim_ratio)})
                seen.add(can)
        return results

    # Single-word fuzzy check against typed_aliases (e.g., 'choclate' -> 'chocolate' -> 'cocoa')
    if len(t) >= 4 and not corr.is_protected_token(t) and not corr.is_known_real_word(t):
        max_d = 1 if len(t) <= 6 else 2
        for alias, can in typed_aliases.items():
            if " " in alias or len(alias) < 4:
                continue
            if not _is_first_letter_compatible(t, alias):
                continue
            d = DamerauLevenshtein.distance(t, alias)
            sim = DamerauLevenshtein.normalized_similarity(t, alias)
            if 1 <= d <= max_d and sim >= 0.78 and can not in seen:
                results.append({"key": can, "name": kb.pretty(can), "score": round(float(sim), 3)})
                seen.add(can)
    results.sort(key=lambda x: -x["score"])
    return results


def get_fuzzy_suggestions(
    term: str,
    candidate_pool: Optional[Dict[str, str]] = None,
    max_suggestions: int = 3,
    aliases_data: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Conservative fuzzy suggestions for Tier 3 using unified spelling corrector in Name Mode,
    plus fuzzy group lookup (shellfih -> Shellfish group) and multi-word typo handling (A-M9).
    Never auto-accepts; never suggests for words under 4 letters or protected/known words.
    """
    t = term.strip().lower()
    if len(t) < 4:
        return []

    aliases = aliases_data if aliases_data is not None else load_typed_aliases()
    pool = candidate_pool if candidate_pool is not None else get_candidate_pool()

    results: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()

    # 1. Fuzzy group suggestions first (e.g. 'shellfih' -> Shellfish group, not shrimp!)
    group_suggs = _fuzzy_group_suggestions(t, aliases.get("groups", {}))
    for gs in group_suggs:
        gk = f"group:{gs['group_key']}"
        if gk not in seen_keys:
            results.append(gs)
            seen_keys.add(gk)

    # 2. Multi-word typo / typed_aliases fuzzy suggestions (peannt butter, egg whte, choclate)
    mw_suggs = _suggest_multiword_or_alias(t, pool, aliases)
    for ms in mw_suggs:
        if ms["key"] not in seen_keys:
            results.append(ms)
            seen_keys.add(ms["key"])

    # 3. Single-word spelling_corrector.suggest_name (already checks protected & known-word guards)
    if " " not in t and not group_suggs:
        try:
            from . import spelling_corrector as sc
        except ImportError:
            import spelling_corrector as sc

        suggs = sc.suggest_name(term, max_suggestions=max_suggestions)
        for s in suggs:
            k = s["canonical_key"]
            if k not in seen_keys:
                sim_ratio = round(difflib.SequenceMatcher(None, t, s["suggestion"]).ratio(), 3)
                results.append({"key": k, "name": s["display_name"], "score": sim_ratio})
                seen_keys.add(k)

    results.sort(key=lambda x: -x["score"])
    return results[:max_suggestions]


def _singular_plural_variants(word: str) -> List[str]:
    """Generate safe, simple singular and plural forms."""
    variants = [word]
    if word.endswith("ies") and len(word) > 4:
        variants.append(word[:-3] + "y")
    elif word.endswith("es") and len(word) > 3:
        variants.append(word[:-2])
        variants.append(word[:-1])
    elif word.endswith("s") and len(word) > 2:
        variants.append(word[:-1])
    else:
        if word.endswith(("s", "x", "z", "ch", "sh")):
            variants.append(word + "es")
        elif word.endswith("y") and len(word) > 2 and word[-2] not in "aeiou":
            variants.append(word[:-1] + "ies")
        else:
            variants.append(word + "s")
    return list(dict.fromkeys(variants))


def _lookup_us_colour_additive(clean: str, detector) -> Optional[str]:
    """Resolve US colour names like 'Yellow 5', 'Red 40', 'FD&C Yellow No. 5', 'Blue 1' (C-M2)."""
    us_map = getattr(detector, "us_colour_map", {}) or {}
    if not us_map:
        return None
    c = re.sub(r"\s+", " ", clean.strip().lower())
    candidates = [
        c,
        re.sub(r"^fd&c\s+", "", c),
        re.sub(r"\bno\.?\s*", "", c),
        re.sub(r"\bno\.?\s*", "", re.sub(r"^fd&c\s+", "", c)),
        re.sub(r"#\s*", "", c),
        re.sub(r"#\s*", "", re.sub(r"^fd&c\s+", "", c)),
    ]
    for cand in candidates:
        cand_norm = re.sub(r"\s+", " ", cand).strip()
        if cand_norm in us_map:
            return us_map[cand_norm]
        no_space = cand_norm.replace(" ", "")
        if no_space in us_map:
            return us_map[no_space]
    # Also try normalized lookup matching keys inside us_colour_map
    m = re.match(r"^(?:fd&c\s+)?(yellow|red|blue|green)\s*(?:no\.?|#)?\s*(\d+)$", c)
    if m:
        short = f"{m.group(1)} {m.group(2)}"
        if short in us_map:
            return us_map[short]
        for k, aid in us_map.items():
            km = re.match(r"^(?:fd&c\s+)?(yellow|red|blue|green)\s*(?:no\.?|#)?\s*(\d+)$", k.lower().strip())
            if km and km.group(1) == m.group(1) and km.group(2) == m.group(2):
                return aid
    return None


def resolve_single_term(
    clean: str,
    original: str,
    aliases_data: Dict[str, Any],
    candidate_pool: Dict[str, str],
    existing_model_keys: Set[str],
    existing_custom_keys: Set[str],
    current_custom_count: int,
    max_custom: int = 15,
    existing_additive_keys: Optional[Set[str]] = None,
) -> ResolvedItem:
    """Resolve a single cleaned term through Tiers 1-4."""
    groups_dict = aliases_data.get("groups", {})
    typed_aliases = aliases_data.get("typed_aliases", {})
    ask_which_dict = aliases_data.get("ask_which", {})
    over_broad_dict = aliases_data.get("over_broad", {})

    # ------------------------------------------------------------------
    # Tier 2: Check Clarifications & Group words first
    # ------------------------------------------------------------------
    if clean in ask_which_dict:
        info = ask_which_dict[clean]
        return ResolvedItem(
            original=original,
            clean_term=clean,
            status="ask_which",
            matched_keys=list(info.get("provisional_keys", [])),
            display_name=clean.title(),
            message=info.get("prompt", "Please choose which allergen you mean:"),
            options=info.get("options", []),
        )

    if clean in over_broad_dict:
        msg = over_broad_dict[clean]
        custom_k = slugify_custom_key(clean)
        return ResolvedItem(
            original=original,
            clean_term=clean,
            status="over_broad",
            display_name=clean.title(),
            message=msg,
            custom_key=custom_k,
            options=[
                {"action": "keep_custom", "label": f"Keep as custom '{clean.title()}'", "key": custom_k},
                {"action": "dismiss", "label": "Dismiss"},
            ],
        )

    if clean in groups_dict:
        g = groups_dict[clean]
        members = list(g.get("members", []))
        all_members = list(g.get("all_members", members))
        return ResolvedItem(
            original=original,
            clean_term=clean,
            status="group",
            display_name=g.get("display_name", clean.title()),
            group_name=g.get("display_name", clean.title()),
            matched_keys=members,
            all_members=all_members,
            message=g.get("message", f"{g.get('display_name')}: {len(members)} foods added."),
        )

    # ------------------------------------------------------------------
    # Tier 1: Exact or normalised match (English KB + multilingual glossary B-M13)
    # ------------------------------------------------------------------
    matched_key: Optional[str] = None

    if clean in typed_aliases:
        matched_key = typed_aliases[clean]

    if not matched_key:
        matched_key = kb.canonicalize(clean)

    if not matched_key:
        for var in _singular_plural_variants(clean):
            if var in typed_aliases:
                matched_key = typed_aliases[var]
                break
            k = kb.canonicalize(var)
            if k:
                matched_key = k
                break

    if not matched_key and "'" in clean:
        no_poss = clean.replace("'s", "").replace("'", "")
        if no_poss in typed_aliases:
            matched_key = typed_aliases[no_poss]
        if not matched_key:
            matched_key = kb.canonicalize(no_poss)

    if not matched_key:
        alt = clean.replace("-", " ")
        if alt in typed_aliases:
            matched_key = typed_aliases[alt]
        if not matched_key:
            matched_key = kb.canonicalize(alt)

    # B-M13: Multilingual glossary lookup (non-Latin like 牛奶 / арахис and accented foreign terms like lácteos / crème fraîche)
    if not matched_key:
        exact_ml, folded_ml = _load_multilingual_lookup()
        matched_key = exact_ml.get(clean) or folded_ml.get(clean)

    if matched_key:
        if matched_key in existing_model_keys:
            return ResolvedItem(
                original=original,
                clean_term=clean,
                status="already_added",
                matched_keys=[matched_key],
                display_name=kb.pretty(matched_key),
                message=f"'{kb.pretty(matched_key)}' is already in your allergen list.",
            )
        return ResolvedItem(
            original=original,
            clean_term=clean,
            status="matched",
            matched_keys=[matched_key],
            display_name=kb.pretty(matched_key),
            message=f"Matched {kb.pretty(matched_key)}.",
        )

    # ------------------------------------------------------------------
    # Additive sensitivity check (incl. US colour names C-M2)
    # ------------------------------------------------------------------
    try:
        from . import additive_detector as ad
    except ImportError:
        import additive_detector as ad

    try:
        detector = ad.get_detector()
        additive_hit = _lookup_us_colour_additive(clean, detector)
        if not additive_hit:
            cand_keys = [clean, clean.replace("-", " ")] + _singular_plural_variants(clean)
            for cand in cand_keys:
                if cand in detector.exact_phrase_map:
                    additive_hit = detector.exact_phrase_map[cand]
                    break
                e_cand = cand.replace(" ", "").replace("-", "")
                if e_cand in detector.e_map:
                    additive_hit = detector.e_map[e_cand]
                    break
                ins_cand = re.sub(r"^ins\s*", "", cand).strip()
                if ins_cand in getattr(detector, "ins_map", {}):
                    additive_hit = detector.ins_map[ins_cand]
                    break

        if additive_hit:
            a_data = detector.additives[additive_hit]
            if existing_additive_keys and additive_hit in existing_additive_keys:
                return ResolvedItem(
                    original=original,
                    clean_term=clean,
                    status="already_added",
                    matched_keys=[additive_hit],
                    display_name=a_data["display_name"],
                    message=f"'{a_data['display_name']}' is already in your additive sensitivities.",
                )
            return ResolvedItem(
                original=original,
                clean_term=clean,
                status="additive",
                matched_keys=[additive_hit],
                display_name=a_data["display_name"],
                message=f"Recognised as additive sensitivity: {a_data['display_name']}.",
            )
    except Exception:
        pass

    # ------------------------------------------------------------------
    # Tier 3: Conservative "did you mean" suggestions (single, multi-word, fuzzy group)
    # ------------------------------------------------------------------
    suggestions = get_fuzzy_suggestions(
        clean,
        candidate_pool=candidate_pool,
        max_suggestions=3,
        aliases_data=aliases_data,
    )
    if suggestions:
        custom_k = slugify_custom_key(clean)
        return ResolvedItem(
            original=original,
            clean_term=clean,
            status="suggestions",
            display_name=clean.title(),
            custom_key=custom_k,
            suggestions=suggestions,
            message=f"Did you mean {suggestions[0]['name']}?",
        )

    # ------------------------------------------------------------------
    # Tier 4: Custom allergen
    # ------------------------------------------------------------------
    custom_k = slugify_custom_key(clean)
    if custom_k in existing_custom_keys:
        return ResolvedItem(
            original=original,
            clean_term=clean,
            status="already_added",
            custom_key=custom_k,
            display_name=clean.title(),
            message=f"'{clean.title()}' is already in your custom allergens.",
        )

    if current_custom_count >= max_custom:
        return ResolvedItem(
            original=original,
            clean_term=clean,
            status="rejected",
            custom_key=custom_k,
            display_name=clean.title(),
            message=f"Limit reached: You can have at most {max_custom} custom allergens. Please remove some before adding more.",
        )

    custom_aliases = _load_custom_aliases()
    known_custom_terms = {t.lower() for k, vals in custom_aliases.items() for t in [k, *vals]}
    if clean.lower() in known_custom_terms:
        custom_msg = "Custom allergen (matched via alias family; not in the severity model)."
    else:
        custom_msg = f"Custom (not recognised): {clean.title()}"

    return ResolvedItem(
        original=original,
        clean_term=clean,
        status="custom",
        custom_key=custom_k,
        display_name=clean.title(),
        message=custom_msg,
    )


def resolve_terms(
    raw_text: str,
    existing_model_keys: Optional[Sequence[str]] = None,
    existing_custom_keys: Optional[Sequence[str]] = None,
    current_custom_count: int = 0,
    max_custom: int = 15,
    existing_additive_keys: Optional[Sequence[str]] = None,
) -> List[ResolvedItem]:
    """
    Main entry point for resolving raw typed text into structured ResolvedItems.
    Deduplicates identical groups within a batch (A-M8: 'tree nuts, tree nuts' -> one group).
    """
    raw_stripped = (raw_text or "").strip()
    if not raw_stripped:
        return [
            ResolvedItem(
                original=raw_text,
                status="rejected",
                message="Please enter an allergen name.",
            )
        ]

    pieces = split_raw_input(raw_stripped)
    if not pieces:
        return [
            ResolvedItem(
                original=raw_stripped,
                status="rejected",
                message="Please use plain words (no letters found).",
            )
        ]

    aliases_data = load_typed_aliases()
    candidate_pool = get_candidate_pool()

    curr_model_keys: Set[str] = set(existing_model_keys or [])
    curr_custom_keys: Set[str] = set(existing_custom_keys or [])
    curr_additive_keys: Set[str] = set(existing_additive_keys or [])
    seen_groups: Set[str] = set()
    custom_count = current_custom_count

    results: List[ResolvedItem] = []

    for piece in pieces:
        clean, err = clean_term_piece(piece)
        if err is not None:
            results.append(
                ResolvedItem(
                    original=piece,
                    clean_term=clean,
                    status="rejected",
                    display_name=piece[:30],
                    message=err,
                )
            )
            continue

        item = resolve_single_term(
            clean=clean,
            original=piece,
            aliases_data=aliases_data,
            candidate_pool=candidate_pool,
            existing_model_keys=curr_model_keys,
            existing_custom_keys=curr_custom_keys,
            current_custom_count=custom_count,
            max_custom=max_custom,
            existing_additive_keys=curr_additive_keys,
        )

        # A-M8: Deduplicate repeated identical groups in the same input batch
        if item.status == "group":
            g_id = (item.group_name or item.display_name).lower()
            if g_id in seen_groups:
                continue
            seen_groups.add(g_id)
            for k in item.matched_keys:
                curr_model_keys.add(k)
        elif item.status == "matched":
            for k in item.matched_keys:
                curr_model_keys.add(k)
        elif item.status == "additive":
            for k in item.matched_keys:
                curr_additive_keys.add(k)
        elif item.status == "custom":
            curr_custom_keys.add(item.custom_key)
            custom_count += 1

        results.append(item)

    return results


# --------------------------------------------------------------------------
# Phase 10: Unified Profile Assembly, Group Merging & Pending Dedupe (A-M8, A-M9, B-M18, C-M3)
# --------------------------------------------------------------------------

def merge_group_entry(
    other_groups: Dict[str, Dict[str, Any]],
    g_key: str,
    display_name: str,
    members: Sequence[str],
    all_members: Optional[Sequence[str]] = None,
    message: str = "",
    default_rating: int = 2,
) -> Dict[str, Any]:
    """
    Non-destructively merge a group into `other_groups` (A-M8).
    Re-adding an existing group merges members and never overwrites existing rating or user unchecks.
    """
    full_list = list(dict.fromkeys(all_members if all_members else members))
    active_list = list(dict.fromkeys(members))
    if g_key in other_groups:
        existing = other_groups[g_key]
        existing["all_members"] = list(dict.fromkeys(list(existing.get("all_members", [])) + full_list))
        # Preserve user's current active selection and rating
        existing.setdefault("members", active_list)
        existing.setdefault("rating", default_rating)
        if message and not existing.get("message"):
            existing["message"] = message
        return existing

    entry = {
        "display_name": display_name,
        "all_members": full_list,
        "members": active_list,
        "rating": _coerce_rating(default_rating, default=2),
        "message": message,
    }
    other_groups[g_key] = entry
    return entry


def add_pending_item(
    pending_list: List[Dict[str, Any]],
    item_dict: Dict[str, Any],
    max_pending: int = 10,
) -> bool:
    """
    Deduplicate pending suggestions/clarifications by (status, clean_term, suggestion_keys)
    and cap total pending entries at max_pending=10 (A-M9).
    Returns True if added, False if deduplicated or capped.
    """
    status = str(item_dict.get("status") or "")
    clean_term = str(item_dict.get("clean_term") or item_dict.get("original") or "").strip().lower()
    sug_keys = tuple(s.get("key", "") for s in (item_dict.get("suggestions") or []))
    sig = (status, clean_term, sug_keys)

    for existing in pending_list:
        ex_sig = (
            str(existing.get("status") or ""),
            str(existing.get("clean_term") or existing.get("original") or "").strip().lower(),
            tuple(s.get("key", "") for s in (existing.get("suggestions") or [])),
        )
        if ex_sig == sig:
            return False

    if len(pending_list) >= max_pending:
        return False

    pending_list.append(item_dict)
    return True


def add_custom_entry_safe(
    other_custom: Dict[str, Dict[str, Any]],
    ck: str,
    display_name: str,
    clean_term: str,
    default_rating: int = 2,
    max_custom: int = 15,
) -> Tuple[bool, Optional[str]]:
    """
    Enforce max_custom=15 and preserve existing rating when adding a custom allergen (C-M3).
    """
    if ck in other_custom:
        # Preserve existing rating
        other_custom[ck]["rating"] = _coerce_rating(other_custom[ck].get("rating", default_rating), default=2)
        return True, None
    if len(other_custom) >= max_custom:
        return False, f"Limit reached: You can have at most {max_custom} custom allergens. Please remove some before adding more."
    other_custom[ck] = {
        "key": ck,
        "display_name": display_name,
        "clean_term": clean_term,
        "rating": _coerce_rating(default_rating, default=2),
    }
    return True, None


def add_matched_entry_safe(
    other_matched: Dict[str, Dict[str, Any]],
    key: str,
    name: Optional[str] = None,
    default_rating: int = 2,
) -> None:
    """Add or keep a matched allergen in `other_matched`, preserving any existing rating (C-M3)."""
    if key in other_matched:
        other_matched[key]["rating"] = _coerce_rating(other_matched[key].get("rating", default_rating), default=2)
    else:
        other_matched[key] = {
            "name": name or kb.pretty(key),
            "rating": _coerce_rating(default_rating, default=2),
        }


def assemble_profile(
    chosen: Sequence[str] | Dict[str, int],
    other_matched: Dict[str, Dict[str, Any]],
    other_groups: Dict[str, Dict[str, Any]],
    other_pending: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], List[str]]:
    """
    Build unified profile structure (A-M8, A-M9, B-M18):
      structured[allergen] = {"rating": int, "sources": set[str], "provisional": bool}

    Rules:
      - Unchecking a group member removes ONLY its 'group:<name>' source; if the allergen is also
        individually selected (in `chosen` or `other_matched`), it STAYS active (B-M18).
      - Individual rating governs when the user rated an allergen individually; group sliders set
        the default for members not rated individually.
      - Overlapping groups (e.g. seafood & shellfish) take the HIGHER rating and emit a merge note.
      - Pending Tier-3 suggestions & ask_which provisional_keys are provisionally active right away
        at default rating 2 with provisional=True until the user clicks Yes/No (A-M9).

    Returns: (structured_profile, flat_profile_ratings, conflict_notes)
    """
    structured: Dict[str, Dict[str, Any]] = {}
    notes: List[str] = []

    # Track individual ratings vs group ratings separately for clean precedence
    indiv_ratings: Dict[str, int] = {}
    group_ratings: Dict[str, List[Tuple[str, int]]] = {}

    if isinstance(chosen, dict):
        for k, r in chosen.items():
            ck = kb.canonicalize(k) or k
            indiv_ratings[ck] = _coerce_rating(r, default=2)
            structured.setdefault(ck, {"rating": indiv_ratings[ck], "sources": set(), "provisional": False})
            structured[ck]["sources"].add("individual")
    else:
        for k in chosen or []:
            ck = kb.canonicalize(k) or k
            indiv_ratings.setdefault(ck, 2)
            structured.setdefault(ck, {"rating": indiv_ratings[ck], "sources": set(), "provisional": False})
            structured[ck]["sources"].add("individual")

    for k, m_data in (other_matched or {}).items():
        ck = kb.canonicalize(k) or k
        r = _coerce_rating(m_data.get("rating", 2), default=2)
        if ck in indiv_ratings:
            indiv_ratings[ck] = max(indiv_ratings[ck], r)
        else:
            indiv_ratings[ck] = r
        structured.setdefault(ck, {"rating": indiv_ratings[ck], "sources": set(), "provisional": False})
        structured[ck]["rating"] = indiv_ratings[ck]
        structured[ck]["sources"].add("individual")

    for g_key, g_info in (other_groups or {}).items():
        g_rating = _coerce_rating(g_info.get("rating", 2), default=2)
        g_label = g_info.get("display_name") or g_key
        for m in g_info.get("members", []):
            ck = kb.canonicalize(m) or m
            group_ratings.setdefault(ck, []).append((g_label, g_rating))
            structured.setdefault(ck, {"rating": g_rating, "sources": set(), "provisional": False})
            structured[ck]["sources"].add(f"group:{g_key}")

    # Resolve final ratings for confirmed allergens
    for ck, entry in structured.items():
        if ck in indiv_ratings:
            # Individual rating governs; group sources are still recorded
            entry["rating"] = indiv_ratings[ck]
        else:
            g_list = group_ratings.get(ck, [])
            if g_list:
                ratings_only = [r for _, r in g_list]
                best_r = max(ratings_only)
                entry["rating"] = best_r
                if len(set(ratings_only)) > 1:
                    desc = ", ".join(f"{gl}={gr}" for gl, gr in g_list)
                    notes.append(
                        f"Overlapping groups for {kb.pretty(ck)} ({desc}): using higher rating {best_r}."
                    )

    # A-M9: Provisional protection for unanswered Tier-3 suggestions & ask_which
    for p in (other_pending or []):
        status = p.get("status")
        prov_keys: List[str] = []
        if status == "suggestions":
            sugs = p.get("suggestions") or []
            if sugs:
                top = sugs[0]
                if top.get("is_group"):
                    prov_keys.extend(top.get("members") or [])
                elif top.get("key"):
                    prov_keys.append(top["key"])
        elif status == "ask_which":
            prov_keys.extend(p.get("matched_keys") or [])

        for pk in prov_keys:
            ck = kb.canonicalize(pk) or pk
            if ck not in structured:
                structured[ck] = {
                    "rating": 2,
                    "sources": {"provisional"},
                    "provisional": True,
                }

    flat_profile = {k: v["rating"] for k, v in structured.items()}
    return structured, flat_profile, notes


# --------------------------------------------------------------------------
# Custom Allergen Ingredient Text Matcher (B-M14, A-C3)
# --------------------------------------------------------------------------

def _levenshtein_distance_at_most_one(s1: str, s2: str) -> int:
    if abs(len(s1) - len(s2)) > 1:
        return 2
    if s1 == s2:
        return 0
    if len(s1) == len(s2):
        return sum(c1 != c2 for c1, c2 in zip(s1, s2))
    short, long_ = (s1, s2) if len(s1) < len(s2) else (s2, s1)
    for i in range(len(long_)):
        if short == long_[:i] + long_[i + 1:]:
            return 1
    return 2


def match_custom_allergens(
    custom_allergens: Dict[str, Dict[str, Any]] | Sequence[Dict[str, Any]],
    text: str,
) -> List[Dict[str, Any]]:
    """
    Checks the ingredient text for each custom allergen:
      - Safe rating coercion via shared input_validation.coerce_rating (rating=None -> 2, B-M14)
      - Whole-word matching of cleaned term and singular/plural variants
      - Multi-word targets matched across spaces, hyphens, underscores, and glued forms (B-M14)
      - Per-word typo tolerance for single- and multi-word targets
    """
    if not custom_allergens or not text or not text.strip():
        return []

    if isinstance(custom_allergens, dict):
        items = list(custom_allergens.values())
    else:
        items = list(custom_allergens)

    norm_text = unicodedata.normalize("NFKD", text).encode("ASCII", "ignore").decode("utf-8").lower()
    clean_text = re.sub(r"[^\w\s\-]", " ", norm_text)
    words = [w for w in re.split(r"[\s,;]+", clean_text) if w]
    custom_alias_map = _load_custom_aliases()
    alias_to_family: Dict[str, List[str]] = {}
    for fam_head, fam_terms in custom_alias_map.items():
        all_t = [fam_head] + list(fam_terms)
        for t in all_t:
            alias_to_family[t.lower().strip()] = all_t

    hits: List[Dict[str, Any]] = []

    for item in items:
        name = item.get("display_name") or item.get("name") or "Custom Allergen"
        raw_term = item.get("clean_term") or item.get("term") or name
        rating = _coerce_rating(item.get("rating", 2), default=2)
        key = item.get("key") or slugify_custom_key(raw_term)

        target = unicodedata.normalize("NFKD", raw_term).encode("ASCII", "ignore").decode("utf-8").lower().strip()
        if not target:
            continue

        base_terms = [target]
        if target in alias_to_family:
            for ft in alias_to_family[target]:
                ft_norm = ft.lower().strip()
                if ft_norm not in base_terms:
                    base_terms.append(ft_norm)
        spaced_target = target.replace("_", " ").replace("-", " ")
        if spaced_target not in base_terms:
            base_terms.append(spaced_target)

        all_variants: List[str] = []
        for bt in base_terms:
            for v in _singular_plural_variants(bt):
                if v not in all_variants:
                    all_variants.append(v)
            if not bt.endswith("'s"):
                all_variants.append(f"{bt}'s")

        matched_exact = False
        for var in all_variants:
            parts = [w for w in re.split(r"[\s\-_]+", var) if w]
            if not parts:
                continue
            if len(parts) > 1:
                pattern = r"\b" + r"[\s\-_]*".join(re.escape(w) for w in parts) + r"\b"
            else:
                pattern = r"\b" + re.escape(parts[0]) + r"\b"
            m = re.search(pattern, norm_text)
            if m:
                hits.append({
                    "key": key,
                    "name": name,
                    "rating": rating,
                    "matched_phrase": m.group(0),
                    "is_possible": False,
                    "sources": [m.group(0)],
                })
                matched_exact = True
                break

        if matched_exact:
            continue

        possible_hit = None
        for bt in base_terms[:4]:
            bt_parts = [w for w in re.split(r"[\s\-_]+", bt) if w]
            if len(bt_parts) == 1 and len(bt_parts[0]) >= 4:
                tword = bt_parts[0]
                max_d = 2 if len(tword) >= 9 else 1
                for w in words:
                    if not w.isalpha() or abs(len(w) - len(tword)) > max_d:
                        continue
                    if len(tword) <= 5 and w[0] != tword[0]:
                        continue
                    dist = _levenshtein_distance(w, tword, max_dist=max_d)
                    if 1 <= dist <= max_d:
                        possible_hit = w
                        break
            elif len(bt_parts) > 1 and all(len(p) >= 3 for p in bt_parts):
                n_p = len(bt_parts)
                for idx in range(len(words) - n_p + 1):
                    window = words[idx:idx + n_p]
                    if all(
                        _levenshtein_distance(w, p, max_dist=1) <= 1 and (len(p) > 4 or (w and w[0] == p[0]))
                        for w, p in zip(window, bt_parts)
                    ):
                        possible_hit = " ".join(window)
                        break
            if possible_hit:
                break

        if possible_hit:
            hits.append({
                "key": key,
                "name": name,
                "rating": rating,
                "matched_phrase": possible_hit,
                "is_possible": True,
                "sources": [f"{possible_hit} (possible match for {name})"],
            })

    return hits
