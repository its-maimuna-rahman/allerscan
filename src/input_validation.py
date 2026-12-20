"""
Shared input validation and profile sanitization for AllerScan v3 (A-H12, B-L17, B-L19, C-L7).

Used by:
- src/model.py (predict_severity)
- src/pipeline.py (parse_profile, _clean_profile, build_query_df)
- src/term_resolver.py (custom allergen rating coercion)
- app.py (UI warnings and safe echoing)
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import allergen_kb as kb

AGE_MIN = 0.0
AGE_MAX = 110.0

BINARY_YES = {"1", "1.0", "y", "yes", "true", "t"}
BINARY_NO = {"0", "0.0", "n", "no", "false", "f"}
SEX_MALE = {"1", "1.0", "m", "male", "man", "boy"}
SEX_FEMALE = {"0", "0.0", "f", "female", "woman", "girl"}
SEX_NEUTRAL = {"other", "unknown", "prefer not to say", "n/a", "na", "none", "unspecified"}

ASTHMA_MAP = {
    "0": 0.0, "0.0": 0.0, "no": 0.0, "n": 0.0, "none": 0.0, "no asthma": 0.0, "false": 0.0,
    "1": 1.0, "1.0": 1.0, "mild": 1.0, "mild asthma": 1.0,
    "2": 2.0, "2.0": 2.0, "moderate": 2.0, "mod": 2.0, "moderate asthma": 2.0,
    "3": 3.0, "3.0": 3.0, "severe": 3.0, "sev": 3.0, "severe asthma": 3.0,
}
LEGACY_ASTHMA_YES = {"yes", "y", "true", "t"}

_WHOLE_RATING_RE = re.compile(r"^\s*([123])(?:\.0+)?\s*$")
_PLAIN_DECIMAL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")
_SCIENTIFIC_RE = re.compile(r"[eE][+-]?\d+")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def coerce_rating(
    value: Any,
    default: Optional[int] = None,
    *,
    round_fractional: bool = False,
) -> Optional[int]:
    """
    Validate and coerce a severity rating to an integer in {1, 2, 3}.

    Strict rules (round_fractional=False, default for inference & UI):
      - Accepts ints 1, 2, 3, whole floats 1.0, 2.0, 3.0, or clean strings '1'..'3' / '1.0'..'3.0'.
      - Rejects booleans (True/False), negative numbers (-1, '-1'), 0, >3 (99),
        fractional values (2.5), scientific notation ('1e2'), non-numeric strings ('high'),
        None, and NaN -> returns `default`.

    Profile-string rules (round_fractional=True, for pipeline parse_profile / _clean_profile):
      - Rejects booleans, negative numbers, scientific notation ('1e2'), non-numeric strings,
        and values outside [1.0, 3.0].
      - Rounds clean decimal values in [1.0, 3.0] (e.g. '2.9' -> 3) to nearest int in 1..3.
    """
    if _is_missing(value):
        return default
    if isinstance(value, (bool, np.bool_)):
        return default

    if isinstance(value, (int, np.integer)):
        iv = int(value)
        return iv if iv in (1, 2, 3) else default

    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            return default
        if fv < 1.0 or fv > 3.0:
            return default
        if round_fractional:
            return max(1, min(3, int(round(fv))))
        return int(fv) if fv.is_integer() else default

    if isinstance(value, str):
        s = value.strip()
        if not s or _SCIENTIFIC_RE.search(s):
            return default
        if s.startswith("-") or s.startswith("+"):
            return default
        if round_fractional:
            m = _PLAIN_DECIMAL_RE.match(s)
            if not m:
                return default
            fv = float(m.group(1))
            if not (1.0 <= fv <= 3.0):
                return default
            return max(1, min(3, int(round(fv))))
        m = _WHOLE_RATING_RE.match(s)
        if not m:
            return default
        return int(m.group(1))

    return default


def parse_strict_bool(value: Any, default: bool = False, field_name: str = "flag") -> Tuple[bool, Optional[str]]:
    """Strict boolean parser: string 'false' -> False (never truthy)."""
    if _is_missing(value):
        return default, None
    if isinstance(value, (bool, np.bool_)):
        return bool(value), None
    if isinstance(value, (int, np.integer)):
        if int(value) in (0, 1):
            return bool(int(value)), None
        return default, f"{field_name} value {value!r} is invalid (expected 0/1 or true/false) and was set to {default}."
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if fv in (0.0, 1.0):
            return bool(int(fv)), None
        return default, f"{field_name} value {value!r} is invalid (expected 0/1 or true/false) and was set to {default}."
    if isinstance(value, str):
        s = value.strip().lower()
        if s in BINARY_YES:
            return True, None
        if s in BINARY_NO:
            return False, None
        return default, f"{field_name} value {value!r} is invalid (expected true/false) and was set to {default}."
    return default, f"{field_name} value {value!r} is invalid and was set to {default}."


def sanitize_age(value: Any) -> Tuple[float, Optional[str]]:
    if _is_missing(value):
        return float("nan"), None
    if isinstance(value, (bool, np.bool_)):
        return float("nan"), f"Age value {value!r} is invalid and was treated as unknown."
    try:
        fv = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (ValueError, TypeError):
        return float("nan"), f"Age value {value!r} is not a number and was treated as unknown."
    if not math.isfinite(fv) or fv < AGE_MIN or fv > AGE_MAX:
        return float("nan"), f"Age {value!r} is outside 0–110 and was treated as unknown."
    return fv, None


def sanitize_sex(value: Any) -> Tuple[float, Optional[str]]:
    if _is_missing(value):
        return float("nan"), None
    if isinstance(value, (bool, np.bool_)):
        return float("nan"), f"Sex value {value!r} is invalid and was treated as unknown."
    if isinstance(value, (int, np.integer, float, np.floating)):
        fv = float(value)
        if fv == 1.0:
            return 1.0, None
        if fv == 0.0:
            return 0.0, None
        return float("nan"), f"Sex value {value!r} is invalid and was treated as unknown."
    s = str(value).strip().lower()
    if s in SEX_MALE:
        return 1.0, None
    if s in SEX_FEMALE:
        return 0.0, None
    if s in SEX_NEUTRAL:
        return float("nan"), None
    return float("nan"), f"Sex value {value!r} was not recognised and was treated as unknown."


def sanitize_asthma(value: Any) -> Tuple[float, Optional[str]]:
    if _is_missing(value):
        return float("nan"), None
    if isinstance(value, (bool, np.bool_)):
        return float("nan"), f"Asthma value {value!r} is invalid (use 0–3) and was treated as unknown."
    if isinstance(value, (int, np.integer, float, np.floating)):
        fv = float(value)
        if fv in (0.0, 1.0, 2.0, 3.0):
            return fv, None
        return float("nan"), f"Asthma value {value!r} is outside 0–3 and was treated as unknown."
    s = str(value).strip().lower()
    if s in ASTHMA_MAP:
        return ASTHMA_MAP[s], None
    if s in LEGACY_ASTHMA_YES:
        return float("nan"), "Legacy asthma value 'yes' has no severity level and was treated as unknown."
    return float("nan"), f"Asthma value {value!r} is invalid and was treated as unknown."


def sanitize_binary_flag(value: Any, field_name: str) -> Tuple[float, Optional[str]]:
    if _is_missing(value):
        return float("nan"), None
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if value else 0.0, None
    if isinstance(value, (int, np.integer, float, np.floating)):
        fv = float(value)
        if fv in (0.0, 1.0):
            return fv, None
        return float("nan"), f"{field_name} value {value!r} is invalid (must be 0 or 1) and was treated as unknown."
    s = str(value).strip().lower()
    if s in BINARY_YES:
        return 1.0, None
    if s in BINARY_NO:
        return 0.0, None
    return float("nan"), f"{field_name} value {value!r} is invalid (must be 0 or 1) and was treated as unknown."


def sanitize_known_allergens(raw_known: Any) -> Tuple[Dict[str, Optional[int]], List[str], List[str], List[str]]:
    """
    Validate and canonicalize `known_allergens`.
    Returns: (clean_profile, warnings, unknown_profile_allergens, duplicate_notes)
    Raises ValueError if raw_known is an unsupported type (never AttributeError).
    """
    warnings: List[str] = []
    unknown_allergens: List[str] = []
    duplicate_notes: List[str] = []

    if raw_known is None:
        return {}, warnings, unknown_allergens, duplicate_notes

    items: List[Tuple[Any, Any]]
    if isinstance(raw_known, dict):
        items = list(raw_known.items())
    elif isinstance(raw_known, str):
        parts = [p.strip() for p in re.split(r"[,;|]", raw_known) if p.strip()]
        if parts:
            warnings.append("known_allergens was passed as text and converted to unrated entries.")
        items = [(p, None) for p in parts]
    elif isinstance(raw_known, (list, tuple, set)):
        seq = list(raw_known)
        if seq:
            warnings.append("known_allergens was passed as a list and converted to unrated entries.")
        items = [(p, None) for p in seq]
    else:
        raise ValueError(
            f"known_allergens must be a dict mapping allergen names to ratings (1-3 or None), "
            f"got {type(raw_known).__name__}."
        )

    clean: Dict[str, Optional[int]] = {}
    seen_raw_names: Dict[str, List[str]] = {}

    for raw_k, raw_v in items:
        if raw_k is None or not str(raw_k).strip():
            continue
        k_str = str(raw_k).strip()
        canon = kb.canonicalize(k_str)
        if canon is None:
            unknown_allergens.append(k_str)
            warnings.append(
                f"We don't have {k_str} in our allergen list. It is matched as text only."
            )
            continue

        rating = coerce_rating(raw_v, default=None, round_fractional=False)
        if not _is_missing(raw_v) and rating is None:
            warnings.append(
                f"Rating {raw_v!r} for {kb.pretty(canon)} is invalid (must be 1, 2, or 3) and was treated as not set."
            )

        if canon in clean:
            prev_rating = clean[canon]
            seen_raw_names[canon].append(k_str)
            # Merge duplicates: keep non-None over None, and higher (safer) rating when both set
            if prev_rating is None:
                merged_rating = rating
            elif rating is None:
                merged_rating = prev_rating
            else:
                merged_rating = max(prev_rating, rating)
            clean[canon] = merged_rating
            names_joined = ", ".join(seen_raw_names[canon])
            rating_str = f"rating {merged_rating}" if merged_rating is not None else "no rating"
            note = f"Merged duplicate entries ({names_joined}) into {kb.pretty(canon)} (kept {rating_str})."
            duplicate_notes.append(note)
            warnings.append(note)
        else:
            clean[canon] = rating
            seen_raw_names[canon] = [k_str]

    return clean, warnings, unknown_allergens, duplicate_notes


def sanitize_profile(query: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validate and sanitize an inference query dict before prediction.

    Returns (clean_query, warnings).
    Raises ValueError if query is not a dict or known_allergens has an invalid type.
    """
    if not isinstance(query, dict):
        raise ValueError(f"query must be a dict, got {type(query).__name__}.")

    warnings: List[str] = []
    clean = dict(query)

    age_val, w = sanitize_age(query.get("age"))
    if w:
        warnings.append(w)
    clean["age"] = age_val

    sex_val, w = sanitize_sex(query.get("sex"))
    if w:
        warnings.append(w)
    clean["sex"] = sex_val

    asthma_val, w = sanitize_asthma(query.get("asthma_flag"))
    if w:
        warnings.append(w)
    clean["asthma_flag"] = asthma_val

    eczema_val, w = sanitize_binary_flag(query.get("eczema_flag"), "Eczema")
    if w:
        warnings.append(w)
    clean["eczema_flag"] = eczema_val

    fam_val, w = sanitize_binary_flag(query.get("family_history_flag"), "Family history")
    if w:
        warnings.append(w)
    clean["family_history_flag"] = fam_val

    hidden_val, w = parse_strict_bool(query.get("is_hidden_allergen"), default=False, field_name="is_hidden_allergen")
    if w:
        warnings.append(w)
    clean["is_hidden_allergen"] = hidden_val

    clean_known, kw_warnings, unknown_allergens, dup_notes = sanitize_known_allergens(
        query.get("known_allergens")
    )
    warnings.extend(kw_warnings)
    clean["known_allergens"] = clean_known
    clean["_unknown_profile_allergens"] = unknown_allergens
    clean["_duplicate_profile_notes"] = dup_notes

    return clean, warnings
