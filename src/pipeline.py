"""
Cleaning + feature pipeline.

  clean_raw(df)       raw export -> validated canonical table (+ report of what changed)
  make_features(df)   clean table or single query -> model matrix with a fixed schema
  build_query_df(...) one app question -> the same table format

The same make_features() runs in training and in the app, so they cannot drift apart.

The profile column holds the person's own allergens with their own 1-3 ratings,
canonical form  "almond:1;beef:2"  (rating left empty when unknown — blank ratings
mean "unknown rating" and are intentionally preserved as NaN, not 0).

Missing values (age, sex, comorbidity flags, ratings) stay NaN on purpose: GBDT models
route missing values natively, so no imputer is fitted on data that later sits in a
validation fold.
"""
from dataclasses import dataclass
import json
import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

import allergen_kb as kb
import cross_reactivity as xr
import input_validation as iv

BINARY_YES = iv.BINARY_YES
BINARY_NO = iv.BINARY_NO
SEX_MALE = iv.SEX_MALE
SEX_FEMALE = iv.SEX_FEMALE
AGE_MIN, AGE_MAX = iv.AGE_MIN, iv.AGE_MAX

# C-C1: Preserve literal "None" in raw CSVs so ASTHMA_MAP["none"] -> 0.0 instead of NaN
RAW_CSV_READ_KWARGS = {
    "keep_default_na": False,
    "na_values": ["", "NaN", "nan", "null", "NULL"],
}

PROFILE_FEATURES = [
    "target_in_profile", "self_rating", "n_other_known", "max_other_sev",
    "mean_other_sev", "related_link", "related_sev", "related_wmean_sev",
    "n_related_known", "same_group_max_sev", "n_same_group_known",
    "max_linked_rating",
]
BASE_NUMERIC = [
    "age", "sex", "has_asthma", "has_eczema", "family_history_allergy",
    "is_hidden_allergen_flag", "atopic_burden", "n_protein_families",
]
CAT_FEATURES = ["detected_allergen", "allergen_group"]
FEATURES = BASE_NUMERIC + PROFILE_FEATURES + kb.PROTEIN_COLS + CAT_FEATURES
# the reactivity model only sees "cross" questions, where these two are constant
REACT_FEATURES = [f for f in FEATURES if f not in ("target_in_profile", "self_rating")]


def read_raw_csv(path) -> pd.DataFrame:
    """Read a raw CSV preserving literal 'None' strings (C-C1)."""
    return pd.read_csv(path, **RAW_CSV_READ_KWARGS)


# ---------------------------------------------------------------- profile helpers
def _merge_rating(existing, incoming):
    """Merge duplicate allergen ratings: keep non-NaN over NaN, and higher (safer) rating (C-L7)."""
    ex_na = existing is None or (isinstance(existing, float) and np.isnan(existing))
    in_na = incoming is None or (isinstance(incoming, float) and np.isnan(incoming))
    if ex_na and in_na:
        return np.nan
    if ex_na:
        return float(incoming)
    if in_na:
        return float(existing)
    return float(max(float(existing), float(incoming)))


def parse_profile(s) -> dict:
    """'almond:1;beef:2' (canonical) -> {'almond': 1.0, 'beef': 2.0}; unknown rating -> NaN."""
    out = {}
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() == "":
        return out
    for part in re.split(r"[;|]", str(s)):
        if not part.strip():
            continue
        name, _, rating = part.partition(":")
        key = name.strip()
        if not key:
            continue
        coerced = iv.coerce_rating(rating, default=None, round_fractional=True)
        r = np.nan if coerced is None else float(coerced)
        if key in out:
            out[key] = _merge_rating(out[key], r)
        else:
            out[key] = r
    return out


def profile_to_string(d: dict) -> str:
    return ";".join(
        f"{k}:{'' if v is None or pd.isna(v) else int(v)}"
        for k, v in sorted(d.items())
    )


def _clean_profile(raw_s):
    """
    Messy raw profile text -> canonical string.
    Names are canonicalized (unknown names dropped); blank ratings mean 'unknown rating'
    and are preserved as blank (NaN in features, not 0); invalid non-blank ratings become
    blank/unknown. Duplicate canonical allergens are merged keeping non-blank over blank
    and the higher (safer) rating when both are present (C-L7, B-L19, A-M10).
    """
    if raw_s is None or (isinstance(raw_s, float) and np.isnan(raw_s)):
        return ""
    text = str(raw_s)
    parts = re.split(r"[;|]", text) if re.search(r"[;|]", text) else text.split(",")
    out = {}
    for part in parts:
        name, _, rating = part.partition(":")
        key = kb.canonicalize(name) if name.strip() else None
        if key is None:
            continue
        coerced = iv.coerce_rating(rating, default=None, round_fractional=True)
        r = np.nan if coerced is None else float(coerced)
        if key in out:
            out[key] = _merge_rating(out[key], r)
        else:
            out[key] = r
    return profile_to_string(out)


# ---------------------------------------------------------------- cleaning
def _to_binary(s):
    v = s.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    out[v.isin(BINARY_YES)] = 1.0
    out[v.isin(BINARY_NO)] = 0.0
    return out


def _to_sex(s):
    v = s.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    out[v.isin(SEX_MALE)] = 1.0
    out[v.isin(SEX_FEMALE)] = 0.0
    return out


ASTHMA_MAP = iv.ASTHMA_MAP
LEGACY_ASTHMA_YES = iv.LEGACY_ASTHMA_YES


def _to_asthma(s):
    """
    Map strings and numbers to ordinal asthma levels: 0.0, 1.0, 2.0, 3.0.
    Legacy binary 'yes'/'true'/'y' answers are converted to NaN (missing level)
    so as not to bias the ordinal scale, and are counted in the cleaning report.
    Out-of-range or unrecognized values become NaN.
    Returns (cleaned_series, n_legacy_converted).
    """
    if s is None:
        return pd.Series(np.nan, dtype="float64"), 0
    if pd.api.types.is_numeric_dtype(s):
        out = pd.to_numeric(s, errors="coerce").astype("float64")
        out[~out.isin([0.0, 1.0, 2.0, 3.0])] = np.nan
        return out, 0
    v = s.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    legacy_mask = v.isin(LEGACY_ASTHMA_YES)
    n_legacy = int(legacy_mask.sum())
    for key, val in ASTHMA_MAP.items():
        out[v == key] = val
    out[legacy_mask] = np.nan
    out[~out.isin([0.0, 1.0, 2.0, 3.0])] = np.nan
    return out, n_legacy


@dataclass
class CleanStats:
    """Single source of truth for data_cleaning reports, computed at the end of clean_raw (A-M10)."""
    rows_in: int
    exact_duplicates_dropped: int
    allergen_names_changed: int
    unknown_allergen_dropped: int
    unreadable_reacted_dropped: int
    invalid_severity_dropped: int
    legacy_asthma_answers_set_missing: int
    impossible_age_set_missing: int
    profile_target_contradictions_dropped: int
    same_person_question_dropped: int
    protein_flag_cells_repaired: int
    asthma_level_counts: Dict[str, int]
    missing_after_cleaning: Dict[str, int]
    blank_profile_ratings: int
    rows_out: int
    persons: int

    def to_dict(self) -> dict:
        return {
            "rows_in": self.rows_in,
            "exact_duplicates_dropped": self.exact_duplicates_dropped,
            "allergen_names_changed": self.allergen_names_changed,
            "unknown_allergen_dropped": self.unknown_allergen_dropped,
            "unreadable_reacted_dropped": self.unreadable_reacted_dropped,
            "invalid_severity_dropped": self.invalid_severity_dropped,
            "legacy_asthma_answers_set_missing": self.legacy_asthma_answers_set_missing,
            "asthma_level_counts": self.asthma_level_counts,
            "impossible_age_set_missing": self.impossible_age_set_missing,
            "profile_target_contradictions_dropped": self.profile_target_contradictions_dropped,
            "same_person_question_dropped": self.same_person_question_dropped,
            "protein_flag_cells_repaired": self.protein_flag_cells_repaired,
            "missing_after_cleaning": self.missing_after_cleaning,
            "blank_profile_ratings": self.blank_profile_ratings,
            "rows_out": self.rows_out,
            "persons": self.persons,
        }


_KEEP_COLS = [
    "record_id", "person_id", "source", "age", "sex", "has_asthma", "has_eczema",
    "family_history_allergy", "profile", "detected_allergen", "is_hidden_allergen_flag",
] + kb.PROTEIN_COLS + ["reacted", "severity"]


def _empty_clean_df(raw_cols) -> pd.DataFrame:
    cols = [c for c in _KEEP_COLS if c in set(raw_cols) | set(kb.PROTEIN_COLS)]
    return pd.DataFrame(columns=cols)


def clean_raw(raw: pd.DataFrame):
    """Return (clean_df, report). All final counts are computed from one CleanStats at the end."""
    rows_in = int(len(raw))
    df = raw.copy()

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    exact_duplicates_dropped = int(before - len(df))

    if len(df) == 0:
        empty_df = _empty_clean_df(raw.columns)
        stats = CleanStats(
            rows_in=rows_in,
            exact_duplicates_dropped=exact_duplicates_dropped,
            allergen_names_changed=0,
            unknown_allergen_dropped=0,
            unreadable_reacted_dropped=0,
            invalid_severity_dropped=0,
            legacy_asthma_answers_set_missing=0,
            impossible_age_set_missing=0,
            profile_target_contradictions_dropped=0,
            same_person_question_dropped=0,
            protein_flag_cells_repaired=0,
            asthma_level_counts={"0": 0, "1": 0, "2": 0, "3": 0, "missing": 0},
            missing_after_cleaning={c: 0 for c in ["age", "sex", "has_asthma", "has_eczema", "family_history_allergy"]},
            blank_profile_ratings=0,
            rows_out=0,
            persons=0,
        )
        return empty_df, stats.to_dict()

    names = df["detected_allergen"].astype("string").fillna("")
    canon = names.map(lambda x: kb.canonicalize(x) if x.strip() else None)
    allergen_names_changed = int((canon.notna() & (canon != names)).sum())
    unknown = canon.isna()
    unknown_allergen_dropped = int(unknown.sum())
    df["detected_allergen"] = canon
    df = df[~unknown].reset_index(drop=True)

    df["reacted"] = _to_binary(df["reacted"])
    bad_r = df["reacted"].isna()
    unreadable_reacted_dropped = int(bad_r.sum())
    df = df[~bad_r].reset_index(drop=True)

    sev = pd.to_numeric(df["severity"], errors="coerce")
    invalid = (df["reacted"] == 1) & ~sev.isin([1, 2, 3])
    invalid_severity_dropped = int(invalid.sum())
    df = df[~invalid].reset_index(drop=True)
    sev = pd.to_numeric(df["severity"], errors="coerce")
    df["severity"] = sev.where(df["reacted"] == 1)               # no label when no reaction

    # Guard B-L16: all rows may have been dropped above
    if len(df) == 0:
        empty_df = _empty_clean_df(raw.columns)
        stats = CleanStats(
            rows_in=rows_in,
            exact_duplicates_dropped=exact_duplicates_dropped,
            allergen_names_changed=allergen_names_changed,
            unknown_allergen_dropped=unknown_allergen_dropped,
            unreadable_reacted_dropped=unreadable_reacted_dropped,
            invalid_severity_dropped=invalid_severity_dropped,
            legacy_asthma_answers_set_missing=0,
            impossible_age_set_missing=0,
            profile_target_contradictions_dropped=0,
            same_person_question_dropped=0,
            protein_flag_cells_repaired=0,
            asthma_level_counts={"0": 0, "1": 0, "2": 0, "3": 0, "missing": 0},
            missing_after_cleaning={c: 0 for c in ["age", "sex", "has_asthma", "has_eczema", "family_history_allergy"]},
            blank_profile_ratings=0,
            rows_out=0,
            persons=0,
        )
        return empty_df, stats.to_dict()

    df["sex"] = _to_sex(df["sex"])
    df["has_asthma"], n_legacy_asthma = _to_asthma(df["has_asthma"])
    for c in ["has_eczema", "family_history_allergy", "is_hidden_allergen_flag"]:
        df[c] = _to_binary(df[c])
    df["is_hidden_allergen_flag"] = df["is_hidden_allergen_flag"].fillna(0)

    age = pd.to_numeric(df["age"], errors="coerce")
    impossible = (age < AGE_MIN) | (age > AGE_MAX)
    impossible_age_set_missing = int(impossible.sum())
    df["age"] = age.mask(impossible)

    df["profile"] = df["profile"].map(_clean_profile)
    in_profile = np.array(
        [t in parse_profile(p) for t, p in zip(df["detected_allergen"], df["profile"])],
        dtype=bool,
    )
    contradict = in_profile & (df["reacted"] == 0).to_numpy(dtype=bool)
    profile_target_contradictions_dropped = int(contradict.sum())
    df = df[~contradict].reset_index(drop=True)

    before = len(df)
    df = df.drop_duplicates(subset=["person_id", "detected_allergen", "profile"]).reset_index(drop=True)
    same_person_question_dropped = int(before - len(df))

    changed = 0
    if len(df) > 0:
        flags = pd.DataFrame([kb.protein_flags(k) for k in df["detected_allergen"]])
        for c in kb.PROTEIN_COLS:
            if c in df.columns:
                changed += int((pd.to_numeric(df[c], errors="coerce") != flags[c]).sum())
            else:
                changed += len(df)
            df[c] = flags[c].to_numpy()
    else:
        for c in kb.PROTEIN_COLS:
            df[c] = pd.Series(dtype="int64")

    df["reacted"] = df["reacted"].astype(int)

    # A-M10: Compute ALL final output-frame statistics from one CleanStats object at the END
    blank_profile_ratings = 0
    for p_str in df["profile"]:
        pf = parse_profile(p_str)
        blank_profile_ratings += sum(1 for r in pf.values() if pd.isna(r))

    asthma_counts = {
        "0": int((df["has_asthma"] == 0.0).sum()),
        "1": int((df["has_asthma"] == 1.0).sum()),
        "2": int((df["has_asthma"] == 2.0).sum()),
        "3": int((df["has_asthma"] == 3.0).sum()),
        "missing": int(df["has_asthma"].isna().sum()),
    }
    missing_after = {
        c: int(df[c].isna().sum())
        for c in ["age", "sex", "has_asthma", "has_eczema", "family_history_allergy"]
    }

    stats = CleanStats(
        rows_in=rows_in,
        exact_duplicates_dropped=exact_duplicates_dropped,
        allergen_names_changed=allergen_names_changed,
        unknown_allergen_dropped=unknown_allergen_dropped,
        unreadable_reacted_dropped=unreadable_reacted_dropped,
        invalid_severity_dropped=invalid_severity_dropped,
        legacy_asthma_answers_set_missing=int(n_legacy_asthma),
        impossible_age_set_missing=impossible_age_set_missing,
        profile_target_contradictions_dropped=profile_target_contradictions_dropped,
        same_person_question_dropped=same_person_question_dropped,
        protein_flag_cells_repaired=changed,
        asthma_level_counts=asthma_counts,
        missing_after_cleaning=missing_after,
        blank_profile_ratings=blank_profile_ratings,
        rows_out=int(len(df)),
        persons=int(df["person_id"].nunique()) if "person_id" in df.columns else 0,
    )
    out_cols = [c for c in _KEEP_COLS if c in df.columns]
    return df[out_cols], stats.to_dict()


def row_type(df: pd.DataFrame) -> np.ndarray:
    """'index' (no profile), 'in_profile' (target is one of the person's allergens) or 'cross'."""
    out = []
    for t, p in zip(df["detected_allergen"], df["profile"]):
        pf = parse_profile(p)
        out.append("index" if not pf else ("in_profile" if t in pf else "cross"))
    return np.array(out)


# ---------------------------------------------------------------- features
def make_features(df: pd.DataFrame, allergen_categories=None) -> pd.DataFrame:
    n = len(df)
    P, IDX = xr.P_matrix(), xr.IDX
    X = pd.DataFrame(index=df.index)
    for c in ["age", "sex", "has_asthma", "has_eczema", "family_history_allergy",
              "is_hidden_allergen_flag"]:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")

    allergen = df["detected_allergen"].astype(str)
    flags = pd.DataFrame([kb.protein_flags(k) for k in allergen], index=df.index)
    for c in kb.PROTEIN_COLS:
        X[c] = flags[c].astype("float64")
    # atopic_burden uses a binary indicator for any asthma (level > 0),
    # preserving NaN if asthma is missing, rather than mixing the 0-3 ordinal scale.
    asthma_any = pd.Series(
        np.where(X["has_asthma"].isna(), np.nan, (X["has_asthma"] > 0.0).astype(float)),
        index=df.index
    )
    atopic_parts = pd.DataFrame({
        "asthma_any": asthma_any,
        "has_eczema": X["has_eczema"],
        "family_history_allergy": X["family_history_allergy"]
    }, index=df.index)
    X["atopic_burden"] = atopic_parts.sum(axis=1, min_count=1)
    X["n_protein_families"] = flags.sum(axis=1).astype("float64")

    f = {k: np.full(n, np.nan) for k in PROFILE_FEATURES}
    for k in ("target_in_profile", "n_other_known", "related_link", "n_related_known",
              "n_same_group_known"):
        f[k][:] = 0.0

    thresh = xr.CROSS_LINK_THRESHOLD  # Single shared constant (A-H10)
    for i, (t, ps) in enumerate(zip(allergen.to_numpy(), df["profile"].fillna("").to_numpy())):
        pf = parse_profile(ps)
        ti = IDX.get(t)
        if t in pf:
            f["target_in_profile"][i] = 1.0
            f["self_rating"][i] = pf[t]
        others = [(k, r) for k, r in pf.items() if k != t and k in IDX]
        f["n_other_known"][i] = len(others)
        if not others or ti is None:
            continue
        links = np.array([P[IDX[k], ti] for k, _ in others])
        f["related_link"][i] = links.max()
        f["n_related_known"][i] = int((links >= thresh).sum())
        gt = kb.group_of(t)
        same = [r for k, r in others if kb.group_of(k) == gt]
        f["n_same_group_known"][i] = len(same)
        same_r = [r for r in same if not np.isnan(r)]
        if same_r:
            f["same_group_max_sev"][i] = max(same_r)
        rated = [(k, r, l) for (k, r), l in zip(others, links) if not np.isnan(r)]
        if rated:
            rs = np.array([r for _, r, _ in rated])
            ls = np.array([l for _, _, l in rated])
            f["max_other_sev"][i] = rs.max()
            f["mean_other_sev"][i] = rs.mean()
            j = int(ls.argmax())
            if ls[j] >= thresh:
                f["related_sev"][i] = rs[j]
            m = ls >= thresh
            if m.any():
                f["related_wmean_sev"][i] = (ls[m] * rs[m]).sum() / ls[m].sum()
                # A-M10: highest user rating among linked allergens (>= CROSS_LINK_THRESHOLD), weighted by link
                f["max_linked_rating"][i] = float(np.max(ls[m] * rs[m]))
    for k in PROFILE_FEATURES:
        X[k] = f[k]

    cats = allergen_categories if allergen_categories is not None else [
        a for a in kb.all_allergens() if a not in kb.PROFILE_MATCH_ONLY_ALLERGENS
    ]
    X["detected_allergen"] = pd.Categorical(allergen, categories=cats)
    X["allergen_group"] = pd.Categorical(allergen.map(kb.group_of), categories=kb.GROUP_NAMES)
    return X[FEATURES]


def build_query_df(profile: dict, target: str, age=None, sex=None, asthma=None, eczema=None,
                   family=None, hidden=0) -> pd.DataFrame:
    """One app question in the same format as the cleaned table, validated via input_validation."""
    prof = {}
    for k, v in (profile or {}).items():
        key = kb.canonicalize(k)
        if not key:
            continue
        r = iv.coerce_rating(v, default=None, round_fractional=False)
        r_val = np.nan if r is None else float(r)
        if key in prof:
            prof[key] = _merge_rating(prof[key], r_val)
        else:
            prof[key] = r_val

    age_val, _ = iv.sanitize_age(age)
    sex_val, _ = iv.sanitize_sex(sex)
    asthma_val, _ = iv.sanitize_asthma(asthma)
    eczema_val, _ = iv.sanitize_binary_flag(eczema, "Eczema")
    family_val, _ = iv.sanitize_binary_flag(family, "Family history")
    hidden_val, _ = iv.parse_strict_bool(hidden, default=False, field_name="is_hidden_allergen")

    return pd.DataFrame([{
        "age": age_val,
        "sex": sex_val,
        "has_asthma": asthma_val,
        "has_eczema": eczema_val,
        "family_history_allergy": family_val,
        "is_hidden_allergen_flag": int(hidden_val),
        "profile": profile_to_string(prof),
        "detected_allergen": target,
    }])


if __name__ == "__main__":
    import sys
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "data" / "allergy_raw_50k.csv"
    clean, report = clean_raw(read_raw_csv(src))
    print(json.dumps(report, indent=2))
    X = make_features(clean)
    print(X.shape)
    print(X[PROFILE_FEATURES].describe().T[["count", "mean", "min", "max"]].round(2))
