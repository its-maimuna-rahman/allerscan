#!/usr/bin/env python3
"""
Automated Generator Validation Suite for 4-Level Asthma Implementation (v3 / C-C1).

Reads the cleaned dataset (and raw export with keep_default_na=False so literal "None"
is preserved) and evaluates all 10 validation criteria:
  Checks 1-9: prevalence, severity mix, comorbidities, allergen association, sex-by-age,
              monotonicity/RR, true missingness & legacy 'yes' rate, overall 35/35/30 mix.
  Check 10:   No MNAR collapse — P(sev=3 | has_asthma=NaN) matches population average.

Usage:
    python tools/validate_asthma_data.py
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import allergen_kb as kb
import pipeline as pl
from reporting import fingerprint_files, get_latest_cleaning_legacy_count, start_run

CLEAN_DATA = ROOT / "data" / "allergy_clean.csv"
RAW_DATA = ROOT / "data" / "allergy_raw_50k.csv"
LEGACY_CLEANING_JSON = ROOT / "data" / "cleaning_report.json"


def odds(p):
    return p / (1.0 - p) if p < 1.0 else float("inf")


def validate_dataset(
    clean_path: Path = CLEAN_DATA,
    raw_path: Path = RAW_DATA,
    *,
    export_json: Path | None = None,
    record_to_db: bool = True,
):
    if not clean_path.exists():
        print(f"Error: {clean_path} does not exist. Run cleaning first.")
        sys.exit(1)

    clean = pd.read_csv(clean_path)
    # C-C1: Preserve literal "None" when loading raw CSV
    raw = pl.read_raw_csv(raw_path) if raw_path.exists() else None

    checks = []
    details = {}

    # Check 1: Overall asthma share and share per cohort and per age band
    k_asth = clean[clean["has_asthma"].notna()]
    overall_asthma = float((k_asth["has_asthma"] > 0).mean())
    c_shares = {c: float((sub[sub["has_asthma"].notna()]["has_asthma"] > 0).mean())
                for c, sub in clean.groupby("source")}
    k_child = clean[clean["has_asthma"].notna() & (clean["age"] < 18)]
    k_adult = clean[clean["has_asthma"].notna() & (clean["age"] >= 18)]
    child_share = float((k_child["has_asthma"] > 0).mean())
    adult_share = float((k_adult["has_asthma"] > 0).mean())

    c1_ok = (
        0.22 <= overall_asthma <= 0.45 and
        0.28 <= c_shares.get("us_child_survey", 0) <= 0.50 and
        0.18 <= c_shares.get("us_adult_survey", 0) <= 0.35 and
        0.28 <= c_shares.get("eu_anaphylaxis_registry", 0) <= 0.55 and
        0.26 <= child_share <= 0.50 and
        0.18 <= adult_share <= 0.38
    )
    checks.append(("1. Prevalence targets (overall, cohort, age bands) inside specification ranges", c1_ok))
    details["check_1_prevalence"] = {
        "overall": round(overall_asthma, 3),
        "cohorts": {k: round(v, 3) for k, v in c_shares.items()},
        "child_under_18": round(child_share, 3),
        "adult_18_plus": round(adult_share, 3),
        "status": "PASS" if c1_ok else "FAIL",
    }

    # Check 2: Severity mix among asthmatics per cohort
    asthmatics = clean[clean["has_asthma"].isin([1.0, 2.0, 3.0])]
    cohort_mix = {}
    c2_ok = True
    for c, sub in asthmatics.groupby("source"):
        vc = sub["has_asthma"].value_counts(normalize=True).sort_index().to_dict()
        m1, m2, m3 = float(vc.get(1.0, 0)), float(vc.get(2.0, 0)), float(vc.get(3.0, 0))
        cohort_mix[c] = {"mild": round(m1, 3), "moderate": round(m2, 3), "severe": round(m3, 3)}
        if c == "us_child_survey" and not (0.55 <= m1 <= 0.78 and 0.04 <= m3 <= 0.12):
            c2_ok = False
        elif c == "eu_anaphylaxis_registry" and not (0.38 <= m1 <= 0.55 and 0.14 <= m3 <= 0.28):
            c2_ok = False
        elif c == "us_adult_survey" and not (0.48 <= m1 <= 0.65 and 0.06 <= m3 <= 0.15):
            c2_ok = False
    checks.append(("2. Severity mix among asthmatics per cohort inside target ranges", c2_ok))
    details["check_2_severity_mix"] = {"mix_by_cohort": cohort_mix, "status": "PASS" if c2_ok else "FAIL"}

    # Check 3: Eczema is more common among asthmatics (OR > 1.2)
    k_ecz = clean[clean["has_asthma"].notna() & clean["has_eczema"].notna()]
    p_ecz_asth = float((k_ecz[k_ecz["has_asthma"] > 0]["has_eczema"] == 1).mean())
    p_ecz_noasth = float((k_ecz[k_ecz["has_asthma"] == 0]["has_eczema"] == 1).mean())
    or_ecz = float(odds(p_ecz_asth) / odds(p_ecz_noasth))
    c3_ok = or_ecz > 1.2
    checks.append((f"3. Eczema comorbidity (OR = {or_ecz:.3f} > 1.2)", c3_ok))
    details["check_3_eczema"] = {
        "rate_in_asthmatics": round(p_ecz_asth, 3),
        "rate_in_non_asthmatics": round(p_ecz_noasth, 3),
        "odds_ratio": round(or_ecz, 3),
        "status": "PASS" if c3_ok else "FAIL",
    }

    # Check 4: Family history is more common among asthmatics (OR > 1.2)
    k_fam = clean[clean["has_asthma"].notna() & clean["family_history_allergy"].notna()]
    p_fam_asth = float((k_fam[k_fam["has_asthma"] > 0]["family_history_allergy"] == 1).mean())
    p_fam_noasth = float((k_fam[k_fam["has_asthma"] == 0]["family_history_allergy"] == 1).mean())
    or_fam = float(odds(p_fam_asth) / odds(p_fam_noasth))
    c4_ok = or_fam > 1.2
    checks.append((f"4. Family history comorbidity (OR = {or_fam:.3f} > 1.2)", c4_ok))
    details["check_4_family_history"] = {
        "rate_in_asthmatics": round(p_fam_asth, 3),
        "rate_in_non_asthmatics": round(p_fam_noasth, 3),
        "odds_ratio": round(or_fam, 3),
        "status": "PASS" if c4_ok else "FAIL",
    }

    # Check 5: Egg, peanut and tree nut main allergens have higher asthma share than average
    clean["group"] = clean["detected_allergen"].map(kb.group_of)
    k_nut = clean[clean["has_asthma"].notna() & clean["group"].isin(["egg", "peanut", "tree_nut"])]
    k_other = clean[clean["has_asthma"].notna() & ~clean["group"].isin(["egg", "peanut", "tree_nut"])]
    sh_nut = float((k_nut["has_asthma"] > 0).mean())
    sh_other = float((k_other["has_asthma"] > 0).mean())
    c5_ok = sh_nut > sh_other
    checks.append((f"5. Egg/peanut/tree-nut asthma prevalence ({sh_nut:.1%}) > other allergens ({sh_other:.1%})", c5_ok))
    details["check_5_target_allergens"] = {
        "asthma_share_egg_peanut_treenut": round(sh_nut, 3),
        "asthma_share_other": round(sh_other, 3),
        "status": "PASS" if c5_ok else "FAIL",
    }

    # Check 6: Sex direction by age (boys > girls in childhood; women > men in adulthood)
    kc_m = clean[clean["has_asthma"].notna() & (clean["age"] < 18) & (clean["sex"] == 1.0)]
    kc_f = clean[clean["has_asthma"].notna() & (clean["age"] < 18) & (clean["sex"] == 0.0)]
    ka_m = clean[clean["has_asthma"].notna() & (clean["age"] >= 18) & (clean["sex"] == 1.0)]
    ka_f = clean[clean["has_asthma"].notna() & (clean["age"] >= 18) & (clean["sex"] == 0.0)]
    sh_cm = float((kc_m["has_asthma"] > 0).mean())
    sh_cf = float((kc_f["has_asthma"] > 0).mean())
    sh_am = float((ka_m["has_asthma"] > 0).mean())
    sh_af = float((ka_f["has_asthma"] > 0).mean())
    c6_ok = (sh_cm > sh_cf) and (sh_af > sh_am)
    checks.append((f"6. Sex direction by age (child boys {sh_cm:.1%} > girls {sh_cf:.1%}; adult women {sh_af:.1%} > men {sh_am:.1%})", c6_ok))
    details["check_6_sex_by_age"] = {
        "child_boys": round(sh_cm, 3), "child_girls": round(sh_cf, 3),
        "adult_women": round(sh_af, 3), "adult_men": round(sh_am, 3),
        "status": "PASS" if c6_ok else "FAIL",
    }

    # Check 7: Severity distribution strictly monotonic & relative risks inside calibrated ranges
    react = clean[clean["reacted"] == 1]
    p0 = float((react[react["has_asthma"] == 0]["severity"] == 3).mean())
    p1 = float((react[react["has_asthma"] == 1]["severity"] == 3).mean())
    p2 = float((react[react["has_asthma"] == 2]["severity"] == 3).mean())
    p3 = float((react[react["has_asthma"] == 3]["severity"] == 3).mean())
    rr1, rr2, rr3 = p1 / p0, p2 / p0, p3 / p0
    or1, or2, or3 = odds(p1) / odds(p0), odds(p2) / odds(p0), odds(p3) / odds(p0)
    is_monotonic = p0 < p1 < p2 < p3
    rr_in_range = (1.05 <= rr1 <= 1.45) and (1.30 <= rr2 <= 2.00) and (1.70 <= rr3 <= 3.50)
    c7_ok = is_monotonic and rr_in_range
    checks.append((f"7. Severe reaction risk monotonic and inside calibrated ranges (RR: {rr1:.2f}, {rr2:.2f}, {rr3:.2f}; OR: {or1:.2f}, {or2:.2f}, {or3:.2f})", c7_ok))
    details["check_7_severity_effects"] = {
        "P_severe_by_asthma": {"level_0": round(p0, 4), "level_1": round(p1, 4), "level_2": round(p2, 4), "level_3": round(p3, 4)},
        "relative_risks": {"RR_1": round(rr1, 3), "RR_2": round(rr2, 3), "RR_3": round(rr3, 3)},
        "odds_ratios": {"OR_1": round(or1, 3), "OR_2": round(or2, 3), "OR_3": round(or3, 3)},
        "status": "PASS" if c7_ok else "FAIL",
    }

    # Check 8 (C-C1): True generator missing-value rate (~1.5-3.5%, NOT corrupted 15.8%) & legacy 'yes' handling
    miss_rate = float(clean["has_asthma"].isna().mean())
    legacy_count = get_latest_cleaning_legacy_count()
    legacy_source = "sqlite"
    if legacy_count is None:
        if LEGACY_CLEANING_JSON.exists():
            crep = json.loads(LEGACY_CLEANING_JSON.read_text(encoding="utf-8"))
            legacy_count = crep.get("legacy_asthma_answers_set_missing", 0)
            legacy_source = "legacy_json"
        elif raw is not None and "has_asthma" in raw.columns:
            _, legacy_count = pl._to_asthma(raw["has_asthma"])
            legacy_source = "raw_csv"
        else:
            legacy_count = 0
            legacy_source = "none"
    c8_ok = (0.005 <= miss_rate <= 0.06) and (legacy_count > 0)
    checks.append((f"8. True missing rate ({miss_rate:.1%}, expected 0.5-6.0%) & legacy 'yes' converted to NaN ({legacy_count} rows)", c8_ok))
    details["check_8_missing_and_legacy"] = {
        "missing_share": round(miss_rate, 4),
        "legacy_yes_converted": legacy_count,
        "status": "PASS" if c8_ok else "FAIL",
    }

    # Check 9: Overall severity shares within 2 percentage points of 35 / 35 / 30
    sm = react["severity"].value_counts(normalize=True).sort_index().to_dict()
    s1, s2, s3 = float(sm.get(1.0, 0)), float(sm.get(2.0, 0)), float(sm.get(3.0, 0))
    c9_ok = (0.33 <= s1 <= 0.37) and (0.33 <= s2 <= 0.37) and (0.28 <= s3 <= 0.32)
    checks.append((f"9. Overall severity shares within 2% of 35/35/30 ({s1:.1%} / {s2:.1%} / {s3:.1%})", c9_ok))
    details["check_9_overall_severity"] = {
        "level_1": round(s1, 3), "level_2": round(s2, 3), "level_3": round(s3, 3),
        "status": "PASS" if c9_ok else "FAIL",
    }

    # Check 10 (C-C1): No MNAR collapse — P(sev=3 | has_asthma=NaN) matches population average
    p_pop = float((react["severity"] == 3).mean())
    react_nan = react[react["has_asthma"].isna()]
    p_nan = float((react_nan["severity"] == 3).mean()) if len(react_nan) > 0 else float("nan")
    c10_ok = (not np.isnan(p_nan)) and (abs(p_nan - p_pop) <= 0.04)
    checks.append((f"10. No MNAR collapse on missing asthma (P(L3|NaN)={p_nan:.4f} vs pop avg={p_pop:.4f}, L0={p0:.4f})", c10_ok))
    details["check_10_missing_mnar_guard"] = {
        "P_severe_missing_asthma": None if np.isnan(p_nan) else round(p_nan, 4),
        "P_severe_population": round(p_pop, 4),
        "P_severe_level_0": round(p0, 4),
        "n_reacting_missing_asthma": int(len(react_nan)),
        "status": "PASS" if c10_ok else "FAIL",
    }

    print("\n================================================================================")
    print("ALLERSCAN ASTHMA DATA VALIDATION SUITE (v3, 10 CHECKS)")
    print("================================================================================")
    all_pass = True
    for label, ok in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"[{status}] {label}")
    print("================================================================================")
    print(f"OVERALL RESULT: {'ALL 10 CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'}")
    print("================================================================================\n")

    if record_to_db:
        fp_inputs = [clean_path] + ([raw_path] if raw_path.exists() else [])
        fp = fingerprint_files(fp_inputs)
        check_keys = list(details.keys())
        with start_run(
            "asthma_validation",
            "tools/validate_asthma_data.py",
            source_fingerprint=fp,
            status="success",
            metadata={
                "clean_path": str(clean_path),
                "raw_path": str(raw_path) if raw_path.exists() else None,
                "legacy_count_source": legacy_source,
                "all_checks_passed": all_pass,
                "total_checks": len(checks),
            },
        ) as run:
            for idx, (check_key, (label, _ok)) in enumerate(zip(check_keys, checks), start=1):
                chk_detail = details[check_key]
                run.add_check(
                    check_key,
                    label,
                    str(chk_detail["status"]),
                    chk_detail,
                    check_number=idx,
                )
        print(f"Stored asthma_validation run_id={run.run_id} in SQLite reporting store.")

    if export_json is not None:
        export_json.parent.mkdir(parents=True, exist_ok=True)
        export_json.write_text(json.dumps(details, indent=2), encoding="utf-8")
        print(f"Exported asthma validation JSON to {export_json}")
    return all_pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AllerScan asthma data validation suite")
    ap.add_argument("--clean", type=Path, default=CLEAN_DATA)
    ap.add_argument("--raw", type=Path, default=RAW_DATA)
    ap.add_argument("--export-json", type=Path, default=None, help="Optional explicit JSON export path")
    args = ap.parse_args()
    passed = validate_dataset(args.clean, args.raw, export_json=args.export_json)
    sys.exit(0 if passed else 1)
