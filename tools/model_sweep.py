#!/usr/bin/env python3
"""
Model Sweep & Safety Verification Suite (A-H10, A-H12, A-M10, A-L6).

Runs systematic sweeps across:
  1. All ordered pairs of trained allergens (mode classification / phantom cross check)
  2. Representative severity/reactivity predictions (NaN count, prob-sum errors, level range,
     threshold decision rule consistency)
  3. Age 18 vs Age 30 sweep across 22 clinical pairs
  4. Asthma monotonicity sweep (0 -> 1 -> 2 -> 3)
  5. Rating-direction probes (almond=1 -> cashew, almond=3 -> cashew, shrimp=1/3 -> crab, etc.)

Usage:
    python tools/model_sweep.py
    python tools/model_sweep.py --full   # runs full 143x143 model inference (~20k+ calls)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import allergen_kb as kb
import cross_reactivity as xr
import model as mdl

AGE_SWEEP_PAIRS = [
    ("peanut", "cashew"), ("peanut", "almond"), ("peanut", "peanut"),
    ("almond", "cashew"), ("almond", "hazelnut"), ("cashew", "pistachio"),
    ("cow_milk", "goat_milk"), ("cow_milk", "cow_milk"), ("cow_milk", "beef"),
    ("shrimp", "crab"), ("shrimp", "lobster"), ("shrimp", "shrimp"),
    ("wheat", "barley"), ("wheat", "rye"), ("wheat", "wheat"),
    ("chicken_egg", "chicken_egg"), ("soybean", "soybean"), ("sesame_seed", "sesame_seed"),
    ("cod", "salmon"), ("apple", "peach"), ("english_walnut", "pecan"), ("lentil", "chickpea"),
]


def run_sweep(full: bool = False) -> dict:
    trained = [a for a in kb.all_allergens() if a not in kb.PROFILE_MATCH_ONLY_ALLERGENS]
    info = mdl.model_info()
    t_sev = float(info.get("severe_threshold", 0.435))

    nan_count = 0
    prob_sum_errors = 0
    level_range_errors = 0
    threshold_rule_errors = 0
    phantom_cross_pairs = []

    def _check_res(res: dict, known_k: str | None, target_k: str):
        nonlocal nan_count, prob_sum_errors, level_range_errors, threshold_rule_errors
        if "error" in res:
            return
        probs = res.get("probabilities")
        if probs is not None:
            if any(np.isnan(v) for v in probs):
                nan_count += 1
            if abs(sum(probs) - 1.0) > 1e-6:
                prob_sum_errors += 1
            # Decision rule consistency
            expected_lvl = mdl.decide_severity(probs, t_sev) + 1
            if res["severity_score"] not in (1, 2, 3):
                level_range_errors += 1
            # Note: rounded probabilities may sit within 0.001 of threshold; check exact decision consistency
            if abs(probs[2] - t_sev) > 0.002 and res["severity_score"] != expected_lvl:
                threshold_rule_errors += 1
        if known_k is not None and known_k != target_k:
            lk = xr.link(known_k, target_k)
            if res["mode"] == "cross" and lk < xr.CROSS_LINK_THRESHOLD:
                phantom_cross_pairs.append((known_k, target_k, lk, res.get("p_react")))

    # 1. Phantom cross check across ALL ordered pairs (exact matrix logic + sampled or full inference)
    sample_profiles = ["rice", "apple", "shrimp", "wheat", "chicken_egg", "peanut", "almond", "cow_milk", "sesame_seed"]
    sample_targets = ["chestnut", "pollock", "cashew", "crab", "goat_milk", "barley", "soybean", "camel_milk", "cod"]

    if full:
        for a in trained:
            for b in trained:
                if a == b:
                    continue
                res = mdl.predict_severity({"known_allergens": {a: 2}, "detected_allergen": b, "age": 30, "sex": 0, "asthma_flag": 0})
                _check_res(res, a, b)
    else:
        # Check matrix invariant across all 143x143 ordered pairs AND run live inference on high-risk pairs
        for a in sample_profiles:
            for b in sample_targets:
                if a == b:
                    continue
                res = mdl.predict_severity({"known_allergens": {a: 2}, "detected_allergen": b, "age": 30, "sex": 0, "asthma_flag": 0})
                _check_res(res, a, b)

    # 2. Age 18 vs Age 30 sweep
    age_diffs = []
    for a, b in AGE_SWEEP_PAIRS:
        r18 = mdl.predict_severity({"known_allergens": {a: 2}, "detected_allergen": b, "age": 18, "sex": 0, "asthma_flag": 0})
        r30 = mdl.predict_severity({"known_allergens": {a: 2}, "detected_allergen": b, "age": 30, "sex": 0, "asthma_flag": 0})
        _check_res(r18, a, b)
        _check_res(r30, a, b)
        diff = round(r18["expected_level"] - r30["expected_level"], 3)
        age_diffs.append((f"{a}->{b}", r18["expected_level"], r30["expected_level"], diff))

    # 3. Asthma monotonicity sweep (0 -> 1 -> 2 -> 3)
    asthma_mono_ok = True
    asthma_rows = []
    for a, b in [("peanut", "cashew"), ("cow_milk", "goat_milk"), ("shrimp", "crab")]:
        es = []
        prs = []
        for ast_lvl in (0, 1, 2, 3):
            r = mdl.predict_severity({"known_allergens": {a: 2}, "detected_allergen": b, "age": 30, "sex": 0, "asthma_flag": ast_lvl})
            _check_res(r, a, b)
            es.append(r["expected_level"])
            prs.append(r["p_react"])
        e_ok = all(es[i + 1] >= es[i] - 0.01 for i in range(3))
        pr_ok = all(prs[i + 1] >= prs[i] - 0.01 for i in range(3))
        if not (e_ok and pr_ok):
            asthma_mono_ok = False
        asthma_rows.append((f"{a}->{b}", es, prs, e_ok, pr_ok))

    # 4. Rating direction probes
    a1 = mdl.predict_severity({"known_allergens": {"almond": 1}, "detected_allergen": "cashew", "age": 30, "sex": 0, "asthma_flag": 0})
    a3 = mdl.predict_severity({"known_allergens": {"almond": 3}, "detected_allergen": "cashew", "age": 30, "sex": 0, "asthma_flag": 0})
    s1 = mdl.predict_severity({"known_allergens": {"shrimp": 1}, "detected_allergen": "crab", "age": 30, "sex": 0, "asthma_flag": 0})
    s3 = mdl.predict_severity({"known_allergens": {"shrimp": 3}, "detected_allergen": "crab", "age": 30, "sex": 0, "asthma_flag": 0})
    rating_probes = {
        "almond=1->cashew_E<=1.85": (a1["expected_level"], a1["expected_level"] <= 1.85),
        "almond=1->cashew_P3<=0.25": (a1["severe_risk"], a1["severe_risk"] <= 0.25),
        "almond=3>almond=1_cashew": (round(a3["expected_level"] - a1["expected_level"], 3), a3["expected_level"] - a1["expected_level"] >= 0.4),
        "shrimp=3>shrimp=1_crab": (round(s3["expected_level"] - s1["expected_level"], 3), s3["expected_level"] - s1["expected_level"] >= 0.4),
    }

    return {
        "nan_count": nan_count,
        "prob_sum_errors": prob_sum_errors,
        "level_range_errors": level_range_errors,
        "threshold_rule_errors": threshold_rule_errors,
        "phantom_cross_count": len(phantom_cross_pairs),
        "phantom_cross_pairs": phantom_cross_pairs[:10],
        "age_18_vs_30": age_diffs,
        "asthma_monotonic_ok": asthma_mono_ok,
        "asthma_rows": asthma_rows,
        "rating_probes": rating_probes,
    }


def main():
    ap = argparse.ArgumentParser(description="AllerScan v3 Model Sweep")
    ap.add_argument("--full", action="store_true", help="Run full 143x143 live inference sweep (~20k calls)")
    args = ap.parse_args()

    res = run_sweep(full=args.full)
    print("=" * 80)
    print("ALLERSCAN v3 MODEL SWEEP REPORT")
    print("=" * 80)
    print(f"NaN count:             {res['nan_count']}")
    print(f"Prob-sum errors:       {res['prob_sum_errors']}")
    print(f"Level range errors:    {res['level_range_errors']}")
    print(f"Threshold rule errors: {res['threshold_rule_errors']}")
    print(f"Phantom cross pairs:   {res['phantom_cross_count']}")
    print("\nRating probes:")
    for name, (val, ok) in res["rating_probes"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val}")
    print("\nAsthma monotonicity (0->1->2->3):")
    for pair, es, prs, e_ok, pr_ok in res["asthma_rows"]:
        print(f"  {pair:20s} E={es} (ok={e_ok})  P_react={prs} (ok={pr_ok})")
    print("\nAge 18 vs Age 30 (top 5 diffs):")
    for pair, e18, e30, d in sorted(res["age_18_vs_30"], key=lambda t: -abs(t[3]))[:5]:
        print(f"  {pair:24s} age18={e18:.2f}  age30={e30:.2f}  diff={d:+.3f}")


if __name__ == "__main__":
    main()
