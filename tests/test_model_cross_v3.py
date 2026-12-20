"""
Phase 9 regression tests: Model, cross-reactivity, inference safety, and training code.
Closes: A-H2, A-H10, A-M5, A-M6, A-H12, A-M10, A-L6, B-L16, B-L17, C-C1, C-H1, C-M6, C-M7, C-L7.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import allergen_kb as kb
import cross_reactivity as xr
import input_validation as iv
import model as mdl
import pipeline as pl
from tools import convert_artifact_cpu, relatedness_audit
from training import generate_dataset as gd
from training import train_model as tm


# ---------------------------------------------------------------------------
# A-H2: CPU-only portability, member failure guards, metadata checksum checks
# ---------------------------------------------------------------------------
def test_a_h2_cpu_only_prediction_and_member_failure(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    base_q = {
        "known_allergens": {"peanut": 2},
        "detected_allergen": "peanut",
        "age": 25,
        "sex": 0,
        "asthma_flag": 1,
    }
    res = mdl.predict_severity(base_q)
    assert "error" not in res
    assert res["severity_score"] in (1, 2, 3)

    # Mock a failing CatBoost and XGBoost member -> prediction still succeeds with warning
    art, sev_lgb, sev_xgb, sev_cat, react_lgb, react_xgb, react_cat = mdl._load()

    class _BoomModel:
        def predict_proba(self, X):
            raise RuntimeError("CUDA not available")

    bad_xgb = [_BoomModel()] + list(sev_xgb[1:])
    bad_cat = [_BoomModel()] + list(sev_cat[1:])
    with patch.object(mdl, "_load", return_value=(art, sev_lgb, bad_xgb, bad_cat, react_lgb, react_xgb, react_cat)):
        res_deg = mdl.predict_severity(base_q)
    assert "error" not in res_deg
    assert res_deg["severity_score"] in (1, 2, 3)
    assert any("Running with" in w for w in res_deg["warnings"])

    # Mock ALL members failing -> clear error dict, never an unhandled crash
    all_bad = [_BoomModel()]
    with patch.object(mdl, "_load", return_value=(art, all_bad, all_bad, all_bad, all_bad, all_bad, all_bad)):
        res_err = mdl.predict_severity(base_q)
    assert "error" in res_err


def test_a_h2_metadata_hash_mismatch_and_portable_conversion(tmp_path):
    # Convert legacy joblib into portable CPU formats in tmp_path
    meta = convert_artifact_cpu.convert_artifact(mdl.ARTIFACT, tmp_path)
    meta_path = tmp_path / "artifact_meta.json"
    assert meta_path.exists()
    assert meta["format"] == "portable_v3"
    assert "cuda" not in str(meta.get("training_device", "")).lower()
    assert "gpu" not in str(meta.get("training_device", "")).lower()

    # Clean verification has no hash mismatch warnings
    clean_warns = mdl.verify_artifact_metadata(meta_path, base_dir=tmp_path)
    assert not any("checksum mismatch" in w for w in clean_warns)

    # Corrupt one portable file -> hash mismatch warning triggered
    first_rel = next(iter(meta["file_sha256"].keys()))
    (tmp_path / first_rel).write_bytes(b"corrupted-model-bytes")
    bad_warns = mdl.verify_artifact_metadata(meta_path, base_dir=tmp_path)
    assert any("checksum mismatch" in w for w in bad_warns)


# ---------------------------------------------------------------------------
# A-H10: Shared threshold, 0 phantom crosses, never-cross notes, evidence, milk symmetry
# ---------------------------------------------------------------------------
def test_a_h10_shared_threshold_and_exact_020_pairs():
    assert xr.CROSS_LINK_THRESHOLD == 0.20
    assert mdl.CROSS_MIN == xr.CROSS_LINK_THRESHOLD

    P = xr.P_matrix()
    keys = xr.KEYS
    exact_020 = [
        (keys[i], keys[j])
        for i in range(len(keys))
        for j in range(len(keys))
        if i != j and abs(float(P[i, j]) - 0.20) < 1e-9
    ]
    assert len(exact_020) > 0

    # Verify wheat -> barley (0.20) and crustacean -> mollusc (0.20) agree across all 3 sites
    for known, target in [("wheat", "barley"), ("shrimp", "clam"), exact_020[0]]:
        assert abs(xr.link(known, target) - 0.20) < 1e-9
        # Site 1: pipeline feature counting
        df = pl.build_query_df({known: 2}, target, age=30, sex=0, asthma=0)
        X = pl.make_features(df)
        assert X["n_related_known"].iloc[0] == 1.0
        assert not pd.isna(X["related_sev"].iloc[0])
        # Site 2: model display mode
        res = mdl.predict_severity({"known_allergens": {known: 2}, "detected_allergen": target, "age": 30})
        assert res["mode"] == "cross"
        # Site 3: driver labelling
        lbl = mdl._label("related_link", X.iloc[0], {"related": res["related"]})
        assert lbl is not None and kb.pretty(known) in lbl


def test_a_h10_zero_phantom_crosses_on_chestnut_and_pollock():
    for prof_allergen in ("rice", "apple", "shrimp", "wheat"):
        for target in ("chestnut", "pollock"):
            assert xr.link(prof_allergen, target) < xr.CROSS_LINK_THRESHOLD
            res = mdl.predict_severity({
                "known_allergens": {prof_allergen: 2},
                "detected_allergen": target,
                "age": 30,
            })
            assert res["mode"] == "unrelated", (
                f"Phantom cross for {prof_allergen} -> {target}: got {res['mode']}"
            )


def test_a_h10_milk_symmetry_and_evidence_rules():
    # Milk symmetry (cow <-> camel, mare, donkey)
    for other in ("camel_milk", "mare_milk", "donkey_milk"):
        l_fwd = xr.link("cow_milk", other)
        l_rev = xr.link(other, "cow_milk")
        assert l_fwd == l_rev == 0.06, f"Asymmetric milk link cow_milk <-> {other}: {l_fwd} vs {l_rev}"

    # Every symmetric rule in RULE_RECORDS must produce equal links unless overridden by a later rule
    assert xr.link("cod", "tuna") == xr.link("tuna", "cod") == 0.30
    assert xr.pair_evidence("cod", "tuna") == "cited"

    # Deleted invented sesame_seed -> chestnut 0.20 link
    assert xr.link("sesame_seed", "chestnut") < xr.CROSS_LINK_THRESHOLD

    # Directional beef -> cow_milk kept as assumed
    assert xr.link("beef", "cow_milk") == 0.45
    assert xr.link("cow_milk", "beef") == 0.10
    assert xr.pair_evidence("beef", "cow_milk") == "assumed"

    # Egg profile produces documented NO_KNOWN_CROSS message
    assert "chicken_egg" in xr.NO_KNOWN_CROSS
    res_egg = mdl.predict_severity({
        "known_allergens": {"chicken_egg": 2},
        "detected_allergen": "peanut",
        "age": 25,
    })
    assert res_egg["mode"] == "unrelated"
    assert res_egg["no_known_cross_note"] == "No well-established cross-reactions known for this allergen."

    # Evidence docs exist
    assert (ROOT / "docs" / "cross_reactivity_evidence.md").exists()


# ---------------------------------------------------------------------------
# A-M5: Weak link wording (0.05 <= link < 0.20)
# ---------------------------------------------------------------------------
def test_a_m5_weak_link_wording():
    r_pc = mdl.predict_severity({"known_allergens": {"peanut": 2}, "detected_allergen": "cashew", "age": 25})
    assert r_pc["mode"] == "unrelated"
    assert r_pc["weak_link_text"] == "Weak link (about 12%). Low, not zero. Ask your doctor."

    r_ps = mdl.predict_severity({"known_allergens": {"peanut": 2}, "detected_allergen": "soybean", "age": 25})
    assert r_ps["mode"] == "unrelated"
    assert r_ps["weak_link_text"] == "Weak link (about 5%). Low, not zero. Ask your doctor."

    r_mc1 = mdl.predict_severity({"known_allergens": {"cow_milk": 2}, "detected_allergen": "camel_milk", "age": 25})
    r_mc2 = mdl.predict_severity({"known_allergens": {"camel_milk": 2}, "detected_allergen": "cow_milk", "age": 25})
    assert r_mc1["mode"] == r_mc2["mode"] == "unrelated"
    assert r_mc1["weak_link_text"] == r_mc2["weak_link_text"] == "Weak link (about 6%). Low, not zero. Ask your doctor."


# ---------------------------------------------------------------------------
# A-M6: Relatedness audit script + policy doc + refined protein flags
# ---------------------------------------------------------------------------
def test_a_m6_relatedness_audit_and_policy():
    assert (ROOT / "docs" / "relatedness_policy.md").exists()
    summary = relatedness_audit.run_audit(write_csv=True)
    assert Path(summary["csv_path"]).exists()
    # After refining seed / legume / soybean stereotypes, unordered high-protein-low-link pairs dropped sharply from 222
    assert summary["high_protein_low_link_unordered"] < 150
    assert not any(
        a == "sesame_seed" and b == "chestnut"
        for a, b, _, _ in summary["zero_protein_cross_diff_group_ordered"]
    )
    # Seeds no longer clone tree_nut's exact 6-flag set
    assert set(kb.proteins_of("sunflower_seed")) != set(kb.proteins_of("cashew"))


# ---------------------------------------------------------------------------
# A-H12 & B-L17: Input validation, malformed known_allergens, no ghost drivers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_rating", [-1, "-1", 0, 99, 2.5, True, False, "high", None, float("nan"), "1e2"])
def test_a_h12_invalid_ratings_treated_as_unknown(bad_rating):
    res = mdl.predict_severity({
        "known_allergens": {"peanut": bad_rating},
        "detected_allergen": "peanut",
        "age": 30,
    })
    assert "error" not in res
    assert res["rating"] is None
    if bad_rating is not None and not (isinstance(bad_rating, float) and np.isnan(bad_rating)):
        assert any("invalid" in w.lower() for w in res["warnings"])


def test_a_h12_age_sex_eczema_hidden_and_malformed_known():
    # Age 999 -> ignored with warning, no "Age 999" driver
    r_age = mdl.predict_severity({"known_allergens": {"peanut": 2}, "detected_allergen": "peanut", "age": 999})
    assert not any("999" in d["label"] for d in r_age["drivers"])
    assert any("age" in w.lower() for w in r_age["warnings"])

    # Sex "Male" case-insensitive -> 1.0 (not missing)
    clean_q, _ = iv.sanitize_profile({"sex": "Male", "known_allergens": {"peanut": 2}})
    assert clean_q["sex"] == 1.0
    clean_f, _ = iv.sanitize_profile({"sex": "Female", "known_allergens": {"peanut": 2}})
    assert clean_f["sex"] == 0.0

    # Eczema=99 -> NaN + warning, not atopic_burden=99
    clean_e, w_e = iv.sanitize_profile({"eczema_flag": 99, "known_allergens": {}})
    assert np.isnan(clean_e["eczema_flag"])
    assert any("eczema" in w.lower() for w in w_e)

    # is_hidden="false" string -> False (not truthy!)
    r_h_false = mdl.predict_severity({"known_allergens": {"peanut": 2}, "detected_allergen": "peanut", "is_hidden_allergen": "false"})
    r_h_bool = mdl.predict_severity({"known_allergens": {"peanut": 2}, "detected_allergen": "peanut", "is_hidden_allergen": False})
    assert r_h_false["probabilities"] == r_h_bool["probabilities"]

    # List coerced cleanly; unsupported type raises ValueError (never AttributeError)
    r_list = mdl.predict_severity({"known_allergens": ["peanut"], "detected_allergen": "peanut"})
    assert r_list["mode"] == "profile" and r_list["rating"] is None
    with pytest.raises(ValueError):
        mdl.predict_severity({"known_allergens": 12345, "detected_allergen": "peanut"})


def test_b_l17_no_ghost_atopic_burden_driver_when_flags_missing():
    res = mdl.predict_severity({
        "known_allergens": {"peanut": 2},
        "detected_allergen": "peanut",
        "age": None,
        "sex": None,
        "asthma_flag": None,
        "eczema_flag": None,
        "family_history_flag": None,
    })
    labels = [d["label"] for d in res["drivers"]]
    assert "Overall atopic burden" not in labels
    assert "Sex" not in labels


# ---------------------------------------------------------------------------
# A-M10: Rating guard for cross-reactive targets + CleanStats consistency
# ---------------------------------------------------------------------------
def test_a_m10_apply_rating_guard_probes():
    a1 = mdl.predict_severity({"known_allergens": {"almond": 1}, "detected_allergen": "cashew", "age": 30, "sex": 0, "asthma_flag": 0})
    assert a1["mode"] == "cross"
    assert a1["expected_level"] <= 1.85
    assert a1["severe_risk"] <= 0.25
    assert any("Capped by your own rating of Almond (1)" in d["label"] for d in a1["drivers"])

    a3 = mdl.predict_severity({"known_allergens": {"almond": 3}, "detected_allergen": "cashew", "age": 30, "sex": 0, "asthma_flag": 0})
    assert not any("Capped by your own rating" in d["label"] for d in a3["drivers"])
    assert a3["expected_level"] > a1["expected_level"] + 0.4

    # Two rated linked allergens (1 and 3) -> cap uses highest (3 -> not capped)
    a13 = mdl.predict_severity({"known_allergens": {"almond": 1, "hazelnut": 3}, "detected_allergen": "cashew", "age": 30, "sex": 0, "asthma_flag": 0})
    assert not any("Capped by your own rating" in d["label"] for d in a13["drivers"])


def test_a_m10_clean_stats_matches_output_frame():
    raw = pd.DataFrame([
        {"record_id": "R1", "person_id": "P1", "source": "s1", "age": 20, "sex": "M",
         "has_asthma": "No asthma", "has_eczema": "0", "family_history_allergy": "0",
         "profile": "peanut:2", "detected_allergen": "peanut", "is_hidden_allergen_flag": "0",
         "reacted": "1", "severity": 2},
        # Contradiction row (in_profile + reacted=0) dropped AFTER asthma cleaning
        {"record_id": "R2", "person_id": "P2", "source": "s1", "age": 25, "sex": "F",
         "has_asthma": "Severe", "has_eczema": "1", "family_history_allergy": "1",
         "profile": "peanut:3", "detected_allergen": "peanut", "is_hidden_allergen_flag": "0",
         "reacted": "0", "severity": np.nan},
        # Blank rating row (kept as unknown, not 0)
        {"record_id": "R3", "person_id": "P3", "source": "s1", "age": 30, "sex": "F",
         "has_asthma": "", "has_eczema": "0", "family_history_allergy": "0",
         "profile": "almond:", "detected_allergen": "cashew", "is_hidden_allergen_flag": "0",
         "reacted": "1", "severity": 1},
    ])
    clean, rep = pl.clean_raw(raw)
    assert rep["rows_out"] == len(clean) == 2
    assert rep["profile_target_contradictions_dropped"] == 1
    assert rep["asthma_level_counts"]["0"] == int((clean["has_asthma"] == 0.0).sum()) == 1
    assert rep["asthma_level_counts"]["3"] == int((clean["has_asthma"] == 3.0).sum()) == 0
    assert rep["asthma_level_counts"]["missing"] == int(clean["has_asthma"].isna().sum()) == 1
    assert rep["missing_after_cleaning"]["has_asthma"] == rep["asthma_level_counts"]["missing"]
    assert rep["blank_profile_ratings"] == 1


# ---------------------------------------------------------------------------
# A-L6: Rounding sums to 100%, general mode severe_flag=False, unknown & dupes, W doc
# ---------------------------------------------------------------------------
def test_a_l6_rounding_general_unknown_duplicates_and_docstring():
    rng = np.random.default_rng(12345)
    for _ in range(500):
        raw_p = rng.dirichlet([1.0, 1.0, 1.0])
        rp = mdl.round_probabilities(raw_p, decimals=3)
        assert abs(sum(rp) - 1.0) < 1e-9
        pcts = mdl.round_percentages_100(raw_p)
        assert sum(pcts) == 100

    # General mode never sets severe_flag=True
    for allergen in ("peanut", "cashew", "shrimp", "cow_milk"):
        res_gen = mdl.predict_severity({"known_allergens": {}, "detected_allergen": allergen, "age": 30})
        assert res_gen["mode"] == "general"
        assert res_gen["severe_flag"] is False

    # Unknown profile allergen produces clear warning
    res_unk = mdl.predict_severity({"known_allergens": {"dragonfruit_xyz": 2}, "detected_allergen": "peanut"})
    assert "dragonfruit_xyz" in res_unk["unknown_profile_allergens"]
    assert any("We don't have dragonfruit_xyz in our allergen list" in w for w in res_unk["warnings"])

    # Duplicate canonical spellings merge taking higher rating + note
    res_dup = mdl.predict_severity({"known_allergens": {"peanuts": 1, "groundnut": 3}, "detected_allergen": "peanut"})
    assert res_dup["rating"] == 3
    assert len(res_dup["duplicate_profile_notes"]) == 1

    # W-matrix diagonal is 0 and documented in module docstring
    W = xr.W_matrix()
    assert np.all(np.diag(W) == 0.0)
    assert "diagonal" in (xr.__doc__ or "").lower()


# ---------------------------------------------------------------------------
# B-L16: clean_raw on empty and all-invalid DataFrames
# ---------------------------------------------------------------------------
def test_b_l16_clean_raw_empty_and_all_invalid():
    cols = [
        "record_id", "person_id", "source", "age", "sex", "has_asthma", "has_eczema",
        "family_history_allergy", "profile", "detected_allergen", "is_hidden_allergen_flag",
        "reacted", "severity",
    ]
    empty_df = pd.DataFrame(columns=cols)
    out_empty, rep_empty = pl.clean_raw(empty_df)
    assert len(out_empty) == 0
    assert rep_empty["rows_out"] == 0

    all_invalid = pd.DataFrame([
        {c: None for c in cols} | {"detected_allergen": "not_a_real_allergen_xyz", "reacted": "1", "severity": 2},
        {c: None for c in cols} | {"detected_allergen": "peanut", "reacted": "1", "severity": 99},
    ])
    out_inv, rep_inv = pl.clean_raw(all_invalid)
    assert len(out_inv) == 0
    assert rep_inv["rows_out"] == 0


# ---------------------------------------------------------------------------
# C-C1: Literal "None" preserved in raw CSV loading
# ---------------------------------------------------------------------------
def test_c_c1_raw_csv_literal_none_preserved(tmp_path):
    csv_path = tmp_path / "raw_asthma.csv"
    csv_path.write_text(
        "record_id,person_id,source,age,sex,has_asthma,has_eczema,family_history_allergy,"
        "profile,detected_allergen,is_hidden_allergen_flag,reacted,severity\n"
        "R1,P1,s1,25,M,None,0,0,peanut:2,peanut,0,1,2\n"
        "R2,P2,s1,30,F,,0,0,peanut:2,peanut,0,1,2\n"
        "R3,P3,s1,35,M,yes,0,0,peanut:2,peanut,0,1,2\n",
        encoding="utf-8",
    )
    raw = pl.read_raw_csv(csv_path)
    clean, rep = pl.clean_raw(raw)
    assert clean.loc[0, "has_asthma"] == 0.0
    assert pd.isna(clean.loc[1, "has_asthma"])
    assert pd.isna(clean.loc[2, "has_asthma"])
    assert rep["legacy_asthma_answers_set_missing"] == 1


# ---------------------------------------------------------------------------
# C-H1: Unified decide_severity across model.py and train_model.py
# ---------------------------------------------------------------------------
def test_c_h1_unified_decide_severity():
    p_mid = np.array([0.29, 0.31, 0.40])
    assert mdl.decide_severity(p_mid, 0.435) == 1  # Level 2 (index 1), NOT Level 3
    assert int(tm.decide(p_mid[None, :], 0.435)[0]) == 1

    p_high = np.array([0.25, 0.30, 0.45])
    assert mdl.decide_severity(p_high, 0.435) == 2  # Level 3 (index 2)
    assert int(tm.decide(p_high[None, :], 0.435)[0]) == 2


# ---------------------------------------------------------------------------
# C-M6: Person consistency in synthetic generator (N_UNIQUE=500 in temp dir)
# ---------------------------------------------------------------------------
def test_c_m6_generator_person_consistency():
    rng = np.random.default_rng(20261004)
    df = gd.build_tables(rng, n_unique=500, min_rows_per_allergen=0)
    raw = gd.make_raw(df, rng, n_dup=0, seed=20261004)

    # 0 literal "None" strings in has_asthma (C-C1)
    assert not any(str(v) == "None" for v in raw["has_asthma"] if v is not None and not pd.isna(v))

    # 0 multi-age persons (incl. infants!)
    age_nunique = raw.groupby("person_id")["age"].nunique(dropna=True)
    assert int((age_nunique > 1).sum()) == 0

    # 0 mixed-NaN persons across demographic columns
    for col in ("age", "sex", "has_asthma", "has_eczema", "family_history_allergy"):
        na_flags = raw[col].isna()
        mixed = na_flags.groupby(raw["person_id"]).nunique()
        assert int((mixed > 1).sum()) == 0, f"Mixed NaN/present found for person_id in {col}"


# ---------------------------------------------------------------------------
# C-M7: Empty sev_lgb guard + ensemble TreeSHAP
# ---------------------------------------------------------------------------
def test_c_m7_empty_sev_lgb_no_crash():
    art, _sev_lgb, sev_xgb, sev_cat, react_lgb, react_xgb, react_cat = mdl._load()
    with patch.object(mdl, "_load", return_value=(art, [], sev_xgb, sev_cat, react_lgb, react_xgb, react_cat)):
        res = mdl.predict_severity({
            "known_allergens": {"peanut": 2},
            "detected_allergen": "peanut",
            "age": 30,
            "sex": 0,
            "asthma_flag": 1,
        })
    assert "error" not in res
    assert res["severity_score"] in (1, 2, 3)
    assert isinstance(res["drivers"], list) and len(res["drivers"]) > 0


# ---------------------------------------------------------------------------
# C-L7: Duplicate canonical profile merge keeps higher rating & non-blank over blank
# ---------------------------------------------------------------------------
def test_c_l7_duplicate_canonical_profile_merge():
    assert pl._clean_profile("peanut: ; peanut:3") == "peanut:3"
    assert pl._clean_profile("peanut:3 ; peanut:") == "peanut:3"
    assert pl._clean_profile("peanuts:2; groundnut:3") == "peanut:3"
    assert pl._clean_profile("groundnut:3; peanuts:1") == "peanut:3"
