"""
Phase 12 regression tests: Docs, claims, benchmarks, reports, and data hygiene.
Closes: A-M11, A-L8, B-H8, B-H9, B-M1, B-M22, B-M23, B-L4, C-L10.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reporting import (
    get_latest_run,
    load_run_bundle,
    metrics_as_nested_dict,
    render_bengali_review_sheet,
    render_spelling_benchmark,
    render_translation_benchmark,
    start_run,
)
from spelling_corrector import SpellingConfig
from tools import build_spelling_dicts, count_claims, gen_spelling_doc


# ---------------------------------------------------------------------------
# A-M11: README numbers agree with live docs/CLAIMS.md / docs/claims.json
# ---------------------------------------------------------------------------
def test_a_m11_readme_matches_generated_claims():
    live = count_claims.collect_claims()
    saved = json.loads((ROOT / "docs" / "claims.json").read_text(encoding="utf-8"))
    assert live["languages_count"] == saved["languages_count"] == 19
    assert live["canonical_allergens_total"] == saved["canonical_allergens_total"]
    assert live["additives_total"] == saved["additives_total"]
    assert live["glossary_total_records"] == saved["glossary_total_records"]
    assert live["protected_words_count"] == saved["protected_words_count"]

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Languages-19%20Supported" in readme
    assert "18 languages" not in readme.lower()
    assert "18 phase 1 languages" not in readme.lower()
    assert f"{live['additives_total']} additive classes" in readme
    assert f"{live['protected_words_count']:,}" in readme
    assert f"{live['glossary_total_records']:,}" in readme
    assert f"{live['glossary_allergen_coverage_count']} of {live['canonical_allergens_total']}" in readme
    assert f"{live['group_aliases_count']} group aliases" in readme
    assert "146 Passed (100%)" not in readme

    # Every language's real glossary record count appears in README table
    for lang, st_d in live["glossary_per_language"].items():
        assert f"`{lang}`" in readme
        assert f"{st_d['total']:,}" in readme

    # spelling_vocab.json metadata canonical_allergen_count matches real KB count
    sv = json.loads((ROOT / "data" / "spelling" / "spelling_vocab.json").read_text(encoding="utf-8"))
    if "metadata" in sv:
        assert sv["metadata"]["canonical_allergen_count"] == live["canonical_allergens_total"]


# ---------------------------------------------------------------------------
# A-L8: .txt <-> spelling_vocab.json sync, data/README.md, glossary hygiene
# ---------------------------------------------------------------------------
def test_a_l8_spelling_dicts_in_sync_data_readme_and_glossary_hygiene():
    ok, diffs = build_spelling_dicts.check_sync()
    assert ok, f"Spelling dictionary drift: {diffs}"

    data_readme = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    for role in ("`runtime`", "`build-time`", "`reference-only`"):
        assert role in data_readme
    assert "openfoodfacts_ingredients.json" in data_readme

    # Glossary hygiene: zero conflicts and zero allergen ∩ harmless overlaps per language
    recs = json.loads((ROOT / "data" / "translation" / "multilingual_glossary.json").read_text(encoding="utf-8"))
    by_lang_term = defaultdict(set)
    for r in recs:
        by_lang_term[(r["language"], r["normalized"])].add(r["canonical_key"])
    allergen_harmless_overlaps = [
        k for k, v in by_lang_term.items()
        if "ingredient_not_allergen" in v and len(v) > 1
    ]
    assert not allergen_harmless_overlaps, f"Allergen/harmless overlaps: {allergen_harmless_overlaps[:5]}"


# ---------------------------------------------------------------------------
# B-H8 & B-M1: Computed PASS/FAIL spelling benchmark, precision, run-together, scanned
# ---------------------------------------------------------------------------
def test_b_h8_and_b_m1_spelling_benchmark_computed_status_and_metrics(tmp_path):
    latest = get_latest_run("spelling_benchmark")
    assert latest is not None, "Missing spelling_benchmark run in SQLite reporting store"
    bundle = load_run_bundle(latest["run_id"])
    nested = metrics_as_nested_dict(bundle["metrics"])

    e2e_rows = {(r["variant_key"], r["rate_key"]): r for r in bundle["spelling_benchmark_e2e"]}
    split_rows = {(r["variant_key"], r["split_key"]): r for r in bundle["spelling_benchmark_splits"]}

    assert "precision" in nested["spelling_benchmark_e2e_clean"]["variant_b_layered"]
    assert ("variant_b_layered", "typo_rate_1") in e2e_rows
    assert ("variant_b_layered", "typo_rate_2") in e2e_rows
    assert "precision" in e2e_rows[("variant_b_layered", "typo_rate_1")]
    assert "precision" in e2e_rows[("variant_b_layered", "typo_rate_2")]
    assert int(nested["spelling_benchmark_run_together"]["variant_b_layered"]["total"]) == 12
    assert int(split_rows[("variant_b_layered", "scanned_metrics")]["total"]) == 17
    assert "prompted_true_positives" in nested["spelling_benchmark_e2e_prompts"]["variant_b_layered:typo_rate_1"]

    md = render_spelling_benchmark(run_id=latest["run_id"])
    assert "Acceptable under cost rule" not in md
    assert "Run-Together / Split" in md
    assert "Scanned OCR Tokens" in md

    # Fake failing run in an isolated temp SQLite DB MUST render FAIL (never hardcoded PASS)
    fake_db = tmp_path / "fake_reports.sqlite3"
    with start_run("spelling_benchmark", "tests/test_docs_claims.py", db_path=fake_db) as r:
        r.write_spelling_benchmark({
            "metadata": {"version": "test"},
            "variant_a_baseline": {
                "held_out_misspellings": {"total": 10, "corrected": 5, "possible": 0, "silent_misses": 5, "accuracy": 0.5, "coverage": 0.5, "silent_miss_rate": 0.5},
                "negative_set": {"total": 20, "harmful_corrections": 1, "harmful_rate": 0.05},
                "e2e_rate_1": {"true_positives": 8, "false_positives": 1, "ground_truth_total": 10, "recall": 0.8, "precision": 0.88, "f1": 0.84},
            },
            "variant_b_layered": {
                "held_out_misspellings": {"total": 10, "corrected": 8, "possible": 0, "silent_misses": 2, "accuracy": 0.8, "coverage": 0.8, "silent_miss_rate": 0.2},
                "negative_set": {"total": 20, "harmful_corrections": 1, "harmful_rate": 0.05},
                "e2e_rate_1": {"true_positives": 5, "false_positives": 0, "ground_truth_total": 10, "recall": 0.5, "precision": 1.0, "f1": 0.67},
                "speed": {
                    "typical_label_words": 20,
                    "typical_label_ms": 1.0,
                    "long_label_words": 400,
                    "long_label_ms": 10.0,
                    "target_typical_ms": "< 50 ms",
                    "target_met": True,
                },
            },
        })
    fake_md = render_spelling_benchmark(db_path=fake_db)
    assert "**FAIL**" in fake_md
    assert "Target Exceeded" not in fake_md


# ---------------------------------------------------------------------------
# B-H9: 19-language translation benchmark (>=8/lang), honest Route B, image safety, bn sheet
# ---------------------------------------------------------------------------
def test_b_h9_translation_benchmark_19_langs_image_safety_and_bn_sheet():
    latest = get_latest_run("translation_benchmark")
    assert latest is not None, "Missing translation_benchmark run in SQLite reporting store"
    bundle = load_run_bundle(latest["run_id"])
    nested = metrics_as_nested_dict(bundle["metrics"])

    summary = nested["translation_benchmark"]["summary"]
    assert int(summary["languages_tested"]) == 19
    assert int(summary["total_test_cases"]) >= 19 * 8

    lang_rows = {r["language_code"]: r for r in bundle["translation_language_results"]}
    lang_detail = nested["translation_language_detail"]
    assert len(lang_rows) == 19
    assert len(lang_detail) == 19
    for lang, d in lang_detail.items():
        assert int(lang_rows[lang]["test_labels"]) >= 8, f"{lang} has only {lang_rows[lang]['test_labels']} labels"
        assert d["status"] in ("PASS", "FAIL")

    img_safety = nested["translation_image_safety"]["summary"]
    assert int(img_safety["total_image_cases"]) >= 5
    assert float(img_safety["leakage_pct"]) == 0.0
    assert "n/a — shares glossary" in str(summary["route_b_mode"])

    # Rendered translation benchmark report uses honest Route B wording
    trans_md = render_translation_benchmark(run_id=latest["run_id"])
    assert "n/a — shares glossary" in trans_md

    # Bengali review sheet matches live glossary count
    bn_md = render_bengali_review_sheet()
    bn_info = nested["translation_bengali_review_sheet"]["summary"]
    bn_run = get_latest_run("glossary_coverage_review")
    assert bn_run is not None
    bn_bundle = load_run_bundle(bn_run["run_id"])
    bn_cov = next(r for r in bn_bundle["glossary_language_coverage"] if r["language_code"] == "bn")
    assert int(bn_cov["total_terms"]) == int(bn_info["total_bn_records"])
    assert f"**Allergen Entries**: {int(bn_info['allergen_rows_in_sheet'])}" in bn_md
    assert len(bn_bundle["glossary_review_items"]) == int(bn_info["allergen_rows_in_sheet"])

    # No unimplemented NLLB / Argos engine claims in docs/translation.md or report
    trans_doc = (ROOT / "docs" / "translation.md").read_text(encoding="utf-8")
    assert "Argos Translate" not in trans_doc
    assert "NLLB-200" not in trans_doc


# ---------------------------------------------------------------------------
# B-M22: docs/spelling.md generated directly from SpellingConfig with zero drift
# ---------------------------------------------------------------------------
def test_b_m22_spelling_doc_matches_config_zero_drift():
    cfg = SpellingConfig()
    doc = (ROOT / "docs" / "spelling.md").read_text(encoding="utf-8")
    assert doc == gen_spelling_doc.render_spelling_doc()
    assert f"`{cfg.confident_threshold_typed}`" in doc
    assert f"`{cfg.confident_threshold_scanned}`" in doc
    assert f"`{cfg.margin_threshold_typed}`" in doc
    assert f"`{cfg.cost_adjacent_key}`" in doc
    assert f"`{cfg.cost_base_edit}`" in doc
    assert "auto_apply" not in doc
    assert "04_spelling_correction.md" not in doc
    assert "04_spelling_correction.md" not in (ROOT / "src" / "spelling_corrector.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# B-M23: Pre-v3 baseline report archived with historical banner; no leaked prompt
# ---------------------------------------------------------------------------
def test_b_m23_stale_reports_archived():
    assert not (ROOT / "reports" / "baseline_report.txt").exists()
    arch = ROOT / "reports" / "archive" / "baseline_report.txt"
    assert arch.exists()
    assert "Historical (pre-v3)" in arch.read_text(encoding="utf-8")
    assert not (ROOT / "docs" / "photo_improve.md").exists()


# ---------------------------------------------------------------------------
# B-L4: README contains no false claims (undo toggle, editable foreign text)
# ---------------------------------------------------------------------------
def test_b_l4_readme_no_false_ui_claims():
    readme_low = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "instant undo toggle" not in readme_low
    assert "editable original foreign text" not in readme_low
    assert "translated text editor" not in readme_low


# ---------------------------------------------------------------------------
# C-L10: docs/asthma_specification.md matches training/generate_dataset.py constants
# ---------------------------------------------------------------------------
def test_c_l10_asthma_spec_matches_generator_constants():
    spec = (ROOT / "docs" / "asthma_specification.md").read_text(encoding="utf-8")
    gen = (ROOT / "training" / "generate_dataset.py").read_text(encoding="utf-8")
    for expected_val in ("+0.07", "+0.16", "+0.32", "0.035", "0.12", "+0.05", "+0.10", "+0.18", "1.08", "0.92"):
        assert expected_val in spec, f"Missing reconciled generator constant {expected_val!r} in docs/asthma_specification.md"
    for stale_val in ("+0.18` `[ASSUMED calibrated]`", "+0.42` `[ASSUMED calibrated]`", "+0.75` `[ASSUMED calibrated]`", "1.12x", "1.15x"):
        assert stale_val not in spec, f"Stale constant {stale_val!r} still in docs/asthma_specification.md"
    assert "[0.0, 0.07, 0.16, 0.32]" in gen
    assert "[0.0, 0.035, 0.07, 0.12]" in gen
    assert "[0.0, 0.05, 0.10, 0.18]" in gen
