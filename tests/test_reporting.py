"""Tests for the SQLite reporting store, migrations, atomicity, rendering, CLI, and importer."""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reporting import (
    REPORT_DB_ENV_VAR,
    check_db,
    fingerprint_payload,
    get_connection,
    get_latest_cleaning_legacy_count,
    get_latest_run,
    init_db,
    list_runs,
    load_run_bundle,
    render_report,
    start_run,
)
from tools import import_legacy_reports


@pytest.fixture
def temp_report_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "reports.sqlite3"
    monkeypatch.setenv(REPORT_DB_ENV_VAR, str(db_path))
    monkeypatch.setenv("ALLERSCAN_USER_DB", str(tmp_path / "users_should_not_exist.sqlite3"))
    return db_path


def test_schema_init_idempotent_and_pragmas(temp_report_db: Path):
    p1 = init_db()
    p2 = init_db()
    assert p1 == p2 == temp_report_db.resolve()
    chk = check_db()
    assert chk["ok"] is True
    assert chk["schema_version"] == 1
    assert chk["foreign_keys_enabled"] is True
    assert chk["journal_mode"].lower() == "wal"
    assert chk["busy_timeout_ms"] == 5000
    assert chk["integrity_check"] == ["ok"]
    assert chk["foreign_key_violations"] == []
    assert chk["pending_migrations"] == []

    # Account DB must never be touched by reporting init/check
    assert not Path(os.environ["ALLERSCAN_USER_DB"]).exists()


def test_atomicity_rollback_on_exception(temp_report_db: Path):
    with pytest.raises(RuntimeError, match="boom"):
        with start_run("asthma_validation", "tools/validate_asthma_data.py") as run:
            run.add_check("check_1", "First check", "PASS", {"status": "PASS"}, check_number=1)
            run.add_metric("s", "sub", "k", value_num=1.0, unit="count")
            raise RuntimeError("boom")

    conn = get_connection()
    try:
        assert conn.execute("SELECT COUNT(*) FROM report_runs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM report_checks").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM report_metrics").fetchone()[0] == 0
    finally:
        conn.close()


def test_append_only_history_and_isolation(temp_report_db: Path):
    with start_run("dataset_card", "training/generate_dataset.py", generated_at="2026-01-01T00:00:00Z") as r1:
        r1.add_metric("dataset_card", "summary", "raw_rows", value_num=100.0, unit="count")
        id1 = r1.run_id
    with start_run("dataset_card", "training/generate_dataset.py", generated_at="2026-01-02T00:00:00Z") as r2:
        r2.add_metric("dataset_card", "summary", "raw_rows", value_num=200.0, unit="count")
        id2 = r2.run_id

    runs = list_runs(report_type="dataset_card")
    assert [r["run_id"] for r in runs] == [id2, id1]
    assert get_latest_run("dataset_card")["run_id"] == id2
    assert "100" in render_report("dataset_card", run_id=id1)
    assert "200" in render_report("dataset_card", run_id=id2)


def test_round_trip_and_render_all_ten_report_types(temp_report_db: Path, tmp_path: Path):
    # 1. asthma_validation
    with start_run("asthma_validation", "tools/validate_asthma_data.py") as r:
        for i in range(1, 10):
            r.add_check(f"check_{i}_sample", f"{i}. Sample check", "PASS", {"status": "PASS", "val": i}, check_number=i)
    assert "9/9 checks passed" in render_report("asthma_validation")

    # 2. data_cleaning
    with start_run("data_cleaning", "training/train_model.py") as r:
        r.write_data_cleaning_report(
            {
                "rows_in": 1000,
                "exact_duplicates_dropped": 5,
                "allergen_names_changed": 10,
                "unknown_allergen_dropped": 2,
                "unreadable_reacted_dropped": 0,
                "invalid_severity_dropped": 1,
                "legacy_asthma_answers_set_missing": 42,
                "impossible_age_set_missing": 3,
                "profile_target_contradictions_dropped": 0,
                "same_person_question_dropped": 4,
                "protein_flag_cells_repaired": 12,
                "rows_out": 988,
                "persons": 500,
                "asthma_level_counts": {"0": 350, "1": 100, "2": 40, "3": 10},
                "missing_after_cleaning": {"age": 5, "sex": 2, "has_asthma": 4, "has_eczema": 1, "family_history_allergy": 3},
            },
            loaded_precleaned=False,
            source_path="data/raw.csv",
        )
        cleaning_id = r.run_id
    assert get_latest_cleaning_legacy_count() == 42
    assert "988" in render_report("data_cleaning")

    # 3. model_training + artifact registration + parent lineage
    fake_png = tmp_path / "confusion_matrix.png"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    with start_run("model_training", "training/train_model.py", parent_run_id=cleaning_id) as r:
        r.write_model_training({
            "folds_chosen": 5,
            "ensemble_blend": {"lgb": 0.35, "cat": 0.35, "xgb": 0.30},
            "severe_threshold": 0.45,
            "severity_oof": {"n": 100, "accuracy": 0.89, "within_one": 0.99, "macro_f1": 0.88, "qwk": 0.91, "logloss": 0.30, "mean_abs_err": 0.11, "severe_auc": 0.97, "severe_recall": 0.88, "severe_precision": 0.89},
            "severity_test_plain": {"n": 50, "accuracy": 0.90, "within_one": 1.0, "macro_f1": 0.89, "qwk": 0.92, "logloss": 0.28, "mean_abs_err": 0.10, "severe_auc": 0.98, "severe_recall": 0.87, "severe_precision": 0.90},
            "severity_test_rule": {"n": 50, "accuracy": 0.90, "within_one": 1.0, "macro_f1": 0.89, "qwk": 0.92, "logloss": 0.28, "mean_abs_err": 0.10, "severe_auc": 0.98, "severe_recall": 0.89, "severe_precision": 0.89},
            "reactivity_test": {"n": 40, "auc": 0.91, "avg_precision": 0.83, "logloss": 0.35, "brier": 0.11, "base_rate": 0.32, "baseline_logloss": 0.62, "ece": 0.02},
            "probes_passed": "13/15",
            "leave_one_source_out": [{"index": "us_child_survey", "n": 20, "accuracy": 0.88, "within_one": 0.99, "qwk": 0.88, "logloss": 0.31, "severe_auc": 0.97, "severe_recall": 0.91}],
            "minutes": 1.25,
        })
        r.register_artifact("confusion_matrix", fake_png, mime_type="image/png", metadata={"dpi": 140})
        mt_id = r.run_id
    mt_bundle = load_run_bundle(mt_id)
    assert mt_bundle["run"]["parent_run_id"] == cleaning_id
    assert len(mt_bundle["artifacts"]) == 1
    assert "us_child_survey" in render_report("model_training")

    # 4. dataset_card
    with start_run("dataset_card", "training/generate_dataset.py") as r:
        r.add_metric("dataset_card", "summary", "raw_rows", value_num=50000.0, unit="count")
        r.add_metric("dataset_card", "summary", "exact_duplicates", value_num=200.0, unit="count")
        r.add_metric("dataset_card", "severity_mix", "1.0", value_num=0.35, unit="ratio")
        r.add_metric("dataset_card", "asthma_levels", "0", value_num=0.70, unit="ratio")
    assert "50,000 raw (200 exact duplicates inside)" in render_report("dataset_card")

    # 5. glossary_coverage_review
    with start_run("glossary_coverage_review", "tools/build_multilingual_glossary.py", metadata={"display_date": "2026-12-21"}) as r:
        r.add_metric("glossary_build", "summary", "total_records", value_num=200.0, unit="count")
        r.write_glossary_coverage_rows([{
            "language_code": "bn", "total_terms": 100, "allergen_terms": 60,
            "harmless_food_terms": 40, "native_reviewed_terms": 50, "share_reviewed_pct": 50.0,
            "sources_and_licences": "Native Curated + OFF (ODbL v1.0)",
        }])
        r.write_glossary_review_items([{
            "ordinal": 1, "term": "দুধ", "canonical_key": "cow_milk",
            "english_food_name": "Cow Milk", "review_status": "Verified (Starter)",
            "notes": "Native culinary term",
        }])
    g_md = render_report("glossary_coverage_review")
    assert "Bengali Allergen Glossary" in g_md and "দুধ" in g_md

    # 6. spelling_confusable_pairs
    with start_run("spelling_confusable_pairs", "tools/build_protected_list.py") as r:
        r.add_metric("spelling_confusable_pairs", "summary", "protected_word_count", value_num=10902.0, unit="count")
        r.write_spelling_confusable_pairs([
            {"section": "spec_highlight", "ordinal": 1, "allergen_word": "pear", "confusable_word": "pearl", "edit_distance": 1, "protection_status": "PROTECTED", "note": "Pear / Pearl"},
            {"section": "automated_sample", "ordinal": 1, "allergen_word": "bean", "confusable_word": "been", "edit_distance": 1, "category": "Allergen-English"},
        ])
    assert "10,902" in render_report("spelling_confusable_pairs")

    # 7. spelling_baseline_reproduction
    with start_run("spelling_baseline_reproduction", "tools/reproduce_section2.py") as r:
        r.write_spelling_baseline_cases([{
            "ordinal": 1, "category": "Odd punctuation", "input_text": "MILK;SOY",
            "intended_allergens": ["cow_milk", "soybean"], "parser_found": ["cow_milk", "soybean"],
            "healed_text": "MILK,SOY", "parser_on_healed": ["cow_milk", "soybean"], "diagnosis": "OK",
        }])
    assert "MILK;SOY" in render_report("spelling_baseline_reproduction")

    # 8. spelling_benchmark (also verifies computed FAIL status!)
    with start_run("spelling_benchmark", "tools/spelling_benchmark.py") as r:
        r.write_spelling_benchmark({
            "metadata": {"version": "1.0.0", "total_hand_curated": 10, "held_out_ratio": 0.2},
            "cost_weights": {"silent_miss": 10.0, "harmful": 10.0, "false_possible": 1.0},
            "variant_a_baseline": {
                "held_out_misspellings": {"total": 10, "corrected": 5, "possible": 0, "silent_misses": 5, "accuracy": 0.5, "coverage": 0.5, "silent_miss_rate": 0.5},
                "negative_set": {"total": 20, "harmful_corrections": 1, "harmful_rate": 0.05, "examples": [["pearl", "pear"]]},
                "e2e_rate_1": {"true_positives": 8, "false_positives": 1, "ground_truth_total": 10, "recall": 0.8, "precision": 0.88, "f1": 0.84},
                "cost_score_held_out": 60.0,
            },
            "variant_b_layered": {
                "held_out_misspellings": {"total": 10, "corrected": 8, "possible": 1, "silent_misses": 1, "accuracy": 0.8, "coverage": 0.9, "silent_miss_rate": 0.1},
                "scanned_metrics": {"total": 5, "corrected": 5, "possible": 0, "silent_misses": 0, "accuracy": 1.0, "coverage": 1.0},
                "negative_set": {"total": 20, "harmful_corrections": 0, "harmful_rate": 0.0, "examples": []},
                "e2e_rate_1": {"true_positives": 9, "false_positives": 0, "ground_truth_total": 10, "recall": 0.9, "precision": 1.0, "f1": 0.95},
                "speed": {"typical_label_words": 20, "typical_label_ms": 1.5, "long_label_words": 400, "long_label_ms": 12.0, "target_typical_ms": "< 50 ms", "target_met": True},
                "cost_score_held_out": 11.0,
            },
        })
    sb_md = render_report("spelling_benchmark")
    assert "**FAIL**" in sb_md  # silent_miss_rate 10% > 3%

    # 9. translation_benchmark
    with start_run("translation_benchmark", "tools/translation_benchmark.py") as r:
        r.write_translation_benchmark(
            {
                "total_test_cases": 8, "total_expected_allergens": 20,
                "overall_route_a_recall_pct": 95.0, "overall_fused_recall_pct": 100.0,
                "overall_fused_precision_pct": 100.0, "avg_latency_ms": 8.2,
                "safety_tests_passed": 1, "safety_tests_total": 1,
                "per_language_results": {"bn": {"test_labels": 8, "expected": 20, "route_a_hits": 19, "route_b_hits": 0, "fused_hits": 20}},
            },
            safety_rows=[{
                "case_order": 1, "language_code": "bn", "input_text": "দুধ ছাড়া",
                "reason": "negation", "passed": True, "expected_state": None,
                "actual_state": "verified", "safe_verdict_allowed_expected": None,
                "safe_verdict_allowed_actual": True, "must_not_contain": ["cow_milk"],
                "found_allergens": [],
            }],
        )
    assert "Bengali Recall" in render_report("translation_benchmark")

    # 10. scan_benchmark
    with start_run("scan_benchmark", "tools/scan_benchmark.py") as r:
        r.write_scan_benchmark(
            [{"label": "default", "photos": 1, "read_ok": 1, "precision": 1.0, "recall": 1.0, "recall_incl_uncertain": 1.0, "missed_allergens": 0, "photos_with_a_miss": 0, "mean_word_f1": 0.97, "mean_seconds": 0.5}],
            [{"label": "default", "photo": "a.jpg", "ok": 1, "expected": 2, "tp": 2, "fp": 0, "fn": 0, "fn_after_uncertain": 0, "missed": "", "false_alarms": "", "word_f1": 0.97, "rotation": "0", "skew": "0.0", "seconds": 0.5}],
        )
    assert "a.jpg" in render_report("scan_benchmark")


def test_cli_commands_and_no_default_output_files(temp_report_db: Path, tmp_path: Path):
    env = dict(os.environ, ALLERSCAN_REPORT_DB=str(temp_report_db))
    subprocess.run([sys.executable, "tools/report_cli.py", "init"], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, "tools/report_cli.py", "check"], cwd=ROOT, env=env, check=True)
    # Run reproduce_section2 without --out -> must NOT create reports/spelling_before_table.md
    before_file = ROOT / "reports" / "spelling_before_table.md"
    if before_file.exists():
        before_file.unlink()
    subprocess.run([sys.executable, "tools/reproduce_section2.py"], cwd=ROOT, env=env, check=True)
    assert not before_file.exists()

    out_md = tmp_path / "rendered.md"
    subprocess.run(
        [sys.executable, "tools/report_cli.py", "render", "--type", "spelling_baseline_reproduction", "--out", str(out_md)],
        cwd=ROOT, env=env, check=True,
    )
    assert out_md.exists() and "Reproduction Table" in out_md.read_text(encoding="utf-8")


def test_legacy_importer_fixture_and_idempotence(temp_report_db: Path, tmp_path: Path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "reports" / "asthma_validation_report.json").write_text(
        json.dumps({"check_1_prevalence": {"overall": 0.3, "status": "PASS"}}), encoding="utf-8"
    )
    (tmp_path / "data" / "cleaning_report.json").write_text(
        json.dumps({"rows_in": 10, "legacy_asthma_answers_set_missing": 2, "rows_out": 9, "persons": 5}),
        encoding="utf-8",
    )
    (tmp_path / "reports" / "metrics.json").write_text(
        json.dumps({"folds_chosen": 2, "severe_threshold": 0.5, "probes_passed": "1/1", "minutes": 0.1}),
        encoding="utf-8",
    )
    (tmp_path / "reports" / "confusion_matrix.png").write_bytes(b"\x89PNG\r\n\x1a\n1234")
    with (tmp_path / "reports" / "scan_report.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "photo", "ok", "expected", "tp", "fp", "fn", "fn_after_uncertain", "missed", "false_alarms", "word_f1", "rotation", "skew", "seconds"])
        w.writeheader()
        w.writerow({"run": "default", "photo": "p1.jpg", "ok": 1, "expected": 1, "tp": 1, "fp": 0, "fn": 0, "fn_after_uncertain": 0, "missed": "", "false_alarms": "", "word_f1": 0.9, "rotation": "0", "skew": "0", "seconds": 0.2})

    r1 = import_legacy_reports.import_all_legacy(tmp_path)
    assert "imported" in r1["asthma_validation"]
    assert "imported" in r1["model_training"]
    assert "imported" in r1["scan_benchmark"]
    r2 = import_legacy_reports.import_all_legacy(tmp_path)
    assert "skipped" in r2["asthma_validation"]
    assert "skipped" in r2["model_training"]
    assert "skipped" in r2["scan_benchmark"]
    assert not Path(os.environ["ALLERSCAN_USER_DB"]).exists()
