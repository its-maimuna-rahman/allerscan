"""Write, provenance, and query helpers for the AllerScan SQLite reporting store."""
from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
import sqlite3
import subprocess
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from .db import REPO_ROOT, get_connection, resolve_report_db_path, utc_now_iso

REPORT_TYPES = (
    "asthma_validation",
    "data_cleaning",
    "model_training",
    "dataset_card",
    "glossary_coverage_review",
    "spelling_confusable_pairs",
    "spelling_baseline_reproduction",
    "spelling_benchmark",
    "translation_benchmark",
    "scan_benchmark",
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_files(paths: Sequence[Path]) -> str:
    """Compute a deterministic SHA-256 fingerprint over one or more input files."""
    digest = hashlib.sha256()
    for p in sorted((Path(x) for x in paths), key=lambda item: str(item)):
        if p.exists() and p.is_file():
            digest.update(p.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(sha256_file(p).encode("ascii"))
            digest.update(b"\n")
        else:
            digest.update(p.name.encode("utf-8"))
            digest.update(b"\0MISSING\n")
    return digest.hexdigest()


def fingerprint_payload(payload: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint over an in-memory object."""
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def git_metadata(repo_root: Path = REPO_ROOT) -> Tuple[Optional[str], Optional[int]]:
    """Best-effort lookup of HEAD commit and dirty flag. Never raises."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8").strip() or None
    except Exception:
        return None, None
    try:
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8")
        dirty = 1 if dirty_out.strip() else 0
    except Exception:
        dirty = None
    return commit, dirty


def to_repo_relative_posix(path: Path, repo_root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def artifact_dir_for_run(run_uuid: str, repo_root: Path = REPO_ROOT) -> Path:
    """Return the run-specific artifact directory (reports/artifacts/<run_uuid>/)."""
    out = repo_root / "reports" / "artifacts" / run_uuid
    out.mkdir(parents=True, exist_ok=True)
    return out


class ReportRunHandle:
    """Handle yielded by start_run() for atomic inserts into one report run."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        run_id: int,
        run_uuid: str,
        report_type: str,
    ) -> None:
        self.conn = conn
        self.run_id = run_id
        self.run_uuid = run_uuid
        self.report_type = report_type

    def add_metric(
        self,
        section: str,
        subject: str,
        metric_key: str,
        *,
        value_num: Optional[float] = None,
        value_text: Optional[str] = None,
        value_json: Any = None,
        unit: Optional[str] = None,
    ) -> None:
        if isinstance(value_num, bool):
            value_num = 1.0 if value_num else 0.0
            unit = unit or "boolean"
        json_str = None if value_json is None else _canonical_json(value_json)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO report_metrics
                (run_id, section, subject, metric_key, value_num, value_text, value_json, unit)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (self.run_id, section, subject, metric_key, value_num, value_text, json_str, unit),
        )

    def add_metrics_map(
        self,
        section: str,
        subject: str,
        mapping: Mapping[str, Any],
        *,
        unit: Optional[str] = None,
        unit_overrides: Optional[Mapping[str, str]] = None,
    ) -> None:
        for key, val in mapping.items():
            if val is None:
                continue
            u = (unit_overrides or {}).get(key, unit)
            if isinstance(val, bool):
                self.add_metric(section, subject, key, value_num=1.0 if val else 0.0, unit=u or "boolean")
            elif isinstance(val, (int, float)):
                self.add_metric(section, subject, key, value_num=float(val), unit=u)
            elif isinstance(val, str):
                self.add_metric(section, subject, key, value_text=val, unit=u or "string")
            else:
                self.add_metric(section, subject, key, value_json=val, unit=u)

    def add_check(
        self,
        check_key: str,
        title: str,
        status: str,
        details: Mapping[str, Any],
        *,
        check_number: Optional[int] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO report_checks
                (run_id, check_key, check_number, title, status, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                check_key,
                check_number,
                title,
                status,
                _canonical_json(details),
            ),
        )

    def register_artifact(
        self,
        kind: str,
        file_path: Path,
        *,
        mime_type: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        resolved = file_path.resolve()
        guessed = mime_type or mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        self.conn.execute(
            """
            INSERT INTO report_artifacts
                (run_id, kind, relative_path, mime_type, sha256, size_bytes, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                kind,
                to_repo_relative_posix(resolved, repo_root=repo_root),
                guessed,
                sha256_file(resolved),
                resolved.stat().st_size,
                _canonical_json(metadata or {}),
            ),
        )

    def copy_and_register_artifact(
        self,
        kind: str,
        src_path: Path,
        *,
        filename: Optional[str] = None,
        mime_type: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        repo_root: Path = REPO_ROOT,
    ) -> Path:
        dest_dir = artifact_dir_for_run(self.run_uuid, repo_root=repo_root)
        dest_path = dest_dir / (filename or src_path.name)
        shutil.copy2(src_path, dest_path)
        self.register_artifact(kind, dest_path, mime_type=mime_type, metadata=metadata, repo_root=repo_root)
        return dest_path

    def write_data_cleaning_report(
        self,
        report: Mapping[str, Any],
        *,
        loaded_precleaned: bool = False,
        source_path: Optional[str] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO data_cleaning_reports (
                run_id, loaded_precleaned, source_path, rows_in,
                exact_duplicates_dropped, allergen_names_changed,
                unknown_allergen_dropped, unreadable_reacted_dropped,
                invalid_severity_dropped, legacy_asthma_answers_set_missing,
                impossible_age_set_missing, profile_target_contradictions_dropped,
                same_person_question_dropped, protein_flag_cells_repaired,
                rows_out, persons
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                1 if loaded_precleaned else 0,
                source_path,
                _opt_int(report.get("rows_in")),
                _opt_int(report.get("exact_duplicates_dropped")),
                _opt_int(report.get("allergen_names_changed")),
                _opt_int(report.get("unknown_allergen_dropped")),
                _opt_int(report.get("unreadable_reacted_dropped")),
                _opt_int(report.get("invalid_severity_dropped")),
                _opt_int(report.get("legacy_asthma_answers_set_missing")),
                _opt_int(report.get("impossible_age_set_missing")),
                _opt_int(report.get("profile_target_contradictions_dropped")),
                _opt_int(report.get("same_person_question_dropped")),
                _opt_int(report.get("protein_flag_cells_repaired")),
                int(report["rows_out"]),
                int(report["persons"]),
            ),
        )
        asthma_counts = report.get("asthma_level_counts")
        if isinstance(asthma_counts, Mapping):
            self.add_metrics_map("cleaning_breakdown", "asthma_level_counts", asthma_counts, unit="count")
        missing_after = report.get("missing_after_cleaning")
        if isinstance(missing_after, Mapping):
            self.add_metrics_map("cleaning_breakdown", "missing_after_cleaning", missing_after, unit="count")
        if "blank_profile_ratings" in report and report["blank_profile_ratings"] is not None:
            self.add_metric(
                "cleaning_breakdown",
                "summary",
                "blank_profile_ratings",
                value_num=float(report["blank_profile_ratings"]),
                unit="count",
            )

    def write_glossary_coverage_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.conn.executemany(
            """
            INSERT INTO glossary_language_coverage (
                run_id, language_code, total_terms, allergen_terms,
                harmless_food_terms, native_reviewed_terms,
                share_reviewed_pct, sources_and_licences
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    self.run_id,
                    str(r["language_code"]),
                    int(r["total_terms"]),
                    int(r["allergen_terms"]),
                    int(r["harmless_food_terms"]),
                    int(r["native_reviewed_terms"]),
                    float(r["share_reviewed_pct"]),
                    str(r["sources_and_licences"]),
                )
                for r in rows
            ],
        )

    def write_glossary_review_items(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.conn.executemany(
            """
            INSERT INTO glossary_review_items (
                run_id, ordinal, term, canonical_key,
                english_food_name, review_status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    self.run_id,
                    int(r["ordinal"]),
                    str(r["term"]),
                    str(r["canonical_key"]),
                    str(r["english_food_name"]),
                    str(r["review_status"]),
                    str(r["notes"]),
                )
                for r in rows
            ],
        )

    def write_spelling_confusable_pairs(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.conn.executemany(
            """
            INSERT INTO spelling_confusable_pairs (
                run_id, section, ordinal, allergen_word, confusable_word,
                edit_distance, category, protection_status, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    self.run_id,
                    str(r["section"]),
                    int(r["ordinal"]),
                    str(r["allergen_word"]),
                    str(r["confusable_word"]),
                    int(r["edit_distance"]),
                    r.get("category"),
                    r.get("protection_status"),
                    r.get("note"),
                )
                for r in rows
            ],
        )

    def write_spelling_baseline_cases(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.conn.executemany(
            """
            INSERT INTO spelling_baseline_cases (
                run_id, ordinal, category, input_text,
                intended_allergens_json, parser_found_json,
                healed_text, parser_on_healed_json, diagnosis
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    self.run_id,
                    int(r["ordinal"]),
                    str(r["category"]),
                    str(r["input_text"]),
                    _canonical_json(list(r["intended_allergens"])),
                    _canonical_json(list(r["parser_found"])),
                    str(r["healed_text"]),
                    _canonical_json(list(r["parser_on_healed"])),
                    str(r["diagnosis"]),
                )
                for r in rows
            ],
        )

    def write_spelling_benchmark(self, results: Mapping[str, Any]) -> None:
        meta = results.get("metadata", {})
        if isinstance(meta, Mapping):
            self.add_metrics_map(
                "spelling_benchmark_metadata",
                "dataset",
                meta,
                unit_overrides={"version": "string", "held_out_ratio": "ratio"},
                unit="count",
            )
        cw = results.get("cost_weights", {})
        if isinstance(cw, Mapping):
            self.add_metrics_map("spelling_benchmark_cost_weights", "weights", cw, unit="score")
        split_audit = results.get("split_audit", {})
        if isinstance(split_audit, Mapping):
            self.add_metrics_map(
                "spelling_benchmark_split_audit",
                "audit",
                split_audit,
                unit_overrides={"held_out_share_pct": "percent"},
                unit="count",
            )
        if results.get("machine"):
            self.add_metric(
                "spelling_benchmark_metadata",
                "environment",
                "machine",
                value_text=str(results["machine"]),
                unit="string",
            )

        for variant_key in ("variant_a_baseline", "variant_b_layered"):
            vdata = results.get(variant_key) or {}
            if "cost_score_held_out" in vdata and vdata["cost_score_held_out"] is not None:
                self.add_metric(
                    "spelling_benchmark_variant",
                    variant_key,
                    "cost_score_held_out",
                    value_num=float(vdata["cost_score_held_out"]),
                    unit="score",
                )
            for split_key in (
                "held_out_misspellings",
                "train_misspellings",
                "all_misspellings",
                "scanned_metrics",
            ):
                sp = vdata.get(split_key)
                if not isinstance(sp, Mapping):
                    continue
                self.conn.execute(
                    """
                    INSERT INTO spelling_benchmark_splits (
                        run_id, variant_key, split_key, total, corrected,
                        possible, silent_misses, accuracy, coverage, silent_miss_rate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.run_id,
                        variant_key,
                        split_key,
                        int(sp["total"]),
                        int(sp["corrected"]),
                        int(sp["possible"]),
                        int(sp["silent_misses"]),
                        float(sp["accuracy"]),
                        float(sp["coverage"]),
                        None if sp.get("silent_miss_rate") is None else float(sp["silent_miss_rate"]),
                    ),
                )

            neg = vdata.get("negative_set")
            if isinstance(neg, Mapping):
                self.conn.execute(
                    """
                    INSERT INTO spelling_benchmark_negative_sets
                        (run_id, variant_key, total, harmful_corrections, harmful_rate)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        self.run_id,
                        variant_key,
                        int(neg["total"]),
                        int(neg["harmful_corrections"]),
                        float(neg["harmful_rate"]),
                    ),
                )
                for idx, pair in enumerate(neg.get("examples") or [], start=1):
                    self.conn.execute(
                        """
                        INSERT INTO spelling_benchmark_negative_examples
                            (run_id, variant_key, ordinal, original_token, corrected_token)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (self.run_id, variant_key, idx, str(pair[0]), str(pair[1])),
                    )

            for json_key, rate_key in (
                ("e2e_rate_1", "typo_rate_1"),
                ("e2e_rate_2", "typo_rate_2"),
            ):
                e2e = vdata.get(json_key)
                if not isinstance(e2e, Mapping):
                    continue
                tp = e2e.get("true_positives", e2e.get("true_positives_applied", 0))
                fp = e2e.get("false_positives", e2e.get("false_positives_applied", 0))
                self.conn.execute(
                    """
                    INSERT INTO spelling_benchmark_e2e (
                        run_id, variant_key, rate_key, true_positives,
                        false_positives, ground_truth_total, recall, precision, f1
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.run_id,
                        variant_key,
                        rate_key,
                        int(tp),
                        int(fp),
                        int(e2e["ground_truth_total"]),
                        float(e2e["recall"]),
                        float(e2e["precision"]),
                        float(e2e["f1"]),
                    ),
                )
                # Preserve v3 prompt metrics in report_metrics without changing table schema
                for extra_k in ("prompted_true_positives", "prompted_false_positives", "recall_including_prompts"):
                    if extra_k in e2e and e2e[extra_k] is not None:
                        self.add_metric(
                            "spelling_benchmark_e2e_prompts",
                            f"{variant_key}:{rate_key}",
                            extra_k,
                            value_num=float(e2e[extra_k]),
                            unit="ratio" if extra_k == "recall_including_prompts" else "count",
                        )

            # Preserve v3 e2e_clean metrics
            e2e_clean = vdata.get("e2e_clean")
            if isinstance(e2e_clean, Mapping):
                self.add_metrics_map(
                    "spelling_benchmark_e2e_clean",
                    variant_key,
                    e2e_clean,
                    unit_overrides={
                        "rate": "string",
                        "recall": "ratio",
                        "precision": "ratio",
                        "f1": "ratio",
                        "recall_including_prompts": "ratio",
                    },
                    unit="count",
                )

            # Preserve v3 run_together_metrics
            rt = vdata.get("run_together_metrics")
            if isinstance(rt, Mapping):
                self.add_metrics_map(
                    "spelling_benchmark_run_together",
                    variant_key,
                    rt,
                    unit_overrides={"accuracy": "ratio"},
                    unit="count",
                )

            # Speed metrics (variant_b_layered)
            spd = vdata.get("speed")
            if isinstance(spd, Mapping):
                target_met = spd.get("target_met")
                if target_met is None and spd.get("status") is not None:
                    target_met = str(spd["status"]).upper() == "PASS"
                self.add_metric("spelling_benchmark_speed", variant_key, "typical_label_words", value_num=float(spd["typical_label_words"]), unit="count")
                self.add_metric("spelling_benchmark_speed", variant_key, "typical_label_ms", value_num=float(spd["typical_label_ms"]), unit="ms")
                self.add_metric("spelling_benchmark_speed", variant_key, "long_label_words", value_num=float(spd["long_label_words"]), unit="count")
                self.add_metric("spelling_benchmark_speed", variant_key, "long_label_ms", value_num=float(spd["long_label_ms"]), unit="ms")
                self.add_metric("spelling_benchmark_speed", variant_key, "target_typical_ms", value_text=str(spd["target_typical_ms"]), unit="string")
                if target_met is not None:
                    self.add_metric("spelling_benchmark_speed", variant_key, "target_met", value_num=1.0 if target_met else 0.0, unit="boolean")
                if spd.get("status") is not None:
                    self.add_metric("spelling_benchmark_speed", variant_key, "status", value_text=str(spd["status"]), unit="string")

    def write_translation_benchmark(
        self,
        results: Mapping[str, Any],
        *,
        safety_rows: Optional[Sequence[Mapping[str, Any]]] = None,
        per_language_test_labels: Optional[Mapping[str, int]] = None,
    ) -> None:
        summary_keys = {
            "languages_tested": "count",
            "total_test_cases": "count",
            "total_expected_allergens": "count",
            "overall_route_a_recall_pct": "percent",
            "overall_route_a_precision_pct": "percent",
            "overall_fused_recall_pct": "percent",
            "overall_fused_precision_pct": "percent",
            "bengali_fused_recall_pct": "percent",
            "avg_latency_ms": "ms",
            "safety_tests_passed": "count",
            "safety_tests_total": "count",
            "text_safety_passed": "count",
            "text_safety_total": "count",
            "route_b_mode": "string",
            "neural_diagnostic": "string",
            "machine": "string",
        }
        for key, unit in summary_keys.items():
            if key not in results or results[key] is None:
                continue
            val = results[key]
            if unit == "string":
                self.add_metric("translation_benchmark", "summary", key, value_text=str(val), unit=unit)
            else:
                self.add_metric("translation_benchmark", "summary", key, value_num=float(val), unit=unit)

        if "safety_tests_passed" not in results and "text_safety_passed" in results:
            self.add_metric("translation_benchmark", "summary", "safety_tests_passed", value_num=float(results["text_safety_passed"]), unit="count")
        if "safety_tests_total" not in results and "text_safety_total" in results:
            self.add_metric("translation_benchmark", "summary", "safety_tests_total", value_num=float(results["text_safety_total"]), unit="count")

        state_counts = results.get("verification_state_counts")
        if isinstance(state_counts, Mapping):
            self.add_metrics_map("translation_verification_states", "counts", state_counts, unit="count")

        bn_sheet = results.get("bengali_review_sheet")
        if isinstance(bn_sheet, Mapping):
            self.add_metrics_map("translation_bengali_review_sheet", "summary", bn_sheet, unit="count")

        img_safe = results.get("image_safety")
        if isinstance(img_safe, Mapping):
            for k in ("total_image_cases", "leaked_verified_safe", "leakage_pct", "status"):
                if k not in img_safe or img_safe[k] is None:
                    continue
                if k == "status":
                    self.add_metric("translation_image_safety", "summary", k, value_text=str(img_safe[k]), unit="string")
                else:
                    self.add_metric(
                        "translation_image_safety",
                        "summary",
                        k,
                        value_num=float(img_safe[k]),
                        unit="percent" if k == "leakage_pct" else "count",
                    )
            for idx, det in enumerate(img_safe.get("details") or [], start=1):
                self.add_metric(
                    "translation_image_safety_cases",
                    str(det.get("case", f"case_{idx}")),
                    "details",
                    value_json=det,
                    unit="string",
                )

        per_lang = results.get("per_language_results") or {}
        for lang_code, d in sorted(per_lang.items()):
            test_labels = d.get("test_labels", d.get("labels"))
            if test_labels is None and per_language_test_labels is not None:
                test_labels = per_language_test_labels.get(lang_code, 0)
            route_a_hits = d.get("route_a_hits", d.get("route_a_tp", 0))
            route_b_hits = d.get("route_b_hits", d.get("route_b_tp", 0))
            fused_hits = d.get("fused_hits", d.get("fused_tp", 0))
            self.conn.execute(
                """
                INSERT INTO translation_language_results (
                    run_id, language_code, test_labels, expected,
                    route_a_hits, route_b_hits, fused_hits
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.run_id,
                    str(lang_code),
                    int(test_labels or 0),
                    int(d["expected"]),
                    int(route_a_hits),
                    int(route_b_hits),
                    int(fused_hits),
                ),
            )
            for extra_k, u in (
                ("route_a_found", "count"),
                ("fused_found", "count"),
                ("route_a_recall_pct", "percent"),
                ("fused_recall_pct", "percent"),
                ("fused_precision_pct", "percent"),
                ("target_recall_pct", "percent"),
                ("route_b_status", "string"),
                ("status", "string"),
            ):
                if extra_k in d and d[extra_k] is not None:
                    if u == "string":
                        self.add_metric("translation_language_detail", str(lang_code), extra_k, value_text=str(d[extra_k]), unit=u)
                    else:
                        self.add_metric("translation_language_detail", str(lang_code), extra_k, value_num=float(d[extra_k]), unit=u)

        if safety_rows:
            self.conn.executemany(
                """
                INSERT INTO translation_safety_checks (
                    run_id, case_order, language_code, input_text, reason, passed,
                    expected_state, actual_state, safe_verdict_allowed_expected,
                    safe_verdict_allowed_actual, must_not_contain_json, found_allergens_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        self.run_id,
                        int(row["case_order"]),
                        row.get("language_code"),
                        str(row["input_text"]),
                        str(row["reason"]),
                        1 if row["passed"] else 0,
                        row.get("expected_state"),
                        row.get("actual_state"),
                        _opt_bool_int(row.get("safe_verdict_allowed_expected")),
                        _opt_bool_int(row.get("safe_verdict_allowed_actual")),
                        None if row.get("must_not_contain") is None else _canonical_json(sorted(row["must_not_contain"])),
                        None if row.get("found_allergens") is None else _canonical_json(sorted(row["found_allergens"])),
                    )
                    for row in safety_rows
                ],
            )

    def write_model_training(
        self,
        summary: Mapping[str, Any],
    ) -> None:
        summary_fields = {
            "folds_chosen": "count",
            "severe_threshold": "ratio",
            "probes_passed": "string",
            "minutes": "minutes",
            "data_origin": "string",
        }
        for key, unit in summary_fields.items():
            if key not in summary or summary[key] is None:
                continue
            val = summary[key]
            if unit == "string":
                self.add_metric("model_training", "summary", key, value_text=str(val), unit=unit)
            else:
                self.add_metric("model_training", "summary", key, value_num=float(val), unit=unit)

        failing = summary.get("failing_probes")
        if failing is not None:
            self.add_metric("model_training", "summary", "failing_probes", value_json=list(failing), unit="string")

        blend = summary.get("ensemble_blend")
        if isinstance(blend, Mapping):
            self.add_metrics_map("model_training", "ensemble_blend", blend, unit="ratio")

        for subject, key in (
            ("oof", "severity_oof"),
            ("test_plain", "severity_test_plain"),
            ("test_rule", "severity_test_rule"),
        ):
            payload = summary.get(key)
            if isinstance(payload, Mapping):
                self.add_metrics_map(
                    "model_severity",
                    subject,
                    payload,
                    unit_overrides={"n": "count"},
                    unit="ratio",
                )

        ev = summary.get("severity_eval_variant")
        if isinstance(ev, Mapping):
            for sub in ("plain", "rule"):
                if isinstance(ev.get(sub), Mapping):
                    self.add_metrics_map(
                        "model_severity",
                        f"eval_variant_{sub}",
                        ev[sub],
                        unit_overrides={"n": "count"},
                        unit="ratio",
                    )

        react = summary.get("reactivity_test")
        if isinstance(react, Mapping):
            self.add_metrics_map(
                "model_reactivity",
                "test",
                react,
                unit_overrides={"n": "count"},
                unit="ratio",
            )

        loso = summary.get("leave_one_source_out")
        if isinstance(loso, Sequence) and not isinstance(loso, (str, bytes)):
            for rec in loso:
                if not isinstance(rec, Mapping):
                    continue
                cohort = str(rec.get("index", "unknown"))
                clean_rec = {k: v for k, v in rec.items() if k != "index" and v is not None}
                self.add_metrics_map(
                    "model_loso",
                    cohort,
                    clean_rec,
                    unit_overrides={"n": "count"},
                    unit="ratio",
                )

    def write_scan_benchmark(
        self,
        summaries: Sequence[Mapping[str, Any]],
        photo_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        self.conn.executemany(
            """
            INSERT INTO scan_benchmark_summaries (
                run_id, label, photos, read_ok, precision, recall,
                recall_incl_uncertain, missed_allergens, photos_with_a_miss,
                mean_word_f1, mean_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    self.run_id,
                    str(s.get("label", s.get("run", "default"))),
                    int(s["photos"]),
                    int(s["read_ok"]),
                    float(s["precision"]),
                    float(s["recall"]),
                    float(s["recall_incl_uncertain"]),
                    int(s["missed_allergens"]),
                    int(s["photos_with_a_miss"]),
                    float(s["mean_word_f1"]),
                    float(s["mean_seconds"]),
                )
                for s in summaries
            ],
        )
        self.conn.executemany(
            """
            INSERT INTO scan_benchmark_photos (
                run_id, label, photo, ok, expected, tp, fp, fn,
                fn_after_uncertain, missed, false_alarms, word_f1,
                rotation, skew, seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    self.run_id,
                    str(r.get("label", r.get("run", "default"))),
                    str(r["photo"]),
                    1 if int(r["ok"]) else 0,
                    int(r["expected"]),
                    int(r["tp"]),
                    int(r["fp"]),
                    int(r["fn"]),
                    int(r["fn_after_uncertain"]),
                    "" if r.get("missed") is None else str(r.get("missed")),
                    "" if r.get("false_alarms") is None else str(r.get("false_alarms")),
                    float(r["word_f1"]),
                    "" if r.get("rotation") is None else str(r.get("rotation")),
                    "" if r.get("skew") is None else str(r.get("skew")),
                    float(r["seconds"]),
                )
                for r in photo_rows
            ],
        )


def _opt_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    return int(val)


def _opt_bool_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    return 1 if bool(val) else 0


@contextmanager
def start_run(
    report_type: str,
    generator: str,
    *,
    db_path: Optional[Path | str] = None,
    generated_at: Optional[str] = None,
    parent_run_id: Optional[int] = None,
    source_fingerprint: Optional[str] = None,
    status: str = "success",
    metadata: Optional[Mapping[str, Any]] = None,
    run_uuid: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> Iterator[ReportRunHandle]:
    """Open an atomic transaction for a single report run and roll back on any error."""
    owns_conn = conn is None
    active_conn = conn if conn is not None else get_connection(db_path, auto_migrate=True)
    rid_uuid = run_uuid or str(uuid.uuid4())
    now = utc_now_iso()
    gen_at = generated_at or now
    commit, dirty = git_metadata()
    try:
        active_conn.execute("BEGIN")
        cur = active_conn.execute(
            """
            INSERT INTO report_runs (
                run_uuid, report_type, generator, generated_at, recorded_at,
                parent_run_id, git_commit, git_dirty, source_fingerprint,
                status, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rid_uuid,
                report_type,
                generator,
                gen_at,
                now,
                parent_run_id,
                commit,
                dirty,
                source_fingerprint,
                status,
                _canonical_json(metadata or {}),
            ),
        )
        run_id = int(cur.lastrowid)
        handle = ReportRunHandle(active_conn, run_id, rid_uuid, report_type)
        yield handle
        active_conn.commit()
    except Exception:
        active_conn.rollback()
        raise
    finally:
        if owns_conn:
            active_conn.close()


def list_runs(
    *,
    report_type: Optional[str] = None,
    limit: int = 50,
    db_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    conn = get_connection(db_path, auto_migrate=True)
    try:
        if report_type:
            rows = conn.execute(
                """
                SELECT * FROM report_runs
                WHERE report_type = ?
                ORDER BY generated_at DESC, run_id DESC
                LIMIT ?
                """,
                (report_type, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM report_runs
                ORDER BY generated_at DESC, run_id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.get("metadata_json") or "{}")
            out.append(d)
        return out
    finally:
        conn.close()


def get_latest_run(
    report_type: str,
    *,
    status: str = "success",
    db_path: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path, auto_migrate=True)
    try:
        row = conn.execute(
            """
            SELECT * FROM report_runs
            WHERE report_type = ? AND status = ?
            ORDER BY generated_at DESC, run_id DESC
            LIMIT 1
            """,
            (report_type, status),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["metadata"] = json.loads(d.get("metadata_json") or "{}")
        return d
    finally:
        conn.close()


def get_latest_cleaning_legacy_count(db_path: Optional[Path | str] = None) -> Optional[int]:
    """Return legacy_asthma_answers_set_missing from the latest successful raw data_cleaning run."""
    resolved = resolve_report_db_path(db_path)
    if not resolved.exists():
        return None
    conn = get_connection(resolved, auto_migrate=True)
    try:
        row = conn.execute(
            """
            SELECT d.legacy_asthma_answers_set_missing
            FROM data_cleaning_reports d
            JOIN report_runs r ON r.run_id = d.run_id
            WHERE r.report_type = 'data_cleaning'
              AND r.status = 'success'
              AND d.loaded_precleaned = 0
              AND d.legacy_asthma_answers_set_missing IS NOT NULL
            ORDER BY r.generated_at DESC, r.run_id DESC
            LIMIT 1
            """
        ).fetchone()
        return int(row[0]) if row is not None else None
    finally:
        conn.close()


def has_run_with_fingerprint(
    report_type: str,
    source_fingerprint: str,
    *,
    generated_at: Optional[str] = None,
    legacy_source: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> bool:
    """Used by idempotent importers to avoid duplicating already-imported legacy runs."""
    conn = get_connection(db_path, auto_migrate=True)
    try:
        rows = conn.execute(
            """
            SELECT generated_at, metadata_json
            FROM report_runs
            WHERE report_type = ? AND source_fingerprint = ?
            """,
            (report_type, source_fingerprint),
        ).fetchall()
        for r in rows:
            if generated_at is not None and r["generated_at"] != generated_at:
                continue
            if legacy_source is not None:
                meta = json.loads(r["metadata_json"] or "{}")
                if meta.get("imported_from") != legacy_source:
                    continue
            return True
        return False
    finally:
        conn.close()


def load_run_bundle(
    run_id: int,
    *,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Load a run record and all associated child tables as plain dicts/lists."""
    conn = get_connection(db_path, auto_migrate=True)
    try:
        run_row = conn.execute("SELECT * FROM report_runs WHERE run_id = ?", (int(run_id),)).fetchone()
        if run_row is None:
            raise LookupError(f"Report run not found: run_id={run_id}")
        run_dict = dict(run_row)
        run_dict["metadata"] = json.loads(run_dict.get("metadata_json") or "{}")

        def _fetch(sql: str) -> List[Dict[str, Any]]:
            return [dict(r) for r in conn.execute(sql, (int(run_id),)).fetchall()]

        bundle: Dict[str, Any] = {
            "run": run_dict,
            "metrics": _fetch(
                "SELECT section, subject, metric_key, value_num, value_text, value_json, unit "
                "FROM report_metrics WHERE run_id = ? ORDER BY section, subject, metric_key"
            ),
            "checks": _fetch(
                "SELECT check_key, check_number, title, status, details_json "
                "FROM report_checks WHERE run_id = ? ORDER BY COALESCE(check_number, 999), check_key"
            ),
            "artifacts": _fetch(
                "SELECT kind, relative_path, mime_type, sha256, size_bytes, metadata_json "
                "FROM report_artifacts WHERE run_id = ? ORDER BY kind, relative_path"
            ),
        }

        rtype = run_dict["report_type"]
        if rtype == "data_cleaning":
            rows = _fetch("SELECT * FROM data_cleaning_reports WHERE run_id = ?")
            bundle["data_cleaning"] = rows[0] if rows else None
        elif rtype == "glossary_coverage_review":
            bundle["glossary_language_coverage"] = _fetch(
                "SELECT * FROM glossary_language_coverage WHERE run_id = ? ORDER BY language_code"
            )
            bundle["glossary_review_items"] = _fetch(
                "SELECT * FROM glossary_review_items WHERE run_id = ? ORDER BY ordinal"
            )
        elif rtype == "spelling_confusable_pairs":
            bundle["spelling_confusable_pairs"] = _fetch(
                "SELECT * FROM spelling_confusable_pairs WHERE run_id = ? ORDER BY section, ordinal"
            )
        elif rtype == "spelling_baseline_reproduction":
            bundle["spelling_baseline_cases"] = _fetch(
                "SELECT * FROM spelling_baseline_cases WHERE run_id = ? ORDER BY ordinal"
            )
        elif rtype == "spelling_benchmark":
            bundle["spelling_benchmark_splits"] = _fetch(
                "SELECT * FROM spelling_benchmark_splits WHERE run_id = ? ORDER BY variant_key, split_key"
            )
            bundle["spelling_benchmark_negative_sets"] = _fetch(
                "SELECT * FROM spelling_benchmark_negative_sets WHERE run_id = ? ORDER BY variant_key"
            )
            bundle["spelling_benchmark_negative_examples"] = _fetch(
                "SELECT * FROM spelling_benchmark_negative_examples WHERE run_id = ? ORDER BY variant_key, ordinal"
            )
            bundle["spelling_benchmark_e2e"] = _fetch(
                "SELECT * FROM spelling_benchmark_e2e WHERE run_id = ? ORDER BY variant_key, rate_key"
            )
        elif rtype == "translation_benchmark":
            bundle["translation_language_results"] = _fetch(
                "SELECT * FROM translation_language_results WHERE run_id = ? ORDER BY language_code"
            )
            bundle["translation_safety_checks"] = _fetch(
                "SELECT * FROM translation_safety_checks WHERE run_id = ? ORDER BY case_order"
            )
        elif rtype == "scan_benchmark":
            bundle["scan_benchmark_summaries"] = _fetch(
                "SELECT * FROM scan_benchmark_summaries WHERE run_id = ? ORDER BY label"
            )
            bundle["scan_benchmark_photos"] = _fetch(
                "SELECT * FROM scan_benchmark_photos WHERE run_id = ? ORDER BY label, photo"
            )
        return bundle
    finally:
        conn.close()


def metrics_as_nested_dict(metrics: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Index metric rows as nested[section][subject][metric_key] -> Python value."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in metrics:
        sec = row["section"]
        subj = row["subject"]
        key = row["metric_key"]
        if row["value_num"] is not None:
            val: Any = row["value_num"]
        elif row["value_text"] is not None:
            val = row["value_text"]
        else:
            val = json.loads(row["value_json"])
        out.setdefault(sec, {}).setdefault(subj, {})[key] = val
    return out
