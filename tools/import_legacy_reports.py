#!/usr/bin/env python3
"""
One-time idempotent importer for AllerScan legacy structured report files.

Imports existing JSON/CSV/PNG report outputs into the SQLite reporting store
(`data/reports.sqlite3` or `ALLERSCAN_REPORT_DB`) without parsing Markdown:
  - reports/asthma_validation_report.json -> asthma_validation
  - data/cleaning_report.json             -> data_cleaning
  - reports/metrics.json + reports/*.png  -> model_training + report_artifacts
  - reports/spelling_benchmark_results.json -> spelling_benchmark
  - reports/translation_benchmark_results.json -> translation_benchmark
  - reports/scan_report.csv               -> scan_benchmark

Safe to re-run: checks (report_type, source_fingerprint, imported_from) before inserting.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reporting import (  # noqa: E402
    fingerprint_files,
    has_run_with_fingerprint,
    init_db,
    start_run,
)

# Check titles for legacy asthma validation JSON imports
_ASTHMA_TITLES = {
    "check_1_prevalence": "1. Prevalence targets (overall, cohort, age bands) inside specification ranges",
    "check_2_severity_mix": "2. Severity mix among asthmatics per cohort inside target ranges",
    "check_3_eczema": "3. Eczema comorbidity (OR > 1.2)",
    "check_4_family_history": "4. Family history comorbidity (OR > 1.2)",
    "check_5_target_allergens": "5. Egg/peanut/tree-nut asthma prevalence > other allergens",
    "check_6_sex_by_age": "6. Sex direction by age (child boys > girls; adult women > men)",
    "check_7_severity_effects": "7. Severe reaction risk monotonic and inside calibrated ranges",
    "check_8_missing_and_legacy": "8. True missing rate & legacy 'yes' converted to NaN",
    "check_9_overall_severity": "9. Overall severity shares within 2% of 35/35/30",
    "check_10_missing_mnar_guard": "10. No MNAR collapse on missing asthma",
}


def _file_mtime_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _import_asthma(root: Path) -> str:
    p = root / "reports" / "asthma_validation_report.json"
    if not p.exists():
        return "missing"
    fp = fingerprint_files([p])
    src = "reports/asthma_validation_report.json"
    if has_run_with_fingerprint("asthma_validation", fp, legacy_source=src):
        return "skipped (already imported)"
    data = json.loads(p.read_text(encoding="utf-8"))
    gen_at = _file_mtime_iso(p)
    all_pass = all(str(v.get("status", "")).upper() == "PASS" for v in data.values() if isinstance(v, dict))
    with start_run(
        "asthma_validation",
        "tools/validate_asthma_data.py",
        generated_at=gen_at,
        source_fingerprint=fp,
        metadata={"imported_from": src, "legacy_import": True, "all_checks_passed": all_pass},
    ) as run:
        for idx, (k, detail) in enumerate(data.items(), start=1):
            if not isinstance(detail, dict):
                continue
            run.add_check(
                k,
                _ASTHMA_TITLES.get(k, k),
                str(detail.get("status", "SKIP")).upper(),
                detail,
                check_number=idx,
            )
    return f"imported run_id={run.run_id} ({len(data)} checks)"


def _import_cleaning_and_training(root: Path) -> Dict[str, str]:
    results: Dict[str, str] = {}
    clean_p = root / "data" / "cleaning_report.json"
    metrics_p = root / "reports" / "metrics.json"
    cleaning_run_id: Optional[int] = None

    if clean_p.exists():
        fp = fingerprint_files([clean_p])
        src = "data/cleaning_report.json"
        if has_run_with_fingerprint("data_cleaning", fp, legacy_source=src):
            results["data_cleaning"] = "skipped (already imported)"
        else:
            crep = json.loads(clean_p.read_text(encoding="utf-8"))
            with start_run(
                "data_cleaning",
                "training/train_model.py",
                generated_at=_file_mtime_iso(clean_p),
                source_fingerprint=fp,
                metadata={"imported_from": src, "legacy_import": True, "loaded_precleaned": False},
            ) as run:
                run.write_data_cleaning_report(crep, loaded_precleaned=False, source_path="data/allergy_raw_50k.csv")
                cleaning_run_id = run.run_id
            results["data_cleaning"] = f"imported run_id={cleaning_run_id}"
    else:
        results["data_cleaning"] = "missing"

    if metrics_p.exists():
        plot_names = [
            ("confusion_matrix", root / "reports" / "confusion_matrix.png"),
            ("reactivity_calibration", root / "reports" / "reactivity_calibration.png"),
            ("feature_importance", root / "reports" / "feature_importance.png"),
        ]
        existing_plots = [(k, pp) for k, pp in plot_names if pp.exists()]
        fp = fingerprint_files([metrics_p] + [pp for _, pp in existing_plots])
        src = "reports/metrics.json"
        if has_run_with_fingerprint("model_training", fp, legacy_source=src):
            results["model_training"] = "skipped (already imported)"
        else:
            summary = json.loads(metrics_p.read_text(encoding="utf-8"))
            if cleaning_run_id is None and isinstance(summary.get("cleaning"), dict) and "rows_out" in summary["cleaning"]:
                c_fp = fingerprint_files([metrics_p])
                with start_run(
                    "data_cleaning",
                    "training/train_model.py",
                    generated_at=_file_mtime_iso(metrics_p),
                    source_fingerprint=c_fp,
                    metadata={"imported_from": "reports/metrics.json#cleaning", "legacy_import": True},
                ) as crun:
                    crun.write_data_cleaning_report(summary["cleaning"], loaded_precleaned=False)
                    cleaning_run_id = crun.run_id
            train_uuid = str(uuid.uuid4())
            with start_run(
                "model_training",
                "training/train_model.py",
                run_uuid=train_uuid,
                generated_at=_file_mtime_iso(metrics_p),
                parent_run_id=cleaning_run_id,
                source_fingerprint=fp,
                metadata={"imported_from": src, "legacy_import": True},
            ) as run:
                run.write_model_training(summary)
                for kind, pp in existing_plots:
                    run.copy_and_register_artifact(
                        kind,
                        pp,
                        filename=pp.name,
                        mime_type="image/png",
                        metadata={"dpi": 140, "imported_from": f"reports/{pp.name}"},
                        repo_root=root,
                    )
            results["model_training"] = f"imported run_id={run.run_id} (parent={cleaning_run_id}, {len(existing_plots)} artifacts)"
    else:
        results["model_training"] = "missing"
    return results


def _import_spelling_benchmark(root: Path) -> str:
    p = root / "reports" / "spelling_benchmark_results.json"
    if not p.exists():
        return "missing"
    fp = fingerprint_files([p])
    src = "reports/spelling_benchmark_results.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    gen_at = data.get("timestamp") or _file_mtime_iso(p)
    if has_run_with_fingerprint("spelling_benchmark", fp, generated_at=gen_at, legacy_source=src):
        return "skipped (already imported)"
    with start_run(
        "spelling_benchmark",
        "tools/spelling_benchmark.py",
        generated_at=gen_at,
        source_fingerprint=fp,
        metadata={"imported_from": src, "legacy_import": True},
    ) as run:
        run.write_spelling_benchmark(data)
    return f"imported run_id={run.run_id}"


def _derive_translation_test_labels() -> Dict[str, int]:
    try:
        from tools.translation_benchmark import BENCHMARK_CASES
        counts = Counter(case["lang"] for case in BENCHMARK_CASES)
        return dict(counts)
    except Exception:
        return {}


def _import_translation_benchmark(root: Path) -> str:
    p = root / "reports" / "translation_benchmark_results.json"
    if not p.exists():
        return "missing"
    fp = fingerprint_files([p])
    src = "reports/translation_benchmark_results.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    gen_at = data.get("timestamp") or _file_mtime_iso(p)
    if has_run_with_fingerprint("translation_benchmark", fp, generated_at=gen_at, legacy_source=src):
        return "skipped (already imported)"
    per_lang = data.get("per_language_results") or {}
    needs_derived = any("test_labels" not in v and "labels" not in v for v in per_lang.values())
    derived = _derive_translation_test_labels() if needs_derived else None
    with start_run(
        "translation_benchmark",
        "tools/translation_benchmark.py",
        generated_at=gen_at,
        source_fingerprint=fp,
        metadata={
            "imported_from": src,
            "legacy_import": True,
            "derived_test_labels": bool(needs_derived),
        },
    ) as run:
        run.write_translation_benchmark(data, per_language_test_labels=derived)
    return f"imported run_id={run.run_id} ({len(per_lang)} languages)"


def _summarize_scan_rows(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    tp = sum(int(r["tp"]) for r in rows)
    fp = sum(int(r["fp"]) for r in rows)
    fn_all = sum(int(r["fn_after_uncertain"]) for r in rows)
    exp = sum(int(r["expected"]) for r in rows)
    mean_f1 = sum(float(r["word_f1"]) for r in rows) / len(rows)
    mean_s = sum(float(r["seconds"]) for r in rows) / len(rows)
    return {
        "label": label,
        "photos": len(rows),
        "read_ok": sum(int(r["ok"]) for r in rows),
        "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "recall": round(tp / exp, 3) if exp else 0.0,
        "recall_incl_uncertain": round(1 - fn_all / exp, 3) if exp else 0.0,
        "missed_allergens": fn_all,
        "photos_with_a_miss": sum(1 for r in rows if int(r["fn_after_uncertain"]) > 0),
        "mean_word_f1": round(mean_f1, 3),
        "mean_seconds": round(mean_s, 2),
    }


def _import_scan_benchmark(root: Path) -> str:
    p = root / "reports" / "scan_report.csv"
    if not p.exists():
        return "missing"
    fp = fingerprint_files([p])
    src = "reports/scan_report.csv"
    if has_run_with_fingerprint("scan_benchmark", fp, legacy_source=src):
        return "skipped (already imported)"
    with p.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return "empty"
    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_label[r.get("run", "default")].append(r)
    summaries = [_summarize_scan_rows(grp, lbl) for lbl, grp in sorted(by_label.items())]
    with start_run(
        "scan_benchmark",
        "tools/scan_benchmark.py",
        generated_at=_file_mtime_iso(p),
        source_fingerprint=fp,
        metadata={"imported_from": src, "legacy_import": True, "photo_rows": len(rows)},
    ) as run:
        run.write_scan_benchmark(summaries, rows)
    return f"imported run_id={run.run_id} ({len(rows)} photo rows)"


def import_all_legacy(root: Path = ROOT) -> Dict[str, str]:
    init_db()
    out: Dict[str, str] = {}
    out["asthma_validation"] = _import_asthma(root)
    out.update(_import_cleaning_and_training(root))
    out["spelling_benchmark"] = _import_spelling_benchmark(root)
    out["translation_benchmark"] = _import_translation_benchmark(root)
    out["scan_benchmark"] = _import_scan_benchmark(root)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Import legacy structured reports into SQLite")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repository root containing legacy reports")
    args = ap.parse_args()
    results = import_all_legacy(args.root.resolve())
    for k, v in results.items():
        print(f"  {k:<25}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
