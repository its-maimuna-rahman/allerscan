"""On-demand Markdown renderers backed exclusively by the SQLite reporting store."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .store import get_latest_run, load_run_bundle, metrics_as_nested_dict


def _resolve_bundle(
    expected_type: str,
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    if run_id is None:
        latest = get_latest_run(expected_type, db_path=db_path)
        if latest is None:
            raise LookupError(f"No successful report run found for report_type={expected_type!r}")
        run_id = int(latest["run_id"])
    bundle = load_run_bundle(run_id, db_path=db_path)
    actual_type = bundle["run"]["report_type"]
    if actual_type != expected_type:
        raise ValueError(f"Expected report_type={expected_type!r} for run_id={run_id}, got {actual_type!r}")
    return bundle


def _eval_status(measured: float, target: float, op: str = ">=") -> str:
    if op == ">=":
        return "PASS" if measured >= target else "FAIL"
    if op == "<=":
        return "PASS" if measured <= target else "FAIL"
    if op == "==":
        return "PASS" if measured == target else "FAIL"
    if op == "<":
        return "PASS" if measured < target else "FAIL"
    raise ValueError(f"Unknown operator: {op!r}")


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_int(val: Any) -> str:
    if val is None:
        return "N/A"
    return f"{int(round(float(val))):,}"


def render_asthma_validation(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("asthma_validation", run_id, db_path=db_path)
    run = bundle["run"]
    checks = bundle["checks"]
    passed = sum(1 for c in checks if c["status"] == "PASS")
    lines = [
        "# AllerScan Asthma Data Validation Report",
        "",
        f"**Run ID**: `{run['run_id']}` (`{run['run_uuid']}`)  ",
        f"**Generated**: {run['generated_at']}  ",
        f"**Overall**: {passed}/{len(checks)} checks passed",
        "",
        "| # | Check | Status | Details |",
        "|---:|---|---|---|",
    ]
    for c in checks:
        num = c["check_number"] if c["check_number"] is not None else ""
        details = json.loads(c["details_json"])
        summary_bits = []
        for k, v in details.items():
            if k == "status":
                continue
            summary_bits.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
        lines.append(f"| {num} | {c['title']} | **{c['status']}** | `{'; '.join(summary_bits)}` |")
    return "\n".join(lines) + "\n"


def render_data_cleaning(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("data_cleaning", run_id, db_path=db_path)
    run = bundle["run"]
    dc = bundle.get("data_cleaning") or {}
    m = metrics_as_nested_dict(bundle["metrics"])
    mode = "Pre-cleaned CSV loaded" if dc.get("loaded_precleaned") else "Raw CSV cleaned"
    lines = [
        "# AllerScan Data Cleaning Report",
        "",
        f"**Run ID**: `{run['run_id']}` (`{run['run_uuid']}`)  ",
        f"**Generated**: {run['generated_at']}  ",
        f"**Mode**: {mode}",
    ]
    if dc.get("source_path"):
        lines.append(f"**Source**: `{dc['source_path']}`")
    lines.extend(["", "| Metric | Value |", "|---|---:|"])
    cols = [
        "rows_in",
        "exact_duplicates_dropped",
        "allergen_names_changed",
        "unknown_allergen_dropped",
        "unreadable_reacted_dropped",
        "invalid_severity_dropped",
        "legacy_asthma_answers_set_missing",
        "impossible_age_set_missing",
        "profile_target_contradictions_dropped",
        "same_person_question_dropped",
        "protein_flag_cells_repaired",
        "rows_out",
        "persons",
    ]
    for col in cols:
        val = dc.get(col)
        if val is not None:
            lines.append(f"| `{col}` | {_fmt_int(val)} |")
    for subj, heading in (
        ("asthma_level_counts", "Asthma Level Counts"),
        ("missing_after_cleaning", "Missing Values After Cleaning"),
    ):
        sub = m.get("cleaning_breakdown", {}).get(subj)
        if sub:
            lines.extend(["", f"## {heading}", "", "| Key | Count |", "|---|---:|"])
            for k, v in sorted(sub.items()):
                lines.append(f"| `{k}` | {_fmt_int(v)} |")
    return "\n".join(lines) + "\n"


def render_model_training(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("model_training", run_id, db_path=db_path)
    run = bundle["run"]
    m = metrics_as_nested_dict(bundle["metrics"])
    summary = m.get("model_training", {}).get("summary", {})
    blend = m.get("model_training", {}).get("ensemble_blend", {})
    lines = [
        "# AllerScan Model Training Report (Synthetic Data)",
        "",
        f"**Run ID**: `{run['run_id']}` (`{run['run_uuid']}`)  ",
        f"**Generated**: {run['generated_at']}  ",
        f"**Parent Cleaning Run ID**: `{run['parent_run_id']}`  ",
        "",
        "## Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| `folds_chosen` | {_fmt_int(summary.get('folds_chosen'))} |",
        f"| `severe_threshold` | {_fmt_num(summary.get('severe_threshold'), 3)} |",
        f"| `probes_passed` | {summary.get('probes_passed', 'N/A')} |",
        f"| `minutes` | {_fmt_num(summary.get('minutes'), 2)} |",
    ]
    if blend:
        blend_str = ", ".join(f"{k}={float(v):.2f}" for k, v in sorted(blend.items()))
        lines.append(f"| `ensemble_blend` | `{blend_str}` |")
    if summary.get("failing_probes"):
        lines.append(f"| `failing_probes` | {', '.join(str(x) for x in summary['failing_probes'])} |")

    sev = m.get("model_severity", {})
    if sev:
        cols = [
            "n", "accuracy", "within_one", "macro_f1", "qwk", "logloss",
            "mean_abs_err", "severe_auc", "severe_recall", "severe_precision",
        ]
        lines.extend([
            "",
            "## Severity Head Metrics",
            "",
            "| Split | " + " | ".join(cols) + " |",
            "|---|" + "|".join("---:" for _ in cols) + "|",
        ])
        for split_name in sorted(sev.keys()):
            d = sev[split_name]
            vals = [
                _fmt_int(d.get("n")) if c == "n" else _fmt_num(d.get(c), 4)
                for c in cols
            ]
            lines.append(f"| `{split_name}` | " + " | ".join(vals) + " |")

    react = m.get("model_reactivity", {}).get("test", {})
    if react:
        lines.extend(["", "## Reactivity Head Metrics (Test Cross Rows)", "", "| Metric | Value |", "|---|---:|"])
        for k, v in sorted(react.items()):
            lines.append(f"| `{k}` | {_fmt_int(v) if k == 'n' else _fmt_num(v, 4)} |")

    loso = m.get("model_loso", {})
    if loso:
        lcols = ["n", "accuracy", "within_one", "qwk", "logloss", "severe_auc", "severe_recall"]
        lines.extend([
            "",
            "## Leave-One-Source-Out Validation",
            "",
            "| Source Cohort | " + " | ".join(lcols) + " |",
            "|---|" + "|".join("---:" for _ in lcols) + "|",
        ])
        for cohort in sorted(loso.keys()):
            d = loso[cohort]
            vals = [
                _fmt_int(d.get("n")) if c == "n" else _fmt_num(d.get(c), 4)
                for c in lcols
            ]
            lines.append(f"| `{cohort}` | " + " | ".join(vals) + " |")

    artifacts = bundle.get("artifacts", [])
    if artifacts:
        lines.extend(["", "## Visual Artifacts", "", "| Kind | Relative Path | Size (bytes) | SHA-256 |", "|---|---|---:|---|"])
        for art in artifacts:
            lines.append(
                f"| `{art['kind']}` | `{art['relative_path']}` | {_fmt_int(art['size_bytes'])} | `{art['sha256'][:16]}...` |"
            )
    return "\n".join(lines) + "\n"


def render_dataset_card(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("dataset_card", run_id, db_path=db_path)
    run = bundle["run"]
    m = metrics_as_nested_dict(bundle["metrics"])
    summary = m.get("dataset_card", {}).get("summary", {})
    sev_mix = m.get("dataset_card", {}).get("severity_mix", {})
    asthma = m.get("dataset_card", {}).get("asthma_levels", {})
    raw_rows = _fmt_int(summary.get("raw_rows"))
    exact_dups = _fmt_int(summary.get("exact_duplicates"))
    min_per_all = summary.get("min_rows_per_allergen")

    sev_fmt = {k: round(float(v), 3) for k, v in sorted(sev_mix.items(), key=lambda x: float(x[0]))}
    asthma_fmt = {k: round(float(v), 3) for k, v in sorted(asthma.items(), key=lambda x: float(x[0]))}
    min_clause = f" Minimum rows per allergen: {int(round(float(min_per_all)))}." if min_per_all is not None else ""

    lines = [
        "# AllerScan synthetic dataset",
        "",
        "Synthetic, literature-shaped records. NOT patient data. Not for medical decisions.",
        "",
        f"Rows: {raw_rows} raw ({exact_dups} exact duplicates inside).{min_clause}",
        "Target: `severity` 1-3 (1=Mild, 2=Moderate, 3=Severe) when `reacted` = 1.",
        f"Severity mix among reacting rows: {sev_fmt}",
        f"Asthma levels (0=No, 1=Mild, 2=Moderate, 3=Severe): {asthma_fmt}",
        "Row types: index (no known allergens), in_profile (target is one of the person's own allergens,",
        "with their own ratings), cross (target is not in the profile; may or may not react).",
        "Group key: `person_id`. Source cohorts (`source`) are for validation only, not model inputs.",
        "",
        f"_Rendered from SQLite report run `{run['run_id']}` ({run['generated_at']})._",
    ]
    return "\n".join(lines) + "\n"


def render_glossary_coverage_report(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("glossary_coverage_review", run_id, db_path=db_path)
    run = bundle["run"]
    m = metrics_as_nested_dict(bundle["metrics"])
    total_records = _fmt_int(m.get("glossary_build", {}).get("summary", {}).get("total_records"))
    display_date = run["metadata"].get("display_date") or run["generated_at"][:10]
    lines = [
        "# AllerScan Multilingual Glossary Coverage Report",
        "",
        f"**Date**: {display_date}",
        f"**Total Records**: {total_records}",
        "",
        "## Language Coverage Matrix",
        "",
        "| Language Code | Total Terms | Allergen Terms | Harmless Food Terms | Native Reviewed Terms | Share Reviewed | Data Sources & Licences |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in bundle["glossary_language_coverage"]:
        lines.append(
            f"| **`{row['language_code']}`** | {row['total_terms']} | {row['allergen_terms']} | "
            f"{row['harmless_food_terms']} | {row['native_reviewed_terms']} | "
            f"{row['share_reviewed_pct']:.1f}% | {row['sources_and_licences']} |"
        )
    return "\n".join(lines) + "\n"


def render_bengali_review_sheet(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("glossary_coverage_review", run_id, db_path=db_path)
    run = bundle["run"]
    display_date = run["metadata"].get("display_date") or run["generated_at"][:10]
    items = bundle["glossary_review_items"]
    lines = [
        "# Bengali Allergen Glossary Native Review Sheet",
        "",
        f"**Generated**: {display_date}",
        "**Reviewer**: Project Owner (Native Bengali Speaker)",
        "**Status**: Curated starter entries marked verified; open for extension.",
        f"**Allergen Entries**: {len(items)}",
        "",
        "| Bengali Term | English Canonical Allergen | English Food Name | Review Status | Notes |",
        "|---|---|---|---|---|",
    ]
    for r in items:
        term = str(r["term"]).replace("|", "\\|")
        lines.append(
            f"| `{term}` | `{r['canonical_key']}` | {r['english_food_name']} | "
            f"{r['review_status']} | {r['notes']} |"
        )
    return "\n".join(lines) + "\n"


def render_glossary_coverage_review(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    cov = render_glossary_coverage_report(run_id, db_path=db_path)
    bn = render_bengali_review_sheet(run_id, db_path=db_path)
    return f"{cov}\n---\n\n{bn}"


def render_spelling_confusable_pairs(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("spelling_confusable_pairs", run_id, db_path=db_path)
    m = metrics_as_nested_dict(bundle["metrics"])
    count = _fmt_int(m.get("spelling_confusable_pairs", {}).get("summary", {}).get("protected_word_count"))
    pairs = bundle["spelling_confusable_pairs"]
    highlights = [p for p in pairs if p["section"] == "spec_highlight"]
    samples = [p for p in pairs if p["section"] == "automated_sample"]
    lines = [
        "# AllerScan Confusable Pairs and Protected Words Report",
        "",
        "Generated from the SQLite reporting store (`spelling_confusable_pairs`).",
        "",
        "## 1. Safety Rule",
        "> **Rule 1**: A real, correctly spelled non-allergen word must **never** be rewritten into an allergen.",
        "> Tokens on the **Protected List** are immune to fuzzy allergen substitution across all modes.",
        "",
        f"**Total Protected Words in Knowledge Base**: {count}",
        "",
        "## 2. Key Confusable Pairs within Edit Distance 1-2",
        "",
        "| Allergen Word | Real English Word | Distance | Protection Status | Note / Spec Reference |",
        "|---|---|---|---|---|",
    ]
    for p in highlights:
        lines.append(
            f"| `{p['allergen_word']}` | `{p['confusable_word']}` | {p['edit_distance']} | "
            f"**{p['protection_status'] or ''}** | {p['note'] or ''} |"
        )
    lines.extend([
        "",
        "### Automated Confusable Sample (Representative Target Allergens)",
        "",
        "| Allergen Target | Confusable English Token | Distance | Category |",
        "|---|---|---|---|",
    ])
    for p in samples:
        lines.append(
            f"| `{p['allergen_word']}` | `{p['confusable_word']}` | {p['edit_distance']} | {p['category'] or ''} |"
        )
    lines.extend([
        "",
        "## 3. Ambiguous and Exact-Inflection Rules",
        "- `oat` vs `oats`: Handled by exact inflection, never fuzzy mapping.",
        "- `pea` vs `peas`: Handled by exact inflection.",
        "- Words treated as ambiguous by parser (`sole`, `date`, `perch`, `bass`, `ray`, `rays`) are preserved without single-token allergen forcing.",
        "- `barely`: Never rewritten to `barley`. If found in ingredient context, flagged as possible barley.",
    ])
    return "\n".join(lines) + "\n"


def render_spelling_baseline_reproduction(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("spelling_baseline_reproduction", run_id, db_path=db_path)
    cases = bundle["spelling_baseline_cases"]
    lines = [
        "# Section 2 Reproduction Evidence: Before Spell-Correction Upgrade",
        "",
        f"**Run ID**: `{bundle['run']['run_id']}` | **Generated**: {bundle['run']['generated_at']}",
        "",
        "## Reproduction Table",
        "",
        "| Input (ingredient text) | Current Parser Found | Scanner Heal Output | Parser on Healed Text | Gap / Diagnosis |",
        "|---|---|---|---|---|",
    ]
    for c in cases:
        p_found = json.loads(c["parser_found_json"])
        p_healed = json.loads(c["parser_on_healed_json"])
        p_str = ", ".join(p_found) if p_found else "**None**"
        ph_str = ", ".join(p_healed) if p_healed else "**None**"
        lines.append(
            f"| `{c['input_text']}` | {p_str} | `{c['healed_text']}` | {ph_str} | {c['diagnosis']} |"
        )
    return "\n".join(lines) + "\n"


def render_spelling_benchmark(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("spelling_benchmark", run_id, db_path=db_path)
    run = bundle["run"]
    m = metrics_as_nested_dict(bundle["metrics"])
    splits = {(r["variant_key"], r["split_key"]): r for r in bundle["spelling_benchmark_splits"]}
    negs = {r["variant_key"]: r for r in bundle["spelling_benchmark_negative_sets"]}
    e2e = {(r["variant_key"], r["rate_key"]): r for r in bundle["spelling_benchmark_e2e"]}
    e2e_prompts = m.get("spelling_benchmark_e2e_prompts", {})
    e2e_clean = m.get("spelling_benchmark_e2e_clean", {})
    rt_metrics = m.get("spelling_benchmark_run_together", {}).get("variant_b_layered", {})
    spd = m.get("spelling_benchmark_speed", {}).get("variant_b_layered", {})
    weights = m.get("spelling_benchmark_cost_weights", {}).get("weights", {})
    costs = m.get("spelling_benchmark_variant", {})
    split_audit = m.get("spelling_benchmark_split_audit", {}).get("audit", {})
    env_machine = m.get("spelling_benchmark_metadata", {}).get("environment", {}).get("machine", "unknown")

    va_e1 = e2e.get(("variant_a_baseline", "typo_rate_1"), {})
    vb_e1 = e2e.get(("variant_b_layered", "typo_rate_1"), {})
    va_e2 = e2e.get(("variant_a_baseline", "typo_rate_2"), {})
    vb_e2 = e2e.get(("variant_b_layered", "typo_rate_2"), {})
    va_neg = negs.get("variant_a_baseline", {})
    vb_neg = negs.get("variant_b_layered", {})
    va_held = splits.get(("variant_a_baseline", "held_out_misspellings"), {})
    vb_held = splits.get(("variant_b_layered", "held_out_misspellings"), {})
    vb_train = splits.get(("variant_b_layered", "train_misspellings"), {})
    vb_all = splits.get(("variant_b_layered", "all_misspellings"), {})
    vb_scan = splits.get(("variant_b_layered", "scanned_metrics"), {})
    va_c = e2e_clean.get("variant_a_baseline", {})
    vb_c = e2e_clean.get("variant_b_layered", {})

    typ_ms = float(spd.get("typical_label_ms", 0.0)) if spd.get("typical_label_ms") is not None else 0.0
    st_clean = _eval_status(float(vb_c.get("precision", 0.0)), 0.95, ">=") if vb_c else "N/A"
    st_r1 = _eval_status(float(vb_e1.get("recall", 0.0)), 0.90, ">=") if vb_e1 else "N/A"
    st_p1 = _eval_status(float(vb_e1.get("precision", 0.0)), 0.90, ">=") if vb_e1 else "N/A"
    st_r2 = _eval_status(float(vb_e2.get("recall", 0.0)), 0.80, ">=") if vb_e2 else "N/A"
    st_p2 = _eval_status(float(vb_e2.get("precision", 0.0)), 0.85, ">=") if vb_e2 else "N/A"
    st_harm = _eval_status(float(vb_neg.get("harmful_rate", 1.0)), 0.0, "==") if vb_neg else "N/A"
    st_silent = _eval_status(float(vb_held.get("silent_miss_rate", 1.0)), 0.03, "<=") if vb_held.get("silent_miss_rate") is not None else "N/A"
    st_spd = _eval_status(typ_ms, 50.0, "<=") if spd else "N/A"

    p1_extra = e2e_prompts.get("variant_b_layered:typo_rate_1", {})
    p2_extra = e2e_prompts.get("variant_b_layered:typo_rate_2", {})
    r1_prompt_txt = f" (+prompts: {float(p1_extra['recall_including_prompts'])*100:.1f}%)" if "recall_including_prompts" in p1_extra else ""
    r2_prompt_txt = f" (+prompts: {float(p2_extra['recall_including_prompts'])*100:.1f}%)" if "recall_including_prompts" in p2_extra else ""

    lines = [
        "# AllerScan v3 Spelling Corrector Benchmark Report",
        "",
        f"> Rendered from SQLite reporting store run `{run['run_id']}` (`{run['run_uuid']}`).",
        f"> **Date:** {run['generated_at']} | **Machine:** {env_machine}",
        "",
        "## 1. Executive Summary (Computed PASS / FAIL)",
        "",
        "| Metric | Acceptance Target | Baseline (Uncorrected / Simple Fuzzy) | Layered Corrector (Applied) | Status |",
        "|---|---:|---:|---:|---|",
    ]
    if vb_c:
        lines.append(
            f"| **End-to-End Clean Precision / Recall** | >= 95.0% prec | "
            f"{float(va_c.get('precision', 0))*100:.1f}% / {float(va_c.get('recall', 0))*100:.1f}% | "
            f"**{float(vb_c.get('precision', 0))*100:.1f}% / {float(vb_c.get('recall', 0))*100:.1f}%** | **{st_clean}** |"
        )
    if vb_e1:
        lines.append(
            f"| **End-to-End 1-Edit Recall** | >= 90.0% | {float(va_e1.get('recall', 0))*100:.1f}% | "
            f"**{float(vb_e1['recall'])*100:.1f}%**{r1_prompt_txt} | **{st_r1}** |"
        )
        lines.append(
            f"| **End-to-End 1-Edit Precision** | >= 90.0% | {float(va_e1.get('precision', 0))*100:.1f}% | "
            f"**{float(vb_e1['precision'])*100:.1f}%** (TP={vb_e1['true_positives']}, FP={vb_e1['false_positives']}) | **{st_p1}** |"
        )
    if vb_e2:
        lines.append(
            f"| **End-to-End 2-Edit Recall** | >= 80.0% | {float(va_e2.get('recall', 0))*100:.1f}% | "
            f"**{float(vb_e2['recall'])*100:.1f}%**{r2_prompt_txt} | **{st_r2}** |"
        )
        lines.append(
            f"| **End-to-End 2-Edit Precision** | >= 85.0% | {float(va_e2.get('precision', 0))*100:.1f}% | "
            f"**{float(vb_e2['precision'])*100:.1f}%** (TP={vb_e2['true_positives']}, FP={vb_e2['false_positives']}) | **{st_p2}** |"
        )
    if vb_neg:
        lines.append(
            f"| **Harmful Correction Rate** | 0.00% | "
            f"{float(va_neg.get('harmful_rate', 0))*100:.2f}% ({va_neg.get('harmful_corrections', 0)}/{va_neg.get('total', 0)}) | "
            f"**{float(vb_neg['harmful_rate'])*100:.2f}% ({vb_neg['harmful_corrections']}/{vb_neg['total']})** | **{st_harm}** |"
        )
    if vb_held:
        lines.append(
            f"| **Silent Miss Rate (Disjoint Held-Out)** | <= 3.0% | "
            f"{float(va_held.get('silent_miss_rate', 0) or 0)*100:.1f}% | "
            f"**{float(vb_held.get('silent_miss_rate', 0) or 0)*100:.1f}% ({vb_held['silent_misses']}/{vb_held['total']})** | **{st_silent}** |"
        )
    if spd:
        lines.append(f"| **Typical Label Latency** | <= 50.0 ms | N/A | **{typ_ms:.2f} ms** | **{st_spd}** |")

    a_cost = costs.get("variant_a_baseline", {}).get("cost_score_held_out")
    b_cost = costs.get("variant_b_layered", {}).get("cost_score_held_out")
    if a_cost is not None and b_cost is not None:
        w_s = weights.get("silent_miss", 10.0)
        w_h = weights.get("harmful", 10.0)
        w_p = weights.get("false_possible", 1.0)
        lines.extend([
            "",
            f"Weighted held-out cost (`{w_s:.0f}*silent + {w_h:.0f}*harmful + {w_p:.0f}*possible`): "
            f"Baseline `{float(a_cost):.1f}` vs Layered `{float(b_cost):.1f}`.",
        ])

    lines.extend([
        "",
        "## 2. Token-Level Misspelling Benchmark",
        "",
    ])
    if split_audit:
        overlap = split_audit.get("overlap_targets_removed") or []
        overlap_txt = ", ".join(overlap) if overlap else "none"
        lines.append(
            f"- Disjoint held-out share: **{_fmt_int(split_audit.get('held_out_cases_disjoint'))} / "
            f"{_fmt_int(split_audit.get('total_cases'))} ({_fmt_num(split_audit.get('held_out_share_pct'), 1)}%)** "
            f"(overlap targets excluded: `{overlap_txt}`)."
        )
        lines.append("")
    lines.extend([
        "| Split Group | Total Cases | Corrected | Possible Prompt | Silent Misses | Accuracy | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for sp_row, label in (
        (vb_held, "Disjoint Held-Out Words"),
        (vb_train, "Train Words"),
        (vb_all, "All Cases Combined"),
    ):
        if sp_row:
            lines.append(
                f"| **{label}** | {sp_row['total']} | {sp_row['corrected']} | {sp_row['possible']} | "
                f"{sp_row['silent_misses']} | {sp_row['accuracy']*100:.1f}% | {sp_row['coverage']*100:.1f}% |"
            )

    if vb_scan or rt_metrics:
        lines.extend([
            "",
            "## 3. Scanned OCR & Run-Together Sets",
            "",
            "| Suite | Total | Corrected | Possible Prompt | Silent Misses | Accuracy | Coverage |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        if vb_scan:
            lines.append(
                f"| **Scanned OCR Tokens (`scanned_set`)** | {vb_scan['total']} | {vb_scan['corrected']} | "
                f"{vb_scan['possible']} | {vb_scan['silent_misses']} | {vb_scan['accuracy']*100:.1f}% | "
                f"{vb_scan['coverage']*100:.1f}% |"
            )
        if rt_metrics:
            rt_tot = int(round(float(rt_metrics.get("total", 0))))
            rt_cor = int(round(float(rt_metrics.get("corrected", 0))))
            rt_acc = float(rt_metrics.get("accuracy", 0.0)) * 100
            lines.append(
                f"| **Run-Together / Split (`run_together_set`)** | {rt_tot} | {rt_cor} | 0 | "
                f"{rt_tot - rt_cor} | {rt_acc:.1f}% | {rt_acc:.1f}% |"
            )

    if spd:
        lines.extend([
            "",
            "## 4. Latency",
            f"- Typical pack label (~{_fmt_int(spd.get('typical_label_words'))} words): `{typ_ms:.2f} ms` (Target <= 50 ms: **{st_spd}**)",
            f"- Long ingredient list (~{_fmt_int(spd.get('long_label_words'))} words): `{_fmt_num(spd.get('long_label_ms'), 2)} ms`",
        ])
    return "\n".join(lines) + "\n"


def render_translation_benchmark(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("translation_benchmark", run_id, db_path=db_path)
    run = bundle["run"]
    m = metrics_as_nested_dict(bundle["metrics"])
    summ = m.get("translation_benchmark", {}).get("summary", {})
    lang_det = m.get("translation_language_detail", {})
    img_safe = m.get("translation_image_safety", {}).get("summary", {})
    bn_sheet = m.get("translation_bengali_review_sheet", {}).get("summary", {})
    state_counts = m.get("translation_verification_states", {}).get("counts", {})
    lang_rows = bundle["translation_language_results"]
    safety_rows = bundle["translation_safety_checks"]

    langs_n = int(round(float(summ.get("languages_tested", len(lang_rows)))))
    tot_cases = int(round(float(summ.get("total_test_cases", 0))))
    ra_rec = float(summ.get("overall_route_a_recall_pct", 0.0))
    ra_prec = summ.get("overall_route_a_precision_pct")
    fu_rec = float(summ.get("overall_fused_recall_pct", 0.0))
    fu_prec = float(summ.get("overall_fused_precision_pct", 0.0))
    avg_lat = float(summ.get("avg_latency_ms", 0.0))
    route_b_mode = summ.get("route_b_mode", "n/a — shares glossary")
    neural_diag = summ.get("neural_diagnostic", "")
    safe_pass = int(round(float(summ.get("safety_tests_passed", sum(1 for s in safety_rows if s["passed"])))))
    safe_tot = int(round(float(summ.get("safety_tests_total", len(safety_rows)))))

    bn_row = next((r for r in lang_rows if r["language_code"] == "bn"), None)
    bn_ra = (bn_row["route_a_hits"] / bn_row["expected"] * 100.0) if bn_row and bn_row["expected"] else 0.0
    bn_fu = (bn_row["fused_hits"] / bn_row["expected"] * 100.0) if bn_row and bn_row["expected"] else 0.0

    st_bn = _eval_status(bn_fu, 95.0, ">=") if bn_row else "N/A"
    st_all = _eval_status(fu_rec, 85.0, ">=")
    st_prec = _eval_status(fu_prec, 90.0, ">=")
    st_safe = _eval_status(safe_pass, safe_tot, "==") if safe_tot else "N/A"
    st_lat = _eval_status(avg_lat, 100.0, "<=")

    lines = [
        "# AllerScan v3 Multilingual Translation & Fusion Benchmark Report",
        "",
        f"> Rendered from SQLite reporting store run `{run['run_id']}` (`{run['run_uuid']}`).",
        f"> **Date:** {run['generated_at']} | **Machine:** {summ.get('machine', 'unknown')}",
        f"> **Route B status:** `{route_b_mode}` ({neural_diag})",
        "",
        "## 1. Executive Summary (Computed PASS / FAIL)",
        "",
        "| Metric | Acceptance Target | Route A (Glossary Alone) | Route B | Combined Fused | Status |",
        "|---|---:|---:|---|---:|---|",
        f"| **Bengali Recall (`bn`)** | >= 95.0% | {bn_ra:.1f}% | {route_b_mode} | **{bn_fu:.1f}%** | **{st_bn}** |",
        f"| **Overall Recall ({langs_n} Languages, {tot_cases} Labels)** | >= 85.0% | {ra_rec:.1f}% | {route_b_mode} | **{fu_rec:.1f}%** | **{st_all}** |",
        f"| **Overall Precision** | >= 90.0% | {f'{float(ra_prec):.1f}%' if ra_prec is not None else 'N/A'} | {route_b_mode} | **{fu_prec:.1f}%** | **{st_prec}** |",
        f"| **Text Negation & Safety Protection** | 100% | N/A | N/A | **{safe_pass}/{safe_tot}** | **{st_safe}** |",
    ]
    if img_safe:
        leak_pct = float(img_safe.get("leakage_pct", 0.0))
        leaked = int(round(float(img_safe.get("leaked_verified_safe", 0))))
        total_imgs = int(round(float(img_safe.get("total_image_cases", 0))))
        st_img = str(img_safe.get("status", _eval_status(leak_pct, 0.0, "==")))
        lines.append(
            f"| **Unreadable Image Safe Leakage ({total_imgs} synthetic images)** | 0.0% | N/A | N/A | "
            f"**{leak_pct:.1f}% ({leaked}/{total_imgs})** | **{st_img}** |"
        )
    lines.extend([
        f"| **Average Processing Latency** | <= 100.0 ms | N/A | N/A | **{avg_lat:.2f} ms** | **{st_lat}** |",
        "",
        "## 2. Per-Language Breakdown",
        "",
        "| Language | Labels | Expected | Route A Recall | Route B | Fused Recall | Fused Precision | Target | Status |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
    ])
    for r in lang_rows:
        lc = r["language_code"]
        det = lang_det.get(lc, {})
        exp = r["expected"]
        ra_pct = float(det["route_a_recall_pct"]) if "route_a_recall_pct" in det else (r["route_a_hits"] / exp * 100.0 if exp else 0.0)
        fu_pct = float(det["fused_recall_pct"]) if "fused_recall_pct" in det else (r["fused_hits"] / exp * 100.0 if exp else 0.0)
        fp_txt = f"{float(det['fused_precision_pct']):.1f}%" if "fused_precision_pct" in det else "N/A"
        tgt = float(det.get("target_recall_pct", 95.0 if lc == "bn" else 85.0))
        st_l = str(det.get("status", _eval_status(fu_pct, tgt, ">=")))
        rb_txt = str(det.get("route_b_status", route_b_mode))
        lines.append(
            f"| `{lc}` | {r['test_labels']} | {exp} | {ra_pct:.1f}% | {rb_txt} | "
            f"**{fu_pct:.1f}%** | {fp_txt} | >= {tgt:.0f}% | **{st_l}** |"
        )

    if state_counts:
        lines.extend(["", "## 3. Verification State Distribution", "", f"- Counts: `{state_counts}`"])

    if safety_rows:
        lines.extend([
            "",
            "## 4. Safety Checks",
            "",
            "| # | Lang | Reason | Expected State | Actual State | Passed |",
            "|---:|---|---|---|---|---|",
        ])
        for s in safety_rows:
            lines.append(
                f"| {s['case_order']} | `{s['language_code'] or 'auto'}` | {s['reason']} | "
                f"`{s['expected_state'] or '-'}` | `{s['actual_state'] or '-'}` | "
                f"**{'PASS' if s['passed'] else 'FAIL'}** |"
            )

    if bn_sheet:
        lines.extend([
            "",
            "## 5. Bengali Review Sheet Summary",
            "",
            f"- Total `bn` glossary records: **{_fmt_int(bn_sheet.get('total_bn_records'))}** "
            f"({_fmt_int(bn_sheet.get('allergen_rows_in_sheet'))} allergen rows, "
            f"{_fmt_int(bn_sheet.get('harmless_records_excluded'))} harmless excluded; "
            f"{_fmt_int(bn_sheet.get('reviewed'))} reviewed, {_fmt_int(bn_sheet.get('unreviewed'))} unreviewed).",
        ])
    return "\n".join(lines) + "\n"


def render_scan_benchmark(
    run_id: Optional[int] = None,
    *,
    db_path: Optional[Path | str] = None,
) -> str:
    bundle = _resolve_bundle("scan_benchmark", run_id, db_path=db_path)
    run = bundle["run"]
    summaries = bundle["scan_benchmark_summaries"]
    photos = bundle["scan_benchmark_photos"]
    s_cols = [
        "label", "photos", "read_ok", "precision", "recall",
        "recall_incl_uncertain", "missed_allergens", "photos_with_a_miss",
        "mean_word_f1", "mean_seconds",
    ]
    lines = [
        "# Photo Scanner Benchmark Report",
        "",
        f"**Run ID**: `{run['run_id']}` (`{run['run_uuid']}`)  ",
        f"**Generated**: {run['generated_at']}",
        "",
        "## Summary",
        "",
        "| " + " | ".join(s_cols) + " |",
        "| " + " | ".join("---" for _ in s_cols) + " |",
    ]
    for s in summaries:
        lines.append("| " + " | ".join(str(s[c]) for c in s_cols) + " |")
    lines.extend([
        "",
        "## Per-Photo Results",
        "",
        "| label | photo | ok | expected | tp | fp | fn | fn_after_uncertain | word_f1 | rotation | skew | seconds | missed | false_alarms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in photos:
        lines.append(
            f"| {r['label']} | {r['photo']} | {r['ok']} | {r['expected']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{r['fn_after_uncertain']} | {r['word_f1']} | {r['rotation']} | {r['skew']} | {r['seconds']} | "
            f"{r['missed'] or '-'} | {r['false_alarms'] or '-'} |"
        )
    return "\n".join(lines) + "\n"


RENDERERS: Dict[str, Callable[..., str]] = {
    "asthma_validation": render_asthma_validation,
    "data_cleaning": render_data_cleaning,
    "model_training": render_model_training,
    "dataset_card": render_dataset_card,
    "glossary_coverage_review": render_glossary_coverage_review,
    "spelling_confusable_pairs": render_spelling_confusable_pairs,
    "spelling_baseline_reproduction": render_spelling_baseline_reproduction,
    "spelling_benchmark": render_spelling_benchmark,
    "translation_benchmark": render_translation_benchmark,
    "scan_benchmark": render_scan_benchmark,
}


def render_report(
    report_type: Optional[str] = None,
    *,
    run_id: Optional[int] = None,
    db_path: Optional[Path | str] = None,
) -> str:
    """Render any report type (or run_id) to Markdown directly from SQLite."""
    if report_type is None:
        if run_id is None:
            raise ValueError("Provide either report_type or run_id.")
        bundle = load_run_bundle(run_id, db_path=db_path)
        report_type = bundle["run"]["report_type"]
    if report_type not in RENDERERS:
        raise ValueError(f"Unsupported report_type={report_type!r}. Known: {sorted(RENDERERS)}")
    return RENDERERS[report_type](run_id=run_id, db_path=db_path)
