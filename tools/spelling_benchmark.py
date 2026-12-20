"""
AllerScan v3 Spelling Corrector Benchmark Suite (Phase 12 / B-H8, B-M1).

Fixes over v2:
  - Computed PASS / FAIL statuses from measured values vs targets (zero hardcoded checkmarks).
  - End-to-end precision & recall computed for clean, 1-edit, and 2-edit labels.
  - `possible_allergens` (unconfirmed prompts) reported SEPARATELY from applied detections.
  - Ground truth per end-to-end label derived cleanly from `parse_label(clean_text)`.
  - Evaluates `run_together_set` (12 cases) and includes BOTH `run_together_metrics` and
    `scanned_metrics` in JSON and Markdown reports.
  - True word-level held-out evaluation: removes overlap between held_out and train targets,
    prints true case split percentage, and evaluates held-out cases cleanly.

Outputs:
  - SQLite reporting store (`report_type='spelling_benchmark'`, default `data/reports.sqlite3`)
  - Optional explicit exports via `--json PATH` and `--md PATH`
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data" / "spelling"
REPORTS_DIR = BASE_DIR / "reports"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nlp_parser import parse_label
from reporting import fingerprint_files, start_run
from spelling_corrector import SpellingCorrector

# Cost Rule Weights (printed explicitly in report)
WEIGHT_SILENT_MISS = 10.0
WEIGHT_HARMFUL = 10.0
WEIGHT_FALSE_POSSIBLE = 1.0


def evaluate_status(measured: float, target: float, op: str = ">=") -> str:
    """Compute honest PASS/FAIL status — never hardcoded (B-H8)."""
    if op == ">=":
        return "PASS" if measured >= target else "FAIL"
    if op == "<=":
        return "PASS" if measured <= target else "FAIL"
    if op == "==":
        return "PASS" if measured == target else "FAIL"
    if op == "<":
        return "PASS" if measured < target else "FAIL"
    raise ValueError(f"Unknown operator: {op!r}")


class SimpleFuzzyBaseline:
    """Simple fuzzy matching baseline used before the layered corrector."""

    def __init__(self):
        from rapidfuzz import fuzz, process
        self.process = process
        self.fuzz = fuzz
        with open(DATA_DIR / "spelling_vocab.json", "r", encoding="utf-8") as f:
            vdata = json.load(f)
        self.targets = sorted(list(vdata.get("allergen_single_words", [])))

    def correct_text(self, text: str) -> Dict[str, Any]:
        import re
        words = re.findall(r"[A-Za-z]+", text)
        corrected_words = []
        corrections = []
        for w in words:
            low = w.lower()
            if len(low) < 5:
                corrected_words.append(w)
                continue
            res = self.process.extractOne(low, self.targets, scorer=self.fuzz.ratio)
            if res and res[1] >= (88 if len(low) <= 6 else 84):
                cand = res[0]
                if cand != low:
                    corrections.append((w, cand))
                    corrected_words.append(cand)
                else:
                    corrected_words.append(w)
            else:
                corrected_words.append(w)
        return {"corrected_text": " ".join(corrected_words), "corrections": corrections}


def run_benchmark(
    *,
    export_json: Path | None = None,
    export_md: Path | None = None,
    record_to_db: bool = True,
) -> Dict[str, Any]:
    print("=" * 70)
    print("RUNNING ALLERSCAN v3 SPELLING BENCHMARK")
    print("=" * 70)

    dataset_path = DATA_DIR / "spelling_benchmark_dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    baseline_matcher = SimpleFuzzyBaseline()
    corrector = SpellingCorrector()

    results: Dict[str, Any] = {
        "metadata": dataset.get("metadata", {}),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": f"{platform.system()} {platform.release()} / Python {platform.python_version()}",
        "cost_weights": {
            "silent_miss": WEIGHT_SILENT_MISS,
            "harmful": WEIGHT_HARMFUL,
            "false_possible": WEIGHT_FALSE_POSSIBLE,
        },
        "variant_a_baseline": {},
        "variant_b_layered": {},
    }

    # 1. Hand-curated misspellings with clean, non-overlapping train/held_out split (B-M1)
    hand_curated = dataset["hand_curated_typed"]
    train_targets = {c["target"].lower() for c in hand_curated if c["split"] == "train"}
    # Remove any target overlap between held_out and train_targets (e.g. gluten/prawn/prawns/semolina/shrimps)
    overlap_targets = {
        c["target"].lower() for c in hand_curated if c["split"] == "held_out"
    } & train_targets
    held_out_cases = [
        c for c in hand_curated
        if c["split"] == "held_out" and c["target"].lower() not in overlap_targets
    ]
    train_cases = [c for c in hand_curated if c["split"] == "train"]
    held_out_pct = round(100.0 * len(held_out_cases) / max(1, len(hand_curated)), 1)

    results["split_audit"] = {
        "total_cases": len(hand_curated),
        "train_cases": len(train_cases),
        "held_out_cases_disjoint": len(held_out_cases),
        "held_out_share_pct": held_out_pct,
        "overlap_targets_removed": sorted(overlap_targets),
    }

    def eval_misspellings_layered(cases):
        correct_count = 0
        possible_count = 0
        silent_miss_count = 0
        for c in cases:
            typo = c["typo"]
            target = c["target"].lower()
            gt_can = c["canonical"]
            res = corrector.correct_text(typo, mode="typed")
            corr_text = res.corrected_text.lower().strip()
            can_found = corrector._resolve_canonical(corr_text)
            has_corr_target = (
                corr_text == target
                or can_found == gt_can
                or any(cr.corrected.lower() == target or cr.canonical_allergen == gt_can for cr in res.corrections)
            )
            has_possible_target = any(
                p.candidate_allergen.lower() == target or p.canonical_key == gt_can
                for p in res.possible_allergens
            )
            if has_corr_target:
                correct_count += 1
            elif has_possible_target:
                possible_count += 1
            else:
                silent_miss_count += 1
        total = len(cases)
        return {
            "total": total,
            "corrected": correct_count,
            "possible": possible_count,
            "silent_misses": silent_miss_count,
            "accuracy": round(correct_count / total, 4) if total else 0.0,
            "coverage": round((correct_count + possible_count) / total, 4) if total else 0.0,
            "silent_miss_rate": round(silent_miss_count / total, 4) if total else 0.0,
        }

    def eval_misspellings_baseline(cases):
        correct_count = 0
        silent_miss_count = 0
        for c in cases:
            typo = c["typo"]
            target = c["target"].lower()
            gt_can = c["canonical"]
            res = baseline_matcher.correct_text(typo)
            corr_text = res["corrected_text"].lower().strip()
            can_found = corrector._resolve_canonical(corr_text)
            has_corr_target = (
                corr_text == target
                or can_found == gt_can
                or any(cr[1].lower() == target for cr in res["corrections"])
            )
            if has_corr_target:
                correct_count += 1
            else:
                silent_miss_count += 1
        total = len(cases)
        return {
            "total": total,
            "corrected": correct_count,
            "possible": 0,
            "silent_misses": silent_miss_count,
            "accuracy": round(correct_count / total, 4) if total else 0.0,
            "coverage": round(correct_count / total, 4) if total else 0.0,
            "silent_miss_rate": round(silent_miss_count / total, 4) if total else 0.0,
        }

    results["variant_b_layered"]["held_out_misspellings"] = eval_misspellings_layered(held_out_cases)
    results["variant_b_layered"]["train_misspellings"] = eval_misspellings_layered(train_cases)
    results["variant_b_layered"]["all_misspellings"] = eval_misspellings_layered(hand_curated)

    results["variant_a_baseline"]["held_out_misspellings"] = eval_misspellings_baseline(held_out_cases)
    results["variant_a_baseline"]["train_misspellings"] = eval_misspellings_baseline(train_cases)
    results["variant_a_baseline"]["all_misspellings"] = eval_misspellings_baseline(hand_curated)

    # 2. Scanned OCR Misspellings
    scanned_cases = dataset["scanned_set"]
    scanned_correct = scanned_possible = scanned_silent = 0
    for sc_case in scanned_cases:
        res = corrector.correct_text(sc_case["ocr_token"], mode="scanned")
        corr_text = res.corrected_text.lower().strip()
        target = sc_case["target"].lower()
        is_fixed = corr_text == target or any(cr.corrected.lower() == target for cr in res.corrections)
        is_possible = any(p.candidate_allergen.lower() == target for p in res.possible_allergens)
        if is_fixed:
            scanned_correct += 1
        elif is_possible:
            scanned_possible += 1
        else:
            scanned_silent += 1
    results["variant_b_layered"]["scanned_metrics"] = {
        "total": len(scanned_cases),
        "corrected": scanned_correct,
        "possible": scanned_possible,
        "silent_misses": scanned_silent,
        "accuracy": round(scanned_correct / len(scanned_cases), 4) if scanned_cases else 0.0,
        "coverage": round((scanned_correct + scanned_possible) / len(scanned_cases), 4) if scanned_cases else 0.0,
    }

    # 3. Run-Together / Split Set (B-M1: previously never evaluated!)
    rt_cases = dataset.get("run_together_set", [])
    rt_correct = 0
    for rt in rt_cases:
        inp = rt.get("token") or rt.get("glued") or rt.get("split") or rt.get("input") or ""
        exp = (rt.get("target") or rt.get("expected") or "").lower().strip()
        res = corrector.correct_text(inp, mode="typed")
        if res.corrected_text.lower().strip() == exp:
            rt_correct += 1
    results["variant_b_layered"]["run_together_metrics"] = {
        "total": len(rt_cases),
        "corrected": rt_correct,
        "accuracy": round(rt_correct / len(rt_cases), 4) if rt_cases else 0.0,
    }

    # 4. Negative Set (Harmful Correction Rate — Target: 0.0%)
    negatives = dataset["negative_set"]
    layered_harmful_count = 0
    layered_harmful_examples = []
    for neg in negatives:
        res = corrector.correct_text(neg, mode="typed")
        for cr in res.corrections:
            if cr.is_allergen and cr.original.lower() != cr.corrected.lower():
                layered_harmful_count += 1
                layered_harmful_examples.append((cr.original, cr.corrected))

    baseline_harmful_count = 0
    baseline_harmful_examples = []
    for neg in negatives:
        res = baseline_matcher.correct_text(neg)
        for orig, fixed in res["corrections"]:
            if fixed in corrector.allergen_single_words and orig.lower() != fixed.lower():
                baseline_harmful_count += 1
                baseline_harmful_examples.append((orig, fixed))

    results["variant_b_layered"]["negative_set"] = {
        "total": len(negatives),
        "harmful_corrections": layered_harmful_count,
        "harmful_rate": round(layered_harmful_count / len(negatives), 4) if negatives else 0.0,
        "examples": layered_harmful_examples[:10],
    }
    results["variant_a_baseline"]["negative_set"] = {
        "total": len(negatives),
        "harmful_corrections": baseline_harmful_count,
        "harmful_rate": round(baseline_harmful_count / len(negatives), 4) if negatives else 0.0,
        "examples": baseline_harmful_examples[:10],
    }

    # 5. End-to-End Allergen Recall & Precision on clean, 1-edit, and 2-edit (B-H8, B-M1)
    # Re-derive clean ground truth from parse_label(clean_text) AND report possible prompts separately!
    end_to_end_cases = dataset["end_to_end_labels"]

    def eval_end_to_end(rate_key: str, use_corrector: bool):
        total_gt = 0
        total_det_applied = 0
        tp_applied = 0
        fp_applied = 0
        prompted_tp = 0
        prompted_fp = 0

        for item in end_to_end_cases:
            # B-M1: Derive exact ground truth from the clean label text via current parser
            clean_txt = item.get("clean") or item.get("clean_text") or ""
            gt_allergens: Set[str] = set(parse_label(clean_txt).keys()) if clean_txt else set(item["clean_allergens"])
            text_to_test = item[rate_key]
            total_gt += len(gt_allergens)

            if use_corrector:
                res = corrector.correct_text(text_to_test, mode="typed")
                applied = set(parse_label(res.corrected_text).keys())
                prompted = {p.canonical_key for p in res.possible_allergens} - applied
            else:
                applied = set(parse_label(text_to_test).keys())
                prompted = set()

            total_det_applied += len(applied)
            tp_applied += len(applied & gt_allergens)
            fp_applied += len(applied - gt_allergens)
            prompted_tp += len(prompted & gt_allergens)
            prompted_fp += len(prompted - gt_allergens)

        recall = round(tp_applied / total_gt, 4) if total_gt else 0.0
        precision = round(tp_applied / total_det_applied, 4) if total_det_applied else 0.0
        f1 = round(2 * recall * precision / (recall + precision), 4) if (recall + precision) else 0.0
        recall_with_prompts = round((tp_applied + prompted_tp) / total_gt, 4) if total_gt else 0.0

        return {
            "rate": rate_key,
            "ground_truth_total": total_gt,
            "true_positives_applied": tp_applied,
            "false_positives_applied": fp_applied,
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "prompted_true_positives": prompted_tp,
            "prompted_false_positives": prompted_fp,
            "recall_including_prompts": recall_with_prompts,
        }

    for rk in ("clean", "typo_rate_1", "typo_rate_2"):
        short = "e2e_clean" if rk == "clean" else ("e2e_rate_1" if rk == "typo_rate_1" else "e2e_rate_2")
        results["variant_b_layered"][short] = eval_end_to_end(rk, use_corrector=True)
        results["variant_a_baseline"][short] = eval_end_to_end(rk, use_corrector=False)

    # 6. Latency
    typical_label = (
        "Sugar, wheat flour, skimmed milk powder, hazelnuts (13%), cocoa butter, soy lecithin, "
        "vanillin, palm oil, salt, whey protein, almonds, peanuts, emulsifier E322, flavouring."
    )
    long_label = (typical_label + " ") * 20
    for _ in range(5):
        corrector.correct_text(typical_label)

    t0 = time.perf_counter()
    for _ in range(50):
        corrector.correct_text(typical_label)
    typical_ms = round(((time.perf_counter() - t0) / 50) * 1000, 2)

    t0 = time.perf_counter()
    for _ in range(5):
        corrector.correct_text(long_label)
    long_ms = round(((time.perf_counter() - t0) / 5) * 1000, 2)

    results["variant_b_layered"]["speed"] = {
        "typical_label_words": len(typical_label.split()),
        "typical_label_ms": typical_ms,
        "long_label_words": len(long_label.split()),
        "long_label_ms": long_ms,
        "target_typical_ms": 50.0,
        "status": evaluate_status(typical_ms, 50.0, "<="),
    }

    # 7. Cost metric
    def compute_cost(miss_count, harmful_count, false_possibles):
        return (WEIGHT_SILENT_MISS * miss_count) + (WEIGHT_HARMFUL * harmful_count) + (WEIGHT_FALSE_POSSIBLE * false_possibles)

    b_held = results["variant_b_layered"]["held_out_misspellings"]
    a_held = results["variant_a_baseline"]["held_out_misspellings"]
    results["variant_b_layered"]["cost_score_held_out"] = compute_cost(b_held["silent_misses"], layered_harmful_count, b_held["possible"])
    results["variant_a_baseline"]["cost_score_held_out"] = compute_cost(a_held["silent_misses"], baseline_harmful_count, 0)

    if record_to_db:
        fp = fingerprint_files([dataset_path, DATA_DIR / "spelling_vocab.json"])
        with start_run(
            "spelling_benchmark",
            "tools/spelling_benchmark.py",
            generated_at=results["timestamp"],
            source_fingerprint=fp,
            metadata={
                "dataset_version": results.get("metadata", {}).get("version"),
                "machine": results.get("machine"),
            },
        ) as run:
            run.write_spelling_benchmark(results)
            print(f"Stored spelling_benchmark run_id={run.run_id} in SQLite reporting store.")

    if export_json is not None:
        export_json.parent.mkdir(parents=True, exist_ok=True)
        export_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Saved: {export_json}")

    if export_md is not None:
        export_md.parent.mkdir(parents=True, exist_ok=True)
        generate_markdown_report(results, export_md)
        print(f"Saved: {export_md}")

    return results


def generate_markdown_report(res: Dict[str, Any], out_path: Path):
    vb = res["variant_b_layered"]
    va = res["variant_a_baseline"]
    sp = res.get("split_audit", {})

    e2e_c = vb["e2e_clean"]
    e2e_1 = vb["e2e_rate_1"]
    e2e_2 = vb["e2e_rate_2"]
    b_held = vb["held_out_misspellings"]
    b_neg = vb["negative_set"]
    b_spd = vb["speed"]
    b_scan = vb["scanned_metrics"]
    b_rt = vb["run_together_metrics"]

    # B-H8: EVERY status is computed programmatically — never hardcoded
    st_clean_prec = evaluate_status(e2e_c["precision"], 0.95, ">=")
    st_r1 = evaluate_status(e2e_1["recall"], 0.90, ">=")
    st_p1 = evaluate_status(e2e_1["precision"], 0.90, ">=")
    st_r2 = evaluate_status(e2e_2["recall"], 0.80, ">=")
    st_p2 = evaluate_status(e2e_2["precision"], 0.85, ">=")
    st_harm = evaluate_status(b_neg["harmful_rate"], 0.0, "==")
    st_silent = evaluate_status(b_held["silent_miss_rate"], 0.03, "<=")
    st_spd = evaluate_status(b_spd["typical_label_ms"], 50.0, "<=")

    lines = [
        "# AllerScan v3 Spelling Corrector Benchmark Report",
        "",
        f"> Generated from `reports/spelling_benchmark_results.json` by `tools/spelling_benchmark.py` (`docs/spelling.md`).",
        f"> **Date:** {res['timestamp']} | **Machine:** {res.get('machine', 'unknown')}",
        "",
        "## 1. Executive Summary (Computed PASS / FAIL)",
        "",
        "| Metric | Acceptance Target | Baseline (Uncorrected / Simple Fuzzy) | Layered Corrector (Applied) | Status |",
        "|---|---:|---:|---:|---|",
        f"| **End-to-End Clean Precision / Recall** | >= 95.0% prec | {va['e2e_clean']['precision']*100:.1f}% / {va['e2e_clean']['recall']*100:.1f}% | **{e2e_c['precision']*100:.1f}% / {e2e_c['recall']*100:.1f}%** | **{st_clean_prec}** |",
        f"| **End-to-End 1-Edit Recall** | >= 90.0% | {va['e2e_rate_1']['recall']*100:.1f}% | **{e2e_1['recall']*100:.1f}%** (+prompts: {e2e_1['recall_including_prompts']*100:.1f}%) | **{st_r1}** |",
        f"| **End-to-End 1-Edit Precision** | >= 90.0% | {va['e2e_rate_1']['precision']*100:.1f}% | **{e2e_1['precision']*100:.1f}%** (TP={e2e_1['true_positives_applied']}, FP={e2e_1['false_positives_applied']}) | **{st_p1}** |",
        f"| **End-to-End 2-Edit Recall** | >= 80.0% | {va['e2e_rate_2']['recall']*100:.1f}% | **{e2e_2['recall']*100:.1f}%** (+prompts: {e2e_2['recall_including_prompts']*100:.1f}%) | **{st_r2}** |",
        f"| **End-to-End 2-Edit Precision** | >= 85.0% | {va['e2e_rate_2']['precision']*100:.1f}% | **{e2e_2['precision']*100:.1f}%** (TP={e2e_2['true_positives_applied']}, FP={e2e_2['false_positives_applied']}) | **{st_p2}** |",
        f"| **Harmful Correction Rate** | 0.00% | {va['negative_set']['harmful_rate']*100:.2f}% ({va['negative_set']['harmful_corrections']}/{va['negative_set']['total']}) | **{b_neg['harmful_rate']*100:.2f}% ({b_neg['harmful_corrections']}/{b_neg['total']})** | **{st_harm}** |",
        f"| **Silent Miss Rate (Disjoint Held-Out)** | <= 3.0% | {va['held_out_misspellings']['silent_miss_rate']*100:.1f}% | **{b_held['silent_miss_rate']*100:.1f}% ({b_held['silent_misses']}/{b_held['total']})** | **{st_silent}** |",
        f"| **Typical Label Latency** | <= 50.0 ms | N/A | **{b_spd['typical_label_ms']} ms** | **{st_spd}** |",
        "",
        f"Weighted held-out cost (`10*silent + 10*harmful + 1*possible`): Baseline `{va['cost_score_held_out']:.1f}` vs Layered `{vb['cost_score_held_out']:.1f}`.",
        "",
        "## 2. Token-Level Misspelling Benchmark (Disjoint Word Split)",
        "",
        f"- Disjoint held-out share: **{sp.get('held_out_cases_disjoint', b_held['total'])} / {sp.get('total_cases', vb['all_misspellings']['total'])} ({sp.get('held_out_share_pct', 0.0)}%)** "
        f"(overlap targets excluded from held-out: `{', '.join(sp.get('overlap_targets_removed', [])) or 'none'}`).",
        "",
        "| Split Group | Total Cases | Corrected | Possible Prompt | Silent Misses | Accuracy | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group_name, label in [
        ("held_out_misspellings", "Disjoint Held-Out Words"),
        ("train_misspellings", "Train Words"),
        ("all_misspellings", "All Cases Combined"),
    ]:
        m = vb[group_name]
        lines.append(
            f"| **{label}** | {m['total']} | {m['corrected']} | {m['possible']} | {m['silent_misses']} | "
            f"{m['accuracy']*100:.1f}% | {m['coverage']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Scanned OCR & Run-Together Sets",
        "",
        "| Suite | Total | Corrected | Possible Prompt | Silent Misses | Accuracy | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Scanned OCR Tokens (`scanned_set`)** | {b_scan['total']} | {b_scan['corrected']} | {b_scan['possible']} | {b_scan['silent_misses']} | {b_scan['accuracy']*100:.1f}% | {b_scan['coverage']*100:.1f}% |",
        f"| **Run-Together / Split (`run_together_set`)** | {b_rt['total']} | {b_rt['corrected']} | 0 | {b_rt['total'] - b_rt['corrected']} | {b_rt['accuracy']*100:.1f}% | {b_rt['accuracy']*100:.1f}% |",
        "",
        "## 4. Possible-Allergen Prompts (Reported Separately from Applied Detections)",
        "",
        f"- Clean labels: prompted TP = `{e2e_c['prompted_true_positives']}`, prompted FP = `{e2e_c['prompted_false_positives']}`",
        f"- 1-edit labels: prompted TP = `{e2e_1['prompted_true_positives']}`, prompted FP = `{e2e_1['prompted_false_positives']}`",
        f"- 2-edit labels: prompted TP = `{e2e_2['prompted_true_positives']}`, prompted FP = `{e2e_2['prompted_false_positives']}`",
        "",
        "## 5. Latency",
        f"- Typical pack label (~{b_spd['typical_label_words']} words): `{b_spd['typical_label_ms']} ms` (Target <= 50 ms: **{st_spd}**)",
        f"- Long ingredient list (~{b_spd['long_label_words']} words): `{b_spd['long_label_ms']} ms`",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AllerScan v3 spelling corrector benchmark suite")
    ap.add_argument("--json", type=Path, default=None, help="Optional explicit JSON export path")
    ap.add_argument("--md", type=Path, default=None, help="Optional explicit Markdown export path")
    args = ap.parse_args()
    run_benchmark(export_json=args.json, export_md=args.md)
