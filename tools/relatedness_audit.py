#!/usr/bin/env python3
"""
Audit disagreements between clinical cross-reactivity links (src/cross_reactivity.py)
and protein-family feature flags (src/allergen_kb.py).

Writes reports/relatedness_audit.csv and prints summary counts:
  - high_protein_low_link: unordered pairs sharing >= 3 protein families with max(P[a,b], P[b,a]) < 0.20
  - low_protein_high_link: ordered pairs sharing <= 1 protein family with P[a,b] >= 0.50
  - zero_shared_cross_diff_group: ordered pairs with P[a,b] >= 0.20, 0 shared proteins, different food groups

Usage:
    python tools/relatedness_audit.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import allergen_kb as kb
import cross_reactivity as xr

OUT_CSV = ROOT / "reports" / "relatedness_audit.csv"


def run_audit(write_csv: bool = True) -> dict:
    keys = xr.KEYS
    P = xr.P_matrix()
    prot_sets = {k: set(kb.proteins_of(k)) for k in keys}
    groups = {k: kb.group_of(k) for k in keys}

    rows = []
    high_prot_low_link = 0
    low_prot_high_link = 0
    zero_prot_cross_diff_group = []

    n = len(keys)
    # 1. Unordered pairs: >= 3 shared proteins, both links < CROSS_LINK_THRESHOLD
    for i in range(n):
        a = keys[i]
        for j in range(i + 1, n):
            b = keys[j]
            shared = sorted(prot_sets[a] & prot_sets[b])
            p_ab = float(P[i, j])
            p_ba = float(P[j, i])
            if len(shared) >= 3 and max(p_ab, p_ba) < xr.CROSS_LINK_THRESHOLD:
                high_prot_low_link += 1
                rows.append({
                    "category": "high_protein_low_link",
                    "allergen_a": a,
                    "allergen_b": b,
                    "group_a": groups[a],
                    "group_b": groups[b],
                    "link_a_to_b": round(p_ab, 4),
                    "link_b_to_a": round(p_ba, 4),
                    "shared_protein_count": len(shared),
                    "shared_proteins": ";".join(shared),
                    "evidence_a_to_b": xr.pair_evidence(a, b),
                })

    # 2. Ordered pairs: <= 1 shared protein, link >= 0.50
    # 3. Ordered pairs: 0 shared proteins, different groups, link >= 0.20
    for i in range(n):
        a = keys[i]
        for j in range(n):
            if i == j:
                continue
            b = keys[j]
            shared = sorted(prot_sets[a] & prot_sets[b])
            p_ab = float(P[i, j])
            p_ba = float(P[j, i])
            if len(shared) <= 1 and p_ab >= 0.50:
                low_prot_high_link += 1
                rows.append({
                    "category": "low_protein_high_link",
                    "allergen_a": a,
                    "allergen_b": b,
                    "group_a": groups[a],
                    "group_b": groups[b],
                    "link_a_to_b": round(p_ab, 4),
                    "link_b_to_a": round(p_ba, 4),
                    "shared_protein_count": len(shared),
                    "shared_proteins": ";".join(shared),
                    "evidence_a_to_b": xr.pair_evidence(a, b),
                })
            if len(shared) == 0 and groups[a] != groups[b] and p_ab >= xr.CROSS_LINK_THRESHOLD:
                zero_prot_cross_diff_group.append((a, b, round(p_ab, 4), xr.pair_evidence(a, b)))
                rows.append({
                    "category": "zero_protein_cross_diff_group",
                    "allergen_a": a,
                    "allergen_b": b,
                    "group_a": groups[a],
                    "group_b": groups[b],
                    "link_a_to_b": round(p_ab, 4),
                    "link_b_to_a": round(p_ba, 4),
                    "shared_protein_count": 0,
                    "shared_proteins": "",
                    "evidence_a_to_b": xr.pair_evidence(a, b),
                })

    if write_csv:
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "category", "allergen_a", "allergen_b", "group_a", "group_b",
            "link_a_to_b", "link_b_to_a", "shared_protein_count",
            "shared_proteins", "evidence_a_to_b",
        ]
        with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    return {
        "n_allergens": n,
        "high_protein_low_link_unordered": high_prot_low_link,
        "low_protein_high_link_ordered": low_prot_high_link,
        "zero_protein_cross_diff_group_ordered": zero_prot_cross_diff_group,
        "total_audit_rows": len(rows),
        "csv_path": str(OUT_CSV),
    }


if __name__ == "__main__":
    summary = run_audit(write_csv=True)
    print(f"Allergens audited: {summary['n_allergens']}")
    print(f"Unordered pairs (>=3 shared proteins, both links < 0.20): {summary['high_protein_low_link_unordered']}")
    print(f"Ordered pairs   (<=1 shared protein,  link >= 0.50):      {summary['low_protein_high_link_ordered']}")
    print(f"Ordered pairs   (0 shared proteins, diff group, >= 0.20): {summary['zero_protein_cross_diff_group_ordered']}")
    print(f"Wrote {summary['total_audit_rows']} rows to {summary['csv_path']}")
