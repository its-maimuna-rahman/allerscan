#!/usr/bin/env python3
"""
Count every factual repository claim directly from source data and write
docs/CLAIMS.md and docs/claims.json (Phase 12 / A-M11).

Never type numbers by hand — run this script after any data/code change.

Usage:
    python tools/count_claims.py
"""
from __future__ import annotations

import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = ROOT / "data"
DOCS = ROOT / "docs"
TESTS = ROOT / "tests"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import allergen_kb as kb


def _count_pytest_functions() -> int:
    total = 0
    for tf in sorted(TESTS.glob("test_*.py")):
        try:
            tree = ast.parse(tf.read_text(encoding="utf-8"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                total += 1
    return total


def collect_claims() -> dict:
    # 1. Allergens
    all_allergens = kb.all_allergens()
    profile_only = sorted(kb.PROFILE_MATCH_ONLY_ALLERGENS)
    model_allergens = [a for a in all_allergens if a not in kb.PROFILE_MATCH_ONLY_ALLERGENS]

    # 2. Languages
    stmt_phrases = json.loads((DATA / "translation" / "statement_phrases.json").read_text(encoding="utf-8"))
    languages = sorted(stmt_phrases.keys())

    # 3. Protected words & OFF concepts
    protected_words = json.loads((DATA / "spelling" / "protected_words.json").read_text(encoding="utf-8"))
    off_raw = json.loads((DATA / "openfoodfacts_ingredients.json").read_text(encoding="utf-8"))
    off_concepts = len(off_raw) if isinstance(off_raw, (dict, list)) else 0

    # 4. Additives
    add_raw = json.loads((DATA / "additive_warnings.json").read_text(encoding="utf-8"))
    additives_list = add_raw.get("additives", add_raw) if isinstance(add_raw, dict) else add_raw
    tier_counts = Counter(int(a.get("tier", 3)) for a in additives_list)

    # 5. Typed aliases & groups
    ta_raw = json.loads((SRC / "typed_aliases.json").read_text(encoding="utf-8"))
    typed_aliases_count = len(ta_raw.get("typed_aliases", {}))
    group_aliases_count = len(ta_raw.get("groups", {}))
    distinct_groups = sorted({g.get("display_name", k) for k, g in ta_raw.get("groups", {}).items()})

    # 6. Spelling vocab metadata sync
    sv_path = DATA / "spelling" / "spelling_vocab.json"
    sv = json.loads(sv_path.read_text(encoding="utf-8"))
    if "metadata" in sv and isinstance(sv["metadata"], dict):
        if sv["metadata"].get("canonical_allergen_count") != len(all_allergens):
            sv["metadata"]["canonical_allergen_count"] = len(all_allergens)
            sv_path.write_text(json.dumps(sv, indent=2, ensure_ascii=False), encoding="utf-8")

    # 7. Multilingual glossary stats
    glossary = json.loads((DATA / "translation" / "multilingual_glossary.json").read_text(encoding="utf-8"))
    per_lang: dict[str, dict] = {}
    lang_recs = defaultdict(list)
    all_glossary_allergen_keys = set()
    for rec in glossary:
        lang_recs[rec.get("language", "unknown")].append(rec)
        ck = rec.get("canonical_key", "")
        if ck and ck != "ingredient_not_allergen":
            res = kb.canonicalize_key(ck)
            if res and res[0] == "allergen":
                all_glossary_allergen_keys.add(res[1])
            elif res and res[0] == "group":
                all_glossary_allergen_keys.update(res[2])

    for lang in languages:
        recs = lang_recs.get(lang, [])
        n_total = len(recs)
        n_harmless = sum(1 for r in recs if r.get("canonical_key") == "ingredient_not_allergen")
        n_allergen = n_total - n_harmless
        n_reviewed = sum(1 for r in recs if r.get("reviewed") is True)
        cov_keys = set()
        for r in recs:
            ck = r.get("canonical_key", "")
            if ck and ck != "ingredient_not_allergen":
                res = kb.canonicalize_key(ck)
                if res and res[0] == "allergen":
                    cov_keys.add(res[1])
        per_lang[lang] = {
            "total": n_total,
            "allergen_records": n_allergen,
            "harmless_records": n_harmless,
            "harmless_share_pct": round(100.0 * n_harmless / n_total, 1) if n_total else 0.0,
            "reviewed": n_reviewed,
            "distinct_allergens_covered": len(cov_keys),
        }

    # 8. Test functions
    test_func_count = _count_pytest_functions()

    claims = {
        "languages_count": len(languages),
        "languages": languages,
        "canonical_allergens_total": len(all_allergens),
        "model_trained_allergens_v2": len(model_allergens),
        "profile_match_only_allergens": profile_only,
        "protected_words_count": len(protected_words),
        "off_concepts_count": off_concepts,
        "additives_total": len(additives_list),
        "additives_by_tier": {
            "tier_1": tier_counts.get(1, 0),
            "tier_2": tier_counts.get(2, 0),
            "tier_3": tier_counts.get(3, 0),
        },
        "typed_aliases_count": typed_aliases_count,
        "group_aliases_count": group_aliases_count,
        "distinct_groups_count": len(distinct_groups),
        "distinct_groups": distinct_groups,
        "spelling_vocab": {
            "allergen_terms": len(sv.get("allergens", {})),
            "allergen_single_words": len(sv.get("allergen_single_words", [])),
            "additive_terms": len(sv.get("additives", {})),
            "harmless_words": len(sv.get("harmless_words", [])),
            "unigram_counts": len(sv.get("unigram_counts", {})),
            "bigram_counts": len(sv.get("bigram_counts", {})),
        },
        "glossary_total_records": len(glossary),
        "glossary_allergen_coverage_count": len(all_glossary_allergen_keys),
        "glossary_per_language": per_lang,
        "test_functions_count": test_func_count,
    }
    return claims


def write_claims(claims: dict) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "claims.json").write_text(json.dumps(claims, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# AllerScan v3 — Generated Repository Claims (`docs/CLAIMS.md`)",
        "",
        "> Auto-generated by `python tools/count_claims.py`. Do not edit numbers by hand.",
        "",
        "## Core Counts",
        "",
        "| Metric | Value | Source |",
        "|---|---:|---|",
        f"| Supported languages | **{claims['languages_count']}** | `data/translation/statement_phrases.json` |",
        f"| Canonical allergens in KB | **{claims['canonical_allergens_total']}** ({claims['model_trained_allergens_v2']} in v2 model + {len(claims['profile_match_only_allergens'])} profile-match-only) | `src/allergen_kb.py` |",
        f"| Protected real words | **{claims['protected_words_count']:,}** | `data/spelling/protected_words.json` |",
        f"| Open Food Facts ingredient concepts | **{claims['off_concepts_count']:,}** | `data/openfoodfacts_ingredients.json` |",
        f"| Food additive classes | **{claims['additives_total']}** (Tier 1: {claims['additives_by_tier']['tier_1']}, Tier 2: {claims['additives_by_tier']['tier_2']}, Tier 3: {claims['additives_by_tier']['tier_3']}) | `data/additive_warnings.json` |",
        f"| Typed aliases | **{claims['typed_aliases_count']}** | `src/typed_aliases.json` |",
        f"| Group expansions | **{claims['group_aliases_count']} aliases for {claims['distinct_groups_count']} groups** | `src/typed_aliases.json` |",
        f"| Multilingual glossary total records | **{claims['glossary_total_records']:,}** | `data/translation/multilingual_glossary.json` |",
        f"| Glossary allergen coverage | **{claims['glossary_allergen_coverage_count']} of {claims['canonical_allergens_total']}** canonical allergens (remainder rely on translation + English parser) | `data/translation/multilingual_glossary.json` |",
        f"| Test functions defined | **{claims['test_functions_count']}** | `tests/test_*.py` |",
        "",
        "## Multilingual Glossary Records by Language",
        "",
        "| Language | Total Records | Allergen Records | Harmless Records | Harmless Share | Reviewed | Distinct Allergens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lang, st_d in claims["glossary_per_language"].items():
        lines.append(
            f"| `{lang}` | {st_d['total']:,} | {st_d['allergen_records']:,} | "
            f"{st_d['harmless_records']:,} | {st_d['harmless_share_pct']:.1f}% | "
            f"{st_d['reviewed']:,} | {st_d['distinct_allergens_covered']} |"
        )
    lines.append("")
    (DOCS / "CLAIMS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    c = collect_claims()
    write_claims(c)
    print(f"Wrote docs/CLAIMS.md and docs/claims.json ({c['languages_count']} langs, "
          f"{c['canonical_allergens_total']} allergens, {c['glossary_total_records']:,} glossary records, "
          f"{c['additives_total']} additives, {c['test_functions_count']} test functions)")
