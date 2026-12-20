#!/usr/bin/env python3
"""
Generate docs/spelling.md directly from SpellingConfig and live spelling_vocab.json (Phase 12 / B-M22).

Prevents drift between code thresholds/field names and documentation.

Usage:
    python tools/gen_spelling_doc.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = ROOT / "data"
DOCS = ROOT / "docs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from spelling_corrector import SpellingConfig


def render_spelling_doc() -> str:
    cfg = SpellingConfig()
    sv = json.loads((DATA / "spelling" / "spelling_vocab.json").read_text(encoding="utf-8"))
    protected = json.loads((DATA / "spelling" / "protected_words.json").read_text(encoding="utf-8"))
    off_raw = json.loads((DATA / "openfoodfacts_ingredients.json").read_text(encoding="utf-8"))
    add_raw = json.loads((DATA / "additive_warnings.json").read_text(encoding="utf-8"))
    n_add = len(add_raw.get("additives", add_raw) if isinstance(add_raw, dict) else add_raw)

    return f"""# Spelling Correction & Vocabulary

> Auto-generated from `src/spelling_corrector.py:SpellingConfig` and `data/spelling/` via `python tools/gen_spelling_doc.py`.

**Module:** `src/spelling_corrector.py`
**Vocabulary:** `data/spelling/`
**Protected Words:** `data/spelling/protected_words.json` ({len(protected):,} words)

AllerScan's spelling corrector is a single safety-asymmetric engine shared by typed ingredients, OCR scanner output, product search, and typed allergen names.

---

## 1. Operating Modes

### Typed Mode (`mode="typed"`)
- **Use:** Text entered or pasted into the ingredient text box.
- **Typical errors:** Adjacent QWERTY-key slips, transpositions (`whaet`), doubled/dropped letters (`peenut`, `shrimpp`, `allmonds`), hyphenated compounds (`whaet-flour`), and phonetic spellings (`casien`, `glutten`, `pinut`).
- **Policy:**
  - Confident single winner (`score >= {cfg.confident_threshold_typed}`, margin `>= {cfg.margin_threshold_typed}` over runner-up) is corrected and shown in the UI (`Spelling fixed: mlik -> milk`).
  - Ambiguity involving allergens (e.g. `cashw` -> possible cashew) is never auto-applied; it is shown as **Possible allergen (spelling unclear)** with explicit Yes/No confirmation buttons.
  - Protected words and known real words are never rewritten into allergens.

### Scanned Mode (`mode="scanned"`)
- **Use:** Text extracted by OCR from physical food packaging labels.
- **Typical errors:** Digit-to-letter (`0`/`o`, `1`/`l`/`i`, `5`/`s`, `8`/`b`, `3`/`e`), split/joined glyphs (`rn`/`m`, `cl`/`d`, `vv`/`w`), and line-wrapped tokens.
- **Policy:** Uses `confident_threshold_scanned = {cfg.confident_threshold_scanned}` and `margin_threshold_scanned = {cfg.margin_threshold_scanned}` with `min_token_len_scanned = {cfg.min_token_len_scanned}` (2-letter words are never auto-corrected).

### Name Mode (`suggest_name()`)
- **Use:** Single typed allergen names in profile setup (`src/term_resolver.py`).
- **Policy:**
  - Never auto-accepts corrections. Returns up to 3 ranked suggestions (`Did you mean ...?`).
  - Uses `name_mode_threshold_short = {cfg.name_mode_threshold_short}` and `name_mode_threshold_long = {cfg.name_mode_threshold_long}`.
  - Enforces a 4-letter floor, first-letter/confusable rule, protected-word guard, and known-word guard.

---

## 2. Thresholds & Cost Parameters (`SpellingConfig`)

Generated directly from `src/spelling_corrector.py:SpellingConfig`:

| `SpellingConfig` Field | Value | Description |
|---|---:|---|
| `max_edit_distance_short` | `{cfg.max_edit_distance_short}` | Edit-distance cap for words <= 5 letters |
| `max_edit_distance_long` | `{cfg.max_edit_distance_long}` | Edit-distance cap for words > 5 letters |
| `min_token_len` | `{cfg.min_token_len}` | Minimum unknown-token length to correct (typed / name mode) |
| `min_token_len_scanned` | `{cfg.min_token_len_scanned}` | Minimum unknown-token length in scanned mode |
| `cost_adjacent_key` | `{cfg.cost_adjacent_key}` | QWERTY-neighbor substitution cost |
| `cost_transposition` | `{cfg.cost_transposition}` | Adjacent-letter transposition cost (checked before base edits) |
| `cost_double_dropped` | `{cfg.cost_double_dropped}` | Doubled or dropped duplicate-letter cost |
| `cost_phonetic_swap` | `{cfg.cost_phonetic_swap}` | Phonetic pair swap cost (`ph`/`f`, `c`/`k`, `ie`/`ei`) |
| `cost_scanner_confusion` | `{cfg.cost_scanner_confusion}` | OCR glyph-confusion cost (`rn`/`m`, `cl`/`d`, `0`/`o`, `1`/`l`) |
| `cost_base_edit` | `{cfg.cost_base_edit}` | Base Levenshtein insertion/deletion/substitution cost |
| `confident_threshold_typed` | `{cfg.confident_threshold_typed}` | Minimum normalized score for confident correction in typed mode |
| `confident_threshold_scanned` | `{cfg.confident_threshold_scanned}` | Minimum normalized score for confident correction in scanned mode |
| `margin_threshold_typed` | `{cfg.margin_threshold_typed}` | Required score margin over runner-up in typed mode |
| `margin_threshold_scanned` | `{cfg.margin_threshold_scanned}` | Required score margin over runner-up in scanned mode |
| `name_mode_threshold_short` | `{cfg.name_mode_threshold_short}` | Similarity threshold for short profile names |
| `name_mode_threshold_long` | `{cfg.name_mode_threshold_long}` | Similarity threshold for longer profile names |
| `allergen_prior_floor` | `{cfg.allergen_prior_floor}` | Minimum smoothed frequency prior for allergen vocabulary entries |
| `max_input_length` | `{cfg.max_input_length}` | Maximum input text length processed by `correct_text` |
| `max_token_len_correct` | `{cfg.max_token_len_correct}` | Per-token length cap for edit correction |
| `max_token_len_segment` | `{cfg.max_token_len_segment}` | Per-token length cap for glued-word segmentation |
| `max_time_ms` | `{cfg.max_time_ms}` | Total time budget (ms) before setting `spelling_skipped=True` |
| `max_corrected_tokens` | `{cfg.max_corrected_tokens}` | Maximum corrected tokens per call |
| `known_word_freq_floor` | `{cfg.known_word_freq_floor}` | Minimum unigram count for known-word guard |

---

## 3. Vocabulary Sources & Licensing

| Component | Description | License / Citation |
|---|---|---|
| **Open Food Facts Ingredients Taxonomy** | {len(off_raw):,} ingredient concepts (`data/openfoodfacts_ingredients.json`). | **ODbL v1.0** — Open Food Facts contributors. Cached offline; never fetched at runtime. |
| **AllerScan Allergen Knowledge Base** | Canonical allergen keys and synonyms (`src/name_mapping.json`), hidden derivatives (`src/nlp_parser.py`). | Internal AllerScan Knowledge Base |
| **Food Additive Database** | {n_add} additive classes, E-numbers, INS codes, US names, and 19-language synonyms (`data/additive_warnings.json`). | Internal AllerScan Additives Database |
| **Protected Word List** | {len(protected):,} real English/culinary words (`data/spelling/protected_words.json`). | Internal AllerScan Lexicons |

---

## 4. Rebuilding & Syncing the Vocabulary

```bash
# Full rebuild from taxonomies and allergen KB
python tools/build_spelling_vocab.py

# Sync manual edits from frequency_dictionary.txt / bigram_dictionary.txt into spelling_vocab.json
python tools/build_spelling_dicts.py
python tools/build_spelling_dicts.py --check
```

### Current Vocabulary Counts

- **Allergen Terms:** {len(sv.get('allergens', {})):,}
- **Allergen Single Words:** {len(sv.get('allergen_single_words', [])):,}
- **Additive Terms:** {len(sv.get('additives', {})):,}
- **Harmless Words:** {len(sv.get('harmless_words', [])):,}
- **Unigram Frequency Entries:** {len(sv.get('unigram_counts', {})):,}
- **Bigram Context Entries:** {len(sv.get('bigram_counts', {})):,}
- **Protected Words:** {len(protected):,}
"""


if __name__ == "__main__":
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "spelling.md"
    out.write_text(render_spelling_doc(), encoding="utf-8")
    print(f"Wrote {out}")
