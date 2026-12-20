# Spelling Correction & Vocabulary

> Auto-generated from `src/spelling_corrector.py:SpellingConfig` and `data/spelling/` via `python tools/gen_spelling_doc.py`.

**Module:** `src/spelling_corrector.py`
**Vocabulary:** `data/spelling/`
**Protected Words:** `data/spelling/protected_words.json` (10,902 words)

AllerScan's spelling corrector is a single safety-asymmetric engine shared by typed ingredients, OCR scanner output, product search, and typed allergen names.

---

## 1. Operating Modes

### Typed Mode (`mode="typed"`)
- **Use:** Text entered or pasted into the ingredient text box.
- **Typical errors:** Adjacent QWERTY-key slips, transpositions (`whaet`), doubled/dropped letters (`peenut`, `shrimpp`, `allmonds`), hyphenated compounds (`whaet-flour`), and phonetic spellings (`casien`, `glutten`, `pinut`).
- **Policy:**
  - Confident single winner (`score >= 0.68`, margin `>= 0.12` over runner-up) is corrected and shown in the UI (`Spelling fixed: mlik -> milk`).
  - Ambiguity involving allergens (e.g. `cashw` -> possible cashew) is never auto-applied; it is shown as **Possible allergen (spelling unclear)** with explicit Yes/No confirmation buttons.
  - Protected words and known real words are never rewritten into allergens.

### Scanned Mode (`mode="scanned"`)
- **Use:** Text extracted by OCR from physical food packaging labels.
- **Typical errors:** Digit-to-letter (`0`/`o`, `1`/`l`/`i`, `5`/`s`, `8`/`b`, `3`/`e`), split/joined glyphs (`rn`/`m`, `cl`/`d`, `vv`/`w`), and line-wrapped tokens.
- **Policy:** Uses `confident_threshold_scanned = 0.65` and `margin_threshold_scanned = 0.1` with `min_token_len_scanned = 3` (2-letter words are never auto-corrected).

### Name Mode (`suggest_name()`)
- **Use:** Single typed allergen names in profile setup (`src/term_resolver.py`).
- **Policy:**
  - Never auto-accepts corrections. Returns up to 3 ranked suggestions (`Did you mean ...?`).
  - Uses `name_mode_threshold_short = 0.85` and `name_mode_threshold_long = 0.8`.
  - Enforces a 4-letter floor, first-letter/confusable rule, protected-word guard, and known-word guard.

---

## 2. Thresholds & Cost Parameters (`SpellingConfig`)

Generated directly from `src/spelling_corrector.py:SpellingConfig`:

| `SpellingConfig` Field | Value | Description |
|---|---:|---|
| `max_edit_distance_short` | `1` | Edit-distance cap for words <= 5 letters |
| `max_edit_distance_long` | `2` | Edit-distance cap for words > 5 letters |
| `min_token_len` | `4` | Minimum unknown-token length to correct (typed / name mode) |
| `min_token_len_scanned` | `3` | Minimum unknown-token length in scanned mode |
| `cost_adjacent_key` | `0.6` | QWERTY-neighbor substitution cost |
| `cost_transposition` | `0.7` | Adjacent-letter transposition cost (checked before base edits) |
| `cost_double_dropped` | `0.6` | Doubled or dropped duplicate-letter cost |
| `cost_phonetic_swap` | `0.6` | Phonetic pair swap cost (`ph`/`f`, `c`/`k`, `ie`/`ei`) |
| `cost_scanner_confusion` | `0.4` | OCR glyph-confusion cost (`rn`/`m`, `cl`/`d`, `0`/`o`, `1`/`l`) |
| `cost_base_edit` | `1.0` | Base Levenshtein insertion/deletion/substitution cost |
| `confident_threshold_typed` | `0.68` | Minimum normalized score for confident correction in typed mode |
| `confident_threshold_scanned` | `0.65` | Minimum normalized score for confident correction in scanned mode |
| `margin_threshold_typed` | `0.12` | Required score margin over runner-up in typed mode |
| `margin_threshold_scanned` | `0.1` | Required score margin over runner-up in scanned mode |
| `name_mode_threshold_short` | `0.85` | Similarity threshold for short profile names |
| `name_mode_threshold_long` | `0.8` | Similarity threshold for longer profile names |
| `allergen_prior_floor` | `250.0` | Minimum smoothed frequency prior for allergen vocabulary entries |
| `max_input_length` | `50000` | Maximum input text length processed by `correct_text` |
| `max_token_len_correct` | `40` | Per-token length cap for edit correction |
| `max_token_len_segment` | `60` | Per-token length cap for glued-word segmentation |
| `max_time_ms` | `200.0` | Total time budget (ms) before setting `spelling_skipped=True` |
| `max_corrected_tokens` | `100` | Maximum corrected tokens per call |
| `known_word_freq_floor` | `10` | Minimum unigram count for known-word guard |

---

## 3. Vocabulary Sources & Licensing

| Component | Description | License / Citation |
|---|---|---|
| **Open Food Facts Ingredients Taxonomy** | 6,695 ingredient concepts (`data/openfoodfacts_ingredients.json`). | **ODbL v1.0** — Open Food Facts contributors. Cached offline; never fetched at runtime. |
| **AllerScan Allergen Knowledge Base** | Canonical allergen keys and synonyms (`src/name_mapping.json`), hidden derivatives (`src/nlp_parser.py`). | Internal AllerScan Knowledge Base |
| **Food Additive Database** | 35 additive classes, E-numbers, INS codes, US names, and 19-language synonyms (`data/additive_warnings.json`). | Internal AllerScan Additives Database |
| **Protected Word List** | 10,902 real English/culinary words (`data/spelling/protected_words.json`). | Internal AllerScan Lexicons |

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

- **Allergen Terms:** 2,009
- **Allergen Single Words:** 916
- **Additive Terms:** 370
- **Harmless Words:** 7,812
- **Unigram Frequency Entries:** 5,050
- **Bigram Context Entries:** 1,575
- **Protected Words:** 10,902
