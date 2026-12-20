# AllerScan v3 — Known Limits

This file records every limit that cannot be fully closed by code alone (retrain-dependent items, machine-generated multilingual entries needing native-speaker review, optional packages, or environment limits).

## 1. Multilingual Glossary & Native-Speaker Review (Phase 5: A-H4, B-C2)

- All newly generated morphological inflections, coverage-floor entries, and Open Food Facts taxonomy pulls in `data/translation/multilingual_glossary.json` are explicitly tagged `"reviewed": false` and `"review": "needs_native_review"` (or `"unreviewed"` for OFF taxonomy rows). We do **not** claim native-speaker review for these entries.
- Per-language record counts in `data/translation/multilingual_glossary.json` (total: 36,050):
  - `en`: 5,786 total / 3,296 harmless / 5,786 unreviewed
  - `fr`: 5,231 total / 3,109 harmless / 5,231 unreviewed
  - `it`: 4,792 total / 2,603 harmless / 4,792 unreviewed
  - `de`: 4,033 total / 2,381 harmless / 4,033 unreviewed
  - `es`: 3,272 total / 1,916 harmless / 3,272 unreviewed
  - `pt`: 2,062 total / 1,338 harmless / 2,062 unreviewed
  - `ru`: 1,483 total / 947 harmless / 1,483 unreviewed
  - `ja`: 1,429 total / 938 harmless / 1,429 unreviewed
  - `zh-CN`: 1,147 total / 987 harmless / 1,147 unreviewed
  - `zh-TW`: 1,117 total / 989 harmless / 1,117 unreviewed
  - `ar`: 1,000 total / 669 harmless / 1,000 unreviewed
  - `ko`: 947 total / 637 harmless / 947 unreviewed
  - `tr`: 794 total / 512 harmless / 794 unreviewed
  - `id`: 688 total / 446 harmless / 688 unreviewed
  - `th`: 588 total / 378 harmless / 588 unreviewed
  - `ms`: 484 total / 288 harmless / 484 unreviewed
  - `hi`: 483 total / 296 harmless / 483 unreviewed
  - `bn`: 439 total / 217 harmless / 310 unreviewed (129 Bengali entries reviewed)
  - `ur`: 275 total / 143 harmless / 275 unreviewed
- **Lower-resource harmless vocabulary ceiling (`bn`, `hi`, `ur`, `th`, `id`, `ms`):** The bundled offline `data/openfoodfacts_ingredients.json` taxonomy contains fewer than 500 harmless entries for `bn`, `hi`, `ur`, `th`, `id`, and `ms`. We supplemented all 19 languages with core culinary staples so common 15-ingredient clean labels reach `VERIFIED` in all 19 languages, while unusual regional non-allergen words outside the offline taxonomy will fail safely (`PARTLY_VERIFIED` or `COULD_NOT_VERIFY`) until expanded from an online OFF taxonomy pull or native curation.

## 2. Optional Neural Translation Route (Phase 5: B-L8)

- Neural machine translation (`Helsinki-NLP/opus-mt-*`) is **off by default** (`enable_neural=False`, Decision 13).
- Optional dependencies (`transformers`, `sentencepiece`) are listed in `requirements-neural.txt` and are not installed in the default environment. Without them, Route B runs offline glossary translation (honestly reported as 1 source `glossary`, never `both_independent`), and the Scan tab's "Translation engine status" expander reports this explicitly.

## 3. Native Additive Names (`names_i18n`, Phase 6: B-M5)

- All 35 additive records in `data/additive_warnings.json` carry native names across all 19 supported languages marked `"names_i18n_review": "needs_native_review"`. Native-speaker review is still needed to verify regional chemical terminology.

## 4. Optional Barcode Decoder (`zxing-cpp`, Phase 7: A-M16)

- `src/photo_scanner.py` uses `zxing-cpp` as its primary barcode decoder when installed, with OpenCV `BarcodeDetector` and a pure-Python 1D scanline EAN-13 fallback.
- Because `zxing-cpp` is not installed in the default offline environment, EAN-13 / UPC-A barcodes work out of the box across 100–1600+ px, 0-margin close-ups, and 90° rotations, while Code128 / Code39 live decoding requires `pip install zxing-cpp`.

## 5. Retrain-Dependent Items (`[RETRAIN]`)

- Per Rule R5, `training/train_model.py` and `training/generate_dataset.py` are not executed during v3 code delivery. The shipped `src/allergy_model.joblib` remains the v2 143-allergen artifact (loaded cleanly on CPU via `device="cpu"` override and safeguarded by `apply_rating_guard`, `decide_severity`, `sanitize_profile`, and `profile_match_only` mode).
- Retraining via `RETRAIN.md` activates the v3 training-side improvements: `cocoa`/`duck`/`goose` full model coverage (A-C3, A-H8), portable `models/` `.ubj`/`.cbm`/`.txt` + `artifact_meta.json` (A-H2), `CROSS_LINK_THRESHOLD=0.20` feature counting & `max_linked_rating` (A-H10, A-M10), refined protein-family flags (A-M6), smooth continuous age curve removing the age-18 spike (A-H12), monotone constraints & >=300 rows/allergen floor & `--eval-variant` out-of-formula test (A-M10, A-L6), C-C1 non-corrupted asthma CSV (`"No asthma"`), and C-M6 person-consistent infant ages & demographic missingness.

## 6. Spelling Benchmark Held-Out Silent Miss Rate (Phase 12: B-H8)

- On the disjoint held-out token misspelling split (`48 / 150 = 32.0%`), the layered spelling corrector achieves **0.00% harmful corrections**, **100.0% 1-edit end-to-end recall/precision**, **97.7% 2-edit recall / 96.5% precision**, **17/17 scanned**, and **12/12 run-together**, while the token-level silent miss rate on extreme 2-edit held-out typos is **6.2% (3 / 48)** vs the `<= 3.0%` target. Per B-H8, this is reported honestly as **FAIL** in the SQLite `spelling_benchmark` report (`python tools/report_cli.py render --type spelling_benchmark`) rather than masked behind a hardcoded checkmark; relaxing edit-distance thresholds further would increase harmful rewrites of real words.

## 7. Fresh Environment & System OCR Packs (Phase 0 & Phase 13: A-H1)

- `tools/check_env.py` confirms all 18 required Python packages from `requirements.txt` are installed in `~/pytorch_env`, `test_phase0_a_h1_top_level_imports_in_requirements` verifies every third-party import in `app.py` and `src/` is declared in `requirements.txt` / `requirements-neural.txt`, and `streamlit run app.py --server.headless true` boots cleanly with `/_stcore/health -> ok`.
- Creating a brand-new blank venv via `pip install -r requirements.txt` from PyPI was not run in this offline environment; verify on an internet-connected machine if deploying fresh.
- Only the English Tesseract pack (`eng`) is installed on this host; scanning non-English labels with Tesseract requires installing the corresponding OS language packs listed in `README.md` (and `tools/check_env.py` flags missing packs explicitly).
