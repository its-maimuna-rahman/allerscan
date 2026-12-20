# Antigravity Implementation Prompt: Move Python-Generated Reports into a Production SQLite Reporting Store

## Role

You are implementing a reporting-storage refactor in the AllerScan repository. Follow this document as the implementation contract. It is written from the current repository state and describes every Python-generated report/artifact, what must remain a JSON/data file, what must move into SQLite, the exact SQLite schema, how each generator must write to it, how reports are rendered on demand, and how to verify the result.

Do not change application/ML behavior. This is a reporting and persistence refactor only.

---

## 1. Mission and Core Principles

AllerScan currently has Python tools that generate report files alongside runtime data assets:

- generated Markdown reports
- generated JSON report payloads
- generated CSV report rows
- generated PNG charts
- runtime JSON/TXT assets used by the app

The target design is:

1. **Structured generated reports live in SQLite**, with history preserved by run.
2. **Runtime/build assets stay as JSON/TXT/CSV/JOBLIB files** and are not duplicated into SQLite.
3. **Rendered Markdown/HTML/CSV are views**, generated on demand from SQLite, not committed generated files.
4. **Binary artifacts (PNGs) stay as files**, never as SQLite BLOBs; SQLite stores their metadata, hashes, paths, and parent report run.
5. **Test fixtures, synthetic inputs, and debug images stay as files** and are out of scope for report rows.
6. **No report overwrites previous runs**. Every generator creates a new `report_runs` row and child rows atomically.
7. The database must be local, zero-extra-dependency, production-safe SQLite using Python's built-in `sqlite3`, migrations, foreign keys, WAL, and transactions.
8. Keep the existing analytical/report content and values exactly equivalent to the current outputs. Do not invent metrics that the current scripts do not compute, except where this document explicitly requires capturing an existing in-memory value (for example per-language test counts and per-case safety results).
9. **User accounts and profiles live in a separate local SQLite database** (`data/users.sqlite3`) with a database-assigned, immutable fixed `user_id`, a login page with login and create-account flows, and an Edit option in the left sidebar. All user information (name, login credentials, sidebar profile fields, allergen sensitivities/ratings, custom allergens, additive sensitivities, and sidebar preferences) is persisted there and updated when edited.
10. The account database and reporting database are independent: login/sidebar code must never read, write, or create `data/reports.sqlite3`, and report generators/CLI must never read, write, or create `data/users.sqlite3`.

---

## 2. Hard Constraints

- Do not modify `flaws.md`, `flaws2.md`, `flaws3.md`, `prompt_for_v3.md`, or this file.
- Do not modify runtime parsing, spelling correction, translation, OCR, ML inference, training algorithms, or data-generation logic.
- Keep all runtime JSON/data files valid and generated with the same semantics.
- The app must still run offline without needing the reports SQLite database. No runtime path should require report DB access.
- Do not store Markdown bodies, report JSON blobs, base64, or binary data in SQLite. Store normalized rows/metrics/provenance and small `metadata_json` only.
- Do not add third-party dependencies; use standard-library `sqlite3`, `json`, `hashlib`, `uuid`, `subprocess` (best-effort git metadata), `pathlib`, etc.
- Preserve existing CLI behavior where it is still meaningful, except that default report file outputs move to SQLite. Explicit export flags may still write files on demand.
- Do not parse existing generated Markdown reports to backfill SQLite. Re-run the updated builders for Markdown-only reports, and import existing structured JSON/CSV for the structured reports.
- Use a **separate** SQLite database for accounts/users: default `data/users.sqlite3`, override `ALLERSCAN_USER_DB`. Do not add user/auth tables to `data/reports.sqlite3`.
- Never store plaintext passwords. Use only standard-library password hashing (`hashlib.pbkdf2_hmac` with a random per-user salt and `hmac.compare_digest`); do not add authentication packages or external services.
- `users.user_id` is assigned by SQLite (`INTEGER PRIMARY KEY AUTOINCREMENT`) and is immutable for the life of the account. Never expose/update/replace it from profile editing; all account-owned rows reference `user_id` with foreign keys.
- The app must require authentication before showing the main AllerScan UI; unauthenticated users see only the login/create-account page. The left sidebar must provide an explicit **Edit** option for updating the name and sidebar profile information in the database.
- Login/account/sidebar persistence must not change parsing, spelling, translation, OCR, ML inference, training, or report-generation behavior/values.

---

## 3. Exact Current Python-Generated Outputs

### 3.1 Report generators that must move to SQLite

| Generator | Current generated outputs | What to do |
|---|---|---|
| `tools/validate_asthma_data.py` | `reports/asthma_validation_report.json` | Move 9 validation checks into SQLite report type `asthma_validation`; stop writing JSON by default. |
| `tools/reproduce_section2.py` | `reports/spelling_before_table.md` | Move the 4 reproduction rows into SQLite report type `spelling_baseline_reproduction`; render Markdown on demand. |
| `tools/build_multilingual_glossary.py` | Runtime assets: `data/translation/multilingual_glossary.json`, `data/translation/statement_phrases.json`. Reports: `reports/bengali_review_sheet.md`, `reports/glossary_coverage_report.md`. | Keep both runtime JSON files. Move both reports into one SQLite report type `glossary_coverage_review`: language coverage rows + Bengali review rows + total record count. |
| `tools/build_protected_list.py` | Runtime asset: `data/spelling/protected_words.json`. Report: `reports/spelling_confusable_pairs.md`. | Keep protected words JSON. Move report rows into SQLite report type `spelling_confusable_pairs`: explicit 17 highlight pairs + up to 60 automated sample pairs + protected word count. |
| `tools/spelling_benchmark.py` | `reports/spelling_benchmark_results.json`, `reports/spelling_benchmark_report.md` | Move structured results and report data into SQLite report type `spelling_benchmark`; stop writing JSON and Markdown by default. |
| `tools/translation_benchmark.py` | `reports/translation_benchmark_results.json`, `reports/translation_benchmark_report.md` | Move structured results into SQLite report type `translation_benchmark`; add per-language test-label count and per-case safety checks from already-available in-memory data. Stop writing JSON/Markdown by default. |
| `training/train_model.py` | Runtime/data files: `data/allergy_clean.csv`, `src/allergy_model.joblib`. Report payload: `data/cleaning_report.json`, `reports/metrics.json`. Binary artifacts: `reports/confusion_matrix.png`, `reports/reactivity_calibration.png`, `reports/feature_importance.png`. | Keep clean CSV and joblib. Move cleaning report to report type `data_cleaning`; move training metrics to `model_training`; move PNGs to `reports/artifacts/<run_uuid>/` and register metadata in `report_artifacts`. Stop writing `data/cleaning_report.json` and `reports/metrics.json` by default. |
| `training/generate_dataset.py` | Dataset: `data/allergy_raw_50k.csv`. Report: `data/DATA_CARD.md`. | Keep raw CSV. Move data-card measured statistics to SQLite report type `dataset_card`; render the card on demand. Stop writing `data/DATA_CARD.md` by default. |
| `tools/scan_benchmark.py` | `reports/scan_report.csv` (default path; `--csv` overrides) + console summaries. | Move per-photo rows and per-label summaries into SQLite report type `scan_benchmark`. No default CSV. Keep `--csv PATH` as an explicit optional export after writing to SQLite. |

### 3.2 Data/runtime outputs that must remain files (not report rows)

Keep these as files exactly as designed; do not move them into SQLite and do not make them dependent on the report DB:

- `data/translation/multilingual_glossary.json` — ~32,687 runtime glossary records (current snapshot).
- `data/translation/statement_phrases.json` — statement phrases for 19 language keys (`en`, `bn`, `hi`, `ur`, `ar`, `fr`, `de`, `es`, `it`, `pt`, `ru`, `tr`, `zh-CN`, `zh-TW`, `ja`, `ko`, `th`, `id`, `ms`).
- `data/spelling/spelling_vocab.json` — runtime vocabulary (`metadata`, `allergens`, `allergen_single_words`, `additives`, `protected_codes`, `harmless_words`, `unigram_counts`, `bigram_counts`).
- `data/spelling/frequency_dictionary.txt`, `data/spelling/bigram_dictionary.txt` — runtime SymSpell dictionaries.
- `data/spelling/protected_words.json` — runtime protected word list (10,901 words current).
- `data/spelling/spelling_benchmark_dataset.json` — reproducible benchmark input fixture (generated by `tools/generate_spelling_benchmark_data.py`); remains JSON because it is an input dataset, not a report. Current counts: 150 hand-curated, 17 scanned, 12 run-together, 318 negatives, 5 end-to-end labels; metadata counts: 1,281 train words / 321 held-out words.
- `data/allergy_raw_50k.csv`, `data/allergy_clean.csv` — dataset files.
- `src/allergy_model.joblib` — trained model artifact.
- Existing non-generated/source JSON: `src/name_mapping.json`, `src/typed_aliases.json`, `data/additive_warnings.json`, `data/openfoodfacts_ingredients.json`.

### 3.3 Generated binary/diagnostic/fixture outputs that stay files

These are **not** report-database rows. Do not move them into SQLite and do not store image bytes in SQLite:

- `tools/make_synthetic.py` → `tools/scan_data/syn_{0..2}_{0..8}.jpg` and matching `.txt` files (54 files). These are test fixtures.
- `tools/scan_diagnose.py` → `<input_stem>_annotated_boxes.jpg` next to the input image, plus stdout diagnostics. This is a local diagnostic artifact, not a persisted report.
- `src/photo_scanner.py` → `$ALLERSCAN_DEBUG_DIR/<timestamp>_<tag>.jpg` only when the env var is set. Debug-only.

Exception: the three training PNGs from `training/train_model.py` are visual report artifacts. Keep them as files, but move them under a run-specific directory and register them in `report_artifacts`.

### 3.4 Legacy/orphan files that are not current outputs

- `reports/asthma_validation_report.txt` and `reports/baseline_report.txt` are not written by the current code. Do not include them in the schema and do not parse/migrate them. Leave them untouched unless separately requested.
- `reports/task_reports.md` and everything in `docs/` are hand-authored documentation. Do not overwrite them.

---

## 4. Target Repository Layout

Add a dedicated reporting package, account package, and CLI:

```text
src/
  reporting/
    __init__.py
    db.py              # connection factory, PRAGMAs, migrations, transaction helpers
    store.py           # run creation, insert helpers, latest/history queries, fingerprints/git metadata
    render.py          # Markdown rendering from SQLite rows/metrics/checks (no stored Markdown)
    migrations/
      001_initial.sql  # exact report-store schema DDL
  accounts/
    __init__.py
    db.py              # user DB connection factory, PRAGMAs, migrations, transaction helpers
    service.py         # create/authenticate user, load/update profile, password hashing
    ui.py              # login page (login + create account) and sidebar Edit/profile UI helpers
    migrations/
      001_initial.sql  # exact user/account schema DDL
tools/
  report_cli.py        # init/list/show/latest/render/check/export utilities
  import_legacy_reports.py  # one-time importer for legacy structured JSON/CSV/artifacts
tests/
  test_reporting.py    # schema, transaction, history, round-trip, render, and writer tests
  test_accounts.py     # account DB, auth, profile persistence, login page/sidebar AppTest coverage
```

Target paths:

- Default report database: **`data/reports.sqlite3`**
- Report DB override via env var: **`ALLERSCAN_REPORT_DB`** (absolute or repo-relative path; relative resolves from repository root).
- Default account/user database: **`data/users.sqlite3`**
- Account DB override via env var: **`ALLERSCAN_USER_DB`** (absolute or repo-relative path; relative resolves from repository root).
- Both DBs use shared package-level connection factories (`src/reporting/db.py` for reports, `src/accounts/db.py` for accounts); generators/app must not open ad-hoc connections with different PRAGMAs.
- Binary report artifacts: **`reports/artifacts/<run_uuid>/...`**
- On-demand rendered Markdown: caller-provided path or **`reports/generated/...`**; never write there by default from generators.
- Update/add `.gitignore` entries for:
  - `data/reports.sqlite3`
  - `data/reports.sqlite3-wal`
  - `data/reports.sqlite3-shm`
  - `data/users.sqlite3`
  - `data/users.sqlite3-wal`
  - `data/users.sqlite3-shm`
  - `reports/artifacts/`
  - `reports/generated/`

Do not remove or rewrite the hand-authored docs structure. Update links in `README.md`, `docs/*.md`, and `reports/task_reports.md` that point to removed generated report files to explain the SQLite DB and `tools/report_cli.py`.

---

## 5. SQLite Production Design

### 5.1 Connection and transaction rules

Every connection must configure:

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
```

Implementation requirements:

- `sqlite3.connect(path, timeout=5.0)` and `row_factory = sqlite3.Row`.
- Apply migrations automatically on first write/read setup. Keep `schema_migrations` and apply migration files in numeric order inside a transaction. Schema initialization must be idempotent.
- Each generator run must be one atomic DB transaction:
  - create `report_runs` row
  - insert all child metrics/checks/rows/artifacts
  - commit only after all inserts succeed
  - rollback on any exception; do not leave partial report rows
- History is append-only by default. Re-running a generator creates a new run. Do not `DELETE`/overwrite older runs.
- `report_runs.generated_at` and other timestamps are UTC ISO-8601 strings ending in `Z`.
- `report_runs.recorded_at` is the actual DB insert time in UTC.
- `run_uuid` is `uuid.uuid4()` string; use it for artifact directories.
- Git metadata is best-effort: `git rev-parse HEAD`, and dirty flag via `git status --porcelain`; store `NULL` if git is unavailable. Never fail a report because git lookup failed.
- `source_fingerprint`: SHA-256 of primary input files/payload(s), computed by a shared helper. Examples: hash `allergy_clean.csv` for asthma; benchmark dataset/vocab for spelling; glossary + statement phrases for translation/glossary; raw/training inputs for training. If a report has no file input, hash a canonical JSON of the in-memory inputs/options. Include normalized CLI args/config in `metadata_json`.
- Keep `metadata_json` small (configuration, source path, original report date, legacy import marker, CLI args). Never put the full report payload in it.

### 5.2 Exact schema DDL

Use this schema as the baseline for `src/reporting/migrations/001_initial.sql`. You may add constraints/indexes that do not change semantics, but preserve these names/columns/relationships unless a concrete bug requires otherwise.

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS report_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uuid TEXT NOT NULL UNIQUE,
    report_type TEXT NOT NULL,
    generator TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    parent_run_id INTEGER REFERENCES report_runs(run_id) ON DELETE SET NULL,
    git_commit TEXT,
    git_dirty INTEGER CHECK (git_dirty IN (0, 1)),
    source_fingerprint TEXT,
    status TEXT NOT NULL DEFAULT 'success'
        CHECK (status IN ('success', 'failed', 'partial')),
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_report_runs_type_time
    ON report_runs(report_type, generated_at DESC, run_id DESC);

CREATE INDEX IF NOT EXISTS idx_report_runs_parent
    ON report_runs(parent_run_id);

CREATE TABLE IF NOT EXISTS report_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    metric_key TEXT NOT NULL,
    value_num REAL,
    value_text TEXT,
    value_json TEXT,
    unit TEXT,
    CHECK (value_num IS NOT NULL OR value_text IS NOT NULL OR value_json IS NOT NULL),
    UNIQUE (run_id, section, subject, metric_key)
);

CREATE INDEX IF NOT EXISTS idx_report_metrics_lookup
    ON report_metrics(section, metric_key, subject);

CREATE TABLE IF NOT EXISTS report_checks (
    check_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    check_key TEXT NOT NULL,
    check_number INTEGER,
    title TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL', 'WARN', 'SKIP')),
    details_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (run_id, check_key)
);

CREATE TABLE IF NOT EXISTS report_artifacts (
    artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (run_id, kind, relative_path)
);

CREATE TABLE IF NOT EXISTS data_cleaning_reports (
    run_id INTEGER PRIMARY KEY REFERENCES report_runs(run_id) ON DELETE CASCADE,
    loaded_precleaned INTEGER NOT NULL DEFAULT 0 CHECK (loaded_precleaned IN (0, 1)),
    source_path TEXT,
    rows_in INTEGER,
    exact_duplicates_dropped INTEGER,
    allergen_names_changed INTEGER,
    unknown_allergen_dropped INTEGER,
    unreadable_reacted_dropped INTEGER,
    invalid_severity_dropped INTEGER,
    legacy_asthma_answers_set_missing INTEGER,
    impossible_age_set_missing INTEGER,
    profile_target_contradictions_dropped INTEGER,
    same_person_question_dropped INTEGER,
    protein_flag_cells_repaired INTEGER,
    rows_out INTEGER NOT NULL,
    persons INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS glossary_language_coverage (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    language_code TEXT NOT NULL,
    total_terms INTEGER NOT NULL,
    allergen_terms INTEGER NOT NULL,
    harmless_food_terms INTEGER NOT NULL,
    native_reviewed_terms INTEGER NOT NULL,
    share_reviewed_pct REAL NOT NULL,
    sources_and_licences TEXT NOT NULL,
    PRIMARY KEY (run_id, language_code)
);

CREATE TABLE IF NOT EXISTS glossary_review_items (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    term TEXT NOT NULL,
    canonical_key TEXT NOT NULL,
    english_food_name TEXT NOT NULL,
    review_status TEXT NOT NULL,
    notes TEXT NOT NULL,
    PRIMARY KEY (run_id, ordinal),
    UNIQUE (run_id, term, canonical_key)
);

CREATE TABLE IF NOT EXISTS spelling_confusable_pairs (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    section TEXT NOT NULL CHECK (section IN ('spec_highlight', 'automated_sample')),
    ordinal INTEGER NOT NULL,
    allergen_word TEXT NOT NULL,
    confusable_word TEXT NOT NULL,
    edit_distance INTEGER NOT NULL,
    category TEXT,
    protection_status TEXT,
    note TEXT,
    PRIMARY KEY (run_id, section, ordinal)
);

CREATE TABLE IF NOT EXISTS spelling_baseline_cases (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    category TEXT NOT NULL,
    input_text TEXT NOT NULL,
    intended_allergens_json TEXT NOT NULL,
    parser_found_json TEXT NOT NULL,
    healed_text TEXT NOT NULL,
    parser_on_healed_json TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    PRIMARY KEY (run_id, ordinal)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_splits (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    split_key TEXT NOT NULL CHECK (split_key IN
        ('held_out_misspellings', 'train_misspellings', 'all_misspellings', 'scanned_metrics')),
    total INTEGER NOT NULL,
    corrected INTEGER NOT NULL,
    possible INTEGER NOT NULL,
    silent_misses INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    coverage REAL NOT NULL,
    silent_miss_rate REAL,
    CHECK (split_key <> 'scanned_metrics' OR variant_key = 'variant_b_layered'),
    PRIMARY KEY (run_id, variant_key, split_key)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_negative_sets (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    total INTEGER NOT NULL,
    harmful_corrections INTEGER NOT NULL,
    harmful_rate REAL NOT NULL,
    PRIMARY KEY (run_id, variant_key)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_negative_examples (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    ordinal INTEGER NOT NULL,
    original_token TEXT NOT NULL,
    corrected_token TEXT NOT NULL,
    PRIMARY KEY (run_id, variant_key, ordinal)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_e2e (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    rate_key TEXT NOT NULL CHECK (rate_key IN ('typo_rate_1', 'typo_rate_2')),
    true_positives INTEGER NOT NULL,
    false_positives INTEGER NOT NULL,
    ground_truth_total INTEGER NOT NULL,
    recall REAL NOT NULL,
    precision REAL NOT NULL,
    f1 REAL NOT NULL,
    PRIMARY KEY (run_id, variant_key, rate_key)
);

CREATE TABLE IF NOT EXISTS translation_language_results (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    language_code TEXT NOT NULL,
    test_labels INTEGER NOT NULL,
    expected INTEGER NOT NULL,
    route_a_hits INTEGER NOT NULL,
    route_b_hits INTEGER NOT NULL,
    fused_hits INTEGER NOT NULL,
    PRIMARY KEY (run_id, language_code)
);

CREATE TABLE IF NOT EXISTS translation_safety_checks (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    case_order INTEGER NOT NULL,
    language_code TEXT,
    input_text TEXT NOT NULL,
    reason TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    expected_state TEXT,
    actual_state TEXT,
    safe_verdict_allowed_expected INTEGER,
    safe_verdict_allowed_actual INTEGER,
    must_not_contain_json TEXT,
    found_allergens_json TEXT,
    PRIMARY KEY (run_id, case_order)
);

CREATE TABLE IF NOT EXISTS scan_benchmark_summaries (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    photos INTEGER NOT NULL,
    read_ok INTEGER NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    recall_incl_uncertain REAL NOT NULL,
    missed_allergens INTEGER NOT NULL,
    photos_with_a_miss INTEGER NOT NULL,
    mean_word_f1 REAL NOT NULL,
    mean_seconds REAL NOT NULL,
    PRIMARY KEY (run_id, label)
);

CREATE TABLE IF NOT EXISTS scan_benchmark_photos (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    photo TEXT NOT NULL,
    ok INTEGER NOT NULL CHECK (ok IN (0, 1)),
    expected INTEGER NOT NULL,
    tp INTEGER NOT NULL,
    fp INTEGER NOT NULL,
    fn INTEGER NOT NULL,
    fn_after_uncertain INTEGER NOT NULL,
    missed TEXT NOT NULL,
    false_alarms TEXT NOT NULL,
    word_f1 REAL NOT NULL,
    rotation TEXT,
    skew TEXT,
    seconds REAL NOT NULL,
    PRIMARY KEY (run_id, label, photo)
);
```

Add helper views if useful (for example latest successful run per report type), but do not duplicate data.

### 5.3 `report_metrics` conventions

- Use `section`, `subject`, and `metric_key` consistently as specified below.
- Store ratios as fractions (matching the current JSON) unless a key explicitly contains `_pct` or is stored in a dedicated column specified as percent. Use `unit` values consistently: `ratio`, `percent`, `ms`, `minutes`, `count`, `score`, `boolean`, `string`.
- Numeric values go in `value_num`; text values (for example `probes_passed = "13/15"`, `version`, `target_typical_ms = "< 50 ms"`) go in `value_text`.
- Booleans in metrics go in `value_num` as `1`/`0` with `unit = 'boolean'`.
- Reserve `value_json` for future small structured values only; do not dump entire report payloads into it.

---

## 6. Exact Report-Type Mapping and Field Requirements

All report types below use `report_runs.report_type` with these exact strings and `report_runs.generator` set to the exact repo-relative script path.

### 6.1 `asthma_validation` — generator `tools/validate_asthma_data.py`

Current JSON is `reports/asthma_validation_report.json` with exactly these top-level keys:

- `check_1_prevalence`: `overall`, `cohorts` (map of source → share), `child_under_18`, `adult_18_plus`, `status`
- `check_2_severity_mix`: `mix_by_cohort` (map of source → `{mild, moderate, severe}`), `status`
- `check_3_eczema`: `rate_in_asthmatics`, `rate_in_non_asthmatics`, `odds_ratio`, `status`
- `check_4_family_history`: `rate_in_asthmatics`, `rate_in_non_asthmatics`, `odds_ratio`, `status`
- `check_5_target_allergens`: `asthma_share_egg_peanut_treenut`, `asthma_share_other`, `status`
- `check_6_sex_by_age`: `child_boys`, `child_girls`, `adult_women`, `adult_men`, `status`
- `check_7_severity_effects`: `P_severe_by_asthma` (`level_0`..`level_3`), `relative_risks` (`RR_1`..`RR_3`), `odds_ratios` (`OR_1`..`OR_3`), `status`
- `check_8_missing_and_legacy`: `missing_share`, `legacy_yes_converted`, `status`
- `check_9_overall_severity`: `level_1`, `level_2`, `level_3`, `status`

Mapping:

- One `report_runs` row, `report_type = 'asthma_validation'`, `generated_at` = current UTC execution time.
- 9 `report_checks` rows:
  - `check_key` = exact top-level JSON key (`check_1_prevalence`, etc.)
  - `check_number` = 1..9
  - `title` = the human-readable check label created in `validate_dataset()` (the label currently collected in `checks`; dynamic metric values in that label are acceptable)
  - `status` = `PASS` or `FAIL` (mirrors `details[key]['status']`)
  - `details_json` = `json.dumps(details[key], ensure_ascii=False, sort_keys=True)` — exact check object, lossless.
- Stop writing `reports/asthma_validation_report.json` by default. Optional explicit export flag/CLI may write it.
- For check 8 legacy count, read from SQLite:
  - Query the latest successful `data_cleaning` run where `loaded_precleaned = 0` and `legacy_asthma_answers_set_missing IS NOT NULL`.
  - Fallback: if no DB row exists, read legacy `data/cleaning_report.json` read-only if present, as the current code does.
  - If neither exists, use `0` (current behavior when file is absent).
  - Never make writing this JSON a prerequisite for validation.
- `source_fingerprint`: SHA-256 of `data/allergy_clean.csv` (and include raw CSV if used, or canonical options).

### 6.2 `data_cleaning` — generator `training/train_model.py`

Current `data/cleaning_report.json` shape:

Scalar fields: `rows_in`, `exact_duplicates_dropped`, `allergen_names_changed`, `unknown_allergen_dropped`, `unreadable_reacted_dropped`, `invalid_severity_dropped`, `legacy_asthma_answers_set_missing`, `impossible_age_set_missing`, `profile_target_contradictions_dropped`, `same_person_question_dropped`, `protein_flag_cells_repaired`, `rows_out`, `persons`.

Nested fields:

- `asthma_level_counts`: map with keys `"0"`, `"1"`, `"2"`, `"3"`, `"missing"` (some keys may be absent depending on data)
- `missing_after_cleaning`: map with keys `age`, `sex`, `has_asthma`, `has_eczema`, `family_history_allergy`

Mapping:

- Create a `data_cleaning` run whenever `train_model.py` processes cleaning:
  - Raw-data cleaning path (current code writes `cleaning_report.json`): insert full `data_cleaning_reports` row with `loaded_precleaned = 0`; insert every scalar field exactly as generated into its column.
  - Pre-cleaned path (`--clean-data`; current summary has only `loaded_precleaned`, `rows_out`, `persons`): insert a `data_cleaning_reports` row with `loaded_precleaned = 1`, `source_path` = provided path, `rows_out`, `persons`; leave other scalar counts `NULL`.
- `report_metrics` for cleaning breakdown:
  - section `cleaning_breakdown`, subject `asthma_level_counts`, metric_key = bucket name (`0`, `1`, `2`, `3`, `missing`), value_num = count, unit `count`
  - section `cleaning_breakdown`, subject `missing_after_cleaning`, metric_key = field name, value_num = count, unit `count`
- The model-training run should set `parent_run_id` to this cleaning run’s `run_id`.
- Stop writing `data/cleaning_report.json` by default. The validator uses DB (with legacy fallback as above).
- `source_fingerprint`: SHA-256 of the input raw CSV (or precleaned CSV in `--clean-data` mode).

### 6.3 `model_training` — generator `training/train_model.py`

Current `reports/metrics.json` shape:

```text
cleaning: { ...same cleaning report... }
folds_chosen: int
ensemble_blend: {lgb, cat, xgb}
severe_threshold: float
severity_oof: {n, accuracy, within_one, macro_f1, qwk, logloss, mean_abs_err, severe_auc, severe_recall, severe_precision}
severity_test_plain: {same keys as severity_oof}
severity_test_rule: {same keys as severity_oof}
reactivity_test: {n, auc, avg_precision, logloss, brier, base_rate, baseline_logloss, ece}
probes_passed: string like "13/15"
leave_one_source_out: null OR list of records with keys index, n, accuracy, within_one, qwk, logloss, severe_auc, severe_recall
minutes: float
```

Mapping into `report_metrics` (do not duplicate the cleaning object if the linked `data_cleaning` row already stores it; `parent_run_id` carries lineage):

- section `model_training`, subject `summary`:
  - `folds_chosen` (num, count)
  - `severe_threshold` (num, ratio)
  - `probes_passed` (text)
  - `minutes` (num, minutes)
- section `model_training`, subject `ensemble_blend`:
  - keys `lgb`, `cat`, `xgb` (num, ratio)
- section `model_severity`, subject one of `oof`, `test_plain`, `test_rule`:
  - store every key present in the corresponding JSON object: `n`, `accuracy`, `within_one`, `macro_f1`, `qwk`, `logloss`, `mean_abs_err`, and when present `severe_auc`, `severe_recall`, `severe_precision`.
- section `model_reactivity`, subject `test`:
  - store every key: `n`, `auc`, `avg_precision`, `logloss`, `brier`, `base_rate`, `baseline_logloss`, `ece`.
- section `model_loso`, subject = the source cohort name (e.g. `eu_anaphylaxis_registry`):
  - store every key from each record: `n`, `accuracy`, `within_one`, `qwk`, `logloss`, `severe_auc`, `severe_recall`. If `leave_one_source_out` is null, insert no rows.
- `report_runs.parent_run_id` = `run_id` of the `data_cleaning` report created/linked in this run.
- Current training run emits these PNGs:
  - `confusion_matrix.png`
  - `reactivity_calibration.png`
  - `feature_importance.png`
  Change plotting output to `reports/artifacts/<run_uuid>/<same filename>`. After files are written, insert one `report_artifacts` row per image:
  - `kind` = `confusion_matrix` / `reactivity_calibration` / `feature_importance`
  - `relative_path` = repo-relative POSIX path (e.g. `reports/artifacts/<run_uuid>/confusion_matrix.png`)
  - `mime_type` = `image/png`
  - `sha256` = hex digest of file bytes
  - `size_bytes` = file size
  - `metadata_json` = small metadata such as `{"dpi": 140}` if desired
  - No image bytes in SQLite.
- Stop writing `reports/metrics.json` by default. Optional explicit export may generate it from DB.
- `generated_at`: use actual UTC time when summary is written (there is no timestamp in current `metrics.json`); record training artifact `trained_at` in metadata if desired.
- `source_fingerprint`: SHA-256 of cleaned input CSV/raw input plus normalized training options if convenient.

### 6.4 `dataset_card` — generator `training/generate_dataset.py`

Current `data/DATA_CARD.md` is generated from `df` (the synthetic ground-truth frame before messy raw export) and contains:

- `Rows: 50,000 raw (200 exact duplicates inside)` from `N_RAW` and `N_DUP`
- `Severity mix among reacting rows:` from `df[df.reacted == 1].severity.value_counts(normalize=True).sort_index().round(3)` (keys `1.0`, `2.0`, `3.0`)
- `Asthma levels (0=No, 1=Mild, 2=Moderate, 3=Severe):` from `df.has_asthma.value_counts(normalize=True).sort_index().round(3)` (keys `0`, `1`, `2`, `3` as present; current output excludes NaN because pandas `value_counts` drops missing)
- Static prose: row-type explanations, group key, cohort validation note, asthma calibration/literature citations, cross-reactivity note, raw messy export note, global severity calibration note.

Mapping:

- `report_runs.report_type = 'dataset_card'`.
- `report_metrics`:
  - section `dataset_card`, subject `summary`: `raw_rows` = 50000, `exact_duplicates` = 200 (`value_num`, unit count). (Store from generator constants/actual values, not hardcoded in the writer.)
  - section `dataset_card`, subject `severity_mix`: metric_key = string of level (`1.0`, `2.0`, `3.0`), value_num = rounded fraction from `value_counts(normalize=True).round(3)`, unit ratio.
  - section `dataset_card`, subject `asthma_levels`: metric_key = string of level (`0`, `1`, `2`, `3` as present), value_num = rounded fraction, unit ratio.
- Static prose/citations stay in the renderer template; they do not need per-run DB rows.
- Stop writing `data/DATA_CARD.md` by default; render on demand from latest `dataset_card` run.
- Keep `data/allergy_raw_50k.csv` written normally.

### 6.5 `glossary_coverage_review` — generator `tools/build_multilingual_glossary.py`

Runtime JSON outputs remain unchanged:

- `data/translation/multilingual_glossary.json`
- `data/translation/statement_phrases.json`

Generated report outputs to replace:

- `reports/glossary_coverage_report.md`
- `reports/bengali_review_sheet.md`

Mapping (one DB run for the invocation, containing both report datasets):

- `report_runs.report_type = 'glossary_coverage_review'`.
- `report_metrics` section `glossary_build`, subject `summary`, metric_key `total_records`, value_num = `len(records)` (current snapshot: 32,687), unit count.
- `glossary_language_coverage`: one row per language in `sorted(STATEMENT_PHRASES.keys())` (current snapshot: 19 rows):
  - `language_code`
  - `total_terms` = count of all records for language
  - `allergen_terms` = count where `canonical_key != 'ingredient_not_allergen'`
  - `harmless_food_terms` = `total_terms - allergen_terms`
  - `native_reviewed_terms` = count where `reviewed` is true
  - `share_reviewed_pct` = `native_reviewed_terms / total_terms * 100` (current report formats to one decimal percent; store numeric percent)
  - `sources_and_licences` = exact current display string: `"Native Curated + OFF (ODbL v1.0)"` for `bn`, otherwise `"Curated Lexicon + OFF (ODbL v1.0)"`
- `glossary_review_items`: preserve the current Bengali review sheet row semantics exactly:
  - select `language == 'bn'` and `canonical_key != 'ingredient_not_allergen'` (currently 140 rows; note: current generator does not additionally filter `reviewed == True`, and labels all rows `Verified (Starter)` / `Native culinary term`; do not silently change that behavior in this refactor)
  - sort by `(canonical_key, term)`
  - `ordinal` = 1..N in that order
  - `term` = `r['term']`
  - `canonical_key` = `r['canonical_key']`
  - `english_food_name` = `r['canonical_key'].replace('_', ' ').title()`
  - `review_status` = `"Verified (Starter)"` (matching current output)
  - `notes` = `"Native culinary term"` (matching current output)
- Stop writing `reports/bengali_review_sheet.md` and `reports/glossary_coverage_report.md` by default. Rendering from the latest run produces equivalent Markdown on demand.
- `generated_at`: current report uses date-only `today_iso`; use full UTC timestamp for run `generated_at`, optionally store display date in metadata/derive from timestamp.
- Do not store the full 32,687 glossary records in the report DB — those remain in runtime JSON.

### 6.6 `spelling_confusable_pairs` — generator `tools/build_protected_list.py`

Runtime JSON remains unchanged: `data/spelling/protected_words.json` (10,901 current).

Report to replace: `reports/spelling_confusable_pairs.md`.

Mapping:

- `report_runs.report_type = 'spelling_confusable_pairs'`.
- `report_metrics` section `spelling_confusable_pairs`, subject `summary`, metric_key `protected_word_count`, value_num = `len(protected_words)` (10,901 current), unit count.
- `spelling_confusable_pairs` table:
  - `section = 'spec_highlight'`: the 17 explicit highlight rows currently listed in the report:
    - `pear`/`pearl`/distance 1, `pear`/`peer`/1, `rice`/`price`/1, `sole`/`soul`/1, `corn`/`born`/1, `corn`/`horn`/1, `nut`/`not`/1, `soy`/`say`/1, `fish`/`dish`/1, `milk`/`mild`/1, `milk`/`mill`/1, `wheat`/`sheet`/1, `date`/`dare`/1, `bean`/`been`/1, `bean`/`beat`/1, `egg`/`ego`/1, `barley`/`barely`/2
    - `category` = NULL (not shown in current table), `protection_status` = `"PROTECTED"` (and `"PROTECTED + POSSIBLE"` for `barley`/`barely`), `note` = exact note text currently rendered.
    - `ordinal` = existing display order 1..17.
  - `section = 'automated_sample'`: up to first 60 automated confusable pairs currently generated from representative target allergens.
    - To make reports reproducible, sort automated pairs deterministically by `(allergen_word, edit_distance, confusable_word)` before taking the first 60. (Current code iterates a set, so display order can vary; the pair-selection logic and cap of 60 stay the same.)
    - `category` = `"Allergen-Allergen"` or `"Allergen-English"` as currently computed, `protection_status` = NULL, `note` = NULL, `ordinal` = 1..N.
- The report’s ambiguous/inflection rules and safety-rule prose remain in renderer template.
- Stop writing `reports/spelling_confusable_pairs.md` by default.
- Do not duplicate the 10,901 protected words into SQLite.

### 6.7 `spelling_baseline_reproduction` — generator `tools/reproduce_section2.py`

Report to replace: `reports/spelling_before_table.md` (currently absent from working tree, but script still generates it if run).

- `report_runs.report_type = 'spelling_baseline_reproduction'`.
- `spelling_baseline_cases`: 4 fixed test cases from `TEST_CASES` in existing order:
  - `ordinal` 1..4
  - `category` = `tc["category"]`
  - `input_text` = `tc["input"]`
  - `intended_allergens_json` = JSON array of `tc["intended"]` (canonical keys)
  - `parser_found_json` = JSON array of `sorted(parse_label(inp).keys())`
  - `healed_text` = `heal_line_tokens(inp)`
  - `parser_on_healed_json` = JSON array of `sorted(parse_label(healed).keys())`
  - `diagnosis` = exact diagnosis string computed by current script
- Static title, baseline test-suite line, and table headers remain in renderer template.
- Stop writing `reports/spelling_before_table.md` by default.

### 6.8 `spelling_benchmark` — generator `tools/spelling_benchmark.py`

Current JSON top-level structure (preserve exact semantics):

```text
metadata: {
  version, total_hand_curated, total_scanned_cases, total_run_together_cases,
  total_negatives, total_end_to_end_labels, train_words_count,
  held_out_words_count, held_out_ratio
}
timestamp
cost_weights: {silent_miss, harmful, false_possible}
variant_a_baseline: {
  held_out_misspellings, train_misspellings, all_misspellings: {
    total, corrected, possible, silent_misses, accuracy, coverage, silent_miss_rate
  },
  negative_set: {total, harmful_corrections, harmful_rate, examples: [[original, corrected], ...]},
  e2e_rate_1, e2e_rate_2: {
    rate, true_positives, false_positives, ground_truth_total, recall, precision, f1
  },
  cost_score_held_out
}
variant_b_layered: {
  held_out_misspellings, train_misspellings, all_misspellings: {same split keys},
  scanned_metrics: {total, corrected, possible, silent_misses, accuracy, coverage},
  negative_set: {total, harmful_corrections, harmful_rate, examples: [[...], ...]},
  e2e_rate_1, e2e_rate_2: {same e2e keys},
  speed: {
    typical_label_words, typical_label_ms, long_label_words, long_label_ms,
    target_typical_ms, target_met
  },
  cost_score_held_out
}
```

Mapping:

- `report_runs.report_type = 'spelling_benchmark'`; `generated_at` = `results["timestamp"]`.
- `report_metrics`:
  - section `spelling_benchmark_metadata`, subject `dataset`:
    - `version` (text)
    - `total_hand_curated`, `total_scanned_cases`, `total_run_together_cases`, `total_negatives`, `total_end_to_end_labels`, `train_words_count`, `held_out_words_count` (num count)
    - `held_out_ratio` (num ratio)
  - section `spelling_benchmark_cost_weights`, subject `weights`:
    - `silent_miss`, `harmful`, `false_possible` (num)
  - section `spelling_benchmark_variant`, subject variant key (`variant_a_baseline` or `variant_b_layered`):
    - `cost_score_held_out` (num score)
  - section `spelling_benchmark_speed`, subject `variant_b_layered`:
    - `typical_label_words`, `typical_label_ms`, `long_label_words`, `long_label_ms` (num)
    - `target_typical_ms` (text)
    - `target_met` (num boolean 1/0, unit boolean)
- `spelling_benchmark_splits`:
  - for each variant and each of `held_out_misspellings`, `train_misspellings`, `all_misspellings`: exact `total`, `corrected`, `possible`, `silent_misses`, `accuracy`, `coverage`, `silent_miss_rate`.
  - plus `variant_b_layered` + `split_key='scanned_metrics'`: `total`, `corrected`, `possible`, `silent_misses`, `accuracy`, `coverage`; `silent_miss_rate = NULL` (not present in current JSON).
- `spelling_benchmark_negative_sets`: one row per variant with exact `total`, `harmful_corrections`, `harmful_rate`.
- `spelling_benchmark_negative_examples`: preserve each `examples` pair in order as `(original_token, corrected_token)` with `ordinal` per variant. Store empty list as zero rows.
- `spelling_benchmark_e2e`:
  - variant key from parent, `rate_key` = `typo_rate_1` / `typo_rate_2` (the JSON object key `e2e_rate_1`/`e2e_rate_2` maps to inner `rate` value), and exact `true_positives`, `false_positives`, `ground_truth_total`, `recall`, `precision`, `f1`.
- Stop writing `reports/spelling_benchmark_results.json` and `reports/spelling_benchmark_report.md` by default. Renderer produces equivalent Markdown from DB (with numbers formatted from DB, not hardcoded).
- `source_fingerprint`: hash `data/spelling/spelling_benchmark_dataset.json` and `data/spelling/spelling_vocab.json` (or canonical combined input).
- Current snapshot sanity values: 150 hand-curated, 17 scanned, 12 run-together, 318 negatives, 5 e2e labels; baseline harmful 4/318; layered harmful 0/318; layered e2e recall 0.9091 / 0.8636. These values are data, not constants.

### 6.9 `translation_benchmark` — generator `tools/translation_benchmark.py`

Current JSON shape:

```text
timestamp
total_test_cases
total_expected_allergens
overall_route_a_recall_pct
overall_fused_recall_pct
overall_fused_precision_pct
avg_latency_ms
safety_tests_passed
per_language_results: {
  <language>: {expected, route_a_hits, route_b_hits, fused_hits}
}
```

Mapping:

- `report_runs.report_type = 'translation_benchmark'`; `generated_at` = `timestamp`.
- `report_metrics` section `translation_benchmark`, subject `summary`:
  - `total_test_cases` (count)
  - `total_expected_allergens` (count)
  - `overall_route_a_recall_pct` (percent)
  - `overall_fused_recall_pct` (percent)
  - `overall_fused_precision_pct` (percent)
  - `avg_latency_ms` (ms)
  - `safety_tests_passed` (count)
  - also store `safety_tests_total` = `len(SAFETY_CASES)` (count; derived from existing test list)
- `translation_language_results`: one row per language in `per_language_results`:
  - `language_code`, `expected`, `route_a_hits`, `route_b_hits`, `fused_hits`
  - `test_labels` = count of `BENCHMARK_CASES` with that language (currently computed in Markdown generation; compute and persist so the report table is DB-backed).
- `translation_safety_checks`: capture each already-executed `SAFETY_CASES` item (6 current cases) in order:
  - `case_order` 1..N
  - `language_code` = case `lang` (e.g. `unknown` for noise case)
  - `input_text` = case `text`
  - `reason` = case `reason`
  - `passed` = 1 if the existing assertion/check passed, else 0
  - `expected_state` = case `expected_state` if present else NULL
  - `actual_state` = actual `res.verification_state` (string; for must-not-contain cases too)
  - `safe_verdict_allowed_expected` = case value if present else NULL
  - `safe_verdict_allowed_actual` = actual `res.safe_verdict_allowed` converted 0/1 or NULL
  - `must_not_contain_json` = JSON array of case `must_not_contain` sorted if present else NULL
  - `found_allergens_json` = JSON array of actual found allergens sorted (for auditability)
  Do this without changing benchmark pass/fail logic.
- Stop writing `reports/translation_benchmark_results.json` and `reports/translation_benchmark_report.md` by default. Renderer builds equivalent Markdown (derive per-language recall percentages from stored hit/expected counts; do not hardcode Bengali 100% or other run values).
- Current snapshot: 22 test cases, 85 expected allergens, 15 language groups, 6 safety cases, and `safety_tests_passed = 6` (all current safety cases pass). Always use actual runtime values.
- `source_fingerprint`: hash `data/translation/multilingual_glossary.json` + `data/translation/statement_phrases.json` (and optionally script benchmark cases).

### 6.10 `scan_benchmark` — generator `tools/scan_benchmark.py`

Current default output: `reports/scan_report.csv` with columns:

```text
run, photo, ok, expected, tp, fp, fn, fn_after_uncertain,
missed, false_alarms, word_f1, rotation, skew, seconds
```

Current in-memory summary per `run` label has keys:

```text
run, photos, read_ok, precision, recall, recall_incl_uncertain,
missed_allergens, photos_with_a_miss, mean_word_f1, mean_seconds
```

Mapping:

- `report_runs.report_type = 'scan_benchmark'`.
- Store CLI/config context in `report_runs.metadata_json`: folder, module, engine, variant, sweep_target_h, etc.
- `scan_benchmark_summaries`: one row per label/run group with exact computed summary fields. `label` stores the CSV `run` value (`default`, `target_h=24`, etc.). Key column is `label` not `run` to avoid SQL keyword ambiguity.
- `scan_benchmark_photos`: one row per CSV data row: `label` = `run` column, `photo`, `ok` (0/1), `expected`, `tp`, `fp`, `fn`, `fn_after_uncertain`, `missed` (empty string when CSV empty), `false_alarms` (empty string when CSV empty), `word_f1`, `rotation` (TEXT; empty string if absent), `skew` (TEXT; empty string if absent), `seconds`.
- Save summary rows for every label in the invocation, including sweep settings.
- Remove default writing to `reports/scan_report.csv`. Keep `--csv PATH`: if supplied, after writing successfully to SQLite, export the same per-photo rows to PATH as an explicit user-requested export. Update docstring/help accordingly.
- A generator failure must roll back DB inserts; do not leave partial rows.
- Current snapshot: 27 photo rows under label `default`.

---

## 7. Rendering and CLI Contract

### 7.1 Rendering

Create `src/reporting/render.py` with pure functions that query SQLite and return Markdown strings for all report types:

- `render_asthma_validation`
- `render_spelling_baseline_reproduction`
- `render_glossary_coverage_review` (render both coverage report and Bengali review sheet sections or separate render methods)
- `render_spelling_confusable_pairs`
- `render_spelling_benchmark`
- `render_translation_benchmark`
- `render_model_training` (summary/metrics tables; may include artifact links/paths)
- `render_data_cleaning`
- `render_dataset_card`
- `render_scan_benchmark`

Requirements:

- Preserve the existing headings, columns, tables, and content order as closely as practical.
- Pull all run-specific numbers from SQLite; do not hardcode values like `150`, `318`, `90.9%`, `10901`, etc. in renderers, except thresholds/requirements explicitly defined by specs (e.g. target columns `>= 90.0%`).
- Do not store rendered Markdown in the DB.
- Renderer must accept either a specific `run_id` or latest successful run for a report type. If no run exists, raise a clear error / nonzero CLI exit.
- Optional render of a specific historical run must use that run's child rows only.

### 7.2 `tools/report_cli.py`

Implement a standard-library CLI:

```text
python tools/report_cli.py init
python tools/report_cli.py list [--type TYPE] [--limit N]
python tools/report_cli.py show RUN_ID [--json]
python tools/report_cli.py latest --type TYPE [--json]
python tools/report_cli.py render --type TYPE [--run-id ID] [--out PATH]
python tools/report_cli.py render --run-id ID [--out PATH]
python tools/report_cli.py check
```

Behavior:

- `init`: create/upgrade schema and print DB path.
- `list`: list runs newest-first with run_id, run_uuid, report_type, generated_at, status, generator, summary/counts where easy.
- `show`/`latest --json`: emit clean JSON view of run metadata plus associated tables/metrics/checks/artifacts; human-readable by default.
- `render`: writes Markdown to `--out` if provided, otherwise stdout; default DB from env/default.
- `check`: run `PRAGMA integrity_check`, `PRAGMA foreign_key_check`, report schema version and pending migrations; exit nonzero on failure.
- All commands use the shared DB module; support `ALLERSCAN_REPORT_DB`.

Optional convenience commands are welcome if they do not change required behavior (for example `export-json --run-id ... --out ...` or `prune`), but generators must not depend on them.

---

## 8. User Accounts, Login Page, and Sidebar Profile Persistence

This section adds persistent user accounts. It does **not** put user rows in the report database. All account data lives in `data/users.sqlite3` via `src/accounts/` (schema in section 12.2).

### 8.1 Fixed user identity and database ownership

- Every account gets a database-assigned fixed ID: `users.user_id INTEGER PRIMARY KEY AUTOINCREMENT`.
- `user_id` is assigned only by SQLite on `INSERT INTO users`; it is never accepted from the create form, never changed by login/edit/profile update, and never renumbered or reused (`AUTOINCREMENT`).
- All user-owned tables (`user_profiles`, `user_allergens`, `user_allergen_groups`, `user_allergen_group_members`, `user_custom_allergens`, `user_additive_sensitivities`) are keyed by and reference `users.user_id` with `ON DELETE CASCADE`.
- The logged-in app stores the fixed id in `st.session_state["auth_user_id"]`; every load/save uses that id and parameterized SQL.
- The account DB is initialized/migrated automatically through `src/accounts/db.py` (`init_account_db()`), using the same PRAGMAs/transaction rules as section 5.1 and `ALLERSCAN_USER_DB`.
- The account DB is a local file and works offline with no new dependencies.

### 8.2 Login page and create-account flow

`app.py` must gate the existing application behind authentication:

- At app startup, check `st.session_state.get("auth_user_id")` and verify that id still exists in `data/users.sqlite3`.
- If not authenticated/gone, render **only** the login page from `src/accounts/ui.py` (no main AllerScan tabs/results/profile). The login page has two modes/tabs: **Login** and **Create new account**.
- **Login**:
  - Inputs: `login_username` (Username) and `login_password` (Password). Use `st.text_input(..., type="password")` for the password.
  - Call `authenticate_user(login_username, login_password) -> int | None`; verify with constant-time comparison against the stored PBKDF2 hash.
  - On success: set `st.session_state["auth_user_id"] = user_id`, update `users.last_login_at`, load the user's profile/allergen data into session state, and rerun into the main app.
  - On failure: show one generic message (`Invalid username or password`) and never reveal whether the username exists or log the password.
- **Create new account**:
  - Required fields: `signup_name` (the user's name → `users.name`), `signup_username` (unique login username → `users.username`), `signup_password`, `signup_password_confirm`.
  - Capture the left-sidebar information in the same form: `age`, `sex_choice` (`Female`/`Male`/`Not specified`), `asthma_choice` (`No`/`Mild`/`Moderate`/`Severe`/`Not sure`), `eczema` (toggle), `family` (Allergies in the family toggle), the sidebar display/behaviour toggles (`show_additive_notes`, `show_weak_additives`, `check_spelling`), known allergens and their ratings, other/typed allergens and group members with ratings, custom allergens with ratings, and additive sensitivities. Use the same option sets and default values as the existing sidebar.
  - The form must accept all existing sidebar profile inputs (at minimum the Personal profile fields and allergen sensitivities); do not silently drop any sidebar information the user entered.
  - Validate on the server/service as well as in widgets: non-empty trimmed `name`, valid unique `username`, password confirmation match, age 0–110, allowed sex/asthma values, 0/1 booleans, allergen rating 1–3, custom-allergen cap if applicable (`max_custom = 15`).
  - Create the user, profile, and all child rows in **one SQLite transaction**. On any validation error/duplicate username, roll back so no partial account exists; show a clear inline error (for example `That username is already taken`).
  - After successful creation, set `st.session_state["auth_user_id"] = new_user_id` (auto-login) and rerun into the main app with the saved profile loaded.
- Password handling:
  - `hash_password(password)` generates a fresh 16-byte random salt (`secrets.token_bytes(16)`), derives a key with `hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600_000)`, and stores hex-encoded `password_salt` and `password_hash`, `password_algo = 'pbkdf2_sha256'`, `password_iterations = 600000`.
  - `verify_password(password, ...)` recomputes and compares with `hmac.compare_digest`. Never store, log, display, or return the password or plaintext-derived values.
  - Use the stored `password_salt`/`password_iterations`/`password_algo` when verifying so iteration upgrades remain compatible.

### 8.3 Persisting all left-sidebar information

When logged in, load the user's rows by `user_id` and seed the existing sidebar widgets/session state from the DB instead of hardcoded defaults:

- Map `users.name` to the account/display name shown in the sidebar.
- Map `user_profiles` columns to the existing profile variables exactly:
  - `age` → `age`
  - `sex` → `sex_choice` (`Female`/`Male`/`Not specified`; inference still uses `SEX = {"Female": 0, "Male": 1, "Not specified": None}`)
  - `asthma_level` → `asthma_choice` (`0.0=No`, `1.0=Mild`, `2.0=Moderate`, `3.0=Severe`, `NULL=Not sure`) and `asthma_val` for inference
  - `eczema` (0/1) → `eczema`; `family_history_allergy` (0/1) → `family`
  - `show_additive_notes`, `show_weak_additives`, `check_spelling` → existing sidebar toggles
- Map `user_allergens` rows (known, other matched, and group-member allergens with `rating`) into the existing `chosen`/`other_matched`/`profile` structures so `predict_severity` receives the same payload shape as today.
- Map `user_allergen_groups` + `user_allergen_group_members` back into `other_groups` (display name, rating, members, message) without changing resolver/model semantics.
- Map `user_custom_allergens` back into `other_custom`/`custom_allergens` with `custom_key`, `display_name`, `clean_term`, and `rating`.
- Map `user_additive_sensitivities` back into `other_additives` (`id`, `name`, `clean_term`).
- Preserve all existing inference/parser calls and values; only the source/persistence of the sidebar state changes.

### 8.4 Left-sidebar Edit option and logout

- In the logged-in sidebar, display the current user's name, username (or account label), and profile summary from DB.
- Add a clear **Edit** control/button in the left sidebar (for example `st.button("Edit", key="sidebar_edit_profile")`, label text containing `Edit`). Activating it opens an edit form/drawer prefilled from the DB with:
  - the user's `name` (and optionally ability to view username read-only);
  - all left-sidebar profile fields (`age`, `sex`, `asthma`, `eczema`, `family history allergies`, preference toggles);
  - known/other/group/custom allergens and ratings;
  - additive sensitivities.
- Provide **Save** and **Cancel** actions:
  - **Save** calls `update_user_account(user_id, ...)` in one transaction, updating `users.name`/`users.updated_at` and all changed profile/allergen/custom/additive/group rows, preserving the same `user_id`; validate all values; refresh `st.session_state` and rerun so the sidebar/main app use the updated values immediately. Changes must still be present after page reload/logout/login.
  - **Cancel** discards unsaved edits and restores DB values.
- An explicit `Logout` control clears `st.session_state["auth_user_id"]` and user-derived session keys and reruns to the login page.
- Account/profile updates must not create or modify any rows/files in the reporting store or report output directories.

### 8.5 Account service and variable names

Implement standard-library functions in `src/accounts/service.py` (names are part of the contract; extra helpers are fine):

- `utc_now_iso() -> str`
- `hash_password(password: str, *, salt: bytes | None = None, iterations: int = 600_000) -> dict` returning `{"password_hash", "password_salt", "password_algo", "password_iterations"}`
- `verify_password(password: str, password_hash: str, password_salt: str, password_algo: str, password_iterations: int) -> bool`
- `create_user(username: str, name: str, password: str, profile: dict, *, allergens: list[dict] | None = None, groups: list[dict] | None = None, custom_allergens: list[dict] | None = None, additive_sensitivities: list[dict] | None = None) -> int`
  - returns the new fixed `user_id`; inserts `users`, `user_profiles`, and child rows atomically.
- `authenticate_user(username: str, password: str) -> int | None`
  - lookup by username, verify password, update `last_login_at`; returns `user_id` or `None`.
- `load_user_account(user_id: int) -> dict | None`
  - returns `{"user_id", "username", "name", "profile", "allergens", "groups", "custom_allergens", "additive_sensitivities", "created_at", "updated_at", "last_login_at"}` and never returns password fields to UI callers.
- `update_user_account(user_id: int, *, name: str | None = None, profile: dict | None = None, allergens: list[dict] | None = None, groups: list[dict] | None = None, custom_allergens: list[dict] | None = None, additive_sensitivities: list[dict] | None = None) -> None`
  - updates only that `user_id` in one transaction, refreshes `updated_at`; cannot change `user_id`/`username`/`created_at`.
- `change_password(user_id: int, current_password: str, new_password: str) -> None` (optional helper; if provided, verify current password and rehash with a fresh salt).

---

## 9. Implementation Steps

Follow this order:

1. **Create reporting package and migration DDL** (`src/reporting/...`). Implement connection factory, PRAGMAs, migration runner, timestamp/git/fingerprint helpers, run context manager/transaction helper, store/query helpers.
2. **Add `tools/report_cli.py`** with init/list/show/latest/render/check.
3. **Refactor each generator** to use the run context manager:
   - `training/generate_dataset.py` → `dataset_card` (keep raw CSV)
   - `training/train_model.py` → `data_cleaning`, `model_training`, artifacts (keep clean CSV/joblib; move PNG output dir)
   - `tools/validate_asthma_data.py` → `asthma_validation`; DB cleaning lookup with legacy fallback
   - `tools/build_multilingual_glossary.py` → runtime JSON unchanged + `glossary_coverage_review`
   - `tools/build_protected_list.py` → runtime protected JSON unchanged + `spelling_confusable_pairs`
   - `tools/reproduce_section2.py` → `spelling_baseline_reproduction`
   - `tools/spelling_benchmark.py` → `spelling_benchmark`
   - `tools/translation_benchmark.py` → `translation_benchmark` + per-language test counts + safety rows
   - `tools/scan_benchmark.py` → `scan_benchmark`; `--csv` optional export
4. **Implement renderers** in `src/reporting/render.py` for every report type and wire into CLI.
5. **Implement one-time legacy importer** `tools/import_legacy_reports.py` for existing structured files:
   - reads `reports/asthma_validation_report.json` → `asthma_validation`
   - reads `reports/spelling_benchmark_results.json` → `spelling_benchmark`
   - reads `reports/translation_benchmark_results.json` → `translation_benchmark` (per-language `test_labels` cannot be known from JSON; see note below)
   - reads `data/cleaning_report.json` + `reports/metrics.json` + existing `reports/*.png` → `data_cleaning` + `model_training` + `report_artifacts` (copy PNGs into run artifact folder)
   - reads `reports/scan_report.csv` → `scan_benchmark` photos + recompute summaries from CSV rows using the exact current summary formulas
   - preserves original timestamps when available (e.g. benchmark JSON `timestamp`; model metrics has no timestamp, use file mtime or import time and mark metadata `imported_from`); metadata records legacy source path.
   - For legacy translation JSON, `per_language_results` lacks `test_labels`; either derive from current `BENCHMARK_CASES` if unchanged or set to the known derived count and note `legacy_import` in metadata. Prefer deriving from current script constants to match current Markdown exactly, and record metadata `derived_test_labels: true`.
   - Do not parse Markdown. For Markdown-only reports (glossary coverage/review, confusable pairs, baseline reproduction, dataset card), populate DB by re-running their updated generators (glossary/protected/reproduce/dataset generation are deterministic/reproducible; dataset generation writes deterministic raw CSV with fixed `SEED`).
   - Import must be idempotent or refuse to double-import duplicates using metadata/timestamps; document how to run it once.
6. **Remove default report file writes** and after verification/backfill, delete stale generated files from tracked tree:
   - `reports/asthma_validation_report.json`
   - `reports/metrics.json`
   - `reports/spelling_benchmark_results.json`
   - `reports/spelling_benchmark_report.md`
   - `reports/translation_benchmark_results.json`
   - `reports/translation_benchmark_report.md`
   - `reports/bengali_review_sheet.md`
   - `reports/glossary_coverage_report.md`
   - `reports/spelling_confusable_pairs.md`
   - `reports/spelling_before_table.md` if created
   - `reports/scan_report.csv`
   - `data/cleaning_report.json`
   - `data/DATA_CARD.md`
   - old top-level `reports/confusion_matrix.png`, `reports/reactivity_calibration.png`, `reports/feature_importance.png` (after copying/registering as artifacts)
   Keep `reports/task_reports.md`, `docs/`, runtime JSON/TXT, datasets, model joblib, `tools/scan_data/*`, and the legacy `.txt` files untouched.
7. **Update documentation links** in `README.md`, `docs/*.md`, `reports/task_reports.md` where they reference removed generated files. Explain:
   - SQLite path and env override
   - `tools/report_cli.py` usage
   - runtime assets remain JSON
   - on-demand Markdown rendering.
8. **Implement account database, login page, and sidebar persistence**:
   - create `src/accounts/db.py`, `service.py`, `ui.py`, and `migrations/001_initial.sql`;
   - create `data/users.sqlite3` via `ALLERSCAN_USER_DB` and the exact section 12.2 schema;
   - add login/create-account gating at the top of `app.py`, password hashing/verification, atomic create/update service functions, fixed immutable `user_id`;
   - load existing sidebar profile/allergen state from `user_id`, add the sidebar **Edit** flow (Save/Cancel) and Logout, and persist all left-sidebar fields.
9. **Add tests and run verification** (reporting and accounts).

---

## 10. Tests and Verification Gates

Add `tests/test_reporting.py`, `tests/test_accounts.py`, and update any affected tests minimally only because expected file outputs changed; do not weaken runtime assertions. Required coverage:

Run both suites on temp databases via env vars (`ALLERSCAN_REPORT_DB`, `ALLERSCAN_USER_DB`). Required test coverage:

1. **Schema initialization**: temp DB via `ALLERSCAN_REPORT_DB`; migrations create all tables/indexes; re-running init is idempotent; `PRAGMA foreign_keys` is ON; `check` passes.
2. **Atomicity**: a forced exception mid-run rolls back the `report_runs` row and all children. Simulated failed run leaves no partial data.
3. **History**: two runs of same type create two `report_runs` rows; latest query returns newest; child rows remain isolated by `run_id`.
4. **Field round-trip fixtures** for every report type using small fixture data:
   - asthma: 9 checks, statuses, details JSON, labels
   - data cleaning: scalar columns + nested breakdown metrics
   - model training: summary/blend/severity/reactivity/LOSO + artifact registration + parent lineage
   - dataset card: raw/duplicate/severity/asthma metrics
   - glossary: 19 language coverage rows, total records, 140 review rows semantics
   - confusable pairs: 17 explicit + 60 automated examples, deterministic order, protected count
   - spelling baseline: 4 rows with JSON arrays
   - spelling benchmark: splits, scanned row, negative sets/examples, e2e rows, metadata/cost/speed metrics
   - translation benchmark: summary metrics, per-language rows incl. `test_labels`, 6 safety rows with actual state/found allergens
   - scan benchmark: multiple labels/sweep, summaries, photo rows, empty missed/false_alarms strings
5. **Render tests**: each renderer returns non-empty Markdown with expected headings/table rows from DB; no generated report files are written unless `--out` is passed.
6. **No-default-file regression tests** (subprocess or temp working dir/env): verify generators do not write their old report files by default and respect `ALLERSCAN_REPORT_DB`.
7. **Runtime-asset preservation tests**: verify `data/translation/*.json`, `data/spelling/*.json`, dictionary `.txt` files, `data/allergy_*.csv`, and `src/allergy_model.joblib` are still produced/used as files and are not required to live in SQLite.
8. **Legacy importer tests**: run importer on fixture legacy JSON/CSV/PNG in temp dir, verify row counts/timestamps/metadata and artifact hashes; verify rerun behavior is safe.
9. **Account DB/schema initialization tests**: temp `ALLERSCAN_USER_DB`; migrations create all account tables/indexes in section 12.2; re-init/idempotence; `foreign_keys = ON`, WAL, busy timeout, integrity/FK checks pass; DB path is separate from report DB.
10. **Fixed user ID and account service tests**:
   - two created users receive distinct positive database-assigned `user_id`s; repeated loads keep the same id; update/profile edit never changes `user_id`/`username`/`created_at`; rows belong only to their `user_id` (isolation).
   - duplicate username (including case-insensitive) rejected atomically; invalid fields/rating out of 1–3/age out of 0–110 rejected and roll back users/profile/child rows together.
   - password is stored only as PBKDF2 hash/salt/iterations, never plaintext; `authenticate_user` succeeds with correct password and returns `None` for wrong password/unknown username; `last_login_at` updates; generic UI error.
   - create/load round-trip captures `name` and every left-sidebar field: age, sex, asthma, eczema, family allergies, toggles, known/other/group/custom allergens with ratings, group memberships, and additive sensitivities.
   - `update_user_account` updates name + changed profile/allergen/custom/additive/group rows in one transaction, updates `updated_at`, leaves other users untouched, and rollback leaves original state on failure.
11. **Login page and sidebar AppTest/UI tests** (`streamlit.testing.v1.AppTest` or equivalent with temp `ALLERSCAN_USER_DB`):
   - unauthenticated: login page shows Login + Create new account; main AllerScan results/profile not rendered; login with bad credentials shows generic error; no user creation/DB write.
   - create account: fills name + username + password + sidebar info, submits → account/children inserted with database `user_id`, session enters main app, profile fields match saved values; logout returns to login page; login again restores same `user_id` and saved profile.
   - sidebar shows an **Edit** option; editing name/profile/allergen ratings/custom additives and saving persists to DB and updates displayed/inference values after rerun/relogin; Cancel discards changes; UI cannot change `user_id`.
   - account UI/app operations never create/read/write report DB or report output files.
12. **Report/account separation tests**: run report generators/CLI and assert `data/users.sqlite3` is untouched/absent; run auth/profile flows and assert `data/reports.sqlite3` is untouched/absent and no `reports/` generated files appear.

Verification commands to run after implementation:

```bash
pytest
pytest tests/test_reporting.py tests/test_accounts.py
python tools/report_cli.py init
python tools/report_cli.py check
python tools/report_cli.py list
```

Then exercise representative generators against the DB (at least cheap/fast ones; skip expensive training if needed):

```bash
python tools/validate_asthma_data.py
python tools/reproduce_section2.py
python tools/spelling_benchmark.py
python tools/translation_benchmark.py
python tools/scan_benchmark.py
python tools/build_multilingual_glossary.py
python tools/build_protected_list.py
python tools/import_legacy_reports.py   # one-time if legacy files exist
python tools/report_cli.py list
```

For `training/train_model.py` and `training/generate_dataset.py`, verify via a lightweight/unit fixture where full training is impractical; do not change training numerics.

### Acceptance criteria

- All 10 report types are persisted in SQLite with exact mapping above.
- Re-running any report generator appends a new run; old runs remain queryable.
- No default generated Markdown/JSON/CSV report files are written by the refactored generators, except explicit `--csv`/CLI exports/rendered `--out` outputs.
- Runtime JSON/TXT/CSV/JOBLIB assets still exist and work without the SQLite DB.
- Binary PNGs are files with metadata rows, never BLOBs in SQLite.
- SQLite integrity/foreign key checks pass; tests pass.
- README/docs no longer point at removed generated report files; they describe the DB and renderer CLI.
- No runtime/ML behavior changes or numerical drift from this refactor.
- Login page gates the app; users can create an account (name + left-sidebar info), log out, and log back in; each account has a fixed database-assigned `user_id` that never changes.
- All user information is stored/updated in `data/users.sqlite3` through login/edit flows; left sidebar has an Edit option and saved edits persist across reruns/relogins.
- Passwords are stored only as salted PBKDF2 hashes; account DB and report DB are separate files with separate env overrides.

---

## 11. Non-Negotiable Pitfalls to Avoid

- Do not put `multilingual_glossary.json` (32k records) or `protected_words.json` into SQLite; they are runtime assets.
- Do not put the full `spelling_benchmark_dataset.json` fixture into SQLite; it is benchmark input.
- Do not invent report values or change filtering/threshold logic.
- Do not store generated Markdown in DB columns.
- Do not store PNG/JPG bytes in SQLite.
- Do not treat `reports/asthma_validation_report.txt` and `reports/baseline_report.txt` as current generator outputs.
- Do not leave validator dependent on `data/cleaning_report.json` being freshly written.
- Do not make app startup read `data/reports.sqlite3`; it reads only `data/users.sqlite3` for auth/profile persistence.
- Do not store user/account/profile/auth tables in `data/reports.sqlite3`, or report tables in `data/users.sqlite3`; keep both DB files and env overrides independent.
- Do not store plaintext passwords, reversible password encoding, or log passwords; do not invent a client-supplied or mutable `user_id`; never reuse/reassign `user_id`.
- Do not allow unauthenticated access to the main app, and do not skip the sidebar Edit/Save persistence flow.
- Do not silently change the current Bengali review-sheet selection/labels while persisting it.
- Do not write to `reports/` tracked files by default during report generation; use `reports/generated/` only for explicit renders and keep it gitignored.

---

## 12. Complete Database Structure (All Tables, Columns, Types, Keys, Indexes, Relationships, and Variable Names)

This is the authoritative full database structure. There are **two independent local SQLite databases**:

| Logical DB | Default file (repo-relative) | Env override | Owner / module | Migration | Connection variables |
|---|---|---|---|---|---|
| Account/user DB | `data/users.sqlite3` | `ALLERSCAN_USER_DB` | `src/accounts/db.py`, `src/accounts/service.py`, `src/accounts/ui.py` | `src/accounts/migrations/001_initial.sql` | `USER_DB_PATH`, `get_user_connection()`, `init_user_db()` |
| Reporting DB | `data/reports.sqlite3` | `ALLERSCAN_REPORT_DB` | `src/reporting/db.py`, `store.py`, `render.py` | `src/reporting/migrations/001_initial.sql` | `REPORT_DB_PATH`, `get_connection()`, `init_db()` |

Path/variable constants:
- `DEFAULT_USER_DB_REL = Path("data/users.sqlite3")`, `USER_DB_ENV_VAR = "ALLERSCAN_USER_DB"`, override variable `ALLERSCAN_USER_DB`.
- `DEFAULT_REPORT_DB_REL = Path("data/reports.sqlite3")`, `REPORT_DB_ENV_VAR = "ALLERSCAN_REPORT_DB"`, override variable `ALLERSCAN_REPORT_DB`.
- Relative env paths resolve from repository root. `Path`/`str` connection paths stay local files. Both DBs use WAL sidecar files (`-wal`, `-shm`) and are gitignored.
- Every connection executes the same PRAGMAs:
  ```sql
  PRAGMA foreign_keys = ON;
  PRAGMA journal_mode = WAL;
  PRAGMA synchronous = NORMAL;
  PRAGMA busy_timeout = 5000;
  ```
- There are **no foreign keys across DB files** and no user data in `data/reports.sqlite3`; no report data in `data/users.sqlite3`.
- All timestamps are UTC ISO-8601 strings ending in `Z` (`utc_now_iso()` / `reporting` timestamp helper). SQLite booleans are `INTEGER` `0`/`1`; counts are `INTEGER`; ratios are `REAL` fractions (percent columns explicitly named `_pct` store percent points); small structured values use `*_json` `TEXT` (`json.dumps(..., ensure_ascii=False, sort_keys=True)`); no binary/BLOB columns exist.

### 12.1 Account/user database schema (`data/users.sqlite3`)

Exact DDL for `src/accounts/migrations/001_initial.sql`:

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL COLLATE NOCASE UNIQUE
        CHECK (length(trim(username)) BETWEEN 3 AND 64),
    name TEXT NOT NULL
        CHECK (length(trim(name)) BETWEEN 1 AND 120),
    password_hash TEXT NOT NULL,
    password_salt TEXT NOT NULL,
    password_algo TEXT NOT NULL DEFAULT 'pbkdf2_sha256'
        CHECK (password_algo = 'pbkdf2_sha256'),
    password_iterations INTEGER NOT NULL DEFAULT 600000
        CHECK (password_iterations >= 100000),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id INTEGER PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    age INTEGER NOT NULL DEFAULT 25 CHECK (age BETWEEN 0 AND 110),
    sex TEXT NOT NULL DEFAULT 'Not specified'
        CHECK (sex IN ('Female', 'Male', 'Not specified')),
    asthma_level REAL CHECK (
        asthma_level IS NULL OR asthma_level IN (0.0, 1.0, 2.0, 3.0)
    ),
    eczema INTEGER NOT NULL DEFAULT 0 CHECK (eczema IN (0, 1)),
    family_history_allergy INTEGER NOT NULL DEFAULT 0
        CHECK (family_history_allergy IN (0, 1)),
    show_additive_notes INTEGER NOT NULL DEFAULT 1
        CHECK (show_additive_notes IN (0, 1)),
    show_weak_additives INTEGER NOT NULL DEFAULT 0
        CHECK (show_weak_additives IN (0, 1)),
    check_spelling INTEGER NOT NULL DEFAULT 1
        CHECK (check_spelling IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_allergens (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    allergen_key TEXT NOT NULL CHECK (length(trim(allergen_key)) > 0),
    display_name TEXT NOT NULL CHECK (length(trim(display_name)) > 0),
    rating INTEGER NOT NULL DEFAULT 2 CHECK (rating BETWEEN 1 AND 3),
    source TEXT NOT NULL DEFAULT 'known'
        CHECK (source IN ('known', 'other', 'group_member')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, allergen_key)
);

CREATE INDEX IF NOT EXISTS idx_user_allergens_user
    ON user_allergens(user_id);

CREATE TABLE IF NOT EXISTS user_allergen_groups (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    group_key TEXT NOT NULL CHECK (length(trim(group_key)) > 0),
    display_name TEXT NOT NULL CHECK (length(trim(display_name)) > 0),
    rating INTEGER NOT NULL DEFAULT 2 CHECK (rating BETWEEN 1 AND 3),
    message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, group_key)
);

CREATE TABLE IF NOT EXISTS user_allergen_group_members (
    user_id INTEGER NOT NULL,
    group_key TEXT NOT NULL,
    member_key TEXT NOT NULL CHECK (length(trim(member_key)) > 0),
    ordinal INTEGER NOT NULL CHECK (ordinal >= 1),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    PRIMARY KEY (user_id, group_key, member_key),
    FOREIGN KEY (user_id, group_key)
        REFERENCES user_allergen_groups(user_id, group_key) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS user_custom_allergens (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    custom_key TEXT NOT NULL CHECK (length(trim(custom_key)) > 0),
    display_name TEXT NOT NULL CHECK (length(trim(display_name)) > 0),
    clean_term TEXT NOT NULL CHECK (length(trim(clean_term)) > 0),
    rating INTEGER NOT NULL DEFAULT 2 CHECK (rating BETWEEN 1 AND 3),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, custom_key)
);

CREATE INDEX IF NOT EXISTS idx_user_custom_allergens_user
    ON user_custom_allergens(user_id);

CREATE TABLE IF NOT EXISTS user_additive_sensitivities (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    additive_id TEXT NOT NULL CHECK (length(trim(additive_id)) > 0),
    additive_name TEXT NOT NULL CHECK (length(trim(additive_name)) > 0),
    clean_term TEXT NOT NULL CHECK (length(trim(clean_term)) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, additive_id)
);

CREATE INDEX IF NOT EXISTS idx_user_additive_sensitivities_user
    ON user_additive_sensitivities(user_id);
```

#### Account table/column/variable catalog

- **`schema_migrations`**: `version` INTEGER PK (`version`), `name` TEXT NOT NULL (`name`), `applied_at` TEXT NOT NULL (`applied_at`).
- **`users`**:
  - `user_id` INTEGER PK AUTOINCREMENT — fixed database-assigned account id; runtime variable `user_id`, session variable `st.session_state["auth_user_id"]`, never changed/reused.
  - `username` TEXT NOT NULL COLLATE NOCASE UNIQUE — login username (`username`, form `signup_username`/`login_username`), trimmed 3–64 chars.
  - `name` TEXT NOT NULL — user's name (`name`, form `signup_name`/`edit_name`), trimmed 1–120 chars.
  - `password_hash` TEXT NOT NULL — hex PBKDF2-HMAC-SHA256 digest (`password_hash`, returned by `hash_password(password)`).
  - `password_salt` TEXT NOT NULL — hex random 16-byte salt (`password_salt`).
  - `password_algo` TEXT NOT NULL DEFAULT `'pbkdf2_sha256'` (`password_algo`).
  - `password_iterations` INTEGER NOT NULL DEFAULT 600000, CHECK ≥ 100000 (`password_iterations`).
  - `created_at` TEXT NOT NULL — UTC ISO (`created_at`); set at insert, immutable.
  - `updated_at` TEXT NOT NULL — UTC ISO (`updated_at`); updated on name/profile changes.
  - `last_login_at` TEXT NULL — UTC ISO (`last_login_at`); updated by `authenticate_user`.
- **`user_profiles`** (1:1 with `users`):
  - `user_id` INTEGER PK/FK → `users.user_id` ON DELETE CASCADE (`user_id`).
  - `age` INTEGER NOT NULL DEFAULT 25, CHECK 0–110 — app sidebar variable `age`.
  - `sex` TEXT NOT NULL DEFAULT `'Not specified'`, CHECK in `('Female','Male','Not specified')` — app variable `sex_choice`; inference mapping `SEX = {"Female": 0, "Male": 1, "Not specified": None}`.
  - `asthma_level` REAL NULL, CHECK in `(0.0, 1.0, 2.0, 3.0)` — app `asthma_choice`/`asthma_val`: `No`→0.0, `Mild`→1.0, `Moderate`→2.0, `Severe`→3.0, `Not sure`→NULL; inference uses `asthma_val <= 3` (NULL means unknown/not sure).
  - `eczema` INTEGER NOT NULL DEFAULT 0, CHECK 0/1 — app variable `eczema`/`eczema_flag`.
  - `family_history_allergy` INTEGER NOT NULL DEFAULT 0, CHECK 0/1 — app variable `family`/`family_history_flag`.
  - `show_additive_notes` INTEGER NOT NULL DEFAULT 1, CHECK 0/1 — app sidebar `show_additives`/session key `show_additive_notes`.
  - `show_weak_additives` INTEGER NOT NULL DEFAULT 0, CHECK 0/1 — app sidebar `show_weak`/session key `show_weak_additives`.
  - `check_spelling` INTEGER NOT NULL DEFAULT 1, CHECK 0/1 — app sidebar `check_spelling`.
  - `created_at`/`updated_at` TEXT NOT NULL — UTC ISO (`created_at`, `updated_at`).
- **`user_allergens`** (all model/known/other/active group-member allergens with severity rating):
  - `user_id` INTEGER NOT NULL FK → `users.user_id` ON DELETE CASCADE (`user_id`).
  - `allergen_key` TEXT NOT NULL — canonical key from KB/app (`allergen_key`); PK `(user_id, allergen_key)`.
  - `display_name` TEXT NOT NULL — pretty/typed display name (`display_name`, from `kb.pretty(key)` or `other_matched[key]["name"]`).
  - `rating` INTEGER NOT NULL DEFAULT 2, CHECK 1–3 — app severity rating (`rating`, `profile[key]`, `other_matched[key]["rating"]`, group member rating).
  - `source` TEXT NOT NULL, CHECK `('known','other','group_member')` — source (`source`): `chosen` multiselect → `known`; `other_matched` → `other`; active `other_groups[g]["members"]` → `group_member`.
  - `created_at`/`updated_at` TEXT NOT NULL.
- **`user_allergen_groups`** (persisted `other_groups` entries):
  - `user_id` INTEGER NOT NULL FK → `users.user_id` ON DELETE CASCADE (`user_id`).
  - `group_key` TEXT NOT NULL — app `other_groups` dict key/`group_key`; PK `(user_id, group_key)`.
  - `display_name` TEXT NOT NULL — `other_groups[group_key]["display_name"]`.
  - `rating` INTEGER NOT NULL DEFAULT 2, CHECK 1–3 — `other_groups[group_key]["rating"]`.
  - `message` TEXT NOT NULL DEFAULT `''` — `other_groups[group_key]["message"]`.
  - `created_at`/`updated_at` TEXT NOT NULL.
- **`user_allergen_group_members`** (expanded group members; preserves `all_members` and active `members`):
  - `user_id`, `group_key` — composite FK → `user_allergen_groups(user_id, group_key)` ON DELETE CASCADE.
  - `member_key` TEXT NOT NULL — canonical member allergen key (`all_members`/`members` element); active members (`is_active = 1`) are also stored in `user_allergens` with `source = 'group_member'`. No FK on `member_key` because inactive `all_members` need not be active sensitivities.
  - `ordinal` INTEGER NOT NULL CHECK ≥ 1 — deterministic order of `all_members`.
  - `is_active` INTEGER NOT NULL DEFAULT 1, CHECK 0/1 — `1` for keys present in `other_groups[group_key]["members"]` (also inserted into `user_allergens`), `0` for inactive `all_members` only.
  - PK `(user_id, group_key, member_key)`.
- **`user_custom_allergens`** (persisted `other_custom` entries):
  - `user_id` INTEGER NOT NULL FK → `users.user_id` ON DELETE CASCADE.
  - `custom_key` TEXT NOT NULL — app `other_custom` dict key / `item.custom_key`; PK `(user_id, custom_key)`.
  - `display_name` TEXT NOT NULL — `other_custom[custom_key]["display_name"]`.
  - `clean_term` TEXT NOT NULL — `other_custom[custom_key]["clean_term"]`.
  - `rating` INTEGER NOT NULL DEFAULT 2, CHECK 1–3 — `other_custom[custom_key]["rating"]`.
  - `created_at`/`updated_at` TEXT NOT NULL.
- **`user_additive_sensitivities`** (persisted `other_additives` entries):
  - `user_id` INTEGER NOT NULL FK → `users.user_id` ON DELETE CASCADE.
  - `additive_id` TEXT NOT NULL — app `other_additives` dict key / `id`; PK `(user_id, additive_id)`.
  - `additive_name` TEXT NOT NULL — `other_additives[additive_id]["name"]`.
  - `clean_term` TEXT NOT NULL — `other_additives[additive_id]["clean_term"]`.
  - `created_at`/`updated_at` TEXT NOT NULL.

#### Account database relationships/indexes

- `users` 1—1 `user_profiles` via `user_profiles.user_id` (cascade delete profile with user).
- `users` 1—N `user_allergens`, `user_allergen_groups`, `user_custom_allergens`, `user_additive_sensitivities` via `user_id` (cascade delete).
- `user_allergen_groups` 1—N `user_allergen_group_members` via `(user_id, group_key)` (cascade delete).
- Logically, active `user_allergen_group_members` (`is_active = 1`) correspond to `user_allergens` rows with `source = 'group_member'` for the same `(user_id, allergen_key = member_key)`; inactive members are retained only for the group's `all_members` list.
- Unique implicit indexes: `users.username` (`UNIQUE COLLATE NOCASE`), each table's primary key. Explicit indexes: `idx_user_allergens_user`, `idx_user_custom_allergens_user`, `idx_user_additive_sensitivities_user`.
- `users.user_id` is the only fixed account identifier; nothing updates it; every user-owned query filters by it.

### 12.2 Reporting database schema (`data/reports.sqlite3`)

Exact DDL for `src/reporting/migrations/001_initial.sql`:

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS report_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uuid TEXT NOT NULL UNIQUE,
    report_type TEXT NOT NULL,
    generator TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    parent_run_id INTEGER REFERENCES report_runs(run_id) ON DELETE SET NULL,
    git_commit TEXT,
    git_dirty INTEGER CHECK (git_dirty IN (0, 1)),
    source_fingerprint TEXT,
    status TEXT NOT NULL DEFAULT 'success'
        CHECK (status IN ('success', 'failed', 'partial')),
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_report_runs_type_time
    ON report_runs(report_type, generated_at DESC, run_id DESC);

CREATE INDEX IF NOT EXISTS idx_report_runs_parent
    ON report_runs(parent_run_id);

CREATE TABLE IF NOT EXISTS report_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    metric_key TEXT NOT NULL,
    value_num REAL,
    value_text TEXT,
    value_json TEXT,
    unit TEXT,
    CHECK (value_num IS NOT NULL OR value_text IS NOT NULL OR value_json IS NOT NULL),
    UNIQUE (run_id, section, subject, metric_key)
);

CREATE INDEX IF NOT EXISTS idx_report_metrics_lookup
    ON report_metrics(section, metric_key, subject);

CREATE TABLE IF NOT EXISTS report_checks (
    check_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    check_key TEXT NOT NULL,
    check_number INTEGER,
    title TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL', 'WARN', 'SKIP')),
    details_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (run_id, check_key)
);

CREATE TABLE IF NOT EXISTS report_artifacts (
    artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (run_id, kind, relative_path)
);

CREATE TABLE IF NOT EXISTS data_cleaning_reports (
    run_id INTEGER PRIMARY KEY REFERENCES report_runs(run_id) ON DELETE CASCADE,
    loaded_precleaned INTEGER NOT NULL DEFAULT 0 CHECK (loaded_precleaned IN (0, 1)),
    source_path TEXT,
    rows_in INTEGER,
    exact_duplicates_dropped INTEGER,
    allergen_names_changed INTEGER,
    unknown_allergen_dropped INTEGER,
    unreadable_reacted_dropped INTEGER,
    invalid_severity_dropped INTEGER,
    legacy_asthma_answers_set_missing INTEGER,
    impossible_age_set_missing INTEGER,
    profile_target_contradictions_dropped INTEGER,
    same_person_question_dropped INTEGER,
    protein_flag_cells_repaired INTEGER,
    rows_out INTEGER NOT NULL,
    persons INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS glossary_language_coverage (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    language_code TEXT NOT NULL,
    total_terms INTEGER NOT NULL,
    allergen_terms INTEGER NOT NULL,
    harmless_food_terms INTEGER NOT NULL,
    native_reviewed_terms INTEGER NOT NULL,
    share_reviewed_pct REAL NOT NULL,
    sources_and_licences TEXT NOT NULL,
    PRIMARY KEY (run_id, language_code)
);

CREATE TABLE IF NOT EXISTS glossary_review_items (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    term TEXT NOT NULL,
    canonical_key TEXT NOT NULL,
    english_food_name TEXT NOT NULL,
    review_status TEXT NOT NULL,
    notes TEXT NOT NULL,
    PRIMARY KEY (run_id, ordinal),
    UNIQUE (run_id, term, canonical_key)
);

CREATE TABLE IF NOT EXISTS spelling_confusable_pairs (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    section TEXT NOT NULL CHECK (section IN ('spec_highlight', 'automated_sample')),
    ordinal INTEGER NOT NULL,
    allergen_word TEXT NOT NULL,
    confusable_word TEXT NOT NULL,
    edit_distance INTEGER NOT NULL,
    category TEXT,
    protection_status TEXT,
    note TEXT,
    PRIMARY KEY (run_id, section, ordinal)
);

CREATE TABLE IF NOT EXISTS spelling_baseline_cases (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    category TEXT NOT NULL,
    input_text TEXT NOT NULL,
    intended_allergens_json TEXT NOT NULL,
    parser_found_json TEXT NOT NULL,
    healed_text TEXT NOT NULL,
    parser_on_healed_json TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    PRIMARY KEY (run_id, ordinal)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_splits (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    split_key TEXT NOT NULL CHECK (split_key IN
        ('held_out_misspellings', 'train_misspellings', 'all_misspellings', 'scanned_metrics')),
    total INTEGER NOT NULL,
    corrected INTEGER NOT NULL,
    possible INTEGER NOT NULL,
    silent_misses INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    coverage REAL NOT NULL,
    silent_miss_rate REAL,
    CHECK (split_key <> 'scanned_metrics' OR variant_key = 'variant_b_layered'),
    PRIMARY KEY (run_id, variant_key, split_key)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_negative_sets (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    total INTEGER NOT NULL,
    harmful_corrections INTEGER NOT NULL,
    harmful_rate REAL NOT NULL,
    PRIMARY KEY (run_id, variant_key)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_negative_examples (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    ordinal INTEGER NOT NULL,
    original_token TEXT NOT NULL,
    corrected_token TEXT NOT NULL,
    PRIMARY KEY (run_id, variant_key, ordinal)
);

CREATE TABLE IF NOT EXISTS spelling_benchmark_e2e (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    variant_key TEXT NOT NULL CHECK (variant_key IN ('variant_a_baseline', 'variant_b_layered')),
    rate_key TEXT NOT NULL CHECK (rate_key IN ('typo_rate_1', 'typo_rate_2')),
    true_positives INTEGER NOT NULL,
    false_positives INTEGER NOT NULL,
    ground_truth_total INTEGER NOT NULL,
    recall REAL NOT NULL,
    precision REAL NOT NULL,
    f1 REAL NOT NULL,
    PRIMARY KEY (run_id, variant_key, rate_key)
);

CREATE TABLE IF NOT EXISTS translation_language_results (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    language_code TEXT NOT NULL,
    test_labels INTEGER NOT NULL,
    expected INTEGER NOT NULL,
    route_a_hits INTEGER NOT NULL,
    route_b_hits INTEGER NOT NULL,
    fused_hits INTEGER NOT NULL,
    PRIMARY KEY (run_id, language_code)
);

CREATE TABLE IF NOT EXISTS translation_safety_checks (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    case_order INTEGER NOT NULL,
    language_code TEXT,
    input_text TEXT NOT NULL,
    reason TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    expected_state TEXT,
    actual_state TEXT,
    safe_verdict_allowed_expected INTEGER,
    safe_verdict_allowed_actual INTEGER,
    must_not_contain_json TEXT,
    found_allergens_json TEXT,
    PRIMARY KEY (run_id, case_order)
);

CREATE TABLE IF NOT EXISTS scan_benchmark_summaries (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    photos INTEGER NOT NULL,
    read_ok INTEGER NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    recall_incl_uncertain REAL NOT NULL,
    missed_allergens INTEGER NOT NULL,
    photos_with_a_miss INTEGER NOT NULL,
    mean_word_f1 REAL NOT NULL,
    mean_seconds REAL NOT NULL,
    PRIMARY KEY (run_id, label)
);

CREATE TABLE IF NOT EXISTS scan_benchmark_photos (
    run_id INTEGER NOT NULL REFERENCES report_runs(run_id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    photo TEXT NOT NULL,
    ok INTEGER NOT NULL CHECK (ok IN (0, 1)),
    expected INTEGER NOT NULL,
    tp INTEGER NOT NULL,
    fp INTEGER NOT NULL,
    fn INTEGER NOT NULL,
    fn_after_uncertain INTEGER NOT NULL,
    missed TEXT NOT NULL,
    false_alarms TEXT NOT NULL,
    word_f1 REAL NOT NULL,
    rotation TEXT,
    skew TEXT,
    seconds REAL NOT NULL,
    PRIMARY KEY (run_id, label, photo)
);
```

#### Report table/column/variable catalog

- **`schema_migrations`**: `version` INTEGER PK, `name` TEXT NOT NULL, `applied_at` TEXT NOT NULL (migration runner variables `version`, `name`, `applied_at`).
- **`report_runs`** (one row per generator invocation, append-only):
  - `run_id` INTEGER PK AUTOINCREMENT (`run_id`; numeric run identifier).
  - `run_uuid` TEXT NOT NULL UNIQUE (`run_uuid`; `uuid.uuid4()` string; artifact parent directory `reports/artifacts/<run_uuid>/`).
  - `report_type` TEXT NOT NULL (`report_type`; one of the 10 exact strings in section 6).
  - `generator` TEXT NOT NULL (`generator`; repo-relative script path).
  - `generated_at` TEXT NOT NULL (`generated_at`; report's own/generation UTC timestamp).
  - `recorded_at` TEXT NOT NULL (`recorded_at`; actual DB insert UTC time).
  - `parent_run_id` INTEGER NULL FK → `report_runs.run_id` ON DELETE SET NULL (`parent_run_id`; e.g. `model_training` → `data_cleaning`).
  - `git_commit` TEXT NULL (`git_commit`; `git rev-parse HEAD` or NULL).
  - `git_dirty` INTEGER NULL CHECK 0/1 (`git_dirty`; dirty flag from `git status --porcelain` or NULL).
  - `source_fingerprint` TEXT NULL (`source_fingerprint`; SHA-256 hex of canonical inputs).
  - `status` TEXT NOT NULL DEFAULT `'success'`, CHECK in `('success','failed','partial')` (`status`).
  - `metadata_json` TEXT NOT NULL DEFAULT `'{}'` (`metadata_json`; small config/CLI/import metadata only).
- **`report_metrics`** (normalized numeric/text/boolean metrics; `report_metrics` row variables `section`, `subject`, `metric_key`, `value_num`, `value_text`, `value_json`, `unit`):
  - `metric_id` INTEGER PK AUTOINCREMENT.
  - `run_id` INTEGER NOT NULL FK → `report_runs.run_id` ON DELETE CASCADE.
  - `section` TEXT NOT NULL; `subject` TEXT NOT NULL DEFAULT `''`; `metric_key` TEXT NOT NULL — unique tuple `(run_id, section, subject, metric_key)`.
  - `value_num` REAL NULL; `value_text` TEXT NULL; `value_json` TEXT NULL — at least one non-NULL CHECK.
  - `unit` TEXT NULL (`ratio`, `percent`, `ms`, `minutes`, `count`, `score`, `boolean`, `string`).
- **`report_checks`** (asthma validation checks):
  - `check_id` INTEGER PK AUTOINCREMENT.
  - `run_id` INTEGER NOT NULL FK → `report_runs.run_id` ON DELETE CASCADE.
  - `check_key` TEXT NOT NULL (`check_1_prevalence` … `check_9_overall_severity`); `check_number` INTEGER NULL (1–9); `title` TEXT NOT NULL; `status` TEXT NOT NULL CHECK in `('PASS','FAIL','WARN','SKIP')`; `details_json` TEXT NOT NULL DEFAULT `'{}'` (exact check JSON object). UNIQUE `(run_id, check_key)`.
- **`report_artifacts`** (PNG metadata only; no BYTES/BLOBs):
  - `artifact_id` INTEGER PK AUTOINCREMENT.
  - `run_id` INTEGER NOT NULL FK → `report_runs.run_id` ON DELETE CASCADE.
  - `kind` TEXT NOT NULL (`confusion_matrix`/`reactivity_calibration`/`feature_importance`); `relative_path` TEXT NOT NULL (repo-relative POSIX path); `mime_type` TEXT NOT NULL (`image/png`); `sha256` TEXT NOT NULL; `size_bytes` INTEGER NOT NULL CHECK ≥ 0; `metadata_json` TEXT NOT NULL DEFAULT `'{}'`; UNIQUE `(run_id, kind, relative_path)`.
- **`data_cleaning_reports`** (1:1 with a `data_cleaning` run):
  - `run_id` INTEGER PK FK → `report_runs.run_id` ON DELETE CASCADE.
  - `loaded_precleaned` INTEGER NOT NULL DEFAULT 0 CHECK 0/1 (`loaded_precleaned`).
  - `source_path` TEXT NULL (`source_path`).
  - `rows_in`, `exact_duplicates_dropped`, `allergen_names_changed`, `unknown_allergen_dropped`, `unreadable_reacted_dropped`, `invalid_severity_dropped`, `legacy_asthma_answers_set_missing`, `impossible_age_set_missing`, `profile_target_contradictions_dropped`, `same_person_question_dropped`, `protein_flag_cells_repaired` — INTEGER NULL, exact same variable names as `cleaning_report.json` fields.
  - `rows_out` INTEGER NOT NULL (`rows_out`), `persons` INTEGER NOT NULL (`persons`).
- **`glossary_language_coverage`** (`glossary_coverage_review` per-language rows, 19 current):
  - `run_id` INTEGER NOT NULL FK → `report_runs.run_id` ON DELETE CASCADE.
  - `language_code` TEXT NOT NULL (`language_code`); `total_terms`, `allergen_terms`, `harmless_food_terms`, `native_reviewed_terms` INTEGER NOT NULL; `share_reviewed_pct` REAL NOT NULL (`share_reviewed_pct`); `sources_and_licences` TEXT NOT NULL. PK `(run_id, language_code)`.
- **`glossary_review_items`** (Bengali review sheet rows):
  - `run_id` INTEGER NOT NULL FK; `ordinal` INTEGER NOT NULL; `term` TEXT NOT NULL (`r['term']`); `canonical_key` TEXT NOT NULL (`r['canonical_key']`); `english_food_name` TEXT NOT NULL; `review_status` TEXT NOT NULL (`"Verified (Starter)"`); `notes` TEXT NOT NULL (`"Native culinary term"`). PK `(run_id, ordinal)`, UNIQUE `(run_id, term, canonical_key)`.
- **`spelling_confusable_pairs`** (`spelling_confusable_pairs`):
  - `run_id` INTEGER NOT NULL FK; `section` TEXT NOT NULL CHECK `('spec_highlight','automated_sample')`; `ordinal` INTEGER NOT NULL; `allergen_word` TEXT NOT NULL; `confusable_word` TEXT NOT NULL; `edit_distance` INTEGER NOT NULL; `category` TEXT NULL (`Allergen-Allergen`/`Allergen-English` for automated sample); `protection_status` TEXT NULL (`PROTECTED`/`PROTECTED + POSSIBLE` for spec); `note` TEXT NULL (spec note). PK `(run_id, section, ordinal)`.
- **`spelling_baseline_cases`** (`spelling_baseline_reproduction`, 4 cases):
  - `run_id` INTEGER NOT NULL FK; `ordinal` INTEGER NOT NULL; `category` TEXT NOT NULL (`tc["category"]`); `input_text` TEXT NOT NULL (`tc["input"]`/`inp`); `intended_allergens_json` TEXT NOT NULL (JSON array `tc["intended"]`); `parser_found_json` TEXT NOT NULL (JSON array `sorted(parse_label(inp).keys())`); `healed_text` TEXT NOT NULL (`heal_line_tokens(inp)`); `parser_on_healed_json` TEXT NOT NULL (JSON array `sorted(parse_label(healed).keys())`); `diagnosis` TEXT NOT NULL. PK `(run_id, ordinal)`.
- **`spelling_benchmark_splits`** (`spelling_benchmark` split metrics):
  - `run_id` INTEGER NOT NULL FK; `variant_key` TEXT NOT NULL CHECK `('variant_a_baseline','variant_b_layered')`; `split_key` TEXT NOT NULL CHECK `('held_out_misspellings','train_misspellings','all_misspellings','scanned_metrics')`; `total`, `corrected`, `possible`, `silent_misses` INTEGER NOT NULL; `accuracy`, `coverage` REAL NOT NULL; `silent_miss_rate` REAL NULL (NULL for `scanned_metrics`); CHECK `split_key <> 'scanned_metrics' OR variant_key = 'variant_b_layered'`; PK `(run_id, variant_key, split_key)`.
- **`spelling_benchmark_negative_sets`**:
  - `run_id` INTEGER NOT NULL FK; `variant_key` TEXT NOT NULL same CHECK; `total`, `harmful_corrections` INTEGER NOT NULL; `harmful_rate` REAL NOT NULL; PK `(run_id, variant_key)`.
- **`spelling_benchmark_negative_examples`**:
  - `run_id` INTEGER NOT NULL FK; `variant_key` TEXT NOT NULL; `ordinal` INTEGER NOT NULL; `original_token` TEXT NOT NULL (example pair `[0]`); `corrected_token` TEXT NOT NULL (example pair `[1]`); PK `(run_id, variant_key, ordinal)`.
- **`spelling_benchmark_e2e`**:
  - `run_id` INTEGER NOT NULL FK; `variant_key` TEXT NOT NULL; `rate_key` TEXT NOT NULL CHECK `('typo_rate_1','typo_rate_2')` (maps `e2e_rate_1`/`e2e_rate_2`); `true_positives`, `false_positives`, `ground_truth_total` INTEGER NOT NULL; `recall`, `precision`, `f1` REAL NOT NULL; PK `(run_id, variant_key, rate_key)`.
- **`translation_language_results`** (`translation_benchmark` per-language):
  - `run_id` INTEGER NOT NULL FK; `language_code` TEXT NOT NULL; `test_labels` INTEGER NOT NULL (count of `BENCHMARK_CASES` for language); `expected`, `route_a_hits`, `route_b_hits`, `fused_hits` INTEGER NOT NULL; PK `(run_id, language_code)`.
- **`translation_safety_checks`** (`translation_benchmark` executed `SAFETY_CASES`):
  - `run_id` INTEGER NOT NULL FK; `case_order` INTEGER NOT NULL; `language_code` TEXT NULL (case `lang`); `input_text` TEXT NOT NULL (case `text`); `reason` TEXT NOT NULL; `passed` INTEGER NOT NULL CHECK 0/1; `expected_state` TEXT NULL; `actual_state` TEXT NULL (`res.verification_state`); `safe_verdict_allowed_expected` INTEGER NULL; `safe_verdict_allowed_actual` INTEGER NULL; `must_not_contain_json` TEXT NULL; `found_allergens_json` TEXT NULL. PK `(run_id, case_order)`.
- **`scan_benchmark_summaries`** (`scan_benchmark` summary rows):
  - `run_id` INTEGER NOT NULL FK; `label` TEXT NOT NULL (CSV `run` value/sweep label); `photos`, `read_ok`, `missed_allergens`, `photos_with_a_miss` INTEGER NOT NULL; `precision`, `recall`, `recall_incl_uncertain`, `mean_word_f1`, `mean_seconds` REAL NOT NULL; PK `(run_id, label)`.
- **`scan_benchmark_photos`** (`scan_benchmark` per-photo CSV rows):
  - `run_id` INTEGER NOT NULL FK; `label` TEXT NOT NULL (CSV `run`); `photo` TEXT NOT NULL; `ok` INTEGER NOT NULL CHECK 0/1; `expected`, `tp`, `fp`, `fn`, `fn_after_uncertain` INTEGER NOT NULL; `missed` TEXT NOT NULL (empty string if CSV empty); `false_alarms` TEXT NOT NULL (empty string if CSV empty); `word_f1` REAL NOT NULL; `rotation` TEXT NULL; `skew` TEXT NULL; `seconds` REAL NOT NULL; PK `(run_id, label, photo)`.

#### Reporting database relationships/indexes

- `report_runs` 1—1 `data_cleaning_reports` via `data_cleaning_reports.run_id` ON DELETE CASCADE.
- `report_runs` 1—N `report_metrics`, `report_checks`, `report_artifacts`, `glossary_language_coverage`, `glossary_review_items`, `spelling_confusable_pairs`, `spelling_baseline_cases`, `spelling_benchmark_splits`, `spelling_benchmark_negative_sets`, `spelling_benchmark_negative_examples`, `spelling_benchmark_e2e`, `translation_language_results`, `translation_safety_checks`, `scan_benchmark_summaries`, `scan_benchmark_photos` via `run_id` ON DELETE CASCADE.
- `report_runs.parent_run_id` self-references `report_runs.run_id` ON DELETE SET NULL.
- Explicit indexes: `idx_report_runs_type_time` on `report_runs(report_type, generated_at DESC, run_id DESC)`; `idx_report_runs_parent` on `report_runs(parent_run_id)`; `idx_report_metrics_lookup` on `report_metrics(section, metric_key, subject)`. Unique implicit indexes cover `report_runs.run_uuid`, `report_metrics(run_id, section, subject, metric_key)`, `report_checks(run_id, check_key)`, `report_artifacts(run_id, kind, relative_path)`, `glossary_review_items(run_id, term, canonical_key)`, and every table's primary key.

### 12.3 End-to-end variable-name map (UI/app -> DB -> report)

- Auth/session/UI variables: `auth_user_id` → `users.user_id`; `login_username`/`signup_username`/`username` → `users.username`; `signup_name`/`edit_name`/`name` → `users.name`; `hash_password(password)` → `users.password_hash`, `password_salt`, `password_algo`, `password_iterations`; `created_at`/`updated_at`/`last_login_at` → same `users` columns.
- Sidebar variables: `age` → `user_profiles.age`; `sex_choice`/`SEX` → `user_profiles.sex`; `asthma_choice`/`asthma_val` → `user_profiles.asthma_level`; `eczema`/`eczema_flag` → `user_profiles.eczema`; `family`/`family_history_flag` → `user_profiles.family_history_allergy`; `show_additives`/`show_weak`/`check_spelling` → `user_profiles.show_additive_notes`/`show_weak_additives`/`check_spelling`.
- Allergen sidebar variables: `chosen`/`other_matched` keys + `profile` ratings → `user_allergens(allergen_key, display_name, rating, source)`; `other_groups[group_key]` (`display_name`, `rating`, `message`, `all_members`, `members`) → `user_allergen_groups` + `user_allergen_group_members` (+ active member rows in `user_allergens` with `source='group_member'`); `other_custom[custom_key]` (`key`, `display_name`, `clean_term`, `rating`) → `user_custom_allergens`; `other_additives[additive_id]` (`id`, `name`, `clean_term`) → `user_additive_sensitivities`.
- Report-writer variables: `run_id`/`run_uuid`/`report_type`/`generator`/`generated_at`/`recorded_at`/`parent_run_id`/`git_commit`/`git_dirty`/`source_fingerprint`/`status`/`metadata_json` → `report_runs`; `section`/`subject`/`metric_key`/`value_num`/`value_text`/`value_json`/`unit` → `report_metrics`; `check_key`/`check_number`/`title`/`status`/`details_json` → `report_checks`; `kind`/`relative_path`/`mime_type`/`sha256`/`size_bytes`/`metadata_json` → `report_artifacts`; cleaning report dict keys → `data_cleaning_reports` columns of the same names (and nested `asthma_level_counts`/`missing_after_cleaning` → `report_metrics` section `cleaning_breakdown`); metrics JSON keys → `report_metrics` sections/subjects in section 6.3; dataset-card constants/values (`N_RAW`, `N_DUP`, `df`) → `report_metrics` sections in section 6.4; glossary `records`/`STATEMENT_PHRASES` → `glossary_language_coverage`/`glossary_review_items`/`report_metrics`; confusable `protected_words`/highlight/automated pairs → `spelling_confusable_pairs`/`report_metrics`; baseline `TEST_CASES`/`parse_label`/`heal_line_tokens` → `spelling_baseline_cases`; spelling benchmark JSON `variant_a_baseline`/`variant_b_layered`/splits/negative_set/examples/e2e/speed/metadata → `spelling_benchmark_splits`/`spelling_benchmark_negative_sets`/`spelling_benchmark_negative_examples`/`spelling_benchmark_e2e`/`report_metrics`; translation JSON `per_language_results`/`BENCHMARK_CASES`/`SAFETY_CASES`/summary → `translation_language_results`/`translation_safety_checks`/`report_metrics`; scan CSV `run`/`photo`/`ok`/`expected`/`tp`/`fp`/`fn`/`fn_after_uncertain`/`missed`/`false_alarms`/`word_f1`/`rotation`/`skew`/`seconds` → `scan_benchmark_photos(label=run, ...)`, summary dict keys → `scan_benchmark_summaries(label=run, ...)`.
