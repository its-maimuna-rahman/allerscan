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
