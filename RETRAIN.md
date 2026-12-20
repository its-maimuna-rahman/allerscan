# AllerScan v3 — Owner Retraining & CPU Artifact Handover (`RETRAIN.md`)

Per Rule R5, v3 code delivery did **not** run model training or regenerate `data/allergy_raw_50k.csv`. The existing v2 artifact (`src/allergy_model.joblib`, 143 allergens) continues to work safely on CPU via v3's runtime guards (`device="cpu"` override, `apply_rating_guard`, `decide_severity`, `sanitize_profile`, and `profile_match_only` mode).

Run the commands below when you are ready to build the full v3 model.

---

## 1. Items Waiting on Retraining (`[RETRAIN]`)

| ID | What changed in code | Why retraining activates it |
|---|---|---|
| **A-C3** | Added `cocoa` (and chocolate synonyms) to `src/allergen_kb.py` | v2 model only knows 143 categories; currently runs in `profile_match_only` mode until retrained. |
| **A-H8** | Added `duck` and `goose` to `src/allergen_kb.py` | Currently run in `profile_match_only` mode until retrained. |
| **A-H2** | Added portable CPU export (`.ubj`, `.cbm`, `.txt`) + `models/artifact_meta.json` in `training/train_model.py` | Creates GPU-free portable artifacts with sha256 checksums and version metadata. |
| **A-H10** | Unified `CROSS_LINK_THRESHOLD = 0.20` in `src/pipeline.py` (`n_related_known`, `related_sev`, `related_wmean_sev`) and fixed milk symmetry + deleted `sesame_seed->chestnut` | Retraining aligns tree splits with the 0.20 threshold and symmetric milk links. |
| **A-M6** | Refined protein-family flags in `src/allergen_kb.py` (separated seeds, legumes, and soybean from tree-nut/peanut stereotypes) | Retraining updates tree weights for the cleaner protein flags. |
| **A-H12** | Replaced discontinuous age-bin cliff with `smooth_age_effect(age)` in `training/generate_dataset.py` | Eliminates the v2 age-18 vs age-30 spike artefact across swept pairs. |
| **A-M10** | Added `max_linked_rating` feature, monotone constraints, rare-allergen floor (`>= 300` rows/allergen), and `--eval-variant` out-of-formula test set | Improves rare-allergen estimates (`sorghum`, `donkey_milk`, `cocoa`, `duck`, `goose`) and verifies out-of-formula generalization. |
| **A-L6** | Added monotone constraints on `has_asthma` | Prevents tiny non-monotonic wobble (`0.108 -> 0.106`) between asthma level 0 and 1. |
| **C-C1** | Replaced `"None"` with `"No asthma"` in `generate_dataset.py` and switched raw CSV loaders to `keep_default_na=False` | Stops pandas from eating 6,805 Level-0 rows into `NaN`, fixing the 8x missingness inflation and restoring `"Not sure"` (`NaN`) predictions to population average. |
| **C-M6** | Generated infant fractional ages once per person and grouped demographic missingness by `person_id` | Eliminates 426 multi-age infants and 5,778 mixed-`NaN` persons in synthetic data. |

---

## 2. Exact Retrain Commands

Activate your virtual environment first:

```bash
source ~/pytorch_env/bin/activate
```

### Step 1 — Generate the v3 synthetic training dataset and out-of-formula eval set

```bash
python training/generate_dataset.py
python training/generate_dataset.py --eval-variant
```

### Step 2 — Run the full training pipeline (prints all stats to terminal)

```bash
python training/train_model.py
```

*(Optional flags: `--device cpu` to train on CPU only; `--skip-loso` to skip Leave-One-Source-Out; `--quick` for a 2-fold smoke run.)*

### Expected Terminal Sections During Training

`training/train_model.py` prints these sections to your terminal:
- **Section 0:** Hardware (CPU/GPU/CUDA), library versions (`lightgbm`, `xgboost`, `catboost`, `sklearn`, `pandas`, `numpy`), folds/seeds, start time.
- **Section 1:** Raw cleaning report (`CleanStats`), per-allergen row & reacted-row coverage (confirming 0 allergens below the 300-row floor, including `cocoa`, `duck`, `goose`), source cohort shares, row types, 3-tier severity mix.
- **Section 2:** Person-grouped 80% / 20% train/test split counts.
- **Section 3 & 4:** 5-seed × 5-fold Stratified Group K-Fold CV metrics per iteration + OOF accuracy, QWK, logloss, severe threshold `t_sev`, and reactivity AUC.
- **Section 5:** Held-out synthetic evaluation (plain argmax & safety rule), classification report, confusion matrix, per-slice tables (row type, cohort, food group, asthma level, age band, sex), worst slice, **out-of-formula synthetic eval-variant metrics**, and reactivity calibration/ECE.
- **Section 6:** Leave-One-Source-Out (LOSO) across all 5 cohorts.
- **Section 7:** All 15 clinical sanity probes (`PASS`/`FAIL` with exact numbers, including `almond=1 -> cashew` and asthma monotonicity).
- **Section 8 & Final Summary:** Portable CPU artifacts saved to `models/` (`artifact_meta.json` + `.ubj`/`.cbm`/`.txt`), legacy `src/allergy_model.joblib`, plots under `reports/artifacts/<run_uuid>/`, and `data_cleaning` / `model_training` runs in `data/reports.sqlite3` (view with `python tools/report_cli.py render --type model_training`).

---

## 3. Post-Retrain Verification Checklist

Run these commands after retraining finishes:

```bash
# 1. Verify all 10 asthma & MNAR checks on the regenerated cleaned data
python tools/validate_asthma_data.py

# 2. Run the model safety, monotonicity, age 18 vs 30, and rating-probe sweep
python tools/model_sweep.py

# 3. Verify CPU-only inference & portable artifact metadata checksums
CUDA_VISIBLE_DEVICES="" pytest tests/test_model_cross_v3.py -v

# 4. Run full test suite and 132-item flaw battery
pytest -q
python tools/flaw_battery.py
```

Confirm:
- `tools/validate_asthma_data.py` prints `ALL 10 CHECKS PASSED` (true missing rate ~1.5–3.5%, `P(L3|NaN)` matches population average).
- `tools/model_sweep.py` reports: `NaN count: 0`, `Prob-sum errors: 0`, `Level range errors: 0`, `Threshold rule errors: 0`, `Phantom cross pairs: 0`, `almond=1 -> cashew` `E <= 1.85` & `P3 <= 0.25`, asthma monotonic `0 -> 1 -> 2 -> 3`, and minimal age 18 vs 30 difference.
- `models/artifact_meta.json` exists with sha256 checksums for all `.ubj`, `.cbm`, and `.txt` files.

---

## 4. Alternative Path: Make the Existing v2 Model CPU-Portable Without Retraining

If you want portable CPU artifacts immediately without re-running full training, run:

```bash
python tools/convert_artifact_cpu.py
```

This exports the existing `src/allergy_model.joblib` into `models/` (`.txt`, `.ubj` with `device="cpu"`, `.cbm`) and writes `models/artifact_meta.json`. `src/model.py` automatically prefers `models/artifact_meta.json` whenever present.

---

## 5. What Changes Automatically After Retraining

- **`cocoa`, `duck`, and `goose`** move from `profile_match_only` cards (user rating only, no probabilities) to full model-backed severity & TreeSHAP cards because `models/artifact_meta.json` will list all 146 categories in `trained_allergens`.
- **Age 18 vs 30 spike** disappears once trained on the smooth continuous age curve.
- **`models/artifact_meta.json`** is loaded by default on both CPU-only and GPU machines with checksum & library-version verification.
