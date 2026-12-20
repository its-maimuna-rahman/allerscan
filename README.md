# AllerScan v3: Clinical Food Allergy Risk Triage & Multilingual Verification Engine

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Ensemble](https://img.shields.io/badge/Ensemble-LightGBM%20%2B%20XGBoost%20%2B%20CatBoost-orange.svg)](https://github.com)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-red.svg)](https://streamlit.io/)
[![Test Suite](https://img.shields.io/badge/Tests-712%20pytest%20cases-brightgreen.svg)](tests/)
[![Multilingual](https://img.shields.io/badge/Languages-19%20Supported-purple.svg)](docs/translation.md)
[![Spelling Safety](https://img.shields.io/badge/Harmful%20Corrections-0.00%25-success.svg)](#benchmarks)

**AllerScan v3** is a food-allergy risk assessment, ingredient verification, and emergency triage tool. It combines machine learning (trained on synthetic data), biochemical protein taxonomy, optical character recognition (OCR), clause-scoped natural language processing (NLP), multi-layer spelling correction, and offline multilingual matching to evaluate food allergy risks from physical packaging photos, product barcodes, dish names, or ingredient lists.

Instead of generic population averages ("peanuts are always severe"), AllerScan personalizes predictions using:
1. The user's **own historical reaction ratings** to known foods (1 = Mild, 2 = Moderate, 3 = Severe).
2. A **cross-reactivity matrix** (`src/cross_reactivity.py`) as the single source of truth for clinical relatedness, with protein-family flags as model features (`docs/relatedness_policy.md`).
3. **Clinical co-factors and demographics** (4-level asthma calibration, eczema, age, family history, hidden/trace exposure).
4. **Fail-safe ingredient verification** (vocabulary-backed verification gate `src/verification_evidence.py`, clause-scoped negation and trace logic `src/clause_logic.py`, **10,902** protected words, and strict `COULD_NOT_VERIFY` refusal whenever uncertain).

---

## Table of Contents

- [Key Highlights & Core Capabilities](#key-highlights--core-capabilities)
- [System Architecture & Core Engines](#system-architecture--core-engines)
  - [1. Dual-Head GBDT Ensemble & Calibrated Clinical Triage](#1-dual-head-gbdt-ensemble--calibrated-clinical-triage)
  - [2. 4-Level Clinical Asthma Calibration](#2-4-level-clinical-asthma-calibration-task-1)
  - [3. 4-Tier Typed Allergen Resolver & Custom Allergen Engine](#3-4-tier-typed-allergen-resolver--custom-allergen-engine-task-2)
  - [4. Food Additive Hypersensitivity Warnings & Evidence System](#4-food-additive-hypersensitivity-warnings--evidence-system-task-3)
  - [5. Unified Multi-Layer Spelling Corrector (Task 4)](#5-unified-multi-layer-spelling-corrector-task-4)
  - [6. Multilingual Translation & Dual-Route Verification State Machine](#6-multilingual-translation--dual-route-verification-state-machine-task-5)
  - [7. Advanced Computer Vision & Multi-Engine Photo Scanner](#7-advanced-computer-vision--multi-engine-photo-scanner)
  - [8. General Food & Internet Recipe Ingredient Resolver](#8-general-food--internet-recipe-ingredient-resolver)
- [Hardware Acceleration (NVIDIA RTX 4050 & Intel Core i7)](#hardware-acceleration-nvidia-rtx-4050--intel-core-i7)
- [Interactive Streamlit Web Application](#interactive-streamlit-web-application)
- [Repository Structure](#repository-structure)
- [Step-by-Step Installation & Execution Guide](#step-by-step-installation--execution-guide)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Running the Web Application](#2-running-the-web-application)
  - [3. Running Automated Tests](#3-running-automated-tests)
  - [4. Benchmarks & Diagnostic Tools](#4-benchmarks--diagnostic-tools)
  - [5. Model Retraining (Optional)](#5-model-retraining-optional)
- [Evaluation Metrics & Benchmark Results](#evaluation-metrics--benchmark-results)
- [Clinical Disclaimers & Safety Principles](#clinical-disclaimers--safety-principles)

---

## Key Highlights & Core Capabilities

- **3-Tier Actionable Clinical Triage Framework:**  
  Replaces arbitrary 5-grade lotteries with a clinically actionable 3-level triage framework aligned with international emergency protocols:
  - **Level 1 (Mild / Localized):** Oral pruritus, lip tingling, localized rash/hives. *(Action: Oral antihistamine, monitor)*
  - **Level 2 (Moderate / Systemic):** Spreading urticaria, angioedema, gastrointestinal cramping, nausea. *(Action: Antihistamine, close supervision, oral hydration)*
  - **Level 3 (Severe / Anaphylaxis):** Laryngeal edema, bronchospasm, dyspnea, hypotension, syncope. *(Action: Immediate Epinephrine / EpiPen & Emergency Services 911/999/112)*
- **Dual-Head GBDT Machine Learning Architecture (synthetic data):**
  - **Reactivity Head:** Binary GBDT ensemble predicting whether an unlisted food will trigger an allergic response via cross-reactivity (**AUC: 0.9056**, Brier Score: 0.1139, ECE: 0.0192 on held-out synthetic data).
  - **Severity Head:** Multiclass GBDT ensemble predicting the clinical triage tier (1 to 3) for reacting individuals (**Accuracy: 88.69%**, Within-One Accuracy: **99.79%**, QWK: **0.9083** on held-out synthetic data).
- **Tri-Model Ensemble Synergy:**  
  Calibrated blend of **LightGBM** (35%), **CatBoost** (35%), and **XGBoost** (30%), running safely on CPU or GPU with per-member failure guards.
- **Explainable AI (TreeSHAP):**  
  Predictions include blended TreeSHAP feature attributions across LightGBM, XGBoost, and CatBoost showing what moved the estimate.
- **4-Level Asthma Stratification:**  
  Calibrated across 4 tiers (No, Mild, Moderate, Severe) plus missing handling, validated by 15 clinical sanity probes and 10 validation checks (`tools/validate_asthma_data.py`).
- **4-Tier Typed Allergen Resolver & Custom Engine:**  
  Resolves **66 typed aliases** and **34 group aliases across 12 groups** ("tree nuts", "shellfish", "fish", "dairy", "beans", etc.), provisional protection on spelling suggestions, and custom unmodeled allergens with alias families.
- **Evidence-Based Food Additive Warnings (Tiers 1–3):**  
  Detects **35 additive classes** (E-numbers, INS codes, US colour names, and 19-language native names) across 3 evidence tiers with calm styling and asthma-sulfite alerts.
- **Unified Multi-Layer Spelling Corrector:**  
  SymSpell symmetric delete, phonetic keys, keyboard adjacency, and OCR glyph healing with **10,902 protected real words**, yielding **100.0% 1-edit recall** and **100.0% 1-edit precision** on end-to-end labels with **0.00% harmful corrections**.
- **19-Language Multilingual Reading & Verification Gate:**  
  Supports **19 languages** (English, Bengali, Hindi, Urdu, Arabic, French, German, Spanish, Italian, Portuguese, Turkish, Russian, Chinese Simp/Trad, Japanese, Korean, Thai, Indonesian, Malay) combining Route A (**36,052-entry glossary** covering **133 of 146** canonical allergens; remaining allergens rely on translation + the English parser) and Route B under a vocabulary-backed `COULD_NOT_VERIFY` safety gate.
- **How Matching Works:**  
  Labels are segmented into clauses (`src/clause_logic.py`) so negation ("free from", "contains no") and trace ("may contain", "shared equipment") apply strictly to their own clause, with strongest-wins precedence (`direct > derived > trace > negated`). Matches found inside a manufacturer/brand line are flagged with a plain verification note.
- **Dual-Engine Computer Vision Scanner:**  
  Combines **EasyOCR** and **Tesseract** (with explicit missing-pack errors, never silent `eng` fallback), barcode decoding (`zxing-cpp` / OpenCV / 1D scanline fallback), multi-photo order-independent merging, and an interactive reading switcher.

---

### 1. Dual-Head GBDT Ensemble & Calibrated Clinical Triage

The core machine learning engine ([`src/model.py`]) decouples reaction probability from clinical severity using two distinct model heads:

1. **Reactivity Head (Binary Cross-Reactivity Classifier):**  
   Estimates $P(\text{reaction})$ when an allergic individual encounters a related or unconfirmed food.
   - Evaluated ROC AUC: **0.9056**
   - Held-Out Log Loss: **0.3566** (down from naive base-rate loss of 0.6258)
   - Brier Score: **0.1139** | Expected Calibration Error (ECE): **0.0192**
2. **Severity Head (Multiclass Triage Classifier):**  
   Predicts the clinical triage tier (1 to 3) for reacting individuals.
   - Accuracy: **88.69%** | Within-One Grade Accuracy: **99.79%**
   - Quadratic Weighted Kappa (QWK): **0.9083**
   - Severe Anaphylaxis ROC AUC: **0.9761**

#### Tri-Model Blend:
Predictions are calculated via an empirical weighted probability blend:
$$P(y) = 0.35 \cdot P_{\text{LightGBM}}(y) + 0.35 \cdot P_{\text{CatBoost}}(y) + 0.30 \cdot P_{\text{XGBoost}}(y)$$

#### Clinical Safety-First Decision Rule:
In clinical medicine, failing to anticipate anaphylaxis (predicting Mild when the patient experiences Severe) can be fatal. Standard argmax classification often suppresses severe predictions when class probabilities are split. AllerScan enforces:

$$\hat{y} = \begin{cases} 3 \text{ (Severe / Anaphylaxis)} & \text{if } P(\text{Level 3}) \ge t_{\text{severe}} \\ \operatorname{argmax}_{k \in \{1, 2\}} P(\text{Level } k) & \text{otherwise} \end{cases}$$

The threshold $t_{\text{severe}} = 0.435$ is dynamically calibrated during 5-fold cross-validation on out-of-fold probabilities to strictly satisfy a **$\ge 88\%$ severe recall target** (achieved **88.45%** on held-out test data with **88.76%** precision).

---

### 2. 4-Level Clinical Asthma Calibration

Asthma is the primary risk factor for fatal food anaphylaxis. Implemented in [`src/pipeline.py`], [`training/generate_dataset.py`] and [`docs/asthma_specification.md`]:

| Level | Code | Clinical Tier | Patient-Facing Definition | Clinical Analogue / GINA Step |
| :---: | :---: | :--- | :--- | :--- |
| **0** | `0.0` | **No Asthma** | No asthma diagnosis or breathing symptoms. | No asthma diagnosis; no inhalers. |
| **1** | `1.0` | **Mild** | Occasional symptoms or using a reliever inhaler only when needed. | GINA Step 1–2: Intermittent or mild persistent; PRN reliever. |
| **2** | `2.0` | **Moderate** | Regular daily controller medication or frequent symptoms. | GINA Step 3–4: Daily low-to-medium dose ICS-LABA. |
| **3** | `3.0` | **Severe** | High-dose daily controller medicine, frequent attacks, or past ER visits. | GINA Step 5: High-dose ICS-LABA + add-on or frequent exacerbations. |
| **—** | `NaN` | **Not sure** | Patient is uncertain or unassessed. | Handled natively as missing by tree ensembles. |

#### Epidemiological Calibration & Validation:
- Calibrated against published clinical cohorts (*Pediatrics* PMC3070157, Gupta et al. *JAMA Netw Open* 2019, *Allergy-Vigilance Network* CEA 2025).
- Latent severity shifts match published odds ratios: **1.15** for Mild, **1.86** for Moderate, and **3.22** for Severe.
- Automated validation suite in [`tools/validate_asthma_data.py`] verifies 9 epidemiological constraints (**9/9 Passed**).
- 15 clinical sanity probes in [`training/train_model.py`] verify monotonicity, bounded effect sizes ($\Delta E \le 0.85$), and missing-value resilience.

---

### 3. 4-Tier Typed Allergen Resolver & Custom Allergen Engine

Implemented in `src/term_resolver.py` and `src/typed_aliases.json`:

Typed inputs in the "Other allergens" profile are never dropped. They pass through a 4-tier deterministic resolution hierarchy:

```
Typed User Input (e.g. "tree nuts, penut, jackfruit")
  │
  ├── Tier 1: Exact / Normalized Match (e.g., "cow's milk" -> Cow Milk, "soya" -> Soybean)
  │
  ├── Tier 2: Group Expansions & Clarifications
  │     ├── "tree nuts" -> 10 tree nuts (single shared severity slider + member checklist)
  │     ├── "shellfish" -> 15 crustaceans & molluscs (eliminates critical under-protection bug!)
  │     ├── "fish" -> 25 finfish species
  │     └── Ambiguity prompts: "nuts" -> prompt peanut, tree nuts, or both
  │
  ├── Tier 3: Conservative "Did you mean...?" Suggestions
  │     └── "penut" -> suggest Peanut (requires explicit user confirmation; never auto-accepts)
  │
  └── Tier 4: Custom Unmodeled Allergens
        └── "jackfruit", "mushroom", "quinoa" -> assigned user severity rating (1-3)
              and actively scanned in ingredients with whole-word & typo matching
```

- **Shellfish Under-Protection Bug Eliminated:** In prior versions, typing "shellfish" collapsed to shrimp alone, leaving patients exposed to crab, lobster, clams, oysters, and mussels. Tier 2 now expands to all 15 species with a single shared slider and editable checklist.
- **Custom Allergen Safety Cards:** Unmodeled custom allergens are actively matched against ingredient texts and trigger dedicated safety cards with clear clinical disclosure: *"Not covered by the AllerScan cross-reactivity model, so related foods are not estimated."*

---

### 4. Food Additive Hypersensitivity Warnings & Evidence System

Implemented in `src/additive_detector.py`, `data/additive_warnings.json`, and `docs/additives.md`:

Additive hypersensitivities are clinically rare (~0.01%–0.23% in the general population). AllerScan strictly adheres to evidence-based clinical immunology guidelines:

1. **3-Tier Evidence Classification:**
   - **Tier 1 (Regulated / Well-Documented):** Sulfites / Sulphur Dioxide (E220–E228), Carmine / Cochineal Extract (E120), Sulfite Caramel Colours (E150b, E150d). Always visible.
   - **Tier 2 (Published Case Reports of IgE Allergy):** Annatto (E160b), Guar Gum (E412), Gum Arabic (E414), Locust Bean Gum (E410), Carrageenan (E407), CMC (E466), Pectin (E440), Tragacanth (E413), Erythritol (E968), Mannitol (E421), Psyllium Husk, Polysorbate 80 (E433), Paprika Extract (E160c), Saffron, Shellac (E904), Indigo Carmine (E132), Patent Blue V (E131). Always visible.
   - **Tier 3 (Commonly Blamed, Unconfirmed in Blinded Challenges):** Monosodium glutamate (MSG / E621), Aspartame (E951), Tartrazine (E102), Sunset Yellow (E110), Allura Red (E129), Brilliant Blue (E133), Benzoates (E210–E213), Sorbates (E200, E202), BHA/BHT (E320, E321), Nitrites/Nitrates (E249–E252), Propyl Gallate/TBHQ (E310, E319), Curcumin (E100), Plain Caramel (E150a/c), Parabens. **Hidden by default**; viewable only if user toggles *"Also show additives with weak evidence"*.
2. **Medical Principles & Strict Decoupling:**
   - Additive findings **never** alter the primary allergy verdict, risk score, severity triage tier, or ML confidence badges.
   - Additive cards are styled calmly in neutral gray/slate (never red/alarmist).
   - Mandatory medical disclaimer displayed on every detailed card:  
     *"If you think you react to this, ask an allergist; reactions to additives are hard to prove and are rarely confirmed in tests."*
3. **Asthma-Sulfite Link:** Sulfites trigger an active clinical note for individuals with moderate/severe asthma (*"You have moderate/severe asthma; sulfites can trigger sudden wheezing or bronchospasm"*).
4. **Robust Parsing Engine:** Windowed negation detection (`"free from artificial colours"`, `"no added sulphites"`), precautionary trace detection (`"may contain traces of..."`), OCR digit confusion healing (`O` $\leftrightarrow$ `0`, `l`/`I` $\leftrightarrow$ `1` restricted strictly to candidate E-numbers), and Open Food Facts tag fusion.

---

### 5. Unified Multi-Layer Spelling Corrector

Implemented in `src/spelling_corrector.py` and vocabulary files in `data/spelling/`:

Food allergen spelling mistakes can be life-threatening if missed. AllerScan deploys an ultra-fast, safety-asymmetric 6-layer spelling corrector:

- **Layer 0 (Normalization & Protection):** Unicode NFC normalization; protects numbers, percentages, units (`mg`, `g`, `ml`), and E-numbers.
- **Layer 1 (Exact Vocabulary Lookup):** Checks allergens, additives, and **10,902 protected real English and culinary words** (`data/spelling/protected_words.json`). Real words like `beans`, `pearl`, `price`, `raising`, `dish`, `mild` are **never rewritten into allergens**.
- **Layer 2 (Word De-Gluing & Re-Joining):**
  - Compound de-gluing: `wheatflour` $\to$ `wheat flour`, `skimmedmilk` $\to$ `skimmed milk` (known words like `milkshake` and `pancakes` are never split).
  - Split re-joining: `whe at` $\to$ `wheat`, `pea nut` $\to$ `peanut` (stopwords like `be`, `to`, `on` are never joined in typed mode).
- **Layer 3 (Candidate Generation):** SymSpell symmetric delete (edit distance $\le 2$) + phonetic keys (with edit-distance, first-letter, length-5, and known-word guards) + QWERTY keyboard adjacency + OCR glyph swaps.
- **Layer 4 (Noisy Channel Scoring):** Weighted scoring combining token prior log-frequency, weighted error costs, and bigram context bonuses (synced from `data/spelling/bigram_dictionary.txt` via `tools/build_spelling_dicts.py`).
- **Layer 5 (Safety-Asymmetric Decision Policy):**
  - **Confident Correction:** Single dominant candidate with clear margin $\to$ Auto-applied and highlighted in the UI (`Spelling fixed: ...`); can be disabled via the sidebar **Check spelling** toggle.
  - **Possible Allergen (Spelling Unclear):** Ambiguous candidate (e.g. `cashw` $\to$ cashew) $\to$ Never auto-applied; presented as an interactive prompt with **"Yes, it is ..."** and **"No, ignore"** buttons.

#### 3 Operational Modes:
1. `typed`: For ingredient text inputs; QWERTY adjacency weights, confident auto-correction.
2. `scanned`: For OCR scanner outputs; OCR glyph confusion weights, conservative thresholds.
3. `name`: For profile single names; strict similarity ($\ge 80\%$), suggests up to 3 candidates, strictly **no auto-accept**.

#### Benchmark Performance (render with `python tools/report_cli.py render --type spelling_benchmark`):
- **End-to-End Clean Precision / Recall:** **100.0% / 100.0%** (**PASS**)
- **End-to-End 1-Edit Recall / Precision:** **100.0% / 100.0%** (**PASS**)
- **End-to-End 2-Edit Recall / Precision:** **97.7% / 96.5%** (**PASS**)
- **Harmful Correction Rate:** **0.00% (0 / 318)** on negative set (**PASS**)
- **Silent Miss Rate (Disjoint Held-Out, 48/150 = 32.0%):** **6.2% (3 / 48)** (**FAIL** vs $\le 3.0\%$ target; logged in `KNOWN_LIMITS.md`)
- **Latency:** **0.08 ms** per typical label; **2.85 ms** for long 460-word ingredient lists (**PASS**).

---

### 6. Multilingual Translation & Verification Gate (19 Languages)

Implemented in `src/multilingual_parser.py`, `src/term_matcher.py`, `src/multilingual_translator.py`, `src/multilingual_fusion.py`, and `data/translation/multilingual_glossary.json`:

AllerScan supports **19 languages** across Latin, Bengali, Devanagari, Arabic, Cyrillic, Han, Hangul, Kana, and Thai scripts. All counts below are generated from the data (`docs/CLAIMS.md`; render benchmark details with `python tools/report_cli.py render --type translation_benchmark`).
Glossary allergen coverage is **133 of 146** canonical allergens across the multilingual glossary; the remaining allergens rely on translation plus the English parser.

| Language | ISO | Script | Direction | Glossary Records | Harmless Records | Reviewed | Benchmark Fused Recall (8 labels/lang) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **English** | `en` | Latin | LTR | 5,786 | 3,296 | 0 | 100.0% |
| **Bengali** | `bn` | Bengali | LTR | 439 | 217 | 129 | **100.0%** |
| **Hindi** | `hi` | Devanagari | LTR | 483 | 296 | 0 | 100.0% |
| **Urdu** | `ur` | Arabic | RTL | 275 | 143 | 0 | 100.0% |
| **Arabic** | `ar` | Arabic | RTL | 1,002 | 669 | 0 | 100.0% |
| **French** | `fr` | Latin | LTR | 5,231 | 3,109 | 0 | 100.0% |
| **German** | `de` | Latin | LTR | 4,033 | 2,381 | 0 | 100.0% |
| **Spanish** | `es` | Latin | LTR | 3,272 | 1,916 | 0 | 100.0% |
| **Italian** | `it` | Latin | LTR | 4,792 | 2,603 | 0 | 100.0% |
| **Portuguese** | `pt` | Latin | LTR | 2,062 | 1,338 | 0 | 100.0% |
| **Turkish** | `tr` | Latin | LTR | 794 | 512 | 0 | 100.0% |
| **Russian** | `ru` | Cyrillic | LTR | 1,483 | 947 | 0 | 100.0% |
| **Chinese (Simplified)** | `zh-CN` | Han | LTR | 1,147 | 987 | 0 | 100.0% |
| **Chinese (Traditional)** | `zh-TW` | Han | LTR | 1,117 | 989 | 0 | 100.0% |
| **Japanese** | `ja` | Kanji/Kana | LTR | 1,429 | 938 | 0 | 96.2% |
| **Korean** | `ko` | Hangul | LTR | 947 | 637 | 0 | 96.3% |
| **Thai** | `th` | Thai | LTR | 588 | 378 | 0 | 100.0% |
| **Indonesian** | `id` | Latin | LTR | 688 | 446 | 0 | 100.0% |
| **Malay** | `ms` | Latin | LTR | 484 | 288 | 0 | 96.2% |

#### Dual-Route Fusion Architecture:
- **Route A (Multilingual Glossary Matcher):** Direct native-script span-masked matching against **36,052** culinary and allergen records (`src/term_matcher.py`). Fast, offline, immune to machine translation hallucination.
- **Route B (Translation + English Pipeline):** Single-pass span translation with UUID placeholder protection for E-numbers, percentages, and units. Uses offline `GlossaryTranslationEngine` by default (`1 source: glossary`); optional local Helsinki-NLP Opus-MT neural models (`requirements-neural.txt`) are off by default (`enable_neural=False`) and are only reported as `both_independent` when installed and agreeing with Route A.
- **Side-by-Side Read-Only Display:** Original foreign text (with RTL support for Arabic and Urdu) displayed read-only side-by-side with translated English text. To edit the text, edit the main Ingredients box above.

#### The Verification State Machine (Safety Invariant):
```
Raw Image / Multilingual Input
  │
  ├── Good OCR confidence + known language + route agreement ──> VERIFIED
  │
  ├── Moderate confidence or single route coverage ──────────> PARTLY_VERIFIED
  │
  └── Low OCR confidence, unreadable text, or noise ─────────> COULD_NOT_VERIFY
                                                                │
                                                                ▼
                                                [CRITICAL SAFETY INVARIANT]
                                        "No allergens detected" is STRICTLY FORBIDDEN!
                                        System displays warning: "Could not verify safety."
```

---

### 7. Advanced Computer Vision & Multi-Engine Photo Scanner

Implemented in `src/photo_scanner.py`, `tools/scan_diagnose.py`, and `tools/scan_benchmark.py`:

The photo scanning pipeline handles noisy, low-light, skewed, or curved packaging images through 7 stages:
1. **EXIF & Image Quality Triage:** Corrects EXIF rotation; computes blur variance (Laplacian), brightness, contrast, and glare fraction. Warns early if the photo is blurry or resolution is insufficient (<900 px longest side).
2. **Barcode Reading:** Reads 1D packaging barcodes (EAN-13, UPC-A) with checksum validation for exact Open Food Facts product retrieval before attempting OCR.
3. **Orientation & Skew Straightening:** Evaluates text-angle candidates (0°, 90°, 180°, 270°) using food vocabulary density rather than raw box counts. Straightens small skews ($\pm 12^\circ$) using projection profile variance.
4. **Adaptive Text Zoom:** Measures detected bounding box line heights and dynamically upscales small-print labels into the sweet spot for OCR engines ($32\text{ px}$ line height).
5. **Dual-Engine OCR Fusion (EasyOCR + Tesseract):** Runs EasyOCR and Tesseract in parallel. Eliminates single-engine blindspots on dense, bold, or condensed typography.
6. **Layout Reconstruction & Multiline Hyphen Joiner:** Reconstructs multi-column reading orders and joins hyphenated line wraps (e.g., `hazel-` + `nuts` $\to$ `hazelnuts`).
7. **Interactive Reading Switcher & Diagnostic Details:** An expandable diagnostics drawer displays image metrics, engine scores, bounding boxes, and an "Other readings" preview selector allowing users to switch between OCR readings directly in the UI.

---

### 8. General Food & Internet Recipe Ingredient Resolver

Implemented in `src/food_fetcher.py`:

Allows users to check meals and restaurant dishes before ordering:
- Fetches typical ingredients for any general dish (e.g. *chicken biryani*, *beef biryani*, *chicken chow mein*, *pad thai*, *granola bar*, *cream soup*, *carbonara*, *falafel*, *caesar salad*, *clam chowder*).
- Queries internet recipe databases: **Wikibooks Cookbook**, **TheMealDB**, **Wikipedia**, and **Open Food Facts**.
- Built-in comprehensive culinary recipe templates provide immediate offline fallbacks for regional dishes with common allergen variants (e.g. distinguishing prawn biryani from vegetable biryani, or egg noodles from rice noodles).

---

## Hardware Acceleration (NVIDIA RTX 4050 & Intel Core i7)

The training and inference pipelines in `training/train_model.py` and `src/model.py` automatically detect and utilize your hardware:

| Hardware Component | Detected Device | Acceleration Role |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA GeForce RTX 4050 Laptop GPU** (6GB VRAM, CUDA) | Accelerates **XGBoost** (`device='cuda'`, `tree_method='hist'`) and **CatBoost** (`task_type='GPU'`) across cross-validation and inference. |
| **CPU** | **13th Gen Intel Core i7-13650HX** (20 logical threads) | Accelerates **LightGBM** via multi-threaded OpenMP (`num_threads=20`), parallel data preprocessing, Stratified Group K-Fold splitting, and metric calculations. |

Auto-detection occurs at script start with zero manual configuration needed. You can also customize compute devices via CLI flags:
```bash
# Force CPU execution (disables CUDA for XGBoost and CatBoost)
python training/train_model.py --device cpu

# Explicitly set CPU thread count
python training/train_model.py --threads 16
```

---

## Interactive Streamlit Web Application

The interactive user interface (`app.py`) provides three independent workspaces with dedicated session states (`SRC_FOOD`, `SRC_SEARCH`, `SRC_SCAN`), so switching tabs never wipes ingredients, search queries, or results:

```
┌───────────────────────────────────────────────────────────────────────────┐
│                                  AllerScan                                │
│         Clinical Food Allergy Risk Triage & Intelligence Engine           │
├─────────────────────────────────────────┬─────────────────────────────────┤
│ 👤 Personal Allergy Profile (Sidebar)   │ Main Workspaces (Tabs):         │
│ • Known Allergens & Ratings (1, 2, 3)   │ 🍲 General Food / Dish Recipe   │
│ • "Other Allergens" (4-Tier Resolver)   │ 🔍 Search Open Food Facts       │
│ • 4-Level Asthma (No/Mild/Mod/Severe)   │ 📷 Scan Photo (Label / Pack)    │
│ • Eczema, Age, Family History           │                                 │
│ • Additives Toggle (Show Weak Evidence) │                                 │
├─────────────────────────────────────────┴─────────────────────────────────┤
│ 🚨 Clinical Safety Verdict Banner (Safe / Precautionary / Emergency)      │
│ 🏷️ Detected Allergen & Cross-Reactivity Risk Cards                        │
│ 🩺 Actionable Guidance (Oral Antihistamines vs. Immediate Epinephrine)    │
│ 🔍 TreeSHAP Feature Attribution Drawers (Why was this risk predicted?)    │
│ 🌿 Calm Food Additive Hypersensitivity Notes (Tiers 1, 2, 3)              │
│ 🌐 Side-by-Side Original Foreign & Translated Text View (RTL Arabic)      │
│ 🔧 OCR Scanner Diagnostics & Alternative Reading Switcher                 │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```
allerscan_4/
├── app.py                              # Streamlit interactive application (main entrypoint)
├── requirements.txt                    # Python package dependencies
├── README.md                           # Comprehensive documentation & reference manual
│
├── src/                                # Core prediction, NLP, CV, and translation modules
│   ├── allergen_kb.py                  # Knowledge base: canonical allergen keys, protein families
│   ├── allergy_model.joblib            # Trained ensemble model weights and calibration thresholds
│   ├── cross_reactivity.py             # Peer-reviewed cross-reactivity matrix & citations
│   ├── food_fetcher.py                 # Open Food Facts API & Internet recipe ingredient resolver
│   ├── model.py                        # Model inference engine, ensemble blending, TreeSHAP
│   ├── nlp_parser.py                   # Natural language ingredient parser & token matching
│   ├── photo_scanner.py                # Dual-engine OCR (EasyOCR + Tesseract), deskew, zoom
│   ├── pipeline.py                     # Data cleaning, 4-tier asthma calibration, feature engineering
│   ├── typed_aliases.json              # 66 typed aliases, 34 group aliases (12 groups), clarifications
│   ├── term_resolver.py                # 4-tier typed allergen resolver & custom allergen matcher
│   ├── additive_detector.py            # Evidence-based food additive detector (Tiers 1, 2, 3)
│   ├── spelling_corrector.py           # Unified 6-layer spelling corrector (SymSpell, 3 modes)
│   ├── multilingual_parser.py          # Multilingual text normalizer, native digits, Route A matcher
│   ├── multilingual_translator.py      # Offline & neural translation engine with placeholder protection
│   └── multilingual_fusion.py          # Dual-route fusion, provenance badges, verification state machine
│
├── data/                               # Clinical datasets, dictionaries, and taxonomies
│   ├── allergy_raw_50k.csv             # 50,000 synthetic patient-food interaction records
│   ├── allergy_clean.csv               # Validated canonical cleaned dataset (49,322 rows)
│   ├── reports.sqlite3                 # SQLite reporting store (gitignored; override ALLERSCAN_REPORT_DB)
│   ├── users.sqlite3                   # SQLite user accounts & sidebar profiles (gitignored; override ALLERSCAN_USER_DB)
│   ├── additive_warnings.json          # 35 additive classes with E-numbers, INS, US names, 19-lang names
│   ├── openfoodfacts_ingredients.json  # 6,695 ingredient concepts from Open Food Facts taxonomy
│   ├── README.md                       # Data manifest (runtime vs build-time vs reference-only)
│   ├── spelling/                       # Spelling vocabulary & dictionaries
│   │   ├── spelling_vocab.json         # Full structured vocabulary (allergens, additives, unigrams)
│   │   ├── frequency_dictionary.txt    # SymSpell unigram frequency dictionary (build-time mirror)
│   │   ├── bigram_dictionary.txt       # Context bigram frequencies (build-time mirror)
│   │   ├── protected_words.json        # 10,902 protected real words (never rewritten to allergens)
│   │   └── spelling_benchmark_dataset.json # Curated spelling benchmark test cases
│   └── translation/                    # Multilingual translation resources
│       ├── multilingual_glossary.json  # 36,052 entry culinary and allergen dictionary (19 languages)
│       ├── romanised_glossary.json     # Romanised Hinglish / Banglish / Roman-Urdu allergen terms
│       └── statement_phrases.json      # Native "contains", "may contain", "free from" phrases (19 languages)
│
├── docs/                               # Engineering specifications & clinical research tables
│   ├── asthma_specification.md         # Clinical specification for 4-level asthma calibration
│   ├── additives.md                    # Additive evidence table, maintenance, and validation guide
│   ├── spelling.md                     # Spelling modes, thresholds, vocabulary, and rebuild guide
│   └── translation.md                  # Multilingual architecture, languages, licences, and maintenance
│
├── tools/                              # Benchmarking, diagnostic, and dataset generation tools
│   ├── count_claims.py                 # Generates docs/CLAIMS.md and docs/claims.json from live data
│   ├── check_env.py                    # Verifies Python deps, Tesseract packs, and model availability
│   ├── validate_asthma_data.py         # 10-point epidemiological & MNAR constraint validator for asthma
│   ├── spelling_benchmark.py           # Automated spelling benchmark & negative set audit tool
│   ├── build_spelling_dicts.py         # Syncs frequency/bigram .txt dicts into spelling_vocab.json
│   ├── gen_spelling_doc.py             # Generates docs/spelling.md from SpellingConfig
│   ├── translation_benchmark.py        # Automated 19-language recall, precision & image-safety benchmark
│   ├── relatedness_audit.py            # Audits link matrix vs protein flags (reports/relatedness_audit.csv)
│   ├── model_sweep.py                  # Full safety, monotonicity, age & rating-probe model sweep
│   ├── convert_artifact_cpu.py         # Exports legacy GPU joblib artifact to portable CPU formats
│   └── flaw_battery.py                 # Automated regression battery covering all 132 audit findings
│
├── tests/                              # Automated pytest suite (325 test functions / 712 collected tests)
│
├── reports/                            # Visual artifacts, audit CSVs, and historical archive
│   ├── artifacts/<run_uuid>/           # Visual training PNG plots registered in report_artifacts (gitignored)
│   ├── generated/                      # Optional on-demand Markdown renders (gitignored)
│   ├── scan_benchmark_tesseract.md     # Tesseract synthetic OCR benchmark report
│   ├── relatedness_audit.csv           # Protein-flag vs cross-reactivity link audit
│   └── archive/                        # Historical pre-v3 reports (e.g. baseline_report.txt)
│
└── assets/                             # UI static assets
    └── favicon.png                     # AllerScan application icon
```

---

## Step-by-Step Installation & Execution Guide

### 1. Environment Setup

Clone the repository and activate your Python virtual environment:

```bash
# Core runtime dependencies
pip install -r requirements.txt

# Optional: test and barcode rendering tools
pip install -r requirements-dev.txt

# Optional: neural translation route (off by default)
pip install -r requirements-neural.txt
```

**System OCR dependencies (for photo scanning):**
- Install the `tesseract-ocr` system binary (e.g. `sudo apt install tesseract-ocr`).
- Install Tesseract language packs for any non-English labels you scan. The 19 supported languages use these Tesseract packs:
  `eng` (en), `ben` (bn), `hin` (hi), `urd` (ur), `ara` (ar), `tha` (th), `chi_sim` (zh-CN), `chi_tra` (zh-TW), `jpn` (ja), `kor` (ko), `fra` (fr), `deu` (de), `spa` (es), `ita` (it), `por` (pt), `tur` (tr), `rus` (ru), `ind` (id), `msa` (ms).
  On Debian/Ubuntu, install a pack with `sudo apt install tesseract-ocr-<pack>` (replace `_` with `-`, e.g. `tesseract-ocr-chi-sim`, `tesseract-ocr-ben`).
- **EasyOCR model downloads:** On the first photo scan for each script group, EasyOCR downloads ~100–200 MB of model weights into `~/.EasyOCR/`. That first run takes extra time while models download; later scans reuse the cached files.

Check your environment before launching:
```bash
python tools/check_env.py
```

Verify your GPU and CUDA availability (CPU works too):
```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

---

### 2. Running the Web Application

Launch the Streamlit interactive dashboard:

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

#### How to Use the App:
1. **Configure Your Profile (Sidebar):**
   - Select your known allergens and assign your past reaction severity (1 = Mild, 2 = Moderate, 3 = Severe).
   - Use the **"Other allergens"** box to type unlisted allergens, group words (*"tree nuts"*, *"shellfish"*), or rare foods (*"jackfruit"*, *"quinoa"*).
   - Select your **Asthma severity tier** (No, Mild, Moderate, Severe, or Not sure).
   - Specify eczema, age, and family allergy history.
2. **Choose an Input Workspace (Tabs):**
   - **🍲 General Food / Dish:** Type any dish name (e.g., *"chicken biryani"*, *"pad thai"*) to automatically fetch and verify typical ingredients from internet recipe sources.
   - **🔍 Search Product Name:** Search products on Open Food Facts (e.g., *"Nutella"*, *"Maggi noodles"*).
   - **📷 Scan Photo:** Upload packaging photos or use your webcam to scan ingredient labels or barcodes.
3. **Inspect the Triage Guidance:**
   - Review the primary safety verdict banner (Safe, Precautionary Warning, or Emergency Level 3).
   - Expand any detected allergen to review **TreeSHAP feature attributions** showing why the risk level was estimated.
   - Review calm, evidence-based additive disclosures (Tiers 1, 2, or 3).
   - For foreign labels, inspect the side-by-side original text (with RTL support) and translated English text.

---

### 3. Running Automated Tests

Run the full automated verification suite using `pytest` (712 collected test cases across 325 test functions; see `docs/CLAIMS.md`):

```bash
# Run all tests across the repository
pytest tests/ -v

# Run the 132-finding regression battery
python tools/flaw_battery.py
```

---

### 4. Benchmarks & Diagnostic Tools

AllerScan includes standalone CLI diagnostic and benchmarking utilities:

```bash
# 1. Validate 4-Level Asthma Epidemiological Constraints (10 checks)
python tools/validate_asthma_data.py

# 2. Run the Multilingual Translation & Verification Benchmark (19 languages, 152 labels + synthetic images)
python tools/translation_benchmark.py

# 3. Run the Multi-Layer Spelling Corrector Benchmark & Negative Set Audit
python tools/spelling_benchmark.py

# 4. Regenerate docs/CLAIMS.md & docs/spelling.md from live data/config
python tools/count_claims.py
python tools/gen_spelling_doc.py
python tools/build_spelling_dicts.py --check
```

---

### 5. Model Retraining (Optional)

The repository includes pre-trained model weights in `src/allergy_model.joblib`. If you wish to retrain from scratch:

```bash
# Full 5-Fold x 5-Seed Repeated Cross-Validation (25 iterations, ~2.5 mins on RTX 4050)
python training/train_model.py

# Quick smoke test (2 folds, 1 seed, ~20 seconds)
python training/train_model.py --quick

# Skip Leave-One-Source-Out evaluation for faster execution
python training/train_model.py --skip-loso

# Train directly on pre-cleaned dataset
python training/train_model.py --clean-data data/allergy_clean.csv
```

---

## Evaluation Metrics & Benchmark Results

### 1. Severity Head Evaluation (Held-Out Synthetic Data)

Performance achieved by the Tri-Model GBDT Ensemble on held-out **synthetic data** (stored in `data/reports.sqlite3`; run `python tools/report_cli.py render --type model_training` to view, and see `RETRAIN.md` for v3 retraining instructions):

| Metric | Plain Argmax | Calibrated Safety Rule | Acceptance Target | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Severity Accuracy** | 88.73% | **88.69%** | $\ge 85.0\%$ | ✅ Exceeded |
| **Within-One Grade Accuracy** | 99.80% | **99.79%** | $\ge 98.0\%$ | ✅ Exceeded |
| **Quadratic Weighted Kappa (QWK)** | 0.9080 | **0.9083** | $\ge 0.85$ | ✅ Exceeded |
| **Severe Anaphylaxis Recall** | 86.65% | **88.45%** | $\ge 88.0\%$ | ✅ Target Met ($t_{\text{severe}} = 0.435$) |
| **Severe Anaphylaxis Precision** | 90.35% | **88.76%** | $\ge 85.0\%$ | ✅ High Precision |
| **Severe Anaphylaxis ROC AUC** | 0.9761 | **0.9761** | $\ge 0.95$ | ✅ Exceptional Discrimination |
| **Macro F1 Score** | 0.8872 | **0.8867** | $\ge 0.85$ | ✅ Balanced Performance |

---

### 2. Reactivity Head Evaluation (Held-Out Synthetic Cross-Reactivity Data)

| Metric | Score | Baseline (Naive Base Rate) | Clinical Significance |
| :--- | :---: | :---: | :--- |
| **ROC AUC** | **0.9056** | 0.5000 | Outstanding separation of cross-reactive vs. non-reactive foods |
| **Log Loss** | **0.3566** | 0.6258 | Log loss reduced by >43% over uncalibrated baseline |
| **Brier Score** | **0.1139** | 0.2171 | High probabilistic reliability |
| **Expected Calibration Error (ECE)** | **0.0192** | 0.1840 | Highly calibrated risk probabilities |

---

### 3. Leave-One-Source-Out (LOSO) Cross-Cohort Generalizability

To ensure the model does not overfit to specific geographic or institutional survey styles, it was validated using Leave-One-Source-Out (training on 4 cohorts, testing on the 5th unseen cohort):

| Held-Out Cohort | Cohort Type | Samples ($n$) | Accuracy | Within-One | QWK | Severe AUC | Severe Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `us_adult_survey` | General Population (JAMA Netw Open) | 9,361 | 86.18% | 99.93% | 0.8822 | 0.9645 | 85.05% |
| `south_asia_clinic` | Referral Clinic (Mustard/Brinjal/Fish) | 8,123 | 86.11% | 99.99% | 0.8681 | 0.9684 | 89.44% |
| `us_child_survey` | Pediatric Registry (Peanut/Egg/Milk) | 7,581 | 86.08% | 99.96% | 0.8739 | 0.9765 | 90.05% |
| `eu_anaphylaxis_registry`| Severe Registry Cases | 4,375 | 65.21% | 98.03% | 0.6692 | 0.9771 | 64.65% |
| `pollen_food_clinic` | Pollen-Food Syndrome (Bet v 1/PR-10) | 3,495 | 86.70% | 99.89% | 0.7463 | 0.9882 | 92.45% |

---

### 4. Multi-Layer Spelling Corrector Benchmark

Evaluated on 150 hand-curated misspelling cases (48 disjoint held-out = 32.0%) and a 318-item negative set (render from SQLite with `python tools/report_cli.py render --type spelling_benchmark`):

| Metric | Target | Baseline Fuzzy Matcher | Layered Spelling Corrector | Status |
| :--- | :---: | :---: | :---: | :---: |
| **End-to-End Clean Precision / Recall** | $\ge 95.0\%$ | 100.0% / 100.0% | **100.0% / 100.0%** | **PASS** |
| **End-to-End 1-Edit Recall / Precision** | $\ge 90.0\%$ | 89.5% / 92.8% | **100.0% / 100.0%** | **PASS** |
| **End-to-End 2-Edit Recall / Precision** | $\ge 80\%$ / $\ge 85\%$ | 19.8% / 94.4% | **97.7% / 96.5%** | **PASS** |
| **Harmful Correction Rate** | 0.00% | 1.57% (5 / 318) | **0.00% (0 / 318)** | **PASS** |
| **Silent Miss Rate (Disjoint Held-Out)** | $\le 3.0\%$ | 50.0% | **6.2% (3 / 48)** | **FAIL** |
| **Typical Pack Label Speed** | $\le 50\text{ ms}$ | N/A | **0.08 ms** | **PASS** |

---

### 5. Multilingual Translation & Verification Benchmark (19 Languages)

Evaluated across **all 19 languages** (152 labels, 8 per language) plus 8 text safety cases and 5 synthetic unreadable images (render from SQLite with `python tools/report_cli.py render --type translation_benchmark`):

| Metric | Acceptance Target | Route A (Glossary Alone) | Route B | Combined Fused | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bengali Recall (`bn`)** | $\ge 95.0\%$ | 100.0% | n/a — shares glossary | **100.0%** | **PASS** |
| **Overall Recall (19 Languages, 152 Labels)** | $\ge 85.0\%$ | 96.9% | n/a — shares glossary | **99.4%** | **PASS** |
| **Overall Precision** | $\ge 90.0\%$ | 99.6% | n/a — shares glossary | **99.6%** | **PASS** |
| **Text Negation & Safety Protection**| 100% | N/A | N/A | **8/8 (100%)** | **PASS** |
| **Unreadable Image Safe Leakage (5 images)** | 0.0% | N/A | N/A | **0.0% (0/5)** | **PASS** |
| **Average Processing Latency** | $\le 100\text{ ms}$ | N/A | N/A | **11.58 ms** | **PASS** |

---

## Clinical Disclaimers & Safety Principles

> [!CAUTION]
> **Emergency Medical Notice:**  
> AllerScan is an advanced research and decision-support prototype. It is **not** a certified medical diagnostic device. Reaction severity in food allergies can be unpredictable and influenced by co-factors such as exercise, infection, sleep deprivation, alcohol, and ingestion dose.
> - **Always follow your personalized emergency action plan** provided by your allergist or physician.
> - If you experience symptoms of an allergic reaction (throat tightness, wheezing, breathing difficulty, dizziness, lip/facial swelling, or widespread hives), **administer your prescribed epinephrine autoinjector (EpiPen) immediately and call emergency services (911 / 999 / 112).**
> - Never rely solely on an automated scanner to decide whether a food item is safe to consume.

### Data Attributions & Licences:
- **Open Food Facts:** Product names, barcode data, and ingredients taxonomy are licensed under the **Open Database License (ODbL) v1.0** by the Open Food Facts contributors.
- **EU Regulation (EU) No 1169/2011:** Annex II official allergen terminology reused under EU Public Sector Information guidelines.
- **EasyOCR:** Apache License 2.0 (JaidedAI).
- **Helsinki-NLP Opus-MT Models:** CC-BY-4.0 (University of Helsinki / OPUS project).

---

**Developing with precision for clinical safety and allergy intelligence.**