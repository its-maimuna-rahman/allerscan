# Clinical Specification: 4-Level Asthma Calibration for AllerScan

**Document Version:** 1.0.0  
**Status:** Approved Specification / Implementation Contract  
**Audience:** AllerScan ML engineers, software developers, and clinical reviewers  

---

## 1. Patient-Friendly Definitions of Asthma Levels

The app categorises asthma into four discrete clinical severity tiers plus a "Not sure" missing option:

| Level | Code | Clinical Tier | Patient-Facing Definition | Clinical Analogue / Medication Profile |
|---|---|---|---|---|
| **0** | `0.0` | **No Asthma** | No asthma diagnosis or breathing symptoms. | No asthma diagnosis; no inhalers. |
| **1** | `1.0` | **Mild** | Occasional symptoms or using a reliever inhaler (e.g. albuterol / salbutamol) only when needed. | GINA Step 1–2: Intermittent or mild persistent asthma; low-dose inhaled corticosteroids (ICS) as needed or daily. |
| **2** | `2.0` | **Moderate** | Regular daily controller medication or frequent symptoms (wheezing, coughing, chest tightness). | GINA Step 3–4: Daily low-to-medium dose ICS-LABA; well or partly controlled. |
| **3** | `3.0` | **Severe** | High-dose daily controller medicine, frequent attacks, or past emergency room / hospital visits. | GINA Step 5: High-dose ICS-LABA + add-on (biologic or oral steroids) or persistent frequent exacerbations. |
| **Not sure**| `NaN`| **Unspecified** | Patient is uncertain or unassessed. | Treated natively as missing value by tree ensemble. |

*Disclaimer:* This self-reported grading is intended for risk stratification co-factor adjustment and does **not** replace a formal clinical or spirometric diagnosis by an allergist or pulmonologist.

---

## 2. Prevalence & Comorbidity Targets

All probabilities in the data generator must be calibrated according to published epidemiologic evidence:

### 2.1 Baseline Prevalence by Age and Population Setting

| Population / Cohort | Baseline Asthma Rate | Source / Citation |
|---|---|---|
| **Children (< 13 years)** | 28% – 45% (Child Survey ~30%) | Boston study summary: 29% in national survey; Pediatrics cohort (PMC3070157): 45.6% |
| **Adolescents (13 – 17 years)** | 30% – 48% (Baseline ~33%) | Boston study allergy referral centres: 48% (mdedge.com) |
| **Adults (>= 18 years)** | 20% – 26% (Adult Survey ~22%) | Gupta et al., *JAMA Netw Open* 2019; CDC NHIS adult food allergy estimates `[ASSUMED / Gupta 2019]` |
| **EU Anaphylaxis Registry** | Cohort multiplier: 1.30x (~38% – 50%) | Registry cohorts exhibit higher atopic comorbidity (Allergy-Vigilance Network / CEA 2025) `[ASSUMED 1.30x]` |
| **Pollen-Food Clinic** | Cohort multiplier: 1.20x (~26% – 40%) | Pollen allergy / allergic rhinitis clinic (CMAJ / allergy reviews) `[ASSUMED 1.20x]` |
| **South Asia Clinic** | Cohort multiplier: 1.10x (~24% – 36%) | Urban referral centre reports `[ASSUMED 1.10x]` |

### 2.2 Allergen-Specific Asthma Odds Ratios

Specific food allergies correlate strongly with asthma diagnosis:

| Primary Food Allergen | Multiplier / Odds Ratio on Asthma Prevalence | Published Source |
|---|---|---|
| **Egg Allergy** | Odds Ratio ~ 2.0 (generator additive shift: `+0.07` on `egg`, `peanut`, `tree_nut`) | Pediatrics cohort, PMC3070157 |
| **Peanut Allergy** | Odds Ratio ~ 1.8 – 1.9 (generator additive shift: `+0.07`) | Boston study summary (mdedge.com) & PMC3070157 |
| **Tree Nut Allergy** | Odds Ratio ~ 1.9 – 2.0 (generator additive shift: `+0.07`) | Boston study summary & PMC3070157 |
| **Other Allergens (Milk, Fish, etc.)** | Baseline (`+0.00` additive shift) | Reference group |

### 2.3 Sex and Atopic March Interactions

| Factor | Relationship | Epidemiological Source |
|---|---|---|
| **Sex (Childhood < 18)** | Boys multiplier `1.08`, girls multiplier `0.92` (`sex_mult` in `generate_dataset.py`) | GINA Guidelines; Almqvist et al. 2008 / Postma 2007 |
| **Sex (Adulthood >= 18)** | Women multiplier `1.08`, men multiplier `0.92` (`sex_mult` in `generate_dataset.py`) | Postma 2007; GINA adult female preponderance |
| **Eczema Comorbidity** | Eczema increases asthma probability by `+0.08` (`0.08 * eczema`) | Atopic march paradigm (PMC3070157, Gupta 2018) |
| **Family History** | Presence of asthma adds `+0.10` to family history probability (`0.34 + 0.12*eczema + 0.10*(asthma>0)`) | Standard genetic atopic clustering `[ASSUMED]` |

---

## 3. Severity Distribution Among Asthmatics

The breakdown of mild, moderate, and severe asthma depends on clinical care setting and cohort type:

| Cohort Type | Mild (Level 1) | Moderate (Level 2) | Severe (Level 3) | Target Reference / Published Basis |
|---|---|---|---|---|
| **General Population / Child Survey** (`us_child_survey`) | 68% (65%–75%) | 24% (20%–28%) | 8% (5%–10%) | Salvador GINA cohort (76/13/11); Spanish national data (10% severe); target general pop range |
| **General Adult Survey** (`us_adult_survey`) | 55% (50%–60%) | 35% (30%–40%) | 10% (8%–12%) | Adult GINA clinic data (43/47/10.5, PMC7395116); general population skew |
| **EU Anaphylaxis Registry** (`eu_anaphylaxis_registry`) | 45% (40%–50%) | 35% (30%–40%) | 20% (15%–25%) | Chinese referral cohort (16/23/62) & specialist registries skewing severe; target range |
| **Pollen-Food Clinic** (`pollen_food_clinic`) | 70% (65%–75%) | 23% (18%–26%) | 7% (5%–10%) | Outpatient pollen clinic, primarily local oral symptoms (CMAJ) |
| **South Asia Clinic** (`south_asia_clinic`) | 56% (50%–62%) | 31% (26%–35%) | 13% (10%–16%) | Intermediate referral mix `[ASSUMED intermediate]` |

---

## 4. Effect Sizes on Clinical Food Reaction Severity

The effect of asthma on food allergy reaction severity is modest, clinically meaningful, and monotonic:

### 4.1 Target Relative Risk & Odds Ratio Targets for Severe Food Reactions (Level 3)

| Asthma Level | Target Relative Risk (vs Level 0) | Calibrated Latent Shift (`generate_dataset.py`) | Published Source / Evidence Base |
|---|---|---|---|
| **Level 0 (None)** | 1.00 (Reference) | `0.00` | Baseline |
| **Level 1 (Mild)** | **1.05 – 1.45** | `+0.07` `[ASSUMED calibrated]` | Pooled OR 1.28 (95% CI 1.03–1.59), Eur Ann Allergy Clin Immunol 2024 |
| **Level 2 (Moderate)** | **1.30 – 2.00** | `+0.16` `[ASSUMED calibrated]` | Tejedor-Alonso meta-analysis OR 1.89 (95% CI 1.26–2.83), cited in PMC12322906 |
| **Level 3 (Severe)** | **1.70 – 3.50** | `+0.32` `[ASSUMED calibrated]` | French Allergy-Vigilance Network OR 3.41 (95% CI 1.56–7.44) for near-fatal anaphylaxis (CEA 2025) |

*Nut Interaction Shift (`nut_effect` in `generate_dataset.py`):* An additional modest increment is applied for peanut/tree-nut/seed allergens: `[0.0, 0.035, 0.07, 0.12]` for levels 0, 1, 2, 3 `[ASSUMED]`.

### 4.2 Cross-Reactivity Probability Effect (`asthma_react_mult` in `generate_dataset.py`)

Asthma slightly elevates systemic reactivity threshold across non-profile homologous allergens:
- Level 0: `+0.00`
- Level 1: `+0.05` (+5% relative boost) `[ASSUMED]`
- Level 2: `+0.10` (+10% relative boost) `[ASSUMED]`
- Level 3: `+0.18` (+18% relative boost) `[ASSUMED]`

---

## 5. Global Severity Conservation

The dataset target shares among reacting events must remain:
- **Level 1 (Mild):** ~35% (33% – 37%)
- **Level 2 (Moderate):** ~35% (33% – 37%)
- **Level 3 (Severe):** ~30% (28% – 32%)

The quantile cut-point derivation in `build_tables` guarantees that overall dataset tiers match `[0.35, 0.35, 0.30]`.

---

## 6. Implementation Verification Rules (The Contract)

1. **Deterministic Execution:** Fixed seed `SEED = 20261004` maintained.
2. **Explicit Severity Weights:** Defined at the top of `generate_dataset.py` in `ASTHMA_SEVERITY_SPLIT`.
3. **Legacy "Yes" Conversion & No `"None"` Corruption (C-C1):** String variants `"yes"`, `"true"`, `"y"` become `NaN` in `pipeline.py`. Generator level-0 strings use `"No asthma"` instead of `"None"`, and raw CSVs are read with `keep_default_na=False` so literal `"None"` is never silently eaten into `NaN`. Check 10 in `tools/validate_asthma_data.py` guards against MNAR collapse.
4. **Atopic Burden Calculation:** Formed as `(has_asthma > 0).astype(float) + has_eczema + family_history_allergy`.
5. **Inference Guarding:** App and model accept `0`, `1`, `2`, `3`, or `NaN` via `src/input_validation.py`. Any out-of-range value is mapped to `NaN` with a warning.
