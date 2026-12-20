# AllerScan v2 — Complete Flaw Report, Part 3 (new findings only)

**How this was tested:** This third exhaustive audit was run on the same AllerScan v2
codebase *after* reading `flaws.md` (42 items, A-C1…A-L8), `flaws2.md` (57 items,
B-C1…B-L20), and `prompt_for_v3.md` in full. Every finding below was verified directly
against the source files, data files, and live execution of the pure-Python modules
(`allergen_kb`, `cross_reactivity`, `pipeline`, `nlp_parser`, `additive_detector`,
`term_resolver`, `food_fetcher`, `multilingual_parser`, `multilingual_translator`),
plus full static and data-level audits of `app.py`, `photo_scanner.py`,
`spelling_corrector.py`, `model.py`, `training/*`, `tools/*`, `data/*`, and `docs/*`.
Every single item was cross-checked against both earlier reports: **zero A-* or B-*
findings are repeated here.**

Plain words used: **MNAR** = Missing Not At Random (missingness itself leaks the
true value). **GBDT** = gradient-boosted decision tree ensemble (LightGBM + CatBoost
+ XGBoost). **TreeSHAP** = tree-based feature attribution explaining why a prediction
moved up or down.

---

## Scoreboard — newly uncovered failures (zero overlap with `flaws.md` / `flaws2.md`)

| Feature / Subsystem | Status | Measured result | New worst flaw |
|---------------------|--------|-----------------|----------------|
| Asthma `"Not sure"` & training CSV parsing | ❌ Corrupted | **6,805 / 7,897 (86.2%)** of all `NaN` asthma rows in training are actually Level 0 (`"None"` eaten by `pd.read_csv`); `"Not sure"` predicts `P(sev=3)=0.2747` vs Level 0 `0.2720` (pop avg `0.2992`) | C1 |
| App safety gate on unreadable noise (`"%%#$@ *&^ ~~~"`) | ❌ Bypassed | `is_foreign` excludes `script == "unknown"` and `detected_iso == "unknown"` → unreadable noise renders **GREEN `"No common allergens detected"`** in `app.py` | C2 |
| App safety gate on `COULD_NOT_VERIFY` + unrelated allergen | ❌ Bypassed | `safe_verdict_allowed=False` only blocks the empty-`found` branch → any unrelated hit still renders **GREEN `"None of your allergens found"`** | C3 |
| Photo extractor on multi-component / bilingual labels | ❌ Drops list | **4/4** multi-component/bilingual labels (`Noodles: ... Seasoning Ingredients: ...`) lose the entire first ingredient list | C4 |
| Multilingual glossary self-negation | ❌ Broken | **16 allergen entries** in `multilingual_glossary.json` negate themselves (Bengali skim milk, Russian skim milk, Portuguese sesame/mustard/peanut, gluten-free oats) | C5 |
| Severity decision rule (`model.py` vs `train_model.py`) | ❌ Contradicts | When `0.334 ≤ P(L3) < 0.435` is argmax (`[0.29, 0.31, 0.40]`), `model._decide` returns **Level 3** while `train_model.decide` returns **Level 2**, AND `severe_flag=False` | H1 |
| Thai / Japanese photo `WARN_RE` | ❌ Corrupted | Thai `ไม่มีนม` (milk-free) sliced into `ไม่. มีนม` (has milk); Japanese `を含む` cuts backwards into storage text | H2 |
| Additive parenthesized & Roman-numeral E/INS codes | ❌ Broken | **11/11** self-test failures (`E160b(i)`, `INS 440(i)`, `E440(I)`/`E100(I)` healed to `e4401`/`e1001`) return `[]` | H3 |
| Additive multi-item negations | ❌ Broken | **7/7** multi-item negations (`Free from E220 and E120`, `Without E102, E110, E129`) still flag every item after the first (or all items in brackets) | H4 |
| Spelling corrector on hyphenated typos | ❌ 0% recall | `whaet-flour`, `mlik-powder`, `soy-lecitin`, `peenut-oil` get **0 candidates** and pass uncorrected | H5 |
| English KB/parser broken synonyms & `;`/`-` trace leaks | ❌ Broken | **35 broken synonyms** (`half and half` → `{}`), `whelk`→`whelk` vs `whelks`→`snail`, `surimi`→`chicken_egg`; `;`/`-` after trace demotes entire ingredient list to `trace` | H6 |
| English parser vegan/non-dairy & multi-word `X-free` | ❌ False alerts | `vegan cheese`, `vegan butter`, `vegan mayonnaise`, `non-dairy creamer`, `egg-free mayonnaise`, `peanut butter-free` all fire `direct/high` | H7 |
| App multilingual ML/tag/custom plumbing | ❌ Dropped | `hidden` hardcoded `False` on foreign traces; `structured_tags` never passed; custom allergens never checked on original foreign text | H8 |
| Spelling `check_split_pair` & double-plural garbage | ❌ Polluted | Joins `be+ef→beef`, `to+fu→tofu`, `a+nise→anise`, `on+ion→onion`; **326 garbage double-plurals** (`peanutses`, `eggses`, `shrimpses`) loaded into SymSpell (count 250) & benchmark | H9 |
| Additive ordinary-word false alarms (`Equal`, `PES`) | ❌ False alerts | `"Equal parts sugar and flour"` → **aspartame**; `"PES"` → **carrageenan** | M1 |
| Profile resolver on US colour additive names | ❌ Rejected | `"Yellow 5"`, `"Red 40"`, `"FD&C Yellow No. 5"` rejected (`FD&C` split on `&` into custom `"fd"` + rejected) | M2 |
| Sidebar pending `"Keep as custom"` cap & rating overwrite | ❌ Bypassed | Bypasses `max_custom=15` limit and silently overwrites existing ratings back to `2` | M3 |
| Multilingual glossary taxonomy mis-mappings | ❌ Wrong food | **14 non-cow milks** (goat/sheep/buffalo) mapped to `cow_milk`; `lobster`→`shrimp`; Bengali `রাই` (mustard)→`rye` | M4 |
| Glossary translator cascading re-substitution | ❌ Corrupted | Re-scans already-translated text (`kenari` → `"english english walnut"`) | M5 |
| Synthetic generator person-level consistency | ❌ Inconsistent | **426 infants** have 2–4 different ages across their own rows; **5,778 people** have mixed `NaN`/present asthma across their own rows | M6 |
| Model TreeSHAP ensemble coverage | ⚠️ Partial | TreeSHAP computed from LightGBM only (35%), ignoring CatBoost (35%) + XGBoost (30%); crashes if `sev_lgb` empty | M7 |
| Dish templates on vegan/syrup/fries & empty TheMealDB | ❌ Wrong food | `waffle fries`→Waffle, `pancake syrup`→Pancake, `vegan lasagna`→beef+3 cheeses+egg+wheat; `query_themealdb("   ")` raises `IndexError` | M8 |
| UI, photo, tooling, pipeline & contract polish | ⚠️ Bugs | Raw `**markdown**` in HTML div; duplicate prompts; `e.g.`/`U.S.` warning split; Tesseract double-run; `scan_diagnose` draws **BLUE** boxes for "Red"; `tune_easyocr` suggests crashing keys; `asthma_specification.md` shifts off >2× | L1–L11 |

---

## 🔴 CRITICAL flaws

### C1. Pandas silently turns 6,805 non-asthmatic `"None"` strings into `NaN` — poisoning asthma prevalence and `"Not sure"` predictions
`training/generate_dataset.py:345` encodes Level 0 (No asthma) randomly across five strings:
```python
0: ["0", "No", "no", "None", "N"]
```
Exactly 20% of all non-asthmatic rows (**6,805 rows**) are written to `data/allergy_raw_50k.csv` as the literal string `"None"`. When `training/train_model.py:476` (and `src/pipeline.py:322`) loads the CSV via `pd.read_csv(args.raw)` with pandas's default `keep_default_na=True`, `"None"` is parsed as `NaN` **before** `pipeline._to_asthma()` ever sees `"none": 0.0` in `ASTHMA_MAP`.

Verified directly on `data/allergy_raw_50k.csv` (`keep_default_na=False` vs default) and `data/allergy_clean.csv`:
- Literal `"None"` (actually Level 0): **6,805 rows (86.2% of all `NaN` asthma rows)**
- Truly missing `""`: **978 rows (12.4%)**
- Legacy `"yes"/"true"/"Y"` converted to `NaN`: **114 rows (1.4%)**
- Intended missing rate (~1.5% × mean cohort missingness): ~2.0%. Actual `allergy_clean.csv` missing rate: **15.8% (8× inflated)**.
- Because 20% of **only** Level-0 rows are deleted into `NaN`, asthma prevalence in `allergy_clean.csv` is artificially inflated from the true generator value **30.4%** (`DATA_CARD.md`: `1 - 0.696`) to **35.0%** (`1 - 0.650`).
- **Clinical safety consequence (MNAR):** In `allergy_clean.csv` reacting rows, `P(severity=3 | has_asthma=NaN) = 0.2747`, practically identical to `P(severity=3 | has_asthma=0) = 0.2720`, well below population average `0.2992`. When a real user selects **"Not sure"** for Asthma in the UI (`asthma_val=None` → `NaN`), the GBDT ensemble routes `NaN` down the "86.2% likely no asthma" branch instead of a population-average branch, **systematically under-estimating severe anaphylaxis risk for uncertain patients**.
- `tools/validate_asthma_data.py:173` hardcodes `0.10 <= miss_rate <= 0.22`, celebrating the corrupted 15.8% missing rate as `[PASS]`.

### C2. Unreadable noise (`"%%#$@ *&^ ~~~"`, `"12345 !@#$"`, `"ab"`) bypasses the Verification State Machine in `app.py` and displays GREEN `"No common allergens detected"`
`app.py:817-821` decides whether to run `analyze_multilingual_label` using:
```python
is_foreign = (
    (script != "latin" and script != "unknown")
    or (selected_lang_code not in ("auto", "en"))
    or (detected_iso not in ("en", "unknown") and detected_conf >= 0.70)
)
```
When the input is pure unreadable noise (`"%%#$@ *&^ ~~~"`, `"12345 !@#$%"`, or 1–2 letters `"ab"`):
- `detect_script(text)` returns `"unknown"` → first condition is `False`.
- `selected_lang_code` defaults to `"auto"` → second condition is `False`.
- `detect_language(text)` returns `("unknown", 0.0)` → third condition is `False`.
- Therefore **`is_foreign` is `False`**. The input enters the English `else:` branch, finds `found = {}` and `custom_hits = []`, skips `if is_foreign and multi_res and not multi_res.safe_verdict_allowed:` at `app.py:1026`, and renders the **GREEN `"No common allergens detected"`** verdict banner (`app.py:1040-1041`).

`tools/translation_benchmark.py` uses `"%%#$@ *&^ ~~~"` as its headline proof of `"Unreadable Image Safe Leakage: 0%"`, yet inside `app.py` that exact string produces a green safe verdict.

**Distinct from A-C1:** A-C1 showed that `analyze_multilingual_label` verifies ≥3-letter Latin gibberish (`asdf qwer`). Here, inputs that `analyze_multilingual_label` **already correctly refuses** (`COULD_NOT_VERIFY`, `safe_verdict_allowed=False`) never even reach `analyze_multilingual_label` inside `app.py`.

### C3. `COULD_NOT_VERIFY` (`safe_verdict_allowed=False`) still renders the GREEN `"None of your allergens found"` verdict whenever any unrelated allergen is detected
In `app.py:1025-1075`, `safe_verdict_allowed` is checked **only** inside `if not found and not custom_hits:` (`app.py:1026`). If an unverified/low-confidence foreign label happens to detect *any* allergen that is not in the user's profile (e.g., user is peanut-allergic; blurry scan reads only `milk` at 0.25 confidence while `peanut` is unreadable), execution enters `else:` (`app.py:1051`) and calls `verdict_html(rows)` (`app.py:799-801`), which renders:
```html
<div class="verdict" style="--c:#8FD0B1">
  <div class="big">None of your allergens found</div>
  <div class="sub">The allergens detected have no meaningful link to the ones you listed.</div>
</div>
```
A bright green safe verdict is shown on an explicitly unverified label (`safe_verdict_allowed=False`), directly violating the safety invariant.

### C4. Multi-component and bilingual labels lose the entire first ingredient list when a second confirmed header appears
In `src/photo_scanner.py:1141-1143`:
```python
header = _pick_header(body)
if header:
    body = body[header.end():]
```
`find_confirmed_header` matches the first colonized header word and unconditionally discards all text before it — even when the preceding text is a full ingredient list for another component or language whose header lacked `"Ingredients:"` or lacked a colon.

Verified directly through `extract_clean_ingredient_section` + `parse_label`:
- `"Noodles: wheat flour, palm oil, egg. Seasoning Ingredients: salt, sugar, garlic."` → outputs `"salt, sugar, garlic."` (**wheat and egg completely deleted**).
- `"Cake: wheat flour, eggs, butter, hazelnuts. Filling Ingredients: sugar, palm oil, vanilla."` → outputs `"sugar, palm oil, vanilla."` (**wheat, egg, cow_milk, hazelnut completely deleted**).
- `"Sugar, peanut butter, wheat flour, milk. French Ingredients: sucre, beurre, sel."` → outputs `"sucre, beurre, sel."` (**peanut, wheat, milk completely deleted**).
- `"INGREDIENTS Wheat flour, peanuts, milk powder. ZUTATEN: Zucker, Salz, Wasser."` → outputs `"Zucker, Salz, Wasser."` (**wheat, peanut, milk completely deleted**).

### C5. 16 allergen entries in `multilingual_glossary.json` self-negate, silently deleting real allergens in Bengali, Russian, Portuguese, German, French, Spanish, Italian, and English
`src/multilingual_parser.py:362-366` checks `if free_pat.lower() in norm:` using unanchored substring matching against `statement_phrases.json`, where short negation cues (`মুক্ত`, `без`, `sem`, `ohne`, `sin`, `sans`, `senza`, `without`, `gluten free`, `glutenfrei`) match *inside* legitimate allergen terms. Auditing every allergen term in `data/translation/multilingual_glossary.json` through `GlossaryMatcher.match_item()` found **16 allergen entries that negate themselves** (and 2 Japanese entries with `・` that fail to match themselves at all because `・` normalizes to `,`):

| Language | Glossary Term | Canonical Allergen | Triggering `free_from` Substring | Actual Match Kind |
|----------|--------------|--------------------|----------------------------------|-------------------|
| `bn` | `ননীমুক্ত দুধ` (skimmed milk) | `cow_milk` | `মুক্ত` | **`negated`** (cow's milk deleted!) |
| `ru` | `Обезжиренное молоко` (skimmed milk) | `cow_milk` | `без` | **`negated`** (cow's milk deleted!) |
| `pt` | `sementes de sésamo` (sesame seeds) | `sesame_seed` | `sem` (inside `sementes`) | **`negated`** (sesame deleted!) |
| `pt` | `sementes de mostarda` / `Semente de mostarda` | `mustard` | `sem` (inside `sementes`) | **`negated`** (mustard deleted!) |
| `pt` | `amendoim sem casca` (shelled peanuts) | `peanut` | `sem` ("without shell") | **`negated`** (peanut deleted!) |
| `pt` / `de` / `en` | `amêndoa sem pele` / `Mandeln ohne Haut` / `almond without skin` | `almond` | `sem` / `ohne` / `without` ("blanched") | **`negated`** (almond deleted!) |
| `en` / `fr` / `de` / `es` / `it` | `gluten free oats` / `avoine sans gluten` / `glutenfreier Hafer` / `avena sin gluten` / `avena senza glutine` | `oat` | `gluten free` / `sans` / `glutenfrei` / `sin` / `senza` | **`negated`** (oats deleted!) |
| `de` | `Sojabohne` / `Sojabohnen` | `soybean` | `ohne` (inside `Sojabohne`) | **`negated`** |

*(Note: `flaws.md` A-H4 noted German `Sojabohne` only. The other 14 self-negating terms across Bengali, Russian, Portuguese, English, French, Spanish, Italian, and German — including everyday `"skimmed milk"` in Bengali/Russian, `"sesame seeds"`/`"mustard seeds"` in Portuguese, `"shelled peanuts"`, `"blanched almonds"`, and `"gluten-free oats"` — were completely uncaught.)*

---

## 🟠 HIGH flaws

### H1. `src/model.py:_decide` contradicts `training/train_model.py:decide` and emits `severity_score=3` with `severe_flag=False`
`training/train_model.py:229-231` implements the calibrated decision rule:
```python
return np.where(proba[:, 2] >= t, 2, proba[:, :2].argmax(1))
```
When `P(Level 3) < 0.435`, the training evaluation **never** predicts Level 3; it picks between Level 1 and Level 2.
However, `src/model.py:63-67` implements:
```python
if proba[2] >= threshold:
    return 2
return int(np.argmax(proba))
```
For any prediction where `0.334 ≤ P(Level 3) < 0.435` and Level 3 is the argmax (verified with `proba = [0.29, 0.31, 0.40]`, `threshold = 0.435`):
- `train_model.decide` → **Level 2**.
- `model._decide` → **Level 3** (`severity_score = 3`), **while `model.py:203` sets `severe_flag = bool(proba[2] >= 0.435) = False`**!
- Consequently, the app renders a red Level 3 card with **no `"Severe reaction possible"` tag** and disagrees with the calibrated decision boundary evaluated in `metrics.json`.

### H2. Thai `WARN_RE` slices `"ไม่มีนม"` (milk-free) into `"ไม่. มีนม"` (has milk); Japanese `WARN_RE` cuts backwards
- `src/photo_scanner.py:1080` puts bare **`มี`** ("have") into `MULTILINGUAL_WARN_TRIGGERS`. On `"ส่วนประกอบ: แป้งสาลี, น้ำตาล, ไม่มีนม, เกลือ"` (wheat flour, sugar, milk-free, salt), `extract_clean_ingredient_section` outputs **`"แป้งสาลี, น้ำตาล, ไม่. มีนม, เกลือ."`**, literally severing `ไม่` ("no") from `มีนม` ("has milk") and re-appending `มีนม` as an affirmative warning! Any Thai word containing the syllable `มี` is sliced mid-word.
- `src/photo_scanner.py:1079` puts Japanese **`を含む`** ("contains") into `WARN_RE`. Because Japanese is verb-final (`一部に卵・乳成分を含む`), capturing *after* `を含む` (`(?:を含む)[^.।॥
]{0,160}`) strips `を含む` off the allergens and grabs the storage instructions after it (`"小麦粉、砂糖、一部に卵・乳成分. を含む。保存方法：直射日光を避けて保存."`).

### H3. 11 additive codes in `data/additive_warnings.json` fail to match themselves (parenthesized E/INS codes + uppercase Roman numerals)
Auditing every `e_numbers`, `ins_numbers`, `us_names`, and `synonyms` entry in `data/additive_warnings.json` through `detect_additives()` revealed **11 entries that return `[]` or miss their own ID**:
- `E160b(i)` and `E160b(ii)` (annatto, Tier 2) → **`[]`**! Reason: `_heal_candidate_e_number` (`src/additive_detector.py:426`) strips parentheses (`e160b(i)` → `e160bi`), while `_build_indexes` (`:263`) keeps parentheses in `e_map` (`'e160b(i)'`)!
- `INS 160b(i)`, `INS 160b(ii)`, `INS 440(i)`, `INS 440(ii)`, `INS 421(i)`, `INS 421(ii)`, `INS 100(i)`, `INS 100(ii)` → all **`[]`** for the same reason.
- Uppercase Roman numerals `E440(I)`, `E440(II)`, `E100(I)`, `E100(II)`, `E421(I)`, `E421(II)`, `E160b(I)`, `E160b(II)` → all **`[]`**! Reason: `_heal_candidate_e_number` (`:415-417`) unconditionally converts every uppercase `I` to digit `1` (`E440(I)` → `e4401`, `E440(II)` → `e44011`).
- `"Caramel color (sulfite-treated)"` (`sulfite_caramel` display_name) matches `['sulfites', 'caramel_plain']` instead of `sulfite_caramel`.

### H4. Additive multi-item negations fail on every item after the first (and on all parenthesized items)
`src/additive_detector.py:349, 369-384` anchors `neg_before_regex` to the end of `pre_chunk` (`$`), so a negation phrase only cancels the **single immediately adjacent token**. Verified directly:
- `"Free from E220 and E120"` → still flags **`carmine` (`E120`)**!
- `"No added sulphites or benzoates"` → still flags **`benzoates`**!
- `"No added sulphites, nitrites, or sorbates"` → still flags **`nitrites` and `sorbates`**!
- `"Without E102, E110, E129"` → still flags **`sunset_yellow` and `allura_red`**!
- `"Contains no tartrazine, sunset yellow, or carmine"` → still flags **`sunset_yellow` and `carmine`**!
- `"Free from artificial colours (E102, E110, E129)"` → still flags **ALL THREE (`tartrazine`, `sunset_yellow`, `allura_red`)**!
- `"Sulphite and benzoate free"` / `"Sulfite- and nitrite-free"` → still flags **`sulfites`**!

### H5. Hyphenated spelling typos (`whaet-flour`, `mlik-powder`, `soy-lecitin`, `peenut-oil`) are 100% missed
In `src/spelling_corrector.py`:
- `token_pattern` (`:677`) captures hyphenated words as a single token (`'whaet-flour'`, `'mlik-powder'`, `'soy-lecitin'`, `'peenut-oil'`).
- `segment_run_together` (`:293`) rejects any token with `not t.isalpha()` (all hyphenated tokens return `None`).
- SymSpell dictionary loading (`:241`) filters `if len(word) >= 2 and word.isalnum():`, so **zero hyphenated words exist in SymSpell** (verified: `False`).
- Result: any typo inside a hyphenated compound (`whaet-flour`, `mlik-powder`, `peenut-oil`, `soy-lecitin`) generates zero candidates and silently passes through uncorrected, causing the allergen to be missed.

### H6. `nlp_parser.py` breaks 35 KB synonyms (`half and half` → `{}`), splits `whelk`/`whelks` across two allergens, and lets `;`/`-` after traces swallow the whole ingredient list
Testing every synonym in `src/name_mapping.json` through `parse_label()`:
- **`half and half` / `half & half` / `half-and-half` → `{}` (cow's milk missed!)** because `_segments` (`src/nlp_parser.py:92`) splits on `and`/`&` into `"half"`, `"half"`, and `"half"` is in `AMBIGUOUS_SINGLE`.
- **`blé_noir` (buckwheat) → `{}`** and **`qk-77` (kamut) → `{}`** because `[a-z]+` tokenization produces `bl_noir` and `qk`, which never equal their `term_key`.
- **`canonicalize("whelk")` = `"whelk"`, but `canonicalize("whelks")` = `"snail"`** (and `parse_label("whelks")` → `['snail']`) because `snail` appears before `whelk` in `name_mapping.json` and both list `"whelks"`.
- **`canonicalize("surimi")` = `"chicken_egg"`** (via `name_mapping.json`), whereas `parse_label("surimi")` returns `['pollock', 'crab']` (via `HIDDEN_KB`, omitting `chicken_egg`) — typing `"surimi"` in the profile box enrolls **Chicken Egg**!
- **16 plural forms miss in `nlp_parser.py`**, including `catfishes`, `swordfishes`, `cuttlefishes`, `crayfishes`, `shellfishes`, `modified starches`, `nougats`, `couscouses`, `basses`, `perches`, `rays` (only trailing single `s` is stripped at `:110`, not `-es`).
- **Semicolon / dash / comma trace swallow (`src/nlp_parser.py:78`):** `TRACE_RE` stops only at `.` or `
`, never `;` or `-` or a new `Ingredients:` header:
  - `"May contain traces of peanuts; Ingredients: wheat flour, milk, egg."` → **wheat, cow_milk, chicken_egg ALL downgraded to `trace/low`**!
  - `"May contain traces of peanuts - Ingredients: wheat flour, milk, egg."` → **all downgraded to `trace/low`**!
  - `"Allergy advice: may contain peanuts, Ingredients: wheat flour, milk, egg."` → **all downgraded to `trace/low`**!

### H7. `nlp_parser.py` flags vegan/non-dairy/plant-based dairy & egg substitutes and multi-word `X-free` phrases as `direct/high` allergens
Verified live through `parse_label()`:
- `"vegan cheese"` → `cow_milk (direct/high)`
- `"vegan butter"` → `cow_milk (direct/high)`
- `"vegan mayonnaise"` → `chicken_egg (direct/high)`
- `"non-dairy creamer"` / `"non-dairy milk"` / `"plant-based milk"` → `cow_milk (direct/high)`
- `"egg-free mayonnaise"` → `chicken_egg (direct/high)`; `"dairy-free butter"` / `"dairy-free cheese"` → `cow_milk (direct/high)`; `"egg replacer"` → `chicken_egg (direct/high)`
- **Multi-word `X-free` fails (`FREE_RE` at `src/nlp_parser.py:79` only strips one word before `-free`):**
  - `"peanut butter-free"` → `peanut (direct)`
  - `"sesame seed-free"` → `sesame_seed (direct)`
  - `"wheat flour-free"` → `wheat (direct)`
  - `"soy milk-free"` → `soybean (direct)`
  - `"egg white-free"` → `chicken_egg (direct)`
  - `"mustard seed-free"` → `mustard_seed (direct)`

*(Distinct from A-H8, which covered plant-based meats like `"vegetarian sausage"` and plant milks like `"soya milk"`, and A-M1, which covered `"free from X"`.)*

### H8. `app.py` multilingual branch hardcodes `"hidden": False` on foreign traces, drops Open Food Facts `structured_tags`, and never checks custom allergens on original foreign text
- `app.py:909` sets `"hidden": False` unconditionally for every multilingual hit — even when `hit.kind == "trace"`. In the English path (`src/nlp_parser.py:155`), `hidden = (kind != "direct")`, passing `is_hidden_allergen_flag=1` to the GBDT severity model (which shifts severity up by `+0.22`). Foreign trace/derived allergens therefore systematically receive lower severity estimates than identical English ones.
- `app.py:838-844` and `src/multilingual_fusion.py:114-121`: `analyze_multilingual_label()` has no `structured_tags` parameter at all, so Open Food Facts `additives_tags` on foreign products can never reach the additive detector.
- `app.py:914` runs `tr.match_custom_allergens(custom_allergens, parse_input_text)` only on `multi_res.translated_text`, never on `multi_res.original_text`. Because `GlossaryTranslationEngine` skips non-allergen entries (or if translation returns empty), custom allergens present in the original foreign/bilingual label are silently missed.

### H9. `spelling_corrector.py` `check_split_pair` joins ordinary short words into false allergens, AND `build_spelling_vocab.py` pollutes SymSpell with 326 double-plural garbage words
- **`check_split_pair` (`src/spelling_corrector.py:326-339, 699`):** When two adjacent space-separated tokens concatenate to any vocab word and at least one half is not in the vocab, it unconditionally joins them! Verified via `sim_check_split_pair` against the exact `spelling_vocab.json`:
  - `("a", "nise")` → `"anise"`
  - `("be", "ef")` → `"beef"`, `("be", "ans")` → `"beans"`
  - `("to", "fu")` → `"tofu"`, `("to", "mato")` → `"tomato"`
  - `("on", "ion")` → `"onion"`, `("or", "ange")` → `"orange"`
  - `("so", "le")` → `"sole"`, `("so", "ya")` → `"soya"`
  - `("a", "pple")` → `"apple"`, `("a", "lmond")` → `"almond"`
  - `("pe", "as")` → `"peas"`, `("co", "rn")` → `"corn"`, `("ma", "lt")` → `"malt"`
- **326 garbage double-plural words (`tools/build_spelling_vocab.py:63-74`):** `pluralize()` appends `es` to any word ending in `s` — including words in `name_mapping.json` that are *already plural*! This injects **326 non-existent words** (`peanutses`, `eggses`, `shrimpses`, `almondses`, `oatses`, `clamses`, `beanses`, `lentilses`, `peacheses`, `strawberrieses`, `ingredientses`, `traceses`, `crustaceanses`, `filbertses`, `brazilnutses`) into `spelling_vocab.json` (`allergen_single_words` with count floor **250**), `frequency_dictionary.txt`, SymSpell's live dictionary, AND `spelling_benchmark_dataset.json` (**116 in `train_words` + 31 in `held_out_words`**!).

---

## 🟡 MEDIUM flaws

### M1. Ordinary English words `"Equal"` and `"PES"` trigger `direct/high` additive warnings
In `data/additive_warnings.json` / `src/additive_detector.py:311-324`:
- `"Equal parts sugar and flour"` / `"Mix equal amounts of water and flour"` → flags **`aspartame`** (`matched_text='Equal'`, `confidence=1.0`) because the brand name `"Equal"` is indexed as a case-insensitive synonym.
- `"PES"` → flags **`carrageenan`** (`confidence=1.0`).

### M2. `term_resolver.py` rejects US colour additive names (`Yellow 5`, `Red 40`, `FD&C Yellow No. 5`)
`src/term_resolver.py:117-118` only exempts `E\d+` / `INS \d+` from the digits-rejection regex (`re.search(r"[^a-zA-Z\s\-'\.]", s)`). Verified directly:
- `resolve_terms("Yellow 5")` → **`rejected`** (`"Please use plain words"`)
- `resolve_terms("Red 40")` → **`rejected`**
- `resolve_terms("FD&C Yellow No. 5")` → splits on `&` (`:96`) into **custom allergen `"fd"`** + **`rejected` `"C Yellow No. 5"`**!
Meanwhile `additive_detector.py` explicitly supports all of these US colour names.

### M3. Sidebar pending `"Keep as custom"` bypasses the 15-custom-allergen cap and silently overwrites existing ratings
- `app.py:440-446` (`sug_custom_`) and `app.py:481-487` (`ob_custom_`) insert directly into `st.session_state["other_custom"][ck]` without checking `len(other_custom) >= 15`, bypassing the `max_custom=15` cap enforced in `term_resolver.py`.
- Both handlers and `app.py:435` (`sug_acc_`) unconditionally write `"rating": 2`, silently overwriting the user's previously chosen rating (e.g. Level 3) if the allergen or custom key already existed.

### M4. `multilingual_glossary.json` mis-maps 14 non-cow milks to `cow_milk`, `lobster` to `shrimp`, and Bengali `"রাই"` (mustard) to `rye`
Because `tools/build_multilingual_glossary.py:1058-1071` maps any Open Food Facts child of `en:milk` to `cow_milk` and `en:crustacean` to `shrimp`, the live glossary contains:
- **14 non-cow milks mapped to `cow_milk`:** `goat milk`, `lait de chèvre`, `Ziegenmilch`, `leche de cabra`, `latte di capra`, `leite de cabra`, `sheep milk`, `lait de brebis`, `Schafsmilch`, `leche de oveja`, `latte di pecora`, `buffalo milk`, `lait de buffle`, `Büffelmilch`.
- **`lobster` mapped to `shrimp`** (in English OFF rows).
- **Bengali `"রাই"`** (common South Asian word for brown mustard seed, matching Hindi `"राई"` → `mustard`) is mapped to **`rye`** in `CURATED_MULTILINGUAL_ALLERGENS`, while Bengali `"বাদাম"` (generic nut, commonly almond or peanut depending on region) maps solely to **`peanut`**.

### M5. `GlossaryTranslationEngine` re-scans its own already-translated English output, causing cascading double-replacements
In `src/multilingual_translator.py:216-237`, the replacement loop mutates `work_text` and refreshes `low_text = work_text.lower()` on every term. When an English canonical replacement contains a word that is *also* a key in that language's glossary, a later iteration re-replaces it! Verified directly:
- Indonesian `kenari` → `english walnut` → later term `walnut` matches inside `english walnut` → **`"english english walnut"`** (also `Kacang kenari` → `"english english walnut"`).
- Affects every language whose glossary overlaps with English canonical words (`id`, `ms`, `fr`, `de`).

### M6. `training/generate_dataset.py` randomizes infant ages and demographic missingness per row instead of per person
In `training/generate_dataset.py:350-375`:
- `age[infants] = np.round(rng.uniform(0.3, 1.0, infants.sum()), 1)` runs on the row-level DataFrame, so **426 infants in `data/allergy_clean.csv` have 2–4 different ages** across their own rows (e.g., `P000013`: ages `0.4`, `0.6`, `0.8`; `P000206`: ages `0.3`, `0.5`, `0.7`, `0.8`).
- Missingness for `age`, `sex`, `has_asthma`, `has_eczema`, and `family_history_allergy` is also injected per row instead of per person, causing **5,778 people** to have `has_asthma` present on one row and `NaN` on another (`age`: 1,362 people; `sex`: 763; `eczema`: 867; `family_history`: 2,377).

### M7. `src/model.py` computes TreeSHAP drivers from LightGBM only (35%), ignoring 65% of the ensemble, and crashes if `sev_lgb` is empty
`src/model.py:187`:
```python
contrib = np.mean([b.predict(X, pred_contrib=True)[0].reshape(3, -1) for b in sev_lgb], axis=0)
```
- The final probability blend is 35% LightGBM + 35% CatBoost + 30% XGBoost, yet the explanation drawer ("What moves the estimate") reflects **only LightGBM (35%)**. When CatBoost + XGBoost push a prediction to a different class than LightGBM, the displayed drivers can contradict the ensemble verdict.
- If `sev_lgb` is empty (e.g., after Phase 9 ensemble member guarding drops a failed LightGBM member), `np.mean([])` returns scalar `NaN` and `contrib[idx]` crashes with `IndexError`.

### M8. `food_fetcher.py` templates hijack `"waffle fries"`, `"pancake syrup"`, and vegan/dairy-free dishes; `query_themealdb("   ")` crashes with `IndexError`
Verified directly via `resolve_culinary_template()` and `query_themealdb()`:
- `"waffle fries"` (potatoes) → **Waffle** (wheat flour, cow milk, chicken egg, butter).
- `"pancake syrup"` (sugar/maple syrup) → **Pancake** (wheat flour, cow milk, chicken egg, butter).
- `"vegan lasagna"` / `"gluten free lasagna"` → **Lasagna** (ground beef, mozzarella, ricotta, parmesan, egg, wheat flour).
- `"vegan carbonara"` → **Carbonara** (pork, egg yolks, sheep milk, cow milk, wheat).
- `"dairy free pancakes"` → **Pancake** (cow milk, butter); `"non-dairy cream soup"` → **Traditional Cream Soup** (heavy cream, whole milk, butter).
- `query_themealdb("   ")` (`src/food_fetcher.py:167`: `norm.split()[-1]`) raises **`IndexError: list index out of range`** when called directly with whitespace.

*(Distinct from B-M16, which covered `"cream of tartar"`, `"cream of rice"`, `"cream of coconut"`, `"apple pie spice"`, `"pancake mix"`.)*

---

## 🟢 LOW flaws / nitpicks

- **L1. Raw Markdown `**bold**` inside an HTML `<div>` renders literal asterisks.** `app.py:924-935` puts `**{esc(c.original)}**` and `*(+N more)*` inside `<div ...>...</div>`. In CommonMark/Streamlit, Markdown inside raw HTML blocks is not parsed, displaying literal `**mlik** → **milk** *(+2 more)*`.
- **L2. Duplicate possible-allergen prompts & `ignored` deleting real allergens.** `app.py:989-996` does not deduplicate `unhandled_possibles` by `canonical_key` (repeated `"cashw, cashw"` renders two identical prompt rows). And `app.py:985-986` (`for can_k in ignored: found.pop(can_k, None)`) silently deletes a real allergen if it was previously placed in `ignored`.
- **L3. English `WARN_RE` truncates at periods inside abbreviations.** `src/photo_scanner.py:1082` stops at `.`: `"Ingredients: sugar, water. May contain traces of e.g. peanuts, tree nuts, milk."` outputs `"sugar, water. . .g. peanuts, tree nuts, milk. May contain traces of e."`, turning `peanuts, tree nuts, milk` into direct ingredients. Same for `"Contains: U.S. peanuts and milk."`.
- **L4. `reuse_pass1` never triggers for Tesseract.** `src/photo_scanner.py:830` checks `vname == "rgb"`, but `TesseractEngine.variants()` names its first variant `"gray"`, so Tesseract runs twice on the exact same image.
- **L5. `merge_multiline_text` misses consecutive hyphenated line breaks and `"wheat-
flour"`.** `src/photo_scanner.py:1035-1050` sets `processed[i + 1] = ""` and appends `cur` immediately, so a second hyphen at the end of line `i+1` (`"hazel-
nuts, pea-
nuts"`) is never joined. Also `"wheat-
flour"` fails because `"wheatflour"` is not in `FULL_TOKEN_VOCAB`.
- **L6. `spelling_corrector.py:226` invalid logger format specifier `%e`.** `logger.error("Failed to build vocabulary: %e", e)` raises `TypeError` (floating-point scientific notation format applied to an Exception) whenever the auto-build fallback fails.
- **L7. `pipeline._clean_profile` first-seen-wins drops valid/higher ratings.** `src/pipeline.py:78` skips duplicate canonicals: `"peanut: ; peanut:3"` keeps blank `NaN` and discards `3`; `"peanuts:2; groundnut:3"` keeps `2` and discards `3`.
- **L8. `tools/tune_easyocr.py` baseline mismatch & crashing recommended keys.** Line 164 omits `low_text`, `link_threshold`, `contrast_ths`, `adjust_contrast`, `min_size` from `CONFIG["easyocr"]`, and lines 231–232 print `variant` and `extra_zoom` under `"RECOMMENDED EASYOCR CONFIGURATION"` — pasting them into `CONFIG["easyocr"]` crashes `EasyOCREngine.read()` (`reader.readtext(img, **opts)` → `TypeError: unexpected keyword argument`).
- **L9. `tools/scan_diagnose.py` draws low-confidence boxes BLUE instead of RED.** Line 131 draws `(0, 0, 220)` (thinking OpenCV BGR) onto an **RGB** canvas, then line 137 converts `RGB2BGR` — saving low-confidence boxes as **BLUE** while line 141 prints `"Red boxes: confidence < 0.45"`.
- **L10. `docs/asthma_specification.md` ("Implementation Contract") contradicts `training/generate_dataset.py`.** Spec states latent shifts `+0.18 / +0.42 / +0.75`, nut shifts `0.08 / 0.16 / 0.28`, cross-reactivity boosts `+0.06 / +0.12 / +0.20`, and sex multipliers `1.12x / 1.15x`. Actual `generate_dataset.py` uses `0.07 / 0.16 / 0.32`, `0.035 / 0.07 / 0.12`, `0.05 / 0.10 / 0.18`, and `1.08 / 0.92`.
- **L11. Dead code & deprecated call.** `allergen_kb.CLUSTERS` (`src/allergen_kb.py:275-286`) is never referenced anywhere in the repository (and omits 79 of 143 allergens); `tools/build_multilingual_glossary.py:1024` calls deprecated `datetime.utcnow()`.

---

## Appendix — verification evidence summary

| Check | Measured result |
|-------|----------------|
| Raw CSV `"None"` parsing (`allergy_raw_50k.csv`) | `6,805` literal `"None"` (86.2% of all `NaN` asthma), `978` true empty (12.4%), `114` legacy yes (1.4%); `P(sev=3\|NaN)=0.2747` vs `P(sev=3\|0)=0.2720` vs overall `0.2992`; prevalence inflated 30.4% → 35.0% |
| `app.py` noise & `COULD_NOT_VERIFY` gates | `"%%#$@ *&^ ~~~"` → `script="unknown"`, `detected_iso="unknown"` → `is_foreign=False` → green safe verdict; `safe_verdict_allowed=False` + unrelated `found` → green `"None of your allergens found"` |
| Photo extractor multi-component / Thai / Japanese / abbrev | 4/4 multi-component labels drop first list; Thai `ไม่มีนม` → `ไม่. มีนม`; Japanese `を含む` splits backwards; `e.g.` / `U.S.` dumps allergens as direct |
| Glossary self-negation & mis-mappings | 16/16 self-negating allergen terms (`ননীমুক্ত দুধ`, `Обезжиренное молоко`, `sementes de sésamo`, `amendoim sem casca`, gluten-free oats); 14 non-cow milks→`cow_milk`; `lobster`→`shrimp`; Bengali `রাই`→`rye` |
| `model._decide` vs `train_model.decide` | `proba=[0.29, 0.31, 0.40]`, `t=0.435` → `train_model`: Level 2; `model.py`: Level 3 + `severe_flag=False` |
| Additive self-match & multi-item negation & false words | 11 self-match failures (`E160b(i)`, `INS 440(i)`, `E440(I)`); 7/7 multi-item negations leak; `"Equal parts..."` → `aspartame`, `"PES"` → `carrageenan` |
| Spelling vocab & hyphenation & split-pair | 326 double-plurals (`peanutses`, `eggses`, `shrimpses`; 116 train + 31 held-out); 0 hyphenated words in SymSpell; `check_split_pair` joins `be+ef`, `to+fu`, `a+nise`, `on+ion`, `so+le` |
| English KB / parser | 35 broken synonyms (`half and half`→`{}`); `whelk`→`whelk` vs `whelks`→`snail`; `surimi`→`chicken_egg`; 16 missed `-es` plurals; `;`/`-` trace swallows `Ingredients:`; vegan/non-dairy & multi-word `X-free` fire `direct/high` |
| Generator person consistency | 426 infants with 2–4 different ages; 5,778 people with mixed `NaN`/present asthma across own rows |
| Translator cascade & food fetcher | `kenari` → `"english english walnut"`; `waffle fries`→Waffle, `pancake syrup`→Pancake, `vegan lasagna`→beef+3 cheeses; `query_themealdb("   ")` → `IndexError` |
| Tooling & docs | `scan_diagnose.py` draws `(0,0,220)` on RGB canvas → BLUE; `tune_easyocr.py` outputs `extra_zoom`/`variant`; `asthma_specification.md` shifts 2× off `generate_dataset.py` |
