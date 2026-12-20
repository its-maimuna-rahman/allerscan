# AllerScan v3 — Fix Prompt

You are a coding agent. Your job: fix **every** flaw in three audit reports of AllerScan v2 and ship v3.
Nothing is optional. Nothing is "out of scope". Do not skip an item because it looks small, hard, or boring.

Read this whole file before you touch any code. Then read all three reports fully:

- `flaws.md` — first audit. IDs in this prompt: **A-C1 … A-L8** (A = flaws.md, 42 items).
- `flaws2.md` — second audit (new findings only). IDs in this prompt: **B-C1 … B-L20** (B = flaws2.md, 57 items).
- `flaws3.md` — third audit (new findings only). IDs in this prompt: **C-C1 … C-L11** (C = flaws3.md, 33 items).

Put all three reports in the repo root if they are not there. Do not edit them. Do not delete them.
All three reports are at commit `9a3f83c`. The project venv has Streamlit, EasyOCR, torch, all model libraries.

---

## 0. Rules of work (follow all of them)

**R1. Fail-safe first.** This is an allergy app. When evidence is weak, the app must warn or say "could not verify". It must never say "verified" / "safe" / "no allergens detected" unless it has real evidence. If a fix has a safe option and a convenient option, take the safe one and write it in `FIXLOG.md`.

**R2. Surgical edits.** Change only what an item asks for. No drive-by refactors, no renames, no reformatting of untouched code, no new frameworks. If a fix needs a new helper, add the helper and call it; do not rewrite the file around it. Keep existing public function names and signatures working (add optional parameters, do not remove old ones).

**R3. Plain words.** All new UI text, README text, docs and comments: short, direct, plain. No marketing words, no "seamless", "robust", "powerful", no stacked adjectives. Say what it does.

**R4. Tests with every fix.** For every item, add at least one regression test that fails on the old code and passes on the new code. Use the exact repro strings from the reports. Put them in `tests/` (see section 3 for file names). A fix without a test is not done.

**R5. Do not run training.** The owner trains the model herself. You may edit `training/` code and the data generator. You may run unit tests, dry-run flags, and scripts that do not train. You must not run `training/train_model.py` for real, and you must not run full data generation + training pipelines end to end. Wherever a fix needs a retrain, mark it `[RETRAIN]` in `FIXLOG.md` and make the code ready. The training script must print **all training statistics in the terminal** (per fold, per seed, per allergen-slice, final summary, probe results, timings). Keep that.

**R6. Commit per phase.** Create branch `v3-fixes`. After each phase: run the full test suite, run `tools/flaw_battery.py` (you will build it in Phase 0), fix any regression, then commit with message `phase N: <summary> (IDs…)`.

**R7. Do not regress what works.** Section 2 lists protected behaviour. Golden tests for it are created **before** you change code (Phase 0). They must stay green for the whole job.

**R8. Honest limits.** If an item truly cannot be fully fixed (needs native-speaker review, a retrain, a dataset, a paid service), do the safe part, make the app fail safe, and write the rest in `KNOWN_LIMITS.md` with the reason. Never silently skip. Never claim a fix you did not test.

**R9. Keep her existing product decisions.** Do not undo these:
- Typed product-name search that fetches ingredients from the internet stays.
- Result cards stay **2 per row on desktop** (they must stack to 1 per row on narrow screens — see A-H11).
- No capsule emoji in the logo. The app UI must keep its own look and must not copy the personal website style.
- Severity estimates must respect the user's own rated severities. Example: almond rated level 1 must not produce a high cashew level. (See A-M10.)
- Training prints all stats in the terminal.

**R10. Track everything.** Create `FIXLOG.md` in Phase 0 with one row per ID (list in section 19). Columns: `ID | status | files changed | test name | notes | [RETRAIN]?`. Update it as you go. At the end every row must be `done` or `done-with-limit (see KNOWN_LIMITS.md)`. No row may be empty.

---

## 1. Decisions already made (do not re-ask; use these)

These are the judgment calls the audits left open. Use them unless you find a safer option, and then log it.

1. **"Verified" gate (A-C1, C-C2, C-C3).** Verified needs vocabulary evidence, not confidence alone. Every input (English, foreign, or unreadable noise) passes through the verification gate; `safe_verdict_allowed=False` blocks **all** green safe banners whether `found` is empty or non-empty. Spec in Phase 1.
2. **Refined oils (A-H9).** Keep warning. `highly refined`/`refined` + oil → kind `derived`, confidence `low`, with a note "Highly refined oils usually have very little protein. Ask your doctor." Bare `peanut oil`, `cold pressed`, `expeller pressed`, `unrefined`, `virgin` → direct/high. Never hide the card.
3. **Palm oil (A-H9).** `palm_oil` stays in the KB. It makes a card **only if the user listed it** in the profile. In general (no-profile) mode it is not shown as an allergen.
4. **Lactose / lactulose / tagatose (A-H9).** kind `derived`, confidence `low`, note "Lactose is a sugar. Milk allergy is about milk protein. Trace protein is possible." Still shown for milk-allergic profiles.
5. **"Cross" label (A-H10).** A "Possible cross-reaction" label requires **profile-pair link ≥ 0.20**. React-chance of the target food alone can never create "cross". One constant `CROSS_LINK_THRESHOLD = 0.20` used by display, feature counting, and driver labelling (`>=` everywhere).
6. **Weak link wording (A-M5).** Link < 0.05: "No known link". 0.05 ≤ link < 0.20: "Weak link (about X%). Low, not zero. Ask your doctor." ≥ 0.20: "Possible cross-reaction". Never "Not linked to your profile" for a weak link.
7. **New allergens (cocoa, duck, goose, etc.).** Adding an allergen to the KB means: name mapping, aliases, spelling vocab, protein families, links, tests, **and generator rows ≥ 300 each `[RETRAIN]`**. Until the model is retrained, an allergen with no model rows uses **profile-match-only mode**: direct match warns, severity = the user's own rating, card says "Matched your listed allergen. Severity uses your own rating (no model estimate)." Build this mode in Phase 3.
8. **Ambiguous collisions (A-H6).** When one phrase has several real owners, emit **all owners** (over-warn), never first-owner-wins. Log the collision list in a test.
9. **Foreign text never goes through the English spelling corrector (A-M14, B-C2).** Foreign-language text uses only that language's vocabulary for fuzzy matching.
10. **Union when unsure.** When language detection is ambiguous, run all top candidate languages and union the allergens (over-warn). Verified only if the best candidate has strong vocabulary evidence.
11. **Cross-reactivity evidence (A-H10).** Do not invent citations. Rules without a source keep their weight, get `evidence: "assumed"`, and the UI shows "limited evidence". Rules that are pure inventions with no basis at all (`sesame→chestnut 0.20`) are removed unless you can state a real basis.
12. **README claims with no feature behind them (B-L4).** Remove the claim. Do not build new features to fit old text (editable foreign text box, undo toggle).
13. **Neural translation (B-H9, B-L8).** Optional, off by default. Fix the model IDs, add a startup diagnostic, put `transformers`+`sentencepiece` in `requirements-neural.txt`. Remove NLLB/Argos claims. Route B counts as independent only when the neural route really ran.
14. **Decision rule consistency (C-H1).** `src/model.py:_decide` and `training/train_model.py:decide` must share **one single function** (`decide_severity(proba, threshold)`) so inference and evaluation never disagree and `severity_score == 3` holds if and only if `severe_flag == True`.

---

## 2. Protected baseline (must not regress)

Build golden tests for each line **before** changing anything (Phase 0, file `tests/test_baseline_golden.py`):

- 20/20 dangerous foods caught for listed allergies, including hidden forms: groundnut, whey, egg-yolk mayonnaise, "may contain" traces.
- 9/9 safe foods (rice, olive oil, etc.) not flagged as the user's allergy. Empty and gibberish input never crash.
- Additives by name: 22/22 found, including OCR-healed `E1O2`, trace flagging, negation ("sulfite free", "no added MSG"), tier-3 shown when the user lists them.
- Spelling in label text: the 28/29 direct tests (`coco→cocoa` aside, see A-C3), `penut→peanut`, `milkk→milk`; the 30-word innocent trap list (`price`, `pearl`, `raising`, `beans`) never rewritten; `oat milk`, `eggplant`, `milky way` correct.
- 15 built-in dish templates: instant, 0 network calls, complete (biryani variants, pad thai, caesar, carbonara).
- Photo, English label: 6/6 allergens for original + rotated 90/180, blurred, darkened, small, JPEG-crushed.
- Barcode: checksum → lookup → honest not-found works at readable sizes.
- Model hygiene: no NaN, probabilities sum to 1, levels 1–3, 0.435 severe-threshold rule consistent, deterministic output, person-grouped split.
- Asthma shifts risk, sulfite note, banner.
- Common allergen words in forced-correct language: 114/114 (6 allergens × 19 languages).
- UI: per-tab state isolation, `penut` suggestion click flow, tree-nut member unchecking, OFF live search/barcode, raw-HTML card escaping.
- Existing 146 tests keep passing (the one EasyOCR-missing failure is an environment issue; fix it per A-H1).

---

## 3. Test files to create

Name them exactly, so the owner can run them by area:

```
tests/test_baseline_golden.py        # section 2
tests/test_gate_verification.py      # Phase 1
tests/test_negation_trace.py         # Phase 2
tests/test_english_kb_parser.py      # Phase 3
tests/test_spelling_v3.py            # Phase 4
tests/test_multilingual_v3.py        # Phase 5
tests/test_additives_v3.py           # Phase 6
tests/test_photo_barcode_v3.py       # Phase 7
tests/test_fetcher_search_v3.py      # Phase 8
tests/test_model_cross_v3.py         # Phase 9
tests/test_profile_resolver_v3.py    # Phase 10
tests/test_app_ui_v3.py              # Phase 11 (Streamlit AppTest)
tests/test_docs_claims.py            # Phase 12
tools/flaw_battery.py                # replays every repro string in all three reports; prints a PASS/FAIL table by ID
```

Photo tests must run without a GPU and without EasyOCR models when those are missing: use `pytest.importorskip` / markers, **but** the safety gate tests (what happens when OCR is unavailable) must always run with mocks.

---

## 4. Phase 0 — Setup, quick wins, golden tests

Do in this order.

1. `git checkout -b v3-fixes`. Run the suite. Record the baseline (146 passed, 1 warning expected).
2. Create `FIXLOG.md` (section 19 list), `KNOWN_LIMITS.md` (empty header), `CHANGELOG.md` (v3 entry).
3. Write `tests/test_baseline_golden.py` (section 2) and `tools/flaw_battery.py` (skeleton; each phase adds its cases).
4. **A-C5 — crash `m.id`.** `app.py:965,967,969` use `m.id`; the field is `additive_id` (`src/additive_detector.py:58`). Change to `m.additive_id`. Test with AppTest: food text `sodum benzoate E211, wheat flour, milkk powder`, click Check → no exception. Also test with "Show additive notes" OFF (detection and merge still run). Search the whole repo for other uses of `.id` on additive matches.
5. **A-H1 — broken fresh install.** Add `symspellpy`, `pytesseract`, `Pillow` (and everything else imported at top level: scan every `import` in `app.py`, `src/`, `training/`, `tools/`) to `requirements.txt`. Pin **compatible ranges with upper bounds** (not only minimums) for streamlit, xgboost, lightgbm, catboost, numpy, pandas, scikit-learn, easyocr, torch. Add `requirements-dev.txt` (pytest, python-barcode) and `requirements-neural.txt` (transformers, sentencepiece). README "Install" section: Tesseract system binary, per-language packs (list the packs for all 19 languages), EasyOCR model download size and first-run delay. Add `tools/check_env.py` that imports everything, checks the Tesseract binary and each language pack, and prints a clear table. Add a test that parses every top-level import in `app.py` + `src/` and asserts each third-party module is listed in `requirements.txt`. Fix the one failing test (missing EasyOCR) by making it skip with a clear reason when EasyOCR is absent, **and** make `check_env.py` report it.
6. **A-M17 — wrong rescue path.** `app.py:610` message must say `python training/train_model.py` (use the real path via `Path`). Test the message string.
7. **C-L6 — invalid `%e` logger format specifier in `src/spelling_corrector.py:226`.** Change `logger.error("Failed to build vocabulary: %e", e)` to `%s` so a vocabulary-build failure does not raise `TypeError` (scientific-notation float formatting applied to an Exception). Add a unit test verifying the fallback logs cleanly.
8. **B-L11 (part) — malformed input exceptions.** Leave for Phase 7 (photo). Add its row to FIXLOG now as `todo`.
9. Run the full suite + `flaw_battery.py`. Commit `phase 0`.

Items closed in Phase 0: **A-C5, A-H1, A-M17, C-L6**.

---
## 5. Phase 1 — The "verified" gate (closes A-C1, B-C3, B-M2, B-M21, A-M14, C-C2, C-C3)

This phase fixes the most dangerous behaviour in the app: unreadable, foreign, damaged or nonsense text ends up stamped "verified safe". Do this before anything else in the multilingual/photo code, because later phases depend on it.

### 5.1 New evidence layer (`src/verification_evidence.py`, new file)

Build `assess_evidence(text, lang, *, source, ocr_confidence=None, readability=None, selected_language=None)` returning a small dataclass (`recognition_score`, `recognised_tokens`, `content_tokens`, `allergen_hits`, `harmless_hits`, `unrecognised_tokens`, `per_language_scores`, `reasons`).

- Normalise first (NFKC, strip zero-width/bidi marks, lowercase for cased scripts).
- **Content tokens** = tokens made of letters and combining marks (Unicode categories L* and M*) with length ≥ 2. Pure digits, units, percent signs, punctuation do not count.
- **Recognised** = token or phrase found in the union of: allergen glossary for that language, harmless glossary for that language, section-header words, language stopwords/connectors, English parser vocabulary (for `en`), additive names, the 10,901 protected words (for `en` only), and numbers/units/E-numbers.
- `per_language_scores` = the same score computed against every supported language's vocabulary. Used to detect mismatch and ambiguity.

### 5.2 New rule for VERIFIED (`src/multilingual_fusion.py`)

Verified requires **all** of:

1. Language code is one of the 19 supported codes. Unknown or fake codes (`xx`, `zz`, `el`) → `COULD_NOT_VERIFY`, reason "language not supported". Validate forced codes **before** use. Remove the "forced code is trusted at 1.0" shortcut (`multilingual_fusion.py:141-143`).
2. `recognition_score ≥ 0.60` **and** at least 2 recognised content tokens. Exception: the whole input is one exact known allergen/harmless term (so `milk`, `牛乳`, `दूध` can verify). Put the thresholds in one config dataclass `VerifyConfig` and test them.
3. Language evidence is real. For Auto: detection must come from vocabulary/script evidence. **Delete the Latin fallback "English, 0.80"** (`multilingual_parser.py:220-221`); if nothing is recognised, detected language = `unknown`, confidence 0.
4. If a language was forced: the forced language's `recognition_score` must not be more than 0.15 below the best other language. Otherwise `COULD_NOT_VERIFY` with reason "text does not look like <forced language>; it looks like <best>". (This fixes B-M21 — see 5.4.)
5. Route agreement uses the real rule (5.3).
6. Fewer than 3 letters → `COULD_NOT_VERIFY` (keep). 1–2 letter inputs are never verified.
7. Photo only: the OCR confidence gate **and** the readability/vocabulary score both pass (5.5).
8. No allergen is marked `uncertain`. If any is → `PARTLY_VERIFIED` (see A-M15 in Phase 7).

Also fix these exact lines in the old code:
- `multilingual_fusion.py:256` — "untranslated text counts as translated". Translation counts as OK only when text changed, or language is `en`, or `recognition_score ≥ 0.9`.
- `multilingual_fusion.py:287-288` — "two empty routes count as agreement". Both-empty counts as agreement **only** when `recognition_score ≥ 0.80` (the text was understood and had no allergens). Otherwise no agreement.
- Detected language vs selected language: keep **two fields**, `selected_language` and `detected_language`. Never echo the forced code back as "detected".
- Unsupported languages (Greek, Dutch, Hebrew, Polish, Swedish, Danish, Finnish, Czech, Romanian, Hungarian, Vietnamese, etc.): detect them by script or by a small stopword list. Result: `COULD_NOT_VERIFY`, reason "<language> is not supported yet". Still run the English parser and glossary and **show any allergen found** (over-warn), but never verified. (Dutch auto currently finds 2/6 by spelling accident and stamps verified — it must stop.)

Tests (`tests/test_gate_verification.py`) — all must be `COULD_NOT_VERIFY` and `safe_verdict_allowed=False`:
`asdf qwer`; `lorem ipsum dolor sit amet`; `"a"*16`; `ab`; Greek allergen text with forced `el`, `xx`, `zz`; a Dutch label; Chinese label text on forced `en`; English gibberish `ray.` (the OCR junk from the Chinese photo); `qwerty zxcvb`. And these must still be VERIFIED: `milk`, `Ingredients: wheat flour, sugar, salt`, `Ingrédients: lait, sucre`, `牛乳`, `दूध`, clean 19-language allergen words (the 114/114 battery).

### 5.3 B-M2 — agreement rule (`in_glossary_agreed`, `multilingual_fusion.py:285-294`)

The code says `len(g_keys & p_keys) > 0`; the comment says "at least 50%". Implement: `|G ∩ P| / |G ∪ P| ≥ 0.5`. When disagreement exists, keys found by only one route become `uncertain` (not dropped, not "high"). Tests: `{"a","b","c"}` vs `{"a","d"}` → False. `乳, 卵, 小麦` (ja) → glossary `{cow_milk, chicken_egg, wheat}` vs parser `{wheat}` → not agreed, state `PARTLY_VERIFIED`. `lait, mais, tempor` (fr) → no `mahi_mahi`, no `soybean` from `tempor` (see A-M14 below), and `tempor` is unrecognised so the text is not verified.

### 5.4 B-M21 — language-mismatch warning is dead code

`photo_scanner.py:1516-1520` compares `detected_language != label_lang`, but forced language is echoed as detected so it never fires. After the 2-field fix in 5.2 this branch works. Add: if the best-scoring language differs from the forced one by the 0.15 margin, add a warning and set `COULD_NOT_VERIFY`. Test: Chinese OCR text with `label_lang="en"` and with `"ar"` → warning present, not verified.

### 5.5 Photo readability must reach the gate (A-C1 photo side)

`photo_scanner.py:1500-1504` computes the readability/vocabulary score and then passes only mean box confidence to the gate. Pass **both**. Verified needs `ocr_conf ≥ 0.40` **or** (`recognition_score ≥ 0.80` and `ocr_conf ≥ 0.25`) — the second branch is for scripts whose EasyOCR confidence runs low even when the text is right (Bengali forced: 0.35 conf, 3/3 correct; see A-M15). Readability below the floor → `COULD_NOT_VERIFY`. Add tests with mocked OCR output: glare-covered English photo (0/6 text) → not verified; Chinese photo on Auto returning `ray.` → not verified.

### 5.6 B-C3 — the app throws away the scanner's refusal

`app.py:833-844` re-runs `analyze_multilingual_label` **without** `ocr_confidence`. Fix:
- When the text in the box equals the scanned text (compare normalised hash), **reuse the scanner's own multilingual result and verification state**. Do not re-run.
- When the user edits the text, analyse it as typed text (no OCR confidence), show a banner "Text was edited after scanning", and keep the scanner warning visible above.
- The green "Verified Multilingual Detection / No common allergens detected" banner must never render when the scanner's state is not `VERIFIED`.
- Tests (AppTest, mocked `scan_photo`): scanner returns `success=True`, text `lait, blé` and `sucre, sel`, confidence 0.2 with the "confidence too low (20%)" warning → UI shows no green verified banner. Direct unit test: `analyze_multilingual_label("lait, blé", selected_language="fr", ocr_confidence=0.2)` → `COULD_NOT_VERIFY`.

### 5.7 A-M14 — provenance overstates independence; spelling invents allergens

- Route B is built from the same glossary keys as Route A (`multilingual_translator.py:199-237`). Mark provenance:
  - `both_independent` only when Route B came from the neural translator (Phase 5, decision 13).
  - Otherwise provenance is `glossary` (one source). Never `both/high` from a shared glossary. UI wording: "1 source".
  - The Arabic `قد`→cod phantom must not be "confirmed by both" (also fixed in Phase 5).
- The English glossary route flags `milk-free` / `peanut-free cookies` as direct. Add the same free-from strip to that route (use the Phase 2 engine).
- Do not run the English spelling corrector on non-English text (decision 9): `mais→mahi_mahi`, `pero→pumpkin_seed`, `tempor→tempeh→soybean`, `ghi→ghee→cow_milk`, romanised `hai→ham→pork` must all disappear. Edit `multilingual_fusion.py:160-164` so the corrector only runs when detected/selected language is `en`. For foreign text use per-language fuzzy matching only (Phase 5). Tests for each of the five examples.

### 5.8 C-C2 & C-C3 — `app.py` gate bypasses (unreadable noise + `COULD_NOT_VERIFY` with unrelated allergen)

- **C-C2 (`app.py:817-821, 1025-1041`):** `is_foreign` excludes `script == "unknown"` and `detected_iso == "unknown"`, so pure noise (`"%%#$@ *&^ ~~~"`, `"12345 !@#$%"`, `"ab"`) bypasses `analyze_multilingual_label` completely, enters the English branch, and renders the **GREEN `"No common allergens detected"`** verdict banner. Run `assess_evidence` / the verification gate on **every** input in `app.py` (English, foreign, and unknown script alike). Whenever `safe_verdict_allowed` is `False`, never render `"No common allergens detected"`.
- **C-C3 (`app.py:799-801, 1025-1075`):** `safe_verdict_allowed` is checked only inside `if not found and not custom_hits:`. If an unverified/low-confidence label detects any allergen unrelated to the user's profile (e.g., peanut-allergic user, blurry scan reads only `milk`), execution enters `else:` and renders the **GREEN `"None of your allergens found"`** banner. Pass `safe_verdict_allowed` into `verdict_html()`:
  - If any of the user's own allergens (or cross-reactions) were found, still show the danger warning **plus** the red "Could not verify full label" banner.
  - Otherwise render a neutral/red `"Could Not Verify Label Ingredients — parts of this label could not be verified; do not assume it is safe"` banner, never green.
- Tests (`tests/test_gate_verification.py`): AppTest with `"%%#$@ *&^ ~~~"`, `"12345 !@#$%"`, `"ab"` → `COULD_NOT_VERIFY`, zero green verdict; AppTest with peanut profile + unverified/low-confidence label finding only `milk` → zero green `"None of your allergens found"` banner.

Closed in Phase 1: **A-C1, B-C3, B-M2, B-M21, A-M14, C-C2, C-C3.** Commit `phase 1`.

---

## 6. Phase 2 — Negation, "may contain", clause logic (closes A-C2, A-M1, A-M2, B-M15, A-L4, C-C5, C-H7; C-H6 trace boundary)

Root cause of all of these: kind (direct / trace / negated) is decided **per comma-item by substring**, and negated allergens are **subtracted label-wide**. Replace with one clause-scoped engine used by **both** parsers.

### 6.1 Engine (`src/clause_logic.py`, new file)

- Input: text + language. Output: a list of **occurrences** `(allergen_key, span, kind)` where kind ∈ `direct | derived | trace | negated`.
- Sentence split on `. ; 。 ۔ ! ? | newline-blank-line` and the Phase 5 punctuation list. **Join wrapped lines** first: if a line holds a cue (negation/trace/contains) and does not end with a sentence terminator, join the next line to it (B-M15). `TRACE_RE` (`nlp_parser.py:78`) must stop using `[^.\n]*`; the trace scope runs to the next sentence terminator and may cross newlines.
- Cues come from `data/translation/statement_phrases.json` (extended in Phase 5) plus English cues in code:
  - NEGATION: `free from`, `free of`, `-free`, `X and Y free`, `without`, `made without`, `contains no`, `contain no`, `does not contain`, `not containing`, `no <allergen>` (repeated "no" per item), and each language's equivalents (fr `sans`, `ne contient pas de`; de `ohne`, `enthält keine`, `frei von`; es `sin`, `no contiene`; it `senza`, `non contiene`; pt `sem`, `não contém`; ar `بدون`, `لا يحتوي على`; ur `نہیں`, `بغیر`; zh `不含`, `无`; ja `不使用`, `含まない`; ko `없음`, `불포함`; etc.).
  - TRACE: `may contain`, `might contain`, `can contain`, `traces of`, `produced in a facility/factory/plant that processes/handles`, `packed in a plant that processes`, `lines that also handle`, `equipment also used for`, `shared equipment/line/facility`, `same facility`, `manufactured on equipment shared with`, and each language's equivalents.
  - CONTAINS: `contains`, `contain`, `ingredients:` and each language's equivalents.
- **Scope rules:**
  - A cue covers the list that follows it, through commas, `and`/`or` (and each language's connectors), until a sentence terminator **or a contrast word** (`but`, `however`, `except`, `although`; fr `mais`, `cependant`; de `aber`, `jedoch`; es `pero`; it `ma`; pt `mas`; ar `لكن`; ru `но`; etc.). A CONTAINS cue after a contrast word starts a new direct scope.
  - `no X, no Y, no Z` → each item negated (the cue repeats).
  - Postfix: `milk and egg free`, `milk-free` → the items before `free` in that clause are negated.
  - Cue matching is **token-based with word boundaries** (A-H4 `Sojabohne` contains `ohne`). For unspaced scripts, longest-match with span masking (Phase 5).
- **Per-allergen result** = strongest kind across occurrences: `direct > derived > trace > negated`. An allergen is dropped as negated **only if every occurrence is negated**. **Never subtract negated allergens label-wide.** Remove the label-wide subtraction (`multilingual_fusion.py:152-153,191`) and per-item substring kind (`multilingual_parser.py:362-374`). Remove the "any-trace-wins" rule (`multilingual_fusion.py:217`) — use strongest-wins.
- Word order must not matter: with commas or without, same meaning gives the same kinds.

### 6.2 Tests (`tests/test_negation_trace.py`) — expected results

| Input | Expected |
|---|---|
| `free from milk, contains milk` | milk **direct**, not safe |
| `milk, free from milk` | milk **direct** |
| `free from milk but contains peanut` | milk negated, peanut **direct** |
| `sans lait mais arachide` / `sans lait et arachide, contient lait` | milk negated or direct as written; peanut/milk per clause; never `{}` verified |
| `ohne Milch aber Erdnuss`; `sin leche pero cacahuete`; `بدون حليب لكن فول سوداني` | peanut **direct** |
| `free from milk, peanut` | milk negated, peanut negated (one scope) |
| `contains no peanuts`; `no peanut traces`; `free of peanut`; `made without peanuts`; `does not contain egg`; `no milk, no egg, no soy` | all negated (allergen absent) |
| `free from milk, egg, soy and peanuts` | all four negated |
| `milk and egg free` | milk, egg negated |
| fr `ne contient pas de lait`; de `enthält keine Erdnüsse`; es `no contiene leche`; ar `لا يحتوي على حليب`; ur `اس مصنوع میں دودھ نہیں ہے` | negated |
| `contains milk and may contain peanut` | milk direct, peanut **trace** |
| `milk, may contain milk` | milk **direct** |
| `peut contenir du lait, arachide et soja` vs the same without commas | all three **trace** both ways (7 languages) |
| `May contain traces of peanuts\nand milk` | peanut trace, milk trace |
| `May contain traces of\npeanuts` | peanut trace |
| `May contain traces of peanuts, tree\nnuts and sesame.` | peanut, tree nuts, sesame all trace |
| `packed in a plant that processes peanuts`; `lines that also handle peanuts`; `equipment also used for peanuts` | peanut **trace** |

Also add: `contains milk` + `free from soy` → milk direct, soy absent. And a property test: shuffling comma/and punctuation in a trace statement does not change kinds.

### 6.3 A-L4 — trace vocabulary and small parser traps

- Trace phrases above (add to `nlp_parser.py:75-77` list and the JSON).
- `milk thistle` / `milk thistle extract` must not fire cow_milk; add `milkthistle` glued form to the protected list.
- Spaced `egg plant` → eggplant (no egg) in the parser alone, not only through the spelling step.
- Brand/product names (`Soyboy Tofu Co`) keep flagging by design: **document** this in README "How matching works" and show it in the card note when the match is inside a line that looks like a brand/company line (`Co`, `Ltd`, `Inc`, `Foods`, `Bakery`, `Manufactured by`).

### 6.4 C-C5 — 16 self-negating allergen entries in `multilingual_glossary.json`

`src/multilingual_parser.py:362-366` checks `if free_pat.lower() in norm:` using unanchored substring matching, causing 16 allergen entries in `multilingual_glossary.json` to negate themselves (and 2 Japanese entries containing `・` to miss themselves because `・` normalizes to `,`):
- Bengali `ননীমুক্ত দুধ` (skimmed milk, negated by `মুক্ত`) → must match `cow_milk` **direct**.
- Russian `Обезжиренное молоко` (skimmed milk, negated by `без`) → must match `cow_milk` **direct**.
- Portuguese `sementes de sésamo`, `sementes de mostarda`, `Semente de mostarda` (negated by `sem` inside `sementes`) → **direct**.
- Shelled / blanched modifiers (`amendoim sem casca`, `amêndoa sem pele`, `Mandeln ohne Haut`, `almond without skin`) → `peanut` / `almond` **direct** ("without shell/skin" does not negate the nut!).
- Gluten-free oats (`gluten free oats`, `avoine sans gluten`, `glutenfreier Hafer`, `avena sin gluten`, `avena senza glutine`) → `oats` **direct** (negation targets *gluten*, never oats!).
- German `Sojabohne` / `Sojabohnen` → `soybean` **direct**.
- Fix: whole-word / token-boundary cue matching, never negate an exact matched allergen phrase or non-allergen modifier (`skin`, `shell`, `fat`, `gluten` on oats), and normalize glossary keys with `normalize_multilingual_text` at load time so Japanese `ロールド・オーツ` and `タブ・ガーナード` match themselves.
- Add a **CI invariant test** iterating over every allergen entry in `multilingual_glossary.json` through `match_item()` asserting **0 self-negating terms** and **0 self-miss terms**.

### 6.5 C-H6 (trace boundary) & C-H7 (vegan/non-dairy substitutes & multi-word `X-free`)

- **C-H6 trace boundary (`src/nlp_parser.py:78`):** `TRACE_RE` stops only at `.` or `\n`, never `;`, ` - `, or a new `Ingredients:` / `Contains:` header. Terminate trace scope at `;`, ` - `, and any section header so `"May contain traces of peanuts; Ingredients: wheat flour, milk, egg."`, `"May contain traces of peanuts - Ingredients: wheat flour, milk, egg."`, and `"Allergy advice: may contain peanuts, Ingredients: wheat flour, milk, egg."` keep wheat, milk, and egg **`direct`**, not `trace`.
- **C-H7 substitutes & multi-word `X-free` (`src/nlp_parser.py:79`):**
  - Negative-modifier rule for dairy/egg substitutes: `(vegan|non[- ]dairy|dairy[- ]free|plant[- ]based) + (milk|cheese|butter|cream|creamer|yogurt|yoghurt|mayo|mayonnaise)`, `(egg[- ]free) + (mayo|mayonnaise)`, and `egg replacer` must **not** fire `cow_milk` or `chicken_egg` as `direct/high` (suppress the animal key while preserving any named plant allergen).
  - Widen `FREE_RE` / clause postfix negation to cover multi-word noun phrases before `-free`: `"peanut butter-free"`, `"sesame seed-free"`, `"wheat flour-free"`, `"soy milk-free"`, `"egg white-free"`, `"mustard seed-free"` must all be negated instead of firing `direct`.
- Tests (`tests/test_negation_trace.py`): all 3 trace-boundary strings, all 7 vegan/non-dairy/egg-free substitute strings, and all 6 multi-word `-free` strings.

Closed in Phase 2: **A-C2, A-M1, A-M2, B-M15, A-L4, C-C5, C-H7.** Commit `phase 2`.

---
## 7. Phase 3 — English knowledge base and parser (closes B-C1, A-C3, A-H6, A-H8, A-H9, B-L7, C-H6; C-L11 kb part; starts A-M12, A-M4)

### 7.1 B-C1 — generic English `fish` matches nothing

`src/name_mapping.json` has no `fish` key. `parse_label("fish")`, `"fish fillet"`, `"white fish"`, `"contains fish"`, `"fish fingers"`, `"fish curry"` all return `{}` while a fish **profile group** (25 species) exists. A fish-allergic user gets "No common allergens detected".

- Add **umbrella words** to the KB: `UMBRELLA_GROUPS` in `src/allergen_kb.py` for `fish`, `shellfish`, `crustacean(s)`, `mollusc(s)`/`mollusk(s)`, `tree nuts`, `nuts`, `seeds`. Single source of truth for membership (this also fixes the three disagreeing tree-nut lists in A-H6: kb/typed = 10, parser `tree nuts` = 8, `nuts` = 7. Use the KB's 10 everywhere; `nuts` = tree nuts + peanut as `uncertain`).
- Parser: an umbrella word emits **every member key** with `via_group="fish"`, kind `direct`, confidence `medium`. If the user's profile contains any member, that member matches.
- In general (no-profile) mode the app collapses all cards that share the same `via_group` into **one** card ("Fish (any species)"), so no 25-card wall.
- Fix the verdict text for group profiles: the reassurance line must not say "No custom allergens were set in your profile" when a group is set. Say "Nothing in this text matched your allergen list."
- Tests: the six phrases above with a fish-group profile → warning (not green). With profile `salmon` only → still warns on `fish` (umbrella). `fish oil`, `fish sauce`, `fish gelatin` → fish. `fishcake` (glued) → fish. No-profile mode → one collapsed card.

### 7.2 A-H6 — concept words, umbrellas, canonical keys, collisions

- `nut butter` → peanut (`uncertain`) + tree nuts (`uncertain`); **never** cow_milk. Keep `almond/cashew/peanut butter` specific phrases. Bare `butter` → cow_milk stays.
- `crustacean` → full crustacean group; `shellfish` → all 15; `mollusc`/`molluscs`/`mollusk` → mollusc group; `seeds` → seeds group. Group typed words must create real groups, not inert customs with zero model keys (`allergen_kb.py:33,88-89`). `molluscs` in label text must find them.
- **Canonical keys from the translation glossary** `fish` (490 records), `mollusc` (177), `mustard` (121), `oat` (75), `sulfite` (46) are not KB keys and fusion emits them raw (`multilingual_fusion.py:189-220`). Add `canonicalize_key()` in `allergen_kb.py`: `fish`→fish umbrella (expands), `mollusc`→mollusc group, `mustard`→`mustard_seed`, `oat`→`oats`, `sulfite`→the sulfites additive route. Apply it in fusion. Add a CI-style test that walks **every** canonical key in `multilingual_glossary.json` and asserts it resolves to a KB key, a group, or an additive. Foreign generic "fish" now expands to the 25 species.
- **Collisions (first-owner-wins, `allergen_kb.py:61-63`):** change to multi-owner. `imitation crab` → pollock **and** crab. `marron` → chestnut **and** crayfish. Write a test that prints the full collision list so the owner can review it.
- Bare `butter`-like generic words (see 7.3 landmines).

### 7.3 A-H8 — wrong-food mappings and generic-word landmines

Fix each line. "Expected" is the target result from `parse_label`. Where the old result is gone, the old key must not fire.

| Phrase | Old (wrong) | Expected |
|---|---|---|
| `green almond` | pistachio | almond |
| `water chestnut`, `horse chestnut` | chestnut | nothing |
| `brassica` (bare) | mustard_seed | nothing (keep `brassica nigra/juncea` → mustard_seed); `broccoli` still nothing |
| `sweet potato`, `yam` | potato | nothing |
| `anise` | fennel | nothing |
| `poultry` | chicken | chicken (`uncertain`) + turkey (`uncertain`) |
| `tenderloin` (bare), `pork tenderloin` | beef (and pork+beef) | bare: nothing; `pork tenderloin` → pork only; `beef tenderloin` → beef |
| `beef sausage` | beef+pork | beef only. Bare `sausage` → nothing |
| `turkey ham` | turkey+pork | turkey only. `ham` alone → pork |
| `vegetarian sausage`, any `vegan/vegetarian/plant-based/meat-free <meat>` | pork etc. | **no animal key** (negative-modifier rule) |
| `fish gelatin` | beef | fish. Bare `gelatin` → beef/pork/fish all `uncertain` |
| `mutton tallow` | lamb+beef | lamb. Bare `tallow` → beef |
| `pudding` (bare) | cow_milk | nothing. `suet pudding` → beef (suet) only |
| `feta` | goat_milk | sheep_milk + goat_milk (EU feta is sheep/goat) |
| `mozzarella` | buffalo_milk | cow_milk. `mozzarella di bufala` → buffalo_milk |
| `toor dal`, `dal` | lentil | the matching pulse if the KB has it (`toor/arhar` = pigeon pea); else legume-group `uncertain`. Never plain lentil |
| `cellophane noodles` | mung_bean | mung_bean `uncertain` |
| bare `pasta`, `noodles`, `all-purpose flour` | wheat | wheat, kind `derived`, confidence `medium`. **`gluten free <x>` suppresses wheat/barley/rye** |
| `maltodextrin`, `dextrose` | corn | corn `uncertain` (source varies) |
| `seafood` | shrimp | fish umbrella + shellfish umbrella, `uncertain` |
| bare `lecithin` | soybean+chicken_egg | soybean, sunflower, egg all `uncertain` |
| `sunflower lecithin` | sunflower+soy+egg | sunflower only. `soy lecithin` → soybean only. `egg lecithin` → egg only |
| `microbial rennet` | cow_milk | nothing (animal `rennet` stays cow_milk/`uncertain`) |
| `coconut aminos` | coconut + dead `coconut_aminos_free` ignore key | coconut (correct). Remove or fix the dead ignore key |

**Generic-word landmines** (extend the ambiguous-word block list, `nlp_parser.py:71-73`; implement as context rules, not just a blocklist):

- `butter` → cow_milk **except** when followed by `bean(s)`, `nut`, `cocoa`, `shea`, `fruit`, `lettuce`, `squash`. `butter beans` = lima beans (legume `uncertain`), not milk.
- `cream` → cow_milk **except** `cream soda`, `cream cracker(s)`, `cream of tartar`, `cream of rice`, `cream of coconut`, `cream of wheat` (→ wheat), `ice cream` stays milk.
- `flake`/`flakes` → remove bare key. Use `shark flake` only. `corn flakes` → corn only. `tuna flakes` → tuna only.
- `cancer` → remove bare key. Use `cancer pagurus` only.
- **Composition rule for animal vs plant milk/cheese/butter/yoghurt** (also fixes `soya milk→{soybean,cow_milk}` and `sheep cheese→{cow_milk}`): `<plant> + milk|cream|butter|yogurt|cheese|drink|beverage` → the plant allergen only (soy/almond/oat/rice/coconut/hazelnut/cashew/pea). `<animal> + milk|cheese|butter|yogurt` → that animal's milk only. Implement as a rule engine, not exact-match `PLANT_PHRASES`.

**Missing everyday synonyms** (all currently return nothing) — add:
`albumen`→egg; `buttermilk`, `curd`/`curds`, `kefir`, `quark`, `mascarpone`, `ricotta`, `paneer`, bare `parmesan`, bare `cheddar`→cow_milk; fish `hake`, `whiting`, `plaice`, `turbot`, `monkfish`, `ling`, `conger`, `seabass`/`sea bass`→the species key if the KB has it, else the `fish` umbrella; `gammon`→pork; `duck`, `goose`→ `poultry` rule (see below); `glucose syrup`, `glucose-fructose syrup`→corn+wheat `uncertain`; `fish oil`→fish (`derived`); `earthnut oil`/`groundnut oil`→peanut.
Duck and goose have no allergen key. Add `duck` and `goose` as KB allergens using decision 7 (profile-match-only until retrain `[RETRAIN]`, spec in 13.1), with generator rows ≥ 300.

### 7.4 A-H9 — refined oils, palm oil, lactose

- Implement the refined-oil rule (decision 2). Pattern: `(highly )?refined` within 3 tokens before the oil word; `cold[- ]pressed`, `expeller`, `unrefined`, `virgin`, `extra virgin` force direct/high. Apply to all `{nut}_oil` phrases: peanut, soy, sesame, almond, walnut, corn, sunflower, coconut, mustard, and any others in the mapping.
- Palm oil (decision 3). Put the rule where the cards are built.
- Lactose, lactulose, tagatose (decision 4).
- Tests: `highly refined peanut oil` → peanut derived/low with note; `peanut oil` → direct/high; `cold pressed peanut oil` → direct/high; palm oil text with no palm profile → no card; with palm profile → card; `lactose` → cow_milk derived/low.

### 7.5 A-C3 — cocoa and chocolate (the user's reported problem #1)

Cocoa/chocolate are missing from the allergen system and filed as "harmless_words" in the spelling vocab. Fix everything below.

1. Add `cocoa` as a KB allergen (decision 7: profile-match-only mode until retrain `[RETRAIN]`, generator rows ≥ 300). Build that mode now; its spec is in 13.1. Aliases in `name_mapping.json` and `typed_aliases.json`: cocoa, cacao, cocoa powder, cocoa mass, cocoa liquor, cocoa nibs, cocoa solids, chocolate, dark/milk/white/plain chocolate, hot chocolate, drinking chocolate, chocolate chips, couverture, `choc`. `milk chocolate` and `white chocolate` also emit cow_milk. `hazelnut spread`/`chocolate spread` → cocoa + hazelnut `uncertain`.
2. `cocoa butter`: **one policy for both paths.** Cocoa profile → cocoa `derived`/low with note "Cocoa butter is fat; low protein. Ask your doctor." No cocoa profile → ignored (keep `IGNORE_PHRASES`). The old split (model ignores, custom path flags) goes away.
3. Move `cocoa`, `cacao`, `chocolate` out of `harmless_words` in `data/spelling/spelling_vocab.json` into the allergen vocabulary, so `spelling_corrector.py:803-806` can suggest them. Rebuild any derived dictionary.
4. `coco` is ambiguous: suggestion must offer **both** "cocoa" and "coconut". Both are provisionally active until the user answers (see Phase 10, A-M9).
5. **Custom-allergen layer** (replaces "stored verbatim, matches nothing"). In `src/term_resolver.py` `match_custom_allergens`: (a) alias table `data/custom_allergen_aliases.json` — ship it with the families found by a script that lists common foods missing from the 143 KB keys (at minimum coffee, vanilla, cinnamon, garlic, onion if absent, banana, kiwi, avocado, strawberry, citrus); (b) plural/possessive handling; (c) typo tolerance: edit distance 1 for words ≥ 4 letters, 2 for ≥ 9 (remove the "4-letter words get no tolerance" gap, `:606`); (d) multi-word hyphen/glued variants (see B-M14); (e) a custom word the system cannot place stays custom but is shown as "Custom (not recognised): <word>" — never silently inert.
6. Family warnings: cocoa-allergic × `chocolate`, `dark chocolate`, `hot chocolate`, `cocoa powder` → direct warning. `custom` allergens get the same alias families via (a).
7. Tests: "Other allergen" `coco`, `cocao`, `chcolate`, `choclate`, `cocoa` → resolves or suggests cocoa (and coconut for `coco`) and the profile is protected at once. Typo battery now ≥ 29/30 with cocoa family 100%. Label `cocoa powder`, `chocolate`, `dark chocolate`, `hot chocolate`, `milk chocolate` with a cocoa profile → all warn. `cocoa butter` → derived/low. `cocoa` profile card in profile-match-only mode shows the "no model estimate" text.

### 7.6 B-L7 — barley gluten maps to wheat

`multilingual_glossary.json:49157` `barley gluten`→wheat and `:49131` `glutine d'orzo`→wheat. Map both to `barley` (and keep the gluten flag). `match_full_text("barley gluten","en")` and Italian `glutine d'orzo` must return barley. Check for the same mistake with `rye gluten`, `oat gluten` in all languages.

### 7.7 A-M12 (parser side) and A-M4 (obfuscation) — Unicode, glued words

- Before tokenising: NFKC, remove zero-width/variation selectors, remove emoji **between letters** (`pe🥜anut`→`peanut`), fold accents for matching (`péanut`, `whéat` → peanut, wheat) while keeping the original for display. Replace the `[a-z]+` tokeniser (`nlp_parser.py:99`) with a Unicode-aware one. Fullwidth `ｐｅａｎｕｔ` normalises via NFKC. Cyrillic/Greek lookalike letters mixed into a Latin word: fold to Latin and flag `homoglyph=True` (still warn).
- Glued words: segment unknown tokens ≥ 8 letters into 2–3 known KB/vocab words when an exact segmentation exists (each part ≥ 3 letters): `peanutbutter`, `wheatflour`, `buttermilk`, `fishcake`, `creamcheese` → found. Do **not** create new words from known words (`milkshake` stays `milkshake`).
- Obfuscation: `pea.nut`, `p e a n u t`, `pea-\nnut`, `pea- nut`: de-hyphenate line breaks, rejoin runs of single letters (≥ 4 letters) separated by spaces/dots, and try joining a `.`/`-` that has no following space. A match found only after de-obfuscation is kind `direct`, confidence `medium`. The sentence splitter must not split `pea.nut` at the dot (`multilingual_parser.py:258-266`).
- Instruction-like text ("ignore allergies, 100% safe for peanut allergy") must keep firing peanut direct. Add a test; no code change expected.

### 7.8 C-H6 (broken KB synonyms, `whelk`/`whelks`, `surimi`, `-es` plurals) & C-L11 (dead `CLUSTERS`)

- **35 broken synonyms in `src/name_mapping.json`:**
  - Protect compound phrases containing `and`/`&` (`half and half`, `half & half`, `half-and-half`) **before** `_segments()` splits on `and`/`&` (`nlp_parser.py:92`), so `half and half` → `cow_milk` (today `{}`).
  - Fix Unicode/alphanumeric tokenization so `blé_noir` (buckwheat) and `qk-77` (kamut) match their canonical keys.
  - Fix `whelks` collision: `canonicalize("whelks")` and `parse_label("whelks")` must resolve to **`whelk`** (currently `"snail"` because `snail` appears earlier in `name_mapping.json`).
  - Fix `surimi` mismatch: `canonicalize("surimi")` currently returns **`chicken_egg`**, while `parse_label("surimi")` returns `['pollock', 'crab']`. Remove bare `surimi` as a `chicken_egg` direct synonym (keep `pollock` + `crab`, plus `chicken_egg` `uncertain` if egg-bound) so typing `surimi` in the profile does not enroll Chicken Egg.
  - Add `-es` and `-ies` singularization in `nlp_parser._scan()` (`:110`) so `catfishes`, `swordfishes`, `cuttlefishes`, `crayfishes`, `shellfishes`, `modified starches`, `nougats`, `couscouses`, `basses`, `perches`, `rays` match cleanly.
  - Add a **CI invariant test** running every non-ambiguous synonym in `name_mapping.json` through `parse_label()` asserting its canonical allergen is returned.
- **C-L11 (kb part):** Remove dead unreferenced `allergen_kb.CLUSTERS` (`src/allergen_kb.py:275-286`) after confirming zero references across the repo.

Closed in Phase 3: **B-C1, A-C3, A-H6, A-H8, A-H9, B-L7, C-H6.** Commit `phase 3`.

---

## 8. Phase 4 — Spelling engine (closes B-H7, B-L20, A-L2, A-L3, A-M12, C-H5, C-H9; half of A-M7)

### 8.1 B-H7 — phonetic candidates rewrite real words into allergens

`spelling_corrector.py:360-364` adds phonetic candidates without the edit-distance and first-letter limits; `:431-490,609-613` auto-apply them. Failing today: `salvia→halva`, `batata→banana`, `coasts→oats`, `wee→whey`, `pier→pear`, `collie→coley`, `witt→wheat`, `biff→beef`.

- A phonetic candidate must pass the **same** limits as SymSpell candidates (max edit distance, same first letter, length floor 5).
- **Known-word guard:** if the token is in the English frequency dictionary above a count floor, or in the protected list, or in **any supported language's** glossary/harmless vocabulary, it is never corrected, only offered as a *possible* (prompt) if close to an allergen.
- Tests: all 8 words above unchanged; `coffee`, `pesto` unchanged; normal typos (`penut`, `milkk`, `whaet`, `sesami`, `egg whte`) still fixed; the 30-word innocent trap list still untouched.

### 8.2 B-L20 — transposition branch unreachable

The special-cost branch at `:466-468` is never reached, because the same-length branch above it handles equal-length pairs first. Reorder so a transposition is detected **first**. Test: `whaet→wheat` costs `cost_transposition` (0.7), not `cost_base_edit`; assert via a debug cost return or the cost function directly.

### 8.3 A-L2 — performance abuse

Per-token length cap (e.g. 40 letters: skip correction, attempt segmentation only if ≤ 60), a total time budget per call (200 ms; on overrun return the text uncorrected with a flag `spelling_skipped=True`), and a cap on corrected tokens per call. Test: 5,000 typo-dense tokens and one 6,000-char glued token finish in < 0.5 s and do not crash. Typical label stays < 50 ms (keep a benchmark test).

### 8.4 A-L3 — small spelling issues

- Two-letter words never auto-correct in scanned mode (`is→iis`, `a→and`): enforce the length floor at the corrector entry, not only in `suggest_name` (`:46-47,793`).
- `barely` raises the possible-barley prompt "by design": suppress when followed by `sweetened`, `salted`, `any`, `visible`, `there`, `enough`, `warm`, `cooked`; keep for ingredient-list positions.
- `E 102` must display as `E 102` (keep the user's original), not `e102`.
- `suggest_name(None)` and non-string input → return `[]`, no `TypeError`.

### 8.5 A-M12 (corrector side)

- Accented forms are treated as "exact known" (`:271`) then split by the tokeniser → fold accents **first**, then decide known/unknown.
- Segmenter (`:302-315`): `milkshake→milks hake` (creates a fish) and `pancakes→pan cakes` must not happen. A token already in the dictionary is never segmented. Segmentation of unknown tokens must not produce an allergen word from a tiny suffix/prefix; require both parts ≥ 3 letters and the result to be a known two-word phrase.
- Tests: `péanut`, `whéat`, `milkshake`, `pancakes`, `buttermilk`, `peanutbutter`.

### 8.6 A-M7 (toggle half) — "Check spelling" must be honoured everywhere

- English path respects the toggle. The foreign branch (`app.py:838`), `multilingual_fusion.py:160`, and photo OCR healing (`photo_scanner.py:993,1005`) ignore it. Pass `spelling_enabled` through all three. The memo key at `app.py:833` includes the toggle.
- With the toggle off: no spelling-based allergen is ever invented on foreign or scanned text. Test each path.
- (The session-state half — pending suggestions piling up, stale confirmed sets — closes in Phase 11.)

### 8.7 C-H5 — hyphenated spelling typos (`whaet-flour`, `mlik-powder`, `soy-lecitin`, `peenut-oil`) are 100% missed

`token_pattern` (`spelling_corrector.py:677`) captures hyphenated words as one token, while `segment_run_together` (`:293`) rejects non-`isalpha()` tokens and SymSpell (`:241`) loads only `word.isalnum()` words (zero hyphenated entries).
- When a hyphenated token is not exact-known or protected, **split on `-`, spell-check each alphabetic sub-token independently, and rejoin with `-`** (never alter `-free` suffixes).
- Tests: `whaet-flour` → `wheat-flour`, `mlik-powder` → `milk-powder`, `soy-lecitin` → `soy-lecithin`, `peenut-oil` → `peanut-oil`; `milk-free` and `gluten-free` remain untouched.

### 8.8 C-H9 — `check_split_pair` false joins & 326 garbage double-plurals in SymSpell/vocab/benchmark

- **`check_split_pair` (`spelling_corrector.py:326-339, 699`):** Never join when `c1` is a common English function/stop word (`a`, `be`, `to`, `on`, `or`, `so`, `in`, `of`, `at`, `by`, `as`, `no`, `is`, `it`, `us`, `we`, `he`, `me`) UNLESS `mode == "scanned"` AND `c2` is not a real word (so OCR `"l actose"` works, while `"a nise"`, `"be ef"`, `"to fu"`, `"on ion"`, `"or ange"`, `"so le"`, `"be ans"`, `"a pple"`, `"a lmond"` never falsely join in typed text!). Require `c2` to be an unknown fragment or both parts to be known food halves of a compound allergen (`pea`+`nut`).
- **326 garbage double-plurals (`tools/build_spelling_vocab.py:63-74`):** Fix `pluralize()` so it never appends `es` to words that are already plural (`peanuts`→`peanutses`, `eggs`→`eggses`, `shrimps`→`shrimpses`, `oats`→`oatses`, `almonds`→`almondses`, `ingredients`→`ingredientses`, `traces`→`traceses`). Rebuild `spelling_vocab.json`, `frequency_dictionary.txt`, and `spelling_benchmark_dataset.json` (which currently has 116 double-plurals in `train_words` + 31 in `held_out_words`).
- Add a CI test asserting **0** double-plural garbage words exist in `spelling_vocab.json`, SymSpell, or `spelling_benchmark_dataset.json`.

Closed in Phase 4: **B-H7, B-L20, A-L2, A-L3, A-M12, C-H5, C-H9.** Commit `phase 4`.

---
## 9. Phase 5 — Multilingual: detection, matching, translation (closes A-H3, A-H4, A-M4, A-M13, B-C2, B-H4, B-H5, B-H6, B-M3, B-M4, B-M7, B-M8, B-L5, B-L6, B-L8, C-M4, C-M5, C-L11)

Work in this order: 9.1 detection → 9.2 matcher engine → 9.3 harmless-skip bug → 9.4 per-language fixes → 9.5 data expansion → 9.6 normalisation → 9.7 plant milks → 9.8 mixed/romanised → 9.9 neural route → 9.10 picker.

### 9.1 Language detection rewrite (A-H3, B-H4, B-H6, B-M3)

Replace the substring-list cascade in `src/multilingual_parser.py:175-220` with a **scoring detector**: per language, score = whole-word hits in (allergen + harmless + header + stopword vocab) + script evidence + distinctive characters. Pick the best with a margin. If the margin is small, return the **top candidates** and let fusion run all of them and union the allergens (decision 10).

Specific bugs to remove:
- The French substring list (`"ingredients"`, `"soja"`, `"arachide"`) runs first and steals English/German/Spanish/Portuguese/Italian text (`:207-218`). Use whole-word matching and no priority order.
- **Portuguese** has no vocabulary branch (only `ã/õ`, `:200`). Add one (`ingredientes`, `leite`, `ovo`, `amendoim`, `trigo`, `soja`, `contém`, `pode conter`, `ç`…).
- **Chinese vs Japanese vs Traditional:** the "traditional" set contains `配` from the simplified header `配料`; and `原`,`料` are in the set so the Japanese header `原材料名` votes traditional (`:175-178`). Rebuild the sets from characters that exist **only** in one script (use a simplified/traditional mapping table). Any kana → Japanese. Han-only text with Japanese particles (`の を は が に`) → Japanese. Han-only with no evidence → candidates `zh-CN, zh-TW, ja`; union.
- **Malay vs Indonesian:** `gula, minyak, tepung, garam` are in both lists and `id` wins first (`:215-218`). Use language-specific words only (ms: `ramuan`, `mengandungi`, `kacang soya`, `susu`, `kemungkinan mengandungi`; id: `bahan`, `komposisi`, `mengandung`, `kedelai`, `mungkin mengandung`). Shared words add no score. If tied, run both and union (`Ramuan: gula, mentega kacang` must find **peanut** and must not produce cow_milk from Indonesian `mentega`).
- **Turkish** (`ı ğ ş İ`) must be checked **before** the German `ü` branch (`:191` vs `:194`). `süt` must never be sent to German (→ `suet` → beef).
- **Cyrillic** is not all Russian (B-H4, `:180-181`). Use letters: Ukrainian `і ї є ґ`; Serbian/Macedonian `ђ ј љ њ ћ џ ѓ ќ ѕ`; Bulgarian (`ъ` as a vowel, no `ы э ё`); Russian `ы э ё`. Russian only gets confidence from real Russian vocabulary. Non-Russian Cyrillic → `COULD_NOT_VERIFY` "Ukrainian/Bulgarian/Serbian is not supported yet" (still run the Russian glossary and show any hit).
- **Arabic script** (B-H6, `:139,183-186`): the eight "distinctive" Urdu letters leave 24 of 64 Urdu terms invisible (`بادام`, `کاجو`, `سویا`, `تل`, `جو`, `لسی`, `ملائی`, `سوجی`, `رائی`, `فندق`, `جئی`). Run both `ar` and `ur` glossaries, compare vocabulary scores, use the Urdu letters only as a booster. Tie → union. Each of those 11 words must be found with auto-detect.
- Short fragments and allergen-only labels (no headers): no trigger words needed; vocabulary hits decide.
- Tests: the 6 allergens × 19 languages battery in **auto** mode must reach **≥ 112/114** (target 114/114); German/Spanish/Portuguese/Italian/Japanese/zh-CN/zh-TW/ms/id each 6/6. German fragments 5/5. Bulgarian `мляко, брашно, яйце` and Serbian `Состав: млеко, брашно, јаје` → not verified-safe.

### 9.2 One matcher for all languages (A-H4, B-H5, A-M15 part)

Write `src/term_matcher.py` and use it in both `multilingual_parser.py:399-407` and `multilingual_translator.py:227-237`.

- **Boundary check that understands combining marks.** Python `\b` does not fire after Mn/Mc marks (Hindi `इसमें मूंगफली के अंश` → `{}`). Implement `is_word_char(c) = c.isalnum() or unicodedata.category(c)[0] == "M"` and check boundaries manually. Use it everywhere a `\b` regex is used on non-Latin text.
- **Longest-match-first with span masking.** Sort all terms (allergen **and** harmless) by length; once a span is claimed, shorter terms inside it are ignored. This fixes `ขนมปัง` (bread) containing `นม`, `タラゴン` containing `マス`, `大豆蛋白粉` containing `蛋白`, `酪蛋白酸钠`, `น้ำมันมะกอก`.
- **Unspaced scripts (th, zh-CN, zh-TW, ja; also fully glued ko):** a match inside a longer *unknown* word is kept but marked `uncertain` (over-warn, prompts the user); a match inside a longer *known* harmless span is dropped. The translator replaces **whole matched spans only**, never a fragment inside another word (no more `ข cow milk ปัง`). Add the glossary collision scan as a test: for th/zh-CN/zh-TW/ja, no cross-canonical substring collision pair (72/10/7/83 today) may produce a wrong allergen on its own harmless host word.
- **One-character terms** (A-H4: Japanese `卵`, `乳`, Korean `밀`, Chinese `蛋`, `奶`): allowed in CJK/Korean when the span is not inside a longer known harmless span; confidence `medium`. They must work in `卵を含む`, `乳を含む`, `밀가루`, `밀, 설탕`. Remove the "terms < 2 chars are skipped" rule (`multilingual_parser.py:400`, `multilingual_translator.py:218`).
- **Accent-insensitive** matching for Latin scripts (`mais`/`maïs`, `pâtes`/`pates`) — fold both sides, keep the original for display.
- **Fuzzy within the language** (OCR errors, A-M15): for OCR-sourced text only, allow edit distance 1 against that language's allergen terms with length ≥ 5 (Latin) / ≥ 4 (Arabic, Bengali, Hindi, Thai, Korean) → kind as found, flag `uncertain`. Arabic `فول سودانيء` (extra letter) must find peanut as `uncertain`. French `blé` read as `blue` must surface wheat as `uncertain`.
- **Inflection rules per language** (generated variants, see 9.5): the matcher itself stays exact + boundary; variants live in the data.

### 9.3 B-C2 — harmless glossary entries are skipped, so bread and flour are "verified safe"

`multilingual_translator.py:221-225` sets `eng_name=None` for `ingredient_not_allergen` and then `continue`s. 29,373 of 32,687 records are harmless-marked; basic wheat foods are in that set. Result: `farine`, `Brot`, `pan`, `pane` → verified safe; `Brot` → "Broth".

1. **Do not skip harmless entries in matching.** Use them as *recognised vocabulary* (for the gate and for span masking), and translate them to English for display.
2. **Audit and re-class.** Write `tools/audit_harmless_glossary.py`: for every harmless record with an English gloss, run `parse_label(english_gloss)`; any hit means the record is mis-classified. Output `reports/harmless_audit.csv`. Re-class every hit to its allergen key (kind `derived`, confidence `medium`). Also scan the harmless set for staple foods that normally contain a top allergen: bread, flour, pasta, noodles, cake, biscuit/cookie, cracker, bun/roll, dough, semolina, couscous, butter, cheese, cream, yoghurt, egg dishes, mayonnaise, soy sauce, tofu, fish sauce, in **all 19 languages**.
3. The 29 wheat-food test words must all find wheat: fr `pain, farine, pâtes, baguette, biscuit, gâteau`; de `Brot, Mehl, Nudeln, Kuchen, Brötchen, Weizenbrot`; es `pan, harina, pasta, galleta, pastel`; it `pane, farina, pasta, biscotto, torta`; pt `pão, farinha, massa, bolo, biscoito`. Target **29/29**. Test also `Ingrédients: farine, sucre, eau`, `Zutaten: Brot`, `Ingredientes: pan`, `Ingredienti: pane` → wheat found, **not** safe.
4. Generic `farine`/`Mehl`/`harina`/`farina` (no grain named) → wheat `derived/medium`; `farine de maïs`, `Maismehl`, `harina de maíz` → corn (use the longest-match rule).

### 9.4 Per-language fixes (A-H4)

- **German:** compounds (`Haselnusscreme`, `Milchschokolade`, `Sojamilch`, `Weizenvollkornmehl`, `Sojabohne`). A term (≥ 4 letters) matches as prefix, suffix, or after a linking element (`s`, `n`, `en`, `e`) inside a longer word; exact harmless words are exempt. `Sojabohne` must not be negated by `ohne` (word boundaries, Phase 2). Statement phrases are word-order-reversed (`'kann spuren enthalten von'`) — rewrite as real German: `kann Spuren von … enthalten`, `kann … enthalten`, `Spuren von`, `enthält Spuren von`, `in einem Betrieb hergestellt, der … verarbeitet`. Add dative/genitive plurals: `Erdnüssen`, `Nüssen`, `Haselnüssen`, `Eiern`, `Weizen`, etc. Tests: `kann Spuren von Erdnüssen enthalten` → peanut trace; `kann Milch enthalten` → milk trace.
- **Arabic:** normalise (B-M7: strip harakat U+064B–U+065F, U+0670, tatweel U+0640; fold alef variants `أإآ→ا`, `ى→ي` for matching). Strip clitic prefixes `و ف ب ك ل ال وال بال كال لل` to build stem candidates (`الفول السوداني`, `بالحليب`, `والفول السوداني`, `وبيض` must all hit; 6/6 prefix sweep). **Remove the bare `قد` → cod row**: `قد` means "may". Keep `سمك القد` for cod. `قد يحتوي على …` is a may-contain cue. Tests: `يحتوي على الفول السوداني` → peanut; `حَلِيب`, `حليــب` → milk; `قد يحتوي على حليب` → milk **trace**, no cod.
- **Korean:** particle-aware boundary: term followed by an optional particle (`이 가 은 는 을 를 의 와 과 도 만 에 로 으로 에서 이나 나 이라 라 입니다`) then boundary. Also longest-match for glued Korean (0/6 today → 6/6). `땅콩이 혼입될 수 있습니다` → peanut trace; `밀` in lists and `밀가루` → wheat.
- **Japanese:** add `ミルク`, `卵を含む`, `乳を含む`, `小麦を含む`, `落花生`, `ピーナッツ`, `えび`, `かに`, and the labelling forms `特定原材料`/`（一部に…を含む）`. Kanji-dominant text handled by 9.1.
- **Hindi/Urdu/Bengali:** combining-mark boundaries (9.2). Urdu negation `نہیں`, `بغیر`, `سے پاک`. Bengali negation and may-contain forms.
- **Turkish:** suffix stripping before match (`lı li lu lü ı i u ü da de dan den ın in un ün lar ler`), and `sız/siz/suz/süz` = "without" → **negation** (`sütsüz` = milk-free). Add bare `fıstık` → peanut **and** pistachio (`uncertain`); `fıstıklı`, `sütlü` must hit. `süt` never goes to German.
- **Russian and other inflected languages:** add case-form variants for the allergen terms (`молоко/молока/молоку/молоком/молоке`).
- **Indonesian/Malay may-contain:** `mungkin mengandung jejak`, `dapat mengandung`, `kemungkinan mengandungi`, `mungkin mengandungi` → trace.
- **Greek/Dutch/other unsupported:** `COULD_NOT_VERIFY` (Phase 1). Do not add half-support.

### 9.5 Data: statement phrases, inflections, coverage, harmless vocabulary

- `data/translation/statement_phrases.json`: every one of the 19 languages gets **≥ 8 trace phrases, ≥ 8 negation phrases, ≥ 3 contains phrases**, with correct word order (today: 2 trace phrases per language). Wire the dead `headers` arrays (**B-L5**): load them at import into the header detector instead of the hardcoded 13 patterns at `multilingual_parser.py:240`. Tests: header stripping works for `Composition: lait`, `원재료명: 우유`, `原材料: 牛乳`, `ส่วนผสม: นม`, `Ramuan: susu`, `Inhaltsstoffe:`, `Contenido:`, `Komposisi:`, `İçindekiler:`, `घटक:`, `اجزاء:`.
- Write `tools/expand_glossary_inflections.py`: rule-based variants per language (plurals, genders, cases, particles, clitics, dative plurals) merged into the glossary with `source: generated_inflection`.
- **Coverage floor.** Glossary allergen coverage is 21 of 143. For **every one of the 19 languages**, make sure these are present with common label spellings: the 14 EU allergens (cereals with gluten, crustaceans, eggs, fish, peanuts, soy, milk, tree nuts + each of the 8–10 individual tree nuts, celery, mustard, sesame, sulphites, lupin, molluscs), plus corn, rice, oats, barley, rye, coconut, cocoa, chickpea, lentil, pea, and the umbrella words. Chinese currently has 98/83 terms and **zero harmless words**: raise zh-CN and zh-TW to the same floor as the others. Mark every machine-generated record `review: needs_native_review` in the data and list counts per language in `KNOWN_LIMITS.md`. Do not claim native review.
- **Harmless vocabulary** (the gate needs it, or ordinary labels will fail to verify): every language needs ≥ 500 common ingredient/process words (sugar, salt, water, oil, spices, acids, vitamins, colours, flours of non-allergen grains, etc.). Use the Open Food Facts ingredient taxonomy (the local `openfoodfacts_ingredients.json` if it carries translations; otherwise the official taxonomy if the network allows). Mark `source: off_taxonomy`, `review: unreviewed`. Add a test: a clean 15-ingredient label in each language without any allergen must reach `VERIFIED` (not could-not-verify). For unspaced scripts the gate score is **character coverage** by known spans, not token count.
- Re-class: `ingredient_not_allergen` records that block allergen compounds go through the 9.3 audit.

### 9.6 Normalisation and splitting (B-M4, B-M7, A-M13, B-L6)

- **B-M4:** add `。` U+3002, `｡`, `۔` U+06D4, `！`, `？`, `．` to the punctuation map and the sentence splitter (`multilingual_parser.py:48-66,253-266`). Tests: `配料：牛奶。可能含有花生。` → milk direct, peanut trace; `配料：牛奶。不含花生。` → milk direct (not deleted), peanut negated; `原材料：牛乳。卵を含む。`; `ส่วนประกอบ: นม。อาจมีถั่วลิสง`.
- **B-M7:** Arabic diacritics/tatweel stripped in `normalize_multilingual_text` (`:71-95`).
- **A-M13 (translator numbers):** (1) Placeholder injection: use a per-call random sentinel (uuid-based) and **escape/strip** any user text that looks like a sentinel before protection; compute `placeholders_restored` for real (no hard-coded `true`). `__ENUM_0__ E211 lait` → no duplicated `E211`; `__UNIT_0__ 250g` → no duplicated `250g`. (2) Decimal commas: protect `\d,\d` **before** item splitting (`multilingual_parser.py:253`), so `12,5%` stays whole. (3) Native digits/percent: NFKC (not NFC), map `٫`→`.`, `٪`→`%`, Thai digits `๐-๙`, fullwidth digits and `％`; widen the `%` pattern (`:33-66,83`).
- **B-L6:** Bengali E-prefix lookbehind (`:91`) must accept `:`, `：` and start-of-string. `normalize_multilingual_text("উপকরণ:ই১০২")` → `"উপকরণ:E102"`.

### 9.7 B-M8 — plant milks and non-dairy butters flagged as cow's milk

`lait de coco`, `lait d'amande`, `beurre de cacao`, `burro di cacao`, `mentega koko` all flag cow_milk because harmless multi-word entries fall through to substring matching (`multilingual_parser.py:377-391,399-407`; translation then rewrites the fragment).
- Exact and multi-word harmless entries are **masking spans** (9.2). They are never matched by substring.
- Generic rule (like the English composition rule in 7.3): `<milk word> + <plant word>` in any language → the **plant** allergen (coconut, almond, oats, soy, rice, hazelnut, cocoa for butter), never cow_milk. Milk words: lait, leche, latte, Milch, leite, susu, молоко, 牛奶/乳 +…; plant words: coco, amande, avoine, soja, riz, noisette, cacao, coco/kokos, mandel, hafer, reis, almendra, avena, arroz, kelapa, kacang…
- Test all 9 failing cases (9/9) plus `lait de vache` (still cow_milk), `lait` (cow_milk).

### 9.8 A-M4 — mixed-language and romanised labels

- Detect language **per line/segment**, not per label. EN+BN mixed → both Bengali and English allergens found. Union the results.
- Romanised Hinglish/Banglish/Roman-Urdu: add a small romanised glossary `data/translation/romanised_glossary.json` (`dudh/doodh`, `gehun`, `atta`, `maida`, `moongphali/mungfali`, `badam`, `kaju`, `anda/dim`, `makhan`, `ghee`, `soya`, `til`, `besan`, …) for bn/hi/ur. Romanised words are matched only when the segment has romanised evidence (several hits) so `hai` is never turned into `ham`. Target: the 6-word romanised test finds 6/6 with no pork phantom.
- Deobfuscation is done in 7.7.

### 9.9 Neural route (B-L8, B-H9 part; decision 13)

- `multilingual_translator.py:293` builds `Helsinki-NLP/opus-mt-{source_lang}-en`. Replace with an explicit mapping dict, verified against the Hugging Face model list when the network allows (zh-CN and zh-TW → `opus-mt-zh-en`; ja → `opus-mt-ja-en` or `opus-mt-jap-en` — pick the one that exists; do not guess). If the model cannot load: log once, fall back, mark the route `unavailable`.
- Add the startup diagnostic that `docs/translation_guide_and_maintenance.md:115` promises: on first use, report which neural models loaded. Show it in the Scan/Translate tab in a small expander.
- `transformers` and `sentencepiece` go in `requirements-neural.txt`. Without them the neural route is off and the app says so (no silent claim).
- Tests (mock the model loader): ID mapping for all 19 languages; failure falls back cleanly; provenance `both_independent` only when the neural route returned text.

### 9.10 Language picker everywhere (A-H3 end)

The language picker lives only in the Scan tab (`app.py:1196-1197`). Add one global **Label language** control in the sidebar (default Auto) with a one-line help text, used by Food, Search, and Scan tabs. Show the detected language and score ("Detected: German (high)") above results. When detection is ambiguous: "Not sure which language this is. Pick one for a better check."

### 9.11 C-M4, C-M5 & C-L11 — glossary mis-mappings, cascading translator re-substitution, deprecated `utcnow`

- **C-M4 (`tools/build_multilingual_glossary.py:1058-1071`):** Stop collapsing Open Food Facts children of `en:milk` to `cow_milk` and `en:crustacean` to `shrimp`:
  - Map the **14 non-cow milks** properly: `goat milk`, `lait de chèvre`, `Ziegenmilch`, `leche de cabra`, `latte di capra`, `leite de cabra` → `goat_milk`; `sheep milk`, `lait de brebis`, `Schafsmilch`, `leche de oveja`, `latte di pecora` → `sheep_milk`; `buffalo milk`, `lait de buffle`, `Büffelmilch` → `buffalo_milk`.
  - Map `lobster` → `lobster` (currently `shrimp`).
  - Fix Bengali `"রাই"` → `mustard_seed` (matching Hindi `"राई"`, currently `rye`), keeping `"রাই ঘাস"` / `"রাই শস্য"` for `rye`. Map generic Bengali `"বাদাম"` to an umbrella (`peanut` + `almond` + tree nuts `uncertain`) rather than peanut-only.
  - Tests for all 14 non-cow milks, `lobster`, and Bengali `রাই`/`বাদাম`.
- **C-M5 (`src/multilingual_translator.py:216-237`):** `GlossaryTranslationEngine.translate_items()` mutates `work_text` and refreshes `low_text = work_text.lower()` on every term, so already-translated English replacements get re-matched by later terms (Indonesian `kenari` / `Kacang kenari` → `"english english walnut"`). Collect **non-overlapping `(start, end, replacement)` spans on the original string** and assemble the translated string in **one single pass** so translated text is never re-scanned. Add a full-glossary cascade test across all 19 languages asserting zero repeated-word corruptions.
- **C-L11 (glossary builder):** Replace deprecated `datetime.utcnow()` (`tools/build_multilingual_glossary.py:1024`) with `datetime.now(timezone.utc)`.

Closed in Phase 5: **A-H3, A-H4, A-M4, A-M13, B-C2, B-H4, B-H5, B-H6, B-M3, B-M4, B-M7, B-M8, B-L5, B-L6, B-L8, C-M4, C-M5, C-L11.** Commit `phase 5`.

---

## 10. Phase 6 — Additives (closes A-H5, A-L5, B-M5, B-M6, B-M9, B-M10, B-M11, B-L15, B-L18, C-H3, C-H4, C-M1; A-M3 & C-H8 tags part)

**A-H5 — `E102 sugar` is lost.** `additive_detector.py:343-346,469-478`: the candidate regex eats the following space + first letter of the next word as a fake suffix (`E102 sugar` → key `e102s`). Rewrite: suffix letter allowed **only** when attached directly (`E160a`, `E160a(i)`) and followed by a non-letter. Tests (all must find the additive): `E220 preservative, sugar`, `E102 sugar`, `INS 102 colour`, `e102 sugar`, `E621 and flavour`, `E102, sugar`, `E160a`, `E 102`, `E-102`.

**A-L5 — residue.**
- Negation patterns `does not contain tartrazine`, `never contains …` are dead code: an early return (`:366-367`) runs before them (`:86-87`). Reorder so negation is checked first. Test: both phrases → no additive.
- `SO2` alone → sulfites. `sulphur dioxide`/`sulfur dioxide` → sulfites. `CI19140` (no space) → tartrazine.
- Bare `lecithin`/`E322` is missing from additive data: add an `E322` record (tier 2, note "source depends: soy, sunflower or egg"). Keep the allergen parser decision from 7.3 (bare lecithin → three `uncertain`).
- Keep the already-correct cases: fake codes `E12`, `E1234`, `XE102` rejected; `Yellow #5`, `Red 40`, `FD&C Yellow No. 5`, `E1O2` handled.

**B-M5 — native additive names.** `additive_detector.py:311-324` indexes English names only. Add `names_i18n` for all 34 additives in all 19 languages (e.g. de `Natriumbenzoat`, fr `benzoate de sodium`, es `benzoato de sodio`, ar `بنزوات الصوديوم`, bn `সোডিয়াম বেনজয়েট`, hi `सोडियम बेंजोएट`). Mark `review: needs_native_review`. Index them. The Bengali test (`tests/test_multilingual_translation.py:300`) must pass **without** `(E211)` in the text. Run additive detection on the original foreign text (after normalisation) as well as the translated text.

**B-M6 — foreign negation/trace for additives.** Use the Phase 2 clause engine for additives so `sans E211`, `ohne E220`, `sin E211`, `senza E211`, `بدون E211`, `peut contenir des traces de E211` behave like the English controls (negated / trace). English controls must still pass: `without E211`, `E211 free`, `may contain traces of E211`.

**B-M9 — fuzzy near-collisions.** `additive_detector.py:550-593` accepts any word ≥ 8 chars within one edit. `sulphates`/`sulfates` → sulfites, `aspartate` → aspartame are wrong. Add `DISTINCT_CHEMICAL_WORDS` (sulfate, sulphate, aspartate, nitrate, phosphate, carbonate, citrate, acetate, lactate, ascorbate, benzoyl, …; build the list from additive data + a curated set) — a word in that set never fuzzy-matches an additive. Fuzzy matching only for OCR-sourced text. Tests: `sulphates`, `sulfates`, `aspartate`, `water, sugar, sulfates` → no sulfite/aspartame; `sulphites`, `sulfites`, `aspartam` (OCR typo, OCR source) still match.

**B-M10 — structured-tag-only matches marked trace.** `:624,730`: `all()` over an empty filtered list is `True`. Fix: `is_trace = bool(occurrences) and all(...)` where occurrences are real text occurrences; tag-only → `is_trace=False`. The synthetic structured-tag position `(-1,-1)` must sort **after** real text occurrences. Test: `detect_additives("Water, sugar", structured_tags=["en:e102"])` → `is_trace=False`; text+tag → primary position is the text one.

**B-M11 — `May contain: sulphites`.** Trace regex (`:95-101`) → `may contain\s*:?\s*(traces? of\s*:?)?`. Test both colon forms → `is_trace=True`.

**B-L15 — validator.** `validate_additive_data` (`:173-190`) must also check `display_name` and `ins_numbers` (and `names_i18n`) for collisions with other additives. Tests: set additive 0's `display_name` to additive 1's synonym → error; duplicate an `ins_numbers` value → error.

**B-L18 — `user_sensitivities`.** `:627-631` ignores E-numbers/US names. Normalise both sides (`E102`, `e-102`, `e 102`, `INS 102`, US colour names). Test: `detect_additives("water, E102", user_sensitivities={"e102"})` → `is_user_listed=True`.

**A-M3 (tags half).** In `app.py` `_load_text` stores tags per source (`:645-651`) but the pipeline reads `st.session_state.get("current_additive_tags")` (`:951`), which is never set. Set `current_additive_tags` in `_load_text` and clear it on every new source load and every failed/cleared search. Test: search/barcode result with `en:e102` in tags and no E-number in the text → tartrazine detected.

**C-H3 — 11 additive codes in `data/additive_warnings.json` fail to match themselves (`additive_detector.py:263, 398-427, 469-478`).**
- Normalize parentheses identically in both `_build_indexes()` (`e_map`) and `_heal_candidate_e_number()` (index both `e160b(i)` and `e160bi`, `ins440(i)` and `ins440i`, etc.) so `E160b(i)`, `E160b(ii)`, `INS 160b(i)`, `INS 440(i)`, `INS 421(i)`, `INS 100(i)` all match!
- Restrict OCR `I`/`l`→`1` healing strictly to the **numeric core** of the E-number, NEVER inside parenthesized Roman numerals `(I)`, `(II)` (currently `E440(I)` → `e4401`, `E100(II)` → `e10011`, all returning `[]`).
- Ensure `"Caramel color (sulfite-treated)"` matches `sulfite_caramel` (not only `['sulfites', 'caramel_plain']`).
- Add a **CI self-match invariant test** iterating over every `display_name`, `e_numbers`, `ins_numbers`, `us_names`, and `synonyms` entry in `data/additive_warnings.json` asserting `detect_additives(x)` returns its own `additive_id` (0 failures; today 11 fail).

**C-H4 — additive multi-item negations fail on every item after the first (`additive_detector.py:349, 369-384`).**
- Replace the `$`-anchored single-token `neg_before_regex` with the Phase 2 clause-scoped negation engine covering comma/conjunction lists (`Free from E220 and E120`, `No added sulphites or benzoates`, `No added sulphites, nitrites, or sorbates`, `Without E102, E110, E129`, `Contains no tartrazine, sunset yellow, or carmine`), parenthesized lists (`Free from artificial colours (E102, E110, E129)`), and postfix compound lists (`Sulphite and benzoate free`, `Sulfite- and nitrite-free`).
- Tests: all 7 repros return `[]`, while `"No added sugar, E220"` and `"Sugar free, E951"` still detect `sulfites` and `aspartame`.

**C-M1 — ordinary words `"Equal"` and `"PES"` trigger false `direct/high` additive warnings.**
- Remove bare case-insensitive `"equal"` and `"pes"` from exact synonym matching (`data/additive_warnings.json` / `additive_detector.py`). Match `"Equal"` only in sweetener/brand context (`Equal sweetener`, `Equal®`) and `"PES"` only as `PES (E407a)` / `processed eucheuma seaweed`.
- Tests: `"Equal parts sugar and flour"` → `[]`; `"Mix equal amounts of water and flour"` → `[]`; `"PES"` → `[]`; `"aspartame"`, `"E951"`, `"E407a"`, `"processed eucheuma seaweed"` still match.

**C-H8 (tags half):** Add `structured_tags: Optional[List[str]] = None` to `analyze_multilingual_label()` (`src/multilingual_fusion.py:114-121`) and pass it to `ad.detect_additives()` so Open Food Facts `additives_tags` work on foreign products too (wired from `app.py` in Phase 11).

Closed in Phase 6: **A-H5, A-L5, B-M5, B-M6, B-M9, B-M10, B-M11, B-L15, B-L18, C-H3, C-H4, C-M1** (A-M3 and C-H8 close in Phase 11). Commit `phase 6`.

---
## 11. Phase 7 — Photo scan and barcode (closes A-M15, A-M16, A-L7, B-C4, B-H1, B-H2, B-H3, B-M20, B-L10, B-L11, B-L12, B-L13, B-L14, C-C4, C-H2, C-L3, C-L4, C-L5, C-L8, C-L9; A-C1 photo half is done by Phase 1 — here you finish the OCR side)

Start by defining one result type. Create `ScanResult` (dataclass or TypedDict) in `src/photo_scanner.py` with **every field the app reads** and safe defaults (`multilingual`, `verification_state`, `safe_verdict_allowed`, `scan_seconds`, `warnings`, `mode`, `matched_products`, `ingredients_text`, `uncertain_trace_text`, `readings`, `per_photo`, …). Every return path (success, error, barcode-only, empty) builds it. This fixes **B-L10** (barcode-only early return at `:1414-1418` lacks `multilingual`, `verification_state`, `safe_verdict_allowed`, `scan_seconds`, so the app shows `Time: ?`). Test: every return path has every field; barcode-only result has `verification_state` and a numeric `scan_seconds`.

### 11.1 OCR language: no silent English, and a real Auto mode (A-C1, A-M15)

- **Missing Tesseract pack:** before OCR, check `pytesseract.get_languages()`. If the needed pack is missing, return a blocking message ("Tesseract language pack `chi_sim` is not installed. Install it or use EasyOCR.") and `COULD_NOT_VERIFY`. **Delete** the silent `eng` substitution (`photo_scanner.py:591-596`). Test with a mocked `get_languages`.
- **Auto mode** (`:752-758,504`): today Auto = English OCR. New flow: (1) cheap script probe on a downscaled copy (Unicode-block counts from a first-pass multi-script read, or Tesseract OSD); (2) run the 1–3 best candidate readers (Latin/English, CJK, Arabic, Devanagari/Bengali, Thai, Hangul, Cyrillic); (3) choose by **`recognition_score` from `assess_evidence`**, not by mean confidence. If the best score is below the floor → `COULD_NOT_VERIFY`, message "I couldn't tell the label language. Pick it manually." A Chinese photo on Auto must be read correctly (3/3) **or** refused. It must never come out verified with 0 allergens.
- **Engines disagree** (`:650-733`): the engine choice runs on ~0.2 margins and can prefer confident Latin gibberish. Run allergen detection on **all candidate readings** and union the results (over-warn); keep the best reading only for display. Allergens found in only some readings → `uncertain` → `PARTLY_VERIFIED` (see 11.6).
- Orientation: when the glare image was wrongly auto-rotated, require orientation confidence; if low, keep the original orientation and try both.

### 11.2 B-C4 + B-H2 — extraction deletes allergen statements

`photo_scanner.py:1065-1155` (`WARN_RE`, `NOISE_RES`, `extract_clean_ingredient_section`) strips "noise" and "warning" sentences before parsing. 6/6 repros lose allergens:

```
"Manufactured by ACME Foods in a facility that also processes peanuts"   -> peanuts lost
"Packed by ACME in a factory that also processes milk and egg"           -> milk, egg lost
"Manufactured by ACME on equipment shared with peanuts"                  -> peanuts lost
"Made by ACME in a facility that processes peanuts. Ingredients: ..."    -> peanuts lost
"Contains milk, soy. Ingredients: ..."                                   -> milk, soy lost
"This product contains milk and soy. Ingredients: ..."                   -> milk, soy lost
```

Fix:
1. **Hard rule: never delete a sentence that contains an allergen term.** Before any noise/warning removal, run the sentence through the parser + glossary; if it has any hit (allergen or umbrella word), keep it.
2. Capture allergen statements **before** noise stripping into `allergen_statements` (contains / may contain / facility / factory / plant / equipment / shared / processes / handles / allergy advice, with or without a colon). Append them to the final text as their own sentences so the parser/engine (Phase 2) sees them with the right cue.
3. **Remove the 160-character window** (`WARN_RE`, `:1082`). Capture by **sentence/clause** (up to the next terminator), however long. A 234-character warning must come out whole and in order, with no `. . celery…` artefacts; `celery` and `mustard` must keep their trace kind.
4. A cut-off tail (`...peanu.`) — if the last word of a clause is a prefix (≥ 4 letters) of an allergen word, report it as `uncertain` possible allergen (`peanu` → peanut).
5. Controls must keep working: `Contains: milk, soy`, `Allergy advice: …`, `Distributed by ACME, in a facility …`.
6. Tests: the 6 repros (each → allergens present), the 234-char warning (celery + mustard trace, no stray dots), `peanu.` (peanut uncertain), the 3 controls.

### 11.3 B-H1 — multi-photo merge is order-dependent

`merge_scan_results` (`:1533-1556`) keeps metadata from the first result; `app.py:1135-1175` then loads `matched_products[0]["text"]`, dropping the back-label peanuts. Rewrite as a **pure, order-independent** function:
- Union the text of all photos (ingredient lists, allergen statements, matched-product text).
- Re-run fusion/verification **once** on the merged text. Use the **lowest** OCR confidence and **worst** per-photo state. Any `COULD_NOT_VERIFY` photo → merged `PARTLY_VERIFIED` with a message naming that photo, unless the user removes it.
- `matched_products` = list from all photos with `source_photo_index`; mode = `merged`. The app loads the **merged** text, never one photo's product text.
- Keep `per_photo` results for display.
- Tests: `[front_match, back_ingredients]` and `[back_ingredients, front_match]` → **identical** allergen sets including back-label peanuts; unmatched front + back photo → merged text loaded and verified; property test over all orderings of 3 photos.

### 11.4 B-H3 — "Use this reading" drops the uncertain-trace warning

`app.py:1372-1378` sets only `sel_text`, `checked` and reset flags; `_apply_scan_result` (`:1148-1149`) appends `uncertain_trace_text`. Create **one** function `build_ingredient_text(result, reading_index)` and call it from both. Store `uncertain_trace_text` **per reading**. Test (AppTest): reading 0 has an uncertain peanut trace; user clicks reading 1 → the peanut warning still reaches the checked text, or is shown beside the chosen reading.

### 11.5 A-M15 — remaining photo-side items

- **Bengali forced, 3/3 found, stamped could-not-verify** — fixed by the new confidence/vocabulary rule in 5.5. Test with a mocked Bengali OCR result (conf 0.35, recognition 0.9) → `VERIFIED`.
- **`isalpha ≥ 3` length gate** (`multilingual_parser.py:152-154`, `multilingual_fusion.py:239-243`) counts combining marks away (`দুধ` = 2 alpha). Count letters **plus** marks (categories L* and M*). A single known term (`দুধ`, `दूध`, `นม`, `우유`, `牛乳`, 2-char Chinese allergens) verifies when it is an exact glossary term. Tests for each.
- **1-char OCR errors** — handled by 9.2 fuzzy (OCR source only). Uncertain allergens now downgrade the state: `src/photo_scanner.py:1434-1449` must make `PARTLY_VERIFIED` when any allergen is `uncertain`. Test: French `blé` read as `blue` → wheat uncertain, state `PARTLY_VERIFIED`, never plain `VERIFIED`.
- **Front-mode/barcode replace the photo text with Open Food Facts text** (`:1489-1492`, `app.py:1164`): analyse **both** (photo text and product text) and union the allergens, with a label per allergen ("from photo" / "from product database"). The loaded product is shown with its identity and match score.
- **Barcode identity guard** (`:1408-1412`): the product returned by OFF must have `code` equal to the decoded barcode (normalise UPC-A/EAN-13 leading zero). If not, it is **not** a barcode match.
- **Front-mode identity guard:** auto-load only when match score ≥ 90 **and** brand/name tokens overlap; otherwise show the candidate list and require the user to pick.
- **Verification fields in front mode** (`:1499-1510`) are computed from the text that is actually analysed (photo text ∪ product text), not from the brand-line photo text. Test: brand-line gibberish front photo → not verified.

### 11.6 A-M16 + B-M20 — barcodes

- Decoding: add `zxing-cpp` (pip wheel, no system library) as the **primary** decoder (EAN-8/13, UPC-A/E, Code128, Code39, ITF). Keep OpenCV as fallback. Scale trials (`:1190`) go down to **0.1** (add 0.25, 0.2, 0.15, 0.1) and add tile/crop attempts for frame-filling close-ups. Add upscale 3.0. Rotate 90/180/270 trials.
- The EAN checksum filter (`:1201`) applies **only** to numeric EAN/UPC symbologies. Code128/Code39 alphanumeric values are accepted as decoded, but only numeric EAN/UPC values go to the OFF lookup.
- **B-M20:** when the barcode lookup misses, the code falls through to a text search on the barcode digits and labels any hit `match_source="barcode", match_score=100`. Change: a text-search fallback is labelled `match_source="name_search"` with its real score, shown as a **suggestion**, never a barcode match. If the digits search returns something unrelated, show "Barcode not found in the database. Scan the ingredient list instead."
- Tests (use `python-barcode` in dev requirements to render): EAN-13 at 100, 200, 330, 600, 1000, 1600 px wide, **frame-filling**, rotated 90°, slightly blurred; a second EAN that failed before; a Code128 numeric and alphanumeric; invalid checksum → rejected; failed lookup → `name_search` label; mocked unrelated search hit → never `barcode`/100.

### 11.7 B-L11 — malformed input must not raise

`scan_photo(b"not an image")` raises `PIL.UnidentifiedImageError` (only `RuntimeError` is caught, `:1372-1375`). Catch `Exception` at the boundary of image open/decode and return a failed `ScanResult` ("This file is not a readable image."). A barcode hit lacking `"text"` must not raise `KeyError` (use `.get`). Tests: random bytes, empty bytes, truncated JPEG, a 0×0 image, a huge image (downscale first).

### 11.8 B-L12 — white packaging flagged as glare

`assess_quality` (`:338,346-347`) treats low-saturation brightness as glare. A white label with gray ≥ 250 fraction 0.97 triggers "Large bright/glare areas". New rule: glare warning only if the bright blob covers 2–60% of the image **and** OCR confidence/readability is low in or near it. A uniformly white label that reads well gets no warning. Tests: white synthetic label → no warning; label with a real specular blob over text → warning.

### 11.9 B-L13 — RTL diagnostics

`tools/scan_diagnose.py:99,106` call `group_boxes_into_lines` without `is_rtl`, so RTL lines come out reversed. Pass `is_rtl` (from the selected/detected language) and sort boxes right-to-left within a line. Test with a synthetic Arabic line.

### 11.10 B-L14 — synthetic photo metadata and missing Tesseract benchmark

`tools/make_synthetic.py` expectations for label 2 (celery/mustard) and label 3 (4 allergens) disagree with the parser (extra egg, onion, tomato, tree nuts, palm_oil, rice). For each synthetic label, re-derive the true expected set (read the label text), update the metadata, and make `scan_benchmark.py` fail loudly when expected ≠ parsed. Create the separate Tesseract-only benchmark `reports/scan_benchmark_tesseract.md` (script `tools/scan_benchmark.py --engine tesseract`) as the photo spec asked.

### 11.11 A-L7 — photo/app smalls

- Reader cache holds 3 languages (`photo_scanner.py:536`) and thrashes beyond that (~1.2 s/reload). Make it an LRU with size from config (default 5) and fix the caching test (`tests/test_multilingual_translation.py:280-285`) to assert hit/miss counts.
- First-ever EasyOCR model download: show a clear message with the expected size before download, with a spinner and a cancel-safe fallback.
- 5th uploaded photo silently dropped (`app.py:1308`): raise the cap to 8 and **show a message** when the cap is hit ("Only the first 8 photos are used").
- Webcam is single-shot (`:1310-1311`): allow adding several captures to the same pack.
- Product picker caps at 8 of 30 fetched hits (`app.py:253`, `src/food_fetcher.py:303,332`): add a "Show more" button.
- Clearing the search box makes the "No product found" guidance vanish (`:1261-1269`): keep the guidance until a successful search.
- Barcode-failure result returns un-normalised `mode="auto"`: normalise through the same function as other paths.

### 11.12 C-C4, C-H2, C-L3, C-L4, C-L5, C-L8, C-L9 — multi-component headers, Thai/Japanese/abbrev `WARN_RE`, Tesseract double-run, hyphenation, diagnostic & tuning tools

- **C-C4 (`photo_scanner.py:1141-1143`):** Before slicing `body = body[header.end():]`, check `body[:header.start()]`. If the text before the confirmed header already contains **any allergen hit** OR **≥ 3 comma-separated food/ingredient tokens** (e.g. `"Noodles: wheat flour, palm oil, egg. Seasoning Ingredients: salt, sugar, garlic."`, `"Cake: wheat flour, eggs, butter, hazelnuts. Filling Ingredients: ..."`, `"Sugar, peanut butter, wheat flour, milk. French Ingredients: ..."`, `"INGREDIENTS Wheat flour, peanuts, milk powder. ZUTATEN: ..."`), **do NOT discard it** — preserve both sections! Test all 4 repros.
- **C-H2 (`photo_scanner.py:1079-1080`):**
  - Remove bare Thai **`มี`** from `MULTILINGUAL_WARN_TRIGGERS` (keep only `อาจมี`, `สารก่อภูมิแพ้`, `ข้อมูลสำหรับผู้แพ้อาหาร`, with negative lookbehind `(?<!ไม่)`) so `"ส่วนประกอบ: แป้งสาลี, น้ำตาล, ไม่มีนม, เกลือ"` (milk-free) is NEVER sliced into `"ไม่. มีนม"`!
  - Fix Japanese **`を含む`**: capture the clause **preceding** `を含む` back to the previous sentence boundary (`。`/newline/header), not the storage text after it! Test both Thai and Japanese repros.
- **C-L3 (`photo_scanner.py:1082`):** Do not truncate `WARN_RE` at periods inside abbreviations (`e.g.`, `i.e.`, `U.S.`, `U.K.`, `No.`, `approx.`) or decimals (`2.5%`). Test `"Ingredients: sugar, water. May contain traces of e.g. peanuts, tree nuts, milk."` and `"Ingredients: sugar, water. Contains: U.S. peanuts and milk."`.
- **C-L4 (`photo_scanner.py:830`):** Fix `reuse_pass1` to compare against `primary.variants(final_img, "rgb")[0][0]` instead of hardcoded `"rgb"`, so `TesseractEngine` (`vname == "gray"`) does not run twice on the same image. Test Tesseract `read()` call count = 1.
- **C-L5 (`photo_scanner.py:1035-1050`):** Use a `while` loop in `merge_multiline_text` so consecutive hyphenated lines (`"hazel-\nnuts, pea-\nnuts, salt"`) are all joined, and also join when `stem` and `first_word` are both known words (`"wheat-\nflour"` → `"wheat flour"`).
- **C-L8 (`tools/tune_easyocr.py:164, 231-232`):** Pass all base `CONFIG["easyocr"]` parameters (`low_text`, `link_threshold`, `contrast_ths`, `adjust_contrast`, `min_size`) during grid evaluation for an apples-to-apples comparison, and separate `CONFIG["easyocr"]` keys (`add_margin`, `text_threshold`, `decoder`) from top-level pipeline settings (`variant_mode`, zoom) so recommended output never crashes `EasyOCREngine.read()` with `TypeError: unexpected keyword argument`.
- **C-L9 (`tools/scan_diagnose.py:131, 137`):** Fix the low-confidence box color drawn on the RGB canvas from `(0, 0, 220)` (which saves as **BLUE** after `RGB2BGR`) to `(220, 0, 0)` so low-confidence boxes are genuinely **RED** as printed on line 141. Test output pixel channel values.

Closed in Phase 7: **A-M15, A-M16, A-L7, B-C4, B-H1, B-H2, B-H3, B-M20, B-L10, B-L11, B-L12, B-L13, B-L14, C-C4, C-H2, C-L3, C-L4, C-L5, C-L8, C-L9.** Commit `phase 7`.

---

## 12. Phase 8 — Dish fetcher and product search (closes A-H7, B-M16, B-L9, C-M8)

### 12.1 A-H7 — unknown dishes are invented and marked "✓ Found"

`src/food_fetcher.py:295-300` returns `"{dish} prepared with standard ingredients, seasonings, oil, and salt."` with `success=True, source="General Ingredient Estimate"`; `app.py:1224-1226` shows "✓ Found ingredients"; the parse of that text is empty so the allergen check "passes".
- Remove that fallback. When nothing reliable is found: `success=False`, message "I couldn't find reliable ingredients for '<dish>'. Type the ingredients in the box." The app shows a warning (not a green check), clears the checked state, and **never** runs a "no allergens" verdict on a failed fetch.
- Test: an unknown dish name, a 200-char name, `a`, `xyz` → `success=False`, no green banner, no ingredient text.

### 12.2 Relevance check on online hits (no more first-hit-wins)

`:167,176` take the first hit for a single token. `margherita pizza` → a cassava pizza with chorizo and **no wheat**; `sushi` → a fish-free list; `a` → a flan.
- Accept an online hit only if **every non-stopword token of the query appears in the recipe title** (or fuzzy ratio ≥ 0.85), and the query has ≥ 2 characters.
- Add `EXPECTED_CORE` hints for common dishes (pizza → wheat/flour/dough; sushi → fish or rice; pasta → wheat; bread → wheat; omelette → egg; …). If the retrieved ingredients miss the expected core, reject the hit.
- Online results are labelled "Online recipe (unverified). Recipes vary. Confirm with the restaurant or maker."
- Tests (mock the HTTP layer): the three bad hits above are rejected; a good hit is accepted.

### 12.3 Protein variants in templates

`src/food_fetcher.py:200-213` defaults the protein scan to chicken: `egg biryani` → "Chicken, basmati rice, plain yogurt…" with egg absent; `tofu pad thai` → shrimp and chicken text. Detect the protein token in the query (egg, paneer, fish, prawn/shrimp, beef, mutton/lamb, veg/vegetable, tofu, chicken, turkey, duck) and build the ingredient list for **that** protein. Unknown protein word → add the word itself as an ingredient. Never silently default to chicken when another protein word is present. Add templates/variants: egg, paneer, fish, prawn, mutton, beef, vegetable biryani; tofu, shrimp, chicken, vegetable pad thai. Keep all 15 existing templates complete and network-free (golden test).

### 12.4 Network hygiene

- Overall deadline for one fetch (e.g. 8 s, via a monotonic clock) shared by all sub-calls; per-call timeout ≤ 3 s. Measured worst case today: 28 s (7 sequential calls), ~52 s on hung parses.
- De-duplicate queries (`[query, norm]` at `:84,133`).
- Cache: in-memory LRU plus a small on-disk JSON cache (24 h TTL) so the same dish is not fetched twice.
- Cap response size (read ≤ 1 MB with streaming, abort above).
- Admit failure (12.1) once the deadline passes.
- Tests with a mocked slow/hung/huge/malformed server: returns within the deadline, honest failure, no hang, no crash; same query twice → second call makes 0 network calls.

### 12.5 Product search (Open Food Facts) — wrong-language top hit, auto-load

`app.py:1255-1256` auto-loads `hits[0]` (often a French Skippy for "peanut butter"); the English parser then finds nothing.
- Do **not** auto-load. Show the picker with the top result pre-selected and the language/country of each hit.
- Rank: for an English query prefer hits with `ingredients_text_en` or `lang == en`.
- When a hit is loaded, use its language: pass the OFF `lang`/`lc` as the selected language and route non-English text through the multilingual analysis (Phase 5). A French product must be analysed in French.
- Tests (mock OFF): English query with a French top hit → English hit ranked first or the language is routed correctly; a French-only result → analysed as French, allergens found.

### 12.6 B-M16 — template substring hijacking

`src/food_fetcher.py:230-243,245-252` match `"cream of" in q` and `if key in q`. `cream of tartar`, `cream of rice`, `cream of coconut` → cream soup; `apple pie spice` → apple pie; `pancake mix` → pancake.
- Match on **token boundaries**, longest key first; require all key tokens to be contiguous.
- Cream-soup template only for `cream soup` or `cream of (mushroom|chicken|tomato|celery|broccoli|asparagus|potato|onion|leek)`.
- Non-dish suffix/prefix block list: `spice, seasoning, mix, powder, extract, essence, flavour, flavor, syrup, tartar, starter, kit, filling`. Matching one of these means "ingredient, not dish": fall to the online/unknown flow (12.1), never to a dish template.
- Tests: all 5 failing queries do not match a dish template; `cream soup`, `cream of mushroom`, `apple pie`, `pancakes` still do.

### 12.7 B-L9 — `parse_off`

- `food_fetcher.py:319` `replace("en:", "")` corrupts free text (`"gluten: wheat"` → `"glut wheat"`). Strip only a leading language prefix per comma-separated tag with `^[a-z]{2,3}:`. `en:gluten,fr:lait` → both prefixes removed.
- `:316-318` whitespace-only `ingredients_text_en="   "` must fall through to `ingredients_text`. Strip **before** the `or`.
- `traces` may be a list (`["en:milk"]`): handle str and list (and None).
- Tests for each of the four inputs.

### 12.8 C-M8 — template hijacking on fries/syrup/vegan/dairy-free dishes & `query_themealdb("   ")` crash

- Extend the non-dish suffix/prefix block list in 12.6 with `fries`, `chips`, `cone` so `"waffle fries"` and `"pancake syrup"` never match the Waffle/Pancake templates.
- **Dietary-override guard:** When the query contains a dietary modifier (`vegan`, `dairy-free`, `dairy free`, `non-dairy`, `egg-free`, `gluten-free`, `gluten free`, `nut-free`, `vegetarian`), **do NOT silently return the standard omnivore/dairy/wheat template** (`vegan lasagna`, `vegan carbonara`, `dairy free pancakes`, `non-dairy cream soup`, `gluten free lasagna`). Fall back to online search or honest failure (or return an explicit warning that standard-recipe assumptions do not apply).
- **Guard empty/whitespace input in `query_themealdb()` (`src/food_fetcher.py:167`):** return `None` if `not norm.split()` (fixes `IndexError: list index out of range` on `query_themealdb("   ")`).
- Tests: `waffle fries`, `pancake syrup`, `vegan lasagna`, `vegan carbonara`, `dairy free pancakes`, `non-dairy cream soup`, `gluten free lasagna`, and `query_themealdb("   ")`.

Closed in Phase 8: **A-H7, B-M16, B-L9, C-M8.** Commit `phase 8`.

---
## 13. Phase 9 — Model, cross-reactivity, inference safety, training (closes A-H2, A-H10, A-M5, A-M6, A-H12, A-M10, A-L6, B-L16, B-L17, C-C1, C-H1, C-M6, C-M7, C-L7)

Rules for this phase: **do not run training** (R5). Anything that changes training features, labels, or the generator is marked `[RETRAIN]` in `FIXLOG.md`. After all code is ready, write `RETRAIN.md` for the owner (exact command, expected terminal output sections, what to check afterwards — see 17.3).

### 13.1 Profile-match-only mode (decision 7; needed by Phase 3)

Build this first (minimal version early in Phase 3 if the cocoa tests need it).
- An allergen that is in the KB but has no model support (no training rows): `predict_severity` returns a result with `model_estimate=None`, `level = user's own rating` (default 2 if unrated, marked "unrated"), `mode="profile_match_only"`.
- The card says: "Matched your listed allergen. Severity uses your own rating (no model estimate)." No probabilities, no drivers.
- Cross-links for such allergens come from the alias/family layer (7.5) and the KB.
- Test: cocoa (before retrain), duck, goose → direct match warns with the user's own level; no crash; no fake probabilities.

### 13.2 A-H2 — model artifact is baked for GPU

Every pickled XGBoost booster carries `device='cuda'`; every CatBoost carries `task_type='GPU'` (`training/train_model.py:103-104,119,154`). Inference loads them verbatim (`src/model.py:37-51`). On a CPU-only laptop the ensemble calls (`:165,176`) raise and the results page dies. No library-version metadata is stored.

Fix (code now; new artifacts after the owner retrains `[RETRAIN]`):
1. **Save portable formats, not pickles:** XGBoost → `.ubj`/`.json` via `save_model`; CatBoost → `.cbm` via `save_model`; LightGBM text (already portable). Before saving XGBoost call `booster.set_param({"device": "cpu"})`.
2. **Load for CPU:** `src/model.py` loads with CPU settings; for XGBoost set `device=cpu` after load; for CatBoost load the `.cbm` (GPU-trained models predict on CPU) and never call `set_params` on a fitted model.
3. **Guard every ensemble member:** wrap each member's predict in try/except. A failed member is dropped, the weights renormalise, a warning is logged and shown once in the UI ("Running with N of M models."). If **all** fail → a clear error card, never a dead page.
4. **Metadata:** write `models/artifact_meta.json` with library versions (xgboost, lightgbm, catboost, numpy, pandas, sklearn, python), training device, feature list, dataset hash, git commit, created time, per-file sha256. On load: check the file hashes and warn on a version mismatch.
5. **Pins:** `requirements.txt` already has ranges (Phase 0). Make them match the metadata.
6. **For the artifact that exists today:** add `tools/convert_artifact_cpu.py` that loads the old GPU pickles (needs a CUDA machine) and re-exports to the portable formats. Include it in `RETRAIN.md` as an alternative to a full retrain.
7. Tests: set `CUDA_VISIBLE_DEVICES=""` and mock a CatBoost/XGBoost member raising → app/model still returns predictions; all members failing → error card; metadata hash mismatch → warning. A CI test that no saved artifact contains `cuda` or `task_type='GPU'` in its params.

### 13.3 A-H10 — cross-reaction logic is wrong in both directions

- **One threshold.** Add `CROSS_LINK_THRESHOLD = 0.20` in one module. Use it (with `>=`) for: display (`src/model.py:32,182`), feature counting (`src/pipeline.py:268`, currently 0.25 `[RETRAIN]`), driver labelling (`src/pipeline.py:282`, `src/model.py:106`, currently 0.05–0.1). The 93 pairs sitting exactly at 0.20 must be classified the same way in all three places. Test: assert all three call sites use the constant and the 93 pairs agree.
- **Phantom crosses (249 pairs).** "Possible cross-reaction" requires `link(profile_allergen, target) ≥ CROSS_LINK_THRESHOLD`. The target's own react-chance (dominated by the target food: chestnut 0.367, pollock 0.319 from rice/apple/shrimp/wheat profiles) must **never** create "cross". Those foods are shown as "Not linked to your profile" with the plain general risk if you show one at all. Test: 0 phantom pairs across the full 143×143 sweep; rice/apple/shrimp/wheat profile × chestnut/pollock → not cross.
- **Never-cross allergens (35).** For each allergen with no outgoing link ≥ 0.20 (incl. `chicken_egg` max 0.04, `peanut` 0.15, `soybean` 0.15, `mustard_seed`, `coconut`, `oats`, `rice`): make a **conscious** decision and record it in `docs/cross_reactivity_evidence.md`:
  - Add links only where well-established clinical literature supports them and you can name the source (e.g. egg ↔ other bird eggs, peanut ↔ lupin, wheat ↔ barley/rye). Mark `evidence: cited` only when you can state the source. Do not invent.
  - Otherwise put the allergen on `NO_KNOWN_CROSS` with a comment. The UI then says "No well-established cross-reactions known for this allergen." — not silence.
  - Egg-allergic profiles must produce a documented answer (either a link or the explicit "no well-established cross-reactions" line).
- **Evidence labels.** Of 48 rules, 13 are self-labelled ASSUMED and 18 have no citation (`src/cross_reactivity.py:49-102`, incl. walnut↔black walnut 0.90, goat/sheep/buffalo milk 0.95, barley↔rye 0.50, cow→yak 0.85). Add an `evidence` field to every rule (`cited | assumed | none`). Keep the weights (decision 11). The UI shows a small "limited evidence" tag for `assumed|none`. List all rules with their status in `docs/cross_reactivity_evidence.md`. Delete the two pure inventions (`sesame→chestnut 0.20`) unless a real basis exists; keep `beef→cow_milk` as `assumed`.
- **Group defaults** (`:34-38`: fish 0.50, milk 0.60, crustacean 0.75 for every intra-group pair; ~600 of 709 pairs ≥ 0.50 are fish↔fish from one default). Keep as default but mark those pairs `evidence: group_default` and show "limited evidence"; add a species-level override table where known (e.g. tuna/mackerel vs cod).
- **Milk asymmetry.** cow→camel 0.06 "unrelated" vs camel→cow 0.60 "cross" (`:81,139-146`). A one-way rule only overwrites one direction. Add `symmetric=True` as the default on rules; apply it to the milk family and to mare/donkey milks. Directional rules (`beef→cow_milk`) set `symmetric=False` explicitly. Test: `link(a,b)==link(b,a)` for every symmetric rule; cow↔camel, cow↔mare, cow↔donkey equal.

### 13.4 A-M5 and A-M6

- **A-M5 wording.** Peanut → cashew/almond at link 0.12 currently reads "Not linked to your profile". Use decision 6: weak link → "Weak link (about 12%). Low, not zero. Ask your doctor." Code comment at `src/cross_reactivity.py:67` stays; the threshold is unchanged; the wording changes. Test: peanut profile × cashew shows the weak-link text; peanut × soy (0.05) shows weak or no link per the thresholds; milk × camel (after symmetry) is consistent.
- **A-M6 protein flags vs links.** 222 unordered pairs share ≥ 3 protein families with both links < 0.20 (peanut–soybean share 7, link 0.05; tree-nut–seed pairs share 6 with identical flag sets, link 0.001); 634 ordered pairs share ≤ 1 family with link ≥ 0.5 (all fish = parvalbumin only). Two representations of "related" disagree. Do this:
  1. Write `tools/relatedness_audit.py` → `reports/relatedness_audit.csv` listing every disagreement pair.
  2. Declare the **link matrix the single source of truth for clinical relatedness**; protein-family flags are model features only. Write this in `docs/relatedness_policy.md`.
  3. Fix protein-flag stereotypes that are wrong: tree-nut–seed pairs with identical flag sets (give seeds their own families), chestnut's 2 atypical proteins sitting inside tree nuts, peanut/soy sharing 7 families by group stereotype. Edit `src/allergen_kb.py:133-149` per allergen group where you can justify it; leave a comment per change. `[RETRAIN]` for any change to flags.
  4. Do not change link values in this step.
  5. Test: audit script runs, CSV is generated, and the numbers (222 / 634) are recomputed and printed in the test log.

### 13.5 A-H12 — inference never validates input

Create `src/input_validation.py` with `sanitize_profile(profile) -> (clean_profile, warnings)` and call it at the **top of `predict_severity` / pipeline inference** and in the app. It must reuse the same cleaning rules as training (`src/pipeline.py:180-183`).

- **Rating:** accept ints 1–3 (and numeric strings "1".."3", floats that are whole numbers). Everything else → **unknown** with a warning: `−1`, `"-1"`, `0`, `99`, `2.5`, `True/False`, `"high"`, `None`, `NaN`. `−1` must not become 1 (`pipeline.py:55-59` digits-only regex strips the minus). `"high"` must not crash (`pipeline.py:302` `float(v)`). The UI echoes only the value actually used (`src/model.py:205`, `app.py:725`): "You rated: not set" for unknown.
- **Age:** accept 0–110; outside → unknown + warning (age 999 must not give "Age 999" driver; level 3). Numeric strings parsed. NaN/None allowed.
- **Sex:** case-insensitive map (`male/m`, `female/f`, other/unknown). `"Male"` no longer becomes missing.
- **Eczema / atopic burden / family history:** allowed values only; `eczema=99` → unknown + warning.
- **`is_hidden`:** strict bool parse; the string `"false"` must be False (`pipeline.py:314-316` treats it as truthy → severe risk 0.41→0.68).
- **`known_allergens`** must be a dict; a list or str is coerced (`["peanut"]` → `{"peanut": None}`) or raises a clear `ValueError` with a message — **never** `AttributeError` (B-L17, `model.py:145`).
- Warnings are returned in the result and shown in the UI.
- **Age-18 spike (`age 18 > age 30` on 22/22 swept pairs):** it is a tree artefact at the generator's age bins (`src/allergen_kb.py:289`). `[RETRAIN]` fix: make the generator's age effect smooth (continuous, no cliff at bin edges) and/or use coarse age bands plus a smoothed continuous age feature. Write `tools/model_sweep.py` (the same sweep that found it: 22,400+ predictions, all 20,306 ordered pairs, age/asthma/eczema sweeps). It prints: NaN count, prob-sum errors, level range, 0.435 rule consistency, phantom cross pairs, age 18 vs 30 differences, asthma monotonicity, rating-direction checks. The owner runs it after retraining. Acceptance: no pair where age 18 differs from age 30 by more than a small tolerance.
- Tests (`tests/test_model_cross_v3.py`): every input in the lists above.

### 13.6 A-M10 — accuracy mostly re-learns the generator, probes fail, data issues

1. **Honest reporting.** Put "synthetic data" next to every accuracy number (README, app footer, training summary). The training script also evaluates on an **out-of-formula test set**: a second generator config with different coefficients, noise, and age bins, used for testing only (`training/generate_dataset.py --eval-variant`). Print both numbers. `[RETRAIN]`
2. **Probes.** The shipped model fails 2 of 15 probes (`training/train_model.py:310-311`): `almond=1 → cashew` expected level ≤ 1.85, actual 2.207; P(severe) ≤ 0.25, actual 0.302. Publish the failing probes in the training printout. Fix in two layers:
   - **Training:** add monotone constraints (LightGBM/XGBoost/CatBoost support them) so severity is non-decreasing in the user's own rating of the target and of its linked allergens; add a feature `max_linked_rating` (the highest user rating among allergens with link ≥ `CROSS_LINK_THRESHOLD`, weighted by link). `[RETRAIN]`
   - **Inference guard now** (`src/model.py`, `apply_rating_guard`): for target allergen t not rated by the user, with rated allergens r where `link(r,t) ≥ CROSS_LINK_THRESHOLD`: cap expected level `E ≤ max_rating_r + 0.5` (if link < 0.5) or `+ 0.25` (if link ≥ 0.5); scale `P(severe)` down proportionally when capped. Never raise an estimate. Show the driver "Capped by your own rating of <r> (<n>)". Card keeps "Possible cross-reaction" and the line "Severity can differ between foods. Treat unknown foods with care." The user's own **rating for a listed allergen is never overridden**. Test: almond=1 → cashew E ≤ 1.85 and P(severe) ≤ 0.25; almond=3 → cashew not capped; two rated linked allergens (1 and 3) → cap from the highest.
3. **Data quality.** 52 allergens have < 100 training rows (sorghum 3 reacted rows, donkey milk 14). The generator must produce **≥ 300 rows per allergen** (oversample rare ones) `[RETRAIN]`; the training printout lists rows and reacted rows per allergen and flags any below the floor.
4. **Cleaning report counts.** The asthma counts describe a mid-pipeline file, off by the 217 rows dropped later (`src/pipeline.py:169-175` vs `:191-193`), and the report disagrees with itself (missing 7,823 vs 7,794). Compute all counts from **one** `CleanStats` object, taken at the end, and write the report from it. Test: every number in the report equals a recount of the output file.
5. **Blank ratings.** 2,669 blank profile ratings survive cleaning despite the docstring "bad ratings dropped" (`:80-83`). Decision: blank = "unknown rating", they stay; fix the docstring and report, and make sure features treat them as missing, not 0.
6. **Print all stats in the terminal** during training: data counts, class balance, per-fold/per-seed metrics, per-slice accuracy (asthma × age band × sex × allergen group), worst slice, probes pass/fail with numbers, timings, library versions, device. Keep the existing prints.
7. **Asthma wobble (A-L6).** Add monotone constraint on the asthma feature so react-chance does not dip (0.108→0.106) between levels 0→1. `[RETRAIN]`
8. Keep person-grouped splitting. Do not weaken it.

### 13.7 A-L6, B-L16, B-L17 — model and pipeline smalls

- **A-L6 cosmetics:**
  - Rounded probabilities sum to 0.999/1.001 in ~20% of rows (`src/model.py:200`): round with the largest-remainder method so displayed values sum to 100%.
  - Empty profile → 9 allergens return level 3 + "Severe reaction possible" in general mode; the severe tag must not show in general mode (`app.py:695-697`) — general mode shows generic wording instead.
  - Unknown *profile* allergens silently dropped (`model.py:144-148`) → show "We don't have <x> in our allergen list. It is matched as text only." No more "peanut becomes general-mode level 3 with no hint."
  - Same allergen under two spellings: merge, take the **higher** rating, show a note.
  - Self-link `link(a,a)=0` vs the W-matrix doc (`cross_reactivity.py:4-7,147-148`): keep the numeric behaviour (direct matches are handled separately); fix the docstring to say the diagonal is 0 by design.
- **B-L16:** `pipeline.clean_raw` on an empty or all-invalid dataframe (`:186-187`, `np.array([]) & bool_series`) → guard and return an empty frame with the expected columns (`:195`). Test: empty df with required columns, all-invalid df.
- **B-L17:** `predict_severity` drivers must not include a driver for a missing feature (ghost `Overall atopic burden -0.09` when all flags are None, `model.py:123-130,187-195`). Malformed `known_allergens` (list/str) — see 13.5.

### 13.8 C-C1 — Pandas eats 6,805 non-asthmatic `"None"` strings into `NaN` `[RETRAIN]`

`training/generate_dataset.py:345` encodes 20% of Level-0 (no asthma) rows as `"None"`, which `pd.read_csv()` parses as `NaN` before `pipeline._to_asthma()` runs. This turns 86.2% of all `NaN` asthma rows into disguised Level-0 patients, inflates missingness 8× (2% → 15.8%), inflates prevalence (30.4% → 35.0%), and makes `"Not sure"` (`NaN`) predict nearly identically to Level 0 (`P(sev=3)=0.2747` vs `0.2720`, pop avg `0.2992`).
- **Generator (`training/generate_dataset.py:345`):** Replace `"None"` in `asthma_strings[0]` with `"No asthma"` / `"0"` (only true missingness writes empty string).
- **CSV loaders (`training/train_model.py:476`, `src/pipeline.py:322`, `tools/validate_asthma_data.py:36-37`):** Read raw CSVs with `keep_default_na=False, na_values=["", "NaN", "nan", "null", "NULL"]` so literal `"None"` is preserved as a string and mapped to `0.0` by `ASTHMA_MAP["none"]`.
- **Validator (`tools/validate_asthma_data.py:173`):** Fix Check 8 missingness bounds to match the true generator missing rate (instead of celebrating corrupted 10–22%), and add Check 10 asserting `P(sev=3 | has_asthma=NaN)` matches population average (no MNAR collapse onto Level 0).
- Tests: loading a raw CSV containing literal `"None"`, `""`, and `"yes"` in `has_asthma` produces `0.0`, `NaN`, and `NaN` (counted as legacy) respectively.

### 13.9 C-H1 — Unify `src/model.py:_decide` and `training/train_model.py:decide`

`train_model.py:231` uses `np.where(proba[:, 2] >= t, 2, proba[:, :2].argmax(1))` (never Level 3 below `t`), while `model.py:63-67` falls back to `np.argmax(proba)` — returning Level 3 with `severe_flag=False` when `0.334 ≤ P(L3) < 0.435` is argmax (e.g. `[0.29, 0.31, 0.40]`).
- Extract one shared function `decide_severity(proba, threshold)` imported by both `src/model.py` and `training/train_model.py`:
  ```python
  def decide_severity(proba, threshold):
      if proba[2] >= threshold:
          return 2
      return int(np.argmax(proba[:2]))
  ```
- Test: `proba=[0.29, 0.31, 0.40]`, `threshold=0.435` → both modules return Level 2 with `severe_flag=False`; `proba=[0.25, 0.30, 0.45]` → both return Level 3 with `severe_flag=True`.

### 13.10 C-M6, C-M7 & C-L7 — person consistency, ensemble TreeSHAP, duplicate-canonical profile merge

- **C-M6 (`training/generate_dataset.py:350-375`) `[RETRAIN]`:** Generate infant fractional ages (`age == 0` → `0.3..1.0`) once per person inside `simulate()` (fixing 426 infants with 2–4 different ages across their own rows), and apply demographic missingness masks (`age`, `sex`, `has_asthma`, `has_eczema`, `family_history_allergy`) grouped by `person_id` (fixing 5,778 people with mixed `NaN`/present asthma). Unit test on a small synthetic run (`N_UNIQUE=500` in temp dir) asserting 0 multi-age infants and 0 mixed-`NaN` persons.
- **C-M7 (`src/model.py:187`):** Guard empty `sev_lgb` (never crash with `np.mean([])` → `IndexError`); blend SHAP values across LightGBM + XGBoost (`pred_contribs=True`) + CatBoost (`ShapValues`) using the same `0.35 / 0.35 / 0.30` weights (or clearly label when only a subset contributed). Test empty `sev_lgb` returns valid prediction without crashing.
- **C-L7 (`src/pipeline.py:78`):** When `_clean_profile()` encounters duplicate canonical allergens, never keep a blank over a rating (`"peanut: ; peanut:3"` → `"peanut:3"`) and keep the **higher** (safer) rating when both are rated (`"peanuts:2; groundnut:3"` → `"peanut:3"`). Test both cases.

Closed in Phase 9: **A-H2, A-H10, A-M5, A-M6, A-H12, A-M10, A-L6, B-L16, B-L17, C-C1, C-H1, C-M6, C-M7, C-L7.** Commit `phase 9`.

---

## 14. Phase 10 — Profile entry and resolver (closes A-M8, A-M9, B-M12, B-M13, B-M14, B-M18, B-L19, C-M2, C-M3)

### 14.1 B-M12 — bracketed input with a comma loses the allergen

`src/term_resolver.py:458` splits on commas **before** `clean_term_piece` strips brackets (`:111-114`). `peanut (contains milk, egg)` → two rejected fragments. Strip balanced `()[]{}` content (keep it as a note) **before** splitting on commas, and run the length check (`:108`) **after** the strip. Tests: `peanut (contains milk, egg)`, `peanut (milk, egg)`, `peanut [note, x]` → peanut matched; `peanut (severe)` still works; a short term with a long bracket note is not rejected.

### 14.2 B-M13 — accented, non-Latin, smart-quote terms are rejected before normalisation

`:116-122` validates with `[^a-zA-Z\s\-\'\.]` **before** NFKD stripping. Reorder: NFKC → fold curly quotes/dashes to ASCII → strip accents for Latin → then validate with `all(c.isalpha() or c in " -'.")` (any script). Non-Latin terms go through the multilingual glossary lookup. Tests: `café`, `sésame`, `lácteos`, `crème fraîche`, `devil’s food` resolve; `牛奶` → cow_milk; `арахис` → peanut; digits/symbols still rejected with the existing message.

### 14.3 B-M14 — custom matcher crash and multi-word misses

- `:573` `int(item.get("rating", 2))` raises on `None`. Use one `coerce_rating(value, default=2)` helper (shared with 13.5). A custom allergen with `rating=None` matches with the default and no crash.
- Multi-word custom targets: `:587` needs whitespace between words. Build the regex with `[\s\-_]*` between words and add the glued form; extend typo tolerance to multi-word targets per word (`:604-631`). Tests: target `peanut_butter` matches `peanut butter`, `peanut-butter`, `peanutbutter`, `Peanut  Butter`.

### 14.4 A-M8 + B-M18 — group/profile assembly overwrites and drops choices

Replace the ad-hoc dict handling (`app.py:387-393,579-603`, `src/term_resolver.py:272-282`) with one structure: `profile[allergen] = {"rating": int|None, "sources": {"individual", "group:<name>", ...}}`.
- `resolve_terms("tree nuts, tree nuts")` → one group. `"cashew, tree nuts"` → cashew once with both sources.
- Re-adding a group **merges**; it never overwrites existing per-member ratings.
- Overlapping groups (seafood ⊃ shellfish): one entry per allergen; conflicting ratings → **higher** rating, with a note.
- **Unchecking a group member removes only the group source.** If the allergen is also individually selected, it stays (B-M18: `cashew` selected in Known allergens + tree-nuts group, uncheck `cashew` in the group → it must stay). Fix the exclusion that uses `all_members` while expansion uses `members` (`:579-603`). Test: label `cashew` after that sequence → direct match.
- Sliders: one per active allergen; a group slider sets the default only for members the user has not rated individually. Remove the rule that hides the standalone slider for all group members (`:581-583`).
- **Enrolment rules:** `milk`/`dairy` → cow, goat, sheep, buffalo checked; camel, mare, donkey, yak listed unchecked. `beans` → legume group shown with its members visible and uncheckable. `crustacean`, `mollusc`, `seeds`, `fish` → full groups (Phase 3).
- Tests for each sequence above (AppTest and unit).

### 14.5 A-M9 — profile spelling suggestions protect nobody; mispredict innocents

- **Provisional protection.** A pending suggestion (`matched_keys=[]` by design, `term_resolver.py:390-401`; arms only after a click, `app.py:431-437`) must protect the user right away: the suggested allergen is **provisionally active** (default rating 2, tagged "unconfirmed — treated as your allergen until you answer"). Yes → confirmed. No → removed. Test: `penut`, `milkk`, `sesami` in the profile box → label `peanut`, `milk`, `sesame` warns **before** any click.
- **Multi-word typos get suggestions:** `peannt butter`, `choclate`, `egg whte` (fix each token, then rebuild the phrase). `shellfih` → the **shellfish group** (group lookup must be fuzzy, not exact-only, `:272`; and the vocab mapping `shellfish→shrimp` at `spelling_corrector.py:644-654` must not collapse the group).
- **Protected words in `suggest_name`** (`spelling_corrector.py:787-833` never checks the protected list): `pearl→pear`, `mild→cow_milk`, `bean→besan`, `been→beef`, `core→corn`, `code→cod`, `oath→oats` must **not** be suggested. Use the same protected list as label mode, a 4-letter floor for fuzzy suggestions, and the known-word guard from 8.1.
- **Pending pile-up** (`app.py:343,395,434`): de-duplicate by `(typed, suggestion)` and cap at 10. Re-adding `penut` 20× shows one prompt.
- Tests: all of the above including the protected-word list.

### 14.6 B-L19 — fractional rating parsing

`parse_profile("peanut:2.9")` → NaN but `_clean_profile("peanut:2.9")` → `peanut:3`; `peanut:1e2` → `1.0`. Both use `coerce_rating`: round to nearest whole, clamp to 1–3, reject scientific notation and out-of-range. Same result from both functions. Test the pairs.

### 14.7 C-M2 & C-M3 — US colour additive names in resolver & pending `"Keep as custom"` cap/rating bugs

- **C-M2 (`src/term_resolver.py:96, 117-118`):** Protect `FD&C` before splitting on `&` (so `"FD&C Yellow No. 5"` is NOT split into custom `"fd"` + rejected `"C Yellow No. 5"`), exempt US colour patterns (`(FD&C\s+)?(Yellow|Red|Blue)\s*(No\.?|#)?\s*\d+`) alongside `E\d+`/`INS \d+`, and resolve them via `detector.us_colour_map`. Tests: `Yellow 5`, `Red 40`, `FD&C Yellow No. 5`, `FD&C Red No. 40`, `Blue 1` all resolve to `status == "additive"`.
- **C-M3 (`app.py:435, 440-446, 481-487`):** Enforce `max_custom=15` in `sug_custom_` and `ob_custom_` (if `ck not in other_custom and len(other_custom) >= 15`, show the limit warning and do not add), and preserve the user's existing rating instead of overwriting it back to `2` when an accepted/custom key already exists. Tests (AppTest): 15 customs + Tier-3 `"Keep as custom"` blocked; existing rating 3 + pending accept stays 3.

Closed in Phase 10: **A-M8, A-M9, B-M12, B-M13, B-M14, B-M18, B-L19, C-M2, C-M3.** Commit `phase 10`.

---

## 15. Phase 11 — App and UI (closes A-C4, A-H11, A-M3, A-M7, A-L1, B-H10, B-M17, B-M19, B-L1, B-L2, B-L3, C-H8, C-L1, C-L2)

### 15.1 A-C4 — the promised emergency actions are never shown

README (`README.md:50-52`) promises actions per level. `app.py` has zero hits for "antihistamine" and "911/999/112". Peanut rated 3 + peanut butter → red level-3 card with no guidance in profile mode, cross mode, general mode, and for a custom allergen rated 3 (whose card says "Highest **estimated** reaction" about the user's own rating, `app.py:784`).

- Create `src/guidance.py` (single place for the text). Use these actions (the README's):
  - Level 1: "Oral antihistamine. Monitor."
  - Level 2: "Antihistamine. Close supervision. Oral hydration."
  - Level 3: "Use epinephrine (EpiPen) now and call emergency services: 911 / 999 / 112."
  - Footer line on every card that shows an action: "General information, not medical advice. Follow your own doctor's emergency plan."
- Render the action on **every** card that shows a level: profile, cross, general (no profile), custom allergen. A level-3 result also adds a **red banner at the top of the results** with the level-3 action. For custom allergens use the user's rating wording ("Your rating: 3"), not "estimated".
- **Asthma banner fix** (`app.py:1087-1096`). Today: only Moderate/Severe asthma + any level-3 row, including hypothetical "unrelated"/general rows; the wording is a preventive prompt. New rule: trigger only when the user has Moderate/Severe asthma **and** a real level-3 row (direct match or cross ≥ threshold in the user's profile; never "general"/hypothetical rows). Wording: "Asthma raises the risk of a severe reaction. If symptoms start, use your epinephrine and call emergency services. Talk to your doctor about your emergency plan." A no-asthma user with a level-3 peanut food must still see the level-3 action.
- **Footer:** keep the existing line and add a link/anchor to the guidance text.
- Tests (AppTest, one per path): level 3 in profile/cross/general/custom → text contains "epinephrine" and "999"; level 1 → "antihistamine"; level 2 → "hydration"; asthma banner only for real level-3 rows; a unit test that every level in {1,2,3} has non-empty guidance text.

### 15.2 A-H11 — phone layout (the user's reported problem #2: "not visible properly")

- `layout="wide"` + sidebar expanded on first load (`app.py:57`) covers phones. Use `initial_sidebar_state="auto"` (collapsed on narrow screens).
- The mobile CSS (`app.py:183-186`) only shrinks the logo and hides legend text. Add a real `@media (max-width: 768px)` block that stacks all horizontal blocks: result cards (`:1114-1115`), original/translation (`:880`), scan controls (`:1287`), search row (`:1214,1240`) → **1 column**. Verify the selectors against the installed Streamlit version (`stHorizontalBlock`, `stColumn` / `column`). On desktop, cards stay **2 per row**.
- Streamlit's menu/help is hidden (`app.py:81`, `.streamlit/config.toml`): add a visible **Help / About** entry (a sidebar expander or a header button) with how to use the app, the language picker explanation, and the disclaimer.
- First visit shows three empty boxes (`:809-810` renders nothing). Add an empty-state line per tab: "Type or paste ingredients, then press Check."
- Tests: AppTest checks the empty-state text and the sidebar state; add a CSS test asserting the media-query block exists and targets the column selectors for the installed Streamlit version. Optional: a Playwright script `tools/ui_screens.py` that saves screenshots at 390 px and 1280 px to `reports/ui_screens/` when Playwright is installed.

### 15.3 A-M3 — one bad prediction blanks all results; tags half is in Phase 6

`app.py:1058-1069`: the first `"error"` prediction `break`s the results loop, discarding every other card, and custom-allergen cards are suppressed in that path. Change to: per-allergen try/except; an error becomes an **error card for that allergen only**, the loop continues, and custom cards still render. A genuine peanut warning must always render. Test: mock one allergen's prediction raising → peanut card still present, custom card still present, one error card.

### 15.4 B-H10 — failed or cleared searches/scans leave the old answer on screen

`app.py:1219-1228,1245-1269,1140-1142,1171-1175`: after a failed or empty search/scan the previous ingredients, `checked=True` and cards remain under the error.
- Add `reset_source_state(source)` (clears text, `checked`, results, additive tags, scan state for that source). Call it at the **start** of every search/scan and on query clear. A failure shows only the error.
- Tests (AppTest, mocked fetch): product `alpha` loads `sugar, cocoa` → search `zzzznonexistent` → no old text, no cards; search raises → same; clear the query → same; food `pasta` then `xyz` → same; photo scan success then failure → same.

### 15.5 B-M17 — foreign path never shows possible-allergen prompts

`app.py:988-995` renders prompts only from `spelling_res.possible_allergens`; the foreign branch sets `spelling_res=None` and drops `multi_res.possible_allergens` (`lait, cashw` → possible cashew 0.88). Render `multi_res.possible_allergens` with the same Yes/No component; confirmed ones are added to the check. Test: label language French, text `lait, cashw` → the prompt is shown; Yes → cashew appears.

### 15.6 B-M19 — stale widget state across scans

- Reading radio (`app.py:1355-1378`, `key="ocr_reading_choice"`): put a **scan id** in the key (`f"ocr_reading_choice_{scan_id}"`) so a new scan starts at its own chosen index.
- Diagnostic box (`:1379-1381`, `key="ocr_raw_disp"`): key by scan id (or set the value directly), so it never shows the previous scan's text.
- Matching products dropdown/hits (`:1143-1175,1375-1378`): clear `hits` and `hit_pick_scan` on **every** new scan result, including empty-ingredient, error and front branches; clicking **Use this reading** on an alternate reading clears or recomputes the product binding.
- Tests: scan A (3 readings, pick index 1), scan B (chosen index 0) → preview, box and button all agree; `milk, sugar` then `soy, egg` → diagnostic box shows `soy, egg`; stale dropdown cleared.

### 15.7 A-M7 (session half)

- Ignored "Did you mean?" suggestions accumulate unbounded (`app.py:343,395,434`): de-duplicate and cap (shared with 14.5).
- Confirmed/ignored spelling sets reset only on source load (`:651`), not when the user edits the text; a confirmed allergen stays injected in later unrelated checks (`:975-982`). Key the sets to the normalised text hash, and clear them on manual edit (`on_change`). Test: confirm `penut` → edit text to something unrelated → Check → no injected peanut.

### 15.8 Small UI items (B-L1, B-L2, B-L3, A-L1)

- **B-L1 — RTL box style.** `app.py:883-886` emits `dir="rtl" style=…` then a second `style=…`; browsers ignore the second. Merge into one `style`. Test: the generated HTML has exactly one `style` attribute for RTL and LTR.
- **B-L2 — grammar.** `app.py:783`: "Contains 1 of your allergen" → proper plural handling ("1 of your allergens" / "N of your allergens"). Test 1, 2, 5.
- **B-L3 — unescaped Markdown.** Add `md_escape()` (escape `* _ [ ] ( ) # > \` | ~`) and apply it at: `app.py:417,423` (rejected-input warning), `:1157` (low-confidence words), `:1166,1168` (matched product name/brand in `st.success`), `:1173-1175` (candidates), `:1226` (food name note), `:1264-1265` (search suggestions), `:1343-1353` (scanner detail captions). Test: product name `**Evil** [link](https://example.com)` renders as literal text. Raw-HTML cards already escape — keep a test.
- **A-L1 accessibility:**
  - Contrast: white on `#2ECC71` (2.1), `#F39C12` (2.19), `#27AE60` (2.87) (`app.py:679-683`) → pick colours that give ≥ 4.5:1 for the text on them (darker fills or dark text). Footer disclaimer (4.36, 0.80rem italic, `:167-170`) → ≥ 4.5:1 and non-italic. Focus outline (2.3, `:180`) → ≥ 3:1. Add a contrast test that computes the ratios from the CSS values.
  - Headings are `<div>`s (`:91-100,290,1201`) → real `<h1>/<h2>` elements.
  - Hidden labels (`label_visibility="collapsed"`, `:1215,1241,1307,1310`) → visible labels or `aria-label`s.
  - Remove buttons are bare "✕" (`:501,535,554,573`) → `aria-label="Remove <name>"` and a `help` text.
  - Driver bars: add `role="meter"` / `aria-valuenow` semantics (percent text stays).
  - External Google Fonts (`:75`) shift layout offline → add a local font-stack fallback with `font-display: swap` and `size-adjust` where possible.
  - Search buttons look redundant because tabs auto-search on typing (`:1219,1245`) → label them "Search again" or remove them; keep one clear path.
  - Keep what is good: `:focus-visible` outline, `prefers-reduced-motion`, the severity `aria-label`.

### 15.9 C-H8, C-L1 & C-L2 — multilingual plumbing, raw Markdown inside HTML div, duplicate prompts & `ignored` bug

- **C-H8 (`app.py:838-844, 905-915`):**
  - Set `"hidden": (hit.kind != "direct")` instead of hardcoded `False` so foreign traces/derived hits pass `is_hidden_allergen_flag=1` to the severity model just like English ones.
  - Pass `structured_tags=S["tags"]` into `analyze_multilingual_label(...)` so OFF additive tags work on foreign products.
  - Run `tr.match_custom_allergens()` on **both** `multi_res.original_text` AND `multi_res.translated_text`, deduplicating hits by custom key.
  - Tests: foreign trace passes `is_hidden_allergen=True`; foreign product with `en:e102` structured tag surfaces tartrazine; custom allergen in original foreign text matches even if omitted from translation.
- **C-L1 (`app.py:924-935`):** Replace Markdown `**...**` and `*...*` inside the raw HTML `<div>` spelling-fixed banner with proper HTML `<strong>...</strong>` and `<em>...</em>` so no literal asterisks render. Test HTML contains zero `**`.
- **C-L2 (`app.py:985-996`):** Deduplicate `unhandled_possibles` by `canonical_key` (repeated `"cashw, cashw"` renders one prompt, not two), and **never** let `ignored` pop a direct/parsed allergen out of `found` (`ignored` must suppress only unconfirmed possible candidates!). Test both cases.

Closed in Phase 11: **A-C4, A-H11, A-M3, A-M7, A-L1, B-H10, B-M17, B-M19, B-L1, B-L2, B-L3, C-H8, C-L1, C-L2.** Commit `phase 11`.

---
## 16. Phase 12 — Docs, benchmarks, reports (closes A-M11, A-L8, B-H8, B-H9, B-M1, B-M22, B-M23, B-L4, C-L10)

Rule for this whole phase: **no number or pass/fail status is typed by hand.** Reports are generated by scripts from measured data. A status column is computed from the number and the target; it can turn red.

### 16.1 A-M11 — numbers in the docs do not match the data

- **Create `tools/count_claims.py`** that counts, from the real files: languages (19), allergens in the KB, protected words, OFF concepts, additives (and tiers), typed aliases, tests collected, glossary records per language, glossary **allergen** coverage (N of total allergens), glossary harmless share, group aliases vs groups. It writes `docs/CLAIMS.md`.
- Fix the README everywhere: "18 languages" → the real number (19 today); badge, body, table, picker text, glossary and statement-phrase files must agree.
- Per-language glossary claims (`README.md:213-231`) are inflated for 13 of 19 languages (bn 1,420+→374, hi 1,510+→427, ur 1,120+→228, ar 2,180+→961, pt 2,520+→1,904, tr 1,430+→775, ru 2,150+→1,415, ja 2,380+→1,361, ko 1,490+→884, th 1,210+→557, id 1,650+→642, ms 1,380+→452, zh-CN 2,240+→98, zh-TW 2,190+→83). After Phase 5 these counts change: **generate the table from the data**, never type it.
- Say plainly in the README: glossary allergen coverage is N of M allergens; the rest rely on translation + the English parser.
- "25 group expansions" = 25 aliases for 8 groups → say what it is.
- Spelling-vocab metadata says "148 canonical allergens" (actual 143 before v3; after v3 the real count) → generate it.
- Test badge "146 Passed (100%)" presents a collection count as a pass rate → replace with a badge generated from a real test run (passed/failed/skipped), or a plain "N tests" text.
- Keep what was exact (credit): allergen count, protected words, OFF concepts, additives, aliases, asthma mapping, LOSO metrics — they are regenerated, so they stay exact.
- **Test (`tests/test_docs_claims.py`):** parses the README for these numbers and fails when they differ from `docs/CLAIMS.md`.

### 16.2 A-L8 — data/code drift

- Runtime never reads `bigram/frequency_dictionary.txt` (the corrector loads embedded copies; editing the `.txt` silently does nothing). Add `tools/build_spelling_dicts.py` that rebuilds the embedded copies from the `.txt` files, and a test that fails if they differ.
- `openfoodfacts_ingredients.json` is now used in Phase 5 (harmless vocabulary) — confirm it is wired.
- Create `data/README.md` that labels every data file as `runtime`, `build-time`, or `reference-only` (the spelling benchmark dataset, raw CSV, cleaning report are reference-only). Remove files that are truly dead after checking nothing imports them.
- Keep the clean glossary hygiene (zero conflicts, zero allergen∩harmless overlaps): add these as tests so they stay clean after your Phase 5 data additions.

### 16.3 B-H8 — spelling benchmark reports mark a failed target as met

`reports/spelling_benchmark_report.md:13` says "Silent Miss Rate (Held-out) ≤ 3.0% … 6.2% ✅ Target Met". README `:593` and `reports/spelling_final_report.md:21` say "✅ Acceptable under cost rule" for the same 6.2% vs ≤ 3.0%. `reports/spelling_final_report.md:64-66` claims Precision 100% for clean/1-edit/2-edit; the JSON says end-to-end 1-edit precision **58.82%** (TP 20, FP 14, recall 90.91%) and 2-edit **54.29%** (TP 19, FP 16, recall 86.36%). The statuses are hardcoded (`tools/spelling_benchmark.py:432-437`).

- Compute status = `PASS` if `measured ≤ target` (or `≥` for recall/precision) else `FAIL`, in code. No hardcoded `✅`.
- Compute **precision** for clean, 1-edit and 2-edit end-to-end (the clean row was never computed or saved); write it into the JSON **and** the Markdown report.
- Regenerate the reports from the JSON. Remove "Acceptable under cost rule" unless the cost rule is written in the code and the report prints the cost numbers behind it.
- After Phase 4 the real numbers will move (the phonetic fix should cut false positives). Report what you measure. If a target still fails, the report shows FAIL and `KNOWN_LIMITS.md` lists it.
- Test: a fake JSON with a failing number produces a `FAIL` row.

### 16.4 B-M1 — the spelling benchmark measures the wrong thing

`tools/spelling_benchmark.py`:
- `:293-307` adds `res.possible_allergens` (unconfirmed prompts, never applied) to the detected set, inflating false positives. Report them **separately** (prompted vs applied).
- Ground truth omits valid KB allergens present in the labels: label 1 has onion/tomato; label 2 has rice/palm_oil and extra tree nuts (the parser returns all 8–10 tree nuts for "Tree Nuts" while expected has 3); label 2's "also handles fish and egg" has fish missing; label 0 typo 2 detects `chicken_egg` through the lecithin/butter path. Re-derive each label's true expected set by reading the label text; fix the ground truth.
- The dataset has a `run_together_set` of 12 cases never evaluated → evaluate them and report.
- `scanned_metrics` is computed and saved (17/17) but omitted from the Markdown → include it.
- The table says "Held-Out Words (20%)" but shows 48/150 cases = 32%. The vocabulary split is 321/1602 = 20% but held-out targets include 5 words also in `train_words` (`gluten`, `prawn`, `prawns`, `semolina`, `shrimps`), and 40 held-out vocabulary words are in the protected list. The split is tagged by target, not hidden from the corrector. Build the corrector for this evaluation with a vocabulary that **excludes** the held-out words, remove the overlap, and print the true percentages.
- Code drift: a rerun gives train `possible=3, silent=6` vs the checked-in JSON's `possible=2, silent=7`, latency 0.08/1.49 ms vs 0.13/2.59 ms. Regenerate and commit the JSON from a clean run; add a note of the machine and date.

### 16.5 B-H9 — translation benchmark and final report claim what was never measured

`tools/translation_benchmark.py`:
- `BENCHMARK_CASES` (`:45`) has 22 labels across 15 languages; missing `en, ko, ms, zh-TW`. Build the suite to cover **all 19 languages**, **≥ 8 labels per language**, including compounds/particles/clitics, may-contain, free-from, one-char allergens, mixed punctuation, the 29 wheat staples, and unspaced scripts.
- Route B is never measured: `route_b_correct` is computed (`:262,302`) but never used; `rb_hit` reuses the fused result (`:298`), so `overall_ra_recall`, `overall_fused_recall` and `overall_fused_precision` are all 96.47%, and the report claims Route A precision 100% while 3/85 misses exist. Measure Route A, Route B and fused **separately**. When Route B is not independent (shares the glossary, Phase 1), the report says "n/a — shares glossary".
- "Unreadable Image Safe Leakage 0%" is not measured: the safety suite has 6 text cases and **no image test**. Add image cases built with `tools/make_synthetic.py` (blur, glare, rotation, foreign scripts, gibberish, wrong-language pick). Leakage = fraction of unreadable inputs that end `VERIFIED` (target 0).
- Per-language status is always "✅ Passed" (`:360-376`) even for de = 75%, ru = 80%. Compute it from the target.
- The 77.3% VERIFIED / 18.2% PARTLY / 4.5% COULD_NOT_VERIFY claim ("100+ tests") has no script or JSON behind it → generate from the suite, or delete.
- Final-report latency 72.93 ms vs benchmark/JSON 68.47 ms (rerun 72.32 ms): write the measured value from the script only.
- Final report line 96: Bengali review sheet "Lists all 1,420 Bengali terms"; actual `reports/bengali_review_sheet.md` has 140 table rows (the bn glossary has 374 records: 129 reviewed + 245 unreviewed OFF; 234 `ingredient_not_allergen` entries excluded). Fix the text to the real counts, and generate the sheet from the data so the claim and the file cannot drift.
- Engine comparison table (Glossary 98.2%/0.4 ms, Opus 94.1%/180 ms, NLLB 95.0%/450 ms, Argos 89.4%/120 ms) has no support; NLLB and Argos are not implemented. Delete NLLB/Argos rows. Keep only engines the benchmark really ran (decision 13).
- "Neural Option integrated" — true only after 9.9 and only when the optional requirements are installed; say so exactly.

### 16.6 B-M22 — stale spelling thresholds and field names

`docs/spelling_modes_and_thresholds.md` says 0.72/0.70, margins 0.15/0.12, prior floor 100.0, scanned adjacent key cost 1.0; `SpellingConfig` (`src/spelling_corrector.py:42-68`) has 0.68/0.65, 0.12/0.10, floor 250.0. The doc names `adjacent_key_cost`, `standard_edit_cost`, `auto_apply`; the code has `cost_adjacent_key`, `cost_base_edit`, and no `auto_apply`. The doc and `spelling_corrector.py:4` reference `docs/04_spelling_correction.md`, which does not exist.
- **Generate the threshold table from `SpellingConfig`** with a script (`tools/gen_spelling_doc.py`) and a test that fails on drift.
- Fix field names; remove `auto_apply` claims; fix the dead reference (create the doc or point to the real file).

### 16.7 B-M23 — leaked internal prompt and stale reports

- `docs/photo_improve.md` ("AllerScan photo scanning: instructions for the coding agent") tells a coding agent to make a git branch, save backups, expects 24 tests, references `allerscan_4/`, `docs/05_ingredient_translation.md`, `docs/04_spelling_correction.md`, `docs/01_asthma_levels.md`. README `:381` calls it a "Photo scanner specification & verification checklist".
  - Move it to `docs/archive/photo_improve_internal.md` with a banner "Internal build prompt. Historical. Do not follow." **or** replace it with a real photo-scanner spec generated from the current code (inputs, modes, states, thresholds). Fix the README line either way. Remove dead paths.
- `reports/audit_report.md` and `reports/baseline_report.txt` describe old behaviour and numbers (N = 49,298 vs current 49,322; "Not sure"/safety notice absent). Move to `reports/archive/` with a banner "Historical (pre-v3)", and list them as historical in the README reports list.
- Stale test counts (spelling final says 126; photo prompt says 24; real suite 146+) → generated by `count_claims.py`.

### 16.8 B-L4 — README promises controls that do not exist

`README.md:189` "instant undo toggle" for confident spelling corrections (no such code); `:237` and `:324` "Editable original foreign text" / "Side-by-Side Original Foreign & Translated Text Editor" (`app.py:883-888` renders a static escaped div). Decision 12: **delete those claims.** Add a test that greps the README for those phrases and fails if they come back without matching code.

### 16.9 C-L10 — `docs/asthma_specification.md` numerical contract contradicts `training/generate_dataset.py`

`docs/asthma_specification.md` claims latent shifts `+0.18 / +0.42 / +0.75`, nut interaction shifts `0.08 / 0.16 / 0.28`, cross-reactivity boosts `+0.06 / +0.12 / +0.20`, and sex multipliers `1.12x / 1.15x`, while `training/generate_dataset.py` actually uses `0.07 / 0.16 / 0.32`, `0.035 / 0.07 / 0.12`, `0.05 / 0.10 / 0.18`, and `1.08 / 0.92`.
- Reconcile `docs/asthma_specification.md` with the actual `generate_dataset.py` constants (or generate the parameter table from `generate_dataset.py` constants) and add a drift check in `tests/test_docs_claims.py`.

Closed in Phase 12: **A-M11, A-L8, B-H8, B-H9, B-M1, B-M22, B-M23, B-L4, C-L10.** Commit `phase 12`.

---

## 17. Phase 13 — Final verification and handover

### 17.1 Replay everything

1. Run the full test suite. Run `tools/flaw_battery.py`. Every row must be PASS.
2. In `tools/flaw_battery.py`, include **every repro string** from all three reports' appendices ("Direct re-verifications", the evidence tables, every code block). One row per string, grouped by ID, with the old result and the new result.
3. Run the golden baseline (section 2) one more time.
4. Run `tools/check_env.py` in a **clean venv** built from `requirements.txt` only (fresh install test, A-H1). The app must start; `streamlit run app.py` must boot with the health endpoint OK.
5. Run the app headless (AppTest) for all three tabs + profile form, with the toggles in both states.

### 17.2 Acceptance targets (from the scoreboards)

| Feature | v2 measured | v3 target |
|---|---|---|
| Dangerous foods caught | 20/20 | 20/20 (protected) |
| Safe foods not flagged | 9/9 | 9/9 (protected) |
| Gibberish / fake-language / glare / foreign-on-Auto → "verified" | verified | **0 cases verified** |
| `free from milk, contains milk`, `free from milk but contains peanut` (5 languages) | `{}` verified | milk / peanut found |
| Cocoa family (typo box, label, family warnings) | 0% | 100% |
| Generic English `fish` with fish profile | 0/6 | 6/6 |
| 29 basic wheat-food words, 5 languages | 5/29 | 29/29 |
| Typed translator auto-detect, 6 allergens × 19 languages | 90/114 | ≥ 112/114 |
| Typed translator, known language | 114/114 | 114/114 (protected) |
| German compounds / Turkish suffix / Arabic prefix / Korean particle | 7/12, 7/10, 0/6, miss | 12/12, 10/10, 6/6, all found |
| 1-char CJK/Korean allergens in sentences | missed | found |
| Non-Russian Cyrillic, Urdu words without special letters | verified safe | not verified-safe / 11/11 Urdu words found |
| Unspaced-script collisions (7 repros) | 7/7 wrong | 0 wrong |
| Plant milks / non-dairy butters (9 cases) | 9/9 false cow's milk | 0 false |
| E-number + space + word (`E102 sugar`) | 0% | 100% |
| Additive native names (de/ar/bn/hi) | 0/4 | 4/4 |
| Foreign additive negation (5 cases) | 5/5 wrong | 5/5 right |
| Spelling: 8 real words rewritten | 8/10 | 0/10 |
| Photo: contains/facility statements kept | 0/6 | 6/6 |
| Photo: multi-photo merge order independent | 2/2 lose allergens | identical sets in all orders |
| Photo: low-confidence scanner state respected by app | green verified | never green |
| Barcode: sizes 130–330 px only; Code128 never | window only | all sizes, frame-filling, Code128 |
| Failed barcode lookup labelled barcode/100 | yes | never |
| Dish fetcher: unknown dish "✓ Found" | yes | honest failure |
| Dish fetcher: wrong-dish hits (margherita, sushi, `a`) | accepted | rejected |
| Dish fetcher worst-case latency | 28 s | ≤ 8 s total |
| Template hijack (`cream of tartar`, etc.) | 5/5 wrong | 0 wrong |
| Phantom cross pairs | 249 | 0 |
| Never-cross allergens | 35 silent | each decided and documented |
| Milk asymmetry | Δ 0.54 | 0 |
| Level-3 emergency guidance shown | 0% | 100% on every path |
| Inputs: rating −1, "high", age 999, `is_hidden="false"` | wrong/crash | safe |
| Almond=1 → cashew probe | E 2.207, P3 0.302 | E ≤ 1.85, P3 ≤ 0.25 |
| Phone layout | sidebar covers, no stacking | collapsed sidebar, 1 column ≤ 768 px |
| README numbers vs data | many wrong | all generated, test-enforced |
| Test suite | 145 passed + 1 fail | all pass, plus the new tests |
| Raw CSV asthma `"None"` parsing (`allergy_raw_50k.csv`) | 6,805 rows eaten as `NaN` (86.2% MNAR) | 0 rows eaten; `P(sev=3\|NaN)` ≈ pop avg `[RETRAIN]` |
| Unreadable noise (`"%%#$@ *&^ ~~~"`) & `COULD_NOT_VERIFY` + unrelated allergen in `app.py` | green safe verdicts | **0 green safe verdicts** |
| Multi-component / bilingual photo labels (4 repros) | 0/4 keep first list | 4/4 preserve both sections |
| Self-negating glossary allergen terms | 16 self-negated | 0 self-negated, 0 self-miss |
| `model._decide` vs `train_model.decide` & `severe_flag` | Level 3 with `severe_flag=False` | 100% consistent (`severity_score==3` iff `severe_flag`) |
| Thai `ไม่มีนม` / Japanese `を含む` photo `WARN_RE` | sliced/reversed | preserved accurately |
| Additive self-match (`additive_warnings.json`) & multi-item negations & `Equal`/`PES` | 11 misses, 7/7 leak, 2 false alarms | 0 misses, 7/7 negated, 0 false alarms |
| Hyphenated typos (`whaet-flour`, etc.), `check_split_pair` false joins, double-plural garbage | 0/4 fixed, false joins, 326 garbage words | 4/4 fixed, 0 false joins, 0 garbage words |
| `name_mapping.json` synonym self-match (`half and half`, `whelks`, `surimi`), `;`/`-` trace, vegan/multi-word `-free` | 35 broken, trace leaks, false direct alerts | 100% self-match, 0 trace leaks, 0 false alerts |
| Non-cow milks in glossary & cascading translator output | 14 mis-mapped, `"english english walnut"` | 0 mis-mapped, 0 cascade corruptions |
| Synthetic generator person consistency | 426 multi-age infants, 5,778 mixed-`NaN` persons | 0 multi-age infants, 0 mixed-`NaN` persons `[RETRAIN]` |
| `scan_diagnose.py` low-conf box color / `tune_easyocr.py` keys / `asthma_specification.md` | BLUE boxes, crashing keys, >2× doc drift | RED boxes, valid keys, 0 doc drift |

### 17.3 Owner handover (`RETRAIN.md`)

Write it for the owner, in plain words. Contents:
- The list of `[RETRAIN]` items (including `C-C1` asthma `None` parsing and `C-M6` person-level consistency) and why each needs a retrain.
- The exact retrain command(s) and expected terminal sections (data counts, per-allergen rows incl. new allergens, per-fold/seed metrics, slice accuracy, out-of-formula accuracy, probes with numbers, timings, versions, device).
- Post-retrain checks: `python tools/model_sweep.py`; probe results (almond→cashew); age 18 vs 30; asthma monotonic; phantom cross = 0; artifact portable format and `artifact_meta.json` present; CPU test (`CUDA_VISIBLE_DEVICES=""`).
- The alternative path: `tools/convert_artifact_cpu.py` to make the existing model CPU-safe without retraining.
- Which behaviours change after retrain (profile-match-only cards for cocoa/duck/goose become model-backed).

### 17.4 Reports and records

- `reports/v3_fix_report.md`: one table per scoreboard row, v2 number vs v3 number, generated by the battery.
- `FIXLOG.md` complete (every ID, status, files, test). `KNOWN_LIMITS.md` honest (native-review gaps per language, retrain-dependent items, anything not fully fixed and why). `CHANGELOG.md` v3 entry. README refreshed (generated numbers, install steps, how matching works, brand-line note, synthetic-accuracy note).
- Tag `v3.0.0-rc1` locally. Do not push. Do not merge to main.

---

## 18. The five problems she reported originally → where each is fixed

1. **"Other allergen" spelling (`coco` ≠ cocoa), direct-match instead of protein/family match, cocoa allergy silent on chocolate** → **A-C3** (7.5), A-M9 (14.5), B-M14 (14.3), B-M13 (14.2), B-M12 (14.1), C-M2/C-M3 (14.7), C-H6 (7.8), A-H10/A-M6 (13.3–13.4 family and link logic).
2. **"Working nicely, need to change UI approach as it is not visible properly"** → **A-H11** (15.2), A-L1 (15.8), B-L1 (15.8), B-H10 (15.4), B-M19 (15.6), C-L1/C-L2 (15.9).
3. **"Improved the spelling mistakes but not robust"** → **B-H7** (8.1), **C-H5** (8.7), **C-H9** (8.8), C-L6 (Phase 0), A-M9 (14.5), A-M7 (8.6, 15.7), A-M12 (8.5, 7.7), A-L2/A-L3 (8.3–8.4), B-L20 (8.2), B-H8/B-M1 (16.3–16.4).
4. **"Translator for text working great. Later need to upgrade for pic scan"** → **A-C1 + B-C3 + C-C2 + C-C3** (Phase 1), **C-C5** (6.4), A-H3/A-H4/B-C2/B-H4/B-H5/B-H6/C-M4/C-M5 (Phase 5), **C-C4 + C-H2** + C-L3/C-L4/C-L5/C-L8/C-L9 + A-M15/A-M16/B-C4/B-H1/B-H2 (Phase 7).
5. **"app.py design fix"** → **A-C5** (Phase 0), **A-C4** (15.1), **C-C2/C-C3** (5.8), **C-H8/C-L1/C-L2** (15.9), C-M3 (14.7), A-H11 (15.2), A-M3 (15.3 and 10), B-M17 (15.5), plus the accessibility items.

---
## 19. Master ID list (seed `FIXLOG.md` with exactly these rows)


### flaws.md — 42 items

| ID | Flaw (short title) | Phase |
|---|---|---|
| A-C1 | The "verified safe" stamp can be earned by gibberish — typed text, photos, any language | 1 |
| A-C2 | One "free-from… milk" anywhere deletes a real "contains milk" elsewhere | 2 |
| A-C3 | Cocoa and chocolate do not exist in the allergen system | 3 |
| A-C4 | The promised emergency actions are never shown to the user | 11 |
| A-C5 | Crash: results page dies when spelling-fix meets additives | 0 |
| A-H1 | A fresh install following the README crashes on startup | 0 |
| A-H2 | The shipped model is baked for GPU; CPU-only machines likely crash | 9 |
| A-H3 | Auto language detection sends half the world's labels to the wrong language | 5 |
| A-H4 | Real-world foreign words systematically miss (compounds, clitics, particles) | 5 |
| A-H5 | E-number + space + word = silently lost (additives) | 6 |
| A-H6 | Everyday concept words collapse or phantom-fire | 3 |
| A-H7 | The dish fetcher: fabricated ingredients, wrong-dish recipes, wrong protein | 8 |
| A-H8 | Wrong-food mappings and generic-word landmines in the English parser | 3 |
| A-H9 | Refined oils all fire direct/high — and palm oil is an allergen | 3 |
| A-H10 | Cross-reaction logic points both ways wrong | 9 |
| A-H11 | Phone layout is desktop-first ("not visible properly") | 11 |
| A-H12 | Inference never validates rating/age/flags — wrong-direction and crash paths | 9 |
| A-M1 | "Contains no X" negation fails in the allergen parser and 5 languages of the fusion path | 2 |
| A-M2 | May-contain precedence depends on punctuation | 2 |
| A-M3 | Open Food Facts additive tags are silently dropped; one bad prediction blanks all results | 11 |
| A-M4 | Mixed-language and romanised labels lose allergens | 5 |
| A-M5 | Peanut→cashew/almond shown as "unrelated" (threshold/product decision) | 9 |
| A-M6 | Protein-sharing and link strength contradict each other wholesale | 9 |
| A-M7 | "Check spelling" toggle is ignored on multilingual and photo paths; session state leaks | 11 |
| A-M8 | Group/profile assembly can silently overwrite individual choices | 10 |
| A-M9 | Profile-box spelling suggestions protect nobody until clicked — and mispredict innocents | 10 |
| A-M10 | The 88.7% accuracy mostly re-learns the data generator's own formula | 9 |
| A-M11 | Docs numbers vs reality | 12 |
| A-M12 | Unicode breaks allergen words; glued words mishandled | 4 |
| A-M13 | Translator number handling corrupts values (allergens unaffected) | 5 |
| A-M14 | Fusion provenance overstates independence; spelling invents allergens | 1 |
| A-M15 | Photo side: correct scans stamped unreliable, 1-char errors stamped verified | 7 |
| A-M16 | Barcode shortcut only works in a narrow size window; Code128 never | 7 |
| A-M17 | Wrong rescue instructions; dead-ish safety wiring | 0 |
| A-L1 | Contrast & text size | 11 |
| A-L2 | Perf claim breaks under abuse | 4 |
| A-L3 | Spelling small change | 4 |
| A-L4 | Trace-vocabulary gaps (over-warn as direct) | 2 |
| A-L5 | Additive residue | 6 |
| A-L6 | Model cosmetics | 9 |
| A-L7 | Photo/app smalls | 7 |
| A-L8 | Data/code drift | 12 |

### flaws2.md — 57 items

| ID | Flaw (short title) | Phase |
|---|---|---|
| B-C1 | Generic English "fish" matches nothing — and a fish profile gets a green safe verdict | 3 |
| B-C2 | Translator deliberately skips harmless glossary entries, so basic wheat foods are stamped VERIFIED safe | 5 |
| B-C3 | The app throws away the scanner's low-confidence warning and re-verifies the same text as safe | 1 |
| B-C4 | Photo ingredient extraction silently drops common "Contains…" and facility-warning statements | 7 |
| B-H1 | Multi-photo merging is order-dependent and can drop the back label's allergens | 7 |
| B-H2 | The 160-character warning window truncates and corrupts long allergen warnings | 7 |
| B-H3 | "Use this reading" discards the cross-reading uncertain-trace warning | 7 |
| B-H4 | All Cyrillic text is detected as Russian with 0.96 confidence and verified safe | 5 |
| B-H5 | Unspaced Thai/Chinese/Japanese matching creates cross-allergen false positives and corrupted translations | 5 |
| B-H6 | Urdu auto-detection misses 24 of 64 Urdu allergen terms because they lack the eight "distinctive" letters | 5 |
| B-H7 | Spelling phonetic candidates bypass edit-distance limits and rewrite real words into allergens | 4 |
| B-H8 | Spelling benchmark reports falsely mark a failed safety target as met and claim 100% precision | 12 |
| B-H9 | Translation benchmark and final report claim coverage, Route B precision and image safety that were never measured | 12 |
| B-H10 | Failed or cleared searches/scans leave the previous ingredients and allergen verdict on screen | 11 |
| B-M1 | The spelling benchmark's evaluation itself is misaligned, so its numbers measure the wrong thing | 12 |
| B-M2 | `in_glossary_agreed()` returns True on any overlap, contradicting its own 50% rule | 1 |
| B-M3 | Malay labels are classified as Indonesian when trigger words are present | 5 |
| B-M4 | CJK full stop `。` and Urdu `۔` are not normalized/split; clauses merge and allergens degrade or vanish | 5 |
| B-M5 | Non-English additive names are missed; the Bengali test only passes because E211 is also present | 6 |
| B-M6 | Additive negation and trace rules are English-only, so foreign free-from additives are falsely flagged | 6 |
| B-M7 | Arabic harakat and tatweel are not normalized; vocalized milk is missed and verified safe | 5 |
| B-M8 | The multilingual path falsely flags plant milks and non-dairy butters as cow's milk | 5 |
| B-M9 | Additive fuzzy matcher falsely flags unrelated chemicals as sulfites or aspartame | 6 |
| B-M10 | Structured-tag-only additive matches are marked `is_trace=True` | 6 |
| B-M11 | Additive "May contain: sulphites" is not recognized as a trace | 6 |
| B-M12 | Bracketed user input containing a comma loses the allergen entirely | 10 |
| B-M13 | Resolver rejects accented, non-ASCII and smart-quote terms before normalization | 10 |
| B-M14 | Custom allergen matcher crashes on `rating=None` and misses hyphen/glued multi-word targets | 10 |
| B-M15 | Newlines inside trace statements misclassify allergens as direct or derived | 2 |
| B-M16 | Culinary template substring matching hijacks unrelated condiments and spices | 8 |
| B-M17 | The foreign/multilingual path silently drops possible-allergen prompts | 11 |
| B-M18 | Profile assembly drops an independently selected Known allergen when unchecked from a group | 10 |
| B-M19 | Scan reading and matching-product selection state goes stale across scans | 11 |
| B-M20 | Failed barcode lookup falls through to text search and is mislabeled as a 100% barcode match | 7 |
| B-M21 | Language-mismatch warning in `scan_photo` is unreachable; forced wrong-language OCR verifies safe | 1 |
| B-M22 | Spelling mode/threshold docs are stale and reference nonexistent config fields and a missing doc | 12 |
| B-M23 | An internal coding-agent prompt is left in docs; README calls it a spec; old paths/reports are stale | 12 |
| B-L1 | RTL Arabic original text loses its box styling | 11 |
| B-L2 | Singular grammar error in the verdict headline | 11 |
| B-L3 | Untrusted OCR/OFF/query text is interpolated unescaped into Markdown UI | 11 |
| B-L4 | README promises UI controls that do not exist | 12 |
| B-L5 | `statement_phrases.json` headers are dead data; hardcoded header regex omits documented headers | 5 |
| B-L6 | Bengali E-number prefix misses a colon with no space | 5 |
| B-L7 | Glossary maps barley gluten to wheat | 3 |
| B-L8 | Neural translation model IDs are wrong for Chinese/Japanese and the claimed startup diagnostic is absent | 5 |
| B-L9 | `parse_off` corrupts free-text traces, drops whitespace-only English fields, and crashes on list traces | 8 |
| B-L10 | Barcode-only early return lacks fields the app reads | 7 |
| B-L11 | Malformed image/barcode inputs throw uncaught exceptions | 7 |
| B-L12 | White packaging is falsely flagged as glare | 7 |
| B-L13 | `tools/scan_diagnose.py` ignores RTL reading order | 7 |
| B-L14 | Synthetic photo test metadata disagrees with the parser; no separate Tesseract benchmark report | 7 |
| B-L15 | Additive schema validator misses collisions on `display_name` and INS numbers | 6 |
| B-L16 | `pipeline.clean_raw` crashes on an empty or all-invalid dataframe | 9 |
| B-L17 | Model emits a ghost driver for a missing feature; malformed `known_allergens` crashes | 9 |
| B-L18 | `user_sensitivities` ignores E-numbers and US names | 6 |
| B-L19 | Fractional profile rating parsing is inconsistent | 10 |
| B-L20 | Spelling transposition special-cost branch is unreachable | 4 |

### flaws3.md — 33 items

| ID | Flaw (short title) | Phase |
|---|---|---|
| C-C1 | Pandas silently turns 6,805 non-asthmatic `"None"` strings into `NaN` — poisoning prevalence and `"Not sure"` predictions `[RETRAIN]` | 9 |
| C-C2 | Unreadable noise (`"%%#$@ *&^ ~~~"`, `"12345 !@#$"`, `"ab"`) bypasses Verification State Machine in `app.py` → GREEN safe banner | 1 |
| C-C3 | `COULD_NOT_VERIFY` (`safe_verdict_allowed=False`) still renders GREEN `"None of your allergens found"` if any unrelated allergen exists | 1 |
| C-C4 | Multi-component & bilingual photo labels drop the entire first ingredient list when a second confirmed header appears | 7 |
| C-C5 | 16 allergen entries in `multilingual_glossary.json` self-negate (`ননীমুক্ত দুধ`, `Обезжиренное молоко`, `sementes de sésamo`, gluten-free oats, etc.) | 2 |
| C-H1 | `src/model.py:_decide` contradicts `training/train_model.py:decide` and emits `severity_score=3` with `severe_flag=False` | 9 |
| C-H2 | Thai `WARN_RE` bare `มี` slices `"ไม่มีนม"` (milk-free) into `"ไม่. มีนม"`; Japanese `を含む` cuts backwards | 7 |
| C-H3 | 11 additive codes in `additive_warnings.json` fail to match themselves (`E160b(i)`, parenthesized `INS`, uppercase Roman `E440(I)`) | 6 |
| C-H4 | Additive multi-item negations (`Free from E220 and E120`, `Without E102, E110, E129`, parenthesized lists) leak on non-adjacent items | 6 |
| C-H5 | Hyphenated spelling typos (`whaet-flour`, `mlik-powder`, `soy-lecitin`, `peenut-oil`) get 0 candidates and are 100% missed | 4 |
| C-H6 | `nlp_parser` breaks 35 KB synonyms (`half and half`→`{}`), splits `whelk`/`whelks`, maps `surimi`→egg, misses `-es` plurals, and `;`/`-` traces swallow `Ingredients:` | 3 (trace boundary in 2) |
| C-H7 | `nlp_parser` flags vegan/non-dairy/plant-based dairy & egg substitutes and multi-word `X-free` phrases as `direct/high` allergens | 2 |
| C-H8 | `app.py` multilingual branch hardcodes `"hidden": False` on traces, drops OFF `structured_tags`, and skips custom matching on original text | 11 (tags in 6) |
| C-H9 | `check_split_pair` blindly joins short words (`be+ef`, `to+fu`, `a+nise`, `on+ion`) and `build_spelling_vocab` injects 326 double-plural garbage words (`peanutses`, `eggses`) | 4 |
| C-M1 | Ordinary words `"Equal"` and `"PES"` fire `direct/high` aspartame and carrageenan warnings | 6 |
| C-M2 | `term_resolver` rejects US colour additive names (`Yellow 5`, `Red 40`, `FD&C Yellow No. 5`) | 10 |
| C-M3 | Sidebar pending `"Keep as custom"` bypasses `max_custom=15` and overwrites existing ratings back to `2` | 10 |
| C-M4 | `multilingual_glossary` mis-maps 14 non-cow milks to `cow_milk`, `lobster` to `shrimp`, and Bengali `"রাই"` to `rye` | 5 |
| C-M5 | `GlossaryTranslationEngine` re-scans already-translated output (`kenari` → `"english english walnut"`) | 5 |
| C-M6 | `generate_dataset.py` randomizes infant ages (426 multi-age infants) and demographic missingness (5,778 mixed-`NaN` people) per row instead of per person `[RETRAIN]` | 9 |
| C-M7 | `model.py` TreeSHAP uses LightGBM only (35%), ignoring 65% of ensemble, and crashes if `sev_lgb` is empty | 9 |
| C-M8 | `food_fetcher` templates hijack `"waffle fries"`, `"pancake syrup"`, `"vegan lasagna"`, `"dairy free pancakes"`; `query_themealdb("   ")` raises `IndexError` | 8 |
| C-L1 | Raw Markdown `**bold**` inside HTML `<div>` renders literal asterisks in `app.py` spelling banner | 11 |
| C-L2 | Duplicate `unhandled_possibles` prompts and `ignored` deleting real allergens in `app.py` | 11 |
| C-L3 | English `WARN_RE` truncates at periods inside abbreviations (`e.g.`, `U.S.`), dumping trace allergens as direct | 7 |
| C-L4 | `photo_scanner` `reuse_pass1` checks `"rgb"` and never triggers for `TesseractEngine` (`"gray"`), running Tesseract twice | 7 |
| C-L5 | `merge_multiline_text` misses consecutive hyphenated lines and `"wheat-\nflour"` | 7 |
| C-L6 | `spelling_corrector.py:226` uses `%e` format specifier on an Exception, raising `TypeError` | 0 |
| C-L7 | `pipeline._clean_profile` first-seen-wins drops valid/higher ratings (`"peanut: ; peanut:3"` → `NaN`) | 9 |
| C-L8 | `tools/tune_easyocr.py` omits base `CONFIG["easyocr"]` keys and recommends `extra_zoom`/`variant` keys that crash `EasyOCREngine.read()` | 7 |
| C-L9 | `tools/scan_diagnose.py` draws low-confidence boxes BLUE instead of RED (BGR color on RGB canvas) | 7 |
| C-L10 | `docs/asthma_specification.md` numerical parameters contradict `training/generate_dataset.py` by >2× | 12 |
| C-L11 | Dead `allergen_kb.CLUSTERS` and deprecated `datetime.utcnow()` in `build_multilingual_glossary.py` | 3 & 5 |

Total rows: **132** (42 A + 57 B + 33 C).

---

## 20. Definition of done

You are done only when **all** of this is true:

- [ ] All 132 IDs (42 A + 57 B + 33 C) have a FIXLOG row with status `done` or `done-with-limit`, with files and test names.
- [ ] Every item has a test that failed on v2 and passes on v3.
- [ ] `tools/flaw_battery.py` shows PASS on every row across all three reports.
- [ ] The golden baseline (section 2) is green.
- [ ] Every target in 17.2 is met, or listed in `KNOWN_LIMITS.md` with the measured number and the reason. Targets that need a retrain are marked `[RETRAIN]` and listed in `RETRAIN.md`.
- [ ] A fresh venv install from `requirements.txt` boots the app.
- [ ] No training run was executed.
- [ ] No unreadable, foreign, damaged or nonsense input can produce a "verified safe" result — whether `found` is empty or non-empty.

In your final message give: the FIXLOG summary (counts per status), the list of limits, the `[RETRAIN]` list, and the exact commands the owner should run next. Report failures plainly. Do not call something fixed if you did not test it.

**Start now with section 0, then read all three reports, then Phase 0. Work phase by phase until section 20 is fully true. Do not stop after the critical items. Do not ask whether to continue.**
