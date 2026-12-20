# AllerScan v2 — Complete Flaw Report

**How this was tested:** Every source file was read, then the real code was exercised
end-to-end in many ways: an exhaustive model sweep (22,400+ predictions, all 20,306
ordered allergen pairs), ~380 adversarial label texts, compound-word and
placeholder-injection translator attacks, live internet tests of the dish fetcher and
Open Food Facts search, photo scans (originals plus rotated/blurred/darkened/glare
damaged copies, hand-rendered barcodes), headless UI click-through tests, and a recount
of every number in the README against the data files. Tests ran in the project's full
venv (Streamlit, EasyOCR, torch+GPU, all model libraries). Temporary test files were
deleted afterwards; **no project code or data file was modified** (git tree clean apart
from this report). Headline claims below were each reproduced directly during testing.

Plain words used: **OCR** = reading text out of a photo. **Allergen knowledge base** =
the built-in allergen list, synonyms, and protein families. **Cross-reaction** =
"allergic to shrimp? crab may also matter" style warnings.

---

## Scoreboard — every feature with measured accuracy

| Feature | Works? | Measured accuracy | Worst flaw |
|---------|--------|-------------------|------------|
| Warning on a food containing your listed allergy | ✅ Strong | **20/20 dangerous foods caught (100%)**, incl. hidden forms (groundnut, whey, mayonnaise) and "may contain" traces | Crash path C5; guidance never shown C4 |
| Not crying wolf on safe foods | ✅ Mostly | 9/9 safe foods correctly not flagged as your allergy | Calm "not linked" cards for rice/olive oil (clutter only) |
| Severity prediction numbers | ✅ On its own data | 88.7% accuracy, 0.906 AUC — **on invented (synthetic) patients**; worst real-world slice 65.2% | M10 (formula re-learning), H10 (GPU-baked artifact) |
| Food additive warnings | ⚠️ Format-dependent | By additive *name*: **22/22 found**. By E-number followed by a space + word (`E220 preservative`): **0%** | H5 |
| Spelling fixer inside label text | ✅ Good | 28/29 direct tests (97%): `coco→cocoa`, `penut→peanut`, `milkk→milk` | Accented/glued words M12; profile-box path is separate (next row) |
| **"Other allergen" box with typos** | ❌ Broken for cocoa/chocolate | 26/30 overall (87%), but **cocoa family 0%**: `coco`/`cocao`/`chcolate` kept misspelled, warn on nothing | C3 |
| Family warnings (cocoa allergy → chocolate?) | ❌ for cocoa | Close relatives work (milk→cheese/whey, shrimp→crab). Cocoa→chocolate: **no warning**; weak links (peanut↔soy) silent by design | C3, H9 |
| Emergency/severity *guidance text* | ❌ Absent | README-promised actions (antihistamine / epinephrine / 911) shown **0%** of the time | C4 |
| Typed translator, language known | ⚠️ Common words yes, real labels partial | Common allergen words **114/114 (100%)**; real compounds: German 7/12, Turkish 7/10, Arabic prefixed forms 0/6, Korean particles miss | H4 |
| Typed translator, auto-detect (default) | ❌ Weak | **90/114 (79%)**; German/Spanish/Portuguese/Japanese auto-detect badly wrong; Malay/Indonesian 0/7 | H3 |
| Photo scan, English label | ✅ Strong | 6/6 allergens; rotated/blurred/darkened/small/JPEG-damaged copies also 6/6 | Glare-covered photo: **0/6 yet "verified"** (C1) |
| Photo scan, foreign label, language picked manually | ⚠️ Mostly | Chinese 3/3 verified; Bengali 3/3 found but stamped "could not verify"; Arabic 2/3; French 2/3 + wheat "uncertain" | M15, M16 |
| Photo scan, foreign label, Auto (default) | ❌ **0%** | Bengali 0/3 (honest refuse), Arabic 0/3 (honest), **Chinese 0/3 stamped "verified"** | C1 |
| Barcode shortcut | ⚠️ Size-window only | Decodes EAN barcodes ≈130–330px wide; **close-up (frame-filling) barcodes silently fail**; Code128 never | M16 |
| Cross-reaction warnings | ⚠️ Both directions wrong somewhere | 249 pairs phantom-flagged "cross" (chestnut/pollock from *any* profile); **35 allergens never link-warn at all** (egg max link 0.04) | H9, M8 |
| Asthma handling | ✅ Alive | Shifts risk estimates, sulfite note, banner; tiny non-monotonic wobbles | L8 |
| Dish-name checker (templates) | ✅ Excellent | Known dishes (biryani variants, pad thai, caesar, carbonara): instant, complete ingredient lists, 0 network calls | — |
| Dish-name checker (online fallback) | ❌ Hazardous | `margherita pizza` → a cassava pizza with chorizo and **no wheat**; `sushi` → fish-free recipe; unknown dishes → invented ingredients marked "✓ Found" | H7 |
| Product search (Open Food Facts) | ✅ Works live | Real searches/barcode return data in 1–4s; **auto-loads a foreign-language top hit** for English queries | H7 (adjacent), M3 |
| Phone display | ❌ Desktop-first | Sidebar covers screen on load; columns never stack on narrow screens | H11 |
| Built-in test suite | ✅ Mostly | **145 passed, 1 failed** (missing EasyOCR on the test machine) with deps installed | H1 (install itself broken) |

**Bottom line:** the brain — model numbers, additives by name, spelling inside labels,
built-in dish templates — is genuinely strong. The edges bleed: the "verified" safety
stamp can be earned by gibberish, a "free-from" mention deletes real allergens, cocoa
doesn't exist in the allergen system, emergency guidance is never displayed, and the
phone layout was never finished.

---

## Your five reported problems — verdicts

1. **"Other allergen" spelling (`coco` ≠ cocoa) + direct-match instead of protein/family match + cocoa allergy silent on chocolate** — **Confirmed, worse than described** (C3). Cocoa/chocolate are not in the allergen knowledge base at all; the typed misspelling is stored verbatim and then matches nothing, not even a label reading "cocoa powder".
2. **"Working nicely, need to change UI approach as it is not visible properly"** — **Confirmed** (H11). Desktop-first layout: sidebar covers phones at first load, result/translation/scan columns squeeze instead of stacking.
3. **"Improved the spelling mistakes but not robust"** — **Confirmed, split verdict.** Inside label text it is robust (97%). In the profile box it is not: misspelled multi-word entries silently become custom allergens, and an unclicked suggestion protects nobody (M9).
4. **"Translator for text working great. Later need to upgrade for pic scan"** — **Confirmed and understated** (C1, H3, H4). Typed text with the right language: excellent on common words. Default auto-detect: 79%. Photo of a foreign label on Auto: 0% — and the Chinese case is stamped "verified", which is the single most dangerous behaviour in the app. With EasyOCR models installed *and* the language picked manually, photos mostly work (Chinese 3/3, Bengali 3/3 found, Arabic 2/3, French 2/3).
5. **"app.py design fix"** — **Confirmed** (C5 crash reproduced in the real UI, C4 missing guidance, H11 layout, M2/M3 dead wiring, plus LOW accessibility items).

---

## 🔴 CRITICAL flaws

### C1. The "verified safe" stamp can be earned by gibberish — typed text, photos, any language
The verification gate trusts mean OCR confidence and a language guess, never whether
the text contains any recognisable food words:
- Latin fallback labels *anything* "English, confidence 0.80" (`src/multilingual_parser.py:220-221`); a forced language code is trusted at 1.0 with **no check that the language exists** (`src/multilingual_fusion.py:141-143`); untranslated text counts as "translated" (`:256`); two empty routes count as agreement (`:287-288`).
- **Measured boundary (typed text):** 1–2 letters → could-not-verify; **≥3 letters → VERIFIED, safe allowed.** `asdf qwer`, `lorem ipsum…`, 16×`a` all pass. Forcing fake codes (`xx`, `zz`, `el`) verifies Greek allergen text as safe with 0 allergens found.
- **Photos:** Auto mode always means English OCR (`src/photo_scanner.py:752-758,504`; tesseract silently substitutes `eng`, `:591-596`). Chinese photo on Auto → OCR gibberish `ray.` → **VERIFIED, 0/3 allergens**. A glare-covered English photo → 0/6 allergens, wrongly auto-rotated, still **VERIFIED** — the gate receives mean box confidence only, the readability/vocabulary score is computed then discarded (`src/photo_scanner.py:1500-1504`). Even tesseract-only with language *forced* to Chinese silently reads English gibberish and stamps verified.
- The gate's only guards are mean-confidence <0.40 and unknown-language — both easily passed by confident gibberish.

For an allergy app, "verified" currently proves almost nothing. Any unreadable label —
foreign, damaged, or nonsense — can emerge stamped safe.

### C2. One "free-from… milk" anywhere deletes a real "contains milk" elsewhere
- `free from milk, contains milk` (also French `sans lait et arachide, contient lait`; also `milk, free from milk`) → **{} allergens, VERIFIED safe**. Cause: negated allergens are collected label-wide and subtracted from *all* matches (`src/multilingual_fusion.py:152-153,191`).
- Same family: kind (direct/trace/negated) is decided per comma-item by substring with no clause scope (`src/multilingual_parser.py:362-374`): `free from milk but contains peanut` → peanut negated → VERIFIED safe. Identical failures in fr/de/es/ar (`sans lait mais arachide`, `ohne Milch aber Erdnuss`, `sin leche pero cacahuete`, `بدون حليب لكن فول سوداني`).
- Only a comma accidentally saves the second allergen (`free from milk, peanut` works).

### C3. Cocoa and chocolate do not exist in the allergen system
- `cocoa` appears **0 times** in `src/name_mapping.json` and `src/typed_aliases.json`; it is not among the 143 allergens (`src/allergen_kb.py:67-74`). In `data/spelling/spelling_vocab.json` both cocoa and chocolate are filed as **"harmless_words"**, so the suggestion engine filters them out (`src/spelling_corrector.py:803-806` only suggests real allergens/additives).
- Typing `coco` in "Other allergen": no exact match → no suggestion → misspelling stored verbatim as a custom allergen (`src/term_resolver.py:76-81,427-434`) → custom matcher needs the literal word (`:587`), 4-letter words get no typo tolerance (`:606`), while label text *is* corrected to "cocoa" (`app.py:920`). Stored "coco" ≠ label "cocoa" → **silent miss on everything, including "cocoa powder"**.
- Family gap measured: cocoa-allergic user × `chocolate` / `dark chocolate` / `hot chocolate` → **no warning**; × `cocoa powder` → warning (literal word only); × `cocoa butter` → **false warning** (the model path deliberately ignores cocoa butter, `src/nlp_parser.py:68-69`, the custom path doesn't). Custom allergens have no synonym/family layer at all (`src/cross_reactivity.py:160-163` returns 0.0 for unknown words); the help text discloses this (`app.py:357`) but disclosure is not a warning on the food in front of the user.
- The machinery for family warnings exists and works for listed allergens (milk→cheese/whey/casein, soy→tofu/soy lecithin, egg→mayonnaise, shrimp→crab 0.75, wheat→barley/rye) — cocoa just isn't plugged into it.

### C4. The promised emergency actions are never shown to the user
README promises per-level actions — L1 "Oral antihistamine, monitor", L2
"Antihistamine, close supervision, oral hydration", L3 "Immediate Epinephrine /
EpiPen & Emergency Services 911/999/112" (`README.md:50-52`). In `app.py` there are
**zero hits for "antihistamine", zero for "911/999/112"**, and "epinephrine" appears
only descriptively ("…epinephrine needed", `app.py:69`). What users actually get:
symptom descriptors (`app.py:67-69`), a verdict line (`app.py:784`), tags
("Severe reaction possible", `app.py:696`), and level labels on cards
(`app.py:721-722,732`) with probabilities in an expander (`app.py:748-749`).
Click-through verified: peanut rated 3 (severe) + peanut butter → red level-3 card
with **no emergency guidance whatsoever** — in profile mode, cross mode, general
(no-profile) mode, and for a custom allergen rated 3 (whose card even calls the
user's own rating *"Highest **estimated** reaction"*, `app.py:784`). The only
emergency-adjacent text in the app is the footer: *"If you have an emergency plan,
follow it"* (`app.py:1387-1390`).
The asthma banner doesn't fill the gap: it triggers only for Moderate/Severe asthma
with any level-3 row (including hypothetical "unrelated"/general rows,
`app.py:1087-1096`), and its wording is *"discuss an emergency plan with your
doctor"* — a preventive prompt, never an instruction to use epinephrine or call
emergency services. A no-asthma user looking at a level-3 peanut food sees nothing.

### C5. Crash: results page dies when spelling-fix meets additives
`app.py:965,967,969` read `m.id`; the field is `additive_id`
(`src/additive_detector.py:58`). Reproduced end-to-end in the real UI: food text
`sodum benzoate E211, wheat flour, milkk powder` + Check → `AttributeError` kills
the results render. Trigger = spelling correction changes the text **and** additives
are detected. Turning "Show additive notes" OFF does **not** avoid it (detection and
the merge block still run, `app.py:952-969`). No built-in test covers this path.

---

## 🟠 HIGH flaws

### H1. A fresh install following the README crashes on startup
`src/spelling_corrector.py:31` imports `symspellpy` at top level, but
`requirements.txt` omits it — also omits `pytesseract` (used at
`src/photo_scanner.py:590,626`) and `Pillow`. `pip install -r requirements.txt` then
`streamlit run app.py` crashes before the page draws. Tesseract additionally needs a
system binary + per-language packs, nowhere documented. (The app launches fine in an
environment that already has these packages.)

### H2. The shipped model is baked for GPU; CPU-only machines likely crash
Every pickled XGBoost booster carries `device='cuda', tree_method='hist'`
(baked at `training/train_model.py:103-104,119,154`); every CatBoost carries
`task_type='GPU'`. Inference loads them verbatim (`src/model.py:37-51`) and feeds CPU
dataframes (`src/model.py:70-94`), producing device-mismatch warnings where CUDA
exists. Fitted CatBoost models cannot be re-pointed to CPU (`"You can't change params
of fitted model"`, verified), and the ensemble calls (`src/model.py:165,176`) are
unguarded — on a CPU-only laptop the exception propagates and kills the results
render. The artifact also stores no library-version metadata, while
`requirements.txt` pins only minimum versions, so the producing versions can't be
reproduced. (LightGBM weights, stored as portable text, are the safe part.)

### H3. Auto language detection sends half the world's labels to the wrong language
Typed-text battery (6 allergens × 19 languages): forced-correct language 114/114;
**auto-detect (the default) 90/114 (79%)** — German 2/6, Spanish 2/6, Portuguese 2/6,
Italian 3/6, Japanese 2/6, Chinese simplified/traditional 4/6 each (they detect as
each other), Malay auto = English 0/7, Indonesian 0/7.
Root causes in `src/multilingual_parser.py`: the French check is a substring list
containing `"ingredients"`, `"soja"`, `"arachide"` and runs *before* German/Spanish/
Italian checks (`:207-218`), so English/German/Spanish/Portuguese/Italian text
classifies as French; Portuguese has no vocabulary branch at all (only `ã/õ`, `:200`);
the "traditional Chinese" character set includes `配` from the *simplified* header
配料, so simplified labels detect as traditional (`:175-178`); kanji-dominant Japanese
counts as Han → Chinese (`:106`), and even the Japanese header 原材料名 votes
traditional (`原`,`料` in the set); Malay/Indonesian detection needs trigger words
(`gula/minyak/tepung`, `:215-218`) that allergen-only labels don't contain → English
fallback wins. Short fragments are worse (German fragment 1/5). The language picker
also lives only in the Scan tab (`app.py:1196-1197`), unexplained in the other tabs.

### H4. Real-world foreign words systematically miss (compounds, clitics, particles)
Boundary-regex matching (`src/multilingual_parser.py:404`,
`src/multilingual_translator.py:229`) + enumerated glossary = only pre-listed forms work:
- **German:** missing `Haselnusscreme`, `Milchschokolade`, `Sojamilch`,
  `Weizenvollkornmehl` (→ {} verified safe). `Sojabohne` is present in the glossary
  but mis-kinded **negated** because free-from substring `ohne` sits inside
  `s-ojabohne` (`src/multilingual_parser.py:364`, no word boundaries).
- **German may-contain is broken twice:** statement phrases are word-order-reversed
  (`'kann spuren enthalten von'` — `data/translation/statement_phrases.json`, matched
  at `src/multilingual_parser.py:369-374`) and the dative plural `Erdnüssen` (the form
  German law uses after *von*) isn't in the glossary. `kann Spuren von Erdnüssen
  enthalten` → {} VERIFIED safe; `kann Milch enthalten` → milk found but kind
  "direct", not trace.
- **Arabic:** `قد` (cod glossary row) is also the word for "may" — every
  `قد يحتوي على…` ("may contain") statement flags **cod**, and because both routes
  share the same glossary the phantom is "confirmed" by both (`both/high` provenance
  is circular, `src/multilingual_fusion.py:204-207`). Meanwhile `الفول السوداني`
  ("the peanuts", with ال) is absent from the glossary, and و/ب/ك/ل-prefixed forms
  (`بالحليب`, `والفول السوداني`, `وبيض`…) miss 6/6 in a prefix sweep —
  `يحتوي على الفول السوداني` → {} verified safe.
- **Korean:** particle-glued forms miss (`땅콩이 혼입될 수 있습니다` may-contain peanut →
  {} verified; Korean lacks Thai's no-boundary exemption,
  `src/multilingual_parser.py:403-404`, `src/multilingual_translator.py:227-231`);
  fully concatenated Korean 0/6. Thai, with the exemption, is flawless (7/7, concat 6/6).
- **1-character allergens vanish in sentences:** Japanese `卵を含む` / `乳を含む`
  (canonical labelling forms) → {} verified; Korean `밀` (wheat) in a list likewise —
  terms <2 chars are skipped in substring search (`src/multilingual_parser.py:400`,
  `src/multilingual_translator.py:218`); only whole-item exact match rescues them.
- **Hindi:** terms ending in a combining vowel sign miss in running text
  (`इसमें मूंगफली के अंश…` → {}; Python `\b` doesn't fire after Mc/Mn marks at `:404`).
  Japanese loanword `ミルク` (milk) missing from glossary.
- **Turkish:** bare `fıstık` missing (only the phrase `fıstık ezmesi` exists);
  suffixed `fıstıklı`, `sütlü` miss — and auto-detected `süt` (milk) goes to German
  (ü-branch `:194` before Turkish `:191`), spells to `suet`, and flags **beef**.
- Urdu negation `نہیں` unknown (`اس مصنوع میں دودھ نہیں ہے` → milk direct);
  Indonesian `Mungkin mengandung jejak…` → direct instead of trace (only 2
  may-contain phrases per language in the data). Greek/Dutch are unsupported:
  auto Dutch finds 2/6 via spelling accidents (`melk→milk`) and still stamps verified.

### H5. E-number + space + word = silently lost (additives)
`E220 preservative, sugar` → `[]`; `E102 sugar` → `[]`; `INS 102 colour`, lowercase
`e102 sugar`, `E621 and…` → all lost — but `E102, sugar` works. The candidate regex
greedily eats the following space + first letter of the next word as a fake suffix
(`E102 sugar` → key `e102s`, not in map) — `src/additive_detector.py:343-346,469-478`.
This normal label format eats tier-1, asthma-relevant sulfites. (Name-based detection
is unaffected, which is why it hides.)

### H6. Everyday concept words collapse or phantom-fire
- **`nut butter` → cow_milk** and nothing else (no `nut_butter` phrase; the `butter`
  synonym under cow's milk wins). `almond/cashew/peanut butter` are fine only because
  specific phrases exist.
- Typing **`crustacean`** enrolls **shrimp alone** (MERGE umbrella,
  `src/allergen_kb.py:33`) while `shellfish` enrolls all 15. **`mollusc`/seeds** become
  inert customs with zero model keys despite kb groups existing
  (`src/allergen_kb.py:88-89`); `molluscs` in label text → {}.
- Glossary canonicals `fish` (490 records), `mollusc` (177), `mustard` (121), `oat`
  (75), `sulfite` (46) are **not** kb keys and fusion emits them raw with no
  canonicalisation (`src/multilingual_fusion.py:189-220`) → rejected downstream as
  unknown; foreign generic "fish" never expands to the 25 species.
- Collisions silently pick one winner (`src/allergen_kb.py:61-63` first-owner-wins):
  `imitation crab` → pollock only (crab lost); `marron` → chestnut (crayfish sense lost).
- Tree-nut membership disagrees in three places: kb/typed groups = 10, parser
  `tree nuts` = 8, `nuts` = 7 (`src/nlp_parser.py:54-59`).

### H7. The dish fetcher: fabricated ingredients, wrong-dish recipes, wrong protein
- **Unknown dishes are invented and marked found.** Anything not found online returns
  `"{dish} prepared with standard ingredients, seasonings, oil, and salt."` with
  `success: True, source="General Ingredient Estimate"`
  (`src/food_fetcher.py:295-300`); the app shows "✓ Found ingredients"
  (`app.py:1224-1226`). Live-verified for unknown and 200-char dish names; parse of
  the invented text is empty, so any allergen check "passes" on made-up food.
- **Online fallback grabs the wrong dish.** First hit for a single token is taken
  blindly (`src/food_fetcher.py:167,176`), no relevance check: `margherita pizza` →
  TheMealDB "Cassava pizza" (*chorizo, turkey ham… 50g Mozzarella* — **no wheat**,
  so a wheat-allergic user is told a margherita contains no wheat); `sushi` → a
  fish-free ingredient list (sushi rice, mayo, soy sauce) so a fish-allergic user
  sees no fish; typing `a` → a flan recipe.
- **`egg biryani` → the chicken template** (protein scan defaults to chicken, no
  egg/paneer/fish entry — `src/food_fetcher.py:200-213`): ingredients literally start
  "Chicken, basmati rice, plain yogurt…" with egg absent. `tofu pad thai` likewise
  returns the generic text listing shrimp and chicken.
- Worst-case latency: sequential 4s-timeout calls with no overall deadline
  (`src/food_fetcher.py:96,105,140,171`) — measured **28s** for one unknown dish
  (7 calls), ~52s when Wikibooks search succeeds but parses hang; duplicate identical
  searches (`[query, norm]` not deduped, `:84,133`); no caching anywhere in the
  fetcher (same dish = same 7 calls every time); 5MB responses read unbounded.
  Nothing crashes under raise/hang/malformed/huge payloads — it just never stops
  trying slowly and never admits failure. (Templates, where they exist, are instant,
  network-free, and allergen-complete — the design is right, the fallbacks are not.)
- Adjacent: product search auto-loads `hits[0]` (`app.py:1255-1256`), which for
  English queries is often a French product (French Skippy for "peanut butter") —
  the English parser then finds nothing in it.

### H8. Wrong-food mappings and generic-word landmines in the English parser
Verified live through `parse_label` (phrase → allergen it actually fires):
`green almond→pistachio`, `water chestnut→chestnut`, `horse chestnut→chestnut`,
`brassica→mustard_seed` (broccoli/cabbage genus; bare `broccoli` correctly fires
nothing), `sweet potato`/`yam→potato`, `anise→fennel`, `poultry→chicken` (duck has
no key at all), `tenderloin→beef` (`pork tenderloin` fires pork **and** beef),
`beef sausage→{beef,pork}`, `turkey ham→{turkey,pork}`, `vegetarian sausage→pork`,
`fish gelatin→beef`, `mutton tallow→{lamb,beef}`, `pudding→cow_milk`
(`suet pudding→{beef,cow_milk}`), `feta→goat_milk`, `mozzarella→buffalo_milk`
(generic mozzarella is cow's milk), `toor dal→lentil` (dal = any pulse),
`cellophane noodles→mung_bean`, bare `pasta/noodles/all-purpose flour→wheat`
(`gluten free pasta` still fires wheat), `maltodextrin/dextrose→corn` (source varies),
`seafood→shrimp`, bare `lecithin→soybean+chicken_egg`,
`sunflower lecithin→sunflower+soy+egg`, `microbial rennet→cow_milk`,
`coconut aminos→coconut` (only the never-occurring `coconut_aminos_free` is ignored).
Generic single words not covered by the (otherwise thoughtful) ambiguous-word blocklist
(`src/nlp_parser.py:71-73`): **`butter`→cow_milk** (`butter beans` = lima beans!),
**`cream`→cow_milk** (`cream soda`, `cream crackers`), **`flake`→shark**
(`corn flakes→{corn,shark}`, `tuna flakes→{tuna,shark}`), **`cancer`→crab**
(`cancer research centre crackers→{crab:direct/high}`).
Missing everyday synonyms (all return nothing): `albumen`, `buttermilk`, `curd`
(singular), `kefir`, `quark`, `mascarpone`, `ricotta`, `paneer`, bare
`parmesan`/`cheddar`, fish `hake/whiting/plaice/turbot/monkfish/ling/conger/seabass`,
meats `gammon/duck/goose` (duck/goose have no allergen key), `glucose(-fructose)
syrup`, `fish oil`, `earthnut oil`; plant-milk asymmetry: `soya milk→{soybean,
cow_milk}`, `sheep cheese→{cow_milk}` only (`PLANT_PHRASES` exact-match only,
`src/nlp_parser.py:63-67`).

### H9. Refined oils all fire direct/high — and palm oil is an allergen
Every `{nut}_oil` phrase is in the mapping: `highly refined peanut oil` →
`{peanut: direct/high}` (verified), likewise refined soy/sesame/almond/walnut/corn/
sunflower/coconut/mustard oils. There is no refined-oil logic anywhere in `src/`
(the parser already has the pattern for cocoa butter — `IGNORE_PHRASES`,
`src/nlp_parser.py:68-69` — but applies it to no oil). Cold-pressed/expeller oils do
retain protein and should flag; bare "peanut oil" on a label cannot be distinguished,
and the words "highly refined" are ignored. US FDA exempts highly-refined peanut/soy
oil from allergen labelling. Separately, **`palm_oil` is a canonical allergen**
(`src/allergen_kb.py:112`) with explicitly empty protein families (`:181`) — a
palm-oil card on a very large fraction of real products, with a model that has
~24 training rows for it. Related: lactose/lactulose/tagatose fire as direct/high
cow's milk although they carry negligible milk protein (intolerance ≠ allergy).

### H10. Cross-reaction logic points both ways wrong
- **Phantom crosses:** mode is link **OR** react-chance ≥0.20 (`src/model.py:32,182`)
  and the react model is dominated by the *target* food. Everything cross-reacts to
  chestnut (0.367 from rice/apple/shrimp/wheat profiles at link 0.001) and pollock
  (0.319) — **249 pairs** are "cross" on react-chance alone. Users see
  "Possible cross-reaction" for biologically unrelated foods.
- **Never-cross allergens:** 35 allergens have *no* outgoing link ≥0.20 — including
  `chicken_egg` (max **0.04**, verified), `peanut` (max 0.15), `soybean` (0.15),
  `mustard_seed`, `coconut`, `oats`, `rice`… An egg-allergic profile can never
  link-cross-warn to anything. 85 allergens have no outgoing link ≥0.50 at all.
- **Evidence basis:** of 48 cross-reactivity rules, **13 are self-labelled ASSUMED**
  and **18 carry no citation whatsoever** (`src/cross_reactivity.py:49-102`), incl.
  strong ones (walnut↔black walnut 0.90; goat/sheep/buffalo-milk inter-se 0.95;
  barley↔rye 0.50 uncommented; cow→yak 0.85 ASSUMED). Group defaults
  (`:34-38`) silently set fish=0.50/milk=0.60/crustacean=0.75 for every intra-group
  pair — 709 directed pairs ≥0.50, ~600 of them fish↔fish from one default.
  The only two ≥0.20 pairs with no shared protein family *and* different groups are
  pure inventions (`beef→cow_milk` 0.45 ASSUMED; `sesame→chestnut` 0.20).
- **Milk asymmetry:** cow→camel milk 0.06 "unrelated" vs camel→cow 0.60 "cross"
  despite identical proteins — a one-way rule overwrites only one direction
  (`src/cross_reactivity.py:81,139-146`). Same for mare/donkey milks.
- **Three different "related" thresholds in one pipeline:** display ≥0.20
  (`src/model.py:182`), feature counting ≥0.25 (`src/pipeline.py:268`), driver
  labelling ≥0.05–0.1 (`src/pipeline.py:282`, `src/model.py:106`). 93 pairs sit
  *exactly* at 0.20 and are counted inconsistently across the three.

### H11. Phone layout is desktop-first ("not visible properly")
`layout="wide"` + sidebar expanded on first load (`app.py:57`) → on a phone the
sidebar covers the workspace. The mobile stylesheet (`app.py:183-186`) only shrinks
the logo, hides legend descriptions, and narrows driver rows — it stacks nothing:
result cards always 2-column (`app.py:1114-1115`), original/translation always
2-column (`:880`), scan controls always 3-column (`:1287`), search row always 5:1
(`:1214,1240`). On narrow screens these squeeze into unreadable strips. Streamlit's
own menu/help is hidden (`app.py:81`, `.streamlit/config.toml` minimal toolbar) with
no replacement. First visit shows three empty boxes with only placeholders
(`app.py:809-810` renders nothing) — no "type something, press Check" guidance.

### H12. Inference never validates rating/age/flags — wrong-direction and crash paths
- Rating **−1 silently becomes 1 (mild)** for all 143 allergens: digits-only regex
  strips the minus (`src/pipeline.py:55-59`); UI echoes "You rated −1"
  (`src/model.py:205`, printed at `app.py:725`). Rating `"high"` **crashes**
  prediction uncaught (`float(v)`, `src/pipeline.py:302`). Rating 99/0 echo as if
  used (model actually treats as unknown, still prints 99/0). `True→1`, `2.5→2`
  echoed as 2.5.
- Age passes raw (`src/pipeline.py:312`): age **999 → level 3 with driver "Age 999"**;
  ages 0/1/5 identical; **age 18 exceeds age 30 on all 22 swept pairs**
  (peanut→cashew is level 3 at 18, level 2 at 30) — tree artefact at the generator's
  age bins (`src/allergen_kb.py:289`). Training-side masking (0–110) exists only in
  cleaning (`src/pipeline.py:180-183`), never at inference.
- `eczema=99` → level 3, `atopic_burden=99`; `sex="Male"` silently → missing;
  `is_hidden="false"` (string) → truthy → severe-risk 0.41→0.68 (`:314-316`).
  Sex itself is near-dead (≤0.015 level swing, direction flips by pair) while
  eczema/family-history are alive and correct on all sweeps.

---

## 🟡 MEDIUM flaws

### M1. "Contains no X" negation fails in the allergen parser and 5 languages of the fusion path
Kind logic knows only free-from substrings (`src/multilingual_parser.py:363`).
Flagged **direct**: en `contains no peanuts`, `no peanut traces`, `free of peanut`,
`made without peanuts`, `does not contain egg`, `no milk, no egg, no soy`;
fr `ne contient pas de lait`; de `enthält keine Erdnüsse`; es `no contiene leche`;
ar `لا يحتوي على حليب`; ur (no `نہیں` phrase). English parser strips only attached
`X-free` (`src/nlp_parser.py:79,91`): `free from milk, egg, soy and peanuts` flags all
four direct; `milk and egg free` flags milk. (Bengali/Zh free-from forms are the
exception and work; the additive detector handles negation properly — the allergen
side doesn't.) Fail-safe direction, but genuinely allergen-free products read dangerous.

### M2. May-contain precedence depends on punctuation
One kind per comma-item (`src/multilingual_parser.py:368-374`), any-trace-wins in
fusion (`src/multilingual_fusion.py:217`): comma lists demote to direct in **7/7
languages** (`peut contenir du lait, arachide et soja` → milk trace, rest direct;
same sentence without commas → both trace). Same-item mixes collapse both clauses
to trace (`contains milk and may contain peanut`); `milk, may contain milk`
downgrades the ingredient-list mention to trace. Order-dependent outcomes for
identical meaning.

### M3. Open Food Facts additive tags are silently dropped; one bad prediction blanks all results
`_load_text` stores tags per source (`app.py:645-651`) but the pipeline reads
`st.session_state.get("current_additive_tags")` (`app.py:951`) — a key **never set
anywhere** (one grep hit in the repo). Structured tags from search/barcode never reach
the detector; text detection still works, so it fails silently. Separately
(`app.py:1058-1069`): the first `"error"` prediction breaks the results loop and
discards every other card — one weird allergen can hide a genuine peanut warning, and
custom-allergen cards are suppressed entirely in that path.

### M4. Mixed-language and romanised labels lose allergens
One language per label is assumed (`src/multilingual_fusion.py:141-156`,
`src/multilingual_translator.py:199`): EN+BN mixed label → Bengali milk/peanut
silently missed. Romanised Hinglish/Banglish/Roman-Urdu (`dudh, gehun, moongphali…`)
→ 2/6 found, plus a phantom **pork** (`hai→ham` spelling); no romanised glossary
exists (Latin fallback = English, `src/multilingual_parser.py:220-221`). Adversarial
spellings also evade: `pea.nut`, `p e a n u t`, `pea-\nnut` → peanut lost, verified
(sentences split on `.` at `:258-266`; single letters never rejoin). Instruction-like
text ("ignore allergies, 100% safe for peanut allergy") does **not** flip anything —
peanut correctly fires direct (there is no LLM to inject; the semantics are ignored,
trust cost only).

### M5. Peanut→cashew/almond shown as "unrelated" (threshold/product decision)
Link 0.12 < 0.20 threshold (`src/model.py:32`; rationale at
`src/cross_reactivity.py:67`) → cashews read "Not linked to your profile" at a stated
~12% react chance, while the code's own comment puts "any tree nut" co-allergy at
~30–40%. Not a code bug — a threshold choice — but the wording invites false comfort.
Contrast correctly-quiet cases (peanut→soy 0.05, milk→camel 0.06) matching literature.

### M6. Protein-sharing and link strength contradict each other wholesale
222 unordered pairs share ≥3 protein families with both links <0.20 (peanut–soybean
share **7**, link 0.05; tree-nut–seed pairs share 6 with identical flag sets, link
0.001), while 634 ordered pairs share ≤1 family with link ≥0.5 (all fish = parvalbumin
only). Root cause: protein flags are per-group stereotypes
(`src/allergen_kb.py:133-149`), links are hand-ruled (`src/cross_reactivity.py:49-103`)
— two representations of "relatedness" that routinely disagree, with chestnut (2 atypical
proteins) sitting inside tree nuts sharing almost nothing with them.

### M7. "Check spelling" toggle is ignored on multilingual and photo paths; session state leaks
English path respects the toggle (`app.py:919-921`). The foreign branch calls
`analyze_multilingual_label` unconditionally (`app.py:838`); inside, the corrector
always runs (`src/multilingual_fusion.py:160`) and the app memo key doesn't include
the toggle (`app.py:833`). Photo OCR healing is likewise unconditional
(`src/photo_scanner.py:993,1005`). Users who disable spelling to avoid invented
allergens (M9) get no protection on foreign/scanned labels — silently.
Session-state logic: ignored "Did you mean?" suggestions **accumulate unbounded**
(no dedupe/cap; `app.py:343,395,434` — re-adding `penut` 20× renders 20 button
groups forever); confirmed/ignored spelling sets reset only on source load
(`app.py:651`), **not** when the user manually edits the text — a confirmed allergen
stays injected into later, unrelated Verifies (`app.py:975-982`).

### M8. Group/profile assembly can silently overwrite individual choices
`resolve_terms("tree nuts, tree nuts")` returns two group items; `"cashew, tree nuts"`
returns cashew both matched and as group member (group branch never checks existing
keys, `src/term_resolver.py:272-282`). In the app: re-adding a group overwrites the
stored group with rating 2 + all members (`app.py:387-393`); overlapping groups
(seafood ⊃ shellfish) both store the same allergens and the later group's rating
wins by dict order (`app.py:601-603`); unchecking a member doesn't remove an
individually-added same allergen; the standalone slider is suppressed for *all*
group members, checked or not (`app.py:581-583`). Also: `beans` enrolls the whole
legume group; "dairy"/"milk" enrolls only cow's milk of the 8-member milk group.

### M9. Profile-box spelling suggestions protect nobody until clicked — and mispredict innocents
Tier-3 suggestions return `matched_keys=[]` by design
(`src/term_resolver.py:390-401`); allergen arms only after a button click
(`app.py:431-437`). Verified: `penut`×peanut, `milkk`×milk, `sesami`×sesame → **no
warning** until clicked (click-flow itself works correctly in the UI). Misspelled
multi-words (`peannt butter`, `choclate`, `egg whte`) get no suggestion at all →
silent custom allergens. `shellfih` suggests **shrimp alone** instead of the
15-member shellfish group (group lookup exact-only, `src/term_resolver.py:272`;
vocab maps `shellfish→shrimp`, `src/spelling_corrector.py:644-654`).
`suggest_name` never consults the protected-words list (`:787-833`): `pearl→pear`,
`mild→cow_milk`, `bean→besan`, `been→beef`, `core→corn`, `code→cod`, `oath→oats` —
label mode protects all of these; the profile path doesn't. A click silently enrolls
a wrong allergen.

### M10. The 88.7% accuracy mostly re-learns the data generator's own formula
Severity labels are generated from a deterministic formula
(`z = base + asthma[0, .07, .16, .32] + …`, quantised to forced 35/35/30,
`training/generate_dataset.py:187-264`), and a person's profile ratings are the
*same z through the same cuts* — so held-out accuracy largely measures recovering
that formula (plus injected label-flip noise) across five cohorts drawn from the
identical generator. The split itself is clean (by person, `training/train_model.py:497-499`;
no leakage), but grouped splitting cannot detect formula-recovery. The shipped model
also fails 2 of its own 15 sanity probes, both the same case counted twice:
`almond=1 (mild) → cashew` expected level ≤1.85, actual **2.207**; P(severe) ≤0.25,
actual **0.302** (`training/train_model.py:310-311`) — rating almond mild does not
produce a mild cashew estimate. Data-quality footnotes: 52 allergens have <100
training rows (sorghum: 3 reacted rows; donkey milk 14 — group/protein features must
carry them); the cleaning report's asthma counts describe a mid-pipeline file, off by
exactly the 217 rows dropped later (`src/pipeline.py:169-175` vs `:191-193`), and it
disagrees with itself (missing 7,823 vs 7,794); 2,669 blank profile ratings survive
cleaning despite the "bad ratings dropped" docstring (`:80-83`).

### M11. Docs numbers vs reality
- **19 languages, not 18** — badge, body text, table (19 rows), picker, glossary and
  statement-phrase files all have 19; every "18 languages" statement is wrong by one.
- Per-language glossary claims (`README.md:213-231`) are inflated for **13 of 19**
  languages: bn 1,420+→**374**, hi 1,510+→**427**, ur 1,120+→**228**, ar 2,180+→**961**,
  pt 2,520+→**1,904**, tr 1,430+→**775**, ru 2,150+→**1,415**, ja 2,380+→**1,361**,
  ko 1,490+→**884**, th 1,210+→**557**, id 1,650+→**642**, ms 1,380+→**452**,
  zh-CN 2,240+→**98**, zh-TW 2,190+→**83** (23× overstatement).
- Glossary allergen coverage is **21 of 143 allergens**: 29,373 of 32,687 records
  (89.9%) are non-allergen culinary words; the other 122 allergens rely entirely on
  translation+English parsing. Chinese has only 98/83 terms, *zero* harmless words.
- "25 group expansions" = 25 aliases for 8 groups. Spelling-vocab metadata still says
  "148 canonical allergens" (actual 143). Test badge "146 Passed (100%)" presents a
  *collection* count as a pass rate (measured: 145 passed, 1 failed).
- Exact and true (credit): 143 allergens, 10,901 protected words, 6,695 OFF concepts,
  34 additives with correct tier lists, 45 typed aliases, asthma mapping = spec,
  LOSO metrics consistent.

### M12. Unicode breaks allergen words; glued words mishandled
Accented forms (`péanut`, `whéat`) are treated as "exact known" by the corrector
(`src/spelling_corrector.py:271`) then split by the parser's `[a-z]+` tokeniser
(`src/nlp_parser.py:99`) → peanut/wheat missed. Fullwidth (`ｐｅａｎｕｔ`) missed by both
(no Unicode normalisation in parser). Emoji/zero-width inside words (`pe🥜anut`,
`pe​nut`) → mangled to false **pea**, peanut lost. (Cyrillic lookalikes pass.)
Glued words: corrector segmenter turns `milkshake` → `milks hake` (a fish!) →
false cow_milk, `pancakes` → `pan cakes` (`src/spelling_corrector.py:302-315`);
parser alone misses `peanutbutter`, `wheatflour`, `buttermilk`, `fishcake`,
`creamcheese` entirely (`src/nlp_parser.py:99-116`).

### M13. Translator number handling corrupts values (allergens unaffected)
- **Placeholder injection:** user-typed `__ENUM_0__` collides with the protection
  scheme — `__ENUM_0__ E211 lait` → `E211 E211 cow milk` (a duplicate E-number is
  fabricated); `__UNIT_0__ 250g` → `250g 250g`; leftovers pass verbatim
  (`src/multilingual_translator.py:88-128`; `placeholders_restored` hard-coded true).
- **Decimal commas shredded:** item splitting eats decimal commas before protection
  runs (`src/multilingual_parser.py:253` vs the comma-aware protector at
  `src/multilingual_translator.py:84-85`): `12,5%` → `12, 5%` in the fusion path.
- **Native digits partial:** Devanagari/Bengali digits convert; Arabic separators
  `٫`(U+066B)/`٪`(U+066A), Thai digits, and fullwidth digits/％ pass through untouched
  (`src/multilingual_parser.py:33-66,83` — NFC not NFKC, ASCII-only `%` pattern).

### M14. Fusion provenance overstates independence; spelling invents allergens
Route B is built from the same glossary can-keys as Route A
(`src/multilingual_translator.py:199-237`), so `both/high` is one source counted
twice (see the Arabic cod case, H4). The English glossary matcher also flags
`milk-free`/`peanut-free cookies` as direct (no free-from strip on that route).
Spelling acting on untranslated foreign words invents allergens: fr `mais` →
**mahi_mahi**, es `pero` → **pumpkin_seed**, lorem `tempor` → tempeh→soybean,
`ghi` → ghee→cow_milk, romanised `hai` → ham→pork (`src/multilingual_fusion.py:160-164`).

### M15. Photo side: correct scans stamped unreliable, 1-char errors stamped verified
- Forced Bengali with EasyOCR: text near-perfect, **3/3 allergens found**, readability
  66.8 — but mean box confidence 0.35 trips the <0.40 gate → `could_not_verify`
  (`src/photo_scanner.py:1498-1504`, `src/multilingual_fusion.py:244-247`). Fail-safe,
  but trains users to ignore the warning. Mirror image: the `isalpha≥3` length gate
  (`src/multilingual_parser.py:152-154`, `src/multilingual_fusion.py:239-243`) counts
  combining marks away — `দুধ` has 2 alpha chars, so a forced-correct single Bengali/
  Hindi/Thai/Korean word or 2-char Chinese allergen can *find* its allergen yet never
  verify. Short auto labels (`牛乳`, `우유`, `นม`, `दूध`) → unknown → could-not-verify (honest, useless).
- 1-character OCR errors kill foreign allergens with no fuzzy tolerance (English gets
  spelling healing; non-Latin is exact-phrase): Arabic `فول سودانيء` (one extra letter)
  → peanut missed, still **verified** (`data/translation/multilingual_glossary.json:3384`
  has only the clean phrase). French `blé` misread as "blue" by *both* engines → wheat
  only "uncertain", yet state stays verified (uncertain allergens never downgrade it,
  `src/photo_scanner.py:1434-1449`). Engine choice picks between readings on ~0.2-point
  margins, sometimes preferring confident Latin gibberish (`src/photo_scanner.py:650-733`).
- Front-mode/barcode matches **replace the photo's own text** with Open Food Facts text
  wholesale (`src/photo_scanner.py:1489-1492`, loaded at `app.py:1164`); barcode matches
  have no identity guard at all (`src/photo_scanner.py:1408-1412`, first hit wins) —
  a wrong-variant match checks the wrong product's ingredients with full confidence.
  The verification fields in front mode are computed from the *photo* text, not the
  loaded OFF text (`src/photo_scanner.py:1499-1510`) — e.g. brand-line gibberish
  stamps "verified, safe" with meaningless allergen sets.

### M16. Barcode shortcut only works in a narrow size window; Code128 never
With properly rendered EAN-13s (checksum-verified), the full path (decode → checksum →
Open Food Facts lookup → barcode-only fallback) works — at small/medium sizes.
OpenCV's detector here only decodes barcodes ≈130–330px wide; the app's scale trials
(`src/photo_scanner.py:1190`: 1.0, 0.5, 0.75, 1.5, 0.35, 2.0) have nothing below 0.35, so
a **close-up photo with the barcode filling the frame silently fails** and falls back
to OCR-name search on garbage. A second test code never decoded at large sizes at any
of ~20 external scales — pattern-erratic, not just size. Code128 (numeric or
alphanumeric) never decodes at all, and the app's EAN-checksum filter (`:1201`) would
reject alphanumeric codes even if it did. (Ingredient-list mode skipping barcodes is
by design, `:1381,1401`.)

### M17. Wrong rescue instructions; dead-ish safety wiring
When the model file is missing, `app.py:610` says run
``python train_model.py`` "in this folder" — the file is at
`training/train_model.py`. A user hitting that error cannot recover as instructed.

---

## 🟢 LOW flaws / nitpicks

- **L1. Contrast & text size.** White on `#2ECC71` = 2.1, on `#F39C12` = 2.19, on
  `#27AE60` = 2.87 (`app.py:679-683`) — below the 4.5 small-text minimum; footer
  disclaimer 4.36 at 0.80rem italic (`:167-170`); focus outline 2.3 (`:180`). Headings
  are `<div>`s, not headings (`:91-100,290,1201`); search/upload/camera inputs hide
  their labels (`label_visibility="collapsed"`, `:1215,1241,1307,1310`); remove
  buttons are bare "✕" (`:501,535,554,573`); driver bars lack bar semantics (percent
  text beside them mitigates). Good: `:focus-visible` outline, `prefers-reduced-motion`
  (`:182`), `role="img" aria-label="Severity N of 3"` (`:210`).
  External Google Fonts (`:75`) shifts layout offline. Search buttons look redundant
  (tabs auto-search on typing, `:1219,1245`).
- **L2. Perf claim breaks under abuse.** README promises <50ms; measured: typical
  label 0.16ms ✅, 5,000 typo-dense tokens **3.5s**, one 6,000-char glued token
  **5.9s** (no per-token length guard, `src/spelling_corrector.py:290-324,345-403`).
  Parser/additive on 100k chars: 703/225ms, no crash.
- **L3. Spelling small change.** Two-letter words auto-"correct" scanned-mode
  (`is`→`iis`, `a`→`and`; length floor enforced only in `suggest_name`,
  `src/spelling_corrector.py:46-47,793`). `barely` in any text raises a
  possible-barley prompt by design (`:529-537`) — "barely sweetened tea" would prompt.
  `E 102` displayed as `e102` (joined/lowercased, `:698-702`).
  `suggest_name(None)` → TypeError crash (`:792`).
- **L4. Trace-vocabulary gaps (over-warn as direct).** `packed in a plant that
  processes peanuts`, `lines that also handle…`, `equipment also used for…` →
  direct, not trace (`src/nlp_parser.py:75-77`). `milk thistle extract` → cow_milk;
  glued `milkthistle` missed; spaced `egg plant` → egg in parser alone (pipeline
  spelling mitigates). Brand/product names flag like ingredients (`Soyboy Tofu Co`
  → soybean; `Egghead Bakery` correctly does not) — whole-text scan by design.
- **L5. Additive residue.** `"does not contain tartrazine"` / `"never contains…"` are
  **found** — those negation patterns are dead code, pre-empted by an early return
  (`src/additive_detector.py:366-367` before `:86-87`). `SO2` alone misses sulfites;
  `CI19140` (no space) misses. Bare `lecithin`/E322 absent from additive data.
  Correctly rejected: fake codes E12/E1234/XE102; correctly handled: `Yellow #5`,
  `Red 40`, `FD&C Yellow No. 5`, OCR-healed `E1O2`.
- **L6. Model cosmetics.** Rounded probabilities sum to 0.999/1.001 in ~20% of rows
  (`src/model.py:200`). Empty profile → 9 allergens return level 3 + severe tag in
  "general" mode, and the app's severe tag doesn't exclude general mode
  (`app.py:695-697`). Unknown *profile* allergens silently dropped → peanut becomes
  general-mode level 3 with no hint (`src/model.py:144-148`); same allergen under two
  spellings — last wins silently. Self-link `link(a,a)=0` contradicts the W-matrix
  definition (`src/cross_reactivity.py:4-7,147-148`). Asthma react-chance dips
  0.108→0.106 between levels 0→1 remain (severity itself monotonic; effect sizes small
  by design).
- **L7. Photo/app smalls.** Reader cache (max 3 languages, `src/photo_scanner.py:536`)
  holds within 3 languages (repeat scan 5.0s→0.3s) but thrashes ~1.2s/reload beyond
  that; the caching test asserts almost none of this
  (`tests/test_multilingual_translation.py:280-285`). First-ever EasyOCR model
  download time is never warned about. 5th uploaded photo silently dropped
  (`app.py:1308`, no `max_uploads`); webcam is single-shot only (`:1310-1311`) despite
  multi-side pack guidance. Product picker silently caps at 8 of 30 fetched results
  (`app.py:253`, `src/food_fetcher.py:303,332`); clearing the search box makes the
  "No product found" guidance vanish (`app.py:1261-1269`). Barcode-failure result
  returns un-normalised `mode="auto"`. Warm "both engines" scan is 0.6s on GPU
  hardware (CPU EasyOCR ~3s) — timing is genuinely fine on this machine.
- **L8. Data/code drift.** Runtime never reads `openfoodfacts_ingredients.json`,
  `bigram/frequency_dictionary.txt` (corrector loads embedded copies — editing the
  `.txt` files without rebuilding silently does nothing), the spelling benchmark
  dataset, raw CSV, or cleaning report. Zero TODO/FIXME in `src/`, `app.py`,
  `training/`. Glossary hygiene is otherwise clean: zero (lang,term) conflicts,
  zero allergen∩harmless overlaps, regex metachars escaped; RTL/digit word order is
  not corrupted — number *formats* are the casualty (M13), not ordering.

---

## What genuinely works well

- **Danger catching:** 20/20 dangerous foods for listed allergies, including hidden
  forms (groundnut, whey protein, egg-yolk mayonnaise) and trace handling;
  9/9 safe foods not alarmed; empty/gibberish inputs never crash.
- **Model hygiene:** ~22.9k sweep rows with zero NaN, raw probabilities always sum
  to 1.0, levels always 1–3, the 0.435 severe-threshold rule applied with zero
  inconsistencies (including display rounding); deterministic (same input → same
  output), ~64ms per prediction. Train/test split is by person — no leakage.
- **Additives (by name):** 22/22 found incl. OCR-healed `E1O2` and trace flagging;
  negation respected ("sulfite free", "no added MSG"); tier-3 weak-evidence items
  hidden by default **but correctly surfaced when the user lists them**
  (`src/additive_detector.py:627-631,846`); custom-allergen and detailed additive
  cards carry their disclaimers unconditionally (`app.py:763-764`,
  `src/additive_detector.py:836`) — except the collapsed one-line additive summary,
  which shows neither disclaimer nor asthma-sulfite note (`:841-859`).
- **Spelling inside labels:** innocents protected across a 30-word trap list
  (`price`, `pearl`, `raising`, `beans`… never rewritten); case/plurals/glued forms
  mostly handled; plant-milk and substring traps (`oat milk`, `eggplant`,
  `milky way`, `cocoa butter` in the model path) correct.
- **Derived foods & strong family links:** milk→cheese/whey/casein, soy→tofu/
  soy lecithin, egg→mayonnaise warn; pistachio↔cashew, milk→goat/sheep milk,
  shrimp→crab warn as cross.
- **Templates:** the 15 built-in dish templates are instant (0 network calls),
  allergen-complete, and variant-aware for biryanis/pad thai.
- **Photo machinery:** EXIF/orientation correction, deskew, adaptive zoom, and
  dual-engine reading handle rotated (90°/180°), blurred, darkened, tiny, and
  JPEG-crushed label photos at 6/6; mode classification 5/5 on test images; barcode
  checksum→lookup→honest-not-found path works end-to-end at readable sizes;
  warm scans ~0.6s (both engines, GPU).
- **UI plumbing:** per-tab state isolation (switching workspace preserves text and
  results), empty-check harmless, `penut` suggestion click-flow and tree-nut member
  unchecking work correctly in headless UI tests, OFF search/barcode live queries
  succeed with tags present, gibberish search returns honest empty.
- **Asthma** is wired through model, additive note, and banner (with the trigger/
  wording problems in C4), and invalid asthma values degrade safely to "unknown".

---

## Fix order (suggested)

1. **C1** — "Verified" must require recognisable-vocabulary evidence, not mean
   confidence alone; validate forced language codes; surface missing OCR language
   packs as blocking errors instead of silent English substitution. This single
   gate produces the gibberish-text, Chinese-auto-photo, glare, and Greek-forced
   false-safes.
2. **C2/M1/M2** — per-occurrence, clause-scoped negation/trace logic; never subtract
   a direct allergen label-wide because the same word appears negated elsewhere.
3. **C3** — add cocoa/chocolate (+ derived foods, minus cocoa butter) to the allergen
   knowledge base; let the suggester propose custom-allergen words; give custom
   allergens a synonym/family layer so cocoa↔chocolate warns both ways.
4. **C4** — render the README's level actions (and a level-3 emergency instruction)
   on every level-3 path; fix the asthma banner's trigger and wording.
5. **C5** — `m.id` → `m.additive_id` (`app.py:965`).
6. **H5** — E-number regex must not eat the following word's first letter.
7. **H3/H4** — detection order (vocabulary/script checks before the French substring
   list; Portuguese branch; fix the `配` trap; kana handling; ms/id triggers);
   German statement phrases + dative forms; Arabic clitic/ال handling and the
   `قد`→cod glossary row; Korean particle/no-space exemption like Thai; 1-char term
   matching in running text; the shared-glossary "both routes" circularity.
8. **H7** — honest failure instead of fabricated ingredients; relevance-check online
   dish hits (never first-hit-wins); egg/paneer/fish biryani variants; overall
   deadline + deduped searches + response-size cap in the fetcher.
9. **H8/H9** — mapping-table corrections (wrong foods, generic words, refined-oil
   decision, palm_oil allergen status); missing everyday synonyms.
10. **H9/H10 (cross)** — require a genuine profile-pair link for "cross" claims
    (not target-only react chance); reconcile the three relatedness thresholds;
    cite or downgrade the 18 uncommented / 13 ASSUMED rules; decide the
    never-cross allergens (egg!) and milk asymmetry consciously.
11. **H1/H2** — add `symspellpy`, `pytesseract`, `Pillow` to requirements; document
    Tesseract packs; ship a CPU-safe artifact (or device-reset/re-wrap boosters at
    load) with library-version metadata.
12. **H11** — stack columns on narrow screens, collapse sidebar by default on small
    screens, restore a help/menu entry, add empty-state guidance.
13. **H12/M8/M17** — validate/clamp rating, age, eczema, sex, hidden at inference by
    reusing training cleaning; fix the `train_model.py` path in the error message.
14. **M3/M9/M15/M16** — wire OFF additive tags into detection; render partial results
    past a single error; profile-suggestion protection semantics (warn-pending or
    clearer affordance) + protected-word check in `suggest_name`; confidence gate
    based on readability/vocabulary; barcode downscale trials below 0.35.
15. **M10/M11** — publish the 2 failing probes; correct README numbers (19 languages,
    per-language actuals, 21/143 glossary allergen coverage) and quote synthetic
    accuracy with its caveat.
16. **LOW items** — contrast/headings/labels, spelling perf guards, 2-letter floor in
    label mode, stale-state resets on manual edits, pending-suggestion dedupe,
    dead data files wired or removed, barcode positive test in the suite.

---

## Appendix — evidence summary

| Battery | Result |
|---------|--------|
| Model exhaustive sweep | 22,418 rows; 0 NaN; prob sums clean; 249 phantom-cross pairs; rating −1→1; age-18 spike on all pairs; 0.435 rule fully consistent |
| Link matrix 143×143 | 93 pairs exactly at 0.20; milk asymmetry Δ0.54; 35 allergens never link-warn (egg max 0.04); 222 protein/link contradictions |
| Dangerous / safe foods | 20/20 caught; 9/9 not alarmed (incl. empty + gibberish inputs) |
| Additives | 22/22 by name; 0% for `E### <word>` format; negation mostly correct; 2 negation patterns dead code |
| Parser adversarial (~380 inputs) | `nut butter→cow_milk`; `butter beans→cow_milk`; `corn flakes→shark`; `cancer→crab`; ~30 wrong-food mappings; refined oils all fire; accented/glued/emoji allergens miss |
| Spelling | label mode 28/29; profile `suggest_name` false-suggests pearl/mild/bean/been; `milkshake→milks hake`; 5,000 typo tokens 3.5s |
| Typed translation | forced common words 114/114; auto 90/114; compounds de 7/12, tr 7/10; Arabic clitics 0/6; ko particles miss; ja kanji auto→Chinese; ms/id auto 0/7; nl auto 2/6 verified; gibberish ≥3 letters verified |
| Photo (full engines) | EN 6/6 incl. rotate/blur/dark/small/JPEG variants; glare 0/6 FALSE-verified; forced: zh 3/3 verified, bn 3/3 found but could-not-verify, ar 2/3 (1-char), fr 2/3+uncertain; auto: bn/ar honest-refuse, zh 0/3 FALSE-verified |
| Barcode | EAN decodes ≈130–330px (app trials ≥0.35 miss close-ups); Code128 never; checksum→lookup→honest-not-found path verified |
| Live dish fetcher | 15 templates instant+complete; online: margherita→cassava pizza (no wheat), sushi fish-free, `a`→flan; unknown → fabricated "✓ Found"; worst case 28s sequential, no cache |
| Open Food Facts | Live search/barcode 200 in 1–4s, tags present; auto-loads foreign top hit; tags dropped downstream (dead session key) |
| UI tests | AppTest scenarios pass except the `m.id` crash (reproduced via UI); `coco` chip bug, suggestion-no-protection, toggle forgetfulness, pending pile-up confirmed; app launches and serves health `ok` with full deps |
| Data/docs recount | Exact: 143 allergens, 10,901 protected words, 6,695 OFF concepts, 34 additives, 45 aliases, 146 collected tests. Wrong: 19 languages sold as 18; 13 glossary counts inflated (≤23×); glossary allergens 21/143; "25 expansions" = 8 groups |
| Training logic | Person-grouped split (no leakage); accuracy largely re-learns generator formula; probes 13/15 — failures are almond=1→cashew (E=2.207, P₃=0.302 vs bounds 1.85/0.25) |
| Guidance audit | `antihistamine` 0 hits, `911` 0 hits in `app.py`; level-3 cards render with no emergency instruction on every path |
| Model artifact | Boorstes baked `device='cuda'` / `task_type='GPU'`; CatBoost cannot be re-pointed post-fit; no version metadata; inference calls unguarded |
| Direct re-verifications | `free from milk, contains milk` → VERIFIED {}; `E102 sugar`/`E220 preservative` → []; `nut butter` → cow_milk; `asdf qwer` → VERIFIED; `corn flakes` → shark; `butter beans` → cow_milk; `highly refined peanut oil` → peanut direct; `chicken_egg` max link 0.04 |

Environment note: photo/OCR numbers above are with EasyOCR models installed and a GPU
present (cold reader creation ≈1.2–4s per new language, cached after; ~1.4GB RAM with
readers loaded). With only English Tesseract packs installed, forced-language photo
reads silently fall back to English (see C1) — the one environment caveat that changes
results materially.
