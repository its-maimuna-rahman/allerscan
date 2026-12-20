# AllerScan v2 — Complete Flaw Report, Part 2 (new findings only)

**How this was tested:** This is a second full audit of the same project at the same
commit (`9a3f83c`), done *after* `flaws.md` was read completely. Every new finding below
was checked against `flaws.md` and is deliberately separate from it: the old report's
C1–C5, H1–H12, M1–M17 and L1–L8 are **not repeated**. Testing used the full virtual
environment (`/home/maimuna/pytorch_env/bin/python`, Python 3.12.3): every source file
was read again, the 146-test suite was run (`146 passed, 1 warning`), adversarial
inputs were sent directly through the parsers/translators/correctors/photo pipeline,
the Streamlit app was driven headlessly with `AppTest`, the spelling and translation
benchmarks were rerun into `/tmp/opencode`, the dataset generator was rerun and
compared byte-for-byte, photo/OCR scans were mocked and exercised, every report and
doc number relevant to a claim was recounted, and report/doc files were diffed against
the code and JSON they cite. Temporary files were deleted afterwards; **no project
code, data or report file was modified** (the git tree is clean apart from `flaws.md`
and this file). The headline claims below were each reproduced directly.

Plain words used: **OCR** = reading text out of a photo. **Allergen knowledge base** =
the built-in list of allergens, synonyms and protein families. **Glossary/Route A** =
matching native-language words directly against the translation glossary.
**Translation/Route B** = machine-translating the text to English first and then using
the English pipeline. **Fusion** = merging Route A and Route B results.
**Structured tag** = an allergen/additive label already stored as a tag by Open Food
Facts, rather than found by text matching. **RTL** = right-to-left script such as Arabic
or Urdu.

---

## Scoreboard — every feature with measured accuracy (new findings only)

| Feature | Works? | Measured accuracy | New worst flaw |
|---------|--------|-------------------|----------------|
| Generic English "fish" warning with a fish profile | ❌ Broken | **0/6** ordinary phrases (`fish`, `fish fillet`, `white fish`, `contains fish`, `fish fingers`, `fish curry`) match; only species (`salmon`) matches | C1 |
| Foreign translator, known language — basic wheat foods | ❌ Broken | **5/29** basic wheat-food words found across fr/de/es/it/pt (24 missed); all tested labels stamped VERIFIED safe | C2 |
| Typed English parser — line-wrapped trace statements | ⚠️ Mostly | Normal labels work; **3/3** line-wrapped "May contain traces of…" cases misclassified as direct/derived | M15 |
| Spelling inside labels — real words | ⚠️ Mostly | **8/10** ordinary real words rewritten (`salvia→halva`, `batata→banana`, `coasts→oats`, `wee→whey`, `biff→beef`); normal typo cases still work | H7 |
| English additive detection — near-collision words | ⚠️ Mostly | Exact names/E-numbers work; **3/3** unrelated chemical words false-positive (`sulphates`/`sulfates`→sulfites, `aspartate`→aspartame); structured-tag-only matches wrongly marked trace | M9, M10 |
| Foreign typed translator, known language — common allergen words | ⚠️ Mixed | Common allergen words still match; basic food words explicitly marked harmless (pain/brot/pan/pane/farine) are deliberately skipped and stamped verified | C2 |
| Foreign typed translator, auto-detect | ❌ Broken for several scripts | **6/6** non-Russian Cyrillic samples detected as Russian (0.96) verified safe; **24/64** Urdu terms never trigger Urdu detection; Malay with triggers is misclassified Indonesian | H4, H6, M3 |
| Multilingual unspaced scripts (Thai/Chinese/Japanese) | ❌ Broken | **7/7** collision cases false-positive or corrupt translations; **72 Thai / 10 zh-CN / 7 zh-TW / 83 Japanese** cross-allergen substring collision pairs | H5 |
| Multilingual fusion agreement | ❌ Rule broken | `in_glossary_agreed()` returns True on **any** overlap instead of 50%; Japanese 1/3 overlap and `lait, mais, tempor` (two Route B-only hallucinations) both verified | M2 |
| Foreign additive detection | ❌ Broken | **0/4** native additive names detected across de/ar/bn/hi; **5/5** foreign free-from samples falsely flagged; foreign trace wording not marked trace | M5, M6 |
| Foreign punctuation / Arabic diacritics | ❌ Broken | **2/2** CJK full-stop cases merge clauses and lose/degrade milk; **2/2** vocalized/stretched Arabic milk missed and verified safe | M4, M7 |
| Multilingual plant milks / non-dairy butters | ❌ Broken | **9/9** false cow's-milk flags (`lait de coco`, `lait d'amande`, `beurre de cacao`, `burro di cacao`, `mentega koko`…) | M8 |
| Photo scan, normal English label | ✅ Mostly | Standard extraction works; **6/6** common allergen/facility statements dropped; long 234-character warning corrupted; cut-off warning loses peanut | C4, H2 |
| Photo scan, multi-photo merge | ❌ Order-dependent | **2/2** front+back cases lose the back-label allergen or never load merged back text; merging is order-sensitive | H1 |
| Photo scan, low-confidence safety state in the app | ❌ Broken | Scanner warning "confidence too low (20%)" shown once, then app re-analysis renders green VERIFIED / safe verdict on `lait, blé` | C3 |
| Photo scan, barcode | ⚠️ Partly | Checksum/decode/lookup path works at readable sizes; failed lookup can text-search an unrelated product and label it a barcode match score 100; barcode-only early return lacks timing/verification fields | M20, L10, L11 |
| Photo scan, foreign / wrong language | ⚠️ Partly | Forced-language OCR works as before; language-mismatch warning is dead code; `parse_off` corrupts free-text traces | M21, L9 |
| Typed profile / custom allergen entry | ⚠️ Partly | Exact, tolerant typo, group and chip flows work; bracket+comma loses allergen; accents/smart quotes rejected; `rating=None` crashes custom matcher | M12, M13, M14, M18 |
| Search / food / scan UI state | ⚠️ Partly | Successful flows and per-source isolation work; failed/cleared searches/scans leave old ingredients and results visible | H10 |
| Foreign UI possible-allergen prompts | ❌ Missing | `lait, cashw` produces possible cashew (0.88), but foreign UI never shows the Yes/No prompt | M17 |
| UI rendering / escaping / grammar | ⚠️ Mostly | Raw HTML cards escape correctly; Markdown-context status lines don't; RTL Arabic loses box styling; "1 of your allergen" grammar | L1, L2, L3 |
| Spelling benchmark report | ❌ False claims | Target ≤3.0%, measured **6.2%**, marked "✅ Target Met"; report claims 100% precision while JSON says **58.82% / 54.29%** | H8, M1 |
| Translation benchmark/final report | ❌ Overstated | Only **15 of 19** languages tested; Route B never independently measured; safety has **0 image cases**; many claims hardcoded/no script | H9, L8 |
| Culinary dish templates | ⚠️ Mostly | Known exact dish templates remain instant/complete; substring matching hijacks condiments/spices (`cream of tartar`→cream soup, `apple pie spice`→apple pie) | M16 |
| Core model / cross-reaction / KB | ✅ Clean in this pass | No new mathematical flaw: 20,306 pairs, no NaN, zero diagonal, symmetric W; 143 keys covered; new low-severity driver/empty-data issues only | L16, L17 |
| Docs / README claims | ❌ Drift | Stale spelling thresholds/field names; leaked "instructions for the coding agent" prompt; README promises editable foreign text and undo toggle that don't exist | M22, M23, L4 |
| Built-in test suite | ✅ Baseline | **146 passed, 1 warning**; no new flaw enabled by tests because none cover the new cases above | — |

**Bottom line:** the first report found the big broken limbs; this pass finds a second
set of load-bearing cracks underneath them. The most dangerous are ordinary English
"fish" passing a fish-allergic profile with a green "no allergens" verdict, foreign
wheat staples (`pain`, `Brot`, `pan`, `pane`, `farine`) being *deliberately skipped*
and stamped VERIFIED safe, the app throwing away the photo scanner's own
low-confidence refusal and showing a green verified result, and photo extraction
dropping explicit "Contains milk, soy" / "facility processes peanuts" statements.
Around those sit broken benchmark claims: the spelling report marks a failed 6.2%
safety target as met and claims 100% precision where its own JSON says ~55–59%, and
the translation report claims 19-language coverage, 100% Route A precision and 0%
unreadable-image leakage from a 15-language text-only suite with 6 safety strings and
no image test. The core math and exact dish templates are still solid.

---

## Feature verdicts — what works, what is shaky, what is broken

- **English typed allergen checking (ordinary words):** **Works well** for established
  cases; the new failure is the very common umbrella word `fish`, which is not in the
  English name map at all. A profile built from the fish group still gets "No common
  allergens detected" for a label that literally says "fish". **Broken** for that path
  (C1).
- **Foreign typed translation, common allergen vocabulary:** **Still works** for plain
  allergen terms and normal headers; new analysis finds the translator's rule
  "skip every entry marked `ingredient_not_allergen`" wipes out basic wheat foods
  marked harmless in the glossary. **Broken for wheat staples** (C2). Auto-detection
  is separately **broken for non-Russian Cyrillic and many Urdu labels**, and fails
  on Malay labels that contain Indonesian trigger words (H4, H6, M3).
- **Unspaced scripts (Thai/Chinese/Japanese):** **Broken** by substring collisions:
  short glossary allergen strings are accepted inside longer unrelated words and
  translations get fragments replaced with English allergen names (H5).
- **Photo scanning:** **Works** on clean English labels and normal extraction, with
  existing dual-engine/rotation machinery intact. **Broken at the edges that matter**:
  common contains/facility sentences are silently dropped, the 160-character warning
  window corrupts long warnings, multi-photo merges depend on photo order, and the
  app's re-analysis discards the scanner's low-confidence refusal (C3, C4, H1, H2).
- **Barcode:** **Works** for correctly rendered readable barcodes; new flaw is the
  fallback after a failed barcode lookup: it can search by the barcode digits, accept
  an unrelated product from a text search, and call it a 100% barcode match (M20).
  Early barcode-only returns also omit fields the UI expects (L10).
- **Additives:** **English exact names/E-numbers and the data schema still work.**
  New flaws are chemical near-collisions (`sulphates`→sulfites, `aspartate`→aspartame),
  structured-tag-only entries wrongly marked trace, colon-form "May contain:" not
  trace, native-language additive names missed, and foreign negation/trace phrases
  not understood (M5, M6, M9–M11).
- **Spelling corrector:** **Common typos still correct and protected words mostly
  survive**, but the phonetic index bypasses edit-distance limits and rewrites real
  words into allergen words (H7). The benchmark reporting around it is not credible
  as written (H8, M1).
- **Profile/custom allergen parsing:** **Exact, tolerant typo, group and additive-chip
  flows work** in normal cases. Bracketed comma-containing notes lose the whole
  allergen, accented/smart-quote names are rejected before normalization, and
  `rating=None` crashes custom matching (M12–M14, M18).
- **UI state and rendering:** **Normal successful search/scan/profile flows work** and
  raw HTML result cards escape hostile text. Failed searches/scans leave old results
  visible under errors; foreign possible-allergen prompts vanish; scan reading
  selectors go stale; Markdown-context product/OCR text is not escaped; RTL duplicate
  style attributes lose box styling (H10, M17, M19, L1–L3).
- **Dish templates:** **Exact known dishes still work instantly and completely.**
  Loose substring matching makes "cream of tartar" a cream soup and "apple pie spice"
  an apple pie, with false dairy/wheat/egg warnings (M16).
- **Benchmarks/reports/docs:** **Not reliable as evidence.** Spelling reports contradict
  their own JSON and mark a failed target as met; translation reports claim coverage
  and neural engines that the scripts/code don't have; docs contain stale threshold
  values, dead file names and an internal coding-agent prompt left in `docs/` (H8, H9,
  M22, M23, L4, L8).

---

## 🔴 CRITICAL flaws

### C1. Generic English "fish" matches nothing — and a fish profile gets a green safe verdict
`src/name_mapping.json` has 148 keys but **no `fish` entry**. The allergen knowledge
base defines a 25-species `fish` group (`src/allergen_kb.py:97-99`), and the resolver
happily creates a profile group from the typed word `fish`:
`resolve_terms("fish")` returns a group with all 25 species, and the app sidebar
confirms **"Group: Fish (25 foods)"**. But the English parser only knows individual
species and special phrases. Direct checks:

```text
parse_label("fish")          -> {}
parse_label("fish fillet")   -> {}
parse_label("white fish")    -> {}
parse_label("contains fish") -> {}
parse_label("fish fingers")  -> {}
parse_label("fish curry")    -> {}
parse_label("salmon")        -> {'salmon': ...}   # only species work
```

Reproduced end-to-end through `AppTest`: add `fish` in the sidebar
("**Group: Fish** (25 foods)"), type `fish` in the Food tab, click Check. The app
renders the green verdict **"No common allergens detected"** with the reassurance
"Nothing in this text matched the allergen list. No custom allergens were set in your
profile." The profile is non-empty (25 fish species), yet it says no custom allergens
were set and misses the plainest possible fish label.

**Distinct from the old report:** `flaws.md` H6 notes that the glossary's canonical
`fish` key is not an allergen-KB key and that *foreign* generic fish never expands to
the 25 species; H8 lists missing English synonyms including `fish oil`. This finding
is different in two ways: it is the **ordinary English word `fish` itself** (not a
foreign word, not a compound, not `fish oil`), and the **profile group** created from
the same word does not protect the user against that word. `fish`, `fish fillet`,
`white fish`, `contains fish`, `fish fingers` and `fish curry` are all silent misses.
An allergy app that returns "No common allergens detected" for the word "fish" to a
fish-allergic user is false-safe on a top-9 allergen.

### C2. Translator deliberately skips harmless glossary entries, so basic wheat foods are stamped VERIFIED safe
`src/multilingual_translator.py:221-225` sets `eng_name = ... if can_key !=
"ingredient_not_allergen" else None`, then executes `if not eng_name: continue`.
The glossary *does* contain the words for bread/flour/pasta/cake/biscuit in many
languages, but many are classified `ingredient_not_allergen` and are therefore
**never translated at all**. Route A only matches canonical allergen keys, so these
common wheat foods pass both routes with zero allergens and `verified` /
`safe_verdict_allowed=True`:

```text
analyze_multilingual_label("Ingrédients: farine, sucre, eau") # auto -> fr
  -> VERIFIED, safe=True, allergens={}, translated_text="farine, sucre, eau"
analyze_multilingual_label("Zutaten: Brot")                   # auto -> de
  -> VERIFIED, safe=True, allergens={}, translated_text="Broth"
analyze_multilingual_label("Ingredientes: pan")               # auto -> es
  -> VERIFIED, safe=True, allergens={}, translated_text="pan"
analyze_multilingual_label("Ingredienti: pane")               # auto -> it
  -> VERIFIED, safe=True, allergens={}, translated_text="pane"
```

Across a battery of 29 basic wheat-food words in French, German, Spanish, Italian and
Portuguese, **24 of 29 returned no wheat** — French 6/6 missed (`pain`, `farine`,
`pâtes`, `baguette`, `biscuit`, `gâteau`), German 6/6 missed (`Brot`, `Mehl`, `Nudeln`,
`Kuchen`, `Brötchen`, `Weizenbrot`). `Brot` is even rewritten to the English word
"Broth" by the English spelling corrector. The glossary labels these as
`ingredient_not_allergen`; the skip turns a harmless-entry optimisation into a
false-safe for a staple allergen. **Distinct from the old report:** H4 describes words
missing from the glossary or compounds/particles; these entries are *present* and are
deliberately discarded by the translator. H6 describes English concept-word collisions;
this is the multilingual translator's harmless-entry skip (29,373 of 32,687 records are
`ingredient_not_allergen`, making the Route B skip blanket-wide). The result is stamped
VERIFIED safe for bread or flour.

### C3. The app throws away the scanner's low-confidence warning and re-verifies the same text as safe
The scanner itself does the right thing: `scan_photo` can return
`success=True` with a warning such as **"Could not verify ingredients: Image
recognition confidence too low (20%). Unreliable reading."** But `app.py:833-844`
re-runs `analyze_multilingual_label(...)` from the raw text **without passing
`ocr_confidence`**. Because the text itself looks like clean French, the second pass
returns `VERIFIED` / `safe=True`, and the UI renders the green

> **Verified Multilingual Detection**
> **No common allergens detected**

banner and/or allergen cards even though the scanner said the photo was unreliable.

Direct comparison with the same text:

```python
analyze_multilingual_label("lait, blé", selected_language="fr", ocr_confidence=0.2)
# -> VerificationState.COULD_NOT_VERIFY, safe_verdict_allowed=False

analyze_multilingual_label("lait, blé", selected_language="fr")
# -> VerificationState.VERIFIED, safe_verdict_allowed=True
```

Headless `AppTest` with mocked `scan_photo` returning `success=True`,
`mode="ingredient_list"`, text `"sucre, sel"` or `"lait, blé"` and the scanner's
low-confidence warning reproduced the green verified UI after the warning was shown.
**Distinct from the old report:** C1 in `flaws.md` covers the scanner's *own* gate
accepting glare/gibberish. Here the scanner **refuses correctly**; the bug is that the
app discards that refusal, drops the confidence value, and re-verifies the extracted
text anyway. This is a UI/state-plumbing false-safe layered on top of the scanner.

### C4. Photo ingredient extraction silently drops common "Contains…" and facility-warning statements
`src/photo_scanner.py:1065-1155` (`WARN_RE`, `NOISE_RES`,
`extract_clean_ingredient_section`) removes warning/noise sentences from the OCR text
before building the ingredient text. Several ordinary label phrasings make it delete
the allergen statement as noise, leaving no trace in the scanned text or final
verification:

```text
"Manufactured by ACME Foods in a facility that also processes peanuts"
  -> output ingredients: sugar, wheat (peanuts lost)
"Packed by ACME in a factory that also processes milk and egg"
  -> milk and egg lost
"Manufactured by ACME on equipment shared with peanuts"
  -> peanuts lost
"Made by ACME in a facility that processes peanuts. Ingredients: ..."
  -> peanuts lost
"Contains milk, soy. Ingredients: ..."
  -> milk and soy lost
"This product contains milk and soy. Ingredients: ..."
  -> milk and soy lost
```

All **6 of 6** repros were verified directly. The control cases show the boundary is
phrasing-dependent, not a general "warnings ignored" rule: `Contains: milk, soy` with a
colon, `Allergy advice: ...`, and `Distributed by ACME, in a facility ...` work. A
label that says "Contains milk, soy" in plain words (no colon) followed by an
`Ingredients:` section is one of the most common real-world layouts, and the app
reports neither milk nor soy. **Distinct from the old report:** C2 in `flaws.md` is
about free-from subtraction; L4 is about the English parser treating facility warnings
as *direct* rather than trace. Here the photo extractor **deletes the statement
before any parser sees it**, so the allergen disappears completely.

---

## 🟠 HIGH flaws

### H1. Multi-photo merging is order-dependent and can drop the back label's allergens
`merge_scan_results` (`src/photo_scanner.py:1533-1556`) concatenates ingredient text
from multiple photos but keeps verification/matching metadata from the first result.
`app.py:1135-1175` then loads `matched_products[0]["text"]` from the winning result.
Exercised directly:

- `merge_scan_results([front_match, back_ingredients])` where the front matched product
  is Open Food Facts text `"sugar, milk"` and the back ingredients photo says
  `"sugar, wheat flour, milk, peanuts"` returns `mode="product_front"`,
  `matched_products` from the front product, and `ingredients_text` containing the
  concatenated back text. When the app applies that result it loads the front
  `matched_products[0]["text"]` (`"sugar, milk"`), **dropping the back-label peanuts**.
- With an **unmatched front** plus a back ingredients photo, the merged result is
  `mode="product_front"` with `matched_products=[]`: the combined back text is never
  loaded, never re-fused and never re-verified.

The merge order changes the outcome (`[back, front]` behaves differently), and the
merged text is not re-parsed/re-verified after concatenation. **Distinct from old
M15** (barcode/front replace text with Open Food Facts text and use photo-text
verification): this is specifically the multi-photo merge path, where one photo's
metadata overwrites another photo's ingredients. A user photographing the front and
back of a pack can lose the back-label allergen warning.

### H2. The 160-character warning window truncates and corrupts long allergen warnings
`src/photo_scanner.py:1082` defines `WARN_RE` with a fixed 160-character capture
window. Long real-world allergen statements get split, reordered or cut mid-word:

- A 234-character warning was split and reordered; `celery` and `mustard` became
  direct ingredients and stray artifacts (`. . celery...`) appeared in the extracted
  text.
- A padded warning was cut mid-word to `...peanu.`; `parse_label` on that output
  returned `{}`, so **peanut disappeared**.

**Distinct from old L4/M2:** this is the photo extractor's regex window corrupting the
text before parsing, not parser trace-vocabulary or punctuation precedence. Long
facility warnings are exactly the kind of free-text labels the photo path is meant to
handle.

### H3. "Use this reading" discards the cross-reading uncertain-trace warning
`_apply_scan_result` appends the scanner's `uncertain_trace_text` to the ingredient box
when it auto-loads a reading (`app.py:1148-1149`). The manual **"Use this reading in
the ingredient box"** button (`app.py:1372-1378`) sets only `sel_text`, `checked` and
reset flags — it never copies `uncertain_trace_text`. If one OCR reading contains an
uncertain trace warning (for example a possible peanut trace) and the user clicks a
different reading, that warning can be dropped from the text that gets checked.
**Distinct from old C2/M2:** this is not negation/precedence; it is a UI action
throwing away scanner-provided safety metadata.

### H4. All Cyrillic text is detected as Russian with 0.96 confidence and verified safe
`src/multilingual_parser.py:180-181` maps every Cyrillic-script input straight to
`ru, 0.96`. Bulgarian, Serbian and Ukrainian labels therefore get Russian
glossary matching, which finds nothing and still stamps them verified:

```text
analyze_multilingual_label("мляко, брашно, яйце")           # Bulgarian: milk, flour, egg
  -> det=ru, state=VERIFIED, safe=True, allergens={}
analyze_multilingual_label("Состав: млеко, брашно, јаје")   # Serbian: milk, flour, egg
  -> det=ru, state=VERIFIED, safe=True, allergens={}
```

The individual Bulgarian/Serbian/Ukrainian words `мляко`, `брашно`, `яйце`, `млеко`,
`јаје`, `борошно` all return `ru 0.96` and zero Russian glossary hits. **Distinct from
old H3** (which lists German/Spanish/Portuguese/Japanese/Malay/Indonesian auto-detect
problems) and H4 (which notes Greek/Dutch unsupported): this is a blanket script-level
misclassification of all Cyrillic as Russian with a verification stamp, making
non-Russian Cyrillic labels false-safe.

### H5. Unspaced Thai/Chinese/Japanese matching creates cross-allergen false positives and corrupted translations
For `th`, `zh-CN`, `zh-TW` and `ja`, `src/multilingual_parser.py:399-407` accepts any
substring match with no boundary or span masking; `src/multilingual_translator.py:227-237`
then replaces the matched substring inside the word. Exact `ingredient_not_allergen`
entries also fall through to substring matching (`:377-391`). Consequences:

```text
"ขนมปัง" (Thai bread)                 -> cow_milk ("both"), translated "ข cow milk ปัง"
"น้ำมันมะกอก" (Thai olive oil)         -> cow_milk ("both"), translated "น้ำมั cow milk ะกอก"
"タラゴン" (Japanese tarragon)         -> fish, translated "fish ゴン"
"マスカルポーネ" (Japanese mascarpone)  -> fish
"カカオマス" (Japanese cocoa mass)      -> fish
"大豆蛋白粉" (Chinese soy protein powder) -> chicken_egg + soybean
"酪蛋白酸钠" (Chinese sodium caseinate)  -> chicken_egg + cow_milk
```

The substring `นม` (milk) sits inside Thai bread and even straddles `น้ำมัน`+`มะกอก`;
`マス` (fish) matches inside tarragon/mascarpone/cocoa mass; `蛋白` (egg white) matches
inside soy protein/casein. Glossary scan found **72 Thai, 10 zh-CN, 7 zh-TW and 83
Japanese** cross-canonical substring collision pairs. **Distinct from old H4** (which
tested Thai concatenated allergen terms and called Thai 6/6) and H6/H8 (English
concept words): these are false-positive collisions and corrupted translated strings
in the unspaced-script path. The false positives are over-warning, but the corrupted
translations also hide the true ingredient.

### H6. Urdu auto-detection misses 24 of 64 Urdu allergen terms because they lack the eight "distinctive" letters
`src/multilingual_parser.py:139` defines `URDU_LETTERS = [ٹڈڑںےہھپچژگ]`, and `:183-186`
routes Arabic-script text to `ur` only if one of those characters appears; otherwise it
falls to Arabic or unknown. **24 of 64 Urdu allergen glossary terms (37.5%) contain
none of those eight characters**, so all 24 are auto-misdetected and miss:

```text
"بادام" (almond)  -> det=ar, verified, safe=True, allergens={}
"کاجو"  (cashew)  -> det=ar, verified, safe=True, allergens={}
"سویا"  (soybean) -> det=ar/unknown, verified, safe=True, allergens={}
"تل"    (sesame)  -> det=ar/unknown, verified, safe=True, allergens={}
"جو"    (barley)  -> det=ar/unknown, verified, safe=True, allergens={}
```

Other examples include `لسی`/`ملائی` (cow milk), `سوجی` (wheat), `رائی` (mustard),
`فندق` (hazelnut), `جئی` (oat). **Distinct from old H4**, which notes Urdu negation
`نہیں` unknown and Arabic-script issues; this is a specific auto-detection gate that
leaves a third of Urdu allergen vocabulary invisible and verified safe.

### H7. Spelling phonetic candidates bypass edit-distance limits and rewrite real words into allergens
`src/spelling_corrector.py:360-364` adds phonetic-index candidates without checking the
edit-distance/first-letter limits used for SymSpell; scoring and the decision at
`:431-490,609-613` then auto-apply them as `typo_fix`. Verified directly with ordinary
or foreign real words:

```text
correct_text("salvia") -> "halva"   # herb sage -> sesame sweet
correct_text("batata") -> "banana"
correct_text("coasts") -> "oats"
correct_text("wee")    -> "whey"
correct_text("pier")   -> "pear"
correct_text("collie") -> "coley"
correct_text("witt")   -> "wheat"
correct_text("biff")   -> "beef"
```

8 of 10 ordinary words tested were rewritten; `coffee` and `pesto` stayed unchanged.
The transposition special-cost branch at `:466-468` is also unreachable because the
same-length branch captures same-length transpositions first (`whaet→wheat` pays
`cost_base_edit`, not the intended 0.7 transposition cost).

**Distinct from old M9/M12/M14:** M9 is `suggest_name` in the profile box suggesting
innocents (`pearl→pear`, `mild→cow_milk`); M12 is accented/glued tokenisation; M14 is
spelling inventing allergens on foreign words in the multilingual path. This is the
English **label-text** corrector auto-applying phonetic candidates that ignore the
edit-distance policy it enforces elsewhere, turning real English/loan words (including
`sage`-sense `salvia` and sweet-potato `batata`) into allergen words. A label saying
`salvia` gets a sesame warning; `pier` becomes pear.

### H8. Spelling benchmark reports falsely mark a failed safety target as met and claim 100% precision
The checked-in report and README say:

- `reports/spelling_benchmark_report.md:13`:
  **"Silent Miss Rate (Held-out) | ≤ 3.0% | 50.0% | 6.2% | ✅ Target Met"**
  (README `:593` and `reports/spelling_final_report.md:21` use the softer label
  **"✅ Acceptable under cost rule"** on the same failed 6.2% vs ≤3.0% target).
- `reports/spelling_final_report.md:64-66` claims **Precision 100%** for Clean, 1-edit
  and 2-edit end-to-end labels.

But the checked-in `reports/spelling_benchmark_results.json` shows end-to-end 1-edit
precision **58.82%** (TP 20, FP 14, recall 90.91%) and 2-edit precision **54.29%**
(TP 19, FP 16, recall 86.36%). The clean-label end-to-end row is never computed/saved
by `tools/spelling_benchmark.py`; the benchmark report omits precision entirely. The
status column is **hardcoded** in `tools/spelling_benchmark.py:432-437`
(`✅ Target Met`, `✅ Acceptable under cost rule`), so a failed target can never turn
red. **Distinct from old M11**, which recounts documentation numbers and the test
badge; this is the benchmark tool misreporting its own pass/fail and precision against
its own JSON.

### H9. Translation benchmark and final report claim coverage, Route B precision and image safety that were never measured
`tools/translation_benchmark.py`:

- `BENCHMARK_CASES` (`:45`) has **22 labels across only 15 languages**: `bn, hi, ur,
  ar, fr, de, es, it, pt, ru, tr, zh-CN, ja, th, id`. Missing from the app's 19
  languages are **`en`, `ko`, `ms`, `zh-TW`**. README/final report claim full
  multi-language coverage including Korean, Malay, Traditional Chinese and English;
  the tool has a comment mentioning `id/ms` but no Malay case.
- **Route B is never independently measured.** `route_b_correct` is computed (`:262,
  302`) but never used; `rb_hit = len(expected & set(fused_keys))` (`:298`) just reuses
  the fused result. Thus `overall_ra_recall` = 96.47%, `overall_fused_recall` = 96.47%
  and `overall_fused_precision` = 96.47% are the same number, while the report claims
  Route A precision 100% (3/85 misses exist).
- **"Unreadable Image Safe Leakage 0%" is not measured.** The safety suite has only 6
  cases: five same-item free-from statements plus one text-noise string
  (`%%#$@ *&^ ~~~`); there is **no image test at all**. Per-language status is always
  `✅ Passed` (`:360-376`), even when de = 75% or ru = 80%.
- The final report's **77.3% VERIFIED / 18.2% PARTLY / 4.5% COULD_NOT_VERIFY** claims
  "100+ tests" with no script or JSON backing.
- Final report latency **72.93 ms** contradicts benchmark report/JSON **68.47 ms**
  (measured rerun 72.32 ms).
- Final report line 96 says the Bengali review sheet **"Lists all 1,420 Bengali
  terms"**; actual `reports/bengali_review_sheet.md` has **140 table rows** (148
  lines). The bn glossary has 374 records (129 reviewed native_curation + 245
  unreviewed OFF; 234 `ingredient_not_allergen` entries are excluded from the sheet).
  (M11 already notes the glossary count inflation; this is the review-sheet artifact
  claim.)
- The final report's engine comparison table (**Glossary 98.2%/0.4 ms, Opus
  94.1%/180 ms, NLLB 95.0%/450 ms, Argos 89.4%/120 ms**) has no benchmark/tool
  support. **NLLB and Argos are not implemented anywhere**; `transformers` is absent
  from the environment and requirements; the only neural code tries
  `Helsinki-NLP/opus-mt-{source_lang}-en`, which produces nonexistent IDs for Chinese
  (see L8). The claim "Neural Option integrated" is therefore unverified/always
  falls back.

**Distinct from old M11**, which checks README language/glossary counts: this is the
translation benchmark/report claiming measured coverage, independent Route B accuracy,
image safety and evaluated engines that the script does not measure.

### H10. Failed or cleared searches/scans leave the previous ingredients and allergen verdict on screen
`app.py` does not clear the previous source's text/`checked` flag or results on
definitive failure/empty results:

- **Product search** (`app.py:1245-1269`): search a mocked product `alpha` → loads
  `"sugar, cocoa"` and renders results. Then search `zzzznonexistent` (zero hits) or
  make the search raise → "No product found"/error appears, but the old ingredient
  text, `checked=True`, and old allergen cards remain visible below. Clearing the
  query also leaves the old result at first.
- **Food/dish search** (`app.py:1219-1228`): successful `"pasta"` followed by failed
  `"xyz"` leaves old pasta ingredients and cards under the warning.
- **Photo scan** (`app.py:1140-1142,1171-1175`): successful scan followed by failed
  scan leaves old scanned text and results under the error.

The user sees the error and the previous answer together, with nothing marking the
answer as belonging to the failed query. **Distinct from old L7** ("clearing the
search box makes the 'No product found' guidance vanish") and H7/M3: this is stale
successful results persisting across failed/empty operations.

---

## 🟡 MEDIUM flaws

### M1. The spelling benchmark's evaluation itself is misaligned, so its numbers measure the wrong thing
In addition to the false report status (H8), the benchmark logic has these defects:

- `tools/spelling_benchmark.py:293-307` adds **`res.possible_allergens`** (unconfirmed
  prompts, never applied in the app) into the detected allergen set, inflating false
  positives. Ground truth also omits valid knowledge-base allergens present in the
  labels: label 1 contains onion/tomato; label 2 contains rice/palm_oil/extra tree
  nuts, and the parser returns all 8 tree nuts for "Tree Nuts" while the expected list
  only has 3. Label 2's trace sentence "also handles fish and egg" has fish missing
  from expected; label 0 typo 2 detects false `chicken_egg` from the lecithin/butter
  path.
- The dataset has a `run_together_set` of **12 cases never evaluated** by the
  benchmark. `scanned_metrics` is computed and saved in `spelling_benchmark_results.json`
  (17/17 corrected) but omitted from the Markdown report.
- The table calls itself **"Held-Out Words (20%)"**, but shows 48/150 cases = **32%**.
  The word-vocabulary split is 321/1602 = 20% of vocabulary words; held-out targets
  include 5 words also in `train_words` (`gluten`, `prawn`, `prawns`, `semolina`,
  `shrimps`) and 40 held-out vocabulary words are in the protected list. The split is
  tagged by target/canonical, not actually hidden from the corrector.
- Code drift: rerunning the current tool gives train `possible=3, silent=6` vs the
  checked-in JSON's `possible=2, silent=7`, and latency 0.08/1.49 ms vs checked-in
  0.13/2.59 ms. The held-out result remains 43/2/3 = 6.25% silent miss.

### M2. `in_glossary_agreed()` returns True on any overlap, contradicting its own 50% rule
`src/multilingual_fusion.py:285-294` has a docstring/comment "Agreement if overlap is at
least 50%", but the code is `return len(g_keys & p_keys) > 0`. A direct call with
`{"a","b","c"}` vs `{"a","d"}` (1 of 4 union) returns `True`. In practice
`analyze_multilingual_label("乳, 卵, 小麦", selected_language="ja")` gets glossary keys
`{cow_milk, chicken_egg, wheat}` vs parser keys `{wheat}` (1/3 overlap) and is stamped
`verified` with reason "verified with high confidence". `"lait, mais, tempor"` gets
glossary `{cow_milk}` vs parser `{cow_milk, mahi_mahi, soybean}` and is also verified
despite two Route B-only hallucinations. **Distinct from old M14** (provenance
overstates independence): this is a threshold/rule contradiction inside the agreement
function that lets diverging routes count as verified.

### M3. Malay labels are classified as Indonesian when trigger words are present
`src/multilingual_parser.py:215-218` puts `gula, minyak, tepung, garam` in the `id`
trigger list and repeats them in `ms`; the `id` branch is checked first, so Malay
labels containing those common words are routed to Indonesian:

```text
analyze_multilingual_label("Ramuan: gula, mentega kacang")  # Malay: sugar, peanut butter
  -> det=id, VERIFIED, allergens={cow_milk}
     (Indonesian "mentega" = butter; peanut missed)
```

`Ramuan: gula, kacang soya` also detects `id`, not `ms`. Of Malay-only allergen terms,
45 are absent from the Indonesian glossary, and 20 tested Malay-only terms were
**0/20** detected as `ms` (mostly `en` or `id`). **Distinct from old H3**, which notes
Malay/Indonesian *allergen-only* labels fall to English 0/7; this is the
trigger-present cross-language mismatch that produces a phantom cow's milk and misses
peanut in a verified Malay label.

### M4. CJK full stop `。` and Urdu `۔` are not normalized/split; clauses merge and allergens degrade or vanish
`src/multilingual_parser.py:48-66` maps many punctuation marks (`，`, `、`, `；`, `：`,
danda, etc.) but **not `。` U+3002 or `۔` U+06D4**; `:253-266` splits only on
`, ; \n • । ॥ .`. Consequently a whole Chinese sentence can become one item:

```text
"配料：牛奶。可能含有花生。"  -> one item; cow_milk kind="trace" instead of direct,
                              translated "cow milk 。可能含有 peanut 。"
"配料：牛奶。不含花生。"      -> one item; 不含 marks the whole item negated,
                              cow_milk is deleted: allergens={}
```

Japanese `原材料：牛乳。卵を含む。` and Thai `ส่วนประกอบ: นม。อาจมีถั่วลิสง` also stay
unsplit. **Distinct from old M2** (comma trace lists in a single sentence): this is a
missing sentence terminator in the normalization/splitting table.

### M5. Non-English additive names are missed; the Bengali test only passes because E211 is also present
`src/additive_detector.py:311-324` indexes English names/synonyms only, and the
translator skips non-allergen glossary entries (`src/multilingual_translator.py:221-225`),
so native additive names never reach the detector:

```text
"Zutaten: Wasser, Natriumbenzoat"                 (de) -> additives=[]
"المكونات: ماء، بنزوات الصوديوم"                  (ar) -> additives=[]
"উপকরণ: পানি, সোডিয়াম বেনজয়েট"                   (bn) -> additives=[]
"उपयोग: पानी, सोडियम बेंजोएट"                     (hi) -> additives=[]
```

French `benzoate de sodium` and Spanish `benzoato de sodio` match only by
English-substring/fuzzy accident. The Bengali test assertion at
`tests/test_multilingual_translation.py:300` includes `(E211)` alongside the Bengali
name; removing `(E211)` makes `additives=[]`, showing the Bengali name itself is not
detected. **Distinct from old H5/L5** (E-number spacing and residue patterns): this is
native-language additive vocabulary coverage.

### M6. Additive negation and trace rules are English-only, so foreign free-from additives are falsely flagged
`src/additive_detector.py:79-100` has English-only `NEGATION_*` and `TRACE_PATTERNS`;
`src/multilingual_fusion.py:167-181` runs the detector on both foreign original and
translated text. Five foreign negation controls all fail, and French trace wording is
not marked trace:

```text
"Ingrédients: eau, sans E211"        -> benzoates present, is_trace=False
"Zutaten: Wasser, ohne E220"         -> sulfites present, is_trace=False
"Ingredientes: agua, sin E211"       -> benzoates present, is_trace=False
"Ingredienti: acqua, senza E211"     -> benzoates present, is_trace=False
"المكونات: ماء، بدون E211"            -> benzoates present, is_trace=False
"Ingrédients: eau, peut contenir des traces de E211" -> benzoates present, is_trace=False
```

`detect_additives("eau, sans E211")` → `['benzoates']`. English controls (`without
E211`, `E211 free`, `may contain traces of E211`) work. **Distinct from old M1**
(allergen parser contains-no X) and L5 (dead English additive negation patterns):
these are absent foreign-language additive negations/traces.

### M7. Arabic harakat and tatweel are not normalized; vocalized milk is missed and verified safe
`src/multilingual_parser.py:71-95` applies NFC, zero-width and digit/punctuation
translation but does not strip Arabic diacritics (harakat U+064B–U+065F/U+0670) or
tatweel U+0640. The glossary has plain `حليب`; vocalized/stretched forms miss:

```text
analyze_multilingual_label("حَلِيب", selected_language="ar")   -> VERIFIED, safe=True, allergens={}
analyze_multilingual_label("حليــب", selected_language="ar")   -> VERIFIED, safe=True, allergens={}
analyze_multilingual_label("حليب", selected_language="ar")     -> cow_milk (both)
```

Both vocalized variants were reproduced missing and verified safe. **Distinct from old
M12** (English parser Unicode/accent issues): this is Arabic diacritic/tatweel
normalization in the multilingual path.

### M8. The multilingual path falsely flags plant milks and non-dairy butters as cow's milk
Exact non-allergen glossary entries fall through to substring matching
(`src/multilingual_parser.py:377-391,399-407`), and translation then replaces the
substring (`src/multilingual_translator.py:221-237`). Verified 9/9 false cow's-milk
flags, all stamped verified:

```text
"lait de coco"      (fr) -> cow_milk, translated "cow milk de cocoa"
"lait d'amande"     (fr) -> cow_milk
"beurre de cacao"   (fr) -> cow_milk, translated "cow milk de cacao"
"burro di cacao"    (it) -> cow_milk
"mentega koko"      (ms) -> cow_milk
```

`beurre de cacao` is actually present as `ingredient_not_allergen` in the glossary
(`data/translation/multilingual_glossary.json`), which makes the fall-through the
cause. **Distinct from old H8** (English parser plant-milk asymmetry): this is the
multilingual glossary/translator path.

### M9. Additive fuzzy matcher falsely flags unrelated chemicals as sulfites or aspartame
`src/additive_detector.py:550-593` accepts any single word ≥8 characters within one
Levenshtein edit of an additive name/synonym, which includes chemically distinct real
words:

```text
detect_additives("sulphates")             -> sulfites (confidence 0.85, synonym)
detect_additives("sulfates")              -> sulfites (0.85)
detect_additives("aspartate")             -> aspartame (0.85)
detect_additives("water, sugar, sulfates")-> sulfites
```

Sulfates are not sulfites, and aspartate is not aspartame; on a label with no additive
this produces a false tier-1 sulfite warning. **Distinct from old L5** (known residue
cases) and H5 (E-number format): this is the fuzzy candidate rule over normal words.

### M10. Structured-tag-only additive matches are marked `is_trace=True`
`src/additive_detector.py:624` (duplicated at `:730`) computes trace status with
`all(... if o.match_kind != "structured_tag" ...)` over an empty filtered sequence;
`all([])` is `True`, so a tag-only detection becomes a trace:

```python
detect_additives("Water, sugar", structured_tags=["en:e102"])
# -> [AdditiveMatch(additive_id='tartrazine', match_kind='structured_tag',
#                   is_trace=True, confidence=1.0)]
```

The rendered card shows a "Precautionary trace" pill although the Open Food Facts tag
is not a trace statement. Also, the synthetic structured-tag occurrence has position
`(-1,-1)`, which can sort ahead of a real text occurrence when both exist (combined
text+tag gives `is_trace=False` because text occurrence exists, but the primary
position can still be `(-1,-1)`). **Distinct from old M3** (OFF tags never reach the
detector due to a dead session key): this is a bug inside the detector when given
structured tags directly.

### M11. Additive "May contain: sulphites" is not recognized as a trace
`TRACE_PATTERNS` (`src/additive_detector.py:95-101`) requires `may contain\s+` before
the optional `traces of`, so a colon after "contain" breaks it:

```text
detect_additives("May contain: sulphites")           -> sulfites, is_trace=False
detect_additives("May contain traces of: sulphites") -> sulfites, is_trace=True
```

The common label format "May contain: …" is found as a direct additive instead of a
precautionary trace. **Distinct from old M2** (allergen may-contain punctuation
precedence): this is the additive detector's own trace regex.

### M12. Bracketed user input containing a comma loses the allergen entirely
`src/term_resolver.py:458` splits the raw input on commas **before** `clean_term_piece`
removes bracket contents (`:111-114`). A parenthetical note inside an allergen entry
therefore splits the entry into rejected fragments:

```text
resolve_terms("peanut (contains milk, egg)")
  -> [rejected "peanut (contains milk", rejected "egg)"], zero matched allergens
resolve_terms("peanut (milk, egg)")  -> rejected fragments
resolve_terms("peanut [note, x]")    -> rejected fragments
resolve_terms("peanut (severe)")     -> matched Peanut   (no comma, works)
```

The length check `:108` also runs before bracket stripping, so a long bracketed
annotation can reject a short term. **Distinct from old M8/M9** (group overwrite /
suggestion click flows): this is raw delimiter parsing order in `resolve_terms`.

### M13. Resolver rejects accented, non-ASCII and smart-quote terms before normalization
`src/term_resolver.py:116-122` validates with `re.search(r"[^a-zA-Z\s\-\'\.]", s)`
**before** running NFKD accent stripping at `:122`. Typing accented or curly-quote
custom allergens therefore gives "Please use plain words (letters, spaces, and hyphens
only)." even though normalization is intended:

```text
resolve_terms("café")            -> rejected
resolve_terms("sésame")          -> rejected
resolve_terms("lácteos")         -> rejected
resolve_terms("crème fraîche")   -> rejected
resolve_terms("牛奶")             -> rejected
resolve_terms("арахис")          -> rejected
# UI curly apostrophe: "devil’s food" -> rejected
```

`resolve_terms("cafe")` resolves normally. The UI hint says plain letters/spaces/
hyphens only, but accented Latin letters look like ordinary words and are rejected
before the code's own normalization step can help. **Distinct from old M12** (label
text Unicode) and M9 (profile suggestions): this is the profile-entry validator's
order of checks, including smart-quote rejection.

### M14. Custom allergen matcher crashes on `rating=None` and misses hyphen/glued multi-word targets
`src/term_resolver.py:573` does `rating = int(item.get("rating", 2))`; an explicit
`None` value (from a malformed/partial profile) raises

```text
TypeError: int() argument must be a string, a bytes-like object or a real number,
not 'NoneType'
```

during `match_custom_allergens`, taking down the scan rather than defaulting. Also,
for a custom multi-word target `peanut_butter`, label text `"peanut-butter sandwich"`
and `"peanutbutter sandwich"` return `[]`; the exact regex `:587` requires whitespace
between words and the tolerance path `:604-631` only handles single-word targets.
**Distinct from old H12/M12** (model inference rating validation; label unicode/glued
words in the English parser): this is the custom-allergen matcher's input coercion and
normalization.

### M15. Newlines inside trace statements misclassify allergens as direct or derived
`src/nlp_parser.py:78` defines `TRACE_RE` with `[^.\n]*`, so a line break inside a
precautionary statement truncates the trace capture; the rest of the line is scanned
as ordinary text (`:130,146`):

```text
parse_label("May contain traces of peanuts\nand milk")
  -> cow_milk: direct/high; peanut: trace/low
parse_label("May contain traces of\npeanuts")
  -> peanut: direct/high
parse_label("May contain traces of peanuts, tree\nnuts and sesame.")
  -> peanut + all tree nuts: derived/medium; sesame: direct/high
```

The last case also lets `nuts` from the next line trigger all tree nuts through the
hidden KB. **Distinct from old M2/L4** (comma precedence and trace vocabulary):
line-wrapping in the trace regex is the specific cause here.

### M16. Culinary template substring matching hijacks unrelated condiments and spices
The local template resolver uses broad substring checks, including `"cream soup" in q
or "cream of" in q` (`src/food_fetcher.py:230-243`) and `if key in q` (`:245-252`), so
ordinary condiment/spice/mix queries match a full dish template:

```text
resolve_culinary_template("cream of tartar")
  -> Traditional Cream Soup: heavy cream, whole milk, butter, wheat flour (roux)...
resolve_culinary_template("cream of rice")   -> same cream soup template
resolve_culinary_template("cream of coconut")-> same cream soup template
resolve_culinary_template("apple pie spice") -> Apple Pie (wheat flour, butter, egg)
resolve_culinary_template("pancake mix")     -> Pancake
```

Cream of tartar contains no dairy or wheat, and apple pie spice contains no wheat,
butter or egg; the template produces false allergen warnings. **Distinct from old H7**
(online fallback wrong dish/fabricated ingredients; exact templates praised): this is
the offline template resolver's boundary-free substring matching.

### M17. The foreign/multilingual path silently drops possible-allergen prompts
`app.py:828-915` calls `analyze_multilingual_label`; the foreign branch sets
`spelling_res = None` and `app.py:988-995` only renders possible-allergen banners/buttons
from `spelling_res.possible_allergens`. But `multi_res.possible_allergens` can be
non-empty:

```text
analyze_multilingual_label("lait, cashw", selected_language="fr")
  -> possible_allergens=[('cashw', 'cashew', 0.88)]
```

In the app, forcing Label language = French and checking `lait, cashw` shows no
"Yes, this is an allergen" / "No, ignore" prompt, so the uncertain cashew is silently
dropped instead of confirmed. **Distinct from old M9/M7** (English-profile suggestion
protection and spelling toggle): this is the multilingual result path never rendering
its own `possible_allergens`.

### M18. Profile assembly drops an independently selected Known allergen when unchecked from a group
`app.py:579-603`: when a user selects `cashew` in **Known allergens**, adds the
**tree nuts** group, and then unchecks `cashew` from **Active Tree nuts members**,
`already_slid` includes all group `all_members` (`:580-581`), so `cashew` is excluded
from `standalone_chosen`; the final loop over `chosen` (`:592-596`) skips it because
it is neither in `standalone_chosen` nor `other_matched`, and the group loop
(`:601-603`) only adds active `members`. The profile therefore loses `cashew` even
though it is still checked in Known allergens. Checking the label `"cashew"` then shows
only "Possible cross-reaction / None of your allergens" instead of a direct match.
**Distinct from old M8**, which notes the opposite/related symptom (unchecking a member
does *not* remove an individually-added same allergen, and standalone sliders are
suppressed): here the independently selected known allergen actually **disappears from
the profile** because the group exclusion uses `all_members` while expansion uses
`members`.

### M19. Scan reading and matching-product selection state goes stale across scans
Three related session-state bugs in `app.py`:

- **Reading radio** (`app.py:1355-1378`): `st.radio(..., index=chosen_idx,
  key="ocr_reading_choice")`. Streamlit keeps the old session value when the key
  already exists, so after a first scan with 3 readings and selecting index 1
  (`peanut, sugar`), a second scan whose chosen reading is index 0 (`wheat, egg`) and
  index 1 is `milk, egg` keeps index 1 selected: preview shows `milk, egg` while the
  ingredient box initially shows `wheat, egg`, and clicking **Use this reading** loads
  `milk, egg`. (An out-of-range old index resets to 0 without crashing.)
- **Single-reading diagnostic box** (`app.py:1379-1381`): fixed `key="ocr_raw_disp"`;
  after scanning `"milk, sugar"` then `"soy, egg"`, the ingredient box updates to
  `"soy, egg"` but the disabled **Extracted / Healed Text** area still displays
  `"milk, sugar"`.
- **Matching products dropdown/hits** (`app.py:1143-1175,1375-1378`): the dropdown is
  cleared for a normal non-empty ingredient scan, but not on empty-ingredient, error
  or front branches, so previous `hits`/`hit_pick_scan` persist. Clicking **Use this
  reading** on an alternative front-pack OCR reading changes the ingredient text but
  leaves the old **Matching products** dropdown selection/hits bound to the previous
  product. `docs/photo_improve.md` itself warns about fixed-key text areas, yet the
  pattern remains.

**Distinct from old L7** (photo smalls like reader cache/upload cap) and M15 (photo
verification): this is stale widget/key state across scans.

### M20. Failed barcode lookup falls through to text search and is mislabeled as a 100% barcode match
On a barcode lookup, the app tries Open Food Facts product endpoints; if that fails,
the search path can use the barcode digits as a text search query. With a mocked
unrelated product returned by that text search:

```text
search_products("5901234123457")  # barcode lookup misses, search.pl returns an unrelated product
  -> match_source="barcode", match_score=100.0
```

The unrelated product is displayed as a barcode match with 100% score. Files:
`app.py:240-270`, `src/photo_scanner.py:1401-1412`. **Distinct from old M15**
(barcode matches have no identity guard and first hit wins) and M16 (decode size/
Code128): this is specifically the lookup-failure fallback path converting a failed
barcode read into a bogus text search and mislabeling its provenance/score.

### M21. Language-mismatch warning in `scan_photo` is unreachable; forced wrong-language OCR verifies safe
`src/photo_scanner.py:1516-1520` checks
`if multi_res.detected_language != label_lang`, but the forced `label_lang` is echoed
back as the detected language in `src/multilingual_fusion.py:141-143`, so the
condition is never true. Forced Chinese OCR with `label_lang="en"` or `"ar"` returns
`warnings=[]`, state `verified`, 0 allergens, and the app banner displays the forced
language. **Distinct from old C1** (forced-language codes trusted at 1.0): this is a
specific dead warning branch in the scanner that means a user's wrong language pick is
never surfaced as a mismatch, while OCR still verifies the output.

### M22. Spelling mode/threshold docs are stale and reference nonexistent config fields and a missing doc
`docs/spelling_modes_and_thresholds.md` says:

- typed/scanned confident thresholds **0.72 / 0.70**, margins **0.15 / 0.12**, prior
  floor **100.0**, scanned adjacent key cost **1.0**;
- `SpellingConfig` in `src/spelling_corrector.py:42-68` actually has **0.68 / 0.65**,
  margins **0.12 / 0.10**, floor **250.0**.
- The doc names fields `adjacent_key_cost`, `standard_edit_cost`, `auto_apply` and
  claims per-mode `auto_apply`; the code fields are `cost_adjacent_key`,
  `cost_base_edit`, etc., and there is no `auto_apply` setting.
- The doc and `src/spelling_corrector.py:4` reference `docs/04_spelling_correction.md`,
  which does not exist.

**Distinct from old M11** (README counts/languages): this is stale algorithm config
values and dead references in a technical doc.

### M23. An internal coding-agent prompt is left in docs; README calls it a spec; old paths/reports are stale
- `docs/photo_improve.md` is titled **"AllerScan photo scanning: instructions for the
  coding agent"** (line 1), tells a coding agent to create a git branch (lines 42-43),
  save backup copies, expects a 24-test total (line 88), and references nonexistent
  paths/docs/old project paths (`allerscan_4/`, `docs/05_ingredient_translation.md`,
  `docs/04_spelling_correction.md`, `docs/01_asthma_levels.md`, old branch/backup
  names). `README.md:381` advertises it as **"Photo scanner specification & verification
  checklist"**.
- `reports/audit_report.md` and `reports/baseline_report.txt` describe old behavior
  and numbers (for example "Not sure"/safety notice absent and N=49,298) that no longer
  match the app (both exist; clean N=49,322). README's reports list neither labels them
  historical nor lists them.
- Older docs carry stale test counts (spelling final says 126; photo prompt says 24;
  actual suite 146) and stale implementation expectations. The instructions' own
  branch/backup/process steps were not followed by the repo.

**Distinct from old M11** (specific README number errors): this is leaked internal
process text, dead doc references and stale historical reports presented alongside
current docs.

---

## 🟢 LOW flaws / nitpicks

- **L1. RTL Arabic original text loses its box styling.** `app.py:883-886` builds
  `rtl_style = ' dir="rtl" style="text-align: right;"'` and then emits a second
  `style="background:#F8F9FA; border:1px solid ...; padding:...; font-size:14px;"` on
  the same `<div>`. HTML parsers ignore the duplicate second `style`, so the RTL box
  loses background/border/padding/font styling that LTR text has.
- **L2. Singular grammar error in the verdict headline.** `app.py:783` renders
  **"Contains 1 of your allergen"** for a single known/custom allergen; should be
  "allergens".
- **L3. Untrusted OCR/OFF/query text is interpolated unescaped into Markdown UI.**
  `app.py:417,423` (rejected-input warning), `:1157` (low-confidence words), `:1166,
  1168` (matched product name/brand in `st.success`), `:1173-1175` (product candidates),
  `:1226` (food name note), `:1264-1265` (search suggestions), `:1343-1353` (scanner
  detail captions). A mocked product name `**Evil** [link](https://example.com)` becomes
  bold/link Markdown; raw HTML tags are sanitized by Streamlit, so this is UI
  spoofing/formatting, not raw XSS. Raw HTML result cards correctly escape source text.
- **L4. README promises UI controls that do not exist.** `README.md:189` claims
  confident spelling corrections get an **"instant undo toggle"** (there is only a
  global sidebar `Check spelling` checkbox and Yes/No possible buttons; no undo code),
  `README.md:237` and `:324` claim **"Editable original foreign text"** / **"Side-by-Side
  Original Foreign & Translated Text Editor"**, but `app.py:883-888` renders the
  original foreign text as a static escaped `<div>`, not an editable editor.
- **L5. `statement_phrases.json` headers are dead data; hardcoded header regex omits documented headers.**
  `src/multilingual_parser.py:240` hardcodes only 13 header patterns; the `headers`
  arrays in `data/translation/statement_phrases.json:3-9` (and per language) are never
  read anywhere. `split_ingredient_items("Composition: lait", "fr")`,
  `"원재료명: 우유" (ko)`, `"原材料: 牛乳" (ja)`, `"ส่วนผสม: นม" (th)`,
  `"Ramuan: susu" (ms)`, `"Inhaltsstoffe: ..." (de)`, `"Contenido: ..." (es)`,
  `"Komposisi: ..." (id)`, `"İçindekiler: ..." (tr)`, `"घटक: ..." (hi)`,
  `"اجزاء: ..." (ur)` all leave the header in the first item/translated text.
- **L6. Bengali E-number prefix misses a colon with no space.** The lookbehind at
  `src/multilingual_parser.py:91` is `(?<=[\s,;.(/])` — no colon. 
  `normalize_multilingual_text("উপকরণ:ই১০২")` → `"উপকরণ:ই102"` (E-prefix not
  converted, additive missed); `"উপকরণ: ই১০২"` works → `"উপকরণ: E102"`.
- **L7. Glossary maps barley gluten to wheat.** `data/translation/multilingual_glossary.json:49157`
  maps `"term": "barley gluten"` to `canonical_key: wheat`, and `:49131` maps
  `"glutine d'orzo"` to `wheat`; `get_glossary_matcher().match_full_text("barley gluten", "en")`
  returns wheat, and Italian `glutine d'orzo` returns only wheat, missing barley.
- **L8. Neural translation model IDs are wrong for Chinese/Japanese and the claimed startup diagnostic is absent.**
  `src/multilingual_translator.py:293` builds `Helsinki-NLP/opus-mt-{source_lang}-en`,
  producing nonexistent `opus-mt-zh-CN-en` / `opus-mt-zh-TW-en` for Chinese
  (`docs/translation_languages_and_licences.md` lists `opus-mt-zh-en`). Docs list
  Japanese `opus-mt-jap-en` while code builds `opus-mt-ja-en`.
  `docs/translation_guide_and_maintenance.md:115` claims a startup availability
  diagnostic, but the translator `__init__` only constructs fallback and runs no
  startup check. `transformers` is absent from the environment/requirements, so the
  neural route always falls back.
- **L9. `parse_off` corrupts free-text traces, drops whitespace-only English fields, and crashes on list traces.**
  `src/food_fetcher.py:319` does `replace("en:", "")` on free text: a product with
  `traces: "gluten: wheat"` becomes `"May contain traces of glut wheat."`; a mixed
  `"en:gluten,fr:lait"` leaves `"fr:lait"`. At `:316-318`
  `ingredients_text_en="   "` (whitespace-only) makes `parse_off` return `[]` instead
  of falling back to `ingredients_text="water, milk"` because `or` sees the non-empty
  spaces before `.strip()`. `"traces": ["en:milk"]` raises `AttributeError: 'list'
  object has no attribute 'replace'`.
- **L10. Barcode-only early return lacks fields the app reads.** `src/photo_scanner.py:1414-1418`
  returns a barcode-only result without `multilingual`, `verification_state`,
  `safe_verdict_allowed`, `scan_seconds`; the app displays `Time: ?` and downstream
  state assumptions break. **L11. Malformed image/barcode inputs throw uncaught
  exceptions.** `scan_photo(b"not an image")` raises `PIL.UnidentifiedImageError`
  uncaught (only `RuntimeError` is caught at `:1372-1375`); a barcode hit lacking
  `"text"` raises `KeyError` in the early return.
- **L12. White packaging is falsely flagged as glare.** `assess_quality`
  (`src/photo_scanner.py:338,346-347`) treats low-saturation brightness as glare; a
  white synthetic label with gray ≥250 fraction 0.97 produced the warning "Large
  bright/glare areas detected." — normal white packaging triggers a scary quality
  warning.
- **L13. `tools/scan_diagnose.py` ignores RTL reading order.** Lines `99,106` call
  `group_boxes_into_lines` without `is_rtl` and sort boxes by raw y/x; RTL text and
  same-line order come out reversed in diagnostics.
- **L14. Synthetic photo test metadata disagrees with the parser; no separate Tesseract benchmark report.**
  `tools/make_synthetic.py` expects for label 2 celery/mustard but the parser returns
  extra `chicken_egg`, onion and tomato; for label 3 expected 4 allergens while the
  parser returns many extra tree nuts/palm_oil/rice. The photo prompt asks for a
  separate Tesseract benchmark report, which is absent.
- **L15. Additive schema validator misses collisions on `display_name` and INS numbers.**
  `src/additive_detector.py:173-190` validates `e_numbers`, `us_names` and `synonyms`
  but not `display_name` or `ins_numbers`, even though `_build_indexes` (`:266-269,
  311-324`) indexes them. Setting additive 0's `display_name` to additive 1's synonym,
  or duplicating an `ins_numbers` value, still returns `validate_additive_data(data) == []`;
  the lookup maps silently overwrite.
- **L16. `pipeline.clean_raw` crashes on an empty or all-invalid dataframe.**
  `src/pipeline.py:186-187`: `np.array([]) & bool_series` raises
  `TypeError: ufunc 'bitwise_and' not supported...`; after guarding that,
  `pd.DataFrame([...])` at `:195` lacks expected columns. Verified with an empty
  dataframe carrying the required columns.
- **L17. Model emits a ghost driver for a missing feature; malformed `known_allergens` crashes.**
  `src/model.py:123-130,187-195`: with all profile flags `None`,
  `predict_severity` drivers still include `{'label': 'Overall atopic burden',
  'impact': -0.09}` even though `atopic_burden` is NaN/missing. Also
  `predict_severity({"known_allergens": ["peanut"], ...})` or `"peanut"` raises
  `AttributeError: 'list'/'str' object has no attribute 'items'` at `:145`
  (app passes a dict, so this is an API edge).
- **L18. `user_sensitivities` ignores E-numbers and US names.** `src/additive_detector.py:627-631`
  checks only `additive_id`, `display_name` and synonyms:
  `detect_additives("water, E102", user_sensitivities={"e102"})` returns
  `is_user_listed=False`, though a user entering an E-number should be recognized.
- **L19. Fractional profile rating parsing is inconsistent.** `parse_profile("peanut:2.9")`
  returns NaN while `_clean_profile("peanut:2.9")` rounds to `peanut:3`;
  `parse_profile("peanut:1e2")` becomes `1.0`. Low/data-format edge.
- **L20. Spelling transposition special-cost branch is unreachable.** In
  `src/spelling_corrector.py:466-468`, the same-length branch above catches
  transpositions first; `whaet→wheat` pays `cost_base_edit` instead of the intended
  0.7 transposition cost.

---

## What genuinely works well (new checks)

- **Baseline health:** `/home/maimuna/pytorch_env/bin/pytest tests/ -q` → **146 passed,
  1 warning** (the known XGBoost GPU/CPU fallback warning) in ~9.2s. No new crash in
  normal flows was found.
- **Core model/cross-reaction/KB invariants:** the exhaustive pair check still finds
  20,306 ordered pairs with no NaN, zero diagonal, symmetric W, and the 143-allergen
  KB keys all covered by groups/weights. No new math flaw was found beyond old report
  findings; the new model issues are the low-severity ghost driver and malformed API
  input crash (L17).
- **Data generator:** rerunning `training/generate_dataset.py` into `/tmp/opencode`
  produced byte-identical `allergy_raw_50k.csv` and `DATA_CARD.md`; clean raw still
  gives 49,322 rows / 21,876 persons.
- **Additive data hygiene:** 34 additives with tier split 3/17/14, zero cross-additive
  alias collisions, no missing required fields; `tools/validate_asthma_data.py` 9/9
  checks remain consistent with dataset/report. Exact English additive names and
  E-numbers work; existing additive data tests pass.
- **Multilingual normalization basics:** Bengali/Devanagari/Arabic-Indic/Eastern Arabic
  digits, Bengali danda, Arabic comma/semicolon, fullwidth comma/brackets, zero-width/
  bidi stripping and native E-prefix at string start/after space round-trip correctly.
  Parenthesis-preserving ingredient splitting works for nested commas/brackets; period
  decimal protection works for `12.5`; normal hyperlink/placeholder/percentage/unit
  protection works for ordinary inputs.
- **Foreign glossary/common-word basics:** common allergen terms across all 19 languages
  still match in Route A; normal provenance (`both`/`glossary`/`translation`) works on
  ordinary labels; standard sentence splitting on `.` works for fr/de/es/en/ar;
  standard English/French trace/negation controls pass.
- **Photo machinery on standard inputs:** standard clean English label extraction
  still works; existing rotate/blur/dark/small/JPEG photo handling and dual-engine
  machinery are unchanged; Chinese auto/forced scans that were verified before remain
  working where the text is clean. `tools/scan_benchmark.py` on 1 synthetic photo
  reports precision/recall 1.0 and word F1 ≈0.974; `tune_easyocr --stand-in` exercises
  48 combos; `tools/make_synthetic.py` builds 27 images / 54 files. Barcode
  checksum/decode/lookup works end-to-end at readable sizes and checksum validation is
  correct for valid/invalid cases.
- **Dish templates:** exact known dish templates (biryani variants, pad thai, caesar,
  carbonara, etc.) remain instant, complete and network-free; the new flaw is only the
  loose substring fallback for condiments/spices.
- **UI successful flows:** headless AppTest boots all three tabs and profile form
  without crash; successful search/food/scan flows, per-source state isolation on
  success, known-allergen/group/custom/additive-chip flows, rating sliders, possible
  Yes/No in the English path, additive note toggles, raw-HTML card escaping of
  `<img onerror>` source text, Arabic translation/provenance rendering, and per-scan
  reading preview (single scan) all work.
- **Benchmark reproducibility caveats are honest where they exist:** generator output
  is byte-reproducible; `tools/validate_asthma_data.py` and additive validator checks
  are consistent with the dataset/report; large parts of the 146-test suite genuinely
  pass.

---

## Fix order (suggested)

1. **C1** — Add generic `fish` to the English name map / alias resolution and make
   umbrella profile groups fire on their own umbrella word. Add tests for `fish`,
   `fish fillet`, `white fish`, `contains fish`, `fish fingers`, `fish curry` with a
   fish-group profile.
2. **C2** — Stop skipping `ingredient_not_allergen` entries before wheat/allergen
   translation: either map basic wheat foods (`pain`, `farine`, `brot`, `mehl`, `pan`,
   `pane`, etc.) to wheat or translate harmless entries as well, and do not award
   `VERIFIED` when both routes only saw skipped/untranslated text.
3. **C3** — Carry the scanner's `ocr_confidence` and `verification_state` into app
   re-analysis; never re-run `analyze_multilingual_label` without `ocr_confidence`,
   and never render a green safe verdict after a scanner refusal.
4. **C4/H2** — Preserve allergen statements through photo extraction: capture
   contains/facility warnings before noise stripping, allow "Contains milk, soy.
   Ingredients:..." and sentence-bounded warnings, and remove the 160-character window
   limit (or make it clause-aware) without truncating words.
5. **H1** — Make multi-photo merge order-independent: union back/front ingredient
   text, re-run fusion/verification on the merged text, and do not let front
   `matched_products` discard back-label text (or explicitly choose/annotate which
   source is authoritative).
6. **H4/H5/H6/M2/M3/M4/M7/M8** — Harden multilingual detection/matching: don't map all
   Cyrillic to Russian with 0.96; detect Urdu by vocabulary/statistical signals beyond
   eight letters; enforce longest-match/span masking and word boundaries for
   unspaced Thai/CJK; check `ms` before `id` using non-ambiguous triggers; add `。` and
   `۔` to punctuation/splitting; strip Arabic harakat/tatweel; add plant-milk/non-dairy
   butter exceptions; implement the documented 50% overlap rule in
   `in_glossary_agreed`.
7. **H7/M1/H8** — Enforce edit-distance/first-letter caps on phonetic spelling
   candidates; add regression tests for `salvia`, `batata`, `coasts`, `wee`, `pier`,
   `biff`; fix benchmark ground truth/`possible_allergens`/counts and compute true
   precision; derive report status from measured numbers instead of hardcoded `✅`.
8. **H9/M22/M23/L4/L8** — Make benchmark and report claims match executed scope:
   include all 19 languages, independently measure Route B, add actual image safety
   cases, report computed latency, correct Bengali review-sheet count, remove
   unsupported NLLB/Argos/engine numbers and the "Neural Option integrated" claim;
   fix Chinese/Japanese model IDs and add the claimed startup diagnostic or delete it;
   delete the coding-agent prompt from `docs/`, fix stale thresholds/field names/dead
   paths, label historical reports, and align README UI claims (editable original
   text/undo) with the actual static UI or build the controls.
9. **H10/M17/M18/M19** — Reset source text/`checked`/results on failed/empty
   search/scan; render `multi_res.possible_allergens` prompts in the foreign path;
   fix profile group exclusion (`all_members` vs active `members`) so independently
   selected known allergens survive; key/reset reading radios, raw diagnostic text
   and matching-product dropdowns per scan, and clear hits on manual reading use.
10. **M5/M6/M9/M10/M11** — Add native-language additive names and foreign negation/trace
    patterns; reject real-word fuzzy near-collisions (`sulphates`/`aspartate`); fix
    `all([])` trace for structured-tag-only matches; support colon "May contain:" in
    additive trace detection.
11. **M12/M13/M14/M15/M16** — Strip balanced brackets before comma splitting; normalize
    Unicode/accented/smart-quote input before charset validation; coerce `rating=None`
    safely and normalize multi-word custom targets; allow newlines in trace statements;
    use word/dish-boundary matching for culinary templates.
12. **M20/M21/L1–L20** — Guard barcode-failure fallback from text-search mislabeled
    `barcode`/100%; stop echoing forced language as detected so mismatch warning works;
    fix RTL duplicate style, singular grammar, Markdown escaping, dead header data,
    Bengali colon E-prefix, barley gluten mapping, `parse_off` trace handling, barcode
    early-return fields, malformed input exceptions, white-packaging glare, RTL
    diagnostics, synthetic metadata, additive validator, empty `clean_raw`, ghost
    drivers and `user_sensitivities` E-numbers; add tests for each new flaw.

---

## Appendix — evidence summary

| Battery | Result |
|---------|--------|
| Baseline test suite | **146 passed, 1 warning** (XGBoost device fallback warning) in 9.24s; no new failures |
| Generic English fish/profile | `parse_label` 0/6 (`fish`, `fish fillet`, `white fish`, `contains fish`, `fish fingers`, `fish curry`) vs `salmon` working; profile group 25 foods; AppTest green "No common allergens detected" |
| Basic wheat staples (multilingual) | 24/29 missed across fr/de/es/it/pt; `farine`/`Brot`/`pan`/`pane` all VERIFIED safe; `Brot`→"Broth" spelling artifact |
| Multilingual auto-detect/scripts | 6/6 Cyrillic non-Russian samples -> ru 0.96 verified safe; Urdu 24/64 terms lack trigger chars, 5/5 tested missed; Malay `Ramuan: gula, mentega kacang` -> id, cow_milk, peanut missed; 20/20 Malay-only terms not `ms` |
| Unspaced-script collisions | 7/7 repros false-positive/corrupt translation; collision pairs 72 th, 10 zh-CN, 7 zh-TW, 83 ja; `ขนมปัง→cow_milk`, `タラゴン→fish`, `大豆蛋白粉→chicken_egg+soybean` |
| Multilingual fusion/glossary | `in_glossary_agreed` 1/4 overlap True; Japanese 1/3 overlap verified; `lait, mais, tempor` verified with 2 Route B-only hallucinations; CJK full stop 2/2 merge/loss; Arabic harakat/tatweel 2/2 missed verified; plant milks 9/9 false cow's milk; barley gluten→wheat |
| Multilingual additives | Native names 0/4 (de/ar/bn/hi); foreign negation 5/5 falsely flagged; French trace wording not trace; Bengali test name without `(E211)` → `[]`; structured tag is_trace=True; `May contain: sulphites` is_trace=False; fuzzy `sulphates`/`sulfates`→sulfites, `aspartate`→aspartame |
| Photo extraction/merge | 6/6 common contains/facility statements dropped; 234-char warning corrupted/reordered and cut-off `peanu.` loses peanut; multi-photo merge 2/2 order-dependent/lost back peanuts; low-confidence scanner warning overridden by app re-analysis on `lait, blé` |
| Photo other | Barcode failed lookup -> text search unrelated product labeled barcode score 100; language mismatch warning dead code; `parse_off` `"gluten: wheat"` -> `"glut wheat"`; whitespace-only `ingredients_text_en` drops product; barcode-only early return missing fields ("Time: ?"); malformed image raises `UnidentifiedImageError`; white label glare warning |
| Spelling | 8/10 real words rewritten (`salvia→halva`, `batata→banana`, `coasts→oats`, `wee→whey`, `pier→pear`, `collie→coley`, `witt→wheat`, `biff→beef`); transposition branch unreachable; benchmark report target 6.2% vs ≤3.0% marked ✅, precision claim 100% vs JSON 58.82%/54.29%; methodology omissions/32% held-out table/code drift; docs thresholds 0.72/0.70 vs code 0.68/0.65, floor 100 vs 250 |
| Translation benchmark/report | 22 cases across 15/19 languages (missing en, ko, ms, zh-TW); Route B never independently measured (`rb_hit` reuses fused); safety 6 text cases no image; statuses hardcoded; final report 77.3/18.2/4.5 unsupported, latency 72.93 vs 68.47/72.32, Bengali sheet claimed 1,420 vs 140 rows, engine table unsupported, NLLB/Argos absent, neural Chinese/Japanese IDs wrong, startup diagnostic absent |
| Resolver/profile/UI | `peanut (contains milk, egg)` → 2 rejected fragments; `café`/`sésame`/`crème fraîche`/`牛奶`/`арахис` rejected; `rating=None` custom crash; hyphen/glued custom target misses; foreign possible cashew dropped; cashew known+tree-nuts group unchecked disappears; stale search/scan results; stale OCR reading radio/raw box/dropdown; RTL duplicate style; singular grammar; unescaped Markdown status; README editable/undo claims false |
| Core parser/model/fetcher | Line-wrapped trace 3/3 misclassified (milk direct/high, peanut derived/tree nuts derived, sesame direct); 20,306 pairs no NaN/diag 0/symmetric W, 143 KB keys covered; ghost atopic driver for missing flags; `known_allergens` list/str AttributeError; `clean_raw(empty)` TypeError; template hijacks `cream of tartar`/`cream of rice`/`cream of coconut`→cream soup, `apple pie spice`→Apple Pie; `user_sensitivities={"e102"}` not listed; fractional profile parse inconsistent |
| Data/docs recount | Generator byte-identical `allergy_raw_50k.csv` + `DATA_CARD.md`; clean 49,322/21,876; additive 34 (3/17/14), zero cross-alias collisions; `validate_asthma_data.py` 9/9; `photo_improve.md` leaked coding-agent prompt + README calls it spec; nonexistent docs/old `allerscan_4/` paths; audit/baseline reports stale (N=49,298 vs 49,322); spelling doc dead config names/doc; statement headers dead; Bengali sheet 140 rows |
| Works verified | Multilingual digit/punctuation/placeholder/bracket normalization; common allergen glossary matches; normal provenance/fusion; English additive names/E-numbers and controls; exact dish templates; standard photo extraction/rotation/dual engine; barcode checksum/decode at readable sizes; scan_benchmark precision/recall 1.0 word F1 0.974; synthetic 27 images/54 files; AppTest normal flows, raw HTML escaping, Arabic translation, optional prompts in English, additive toggles |
