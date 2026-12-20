# Multilingual Translation & Scanner Guide

**Core modules:** `src/multilingual_parser.py`, `src/multilingual_translator.py`, `src/multilingual_fusion.py`, `src/photo_scanner.py`  
**Glossary builder:** `tools/build_multilingual_glossary.py`  
**Benchmark:** `tools/translation_benchmark.py`

This guide covers AllerScan's multilingual pipeline, supported languages and scripts, licensing, glossary maintenance, and adding new languages.

---

## 1. Dual-Route Architecture

```mermaid
flowchart TD
    Pack[Label Photo / Upload / Pasted Text] --> Norm[Text Normalisation & Script Detection]
    Norm --> RA[Route A: Multilingual Glossary Lookup]
    Norm --> RB[Route B: Machine Translation + English Parsing]
    RA --> Fuse[Multilingual Fusion & Provenance Assignment]
    RB --> Fuse
    Fuse --> StateMachine{Verification State Machine}
    StateMachine -->|High confidence| Verified[VERIFIED / PARTLY VERIFIED]
    StateMachine -->|Low confidence / Unreadable| Unverified[COULD_NOT_VERIFY: No Safe Verdict Allowed]
```

- **Route A — Multilingual Glossary:** Direct matching in native scripts against the 36,050-entry 19-language glossary (`docs/CLAIMS.md`). Fast (`< 2 ms`), offline, and protected from machine-translation hallucination.
- **Route B — Translation + English Pipeline:** Item-by-item translation to English (offline glossary translator by default; optional local Helsinki-NLP Opus-MT neural translation when `requirements-neural.txt` is installed and `enable_neural=True`), followed by clause-scoped English allergen parsing and additive detection.
- **Fusion:** Final findings are the union of both routes, with honest provenance badges: `both_independent` (only when an independent neural engine agrees with Route A), `glossary` (1 source), `translation`, and `possible`.

---

## 2. Supported Languages, Scripts & Readers

The matrix covers all **19 supported languages** (English plus 18 non-English languages).

| Language | ISO | Script | Direction | Spacing | EasyOCR Codes | Script Group | Tesseract | Translation Candidates |
|---|---|---|---|---|---|---|---|---|
| **English** | `en` | Latin | LTR | Spaced | `['en']` | `latin` | `eng` | Direct (no translation needed) |
| **Bengali** | `bn` | Bengali | LTR | Spaced | `['bn', 'en']` | `bengali` | `ben` | Helsinki-NLP/opus-mt-bn-en, Glossary |
| **Hindi** | `hi` | Devanagari | LTR | Spaced | `['hi', 'en']` | `devanagari` | `hin` | Helsinki-NLP/opus-mt-hi-en, Glossary |
| **Urdu** | `ur` | Arabic (Nastaliq) | RTL | Spaced | `['ur', 'en']` | `arabic` | `urd` | Helsinki-NLP/opus-mt-ur-en, Glossary |
| **Arabic** | `ar` | Arabic | RTL | Spaced | `['ar', 'en']` | `arabic` | `ara` | Helsinki-NLP/opus-mt-ar-en, Glossary |
| **Indonesian** | `id` | Latin | LTR | Spaced | `['id', 'en']` | `latin` | `ind` | Helsinki-NLP/opus-mt-id-en, Glossary |
| **Malay** | `ms` | Latin | LTR | Spaced | `['ms', 'en']` | `latin` | `msa` | Helsinki-NLP/opus-mt-ms-en, Glossary |
| **Thai** | `th` | Thai | LTR | No spaces | `['th', 'en']` | `thai` | `tha` | Helsinki-NLP/opus-mt-th-en, Glossary |
| **Chinese (Simplified)** | `zh-CN` | Han (Simplified) | LTR | No spaces | `['ch_sim', 'en']` | `chinese_sim` | `chi_sim` | Helsinki-NLP/opus-mt-zh-en, Glossary |
| **Chinese (Traditional)** | `zh-TW` | Han (Traditional) | LTR | No spaces | `['ch_tra', 'en']` | `chinese_tra` | `chi_tra` | Helsinki-NLP/opus-mt-zh-en, Glossary |
| **Japanese** | `ja` | Kanji / Kana | LTR | No spaces | `['ja', 'en']` | `japanese` | `jpn` | Helsinki-NLP/opus-mt-jap-en, Glossary |
| **Korean** | `ko` | Hangul | LTR | Spaced | `['ko', 'en']` | `korean` | `kor` | Helsinki-NLP/opus-mt-ko-en, Glossary |
| **French** | `fr` | Latin | LTR | Spaced | `['fr', 'en']` | `latin` | `fra` | Helsinki-NLP/opus-mt-fr-en, Glossary |
| **German** | `de` | Latin | LTR | Spaced | `['de', 'en']` | `latin` | `deu` | Helsinki-NLP/opus-mt-de-en, Glossary |
| **Spanish** | `es` | Latin | LTR | Spaced | `['es', 'en']` | `latin` | `spa` | Helsinki-NLP/opus-mt-es-en, Glossary |
| **Italian** | `it` | Latin | LTR | Spaced | `['it', 'en']` | `latin` | `ita` | Helsinki-NLP/opus-mt-it-en, Glossary |
| **Portuguese** | `pt` | Latin | LTR | Spaced | `['pt', 'en']` | `latin` | `por` | Helsinki-NLP/opus-mt-pt-en, Glossary |
| **Turkish** | `tr` | Latin | LTR | Spaced | `['tr', 'en']` | `latin` | `tur` | Helsinki-NLP/opus-mt-tr-en, Glossary |
| **Russian** | `ru` | Cyrillic | LTR | Spaced | `['ru', 'en']` | `cyrillic` | `rus` | Helsinki-NLP/opus-mt-ru-en, Glossary |

---

## 3. Adding a New Language

To add a language (for example Vietnamese `vi`):

1. **Script definition:** Ensure its Unicode range is registered in `SCRIPT_RANGES` in `src/multilingual_parser.py`.
2. **OCR readers:** Add the language to `SCRIPT_GROUPS` and `TESSERACT_LANG_MAP` in `src/photo_scanner.py`:
   ```python
   SCRIPT_GROUPS["vi"] = ["vi", "en"]
   TESSERACT_LANG_MAP["vi"] = "vie"
   ```
3. **Statement phrases:** Add negation, trace, and header phrases to `SEED_STATEMENT_PHRASES` in `tools/build_multilingual_glossary.py`:
   ```python
   "vi": {
       "contains": ["chứa", "thành phần"],
       "may_contain": ["có thể chứa", "dấu vết của"],
       "free_from": ["không chứa", "miễn phí từ"],
       "header": ["thành phần", "nguyên liệu"]
   }
   ```
4. **Seed terms:** Add core allergen terms to `SEED_ALLERGEN_TERMS` in `tools/build_multilingual_glossary.py`.
5. **Rebuild:** Run `python tools/build_multilingual_glossary.py`.
6. **Benchmark:** Add a packaging-label test case with ground-truth allergens in `tools/translation_benchmark.py`.
7. **Verify:** Run `pytest tests/test_multilingual_translation.py` and `python tools/translation_benchmark.py`.

---

## 4. Rebuilding the Multilingual Glossary

The glossary compiles Open Food Facts taxonomies, official EU allergen translations, Wiktionary, and reviewed terms.

```bash
python tools/build_multilingual_glossary.py
```

Generated artifacts:

- `data/translation/multilingual_glossary.json` — 32,000+ terms
- `data/translation/statement_phrases.json` — negation, trace, and header phrases per language
- SQLite reporting store (`report_type='glossary_coverage_review'`): language coverage and Bengali review rows; render on demand with:
  - `python tools/report_cli.py render --type glossary_coverage_review`
  - `python tools/report_cli.py render --type glossary_coverage_review --out reports/generated/glossary_review.md`

---

## 5. Offline Model Management & Engine Choice

- **Offline by default:** User photos and text are never sent to external servers.
- **Lightweight default:** `GlossaryTranslationEngine` runs offline in under a millisecond and covers culinary ingredients without neural-model downloads.
- **Neural option:** Helsinki-NLP Opus-MT models can run locally through Hugging Face `transformers` when installed; models are cached under `~/.cache/huggingface/hub/`.
- **Startup diagnostic:** On first use, the translation engine reports whether neural models are available; otherwise it uses Route A plus offline glossary translation.

### Translation Engine Interface

```python
class BaseTranslationEngine:
    def translate_items(
        self,
        items: List[str],
        source_lang: str,
        target_lang: str = "en",
    ) -> TranslationBatchResult:
        ...
```

Supported implementations:

1. **Multilingual Glossary Direct Translator** — offline default and fallback.
2. **Offline MarianMT / Opus-MT Translator** — optional local neural translation.
3. **External / API Fallback Engine** — optional, disabled by default.

---

## 6. Licensing & Provenance

| Resource | Version / Source | Licence | Use in AllerScan | Notes |
|---|---|---|---|---|
| **EasyOCR** | 1.7.2 (JaidedAI) | Apache 2.0 | Primary offline OCR | Permissive; commercial and non-commercial use. |
| **Tesseract OCR** | 5.5.0 (Google/HP) | Apache 2.0 | Secondary OCR fallback | Permissive. |
| **Open Food Facts Taxonomies** | Ingredients, allergens, additives exports | ODbL v1.0 / DbCL v1.0 | Glossary seed data | Attribution and share-alike for modified databases; cached offline. |
| **EU Regulation (EU) No 1169/2011** | Annex II official translations | Public Sector Information | Official EU allergen terminology | Reuse with EUR-Lex citation. |
| **Helsinki-NLP Opus-MT** | University of Helsinki (OPUS) | CC-BY-4.0 | Optional offline neural translation (`requirements-neural.txt`, off by default) | Attribution required. |
