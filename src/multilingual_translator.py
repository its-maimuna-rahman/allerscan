"""
AllerScan Multilingual Translation Engine (v3 — Phase 5: Route B).

Fixes:
  - A-M13: Per-call UUID sentinel for placeholder protection (no user-text collision),
           real `placeholders_restored` verification, widened % pattern ([%٪％]).
  - B-C2: Translates harmless glossary entries via `english_gloss` too (not skipped).
  - C-M5: Single-pass non-overlapping span assembly using `src/term_matcher.py` so
          already-translated English text is NEVER re-scanned (eliminating cascading
          re-substitution like 'english english walnut').
  - B-L8 (Decision 13): Explicit OPUS_MT_MODEL_MAP for all 19 languages, neural route
          off by default unless enabled and dependencies installed, log-once fallback,
          and startup diagnostic `get_neural_diagnostic()`.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .multilingual_parser import (
        GlossaryHit,
        detect_language,
        get_glossary_matcher,
        normalize_multilingual_text,
        split_ingredient_items,
    )
    from .term_matcher import get_term_index
except ImportError:
    from multilingual_parser import (
        GlossaryHit,
        detect_language,
        get_glossary_matcher,
        normalize_multilingual_text,
        split_ingredient_items,
    )
    from term_matcher import get_term_index

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "translation"

# Explicit Hugging Face Opus-MT model ID mapping for all 19 supported languages (B-L8)
OPUS_MT_MODEL_MAP: Dict[str, Optional[str]] = {
    "en": None,
    "fr": "Helsinki-NLP/opus-mt-fr-en",
    "de": "Helsinki-NLP/opus-mt-de-en",
    "es": "Helsinki-NLP/opus-mt-es-en",
    "it": "Helsinki-NLP/opus-mt-it-en",
    "pt": "Helsinki-NLP/opus-mt-ROMANCE-en",
    "tr": "Helsinki-NLP/opus-mt-tr-en",
    "ru": "Helsinki-NLP/opus-mt-ru-en",
    "ar": "Helsinki-NLP/opus-mt-ar-en",
    "ur": "Helsinki-NLP/opus-mt-ur-en",
    "hi": "Helsinki-NLP/opus-mt-hi-en",
    "bn": "Helsinki-NLP/opus-mt-bn-en",
    "th": "Helsinki-NLP/opus-mt-th-en",
    "zh-CN": "Helsinki-NLP/opus-mt-zh-en",
    "zh-TW": "Helsinki-NLP/opus-mt-zh-en",
    "ja": "Helsinki-NLP/opus-mt-jap-en",
    "ko": "Helsinki-NLP/opus-mt-ko-en",
    "id": "Helsinki-NLP/opus-mt-id-en",
    "ms": "Helsinki-NLP/opus-mt-id-en",
}


@dataclass
class TranslatedItem:
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    placeholders_restored: bool
    glossary_override_applied: bool
    detected_allergens: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TranslationBatchResult:
    items: List[TranslatedItem]
    full_translated_text: str
    source_language: str
    engine_name: str
    success: bool
    notes: List[str] = field(default_factory=list)
    route_status: str = "glossary_only"  # 'neural', 'glossary_only', 'unavailable'

    def to_dict(self) -> Dict[str, Any]:
        return {
            "items": [it.to_dict() for it in self.items],
            "full_translated_text": self.full_translated_text,
            "source_language": self.source_language,
            "engine_name": self.engine_name,
            "success": self.success,
            "notes": self.notes,
            "route_status": self.route_status,
        }


# -----------------------------------------------------------------------------
# Placeholder Protection (A-M13: per-call UUID sentinel, widened % pattern)
# -----------------------------------------------------------------------------
ENUM_PATTERN = re.compile(r"\bE\d{3,4}[a-z]?\b", re.I)
PCT_PATTERN = re.compile(r"(?<!\w)\d+(?:[.,٫]\d+)?\s*[%٪％]", re.I)
NUM_UNIT_PATTERN = re.compile(r"\b\d+(?:[.,٫]\d+)?\s*(?:mg|mcg|kg|ml|cl|oz|lb|g|l|kcal|kj)\b", re.I)


def protect_placeholders(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Replace E-numbers, percentages, and numeric units with per-call random UUID
    sentinels so user text like '__ENUM_0__' or '__UNIT_0__' can NEVER collide
    or fabricate duplicate codes (A-M13).
    """
    if not text:
        return "", {}

    # Generate a unique per-call sentinel prefix guaranteed absent from `text`
    nonce = uuid.uuid4().hex[:10]
    while nonce in text:
        nonce = uuid.uuid4().hex[:10]

    mapping: Dict[str, str] = {}
    counter = 0

    def _make_ph(kind: str, val: str) -> str:
        nonlocal counter
        ph = f"__ASPH{nonce}_{kind}_{counter}__"
        mapping[ph] = val
        counter += 1
        return ph

    s = ENUM_PATTERN.sub(lambda m: _make_ph("E", m.group(0)), text)
    s = PCT_PATTERN.sub(lambda m: _make_ph("P", m.group(0)), s)
    s = NUM_UNIT_PATTERN.sub(lambda m: _make_ph("U", m.group(0)), s)
    return s, mapping


def restore_placeholders(text: str, mapping: Dict[str, str]) -> str:
    """Restore per-call sentinels back to their original codes, percentages, and units."""
    s = text
    for ph, orig in mapping.items():
        s = s.replace(ph, orig)
    return s


def verify_placeholders_restored(restored_text: str, mapping: Dict[str, str]) -> bool:
    """Compute real restoration status: no sentinel remains and every original token is back."""
    if not mapping:
        return True
    for ph, orig in mapping.items():
        if ph in restored_text:
            return False
        if orig not in restored_text:
            return False
    return True


# -----------------------------------------------------------------------------
# Base Translation Engine Interface
# -----------------------------------------------------------------------------
class BaseTranslationEngine(ABC):
    @abstractmethod
    def translate_items(
        self,
        items: List[str],
        source_lang: str,
        target_lang: str = "en",
    ) -> TranslationBatchResult:
        """Translate a list of ingredient items into English."""
        pass


# -----------------------------------------------------------------------------
# 1. Offline Glossary Translation Engine (Single-pass non-overlapping — C-M5, B-C2)
# -----------------------------------------------------------------------------
class GlossaryTranslationEngine(BaseTranslationEngine):
    """
    Fast, deterministic offline translation engine backed by the AllerScan
    multilingual glossary and unified `term_matcher.py`.

    Uses single-pass non-overlapping span assembly on the original protected
    string so translated English tokens are NEVER re-scanned (C-M5), and
    translates both allergen AND harmless glossary entries (B-C2).
    """

    def __init__(self):
        self.glossary_terms: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._load_glossary()

    def _load_glossary(self):
        glossary_file = DATA_DIR / "multilingual_glossary.json"
        if glossary_file.exists():
            with open(glossary_file, "r", encoding="utf-8") as f:
                records = json.load(f)
            for r in records:
                l = r.get("language")
                norm = r.get("normalized")
                raw_term = r.get("term") or ""
                if l and norm:
                    lang_d = self.glossary_terms.setdefault(l, {})
                    lang_d[norm] = r
                    norm2 = normalize_multilingual_text(raw_term).lower()
                    if norm2 and norm2 not in lang_d:
                        lang_d[norm2] = r

    def _translate_single_text(self, protected_text: str, source_lang: str) -> Tuple[str, bool]:
        """Single-pass non-overlapping span replacement (C-M5)."""
        lang_dict = self.glossary_terms.get(source_lang, {})
        if not lang_dict or not protected_text:
            return protected_text, False

        index = get_term_index(source_lang, lang_dict)
        spans = index.match_spans(protected_text, ocr_mode=False)
        if not spans:
            return protected_text, False

        # Deduplicate overlapping spans (e.g. Turkish bare 'fıstık' emitting two hits on same span)
        # Keep non-overlapping spans sorted by start ascending
        non_overlapping: List[Tuple[int, int, str]] = []
        last_end = 0
        for sp in sorted(spans, key=lambda s: (s.start, -(s.end - s.start))):
            if sp.start < last_end:
                continue
            # Never replace inside a placeholder sentinel
            if "__ASPH" in protected_text[sp.start:sp.end]:
                continue
            if sp.is_harmless:
                repl = (sp.english_gloss or "").strip()
                if not repl:
                    continue
            else:
                if sp.negated:
                    repl = sp.english_gloss or f"{sp.canonical_key.replace('_', ' ')} free"
                elif sp.english_gloss and " or " in sp.english_gloss:
                    repl = sp.english_gloss
                else:
                    repl = sp.canonical_key.replace("_", " ")
            non_overlapping.append((sp.start, sp.end, repl))
            last_end = sp.end

        if not non_overlapping:
            return protected_text, False

        # Assemble output in ONE pass over original string — translated text is NEVER re-scanned!
        parts: List[str] = []
        cursor = 0
        unspaced = source_lang in ("th", "zh-CN", "zh-TW", "ja")
        for s, e, repl in non_overlapping:
            if s > cursor:
                parts.append(protected_text[cursor:s])
            if unspaced:
                parts.append(f" {repl} ")
            else:
                parts.append(repl)
            cursor = e
        if cursor < len(protected_text):
            parts.append(protected_text[cursor:])

        return "".join(parts), True

    def translate_items(
        self,
        items: List[str],
        source_lang: str,
        target_lang: str = "en",
    ) -> TranslationBatchResult:
        if source_lang == "en":
            translated_items = [
                TranslatedItem(
                    original_text=it,
                    translated_text=it,
                    source_language="en",
                    target_language="en",
                    placeholders_restored=True,
                    glossary_override_applied=False,
                )
                for it in items
            ]
            return TranslationBatchResult(
                items=translated_items,
                full_translated_text=", ".join(items),
                source_language="en",
                engine_name="GlossaryTranslationEngine (Pass-through)",
                success=True,
                route_status="glossary_only",
            )

        matcher = get_glossary_matcher()
        translated_items: List[TranslatedItem] = []

        for item in items:
            clean = normalize_multilingual_text(item)
            if not clean:
                continue

            protected_text, ph_map = protect_placeholders(clean)
            work_text, applied_override = self._translate_single_text(protected_text, source_lang)

            final_item_text = restore_placeholders(work_text, ph_map)
            final_item_text = re.sub(r"\s{2,}", " ", final_item_text).strip()
            ph_ok = verify_placeholders_restored(final_item_text, ph_map)

            item_hits = matcher.match_item(item, lang=source_lang)
            allergens_in_item = [h.canonical_key for h in item_hits if h.kind != "negated"]

            translated_items.append(TranslatedItem(
                original_text=item,
                translated_text=final_item_text,
                source_language=source_lang,
                target_language="en",
                placeholders_restored=ph_ok,
                glossary_override_applied=applied_override,
                detected_allergens=allergens_in_item,
            ))

        full_text = ", ".join(t.translated_text for t in translated_items if t.translated_text)
        return TranslationBatchResult(
            items=translated_items,
            full_translated_text=full_text,
            source_language=source_lang,
            engine_name="GlossaryTranslationEngine (Offline)",
            success=True,
            route_status="glossary_only",
        )


# -----------------------------------------------------------------------------
# 2. Neural Machine Translation Engine (MarianMT / Opus-MT — B-L8, Decision 13)
# -----------------------------------------------------------------------------
class NeuralTranslationEngine(BaseTranslationEngine):
    """
    Optional Helsinki-NLP Opus-MT translation engine (Decision 13: OFF by default).
    Uses explicit `OPUS_MT_MODEL_MAP` for all 19 languages. If disabled, missing
    optional dependencies (`transformers`, `sentencepiece`), or a model fails to
    load, logs once, marks the route `unavailable`, and falls back cleanly to
    `GlossaryTranslationEngine`.
    """

    def __init__(
        self,
        fallback_engine: Optional[BaseTranslationEngine] = None,
        *,
        enable_neural: bool = False,
    ):
        self.fallback = fallback_engine or GlossaryTranslationEngine()
        self.enable_neural = bool(enable_neural)
        self.loaded_models: Dict[str, Any] = {}
        self.failed_models: Dict[str, str] = {}
        self._logged_failures: set = set()

    def _load_model(self, model_name: str):
        """Load tokenizer & model for `model_name` (separate helper for clean test mocking)."""
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        return tokenizer, model, device

    def get_model_id(self, source_lang: str) -> Optional[str]:
        return OPUS_MT_MODEL_MAP.get(source_lang)

    def diagnostic(self) -> Dict[str, Any]:
        has_transformers = importlib.util.find_spec("transformers") is not None
        has_sentencepiece = importlib.util.find_spec("sentencepiece") is not None
        pkgs_ok = has_transformers and has_sentencepiece
        if not self.enable_neural:
            status = (
                "Neural translation is off (default). Offline glossary mode is active."
                + ("" if pkgs_ok else " Optional packages `transformers` / `sentencepiece` are not installed.")
            )
        elif not pkgs_ok:
            status = "Neural translation requested, but `transformers` and `sentencepiece` are not installed. Using offline glossary."
        elif self.loaded_models:
            status = f"Neural translation active. Loaded models: {', '.join(sorted(self.loaded_models))}."
        elif self.failed_models:
            status = f"Neural translation unavailable ({len(self.failed_models)} model load failure(s)). Using offline glossary."
        else:
            status = "Neural translation enabled; models load on first foreign label."
        return {
            "enabled": self.enable_neural,
            "packages_installed": pkgs_ok,
            "transformers_installed": has_transformers,
            "sentencepiece_installed": has_sentencepiece,
            "available": self.enable_neural and pkgs_ok,
            "loaded_models": sorted(self.loaded_models.keys()),
            "failed_models": dict(self.failed_models),
            "model_map": dict(OPUS_MT_MODEL_MAP),
            "status_text": status,
        }

    def translate_items(
        self,
        items: List[str],
        source_lang: str,
        target_lang: str = "en",
    ) -> TranslationBatchResult:
        if source_lang == "en":
            return self.fallback.translate_items(items, source_lang, target_lang)

        model_name = self.get_model_id(source_lang)
        if not self.enable_neural or not model_name:
            res = self.fallback.translate_items(items, source_lang, target_lang)
            res.route_status = "unavailable" if not self.enable_neural else "glossary_only"
            return res

        if model_name in self.failed_models:
            res = self.fallback.translate_items(items, source_lang, target_lang)
            res.route_status = "unavailable"
            res.notes.append(f"Neural route unavailable ({self.failed_models[model_name]}); offline glossary used.")
            return res

        try:
            import torch

            if model_name not in self.loaded_models:
                logger.info("Loading MarianMT model %s...", model_name)
                self.loaded_models[model_name] = self._load_model(model_name)

            tokenizer, model, device = self.loaded_models[model_name]

            protected_items = []
            maps = []
            for it in items:
                prot, p_map = protect_placeholders(normalize_multilingual_text(it))
                protected_items.append(prot)
                maps.append(p_map)

            inputs = tokenizer(protected_items, return_tensors="pt", padding=True, truncation=True)
            if hasattr(inputs, "to"):
                inputs = inputs.to(device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_length=128)
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)

            translated_items = []
            for orig, dec, p_map in zip(items, decoded, maps):
                restored = restore_placeholders(dec, p_map)
                ph_ok = verify_placeholders_restored(restored, p_map)
                translated_items.append(TranslatedItem(
                    original_text=orig,
                    translated_text=restored,
                    source_language=source_lang,
                    target_language="en",
                    placeholders_restored=ph_ok,
                    glossary_override_applied=False,
                ))

            full_text = ", ".join(t.translated_text for t in translated_items)
            return TranslationBatchResult(
                items=translated_items,
                full_translated_text=full_text,
                source_language=source_lang,
                engine_name=f"MarianMT ({model_name})",
                success=True,
                route_status="neural",
            )

        except Exception as exc:
            err_msg = str(exc)
            self.failed_models[model_name] = err_msg
            if model_name not in self._logged_failures:
                self._logged_failures.add(model_name)
                logger.warning("Neural translation unavailable for %s (%s); falling back to offline glossary.", model_name, err_msg)
            res = self.fallback.translate_items(items, source_lang, target_lang)
            res.route_status = "unavailable"
            res.notes.append(f"Neural route unavailable ({err_msg}); offline glossary used.")
            return res


# Global singleton instance (Decision 13: neural off by default)
_GLOBAL_TRANSLATOR: Optional[NeuralTranslationEngine] = None


def get_translator(*, enable_neural: bool = False) -> BaseTranslationEngine:
    global _GLOBAL_TRANSLATOR
    if _GLOBAL_TRANSLATOR is None:
        _GLOBAL_TRANSLATOR = NeuralTranslationEngine(
            fallback_engine=GlossaryTranslationEngine(),
            enable_neural=enable_neural,
        )
    elif enable_neural and not _GLOBAL_TRANSLATOR.enable_neural:
        _GLOBAL_TRANSLATOR.enable_neural = True
    return _GLOBAL_TRANSLATOR


def get_neural_diagnostic() -> Dict[str, Any]:
    """Startup / UI diagnostic reporting neural translation availability and loaded models (B-L8)."""
    tr = get_translator()
    if isinstance(tr, NeuralTranslationEngine):
        return tr.diagnostic()
    return {
        "enabled": False,
        "packages_installed": False,
        "available": False,
        "loaded_models": [],
        "failed_models": {},
        "model_map": dict(OPUS_MT_MODEL_MAP),
        "status_text": "Offline glossary translation active.",
    }


def reset_translator() -> None:
    """Clear global translator cache (for tests or after glossary rebuild)."""
    global _GLOBAL_TRANSLATOR
    _GLOBAL_TRANSLATOR = None


def translate_label_text(
    text: str,
    source_lang: Optional[str] = None,
    *,
    translator: Optional[BaseTranslationEngine] = None,
) -> TranslationBatchResult:
    """Public helper to translate an ingredient label into English."""
    if not source_lang or source_lang == "auto":
        source_lang, _ = detect_language(text)

    items = split_ingredient_items(text, lang=source_lang)
    eng = translator or get_translator()
    return eng.translate_items(items, source_lang=source_lang, target_lang="en")
