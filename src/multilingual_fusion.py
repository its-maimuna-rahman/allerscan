"""
AllerScan Multilingual Fusion & State Machine (Task 5: Step 8).

Implements the multi-route fusion architecture:
  - Route A: Original language reviewed glossary lookup.
  - Route B: Translation to English + Task 4 spelling corrector + NLP parser.
  - Unions findings with provenance badges: 'both', 'glossary', 'translation', 'possible'.
  - Evaluates Additive Hypersensitivities (Task 3) across original and translated text.
  - Enforces Verdict State Machine ('verified', 'partly_verified', 'could_not_verify').
  - CRITICAL SAFETY INVARIANT: 'could_not_verify' state NEVER permits 'no allergens detected'.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import allergen_kb as kb
from nlp_parser import parse_label
import spelling_corrector as sc
import additive_detector as ad

try:
    from .multilingual_parser import (
        GlossaryHit,
        detect_language,
        detect_language_candidates,
        detect_script,
        get_glossary_matcher,
        normalize_multilingual_text,
        split_ingredient_items,
    )
    from .multilingual_translator import (
        BaseTranslationEngine,
        TranslationBatchResult,
        translate_label_text,
    )
    from .clause_logic import KIND_RANK, segment_clauses
    from .verification_evidence import (
        DEFAULT_VERIFY_CONFIG,
        SUPPORTED_LANGUAGE_SET,
        VerificationEvidence,
        VerifyConfig,
        assess_evidence,
    )
except ImportError:
    from multilingual_parser import (
        GlossaryHit,
        detect_language,
        detect_language_candidates,
        detect_script,
        get_glossary_matcher,
        normalize_multilingual_text,
        split_ingredient_items,
    )
    from multilingual_translator import (
        BaseTranslationEngine,
        TranslationBatchResult,
        translate_label_text,
    )
    from clause_logic import KIND_RANK, segment_clauses
    from verification_evidence import (
        DEFAULT_VERIFY_CONFIG,
        SUPPORTED_LANGUAGE_SET,
        VerificationEvidence,
        VerifyConfig,
        assess_evidence,
    )

logger = logging.getLogger(__name__)
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "translation"

ROMANISED_CUE_WORDS = {
    "samagri", "upokoron", "upadan", "ajza", "bina", "nahi", "nahin", "chhara",
    "namak", "lobon", "chini", "cheeni", "pani", "jol", "tel", "haldi", "holud",
    "jeera", "jira", "adrak", "ada", "masala", "moshla", "hai", "hain", "aur", "ebong",
    "me", "mein", "ke", "ka", "ki", "se", "ho", "sakta", "sakte", "hote", "pare",
}


@lru_cache(maxsize=1)
def _load_romanised_glossary() -> Dict[str, str]:
    """Load romanised Hinglish/Banglish/Roman-Urdu term -> canonical_key mapping (A-M4)."""
    path = DATA_DIR / "romanised_glossary.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Support either {term: key} or {"terms": {term: key}}
        raw = data.get("terms", data) if isinstance(data, dict) else {}
        out: Dict[str, str] = {}
        for k, v in raw.items():
            if isinstance(v, str):
                out[k.strip().lower()] = v.strip()
            elif isinstance(v, dict) and v.get("canonical_key"):
                out[k.strip().lower()] = str(v["canonical_key"]).strip()
        return out
    except Exception as exc:
        logger.warning("Failed to load romanised_glossary.json: %s", exc)
        return {}


def _match_romanised(text: str) -> List[GlossaryHit]:
    """
    Match romanised Hinglish/Banglish/Roman-Urdu terms ONLY when the segment has
    romanised evidence (>= 2 romanised hits, or 1 allergen hit + >= 1 romanised cue word),
    so ordinary words like 'hai' never produce false positives (A-M4).
    """
    rom_map = _load_romanised_glossary()
    if not rom_map or not text:
        return []
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return []
    tok_set = set(tokens)
    # Build bigrams too (e.g. 'moong phali', 'kaju badam')
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]

    found: List[Tuple[str, str]] = []
    seen_ck: Set[str] = set()
    for bg in bigrams:
        if bg in rom_map and rom_map[bg] not in seen_ck:
            seen_ck.add(rom_map[bg])
            found.append((bg, rom_map[bg]))
    for tok in tokens:
        if tok in rom_map and rom_map[tok] not in seen_ck:
            seen_ck.add(rom_map[tok])
            found.append((tok, rom_map[tok]))

    cue_count = len(tok_set & ROMANISED_CUE_WORDS)
    # Require >= 2 romanised allergen hits, OR >= 1 allergen hit + >= 1 romanised cue word
    if len(found) >= 2 or (len(found) >= 1 and cue_count >= 1):
        return [
            GlossaryHit(
                canonical_key=ck,
                matched_term=term,
                language="romanised",
                kind="direct",
                confidence="medium",
                reviewed=False,
                source="romanised_glossary",
                item_text=text,
            )
            for term, ck in found
        ]
    return []


def _split_mixed_language_segments(text: str) -> List[str]:
    """
    Split text into line/delimiter/script segments for mixed-language labels (A-M4),
    e.g. 'Ingredients: wheat, sugar / উপকরণ: দুধ, চিনাবাদাম'.
    """
    if not text:
        return []
    # First split on newlines, slashes, pipes, semicolons
    raw_parts = [p.strip() for p in re.split(r"[\n;|/]+", text) if p.strip()]
    # Further split any segment that mixes Latin and a non-Latin script on sentence/comma boundaries
    segments: List[str] = []
    non_latin_re = re.compile(r"[\u0900-\u09FF\u0600-\u06FF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]")
    latin_re = re.compile(r"[a-zA-Z]{2,}")
    for part in raw_parts:
        if non_latin_re.search(part) and latin_re.search(part):
            # Split into contiguous script-homogeneous runs (preserving punctuation within each)
            sub = re.split(r"(?<=[.!?])\s+|(?<=\s)(?=[\u0900-\u09FF\u0600-\u06FF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0400-\u04FF])", part)
            clean_sub = [s.strip(" ,:-") for s in sub if s.strip(" ,:-")]
            if len(clean_sub) > 1:
                segments.extend(clean_sub)
                continue
        segments.append(part)
    return segments


class VerificationState(str, Enum):
    VERIFIED = "verified"                  # Good OCR, language known, routes agree
    PARTLY_VERIFIED = "partly_verified"    # Language known, single route or minor gaps
    COULD_NOT_VERIFY = "could_not_verify"  # Low OCR quality, unknown language, or unreadable


@dataclass
class FusedAllergenHit:
    canonical_key: str
    display_name: str
    provenance: str             # 'both_independent', 'both', 'glossary', 'translation', 'possible'
    confidence: str             # 'high', 'medium', 'low', 'uncertain'
    kind: str                   # 'direct', 'derived', 'trace', 'possible'
    original_matched_term: Optional[str] = None
    translated_matched_term: Optional[str] = None
    source_language: str = "en"
    is_reviewed: bool = False
    evidence_notes: List[str] = field(default_factory=list)
    uncertain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultilingualAnalysisResult:
    original_text: str
    normalized_original_text: str
    detected_language: str
    language_confidence: float
    verification_state: VerificationState
    state_reason: str
    safe_verdict_allowed: bool
    translated_text: str
    translation_engine: str
    allergens: Dict[str, FusedAllergenHit] = field(default_factory=dict)
    additives: List[Any] = field(default_factory=list)
    possible_allergens: List[Any] = field(default_factory=list)
    spelling_corrections: List[Any] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    selected_language: Optional[str] = None
    recognition_score: float = 0.0
    evidence: Optional[VerificationEvidence] = None
    ambiguous_language: bool = False
    candidate_languages: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_text": self.original_text,
            "normalized_original_text": self.normalized_original_text,
            "selected_language": self.selected_language,
            "detected_language": self.detected_language,
            "language_confidence": self.language_confidence,
            "recognition_score": self.recognition_score,
            "ambiguous_language": self.ambiguous_language,
            "candidate_languages": self.candidate_languages,
            "verification_state": self.verification_state.value,
            "state_reason": self.state_reason,
            "safe_verdict_allowed": self.safe_verdict_allowed,
            "translated_text": self.translated_text,
            "translation_engine": self.translation_engine,
            "allergens": {k: v.to_dict() for k, v in self.allergens.items()},
            "additives": [a.to_dict() if hasattr(a, "to_dict") else a for a in self.additives],
            "possible_allergens": [p.to_dict() if hasattr(p, "to_dict") else p for p in self.possible_allergens],
            "spelling_corrections": [c.to_dict() if hasattr(c, "to_dict") else c for c in self.spelling_corrections],
            "notes": self.notes,
        }


def analyze_multilingual_label(
    text: str,
    selected_language: Optional[str] = None,
    ocr_confidence: Optional[float] = None,
    user_add_sens: Optional[Set[str]] = None,
    user_has_asthma: bool = False,
    *,
    source: str = "typed",
    readability: Optional[float] = None,
    spelling_enabled: bool = True,
    config: VerifyConfig = DEFAULT_VERIFY_CONFIG,
    structured_tags: Optional[List[str]] = None,
    translator: Optional[BaseTranslationEngine] = None,
) -> MultilingualAnalysisResult:
    """
    Step 8: End-to-end multi-route analysis with vocabulary-backed verification gate.
    Combines Route A (Glossary) + Route B (Translation + Parser) + Additives.
    """
    clean_orig = normalize_multilingual_text(text)
    forced_code = selected_language if (selected_language and selected_language != "auto") else None

    if not clean_orig:
        return MultilingualAnalysisResult(
            original_text=text or "",
            normalized_original_text="",
            selected_language=forced_code,
            detected_language="unknown",
            language_confidence=0.0,
            verification_state=VerificationState.COULD_NOT_VERIFY,
            state_reason="Text is empty or unreadable.",
            safe_verdict_allowed=False,
            translated_text="",
            translation_engine="None",
            notes=["No text provided."],
            recognition_score=0.0,
        )

    # 1. Always detect language independently (never echo forced code as detected)
    lang_candidates = detect_language_candidates(clean_orig)
    detected_lang, detected_conf = lang_candidates[0] if lang_candidates else ("unknown", 0.0)
    candidate_langs = [l for l, _ in lang_candidates if l in SUPPORTED_LANGUAGE_SET]
    ambiguous_language = (forced_code is None) and (len(candidate_langs) > 1)
    forced_unsupported = bool(forced_code and forced_code not in SUPPORTED_LANGUAGE_SET)

    if forced_code and not forced_unsupported:
        analysis_lang = forced_code
    elif forced_unsupported:
        analysis_lang = detected_lang if detected_lang in SUPPORTED_LANGUAGE_SET else "en"
    else:
        analysis_lang = detected_lang

    # 1b. Assess vocabulary-backed evidence across all 19 supported languages
    ev_lang = forced_code if forced_code else (analysis_lang if analysis_lang in SUPPORTED_LANGUAGE_SET else "en")
    evidence = assess_evidence(
        clean_orig,
        ev_lang,
        source=source,
        ocr_confidence=ocr_confidence,
        readability=readability,
        selected_language=forced_code,
        config=config,
    )

    # 2. Route A: Multilingual Glossary Matcher (with OCR fuzzy mode, Decision 10 union, A-M4 mixed & romanised)
    glossary_matcher = get_glossary_matcher()
    glossary_lang = analysis_lang if analysis_lang in SUPPORTED_LANGUAGE_SET else "en"
    ocr_mode = (source == "photo")
    glossary_hits, _ = glossary_matcher.match_full_text(clean_orig, lang=glossary_lang, ocr_mode=ocr_mode)

    # Decision 10: when auto-detect is ambiguous (e.g. ms/id, ar/ur, pure Han), union all candidate languages
    if ambiguous_language:
        for alt_l in candidate_langs:
            if alt_l != glossary_lang:
                alt_hits, _ = glossary_matcher.match_full_text(clean_orig, lang=alt_l, ocr_mode=ocr_mode)
                glossary_hits.extend(alt_hits)

    # A-M4: Mixed-language labels (detect per segment/script run and union all hits)
    extra_parser_findings: Dict[str, Any] = {}
    mixed_segments = _split_mixed_language_segments(clean_orig)
    if len(mixed_segments) > 1:
        seg_langs_seen: Set[str] = {glossary_lang}
        for seg in mixed_segments:
            seg_lang, seg_conf = detect_language(seg)
            if seg_lang in SUPPORTED_LANGUAGE_SET and seg_conf >= 0.55 and seg_lang != glossary_lang:
                seg_langs_seen.add(seg_lang)
                seg_hits, _ = glossary_matcher.match_full_text(seg, lang=seg_lang, ocr_mode=ocr_mode)
                glossary_hits.extend(seg_hits)
                if seg_lang == "en":
                    for k, v in parse_label(seg).items():
                        extra_parser_findings.setdefault(k, v)

    # A-M4: Romanised Hinglish/Banglish/Roman-Urdu detection (requires >= 2 romanised hits or cue+hit)
    romanised_hits: List[GlossaryHit] = []
    if detect_script(clean_orig) == "latin":
        romanised_hits = _match_romanised(clean_orig)
        if romanised_hits:
            glossary_hits.extend(romanised_hits)

    # For unsupported Cyrillic languages (Bulgarian/Serbian/Ukrainian), also run Russian glossary to over-warn
    if evidence.unsupported_language in ("Bulgarian", "Serbian", "Ukrainian") and glossary_lang != "ru":
        ru_hits, _ = glossary_matcher.match_full_text(clean_orig, lang="ru", ocr_mode=ocr_mode)
        glossary_hits.extend(ru_hits)

    # Filter active (non-negated) hits from Route A; NEVER subtract negated keys label-wide (A-C2)
    active_glossary_hits = [h for h in glossary_hits if h.kind != "negated"]

    # 3. Route B: Translation + Clause-Scoped English Analysis
    trans_res: TranslationBatchResult = translate_label_text(
        clean_orig, source_lang=glossary_lang, translator=translator,
    )
    translated_english = trans_res.full_translated_text

    # Decision 9 / A-M14: English spelling auto-corrections run ONLY on English text, never on foreign or romanised text.
    # B-M17: On foreign text with spelling_enabled=True, still surface unconfirmed `possible_allergens` prompts
    # (never auto-applied and never touching clean_translated) for unknown Latin tokens like 'cashw'.
    spelling_possible: List[Any] = []
    spelling_corrections: List[Any] = []
    if glossary_lang == "en" and spelling_enabled and not evidence.unsupported_language and not forced_unsupported and not romanised_hits:
        spelling_res = sc.correct_text(translated_english, mode="scanned" if source == "photo" else "typed")
        clean_translated = spelling_res.corrected_text
        spelling_possible = list(spelling_res.possible_allergens)
        spelling_corrections = list(spelling_res.corrections)
    else:
        clean_translated = translated_english
        if spelling_enabled and translated_english and not evidence.unsupported_language and not forced_unsupported and not romanised_hits:
            corr = sc.get_corrector()
            sp_probe = corr.correct_text(translated_english, mode="scanned" if source == "photo" else "typed")
            for p_hit in sp_probe.possible_allergens:
                tok_l = (p_hit.original_token or "").strip().lower()
                if tok_l and tok_l not in corr.multilingual_known_words:
                    spelling_possible.append(p_hit)

    # Run English Parser clause-by-clause on non-negated clauses (A-C2, A-M1, A-M2)
    if glossary_lang == "en":
        parser_findings = parse_label(clean_translated)
    else:
        parser_findings = {}
        orig_clauses = segment_clauses(clean_orig, lang=glossary_lang)
        suppress_by_span: Dict[Tuple[int, int], Set[str]] = {}
        for cl in orig_clauses:
            if cl.kind == "negated" and cl.negated_targets:
                suppress_by_span.setdefault(cl.span, set()).update(cl.negated_targets)

        for cl in orig_clauses:
            if cl.kind == "negated":
                continue
            cl_trans = translate_label_text(cl.text, source_lang=glossary_lang, translator=translator).full_translated_text
            if not cl_trans:
                continue
            cl_parsed = parse_label(cl_trans)
            suppressed = suppress_by_span.get(cl.span, set())
            for k, info in cl_parsed.items():
                if k in suppressed:
                    continue
                eff_kind = "trace" if cl.kind == "trace" else info.get("kind", "direct")
                eff_conf = "low" if eff_kind == "trace" else info.get("confidence", "high")
                cur = parser_findings.get(k)
                if cur is None or KIND_RANK.get(eff_kind, 0) > KIND_RANK.get(cur.get("kind", "negated"), 0):
                    parser_findings[k] = {
                        "sources": list(info.get("sources", [])),
                        "confidence": eff_conf,
                        "kind": eff_kind,
                        "hidden": eff_kind != "direct",
                    }
                else:
                    for s_item in info.get("sources", []):
                        if s_item not in cur["sources"]:
                            cur["sources"].append(s_item)

    for k, v in extra_parser_findings.items():
        if k not in parser_findings:
            parser_findings[k] = v

    if (evidence.unsupported_language or forced_unsupported) and clean_orig != clean_translated:
        orig_findings = parse_label(clean_orig)
        for k, v in orig_findings.items():
            if k not in parser_findings:
                parser_findings[k] = v

    # 4. Task 3: Detect Additives on both Original and Translated text (B-M5, B-M9, C-H8)
    tags = list(structured_tags or [])
    detected_additives = ad.detect_additives(
        clean_orig,
        structured_tags=tags,
        user_sensitivities=user_add_sens or set(),
        user_has_asthma=user_has_asthma,
        source=source,
    )
    if clean_translated and clean_translated != clean_orig:
        additives_trans = ad.detect_additives(
            clean_translated,
            structured_tags=tags,
            user_sensitivities=user_add_sens or set(),
            user_has_asthma=user_has_asthma,
            source=source,
        )
        existing_ids = {a.additive_id for a in detected_additives}
        for a in additives_trans:
            if a.additive_id not in existing_ids:
                detected_additives.append(a)
                existing_ids.add(a.additive_id)

    # 5. Union Allergen Findings and Assign Honest Provenance (A-M14)
    # Canonicalize glossary keys (A-H6: fish->fish umbrella, mollusc->mollusc, mustard->mustard_seed, oat->oats, sulfite->sulfites)
    # Strongest kind wins per allergen: direct > derived > trace (never label-wide negation or any-trace-wins)
    fused_allergens: Dict[str, FusedAllergenHit] = {}
    glossary_by_key: Dict[str, List[GlossaryHit]] = {}
    glossary_via_group: Dict[str, str] = {}
    sulfite_from_glossary = False
    for gh in active_glossary_hits:
        resolved = kb.canonicalize_key(gh.canonical_key)
        if resolved is None:
            glossary_by_key.setdefault(gh.canonical_key, []).append(gh)
            continue
        rtype, rname, members = resolved
        if rtype == "additive":
            if rname == "sulfites":
                sulfite_from_glossary = True
        elif rtype == "group":
            for m_key in members:
                glossary_by_key.setdefault(m_key, []).append(gh)
                glossary_via_group[m_key] = rname
        else:
            glossary_by_key.setdefault(rname, []).append(gh)

    if sulfite_from_glossary and not any(a.additive_id == "sulfites" for a in detected_additives):
        sulf_hits = ad.detect_additives(
            "sulfites",
            structured_tags=tags,
            user_sensitivities=user_add_sens or set(),
            user_has_asthma=user_has_asthma,
        )
        detected_additives.extend(sulf_hits)

    all_keys = set(glossary_by_key.keys()) | set(parser_findings.keys())

    is_neural_route_b = (
        getattr(trans_res, "route_status", "") == "neural"
        or "marianmt" in (trans_res.engine_name or "").lower()
        or "opus" in (trans_res.engine_name or "").lower()
    ) and trans_res.success
    routes_agreed = in_glossary_agreed(
        glossary_by_key,
        parser_findings,
        recognition_score=evidence.recognition_score,
        config=config,
    )
    has_disagreement = (glossary_lang != "en") and bool(all_keys) and not routes_agreed

    for can_k in all_keys:
        in_glossary = can_k in glossary_by_key
        in_parser = can_k in parser_findings

        gh_list = glossary_by_key.get(can_k, [])
        pf_info = parser_findings.get(can_k, {})

        matched_orig = gh_list[0].matched_term if gh_list else None
        is_reviewed = any(gh.reviewed for gh in gh_list)
        single_route_only = in_glossary ^ in_parser
        glossary_uncertain = any(getattr(gh, "uncertain", False) for gh in gh_list)
        is_uncertain = glossary_uncertain or (has_disagreement and single_route_only)

        # Honest provenance (A-M14): both_independent ONLY when neural translator actually ran
        if in_glossary and in_parser:
            if is_neural_route_b:
                prov = "both_independent"
                conf = "high"
                notes = ["Confirmed independently by native glossary and neural translation (2 sources)."]
            else:
                prov = "glossary"
                conf = "high"
                notes = [f"Found in {glossary_lang} glossary (1 source; translation shares the glossary)."]
        elif in_glossary and not in_parser:
            prov = "glossary"
            conf = "uncertain" if is_uncertain else ("high" if is_reviewed else "medium")
            notes = [f"Found in {glossary_lang} glossary dictionary ('{matched_orig}', 1 source)."]
        else:
            prov = "translation"
            conf = "uncertain" if is_uncertain else "medium"
            notes = ["Found in English translation (1 source). Please check packaging."]

        # Strongest-wins kind across all active occurrences (direct > derived > trace)
        cand_kinds = [gh.kind for gh in gh_list]
        if in_parser and pf_info.get("kind"):
            cand_kinds.append(pf_info["kind"])
        kind = max(cand_kinds, key=lambda k: KIND_RANK.get(k, 0)) if cand_kinds else "direct"

        fused_allergens[can_k] = FusedAllergenHit(
            canonical_key=can_k,
            display_name=kb.pretty(can_k),
            provenance=prov,
            confidence=conf,
            kind=kind,
            original_matched_term=matched_orig,
            translated_matched_term=", ".join(pf_info.get("sources", [])) if in_parser else None,
            source_language=glossary_lang,
            is_reviewed=is_reviewed,
            evidence_notes=notes,
            uncertain=is_uncertain,
        )

    # 6. Verification Gate (Phase 1: all 8 rules enforced)
    state = VerificationState.VERIFIED
    state_reason = "Label language identified and verified with vocabulary evidence."
    safe_allowed = True

    translation_changed = clean_translated.strip().lower() != clean_orig.strip().lower()
    translation_ok = (
        glossary_lang == "en"
        or translation_changed
        or evidence.recognition_score >= config.untranslated_min_recognition
    )

    # OCR confidence check: >=0.40, OR for photo + forced language with high recognition (>=0.80) and conf >= 0.25
    ocr_failed = False
    if ocr_confidence is not None:
        high_recog_photo_override = (
            source == "photo"
            and forced_code is not None
            and evidence.recognition_score >= config.ocr_high_recog_override
            and ocr_confidence >= config.ocr_low_conf_floor
        )
        if ocr_confidence < config.ocr_min_conf and not high_recog_photo_override:
            ocr_failed = True

    readability_failed = (
        source == "photo"
        and readability is not None
        and readability < config.min_readability
    )

    forced_mismatch_msg: Optional[str] = None
    if forced_code and not forced_unsupported:
        if (
            evidence.best_language != "unknown"
            and evidence.best_language != forced_code
            and (evidence.best_language_score - evidence.recognition_score) > config.lang_mismatch_margin
        ):
            forced_mismatch_msg = (
                f"Text does not look like {forced_code}; it looks like {evidence.best_language}."
            )

    # Rule 1a: Forced unsupported / fake language code
    if forced_unsupported:
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = f"Language '{forced_code}' is not supported."
        safe_allowed = False
    # Rule 1b: Unsupported language detected (Greek, Dutch, Bulgarian, Serbian, Ukrainian, etc.)
    elif evidence.unsupported_language:
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = f"{evidence.unsupported_language} is not supported yet."
        safe_allowed = False
    # Rule 6: Fewer than 3 letters (except exact single known term like '牛乳', 'दूध', 'দুধ', 'milk')
    elif evidence.letter_count < config.min_letters and not evidence.is_single_exact_known:
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = "Text contains insufficient readable words or characters."
        safe_allowed = False
    # Rule 7: Photo OCR confidence / readability floor
    elif ocr_failed:
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = f"Image recognition confidence too low ({int(ocr_confidence * 100)}%). Unreliable reading."
        safe_allowed = False
    elif readability_failed:
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = f"Image readability score too low ({readability:.1f}). Unreliable reading."
        safe_allowed = False
    # Rule 4: Forced language mismatch
    elif forced_mismatch_msg:
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = forced_mismatch_msg
        safe_allowed = False
    # Rule 3: Auto-detect with no real language evidence
    elif not forced_code and (detected_lang == "unknown" or detected_conf < 0.40):
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = "Language or script could not be identified with confidence."
        safe_allowed = False
    # Rule 2: Vocabulary recognition score and recognised token floor
    elif (
        evidence.recognition_score < config.min_recognition_score
        or (len(evidence.recognised_tokens) < config.min_recognised_tokens and not evidence.is_single_exact_known)
    ):
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = (
            f"Not enough recognised ingredient words to verify "
            f"({int(round(evidence.recognition_score * 100))}% recognised)."
        )
        safe_allowed = False
    # Rule 5b: Foreign text did not translate and has insufficient vocabulary evidence
    elif glossary_lang != "en" and not active_glossary_hits and not parser_findings and not translation_ok:
        state = VerificationState.COULD_NOT_VERIFY
        state_reason = "Foreign text could not be translated or verified against known ingredient vocabularies."
        safe_allowed = False
    # Rule 5a & 8: Route disagreement, unrecognised tokens below 0.80, or any uncertain allergen -> PARTLY_VERIFIED
    elif any(h.uncertain or h.confidence == "uncertain" for h in fused_allergens.values()) or (
        glossary_lang != "en" and not routes_agreed
    ):
        state = VerificationState.PARTLY_VERIFIED
        state_reason = "Translation and dictionary routes partially diverge. Please inspect packaging."
        safe_allowed = True
    elif evidence.unrecognised_tokens and evidence.recognition_score < config.both_empty_min_recognition:
        state = VerificationState.PARTLY_VERIFIED
        unrec_preview = ", ".join(evidence.unrecognised_tokens[:4])
        state_reason = f"Some words could not be recognised ({unrec_preview}). Please inspect packaging."
        safe_allowed = True

    return MultilingualAnalysisResult(
        original_text=text,
        normalized_original_text=clean_orig,
        selected_language=forced_code,
        detected_language=detected_lang,
        language_confidence=detected_conf if not forced_code else max(detected_conf, evidence.recognition_score),
        verification_state=state,
        state_reason=state_reason,
        safe_verdict_allowed=safe_allowed,
        translated_text=clean_translated,
        translation_engine=trans_res.engine_name,
        allergens=fused_allergens,
        additives=detected_additives,
        possible_allergens=spelling_possible,
        spelling_corrections=spelling_corrections,
        notes=trans_res.notes,
        recognition_score=evidence.recognition_score,
        evidence=evidence,
        ambiguous_language=ambiguous_language,
        candidate_languages=candidate_langs,
    )


def in_glossary_agreed(
    glossary_map: Dict[str, Any],
    parser_map: Dict[str, Any],
    recognition_score: float = 1.0,
    config: VerifyConfig = DEFAULT_VERIFY_CONFIG,
) -> bool:
    """
    Check if glossary hits and parser findings agree substantially.
    - Both empty: agreed ONLY when recognition_score >= 0.80.
    - Non-empty: agreed when Jaccard overlap |G & P| / |G | P| >= 0.50.
    """
    g_keys = set(glossary_map.keys())
    p_keys = set(parser_map.keys())
    if not g_keys and not p_keys:
        return recognition_score >= config.both_empty_min_recognition
    if not g_keys or not p_keys:
        return False
    union = g_keys | p_keys
    return (len(g_keys & p_keys) / len(union)) >= 0.50
