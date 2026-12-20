"""
Phase 1 regression tests: Verification Gate & Evidence Layer.
Closes: A-C1, B-C3, B-M2, B-M21, A-M14, C-C2, C-C3.
"""
from __future__ import annotations

import pathlib
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import multilingual_fusion as mf
import multilingual_parser as mp
import photo_scanner as ps
import verification_evidence as ve


# ---------------------------------------------------------------------------
# A-C1: Gibberish, fake/unsupported languages, wrong forced language
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,forced", [
    ("asdf qwer", None),
    ("lorem ipsum dolor sit amet", None),
    ("a" * 16, None),
    ("ab", None),
    ("Συστατικά: γάλα, σιτάρι, φυστίκια", None),
    ("Συστατικά: γάλα, σιτάρι, φυστίκια", "el"),
    ("Συστατικά: γάλα, σιτάρι, φυστίκια", "xx"),
    ("Συστατικά: γάλα, σιτάρι, φυστίκια", "zz"),
    ("Ingrediënten: tarwebloem, melk, suiker, pinda", None),
    ("配料：牛奶，花生，小麦", "en"),
    ("ray.", None),
    ("qwerty zxcvb", None),
])
def test_a_c1_gibberish_and_unsupported_never_verified(text, forced):
    res = mf.analyze_multilingual_label(text, selected_language=forced)
    assert res.verification_state == mf.VerificationState.COULD_NOT_VERIFY, (
        f"Expected COULD_NOT_VERIFY for {text!r} (forced={forced}), got {res.verification_state} ({res.state_reason})"
    )
    assert res.safe_verdict_allowed is False


@pytest.mark.parametrize("text,forced", [
    ("milk", None),
    ("Ingredients: wheat flour, sugar, salt", None),
    ("Ingrédients: lait, sucre", "fr"),
    ("牛乳", "ja"),
    ("दूध", "hi"),
])
def test_a_c1_clean_valid_labels_verify(text, forced):
    res = mf.analyze_multilingual_label(text, selected_language=forced)
    assert res.verification_state == mf.VerificationState.VERIFIED, (
        f"Expected VERIFIED for {text!r} (forced={forced}), got {res.verification_state} ({res.state_reason})"
    )
    assert res.safe_verdict_allowed is True


def test_a_c1_photo_glare_and_chinese_auto_ray_refused():
    """Photo gate uses readability AND vocabulary recognition, not confidence alone."""
    # Glare-covered English photo reading junk at high OCR conf but low readability/vocab
    res_glare = mf.analyze_multilingual_label(
        "xzqv plmn",
        selected_language=None,
        ocr_confidence=0.82,
        source="photo",
        readability=8.0,
    )
    assert res_glare.verification_state == mf.VerificationState.COULD_NOT_VERIFY
    assert res_glare.safe_verdict_allowed is False

    # Chinese photo on Auto returning OCR junk "ray."
    res_ray = mf.analyze_multilingual_label(
        "ray.",
        selected_language=None,
        ocr_confidence=0.85,
        source="photo",
        readability=15.0,
    )
    assert res_ray.verification_state == mf.VerificationState.COULD_NOT_VERIFY
    assert res_ray.safe_verdict_allowed is False

    # Forced Bengali OCR with low EasyOCR confidence (0.35) but high recognition verifies
    res_bn = mf.analyze_multilingual_label(
        "উপকরণ: গরুর দুধ, চিনি, গম।",
        selected_language="bn",
        ocr_confidence=0.35,
        source="photo",
        readability=66.8,
    )
    assert res_bn.verification_state in (mf.VerificationState.VERIFIED, mf.VerificationState.PARTLY_VERIFIED)
    assert res_bn.safe_verdict_allowed is True


# ---------------------------------------------------------------------------
# B-M2: Agreement rule >= 50% Jaccard
# ---------------------------------------------------------------------------
def test_b_m2_agreement_jaccard_rule():
    assert mf.in_glossary_agreed({"a": 1, "b": 1, "c": 1}, {"a": 1, "d": 1}) is False
    assert mf.in_glossary_agreed({"a": 1, "b": 1}, {"a": 1, "b": 1}) is True
    assert mf.in_glossary_agreed({"a": 1, "b": 1}, {"a": 1}) is True  # 1/2 = 0.50
    assert mf.in_glossary_agreed({}, {}, recognition_score=0.50) is False
    assert mf.in_glossary_agreed({}, {}, recognition_score=0.85) is True


def test_b_m2_japanese_divergence_and_french_unrecognised():
    # Mock route B parser returning only wheat while glossary finds cow_milk, chicken_egg, wheat
    with patch.object(mf, "parse_label", return_value={"wheat": {"sources": ["wheat"], "kind": "direct"}}):
        res_ja = mf.analyze_multilingual_label("乳, 卵, 小麦", selected_language="ja")
    assert res_ja.verification_state == mf.VerificationState.PARTLY_VERIFIED
    assert res_ja.allergens["cow_milk"].uncertain is True

    # French with unrecognised token "tempor": no mahi_mahi/soybean phantoms and not VERIFIED
    res_fr = mf.analyze_multilingual_label("lait, mais, tempor", selected_language="fr")
    assert "mahi_mahi" not in res_fr.allergens
    assert "soybean" not in res_fr.allergens
    assert res_fr.verification_state != mf.VerificationState.VERIFIED


# ---------------------------------------------------------------------------
# B-M21: Language-mismatch warning works (detected != forced)
# ---------------------------------------------------------------------------
def test_b_m21_forced_wrong_language_warns_and_refuses():
    chinese_text = "配料：全脂牛奶，花生酱，小麦粉"
    for forced in ("en", "ar"):
        res = mf.analyze_multilingual_label(chinese_text, selected_language=forced)
        assert res.selected_language == forced
        assert res.detected_language != forced
        assert res.verification_state == mf.VerificationState.COULD_NOT_VERIFY
        assert res.safe_verdict_allowed is False
        assert "does not look like" in res.state_reason.lower()

    # Also test scan_photo language-mismatch warning via mocked OCR pipeline
    fake_boxes = [ps.OCRBox([[0, 0], [100, 0], [100, 20], [0, 20]], chinese_text, 0.90)]
    fake_img = np.full((60, 200, 3), 255, dtype=np.uint8)
    fake_cand = {
        "boxes": fake_boxes,
        "engine": "easyocr",
        "variant": "rgb",
        "readability": {"score": 70.0, "readable_words": 5, "total_words": 5, "vocab_words": 5},
    }
    fake_pipe = {
        "image": fake_img,
        "rgb_original": fake_img,
        "boxes": fake_boxes,
        "angle": 0,
        "skew": 0.0,
        "timings": {},
        "quality": {"warnings": []},
        "best": fake_cand,
        "candidates": [fake_cand],
        "notes": [],
    }
    with patch.object(ps, "decode_barcodes", return_value=[]), \
         patch.object(ps, "run_ocr_pipeline", return_value=fake_pipe):
        out = ps.scan_photo(b"fake", mode="ingredient", label_lang="en")
    assert out["verification_state"] == "could_not_verify"
    assert out["safe_verdict_allowed"] is False
    assert any("selected label language" in w.lower() for w in out["warnings"])


# ---------------------------------------------------------------------------
# A-M14: Honest provenance + no English spelling phantoms on foreign text + free-from
# ---------------------------------------------------------------------------
def test_a_m14_provenance_honest_and_no_foreign_spelling_phantoms():
    res = mf.analyze_multilingual_label("Ingrédients: lait, blé", selected_language="fr")
    assert "cow_milk" in res.allergens
    # GlossaryTranslationEngine shares the glossary with Route A -> must not claim both_independent
    assert res.allergens["cow_milk"].provenance == "glossary"

    # English glossary route strips free-from
    matcher = mp.get_glossary_matcher()
    for phrase in ("milk-free", "peanut-free cookies"):
        hits, _ = matcher.match_full_text(phrase, lang="en")
        active = [h for h in hits if h.kind != "negated"]
        assert not active, f"Expected negated/empty for {phrase!r}, got {active}"

    # 5 foreign spelling phantoms must disappear
    for text, lang, forbidden in [
        ("lait, mais", "fr", "mahi_mahi"),
        ("leche, pero agua", "es", "pumpkin_seed"),
        ("lait, tempor", "fr", "soybean"),
        ("ghi, agua", "es", "cow_milk"),
        ("hai, pani", "id", "pork"),
    ]:
        r = mf.analyze_multilingual_label(text, selected_language=lang)
        assert forbidden not in r.allergens, f"Phantom {forbidden} in {text!r} ({lang}): {r.allergens}"


# ---------------------------------------------------------------------------
# B-C3: Low-confidence scanner refusal preserved in app.py
# ---------------------------------------------------------------------------
def test_b_c3_direct_low_confidence_refuses():
    res = mf.analyze_multilingual_label("lait, blé", selected_language="fr", ocr_confidence=0.2)
    assert res.verification_state == mf.VerificationState.COULD_NOT_VERIFY
    assert res.safe_verdict_allowed is False


def test_b_c3_app_preserves_scanner_low_confidence_refusal():
    from tests.conftest import open_authed_app

    for scanned_text in ("lait, blé", "sucre, sel"):
        at = open_authed_app(ROOT / "app.py")
        # Simulate scanner applying a low-confidence result into Scan tab state
        S = at.session_state["source_state"]["scan"]
        at.session_state["label_text_scan"] = scanned_text
        S["checked"] = True
        S["scan_text_hash"] = __import__("hashlib").sha256(
            mp.normalize_multilingual_text(scanned_text).lower().encode("utf-8")
        ).hexdigest()
        S["scan_verification_state"] = "could_not_verify"
        S["scan_safe_verdict_allowed"] = False
        S["scan_state_reason"] = "Image recognition confidence too low (20%). Unreliable reading."
        S["scan_warnings"] = ["Could not verify ingredients: Image recognition confidence too low (20%). Unreliable reading."]
        S["scan_ocr_confidence"] = 0.20
        at.run()
        assert not at.exception
        all_md = "\n".join(m.value for m in at.markdown)
        assert "Verified Multilingual Detection" not in all_md
        assert "No common allergens detected" not in all_md
        assert "Could Not Verify" in all_md


# ---------------------------------------------------------------------------
# C-C2 & C-C3: app.py gate bypasses (unreadable noise + unverified unrelated allergen)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("noise", ["%%#$@ *&^ ~~~", "12345 !@#$%", "ab"])
def test_c_c2_app_noise_never_shows_green_safe_banner(noise):
    from tests.conftest import open_authed_app

    at = open_authed_app(ROOT / "app.py")
    at.session_state["label_text_food"] = noise
    at.session_state["source_state"]["food"]["checked"] = True
    at.run()
    assert not at.exception
    all_md = "\n".join(m.value for m in at.markdown)
    assert "No common allergens detected" not in all_md
    assert "Could Not Verify" in all_md


def test_c_c3_app_unverified_unrelated_allergen_never_shows_green_banner():
    from tests.conftest import open_authed_app

    at = open_authed_app(ROOT / "app.py")
    # Peanut-allergic user
    at.session_state["other_matched"] = {"peanut": {"rating": 3, "name": "Peanut"}}
    # Unverified blurry scan that reads only "milk" (unrelated to peanut profile)
    scanned_text = "milk"
    S = at.session_state["source_state"]["scan"]
    at.session_state["label_text_scan"] = scanned_text
    S["checked"] = True
    S["scan_text_hash"] = __import__("hashlib").sha256(
        mp.normalize_multilingual_text(scanned_text).lower().encode("utf-8")
    ).hexdigest()
    S["scan_verification_state"] = "could_not_verify"
    S["scan_safe_verdict_allowed"] = False
    S["scan_state_reason"] = "Image recognition confidence too low (25%)."
    S["scan_ocr_confidence"] = 0.25
    at.run()
    assert not at.exception
    all_md = "\n".join(m.value for m in at.markdown)
    assert "None of your allergens found" not in all_md
    assert "Could Not Verify" in all_md
