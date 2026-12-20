"""
Phase 7 regression & verification tests for Photo Scan & Barcode (closes A-M15,
A-M16, A-L7, B-C4, B-H1, B-H2, B-H3, B-M20, B-L10, B-L11, B-L12, B-L13, B-L14,
C-C4, C-H2, C-L3, C-L4, C-L5, C-L8, C-L9).
"""
from __future__ import annotations

import itertools
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import photo_scanner as ps
from multilingual_fusion import VerificationState, analyze_multilingual_label
from nlp_parser import parse_label


# ---------------------------------------------------------------------------
# Pure-Python EAN-13 barcode renderer (no external barcode package required)
# ---------------------------------------------------------------------------
_L_CODE = {
    "0": "0001101", "1": "0011001", "2": "0010011", "3": "0111101", "4": "0100011",
    "5": "0110001", "6": "0101111", "7": "0111011", "8": "0110111", "9": "0001011",
}
_G_CODE = {
    "0": "0100111", "1": "0110011", "2": "0011011", "3": "0100001", "4": "0011101",
    "5": "0111001", "6": "0000101", "7": "0010001", "8": "0001001", "9": "0010111",
}
_R_CODE = {k: "".join("1" if c == "0" else "0" for c in v) for k, v in _L_CODE.items()}
_PARITY = {
    "0": "LLLLLL", "1": "LLGLGG", "2": "LLGGLG", "3": "LLGGGL", "4": "LGLLGG",
    "5": "LGGLLG", "6": "LGGGLL", "7": "LGLGLG", "8": "LGLGGL", "9": "LGGLGL",
}


def render_ean13(code: str, width_px: int = 330, height_px: int = 160, margin: int = 20) -> np.ndarray:
    assert len(code) == 13 and ps.ean_checksum_ok(code)
    bits = "101"
    par = _PARITY[code[0]]
    for d, p in zip(code[1:7], par):
        bits += _L_CODE[d] if p == "L" else _G_CODE[d]
    bits += "01010"
    for d in code[7:]:
        bits += _R_CODE[d]
    bits += "101"
    # Render 1D bit pattern to 2D grayscale then RGB
    bar_w = max(1, width_px - 2 * margin)
    row = np.array([0 if b == "1" else 255 for b in bits], dtype=np.uint8)[None, :]
    bars = cv2.resize(row, (bar_w, max(40, height_px - 2 * margin)), interpolation=cv2.INTER_NEAREST)
    if margin > 0:
        bars = cv2.copyMakeBorder(bars, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(bars, cv2.COLOR_GRAY2RGB)


def _white_rgb(w: int = 1000, h: int = 600) -> np.ndarray:
    return np.full((h, w, 3), 255, dtype=np.uint8)


# ===========================================================================
# 1. B-L10 — Unified ScanResult across all return paths (incl. barcode-only)
# ===========================================================================
REQUIRED_SCAN_FIELDS = {
    "success", "mode", "warnings", "matched_products", "ingredients_text",
    "uncertain_trace_text", "readings", "per_photo", "multilingual",
    "verification_state", "safe_verdict_allowed", "scan_seconds",
}


def test_b_l10_unified_scan_result_all_return_paths():
    # Error / malformed path
    r_err = ps.scan_photo(b"not an image")
    assert REQUIRED_SCAN_FIELDS <= set(r_err.keys())
    assert r_err["success"] is False
    assert isinstance(r_err["scan_seconds"], (int, float))
    assert r_err["verification_state"] == VerificationState.COULD_NOT_VERIFY.value

    # Barcode-only path (no OCR boxes, exact barcode hit)
    fake_pipe = {
        "boxes": [], "image": _white_rgb(), "angle": 0, "skew": 0.0,
        "quality": {"warnings": []}, "candidates": [], "notes": [], "timings": {},
        "rgb_original": _white_rgb(),
    }
    with patch.object(ps, "run_ocr_pipeline", return_value=fake_pipe), \
         patch.object(ps, "decode_barcodes", return_value=["3017620422003"]):
        r_bc = ps.scan_photo(
            _white_rgb(),
            mode="auto",
            search_fn=lambda q: [{"name": "Nutella", "brand": "Ferrero", "code": "3017620422003", "text": "Sugar, palm oil, hazelnuts, skimmed milk powder, cocoa"}],
        )
    assert REQUIRED_SCAN_FIELDS <= set(r_bc.keys())
    assert r_bc["success"] is True
    assert r_bc["verification_state"] == VerificationState.VERIFIED.value
    assert isinstance(r_bc["scan_seconds"], (int, float))
    assert r_bc["multilingual"] is not None


# ===========================================================================
# 2. 11.1 — Missing Tesseract pack never silently falls back to eng
# ===========================================================================
def test_11_1_missing_tesseract_pack_blocks_no_silent_eng():
    eng = ps.TesseractEngine(lang="zh-CN")
    with patch("pytesseract.get_languages", return_value=["eng", "osd"]):
        with pytest.raises(ps.MissingTesseractPackError) as exc_info:
            eng.read(np.zeros((100, 100), dtype=np.uint8))
    assert "chi_sim" in str(exc_info.value)

    # Through scan_photo -> COULD_NOT_VERIFY with blocking message
    with patch.object(ps, "run_ocr_pipeline", side_effect=ps.MissingTesseractPackError("chi_sim", "zh-CN")):
        res = ps.scan_photo(_white_rgb(), engine="tesseract", label_lang="zh-CN")
    assert res["success"] is False
    assert res["verification_state"] == VerificationState.COULD_NOT_VERIFY.value
    assert res["safe_verdict_allowed"] is False
    assert "chi_sim" in res["error"]


# ===========================================================================
# 3. 11.2 — B-C4 & B-H2: Extraction never deletes allergen statements; no 160-char cap; peanu.
# ===========================================================================
@pytest.mark.parametrize("text,expected_allergens", [
    ("Manufactured by ACME Foods in a facility that also processes peanuts", {"peanut"}),
    ("Packed by ACME in a factory that also processes milk and egg", {"cow_milk", "chicken_egg"}),
    ("Manufactured by ACME on equipment shared with peanuts", {"peanut"}),
    ("Made by ACME in a facility that processes peanuts. Ingredients: sugar, salt, water.", {"peanut"}),
    ("Contains milk, soy. Ingredients: sugar, salt, water.", {"cow_milk", "soybean"}),
    ("This product contains milk and soy. Ingredients: sugar, salt, water.", {"cow_milk", "soybean"}),
    # Controls
    ("Contains: milk, soy. Ingredients: water, sugar.", {"cow_milk", "soybean"}),
    ("Allergy advice: contains wheat and peanuts. Ingredients: sugar, water.", {"wheat", "peanut"}),
    ("Distributed by ACME, in a facility that handles almonds. Ingredients: sugar, water.", {"almond"}),
])
def test_b_c4_extraction_preserves_all_6_repros_and_controls(text, expected_allergens):
    cleaned = ps.extract_clean_ingredient_section(text)
    found = set(parse_label(cleaned).keys())
    assert expected_allergens <= found, f"B-C4 lost {expected_allergens - found} from {text!r} -> {cleaned!r}"


def test_b_h2_long_234_char_warning_not_truncated_and_cutoff_peanu():
    long_warn = (
        "Ingredients: water, sugar, salt. "
        "May contain traces of gluten containing cereals, crustaceans, eggs, fish, peanuts, soybeans, "
        "milk and lactose, tree nuts including almonds hazelnuts walnuts cashews pecans brazil nuts "
        "pistachios macadamia nuts, celery, and mustard seeds."
    )
    assert len(long_warn) >= 234
    cleaned = ps.extract_clean_ingredient_section(long_warn)
    assert ". ." not in cleaned
    parsed = parse_label(cleaned)
    assert "celery" in parsed and parsed["celery"]["kind"] == "trace"
    assert "mustard_seed" in parsed and parsed["mustard_seed"]["kind"] == "trace"

    # Cut-off prefix tail '...peanu.' -> peanut uncertain
    cutoffs = ps._detect_cutoff_allergen_prefixes("Ingredients: sugar, salt. May contain traces of peanu.")
    assert "peanut" in cutoffs


# ===========================================================================
# 4. 11.3 — B-H1: Pure order-independent merge_scan_results
# ===========================================================================
def test_b_h1_order_independent_merge_and_all_3_photo_permutations():
    front_match = ps.make_scan_result(
        success=True, mode="product_front", ocr_confidence=0.88, readability_score=40.0,
        ingredients_text="Sugar, palm oil, cocoa", cleaned_text="Sugar, palm oil, cocoa",
        matched_products=[{"name": "ChocoBar", "brand": "ACME", "text": "Sugar, palm oil, cocoa", "match_score": 95.0}],
        verification_state=VerificationState.VERIFIED.value, safe_verdict_allowed=True, boxes_count=5,
    )
    back_ingredients = ps.make_scan_result(
        success=True, mode="ingredient_list", ocr_confidence=0.82, readability_score=55.0,
        ingredients_text="Ingredients: wheat flour, skimmed milk powder, peanuts",
        cleaned_text="Ingredients: wheat flour, skimmed milk powder, peanuts",
        verification_state=VerificationState.VERIFIED.value, safe_verdict_allowed=True, boxes_count=12,
    )
    side_warn = ps.make_scan_result(
        success=True, mode="ingredient_list", ocr_confidence=0.75, readability_score=30.0,
        ingredients_text="May contain traces of sesame seeds.",
        cleaned_text="May contain traces of sesame seeds.",
        verification_state=VerificationState.VERIFIED.value, safe_verdict_allowed=True, boxes_count=4,
    )

    # 2-photo symmetry check
    m1 = ps.merge_scan_results([front_match, back_ingredients])
    m2 = ps.merge_scan_results([back_ingredients, front_match])
    assert m1["mode"] == "merged" and m2["mode"] == "merged"
    assert set(m1["fused_allergens"].keys()) == set(m2["fused_allergens"].keys())
    assert {"peanut", "wheat", "cow_milk"} <= set(m1["fused_allergens"].keys())
    assert m1["ocr_confidence"] == m2["ocr_confidence"] == 0.82
    assert len(m1["per_photo"]) == 2

    # Property test over ALL 6 permutations of 3 photos
    base_keys = None
    for perm in itertools.permutations([front_match, back_ingredients, side_warn]):
        mp_res = ps.merge_scan_results(list(perm))
        keys = set(mp_res["fused_allergens"].keys())
        if base_keys is None:
            base_keys = keys
        else:
            assert keys == base_keys
        assert "peanut" in keys and "sesame_seed" in keys
        assert mp_res["ocr_confidence"] == 0.75

    # One COULD_NOT_VERIFY photo + one good photo -> PARTLY_VERIFIED naming that photo
    bad_front = ps.make_scan_result(
        success=False, error="Blurry photo", verification_state=VerificationState.COULD_NOT_VERIFY.value,
        safe_verdict_allowed=False,
    )
    m_mix = ps.merge_scan_results([bad_front, back_ingredients])
    assert m_mix["success"] is True
    assert m_mix["verification_state"] == VerificationState.PARTLY_VERIFIED.value
    assert "photo 1" in m_mix["state_reason"].lower()


# ===========================================================================
# 5. 11.4 — B-H3: build_ingredient_text keeps per-reading uncertain trace warning
# ===========================================================================
def test_b_h3_build_ingredient_text_keeps_uncertain_trace_across_readings():
    scan_res = ps.make_scan_result(
        success=True,
        mode="ingredient_list",
        ingredients_text="wheat flour, sugar, salt",
        uncertain_allergens=["peanut"],
        uncertain_trace_text="May contain traces of peanut (low-confidence photo reading, please verify).",
        readings=[
            {"label": "easyocr/rgb", "text": "wheat flour, sugar, peanut", "uncertain_trace_text": "", "is_chosen": True},
            {"label": "tesseract/gray", "text": "wheat flour, sugar, salt", "uncertain_trace_text": "May contain traces of peanut (low-confidence photo reading, please verify).", "is_chosen": False},
        ],
    )
    # Initial load
    t0 = ps.build_ingredient_text(scan_res)
    assert "peanut" in t0.lower()
    # Switching to reading 1 MUST still carry the peanut trace warning
    t1 = ps.build_ingredient_text(scan_res, reading_index=1)
    assert "peanut" in t1.lower()


# ===========================================================================
# 6. 11.5 — A-M15: Bengali conf 0.35 + high recog, 2-char non-Latin, French blue OCR,
#            barcode identity guard, front-mode >=90 auto-load & photo+db union
# ===========================================================================
def test_a_m15_bengali_override_short_known_terms_and_french_ocr_uncertain():
    # Forced Bengali with conf=0.35 and high recognition (>=0.80) -> VERIFIED
    r_bn = analyze_multilingual_label(
        "উপকরণ: গরুর দুধ, গমের আটা, চিনি, চিনাবাদাম",
        selected_language="bn",
        ocr_confidence=0.35,
        source="photo",
    )
    assert r_bn.verification_state == VerificationState.VERIFIED
    assert {"cow_milk", "wheat", "peanut"} <= set(r_bn.allergens.keys())

    # Single known 2-char non-Latin terms verify cleanly
    for lang, term in [("bn", "দুধ"), ("hi", "दूध"), ("th", "นม"), ("ko", "우유"), ("ja", "牛乳"), ("zh-CN", "牛奶")]:
        r = analyze_multilingual_label(term, selected_language=lang)
        assert r.verification_state == VerificationState.VERIFIED, f"Failed for ({lang}, {term!r}): {r.state_reason}"

    # French OCR 'blue' -> wheat uncertain -> PARTLY_VERIFIED (never plain VERIFIED)
    r_fr = analyze_multilingual_label("Ingrédients: blue, sucre, eau", selected_language="fr", source="photo")
    assert "wheat" in r_fr.allergens and r_fr.allergens["wheat"].uncertain is True
    assert r_fr.verification_state == VerificationState.PARTLY_VERIFIED


def test_a_m15_and_b_m20_barcode_identity_guard_and_name_search_fallback():
    # Leading-zero UPC-A <-> EAN-13 match
    assert ps._barcode_codes_match("0012345678905", "012345678905") is True
    assert ps._barcode_codes_match("3017620422003", "9999999999999") is False

    # Failed barcode lookup returning unrelated text hit -> NEVER stamped barcode/100 (B-M20)
    fake_boxes = [ps._rect_box(10, 10, 400, 50, "ACME Snack Bar", 0.90)]
    fake_pipe = {
        "boxes": fake_boxes, "image": _white_rgb(), "angle": 0, "skew": 0.0,
        "quality": {"warnings": []},
        "candidates": [{"engine": "tesseract", "variant": "gray", "boxes": fake_boxes, "readability": {"score": 10.0, "vocab_words": 0, "mean_conf": 0.90}, "recognition_score": 0.0}],
        "best": {"engine": "tesseract", "variant": "gray", "boxes": fake_boxes, "readability": {"score": 10.0, "vocab_words": 0, "mean_conf": 0.90}, "recognition_score": 0.0},
        "notes": [], "timings": {}, "rgb_original": _white_rgb(),
    }
    with patch.object(ps, "run_ocr_pipeline", return_value=fake_pipe), \
         patch.object(ps, "decode_barcodes", return_value=["3017620422003"]):
        res = ps.scan_photo(
            _white_rgb(),
            mode="product_front",
            search_fn=lambda q: [{"name": "Completely Unrelated Soup", "brand": "OtherCo", "code": "9999999999999", "text": "Water, salt"}],
        )
    assert res["match_source"] != "barcode"
    assert not any(m.get("match_score") == 100.0 for m in res["matched_products"])
    assert any("not found in the database" in w.lower() for w in res["warnings"])
    # Brand-line gibberish front photo -> not verified
    assert res["verification_state"] == VerificationState.COULD_NOT_VERIFY.value


# ===========================================================================
# 7. 11.6 — A-M16: Barcode decoding across sizes, frame-filling, rotation, blur, Code128
# ===========================================================================
@pytest.mark.parametrize("code,width_px,margin,rot,blur", [
    ("3017620422003", 100, 2, None, False),
    ("3017620422003", 200, 20, None, False),
    ("3017620422003", 330, 20, None, False),
    ("3017620422003", 600, 20, None, False),
    ("3017620422003", 1000, 20, None, False),
    ("3017620422003", 1600, 20, None, False),
    ("3017620422003", 500, 0, None, False),  # frame-filling (0 margin!)
    ("3017620422003", 400, 20, cv2.ROTATE_90_CLOCKWISE, False),  # rotated 90 deg
    ("3017620422003", 500, 20, None, True),  # slightly blurred
    ("4006381333931", 400, 20, None, False),  # second EAN-13
])
def test_a_m16_ean13_decoding_matrix(code, width_px, margin, rot, blur):
    img = render_ean13(code, width_px=width_px, height_px=max(100, width_px // 3), margin=margin)
    if rot is not None:
        img = cv2.rotate(img, rot)
    if blur:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    decoded = ps.decode_barcodes(img)
    assert code in decoded, f"Failed to decode EAN-13 {code} (w={width_px}, m={margin}, rot={rot}, blur={blur}): got {decoded}"


def test_a_m16_invalid_checksum_rejected_and_code128_accepted_via_zxing():
    assert ps.ean_checksum_ok("3017620422004") is False  # bad check digit
    assert ps._accept_barcode("3017620422004", "EAN13") is False
    assert ps._accept_barcode("LOT-2026-AB12", "Code128") is True
    assert ps._accept_barcode("1234567890", "Code128") is True

    # Mock zxingcpp returning alphanumeric Code128
    fake_item = types.SimpleNamespace(text="BATCH-42X", format="BarcodeFormat.Code128")
    fake_mod = types.SimpleNamespace(read_barcodes=lambda im: [fake_item])
    with patch.dict(sys.modules, {"zxingcpp": fake_mod}):
        codes = ps.decode_barcodes(_white_rgb(200, 100))
    assert "BATCH-42X" in codes


# ===========================================================================
# 8. 11.7 — B-L11: Malformed inputs must never raise uncaught exceptions
# ===========================================================================
@pytest.mark.parametrize("bad_input", [
    b"not an image",
    b"",
    b"\xff\xd8\xff\xe0\x00\x10JFIF",  # truncated JPEG
    np.zeros((0, 0, 3), dtype=np.uint8),
])
def test_b_l11_malformed_inputs_return_failed_scan_result(bad_input):
    res = ps.scan_photo(bad_input)
    assert res["success"] is False
    assert res["verification_state"] == VerificationState.COULD_NOT_VERIFY.value
    assert "readable image" in res["error"].lower()


def test_b_l11_huge_image_downscaled_safely():
    big = Image.new("RGB", (6000, 3000), (255, 255, 255))
    loaded = ps.load_pil(big)
    assert max(loaded.size) <= ps.CONFIG["max_input_long_side"]


# ===========================================================================
# 9. 11.8 — B-L12: White packaging never falsely flagged as glare; real blob warned
# ===========================================================================
def test_b_l12_white_packaging_vs_real_glare_blob():
    # Uniform white label with dark text strips (97% white) -> NO glare warning
    white_label = _white_rgb(1000, 600)
    cv2.putText(white_label, "INGREDIENTS: WHEAT FLOUR, MILK", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    q_white = ps.assess_quality(white_label)
    assert not any("glare" in w.lower() for w in q_white["warnings"]), f"False glare on white label: {q_white}"

    # Darker pack with a real 15% specular glare blob -> glare warning
    glare_pack = np.full((600, 1000, 3), 140, dtype=np.uint8)
    cv2.circle(glare_pack, (500, 300), 170, (255, 255, 255), -1)
    q_glare = ps.assess_quality(glare_pack)
    assert any("glare" in w.lower() for w in q_glare["warnings"]), f"Missed real glare blob: {q_glare}"


# ===========================================================================
# 10. 11.9 & 11.12 — B-L13 (RTL diagnose) & C-L9 (RED box channel)
# ===========================================================================
def test_b_l13_rtl_line_ordering_and_c_l9_red_box_color(tmp_path):
    # B-L13: Synthetic Arabic line ordered right-to-left when is_rtl=True
    b_right = ps._rect_box(300, 50, 420, 80, "المكونات:", 0.90)
    b_mid = ps._rect_box(160, 50, 280, 80, "حليب", 0.90)
    b_left = ps._rect_box(20, 50, 140, 80, "سكر", 0.90)
    lines_rtl = ps.group_boxes_into_lines([b_left, b_mid, b_right], is_rtl=True)
    assert [b.text for b in lines_rtl[0]] == ["المكونات:", "حليب", "سكر"]

    # C-L9: tools/scan_diagnose.py draws low-conf boxes as genuine RED (R>180, B<50 in RGB)
    import scan_diagnose
    img_path = tmp_path / "low_conf.jpg"
    cv2.imwrite(str(img_path), cv2.cvtColor(_white_rgb(400, 200), cv2.COLOR_RGB2BGR))
    low_box = ps._rect_box(50, 50, 250, 120, "wheat", 0.25)
    fake_pipe = {
        "boxes": [low_box], "image": _white_rgb(400, 200), "angle": 0, "skew": 0.0,
        "quality": {"width": 400, "height": 200, "blur_var": 100.0, "brightness": 250.0, "contrast": 10.0, "glare_fraction": 0.0, "warnings": []},
        "candidates": [{"engine": "tesseract", "variant": "gray", "boxes": [low_box], "readability": {"score": 10.0, "vocab_words": 1, "mean_conf": 0.25}}],
        "best": None, "notes": [], "timings": {},
    }
    fake_pipe["best"] = fake_pipe["candidates"][0]
    with patch.object(ps, "run_ocr_pipeline", return_value=fake_pipe):
        scan_diagnose.run_diagnostics(str(img_path), engine="tesseract")
    annotated_path = tmp_path / "low_conf_annotated_boxes.jpg"
    assert annotated_path.exists()
    bgr = cv2.imread(str(annotated_path))
    # Sample top edge pixel of the rectangle at (150, 50): in BGR, RED means B < 60 and R > 170!
    b_ch, g_ch, r_ch = [int(x) for x in bgr[50, 150]]
    assert r_ch > 170 and b_ch < 60, f"Expected RED box (R>170, B<60), got BGR=({b_ch}, {g_ch}, {r_ch})"


# ===========================================================================
# 11. 11.10 — B-L14: Synthetic metadata sync & Tesseract benchmark report
# ===========================================================================
def test_b_l14_synthetic_metadata_matches_parser_and_tesseract_report_exists():
    import make_synthetic
    import scan_benchmark
    for txt, exp in make_synthetic.LABELS:
        assert exp == set(parse_label(txt).keys())
    report = ROOT / "reports" / "scan_benchmark_tesseract.md"
    assert report.exists() and "tesseract" in report.read_text(encoding="utf-8").lower()


# ===========================================================================
# 12. 11.12 — C-C4, C-H2, C-L3, C-L4, C-L5, C-L8
# ===========================================================================
@pytest.mark.parametrize("text,must_have", [
    ("Noodles: wheat flour, palm oil, egg. Seasoning Ingredients: salt, sugar, garlic.", {"wheat", "chicken_egg"}),
    ("Cake: wheat flour, eggs, butter, hazelnuts. Filling Ingredients: sugar, cocoa butter, vanilla.", {"wheat", "chicken_egg", "cow_milk", "hazelnut"}),
    ("Sugar, peanut butter, wheat flour, milk. French Ingredients: sucre, sel.", {"peanut", "wheat", "cow_milk"}),
    ("INGREDIENTS Wheat flour, peanuts, milk powder. ZUTATEN: Zucker, Salz.", {"wheat", "peanut", "cow_milk"}),
])
def test_c_c4_preserve_first_ingredient_list_before_second_header(text, must_have):
    cleaned = ps.extract_clean_ingredient_section(text)
    found = set(parse_label(cleaned).keys())
    assert must_have <= found, f"C-C4 dropped {must_have - found} from {text!r} -> {cleaned!r}"


def test_c_h2_thai_milk_free_and_japanese_backwards_capture():
    # Thai 'ไม่มีนม' (milk-free) must NOT be sliced into 'ไม่. มีนม'
    thai = "ส่วนประกอบ: แป้งสาลี, น้ำตาล, ไม่มีนม, เกลือ"
    cleaned_th = ps.extract_clean_ingredient_section(thai)
    assert "ไม่มีนม" in cleaned_th
    res_th = analyze_multilingual_label(cleaned_th, selected_language="th")
    assert "cow_milk" not in res_th.allergens
    assert "wheat" in res_th.allergens

    # Japanese 'を含む' captures preceding allergen clause, not storage instructions after it
    ja = "原材料名：砂糖、食塩。一部に小麦・卵・乳成分を含む。直射日光を避けて保存してください。"
    cleaned_ja = ps.extract_clean_ingredient_section(ja)
    assert "小麦" in cleaned_ja and "卵" in cleaned_ja and "乳成分" in cleaned_ja
    res_ja = analyze_multilingual_label(cleaned_ja, selected_language="ja")
    assert {"wheat", "chicken_egg", "cow_milk"} <= set(res_ja.allergens.keys())


def test_c_l3_abbreviations_and_decimals_not_truncated():
    t1 = "Ingredients: sugar, water. May contain traces of e.g. peanuts, tree nuts, milk."
    c1 = ps.extract_clean_ingredient_section(t1)
    p1 = parse_label(c1)
    assert {"peanut", "cow_milk", "almond"} <= set(p1.keys())
    assert p1["peanut"]["kind"] == "trace"

    t2 = "Ingredients: sugar, water. Contains: U.S. peanuts and milk."
    c2 = ps.extract_clean_ingredient_section(t2)
    p2 = parse_label(c2)
    assert {"peanut", "cow_milk"} <= set(p2.keys())


def test_c_l4_tesseract_pass1_reused_only_one_read_call():
    call_count = 0
    fake_boxes = [
        ps._rect_box(10, 10 + i * 35, 300, 42 + i * 35, w, 0.90)
        for i, w in enumerate(["Ingredients:", "wheat", "flour", "sugar", "milk", "salt", "butter", "eggs", "soy"])
    ]

    def fake_read(self, img):
        nonlocal call_count
        call_count += 1
        return fake_boxes

    with patch.object(ps.TesseractEngine, "read", fake_read), \
         patch.object(ps, "_probe_script_osd", return_value=None), \
         patch.object(ps, "estimate_skew_deg", return_value=(0.0, 1.0)):
        ps.run_ocr_pipeline(_white_rgb(1200, 800), engine="tesseract", label_lang="en")
    assert call_count == 1, f"Expected Tesseract read() called once (reuse_pass1), got {call_count}"


def test_c_l5_consecutive_hyphenated_lines_and_known_compound_join():
    lines = [
        [ps._rect_box(10, 10, 100, 30, "hazel-", 0.9)],
        [ps._rect_box(10, 40, 100, 60, "nuts, pea-", 0.9)],
        [ps._rect_box(10, 70, 100, 90, "nuts, salt", 0.9)],
    ]
    out1 = ps.merge_multiline_text(lines, heal=False, script="latin")
    assert "hazelnuts" in out1.lower() and "peanuts" in out1.lower()

    lines2 = [
        [ps._rect_box(10, 10, 100, 30, "wheat-", 0.9)],
        [ps._rect_box(10, 40, 100, 60, "flour, sugar", 0.9)],
    ]
    out2 = ps.merge_multiline_text(lines2, heal=False, script="latin")
    assert "wheat flour" in out2.lower()


def test_c_l8_tune_easyocr_separates_easyocr_and_pipeline_keys():
    src = (ROOT / "tools" / "tune_easyocr.py").read_text(encoding="utf-8")
    assert 'ps.CONFIG.get("easyocr"' in src
    assert "RECOMMENDED CONFIG['easyocr'] PARAMETERS" in src
    assert "RECOMMENDED PIPELINE SETTINGS" in src
