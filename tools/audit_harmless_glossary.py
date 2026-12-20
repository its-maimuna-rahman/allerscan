#!/usr/bin/env python3
"""
Audit and re-class mis-classified `ingredient_not_allergen` entries in
`data/translation/multilingual_glossary.json` (B-C2), and fix taxonomy
mis-mappings (C-M4, A-H4 Arabic 'قد', B-H5 unspaced hosts, B-M8 plant milks).

Outputs:
  - reports/harmless_audit.csv
  - Updates data/translation/multilingual_glossary.json in place.
"""
from __future__ import annotations

import csv
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import nlp_parser as nlp

GLOSSARY_PATH = ROOT / "data" / "translation" / "multilingual_glossary.json"
OFF_PATH = ROOT / "data" / "openfoodfacts_ingredients.json"
AUDIT_CSV = ROOT / "reports" / "harmless_audit.csv"

# 29 basic wheat staples (B-C2) + key staple foods across languages
WHEAT_STAPLE_TERMS: Dict[str, List[str]] = {
    "fr": ["pain", "farine", "pâtes", "pates", "baguette", "biscuit", "biscuits", "gâteau", "gateau", "semoule", "couscous", "brioche", "croissant", "chapelure", "nouilles"],
    "de": ["brot", "mehl", "nudeln", "kuchen", "brötchen", "broetchen", "weizenbrot", "gebäck", "keks", "kekse", "grieß", "semmelbrösel", "teigwaren", "pasta"],
    "es": ["pan", "harina", "pasta", "galleta", "galletas", "pastel", "bizcocho", "fideos", "sémola", "pan rallado"],
    "it": ["pane", "farina", "pasta", "biscotto", "biscotti", "torta", "semola", "pangrattato", "grissini", "focaccia", "tagliatelle", "spaghetti"],
    "pt": ["pão", "pao", "farinha", "massa", "bolo", "biscoito", "biscoitos", "bolacha", "macarrão", "sêmola", "pão ralado"],
    "tr": ["ekmek", "un", "makarna", "bisküvi", "kek", "pasta"],
    "ru": ["хлеб", "мука", "макароны", "печенье", "торт", "лапша", "сухари"],
    "id": ["roti", "tepung terigu", "mie", "mi", "biskuit", "kue", "pasta"],
    "ms": ["roti", "tepung gandum", "mi", "biskut", "kek", "pasta"],
    "th": ["ขนมปัง", "แป้งสาลี", "เส้นหมี่", "บะหมี่", "พาสต้า"],
    "zh-CN": ["面包", "面粉", "面条", "饼干", "蛋糕", "意面"],
    "zh-TW": ["麵包", "麵粉", "麵條", "餅乾", "蛋糕"],
    "ja": ["パン", "小麦粉", "パスタ", "うどん", "ラーメン", "ビスケット", "ケーキ"],
    "ko": ["빵", "밀가루", "국수", "라면", "파스타", "비스킷", "케이크"],
    "ar": ["خبز", "دقيق", "طحين", "معكرونة", "بسكويت", "كعك"],
    "bn": ["পাউরুটি", "রুটি", "ময়দা", "আটা", "বিস্কুট", "কেক", "নুডলস"],
    "hi": ["रोटी", "ब्रेड", "मैदा", "आटा", "बिस्कुट", "केक", "नूडल्स"],
    "ur": ["روٹی", "بریڈ", "میدہ", "آٹا", "بسکٹ", "کیک"],
}

# Explicit compound non-wheat flours that must map to corn / rice / etc. (NOT wheat)
NON_WHEAT_OVERRIDES: Dict[Tuple[str, str], str] = {
    ("fr", "farine de maïs"): "corn",
    ("fr", "farine de mais"): "corn",
    ("fr", "farine de riz"): "rice",
    ("de", "maismehl"): "corn",
    ("de", "reismehl"): "rice",
    ("es", "harina de maíz"): "corn",
    ("es", "harina de maiz"): "corn",
    ("es", "harina de arroz"): "rice",
    ("it", "farina di mais"): "corn",
    ("it", "farina di riso"): "rice",
    ("pt", "farinha de milho"): "corn",
    ("pt", "farinha de arroz"): "rice",
}

# C-M4: 14 non-cow milks, lobster, Bengali রাই / বাদাম
C_M4_OVERRIDES: Dict[Tuple[str, str], str] = {
    ("en", "goat milk"): "goat_milk",
    ("en", "goat's milk"): "goat_milk",
    ("fr", "lait de chèvre"): "goat_milk",
    ("de", "ziegenmilch"): "goat_milk",
    ("es", "leche de cabra"): "goat_milk",
    ("it", "latte di capra"): "goat_milk",
    ("pt", "leite de cabra"): "goat_milk",
    ("en", "sheep milk"): "sheep_milk",
    ("en", "sheep's milk"): "sheep_milk",
    ("fr", "lait de brebis"): "sheep_milk",
    ("de", "schafsmilch"): "sheep_milk",
    ("es", "leche de oveja"): "sheep_milk",
    ("it", "latte di pecora"): "sheep_milk",
    ("pt", "leite de ovelha"): "sheep_milk",
    ("en", "buffalo milk"): "buffalo_milk",
    ("fr", "lait de buffle"): "buffalo_milk",
    ("fr", "lait de bufflonne"): "buffalo_milk",
    ("de", "büffelmilch"): "buffalo_milk",
    ("it", "latte di bufala"): "buffalo_milk",
    ("en", "lobster"): "lobster",
    ("bn", "রাই"): "mustard_seed",
    ("bn", "রাই ঘাস"): "rye",
    ("bn", "রাই শস্য"): "rye",
    ("bn", "বাদাম"): "nuts",
}

# B-H5 & B-M8 host words (unspaced hosts & plant milks / non-dairy butters)
HOST_OVERRIDES: Dict[Tuple[str, str], Tuple[str, str]] = {
    # (lang, term_lower): (canonical_key, english_gloss)
    ("th", "ขนมปัง"): ("wheat", "bread"),
    ("th", "น้ำมันมะกอก"): ("ingredient_not_allergen", "olive oil"),
    ("ja", "タラゴン"): ("ingredient_not_allergen", "tarragon"),
    ("ja", "マスカルポーネ"): ("cow_milk", "mascarpone"),
    ("ja", "カカオマス"): ("cocoa", "cocoa mass"),
    ("zh-CN", "大豆蛋白粉"): ("soybean", "soy protein powder"),
    ("zh-CN", "酪蛋白酸钠"): ("cow_milk", "sodium caseinate"),
    ("zh-TW", "大豆蛋白粉"): ("soybean", "soy protein powder"),
    ("zh-TW", "酪蛋白酸鈉"): ("cow_milk", "sodium caseinate"),
    ("fr", "lait de coco"): ("coconut", "coconut milk"),
    ("fr", "lait d'amande"): ("almond", "almond milk"),
    ("fr", "lait de soja"): ("soybean", "soy milk"),
    ("fr", "lait d'avoine"): ("oats", "oat milk"),
    ("fr", "lait de riz"): ("rice", "rice milk"),
    ("fr", "beurre de cacao"): ("ingredient_not_allergen", "cocoa butter"),
    ("it", "burro di cacao"): ("ingredient_not_allergen", "cocoa butter"),
    ("it", "latte di cocco"): ("coconut", "coconut milk"),
    ("it", "latte di mandorla"): ("almond", "almond milk"),
    ("it", "latte di soia"): ("soybean", "soy milk"),
    ("es", "leche de coco"): ("coconut", "coconut milk"),
    ("es", "leche de almendra"): ("almond", "almond milk"),
    ("es", "leche de soja"): ("soybean", "soy milk"),
    ("es", "manteca de cacao"): ("ingredient_not_allergen", "cocoa butter"),
    ("de", "kokosmilch"): ("coconut", "coconut milk"),
    ("de", "mandelmilch"): ("almond", "almond milk"),
    ("de", "sojamilch"): ("soybean", "soy milk"),
    ("de", "hafermilch"): ("oats", "oat milk"),
    ("de", "kakaobutter"): ("ingredient_not_allergen", "cocoa butter"),
    ("pt", "leite de coco"): ("coconut", "coconut milk"),
    ("pt", "leite de amêndoa"): ("almond", "almond milk"),
    ("pt", "manteiga de cacau"): ("ingredient_not_allergen", "cocoa butter"),
    ("ms", "mentega koko"): ("ingredient_not_allergen", "cocoa butter"),
    ("ms", "mentega kacang"): ("peanut", "peanut butter"),
    ("ms", "santan"): ("coconut", "coconut milk"),
    ("id", "mentega kakao"): ("ingredient_not_allergen", "cocoa butter"),
    ("id", "santan"): ("coconut", "coconut milk"),
    ("id", "selai kacang"): ("peanut", "peanut butter"),
}


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower().strip()


def build_off_gloss_map() -> Dict[Tuple[str, str], str]:
    """Map (lang, term_lower) -> English name from openfoodfacts_ingredients.json."""
    gloss: Dict[Tuple[str, str], str] = {}
    if not OFF_PATH.exists():
        return gloss
    off = json.loads(OFF_PATH.read_text(encoding="utf-8"))
    for _tag, entry in off.items():
        names = entry.get("name", {})
        en_name = names.get("en")
        if not en_name:
            continue
        for lang, val in names.items():
            if val:
                gloss[(lang, _norm(val))] = en_name.strip()
    return gloss


def audit_and_fix() -> Dict[str, int]:
    records: List[Dict[str, Any]] = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    off_gloss = build_off_gloss_map()

    audit_rows: List[Dict[str, str]] = []
    reclassed = 0
    cm4_fixed = 0
    removed_ar_qad = 0

    cleaned: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, str], int] = {}

    for r in records:
        lang = r.get("language", "")
        term = r.get("term", "")
        norm = _norm(r.get("normalized") or term)
        if not lang or not norm:
            continue

        # A-H4: remove bare Arabic 'قد' -> cod (means "may"; keep 'سمك القد')
        if lang == "ar" and norm == "قد" and r.get("canonical_key") == "cod":
            removed_ar_qad += 1
            continue

        # Attach english_gloss from OFF if available
        en_gloss = r.get("english_gloss") or off_gloss.get((lang, norm), "")
        if en_gloss:
            r["english_gloss"] = en_gloss

        # C-M4 explicit overrides
        if (lang, norm) in C_M4_OVERRIDES:
            new_ck = C_M4_OVERRIDES[(lang, norm)]
            if r.get("canonical_key") != new_ck:
                audit_rows.append({
                    "language": lang, "term": term, "old_key": str(r.get("canonical_key")),
                    "new_key": new_ck, "english_gloss": en_gloss, "reason": "C-M4 taxonomy fix",
                })
                r["canonical_key"] = new_ck
                cm4_fixed += 1

        # Non-wheat flour overrides
        if (lang, norm) in NON_WHEAT_OVERRIDES:
            new_ck = NON_WHEAT_OVERRIDES[(lang, norm)]
            r["canonical_key"] = new_ck

        # B-H5 & B-M8 host overrides
        if (lang, norm) in HOST_OVERRIDES:
            new_ck, gloss_txt = HOST_OVERRIDES[(lang, norm)]
            r["canonical_key"] = new_ck
            r["english_gloss"] = gloss_txt

        # B-C2: audit ingredient_not_allergen entries
        if r.get("canonical_key") == "ingredient_not_allergen":
            # 1. Explicit wheat staple list
            if norm in WHEAT_STAPLE_TERMS.get(lang, []):
                r["canonical_key"] = "wheat"
                r["kind"] = "derived"
                r["confidence"] = "medium"
                reclassed += 1
                audit_rows.append({
                    "language": lang, "term": term, "old_key": "ingredient_not_allergen",
                    "new_key": "wheat", "english_gloss": en_gloss or "wheat staple", "reason": "B-C2 wheat staple",
                })
            # 2. Check English gloss through parse_label (excluding palm_oil, cocoa_butter, and ambiguous)
            elif en_gloss and (lang, norm) not in HOST_OVERRIDES:
                parsed = nlp.parse_label(en_gloss)
                # Filter out palm_oil, only_if_in_profile (cocoa butter), and low-confidence uncertain matches
                strong = [
                    k for k, v in parsed.items()
                    if k != "palm_oil"
                    and not v.get("only_if_in_profile")
                    and v.get("kind") in ("direct", "derived")
                    and v.get("confidence") in ("high", "medium")
                    and not v.get("via_group")
                ]
                if len(strong) == 1:
                    new_ck = strong[0]
                    r["canonical_key"] = new_ck
                    r["kind"] = "derived"
                    r["confidence"] = "medium"
                    reclassed += 1
                    audit_rows.append({
                        "language": lang, "term": term, "old_key": "ingredient_not_allergen",
                        "new_key": new_ck, "english_gloss": en_gloss, "reason": "B-C2 English gloss allergen hit",
                    })

        r["normalized"] = norm
        key = (lang, norm)
        if key in seen:
            # Prefer allergen entry over harmless duplicate
            prev_idx = seen[key]
            if cleaned[prev_idx].get("canonical_key") == "ingredient_not_allergen" and r.get("canonical_key") != "ingredient_not_allergen":
                cleaned[prev_idx] = r
            continue
        seen[key] = len(cleaned)
        cleaned.append(r)

    # Ensure all wheat staples, C-M4 fixes, non-wheat flours, and B-H5/B-M8 hosts exist in glossary
    def _ensure(lang: str, term: str, ck: str, gloss: str = "", kind: str = "direct", conf: str = "high"):
        nm = _norm(term)
        key = (lang, nm)
        rec = {
            "language": lang,
            "term": term,
            "normalized": nm,
            "canonical_key": ck,
            "type": "food_name",
            "kind": kind,
            "confidence": conf,
            "source": "v3_audit_curation",
            "license": "MIT",
            "reviewed": False,
            "review": "needs_native_review",
            "english_gloss": gloss,
        }
        if key in seen:
            cleaned[seen[key]]["canonical_key"] = ck
            if gloss:
                cleaned[seen[key]]["english_gloss"] = gloss
            if kind != "direct":
                cleaned[seen[key]]["kind"] = kind
        else:
            seen[key] = len(cleaned)
            cleaned.append(rec)

    for lang, terms in WHEAT_STAPLE_TERMS.items():
        for t in terms:
            _ensure(lang, t, "wheat", gloss="wheat product", kind="derived", conf="medium")
    for (lang, term), ck in NON_WHEAT_OVERRIDES.items():
        _ensure(lang, term, ck, gloss=f"{ck} flour", kind="direct", conf="high")
    for (lang, term), ck in C_M4_OVERRIDES.items():
        _ensure(lang, term, ck, gloss=ck.replace("_", " "), kind="direct", conf="high")
    for (lang, term), (ck, gloss_txt) in HOST_OVERRIDES.items():
        _ensure(lang, term, ck, gloss=gloss_txt, kind="direct", conf="high")
    # Ensure Arabic 'سمك القد' exists for cod
    _ensure("ar", "سمك القد", "cod", gloss="cod fish", kind="direct", conf="high")

    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["language", "term", "old_key", "new_key", "english_gloss", "reason"])
        writer.writeheader()
        writer.writerows(audit_rows)

    GLOSSARY_PATH.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "total_records": len(cleaned),
        "reclassed": reclassed,
        "cm4_fixed": cm4_fixed,
        "removed_ar_qad": removed_ar_qad,
        "audit_rows": len(audit_rows),
    }


if __name__ == "__main__":
    stats = audit_and_fix()
    print("Harmless glossary audit complete:", stats)
