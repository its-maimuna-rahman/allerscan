#!/usr/bin/env python3
"""
Check AllerScan runtime environment: Python packages, EasyOCR, Tesseract binary,
and Tesseract language packs for all 19 supported languages.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import shutil
import sys
from typing import Dict, List, Tuple

REQUIRED_IMPORTS: List[Tuple[str, str]] = [
    ("streamlit", "streamlit"),
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("catboost", "catboost"),
    ("torch", "torch"),
    ("optuna", "optuna"),
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("joblib", "joblib"),
    ("matplotlib", "matplotlib"),
    ("requests", "requests"),
    ("easyocr", "easyocr"),
    ("cv2", "opencv-python-headless"),
    ("rapidfuzz", "rapidfuzz"),
    ("symspellpy", "symspellpy"),
    ("pytesseract", "pytesseract"),
    ("PIL", "Pillow"),
]

OPTIONAL_IMPORTS: List[Tuple[str, str, str]] = [
    ("transformers", "transformers", "optional neural translation (requirements-neural.txt)"),
    ("sentencepiece", "sentencepiece", "optional neural translation (requirements-neural.txt)"),
    ("pytest", "pytest", "tests (requirements-dev.txt)"),
    ("barcode", "python-barcode", "barcode test rendering (requirements-dev.txt)"),
    ("zxingcpp", "zxing-cpp", "enhanced barcode decoding"),
]

TESSERACT_PACKS: Dict[str, Tuple[str, str]] = {
    "en": ("eng", "English"),
    "bn": ("ben", "Bengali"),
    "hi": ("hin", "Hindi"),
    "ur": ("urd", "Urdu"),
    "ar": ("ara", "Arabic"),
    "th": ("tha", "Thai"),
    "zh-CN": ("chi_sim", "Chinese (Simplified)"),
    "zh-TW": ("chi_tra", "Chinese (Traditional)"),
    "ja": ("jpn", "Japanese"),
    "ko": ("kor", "Korean"),
    "fr": ("fra", "French"),
    "de": ("deu", "German"),
    "es": ("spa", "Spanish"),
    "it": ("ita", "Italian"),
    "pt": ("por", "Portuguese"),
    "tr": ("tur", "Turkish"),
    "ru": ("rus", "Russian"),
    "id": ("ind", "Indonesian"),
    "ms": ("msa", "Malay"),
}


def check_environment() -> Dict[str, object]:
    """Run environment checks and return structured status."""
    pkg_rows = []
    missing_required = []
    for mod, dist in REQUIRED_IMPORTS:
        try:
            importlib.import_module(mod)
            try:
                ver = importlib.metadata.version(dist)
            except Exception:
                ver = "installed"
            pkg_rows.append((dist, "OK", ver))
        except Exception as exc:
            pkg_rows.append((dist, "MISSING", str(exc)))
            missing_required.append(dist)

    opt_rows = []
    for mod, dist, purpose in OPTIONAL_IMPORTS:
        try:
            importlib.import_module(mod)
            try:
                ver = importlib.metadata.version(dist)
            except Exception:
                ver = "installed"
            opt_rows.append((dist, "OK", f"{ver} ({purpose})"))
        except Exception:
            opt_rows.append((dist, "ABSENT", purpose))

    tess_bin = shutil.which("tesseract")
    installed_langs: set[str] = set()
    if tess_bin:
        try:
            import pytesseract
            installed_langs = set(pytesseract.get_languages())
        except Exception:
            installed_langs = set()

    tess_rows = []
    for lang_code, (pack, name) in TESSERACT_PACKS.items():
        status = "OK" if pack in installed_langs else "MISSING"
        tess_rows.append((lang_code, pack, name, status))

    return {
        "python": sys.version.split()[0],
        "required": pkg_rows,
        "missing_required": missing_required,
        "optional": opt_rows,
        "tesseract_binary": tess_bin,
        "tesseract_packs": tess_rows,
    }


def main() -> int:
    res = check_environment()
    print(f"AllerScan Environment Check (Python {res['python']})")
    print("=" * 72)
    print(f"{'Package':<26} {'Status':<10} {'Version / Detail'}")
    print("-" * 72)
    for dist, status, detail in res["required"]:
        print(f"{dist:<26} {status:<10} {detail}")
    print("-" * 72)
    print("Optional packages:")
    for dist, status, detail in res["optional"]:
        print(f"{dist:<26} {status:<10} {detail}")

    print("\nTesseract OCR:")
    print(f"  Binary: {res['tesseract_binary'] or 'MISSING (install tesseract-ocr)'}")
    print(f"  {'Lang':<8} {'Pack':<10} {'Language':<24} {'Status'}")
    print("  " + "-" * 54)
    for code, pack, name, status in res["tesseract_packs"]:
        print(f"  {code:<8} {pack:<10} {name:<24} {status}")

    missing = res["missing_required"]
    if missing:
        print(f"\nFAILED: missing required packages: {', '.join(missing)}")
        return 1
    print("\nOK: all required Python packages are installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
