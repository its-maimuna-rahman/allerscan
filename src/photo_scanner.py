"""
Photo Scanner for AllerScan  (v3)

What this module does, in order:
  1. Loads the photo (EXIF-aware), measures quality (blur / brightness / size) and warns early.
  2. Reads barcodes (EAN/UPC, checksum-validated) - an exact product lookup beats OCR of the front.
  3. Finds the page orientation (0/90/180/270) and removes small skew, using OCR readability
     (allergen/ingredient vocabulary hits), not "number of boxes".
  4. Measures the real text height and re-scales the image so small print is read at a size the
     OCR engine handles well ("adaptive zoom"). Runs one or more OCR engines/variants.
  5. Rebuilds reading order (multi-column aware), conservatively heals OCR typos, extracts the
     ingredient list WITHOUT dropping allergen warnings.
  6. Cross-checks every engine/variant and returns "uncertain" allergens (seen by one reading but not
     in the chosen text) so a false negative is never silent.
  7. Front-of-pack: searches Open Food Facts and only accepts a product whose name/brand really
     matches the text that was read.

Public entry points used by app.py:
  scan_photo(image_input, mode="auto", search_fn=None, engine=None) -> dict
  merge_scan_results(list_of_scan_dicts) -> dict
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
from rapidfuzz import fuzz, process
from collections import OrderedDict

import allergen_kb as kb
from nlp_parser import HIDDEN_KB, parse_label
import spelling_corrector

try:
    from .multilingual_parser import (
        SCRIPT_RANGES,
        detect_language,
        detect_script,
        get_glossary_matcher,
        normalize_multilingual_text,
    )
    from .multilingual_fusion import (
        MultilingualAnalysisResult,
        VerificationState,
        analyze_multilingual_label,
    )
except ImportError:
    from multilingual_parser import (
        SCRIPT_RANGES,
        detect_language,
        detect_script,
        get_glossary_matcher,
        normalize_multilingual_text,
    )
    from multilingual_fusion import (
        MultilingualAnalysisResult,
        VerificationState,
        analyze_multilingual_label,
    )

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).parent

# -----------------------------------------------------------------------------
# Tunable settings (the benchmark script can override these with environment variables)
# -----------------------------------------------------------------------------
CONFIG: Dict[str, Any] = {
    # "easyocr", "tesseract" or "both" (both = two independent readings, allergens are unioned)
    "engine": os.environ.get("ALLERSCAN_OCR_ENGINE", "both").lower(),
    # "auto": plain RGB first, add a contrast-enhanced reading only when the first one is weak
    # "rgb" / "clahe": force one variant (used by the benchmark sweep)
    "variant_mode": os.environ.get("ALLERSCAN_VARIANT", "auto").lower(),
    "pass1_long_side": 1920,        # first (fast) look at the photo
    "max_input_long_side": 4096,    # never keep more than this from the original photo
    "max_pass2_long_side": 3200,    # upper limit of the zoomed second look
    "max_total_upscale": 3.0,       # never enlarge the original photo more than this
    "target_box_height": int(os.environ.get("ALLERSCAN_TARGET_H", "32")),  # px height of a text line box
    "min_box_conf": 0.20,           # drop OCR boxes below this confidence
    "low_conf_word": 0.45,          # words below this are listed as "please verify"
    "skew_min_deg": 0.7,            # smaller skew is ignored
    "skew_search_deg": 12.0,        # search range +/- degrees
    "skew_min_gain": 1.15,          # profile-variance gain needed to accept a skew correction
    "easyocr": {                    # passed to EasyOCR readtext (names are EasyOCR's own)
        "text_threshold": 0.5, "low_text": 0.3, "link_threshold": 0.35, "add_margin": 0.15,
        "contrast_ths": 0.1, "adjust_contrast": 0.5, "min_size": 10,
    },
    "tesseract_psm": int(os.environ.get("ALLERSCAN_TESS_PSM", "11")),
    "match_min_score": 60,          # front-of-pack: min match score (0-100) to accept an Open Food Facts hit
    "auto_load_min_score": 90,      # front-of-pack: only auto-load when score >= 90 & token overlap (A-M15)
    "reader_cache_size": 5,         # LRU EasyOCR reader cache size (A-L7)
}


class MissingTesseractPackError(RuntimeError):
    """Raised when a required Tesseract language pack is not installed (11.1)."""
    def __init__(self, tess_code: str, lang: str):
        self.tess_code = tess_code
        self.lang = lang
        super().__init__(
            f"Tesseract language pack `{tess_code}` is not installed. Install it or use EasyOCR."
        )


def normalize_scan_mode(mode: Optional[str]) -> str:
    """Normalize scan mode names consistently across all return paths (A-L7, B-L10)."""
    m = (mode or "unknown").strip().lower()
    if m in ("ingredient", "ingredient_list"):
        return "ingredient_list"
    if m in ("product_front", "front", "barcode"):
        return "product_front"
    if m == "merged":
        return "merged"
    if m == "auto":
        return "unknown"
    return m or "unknown"


@dataclass
class ScanResult:
    """Unified photo scan result schema covering every field read by app.py (B-L10)."""
    success: bool = False
    error: str = ""
    mode: str = "unknown"
    quality: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    barcodes: List[str] = field(default_factory=list)
    rotation_applied: int = 0
    skew_applied: float = 0.0
    pipeline_notes: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)
    engine_candidates: List[Dict[str, Any]] = field(default_factory=list)
    matched_products: List[Dict[str, Any]] = field(default_factory=list)
    product_candidates: List[str] = field(default_factory=list)
    uncertain_allergens: List[str] = field(default_factory=list)
    readings: List[Dict[str, Any]] = field(default_factory=list)
    per_photo: List[Dict[str, Any]] = field(default_factory=list)
    uncertain_trace_text: str = ""
    low_confidence_words: List[str] = field(default_factory=list)
    corrections: List[Dict[str, str]] = field(default_factory=list)
    raw_text: str = ""
    raw_text_unhealed: str = ""
    cleaned_text: str = ""
    ingredients_text: str = ""
    boxes: List[Any] = field(default_factory=list)
    boxes_count: int = 0
    ocr_confidence: float = 0.0
    readability_score: float = 0.0
    multilingual: Optional[Dict[str, Any]] = None
    selected_language: Optional[str] = None
    detected_language: str = "unknown"
    language_confidence: float = 0.0
    recognition_score: float = 0.0
    verification_state: str = VerificationState.COULD_NOT_VERIFY.value
    state_reason: str = ""
    safe_verdict_allowed: bool = False
    translated_text: str = ""
    translation_engine: str = "None"
    fused_allergens: Dict[str, Any] = field(default_factory=dict)
    scan_seconds: float = 0.0
    match_source: str = ""
    best_query: str = ""
    auto_load_product: bool = False
    allergen_provenance: Dict[str, List[str]] = field(default_factory=dict)
    debug_image: Optional[str] = None
    english_translated_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["mode"] = normalize_scan_mode(d.get("mode"))
        return d


def make_scan_result(**kwargs) -> Dict[str, Any]:
    """Build a complete ScanResult dict with safe defaults for every key (B-L10)."""
    base = ScanResult().to_dict()
    for k, v in kwargs.items():
        base[k] = v
    base["mode"] = normalize_scan_mode(base.get("mode"))
    return base

# -----------------------------------------------------------------------------
# Vocabulary
# -----------------------------------------------------------------------------
COMMON_FOODS = {
    "wheat", "flour", "semolina", "durum", "starch", "cornstarch", "tapioca",
    "potato", "rice", "oat", "oats", "barley", "rye", "gluten", "malt", "bran",
    "buckwheat", "quinoa", "millet", "spelt", "sorghum",
    "sugar", "cane", "beet", "glucose", "fructose", "dextrose", "sucrose",
    "maltose", "lactose", "corn", "syrup", "molasses", "honey", "caramel",
    "invert", "sorbitol", "xylitol", "maltitol", "sucralose", "aspartame", "isomalt",
    "oil", "palm", "sunflower", "canola", "rapeseed", "olive", "coconut",
    "soybean", "cottonseed", "safflower", "peanut", "sesame", "butter",
    "margarine", "shortening", "cocoa", "lard", "tallow", "fat", "fats", "lipids", "shea",
    "milk", "skimmed", "whole", "cream", "whey", "casein", "caseinate",
    "cheese", "cheddar", "yogurt", "curd", "buttermilk", "ghee", "dairy",
    "egg", "eggs", "yolk", "albumen", "ovalbumin",
    "hazelnut", "hazelnuts", "almond", "almonds", "cashew", "cashews",
    "walnut", "walnuts", "pecan", "pecans", "pistachio", "pistachios",
    "macadamia", "peanuts", "chia", "flax", "flaxseed",
    "pumpkin", "poppy", "seeds", "seed",
    "soy", "soya", "soybeans", "lecithin", "pea", "peas", "lentil", "lentils",
    "chickpea", "chickpeas", "bean", "beans", "tomato", "onion", "garlic",
    "carrot", "celery", "mustard",
    "fish", "salmon", "tuna", "cod", "anchovy", "pollock", "crustacean",
    "crustaceans", "shrimp", "prawn", "crab", "lobster", "mollusc", "molluscs", "squid", "oyster",
    "vanilla", "vanillin", "yeast", "extract", "natural", "artificial",
    "flavor", "flavour", "flavors", "flavours", "flavoring", "flavouring",
    "spice", "spices", "preservative", "preservatives", "emulsifier", "emulsifiers",
    "protein", "fiber", "powder", "water", "salt", "sea",
    "citric", "acid", "potassium", "sorbate", "sodium", "bicarbonate",
    "carbonate", "concentrate", "raising", "agent", "agents", "pectin",
    "gelatin", "carrageenan", "xanthan", "gum", "guar", "dextrin",
    "maltodextrin", "chloride", "phosphate", "sulfite", "sulfites",
    "antioxidant", "ascorbic", "tocopherol", "tocopherols",
}

STRUCTURAL_VOCAB = {
    "ingredients", "ingredient", "contains", "contain", "may", "might", "could",
    "traces", "trace", "produced", "processed", "made", "manufactured", "facility",
    "equipment", "factory", "line", "allergen", "allergens", "advice", "warning",
    "information", "and", "or", "of", "with", "in", "from", "free", "also", "handles",
}

# Ordinary words that appear on packs. They must NEVER be "healed" into something else.
ENGLISH_COMMON = {
    "clean", "cool", "dry", "place", "keep", "store", "best", "before", "date",
    "see", "pack", "batch", "lot", "number", "fresh", "box", "lid", "cap",
    "bottom", "side", "top", "directions", "use", "serving", "size", "daily",
    "value", "energy", "net", "weight", "grams", "quality", "product", "recycle",
    "call", "visit", "website", "great", "crispy", "crunchy", "sweet", "rich",
    "pure", "choice", "premium", "classic", "original", "recipe", "roasted",
    "toasted", "dried", "organic", "solid", "solids", "mass", "paste", "pieces",
    "dark", "white", "light", "colour", "color", "colours", "colors", "clove",
}
LABEL_SAFE_WORDS = {
    "acidity", "regulator", "regulators", "stabiliser", "stabilisers", "stabilizer", "stabilizers",
    "thickener", "thickeners", "ginger", "barely", "pearl", "pearls", "cumin", "turmeric", "paprika",
    "coriander", "cinnamon", "pepper", "peppers", "chilli", "chili", "vinegar", "maize", "seasoning",
    "seasonings", "sweetener", "sweeteners", "colouring", "colourings", "coloring", "colorings",
    "flavourings", "vitamin", "vitamins", "riboflavin", "thiamin", "thiamine", "niacin", "folic",
    "iron", "calcium", "zinc", "magnesium", "ferment", "cultures", "culture", "enzymes", "enzyme",
    "rennet", "glaze", "glazing", "filling", "fillings", "crumb", "crumbs", "topping", "sauce",
    "sauces", "stock", "broth", "puree", "pulp", "juice", "juices", "peel", "zest", "mint", "basil",
    "oregano", "thyme", "rosemary", "sage", "essence", "aroma", "aromas", "wafer", "wafers",
    "biscuit", "biscuits", "cookie", "cookies", "cake", "cakes", "bread", "breadcrumbs", "pasta",
    "noodles", "vermicelli", "chocolate", "nutmeg", "mace", "cloves", "anise", "saffron", "tamarind",
    "jaggery", "raisin", "raisins", "sultana", "sultanas", "currant", "currants", "lemon", "lime",
    "orange", "wholegrain", "wholemeal", "sugars", "salts", "starches", "stabilised", "modified",
    "hydrolysed", "hydrolyzed", "vegetable", "vegetables", "fruit", "fruits", "bulking", "gelling",
    "raising", "glucose", "tartrate", "tartaric", "lactic", "malic", "acetic", "benzoate", "nitrite",
    "nitrate", "sulphite", "sulphites", "sulphur", "dioxide", "annatto", "carotene", "curcumin",
    "cochineal", "lycopene", "riboflavins", "polysorbate", "lecithins", "mono", "diglycerides",
    "monoglyceride", "monoglycerides", "diglyceride", "distilled",
    "glycerides", "glycerol", "cellulose", "silicon", "silicone", "talc", "beeswax", "wax", "shellac",
    "tapioca", "arrowroot", "cornflour", "cornmeal", "oatmeal", "wheatgerm", "germ", "husk", "husks",
    "flakes", "puffs", "granules", "crystals", "inulin", "chicory", "stevia", "steviol", "glycosides",
    "erythritol", "maltitol", "mannitol", "sorbitol", "acesulfame", "saccharin", "cyclamate",
    "fortified", "enriched", "bleached", "unbleached", "pasteurised", "pasteurized", "homogenised",
    "concentrated", "reconstituted", "dehydrated", "powdered", "ground", "crushed", "minced", "diced",
    "sliced", "smoked", "cured", "salted", "unsalted", "sweetened", "unsweetened", "flavoured",
    "flavored", "seasoned", "marinade", "dressing", "mayonnaise", "ketchup", "relish", "pickle",
    "pickled", "gherkin", "capers", "olives", "berries", "berry", "cherries", "grapes", "dates",
}

STEM_EXPANSIONS = {
    "mk": "milk", "mlk": "milk", "mik": "milk",
    "wey": "whey", "wney": "whey",
    "flou": "flour", "fiout": "flour", "flout": "flour",
    "pwder": "powder", "powdr": "powder", "poider": "powder",
    "lecitin": "lecithin", "lecithn": "lecithin", "lecith": "lecithin",
    "coco": "cocoa", "cacoa": "cocoa", "cacao": "cocoa",
    "buttel": "butter", "buttr": "butter",
    "hazel": "hazelnut", "hazelnu": "hazelnut",
    "eanut": "peanut", "peanu": "peanut",
    "almon": "almond", "lmond": "almond", "lmonds": "almonds",
    "cashe": "cashew", "walnu": "walnut", "pistach": "pistachio",
    "sesam": "sesame", "mustar": "mustard", "celer": "celery",
    "crustac": "crustacean", "mollus": "mollusc", "sy": "soy",
}

# first letters OCR commonly swaps; used to allow a fuzzy match when the first letter is damaged
CONFUSABLE_FIRST = {"m": "n", "n": "m", "c": "eo", "e": "c", "o": "c", "l": "i", "i": "l",
                    "b": "h", "h": "b", "u": "v", "v": "uw", "w": "v"}


def _load_allergen_vocab() -> Tuple[set, list, set, set, set]:
    """phrases, sorted tokens, single-word allergen words, full token vocab, fuzzy targets."""
    phrases: set = set()
    tokens: set = set()
    singles: set = set()
    targets: set = set()
    mapping_path = BASE_DIR / "name_mapping.json"
    if mapping_path.exists():
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for canonical, syns in data.items():
                for term in [canonical, *syns]:
                    clean = term.replace("_", " ").lower()
                    phrases.add(clean)
                    parts = clean.split()
                    tokens.update(parts)
                    if len(parts) == 1:
                        singles.add(clean)
                        if len(clean) >= 5 and clean.isalpha():
                            targets.add(clean)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error loading name_mapping.json: %s", exc)
    for key in HIDDEN_KB:                           # lecithin, surimi, tahini, marzipan ...
        if "_" not in key and len(key) >= 5:
            targets.add(key)
            tokens.add(key)
    for food in COMMON_FOODS:
        tokens.add(food)
        phrases.add(food)
        singles.add(food)
    tokens |= STRUCTURAL_VOCAB
    full = set(tokens) | ENGLISH_COMMON | LABEL_SAFE_WORDS
    return phrases, sorted(tokens), singles, full, targets


ALLERGEN_PHRASES, ALLERGEN_TOKENS, SINGLE_ALLERGENS, FULL_TOKEN_VOCAB, ALLERGEN_TARGETS = _load_allergen_vocab()
_TARGETS_BY_INITIAL: Dict[str, List[str]] = {}
for _t in sorted(ALLERGEN_TARGETS):
    _TARGETS_BY_INITIAL.setdefault(_t[0], []).append(_t)
# vocabulary used to judge whether a reading looks like a real label (3+ letters only)
READABLE_VOCAB = {w for w in (FULL_TOKEN_VOCAB | ALLERGEN_TARGETS) if len(w) >= 3}
GENERIC_FOOD_WORDS = {"natural", "water", "salt", "sea", "whole", "fiber", "protein", "original",
                      "powder", "extract", "seed", "seeds", "oil", "fat", "fats", "acid", "agent",
                      "agents", "flavor", "flavour", "flavors", "flavours", "spice", "spices", "free",
                      "line", "made", "may", "sugar", "palm", "cane", "dry", "pure", "rich"}


# -----------------------------------------------------------------------------
# OCR box
# -----------------------------------------------------------------------------
class OCRBox:
    def __init__(self, bbox: list, text: str, conf: float):
        self.raw_bbox = bbox
        self.text = str(text).strip()
        self.conf = float(conf)
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        self.x_min, self.x_max = float(min(xs)), float(max(xs))
        self.y_min, self.y_max = float(min(ys)), float(max(ys))
        self.w = max(1.0, self.x_max - self.x_min)
        self.h = max(1.0, self.y_max - self.y_min)
        self.cx = (self.x_min + self.x_max) / 2.0
        self.cy = (self.y_min + self.y_max) / 2.0
        self.area = self.w * self.h
        dx = bbox[1][0] - bbox[0][0]
        dy = bbox[1][1] - bbox[0][1]
        self.angle = math.atan2(dy, dx) if abs(dx) > 1e-3 else 0.0
        self.p = self.cy
        self.s = self.cx

    def __repr__(self) -> str:
        return f"OCRBox('{self.text}', conf={self.conf:.2f}, y=[{self.y_min:.0f}-{self.y_max:.0f}])"


def _rect_box(x0: float, y0: float, x1: float, y1: float, text: str, conf: float) -> OCRBox:
    return OCRBox([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text, conf)


# -----------------------------------------------------------------------------
# Image loading, quality, geometry helpers
# -----------------------------------------------------------------------------
def load_pil(image_input: Any) -> Image.Image:
    """PIL / bytes / file-like (Streamlit UploadedFile) / numpy -> upright RGB PIL image (B-L11)."""
    try:
        if isinstance(image_input, Image.Image):
            pil = image_input
        elif isinstance(image_input, (bytes, bytearray)):
            if not image_input:
                raise ValueError("Empty image bytes.")
            pil = Image.open(io.BytesIO(bytes(image_input)))
            pil.load()
        elif hasattr(image_input, "getvalue"):                       # Streamlit UploadedFile
            raw_b = image_input.getvalue()
            if not raw_b:
                raise ValueError("Empty uploaded file.")
            pil = Image.open(io.BytesIO(raw_b))
            pil.load()
        elif hasattr(image_input, "read"):
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            raw_b = image_input.read()
            if not raw_b:
                raise ValueError("Empty image stream.")
            pil = Image.open(io.BytesIO(raw_b))
            pil.load()
        elif isinstance(image_input, np.ndarray):
            arr = image_input
            if arr.size == 0 or arr.ndim < 2 or min(arr.shape[:2]) == 0:
                raise ValueError("Empty 0x0 numpy image.")
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            pil = Image.fromarray(arr)
        elif isinstance(image_input, (str, Path)):
            pil = Image.open(str(image_input))
            pil.load()
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
    except Exception as exc:
        raise ValueError(f"This file is not a readable image ({exc}).") from exc

    if pil.width <= 0 or pil.height <= 0:
        raise ValueError("This file is not a readable image (0x0 dimensions).")
    try:
        pil = ImageOps.exif_transpose(pil)
    except Exception:  # noqa: BLE001
        pass
    if pil.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", pil.size, (255, 255, 255))
        rgba = pil.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        pil = bg
    elif pil.mode != "RGB":
        pil = pil.convert("RGB")
    long_side = max(pil.size)
    cap = CONFIG["max_input_long_side"]
    if long_side > cap:
        k = cap / long_side
        pil = pil.resize((max(1, int(pil.width * k)), max(1, int(pil.height * k))), Image.Resampling.LANCZOS)
    return pil


def _glare_blob_fraction(rgb: np.ndarray) -> float:
    """
    Measure the largest localized specular bright blob (gray >= 250) on a downscaled copy (B-L12).
    A uniformly white background (bright fraction > 0.65) is white packaging paper, NOT glare.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h, w = gray.shape[:2]
    k = min(1.0, 400.0 / max(1, max(h, w)))
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1.0 else gray
    bright = (small >= 250).astype(np.uint8)
    total_bright = float(bright.mean())
    if total_bright > 0.65 or total_bright < 0.02:
        return 0.0
    # Find largest connected bright region (excluding full-frame white margins)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if num_labels <= 1:
        return 0.0
    total_px = float(small.shape[0] * small.shape[1])
    max_blob = max(float(stats[i, cv2.CC_STAT_AREA]) / total_px for i in range(1, num_labels))
    return max_blob if 0.02 <= max_blob <= 0.60 else 0.0


def assess_quality(rgb: np.ndarray) -> Dict[str, Any]:
    """Cheap checks that explain most 'the scanner does not work' cases. Returns metrics + warnings (B-L12)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    k = 1000.0 / max(h, w)
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
    blur_var = float(cv2.Laplacian(small, cv2.CV_64F).var())      # measured at <=1000 px so it is comparable
    mean = float(gray.mean())
    contrast = float(gray.std())
    clipped_hi = float((gray >= 250).mean())
    glare_blob = _glare_blob_fraction(rgb)
    warnings: List[str] = []
    if max(h, w) < 900:
        warnings.append("The photo is low resolution. Small print will not be readable; move closer or use the phone's camera.")
    if blur_var < 40:
        warnings.append("The photo looks blurry. Hold the phone steady, tap to focus on the text, and retake.")
    if mean < 60:
        warnings.append("The photo is very dark. Add light (no flash glare) and retake.")
    # B-L12: Only flag glare when there is a localized bright blob (2%-60% of frame), never uniform white packaging!
    if 0.02 <= glare_blob <= 0.60:
        warnings.append("Large bright/glare areas detected. Tilt the pack a little to avoid reflections.")
    if contrast < 28:
        warnings.append("Very low contrast. Try better lighting or a flatter angle.")
    return {
        "width": w, "height": h, "blur_var": round(blur_var, 1), "brightness": round(mean, 1),
        "contrast": round(contrast, 1), "glare_fraction": round(clipped_hi, 3),
        "glare_blob_fraction": round(glare_blob, 3), "warnings": warnings,
    }


def _resize_to_long(img: np.ndarray, long_side: int) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    k = float(long_side) / max(h, w)
    if abs(k - 1.0) < 0.02:
        return img, 1.0
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=k, fy=k, interpolation=interp), k


def rotate_right_angle(img: np.ndarray, deg: int) -> np.ndarray:
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def rotate_bound(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate by angle_deg (OpenCV convention: positive = counter-clockwise) without cropping corners."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2.0 - w / 2.0
    m[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _text_mask(gray: np.ndarray) -> np.ndarray:
    """Foreground = text pixels (the minority polarity), 0/1 uint8."""
    block = max(15, (min(gray.shape[:2]) // 40) | 1)
    dark = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 12)
    light = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, -12)
    return dark if dark.mean() <= light.mean() else light


def estimate_skew_deg(gray: np.ndarray) -> Tuple[float, float]:
    """
    Projection-profile skew search. Returns (correction_deg, gain).
    Apply with rotate_bound(img, correction_deg). gain = score(best)/score(0 deg).
    """
    small, _ = _resize_to_long(gray, 900)
    mask = _text_mask(small).astype(np.float32)
    h, w = mask.shape

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        rot = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        prof = rot.sum(axis=1)
        return float(np.var(prof))

    span = CONFIG["skew_search_deg"]
    coarse = np.arange(-span, span + 0.01, 0.5)
    scores = [score(a) for a in coarse]
    best = float(coarse[int(np.argmax(scores))])
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    fscores = [score(a) for a in fine]
    best = float(fine[int(np.argmax(fscores))])
    base = score(0.0)
    gain = (max(fscores) / base) if base > 0 else 1.0
    return best, gain


def clahe_gray(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)


def binarize_for_tesseract(rgb: np.ndarray) -> np.ndarray:
    gray = clahe_gray(rgb)
    block = max(25, (min(gray.shape[:2]) // 25) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 15)


# -----------------------------------------------------------------------------
# OCR engines
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# OCR engines & Multilingual Reader Management
# -----------------------------------------------------------------------------
SCRIPT_GROUPS: Dict[str, List[str]] = {
    "en": ["en"],
    "bn": ["bn", "en"],
    "hi": ["hi", "en"],
    "ur": ["ur", "en"],
    "ar": ["ar", "en"],
    "th": ["th", "en"],
    "zh-CN": ["ch_sim", "en"],
    "zh": ["ch_sim", "en"],
    "zh-TW": ["ch_tra", "en"],
    "ja": ["ja", "en"],
    "ko": ["ko", "en"],
    "fr": ["fr", "en"],
    "de": ["de", "en"],
    "es": ["es", "en"],
    "it": ["it", "en"],
    "pt": ["pt", "en"],
    "tr": ["tr", "en"],
    "ru": ["ru", "en"],
    "id": ["id", "en"],
    "ms": ["ms", "en"],
}

TESSERACT_LANG_MAP: Dict[str, str] = {
    "en": "eng",
    "bn": "ben",
    "hi": "hin",
    "ur": "urd",
    "ar": "ara",
    "th": "tha",
    "zh-CN": "chi_sim",
    "zh-TW": "chi_tra",
    "ja": "jpn",
    "ko": "kor",
    "fr": "fra",
    "de": "deu",
    "es": "spa",
    "it": "ita",
    "pt": "por",
    "tr": "tur",
    "ru": "rus",
    "id": "ind",
    "ms": "msa",
}


class MultilingualReaderManager:
    """
    LRU cache for EasyOCR readers across script groups (A-L7).
    Default size comes from CONFIG['reader_cache_size'] (5) and tracks hits/misses.
    """
    def __init__(self, max_readers: Optional[int] = None):
        self.max_readers = int(max_readers if max_readers is not None else CONFIG.get("reader_cache_size", 5))
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._gpu_available: Optional[bool] = None
        self.hits: int = 0
        self.misses: int = 0

    def _has_gpu(self) -> bool:
        if self._gpu_available is None:
            try:
                import torch
                self._gpu_available = bool(torch.cuda.is_available())
            except Exception:
                self._gpu_available = False
        return self._gpu_available

    def get_reader(self, lang: str = "en") -> Any:
        import easyocr
        norm_lang = lang if lang in SCRIPT_GROUPS else "en"
        key = norm_lang
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]

        self.misses += 1
        if len(self._cache) >= self.max_readers:
            evicted_lang, _ = self._cache.popitem(last=False)
            logger.info("Evicted EasyOCR reader '%s' from LRU cache", evicted_lang)

        lang_list = SCRIPT_GROUPS.get(norm_lang, ["en"])
        use_gpu = self._has_gpu()
        logger.info("Initializing EasyOCR reader for language '%s' (langs=%s, gpu=%s)...", norm_lang, lang_list, use_gpu)
        try:
            reader = easyocr.Reader(lang_list, gpu=use_gpu, verbose=False)
        except Exception as exc:
            logger.warning("Failed to initialize EasyOCR reader for %s: %s. Falling back to English.", lang_list, exc)
            if "en" in self._cache:
                return self._cache["en"]
            reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
            key = "en"

        self._cache[key] = reader
        return reader


_READER_MANAGER: Optional[MultilingualReaderManager] = None


def get_reader_manager() -> MultilingualReaderManager:
    global _READER_MANAGER
    if _READER_MANAGER is None:
        _READER_MANAGER = MultilingualReaderManager(max_readers=CONFIG.get("reader_cache_size", 5))
    return _READER_MANAGER


def get_ocr_reader(lang: str = "en"):
    """Singleton EasyOCR reader access through LRU cache."""
    return get_reader_manager().get_reader(lang=lang)


class EasyOCREngine:
    name = "easyocr"

    def __init__(self, lang: str = "en"):
        self.lang = lang

    def variants(self, rgb: np.ndarray, mode: str) -> List[Tuple[str, np.ndarray]]:
        out: List[Tuple[str, np.ndarray]] = []
        if mode in ("auto", "rgb"):
            out.append(("rgb", rgb))
        if mode in ("auto", "clahe"):
            out.append(("clahe", clahe_gray(rgb)))
        return out

    def read(self, img: np.ndarray) -> List[OCRBox]:
        reader = get_ocr_reader(self.lang)
        h, w = img.shape[:2]
        opts = dict(CONFIG.get("easyocr", {}))
        opts["paragraph"] = False
        opts["mag_ratio"] = 1.0
        opts["canvas_size"] = int(max(h, w))
        results = reader.readtext(img, **opts)
        boxes = []
        for bbox, text, conf in results:
            t = str(text).strip()
            if t and conf >= CONFIG["min_box_conf"]:
                boxes.append(OCRBox([[float(x), float(y)] for x, y in bbox], t, conf))
        return boxes


class TesseractEngine:
    name = "tesseract"

    def __init__(self, lang: str = "en"):
        self.lang = lang

    def variants(self, rgb: np.ndarray, mode: str) -> List[Tuple[str, np.ndarray]]:
        out: List[Tuple[str, np.ndarray]] = []
        if mode in ("auto", "rgb"):
            out.append(("gray", cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
        if mode in ("auto", "clahe"):
            out.append(("binary", binarize_for_tesseract(rgb)))
        return out

    def read(self, img: np.ndarray) -> List[OCRBox]:
        import pytesseract
        lang_key = "en" if self.lang in (None, "", "auto") else self.lang
        tess_code = TESSERACT_LANG_MAP.get(lang_key)
        if not tess_code:
            raise MissingTesseractPackError(str(lang_key), str(lang_key))
        try:
            available = set(pytesseract.get_languages())
        except Exception:
            available = set()
        # 11.1: NEVER silently substitute 'eng' when the requested Tesseract pack is missing!
        if tess_code not in available:
            raise MissingTesseractPackError(tess_code, lang_key)

        data = pytesseract.image_to_data(
            img, lang=tess_code, config=f"--oem 1 --psm {CONFIG['tesseract_psm']}",
            output_type=pytesseract.Output.DICT)
        boxes = []
        for i, txt in enumerate(data["text"]):
            t = str(txt).strip()
            try:
                conf = float(data["conf"][i]) / 100.0
            except (TypeError, ValueError):
                continue
            if not t or conf < 0 or conf < CONFIG["min_box_conf"]:
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            boxes.append(_rect_box(x, y, x + w, y + h, t, conf))
        return boxes


def make_engines(engine: Optional[str] = None, lang: str = "en") -> List[Any]:
    choice = (engine or CONFIG["engine"]).lower()
    engines: List[Any] = []
    if choice in ("easyocr", "both"):
        try:
            import easyocr  # noqa: F401
            engines.append(EasyOCREngine(lang=lang))
        except Exception as exc:  # noqa: BLE001
            logger.warning("EasyOCR not available: %s", exc)
    if choice in ("tesseract", "both") or (choice == "easyocr" and not engines):
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            engines.append(TesseractEngine(lang=lang))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tesseract not available: %s", exc)
    if not engines and choice == "tesseract":
        try:
            import easyocr  # noqa: F401
            engines.append(EasyOCREngine(lang=lang))
        except Exception as exc:  # noqa: BLE001
            logger.warning("EasyOCR not available: %s", exc)
    if not engines:
        raise RuntimeError("No OCR engine available. Install EasyOCR (pip install easyocr) and/or "
                           "Tesseract (sudo apt install tesseract-ocr; pip install pytesseract).")
    return engines


# -----------------------------------------------------------------------------
# Readability score (Step 4.3: script-aware)
# -----------------------------------------------------------------------------
def _clean_word(w: str) -> str:
    return re.sub(r"[^a-z]", "", _strip_accents(w.lower()))


def readability(boxes: List[OCRBox], expected_lang: Optional[str] = None) -> Dict[str, float]:
    """
    Step 4.3: Script-aware readability score.
    Works for any script:
      - mean recognition confidence
      - share of recognised characters belonging to dominant script
      - number of glossary hits (Route A glossary)
      - share of text lines looking like real food words
      - preserves identical English behavior when text is Latin/English.
    """
    if not boxes:
        return {"score": 0.0, "vocab_words": 0, "mean_conf": 0.0, "n": 0}

    combined_text = " ".join(b.text for b in boxes)
    script = detect_script(combined_text)
    mean_conf = sum(b.conf for b in boxes) / len(boxes)

    # 1. English / Latin evaluation (exact legacy logic preserved)
    vocab_score, vocab_words, plausible = 0.0, 0, 0.0
    for b in boxes:
        for raw in b.text.split():
            w = _clean_word(raw)
            if len(w) < 3:
                continue
            if w in READABLE_VOCAB or (w.endswith("s") and w[:-1] in READABLE_VOCAB):
                vocab_score += b.conf * len(w)
                vocab_words += 1
            elif len(w) >= 4 and w.isalpha():
                plausible += b.conf * len(w)

    legacy_score = vocab_score + 0.15 * plausible

    # If purely Latin script and has English tokens, return legacy score
    if script == "latin" and vocab_words >= 1:
        return {
            "score": legacy_score,
            "vocab_words": vocab_words,
            "mean_conf": mean_conf,
            "n": len(boxes),
            "script": script,
        }

    # 2. Multilingual Script-Aware Evaluation
    script_pat = SCRIPT_RANGES.get(script)
    if script_pat:
        matched_chars = len(script_pat.findall(combined_text))
        total_letters = max(1, sum(c.isalpha() for c in combined_text))
        script_share = matched_chars / total_letters
    else:
        script_share = 0.5

    glossary_hits = 0
    try:
        matcher = get_glossary_matcher()
        hits, _ = matcher.match_full_text(
            combined_text,
            lang=expected_lang if expected_lang and expected_lang != "auto" else None
        )
        glossary_hits = len(hits)
    except Exception:
        glossary_hits = 0

    foreign_tokens = 0
    for b in boxes:
        if script_pat and script_pat.search(b.text):
            foreign_tokens += 1
            vocab_score += b.conf * 5.0

    total_vocab_words = vocab_words + glossary_hits
    multilingual_score = (
        (vocab_score * 1.5)
        + (glossary_hits * 18.0)
        + (foreign_tokens * 4.0 * script_share)
        + (mean_conf * 12.0)
    )

    final_score = max(legacy_score, multilingual_score)
    return {
        "score": final_score,
        "vocab_words": total_vocab_words,
        "mean_conf": mean_conf,
        "n": len(boxes),
        "script": script,
    }


def _upright_ok(r: Dict[str, float]) -> bool:
    if r.get("script", "latin") == "latin":
        return (r["vocab_words"] >= 5 and r["score"] >= 18 and r["mean_conf"] >= 0.45) or (
            r["vocab_words"] >= 3 and r["score"] >= 24
        )
    return (r["vocab_words"] >= 2 or r["score"] >= 15) and r["mean_conf"] >= 0.35


def _median_box_height(boxes: List[OCRBox]) -> float:
    hs = [b.h for b in boxes if len(b.text) >= 3 and b.conf >= 0.3] or [b.h for b in boxes]
    return float(np.median(hs)) if hs else 0.0


# -----------------------------------------------------------------------------
# Full OCR pipeline: orientation -> skew -> adaptive zoom -> engines/variants
# -----------------------------------------------------------------------------
def _probe_script_osd(rgb: np.ndarray) -> Optional[str]:
    """Cheap Tesseract OSD script probe on downscaled image for Auto mode (11.1)."""
    try:
        import pytesseract
        small, _ = _resize_to_long(rgb, 900)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
        osd = pytesseract.image_to_osd(gray)
        m = re.search(r"Script:\s*([A-Za-z]+)", osd)
        if not m:
            return None
        scr = m.group(1).lower()
        osd_to_lang = {
            "han": "zh-CN", "hans": "zh-CN", "hant": "zh-TW", "japanese": "ja",
            "hangul": "ko", "arabic": "ar", "bengali": "bn", "devanagari": "hi",
            "thai": "th", "cyrillic": "ru", "latin": "en",
        }
        return osd_to_lang.get(scr)
    except Exception:
        return None


def _candidate_evidence_score(boxes: List[OCRBox], expected_lang: Optional[str] = None) -> float:
    """Score a candidate OCR reading by vocabulary-backed `assess_evidence` recognition score (11.1)."""
    if not boxes:
        return 0.0
    try:
        from verification_evidence import assess_evidence
    except ImportError:
        from .verification_evidence import assess_evidence
    text = " ".join(b.text for b in boxes)
    if expected_lang and expected_lang != "auto":
        ev = assess_evidence(text, expected_lang, source="photo")
        return float(ev.recognition_score)
    det_l, _ = detect_language(text)
    ev = assess_evidence(text, det_l if det_l != "unknown" else "en", source="photo")
    return float(max(ev.recognition_score, ev.best_language_score if det_l != "unknown" else 0.0))


def run_ocr_pipeline(image_input: Any, engine: Optional[str] = None, label_lang: str = "auto") -> Dict[str, Any]:
    t0 = time.time()
    timings: Dict[str, float] = {}
    pil = load_pil(image_input)
    rgb0 = np.array(pil)
    quality = assess_quality(rgb0)

    # 11.1 Auto mode: cheap OSD script probe before building engines when label_lang == "auto"
    effective_lang = label_lang
    osd_probed_lang: Optional[str] = None
    if label_lang == "auto":
        osd_probed_lang = _probe_script_osd(rgb0)
        if osd_probed_lang and osd_probed_lang != "en":
            effective_lang = osd_probed_lang

    engines = make_engines(engine, lang=effective_lang)
    primary = engines[0]
    notes: List[str] = []
    if osd_probed_lang and osd_probed_lang != "en":
        notes.append(f"Auto script probe detected candidate language '{osd_probed_lang}'")

    long0 = max(rgb0.shape[:2])
    s1 = min(CONFIG["pass1_long_side"] / long0, 2.0)
    work = cv2.resize(rgb0, None, fx=s1, fy=s1, interpolation=cv2.INTER_AREA if s1 < 1 else cv2.INTER_CUBIC) \
        if abs(s1 - 1) > 0.02 else rgb0
    if work is rgb0:
        s1 = 1.0

    def pass1(img: np.ndarray) -> List[OCRBox]:
        _name, arr = primary.variants(img, "rgb")[0]
        return primary.read(arr)

    # ---- orientation (0/90/180/270) with confidence guard (11.1)
    t = time.time()
    missing_pack_err: Optional[MissingTesseractPackError] = None
    try:
        boxes_by_angle: Dict[int, List[OCRBox]] = {0: pass1(work)}
    except MissingTesseractPackError as exc:
        # If multiple engines were requested (e.g. 'both'), drop the missing-pack engine and fall back to the other;
        # if only Tesseract was requested, propagate MissingTesseractPackError so scan_photo blocks with COULD_NOT_VERIFY!
        if len(engines) > 1:
            notes.append(str(exc))
            engines = [e for e in engines if e is not primary]
            primary = engines[0]
            boxes_by_angle = {0: pass1(work)}
        else:
            raise

    r0 = readability(boxes_by_angle[0], expected_lang=effective_lang)
    angle = 0
    if not _upright_ok(r0):
        best_score = r0["score"]
        for deg in (90, 180, 270):
            boxes_by_angle[deg] = pass1(rotate_right_angle(work, deg))
            r = readability(boxes_by_angle[deg], expected_lang=effective_lang)
            # 11.1 Orientation confidence guard: require strong margin AND real vocab/confidence
            if (
                r["score"] > best_score * 1.35
                and r["score"] >= 8.0
                and (r["vocab_words"] >= 2 or r["mean_conf"] >= 0.45)
            ):
                best_score, angle = r["score"], deg
        if angle:
            notes.append(f"Rotated {angle} degrees")
    timings["orientation_s"] = round(time.time() - t, 2)
    rgb_o = rotate_right_angle(rgb0, angle)
    work_o = rotate_right_angle(work, angle)
    boxes1 = boxes_by_angle[angle]

    # ---- skew
    t = time.time()
    skew_applied = 0.0
    try:
        skew, gain = estimate_skew_deg(cv2.cvtColor(work_o, cv2.COLOR_RGB2GRAY))
        if abs(skew) >= CONFIG["skew_min_deg"] and gain >= CONFIG["skew_min_gain"]:
            skew_applied = skew
            rgb_o = rotate_bound(rgb_o, skew)
            work_o = rotate_bound(work_o, skew)
            boxes1 = pass1(work_o)
            notes.append(f"Straightened {skew:+.1f} degrees")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Skew estimation failed: %s", exc)
    timings["skew_s"] = round(time.time() - t, 2)

    # ---- adaptive zoom: choose the scale from the measured text height
    h1 = _median_box_height(boxes1)                     # px in `work_o`
    final_img, reuse_pass1 = work_o, True
    if h1 > 0:
        h_orig = h1 / s1                                # px in the original photo
        long_o = max(rgb_o.shape[:2])
        s2 = CONFIG["target_box_height"] / max(h_orig, 1.0)
        s2 = min(s2, CONFIG["max_total_upscale"], CONFIG["max_pass2_long_side"] / long_o)
        s2 = max(s2, 0.5)
        if s2 > s1 * 1.15:
            interp = cv2.INTER_CUBIC if s2 > 1 else cv2.INTER_AREA
            final_img = cv2.resize(rgb_o, None, fx=s2, fy=s2, interpolation=interp)
            reuse_pass1 = False
            notes.append(f"Rescaled x{s2:.2f} (text lines were {h_orig:.0f}px tall)")
        if h_orig * max(s2, 1.0) < 16:
            quality["warnings"].append("Text is very small in this photo. Move closer so the ingredient list fills the frame.")

    # ---- engines x variants on the final image
    candidates: List[Dict[str, Any]] = []
    # C-L4: Compare against primary's actual pass1 variant name ('gray' for Tesseract, 'rgb' for EasyOCR)
    primary_pass1_vname = primary.variants(final_img, "rgb")[0][0]
    t = time.time()
    for eng in engines:
        best: Optional[Dict[str, Any]] = None
        for vname, arr in eng.variants(final_img, CONFIG["variant_mode"]):
            if eng is primary and vname == primary_pass1_vname and reuse_pass1 and CONFIG["variant_mode"] in ("auto", "rgb"):
                bx = boxes1
            else:
                try:
                    bx = eng.read(arr)
                except MissingTesseractPackError as exc:
                    missing_pack_err = exc
                    notes.append(str(exc))
                    break
            r = readability(bx, expected_lang=effective_lang)
            ev_sc = _candidate_evidence_score(bx, expected_lang=effective_lang)
            cand = {
                "engine": eng.name, "variant": vname, "boxes": bx,
                "readability": r, "recognition_score": ev_sc, "lang": getattr(eng, "lang", effective_lang),
            }
            if best is None or r["score"] > best["readability"]["score"]:
                best = cand
            candidates.append(cand)
            if CONFIG["variant_mode"] == "auto" and r["vocab_words"] >= 8 and r["mean_conf"] >= 0.55:
                break                                    # good enough, skip the extra variant
    timings["ocr_s"] = round(time.time() - t, 2)
    timings["total_s"] = round(time.time() - t0, 2)

    if not any(c["boxes"] for c in candidates):
        if missing_pack_err is not None:
            raise missing_pack_err
        return {"boxes": [], "image": final_img, "angle": angle, "skew": skew_applied, "quality": quality,
                "candidates": candidates, "notes": notes, "timings": timings, "rgb_original": rgb0}

    # 11.1: Prefer candidate with higher vocabulary-backed recognition_score (break ties by readability score)
    best_c = max(
        candidates,
        key=lambda c: (round(c.get("recognition_score", 0.0), 2), c["readability"]["score"]),
    )
    return {"boxes": best_c["boxes"], "image": final_img, "angle": angle, "skew": skew_applied,
            "quality": quality, "candidates": candidates, "best": best_c, "notes": notes,
            "timings": timings, "rgb_original": rgb0}


def extract_ocr_boxes(image_input: Any, engine: Optional[str] = None, label_lang: str = "auto") -> Tuple[List[OCRBox], np.ndarray, int]:
    """Backwards-compatible wrapper: (boxes, image, rotation)."""
    res = run_ocr_pipeline(image_input, engine, label_lang=label_lang)
    return res["boxes"], res["image"], res["angle"]


# -----------------------------------------------------------------------------
# Layout: multi-column detection and reading order
# -----------------------------------------------------------------------------
def split_columns(boxes: List[OCRBox], depth: int = 0) -> List[List[OCRBox]]:
    """
    Split into columns at the widest vertical gutter. The gutter threshold is based on the TEXT HEIGHT
    (not box width), so it also works when the OCR engine returns whole-line boxes.
    """
    if len(boxes) < 8 or depth >= 2:
        return [boxes]
    med_h = float(np.median([b.h for b in boxes]))
    thr = max(1.2 * med_h, 24.0)
    ordered = sorted(boxes, key=lambda b: b.x_min)
    right_edge = ordered[0].x_max
    best_gap, split_x = 0.0, None
    for i in range(1, len(ordered)):
        gap = ordered[i].x_min - right_edge
        if gap > best_gap and gap > thr and i >= 3 and (len(ordered) - i) >= 3:
            best_gap, split_x = gap, right_edge + gap / 2.0
        right_edge = max(right_edge, ordered[i].x_max)
    if split_x is None:
        return [boxes]
    left = [b for b in boxes if b.cx < split_x]
    right = [b for b in boxes if b.cx >= split_x]
    if len(left) < 3 or len(right) < 3:
        return [boxes]
    return split_columns(left, depth + 1) + split_columns(right, depth + 1)


def group_column_into_lines(boxes: List[OCRBox], is_rtl: bool = False) -> List[List[OCRBox]]:
    if not boxes:
        return []
    angles = [b.angle for b in boxes if abs(b.angle) < math.radians(45)]
    theta = float(np.median(angles)) if angles else 0.0
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    for b in boxes:
        b.p = -b.cx * sin_t + b.cy * cos_t
        b.s = b.cx * cos_t + b.cy * sin_t
    boxes_sorted = sorted(boxes, key=lambda b: b.p)
    median_h = float(np.median([b.h for b in boxes]))
    line_threshold = max(6.0, median_h * 0.48)
    lines: List[List[OCRBox]] = []
    refs: List[float] = []
    for b in boxes_sorted:
        placed = False
        for i, ref in enumerate(refs):
            if abs(b.p - ref) < line_threshold:
                lines[i].append(b)
                refs[i] = sum(item.p for item in lines[i]) / len(lines[i])
                placed = True
                break
        if not placed:
            lines.append([b])
            refs.append(b.p)
    for line in lines:
        if is_rtl:
            line.sort(key=lambda b: -b.s)
        else:
            line.sort(key=lambda b: b.s)
    order = sorted(range(len(lines)), key=lambda i: refs[i])
    return [lines[i] for i in order]


def group_boxes_into_lines(boxes: List[OCRBox], is_rtl: bool = False) -> List[List[OCRBox]]:
    all_lines: List[List[OCRBox]] = []
    for col in split_columns(boxes):
        all_lines.extend(group_column_into_lines(col, is_rtl=is_rtl))
    return all_lines


# -----------------------------------------------------------------------------
# Conservative typo healing
# -----------------------------------------------------------------------------
def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _match_case(orig: str, new: str) -> str:
    if orig.isupper() and len(orig) > 1:
        return new.upper()
    if orig[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


_DIGIT_SUBS = {"0": "o", "1": "li", "5": "s", "8": "b", "3": "e", "4": "a", "6": "g"}
_PATTERN_SUBS = [("rn", "m"), ("vv", "w"), ("cl", "d")]
_CODE_LIKE = re.compile(                                      # E322, E150d, B12, D3, 30g, 2.5%, 120kcal
    r"^E\d{3,4}[a-z]?$|^[A-Z]\d{1,2}$|^\d+(?:[.,]\d+)?(?:mg|mcg|kcal|kj|kg|ml|cl|oz|lb|g|l|%)$", re.I)
_WORD_RE = re.compile(r"[\w'\u2019\-]*[^\W\d_][\w'\u2019\-]*")


def _is_known(w: str) -> bool:
    if w in FULL_TOKEN_VOCAB or w in ALLERGEN_TARGETS or w in SINGLE_ALLERGENS:
        return True
    if w.endswith("s") and (w[:-1] in FULL_TOKEN_VOCAB or w[:-1] in ALLERGEN_TARGETS):
        return True
    if w.endswith("es") and w[:-2] in FULL_TOKEN_VOCAB:
        return True
    return False


def de_glue_stuck_words(token: str) -> str:
    """'wheatflour' -> 'wheat flour'. Only splits into two known words of 3+ letters each."""
    t = token.lower()
    if len(t) < 7 or _is_known(t) or not t.isalpha():
        return token
    for i in range(3, len(t) - 2):
        a, b = t[:i], t[i:]
        if _is_known(a) and _is_known(b) and len(a) >= 3 and len(b) >= 3:
            return f"{token[:i]} {token[i:]}"
    return token


def _fuzzy_allergen(clean: str) -> Optional[str]:
    """Return an allergen word only when the match is very close. Never maps onto structural words."""
    if len(clean) < 5 or not clean.isalpha():
        return None
    first = clean[0]
    pool: List[str] = list(_TARGETS_BY_INITIAL.get(first, []))
    for alt in CONFUSABLE_FIRST.get(first, ""):
        pool.extend(_TARGETS_BY_INITIAL.get(alt, []))
    pool = [p for p in pool if abs(len(p) - len(clean)) <= 2]
    if not pool:
        return None
    res = process.extractOne(clean, pool, scorer=fuzz.ratio)
    if not res:
        return None
    cand, score = res[0], res[1]
    return cand if score >= (88 if len(clean) <= 6 else 84) else None


def heal_word(token: str) -> str:
    """Fix one word using unified spelling corrector in scanned mode."""
    res = spelling_corrector.correct_text(token, mode="scanned")
    if res.corrections:
        return res.corrections[0].corrected
    return token


def heal_line_tokens(line_text: str, log: Optional[List[Tuple[str, str]]] = None) -> str:
    """Heal line by line using the unified spelling corrector in scanned mode."""
    s = line_text.replace("[", "(").replace("]", ")").replace(";", ",")
    s = re.sub(r"([A-Za-z])\(", r"\1 (", s)
    s = re.sub(r"\b(ingredients?|contains?|advice|allergens?)_", r"\1:", s, flags=re.I)

    res = spelling_corrector.correct_text(s, mode="scanned")
    if log is not None:
        for c in res.corrections:
            log.append((c.original, c.corrected))

    out = re.sub(r"\s{2,}", " ", res.corrected_text).strip()
    return out


def merge_multiline_text(grouped_lines: List[List[OCRBox]], heal: bool = True,
                         log: Optional[List[Tuple[str, str]]] = None,
                         script: str = "latin") -> str:
    """Join lines (optionally healed), repairing words hyphenated across line breaks."""
    raw_lines = [" ".join(box.text for box in line) for line in grouped_lines]
    if not raw_lines:
        return ""

    # Step 4.6 & 8.4: Do NOT apply English spelling healing or hyphenation fix to non-Latin scripts!
    if script != "latin":
        processed = [normalize_multilingual_text(ln) for ln in raw_lines]
        return "\n".join(x for x in processed if x)

    processed = [heal_line_tokens(ln, log) if heal else re.sub(r"\s{2,}", " ", ln).strip() for ln in raw_lines]
    merged: List[str] = []
    i = 0
    while i < len(processed):
        cur = processed[i].strip()
        if not cur:
            i += 1
            continue
        # C-L5: inner while loop joins consecutive hyphenated lines ('hazel-\nnuts, pea-\nnuts, salt')
        # and also joins known-word pairs ('wheat-\nflour' -> 'wheat flour').
        while i + 1 < len(processed):
            nxt = processed[i + 1].strip()
            if not nxt:
                i += 1
                continue
            m = re.search(r"([A-Za-z]+)[\-~]$", cur)
            if not m:
                break
            stem = m.group(1).lower()
            words = nxt.split()
            mw = re.match(r"^([A-Za-z]+)(.*)$", words[0])
            if not mw:
                break
            first_word = mw.group(1).lower()
            combined = stem + first_word
            prefix = cur[:m.start()]
            rest = " ".join(words[1:])
            if combined in FULL_TOKEN_VOCAB or combined in ALLERGEN_TARGETS or combined in SINGLE_ALLERGENS:
                joined_tok = combined + mw.group(2)
                cur = (prefix + (" " if prefix and not prefix.endswith(" ") else "")) + joined_tok + (" " + rest if rest else "")
                i += 1
            elif _is_known(stem) and _is_known(first_word):
                # Both halves are valid known words (e.g. 'wheat-\nflour' -> 'wheat flour')
                joined_tok = f"{stem} {first_word}{mw.group(2)}"
                cur = (prefix + (" " if prefix and not prefix.endswith(" ") else "")) + joined_tok + (" " + rest if rest else "")
                i += 1
            else:
                break
        merged.append(cur)
        i += 1
    return "\n".join(x for x in merged if x)


# -----------------------------------------------------------------------------
# Ingredient section extraction (never drops allergen warnings)
# -----------------------------------------------------------------------------
MULTILINGUAL_ING_HEADERS = (
    r"[il1|]?ngr[e\u00e9\u00e8a]d[il1|]{1,2}[eao]nts?|zutaten|inhaltsstoffe|ingredientes|ingredienti|"
    r"состав|ингредиенты|উপকরণ|উপাদান|উপাদানসমূহ|\u0938\u093e\u092e\u0917\u094d\u0930\u0940|अवयव|اجزاء|ترکیب|المكونات|المقادير|المحتويات|"
    r"配料|成分|配料表|原料|原材料名|原材料|ส่วนประกอบ|ส่วนผสม|komposisi|ramuan|bahan|içindekiler|malzemeler"
)
ING_HEADER_RE = re.compile(rf"(?:^|(?<=[\s\W]))(?:{MULTILINGUAL_ING_HEADERS})\s*[:.\-।॥]?", re.I)
CONFIRMED_HEADER_RE = re.compile(rf"(?:^|(?<=[\s\W]))(?:{MULTILINGUAL_ING_HEADERS})\s*[:।॥]", re.I)

# C-H2: Removed bare Thai 'มี' (which broke 'ไม่มีนม'); added negative lookbehind '(?<!ไม่)'.
# C-H2: Japanese 'を含む' is handled backwards to previous boundary in extract_clean_ingredient_section.
# B-C4: Covers contains (with or without colon), facility/factory/plant/equipment/shared/processes/handles.
MULTILINGUAL_WARN_TRIGGERS = (
    r"(?:may|might|could|can)\s+contain|traces?\s+of|"
    r"(?:produced|processed|made|manufactured|packed|packaged|handled|distributed)\s+(?:by\s+[^.,;\n]*?\s+)?(?:in|on)\s+[^.\n]*?(?:facility|factory|plant|equipment|line|shared)|"
    r"\bin\s+a\s+(?:facility|factory|plant)\s+that\s+(?:also\s+)?(?:processes|handles|uses)|"
    r"\bon\s+(?:shared\s+)?equipment\s+(?:that\s+|shared\s+with)|"
    r"(?:allergy|allergen)\s+(?:advice|information|statement)|"
    r"(?:this\s+product\s+)?contains?\s*:?|"
    r"হতে\s+পারে|উপস্থিতি?\s+থাকতে\s+পারে|অ্যালার্জি|ধারণ\s+করতে\s+পারে|"
    r"शामिल\s+हो\s+सकते\s+हैं|निशान|एलर्जी|"
    r"قد\s+يحتوي|أثر|حساسية|"
    r"peut\s+contenir|traces\s+de|allergènes|"
    r"kann\s+spuren|spuren\s+von|allergene|"
    r"puede\s+contener|trazas\s+de|alérgenos|"
    r"può\s+contenere|tracce\s+di|allergeni|"
    r"pode\s+conter|vestígios\s+de|alérgenos|"
    r"может\s+содержать|следы|аллергены|"
    r"可能含有|微量|过敏原|"
    r"アレルギー|コンタミネーション|"
    r"(?<!ไม่)(?:อาจมี|สารก่อภูมิแพ้|ข้อมูลสำหรับผู้แพ้อาหาร)"
)

# C-L3: Sentence-safe clause terminator (never cuts on decimals 2.5% or abbreviations e.g., i.e., U.S., U.K., No., approx.)
_ABBREV_END_RE = re.compile(r"(?:\b(?:e\.g|i\.e|u\.s|u\.k|no|approx|etc|vs|oz|wt|vol|dr|mr|mrs|ms|inc|ltd|co)|(?:\b[a-z]))\.$", re.I)

# B-H2: Unbounded warning pattern (no 160-char truncation!) — used only when sentence splitting is bypassed
WARN_RE = re.compile(rf"(?:{MULTILINGUAL_WARN_TRIGGERS})[^।॥。\n]+", re.I)

_NUM = r"\d+(?:[.,]\d+)?"
NOISE_PATTERNS = [
    r"\bnutrition(?:al)?\s+(?:facts|information|info)\b",
    r"\btypical\s+values\b(?:\s+per\s+\d+\s*(?:g|ml))?",
    r"\bserving\s+size\s*:?\s*" + _NUM + r"\s*[a-z]{0,6}(?:\s*\(\s*" + _NUM + r"\s*(?:g|ml)\s*\))?",
    r"\bservings?\s+per\s+container\s*:?\s*" + _NUM,
    r"\bamount\s+per\s+serving\b",
    r"\b" + _NUM + r"\s*%\s*daily\s+value\b",
    r"\b(?:calories|total\s+fat|saturated\s+fat|trans\s+fat|cholesterol|sodium|total\s+carbohydrates?|"
    r"dietary\s+fib(?:er|re)|total\s+sugars|protein)\s*:?\s*" + _NUM + r"\s*(?:mg|mcg|g|kcal|kj|%)?",
    r"\bincludes\s+" + _NUM + r"\s*g\s+added\s+sugars\b",
    r"\b(?:distributed|manufactured|packed|imported)\s+(?:by|for)\b[^.,;]*",
    r"\bproduct\s+of\s+[A-Za-z]+(?:\s+[A-Za-z]+)?",
    r"\bstore\s+in\s+a\s+cool(?:\s+and)?\s+dry\s+place\b",
    r"\bkeep\s+refrigerated\b|\bshake\s+well\s+before\s+use\b|\bstore\s+away\s+from\s+heat\b",
    r"\b(?:best\s+before(?:\s+date)?|best\s+by|use\s+by|expiry(?:\s+date)?|exp|mfg|lot|batch)"
    r"(?:\s+(?:no|date))?\.?\s*[:.\-]?\s*(?:see\s+\w+(?:\s+\w+)?|[\w/\-.]*\d[\w/\-.]*)",
    r"\bplease\s+recycle\b|\bhow2recycle(?:\.info)?\b|\brecycle\s+me\b|\bwidely\s+recycled\b",
    r"\bquestions\s*\?|\bcall\s+1-\d{3}-\d{3}-\d{4}\b|\bvisit\s+us\s+at\s+\S+|\bwww\.\S+",
    r"\bnet\s+(?:wt|weight)\.?\s*:?\s*" + _NUM + r"\s*(?:oz|g|kg|lb|ml)\b(?:\s*\(\s*" + _NUM + r"\s*g\s*\))?",
]
NOISE_RES = [re.compile(p, re.I) for p in NOISE_PATTERNS]

_ALLERGEN_STMT_RE = re.compile(
    r"(?:"
    r"\b(?:may|might|could|can)\s+contain\b|"
    r"\btraces?\s+of\b|"
    r"\b(?:facility|factory|plant|equipment|shared|processes|handles)\b|"
    r"\b(?:allergy|allergen)\s+(?:advice|information|statement)\b|"
    r"\b(?:this\s+product\s+)?contains?\b|"
    r"peut\s+contenir|kann\s+spuren|puede\s+contener|può\s+contenere|pode\s+conter|"
    r"может\s+содержать|قد\s+يحتوي|可能含有|(?<!ไม่)อาจมี|สารก่อภูมิแพ้|ข้อมูลสำหรับผู้แพ้อาหาร|"
    r"হতে\s+পারে|উপস্থিতি?\s+থাকতে\s+পারে|অ্যালার্জি|혼입될\s*수\s*있습니다|を含む"
    r")",
    re.I,
)


def _split_photo_sentences(text: str) -> List[str]:
    """
    Split photo text into sentences on `. ! ? 。 ۔ । ॥` and newlines while protecting
    decimals (`2.5%`) and abbreviations (`e.g.`, `i.e.`, `U.S.`, `U.K.`, `No.`, `approx.`) (C-L3).
    """
    if not text:
        return []
    out: List[str] = []
    start = 0
    n = len(text)
    depth = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch in "([{\u3010":
            depth += 1
        elif ch in ")]}\u3011":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch in "。｡۔।॥!?\n":
                seg = text[start:i].strip()
                if seg:
                    out.append(seg)
                start = i + 1
            elif ch == ".":
                is_dec = i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit()
                is_abbr = bool(_ABBREV_END_RE.search(text[max(0, i - 10):i + 1]))
                if not is_dec and not is_abbr:
                    seg = text[start:i].strip()
                    if seg:
                        out.append(seg)
                    start = i + 1
        i += 1
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def _sentence_has_allergen(sent: str) -> bool:
    """Hard rule (11.2): True if `sent` contains any allergen or umbrella term."""
    if not sent or not sent.strip():
        return False
    try:
        if parse_label(sent):
            return True
    except Exception:
        pass
    try:
        matcher = get_glossary_matcher()
        hits, _ = matcher.match_full_text(sent)
        if any(h.kind != "negated" for h in hits):
            return True
    except Exception:
        pass
    return False


def _detect_cutoff_allergen_prefixes(text: str) -> List[str]:
    """
    11.2 item 4: If the last word of a clause/text is a cut-off prefix (>= 4 letters,
    not already a known word) of an allergen word (e.g. '...peanu.'), return canonical allergen(s).
    """
    if not text:
        return []
    found: Set[str] = set()
    # Check final word of each sentence/clause
    for seg in _split_photo_sentences(text):
        m = re.search(r"([a-zA-Z]{4,})[\s.,;:]*$", seg)
        if not m:
            continue
        w = m.group(1).lower()
        if _is_known(w):
            continue
        # Direct STEM_EXPANSIONS prefix or prefix of an allergen target
        expanded = STEM_EXPANSIONS.get(w)
        if expanded:
            c = kb.canonicalize(expanded)
            if c:
                found.add(c)
                continue
        for target in ALLERGEN_TARGETS:
            if len(target) > len(w) and target.startswith(w):
                c = kb.canonicalize(target)
                if c:
                    found.add(c)
                    break
    return sorted(found)


def find_confirmed_header(text: str) -> Optional[re.Match]:
    """
    A confirmed header is an ingredients word that ends with a colon (or Indic danda) and is followed,
    within roughly the next 250 characters, by at least one separator.
    Only a confirmed header may be used to cut off text before it.
    """
    for m in CONFIRMED_HEADER_RE.finditer(text):
        trailer = text[m.end(): m.end() + 250]
        if any(sep in trailer for sep in (",", ";", "।", "॥", "、", "，", "・", "،", "؛", "\n")):
            return m
    return None


def _pick_header(text: str) -> Optional[re.Match]:
    """Return the first confirmed header, or None. No longer falls back to unconfirmed matches."""
    return find_confirmed_header(text)


def _prefix_has_real_ingredients(prefix: str) -> bool:
    """C-C4: True if text before a confirmed header already has an allergen OR >= 3 comma-separated food tokens."""
    if not prefix or not prefix.strip():
        return False
    if _sentence_has_allergen(prefix):
        return True
    parts = [p.strip() for p in re.split(r"[,;、，]+", prefix) if p.strip()]
    if len(parts) >= 3:
        food_count = 0
        for p in parts:
            words = re.findall(r"[a-zA-Z]{3,}", p.lower())
            if any(w in FULL_TOKEN_VOCAB or w in ALLERGEN_TARGETS for w in words):
                food_count += 1
        if food_count >= 3:
            return True
    return False


def extract_clean_ingredient_section(full_text: str) -> str:
    """
    Returns: ingredient list + every allergen / trace / facility statement found anywhere in the text.
    Implements B-C4, B-H2, C-C4, C-H2, and C-L3:
      1. Never deletes a sentence that contains an allergen term.
      2. Captures allergen statements BEFORE noise stripping (no 160-char truncation!).
      3. Preserves prefix before a confirmed header when it contains allergens or >= 3 food items (C-C4).
      4. Handles Thai negative lookbehind & Japanese backwards 'を含む' cleanly (C-H2).
      5. Protects abbreviations (e.g., U.S.) and decimals (2.5%) (C-L3).
    """
    if not full_text or not str(full_text).strip():
        return ""
    try:
        from clause_logic import join_wrapped_lines
    except ImportError:
        from .clause_logic import join_wrapped_lines
    joined_text = join_wrapped_lines(str(full_text))
    raw_lines = [l.strip() for l in joined_text.splitlines() if l.strip()]
    # Join lines preserving sentence boundaries
    sentences: List[str] = []
    for ln in raw_lines:
        sentences.extend(_split_photo_sentences(ln))

    if not sentences:
        return ""

    allergen_statements: List[str] = []
    body_sentences: List[str] = []

    for sent in sentences:
        s = re.sub(r"\s+", " ", sent).strip()
        if not s:
            continue

        # C-H2: Japanese 'を含む' captures the clause BEFORE/UP TO 'を含む' (never storage text after it!)
        ja_m = re.search(r"(.+?を含む)", s)
        if ja_m:
            allergen_statements.append(ja_m.group(1).strip(" ,;:"))
            rest_after = s[ja_m.end():].strip(" ,;:。.")
            if rest_after and _sentence_has_allergen(rest_after):
                body_sentences.append(rest_after)
            continue

        # B-C4: Capture allergen / trace / facility statements BEFORE noise stripping!
        has_allergen = _sentence_has_allergen(s)
        has_header = bool(_pick_header(s))
        if _ALLERGEN_STMT_RE.search(s) and not has_header:
            if has_allergen or re.search(r"\b(?:may|might|could|can)\s+contain\b|\btraces?\s+of\b|\bcontains?\b|\b(?:allergy|allergen)\s+advice\b", s, re.I):
                allergen_statements.append(s.strip(" ,;:"))
                continue

        body_sentences.append(s)

    # Process body sentences: check confirmed header (preserving prefix per C-C4!) & strip non-allergen noise
    cleaned_body_parts: List[str] = []
    seen_confirmed_header = False
    for idx, s in enumerate(body_sentences):
        hdr = _pick_header(s)
        if hdr and not seen_confirmed_header:
            seen_confirmed_header = True
            prefix = s[:hdr.start()].strip(" .,;:-")
            after = s[hdr.end():].strip()
            # C-C4: Keep earlier body_sentences AND inline prefix if they contain allergens or >= 3 food tokens
            if prefix and _prefix_has_real_ingredients(prefix):
                cleaned_body_parts.append(prefix)
            if after:
                cleaned_body_parts.append(after)
            continue

        # Before confirmed header, keep sentences that have allergens or >=3 food items (C-C4 & B-C4)
        # Apply noise stripping ONLY to sentences without allergens (Hard Rule 11.2.1!)
        if _sentence_has_allergen(s):
            cleaned_body_parts.append(s)
        else:
            stripped = s
            for rx in NOISE_RES:
                stripped = rx.sub(" ", stripped)
            stripped = re.sub(r"\s*,(\s*,)+", ",", stripped)
            stripped = re.sub(r"\s+", " ", stripped).strip(" .,;:-")
            if stripped:
                cleaned_body_parts.append(stripped)

    # If a confirmed header appeared AFTER earlier non-food preamble sentences (like "Brand Name\nBest before 2027"),
    # drop only pure preamble sentences that had NO allergens and < 3 food items!
    if seen_confirmed_header:
        # Rebuild keeping all sentences before the first header ONLY if they pass _prefix_has_real_ingredients
        first_hdr_idx = next((i for i, s in enumerate(body_sentences) if _pick_header(s)), None)
        if first_hdr_idx is not None and first_hdr_idx > 0:
            rebuilt: List[str] = []
            for i, s in enumerate(body_sentences):
                if i < first_hdr_idx:
                    if _prefix_has_real_ingredients(s):
                        rebuilt.append(s)
                    continue
                if i == first_hdr_idx:
                    hdr = _pick_header(s)
                    if hdr:
                        prefix = s[:hdr.start()].strip(" .,;:-")
                        after = s[hdr.end():].strip()
                        if prefix and _prefix_has_real_ingredients(prefix):
                            rebuilt.append(prefix)
                        if after:
                            rebuilt.append(after)
                        continue
                if _sentence_has_allergen(s):
                    rebuilt.append(s)
                else:
                    stripped = s
                    for rx in NOISE_RES:
                        stripped = rx.sub(" ", stripped)
                    stripped = re.sub(r"\s*,(\s*,)+", ",", stripped)
                    stripped = re.sub(r"\s+", " ", stripped).strip(" .,;:-")
                    if stripped:
                        rebuilt.append(stripped)
            cleaned_body_parts = rebuilt

    # Deduplicate statements while preserving order
    seen_k: Set[str] = set()
    final_parts: List[str] = []
    for p in cleaned_body_parts + allergen_statements:
        clean_p = re.sub(r"\s+", " ", p).strip(" .;:-\t")
        if not clean_p:
            continue
        k = re.sub(r"\W+", " ", clean_p.lower()).strip()
        if k and k not in seen_k:
            seen_k.add(k)
            final_parts.append(clean_p)

    return ". ".join(final_parts) + ("." if final_parts else "")


# -----------------------------------------------------------------------------
# Barcode
# -----------------------------------------------------------------------------
def ean_checksum_ok(code: str) -> bool:
    if not code.isdigit() or len(code) not in (8, 12, 13, 14):
        return False
    d = [int(c) for c in code]
    s = sum(x * (3 if i % 2 == 0 else 1) for i, x in enumerate(d[:-1][::-1]))
    return (10 - s % 10) % 10 == d[-1]


def _strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _strings(o)


def _normalize_barcode_digits(code: str) -> str:
    """Normalize numeric barcode for UPC-A (12) <-> EAN-13 (13) leading-zero comparison (A-M15)."""
    d = re.sub(r"\D+", "", str(code or ""))
    if len(d) == 12:
        return "0" + d
    return d


def _barcode_codes_match(decoded: str, product_code: Any) -> bool:
    """Barcode identity guard: product `code` must equal decoded barcode (leading-zero normalised)."""
    if not decoded or not product_code:
        return False
    a = _normalize_barcode_digits(decoded)
    b = _normalize_barcode_digits(str(product_code))
    return bool(a and b and a == b)


def _try_zxing_decode(img: np.ndarray) -> List[Tuple[str, str]]:
    """Try zxing-cpp primary barcode decoder when installed; returns [(code, format_name), ...]."""
    try:
        import zxingcpp  # type: ignore
    except ImportError:
        return []
    try:
        res = zxingcpp.read_barcodes(img)
    except Exception:
        return []
    out: List[Tuple[str, str]] = []
    for item in res or []:
        txt = str(getattr(item, "text", "") or "").strip()
        fmt = str(getattr(item, "format", "") or "").upper()
        if txt:
            out.append((txt, fmt))
    return out


def _accept_barcode(code: str, fmt: str = "") -> bool:
    """
    Apply EAN/UPC checksum ONLY to numeric EAN/UPC symbologies (A-M16).
    Alphanumeric Code128 / Code39 codes are accepted without EAN checksum.
    """
    c = (code or "").strip()
    if not c:
        return False
    fmt_up = (fmt or "").upper()
    if any(k in fmt_up for k in ("CODE128", "CODE_128", "CODE39", "CODE_39", "ITF")):
        return len(c) >= 3
    if c.isdigit():
        if len(c) in (8, 12, 13, 14):
            return ean_checksum_ok(c)
        return len(c) >= 6 and ("128" in fmt_up or "39" in fmt_up)
    # Alphanumeric non-EAN (e.g. Code128/Code39 returned by zxing)
    return len(c) >= 3 and bool(re.match(r"^[A-Za-z0-9\-_./+ ]+$", c))


_EAN_L = {
    "0001101": "0", "0011001": "1", "0010011": "2", "0111101": "3", "0100011": "4",
    "0110001": "5", "0101111": "6", "0111011": "7", "0110111": "8", "0001011": "9",
}
_EAN_G = {
    "0100111": "0", "0110011": "1", "0011011": "2", "0100001": "3", "0011101": "4",
    "0111001": "5", "0000101": "6", "0010001": "7", "0001001": "8", "0010111": "9",
}
_EAN_R = {
    "1110010": "0", "1100110": "1", "1101100": "2", "1000010": "3", "1011100": "4",
    "1001110": "5", "1010000": "6", "1000100": "7", "1001000": "8", "1110100": "9",
}
_EAN_PARITY_INV = {
    "LLLLLL": "0", "LLGLGG": "1", "LLGGLG": "2", "LLGGGL": "3", "LGLLGG": "4",
    "LGGLLG": "5", "LGGGLL": "6", "LGLGLG": "7", "LGLGGL": "8", "LGGLGL": "9",
}


def _scanline_ean13_decode(gray: np.ndarray) -> List[str]:
    """
    Fast pure-Python 1D scanline EAN-13 fallback decoder (A-M16).
    Handles close-up, high-res (1600px+), low-res (100px), and slightly blurred EAN-13 barcodes
    when OpenCV's BarcodeDetector misses and zxing-cpp is not installed.
    """
    h, w = gray.shape[:2]
    if h < 10 or w < 90:
        return []
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    found: List[str] = []

    for frac in (0.5, 0.35, 0.65, 0.25, 0.75):
        y = max(0, min(h - 1, int(h * frac)))
        row = bw[y, :]
        # Build (is_black, run_length) list
        is_blk = (row < 128)
        if not np.any(is_blk) or np.all(is_blk):
            continue
        diffs = np.flatnonzero(is_blk[1:] != is_blk[:-1]) + 1
        starts = np.concatenate(([0], diffs))
        ends = np.concatenate((diffs, [w]))
        runs = [(bool(is_blk[s]), int(e - s)) for s, e in zip(starts, ends)]
        # EAN-13 has exactly 59 alternating bar/space runs starting & ending with black (101 ... 01010 ... 101)
        for i in range(len(runs) - 58):
            if not runs[i][0]:
                continue
            seg = runs[i:i + 59]
            total_w = sum(r[1] for r in seg)
            if total_w < 85:
                continue
            mod = total_w / 95.0
            # Verify start guard (1,1,1), center guard (1,1,1,1,1), end guard (1,1,1)
            if not (0.5 * mod <= seg[0][1] <= 1.8 * mod and 0.5 * mod <= seg[1][1] <= 1.8 * mod and 0.5 * mod <= seg[2][1] <= 1.8 * mod):
                continue
            if not (0.5 * mod <= seg[56][1] <= 1.8 * mod and 0.5 * mod <= seg[57][1] <= 1.8 * mod and 0.5 * mod <= seg[58][1] <= 1.8 * mod):
                continue

            # Decode 6 left digits (runs 3..26) & 6 right digits (runs 32..55)
            for reverse_dir in (False, True):
                s_runs = seg[::-1] if reverse_dir else seg
                left_digits, parity = [], []
                ok = True
                for d_idx in range(6):
                    grp = [r[1] for r in s_runs[3 + d_idx * 4: 7 + d_idx * 4]]
                    gsum = sum(grp)
                    if gsum <= 0:
                        ok = False
                        break
                    # Quantize 4 runs to sum=7 modules
                    raw_m = [x * 7.0 / gsum for x in grp]
                    q = [max(1, min(4, int(round(v)))) for v in raw_m]
                    while sum(q) > 7:
                        idx_adj = max(range(4), key=lambda k: q[k] - raw_m[k] if q[k] > 1 else -9)
                        q[idx_adj] -= 1
                    while sum(q) < 7:
                        idx_adj = max(range(4), key=lambda k: raw_m[k] - q[k] if q[k] < 4 else -9)
                        q[idx_adj] += 1
                    bits = "0" * q[0] + "1" * q[1] + "0" * q[2] + "1" * q[3]
                    if bits in _EAN_L:
                        left_digits.append(_EAN_L[bits])
                        parity.append("L")
                    elif bits in _EAN_G:
                        left_digits.append(_EAN_G[bits])
                        parity.append("G")
                    else:
                        ok = False
                        break
                if not ok:
                    continue
                first_d = _EAN_PARITY_INV.get("".join(parity))
                if first_d is None:
                    continue
                right_digits = []
                for d_idx in range(6):
                    grp = [r[1] for r in s_runs[32 + d_idx * 4: 36 + d_idx * 4]]
                    gsum = sum(grp)
                    if gsum <= 0:
                        ok = False
                        break
                    raw_m = [x * 7.0 / gsum for x in grp]
                    q = [max(1, min(4, int(round(v)))) for v in raw_m]
                    while sum(q) > 7:
                        idx_adj = max(range(4), key=lambda k: q[k] - raw_m[k] if q[k] > 1 else -9)
                        q[idx_adj] -= 1
                    while sum(q) < 7:
                        idx_adj = max(range(4), key=lambda k: raw_m[k] - q[k] if q[k] < 4 else -9)
                        q[idx_adj] += 1
                    bits = "1" * q[0] + "0" * q[1] + "1" * q[2] + "0" * q[3]
                    if bits in _EAN_R:
                        right_digits.append(_EAN_R[bits])
                    else:
                        ok = False
                        break
                if not ok:
                    continue
                code = first_d + "".join(left_digits) + "".join(right_digits)
                if ean_checksum_ok(code) and code not in found:
                    found.append(code)
                    return found
    return found


def decode_barcodes(rgb: np.ndarray) -> List[str]:
    """
    Multi-scale, rotation-tolerant barcode decoder (A-M16):
      1. Primary: `zxing-cpp` (EAN-8/13, UPC-A/E, Code128, Code39, ITF) when installed.
      2. Fallback: OpenCV BarcodeDetector with scales down to 0.1 & up to 3.0,
         90/180/270 rotations, quiet-zone white padding (for frame-filling close-ups),
         and center/tile crops.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    if gray.size == 0 or min(gray.shape[:2]) < 10:
        return []
    found: List[str] = []

    def _add(code: str, fmt: str = "") -> None:
        if _accept_barcode(code, fmt) and code not in found:
            found.append(code)

    # Helper to add white quiet-zone border (essential when barcode fills the entire frame!)
    def _pad_quiet(im: np.ndarray) -> np.ndarray:
        pad = max(24, min(im.shape[:2]) // 10)
        return cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

    # 1. Try zxing-cpp primary decoder across original, padded, and rotations
    for base_im in (gray, _pad_quiet(gray)):
        for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            im = base_im if rot is None else cv2.rotate(base_im, rot)
            for code, fmt in _try_zxing_decode(im):
                _add(code, fmt)
            if found:
                return found

    # 2. Fallback: OpenCV BarcodeDetector with extended scales (down to 0.1, up to 3.0),
    #    rotations (0/90/180/270), quiet-zone padding, and tile crops
    if not hasattr(cv2, "barcode"):
        return found
    try:
        det = cv2.barcode.BarcodeDetector()
    except Exception:  # noqa: BLE001
        return found

    def _scan_with_cv2(src_gray: np.ndarray, scales: Tuple[float, ...], rots: Tuple[Any, ...]) -> bool:
        sh, sw = src_gray.shape[:2]
        for rot in rots:
            g0 = src_gray if rot is None else cv2.rotate(src_gray, rot)
            for scale in scales:
                # Cap max output size to avoid excessive memory on huge images
                max_dim = max(g0.shape[:2])
                eff_s = min(scale, 2800.0 / max(1, max_dim))
                if eff_s * min(g0.shape[:2]) < 24:
                    continue
                g = g0 if abs(eff_s - 1.0) < 1e-3 else cv2.resize(
                    g0, None, fx=eff_s, fy=eff_s,
                    interpolation=cv2.INTER_AREA if eff_s < 1.0 else cv2.INTER_CUBIC,
                )
                for blur in (False, True):
                    im = cv2.GaussianBlur(g, (3, 3), 0) if blur else g
                    try:
                        res = det.detectAndDecodeWithType(im)
                    except Exception:  # noqa: BLE001
                        continue
                    # res is typically (ok, decoded_info, decoded_type, points)
                    if isinstance(res, tuple) and len(res) >= 3 and isinstance(res[1], (list, tuple)):
                        infos = res[1]
                        types = res[2] if isinstance(res[2], (list, tuple)) else [""] * len(infos)
                        for code, fmt in zip(infos, types):
                            _add(str(code), str(fmt))
                    else:
                        for code in _strings(res):
                            _add(code, "EAN")
                    if found:
                        return True
        return False

    # Pass A: quiet-zone padded + original across scales (1.0 down to 0.1 and up to 3.0) and 4 rotations
    padded = _pad_quiet(gray)
    fast_scales = (1.0, 0.5, 0.75, 0.35, 1.5, 0.25, 2.0, 0.2, 0.15, 0.1, 3.0)
    if _scan_with_cv2(padded, fast_scales, (None, cv2.ROTATE_90_CLOCKWISE)):
        return found
    if _scan_with_cv2(gray, (1.0, 0.5, 0.25, 1.5, 2.0), (cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)):
        return found

    # Pass B: center & quadrant tile crops for close-up / busy pack frames
    h, w = gray.shape[:2]
    tiles = [
        gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4],
        gray[0: (2 * h) // 3, :],
        gray[h // 3: h, :],
    ]
    for tile in tiles:
        if min(tile.shape[:2]) >= 40:
            if _scan_with_cv2(_pad_quiet(tile), (1.0, 0.5, 1.5, 0.25), (None, cv2.ROTATE_90_CLOCKWISE)):
                return found

    # Pass C: Pure-Python 1D scanline EAN-13 fallback (handles 100px..1600px+, 0-margin, rotated)
    for rot in (None, cv2.ROTATE_90_CLOCKWISE):
        g0 = gray if rot is None else cv2.rotate(gray, rot)
        for code in _scanline_ean13_decode(g0):
            _add(code, "EAN13")
        if found:
            return found

    return found


# -----------------------------------------------------------------------------
# Front-of-pack
# -----------------------------------------------------------------------------
PROMOTIONAL_BADGES = {
    "new", "original", "classic", "family size", "party size", "value pack",
    "great taste", "improved recipe", "100%", "organic", "non gmo", "gluten free",
    "vegan", "delicious", "crispy", "crunchy", "fresh", "premium", "authentic",
    "natural", "homemade", "tradition", "quality",
}


def extract_front_pack_product_candidates(boxes: List[OCRBox], img_shape: Tuple[int, ...]) -> List[str]:
    """Brand/product title guesses ranked by text size x confidence (big text = brand/product name)."""
    if not boxes:
        return []
    img_h = img_shape[0]
    median_h = float(np.median([b.h for b in boxes])) or 1.0
    cands = []
    for b in boxes:
        t = b.text.lower().strip()
        if len(t) < 3 or re.match(r"^[\d\W]+$", t) or re.search(r"\b\d+\s*(?:g|oz|kg|ml|lb|l)\b", t):
            continue
        if t in PROMOTIONAL_BADGES:
            continue
        if any(w in t for w in ("nutrition", "calories", "servings", "ingredients", "best before")):
            continue
        score = (b.h / median_h) * b.conf
        if b.cy > 0.80 * img_h:
            score *= 0.5
        cands.append((b, score))
    cands.sort(key=lambda x: -x[1])
    if not cands:
        return []
    top = [c[0] for c in cands[:8]]
    lines = group_boxes_into_lines(top)
    proposals: List[str] = []

    def add(txt: str):
        txt = re.sub(r"\s+", " ", txt).strip()
        if len(txt) >= 3 and txt not in proposals:
            proposals.append(txt)

    if lines:
        biggest = max(lines, key=lambda ln: max(b.h for b in ln))
        add(" ".join(b.text for b in biggest))
    if len(lines) >= 2:
        add(" ".join(" ".join(b.text for b in ln) for ln in lines[:2]))
    for ln in lines:
        add(" ".join(b.text for b in ln))
    return proposals[:5]


_STOP = {"the", "and", "with", "for", "from", "de", "la", "le", "les", "des", "del"}


def _sig_tokens(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]{3,}", _strip_accents(str(text).lower()))
    return [t for t in toks if t not in _STOP]


def _coverage(tokens: List[str], query_tokens: List[str]) -> Tuple[float, List[str]]:
    if not tokens or not query_tokens:
        return 0.0, []
    hit = [t for t in tokens if any(fuzz.ratio(t, q) >= 85 for q in query_tokens)]
    return len(hit) / len(tokens), hit


def verify_hits(query_texts: List[str], hits: List[dict]) -> List[dict]:
    """
    Keep only Open Food Facts hits whose name/brand really appear in the text read from the pack.
    score = 100 * (0.6 * share of product-name words read + 0.4 * share of brand words read),
    and at least one matching word must be distinctive (not a generic food word).
    """
    q_tokens = sorted({t for q in query_texts for t in _sig_tokens(q)})
    verified = []
    for h in hits:
        name_t, brand_t = _sig_tokens(h.get("name", "")), _sig_tokens(h.get("brand", ""))
        ncov, nhit = _coverage(name_t, q_tokens)
        if brand_t:
            bcov, bhit = _coverage(brand_t, q_tokens)
            score = 100.0 * (0.6 * ncov + 0.4 * bcov)
        else:
            bhit, score = [], 100.0 * ncov
        distinctive = [t for t in nhit + bhit if t not in GENERIC_FOOD_WORDS and t not in FULL_TOKEN_VOCAB]
        if score >= CONFIG["match_min_score"] and distinctive:
            verified.append({**h, "match_score": round(score, 1)})
    verified.sort(key=lambda r: (-r["match_score"], -int(r.get("scans", 0))))
    return verified


# -----------------------------------------------------------------------------
# Scan type
# -----------------------------------------------------------------------------
def classify_scan_type(full_text: str, boxes: List[OCRBox]) -> str:
    """'ingredient_list' only with real evidence; otherwise 'product_front'."""
    t = full_text.lower()
    if find_confirmed_header(full_text) or re.search(r"\bcontains?\s*:", t):
        return "ingredient_list"
    if re.search(r"\b(?:may|might|could)\s+contain\b|\btraces?\s+of\b", t) and t.count(",") >= 2:
        return "ingredient_list"
    try:
        matcher = get_glossary_matcher()
        hits, _ = matcher.match_full_text(full_text)
        if len(hits) >= 2 and any(sep in full_text for sep in (",", ";", "।", "॥", "、", "，", "\n")):
            return "ingredient_list"
    except Exception:
        pass
    words = re.findall(r"[a-z]{3,}", t)
    food_hits = sum(1 for w in words if (w in ALLERGEN_TARGETS or w in SINGLE_ALLERGENS) and w not in GENERIC_FOOD_WORDS)
    if t.count(",") >= 6 and food_hits >= 4:
        return "ingredient_list"
    return "product_front"


# -----------------------------------------------------------------------------
# Diagnostics
# -----------------------------------------------------------------------------
def _save_debug(img: np.ndarray, boxes: List[OCRBox], tag: str) -> Optional[str]:
    out_dir = os.environ.get("ALLERSCAN_DEBUG_DIR")
    if not out_dir:
        return None
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    canvas = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for b in boxes:
        col = (0, 170, 0) if b.conf >= CONFIG["low_conf_word"] else (220, 0, 0)
        cv2.rectangle(canvas, (int(b.x_min), int(b.y_min)), (int(b.x_max), int(b.y_max)), col, 2)
    path = str(Path(out_dir) / f"{int(time.time() * 1000)}_{tag}.jpg")
    cv2.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return path


def _allergen_set(text: str) -> set:
    try:
        allergens = set(parse_label(text).keys())
        matcher = get_glossary_matcher()
        hits, _ = matcher.match_full_text(text)
        for h in hits:
            if h.kind != "negated":
                allergens.add(h.canonical_key)
        return allergens
    except Exception:  # noqa: BLE001
        return set()


def _build_text(boxes: List[OCRBox], heal: bool, log: Optional[list] = None) -> Tuple[str, str]:
    sample = " ".join(b.text for b in boxes)
    script = detect_script(sample)
    is_rtl = (script == "arabic")
    lines = group_boxes_into_lines(boxes, is_rtl=is_rtl)
    merged = merge_multiline_text(lines, heal=heal, log=log, script=script)
    return merged, extract_clean_ingredient_section(merged)


# -----------------------------------------------------------------------------
# Orchestration
# -----------------------------------------------------------------------------
def build_ingredient_text(result: Dict[str, Any], reading_index: Optional[int] = None) -> str:
    """
    Single source of truth for building the checked ingredient text from a scan result (B-H3).
    Used by BOTH initial scan application AND "Use this reading", ensuring per-reading
    uncertain-trace warnings are NEVER dropped when switching readings!
    """
    if not isinstance(result, dict):
        return ""
    readings = result.get("readings") or []
    if reading_index is not None and 0 <= reading_index < len(readings):
        r = readings[reading_index]
        base_txt = (r.get("text") or "").strip()
        trace_txt = (r.get("uncertain_trace_text") or "").strip()
        if not trace_txt and result.get("uncertain_trace_text"):
            # Ensure any global uncertain allergen absent from this reading is still warned!
            r_all = _allergen_set(base_txt)
            missing_unc = sorted(set(result.get("uncertain_allergens") or []) - r_all)
            if missing_unc:
                trace_txt = (
                    f"May contain traces of {', '.join(a.replace('_', ' ') for a in missing_unc)} "
                    f"(low-confidence photo reading, please verify)."
                )
        return (base_txt + ("\n" + trace_txt if trace_txt else "")).strip()

    base_txt = (result.get("ingredients_text") or "").strip()
    trace_txt = (result.get("uncertain_trace_text") or "").strip()
    if trace_txt and trace_txt not in base_txt:
        return (base_txt + ("\n" + trace_txt if base_txt else trace_txt)).strip()
    return base_txt


# -----------------------------------------------------------------------------
# Orchestration
# -----------------------------------------------------------------------------
def scan_photo(image_input: Any, mode: str = "auto", search_fn: Optional[Any] = None,
               engine: Optional[str] = None, label_lang: str = "auto",
               spelling_enabled: bool = True) -> Dict[str, Any]:
    """
    mode: "auto" | "ingredient" | "product_front".  search_fn(query) -> list of
    {"name","brand","text","scans","code"} (app.search_products).
    label_lang: "auto" | "en" | "bn" | "hi" | "ar" | "ur" | ...
    Every return path produces a full ScanResult dict (B-L10, B-L11).
    """
    t_start = time.time()
    try:
        pipe = run_ocr_pipeline(image_input, engine, label_lang=label_lang)
    except MissingTesseractPackError as exc:
        return make_scan_result(
            success=False,
            error=str(exc),
            mode=mode,
            selected_language=label_lang if label_lang != "auto" else None,
            verification_state=VerificationState.COULD_NOT_VERIFY.value,
            state_reason=str(exc),
            safe_verdict_allowed=False,
            warnings=[str(exc)],
            scan_seconds=round(time.time() - t_start, 2),
        )
    except Exception as exc:  # noqa: BLE001 — B-L11: catch malformed/unreadable images cleanly
        msg = str(exc) if "not a readable image" in str(exc).lower() else f"This file is not a readable image ({exc})."
        return make_scan_result(
            success=False,
            error=msg,
            mode=mode,
            selected_language=label_lang if label_lang != "auto" else None,
            verification_state=VerificationState.COULD_NOT_VERIFY.value,
            state_reason=msg,
            safe_verdict_allowed=False,
            warnings=[msg],
            scan_seconds=round(time.time() - t_start, 2),
        )

    quality = pipe["quality"]
    warnings: List[str] = list(quality["warnings"])
    rgb0 = pipe["rgb_original"]

    barcodes: List[str] = []
    if mode in ("auto", "product_front"):
        try:
            barcodes = decode_barcodes(rgb0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Barcode decoding failed: %s", exc)

    boxes: List[OCRBox] = pipe["boxes"]
    base = make_scan_result(
        mode=mode,
        quality=quality,
        warnings=warnings,
        barcodes=barcodes,
        rotation_applied=pipe["angle"],
        skew_applied=round(pipe["skew"], 2),
        pipeline_notes=list(pipe["notes"]),
        timings=dict(pipe["timings"]),
        engine_candidates=[
            {
                "engine": c["engine"], "variant": c["variant"],
                "boxes": len(c["boxes"]), "score": round(c["readability"]["score"], 1),
                "vocab_words": c["readability"]["vocab_words"],
                "recognition_score": round(c.get("recognition_score", 0.0), 2),
            }
            for c in pipe["candidates"]
        ],
        selected_language=label_lang if label_lang != "auto" else None,
    )

    # Barcode lookup (A-M15 identity guard + A-M16 numeric EAN/UPC only + B-M20 name_search labeling)
    if barcodes and search_fn is not None and mode != "ingredient":
        for code in barcodes:
            # A-M16: Only numeric EAN/UPC codes go to Open Food Facts lookup
            if not ean_checksum_ok(code):
                continue
            try:
                hits = search_fn(code) or []
            except Exception as exc:  # noqa: BLE001
                logger.warning("Barcode lookup failed for %s: %s", code, exc)
                hits = []
            exact_barcode_hits = [h for h in hits if _barcode_codes_match(code, h.get("code"))]
            if exact_barcode_hits:
                base["matched_products"] = [{**h, "match_score": 100.0, "match_source": "barcode"} for h in exact_barcode_hits[:1]]
                base["best_query"] = code
                base["match_source"] = "barcode"
                base["auto_load_product"] = True
                break
            elif hits:
                # B-M20: Lookup fell through to text search — NEVER stamp match_source="barcode", score=100!
                verified_fallback = verify_hits([code], hits)
                if verified_fallback:
                    base["matched_products"] = [{**h, "match_source": "name_search"} for h in verified_fallback]
                    base["best_query"] = code
                    base["match_source"] = "name_search"
                    base["auto_load_product"] = False
                else:
                    warnings.append("Barcode not found in the database. Scan the ingredient list instead.")
                break
            else:
                warnings.append("Barcode not found in the database. Scan the ingredient list instead.")

    # Barcode-only / empty boxes path (B-L10: full ScanResult with verification_state & scan_seconds!)
    if not boxes:
        if base["matched_products"] and base.get("match_source") == "barcode":
            prod_text = str(base["matched_products"][0].get("text") or "").strip()
            multi_bc = analyze_multilingual_label(
                text=prod_text,
                selected_language=label_lang if label_lang != "auto" else None,
                source="typed",
                spelling_enabled=spelling_enabled,
            ) if prod_text else None
            base.update(
                success=True,
                mode="product_front",
                raw_text="",
                cleaned_text=prod_text,
                ingredients_text=prod_text,
                boxes_count=0,
                multilingual=multi_bc.to_dict() if multi_bc else None,
                detected_language=multi_bc.detected_language if multi_bc else "unknown",
                language_confidence=multi_bc.language_confidence if multi_bc else 0.0,
                recognition_score=multi_bc.recognition_score if multi_bc else 0.0,
                verification_state=multi_bc.verification_state.value if multi_bc else VerificationState.COULD_NOT_VERIFY.value,
                state_reason=multi_bc.state_reason if multi_bc else "Barcode product had no ingredient text.",
                safe_verdict_allowed=multi_bc.safe_verdict_allowed if multi_bc else False,
                translated_text=multi_bc.translated_text if multi_bc else "",
                translation_engine=multi_bc.translation_engine if multi_bc else "None",
                fused_allergens={k: v.to_dict() for k, v in multi_bc.allergens.items()} if multi_bc else {},
                allergen_provenance={k: ["from product database"] for k in (multi_bc.allergens if multi_bc else {})},
                scan_seconds=round(time.time() - t_start, 2),
            )
            return base
        err_msg = "No text detected. " + (
            " ".join(warnings) if warnings else "Try a sharper, well-lit photo with the label filling the frame."
        )
        if barcodes and "not found in the database" not in err_msg.lower():
            err_msg += f" (Barcode {barcodes[0]} was read but is not in Open Food Facts; try typing the ingredients.)"
        base.update(
            success=False,
            mode=normalize_scan_mode(mode),
            error=err_msg,
            verification_state=VerificationState.COULD_NOT_VERIFY.value,
            state_reason=err_msg,
            safe_verdict_allowed=False,
            scan_seconds=round(time.time() - t_start, 2),
        )
        return base

    log: List[Tuple[str, str]] = []
    healed_text, cleaned = _build_text(boxes, heal=spelling_enabled, log=log)
    raw_text, cleaned_raw = _build_text(boxes, heal=False)

    detected = mode if mode in ("ingredient", "product_front") else classify_scan_type(healed_text, boxes)
    detected = normalize_scan_mode(detected)

    # ---- Union allergens across ALL candidate readings + cut-off allergen prefixes (11.1, 11.2)
    final_set = _allergen_set(cleaned)
    union = set(final_set) | _allergen_set(cleaned_raw)
    for c in pipe["candidates"]:
        if c is pipe.get("best") or not c["boxes"]:
            continue
        _, c_clean = _build_text(c["boxes"], heal=spelling_enabled)
        _, c_raw = _build_text(c["boxes"], heal=False)
        union |= _allergen_set(c_clean) | _allergen_set(c_raw)
    cutoff_allergens = set(_detect_cutoff_allergen_prefixes(cleaned or healed_text)) | set(_detect_cutoff_allergen_prefixes(raw_text))
    union |= cutoff_allergens

    uncertain = sorted(union - final_set)
    base["uncertain_allergens"] = uncertain
    if uncertain:
        names = ", ".join(kb.pretty(a) for a in uncertain)
        base["uncertain_trace_text"] = (
            f"May contain traces of {', '.join(a.replace('_', ' ') for a in uncertain)} "
            f"(low-confidence photo reading, please verify)."
        )
        warnings.append(f"A second reading of the photo also saw: {names}. Check the photo and the text before relying on it.")

    # B-H3: Store per-reading uncertain_trace_text so switching readings NEVER drops uncertain traces
    readings: List[Dict[str, Any]] = []
    for c in pipe["candidates"]:
        if not c["boxes"]:
            continue
        c_healed, c_clean = _build_text(c["boxes"], heal=spelling_enabled)
        r_text = c_clean if c_clean else c_healed
        r_missing_unc = sorted(union - _allergen_set(r_text))
        r_trace = (
            f"May contain traces of {', '.join(a.replace('_', ' ') for a in r_missing_unc)} "
            f"(low-confidence photo reading, please verify)."
            if r_missing_unc else ""
        )
        readings.append({
            "label": f"{c['engine']}/{c['variant']}",
            "text": r_text,
            "uncertain_allergens": r_missing_unc,
            "uncertain_trace_text": r_trace,
            "boxes_count": len(c["boxes"]),
            "score": round(c["readability"]["score"], 1),
            "is_chosen": bool(c is pipe.get("best")),
        })
    base["readings"] = readings

    base["corrections"] = [{"read": a, "healed_to": b} for a, b in log][:30]
    base["low_confidence_words"] = sorted(
        {b.text for b in boxes if b.conf < CONFIG["low_conf_word"] and len(b.text) >= 3}
    )[:15]
    base["debug_image"] = _save_debug(pipe["image"], boxes, "boxes")
    base.update(success=True, raw_text=healed_text, raw_text_unhealed=raw_text, boxes_count=len(boxes))

    # Track provenance between photo text & product database text (11.5 A-M15)
    photo_text_part = cleaned or healed_text
    prod_text_part = ""
    if detected == "ingredient_list":
        base.update(mode="ingredient_list", cleaned_text=cleaned, ingredients_text=cleaned)
    else:
        base["mode"] = "product_front"
        cands = extract_front_pack_product_candidates(boxes, pipe["image"].shape)
        base["product_candidates"] = cands
        base["cleaned_text"] = healed_text
        if not base["matched_products"] and search_fn and cands:
            for q in cands:
                try:
                    hits = search_fn(q)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Search error for '%s': %s", q, exc)
                    continue
                ok = verify_hits(cands, hits or [])
                if ok:
                    base["matched_products"] = [{**h, "match_source": "name_search"} for h in ok]
                    base["best_query"] = q
                    base["match_source"] = "name_search"
                    # A-M15: Auto-load only when score >= 90 AND brand/name overlap
                    top_hit = ok[0]
                    base["auto_load_product"] = float(top_hit.get("match_score", 0.0)) >= float(CONFIG.get("auto_load_min_score", 90))
                    break
        if base["matched_products"] and base.get("auto_load_product"):
            prod_text_part = str(base["matched_products"][0].get("text") or "").strip()
            # A-M15: Union photo text + product text (never silently drop photo allergens!)
            if prod_text_part and photo_text_part and prod_text_part.lower() != photo_text_part.lower():
                base["ingredients_text"] = f"{prod_text_part}\n{photo_text_part}"
            else:
                base["ingredients_text"] = prod_text_part or photo_text_part
        else:
            base["ingredients_text"] = photo_text_part
            if search_fn and cands and not base["matched_products"]:
                warnings.append("No Open Food Facts product matched the brand/name that was read. "
                                "Scan the ingredient list on the back of the pack instead.")

    # Compute provenance map ("from photo" / "from product database") (11.5)
    prov_map: Dict[str, List[str]] = {}
    for a in _allergen_set(photo_text_part):
        prov_map.setdefault(a, []).append("from photo")
    if prod_text_part:
        for a in _allergen_set(prod_text_part):
            if "from product database" not in prov_map.setdefault(a, []):
                prov_map[a].append("from product database")
    base["allergen_provenance"] = prov_map

    # Multilingual Analysis & Fusion on the ACTUALLY ANALYSED text (11.5 A-M15)
    mean_box_conf = (sum(b.conf for b in boxes) / len(boxes)) if boxes else 0.0
    best_read_score = float(pipe.get("best", {}).get("readability", {}).get("score", 0.0)) if pipe.get("best") else 0.0
    text_to_analyze = base["ingredients_text"] or cleaned or healed_text

    # B-L12: If a white-label photo actually read cleanly with high confidence & readability, drop glare warning
    if mean_box_conf >= 0.70 and best_read_score >= 20.0:
        warnings[:] = [w for w in warnings if "glare" not in w.lower()]

    multi_res: MultilingualAnalysisResult = analyze_multilingual_label(
        text=text_to_analyze,
        selected_language=label_lang if label_lang != "auto" else None,
        ocr_confidence=mean_box_conf,
        source="photo",
        readability=best_read_score,
        spelling_enabled=spelling_enabled,
    )

    # Language mismatch check (B-M21): detected_language is never echoed from label_lang
    ev = multi_res.evidence
    lang_mismatch = False
    mismatch_best = multi_res.detected_language
    if label_lang != "auto":
        if multi_res.detected_language != "unknown" and multi_res.detected_language != label_lang:
            lang_mismatch = True
            mismatch_best = multi_res.detected_language
        elif (
            ev is not None
            and ev.best_language != "unknown"
            and ev.best_language != label_lang
            and (ev.best_language_score - ev.recognition_score) > 0.15
        ):
            lang_mismatch = True
            mismatch_best = ev.best_language

    if lang_mismatch:
        warnings.append(
            f"Selected label language is '{label_lang}', but detected text looks like '{mismatch_best}'. "
            f"Please verify language selection."
        )
        multi_res.verification_state = VerificationState.COULD_NOT_VERIFY
        multi_res.safe_verdict_allowed = False
        multi_res.state_reason = f"Text does not look like {label_lang}; it looks like {mismatch_best}."

    # 11.1 Auto mode clear refusal message when language could not be identified
    if label_lang == "auto" and multi_res.verification_state == VerificationState.COULD_NOT_VERIFY and (
        multi_res.detected_language == "unknown" or multi_res.recognition_score < 0.60
    ):
        if "pick it manually" not in multi_res.state_reason.lower():
            multi_res.state_reason = "I couldn't tell the label language. Pick it manually."

    # 11.5: Uncertain allergens (from multi-reading diff, cut-off prefix, or OCR fuzzy) downgrade VERIFIED -> PARTLY_VERIFIED
    has_any_uncertain = bool(base.get("uncertain_allergens")) or any(
        h.uncertain or h.confidence == "uncertain" for h in multi_res.allergens.values()
    )
    if has_any_uncertain and multi_res.verification_state == VerificationState.VERIFIED:
        multi_res.verification_state = VerificationState.PARTLY_VERIFIED
        multi_res.state_reason = "Some low-confidence words may be allergens. Please inspect packaging."

    base["ocr_confidence"] = round(mean_box_conf, 4)
    base["readability_score"] = round(best_read_score, 2)
    base["multilingual"] = multi_res.to_dict()
    base["selected_language"] = label_lang if label_lang != "auto" else None
    base["detected_language"] = multi_res.detected_language
    base["language_confidence"] = multi_res.language_confidence
    base["recognition_score"] = multi_res.recognition_score
    base["verification_state"] = multi_res.verification_state.value
    base["state_reason"] = multi_res.state_reason
    base["safe_verdict_allowed"] = multi_res.safe_verdict_allowed
    base["translated_text"] = multi_res.translated_text
    base["translation_engine"] = multi_res.translation_engine
    base["fused_allergens"] = {k: v.to_dict() for k, v in multi_res.allergens.items()}

    if multi_res.verification_state == VerificationState.COULD_NOT_VERIFY:
        warnings.append(f"Could not verify ingredients: {multi_res.state_reason}")

    if multi_res.detected_language != "en" and multi_res.translated_text:
        base["english_translated_text"] = multi_res.translated_text

    base["scan_seconds"] = round(time.time() - t_start, 2)
    return base


def merge_scan_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pure, order-independent multi-photo merge (B-H1):
      - Unions ingredient lists, allergen statements, and matched-product texts across ALL photos.
      - Re-runs multilingual fusion ONCE on the merged text.
      - Uses lowest OCR confidence and worst per-photo verification state.
      - Any failed/COULD_NOT_VERIFY photo alongside readable photos -> PARTLY_VERIFIED naming that photo.
      - Tags every matched product with `source_photo_index`, sets `mode="merged"`, keeps `per_photo`.
    """
    if not results:
        return make_scan_result(
            success=False,
            mode="merged",
            error="No photos provided.",
            verification_state=VerificationState.COULD_NOT_VERIFY.value,
            state_reason="No photos provided.",
            safe_verdict_allowed=False,
        )

    ok_pairs = [(idx, r) for idx, r in enumerate(results) if r.get("success")]
    failed_indices = [idx for idx, r in enumerate(results) if not r.get("success")]

    if not ok_pairs:
        err = "; ".join(r.get("error", "") for r in results if r.get("error")) or "No text read."
        return make_scan_result(
            success=False,
            mode="merged",
            error=err,
            warnings=sorted(set(w for r in results for w in r.get("warnings", []))),
            per_photo=list(results),
            verification_state=VerificationState.COULD_NOT_VERIFY.value,
            state_reason=err,
            safe_verdict_allowed=False,
            scan_seconds=round(sum(float(r.get("scan_seconds") or 0.0) for r in results), 2),
        )

    # Order-independent text union: collect every distinct text chunk (ingredients_text + cleaned_text + matched product text)
    # and sort canonically so [A, B] and [B, A] produce the EXACT same merged text & allergen set!
    text_chunks: Set[str] = set()
    all_matched_products: List[Dict[str, Any]] = []
    all_barcodes: Set[str] = set()
    all_uncertain: Set[str] = set()
    all_low_conf: Set[str] = set()
    all_warnings: Set[str] = set()
    all_corrections: List[Dict[str, str]] = []
    confs: List[float] = []
    reads: List[float] = []
    cnv_photo_nums: List[int] = []

    for idx, r in enumerate(results):
        for w in r.get("warnings", []):
            all_warnings.add(w)
        for b in r.get("barcodes", []):
            all_barcodes.add(b)
        if not r.get("success"):
            cnv_photo_nums.append(idx + 1)
            continue
        if r.get("verification_state") == VerificationState.COULD_NOT_VERIFY.value:
            cnv_photo_nums.append(idx + 1)
        for field_name in ("ingredients_text", "cleaned_text"):
            val = (r.get(field_name) or "").strip()
            if val:
                text_chunks.add(val)
        for mp in r.get("matched_products", []):
            tagged_mp = {**mp, "source_photo_index": idx}
            all_matched_products.append(tagged_mp)
            mp_txt = (mp.get("text") or "").strip()
            if mp_txt:
                text_chunks.add(mp_txt)
        for u in r.get("uncertain_allergens", []):
            all_uncertain.add(u)
        for lw in r.get("low_confidence_words", []):
            all_low_conf.add(lw)
        for corr in r.get("corrections", []):
            if corr not in all_corrections:
                all_corrections.append(corr)
        if r.get("ocr_confidence") is not None and float(r.get("ocr_confidence") or 0.0) > 0:
            confs.append(float(r["ocr_confidence"]))
        if r.get("readability_score") is not None and float(r.get("readability_score") or 0.0) > 0:
            reads.append(float(r["readability_score"]))

    # Sort chunks deterministically for pure order independence
    sorted_chunks = sorted(text_chunks)
    merged_text = "\n".join(sorted_chunks)

    merged_allergens = _allergen_set(merged_text)
    uncertain = sorted(all_uncertain - merged_allergens)
    uncertain_trace = (
        f"May contain traces of {', '.join(a.replace('_', ' ') for a in uncertain)} "
        f"(low-confidence photo reading, please verify)."
        if uncertain else ""
    )

    lowest_conf = min(confs) if confs else None
    lowest_read = min(reads) if reads else None

    # Pick common selected_language if all ok photos share one
    sel_langs = {r.get("selected_language") for _, r in ok_pairs if r.get("selected_language")}
    selected_lang = next(iter(sel_langs)) if len(sel_langs) == 1 else None

    # Re-run fusion ONCE on the merged text
    multi_res = analyze_multilingual_label(
        text=merged_text,
        selected_language=selected_lang,
        ocr_confidence=lowest_conf,
        source="photo",
        readability=lowest_read,
    )

    # Worst per-photo state rule (B-H1)
    state = multi_res.verification_state
    state_reason = multi_res.state_reason
    safe_allowed = multi_res.safe_verdict_allowed

    if cnv_photo_nums:
        photo_list = ", ".join(f"photo {n}" for n in sorted(set(cnv_photo_nums)))
        cnv_msg = f"Could not verify {photo_list}; remaining photo(s) were combined. Please inspect packaging."
        all_warnings.add(cnv_msg)
        if state == VerificationState.VERIFIED:
            state = VerificationState.PARTLY_VERIFIED
        state_reason = cnv_msg if state == VerificationState.PARTLY_VERIFIED else f"{cnv_msg} {state_reason}"
    elif any(r.get("verification_state") == VerificationState.PARTLY_VERIFIED.value for _, r in ok_pairs) and state == VerificationState.VERIFIED:
        state = VerificationState.PARTLY_VERIFIED
        state_reason = "One or more photos were only partly verified. Please inspect packaging."
    if uncertain and state == VerificationState.VERIFIED:
        state = VerificationState.PARTLY_VERIFIED
        state_reason = "Some low-confidence words may be allergens. Please inspect packaging."

    # Sort matched_products deterministically by (-match_score, name)
    all_matched_products.sort(key=lambda m: (-float(m.get("match_score") or 0.0), str(m.get("name") or "")))

    merged = make_scan_result(
        success=True,
        mode="merged",
        ingredients_text=merged_text,
        cleaned_text=merged_text,
        raw_text=merged_text,
        uncertain_allergens=uncertain,
        uncertain_trace_text=uncertain_trace,
        warnings=sorted(all_warnings),
        barcodes=sorted(all_barcodes),
        matched_products=all_matched_products,
        boxes_count=sum(int(r.get("boxes_count") or 0) for _, r in ok_pairs),
        corrections=all_corrections[:30],
        low_confidence_words=sorted(all_low_conf)[:15],
        ocr_confidence=round(lowest_conf, 4) if lowest_conf is not None else 0.0,
        readability_score=round(lowest_read, 2) if lowest_read is not None else 0.0,
        multilingual=multi_res.to_dict(),
        selected_language=selected_lang,
        detected_language=multi_res.detected_language,
        language_confidence=multi_res.language_confidence,
        recognition_score=multi_res.recognition_score,
        verification_state=state.value,
        state_reason=state_reason,
        safe_verdict_allowed=safe_allowed,
        translated_text=multi_res.translated_text,
        translation_engine=multi_res.translation_engine,
        fused_allergens={k: v.to_dict() for k, v in multi_res.allergens.items()},
        per_photo=list(results),
        scan_seconds=round(sum(float(r.get("scan_seconds") or 0.0) for r in results), 2),
        auto_load_product=False,  # App MUST load merged `ingredients_text`, never one photo's product alone!
    )
    merged["photos_scanned"] = len(results)
    merged["photos_read"] = len(ok_pairs)
    return merged
