"""
Internet food and recipe ingredient fetcher for general foods and dishes (v3 — Phase 8).

Fixes:
  - A-H7: Removes fabricated "General Ingredient Estimate" fallback; strict online relevance
          & EXPECTED_CORE checks; protein-variant templates (biryani, pad thai, chow mein);
          8s overall monotonic deadline, <=3s per-call timeout, 1 MB streaming cap, LRU + 24h disk cache.
  - B-M16: Token-boundary contiguous longest-key template matching, restricted `cream of (...)` soups,
           non-dish blocklist (`spice`, `mix`, `powder`, `tartar`, `syrup`, `fries`, `chips`, `cone`, ...).
  - B-L9: `parse_off` strips only `^[a-z]{2,3}:` per tag, strips before `or` for `ingredients_text_en`,
          handles `traces` as `str`, `list`, or `None`, and ranks English hits first for English queries.
  - C-M8: Dietary-override guard (`vegan`, `dairy-free`, `non-dairy`, `egg-free`, `gluten-free`, `nut-free`,
          `vegetarian`) never returns standard omnivore/dairy/wheat templates; guards `query_themealdb("   ")`.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

HEADERS = {
    "User-Agent": "AllerScan/3.0 (Student Project; Contact: contact@allerscan.local)"
}

OVERALL_DEADLINE_SECONDS = 8.0
PER_CALL_TIMEOUT_SECONDS = 3.0
MAX_RESPONSE_BYTES = 1_048_576  # 1 MB streaming cap
CACHE_TTL_SECONDS = 24 * 3600   # 24h on-disk cache TTL
CACHE_MAX_MEMORY = 128
CACHE_FILE = Path(__file__).resolve().parent.parent / "data" / ".food_fetcher_cache.json"

_MEM_CACHE: OrderedDict[str, Tuple[float, Dict[str, Any]]] = OrderedDict()

# ---------------------------------------------------------------------------
# Curated culinary dishes (all 15 existing dishes preserved + protein variants)
# ---------------------------------------------------------------------------
CULINARY_DISHES: Dict[str, Any] = {
    "biryani": {
        "chicken": "Chicken, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, green chillies, mint, coriander, cumin, cardamom, cinnamon, cloves, bay leaf, saffron, turmeric, garam masala, salt, cooking oil.",
        "beef": "Beef, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, green chillies, mint, coriander, cumin, cardamom, cinnamon, cloves, bay leaf, saffron, turmeric, garam masala, salt, cooking oil.",
        "mutton": "Mutton (goat/lamb), basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, salt, cooking oil.",
        "lamb": "Lamb, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, salt, cooking oil.",
        "egg": "Boiled eggs, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, turmeric, salt, cooking oil.",
        "paneer": "Paneer cheese (cow milk), basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, turmeric, salt, cooking oil.",
        "fish": "Fish fillet, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, turmeric, salt, cooking oil.",
        "prawn": "Prawns (crustaceans), basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, turmeric, salt, cooking oil.",
        "shrimp": "Shrimp (crustaceans), basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, turmeric, salt, cooking oil.",
        "vegetable": "Basmati rice, potatoes, carrots, green peas, green beans, cauliflower, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, mint, coriander, cumin, cardamom, cinnamon, salt, cooking oil.",
        "tofu": "Tofu (soybeans), basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, salt, cooking oil.",
        "duck": "Duck, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, salt, cooking oil.",
        "turkey": "Turkey, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, salt, cooking oil.",
        "default": "Basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, salt, cooking oil.",
        "_base": "{protein}, basmati rice, plain yogurt (cow milk), ghee (clarified butter), onions, garlic, ginger, tomato, mint, coriander, cumin, cardamom, cinnamon, cloves, saffron, salt, cooking oil.",
    },
    "chow mein": {
        "chicken": "Chicken breast, egg noodles (wheat flour, chicken egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), oyster sauce, sesame oil, garlic, vegetable oil, black pepper.",
        "beef": "Beef strips, egg noodles (wheat flour, chicken egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), oyster sauce, sesame oil, garlic, vegetable oil, black pepper.",
        "shrimp": "Shrimp (crustaceans), egg noodles (wheat flour, chicken egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), oyster sauce, sesame oil, garlic, vegetable oil, black pepper.",
        "prawn": "Prawns (crustaceans), egg noodles (wheat flour, chicken egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), oyster sauce, sesame oil, garlic, vegetable oil, black pepper.",
        "pork": "Pork, egg noodles (wheat flour, chicken egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), oyster sauce, sesame oil, garlic, vegetable oil, black pepper.",
        "tofu": "Tofu (soybeans), egg noodles (wheat flour, egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), sesame oil, garlic, vegetable oil, black pepper.",
        "egg": "Egg, egg noodles (wheat flour, egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), sesame oil, garlic, vegetable oil, black pepper.",
        "vegetable": "Egg noodles (wheat flour, egg), bok choy, cabbage, carrots, celery, bell pepper, green onions, bean sprouts, soy sauce (soybeans, wheat), sesame oil, garlic, vegetable oil, white pepper.",
        "default": "Egg noodles (wheat flour, chicken egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), oyster sauce, sesame oil, garlic, vegetable oil, black pepper.",
        "_base": "{protein}, egg noodles (wheat flour, chicken egg), cabbage, carrots, celery, green onions, bean sprouts, soy sauce (soybeans, wheat), sesame oil, garlic, vegetable oil, black pepper.",
    },
    "pad thai": {
        "tofu": "Rice noodles, tofu (soybeans), egg, bean sprouts, crushed peanuts, tamarind paste, soy sauce (soybeans, wheat), garlic, shallots, palm sugar, lime, chili pepper, vegetable oil.",
        "shrimp": "Rice noodles, shrimp (crustaceans), egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper, vegetable oil.",
        "prawn": "Rice noodles, prawns (crustaceans), egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper, vegetable oil.",
        "chicken": "Rice noodles, chicken, egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper, vegetable oil.",
        "beef": "Rice noodles, beef, egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper, vegetable oil.",
        "pork": "Rice noodles, pork, egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper, vegetable oil.",
        "vegetable": "Rice noodles, mixed vegetables, tofu (soybeans), egg, bean sprouts, crushed peanuts, tamarind paste, soy sauce (soybeans, wheat), garlic, shallots, palm sugar, lime, chili pepper.",
        "egg": "Rice noodles, egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper, vegetable oil.",
        "default": "Rice noodles, tofu (soybeans), shrimp (crustaceans) or chicken, chicken egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper.",
        "_base": "Rice noodles, {protein}, chicken egg, bean sprouts, crushed peanuts, tamarind paste, fish sauce (anchovy), garlic, shallots, palm sugar, lime, chili pepper.",
    },
    "granola bar": "Whole grain rolled oats, almonds, cashews, honey, brown sugar, peanut butter, puffed rice, canola oil, sea salt, vanilla extract. May contain traces of cow milk, wheat and sesame seeds.",
    "granola": "Rolled oats, almonds, pecans, sunflower seeds, pumpkin seeds, honey, maple syrup, coconut oil, cinnamon, sea salt.",
    "cream soup": {
        "mushroom": "Mushrooms, heavy cream (cow milk), whole milk, butter (cow milk), wheat flour (roux), onion, garlic, vegetable broth, celery, thyme, salt, black pepper.",
        "chicken": "Chicken breast, heavy cream (cow milk), whole milk, chicken broth, butter (cow milk), wheat flour (roux), celery, carrots, onion, garlic, salt, black pepper.",
        "tomato": "Tomatoes, heavy cream (cow milk), whole milk, butter (cow milk), wheat flour, vegetable broth, onion, garlic, basil, sugar, salt, black pepper.",
        "celery": "Celery, heavy cream (cow milk), whole milk, butter (cow milk), wheat flour (roux), vegetable broth, onion, garlic, salt, black pepper.",
        "broccoli": "Broccoli, cheddar cheese (cow milk), heavy cream (cow milk), whole milk, butter (cow milk), wheat flour, vegetable broth, onion, garlic, salt, black pepper.",
        "asparagus": "Asparagus, heavy cream (cow milk), whole milk, butter (cow milk), wheat flour (roux), vegetable broth, onion, garlic, salt, black pepper.",
        "potato": "Potatoes, heavy cream (cow milk), whole milk, butter (cow milk), wheat flour (roux), vegetable broth, onion, garlic, celery, salt, black pepper.",
        "onion": "Onions, heavy cream (cow milk), whole milk, butter (cow milk), wheat flour (roux), vegetable broth, garlic, thyme, salt, black pepper.",
        "leek": "Leeks, potatoes, heavy cream (cow milk), whole milk, butter (cow milk), wheat flour (roux), vegetable broth, garlic, salt, black pepper.",
        "default": "Heavy cream (cow milk), whole milk, butter (cow milk), wheat flour (roux), vegetable or chicken broth, celery, onion, garlic, salt, black pepper.",
    },
    "carbonara": "Spaghetti (durum wheat semolina), pancetta or guanciale (pork), egg yolks (chicken egg), pecorino romano cheese (sheep milk), parmesan cheese (cow milk), black pepper, salt.",
    "hummus": "Cooked chickpeas, tahini (sesame seeds), lemon juice, garlic, extra virgin olive oil, cumin, sea salt.",
    "falafel": "Dried chickpeas, fava beans, onions, parsley, coriander (cilantro), garlic, cumin, coriander seeds, wheat flour, baking powder, salt, vegetable oil for frying.",
    "caesar salad": "Romaine lettuce, parmesan cheese (cow milk), croutons (wheat flour), caesar dressing (anchovy, chicken egg yolk, olive oil, garlic, dijon mustard, lemon juice), black pepper.",
    "pancake": "Wheat flour, cow milk, chicken egg, butter (cow milk), sugar, baking powder, salt, vanilla extract, maple syrup.",
    "waffle": "Wheat flour, cow milk, chicken egg, melted butter (cow milk), sugar, baking powder, salt, vanilla extract.",
    "lasagna": "Lasagna pasta sheets (wheat flour, egg), ground beef, tomato sauce, mozzarella cheese (cow milk), ricotta cheese (cow milk), parmesan cheese (cow milk), onion, garlic, olive oil, basil, salt, black pepper.",
    "clam chowder": "Clams (mollusc), potatoes, heavy cream (cow milk), whole milk, butter (cow milk), bacon (pork), celery, onion, wheat flour, clam broth, thyme, black pepper.",
    "apple pie": "Apples, wheat flour (pastry crust), butter (cow milk), sugar, brown sugar, cinnamon, nutmeg, lemon juice, salt, egg wash (chicken egg).",
}

# B-M16 & C-M8: Non-dish suffix/prefix block list (ingredient/condiment/side, NOT dish template)
NON_DISH_BLOCKLIST = {
    "spice", "spices", "seasoning", "seasonings", "mix", "powder", "extract",
    "essence", "flavour", "flavor", "flavouring", "flavoring", "syrup", "tartar",
    "starter", "kit", "filling", "fries", "chips", "cone", "cones",
}

# C-M8: Dietary modifiers — never silently serve standard omnivore/dairy/wheat templates
DIETARY_OVERRIDE_RE = re.compile(
    r"\b(?:vegan|dairy[\s\-]?free|non[\s\-]?dairy|egg[\s\-]?free|gluten[\s\-]?free|nut[\s\-]?free|vegetarian|plant[\s\-]?based)\b",
    re.I,
)

# B-M16: Only these specific "cream of <soup>" variants match the cream soup template
CREAM_OF_SOUP_KINDS = {
    "mushroom", "chicken", "tomato", "celery", "broccoli",
    "asparagus", "potato", "onion", "leek",
}

# 12.2: Expected core ingredient hints for online recipe relevance validation
EXPECTED_CORE: Dict[str, Tuple[str, ...]] = {
    "pizza": ("wheat", "flour", "dough", "crust"),
    "sushi": ("fish", "salmon", "tuna", "shrimp", "crab", "prawn", "eel", "rice", "nori"),
    "pasta": ("wheat", "flour", "semolina", "pasta", "spaghetti", "penne", "macaroni", "noodle"),
    "spaghetti": ("wheat", "flour", "semolina", "pasta", "spaghetti"),
    "bread": ("wheat", "flour", "rye", "barley", "dough"),
    "omelette": ("egg", "eggs"),
    "omelet": ("egg", "eggs"),
    "cheesecake": ("cheese", "cream", "milk"),
    "lasagna": ("pasta", "lasagna", "wheat", "flour", "noodle"),
    "pancake": ("flour", "wheat", "egg", "milk"),
}

_QUERY_STOPWORDS = {"a", "an", "the", "of", "with", "and", "in", "on", "for", "style", "recipe", "homemade", "classic", "traditional", "easy", "best"}

# Protein alias normalization for template variant selection (12.3)
_PROTEIN_TOKENS = [
    ("prawn", "prawn"), ("prawns", "prawn"),
    ("shrimp", "shrimp"), ("shrimps", "shrimp"),
    ("chicken", "chicken"),
    ("beef", "beef"),
    ("mutton", "mutton"), ("goat", "mutton"),
    ("lamb", "lamb"),
    ("pork", "pork"),
    ("egg", "egg"), ("eggs", "egg"),
    ("paneer", "paneer"),
    ("fish", "fish"),
    ("tofu", "tofu"),
    ("duck", "duck"),
    ("turkey", "turkey"),
    ("vegetable", "vegetable"), ("vegetables", "vegetable"), ("veg", "vegetable"), ("veggie", "vegetable"),
]


def normalize_query(query: str) -> str:
    """Normalize common food spelling variations and typos."""
    q = (query or "").lower().strip()
    q = re.sub(r"\bbiriyani\b|\bbiryani\b|\bberiyani\b", "biryani", q)
    q = re.sub(r"\bchawmin\b|\bchaumin\b|\bchowmein\b|\bchow min\b|\bchaw min\b", "chow mein", q)
    q = re.sub(r"\bgranola bars\b", "granola bar", q)
    q = re.sub(r"\bpancakes\b", "pancake", q)
    q = re.sub(r"\bwaffles\b", "waffle", q)
    q = re.sub(r"\bcreamy soup\b|\bcreamed soup\b", "cream soup", q)
    return q


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _has_contiguous_tokens(haystack: List[str], needle: List[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i:i + n] == needle:
            return True
    return False


def _clean_wikitext(wt: str) -> str:
    """Remove wikitext formatting and extract clean ingredients."""
    wt = re.sub(r"<!--.*?-->", "", wt, flags=re.S)
    wt = re.sub(r"\{\{.*?\}\}", "", wt, flags=re.S)
    wt = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", wt)
    wt = re.sub(r"<ref[^>]*>.*?</ref>", "", wt, flags=re.S)
    wt = re.sub(r"<[^>]+>", "", wt)
    return wt.strip()


# ---------------------------------------------------------------------------
# Cache helpers (in-memory LRU + 24h on-disk JSON cache, 12.4)
# ---------------------------------------------------------------------------
def clear_fetch_cache() -> None:
    _MEM_CACHE.clear()
    try:
        if CACHE_FILE.exists():
            CACHE_FILE.unlink()
    except OSError:
        pass


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    now = time.time()
    if key in _MEM_CACHE:
        ts, val = _MEM_CACHE[key]
        if now - ts <= CACHE_TTL_SECONDS:
            _MEM_CACHE.move_to_end(key)
            return dict(val)
        _MEM_CACHE.pop(key, None)
    if CACHE_FILE.exists():
        try:
            disk = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            entry = disk.get(key)
            if isinstance(entry, dict) and now - float(entry.get("ts", 0)) <= CACHE_TTL_SECONDS:
                val = entry["val"]
                _MEM_CACHE[key] = (float(entry["ts"]), val)
                if len(_MEM_CACHE) > CACHE_MAX_MEMORY:
                    _MEM_CACHE.popitem(last=False)
                return dict(val)
        except Exception:
            pass
    return None


def _cache_put(key: str, val: Dict[str, Any]) -> None:
    now = time.time()
    _MEM_CACHE[key] = (now, dict(val))
    _MEM_CACHE.move_to_end(key)
    while len(_MEM_CACHE) > CACHE_MAX_MEMORY:
        _MEM_CACHE.popitem(last=False)
    try:
        disk: Dict[str, Any] = {}
        if CACHE_FILE.exists():
            try:
                disk = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            except Exception:
                disk = {}
        # Prune expired entries
        disk = {k: v for k, v in disk.items() if isinstance(v, dict) and now - float(v.get("ts", 0)) <= CACHE_TTL_SECONDS}
        disk[key] = {"ts": now, "val": val}
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(disk, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Streaming HTTP JSON fetch with overall deadline + <=3s per call + 1 MB cap (12.4)
# ---------------------------------------------------------------------------
def _fetch_json(url: str, *, deadline: Optional[float] = None, headers: Optional[Dict[str, str]] = None) -> Optional[Any]:
    now = time.monotonic()
    if deadline is not None:
        remaining = deadline - now
        if remaining <= 0.05:
            return None
        timeout = min(PER_CALL_TIMEOUT_SECONDS, remaining)
    else:
        timeout = PER_CALL_TIMEOUT_SECONDS

    req = urllib.request.Request(url, headers=headers or HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            chunks: List[bytes] = []
            total = 0
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                chunk = resp.read(32768)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    return None
                chunks.append(chunk)
            raw = b"".join(chunks)
            return json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 12.2: Online hit relevance & EXPECTED_CORE validator
# ---------------------------------------------------------------------------
def is_relevant_online_hit(query: str, title: str, ingredients_text: str) -> bool:
    """
    Accept an online hit ONLY if:
      1. Query has >= 2 non-space chars and non-stopword tokens.
      2. Every non-stopword token of `query` appears in `title` (exact token or fuzzy >= 85).
      3. If query mentions a dish in EXPECTED_CORE, `ingredients_text` contains at least one core word.
    """
    q_clean = (query or "").strip()
    if len(q_clean) < 2 or not title or not ingredients_text:
        return False
    q_toks = [t for t in _tokens(q_clean) if t not in _QUERY_STOPWORDS]
    if not q_toks:
        return False
    t_toks = _tokens(title)
    if not t_toks:
        return False
    for qt in q_toks:
        if qt in t_toks:
            continue
        # Allow plural/singular or fuzzy >= 85 against any title token
        if not any(fuzz.ratio(qt, tt) >= 85 for tt in t_toks):
            return False

    # EXPECTED_CORE check
    ing_low = ingredients_text.lower()
    for dish_k, core_words in EXPECTED_CORE.items():
        if dish_k in q_toks or dish_k in q_clean.lower():
            if not any(re.search(rf"\b{re.escape(cw)}\b", ing_low) for cw in core_words):
                return False
    return True


def _format_online_source(src_label: str) -> str:
    return f"Online recipe (unverified) — {src_label}. Recipes vary. Confirm with the restaurant or maker."


# ---------------------------------------------------------------------------
# Online providers
# ---------------------------------------------------------------------------
def query_wikibooks(query: str, *, deadline: Optional[float] = None) -> Optional[dict]:
    """Query Wikibooks Cookbook for recipe ingredients with deduped terms & relevance check."""
    norm = normalize_query(query)
    if len(norm) < 2:
        return None
    search_terms = list(dict.fromkeys(t for t in (query.strip(), norm) if t))

    for term in search_terms:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        search_url = (
            f"https://en.wikibooks.org/w/api.php?action=opensearch&search=Cookbook:"
            f"{urllib.parse.quote(term)}&limit=3&format=json"
        )
        data = _fetch_json(search_url, deadline=deadline)
        if not isinstance(data, list) or len(data) < 2:
            continue
        titles = data[1] or []
        for title in titles:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            parse_url = (
                f"https://en.wikibooks.org/w/api.php?action=parse&page="
                f"{urllib.parse.quote(title)}&prop=wikitext&format=json"
            )
            p_data = _fetch_json(parse_url, deadline=deadline)
            if not isinstance(p_data, dict):
                continue
            wt = p_data.get("parse", {}).get("wikitext", {}).get("*", "")
            m = re.search(r"==\s*Ingredients\s*==\s*(.*?)(?:==|\Z)", wt, re.S | re.I)
            if not m:
                continue
            lines = []
            for line in m.group(1).splitlines():
                line = line.strip()
                if line.startswith("*"):
                    cl = _clean_wikitext(line[1:])
                    if cl and len(cl) > 2:
                        lines.append(cl)
            if len(lines) >= 3:
                page_name = title.replace("Cookbook:", "").strip()
                ing_txt = ", ".join(lines) + "."
                if is_relevant_online_hit(query, page_name, ing_txt):
                    return {
                        "success": True,
                        "food_name": page_name,
                        "ingredients_text": ing_txt,
                        "source": _format_online_source(f"Wikibooks Cookbook ({page_name})"),
                        "unverified_online": True,
                    }
    return None


def query_wikipedia(query: str, *, deadline: Optional[float] = None) -> Optional[dict]:
    """Query Wikipedia for main ingredients with deduped terms & relevance check."""
    norm = normalize_query(query)
    if len(norm) < 2:
        return None
    for q in list(dict.fromkeys(t for t in (query.strip(), norm) if t)):
        if deadline is not None and time.monotonic() >= deadline:
            return None
        url = (
            f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts|revisions&rvprop=content&"
            f"rvslots=main&exintro=1&explaintext=1&titles={urllib.parse.quote(q)}&format=json&redirects=1"
        )
        d = _fetch_json(url, deadline=deadline)
        if not isinstance(d, dict):
            continue
        pages = d.get("query", {}).get("pages", {})
        if not pages:
            continue
        p = next(iter(pages.values()))
        if not isinstance(p, dict) or "missing" in p:
            continue
        title = p.get("title", query)
        content = p.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("*", "")
        m = re.search(r"main_ingredient\s*=\s*([^|\n]+)", content, re.I)
        if m:
            main_ing = _clean_wikitext(m.group(1))
            if len(main_ing) > 3 and is_relevant_online_hit(query, title, main_ing):
                return {
                    "success": True,
                    "food_name": title,
                    "ingredients_text": main_ing,
                    "source": _format_online_source(f"Wikipedia ({title})"),
                    "unverified_online": True,
                }
    return None


def query_themealdb(query: str, *, deadline: Optional[float] = None) -> Optional[dict]:
    """Query TheMealDB for dish ingredients with empty-input guard (C-M8) & relevance check (12.2)."""
    norm = normalize_query(query)
    toks = norm.split()
    # C-M8: Guard empty/whitespace input against IndexError
    if not toks or len(norm) < 2:
        return None

    queries = list(dict.fromkeys([norm, toks[-1], toks[0]]))
    for q in queries:
        if len(q) < 2:
            continue
        if deadline is not None and time.monotonic() >= deadline:
            return None
        url = f"https://www.themealdb.com/api/json/v1/1/search.php?s={urllib.parse.quote(q)}"
        d = _fetch_json(url, deadline=deadline, headers={"User-Agent": "Mozilla/5.0"})
        if not isinstance(d, dict):
            continue
        meals = d.get("meals")
        if not meals:
            continue
        for m in meals:
            meal_name = str(m.get("strMeal") or "").strip()
            ings = []
            for i in range(1, 21):
                ing = (m.get(f"strIngredient{i}") or "").strip()
                measure = (m.get(f"strMeasure{i}") or "").strip()
                if ing:
                    item = f"{measure} {ing}".strip() if measure else ing
                    ings.append(item)
            if not ings:
                continue
            ing_txt = ", ".join(ings) + "."
            if is_relevant_online_hit(query, meal_name, ing_txt):
                return {
                    "success": True,
                    "food_name": meal_name or query.title(),
                    "ingredients_text": ing_txt,
                    "source": _format_online_source(f"TheMealDB ({meal_name})"),
                    "unverified_online": True,
                }
    return None


# ---------------------------------------------------------------------------
# Curated Template Resolver (12.3, 12.6 B-M16, 12.8 C-M8)
# ---------------------------------------------------------------------------
def _detect_protein_for_dish(q_toks: List[str], dish_toks: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """
    Detect explicit protein token in `q_toks` outside `dish_toks`.
    Returns `(known_variant_key, raw_other_protein_word)`.
    """
    tok_set = set(q_toks)
    for raw_w, canon_p in _PROTEIN_TOKENS:
        if raw_w in tok_set and raw_w not in dish_toks:
            return canon_p, raw_w
    # Any remaining non-stopword descriptor before the dish name (e.g. 'rabbit biryani', 'crab pad thai')
    leftover = [t for t in q_toks if t not in dish_toks and t not in _QUERY_STOPWORDS and len(t) >= 3]
    if leftover:
        return None, leftover[0]
    return None, None


def resolve_culinary_template(query: str) -> Optional[dict]:
    """
    Resolve recipe from the curated culinary dish database using:
      - Dietary-override guard (C-M8): vegan/dairy-free/non-dairy/egg-free/gluten-free/nut-free/vegetarian
        never return standard omnivore/dairy/wheat templates!
      - Non-dish blocklist (B-M16, C-M8): spice/mix/powder/tartar/syrup/fries/chips/cone/... blocked!
      - Token-boundary contiguous longest-key matching (B-M16).
      - Restricted `cream of (<soup>)` matching (B-M16).
      - Protein-aware variants for biryani, pad thai, chow mein (12.3).
    """
    q = normalize_query(query)
    q_toks = _tokens(q)
    if not q_toks:
        return None

    # C-M8: Dietary-override guard
    if DIETARY_OVERRIDE_RE.search(q):
        return None

    # B-M16 & C-M8: Non-dish ingredient/condiment/side blocklist
    if set(q_toks) & NON_DISH_BLOCKLIST:
        return None

    # 1. Cream soup / restricted "cream of (<soup>)" matching (B-M16)
    if _has_contiguous_tokens(q_toks, ["cream", "soup"]):
        sub = "default"
        for kind in CREAM_OF_SOUP_KINDS:
            if kind in q_toks:
                sub = kind
                break
        ing = CULINARY_DISHES["cream soup"][sub]
        name = f"Cream of {sub.title()} Soup" if sub != "default" else "Traditional Cream Soup"
        return {
            "success": True,
            "food_name": name,
            "ingredients_text": ing,
            "source": f"General Culinary Knowledge Base ({name})",
        }

    m_cream_of = re.search(r"\bcream\s+of\s+([a-z]+)\b", q)
    if m_cream_of:
        kind = m_cream_of.group(1)
        if kind in CREAM_OF_SOUP_KINDS:
            ing = CULINARY_DISHES["cream soup"][kind]
            name = f"Cream of {kind.title()} Soup"
            return {
                "success": True,
                "food_name": name,
                "ingredients_text": ing,
                "source": f"General Culinary Knowledge Base ({name})",
            }
        # 'cream of tartar', 'cream of rice', 'cream of coconut' -> NOT cream soup!
        return None

    # 2. Longest-key contiguous token-boundary matching across all dishes
    sorted_keys = sorted(CULINARY_DISHES.keys(), key=lambda k: (-len(_tokens(k)), -len(k)))
    for key in sorted_keys:
        if key == "cream soup":
            continue
        key_toks = _tokens(key)
        if not _has_contiguous_tokens(q_toks, key_toks):
            continue
        val = CULINARY_DISHES[key]
        if isinstance(val, dict):
            known_p, other_p = _detect_protein_for_dish(q_toks, key_toks)
            if known_p and known_p in val:
                ing = val[known_p]
                name = f"{known_p.title()} {key.title()}"
            elif other_p and "_base" in val:
                ing = val["_base"].format(protein=other_p.title())
                name = f"{other_p.title()} {key.title()}"
            else:
                ing = val["default"]
                name = key.title()
            return {
                "success": True,
                "food_name": name,
                "ingredients_text": ing,
                "source": f"General Culinary Knowledge Base ({name})",
            }
        if isinstance(val, str):
            return {
                "success": True,
                "food_name": key.title(),
                "ingredients_text": val,
                "source": f"General Culinary Knowledge Base ({key.title()})",
            }

    return None


def fetch_general_food_ingredients(query: str, *, deadline_seconds: float = OVERALL_DEADLINE_SECONDS) -> dict:
    """
    Fetch and parse typical ingredients for a general food or dish.
    Checks curated templates, cache, then Wikibooks / TheMealDB / Wikipedia within one
    overall monotonic deadline. NEVER invents a fabricated "General Ingredient Estimate" (A-H7).
    """
    clean_q = (query or "").strip()
    if len(clean_q) < 2 or len(clean_q) > 120:
        return {
            "success": False,
            "error": f"I couldn't find reliable ingredients for '{clean_q[:60]}'. Type the ingredients in the box.",
            "food_name": clean_q,
            "ingredients_text": "",
            "source": "",
        }

    # 1. Curated template (network-free)
    template = resolve_culinary_template(clean_q)
    if template:
        return template

    # 2. Check cache (in-memory LRU + 24h on-disk JSON)
    cache_key = normalize_query(clean_q)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    # 3. Online sources under a shared monotonic deadline (default 8s, <=3s/call, <=1MB/resp)
    deadline = time.monotonic() + float(deadline_seconds)

    for fn in (query_wikibooks, query_themealdb, query_wikipedia):
        if time.monotonic() >= deadline:
            break
        hit = fn(clean_q, deadline=deadline)
        if hit and hit.get("success") and hit.get("ingredients_text"):
            _cache_put(cache_key, hit)
            return hit

    # 4. Honest failure — NEVER fabricate ingredients (A-H7)
    fail = {
        "success": False,
        "error": f"I couldn't find reliable ingredients for '{clean_q}'. Type the ingredients in the box.",
        "food_name": clean_q,
        "ingredients_text": "",
        "source": "",
    }
    _cache_put(cache_key, fail)
    return fail


# ---------------------------------------------------------------------------
# Open Food Facts response parser (B-L9, 12.5)
# ---------------------------------------------------------------------------
def _clean_off_traces(traces_raw: Any) -> str:
    """
    Normalize OFF `traces` (str, list, or None) stripping ONLY a leading 2-3 letter
    language prefix (`^[a-z]{2,3}:`) per comma-separated tag (B-L9).
    Never corrupts free text like 'gluten: wheat' into 'glut wheat'!
    """
    if not traces_raw:
        return ""
    if isinstance(traces_raw, list):
        raw_tags = [str(x) for x in traces_raw if x]
    else:
        raw_tags = str(traces_raw).split(",")
    cleaned = []
    for tag in raw_tags:
        t = re.sub(r"^[a-z]{2,3}:", "", tag.strip(), flags=re.I).strip()
        if t:
            cleaned.append(t)
    return ", ".join(cleaned)


def parse_off(data: dict, limit: int = 8, query_lang: str = "en") -> list:
    """
    Open Food Facts search response -> readable products.
    Fixes B-L9 & 12.5:
      - Strips whitespace BEFORE `or` so whitespace-only `ingredients_text_en` falls back to `ingredients_text`.
      - Handles `traces` as `str`, `list`, or `None` and strips only `^[a-z]{2,3}:` per tag.
      - Preserves `lang` and `countries` for UI display & multilingual routing.
      - For English queries (`query_lang="en"`), ranks English hits first, then by `scans` descending.
    """
    out = []
    seen = set()
    for p in (data or {}).get("products", []) or []:
        if not isinstance(p, dict):
            continue
        code = str(p.get("code") or "").strip()
        if code and code in seen:
            continue

        ing_en = (p.get("ingredients_text_en") or "").strip()
        ing_raw = (p.get("ingredients_text") or "").strip()
        ing = ing_en or ing_raw
        if not ing:
            continue

        traces = _clean_off_traces(p.get("traces"))
        text = ing
        if traces and "may contain" not in ing.lower() and "traces" not in ing.lower():
            text += f". May contain traces of {traces}."

        name = (p.get("product_name_en") or "").strip() or (p.get("product_name") or "").strip() or "Unnamed product"
        brand = (p.get("brands") or "").split(",")[0].strip()
        additives_tags = list(p.get("additives_tags") or [])
        prod_lang = (p.get("lang") or p.get("lc") or "").strip().lower()
        effective_lang = "en" if ing_en else (prod_lang or "auto")
        countries = (p.get("countries") or "").split(",")[0].strip()

        if code:
            seen.add(code)
        out.append({
            "code": code,
            "name": name,
            "brand": brand,
            "scans": int(p.get("unique_scans_n") or 0),
            "text": text,
            "additives_tags": additives_tags,
            "lang": effective_lang,
            "has_en": bool(ing_en),
            "countries": countries,
        })

    if query_lang == "en":
        out.sort(key=lambda r: (not (r["has_en"] or r["lang"] == "en"), -r["scans"]))
    else:
        out.sort(key=lambda r: -r["scans"])
    return out[:limit]
