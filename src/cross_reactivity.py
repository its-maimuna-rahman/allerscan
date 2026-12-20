"""
Cross-reactivity prior used by the data generator and by the feature builder.

P[a, b]  = probability that a person known to be allergic to `a` also reacts to `b`.
W[a, b]  = how strongly the SEVERITY of the two reactions moves together in one person
           (0 = independent, 1 = same severity). Derived from P: closely related foods
           share proteins, so a mild almond reaction implies a mild cashew reaction.
           By design, the diagonal P[a, a] = 0.0 and W[a, a] = 0.0: direct (in-profile)
           matches are handled separately from cross-reactivity.

Single source of truth (v3 / A-H10, A-M5, A-M6):
  * CROSS_LINK_THRESHOLD = 0.20  (shared across model display, pipeline features, drivers)
  * WEAK_LINK_MIN        = 0.05  (0.05 <= link < 0.20 -> weak-link warning wording)
  * The link matrix P is the single source of truth for clinical relatedness.
  * Every rule carries an explicit `evidence` tag: "cited" | "assumed" | "none"
    (group defaults are tagged "group_default"). See docs/cross_reactivity_evidence.md.

Where cited numbers come from:
  * Cox AL, Eigenmann PA, Sicherer SH. Clinical Relevance of Cross-Reactivity in Food Allergy.
    J Allergy Clin Immunol Pract. 2021 (PMC11250430 / Table 2 review ranges):
    milk -> goat/sheep/buffalo >90%, mare/donkey/camel milk ~4-6%, beef ~10%;
    peanut -> tree nuts 30-40% overall (~12% per individual nut), other legumes ~5%, lupin 4-29%;
    pistachio -> cashew >97%, cashew -> pistachio 34-83%; pecan -> walnut >97%, walnut -> pecan 75-91%;
    fish -> other fish ~50% (tuna/mackerel lower parvalbumin cross-reactivity vs cod ~30%, Kuehn et al.);
    wheat -> rye/barley ~20%, rice/oat/corn <5%; Rosaceae fruits ~50%; latex-fruit 30-50%.
  * Goetz DW, Whisman BA, Goetz AD. Cross-reactivity among edible nuts (Ann Allergy 2005):
    walnut/pecan/hazelnut and cashew/pistachio/Brazil nut/almond/hazelnut clusters.
  * Sicherer SH, Sampson HA / Tropomyosin reviews: crustacean-mollusc ~20-30%,
    crustacean-insects ~30-40%.
  * Birch pollen -> oral allergy syndrome (CMAJ): Rosaceae/Apiaceae/hazelnut PR-10 cluster.
Numbers not backed by a direct clinical rate are marked "assumed" or "none".
"""
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np

import allergen_kb as kb

KEYS = kb.all_allergens()
IDX = {k: i for i, k in enumerate(KEYS)}
K = len(KEYS)
OVERALL_PREVALENCE = 0.10          # overall food-allergy prevalence used for baseline reactivity

# Single shared thresholds (A-H10 / A-M5)
CROSS_LINK_THRESHOLD = 0.20
WEAK_LINK_MIN = 0.05

SAME_GROUP = {                     # default between two members of one food group (evidence="group_default")
    "tree_nut": 0.35, "seed": 0.12, "legume": 0.07, "cereal": 0.06, "meat": 0.15,
    "milk": 0.60, "fish": 0.50, "crustacean": 0.75, "mollusc": 0.40, "insect_other": 0.20,
    "fruit": 0.08, "vegetable": 0.08, "other_plant": 0.05,
}

PR10 = {"apple", "peach", "cherry", "pear", "apricot", "plum", "kiwi", "celery", "carrot",
        "hazelnut", "almond", "soybean", "peanut", "strawberry"}
ROSACEAE = {"apple", "peach", "pear", "plum", "cherry", "apricot", "strawberry", "raspberry",
            "almond"}
APIACEAE = {"celery", "carrot", "parsley", "parsnip", "fennel"}
LATEX_FRUIT = {"banana", "avocado", "kiwi", "papaya", "chestnut", "mango"}
RED_MEAT = {"beef", "pork", "lamb", "horse_meat"}

# Tree nuts excluding chestnut (chestnut is botanically Fagaceae / latex-fruit chitinase,
# not a seed-storage-protein nut; prevents invented sesame_seed -> chestnut 0.20 link, A-H10).
_TRUE_TREE_NUTS = tuple(k for k in kb.GROUPS["tree_nut"] if k != "chestnut")

# Each rule: (from_spec, to_spec, p, symmetric=True, evidence="none", source="")
# Evidence values: "cited" | "assumed" | "none"
# Directional rules set symmetric=False explicitly. Later rules override earlier ones.
RULE_RECORDS = [
    (PR10, PR10, 0.15, True, "cited", "Birch/Bet v 1 PR-10 OAS cluster (CMAJ)"),
    (ROSACEAE, ROSACEAE, 0.45, True, "cited", "Rosaceae fruits ~50% (PMC11250430 Table 2)"),
    (APIACEAE, APIACEAE, 0.40, True, "assumed", "Celery-carrot Apiaceae cluster (ASSUMED)"),
    ({"hazelnut"}, ROSACEAE | APIACEAE, 0.25, True, "assumed", "Pollen-food hazelnut cluster (ASSUMED)"),
    (LATEX_FRUIT, LATEX_FRUIT, 0.35, True, "cited", "Latex-fruit syndrome 30-50% (PMC11250430 Table 2)"),
    ({"melon"}, {"banana"}, 0.30, True, "none", "Uncited melon-banana profilin/ragweed link"),
    ({"mugwort"}, APIACEAE | {"mustard_seed", "sunflower_seed"}, 0.35, False, "assumed", "Celery-mugwort-spice syndrome (ASSUMED)"),
    ({"ragweed"}, {"melon", "banana"}, 0.35, False, "assumed", "Ragweed-melon-banana syndrome (ASSUMED)"),
    ({"tomato", "potato", "eggplant", "bell_pepper"}, {"tomato", "potato", "eggplant", "bell_pepper"}, 0.25, True, "none", "Solanaceae family (uncited)"),
    ({"onion", "garlic"}, {"onion", "garlic"}, 0.45, True, "assumed", "Allium family (ASSUMED)"),
    # legumes / peanut
    ({"peanut"}, {"lentil", "pea", "chickpea", "soybean", "green_bean", "mung_bean"}, 0.05, False, "cited", "Peanut -> other legumes ~5% (PMC11250430 Table 2)"),
    ({"soybean"}, {"peanut"}, 0.05, False, "cited", "Soybean -> peanut ~5% (PMC11250430 Table 2)"),
    ({"lentil"}, {"chickpea", "pea"}, 0.80, True, "cited", "Lentil-chickpea-pea ~81% (clinical legume studies)"),
    ({"peanut"}, {"lupin"}, 0.15, False, "cited", "Peanut -> lupin 4-29% (PMC11250430 Table 2)"),
    ({"lupin"}, {"peanut"}, 0.30, False, "none", "Lupin -> peanut reverse rate (uncited)"),
    # tree nuts
    ({"peanut"}, "tree_nut", 0.12, False, "cited", "Peanut -> any tree nut 30-40%, ~12% per nut (PMC11250430)"),
    ("tree_nut", {"peanut"}, 0.25, False, "cited", "Tree nut -> peanut 20-60% (clinical co-allergy range)"),
    ({"english_walnut", "black_walnut", "pecan", "hazelnut"}, {"english_walnut", "black_walnut", "pecan", "hazelnut"}, 0.45, True, "cited", "Juglandaceae/Betulaceae cluster (Ann Allergy 2005)"),
    ({"cashew", "pistachio", "brazil_nut", "almond", "hazelnut"}, {"cashew", "pistachio", "brazil_nut", "almond", "hazelnut"}, 0.35, True, "cited", "Tree-nut IgE cluster (Ann Allergy 2005; Singapore cashew study)"),
    ({"cashew"}, {"pistachio"}, 0.60, False, "cited", "Cashew -> pistachio 34-83% (PMC11250430 Table 2)"),
    ({"pistachio"}, {"cashew"}, 0.97, False, "cited", "Pistachio -> cashew >97% (PMC11250430 Table 2)"),
    ({"english_walnut", "black_walnut"}, {"pecan"}, 0.83, False, "cited", "Walnut -> pecan 75-91% (PMC11250430 Table 2)"),
    ({"pecan"}, {"english_walnut", "black_walnut"}, 0.97, False, "cited", "Pecan -> walnut >97% (PMC11250430 Table 2)"),
    ({"english_walnut"}, {"black_walnut"}, 0.90, True, "none", "Same Juglans genus (uncited numeric rate)"),
    # Sesame <-> true tree nuts / peanut (chestnut excluded: no shared storage-protein basis, A-H10)
    (("peanut",) + _TRUE_TREE_NUTS, {"sesame_seed"}, 0.15, False, "assumed", "Peanut/tree nut -> sesame (ASSUMED)"),
    ({"sesame_seed"}, ("peanut",) + _TRUE_TREE_NUTS, 0.20, False, "assumed", "Sesame -> peanut/true tree nuts (ASSUMED; chestnut excluded)"),
    # milk / egg / meat (milk rules symmetric=True so cow <-> camel/mare/donkey are equal, A-H10)
    ({"cow_milk"}, {"goat_milk", "sheep_milk", "buffalo_milk"}, 0.92, True, "cited", "Cow <-> goat/sheep/buffalo milk >90% (PMC11250430 Table 2)"),
    ({"goat_milk", "sheep_milk", "buffalo_milk"}, {"cow_milk", "goat_milk", "sheep_milk", "buffalo_milk"}, 0.95, True, "none", "Caprine/bovine milk inter-se (uncited numeric rate)"),
    ({"cow_milk"}, {"mare_milk", "donkey_milk", "camel_milk"}, 0.06, True, "cited", "Cow <-> mare/donkey/camel milk ~4-6% (PMC11250430 Table 2)"),
    ({"goat_milk", "sheep_milk", "buffalo_milk", "yak_milk"}, {"mare_milk", "donkey_milk", "camel_milk"}, 0.06, True, "assumed", "Ruminant <-> equid/camelid milk low homology (ASSUMED)"),
    ({"cow_milk"}, {"yak_milk"}, 0.85, True, "assumed", "Bovine cow <-> yak milk (ASSUMED)"),
    ({"cow_milk"}, {"beef"}, 0.10, False, "cited", "Cow milk -> beef ~10% (PMC11250430 Table 2)"),
    ({"beef"}, {"cow_milk"}, 0.45, False, "assumed", "Beef -> cow milk directional reverse (ASSUMED)"),
    (RED_MEAT, RED_MEAT, 0.50, True, "assumed", "Mammalian red meat / alpha-gal pattern (ASSUMED)"),
    ({"chicken", "turkey"}, {"chicken", "turkey"}, 0.50, True, "assumed", "Poultry chicken <-> turkey (ASSUMED)"),
    ({"chicken_egg"}, {"chicken", "turkey"}, 0.04, False, "cited", "Bird-egg syndrome rare (~4%, clinical reviews)"),
    ({"chicken"}, {"chicken_egg"}, 0.12, False, "none", "Chicken meat -> egg reverse (uncited)"),
    # cereals
    ({"wheat"}, {"barley", "rye"}, 0.20, False, "cited", "Wheat -> barley/rye ~20% (PMC11250430 Table 2)"),
    ({"barley", "rye"}, {"wheat"}, 0.50, False, "assumed", "Barley/rye -> wheat (ASSUMED)"),
    ({"barley"}, {"rye"}, 0.50, True, "none", "Barley <-> rye (uncited)"),
    ({"wheat"}, {"spelt", "kamut", "triticale"}, 0.80, True, "assumed", "Triticum close relatives (ASSUMED)"),
    ({"wheat"}, {"oats", "rice", "corn", "millet", "sorghum", "quinoa"}, 0.04, False, "cited", "Wheat -> rice/oat/corn <5% (PMC11250430 Table 2)"),
    # tropomyosin family and fish
    ("crustacean", "mollusc", 0.20, False, "cited", "Crustacean -> mollusc tropomyosin ~20% (clinical reviews)"),
    ("mollusc", "crustacean", 0.30, False, "none", "Mollusc -> crustacean reverse (uncited)"),
    ("crustacean", {"dust_mite", "cockroach"}, 0.12, False, "none", "Crustacean -> mite/cockroach (uncited)"),
    ({"dust_mite", "cockroach"}, "crustacean", 0.15, False, "none", "Mite/cockroach -> crustacean (uncited)"),
    ("crustacean", {"cricket", "mealworm", "silk_moth_larvae"}, 0.30, False, "none", "Crustacean -> edible insects tropomyosin (uncited)"),
    ({"cricket", "mealworm", "silk_moth_larvae"}, "crustacean", 0.40, False, "none", "Edible insects -> crustacean (uncited)"),
    ("fish", {"frog_legs"}, 0.15, False, "none", "Fish parvalbumin -> frog legs (uncited)"),
    # Fish species-level override table (A-H10): tuna and mackerel have lower parvalbumin
    # concentration and lower clinical cross-reactivity with cod than the 0.50 fish group default.
    ({"cod"}, {"tuna", "mackerel"}, 0.30, True, "cited", "Lower parvalbumin content in tuna/mackerel vs cod (Kuehn et al.)"),
]

# Backward-compatible 4-tuple view for callers inspecting RULES directly
RULES = [(a, b, p, sym) for a, b, p, sym, _ev, _src in RULE_RECORDS]

# Consciously reviewed allergens with no well-established outgoing cross-reaction >= 0.20
# in this KB (A-H10). Documented in docs/cross_reactivity_evidence.md.
NO_KNOWN_CROSS: Dict[str, str] = {
    "chicken_egg": "Bird-egg syndrome to poultry meat is rare (~4%); other bird eggs are not separate KB entries.",
    "peanut": "Weak links exist to tree nuts (~12% per nut) and lupin (~15%), but no single food exceeds the 20% cross-reaction threshold.",
    "soybean": "Clinical cross-reactivity with peanut and other legumes is low (~5-7%).",
    "mustard_seed": "Seed cross-reactivity is generally low (~12% group default) without a >=20% clinically established food pair.",
    "sunflower_seed": "No well-established >=20% food cross-reaction.",
    "pumpkin_seed": "No well-established >=20% food cross-reaction.",
    "hemp_seed": "No well-established >=20% food cross-reaction.",
    "perilla_seed": "No well-established >=20% food cross-reaction.",
    "buckwheat": "Botanically distinct pseudocereal; no well-established >=20% food cross-reaction.",
    "coconut": "Botanically a palm drupe, not a tree nut; no well-established >=20% cross-reaction.",
    "cocoa": "No well-established >=20% food cross-reaction.",
    "palm_oil": "Refined oil with minimal protein; no well-established >=20% cross-reaction.",
    "oats": "Distinct cereal tribe; clinical cross-reactivity with wheat is <5%.",
    "rice": "Clinical cross-reactivity with wheat and other cereals is <6%.",
    "corn": "Clinical cross-reactivity with wheat and other cereals is <6%.",
    "millet": "No well-established >=20% cereal cross-reaction.",
    "sorghum": "No well-established >=20% cereal cross-reaction.",
    "quinoa": "Pseudocereal; no well-established >=20% cross-reaction.",
    "green_bean": "Low clinical cross-reactivity with other legumes (~7%).",
    "mung_bean": "Low clinical cross-reactivity with other legumes (~7%).",
    "duck": "Poultry meat; no well-established >=20% cross-reaction recorded in KB.",
    "goose": "Poultry meat; no well-established >=20% cross-reaction recorded in KB.",
    "frog_legs": "Parvalbumin link to fish is <20%.",
    "pomegranate": "No well-established >=20% fruit cross-reaction.",
    "grape": "No well-established >=20% fruit cross-reaction.",
    "orange": "Citrus; no well-established >=20% cross-reaction in KB.",
    "lemon": "Citrus; no well-established >=20% cross-reaction in KB.",
    "mandarin": "Citrus; no well-established >=20% cross-reaction in KB.",
    "pineapple": "No well-established >=20% fruit cross-reaction.",
    "date_palm": "No well-established >=20% fruit cross-reaction.",
    "fig": "No well-established >=20% fruit cross-reaction.",
    "passion_fruit": "No well-established >=20% fruit cross-reaction.",
    "cherimoya": "No well-established >=20% fruit cross-reaction.",
    "olive": "No well-established >=20% fruit cross-reaction.",
    "cabbage": "No well-established >=20% vegetable cross-reaction.",
    "lettuce": "No well-established >=20% vegetable cross-reaction.",
    "asparagus": "No well-established >=20% vegetable cross-reaction.",
    "spinach": "No well-established >=20% vegetable cross-reaction.",
    "dust_mite": "Inhalant allergen; link to crustacean is ~15% (<20% threshold).",
    "cockroach": "Inhalant allergen; link to crustacean is ~15% (<20% threshold).",
}


def expand(spec) -> set:
    if isinstance(spec, str):
        spec = (spec,)
    out = set()
    for s in spec:
        if s in kb.GROUPS:
            out |= {k for k in kb.GROUPS[s] if k in IDX}
        elif s in IDX:
            out.add(s)
        else:
            raise KeyError(f"cross_reactivity: unknown allergen or group {s!r}")
    return out


def base_prevalence():
    """Population prevalence per allergen, from the record weights."""
    w = np.array([kb.RECORD_WEIGHT.get(k, 0.02) for k in KEYS], dtype=float)
    return OVERALL_PREVALENCE * w / w.sum()


@lru_cache(maxsize=1)
def _build_all() -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[str, str], str]]:
    base = np.clip(1.5 * base_prevalence(), 0.0005, 0.03)
    P = np.tile(base, (K, 1))                                    # P[a, b] baseline = chance of b
    evidence_map: Dict[Tuple[str, str], str] = {}

    for g, members in kb.GROUPS.items():
        dflt = SAME_GROUP.get(g)
        mem = [m for m in members if m in IDX]
        if dflt is None:
            continue
        for a in mem:
            for b in mem:
                if a != b and dflt > P[IDX[a], IDX[b]]:
                    P[IDX[a], IDX[b]] = dflt
                    evidence_map[(a, b)] = "group_default"

    for a_spec, b_spec, p, sym, ev, _src in RULE_RECORDS:
        for a in expand(a_spec):
            for b in expand(b_spec):
                if a == b:
                    continue
                P[IDX[a], IDX[b]] = p
                evidence_map[(a, b)] = ev
                if sym:
                    P[IDX[b], IDX[a]] = p
                    evidence_map[(b, a)] = ev

    np.fill_diagonal(P, 0.0)
    W = 0.85 * np.sqrt(np.maximum(P, P.T))
    return P, W, evidence_map


def matrices():
    P, W, _ = _build_all()
    return P, W


def P_matrix():
    return _build_all()[0]


def W_matrix():
    return _build_all()[1]


def link(known: str, target: str) -> float:
    if known not in IDX or target not in IDX:
        return 0.0
    return float(P_matrix()[IDX[known], IDX[target]])


def pair_evidence(known: str, target: str) -> str:
    """Return 'cited' | 'assumed' | 'group_default' | 'none' for ordered pair (known, target)."""
    if known not in IDX or target not in IDX or known == target:
        return "none"
    return _build_all()[2].get((known, target), "none")


def is_limited_evidence(known: str, target: str) -> bool:
    """True when the cross-reaction link is not backed by a direct cited clinical rate."""
    return pair_evidence(known, target) in ("assumed", "none", "group_default")


def has_known_cross(allergen: str) -> bool:
    """True if `allergen` has at least one outgoing link >= CROSS_LINK_THRESHOLD."""
    if allergen not in IDX:
        return False
    return bool(float(P_matrix()[IDX[allergen]].max()) >= CROSS_LINK_THRESHOLD)


def no_known_cross_message(allergen: str) -> Optional[str]:
    """Explicit plain message for allergens with no well-established >=20% cross-reactions."""
    if allergen in NO_KNOWN_CROSS or not has_known_cross(allergen):
        return "No well-established cross-reactions known for this allergen."
    return None


def weak_link_message(link_val: float) -> Optional[str]:
    """Decision 6 / A-M5: explicit wording for weak links (0.05 <= link < 0.20)."""
    if WEAK_LINK_MIN <= link_val < CROSS_LINK_THRESHOLD:
        pct = max(1, int(round(link_val * 100)))
        return f"Weak link (about {pct}%). Low, not zero. Ask your doctor."
    return None


if __name__ == "__main__":
    P = P_matrix()
    for a, b in [("almond", "cashew"), ("cashew", "pistachio"), ("pistachio", "cashew"),
                 ("peanut", "almond"), ("shrimp", "crab"), ("cow_milk", "goat_milk"),
                 ("cow_milk", "camel_milk"), ("camel_milk", "cow_milk"),
                 ("sesame_seed", "chestnut"), ("almond", "shrimp"), ("wheat", "barley"),
                 ("apple", "peach"), ("beef", "cow_milk")]:
        print(f"{a:>12} -> {b:<12} {P[IDX[a], IDX[b]]:.3f}  [{pair_evidence(a, b)}]")
