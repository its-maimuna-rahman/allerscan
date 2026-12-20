# Cross-Reactivity Evidence & Threshold Policy

This document records the evidence basis for every cross-reactivity rule in
[`src/cross_reactivity.py`](../src/cross_reactivity.py) and the conscious decision
for every allergen with no outgoing link >= `0.20`.

## Single Shared Thresholds

All modules (`src/cross_reactivity.py`, `src/model.py`, `src/pipeline.py`, `app.py`)
share two constants defined in `src/cross_reactivity.py`:

- **`CROSS_LINK_THRESHOLD = 0.20`**: Minimum link probability `P[profile_allergen, target]`
  required to classify an unlisted allergen as `"cross"` (**Possible cross-reaction**),
  count it in `n_related_known`, and label its relationship driver.
  The target's own react-chance (`p_react`) alone never creates a `"cross"` card.
- **`WEAK_LINK_MIN = 0.05`**: Pairs with `0.05 <= link < 0.20` (for example,
  `peanut -> cashew/almond` at `0.12`, `peanut -> lupin` at `0.15`, `cow_milk <-> camel_milk`
  at `0.06`, `peanut -> soybean` at `0.05`) are labelled `"unrelated"` in mode, but show
  explicit plain wording:
  > `"Weak link (about X%). Low, not zero. Ask your doctor."`

## Evidence Labels

Every ordered pair `(a, b)` in the cross-reactivity matrix receives one of four evidence labels:

| Label | Meaning | UI badge |
|---|---|---|
| `cited` | Rate falls within a published clinical cross-reactivity range | *(no warning badge)* |
| `assumed` | Modelling assumption without a direct measured clinical rate | `limited evidence` |
| `group_default` | Inherited from `SAME_GROUP[group]` (e.g. fish=0.50, crustacean=0.75, milk=0.60) | `limited evidence` |
| `none` | Uncited rule or baseline population prevalence | `limited evidence` |

## Rule-by-Rule Table

| Rule (From -> To) | Link `p` | Symmetric | Evidence | Source / Rationale |
|---|---:|:---:|---|---|
| PR-10 cluster (`PR10` <-> `PR10`) | 0.15 | Yes | `cited` | Birch/Bet v 1 PR-10 OAS cluster (CMAJ) |
| Rosaceae fruits (`ROSACEAE` <-> `ROSACEAE`) | 0.45 | Yes | `cited` | Rosaceae fruits ~50% (PMC11250430 Table 2) |
| Apiaceae (`APIACEAE` <-> `APIACEAE`) | 0.40 | Yes | `assumed` | Celery-carrot Apiaceae cluster (ASSUMED) |
| `hazelnut` <-> Rosaceae / Apiaceae | 0.25 | Yes | `assumed` | Pollen-food hazelnut cluster (ASSUMED) |
| Latex-fruit (`LATEX_FRUIT` <-> `LATEX_FRUIT`) | 0.35 | Yes | `cited` | Latex-fruit syndrome 30-50% (PMC11250430 Table 2) |
| `melon` <-> `banana` | 0.30 | Yes | `none` | Profilin/ragweed link (uncited numeric rate) |
| `mugwort` -> Apiaceae + mustard/sunflower | 0.35 | No | `assumed` | Celery-mugwort-spice syndrome (ASSUMED) |
| `ragweed` -> `melon`, `banana` | 0.35 | No | `assumed` | Ragweed-melon-banana syndrome (ASSUMED) |
| Solanaceae (`tomato`, `potato`, `eggplant`, `bell_pepper`) | 0.25 | Yes | `none` | Nightshade family (uncited) |
| `onion` <-> `garlic` | 0.45 | Yes | `assumed` | Allium family (ASSUMED) |
| `peanut` -> other legumes | 0.05 | No | `cited` | Peanut -> other legumes ~5% (PMC11250430 Table 2) |
| `soybean` -> `peanut` | 0.05 | No | `cited` | Soybean -> peanut ~5% (PMC11250430 Table 2) |
| `lentil` <-> `chickpea`, `pea` | 0.80 | Yes | `cited` | Lentil-chickpea-pea ~81% (clinical legume studies) |
| `peanut` -> `lupin` | 0.15 | No | `cited` | Peanut -> lupin 4-29% (PMC11250430 Table 2) |
| `lupin` -> `peanut` | 0.30 | No | `none` | Reverse lupin -> peanut rate (uncited) |
| `peanut` -> `tree_nut` | 0.12 | No | `cited` | 30-40% to any tree nut, ~12% per nut (PMC11250430) |
| `tree_nut` -> `peanut` | 0.25 | No | `cited` | Tree nut -> peanut 20-60% co-allergy range |
| Juglandaceae/Betulaceae (`walnut`, `pecan`, `hazelnut`) | 0.45 | Yes | `cited` | Ann Allergy 2005 nut IgE inhibition cluster |
| `cashew`, `pistachio`, `brazil_nut`, `almond`, `hazelnut` | 0.35 | Yes | `cited` | Ann Allergy 2005; Singapore cashew study |
| `cashew` -> `pistachio` | 0.60 | No | `cited` | 34-83% (PMC11250430 Table 2) |
| `pistachio` -> `cashew` | 0.97 | No | `cited` | >97% (PMC11250430 Table 2) |
| `english_walnut`, `black_walnut` -> `pecan` | 0.83 | No | `cited` | 75-91% (PMC11250430 Table 2) |
| `pecan` -> `english_walnut`, `black_walnut` | 0.97 | No | `cited` | >97% (PMC11250430 Table 2) |
| `english_walnut` <-> `black_walnut` | 0.90 | Yes | `none` | Same Juglans genus (uncited numeric rate) |
| `peanut`, true tree nuts -> `sesame_seed` | 0.15 | No | `assumed` | ASSUMED (chestnut excluded) |
| `sesame_seed` -> `peanut`, true tree nuts | 0.20 | No | `assumed` | ASSUMED (**chestnut deleted** — no shared storage-protein basis) |
| `cow_milk` <-> `goat_milk`, `sheep_milk`, `buffalo_milk` | 0.92/0.95 | Yes | `cited` / `none` | >90% (PMC11250430 Table 2); inter-se 0.95 uncited |
| `cow_milk` <-> `mare_milk`, `donkey_milk`, `camel_milk` | 0.06 | Yes | `cited` | ~4-6% (PMC11250430 Table 2); symmetric in v3 |
| Ruminant milks <-> `mare_milk`, `donkey_milk`, `camel_milk` | 0.06 | Yes | `assumed` | Low casein homology (ASSUMED); symmetric in v3 |
| `cow_milk` <-> `yak_milk` | 0.85 | Yes | `assumed` | Bovine milk (ASSUMED) |
| `cow_milk` -> `beef` | 0.10 | No | `cited` | ~10% (PMC11250430 Table 2) |
| `beef` -> `cow_milk` | 0.45 | No | `assumed` | Directional reverse (ASSUMED, `symmetric=False`) |
| `RED_MEAT` <-> `RED_MEAT` | 0.50 | Yes | `assumed` | Mammalian meat / alpha-gal (ASSUMED) |
| `chicken` <-> `turkey` | 0.50 | Yes | `assumed` | Poultry meat (ASSUMED) |
| `chicken_egg` -> `chicken`, `turkey` | 0.04 | No | `cited` | Bird-egg syndrome rare (~4%) |
| `chicken` -> `chicken_egg` | 0.12 | No | `none` | Reverse meat -> egg (uncited) |
| `wheat` -> `barley`, `rye` | 0.20 | No | `cited` | ~20% (PMC11250430 Table 2) |
| `barley`, `rye` -> `wheat` | 0.50 | No | `assumed` | Reverse cereal rate (ASSUMED) |
| `barley` <-> `rye` | 0.50 | Yes | `none` | Hordeum/Secale (uncited numeric rate) |
| `wheat` <-> `spelt`, `kamut`, `triticale` | 0.80 | Yes | `assumed` | Close Triticum relatives (ASSUMED) |
| `wheat` -> `oats`, `rice`, `corn`, `millet`, `sorghum`, `quinoa` | 0.04 | No | `cited` | <5% (PMC11250430 Table 2) |
| `crustacean` -> `mollusc` | 0.20 | No | `cited` | Tropomyosin ~20% (clinical reviews) |
| `mollusc` -> `crustacean` | 0.30 | No | `none` | Reverse tropomyosin (uncited) |
| `crustacean` <-> `dust_mite`, `cockroach` | 0.12 / 0.15 | No | `none` | Tropomyosin inhalant link (uncited) |
| `crustacean` <-> `cricket`, `mealworm`, `silk_moth_larvae` | 0.30 / 0.40 | No | `none` | Tropomyosin edible insects (uncited) |
| `fish` -> `frog_legs` | 0.15 | No | `none` | Parvalbumin (uncited) |
| `cod` <-> `tuna`, `mackerel` | 0.30 | Yes | `cited` | Species override: lower parvalbumin in tuna/mackerel vs cod (Kuehn et al.) |

## Changes Made in v3

1. **Deleted invented link `sesame_seed -> chestnut` (`0.20`)**: chestnut is botanically
   Fagaceae (latex-fruit class I chitinase/profilin), not a seed-storage-protein nut.
2. **Fixed milk asymmetry**: `cow_milk <-> camel_milk`, `cow_milk <-> mare_milk`,
   `cow_milk <-> donkey_milk` are now symmetric at `0.06` in both directions.
3. **Fish species override**: added `cod <-> tuna / mackerel` (`0.30`, `cited`) so
   low-parvalbumin fish species do not blindly inherit the `0.50` fish group default.
4. **Diagonal documented**: `P[a, a] = 0.0` and `W[a, a] = 0.0` by design because
   direct (in-profile) matches are handled separately from cross-reactivity.

## Allergens with No Outgoing Link >= 0.20 (`NO_KNOWN_CROSS`)

Every allergen whose maximum outgoing link is below `0.20` was consciously reviewed
rather than given invented links. When one of these is in a user's profile and no
other allergen produces a cross-link, the result clearly states:
> `"No well-established cross-reactions known for this allergen."`

- **`chicken_egg`**: Bird-egg syndrome to poultry meat is rare (~4%). Other bird eggs
  (duck egg, quail egg) are not separate KB entries.
- **`peanut`**: Has weak links to tree nuts (~12% per nut) and lupin (~15%), which
  trigger the explicit weak-link wording rather than silence; no single food exceeds 20%.
- **`soybean`**: Clinical cross-reactivity to peanut (~5%) and other legumes (~7%) is low.
- **`mustard_seed`, `sunflower_seed`, `pumpkin_seed`, `hemp_seed`, `perilla_seed`, `buckwheat`**:
  No well-established >=20% food cross-reaction in our allergen list.
- **`oats`, `rice`, `corn`, `millet`, `sorghum`, `quinoa`**: Clinical cross-reactivity
  with wheat and other cereals is <6%.
- **`coconut`, `cocoa`, `palm_oil`**: Distinct botanical sources with no >=20% cross-reaction.
- **`green_bean`, `mung_bean`**: Low legume cross-reactivity (~7%).
- **`duck`, `goose`, `frog_legs`**: No >=20% cross-reaction recorded in KB.
- **Citrus / minor fruits & vegetables** (`orange`, `lemon`, `mandarin`, `grape`,
  `pomegranate`, `pineapple`, `date_palm`, `fig`, `passion_fruit`, `cherimoya`, `olive`,
  `cabbage`, `lettuce`, `asparagus`, `spinach`): No well-established >=20% food cross-reaction.
- **`dust_mite`, `cockroach`**: Inhalants with ~15% link to crustacean (weak link, <20%).
