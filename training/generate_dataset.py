"""
Synthetic food-allergy dataset, 50,000+ raw rows.

One row = one question the app asks:
  "This person (profile + the allergens they already know, with their own 1-3 ratings: 1=Mild, 2=Moderate, 3=Severe)
   meets allergen X. Do they react, and how severely?"

Row types
  index      no allergens known yet; first recorded reaction            (always reacts)
  in_profile X is in the person's profile, they rated it themselves      (always reacts)
  cross      X is NOT in the profile; reacts or not (cross-reactivity)   (reacts with probability)

v3 updates [RETRAIN]:
  - C-C1: Replaced literal "None" in asthma_strings[0] with "No asthma" (true missingness only writes empty/None).
  - C-M6: Infant fractional ages generated once per person in simulate(); demographic missingness grouped by person_id.
  - A-H12: Continuous smooth_age_effect(age) replaces discontinuous age-bin cliff (eliminates age 18 vs 30 spike).
  - A-M10: Rare-allergen oversampling guarantees >= 300 rows per allergen (incl. cocoa, duck, goose, sorghum, donkey_milk).
  - A-M10: --eval-variant generates an out-of-formula test dataset with altered coefficients/noise/age curve.

Run:  python training/generate_dataset.py
Eval: python training/generate_dataset.py --eval-variant
"""
import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import allergen_kb as kb
import cross_reactivity as xr
from reporting import fingerprint_files, start_run

SEED = 20261004
EVAL_VARIANT_SEED = 20269901
N_RAW = 50_000
N_DUP = 200
N_UNIQUE = N_RAW - N_DUP
MIN_ROWS_PER_ALLERGEN = 300
OUT_DIR = Path(__file__).resolve().parent.parent / "data"

SIGMA_U = 0.05          # person-level severity tendency (all allergens)
SIGMA_V = 0.08          # allergen-level deviation, partly shared between related foods
SIGMA_EVENT = 0.035     # event-level variation (co-factors)
HIDDEN_EFFECT = 0.22
LABEL_FLIP = 0.002      # grading disagreement +/-1
RATING_ERR = 0.005      # extra self-report error on top of event noise
RATING_MISSING = 0.03
SEV_TARGET = [0.35, 0.35, 0.30]  # 3 clinical tiers: 1=Mild, 2=Moderate, 3=Severe
AGE_EFFECT = np.array([-0.25, -0.05, 0.30, 0.30, 0.10, 0.20])
N_KNOWN_P = [0.50, 0.21, 0.12, 0.08, 0.05, 0.04]
P_INDEX, P_A1, P_A2, P_B1, P_B2, P_B_RELATED = 0.28, 0.80, 0.15, 0.95, 0.15, 0.62

# Continuous smooth age-effect knots (age -> latent shift) to eliminate age-18 cliff (A-H12)
_AGE_KNOTS_X = np.array([0.0, 5.0, 12.0, 18.0, 30.0, 55.0, 85.0])
_AGE_KNOTS_Y = np.array([-0.25, -0.14, 0.04, 0.18, 0.16, 0.14, 0.18])
_EVAL_AGE_KNOTS_Y = np.array([-0.18, -0.08, 0.08, 0.14, 0.18, 0.20, 0.24])


def smooth_age_effect(age: float, eval_variant: bool = False) -> float:
    """Continuous piecewise-linear age effect (no step discontinuity at age 18/30, A-H12)."""
    y = _EVAL_AGE_KNOTS_Y if eval_variant else _AGE_KNOTS_Y
    return float(np.interp(float(age), _AGE_KNOTS_X, y))


def _smooth_young_adult_weight(age: float) -> float:
    """Smooth Gaussian-like bump around late teens/twenties instead of a hard 13..29 step."""
    return float(np.exp(-0.5 * ((float(age) - 21.0) / 9.0) ** 2))


COHORTS = {
    "us_child_survey": dict(
        w=0.24, age_w=[0.42, 0.33, 0.25, 0, 0, 0], male_child=0.56, male_adult=0.5, sev_shift=0.0,
        grp_mult={}, key_mult={}, asthma_mult=1.0, eczema_mult=1.1, miss=1.0),
    "us_adult_survey": dict(
        w=0.28, age_w=[0, 0, 0, 0.28, 0.50, 0.22], male_child=0.5, male_adult=0.42, sev_shift=0.10,
        grp_mult={"crustacean": 1.5, "mollusc": 1.4, "fish": 1.3, "tree_nut": 1.2, "milk": 0.6,
                  "egg": 0.3, "cereal": 0.5, "legume": 0.5, "fruit": 1.3, "vegetable": 1.2},
        key_mult={}, asthma_mult=0.9, eczema_mult=0.8, miss=1.3),
    "eu_anaphylaxis_registry": dict(
        w=0.14, age_w=[0.18, 0.14, 0.10, 0.18, 0.30, 0.10], male_child=0.58, male_adult=0.48,
        sev_shift=0.90,
        grp_mult={"peanut": 1.2, "tree_nut": 1.3, "milk": 0.9, "egg": 0.7, "cereal": 1.5,
                  "vegetable": 1.8, "seed": 1.5, "meat": 1.4, "fruit": 0.5, "crustacean": 0.9},
        key_mult={"celery": 2.0, "wheat": 1.5}, asthma_mult=1.3, eczema_mult=1.0, miss=1.6),
    "pollen_food_clinic": dict(
        w=0.11, age_w=[0, 0.04, 0.14, 0.30, 0.45, 0.07], male_child=0.5, male_adult=0.42,
        sev_shift=-0.60,
        grp_mult={"fruit": 5.0, "vegetable": 4.0, "tree_nut": 1.0, "peanut": 0.4, "milk": 0.1,
                  "egg": 0.05, "crustacean": 0.1, "fish": 0.1, "cereal": 0.2, "meat": 0.1,
                  "legume": 1.5},
        key_mult={"hazelnut": 3.0, "apple": 2.0}, asthma_mult=1.2, eczema_mult=0.7, miss=0.8),
    "south_asia_clinic": dict(
        w=0.23, age_w=[0.22, 0.20, 0.12, 0.18, 0.22, 0.06], male_child=0.55, male_adult=0.47,
        sev_shift=-0.10,
        grp_mult={"crustacean": 2.2, "fish": 2.0, "egg": 1.5, "milk": 1.2, "meat": 2.0,
                  "peanut": 0.35, "tree_nut": 0.3, "seed": 0.8, "vegetable": 2.5, "legume": 0.9,
                  "cereal": 1.6, "mollusc": 0.7},
        key_mult={"eggplant": 14.0, "beef": 1.8, "shrimp": 1.4, "wheat": 1.3},
        asthma_mult=1.1, eczema_mult=0.9, miss=1.8),
}

ASTHMA_SEVERITY_SPLIT = {
    ("us_child_survey", "child"): [0.68, 0.24, 0.08],
    ("us_child_survey", "adult"): [0.58, 0.32, 0.10],
    ("us_adult_survey", "child"): [0.68, 0.24, 0.08],
    ("us_adult_survey", "adult"): [0.55, 0.35, 0.10],
    ("eu_anaphylaxis_registry", "child"): [0.48, 0.34, 0.18],
    ("eu_anaphylaxis_registry", "adult"): [0.43, 0.35, 0.22],
    ("pollen_food_clinic", "child"): [0.74, 0.20, 0.06],
    ("pollen_food_clinic", "adult"): [0.68, 0.25, 0.07],
    ("south_asia_clinic", "child"): [0.60, 0.29, 0.11],
    ("south_asia_clinic", "adult"): [0.53, 0.33, 0.14],
}


def _comorbidity(age, male, g0, c, cfg, rng):
    if age <= 5:
        p_ecz = 0.52 if g0 in ("milk", "egg") else 0.42
    elif age <= 12:
        p_ecz = 0.32
    elif age <= 17:
        p_ecz = 0.24
    else:
        p_ecz = 0.16 if g0 in ("fruit", "vegetable") else 0.12
    eczema = int(rng.random() < min(p_ecz * cfg["eczema_mult"], 0.9))

    p_asth = 0.30 if age < 13 else (0.33 if age < 18 else 0.22)
    sex_mult = (1.08 if male else 0.92) if age < 18 else (0.92 if male else 1.08)
    allergen_add = 0.07 if g0 in ("egg", "peanut", "tree_nut") else 0.0

    p_total = (p_asth * sex_mult + 0.08 * eczema + allergen_add) * cfg["asthma_mult"]
    has_asth = rng.random() < min(p_total, 0.85)

    if has_asth:
        age_cat = "child" if age < 18 else "adult"
        split_p = ASTHMA_SEVERITY_SPLIT.get((c, age_cat), [0.60, 0.28, 0.12])
        asthma = int(rng.choice([1, 2, 3], p=split_p))
    else:
        asthma = 0
    fam = int(rng.random() < 0.34 + 0.12 * eczema + 0.10 * float(asthma > 0))
    return asthma, eczema, fam


def simulate(
    rng,
    n_unique: int = N_UNIQUE,
    min_rows_per_allergen: int = MIN_ROWS_PER_ALLERGEN,
    eval_variant: bool = False,
):
    keys, K = xr.KEYS, xr.K
    P, W = xr.P_matrix(), xr.W_matrix()
    prev0 = np.array([kb.RECORD_WEIGHT.get(k, 0.02) for k in keys])
    prof = np.array([kb.age_profile(k) for k in keys])
    groups = np.array([kb.group_of(k) for k in keys])
    shift = np.array([kb.severity_shift(k) for k in keys])
    hid_p = np.array([kb.hidden_prob(k) for k in keys])
    nut_like = np.isin(groups, ["peanut", "tree_nut", "seed"]).astype(float)
    pt = np.isin(groups, ["peanut", "tree_nut"]).astype(float)
    early_atopic = np.isin(groups, ["milk", "egg"]).astype(float)

    # Out-of-formula test variant alters noise & latent coefficients (A-M10)
    sigma_u = SIGMA_U * (1.35 if eval_variant else 1.0)
    sigma_v = SIGMA_V * (1.25 if eval_variant else 1.0)
    sigma_ev = SIGMA_EVENT * (1.40 if eval_variant else 1.0)
    hidden_eff = HIDDEN_EFFECT * (0.80 if eval_variant else 1.0)
    asthma_shifts = [0.0, 0.09, 0.20, 0.38] if eval_variant else [0.0, 0.07, 0.16, 0.32]
    ecz_coef = 0.15 if eval_variant else 0.12
    fam_coef = 0.08 if eval_variant else 0.10

    names = list(COHORTS)
    cw = np.array([COHORTS[c]["w"] for c in names], dtype=float)
    if eval_variant:
        cw = np.array([0.20, 0.25, 0.20, 0.15, 0.20], dtype=float)
    cw = cw / cw.sum()
    cprev = {
        c: prev0 * np.array([cfg["grp_mult"].get(g, 1.0) for g in groups])
        * np.array([cfg["key_mult"].get(k, 1.0) for k in keys])
        for c, cfg in COHORTS.items()
    }

    persons, rows = [], []
    target_counts = np.zeros(K, dtype=int)
    pid = 0

    def _simulate_person(forced_j0=None):
        nonlocal pid
        pid += 1
        c = names[rng.choice(len(names), p=cw)]
        cfg = COHORTS[c]
        pc = cprev[c]
        j0 = int(forced_j0) if forced_j0 is not None else int(rng.choice(K, p=pc / pc.sum()))
        agew = np.array(cfg["age_w"], dtype=float) * prof[j0]
        if agew.sum() <= 0:
            agew = np.array(cfg["age_w"], dtype=float)
        agew /= agew.sum()
        b = int(rng.choice(6, p=agew))
        raw_age = int(rng.integers(kb.AGE_BINS[b][0], kb.AGE_BINS[b][1] + 1))
        # C-M6: Generate infant fractional age ONCE per person inside simulate()
        age = float(np.round(rng.uniform(0.3, 1.0), 1)) if raw_age == 0 else float(raw_age)
        male = int(rng.random() < (cfg["male_child"] if age < 18 else cfg["male_adult"]))
        asthma, eczema, fam = _comorbidity(age, male, groups[j0], c, cfg, rng)

        n = int(rng.choice(np.arange(1, 7), p=N_KNOWN_P))
        chosen = [j0]
        if n > 1:
            w = pc * prof[:, b] * (1.0 + 20.0 * P[j0])
            w[j0] = 0.0
            if w.sum() <= 0:
                w = np.ones(K, dtype=float)
                w[j0] = 0.0
            chosen += [int(x) for x in rng.choice(K, size=min(n - 1, K - 1), replace=False, p=w / w.sum())]

        adult_female = float(age >= 18 and male == 0)
        young_w = _smooth_young_adult_weight(age)
        asthma_effect = asthma_shifts[asthma]
        common = (
            smooth_age_effect(age, eval_variant=eval_variant)
            + asthma_effect
            + ecz_coef * eczema
            + fam_coef * fam
            + cfg["sev_shift"]
            + 0.10 * min(len(chosen) - 1, 3)
            + 0.06 * adult_female
        )

        def base(k):
            nut_effect = [0.0, 0.035, 0.07, 0.12][asthma]
            return (
                shift[k]
                + common
                + nut_effect * nut_like[k]
                + 0.12 * young_w * pt[k]
                + 0.10 * eczema * early_atopic[k] * float(age <= 5)
            )

        u = rng.normal(0, sigma_u)
        v, z = [], []
        for i, k in enumerate(chosen):
            if i == 0:
                vk = rng.normal(0, sigma_v)
            else:
                ws = [W[chosen[m], k] for m in range(i)]
                m = int(np.argmax(ws))
                vk = ws[m] * v[m] + np.sqrt(1 - ws[m] ** 2) * rng.normal(0, sigma_v)
            v.append(vk)
            z.append(base(k) + u + vk)
        zr = [zk + rng.normal(0, sigma_ev) for zk in z]
        pi = len(persons)
        persons.append(dict(
            pid=pid, cohort=c, age=age, male=male, asthma=asthma, eczema=eczema,
            fam=fam, chosen=chosen, z_rating=zr,
        ))

        def add_row(rtype, t, reacted, z_t, prof_ids):
            hidden = int(rng.random() < hid_p[t])
            z_lab = None if z_t is None else z_t + hidden_eff * hidden + rng.normal(0, sigma_ev)
            rows.append(dict(
                p=pi, rtype=rtype, t=t, hidden=hidden, reacted=int(reacted),
                z=z_lab, prof=prof_ids,
            ))
            target_counts[t] += 1

        if forced_j0 is not None:
            # Ensure targeted oversampling directly adds rows for the rare allergen
            if rng.random() < 0.35:
                add_row("index", chosen[0], 1, z[0], [])
            else:
                add_row("in_profile", chosen[0], 1, z[0], chosen)
            return

        if rng.random() < P_INDEX:
            add_row("index", chosen[0], 1, z[0], [])
        n_a = int(rng.random() < P_A1) + int(rng.random() < P_A2 and len(chosen) > 1)
        for i in rng.choice(len(chosen), size=min(n_a, len(chosen)), replace=False):
            add_row("in_profile", chosen[int(i)], 1, z[int(i)], chosen)
        n_b = int(rng.random() < P_B1) + int(rng.random() < P_B2)
        for _ in range(n_b):
            cand = np.ones(K, bool)
            cand[chosen] = False
            linkv = P[chosen].max(axis=0)
            wB = linkv * np.sqrt(pc) * prof[:, b] if rng.random() < P_B_RELATED else pc * prof[:, b]
            wB = np.where(cand, wB, 0.0)
            if wB.sum() <= 0:
                wB = np.where(cand, pc, 0.0)
            t = int(rng.choice(K, p=wB / wB.sum()))
            p_react = 1.0 - np.prod(1.0 - P[chosen, t])
            asthma_react_mult = [0.0, 0.05, 0.10, 0.18][asthma]
            p_react = min(0.97, p_react * (1 + asthma_react_mult + 0.10 * eczema))
            reacted = rng.random() < p_react
            z_t = None
            if reacted:
                ws = W[chosen, t]
                m = int(np.argmax(ws))
                z_t = base(t) + u + ws[m] * v[m] + np.sqrt(1 - ws[m] ** 2) * rng.normal(0, sigma_v)
            add_row("cross", t, reacted, z_t, chosen)

    while len(rows) < n_unique:
        _simulate_person(forced_j0=None)

    rows = rows[:n_unique]
    # Recount after slice
    target_counts[:] = 0
    for r in rows:
        target_counts[r["t"]] += 1

    # A-M10: Oversample rare allergens so every allergen reaches >= min_rows_per_allergen rows
    if min_rows_per_allergen > 0:
        for k_idx in range(K):
            while target_counts[k_idx] < min_rows_per_allergen:
                _simulate_person(forced_j0=k_idx)

    return persons, rows, keys


def to_sev(z, cuts, gi, rng):
    s = np.digitize(z, cuts) + 1
    tilt = (s == 1) & (rng.random(len(z)) < gi * 0.15)
    return np.where(tilt, 2, s)


def build_tables(
    rng,
    n_unique: int = N_UNIQUE,
    min_rows_per_allergen: int = MIN_ROWS_PER_ALLERGEN,
    eval_variant: bool = False,
):
    persons, rows, keys = simulate(
        rng,
        n_unique=n_unique,
        min_rows_per_allergen=min_rows_per_allergen,
        eval_variant=eval_variant,
    )
    gi_p = np.array([kb.gi_prob(k) for k in keys])
    z_arr = np.array([np.nan if r["z"] is None else r["z"] for r in rows])
    cuts = np.quantile(z_arr[~np.isnan(z_arr)], np.cumsum(SEV_TARGET)[:-1])

    ratings = []
    for p in persons:
        r = to_sev(np.array(p["z_rating"]), cuts, gi_p[p["chosen"]], rng)
        err = rng.random(len(r)) < RATING_ERR
        r = np.clip(np.where(err, r + rng.choice([-1, 1], len(r)), r), 1, 3)
        ratings.append({keys[k]: int(x) for k, x in zip(p["chosen"], r)})

    t_arr = np.array([r["t"] for r in rows])
    sev = np.full(len(rows), np.nan)
    ok = ~np.isnan(z_arr)
    s = to_sev(z_arr[ok], cuts, gi_p[t_arr[ok]], rng)
    flip = rng.random(len(s)) < LABEL_FLIP
    sev[ok] = np.clip(np.where(flip, s + rng.choice([-1, 1], len(s)), s), 1, 3)

    recs = []
    for i, r in enumerate(rows):
        p = persons[r["p"]]
        recs.append(dict(
            person_id=p["pid"], source=p["cohort"], age=p["age"], sex=p["male"],
            has_asthma=p["asthma"], has_eczema=p["eczema"], family_history_allergy=p["fam"],
            profile={keys[k]: ratings[r["p"]][keys[k]] for k in r["prof"]},
            detected_allergen=keys[r["t"]], is_hidden_allergen_flag=r["hidden"],
            reacted=r["reacted"], severity=sev[i], row_type=r["rtype"],
        ))
    df = pd.DataFrame(recs)
    flags = pd.DataFrame([kb.protein_flags(k) for k in df.detected_allergen])
    return pd.concat([df, flags], axis=1)


def _typo(s, rng):
    if len(s) < 4:
        return s
    i = int(rng.integers(1, len(s) - 1))
    return s[:i] + s[i + 1:] if rng.random() < 0.5 else s[:i] + s[i + 1] + s[i] + s[i + 2:]


def make_raw(df, rng, n_dup: int = N_DUP, seed: int = SEED):
    """Turn the clean table into a messy, export-like file with person-consistent demographics (C-M6)."""
    n = len(df)
    pool = {}
    for canon, syn in kb.load_name_mapping().items():
        pool.setdefault(kb.MERGE.get(canon, canon), []).extend(syn)

    def messy_name(name):
        if rng.random() < 0.22 and pool.get(name):
            name = pool[name][int(rng.integers(len(pool[name])))]
            name = name.replace("_", " " if rng.random() < 0.6 else "_")
        if rng.random() < 0.12:
            name = name.title() if rng.random() < 0.5 else name.upper()
        if rng.random() < 0.08:
            name = f"  {name} " if rng.random() < 0.5 else f"{name}  "
        if rng.random() < 0.004:
            name = _typo(name.strip(), rng)
        return name

    raw = pd.DataFrame({
        "record_id": [f"R{i:06d}" for i in range(1, n + 1)],
        "person_id": df.person_id.map(lambda p: f"P{p:06d}"),
        "source": df.source,
    })
    raw["age"] = df.age.astype(float).to_numpy().copy()
    raw["sex"] = df.sex
    for c in ["has_asthma", "has_eczema", "family_history_allergy"]:
        raw[c] = df[c]

    seps = [";", "|", ","]
    profs = []
    for d in df.profile:
        sep = seps[int(rng.choice(3, p=[0.7, 0.15, 0.15]))]
        parts = []
        for k, r in d.items():
            rr = "" if rng.random() < RATING_MISSING else (f"{r}.0" if rng.random() < 0.05 else str(r))
            parts.append(f"{messy_name(k)}:{rr}")
        profs.append(sep.join(parts))
    raw["profile"] = profs
    raw["detected_allergen"] = [messy_name(k) for k in df.detected_allergen]
    raw["is_hidden_allergen_flag"] = df.is_hidden_allergen_flag
    for c in kb.PROTEIN_COLS:
        raw[c] = df[c].to_numpy().copy()
    raw["reacted"] = df.reacted
    raw["severity"] = df.severity.astype(float).to_numpy().copy()

    # C-M6: Compute demographic missingness masks GROUPED BY person_id so a person never has mixed NaN/present
    pid_series = df["person_id"].to_numpy()
    unique_pids, inv_idx = np.unique(pid_series, return_inverse=True)
    # Use each person's cohort missingness multiplier
    first_pos = np.zeros(len(unique_pids), dtype=int)
    for row_i in range(n - 1, -1, -1):
        first_pos[inv_idx[row_i]] = row_i
    person_miss = df.source.iloc[first_pos].map(lambda s: COHORTS[s]["miss"]).to_numpy()

    def _person_mask(base_rate: float) -> np.ndarray:
        p_flags = rng.random(len(unique_pids)) < (base_rate * person_miss)
        return p_flags[inv_idx]

    male, female = ["M", "Male", "male", "1", "m"], ["F", "Female", "female", "0", "f"]
    sex = np.array(
        [male[int(rng.integers(5))] if s == 1 else female[int(rng.integers(5))] for s in raw.sex],
        dtype=object,
    )
    sex[_person_mask(0.012)] = None
    raw["sex"] = sex

    # C-C1: Never write literal "None" (which pandas default na_values silently eats into NaN)
    asthma_strings = {
        0: ["0", "No", "no", "No asthma", "N"],
        1: ["1", "Mild", "mild", "1.0", "mild"],
        2: ["2", "Moderate", "moderate", "mod", "2.0"],
        3: ["3", "Severe", "severe", "sev", "3.0"],
    }
    # C-M6: Legacy binary asthma flag also applied per person so a person's asthma isn't mixed NaN/level
    person_legacy_asthma = (rng.random(len(unique_pids)) < 0.007)[inv_idx]
    raw_asthma_list = []
    for row_i, x in enumerate(raw["has_asthma"]):
        xv = int(x)
        if xv > 0 and person_legacy_asthma[row_i]:
            raw_asthma_list.append(rng.choice(["yes", "Yes", "true", "True", "Y", "y"]))
        else:
            strs = asthma_strings[xv]
            raw_asthma_list.append(strs[int(rng.integers(len(strs)))])
    raw_asthma = np.array(raw_asthma_list, dtype=object)
    raw_asthma[_person_mask(0.015)] = None
    raw["has_asthma"] = raw_asthma

    yes, no = ["1", "Y", "Yes", "yes", "True"], ["0", "N", "No", "no", "False"]
    for c, m0 in [
        ("has_eczema", 0.015),
        ("family_history_allergy", 0.04),
        ("is_hidden_allergen_flag", 0.0),
        ("reacted", 0.0),
    ]:
        v = np.array(
            [yes[int(rng.integers(5))] if x == 1 else no[int(rng.integers(5))] for x in raw[c]],
            dtype=object,
        )
        if m0:
            v[_person_mask(m0)] = None
        raw[c] = v

    # C-M6: Age missingness and impossible-age corruption grouped by person_id; infant fractional age already set in simulate()
    age = raw.age.to_numpy().copy()
    age[_person_mask(0.02)] = np.nan
    bad_p = rng.random(len(unique_pids)) < 0.004
    bad_vals = rng.choice([-1.0, 150.0, 999.0], len(unique_pids))
    bad_mask = bad_p[inv_idx]
    age[bad_mask] = bad_vals[inv_idx][bad_mask]
    raw["age"] = age

    for c in kb.PROTEIN_COLS:
        f = rng.random(n) < 0.008
        raw.loc[f, c] = 1 - raw.loc[f, c]
    sev = raw.severity.to_numpy().copy()
    badlab = (df.reacted.to_numpy() == 1) & (rng.random(n) < 0.0025)
    sev[badlab] = rng.choice([0, 6, np.nan], badlab.sum())
    raw["severity"] = sev

    actual_dup = min(int(n_dup), len(raw))
    if actual_dup > 0:
        raw = pd.concat([raw, raw.sample(actual_dup, random_state=seed)], ignore_index=True)
    return raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def write_data_card(path, df, n_raw: int, n_dup: int):
    mix = df[df.reacted == 1].severity.value_counts(normalize=True).sort_index().round(3).to_dict()
    asthma_dist = df.has_asthma.value_counts(normalize=True).sort_index().round(3).to_dict()
    min_allergen_rows = int(df["detected_allergen"].value_counts().min())
    path.write_text(f"""# AllerScan synthetic dataset

Synthetic, literature-shaped records. NOT patient data. Not for medical decisions.

Rows: {n_raw:,} raw ({n_dup} exact duplicates inside). Minimum rows per allergen: {min_allergen_rows}.
Target: `severity` 1-3 (1=Mild, 2=Moderate, 3=Severe) when `reacted` = 1.
Severity mix among reacting rows: {mix}
Asthma levels (0=No, 1=Mild, 2=Moderate, 3=Severe): {asthma_dist}
Row types: index (no known allergens), in_profile (target is one of the person's own allergens,
with their own ratings), cross (target is not in the profile; may or may not react).
Group key: `person_id`. Source cohorts (`source`) are for validation only, not model inputs.
""", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="AllerScan v3 synthetic dataset generator")
    ap.add_argument("--eval-variant", action="store_true",
                    help="Generate an out-of-formula test dataset with altered coefficients/noise/age curve")
    ap.add_argument("--n-unique", type=int, default=N_UNIQUE, help="Base unique row count before rare-allergen floor")
    ap.add_argument("--min-per-allergen", type=int, default=MIN_ROWS_PER_ALLERGEN,
                    help="Minimum rows per canonical allergen (default: 300)")
    ap.add_argument("--n-dup", type=int, default=N_DUP, help="Number of exact duplicate rows to inject")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="Output directory")
    ap.add_argument("--seed", type=int, default=None, help="Random seed override")
    ap.add_argument("--write-card", type=Path, default=None, help="Optional explicit DATA_CARD.md export path")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else (EVAL_VARIANT_SEED if args.eval_variant else SEED)
    rng = np.random.default_rng(seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_tables(
        rng,
        n_unique=args.n_unique,
        min_rows_per_allergen=args.min_per_allergen,
        eval_variant=args.eval_variant,
    )
    raw = make_raw(df, rng, n_dup=args.n_dup, seed=seed)
    out_name = "allergy_eval_variant.csv" if args.eval_variant else "allergy_raw_50k.csv"
    out_csv = out_dir / out_name
    raw.to_csv(out_csv, index=False)
    if not args.eval_variant:
        mix = df[df.reacted == 1].severity.value_counts(normalize=True).sort_index().round(3).to_dict()
        asthma_dist = df.has_asthma.value_counts(normalize=True).sort_index().round(3).to_dict()
        min_all_rows = int(df["detected_allergen"].value_counts().min())
        fp = fingerprint_files([out_csv])
        with start_run(
            "dataset_card",
            "training/generate_dataset.py",
            source_fingerprint=fp,
            metadata={
                "seed": seed,
                "n_unique": args.n_unique,
                "n_dup": args.n_dup,
                "min_per_allergen": args.min_per_allergen,
                "out_csv": str(out_csv),
            },
        ) as run:
            run.add_metric("dataset_card", "summary", "raw_rows", value_num=float(len(raw)), unit="count")
            run.add_metric("dataset_card", "summary", "exact_duplicates", value_num=float(args.n_dup), unit="count")
            run.add_metric("dataset_card", "summary", "min_rows_per_allergen", value_num=float(min_all_rows), unit="count")
            for k, v in mix.items():
                run.add_metric("dataset_card", "severity_mix", str(k), value_num=float(v), unit="ratio")
            for k, v in asthma_dist.items():
                run.add_metric("dataset_card", "asthma_levels", str(k), value_num=float(v), unit="ratio")
            print(f"Stored dataset_card run_id={run.run_id} in SQLite reporting store.")
        if args.write_card is not None:
            args.write_card.parent.mkdir(parents=True, exist_ok=True)
            write_data_card(args.write_card, df, n_raw=len(raw), n_dup=args.n_dup)

    print(f"[synthetic data{' — eval variant' if args.eval_variant else ''}] raw rows: {len(raw):,}   persons: {df.person_id.nunique():,}")
    print("row types:", df.row_type.value_counts(normalize=True).round(3).to_dict())
    print("rows by source:", df.source.value_counts(normalize=True).round(3).to_dict())
    r = df[df.reacted == 1]
    print("severity mix (reacting rows):", r.severity.value_counts(normalize=True).sort_index().round(3).to_dict())
    print("severe (Level 3) share by source:", r.groupby("source").severity.apply(lambda s: round((s == 3).mean(), 3)).to_dict())
    print("cross rows that react:", round(df[df.row_type == "cross"].reacted.mean(), 3))
    print("min rows per allergen:", int(df["detected_allergen"].value_counts().min()))


if __name__ == "__main__":
    main()
