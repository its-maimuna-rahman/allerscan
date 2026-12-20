"""
Inference for the app using the Tri-Model GBDT Ensemble (LightGBM + XGBoost + CatBoost)
with the 3-grade clinical severity triage scale:
  Level 1: Mild / Localized (oral itch, localized hives)
  Level 2: Moderate / Systemic (spreading hives, angioedema, GI distress)
  Level 3: Severe / Anaphylaxis (respiratory difficulty, tight throat, epinephrine needed)

predict_severity(query) returns, for one detected allergen:
  mode              "profile"            listed in user profile (their own rating is used)
                    "profile_match_only" listed in profile, allergen not yet in trained model
                    "cross"              not listed, link >= CROSS_LINK_THRESHOLD (0.20)
                    "unrelated"          not listed, link < CROSS_LINK_THRESHOLD
                    "general"            the user listed nothing, population estimate
  severity_score    1-3 (safety rule via decide_severity)
  probabilities     P(level 1..3), rounded with largest-remainder so sum == 1.000
  p_react           chance the user reacts at all (cross / unrelated modes only)
  related           the listed allergen it is most closely linked to, with link strength
  weak_link_text    explicit warning text when 0.05 <= link < 0.20 (A-M5)
  cross_evidence    'cited' | 'assumed' | 'group_default' | 'none'
  limited_evidence  True when evidence is assumed/group_default/none
  no_known_cross_note explicit message when profile allergens have no >=20% cross links
  drivers           what pushed the estimate up or down (blended TreeSHAP across ensemble)
  warnings          sanitization / metadata / degraded-ensemble warnings
"""
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

import allergen_kb as kb
import cross_reactivity as xr
import input_validation as iv
import pipeline as pl

logger = logging.getLogger("allerscan.model")

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = Path(__file__).parent / "allergy_model.joblib"
PORTABLE_DIR = ROOT / "models"
PORTABLE_META = PORTABLE_DIR / "artifact_meta.json"

CROSS_MIN = xr.CROSS_LINK_THRESHOLD  # Single shared constant (0.20, A-H10)
CAT_COLS = ["detected_allergen", "allergen_group"]
DEFAULT_BLEND_WEIGHTS = {"lgb": 0.35, "xgb": 0.30, "cat": 0.35}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _current_versions() -> Dict[str, str]:
    import catboost
    return {
        "xgboost": getattr(xgb, "__version__", ""),
        "lightgbm": getattr(lgb, "__version__", ""),
        "catboost": getattr(catboost, "__version__", ""),
        "numpy": getattr(np, "__version__", ""),
        "pandas": getattr(pd, "__version__", ""),
        "sklearn": getattr(sklearn, "__version__", ""),
    }


def verify_artifact_metadata(meta_path: Path, base_dir: Optional[Path] = None) -> List[str]:
    """
    Verify file sha256 checksums and library versions recorded in artifact_meta.json (A-H2).
    Returns a list of human-readable warning strings (empty if everything matches).
    """
    warnings: List[str] = []
    if not meta_path.exists():
        return warnings
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Could not read model metadata ({meta_path.name}): {exc}"]

    root = base_dir if base_dir is not None else meta_path.parent
    file_hashes = meta.get("file_sha256") or {}
    for rel_name, expected_hash in file_hashes.items():
        fpath = root / rel_name
        if not fpath.exists():
            warnings.append(f"Model file missing from metadata check: {rel_name}.")
            continue
        actual_hash = _sha256_file(fpath)
        if actual_hash != expected_hash:
            warnings.append(
                f"Model file checksum mismatch for {rel_name} (expected {expected_hash[:12]}..., got {actual_hash[:12]}...)."
            )

    recorded_versions = meta.get("versions") or {}
    current_versions = _current_versions()
    for lib, rec_ver in recorded_versions.items():
        cur_ver = current_versions.get(lib)
        if rec_ver and cur_ver and str(rec_ver).split(".")[:2] != str(cur_ver).split(".")[:2]:
            warnings.append(
                f"Library version mismatch for {lib}: model built with {rec_ver}, running with {cur_ver}."
            )
    return warnings


def _force_xgb_cpu(model) -> None:
    """Ensure a loaded XGBoost model runs strictly on CPU (A-H2)."""
    try:
        model.set_params(device="cpu")
    except Exception:
        pass
    try:
        booster = model.get_booster()
        booster.set_param({"device": "cpu"})
    except Exception:
        pass


def _load_portable(meta_path: Path):
    """Load portable CPU artifacts (.ubj/.json, .cbm, .txt) described by artifact_meta.json."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base = meta_path.parent
    load_warnings = verify_artifact_metadata(meta_path, base_dir=base)
    files = meta.get("files") or {}

    def _load_family(section_key: str, is_binary: bool):
        sec = files.get(section_key) or {}
        lgb_ms, xgb_ms, cat_ms = [], [], []
        for rel in sec.get("lgb", []):
            lgb_ms.append(lgb.Booster(model_file=str(base / rel)))
        for rel in sec.get("xgb", []):
            clf = xgb.XGBClassifier(enable_categorical=True, tree_method="hist", device="cpu")
            clf.load_model(str(base / rel))
            _force_xgb_cpu(clf)
            xgb_ms.append(clf)
        for rel in sec.get("cat", []):
            # GPU-trained .cbm predicts on CPU; never call set_params on a fitted CatBoost model
            cb = CatBoostClassifier()
            cb.load_model(str(base / rel))
            cat_ms.append(cb)
        return lgb_ms, xgb_ms, cat_ms

    sev_lgb, sev_xgb, sev_cat = _load_family("sev_models", is_binary=False)
    react_lgb, react_xgb, react_cat = _load_family("react_models", is_binary=True)
    art = dict(meta)
    art["_load_warnings"] = load_warnings
    return art, sev_lgb, sev_xgb, sev_cat, react_lgb, react_xgb, react_cat


@lru_cache(maxsize=1)
def _load():
    # Prefer portable CPU directory if present and complete
    if PORTABLE_META.exists():
        try:
            meta = json.loads(PORTABLE_META.read_text(encoding="utf-8"))
            if meta.get("format") == "portable_v3" and meta.get("files"):
                return _load_portable(PORTABLE_META)
        except Exception as exc:
            logger.warning("Portable model load failed, falling back to joblib: %s", exc)

    load_warnings: List[str] = []
    if PORTABLE_META.exists():
        load_warnings.extend(verify_artifact_metadata(PORTABLE_META, base_dir=PORTABLE_DIR))

    art = joblib.load(ARTIFACT)
    if isinstance(art.get("sev_models"), dict):
        sev_lgb = [lgb.Booster(model_str=s) for s in art["sev_models"].get("lgb", [])]
        sev_xgb = list(art["sev_models"].get("xgb", []))
        sev_cat = list(art["sev_models"].get("cat", []))
        react_lgb = [lgb.Booster(model_str=s) for s in art["react_models"].get("lgb", [])]
        react_xgb = list(art["react_models"].get("xgb", []))
        react_cat = list(art["react_models"].get("cat", []))
    else:
        sev_lgb = [lgb.Booster(model_str=s) for s in art.get("sev_models", [])]
        sev_xgb, sev_cat = [], []
        react_lgb = [lgb.Booster(model_str=s) for s in art.get("react_models", [])]
        react_xgb, react_cat = [], []

    for m in sev_xgb + react_xgb:
        _force_xgb_cpu(m)

    art["_load_warnings"] = load_warnings
    return art, sev_lgb, sev_xgb, sev_cat, react_lgb, react_xgb, react_cat


def model_info() -> dict:
    try:
        art, _, _, _, _, _, _ = _load()
    except Exception as exc:                                    # noqa: BLE001
        return {"error": f"Model not available: {exc}"}
    info = {
        k: art.get(k)
        for k in (
            "trained_at", "n_rows", "severe_threshold", "test_severity",
            "test_reactivity", "seeds", "num_classes", "algorithms",
        )
    }
    info["load_warnings"] = list(art.get("_load_warnings", []))
    return info


def decide_severity(proba, threshold: float) -> int:
    """
    Shared decision rule imported by both src/model.py and training/train_model.py (C-H1).
    Level 3 (index 2) if P(Level 3) >= threshold; otherwise best of Level 1 (0) or Level 2 (1).
    """
    arr = np.asarray(proba, dtype=float)
    if arr[2] >= threshold:
        return 2
    return int(np.argmax(arr[:2]))


# Backward-compatible alias
_decide = decide_severity


def round_probabilities(proba, decimals: int = 3) -> List[float]:
    """Largest-remainder rounding so rounded probabilities sum to 1.000 (A-L6)."""
    arr = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
    total = float(arr.sum())
    if total > 0:
        arr = arr / total
    else:
        arr = np.full(len(arr), 1.0 / max(1, len(arr)))
    scale = 10 ** decimals
    raw = arr * scale
    floors = np.floor(raw).astype(int)
    rem = raw - floors
    deficit = int(scale - floors.sum())
    if deficit > 0:
        for i in np.argsort(-rem)[:deficit]:
            floors[i] += 1
    elif deficit < 0:
        for i in np.argsort(rem)[:-deficit]:
            if floors[i] > 0:
                floors[i] -= 1
    return [round(int(v) / scale, decimals) for v in floors]


def round_percentages_100(proba) -> List[int]:
    """Largest-remainder integer percentages summing to 100 (A-L6)."""
    vals = round_probabilities(proba, decimals=2)
    return [int(round(v * 100)) for v in vals]


def _predict_ensemble_guarded(
    X: pd.DataFrame,
    lgb_models,
    xgb_models,
    cat_models,
    is_binary: bool = False,
) -> Tuple[Optional[np.ndarray], List[str], int, int]:
    """
    Calibrated blend: 35% LightGBM + 30% XGBoost + 35% CatBoost.
    Guards every individual ensemble member with try/except (A-H2):
    failed members are dropped, family weights are renormalised, and a warning is returned.
    """
    n_total = len(lgb_models) + len(xgb_models) + len(cat_models)
    n_ok = 0
    warnings: List[str] = []
    family_preds: List[Tuple[float, np.ndarray]] = []

    if lgb_models:
        ok_preds = []
        for idx_m, b in enumerate(lgb_models):
            try:
                ok_preds.append(np.asarray(b.predict(X), dtype=float))
                n_ok += 1
            except Exception as exc:
                logger.warning("LightGBM member %d failed: %s", idx_m, exc)
        if ok_preds:
            family_preds.append((DEFAULT_BLEND_WEIGHTS["lgb"], np.mean(ok_preds, axis=0)))

    if xgb_models:
        ok_preds = []
        for idx_m, m in enumerate(xgb_models):
            try:
                p = m.predict_proba(X)[:, 1] if is_binary else m.predict_proba(X)
                ok_preds.append(np.asarray(p, dtype=float))
                n_ok += 1
            except Exception as exc:
                logger.warning("XGBoost member %d failed: %s", idx_m, exc)
        if ok_preds:
            family_preds.append((DEFAULT_BLEND_WEIGHTS["xgb"], np.mean(ok_preds, axis=0)))

    if cat_models:
        Xc = X.copy()
        for c in CAT_COLS:
            if c in Xc.columns:
                Xc[c] = Xc[c].astype(str)
        ok_preds = []
        for idx_m, m in enumerate(cat_models):
            try:
                p = m.predict_proba(Xc)[:, 1] if is_binary else m.predict_proba(Xc)
                ok_preds.append(np.asarray(p, dtype=float))
                n_ok += 1
            except Exception as exc:
                logger.warning("CatBoost member %d failed: %s", idx_m, exc)
        if ok_preds:
            family_preds.append((DEFAULT_BLEND_WEIGHTS["cat"], np.mean(ok_preds, axis=0)))

    if n_total > 0 and n_ok < n_total:
        warnings.append(f"Running with {n_ok} of {n_total} models.")

    if not family_preds:
        return None, warnings, 0, n_total

    total_w = sum(w for w, _ in family_preds)
    blended = sum(w * p for w, p in family_preds) / total_w
    return blended, warnings, n_ok, n_total


def _predict_ensemble(X, lgb_models, xgb_models, cat_models, is_binary=False):
    """Backward-compatible wrapper returning blended prediction array."""
    pred, _warnings, _n_ok, _n_total = _predict_ensemble_guarded(
        X, lgb_models, xgb_models, cat_models, is_binary=is_binary
    )
    if pred is None:
        raise RuntimeError("All ensemble models failed to produce a prediction.")
    return pred


def _compute_ensemble_shap(
    X: pd.DataFrame,
    sev_lgb,
    sev_xgb,
    sev_cat,
) -> Optional[np.ndarray]:
    """
    Blended TreeSHAP across LightGBM (0.35), XGBoost (0.30), and CatBoost (0.35) (C-M7).
    Guards empty sev_lgb or failing members so SHAP never crashes prediction.
    Returns shape (3, n_features) or None if no SHAP could be computed.
    """
    n_feat = X.shape[1]
    family_contribs: List[Tuple[float, np.ndarray]] = []

    if sev_lgb:
        lgb_c = []
        for b in sev_lgb:
            try:
                c = np.asarray(b.predict(X, pred_contrib=True)[0], dtype=float).reshape(3, -1)[:, :n_feat]
                if c.shape == (3, n_feat):
                    lgb_c.append(c)
            except Exception:
                continue
        if lgb_c:
            family_contribs.append((DEFAULT_BLEND_WEIGHTS["lgb"], np.mean(lgb_c, axis=0)))

    if sev_xgb:
        xgb_c = []
        try:
            dm = xgb.DMatrix(X, enable_categorical=True)
        except Exception:
            dm = None
        if dm is not None:
            for m in sev_xgb:
                try:
                    raw = np.asarray(m.get_booster().predict(dm, pred_contribs=True)[0], dtype=float)
                    # XGBoost multiclass pred_contribs shape is (n_classes, n_features + 1) or (n_features + 1, n_classes)
                    if raw.shape == (3, n_feat + 1):
                        c = raw[:, :n_feat]
                    elif raw.shape == (n_feat + 1, 3):
                        c = raw[:n_feat, :].T
                    else:
                        continue
                    xgb_c.append(c)
                except Exception:
                    continue
        if xgb_c:
            family_contribs.append((DEFAULT_BLEND_WEIGHTS["xgb"], np.mean(xgb_c, axis=0)))

    if sev_cat:
        cat_c = []
        Xc = X.copy()
        cat_idx = [i for i, col in enumerate(Xc.columns) if col in CAT_COLS]
        for col in CAT_COLS:
            if col in Xc.columns:
                Xc[col] = Xc[col].astype(str)
        try:
            pool = Pool(Xc, cat_features=cat_idx)
        except Exception:
            pool = None
        if pool is not None:
            for m in sev_cat:
                try:
                    raw = np.asarray(m.get_feature_importance(pool, type="ShapValues")[0], dtype=float)
                    if raw.shape == (3, n_feat + 1):
                        c = raw[:, :n_feat]
                    elif raw.shape == (n_feat + 1, 3):
                        c = raw[:n_feat, :].T
                    else:
                        continue
                    cat_c.append(c)
                except Exception:
                    continue
        if cat_c:
            family_contribs.append((DEFAULT_BLEND_WEIGHTS["cat"], np.mean(cat_c, axis=0)))

    if not family_contribs:
        return None

    tot_w = sum(w for w, _ in family_contribs)
    return sum(w * c for w, c in family_contribs) / tot_w


def apply_rating_guard(
    proba: np.ndarray,
    profile: Dict[str, Optional[int]],
    target: str,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Inference rating guard for cross-reactive targets (A-M10).

    For target allergen `target` NOT rated/listed by the user, if the user has one or more
    rated allergens `r` with link(r, target) >= CROSS_LINK_THRESHOLD:
      - Let max_rating = max(rating) across those linked rated allergens.
      - Cap expected level E <= max_rating + (0.25 if max_link >= 0.50 else 0.50).
      - Scale P(L2) and P(L3) down proportionally when E > cap_e (never raise an estimate).
      - Never override the user's own rating for a listed allergen.

    Returns (adjusted_proba, driver_label_or_None).
    """
    arr = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
    s = float(arr.sum())
    if s > 0:
        arr = arr / s

    if not profile or target in profile:
        return arr, None

    linked_rated = []
    for k, rating in profile.items():
        if rating is None or pd.isna(rating):
            continue
        lk = xr.link(k, target)
        if lk >= xr.CROSS_LINK_THRESHOLD:
            linked_rated.append((k, int(rating), lk))

    if not linked_rated:
        return arr, None

    max_rating = max(r for _, r, _ in linked_rated)
    # Pick controlling allergen: highest rating, tie-break by strongest link
    ctrl_name, _, _ = max(linked_rated, key=lambda t: (t[1], t[2]))
    max_link = max(lk for _, _, lk in linked_rated)

    margin = 0.25 if max_link >= 0.50 else 0.50
    cap_e = float(max_rating) + margin
    cur_e = float(np.dot([1.0, 2.0, 3.0], arr))

    if cur_e <= cap_e or cap_e >= 3.0 or cur_e <= 1.0:
        return arr, None

    # E = 1 + p1 + 2*p2 -> scale excess (p1 + 2*p2) by alpha so new_E == cap_e
    excess = cur_e - 1.0
    target_excess = max(0.0, cap_e - 1.0)
    alpha = min(1.0, target_excess / excess)
    new_p1 = arr[1] * alpha
    new_p2 = arr[2] * alpha
    new_p0 = max(0.0, 1.0 - new_p1 - new_p2)
    guarded = np.array([new_p0, new_p1, new_p2], dtype=float)
    guarded = guarded / guarded.sum()

    driver_label = f"Capped by your own rating of {kb.pretty(ctrl_name)} ({max_rating})"
    return guarded, driver_label


def _label(name, x, ctx):
    v = x[name]
    # B-L17: Never emit a ghost driver for a missing (NaN) feature
    if pd.isna(v):
        return None
    if name == "self_rating":
        return f"Your own rating ({int(v)}/3)"
    if name == "related_sev":
        return None if not ctx["related"] else f"Your {kb.pretty(ctx['related']['name'])} rating ({int(v)}/3)"
    if name == "related_wmean_sev":
        return "Your ratings of related allergens"
    if name == "max_linked_rating":
        return "Your highest rating among related allergens"
    if name == "related_link":
        # A-H10: Same shared CROSS_LINK_THRESHOLD (0.20) as display and feature counting
        return None if float(v) < xr.CROSS_LINK_THRESHOLD or not ctx["related"] else f"Close to your {kb.pretty(ctx['related']['name'])} allergy"
    if name in ("max_other_sev", "mean_other_sev"):
        return "Your ratings of your other allergens"
    if name == "target_in_profile":
        return "Listed in your profile" if v == 1 else "Not in your profile"
    if name == "n_other_known":
        return f"{int(v)} other known allergen(s)"
    if name in ("n_related_known", "n_same_group_known", "same_group_max_sev"):
        return None if v == 0 else "Related allergens in your profile"
    if name == "detected_allergen":
        return f"Allergen: {kb.pretty(v)}"
    if name == "allergen_group":
        return f"Food group: {kb.pretty(v)}"
    if name == "age":
        return f"Age {v:.0f}"
    if name in kb.PROTEIN_COLS:
        return f"Protein family: {kb.pretty(name)}" if v == 1 else None
    if name == "has_asthma":
        asthma_labels = {1: "Mild asthma", 2: "Moderate asthma", 3: "Severe asthma"}
        return asthma_labels.get(int(v)) if v > 0 else None
    nice = {
        "has_eczema": "Eczema",
        "family_history_allergy": "Family history",
        "is_hidden_allergen_flag": "Hidden or trace source",
        "atopic_burden": "Overall atopic burden",
        "n_protein_families": "Protein families",
        "sex": "Sex",
    }
    if name in ("has_eczema", "family_history_allergy", "is_hidden_allergen_flag"):
        return nice[name] if v == 1 else None
    return nice.get(name)


def predict_severity(q: dict) -> dict:
    # A-H12 / B-L17: Validate and sanitize query inputs at the top of inference
    clean_q, warnings = iv.sanitize_profile(q)
    unknown_profile_allergens = clean_q.pop("_unknown_profile_allergens", [])
    duplicate_profile_notes = clean_q.pop("_duplicate_profile_notes", [])

    try:
        art, sev_lgb, sev_xgb, sev_cat, react_lgb, react_xgb, react_cat = _load()
    except Exception as exc:                                    # noqa: BLE001
        return {"error": f"Model artifacts not loaded: {exc}", "warnings": warnings}

    load_warnings = list(art.get("_load_warnings", []))
    warnings = load_warnings + warnings

    target = kb.canonicalize(clean_q.get("detected_allergen", ""))
    if target is None:
        return {
            "error": f"Unknown allergen: {clean_q.get('detected_allergen')!r}",
            "warnings": warnings,
        }

    profile: Dict[str, Optional[int]] = clean_q.get("known_allergens") or {}
    in_profile = target in profile

    # Decision 7: Profile-match-only mode for KB allergens without model rows
    trained_allergens = art.get("trained_allergens")
    if trained_allergens is not None:
        has_model_support = target in set(trained_allergens)
    else:
        has_model_support = target not in kb.PROFILE_MATCH_ONLY_ALLERGENS

    if not has_model_support:
        user_rating = profile.get(target) if in_profile else None
        if in_profile:
            unrated = user_rating is None
            lvl = int(user_rating) if not unrated else 2
            return {
                "allergen": target,
                "mode": "profile_match_only",
                "in_profile": True,
                "model_estimate": None,
                "severity_score": lvl,
                "level": lvl,
                "unrated": unrated,
                "probabilities": None,
                "expected_level": None,
                "severe_risk": None,
                "severe_flag": bool(lvl == 3),
                "p_react": None,
                "related": None,
                "rating": None if unrated else lvl,
                "drivers": [],
                "warnings": warnings,
                "unknown_profile_allergens": unknown_profile_allergens,
                "duplicate_profile_notes": duplicate_profile_notes,
                "cross_evidence": "none",
                "limited_evidence": False,
                "weak_link_text": None,
                "no_known_cross_note": None,
                "note": "Matched your listed allergen. Severity uses your own rating (no model estimate).",
            }
        mode_unmodelled = "general" if not profile else "unrelated"
        return {
            "allergen": target,
            "mode": mode_unmodelled,
            "in_profile": False,
            "model_estimate": None,
            "severity_score": 2 if mode_unmodelled == "general" else 1,
            "level": 2 if mode_unmodelled == "general" else 1,
            "probabilities": None,
            "expected_level": None,
            "severe_risk": None,
            "severe_flag": False,
            "p_react": 0.0 if profile else None,
            "related": None,
            "rating": None,
            "drivers": [],
            "warnings": warnings,
            "unknown_profile_allergens": unknown_profile_allergens,
            "duplicate_profile_notes": duplicate_profile_notes,
            "cross_evidence": "none",
            "limited_evidence": False,
            "weak_link_text": None,
            "no_known_cross_note": None,
            "note": "No model estimate for this allergen yet.",
        }

    df = pl.build_query_df(
        profile,
        target,
        age=clean_q.get("age"),
        sex=clean_q.get("sex"),
        asthma=clean_q.get("asthma_flag"),
        eczema=clean_q.get("eczema_flag"),
        family=clean_q.get("family_history_flag"),
        hidden=clean_q.get("is_hidden_allergen"),
    )
    X_full = pl.make_features(df, allergen_categories=art.get("trained_allergens"))

    sev_feature_cols = art.get("features") or pl.FEATURES
    react_feature_cols = art.get("react_features") or pl.REACT_FEATURES
    X_sev = X_full[[c for c in sev_feature_cols if c in X_full.columns]]
    X_react = X_full[[c for c in react_feature_cols if c in X_full.columns]]

    raw_sev_pred, sev_warn, _n_ok_s, _n_tot_s = _predict_ensemble_guarded(
        X_sev, sev_lgb, sev_xgb, sev_cat, is_binary=False
    )
    warnings.extend(sev_warn)
    if raw_sev_pred is None:
        return {
            "error": "All ensemble models failed to produce a severity prediction.",
            "warnings": warnings,
            "unknown_profile_allergens": unknown_profile_allergens,
            "duplicate_profile_notes": duplicate_profile_notes,
        }

    proba = np.asarray(raw_sev_pred[0], dtype=float)

    # A-M10: Apply inference rating guard for unrated cross-reactive targets
    proba, guard_driver = apply_rating_guard(proba, profile, target)

    # C-H1: Unified decision rule
    idx = decide_severity(proba, art["severe_threshold"])

    others = {k: v for k, v in profile.items() if k != target}
    related = None
    if others:
        k_best = max(others, key=lambda k: xr.link(k, target))
        related = {
            "name": k_best,
            "link": round(xr.link(k_best, target), 3),
            "rating": others[k_best],
        }

    p_react = None
    if profile and not in_profile:
        raw_react_pred, react_warn, _n_ok_r, _n_tot_r = _predict_ensemble_guarded(
            X_react, react_lgb, react_xgb, react_cat, is_binary=True
        )
        for w in react_warn:
            if w not in warnings:
                warnings.append(w)
        if raw_react_pred is not None:
            p_react = float(raw_react_pred[0])

    # A-H10: "cross" strictly requires link >= CROSS_LINK_THRESHOLD (0.20) — never p_react alone!
    if in_profile:
        mode = "profile"
    elif not profile:
        mode = "general"
    elif related and related["link"] >= xr.CROSS_LINK_THRESHOLD:
        mode = "cross"
    else:
        mode = "unrelated"

    # Cross evidence, weak-link wording (A-M5), and NO_KNOWN_CROSS note (A-H10)
    cross_evidence = xr.pair_evidence(related["name"], target) if related else "none"
    limited_evidence = xr.is_limited_evidence(related["name"], target) if related else False
    weak_link_text = None
    if mode == "unrelated" and related is not None:
        weak_link_text = xr.weak_link_message(related["link"])

    no_known_cross_note = None
    if mode == "unrelated" and weak_link_text is None and profile:
        if all(not xr.has_known_cross(k) for k in profile):
            no_known_cross_note = "No well-established cross-reactions known for this allergen."

    # C-M7: Blended TreeSHAP with empty sev_lgb guard
    contrib = _compute_ensemble_shap(X_sev, sev_lgb, sev_xgb, sev_cat)
    ctx = {"related": related}
    xr_row = X_sev.iloc[0]
    drivers = []
    if guard_driver:
        drivers.append({"label": guard_driver, "impact": -0.5})
    if contrib is not None:
        for name, val in sorted(zip(X_sev.columns, contrib[idx]), key=lambda t: -abs(t[1])):
            label = _label(name, xr_row, ctx)
            if label and abs(val) >= 0.03:
                drivers.append({"label": label, "impact": round(float(val), 3)})
    drivers = drivers[:6]

    rounded_probs = round_probabilities(proba, decimals=3)
    # A-L6: Do not show severe_flag in general mode (no user profile)
    severe_flag = False if mode == "general" else bool(proba[2] >= art["severe_threshold"])

    result = {
        "allergen": target,
        "mode": mode,
        "in_profile": in_profile,
        "severity_score": idx + 1,
        "probabilities": rounded_probs,
        "probabilities_pct": round_percentages_100(proba),
        "expected_level": round(float(np.dot([1, 2, 3], proba)), 2),
        "severe_risk": round(float(proba[2]), 3),
        "severe_flag": severe_flag,
        "p_react": None if p_react is None else round(p_react, 3),
        "related": related,
        "rating": profile.get(target) if in_profile else None,
        "drivers": drivers,
        "warnings": warnings,
        "unknown_profile_allergens": unknown_profile_allergens,
        "duplicate_profile_notes": duplicate_profile_notes,
        "cross_evidence": cross_evidence,
        "limited_evidence": limited_evidence,
        "weak_link_text": weak_link_text,
        "no_known_cross_note": no_known_cross_note,
    }
    if mode == "cross":
        result["cross_disclaimer"] = "Severity can differ between foods. Treat unknown foods with care."
    return result
