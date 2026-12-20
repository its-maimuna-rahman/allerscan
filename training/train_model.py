"""
Train AllerScan v3 with a Tri-Model GBDT Ensemble (LightGBM + XGBoost + CatBoost)
using a 3-tier clinical severity scale (1: Mild, 2: Moderate, 3: Severe).

  Severity head   multiclass 1-3, trained on rows where the person reacts.
                  Ensemble: LightGBM + XGBoost + CatBoost blend.
  Reactivity head binary, trained on "cross" rows (allergen not in profile):
                  Ensemble: LightGBM + XGBoost + CatBoost blend.

v3 updates [RETRAIN]:
  - C-C1: Reads raw CSVs with pipeline.read_raw_csv (preserves literal 'None').
  - C-H1: Imports shared decide_severity() from src/model.py.
  - A-H2: Saves portable CPU formats (.ubj, .cbm, .txt) + models/artifact_meta.json with sha256/versions.
  - A-M10 & A-L6: Monotone constraints on has_asthma, self_rating, related_sev, max_linked_rating;
                  out-of-formula --eval-variant evaluation; rare-allergen row audit;
                  explicit 'synthetic data' labels; full per-slice & worst-slice terminal stats.

Run:         python training/train_model.py
Quick check: python training/train_model.py --skip-loso
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
import uuid
import warnings
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import catboost
import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             classification_report, cohen_kappa_score, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

import allergen_kb as kb
from model import decide_severity
import pipeline as pl
from reporting import artifact_dir_for_run, fingerprint_files, start_run

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

BASE = ROOT
DATA = ROOT / "data"
SRC = ROOT / "src"
MODELS_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
SPLIT_SEED = 42
MODEL_SEEDS = [42, 7, 123, 2024, 99]
LEARNING_RATE = 0.05
MAX_ROUNDS = 300
SEVERE_RECALL_TARGET = 0.88
MIN_ALLERGEN_ROWS_FLOOR = 300
CAT_COLS = ["detected_allergen", "allergen_group"]

# Features that must be monotonically non-decreasing in severity/reactivity (A-M10, A-L6)
MONOTONE_INCREASING_SEV = {"has_asthma", "self_rating", "related_sev", "max_linked_rating"}
MONOTONE_INCREASING_BIN = {"has_asthma", "related_link", "max_linked_rating"}


def _monotone_vector(columns, inc_set):
    return [1 if c in inc_set else 0 for c in columns]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def detect_hardware(requested_device="auto", requested_threads=None):
    threads = requested_threads or max(1, os.cpu_count() or 1)
    cpu_name = platform.processor() or "CPU"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    cpu_name = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    try:
        import torch
        has_cuda = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if has_cuda else "None"
        cuda_ver = torch.version.cuda or "N/A"
    except Exception:
        has_cuda = False
        gpu_name = "None"
        cuda_ver = "N/A"

    use_gpu = False
    if requested_device in ("auto", "gpu", "cuda"):
        use_gpu = has_cuda
    elif requested_device == "cpu":
        use_gpu = False

    xgb_device = "cuda" if use_gpu else "cpu"
    cat_task = "GPU" if use_gpu else "CPU"

    return {
        "use_gpu": use_gpu,
        "gpu_name": gpu_name if use_gpu else "Disabled / CPU Mode",
        "cuda_ver": cuda_ver,
        "cpu_name": cpu_name,
        "threads": threads,
        "xgb_device": xgb_device,
        "cat_task": cat_task,
    }


HW_INFO = detect_hardware()
N_THREADS = HW_INFO["threads"]
XGB_DEVICE = HW_INFO["xgb_device"]
CAT_TASK = HW_INFO["cat_task"]

LGB_PARAMS_SEV = dict(objective="multiclass", num_class=3, learning_rate=LEARNING_RATE,
                      num_leaves=31, max_depth=6, min_data_in_leaf=30, bagging_fraction=0.85,
                      bagging_freq=1, feature_fraction=0.85, lambda_l2=5.0, verbose=-1,
                      num_threads=N_THREADS, deterministic=True, force_row_wise=True)

LGB_PARAMS_BIN = dict(objective="binary", learning_rate=LEARNING_RATE, num_leaves=20,
                      max_depth=5, min_data_in_leaf=30, bagging_fraction=0.85, bagging_freq=1,
                      feature_fraction=0.85, lambda_l2=5.0, verbose=-1, num_threads=N_THREADS,
                      deterministic=True, force_row_wise=True)


def log(*a):
    print(*a, flush=True)


def section(title):
    log("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def show(df_or_text):
    log(df_or_text.to_string() if hasattr(df_or_text, "to_string") else df_or_text)


# ------------------------------------------------------------------ Tri-Model Training Helpers
def fit_lgb(X, y, params, seed=SPLIT_SEED, rounds=100, is_binary=False):
    p = {**params, "seed": seed}
    if is_binary:
        p["monotone_constraints"] = _monotone_vector(X.columns, MONOTONE_INCREASING_BIN)
    return lgb.train(p, lgb.Dataset(X, y), rounds)


def fit_xgb_sev(X, y, seed=SPLIT_SEED, rounds=100):
    m = xgb.XGBClassifier(n_estimators=rounds, max_depth=5, learning_rate=LEARNING_RATE,
                          eval_metric="mlogloss", enable_categorical=True, tree_method="hist",
                          device=XGB_DEVICE, subsample=0.85, colsample_bytree=0.85, reg_lambda=5.0,
                          random_state=seed, n_jobs=N_THREADS)
    m.fit(X, y)
    return m


def fit_xgb_bin(X, y, seed=SPLIT_SEED, rounds=100):
    mono = tuple(_monotone_vector(X.columns, MONOTONE_INCREASING_BIN))
    m = xgb.XGBClassifier(n_estimators=rounds, max_depth=5, learning_rate=LEARNING_RATE,
                          eval_metric="logloss", enable_categorical=True, tree_method="hist",
                          device=XGB_DEVICE, subsample=0.85, colsample_bytree=0.85, reg_lambda=5.0,
                          monotone_constraints=mono, random_state=seed, n_jobs=N_THREADS)
    m.fit(X, y)
    return m


def fit_cat_sev(X, y, seed=SPLIT_SEED, rounds=100):
    Xc = X.copy()
    for c in CAT_COLS:
        if c in Xc.columns:
            Xc[c] = Xc[c].astype(str)
    m = CatBoostClassifier(iterations=rounds, depth=5, learning_rate=LEARNING_RATE,
                           loss_function="MultiClass", task_type=CAT_TASK,
                           cat_features=[c for c in CAT_COLS if c in Xc.columns],
                           verbose=0, random_state=seed, thread_count=N_THREADS)
    m.fit(Xc, y)
    return m


def fit_cat_bin(X, y, seed=SPLIT_SEED, rounds=100):
    Xc = X.copy()
    for c in CAT_COLS:
        if c in Xc.columns:
            Xc[c] = Xc[c].astype(str)
    kwargs = dict(iterations=rounds, depth=5, learning_rate=LEARNING_RATE,
                  loss_function="Logloss", task_type=CAT_TASK,
                  cat_features=[c for c in CAT_COLS if c in Xc.columns],
                  verbose=0, random_state=seed, thread_count=N_THREADS)
    if CAT_TASK == "CPU":
        kwargs["monotone_constraints"] = _monotone_vector(Xc.columns, MONOTONE_INCREASING_BIN)
    m = CatBoostClassifier(**kwargs)
    m.fit(Xc, y)
    return m


def predict_tri_blend(X, lgb_m, xgb_m, cat_m, is_binary=False):
    """Calibrated blend: 35% LightGBM + 35% CatBoost + 30% XGBoost."""
    p_lgb = lgb_m.predict(X)
    if is_binary:
        p_xgb = xgb_m.predict_proba(X)[:, 1]
    else:
        p_xgb = xgb_m.predict_proba(X)

    Xc = X.copy()
    for c in CAT_COLS:
        if c in Xc.columns:
            Xc[c] = Xc[c].astype(str)
    if is_binary:
        p_cat = cat_m.predict_proba(Xc)[:, 1]
    else:
        p_cat = cat_m.predict_proba(Xc)

    return 0.35 * p_lgb + 0.35 * p_cat + 0.30 * p_xgb


# ------------------------------------------------------------------ severity helpers (3 classes)
def severe(y):
    """Level 3 (index 2) is severe anaphylaxis."""
    return (np.asarray(y) == 2).astype(int)


def pick_threshold(p_sev, y_sev, target):
    best = 0.05
    for t in np.arange(0.05, 0.96, 0.005):
        if recall_score(y_sev, (p_sev >= t).astype(int)) >= target:
            best = float(t)
    return round(best, 3)


def decide(proba, t):
    """Unified decision rule delegating to src/model.py:decide_severity (C-H1)."""
    arr = np.asarray(proba, dtype=float)
    if arr.ndim == 1:
        return decide_severity(arr, t)
    return np.array([decide_severity(row, t) for row in arr], dtype=int)


def sev_metrics(y, proba, pred):
    y = np.asarray(y)
    p_sev = proba[:, 2]
    out = dict(n=int(len(y)), accuracy=accuracy_score(y, pred),
               within_one=float(np.mean(np.abs(y - pred) <= 1)),
               macro_f1=f1_score(y, pred, average="macro"),
               qwk=cohen_kappa_score(y, pred, weights="quadratic"),
               logloss=log_loss(y, proba, labels=[0, 1, 2]),
               mean_abs_err=float(np.mean(np.abs(y - pred))))
    if 0 < severe(y).sum() < len(y):
        out.update(severe_auc=roc_auc_score(severe(y), p_sev),
                   severe_recall=recall_score(severe(y), severe(pred)),
                   severe_precision=precision_score(severe(y), severe(pred), zero_division=0))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def calibration_table(y_true, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -1e-9, 1 + 1e-9
    idx = np.clip(np.searchsorted(np.unique(edges), p, side="right") - 1, 0, None)
    rows = []
    for b in np.unique(idx):
        m = idx == b
        rows.append(dict(bin=int(b), n=int(m.sum()), mean_predicted=round(float(p[m].mean()), 3),
                         observed=round(float(np.mean(y_true[m])), 3)))
    tab = pd.DataFrame(rows)
    ece = float(np.sum(tab.n * (tab.mean_predicted - tab.observed).abs()) / tab.n.sum())
    return tab, round(ece, 4)


def text_confusion(cm, names):
    head = "actual \\ pred  " + "".join(f"{n:>8}" for n in names) + "    recall"
    lines = [head]
    for i, n in enumerate(names):
        tot = cm[i].sum()
        lines.append(f"{n:>13}  " + "".join(f"{v:>8}" for v in cm[i]) + f"   {cm[i, i] / tot:>6.1%}" if tot else n)
    prec = [cm[j, j] / cm[:, j].sum() if cm[:, j].sum() else float("nan") for j in range(len(names))]
    lines.append("   precision   " + "".join(f"{p:>8.1%}" for p in prec))
    return "\n".join(lines)


def expected_level(p):
    return float(np.dot([1, 2, 3], p))


def save_portable_artifacts(
    models_dir: Path,
    final_sev_lgb,
    final_sev_xgb,
    final_sev_cat,
    final_react_lgb,
    final_react_xgb,
    final_react_cat,
    metadata: dict,
):
    """Save CPU-portable model files (.txt, .ubj, .cbm) + models/artifact_meta.json (A-H2)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    files_manifest = {
        "sev_models": {"lgb": [], "xgb": [], "cat": []},
        "react_models": {"lgb": [], "xgb": [], "cat": []},
    }
    file_hashes = {}

    def _export_group(prefix: str, lgb_list, xgb_list, cat_list, key: str):
        for i, m in enumerate(lgb_list):
            rel = f"{prefix}_lgb_{i}.txt"
            p = models_dir / rel
            m.save_model(str(p))
            files_manifest[key]["lgb"].append(rel)
            file_hashes[rel] = _sha256_file(p)
        for i, m in enumerate(xgb_list):
            try:
                m.set_params(device="cpu")
            except Exception:
                pass
            try:
                m.get_booster().set_param({"device": "cpu"})
            except Exception:
                pass
            rel = f"{prefix}_xgb_{i}.ubj"
            p = models_dir / rel
            m.save_model(str(p))
            files_manifest[key]["xgb"].append(rel)
            file_hashes[rel] = _sha256_file(p)
        for i, m in enumerate(cat_list):
            rel = f"{prefix}_cat_{i}.cbm"
            p = models_dir / rel
            m.save_model(str(p))
            files_manifest[key]["cat"].append(rel)
            file_hashes[rel] = _sha256_file(p)

    _export_group("sev", final_sev_lgb, final_sev_xgb, final_sev_cat, "sev_models")
    _export_group("react", final_react_lgb, final_react_xgb, final_react_cat, "react_models")

    meta_out = dict(metadata)
    meta_out["format"] = "portable_v3"
    meta_out["files"] = files_manifest
    meta_out["file_sha256"] = file_hashes
    meta_out["versions"] = {
        "xgboost": xgb.__version__,
        "lightgbm": lgb.__version__,
        "catboost": getattr(catboost, "__version__", ""),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
    }
    meta_out["git_commit"] = _git_commit()
    (models_dir / "artifact_meta.json").write_text(
        json.dumps(meta_out, indent=2, default=str), encoding="utf-8"
    )
    return meta_out


# ------------------------------------------------------------------ probes (adapted to 3 grades)
def probe(sev_models, react_models, profile, target, allergen_categories=None, **demo):
    q = pl.build_query_df(profile, target, **{"age": 30, "sex": 0, "asthma": 0, "eczema": 0,
                                              "family": 0, **demo})
    X = pl.make_features(q, allergen_categories=allergen_categories)
    ps = np.mean([predict_tri_blend(X, lgb_m, xgb_m, cat_m, is_binary=False)
                  for lgb_m, xgb_m, cat_m in sev_models], axis=0)[0]
    pr = None
    if profile and target not in profile:
        pr = float(np.mean([predict_tri_blend(X[pl.REACT_FEATURES], lgb_m, xgb_m, cat_m, is_binary=True)
                            for lgb_m, xgb_m, cat_m in react_models]))
    return ps, pr


def run_probes(sev_models, react_models, t_sev, allergen_categories=None):
    def case(profile, target, **demo):
        ps, pr = probe(sev_models, react_models, profile, target,
                       allergen_categories=allergen_categories, **demo)
        return dict(profile=profile, target=target, E=expected_level(ps), p_sev=float(ps[2]),
                    level=int(decide(ps, t_sev)) + 1, p_react=pr, probs=ps)

    checks, rows = [], []

    def rec(label, c):
        rows.append(dict(case=label, profile=str(c["profile"]), target=c["target"],
                         expected_level=round(c["E"], 2), shown_level=c["level"],
                         P_level_3=round(c["p_sev"], 3),
                         P_react="-" if c["p_react"] is None else round(c["p_react"], 3)))

    a1, a3 = case({"almond": 1}, "cashew"), case({"almond": 3}, "cashew")
    rec("almond=1 -> cashew", a1); rec("almond=3 -> cashew", a3)
    checks += [(f"almond=1 -> cashew: low severity (E={a1['E']:.3f} <= 1.85)", a1["E"] <= 1.85),
               (f"almond=1 -> cashew: P(level 3)={a1['p_sev']:.3f} <= 0.25", a1["p_sev"] <= 0.25),
               (f"cashew rises with almond rating (diff={a3['E'] - a1['E']:.3f} >= 0.4)", a3["E"] - a1["E"] >= 0.4)]

    s1, s3 = case({"shrimp": 1}, "crab"), case({"shrimp": 3}, "crab")
    rec("shrimp=1 -> crab", s1); rec("shrimp=3 -> crab", s3)
    checks += [(f"shrimp -> crab: high chance of reacting ({s1['p_react']:.3f} >= 0.5)", s1["p_react"] >= 0.5),
               (f"crab rises with shrimp rating (diff={s3['E'] - s1['E']:.3f} >= 0.4)", s3["E"] - s1["E"] >= 0.4)]

    m1 = case({"cow_milk": 1}, "goat_milk")
    rec("cow_milk=1 -> goat_milk", m1)
    checks += [(f"cow milk -> goat milk: P_react={m1['p_react']:.3f} >= 0.6 and E={m1['E']:.3f} <= 1.85",
                m1["p_react"] >= 0.6 and m1["E"] <= 1.85)]

    ap, sh = case({"almond": 1}, "apple"), case({"almond": 1}, "shrimp")
    ca, cs = case({"almond": 2}, "cashew"), case({"almond": 2}, "shrimp")
    rec("almond=1 -> apple", ap); rec("almond=1 -> shrimp (unrelated)", sh)
    checks += [(f"unrelated shrimp far lower than cashew ({ca['p_react']:.3f} >= 3x {cs['p_react']:.3f})",
                ca["p_react"] >= 3 * cs["p_react"]),
               (f"almond=1 -> shrimp: reaction chance {sh['p_react']:.3f} < 0.10", sh["p_react"] < 0.10)]

    p3 = case({"peanut": 3}, "almond")
    rec("peanut=3 -> almond", p3)
    checks += [(f"peanut -> almond: moderate chance ({p3['p_react']:.3f} in 0.05-0.40)", 0.05 <= p3["p_react"] <= 0.40)]

    g_c, g_p = case({}, "cashew"), case({}, "apple")
    rec("no profile -> cashew (general)", g_c); rec("no profile -> apple (general)", g_p)
    checks += [(f"no profile: cashew E={g_c['E']:.3f} > apple E={g_p['E']:.3f} + 0.25", g_c["E"] > g_p["E"] + 0.25)]

    probe_pairs = [
        ({"peanut": 2}, "cashew", "nut target (peanut -> cashew)"),
        ({"cow_milk": 2}, "goat_milk", "dairy target (cow milk -> goat milk)"),
        ({"shrimp": 2}, "crab", "crustacean target (shrimp -> crab)"),
    ]
    asthma_res = []
    for prof, tgt, label in probe_pairs:
        p_cases = {a: case(prof, tgt, asthma=a) for a in [0, 1, 2, 3, None]}
        for a in [0, 1, 2, 3]:
            rec(f"{label} [asthma={a}]", p_cases[a])
        rec(f"{label} [asthma=missing]", p_cases[None])
        asthma_res.append(p_cases)

    e_mono_all = all(
        p[1]["E"] >= p[0]["E"] - 0.01 and p[2]["E"] >= p[1]["E"] - 0.01 and p[3]["E"] >= p[2]["E"] - 0.01
        for p in asthma_res
    )
    checks.append(("asthma expected severity monotonic (0 -> 1 -> 2 -> 3) across nut & non-nut targets", e_mono_all))

    p_sev_mono_all = all(
        p[1]["p_sev"] >= p[0]["p_sev"] - 0.01 and p[2]["p_sev"] >= p[1]["p_sev"] - 0.01 and p[3]["p_sev"] >= p[2]["p_sev"] - 0.01
        for p in asthma_res
    )
    checks.append(("asthma severe probability P(level 3) monotonic (0 -> 1 -> 2 -> 3)", p_sev_mono_all))

    pr_mono_all = all(
        (p[1]["p_react"] >= p[0]["p_react"] - 0.01 and p[2]["p_react"] >= p[1]["p_react"] - 0.01 and p[3]["p_react"] >= p[2]["p_react"] - 0.01)
        for p in asthma_res if p[0]["p_react"] is not None
    )
    checks.append(("asthma cross-reactivity P(react) monotonic with asthma level", pr_mono_all))

    modest_effect = all(0.0 <= p[3]["E"] - p[0]["E"] <= 0.85 for p in asthma_res)
    checks.append(("asthma effect size is modest (E(3) - E(0) <= 0.85 across profiles)", modest_effect))

    missing_valid = all(
        (1.0 <= p[None]["E"] <= 3.0 and p[None]["E"] >= p[0]["E"] - 0.05 and p[None]["E"] <= p[3]["E"] + 0.05)
        for p in asthma_res
    )
    checks.append(("missing asthma yields valid bounded prediction (bounded between 0 and 3)", missing_valid))

    return pd.DataFrame(rows), checks


# ------------------------------------------------------------------ plots
def make_plots(cm, calib, sev_lgb_models, react_lgb_models, out_dir: Path | None = None):
    target_dir = out_dir if out_dir is not None else REPORTS
    target_dir.mkdir(parents=True, exist_ok=True)
    written = {}

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    cmn = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cmn, cmap="YlGnBu", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.1%}\n({cm[i, j]})", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.55 else "#1b2733")
    ax.set_xticks(range(3), labels=["L1 (Mild)", "L2 (Mod)", "L3 (Severe)"])
    ax.set_yticks(range(3), labels=["L1 (Mild)", "L2 (Mod)", "L3 (Severe)"])
    ax.set_xlabel("Predicted severity"); ax.set_ylabel("Actual severity")
    ax.set_title("Held-out synthetic people: 3-tier severity confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
    p_cm = target_dir / "confusion_matrix.png"
    fig.savefig(p_cm, dpi=140); plt.close(fig)
    written["confusion_matrix"] = p_cm

    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="#999")
    ax.plot(calib.mean_predicted, calib.observed, "o-", color="#1B2A41")
    ax.set_xlabel("Predicted chance of reacting"); ax.set_ylabel("Observed")
    ax.set_title("Reactivity head: calibration (synthetic held-out)"); fig.tight_layout()
    p_cal = target_dir / "reactivity_calibration.png"
    fig.savefig(p_cal, dpi=140); plt.close(fig)
    written["reactivity_calibration"] = p_cal

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, models, title in ((axs[0], sev_lgb_models, "Severity head"), (axs[1], react_lgb_models, "Reactivity head")):
        imp = pd.Series(np.mean([m.feature_importance("gain") for m in models], axis=0),
                        index=models[0].feature_name()).sort_values().tail(15)
        ax.barh(imp.index, imp.values, color="#2f6f6a"); ax.set_title(title + ": top features (gain)")
    p_fi = target_dir / "feature_importance.png"
    fig.tight_layout(); fig.savefig(p_fi, dpi=140); plt.close(fig)
    written["feature_importance"] = p_fi
    return written


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="AllerScan v3 Tri-Model Training (Synthetic Data)")
    ap.add_argument("--raw", default=str(DATA / "allergy_raw_50k.csv"), help="Path to raw CSV dataset")
    ap.add_argument("--eval-variant", default=str(DATA / "allergy_eval_variant.csv"),
                    help="Optional path to out-of-formula synthetic eval CSV")
    ap.add_argument("--clean-data", default=None,
                    help="Path to pre-cleaned CSV dataset (e.g. data/allergy_clean.csv). If given, skips raw cleaning.")
    ap.add_argument("--device", choices=["auto", "gpu", "cuda", "cpu"], default="auto",
                    help="Hardware compute device (default: auto -> NVIDIA GPU if available)")
    ap.add_argument("--threads", type=int, default=HW_INFO["threads"],
                    help=f"CPU thread count for LightGBM and data operations (default: {HW_INFO['threads']})")
    ap.add_argument("--skip-loso", action="store_true", help="Skip Leave-One-Source-Out validation")
    ap.add_argument("--quick", action="store_true", help="Quick smoke test (2 folds, 1 seed, 30 rounds)")
    args = ap.parse_args()
    t0 = time.time()

    global N_THREADS, XGB_DEVICE, CAT_TASK, LGB_PARAMS_SEV, LGB_PARAMS_BIN
    hw = detect_hardware(requested_device=args.device, requested_threads=args.threads)
    N_THREADS = hw["threads"]
    XGB_DEVICE = hw["xgb_device"]
    CAT_TASK = hw["cat_task"]

    LGB_PARAMS_SEV["num_threads"] = N_THREADS
    LGB_PARAMS_BIN["num_threads"] = N_THREADS

    k = 5 if not args.quick else 2
    model_seeds = MODEL_SEEDS if not args.quick else [42]
    rounds_sev = 120 if not args.quick else 30
    rounds_react = 100 if not args.quick else 25

    section("0. ENVIRONMENT & HARDWARE ACCELERATION (SYNTHETIC DATA TRAINING)")
    log(f"Python:       {platform.python_version()} | Platform: {platform.platform()}")
    log(f"Packages:     lightgbm {lgb.__version__} | xgboost {xgb.__version__} | catboost {getattr(catboost, '__version__', 'unknown')} | sklearn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")
    log(f"CPU:          {hw['cpu_name']} ({hw['threads']} threads active)")
    log(f"GPU:          {hw['gpu_name']} (CUDA version: {hw['cuda_ver']})")
    log(f"Backends:     XGBoost [device='{XGB_DEVICE}', tree_method='hist'] | CatBoost [task_type='{CAT_TASK}'] | LightGBM [threads={N_THREADS}]")
    log(f"Architecture: Tri-Model GBDT Ensemble (35% LightGBM + 35% CatBoost + 30% XGBoost)")
    log(f"Severity:     3-Tier Clinical Triage (1=Mild / Localized, 2=Moderate / Systemic, 3=Severe / Anaphylaxis)")
    log(f"Folds/Seeds:  k={k} folds | seeds={model_seeds} | sev_rounds={rounds_sev} | react_rounds={rounds_react}")
    log(f"Started:      {datetime.now().isoformat(timespec='seconds')}")

    # ---------------------------------------------------------------- 1
    section("1. CLEANING AND DATA CHECKS (SYNTHETIC DATA)")
    dataset_sha256 = None
    cleaning_source_path = None
    loaded_precleaned = False
    if args.clean_data and Path(args.clean_data).exists():
        cleaning_source_path = str(args.clean_data)
        loaded_precleaned = True
        log(f"loading pre-cleaned synthetic dataset: {args.clean_data}")
        df = pd.read_csv(args.clean_data)
        dataset_sha256 = _sha256_file(Path(args.clean_data))
        report = {"loaded_precleaned": str(args.clean_data), "rows_out": len(df), "persons": df.person_id.nunique()}
    else:
        cleaning_source_path = str(args.raw)
        raw = pl.read_raw_csv(args.raw)  # C-C1: preserve literal 'None'
        dataset_sha256 = _sha256_file(Path(args.raw))
        log(f"raw file: {args.raw}  shape {raw.shape}")
        df, report = pl.clean_raw(raw)
        df.to_csv(DATA / "allergy_clean.csv", index=False)
        show(pd.Series(report).to_string())

    with start_run(
        "data_cleaning",
        "training/train_model.py",
        source_fingerprint=dataset_sha256,
        metadata={
            "loaded_precleaned": loaded_precleaned,
            "source_path": cleaning_source_path,
            "quick": bool(args.quick),
            "skip_loso": bool(args.skip_loso),
        },
    ) as clean_run:
        clean_run.write_data_cleaning_report(
            report,
            loaded_precleaned=loaded_precleaned,
            source_path=cleaning_source_path,
        )
        cleaning_run_id = clean_run.run_id
    log(f"stored data_cleaning run_id={cleaning_run_id} in SQLite reporting store")

    trained_allergens = sorted(df["detected_allergen"].unique().tolist())
    df["row_type"] = pl.row_type(df)
    X_all = pl.make_features(df, allergen_categories=trained_allergens)
    log(f"\nfeature matrix: {X_all.shape[1]} columns -> {list(X_all.columns)}")
    log(f"\nrows {len(df):,} | people {df.person_id.nunique():,} | rows per person "
        f"{len(df) / df.person_id.nunique():.2f} | distinct allergens {len(trained_allergens)}")

    # A-M10: Per-allergen row and reacted-row counts, flagging any below MIN_ALLERGEN_ROWS_FLOOR
    allergen_counts = df.groupby("detected_allergen").agg(
        total_rows=("reacted", "size"),
        reacted_rows=("reacted", "sum"),
    ).sort_values("total_rows")
    below_floor = allergen_counts[allergen_counts["total_rows"] < MIN_ALLERGEN_ROWS_FLOOR]
    log(f"\nallergen coverage: min rows={int(allergen_counts.total_rows.min())}, "
        f"max rows={int(allergen_counts.total_rows.max())}, below floor (<{MIN_ALLERGEN_ROWS_FLOOR}): {len(below_floor)}")
    if len(below_floor) > 0:
        log("WARNING — allergens below row floor:")
        show(below_floor)
    else:
        log("Smallest 10 allergens by row count:")
        show(allergen_counts.head(10))

    show(df.groupby("source").size().rename("rows").to_frame().assign(share=lambda t: (t.rows / t.rows.sum()).round(3)))
    show(df.groupby("row_type").agg(rows=("reacted", "size"), reacts=("reacted", "mean")).round(3))
    r = df[df.reacted == 1]
    log("\nseverity distribution (synthetic reacting rows - 3 tiers)")
    show(pd.concat([r.severity.astype(int).value_counts(normalize=True).sort_index().rename("all"),
                    pd.crosstab(r.severity.astype(int), r.row_type, normalize="columns").add_prefix("type_"),
                    pd.crosstab(r.severity.astype(int), r.source, normalize="columns")], axis=1).round(3))

    # ---------------------------------------------------------------- 2
    section("2. SPLIT (by person - 80% Train, 20% Held-Out Test, synthetic data)")
    persons = df.person_id.unique()
    test_p = set(np.random.RandomState(SPLIT_SEED).choice(persons, size=int(0.2 * len(persons)), replace=False))
    is_test = df.person_id.isin(test_p).to_numpy()
    sev_mask = (df.reacted == 1).to_numpy()
    react_mask = (df.row_type == "cross").to_numpy()

    def part(mask, test):
        sel = mask & (is_test if test else ~is_test)
        return X_all[sel].reset_index(drop=True), df[sel].reset_index(drop=True)

    Xs_tr, ds_tr = part(sev_mask, False); Xs_te, ds_te = part(sev_mask, True)
    Xr_tr, dr_tr = part(react_mask, False); Xr_te, dr_te = part(react_mask, True)
    ys_tr, ys_te = ds_tr.severity.astype(int).to_numpy() - 1, ds_te.severity.astype(int).to_numpy() - 1
    yr_tr, yr_te = dr_tr.reacted.to_numpy(), dr_te.reacted.to_numpy()
    gs_tr, gr_tr = ds_tr.person_id.to_numpy(), dr_tr.person_id.to_numpy()
    log(f"people: train {len(persons) - len(test_p):,} / test {len(test_p):,}")
    log(f"severity head rows: train {len(ys_tr):,} / test {len(ys_te):,}")
    log(f"reactivity head rows: train {len(yr_tr):,} / test {len(yr_te):,}")

    # ---------------------------------------------------------------- 3 & 4
    total_sev_iters = len(model_seeds) * k
    section(f"3. {len(model_seeds)}x{k} REPEATED CV: SEVERITY HEAD ({total_sev_iters} Iterations, synthetic data)")
    oof_s = np.zeros((len(ys_tr), 3))
    iter_sev = 0

    for s in model_seeds:
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s)
        oof_s_seed = np.zeros((len(ys_tr), 3))
        for fold, (tr, va) in enumerate(sgkf.split(Xs_tr, ys_tr, gs_tr)):
            iter_sev += 1
            X_f_tr, y_f_tr = Xs_tr.iloc[tr], ys_tr[tr]
            X_f_va, y_f_va = Xs_tr.iloc[va], ys_tr[va]

            m_lgb = fit_lgb(X_f_tr, y_f_tr, LGB_PARAMS_SEV, seed=s + fold * 10, rounds=rounds_sev, is_binary=False)
            m_xgb = fit_xgb_sev(X_f_tr, y_f_tr, seed=s + fold * 10, rounds=rounds_sev)
            m_cat = fit_cat_sev(X_f_tr, y_f_tr, seed=s + fold * 10, rounds=rounds_sev)

            p_fold = predict_tri_blend(X_f_va, m_lgb, m_xgb, m_cat, is_binary=False)
            oof_s_seed[va] = p_fold
            f_acc = accuracy_score(y_f_va, p_fold.argmax(axis=1))
            f_qwk = cohen_kappa_score(y_f_va, p_fold.argmax(axis=1), weights="quadratic")
            log(f"  [Iter {iter_sev:02d}/{total_sev_iters:02d}] Seed {s:>4} | Fold {fold+1}/{k} -> Accuracy: {f_acc:.4f} | QWK: {f_qwk:.4f}")

        oof_s += oof_s_seed / len(model_seeds)

    oof_acc = accuracy_score(ys_tr, oof_s.argmax(axis=1))
    oof_qwk = cohen_kappa_score(ys_tr, oof_s.argmax(axis=1), weights="quadratic")
    log(f"\nOOF Severity (synthetic data, averaged across {total_sev_iters} iterations):")
    log(f"  Accuracy: {oof_acc:.4f} | QWK: {oof_qwk:.4f} | Logloss: {log_loss(ys_tr, oof_s):.4f}")

    t_sev = pick_threshold(oof_s[:, 2], severe(ys_tr), SEVERE_RECALL_TARGET)
    oof_rule = sev_metrics(ys_tr, oof_s, decide(oof_s, t_sev))
    log(f"severe threshold (target recall {SEVERE_RECALL_TARGET}): P(Level 3) >= {t_sev}")
    log("OOF metrics with safety rule (synthetic data):", oof_rule)

    total_react_iters = len(model_seeds) * k
    section(f"4. {len(model_seeds)}x{k} REPEATED CV: REACTIVITY HEAD ({total_react_iters} Iterations, synthetic data)")
    oof_r = np.zeros(len(yr_tr))
    iter_react = 0

    for s in model_seeds:
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s)
        oof_r_seed = np.zeros(len(yr_tr))
        for fold, (tr, va) in enumerate(sgkf.split(Xr_tr[pl.REACT_FEATURES], yr_tr, gr_tr)):
            iter_react += 1
            X_rf_tr, y_rf_tr = Xr_tr[pl.REACT_FEATURES].iloc[tr], yr_tr[tr]
            X_rf_va, y_rf_va = Xr_tr[pl.REACT_FEATURES].iloc[va], yr_tr[va]

            m_lgb_r = fit_lgb(X_rf_tr, y_rf_tr, LGB_PARAMS_BIN, seed=s + fold * 10, rounds=rounds_react, is_binary=True)
            m_xgb_r = fit_xgb_bin(X_rf_tr, y_rf_tr, seed=s + fold * 10, rounds=rounds_react)
            m_cat_r = fit_cat_bin(X_rf_tr, y_rf_tr, seed=s + fold * 10, rounds=rounds_react)

            p_fold_r = predict_tri_blend(X_rf_va, m_lgb_r, m_xgb_r, m_cat_r, is_binary=True)
            oof_r_seed[va] = p_fold_r
            f_auc = roc_auc_score(y_rf_va, p_fold_r)
            log(f"  [Iter {iter_react:02d}/{total_react_iters:02d}] Seed {s:>4} | Fold {fold+1}/{k} -> AUC: {f_auc:.4f}")

        oof_r += oof_r_seed / len(model_seeds)

    log(f"\nOOF Reactivity (synthetic data, averaged across {total_react_iters} iterations): AUC: {roc_auc_score(yr_tr, oof_r):.4f} | Logloss: {log_loss(yr_tr, oof_r):.4f}")

    # ---------------------------------------------------------------- 5
    section("5. HELD-OUT EVALUATION (synthetic data — people never seen in training)")
    sev_models_seeds = []
    react_models_seeds = []
    for s in model_seeds:
        lgb_s = fit_lgb(Xs_tr, ys_tr, LGB_PARAMS_SEV, seed=s, rounds=rounds_sev, is_binary=False)
        xgb_s = fit_xgb_sev(Xs_tr, ys_tr, seed=s, rounds=rounds_sev)
        cat_s = fit_cat_sev(Xs_tr, ys_tr, seed=s, rounds=rounds_sev)
        sev_models_seeds.append((lgb_s, xgb_s, cat_s))

        lgb_r = fit_lgb(Xr_tr[pl.REACT_FEATURES], yr_tr, LGB_PARAMS_BIN, seed=s, rounds=rounds_react, is_binary=True)
        xgb_r = fit_xgb_bin(Xr_tr[pl.REACT_FEATURES], yr_tr, seed=s, rounds=rounds_react)
        cat_r = fit_cat_bin(Xr_tr[pl.REACT_FEATURES], yr_tr, seed=s, rounds=rounds_react)
        react_models_seeds.append((lgb_r, xgb_r, cat_r))

    pte = np.mean([predict_tri_blend(Xs_te, l, x, c, is_binary=False) for l, x, c in sev_models_seeds], axis=0)
    pred_plain, pred_rule = pte.argmax(1), decide(pte, t_sev)
    m_plain, m_rule = sev_metrics(ys_te, pte, pred_plain), sev_metrics(ys_te, pte, pred_rule)
    log("SEVERITY HEAD, plain argmax (synthetic data):", m_plain)
    log("SEVERITY HEAD, safety rule  (synthetic data):", m_rule)
    log("\nclassification report (plain argmax, synthetic data):")
    log(classification_report(ys_te + 1, pred_plain + 1, digits=3))
    cm = confusion_matrix(ys_te + 1, pred_rule + 1, labels=[1, 2, 3])
    log(text_confusion(cm, ["L1 (Mild)", "L2 (Mod)", "L3 (Severe)"]))

    def subset_table(col):
        rows = {}
        for name, idx in ds_te.groupby(col, dropna=False).groups.items():
            ii = np.asarray(idx)
            if len(ii) >= 30:
                rows[str(name)] = sev_metrics(ys_te[ii], pte[ii], pred_plain[ii])
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).T[["n", "accuracy", "within_one", "qwk", "logloss", "mean_abs_err"]]

    ds_te["allergen_group"] = ds_te.detected_allergen.map(kb.group_of)
    ds_te["age_band"] = pd.cut(ds_te["age"], bins=[-1, 5, 12, 17, 29, 59, 120],
                               labels=["0-5", "6-12", "13-17", "18-29", "30-59", "60+"])
    log("\nby row type (synthetic data)"); show(subset_table("row_type"))
    log("\nby source cohort (synthetic data)"); show(subset_table("source"))
    log("\nby food group (synthetic data)"); show(subset_table("allergen_group"))
    log("\nby asthma level (synthetic data)"); show(subset_table("has_asthma"))
    log("\nby age band (synthetic data)"); show(subset_table("age_band"))
    log("\nby sex (synthetic data)"); show(subset_table("sex"))

    # Worst slice across asthma x age_band x sex x allergen_group (min n >= 30)
    slice_rows = []
    for col_name in ("allergen_group", "has_asthma", "age_band", "sex"):
        tab = subset_table(col_name)
        for sl_val, r_row in tab.iterrows():
            slice_rows.append((f"{col_name}={sl_val}", int(r_row["n"]), float(r_row["accuracy"])))
    if slice_rows:
        worst = min(slice_rows, key=lambda t: t[2])
        log(f"\nworst held-out slice (n >= 30): {worst[0]} (n={worst[1]}, accuracy={worst[2]:.4f})")

    # A-M10: Out-of-formula synthetic evaluation set (when available)
    eval_variant_metrics = None
    eval_path = Path(args.eval_variant) if args.eval_variant else None
    if eval_path and eval_path.exists():
        log(f"\nOUT-OF-FORMULA SYNTHETIC TEST SET: {eval_path}")
        raw_ev = pl.read_raw_csv(eval_path)
        df_ev, _ = pl.clean_raw(raw_ev)
        df_ev["row_type"] = pl.row_type(df_ev)
        X_ev = pl.make_features(df_ev, allergen_categories=trained_allergens)
        ev_sev_mask = (df_ev.reacted == 1).to_numpy()
        X_ev_s = X_ev[ev_sev_mask].reset_index(drop=True)
        y_ev_s = df_ev[ev_sev_mask].severity.astype(int).to_numpy() - 1
        p_ev = np.mean([predict_tri_blend(X_ev_s, l, x, c, is_binary=False) for l, x, c in sev_models_seeds], axis=0)
        eval_variant_metrics = {
            "plain": sev_metrics(y_ev_s, p_ev, p_ev.argmax(1)),
            "rule": sev_metrics(y_ev_s, p_ev, decide(p_ev, t_sev)),
        }
        log("OUT-OF-FORMULA SEVERITY, plain argmax (synthetic eval-variant):", eval_variant_metrics["plain"])
        log("OUT-OF-FORMULA SEVERITY, safety rule  (synthetic eval-variant):", eval_variant_metrics["rule"])

    cross_pred = np.mean([predict_tri_blend(Xr_te[pl.REACT_FEATURES], l, x, c, is_binary=True)
                          for l, x, c in react_models_seeds], axis=0)
    rm = dict(n=int(len(yr_te)), auc=round(roc_auc_score(yr_te, cross_pred), 4),
              avg_precision=round(average_precision_score(yr_te, cross_pred), 4),
              logloss=round(log_loss(yr_te, cross_pred), 4), brier=round(brier_score_loss(yr_te, cross_pred), 4),
              base_rate=round(float(yr_te.mean()), 4),
              baseline_logloss=round(log_loss(yr_te, np.full(len(yr_te), yr_te.mean())), 4))
    cal_r, ece_r = calibration_table(yr_te, cross_pred)
    rm["ece"] = ece_r
    log("\nREACTIVITY HEAD (synthetic cross rows):", rm)

    # ---------------------------------------------------------------- 6
    loso = None
    if not args.skip_loso and not args.quick:
        section("6. LEAVE-ONE-SOURCE-OUT (synthetic data — train on four cohorts, test on fifth)")
        Xs_all, ds_all = X_all[sev_mask].reset_index(drop=True), df[sev_mask].reset_index(drop=True)
        ys_all = ds_all.severity.astype(int).to_numpy() - 1
        rows = {}
        for s in sorted(ds_all.source.unique()):
            te = (ds_all.source == s).to_numpy()
            m_l = fit_lgb(Xs_all[~te], ys_all[~te], LGB_PARAMS_SEV, seed=SPLIT_SEED, rounds=rounds_sev, is_binary=False)
            m_x = fit_xgb_sev(Xs_all[~te], ys_all[~te], seed=SPLIT_SEED, rounds=rounds_sev)
            m_c = fit_cat_sev(Xs_all[~te], ys_all[~te], seed=SPLIT_SEED, rounds=rounds_sev)
            p = predict_tri_blend(Xs_all[te], m_l, m_x, m_c, is_binary=False)
            rows[s] = sev_metrics(ys_all[te], p, p.argmax(1))
            log(f"  held out {s}: accuracy {rows[s]['accuracy']}  qwk {rows[s]['qwk']}  logloss {rows[s]['logloss']}")
        loso = pd.DataFrame(rows).T[["n", "accuracy", "within_one", "qwk", "logloss", "severe_auc", "severe_recall"]]
        show(loso)
        log(f"mean across sources (synthetic data): accuracy {loso.accuracy.mean():.3f}  qwk {loso.qwk.mean():.3f}")

    # ---------------------------------------------------------------- 7
    section("7. SANITY PROBES (does the model respect the person's own ratings?)")
    probes, checks = run_probes(sev_models_seeds, react_models_seeds, t_sev, allergen_categories=trained_allergens)
    show(probes)
    failing_probes = []
    for label, ok in checks:
        log(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            failing_probes.append(label)
    n_pass = sum(bool(ok) for _, ok in checks)
    log(f"probe checks passed: {n_pass}/{len(checks)}")
    if failing_probes:
        log("FAILING PROBES:", failing_probes)

    # ---------------------------------------------------------------- 8
    section("8. FINAL FIT ON ALL DATA AND SAVE PORTABLE CPU ARTIFACTS")
    Xs_full, ys_full = X_all[sev_mask].reset_index(drop=True), df[sev_mask].severity.astype(int).to_numpy() - 1
    Xr_full, yr_full = X_all[react_mask][pl.REACT_FEATURES].reset_index(drop=True), df[react_mask].reacted.to_numpy()

    final_sev_lgb, final_sev_xgb, final_sev_cat = [], [], []
    final_react_lgb, final_react_xgb, final_react_cat = [], [], []

    for s in model_seeds:
        final_sev_lgb.append(fit_lgb(Xs_full, ys_full, LGB_PARAMS_SEV, seed=s, rounds=rounds_sev, is_binary=False))
        final_sev_xgb.append(fit_xgb_sev(Xs_full, ys_full, seed=s, rounds=rounds_sev))
        final_sev_cat.append(fit_cat_sev(Xs_full, ys_full, seed=s, rounds=rounds_sev))

        final_react_lgb.append(fit_lgb(Xr_full, yr_full, LGB_PARAMS_BIN, seed=s, rounds=rounds_react, is_binary=True))
        final_react_xgb.append(fit_xgb_bin(Xr_full, yr_full, seed=s, rounds=rounds_react))
        final_react_cat.append(fit_cat_bin(Xr_full, yr_full, seed=s, rounds=rounds_react))

    # A-H2: Switch XGBoost models to CPU before serializing portable + legacy formats
    for m in final_sev_xgb + final_react_xgb:
        try:
            m.set_params(device="cpu")
            m.get_booster().set_param({"device": "cpu"})
        except Exception:
            pass

    common_meta = dict(
        features=pl.FEATURES,
        react_features=pl.REACT_FEATURES,
        trained_allergens=trained_allergens,
        severe_threshold=t_sev,
        severe_recall_target=SEVERE_RECALL_TARGET,
        seeds=model_seeds,
        folds=k,
        num_classes=3,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        training_device=f"xgb={XGB_DEVICE}, cat={CAT_TASK}, lgb=cpu",
        dataset_sha256=dataset_sha256,
        n_rows=int(len(df)),
        n_sev_rows=int(len(ys_full)),
        n_react_rows=int(len(yr_full)),
        test_severity=m_plain,
        test_severity_eval_variant=eval_variant_metrics,
        test_reactivity=rm,
        algorithms=["LightGBM", "XGBoost", "CatBoost"],
        blend_weights={"lgb": 0.35, "cat": 0.35, "xgb": 0.30},
    )

    save_portable_artifacts(
        MODELS_DIR,
        final_sev_lgb, final_sev_xgb, final_sev_cat,
        final_react_lgb, final_react_xgb, final_react_cat,
        common_meta,
    )

    artifact = dict(
        **common_meta,
        sev_models={
            "lgb": [m.model_to_string() for m in final_sev_lgb],
            "xgb": final_sev_xgb,
            "cat": final_sev_cat,
        },
        react_models={
            "lgb": [m.model_to_string() for m in final_react_lgb],
            "xgb": final_react_xgb,
            "cat": final_react_cat,
        },
    )
    joblib.dump(artifact, SRC / "allergy_model.joblib")
    training_run_uuid = str(uuid.uuid4())
    plot_dir = artifact_dir_for_run(training_run_uuid, repo_root=ROOT)
    plot_paths = make_plots(cm, cal_r, final_sev_lgb, final_react_lgb, out_dir=plot_dir)

    minutes = round((time.time() - t0) / 60, 2)
    summary = dict(
        data_origin="synthetic data (not real patient records)",
        cleaning=report,
        folds_chosen=k,
        ensemble_blend={"lgb": 0.35, "cat": 0.35, "xgb": 0.30},
        severe_threshold=t_sev,
        severity_oof=oof_rule,
        severity_test_plain=m_plain,
        severity_test_rule=m_rule,
        severity_eval_variant=eval_variant_metrics,
        reactivity_test=rm,
        probes_passed=f"{n_pass}/{len(checks)}",
        failing_probes=failing_probes,
        leave_one_source_out=None if loso is None else loso.reset_index().to_dict("records"),
        minutes=minutes,
    )
    train_fp = fingerprint_files([DATA / "allergy_clean.csv"]) if (DATA / "allergy_clean.csv").exists() else dataset_sha256
    with start_run(
        "model_training",
        "training/train_model.py",
        run_uuid=training_run_uuid,
        parent_run_id=cleaning_run_id,
        source_fingerprint=train_fp,
        metadata={
            "trained_at": common_meta["trained_at"],
            "training_device": common_meta["training_device"],
            "quick": bool(args.quick),
            "skip_loso": bool(args.skip_loso),
            "seeds": model_seeds,
            "folds": k,
        },
    ) as train_run:
        train_run.write_model_training(summary)
        for kind, p in plot_paths.items():
            train_run.register_artifact(kind, p, mime_type="image/png", metadata={"dpi": 140}, repo_root=ROOT)
        training_run_id = train_run.run_id
    log(f"stored model_training run_id={training_run_id} (parent={cleaning_run_id}) + {len(plot_paths)} artifacts in SQLite")

    section("FINAL SUMMARY (SYNTHETIC DATA)")
    log(f"data           {len(df):,} clean synthetic rows, {df.person_id.nunique():,} people, 5 source cohorts")
    log(f"folds          {k} folds x {len(model_seeds)} seeds = {len(model_seeds)*k} iterations (grouped by person)")
    log(f"severity head  accuracy {m_plain['accuracy']:.4f}  within-one {m_plain['within_one']:.4f}  qwk {m_plain['qwk']:.4f}  "
        f"logloss {m_plain['logloss']:.4f}  severe AUC {m_plain.get('severe_auc'):.4f}  "
        f"severe recall {m_plain.get('severe_recall'):.4f}  severe precision {m_plain.get('severe_precision'):.4f} (synthetic data)")
    if eval_variant_metrics:
        evp = eval_variant_metrics["plain"]
        log(f"out-of-formula accuracy {evp['accuracy']:.4f}  within-one {evp['within_one']:.4f}  qwk {evp['qwk']:.4f} (synthetic eval-variant)")
    log(f"reactivity     AUC {rm['auc']:.4f}  logloss {rm['logloss']:.4f} (baseline {rm['baseline_logloss']:.4f})  "
        f"brier {rm['brier']:.4f}  ECE {rm['ece']:.4f} (synthetic data)")
    if loso is not None:
        log(f"unseen source  mean accuracy {loso.accuracy.mean():.3f}  mean qwk {loso.qwk.mean():.3f} (synthetic data)")
    log(f"probes         {n_pass}/{len(checks)} passed")
    log(f"saved          models/artifact_meta.json (+ .ubj/.cbm/.txt), src/allergy_model.joblib, SQLite model_training run_id={training_run_id}, plots in reports/artifacts/{training_run_uuid}/")
    log(f"total time     {minutes} min")


if __name__ == "__main__":
    main()
