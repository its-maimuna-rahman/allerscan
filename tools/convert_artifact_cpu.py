#!/usr/bin/env python3
"""
Convert legacy GPU-pickled src/allergy_model.joblib into portable CPU formats
(.txt LightGBM, .ubj XGBoost with device='cpu', .cbm CatBoost) + models/artifact_meta.json (A-H2).

Run this on a machine that can unpickle the legacy artifact as an alternative to full retraining.

Usage:
    python tools/convert_artifact_cpu.py
    python tools/convert_artifact_cpu.py --input src/allergy_model.joblib --out-dir models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import catboost
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb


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


def convert_artifact(input_path: Path, out_dir: Path) -> dict:
    art = joblib.load(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    sev_raw = art.get("sev_models")
    react_raw = art.get("react_models")
    if isinstance(sev_raw, dict):
        sev_lgb = [lgb.Booster(model_str=s) for s in sev_raw.get("lgb", [])]
        sev_xgb = list(sev_raw.get("xgb", []))
        sev_cat = list(sev_raw.get("cat", []))
        react_lgb = [lgb.Booster(model_str=s) for s in react_raw.get("lgb", [])]
        react_xgb = list(react_raw.get("xgb", []))
        react_cat = list(react_raw.get("cat", []))
    else:
        sev_lgb = [lgb.Booster(model_str=s) for s in (sev_raw or [])]
        sev_xgb, sev_cat = [], []
        react_lgb = [lgb.Booster(model_str=s) for s in (react_raw or [])]
        react_xgb, react_cat = [], []

    files_manifest = {
        "sev_models": {"lgb": [], "xgb": [], "cat": []},
        "react_models": {"lgb": [], "xgb": [], "cat": []},
    }
    file_hashes = {}

    def _export(prefix: str, lgbs, xgbs, cats, key: str):
        for i, b in enumerate(lgbs):
            rel = f"{prefix}_lgb_{i}.txt"
            p = out_dir / rel
            b.save_model(str(p))
            files_manifest[key]["lgb"].append(rel)
            file_hashes[rel] = _sha256_file(p)
        for i, m in enumerate(xgbs):
            try:
                m.set_params(device="cpu")
            except Exception:
                pass
            try:
                m.get_booster().set_param({"device": "cpu"})
            except Exception:
                pass
            rel = f"{prefix}_xgb_{i}.ubj"
            p = out_dir / rel
            m.save_model(str(p))
            files_manifest[key]["xgb"].append(rel)
            file_hashes[rel] = _sha256_file(p)
        for i, m in enumerate(cats):
            rel = f"{prefix}_cat_{i}.cbm"
            p = out_dir / rel
            m.save_model(str(p))
            files_manifest[key]["cat"].append(rel)
            file_hashes[rel] = _sha256_file(p)

    _export("sev", sev_lgb, sev_xgb, sev_cat, "sev_models")
    _export("react", react_lgb, react_xgb, react_cat, "react_models")

    meta = {
        k: art.get(k)
        for k in (
            "features", "react_features", "trained_allergens", "severe_threshold",
            "severe_recall_target", "seeds", "folds", "num_classes", "trained_at",
            "n_rows", "n_sev_rows", "n_react_rows", "test_severity", "test_reactivity",
            "algorithms", "blend_weights",
        )
        if k in art
    }
    meta["format"] = "portable_v3"
    meta["converted_from"] = str(input_path.name)
    meta["converted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["training_device"] = "converted_to_cpu"
    meta["git_commit"] = _git_commit()
    meta["versions"] = {
        "xgboost": xgb.__version__,
        "lightgbm": lgb.__version__,
        "catboost": getattr(catboost, "__version__", ""),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
    }
    meta["files"] = files_manifest
    meta["file_sha256"] = file_hashes

    meta_path = out_dir / "artifact_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser(description="Convert legacy joblib model to portable CPU format")
    ap.add_argument("--input", default=str(SRC / "allergy_model.joblib"), help="Legacy joblib artifact path")
    ap.add_argument("--out-dir", default=str(ROOT / "models"), help="Portable output directory")
    args = ap.parse_args()

    meta = convert_artifact(Path(args.input), Path(args.out_dir))
    print(f"Converted {args.input} -> {args.out_dir}/artifact_meta.json")
    print(f"Exported {len(meta['file_sha256'])} portable model files (CPU-ready).")


if __name__ == "__main__":
    main()
