#!/usr/bin/env python3
"""
Synchronize data/spelling/spelling_vocab.json embedded unigram/bigram counts
with data/spelling/frequency_dictionary.txt and data/spelling/bigram_dictionary.txt (Phase 12 / A-L8).

Runtime (src/spelling_corrector.py) loads spelling_vocab.json. Running this script
after editing the .txt files rebuilds the embedded dictionaries deterministically,
and `--check` verifies zero drift in CI.

Usage:
    python tools/build_spelling_dicts.py          # rebuild embedded counts from .txt files
    python tools/build_spelling_dicts.py --check  # exit non-zero if .txt and .json differ
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPELLING_DIR = ROOT / "data" / "spelling"
FREQ_TXT = SPELLING_DIR / "frequency_dictionary.txt"
BIGRAM_TXT = SPELLING_DIR / "bigram_dictionary.txt"
VOCAB_JSON = SPELLING_DIR / "spelling_vocab.json"


def load_freq_txt(path: Path = FREQ_TXT) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.rsplit(None, 1)
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def load_bigram_txt(path: Path = BIGRAM_TXT) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.rsplit(None, 1)
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def check_sync() -> tuple[bool, list[str]]:
    vocab = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    txt_uni = load_freq_txt()
    txt_bi = load_bigram_txt()
    json_uni = {k: int(v) for k, v in vocab.get("unigram_counts", {}).items()}
    json_bi = {k: int(v) for k, v in vocab.get("bigram_counts", {}).items()}

    diffs: list[str] = []
    if txt_uni != json_uni:
        only_txt = set(txt_uni) - set(json_uni)
        only_json = set(json_uni) - set(txt_uni)
        val_diff = [k for k in set(txt_uni) & set(json_uni) if txt_uni[k] != json_uni[k]]
        diffs.append(
            f"unigram_counts drift: {len(only_txt)} only in .txt, {len(only_json)} only in .json, {len(val_diff)} count diffs"
        )
    if txt_bi != json_bi:
        only_txt = set(txt_bi) - set(json_bi)
        only_json = set(json_bi) - set(txt_bi)
        val_diff = [k for k in set(txt_bi) & set(json_bi) if txt_bi[k] != json_bi[k]]
        diffs.append(
            f"bigram_counts drift: {len(only_txt)} only in .txt, {len(only_json)} only in .json, {len(val_diff)} count diffs"
        )
    return (len(diffs) == 0), diffs


def rebuild_from_txt() -> dict:
    vocab = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    txt_uni = load_freq_txt()
    txt_bi = load_bigram_txt()
    vocab["unigram_counts"] = dict(sorted(txt_uni.items()))
    vocab["bigram_counts"] = dict(sorted(txt_bi.items()))
    VOCAB_JSON.write_text(json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"unigrams": len(txt_uni), "bigrams": len(txt_bi)}


def main():
    ap = argparse.ArgumentParser(description="Sync spelling .txt dictionaries into spelling_vocab.json")
    ap.add_argument("--check", action="store_true", help="Check sync without modifying files")
    args = ap.parse_args()

    if args.check:
        ok, diffs = check_sync()
        if ok:
            print("OK: frequency_dictionary.txt and bigram_dictionary.txt match spelling_vocab.json.")
            sys.exit(0)
        for d in diffs:
            print("DRIFT:", d)
        sys.exit(1)

    res = rebuild_from_txt()
    print(f"Rebuilt embedded dicts in {VOCAB_JSON}: {res['unigrams']} unigrams, {res['bigrams']} bigrams.")


if __name__ == "__main__":
    main()
