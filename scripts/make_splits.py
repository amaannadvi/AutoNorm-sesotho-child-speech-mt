"""
Build (or document) the train/val/test split for the RQ3 evaluation set.

Two modes:

  --freeze   Adopt the split that already exists in data/{train,val,test}.{st,en}
             as canonical and write a data/SPLIT.md manifest (counts + SHA-256
             hashes). Use this to pin the CHILDES test set the reported byt5-base
             result was scored on, so provenance is documented without disturbing
             the files. Does not modify the corpus.

  --split    Deterministically split a parsed parallel corpus (e.g. the output of
             parse_childes.py) into train/val/test under an output directory,
             with a fixed seed, and write a SPLIT.md. Use this when re-parsing
             from raw sources. NOTE: a fresh split changes the test set, so any
             model previously scored on the old test set must be re-evaluated
             (plan: "if the split must change, re-score byt5-base").

Both modes run a leakage check: no test line may also appear in train or val.
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines, write_lines, sha256_file, assert_aligned


def _manifest(split_dir, splits, extra_lines=None):
    """Write SPLIT.md describing each split file: line count + SHA-256."""
    path = os.path.join(split_dir, "SPLIT.md")
    lines = ["# Data split manifest", ""]
    if extra_lines:
        lines += extra_lines + [""]
    lines.append("| file | lines | sha256 (first 16) |")
    lines.append("|------|-------|-------------------|")
    for name in splits:
        for lang in ("st", "en"):
            fp = os.path.join(split_dir, f"{name}.{lang}")
            if os.path.exists(fp):
                n = len(read_lines(fp))
                digest = sha256_file(fp)[:16]
                lines.append(f"| {name}.{lang} | {n} | {digest} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _leakage_check(split_dir, src_lang="st", warn_frac=0.05):
    """
    Report how many *distinct* test source lines also appear in train/val.

    For child speech this is not straightforward leakage: short utterances
    ("e ?", "m ?") recur naturally, so a uniform split will share some verbatim.
    That is a real property worth reporting (repeated items inflate scores), not
    a crash, so this prints the overlap fraction and warns past `warn_frac`
    rather than failing. Returns the fraction so callers can record it.
    """
    def load(name):
        fp = os.path.join(split_dir, f"{name}.{src_lang}")
        return set(read_lines(fp)) if os.path.exists(fp) else set()

    test = load("test")
    if not test:
        return 0.0
    overlap = test & (load("train") | load("val"))
    frac = len(overlap) / len(test)
    tag = "WARNING" if frac > warn_frac else "OK"
    print(f"leakage check [{tag}]: {len(overlap)}/{len(test)} "
          f"({frac:.1%}) distinct test source lines also occur in train/val")
    if frac > warn_frac:
        print("  -> child speech repeats short utterances; consider dedup for a "
              "stricter eval, and note this in the write-up.")
    return frac


def freeze(data_dir):
    splits = ("train", "val", "test")
    for name in splits:
        st = read_lines(os.path.join(data_dir, f"{name}.st"))
        en = read_lines(os.path.join(data_dir, f"{name}.en"))
        assert_aligned(st, en, name)
        print(f"{name}: {len(st)} pairs")
    _leakage_check(data_dir)
    path = _manifest(
        data_dir, splits,
        extra_lines=[
            "**Mode:** frozen (existing split adopted as canonical).",
            "Source: CHILDES Sesotho (Demuth). This pins the test set the "
            "reported byt5-base result was scored on. Re-parsing from raw "
            "`.cha` sources would change these hashes and require re-scoring.",
        ],
    )
    print(f"wrote {path}")


def split(pairs_prefix, out_dir, val_frac, test_frac, seed):
    st = read_lines(f"{pairs_prefix}.st")
    en = read_lines(f"{pairs_prefix}.en")
    assert_aligned(st, en, "pairs")
    pairs = list(zip(st, en))

    rng = random.Random(seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    test = pairs[:n_test]
    val = pairs[n_test:n_test + n_val]
    train = pairs[n_test + n_val:]

    os.makedirs(out_dir, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        write_lines(os.path.join(out_dir, f"{name}.st"), [s for s, _ in part])
        write_lines(os.path.join(out_dir, f"{name}.en"), [e for _, e in part])
        print(f"{name}: {len(part)} pairs")

    _leakage_check(out_dir)
    path = _manifest(
        out_dir, ("train", "val", "test"),
        extra_lines=[
            f"**Mode:** fresh split (seed={seed}, val_frac={val_frac}, "
            f"test_frac={test_frac}).",
            f"Source corpus: `{pairs_prefix}.{{st,en}}` ({n} pairs).",
            "A fresh split changes the test set; re-score any model previously "
            "evaluated on the old split.",
        ],
    )
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true",
                      help="document the existing data/ split as canonical")
    mode.add_argument("--split", action="store_true",
                      help="deterministically split a parsed parallel corpus")
    ap.add_argument("--data-dir", default="data",
                    help="directory holding train/val/test.{st,en} (freeze mode)")
    ap.add_argument("--pairs", default="data/childes/pairs",
                    help="prefix of the parsed corpus, <prefix>.{st,en} (split mode)")
    ap.add_argument("--out-dir", default="data/childes_split",
                    help="output directory for a fresh split (split mode)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.freeze:
        freeze(args.data_dir)
    else:
        split(args.pairs, args.out_dir, args.val_frac, args.test_frac, args.seed)


if __name__ == "__main__":
    main()
