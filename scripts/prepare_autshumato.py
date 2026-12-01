"""
Clean and filter the Autshumato English-Sesotho parallel corpus into an
adult-domain fine-tuning set for RQ3.

Takes two line-aligned files (English, Sesotho) and produces a filtered,
deduplicated train/val split written as <out>/{train,val}.{st,en}. This is the
ADULT fine-tuning source only: it never contributes to the test set, which is
always the held-out CHILDES child split (make_splits.py). Comparing a model
fine-tuned here against the CHILDES test set is the adult->child transfer
condition RQ3 is really about.

Usage:
    python scripts/prepare_autshumato.py \
        --src data/raw/autshumato/corpus.en \
        --tgt data/raw/autshumato/corpus.st \
        --out data/autshumato

Filters (each reports how many pairs it drops): empty side, exact-duplicate
pair, length out of [min_len, max_len] words, and source/target length ratio
beyond max_ratio.
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines, write_lines, assert_aligned, sha256_file


def filter_pairs(en, st, min_len, max_len, max_ratio):
    """Yield cleaned (st, en) pairs surviving the filters; print a drop report."""
    stats = {"empty": 0, "duplicate": 0, "length": 0, "ratio": 0, "kept": 0}
    seen = set()
    out = []
    for e, s in zip(en, st):
        e, s = e.strip(), s.strip()
        if not e or not s:
            stats["empty"] += 1
            continue
        key = (s, e)
        if key in seen:
            stats["duplicate"] += 1
            continue
        ew, sw = len(e.split()), len(s.split())
        if not (min_len <= ew <= max_len and min_len <= sw <= max_len):
            stats["length"] += 1
            continue
        if max(ew, sw) / max(1, min(ew, sw)) > max_ratio:
            stats["ratio"] += 1
            continue
        seen.add(key)
        out.append((s, e))                           # (source=st, target=en)
        stats["kept"] += 1

    total = sum(stats.values())
    print(f"input pairs        : {total}")
    for name in ("empty", "duplicate", "length", "ratio"):
        print(f"dropped ({name:9s}): {stats[name]}")
    print(f"kept               : {stats['kept']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="English side (line-aligned)")
    ap.add_argument("--tgt", required=True, help="Sesotho side (line-aligned)")
    ap.add_argument("--out", default="data/autshumato", help="output directory")
    ap.add_argument("--tgt-ext", default="st",
                    help="extension for the non-English side. 'st' (default) for "
                         "the English-Sesotho corpus, so existing invocations are "
                         "unchanged; 'af' for English-Afrikaans. The filters are "
                         "language-agnostic.")
    ap.add_argument("--min-len", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--max-ratio", type=float, default=3.0)
    ap.add_argument("--val-frac", type=float, default=0.02,
                    help="validation fraction (small: this is FT data, not the eval set)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    en = read_lines(args.src)
    st = read_lines(args.tgt)
    assert_aligned(en, st, "autshumato")

    pairs = filter_pairs(en, st, args.min_len, args.max_len, args.max_ratio)
    if not pairs:
        raise SystemExit("No pairs survived filtering — check inputs/thresholds.")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = int(round(len(pairs) * args.val_frac))
    val, train = pairs[:n_val], pairs[n_val:]

    os.makedirs(args.out, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        write_lines(os.path.join(args.out, f"{name}.{args.tgt_ext}"), [s for s, _ in part])
        write_lines(os.path.join(args.out, f"{name}.en"), [e for _, e in part])
        print(f"{name}: {len(part)} pairs")

    # Provenance manifest — the Autshumato README defines no split, so document
    # exactly how this one was produced (source, filters, seed, counts, hashes).
    manifest = os.path.join(args.out, "SPLIT.md")
    lines = [
        "# Autshumato adult fine-tuning split (RQ3)", "",
        "**Role:** adult-domain fine-tuning source only. Never contributes to the",
        "test set (test is always the held-out CHILDES child split). The Autshumato",
        "README specifies no train/val/test split; this is our own reproducible one.",
        "",
        f"- source EN : `{args.src}`",
        f"- source ST : `{args.tgt}`",
        f"- filters   : min_len={args.min_len}, max_len={args.max_len}, "
        f"max_ratio={args.max_ratio} (dedup + empty-drop always on)",
        f"- split     : seed={args.seed}, val_frac={args.val_frac}", "",
        "| file | lines | sha256 (first 16) |",
        "|------|-------|-------------------|",
    ]
    for name in ("train", "val"):
        for lang in (args.tgt_ext, "en"):
            fp = os.path.join(args.out, f"{name}.{lang}")
            lines.append(f"| {name}.{lang} | {len(read_lines(fp))} | {sha256_file(fp)[:16]} |")
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {args.out}/{{train,val}}.{{{args.tgt_ext},en}}  (adult FT corpus; no test set)")
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
