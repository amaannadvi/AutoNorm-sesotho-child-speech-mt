"""
Error analysis for an RQ3 translation run.

Reads a results/test_predictions_*.txt file (the SRC/REF/HYP dump written by
evaluate.py), scores each sentence with chrF, and breaks performance down by
source-utterance length and by whether the source was seen verbatim in training.
Emits a per-sentence CSV, a printed summary, and a curated worst-N sample for the
expert linguist review.

Usage:
    python scripts/analyze_errors.py \
        --pred results/test_predictions_byt5-base.txt \
        --train-src data/train.st \
        --worst 40

The --train-src flag is optional but recommended: 23.6% of the current CHILDES
test set occurs verbatim in training (see data/SPLIT.md), and splitting chrF by
seen/unseen shows how much of the score is memorisation rather than translation.
"""

import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines

import sacrebleu

_TRIPLE = re.compile(r"^SRC:\s?(.*)\nREF:\s?(.*)\nHYP:\s?(.*)$", re.MULTILINE)

# Coarse length buckets tuned to child speech: many one/two-word utterances.
LEN_BUCKETS = [(1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 10**9, "11+")]


def bucket(n):
    for lo, hi, label in LEN_BUCKETS:
        if lo <= n <= hi:
            return label
    return "0"


def parse_predictions(path):
    """Return list of (src, ref, hyp) from an evaluate.py predictions file."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return [(m.group(1).strip(), m.group(2).strip(), m.group(3).strip())
            for m in _TRIPLE.finditer(text)]


def summarise(rows, key, label):
    """Print mean chrF and count grouped by a key function over rows."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r["chrf"])
    print(f"\n{label}:")
    print(f"  {'group':10s} {'n':>6s} {'mean chrF':>10s}")
    for g in sorted(groups):
        vals = groups[g]
        print(f"  {g:10s} {len(vals):6d} {sum(vals)/len(vals):10.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="evaluate.py predictions .txt")
    ap.add_argument("--train-src", default=None,
                    help="training source file (data/train.st) for seen/unseen split")
    ap.add_argument("--out", default=None, help="CSV output path (default: alongside --pred)")
    ap.add_argument("--worst", type=int, default=40, help="worst-N sample size to emit")
    args = ap.parse_args()

    triples = parse_predictions(args.pred)
    if not triples:
        raise SystemExit(f"No SRC/REF/HYP triples found in {args.pred!r}")

    train_src = set(read_lines(args.train_src)) if args.train_src else None
    chrf = sacrebleu.CHRF()

    rows = []
    for src, ref, hyp in triples:
        score = chrf.sentence_score(hyp, [ref]).score
        rows.append({
            "src": src, "ref": ref, "hyp": hyp,
            "src_words": len(src.split()),
            "len_bucket": bucket(len(src.split())),
            "seen_in_train": "" if train_src is None else int(src in train_src),
            "chrf": score,
        })

    overall = sum(r["chrf"] for r in rows) / len(rows)
    print(f"parsed {len(rows)} sentences from {os.path.basename(args.pred)}")
    print(f"mean sentence chrF: {overall:.2f}")

    summarise(rows, lambda r: r["len_bucket"], "By source length (words)")
    if train_src is not None:
        summarise(rows, lambda r: "seen" if r["seen_in_train"] else "unseen",
                  "By train membership (memorisation check)")

    # Per-sentence CSV
    out_csv = args.out or os.path.splitext(args.pred)[0].replace(
        "test_predictions", "error_analysis") + ".csv"
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote per-sentence scores: {out_csv}")

    # Worst-N curated review sample
    worst = sorted(rows, key=lambda r: r["chrf"])[:args.worst]
    sample_path = out_csv.replace("error_analysis", "review_sample").replace(".csv", ".txt")
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write(f"# Worst {len(worst)} by chrF from {os.path.basename(args.pred)} "
                f"- curated for linguist review\n\n")
        for r in worst:
            f.write(f"chrF={r['chrf']:.1f}  len={r['src_words']}  "
                    f"seen_in_train={r['seen_in_train']}\n")
            f.write(f"SRC: {r['src']}\nREF: {r['ref']}\nHYP: {r['hyp']}\n\n")
    print(f"wrote review sample: {sample_path}")


if __name__ == "__main__":
    main()
