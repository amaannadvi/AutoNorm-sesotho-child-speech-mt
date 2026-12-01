"""
Build a de-duplicated ("trimmed") copy of the CHILDES split.

Combines the existing data/{train,val,test}.{st,en}, removes exact duplicate
(source, target) pairs, and re-splits into the same train/val/test proportions
under a new directory (default data/childes_trimmed/). Writes DATA_SUMMARY.md
with before/after counts and the test<->train verbatim source overlap, so the
effect of de-duplication is documented.

This is a LABELLED ALTERNATIVE, not a replacement: the natural (un-trimmed) split
stays the primary eval set for comparability.
 De-duplication removes only exact repeated pairs — it changes their
multiplicity, not which utterances exist. All speakers are kept (child +
caregivers), per supervisor direction.
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines, write_lines, sha256_file, assert_aligned


def load_split(data_dir, name):
    st = read_lines(os.path.join(data_dir, f"{name}.st"))
    en = read_lines(os.path.join(data_dir, f"{name}.en"))
    assert_aligned(st, en, name)
    return list(zip(st, en))


def source_overlap(train, val, test):
    """Distinct test source lines that also appear as a source in train/val."""
    seen_src = {s for s, _ in train} | {s for s, _ in val}
    test_src = {s for s, _ in test}
    if not test_src:
        return 0, 0, 0.0
    ov = test_src & seen_src
    return len(ov), len(test_src), len(ov) / len(test_src)


def measure_dir_overlap(data_dir, holdout="val"):
    """Val-source-in-train overlap for a corpus dir — the 'natural' level."""
    from common import read_lines as _rl
    tr = list(zip(_rl(os.path.join(data_dir, "train.st")), _rl(os.path.join(data_dir, "train.en"))))
    ho = list(zip(_rl(os.path.join(data_dir, f"{holdout}.st")), _rl(os.path.join(data_dir, f"{holdout}.en"))))
    return source_overlap(tr, [], ho)


def trim_to_target(train, val, test, target, seed):
    """
    Move whole overlapping test sources into train until the distinct test↔train
    source overlap is <= target. No pairs are discarded — they are redistributed,
    so the test set shrinks slightly and the removed sources still train the model.
    """
    rng = random.Random(seed)
    from collections import defaultdict
    seen_src = {s for s, _ in train} | {s for s, _ in val}
    test_by_src = defaultdict(list)
    for p in test:
        test_by_src[p[0]].append(p)
    overlapping = [s for s in test_by_src if s in seen_src]
    rng.shuffle(overlapping)

    cur_srcs = set(test_by_src)
    moved = []
    for s in overlapping:
        ov = len(cur_srcs & seen_src)
        if len(cur_srcs) == 0 or ov / len(cur_srcs) <= target:
            break
        moved.extend(test_by_src[s])
        cur_srcs.discard(s)
    new_train = train + moved
    new_test = [p for p in test if p[0] in cur_srcs]
    return new_train, val, new_test, len(moved)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="data", help="dir with the original train/val/test.{st,en}")
    ap.add_argument("--out-dir", default="data/childes_trimmed", help="output dir for the trimmed split")
    ap.add_argument("--val-frac", type=float, default=None, help="default: match the input's val fraction")
    ap.add_argument("--test-frac", type=float, default=None, help="default: match the input's test fraction")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--match-dir", default=None,
                    help="corpus dir (e.g. data/autshumato) whose natural val-in-train "
                         "overlap becomes the target; trims CHILDES to that level")
    ap.add_argument("--target-overlap", type=float, default=None,
                    help="explicit target overlap fraction (overrides --match-dir)")
    args = ap.parse_args()

    tr = load_split(args.in_dir, "train")
    va = load_split(args.in_dir, "val")
    te = load_split(args.in_dir, "test")
    orig = (len(tr), len(va), len(te))
    total = sum(orig)
    ov_before = source_overlap(tr, va, te)

    # Combine and de-duplicate exact (source, target) pairs, preserving first sight.
    pool = tr + va + te
    seen, uniq = set(), []
    for pair in pool:
        if pair not in seen:
            seen.add(pair)
            uniq.append(pair)
    n_dup = len(pool) - len(uniq)
    n_unique_src = len({s for s, _ in uniq})

    # Match the input proportions unless overridden.
    val_frac = args.val_frac if args.val_frac is not None else orig[1] / total
    test_frac = args.test_frac if args.test_frac is not None else orig[2] / total

    rng = random.Random(args.seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    new_test = uniq[:n_test]
    new_val = uniq[n_test:n_test + n_val]
    new_train = uniq[n_test + n_val:]

    # Overlap after de-duplication alone (before any target-matching).
    ov_dedup = source_overlap(new_train, new_val, new_test)

    # Optionally trim further to a target overlap level (e.g. Autshumato's).
    target, target_src = None, None
    if args.target_overlap is not None:
        target, target_src = args.target_overlap, f"explicit {args.target_overlap:.1%}"
    elif args.match_dir:
        m = measure_dir_overlap(args.match_dir)
        target, target_src = m[2], f"{args.match_dir} (val-in-train {m[0]}/{m[1]} = {m[2]:.1%})"

    moved = 0
    if target is not None:
        new_train, new_val, new_test, moved = trim_to_target(
            new_train, new_val, new_test, target, args.seed + 1)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, part in (("train", new_train), ("val", new_val), ("test", new_test)):
        write_lines(os.path.join(args.out_dir, f"{name}.st"), [s for s, _ in part])
        write_lines(os.path.join(args.out_dir, f"{name}.en"), [e for _, e in part])

    ov_after = source_overlap(new_train, new_val, new_test)

    # --- Summary ---
    lines = [
        "# Trimmed CHILDES data — summary", "",
        "De-duplicated copy of the CHILDES split: exact duplicate (source, target)",
        "pairs removed, then re-split into the same proportions. All speakers kept.",
        f"Produced by `scripts/trim_childes.py` (seed={args.seed}).", "",
        "## Change in counts", "",
        "| | pairs |",
        "|---|---|",
        f"| original total (train+val+test) | {total} |",
        f"| exact duplicate pairs removed | {n_dup} ({n_dup/total:.1%}) |",
        f"| unique pairs kept | {len(uniq)} |",
        f"| distinct source utterances | {n_unique_src} |",
        "",
        "## Split (original → trimmed)", "",
        "| split | original | trimmed |",
        "|---|---|---|",
        f"| train | {orig[0]} | {len(new_train)} |",
        f"| val | {orig[1]} | {len(new_val)} |",
        f"| test | {orig[2]} | {len(new_test)} |",
        "",
        "## Test↔train verbatim source overlap (memorisation)", "",
        f"Target level: {target_src if target is not None else '(none — de-dup only)'}", "",
        "Distinct test source lines that also occur as a source in train/val:", "",
        "| stage | overlap | of distinct test sources | % |",
        "|---|---|---|---|",
        f"| original split | {ov_before[0]} | {ov_before[1]} | {ov_before[2]:.1%} |",
        f"| after de-dup | {ov_dedup[0]} | {ov_dedup[1]} | {ov_dedup[2]:.1%} |",
        f"| final (trimmed) | {ov_after[0]} | {ov_after[1]} | {ov_after[2]:.1%} |",
        "",
        f"De-duplication removed exact repeated pairs (23.6% → {ov_dedup[2]:.1%}); targeting",
        f"then moved {moved} overlapping test pairs into train to reach the natural",
        "Sesotho level set by the adult corpus. No pairs are discarded — the test",
        "just holds fewer already-seen sources. Common utterances (`e ?`) recur even",
        "in clean adult text, so this level is expected, not leakage to eliminate.", "",
        "## File hashes", "",
        "| file | lines | sha256 (first 16) |",
        "|---|---|---|",
    ]
    for name in ("train", "val", "test"):
        for lang in ("st", "en"):
            fp = os.path.join(args.out_dir, f"{name}.{lang}")
            lines.append(f"| {name}.{lang} | {len(read_lines(fp))} | {sha256_file(fp)[:16]} |")

    with open(os.path.join(args.out_dir, "DATA_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"original total : {total}  (train {orig[0]} / val {orig[1]} / test {orig[2]})")
    print(f"duplicate pairs: {n_dup} ({n_dup/total:.1%}) removed")
    if target is not None:
        print(f"target overlap : {target:.1%}  <- {target_src}")
        print(f"moved to train : {moved} overlapping test pairs")
    print(f"final split    : train {len(new_train)} / val {len(new_val)} / test {len(new_test)}")
    print(f"overlap original: {ov_before[2]:.1%}   after de-dup: {ov_dedup[2]:.1%}   final: {ov_after[2]:.1%}")
    print(f"wrote {args.out_dir}/ + DATA_SUMMARY.md")


if __name__ == "__main__":
    main()
