"""
Recover speaker labels for the frozen CHILDES splits (A3).

Why
---
The thesis is about translating CHILD speech, but the test set contains every
speaker in the transcripts -- target child, mother, grandmother, playmates,
investigator. Every headline score is therefore an average over child-produced
and adult (child-directed) utterances, two materially different tasks, and the
split between them has never been measured.

This does NOT regenerate the split. data/SPLIT.md pins train/val/test by SHA-256
and those hashes must not change; this only LABELS the existing lines by
re-parsing the source transcripts and matching each split line back to the
record it came from.

Ambiguity
---------
34.4% of test lines recur verbatim elsewhere in the corpus, and a repeated
utterance ("ache .", "e ?") may be spoken by different people on different
occasions. Matching is on the (source, target) PAIR, which disambiguates more
than source alone, but genuine ties remain. Those are resolved by majority
speaker and counted; the count is reported so the reader can judge how much
weight the breakdown carries.

    python scripts/recover_speakers.py --input data/Demuth --split test
"""
import argparse
import collections
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines, write_lines
from parse_childes import parse_file

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# Everyone who is not the target child is an adult/peer speaking TO or AROUND the
# child. CHI is the only child-produced tier in the Demuth corpus.
CHILD_CODE = "CHI"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/Demuth")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="default: <data-dir>/<split>.speaker")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.input, "**", "*.cha"), recursive=True))
    if not files:
        sys.exit(f"no .cha files under {args.input}")

    # (src, tgt) -> Counter of speakers. The pair key disambiguates far better
    # than src alone: identical Sesotho with different English glosses is common.
    pair_spk = collections.defaultdict(collections.Counter)
    src_spk = collections.defaultdict(collections.Counter)
    for p in files:
        for spk, st, en in parse_file(p):
            pair_spk[(st, en)][spk] += 1
            src_spk[st][spk] += 1
    print(f"parsed {len(files)} transcripts -> {len(pair_spk):,d} distinct (src,tgt) pairs")

    src = read_lines(os.path.join(args.data_dir, f"{args.split}.st"))
    tgt = read_lines(os.path.join(args.data_dir, f"{args.split}.en"))
    if len(src) != len(tgt):
        sys.exit(f"misaligned {args.split}: {len(src)} vs {len(tgt)}")

    labels, stats = [], collections.Counter()
    for s, t in zip(src, tgt):
        s, t = s.strip(), t.strip()
        c = pair_spk.get((s, t))
        how = "pair"
        if not c:
            c = src_spk.get(s)
            how = "src-only"
        if not c:
            labels.append("UNK"); stats["unmatched"] += 1; continue
        if len(c) > 1:
            stats["ambiguous"] += 1
        stats[how] += 1
        labels.append(c.most_common(1)[0][0])

    out = args.out or os.path.join(args.data_dir, f"{args.split}.speaker")
    write_lines(out, labels)

    dist = collections.Counter(labels)
    n = len(labels)
    print(f"\n{args.split}: {n:,d} lines")
    print(f"  matched on (src,tgt) pair : {stats['pair']:,d}")
    print(f"  matched on source only    : {stats['src-only']:,d}")
    print(f"  unmatched (UNK)           : {stats['unmatched']:,d}")
    print(f"  ambiguous (>1 speaker, resolved by majority): {stats['ambiguous']:,d}")
    child = dist.get(CHILD_CODE, 0)
    print(f"\n  child-produced ({CHILD_CODE}) : {child:,d}  ({child/n*100:.1f}%)")
    print(f"  other speakers          : {n-child-dist.get('UNK',0):,d}")
    print("\n  top speakers: " + ", ".join(f"{k}={v}" for k, v in dist.most_common(8)))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
