"""
Build an Afrikaans->English parallel corpus from the Southwood/White Afrikaans
CHILDES transcripts, split BY CHILD so no speaker appears on both sides.

What this corpus actually is
----------------------------
The %eng tier in this corpus translates the INVESTIGATOR's speech, not the
child's: of 34,106 utterances, 17,017 of the 21,023 investigator turns are
translated (81%) against 22 of 12,615 child turns (0.2%). Child utterances carry
%mor/%gra instead -- they are annotated for POS tagging, not translation.

So this is CHILD-DIRECTED speech (adult speaking to a child), not child-produced
speech. That is the opposite arrangement to the Demuth Sesotho corpus, where the
child's own utterances are the translated ones. Do not describe a model trained
on this as child-utterance-adapted for Afrikaans: there is no Afrikaans
child-utterance supervision here, and none can be manufactured from 22 pairs.

What it is good for: register. Median source length is 6 words against 4 for
Sesotho child speech and 20 for Autshumato government text, so it sits much
closer to the target register than the adult corpus does. earlier runs found register to
be the axis data selection can fix, and earlier runs found same-language adult text is
worth less per word than child text -- this corpus tests whether
register-matched text in a DIFFERENT language behaves differently.

Splitting by child, not by utterance
------------------------------------
34.4% of the Sesotho test split recurs verbatim in its own train/val
(scripts/overlap_analysis.py), because child speech is repetitive and that split
was made per-utterance. Splitting per-utterance here would repeat the mistake and
inflate scores the same way. Splitting by FILE (one file per child) means a
child's utterances are wholly in one split, so recurring phrases cannot leak.

    python scripts/prepare_afrikaans.py --out data/afrikaans_childes
"""
import argparse
import glob
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import write_lines, sha256_file
from parse_childes import parse_file

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/SouthwoodWhite")
    ap.add_argument("--out", default="data/afrikaans_childes")
    ap.add_argument("--val-files", type=int, default=6,
                    help="number of transcript files held out for validation")
    ap.add_argument("--test-files", type=int, default=6,
                    help="number of transcript files held out for test")
    ap.add_argument("--speakers", default=None,
                    help="comma-separated speaker codes to keep. Default: all "
                         "translated speakers, which is overwhelmingly the "
                         "investigator (FRE).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    speakers = set(args.speakers.split(",")) if args.speakers else None
    files = sorted(glob.glob(os.path.join(args.input, "**", "*.cha"), recursive=True))
    if not files:
        sys.exit(f"no .cha files under {args.input}")

    per_file = {}
    for p in files:
        recs = parse_file(p, speakers)
        if recs:
            per_file[p] = recs
    if not per_file:
        sys.exit("no (utterance, %eng) pairs extracted — check the tier names")

    # Shuffle FILES, not utterances. Held-out files are whole children.
    keys = sorted(per_file)
    random.Random(args.seed).shuffle(keys)
    n_val, n_test = args.val_files, args.test_files
    if n_val + n_test >= len(keys):
        sys.exit(f"asked to hold out {n_val + n_test} files but only {len(keys)} have pairs")
    val_k, test_k, train_k = keys[:n_val], keys[n_val:n_val + n_test], keys[n_val + n_test:]

    splits = {}
    for name, ks in (("train", train_k), ("val", val_k), ("test", test_k)):
        recs = [r for k in ks for r in per_file[k]]
        splits[name] = (recs, ks)

    os.makedirs(args.out, exist_ok=True)
    for name, (recs, _) in splits.items():
        write_lines(os.path.join(args.out, f"{name}.af"), [r[1] for r in recs])
        write_lines(os.path.join(args.out, f"{name}.en"), [r[2] for r in recs])
        write_lines(os.path.join(args.out, f"{name}.speaker"), [r[0] for r in recs])

    # Leakage check: exact source-string overlap between splits. This is the
    # measurement that the Sesotho split failed; report it rather than assume.
    tr = set(r[1] for r in splits["train"][0])
    overlaps = {}
    for name in ("val", "test"):
        srcs = [r[1] for r in splits[name][0]]
        hits = sum(1 for s in srcs if s in tr)
        overlaps[name] = (hits, len(srcs))

    print(f"files with pairs: {len(keys)}  "
          f"(train {len(train_k)} / val {len(val_k)} / test {len(test_k)})")
    for name, (recs, _) in splits.items():
        words = sum(len(r[1].split()) for r in recs)
        print(f"  {name:5s} {len(recs):>6,d} pairs  {words:>8,d} af words")
    for name, (hits, tot) in overlaps.items():
        print(f"  {name} sources also in train: {hits:,d}/{tot:,d} ({hits / tot * 100:.1f}%)")

    with open(os.path.join(args.out, "SPLIT.md"), "w", encoding="utf-8") as f:
        f.write(f"# Afrikaans CHILDES (Southwood/White) af->en corpus\n\n")
        f.write("Built by `scripts/prepare_afrikaans.py`.\n\n")
        f.write("**This is child-DIRECTED speech.** The %eng tier translates the\n")
        f.write("investigator's turns, not the child's (17,017 of 21,023 investigator\n")
        f.write("utterances vs 22 of 12,615 child utterances). There is no Afrikaans\n")
        f.write("child-utterance translation supervision in this corpus.\n\n")
        f.write("## Split\n\nHeld out BY FILE (one file per child), not by utterance, so a\n")
        f.write("child's repeated phrases cannot appear on both sides. Seed "
                f"{args.seed}.\n\n")
        for name, (recs, ks) in splits.items():
            f.write(f"- **{name}**: {len(recs):,d} pairs from {len(ks)} file(s)\n")
            for k in sorted(ks):
                f.write(f"  - `{os.path.basename(k)}`\n")
        f.write("\n## Leakage check\n\n")
        for name, (hits, tot) in overlaps.items():
            f.write(f"- {name} source strings also present in train: "
                    f"{hits:,d}/{tot:,d} ({hits / tot * 100:.1f}%)\n")
        f.write("\n## Files\n\n")
        for name in ("train", "val", "test"):
            for ext in ("af", "en"):
                p = os.path.join(args.out, f"{name}.{ext}")
                f.write(f"- `{name}.{ext}` `sha256:{sha256_file(p)[:16]}`\n")

    print(f"\nwrote {args.out}/ (train/val/test .af/.en/.speaker + SPLIT.md)")


if __name__ == "__main__":
    main()
