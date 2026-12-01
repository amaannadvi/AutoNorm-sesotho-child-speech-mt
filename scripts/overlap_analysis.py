"""
Quantify how much of the reported score comes from test items the model had
already seen during training.

Why this exists
---------------
The frozen CHILDES split (data/SPLIT.md) was adopted as-is, not re-derived, and
child speech is highly repetitive: short utterances like "ke batla tee ." recur
across a corpus naturally. So a test source sentence can appear verbatim in the
train or validation split. When it does, the model is not translating it -- it is
recalling it, and the reported chrF is inflated by however many such items there
are.

This was noticed concretely: of five CHILDES utterances pulled for linguist
review, four turned out to be in the MT model's train or validation data.

What it measures
----------------
For each predictions file, scores are computed three ways on the SAME
predictions -- no re-decoding, so this is exact rather than an estimate:

    all      every test item (the number currently reported)
    seen     test items whose SOURCE appears verbatim in train or val
    unseen   the rest -- the only honest estimate of translation ability

The gap between `all` and `unseen` is the inflation. Matching is exact on the
stripped source string: it counts the unambiguous cases and will UNDERCOUNT
near-duplicates (punctuation or spelling variants), so the true effect is at
least what is reported here.

    python scripts/overlap_analysis.py
    python scripts/overlap_analysis.py --results-dir outputs/uct/results --csv out.csv
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def read_predictions(path):
    """Parse a results file into (src, ref, hyp) triples. Header lines start '#'."""
    src = ref = None
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                continue
            if line.startswith("SRC: "):
                src = line[5:].strip()
            elif line.startswith("REF: "):
                ref = line[5:].strip()
            elif line.startswith("HYP: "):
                if src is not None and ref is not None:
                    out.append((src, ref, line[5:].strip()))
                src = ref = None
    return out


def load_lines(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def score(refs, hyps):
    from sacrebleu.metrics import BLEU, CHRF
    if not hyps:
        return None, None
    return (BLEU().corpus_score(hyps, [refs]).score,
            CHRF().corpus_score(hyps, [refs]).score)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data", help="corpus holding train/val (the frozen child split)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--pattern", default="test_predictions_*.txt")
    ap.add_argument("--csv", help="also write a CSV here")
    args = ap.parse_args()

    train_src = set(load_lines(os.path.join(args.data_dir, "train.st")))
    val_src = set(load_lines(os.path.join(args.data_dir, "val.st")))
    contaminating = train_src | val_src
    print(f"train sources: {len(train_src):,d} unique | val sources: {len(val_src):,d} unique")

    test_src = load_lines(os.path.join(args.data_dir, "test.st"))
    seen_mask = [s in contaminating for s in test_src]
    n_seen = sum(seen_mask)
    print(f"test items: {len(test_src):,d} | appearing in train/val: {n_seen:,d} "
          f"({n_seen / len(test_src) * 100:.1f}%)\n")

    files = sorted(glob.glob(os.path.join(args.results_dir, args.pattern)))
    if not files:
        sys.exit(f"no predictions matching {args.results_dir}/{args.pattern}")

    rows = []
    hdr = f"{'run':<52} {'all chrF':>9} {'unseen':>9} {'seen':>9} {'inflation':>10} {'n_unseen':>9}"
    print(hdr)
    print("-" * len(hdr))
    for path in files:
        trip = read_predictions(path)
        if not trip:
            continue
        # Recompute membership from the file's own SRC lines rather than assuming
        # it is aligned with data/test.st -- a run evaluated on a mixture corpus
        # has byte-identical test files, but relying on that silently is fragile.
        seen = [(r, h) for s, r, h in trip if s in contaminating]
        unseen = [(r, h) for s, r, h in trip if s not in contaminating]
        b_all, c_all = score([r for _, r, _ in trip], [h for _, _, h in trip])
        b_un, c_un = score([r for r, _ in unseen], [h for _, h in unseen])
        b_se, c_se = score([r for r, _ in seen], [h for _, h in seen])
        name = os.path.basename(path).replace("test_predictions_", "").replace(".txt", "")
        infl = (c_all - c_un) if (c_all is not None and c_un is not None) else None
        print(f"{name:<52} {c_all:>9.2f} {c_un:>9.2f} "
              f"{(c_se if c_se is not None else float('nan')):>9.2f} "
              f"{infl:>+10.2f} {len(unseen):>9,d}")
        rows.append((name, c_all, c_un, c_se, infl, b_all, b_un, b_se, len(trip), len(unseen), len(seen)))

    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "chrf_all", "chrf_unseen", "chrf_seen", "chrf_inflation",
                        "bleu_all", "bleu_unseen", "bleu_seen", "n_all", "n_unseen", "n_seen"])
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
