"""
Paired significance testing between systems (A4).

Why this is needed
------------------
The project's headline claims rest on differences smaller than the seed spread:

    afri adapt 63.87 vs afri in-domain 63.56   +0.31   (seed sd 0.69 / 0.55)
    NLLB v2    62.78 vs NLLB in-domain 62.28   +0.50   (seed sd 0.88 / 0.29)
    domain-tagged 62.09 vs untagged   61.99   +0.10   (seed sd 0.22 / 0.33)

Reporting "X beats Y" from a single corpus score, when the gap is a fraction of
the variation between seeds of the SAME system, is not supportable. A paired test
answers whether the difference survives resampling of the test set.

Method
------
Paired bootstrap resampling (sacrebleu's PairedTest, test_type="bs") over the
shared test set. Paired, not independent: both systems are scored on the SAME
resampled subsets, which removes test-set difficulty as a source of variance and
is far more sensitive than comparing two confidence intervals -- overlapping CIs
do NOT imply a non-significant difference.

Systems are compared seed-for-seed (seed 42 vs seed 42) because the test needs
one hypothesis per test item. Seed spread is reported alongside so that
test-set uncertainty and initialisation uncertainty are not confused: a
difference can be significant under resampling yet still smaller than the spread
across seeds, and both facts belong in the write-up.

    python scripts/significance.py
    python scripts/significance.py --pair "label A=path/a.txt" "label B=path/b.txt"
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overlap_analysis import read_predictions

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

R = "outputs/uct/results/test_predictions_"

# (label_a, file_a, label_b, file_b) -- the comparisons the thesis actually makes.
DEFAULT_PAIRS = [
    ("afri adapt",      f"{R}afri-byt5-base_adapt-autshumato-seed42.txt",
     "afri in-domain",  f"{R}afri-byt5-base-seed42.txt"),
    ("NLLB trilingual v2", f"{R}nllb-200-distilled-600M_multiling-v2-seed42.txt",
     "NLLB in-domain",     f"{R}nllb-200-distilled-600M-seed42.txt"),
    ("domain-tagged 75/25", f"{R}afri-byt5-base_domtag-c75a25-seed42.txt",
     "untagged 75/25",      f"{R}afri-byt5-base_mix-c75a25-seed42.txt"),
    ("afri in-domain",  f"{R}afri-byt5-base-seed42.txt",
     "byt5 in-domain",  f"{R}byt5-base-seed42.txt"),
    ("afri in-domain",  f"{R}afri-byt5-base-seed42.txt",
     "NLLB in-domain",  f"{R}nllb-200-distilled-600M-seed42.txt"),
    ("NLLB trilingual v1", f"{R}nllb-200-distilled-600M_multiling-v1-seed42.txt",
     "NLLB in-domain",     f"{R}nllb-200-distilled-600M-seed42.txt"),
]


def load(path):
    trip = read_predictions(path)
    if not trip:
        sys.exit(f"no SRC/REF/HYP triples in {path}")
    return [t[1] for t in trip], [t[2] for t in trip]


def compare(label_a, path_a, label_b, path_b, n_samples):
    """
    Returns (score_a, score_b, p_value). Baseline is B, so the reported p-value
    is A's, tested against B.
    """
    from sacrebleu.metrics import CHRF
    from sacrebleu.significance import PairedTest

    refs_a, hyp_a = load(path_a)
    refs_b, hyp_b = load(path_b)
    if refs_a != refs_b:
        sys.exit(f"references differ between {path_a} and {path_b} - not comparable")

    # sacrebleu treats named_systems[0] as the baseline: it gets p_value=None and
    # every later system is tested against it.
    pt = PairedTest([(label_b, hyp_b), (label_a, hyp_a)],
                    {"chrF": CHRF()}, references=[refs_a],
                    test_type="bs", n_samples=n_samples)
    _, scores = pt()
    # The metric key is the signature name ("chrF2"), not the dict key we passed,
    # and results come back as a positional list aligned with scores["System"].
    metric_key = next(k for k in scores if k != "System")
    res = scores[metric_key]
    order = list(scores["System"])
    ia, ib = order.index(label_a), order.index(label_b)
    return float(res[ia].score), float(res[ib].score), res[ia].p_value


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--all-seeds", action="store_true",
                    help="repeat each comparison seed-for-seed across 42/123/7 "
                         "and report sign consistency. A difference whose SIGN "
                         "flips between seeds is not a result, however small the "
                         "p-value on any single seed.")
    ap.add_argument("--pair", nargs=4, action="append", default=None,
                    metavar=("LABEL_A", "FILE_A", "LABEL_B", "FILE_B"))
    ap.add_argument("--self-test", action="store_true",
                    help="compare a system against itself. NOTE this returns "
                         "delta 0.00 but p = 1/(n_samples+1), NOT p=1.0: "
                         "sacrebleu counts resampled deltas with a strict '>', "
                         "so a zero difference never ties and two identical "
                         "systems are reported as 'significant'. Degenerate edge "
                         "case of the implementation -- treat p-values on "
                         "near-identical outputs (e.g. the +0.10 tagging result) "
                         "with corresponding caution.")
    args = ap.parse_args()

    pairs = args.pair if args.pair else DEFAULT_PAIRS
    if args.all_seeds:
        expanded = []
        for la, fa, lb, fb in pairs:
            for sd in ("seed42", "seed123", "seed7"):
                a2, b2 = fa.replace("seed42", sd), fb.replace("seed42", sd)
                if os.path.isfile(a2) and os.path.isfile(b2):
                    expanded.append((f"{la} [{sd}]", a2, f"{lb} [{sd}]", b2))
        pairs = expanded
    if args.self_test:
        f = f"{R}afri-byt5-base-seed42.txt"
        pairs = [("afri in-domain", f, "afri in-domain (copy)", f)]

    print(f"paired bootstrap, n_samples={args.n_samples}\n")
    print(f"{'comparison':<46} {'chrF A':>7} {'chrF B':>7} {'delta':>7} {'p':>8}")
    print("-" * 80)
    for la, fa, lb, fb in pairs:
        if not (os.path.isfile(fa) and os.path.isfile(fb)):
            print(f"{la + ' vs ' + lb:<46} SKIPPED (missing file)")
            continue
        sa, sb, pv = compare(la, fa, lb, fb, args.n_samples)
        mark = "" if pv is None else ("  *" if pv < 0.05 else "   ns")
        pstr = "-" if pv is None else f"{pv:.4f}"
        print(f"{la + ' vs ' + lb:<46} {sa:>7.2f} {sb:>7.2f} {sa - sb:>+7.2f} {pstr:>8}{mark}")

    print()
    print("  * p < 0.05 (paired bootstrap)   ns = not significant")
    print("  Note: significance under test-set resampling is a different question")
    print("  from stability across seeds; report both.")


if __name__ == "__main__":
    main()
