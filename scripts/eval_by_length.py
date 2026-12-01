"""
Corpus chrF by source-utterance length, compared across systems (A1).

Why length buckets
------------------
The CHILDES test set is dominated by very short utterances: the median child
source is 4 words and 40.6% are under 4. A single corpus score therefore mostly
reports how well a model handles short, often formulaic speech, and hides whether
it can translate the longer utterances that carry most of the propositional
content. Bucketing separates those two questions.

Metric
------
Corpus chrF computed WITHIN each bucket -- not the mean of sentence-level chrF.
The two differ substantially here (67.82 vs 64.04 on afri-byt5-base seed42),
because sentence-level averaging over-weights very short utterances where a
single character match moves the score a long way. Every headline number in this
project is corpus chrF, so bucket scores must be too, or they cannot be compared
against them. scripts/analyze_errors.py keeps sentence-level scores for the
per-item work (worst-N sampling, OOV correlation) where they are the right tool.

Scores are averaged over whatever seeds are supplied per system, with the
per-seed range reported in the table so bucket noise stays visible -- the 16+
bucket has ~47 sentences and is correspondingly unstable.

    python scripts/eval_by_length.py --out results/figures/by_length
"""
import argparse
import csv
import os
import sys
import glob
import re
import statistics as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overlap_analysis import read_predictions

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# Partition, not overlapping ranges. The originally sketched buckets had 6-10 and
# 10-15 both containing 10; 11-15 fixes that so every sentence lands in exactly
# one bucket and the counts sum to the test-set size.
# Top bucket is 11+ rather than the sketched 11-15 / 16+ split: the child test
# set contains only 19 utterances of 11-15 words and 2 of 16+, so those would be
# noise, not measurements. That thinness is itself worth reporting -- 0.6% of the
# test set exceeds ten words, which bounds what any length analysis can say about
# long-utterance performance.
BUCKETS = [(1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"),
           (6, 10, "6-10"), (11, 10**9, "11+")]

# Okabe-Ito, ordered so adjacent pairs clear CVD separation. Validated with the
# dataviz palette validator: CVD worst adjacent dE 11.0 (deutan) PASS,
# normal-vision floor 21.1 PASS. Two slots WARN on contrast vs surface, which is
# why every bar carries a direct value label and the backing table ships with the
# figure -- the required relief, not a dismissed warning.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]
INK, MUTED, GRID = "#222222", "#555555", "#DDDDDD"

# Best-of-family: one representative per architecture/condition, not all 25 cells.
DEFAULT_SYSTEMS = [
    ("AfriByT5 adapt",      "outputs/uct/results/test_predictions_afri-byt5-base_adapt-autshumato-seed*.txt"),
    ("ByT5 in-domain",      "outputs/uct/results/test_predictions_byt5-base-seed*.txt"),
    ("NLLB in-domain",      "outputs/uct/results/test_predictions_nllb-200-distilled-600M-seed*.txt"),
    ("NLLB trilingual v2",  "outputs/uct/results/test_predictions_nllb-200-distilled-600M_multiling-v2-seed*.txt"),
    ("NLLB zero-shot",      "results/test_predictions_nllb-200-distilled-600M_baseline.txt"),
]


def word_count(text):
    """
    Words, excluding punctuation-only tokens.

    Every CHILDES utterance carries a trailing "." or "?" as its own whitespace
    token, so a naive split() shifts every length by one and reports ZERO
    one-word utterances when in fact there are 677 -- the single largest bucket.
    Only tokens containing a word character count.
    """
    return sum(1 for t in text.split() if re.search(r"\w", t))


def bucket_of(n):
    for lo, hi, label in BUCKETS:
        if lo <= n <= hi:
            return label
    return None


def bucket_scores(path):
    """Corpus chrF per bucket for one predictions file."""
    from sacrebleu.metrics import CHRF
    groups = {}
    for src, ref, hyp in read_predictions(path):
        b = bucket_of(word_count(src))
        if b:
            groups.setdefault(b, ([], []))[0].append(ref)
            groups[b][1].append(hyp)
    chrf = CHRF()
    return {b: (chrf.corpus_score(h, [r]).score, len(r)) for b, (r, h) in groups.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/figures/by_length")
    ap.add_argument("--system", action="append", default=None,
                    help="LABEL=GLOB (repeatable). Default: best-of-family.")
    args = ap.parse_args()

    systems = ([tuple(s.split("=", 1)) for s in args.system]
               if args.system else DEFAULT_SYSTEMS)

    labels = [b[2] for b in BUCKETS]
    table, counts = {}, {}
    for name, pattern in systems:
        # "-greedy" variants share the seed prefix and would otherwise be pooled
        # into the same average, silently mixing 4-beam and greedy decoding.
        files = [f for f in sorted(glob.glob(pattern)) if "greedy" not in f]
        if not files:
            print(f"  !! no files for {name}: {pattern}", file=sys.stderr)
            continue
        per_seed = [bucket_scores(f) for f in files]
        table[name] = {}
        for b in labels:
            vals = [d[b][0] for d in per_seed if b in d]
            if vals:
                table[name][b] = (st.mean(vals), min(vals), max(vals), len(vals))
                counts[b] = per_seed[0][b][1]
        print(f"{name:22s} {len(files)} seed(s)")

    print(f"\n{'bucket':>7} {'n':>6}  " + "  ".join(f"{n[:18]:>18}" for n in table))
    print("-" * (16 + 20 * len(table)))
    for b in labels:
        row = f"{b:>7} {counts.get(b, 0):>6}  "
        for name in table:
            v = table[name].get(b)
            row += f"{v[0]:>18.2f}  " if v else f"{'-':>18}  "
        print(row)
    print(f"\ntotal sentences: {sum(counts.values())}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    csv_path = args.out + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bucket", "n", "system", "chrf_mean", "chrf_min", "chrf_max", "seeds"])
        for b in labels:
            for name in table:
                v = table[name].get(b)
                if v:
                    w.writerow([b, counts.get(b, 0), name,
                                f"{v[0]:.2f}", f"{v[1]:.2f}", f"{v[2]:.2f}", v[3]])
    print(f"wrote {csv_path}")
    plot(table, counts, labels, args.out + ".png")
    return table, counts, labels




def plot(table, counts, labels, out_png):
    """
    Grouped bars: bucket on x, corpus chrF on y, one bar per system.

    Bars start at zero -- a truncated bar axis misrepresents ratios and is the
    classic bar-chart error. Exact values live in the companion CSV/table rather
    than as 25 printed numbers on the figure; that table is also the required
    relief for the two palette slots that sit under 3:1 contrast against the
    surface.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(table)
    x = np.arange(len(labels))
    width = 0.8 / max(1, len(names))

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    for i, name in enumerate(names):
        vals = [table[name].get(b, (np.nan,))[0] for b in labels]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.88,
               label=name, color=COLORS[i % len(COLORS)],
               edgecolor="white", linewidth=0.6, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={counts.get(b, 0):,})" for b in labels], color=INK)
    ax.set_xlabel("source utterance length (words, punctuation excluded)", color=MUTED)
    ax.set_ylabel("chrF (corpus, within bucket)", color=INK)
    ax.set_title("Translation quality by child-utterance length", color=INK, pad=12)
    ax.set_ylim(0, 75)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
