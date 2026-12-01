"""
Figures for the Data and Results sections.

The Results section carried its whole argument in four consecutive tables. These
four figures take over the parts of that argument that are about *shape* rather
than about exact values, so the prose can stop describing shapes in words.

F1. Mixture sweep. The central experiment, previously a five-row table. Plotted,
    three things become visible at once: the curve falls monotonically with no
    interior optimum, the two architectures track each other to within 0.36 chrF
    at every ratio (so this is a property of the data, not of a model), and the
    decline is gentle until it collapses between 25/75 and 0/100. That last point
    is invisible in a table without computing differences.

F2. Effect sizes against seed noise. Every route from adult data to a trained
    model, as a delta from that model's own child-only baseline, against a band
    showing +/-1 seed standard deviation. The paper's answer in one figure: the
    best case sits inside the band.

F3. Ranking stability. Per-seed deltas for each system comparison, with a rule at
    zero. Four of six comparisons straddle it. Replaces reading signs and
    asterisks out of a table.

F4. Source length distributions. Child speech against caregiver speech against
    the two adult corpora, which is the premise of the whole word-budget design:
    the corpora differ in length by a factor of six, so an utterance-proportioned
    mixture is not proportioned by content.

Values are hard-coded from the verified results table rather than recomputed,
because every one of them is already reported in the paper and the two must not
be able to drift apart. Source of truth: report.tex Tables 2-7. F4 is computed
from the corpora directly.

Palette: Okabe-Ito blue/vermillion/green, matching scripts/eval_figures.py.
Validated there: CVD dE 21.9 protan, normal-vision 31.2, contrast >= 3:1.

    python scripts/report_figures.py --out results/figures
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

C_A, C_B, C_C = "#0072B2", "#D55E00", "#009E73"
INK, MUTED, GRID = "#222222", "#555555", "#DDDDDD"


def _style(ax, xgrid=False):
    (ax.xaxis if xgrid else ax.yaxis).grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------- F1: sweep
RATIOS = ["100/0", "75/25", "50/50", "25/75", "0/100"]
SWEEP_AFRI = [63.56, 61.99, 60.44, 57.37, 22.56]
SWEEP_BYT5 = [63.41, 61.74, 60.08, 57.07, 22.78]


def fig_sweep(out_png):
    plt = _plt()
    x = list(range(len(RATIOS)))
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=200)
    _style(ax)

    ax.plot(x, SWEEP_AFRI, "-o", color=C_A, lw=2, ms=7, zorder=3,
            markeredgecolor="white", markeredgewidth=1.2, label="AfriByT5")
    ax.plot(x, SWEEP_BYT5, "-s", color=C_B, lw=2, ms=6.5, zorder=3,
            markeredgecolor="white", markeredgewidth=1.2, label="ByT5")

    # Label AfriByT5 values; ByT5 tracks within 0.36 so labelling both is noise.
    # The last point is labelled below-left: above-centre collides with the
    # cliff annotation and right runs off the axis.
    for xi, v in zip(x, SWEEP_AFRI):
        off, ha = ((0, 11), "center") if xi < 4 else ((-8, -16), "right")
        ax.annotate("%.2f" % v, (xi, v), textcoords="offset points",
                    xytext=off, ha=ha, fontsize=8.5, color=INK)

    # A quarter of the child corpus already reaches 90% of the best score, which
    # is the practical reading of the curve and is invisible without a reference.
    ninety = SWEEP_AFRI[0] * 0.90
    ax.axhline(ninety, color=MUTED, lw=1, ls=":", zorder=2)
    ax.annotate("90% of the best score", xy=(0.06, ninety + 0.9),
                fontsize=8.5, color=MUTED)

    # The cliff is the point of the figure, so name it.
    ax.annotate("", xy=(4, SWEEP_AFRI[4] + 1.2), xytext=(4, SWEEP_AFRI[3] - 1.2),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.1))
    ax.annotate("$-34.81$\nthe step to\nno child data", xy=(3.88, 41),
                ha="right", va="center", fontsize=8.5, color=MUTED)

    ax.set_xticks(x)
    ax.set_xticklabels(RATIOS, color=INK)
    ax.set_xlabel("training composition, child:adult by words", color=MUTED)
    ax.set_ylabel("chrF (corpus)", color=INK)
    ax.set_ylim(18, 70)
    ax.set_title("Substituting adult text for child text costs quality at every ratio",
                 color=INK, pad=12, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


# ------------------------------------------------- F2: effect vs seed noise
# (label, delta from that model's child-only baseline, seed sd of the condition)
ROUTES = [
    ("Initialise (adapt), AfriByT5",   +0.31, 0.69),
    ("Augment length-filtered, ByT5",  +0.04, 0.73),
    ("Initialise (adapt), ByT5",       -0.04, 0.33),
    ("Augment length-filtered, AfriByT5", -0.09, 0.16),
    ("Substitute 75/25 + tag, AfriByT5", -1.47, 0.22),
    ("Substitute 75/25, AfriByT5",     -1.57, 0.33),
    ("Substitute 75/25, ByT5",         -1.67, 0.29),
]
BASELINE_SD = 0.55   # AfriByT5 child-only, the reference the deltas are against


def fig_effects(out_png):
    plt = _plt()
    labels = [r[0] for r in ROUTES]
    deltas = [r[1] for r in ROUTES]
    sds = [r[2] for r in ROUTES]
    y = list(range(len(ROUTES)))[::-1]

    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=200)
    _style(ax, xgrid=True)

    ax.axvspan(-BASELINE_SD, BASELINE_SD, color=C_A, alpha=0.10, zorder=1)
    ax.axvline(0, color=MUTED, lw=1.2, zorder=2)

    seen = set()
    for yi, d, sd in zip(y, deltas, sds):
        # Indistinguishable = the interval reaches the baseline's noise band.
        indistinct = (d + sd) >= -BASELINE_SD
        colour = C_A if indistinct else C_B
        lbl = ("indistinguishable from child-only" if indistinct
               else "clearly worse than child-only")
        ax.errorbar(d, yi, xerr=sd, fmt="o", color=colour, ms=7.5, lw=1.6,
                    capsize=3, zorder=4, markeredgecolor="white",
                    markeredgewidth=1.1, ecolor=colour, alpha=0.95,
                    label=None if lbl in seen else lbl)
        seen.add(lbl)
        ax.annotate("%+.2f" % d, (d, yi), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=8.5, color=INK)

    ax.annotate("$\\pm$1 sd of the child-only baseline", xy=(-0.62, -0.75),
                ha="right", va="top", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=INK, fontsize=9)
    ax.set_ylim(-1.6, len(ROUTES) - 0.15)
    ax.set_xlim(-2.6, 1.6)
    ax.set_xlabel("chrF relative to the same model trained on child data alone", color=MUTED)
    ax.set_title("No route from adult data clears the noise floor",
                 color=INK, pad=12, loc="left")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


# ------------------------------------------------------- F3: seed stability
# (comparison, [delta per seed 42/123/7], [significant at p<0.05 per seed])
# Verdicts are taken from tab:sig verbatim rather than recomputed, so the
# figure cannot disagree with the table. "mixed" is a comparison that crosses
# zero on one non-significant seed only; "flips" reverses on a significant one.
COMPARISONS = [
    ("AfriByT5 $-$ NLLB-200",        [+1.76, +1.69, +0.40], [1, 1, 0], "stable"),
    ("child 4-dir $-$ NLLB-200",     [-0.82, +0.14, -0.77], [1, 0, 1], "mixed"),
    ("AfriByT5 $-$ ByT5",            [+0.21, +0.74, -0.48], [0, 1, 0], "flips"),
    ("tagged $-$ untagged",          [+0.07, -0.38, +0.61], [0, 0, 1], "flips"),
    ("adult$\\rightarrow$child $-$ NLLB-200", [+0.88, +1.41, -0.80], [1, 1, 1], "flips"),
    ("adapt $-$ in-domain",          [-0.78, +0.93, +0.76], [1, 1, 1], "flips"),
]


def fig_stability(out_png):
    plt = _plt()
    y = list(range(len(COMPARISONS)))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.1), dpi=200)
    _style(ax, xgrid=True)

    ax.axvline(0, color=INK, lw=1.4, zorder=2)

    for yi, (label, ds, sig, verdict) in zip(y, COMPARISONS):
        ax.plot([min(ds), max(ds)], [yi, yi], color=GRID, lw=2.5, zorder=2)
        for d, s in zip(ds, sig):
            colour = C_A if d > 0 else C_B
            ax.plot(d, yi, "o", ms=8, zorder=4, markeredgewidth=1.6,
                    markerfacecolor=colour if s else "white",
                    markeredgecolor=colour)
        weight = "bold" if verdict == "stable" else "normal"
        ax.annotate(verdict, xy=(max(ds) + 0.12, yi), va="center",
                    fontsize=8.5, color=INK if verdict == "stable" else MUTED,
                    fontweight=weight)

    # Two encodings are in play -- fill for significance, hue for direction --
    # so both need a key. Hue is redundant with position (left/right of zero),
    # which is deliberate: a row carrying both hues has flipped, and that is the
    # whole point of the figure.
    from matplotlib.lines import Line2D

    def _key(colour, filled, label):
        return Line2D([], [], marker="o", ls="none", ms=7.5, markeredgewidth=1.6,
                      markerfacecolor=colour if filled else "white",
                      markeredgecolor=colour, label=label)

    ax.legend(handles=[_key(C_A, True, "favours the first system, $p<0.05$"),
                       _key(C_A, False, "favours the first, not significant"),
                       _key(C_B, True, "favours the second system, $p<0.05$"),
                       _key(C_B, False, "favours the second, not significant")],
              frameon=False, fontsize=8, ncol=2, labelcolor=INK,
              loc="upper center", bbox_to_anchor=(0.5, -0.16),
              handletextpad=0.4, columnspacing=1.4)

    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in COMPARISONS], color=INK, fontsize=9)
    ax.set_xlim(-1.5, 2.6)
    ax.set_ylim(-0.7, len(COMPARISONS) - 0.3)
    ax.set_xlabel("chrF difference, one point per seed", color=MUTED)
    ax.set_title("Most system rankings do not survive a change of seed",
                 color=INK, pad=12, loc="left")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


# ------------------------------------------------------ F4: length profiles
def _words(line):
    return len([t for t in line.split() if re.search(r"\w", t)])


def _load(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return [l.strip() for l in f if l.strip()]


def fig_lengths(root, out_png):
    plt = _plt()

    test = _load(os.path.join(root, "data", "test.st"))
    spk = _load(os.path.join(root, "data", "test.speaker"))
    child = [_words(s) for s, k in zip(test, spk) if k == "CHI"]
    careg = [_words(s) for s, k in zip(test, spk) if k != "CHI"]
    adult_st = [_words(s) for s in _load(os.path.join(root, "data", "autshumato", "train.st"))]
    adult_af = [_words(s) for s in _load(os.path.join(root, "data", "autshumato_af", "train.af"))]

    series = [
        ("CHILDES, child-produced", child, C_A, "-"),
        ("CHILDES, caregiver", careg, C_A, "--"),
        ("Autshumato en\u2013af", adult_af, C_C, "-"),
        ("Autshumato en\u2013st", adult_st, C_B, "-"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    _style(ax)

    cap = 40
    for label, vals, colour, ls in series:
        counts = [0] * (cap + 1)
        for v in vals:
            counts[min(v, cap)] += 1
        total = float(len(vals))
        share = [100.0 * c / total for c in counts]
        med = sorted(vals)[len(vals) // 2]
        ax.plot(range(cap + 1), share, ls, color=colour, lw=2, zorder=3,
                label="%s (median %d)" % (label, med))

    ax.set_xlim(0, cap)
    ax.set_xlabel("source length in words, excluding punctuation "
                  "(final bin is 40+)", color=MUTED)
    ax.set_ylabel("% of corpus", color=INK)
    ax.set_title("Child speech and adult text occupy different length ranges,\n"
                 "so a mixture balanced by utterance is not balanced by content",
                 color=INK, pad=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("  child median %d, caregiver median %d, en-st median %d, en-af median %d" % (
        sorted(child)[len(child) // 2], sorted(careg)[len(careg) // 2],
        sorted(adult_st)[len(adult_st) // 2], sorted(adult_af)[len(adult_af) // 2]))
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--root", default=".")
    ap.add_argument("--copy-to", default="")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    made = [
        fig_sweep(os.path.join(args.out, "mixture_sweep.png")),
        fig_effects(os.path.join(args.out, "adult_effects.png")),
        fig_stability(os.path.join(args.out, "seed_stability.png")),
        fig_lengths(args.root, os.path.join(args.out, "length_profiles.png")),
    ]
    for p in made:
        print("wrote", p)

    if args.copy_to:
        import shutil
        for p in made:
            dst = os.path.join(args.copy_to, os.path.basename(p))
            shutil.copyfile(p, dst)
            print("copied ->", dst)


if __name__ == "__main__":
    main()
