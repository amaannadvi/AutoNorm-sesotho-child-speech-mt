"""
The visual argument that the conventional paired bootstrap is overconfident.

One figure, two panels, sharing a y-axis of the six comparisons.

Left: intervals. Each comparison gets three stacked bars -- the single-seed
paired bootstrap (what the report currently uses), the nested interval on the
3-seed mean, and the predictive interval for a single rerun -- against a rule at
zero. The single-seed bar is the narrowest every time, and for two comparisons
it sits entirely off zero while the interval that includes seed choice straddles
it. That is the whole point in one look: the conventional procedure is not
slightly optimistic, it is answering a narrower question than the one the
sentence around it claims.

Right: where the variance lives. Seed component against test-set component per
comparison, as a stacked share. Seeds carry 65-90% everywhere, which is what
makes the left panel look the way it does and what makes more test data useless
as a remedy.

Reads its numbers from results/significance/*.csv rather than recomputing, so
the figure cannot drift from the tables. Run nested_bootstrap.py and
power_analysis.py first.

Palette and axis treatment match scripts/report_figures.py (Okabe-Ito
blue/vermillion/green; validated there for CVD and contrast).

    python scripts/significance_figure.py
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sig_common as S

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

C_A, C_B, C_C = "#0072B2", "#D55E00", "#009E73"
INK, MUTED, GRID = "#222222", "#555555", "#DDDDDD"

# Short labels: the full ones do not fit a column-width figure.
SHORT = {
    "afri_vs_nllb":       "AfriByT5 - NLLB",
    "child4_vs_nllb":     "child 4-dir - NLLB",
    "adapt4_vs_nllb":     "adult->child - NLLB",
    "adapt_vs_indom":     "adapt - in-domain",
    "afri_vs_byt5":       "AfriByT5 - ByT5",
    "tagged_vs_untagged": "tagged - untagged",
}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, xgrid=False):
    (ax.xaxis if xgrid else ax.yaxis).grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return {r["key"]: r for r in csv.DictReader(f)}


def make_figure(sig_dir, out_png):
    plt = _plt()
    boot = read_csv(os.path.join(sig_dir, "nested_bootstrap.csv"))
    var = read_csv(os.path.join(sig_dir, "variance_components.csv"))

    keys = [k for k, *_ in S.COMPARISONS]
    ys = list(range(len(keys)))[::-1]          # first comparison at the top

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(9.6, 4.4), dpi=200,
        gridspec_kw={"width_ratios": [1.85, 1.0], "wspace": 0.32})

    # ---------------------------------------------------- left: intervals --
    offs = (0.26, 0.0, -0.26)
    specs = (("single_seed42_lo", "single_seed42_hi", C_A,
              "single-seed paired bootstrap (seed 42)"),
             ("nested_mean_lo", "nested_mean_hi", C_B,
              "nested, interval on the 3-seed mean"),
             ("predictive_lo", "predictive_hi", C_C,
              "predictive, one rerun"))

    axL.axvline(0, color=INK, lw=1.4, zorder=3)
    for yi, key in zip(ys, keys):
        r = boot[key]
        for off, (lo_k, hi_k, colour, label) in zip(offs, specs):
            lo, hi = float(r[lo_k]), float(r[hi_k])
            axL.plot([lo, hi], [yi + off] * 2, color=colour, lw=3.4,
                     solid_capstyle="round", zorder=4,
                     label=label if yi == ys[0] else None)
        axL.plot(float(r["delta_mean"]), yi, "o", color=INK, ms=4.5, zorder=5,
                 markeredgecolor="white", markeredgewidth=0.9,
                 label="observed $\\Delta$ (3-seed mean)" if yi == ys[0] else None)

    _style(axL, xgrid=True)
    axL.set_yticks(ys)
    axL.set_yticklabels([SHORT[k] for k in keys], color=INK, fontsize=9)
    axL.set_ylim(-0.65, len(keys) - 0.35)
    axL.set_xlabel("$\\Delta$ chrF, 95% interval", color=MUTED)
    axL.set_title("Resampling the seed as well as the test set",
                  fontsize=11, color=INK, pad=12, loc="left")
    # Legends go BELOW the axes: six rows of bars leave no interior space that
    # is free in every panel, and an overlapping legend hid the bottom row.
    axL.legend(frameon=False, fontsize=8.5, labelcolor=INK, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, -0.17),
               handlelength=1.8, columnspacing=1.4)

    # ------------------------------------------------- right: variance ----
    for yi, key in zip(ys, keys):
        r = var[key]
        share = float(r["seed_share_of_var"]) * 100
        axR.barh(yi, share, height=0.5, color=C_B, zorder=3,
                 label="seed" if yi == ys[0] else None)
        axR.barh(yi, 100 - share, left=share, height=0.5, color=C_A, zorder=3,
                 label="test set" if yi == ys[0] else None)
        axR.annotate(f"{share:.0f}%", (share, yi), xytext=(-6, 0),
                     textcoords="offset points", ha="right", va="center",
                     fontsize=8.5, color="white", zorder=4)

    _style(axR, xgrid=True)
    axR.set_yticks(ys)
    axR.set_yticklabels([])
    axR.set_ylim(-0.65, len(keys) - 0.35)
    axR.set_xlim(0, 100)
    axR.set_xticks([0, 25, 50, 75, 100])
    axR.set_xlabel("share of variance in $\\Delta$ (%)", color=MUTED)
    axR.set_title("Where the uncertainty comes from",
                  fontsize=11, color=INK, pad=12, loc="left")
    axR.legend(frameon=False, fontsize=8.5, labelcolor=INK, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, -0.17),
               handlelength=1.8, columnspacing=1.4)

    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sig-dir", default=S.OUT_DIR)
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--copy-to", default="")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    png = make_figure(args.sig_dir, os.path.join(args.out, "significance_intervals.png"))
    print("wrote", png)

    if args.copy_to:
        import shutil
        dst = os.path.join(args.copy_to, os.path.basename(png))
        shutil.copyfile(png, dst)
        print("copied ->", dst)


if __name__ == "__main__":
    main()
