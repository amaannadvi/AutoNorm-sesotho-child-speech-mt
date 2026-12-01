"""
Plot training curves for a fine-tuning run, reproducibly.

The existing results/figures/*.png were produced ad hoc with no committed source
(the "figures with no source script" gap); this script regenerates them from
committed data so a thesis figure can be rebuilt from the repo.

Input is either the per-epoch CSV (epoch,chrF,BLEU,eval_loss) written for the
byt5-base run, or a HuggingFace `trainer_state.json` from a checkpoint (its
log_history is parsed into the same columns).

    python scripts/plot_metrics.py --metrics results/figures/byt5-base_epoch_metrics.csv
    python scripts/plot_metrics.py --state outputs/byt5-base-finetuned/checkpoint-27398/trainer_state.json

Design (per the dataviz method): NO dual axis. chrF and BLEU share one panel
(both 0-100, higher-is-better); eval_loss gets its own panel (different scale,
lower-is-better). Two series get a colourblind-safe Okabe-Ito pair + a legend.
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")                       # headless / no display
import matplotlib.pyplot as plt

# Okabe-Ito: colourblind-safe by construction (no palette validator needed).
C_CHRF = "#0072B2"   # blue
C_BLEU = "#D55E00"   # vermillion
C_LOSS = "#009E73"   # bluish green
INK    = "#222222"
GRID   = "#DDDDDD"


def from_csv(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return (
        [float(r["epoch"]) for r in rows],
        [float(r["chrF"]) for r in rows],
        [float(r["BLEU"]) for r in rows],
        [float(r["eval_loss"]) for r in rows],
    )


def from_state(path):
    """Parse a trainer_state.json log_history into (epoch, chrF, BLEU, loss)."""
    hist = json.load(open(path, encoding="utf-8"))["log_history"]
    ep, chrf, bleu, loss = [], [], [], []
    for e in hist:
        if "eval_loss" in e:                # eval records carry the metrics
            ep.append(e.get("epoch"))
            chrf.append(e.get("eval_chrf"))
            bleu.append(e.get("eval_bleu"))
            loss.append(e.get("eval_loss"))
    return ep, chrf, bleu, loss


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--metrics", help="per-epoch CSV (epoch,chrF,BLEU,eval_loss)")
    src.add_argument("--state", help="HuggingFace trainer_state.json")
    ap.add_argument("--out", default=None, help="output PNG (default: alongside input)")
    ap.add_argument("--title", default=None, help="figure title (default: from filename)")
    args = ap.parse_args()

    if args.metrics:
        epoch, chrf, bleu, loss = from_csv(args.metrics)
        stem = args.metrics
    else:
        epoch, chrf, bleu, loss = from_state(args.state)
        stem = args.state
    title = args.title or os.path.basename(stem).split("_")[0].replace(".json", "")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    # Panel 1: quality (same 0-100 scale) — two series, legend.
    ax1.plot(epoch, chrf, color=C_CHRF, lw=2, marker="o", ms=5, label="chrF")
    ax1.plot(epoch, bleu, color=C_BLEU, lw=2, marker="s", ms=5, label="BLEU")
    ax1.set_ylabel("score (0-100, higher better)", color=INK)
    ax1.legend(frameon=False, loc="lower right")
    ax1.set_title(f"{title} — validation metrics per epoch", color=INK)

    # Panel 2: eval loss (own scale, lower better) — the overfitting signal.
    ax2.plot(epoch, loss, color=C_LOSS, lw=2, marker="^", ms=5, label="eval loss")
    ax2.set_ylabel("eval loss\n(lower better)", color=INK)
    ax2.set_xlabel("epoch", color=INK)

    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.tight_layout()
    out = args.out or os.path.splitext(stem)[0] + "_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
