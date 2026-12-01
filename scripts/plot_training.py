"""
Training plots for any run, by pointing at its output directory.

Auto-discovers the highest-numbered checkpoint's `trainer_state.json` inside a
model output dir and plots the learning curves recorded there. Handles one model
(detail view) or several (comparison view) — the latter is what a progress report
usually wants.

    # one model: quality + loss detail, best epoch annotated
    python scripts/plot_training.py outputs/afri-byt5-base-finetuned

    # compare several runs on shared axes
    python scripts/plot_training.py outputs/byt5-base-finetuned \
                                    outputs/afri-byt5-base-finetuned \
                                    outputs/byt5-base-ft-autshumato --compare

    # explicit labels + output path
    python scripts/plot_training.py outputs/*-finetuned --compare \
        --labels "ByT5 in-domain,AfriByT5 in-domain" --out results/figures/compare.png

Design (per the project's dataviz method): **no dual axis** — quality (chrF/BLEU,
0-100, higher better) and loss (lower better) are different scales and get their
own panels. Colours are Okabe-Ito, which is colourblind-safe by construction; in
compare mode colour identifies the *run*, assigned in fixed order and never
cycled.
"""

import argparse
import glob
import json
import os
import sys

# The Windows console defaults to cp1252, which raises UnicodeEncodeError on any
# label containing an arrow ("adult→child") or a Sesotho diacritic — the same trap
# _common.ps1 works around with PYTHONIOENCODING. Handle it here too so the script
# is safe when run directly from a plain shell, not only via the run kit.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import matplotlib
matplotlib.use("Agg")                        # headless / no display needed
import matplotlib.pyplot as plt

# Okabe-Ito, fixed order. Never cycle: an 8th run means faceting, not a new hue.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
           "#E69F00", "#56B4E9", "#F0E442", "#000000"]
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"


def find_state(path):
    """
    Resolve a user-supplied path to a trainer_state.json.

    Accepts the file itself, a checkpoint dir, or a model output dir (in which
    case the highest-numbered checkpoint wins — same rule train.py resumes by,
    so the plot matches the run that was actually continued).
    """
    if os.path.isfile(path):
        return path
    direct = os.path.join(path, "trainer_state.json")
    if os.path.isfile(direct):
        return direct
    ckpts = glob.glob(os.path.join(path, "checkpoint-*", "trainer_state.json"))
    if not ckpts:
        raise SystemExit(f"No trainer_state.json under {path!r} "
                         f"(looked in the dir itself and checkpoint-*/)")

    def step(p):
        try:
            return int(os.path.basename(os.path.dirname(p)).split("-")[-1])
        except ValueError:
            return -1

    return max(ckpts, key=step)


def load_curves(path):
    """Return (evals, trains) as dicts of parallel lists from a trainer_state."""
    state = json.load(open(path, encoding="utf-8"))
    hist = state.get("log_history", [])
    ev = {"epoch": [], "chrf": [], "bleu": [], "loss": []}
    tr = {"epoch": [], "loss": []}
    for e in hist:
        if "eval_loss" in e:
            ev["epoch"].append(e.get("epoch"))
            ev["chrf"].append(e.get("eval_chrf"))
            ev["bleu"].append(e.get("eval_bleu"))
            ev["loss"].append(e.get("eval_loss"))
        elif "loss" in e:
            tr["epoch"].append(e.get("epoch"))
            tr["loss"].append(e.get("loss"))
    return ev, tr, state


def best_point(ev):
    """Epoch/value of peak chrF — the checkpoint selection criterion."""
    vals = [(v, ep) for ep, v in zip(ev["epoch"], ev["chrf"]) if v is not None]
    if not vals:
        return None, None
    v, ep = max(vals)
    return ep, v


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_single(path, label, out):
    ev, tr, state = load_curves(path)
    if not ev["epoch"]:
        raise SystemExit(f"No evaluation records in {path!r} — nothing to plot.")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    # Panel 1 — quality. Same 0-100 scale, so one panel is honest.
    ax1.plot(ev["epoch"], ev["chrf"], color=PALETTE[0], lw=2, marker="o", ms=5, label="chrF")
    ax1.plot(ev["epoch"], ev["bleu"], color=PALETTE[1], lw=2, marker="s", ms=5, label="BLEU")
    bep, bval = best_point(ev)
    if bep is not None:
        ax1.axvline(bep, color=MUTED, lw=1, ls="--", zorder=0)
        ax1.annotate(f"best chrF {bval:.2f}\nepoch {bep:g}",
                     xy=(bep, bval), xytext=(6, -28), textcoords="offset points",
                     fontsize=9, color=MUTED)
    ax1.set_ylabel("score (0-100, higher better)", color=INK)
    ax1.legend(frameon=False, loc="lower right")
    ax1.set_title(f"{label} — training curves", color=INK)

    # Panel 2 — losses. Own panel: different scale from the quality metrics.
    if tr["epoch"]:
        ax2.plot(tr["epoch"], tr["loss"], color=MUTED, lw=1, alpha=0.6, label="train loss")
    ax2.plot(ev["epoch"], ev["loss"], color=PALETTE[2], lw=2, marker="^", ms=5, label="eval loss")
    ax2.set_ylabel("loss\n(lower better)", color=INK)
    ax2.set_xlabel("epoch", color=INK)
    ax2.legend(frameon=False, loc="upper right")

    for ax in (ax1, ax2):
        style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")
    if bep is not None:
        print(f"  best chrF {bval:.2f} at epoch {bep:g}; "
              f"{len(ev['epoch'])} eval points; final epoch {ev['epoch'][-1]:g}")


def mixed_validation_sets(paths):
    """
    True when the runs being overlaid validated on DIFFERENT corpora.

    train.py validates on whatever DATA_DIR it trained on, so an adult
    (Autshumato) run's curve is adult->adult validation while an in-domain run's
    is CHILDES. Those are different exams: overlaying them without saying so
    invites a false comparison. Detected from the output-dir name, which encodes
    the condition (`-ft-autshumato`).
    """
    adult = [("autshumato" in p.lower()) for p in paths]
    return any(adult) and not all(adult)


def plot_compare(paths, labels, out, caption=None):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    summary = []
    for i, (p, lab) in enumerate(zip(paths, labels)):
        ev, _, _ = load_curves(p)
        if not ev["epoch"]:
            print(f"  (skipping {lab}: no eval records)")
            continue
        c = PALETTE[i % len(PALETTE)]          # fixed order; colour == run identity
        ax1.plot(ev["epoch"], ev["chrf"], color=c, lw=2, marker="o", ms=4, label=lab)
        ax2.plot(ev["epoch"], ev["loss"], color=c, lw=2, marker="^", ms=4, label=lab)
        bep, bval = best_point(ev)
        summary.append((lab, bval, bep))

    ax1.set_ylabel("chrF (higher better)", color=INK)
    ax1.set_title("Validation chrF by run", color=INK)
    ax1.legend(frameon=False, loc="lower right", fontsize=9)
    ax2.set_ylabel("eval loss\n(lower better)", color=INK)
    ax2.set_xlabel("epoch", color=INK)

    for ax in (ax1, ax2):
        style(ax)

    warn = mixed_validation_sets(paths)
    note = caption
    if warn and note is None:
        note = ("Note: validation sets differ — adult (Autshumato) runs validate on adult text,\n"
                "in-domain runs on CHILDES. Curves are not directly comparable; see test scores.")
    if note:
        fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=8.5, color=MUTED)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")
    for lab, bval, bep in summary:
        print(f"  {lab:38s} best chrF {bval:6.2f} @ epoch {bep:g}")
    if warn:
        print("\n  WARNING: mixed validation sets in this figure.")
        print("  Adult (Autshumato) runs validate on ADULT text; in-domain runs on CHILDES.")
        print("  The curves answer 'did each run train well?', NOT 'which is better on child speech'.")
        print("  For that, compare the CHILDES test scores in results/test_predictions_*.txt.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+",
                    help="model output dir(s), checkpoint dir(s), or trainer_state.json")
    ap.add_argument("--compare", action="store_true",
                    help="overlay all paths on shared axes (implied for >1 path)")
    ap.add_argument("--labels", default=None,
                    help="comma-separated legend labels (default: directory names)")
    ap.add_argument("--out", default=None, help="output PNG path")
    ap.add_argument("--caption", default=None,
                    help="footnote under the figure (overrides the auto mixed-validation note)")
    args = ap.parse_args()

    states = [find_state(p) for p in args.paths]
    if args.labels:
        labels = [s.strip() for s in args.labels.split(",")]
        if len(labels) != len(states):
            raise SystemExit(f"{len(labels)} labels for {len(states)} paths")
    else:
        # Name from the model dir, not the checkpoint, so labels read as runs.
        labels = [os.path.basename(os.path.normpath(p.rstrip("/\\"))) for p in args.paths]

    os.makedirs("results/figures", exist_ok=True)
    if len(states) > 1 or args.compare:
        out = args.out or "results/figures/compare_training.png"
        # states are full paths (…/<model-dir>/checkpoint-N/trainer_state.json),
        # so the condition name is still visible for the mixed-validation check.
        plot_compare(states, labels, out, args.caption)
    else:
        out = args.out or f"results/figures/{labels[0]}_training.png"
        plot_single(states[0], labels[0], out)


if __name__ == "__main__":
    main()
