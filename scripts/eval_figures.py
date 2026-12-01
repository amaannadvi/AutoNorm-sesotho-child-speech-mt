"""
Figures for the evaluation section: contamination x length (A5) and vocabulary
coverage (A6).

Both exist to correct a reading that the headline numbers invite.

A5. The by-length figure shows every fine-tuned system peaking on one- and
two-word utterances, which looks like "models handle child speech well". They do
not: 81% of one-word test utterances appear verbatim in training. Splitting each
bucket into seen and unseen shows the peak is memorisation, and that on NOVEL
one-word utterances performance is the WORST of any length -- the opposite of the
naive reading.

A6. The project explains adult-data failure by vocabulary coverage (the adult
corpus covers 88% of child tokens but only 27% of child types). Plotting chrF
against per-sentence OOV rate tests that directly, and shows it is insufficient:
the adult-trained model is poor even where every source token is in its own
training vocabulary.

Palette: Okabe-Ito blue/vermillion, validated (CVD dE 21.9 protan, normal-vision
31.2, contrast >= 3:1 -- all checks pass).

    python scripts/eval_figures.py --out results/figures
"""
import argparse
import os
import re
import sys
import statistics as stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines
from overlap_analysis import read_predictions
from eval_by_length import word_count, bucket_of, BUCKETS
from eval_analysis import corpus_chrf, R

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

C_A, C_B = "#0072B2", "#D55E00"
INK, MUTED, GRID = "#222222", "#555555", "#DDDDDD"


def _style(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def fig_seen_length(pred, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    train = set(read_lines("data/train.st")) | set(read_lines("data/val.st"))
    trip = read_predictions(pred)
    labels = [b[2] for b in BUCKETS]

    seen_s, unseen_s, seen_n, unseen_n = [], [], [], []
    for b in labels:
        for want_seen, scores, counts in ((True, seen_s, seen_n), (False, unseen_s, unseen_n)):
            sel = [t for t in trip
                   if bucket_of(word_count(t[0])) == b and ((t[0] in train) == want_seen)]
            counts.append(len(sel))
            scores.append(corpus_chrf([t[1] for t in sel], [t[2] for t in sel])
                          if sel else float("nan"))

    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
    ax.bar(x - w / 2, seen_s, w * 0.92, label="seen in training", color=C_A,
           edgecolor="white", linewidth=0.6, zorder=3)
    ax.bar(x + w / 2, unseen_s, w * 0.92, label="novel (unseen)", color=C_B,
           edgecolor="white", linewidth=0.6, zorder=3)

    for i in range(len(labels)):
        if seen_n[i]:
            ax.text(x[i] - w / 2, seen_s[i] + 1.5, f"n={seen_n[i]}",
                    ha="center", fontsize=7.5, color=MUTED)
        if unseen_n[i]:
            ax.text(x[i] + w / 2, unseen_s[i] + 1.5, f"n={unseen_n[i]}",
                    ha="center", fontsize=7.5, color=MUTED)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=INK)
    ax.set_xlabel("source utterance length (words)", color=MUTED)
    ax.set_ylabel("chrF (corpus, within cell)", color=INK)
    ax.set_title("Apparent strength on short utterances is memorisation",
                 color=INK, pad=12)
    ax.set_ylim(0, 105)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    print(f"wrote {out_png}")


def fig_oov(out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sacrebleu.metrics import CHRF

    chrf = CHRF()
    child_vocab = set(w.lower() for l in read_lines("data/train.st") for w in l.split())
    adult_vocab = set(w.lower() for l in read_lines("data/autshumato/train.st") for w in l.split())
    systems = [
        ("child-trained (in-domain)", R + "afri-byt5-base-seed42.txt", child_vocab, C_A),
        ("adult-trained (Autshumato)", R + "afri-byt5-base_ft-autshumato-seed42.txt", adult_vocab, C_B),
    ]
    bands = [(0.0, 0.0, "0%"), (0.001, 0.25, "1-25%"), (0.25, 0.5, "25-50%"), (0.5, 1.01, "50-100%")]

    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=200)
    x = np.arange(len(bands))
    w = 0.38
    for k, (label, path, vocab, colour) in enumerate(systems):
        rows = []
        for src, ref, hyp in read_predictions(path):
            toks = [t.lower() for t in src.split() if re.search(r"\w", t)]
            if toks:
                rows.append((sum(1 for t in toks if t not in vocab) / len(toks),
                             chrf.sentence_score(hyp, [ref]).score))
        vals = []
        for lo, hi, _ in bands:
            sel = ([s for o, s in rows if o == 0.0] if lo == hi == 0.0
                   else [s for o, s in rows if lo <= o < hi and o > 0])
            vals.append(stats.mean(sel) if sel else float("nan"))
        ax.bar(x + (k - 0.5) * w, vals, w * 0.92, label=label, color=colour,
               edgecolor="white", linewidth=0.6, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([b[2] for b in bands], color=INK)
    ax.set_xlabel("share of source tokens absent from the model's training vocabulary",
                  color=MUTED)
    ax.set_ylabel("sentence chrF (mean)", color=INK)
    ax.set_title("Vocabulary coverage does not explain adult-data failure",
                 color=INK, pad=12)
    ax.set_ylim(0, 80)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--pred", default=R + "afri-byt5-base-seed42.txt")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig_seen_length(args.pred, os.path.join(args.out, "seen_by_length.png"))
    fig_oov(os.path.join(args.out, "oov_coverage.png"))


if __name__ == "__main__":
    main()
