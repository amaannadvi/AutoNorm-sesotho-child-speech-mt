"""
Seven automatic metrics for every run the paper reports.

Why this exists
---------------
The paper reports chrF throughout, because character n-grams suit an
agglutinative, disjunctively-written language and because a single primary
metric keeps the argument readable. That is a defensible choice but an
unfalsifiable one if no other metric is ever shown: a reader cannot tell whether
a ranking is a property of the systems or of chrF. This script computes the
metric set used by comparable work on South African languages -- BLEU
(Papineni et al. 2002), chrF (Popovic 2015), chrF++ (Popovic 2017), NIST
(Doddington 2002), METEOR (Lavie & Agarwal 2007), ROUGE (Lin 2004) and CIDEr
(Vedantam et al. 2015) -- over all 24 reported conditions, so the appendix can
show the full grid and the body can say whether the conclusions move.

Corpus-level or sentence-level
------------------------------
BLEU, chrF, chrF++, NIST and CIDEr are corpus statistics and are computed as
such. METEOR and ROUGE have no corpus-level definition in their reference
implementations, so they are computed per sentence and averaged, which is what
the literature reporting them does. The distinction matters here more than
usual: `overlap_analysis` documents that averaging sentence-level chrF runs
~3.8 points above corpus chrF on this data, because short utterances dominate
the average. METEOR and ROUGE therefore sit on a different footing from the
other five and should not be compared across metric families.

Tokenisation
------------
NIST and METEOR take pre-tokenised input and are given whitespace tokens of the
raw (mixed-case) strings, matching how sacrebleu's `13a` treats this data at the
word level. ROUGE applies its own lowercasing and stemming, and CIDEr its own
whitespace split; both are left at their defaults so the numbers stay comparable
with published ones rather than with each other.

The multi-line hypothesis problem, fixed
----------------------------------------
`overlap_analysis.read_predictions` stops a hypothesis at its first newline. One
file needs more: zero-shot ByT5 degenerates and emits literal newlines, leaving
2,526 continuation lines that the simple parser drops, which is why the project
has been carrying a note that its true chrF is 4.96 from the header rather than
the 4.85 a re-parse gives. `read_predictions_multiline` below accumulates
continuation lines until the next record and reproduces 4.96 exactly, along with
2.53 and 28.09 for the other two zero-shot files. Every fine-tuned file is
unaffected -- they contain no continuation lines at all -- so this changes no
previously reported number; it only makes the zero-shot row computable.

    python scripts/metrics_table.py
    python scripts/metrics_table.py --limit 200      # quick smoke run
"""
import argparse
import csv
import os
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

UCT = os.path.join("outputs", "uct", "results")
LOCAL = "results"
PREFIX = "test_predictions_"
SEEDS = (42, 123, 7)
OUT_DIR = os.path.join("results", "significance")

# (group, label, stem, seeds, directory).  stem carries {seed} where seeded.
RUNS = [
    ("Zero-shot (no fine-tuning)",
     [("AfriByT5",  "afri-byt5-base_baseline", None, LOCAL),
      ("ByT5",      "byt5-base_baseline", None, LOCAL),
      ("NLLB-200",  "nllb-200-distilled-600M_baseline", None, LOCAL)]),
    ("Child-only (in-domain)",
     [("AfriByT5",  "afri-byt5-base-seed{seed}", SEEDS, UCT),
      ("ByT5",      "byt5-base-seed{seed}", SEEDS, UCT),
      ("NLLB-200",  "nllb-200-distilled-600M-seed{seed}", SEEDS, UCT)]),
    ("Adult-only (full Autshumato)",
     [("AfriByT5",  "afri-byt5-base_ft-autshumato-seed{seed}", SEEDS, UCT),
      ("ByT5",      "byt5-base_ft-autshumato-seed{seed}", SEEDS, UCT)]),
    ("Sequential adaptation (adult$\\rightarrow$child)",
     [("AfriByT5",  "afri-byt5-base_adapt-autshumato-seed{seed}", SEEDS, UCT),
      ("ByT5",      "byt5-base_adapt-autshumato-seed{seed}", SEEDS, UCT)]),
    ("Augmented (length-filtered adult)",
     [("AfriByT5",  "afri-byt5-base_mixed-short-seed{seed}", SEEDS, UCT),
      ("ByT5",      "byt5-base_mixed-short-seed{seed}", SEEDS, UCT)]),
    ("Fixed-budget mixture, child:adult by words",
     [("AfriByT5 75/25", "afri-byt5-base_mix-c75a25-seed{seed}", SEEDS, UCT),
      ("AfriByT5 50/50", "afri-byt5-base_mix-c50a50-seed{seed}", SEEDS, UCT),
      ("AfriByT5 25/75", "afri-byt5-base_mix-c25a75-seed{seed}", SEEDS, UCT),
      ("AfriByT5 0/100", "afri-byt5-base_mix-c0a100-seed{seed}", SEEDS, UCT),
      ("ByT5 75/25",     "byt5-base_mix-c75a25-seed{seed}", SEEDS, UCT),
      ("ByT5 50/50",     "byt5-base_mix-c50a50-seed{seed}", SEEDS, UCT),
      ("ByT5 25/75",     "byt5-base_mix-c25a75-seed{seed}", SEEDS, UCT),
      ("ByT5 0/100",     "byt5-base_mix-c0a100-seed{seed}", SEEDS, UCT)]),
    ("Domain-tagged mixture",
     [("AfriByT5 75/25 tagged", "afri-byt5-base_domtag-c75a25-seed{seed}", SEEDS, UCT)]),
    ("Multi-direction NLLB-200 (af$\\leftrightarrow$en$\\leftrightarrow$st)",
     [("Adult 4-dir (stage 1)", "nllb-200-distilled-600M_multiling-general-seed42", None, UCT),
      ("Child 4-dir (control)", "nllb-200-distilled-600M_multiling-v1-seed{seed}", SEEDS, UCT),
      ("Adult$\\rightarrow$child 4-dir", "nllb-200-distilled-600M_multiling-v2-seed{seed}", SEEDS, UCT)]),
]

METRICS = ["chrf2", "chrf", "bleu", "nist", "meteor", "rouge", "cider"]


# ------------------------------------------------------------------ io ----
def read_predictions_multiline(path):
    """
    Parse a results file into (src, ref, hyp) triples, joining hypothesis
    continuation lines.

    A hypothesis runs from its `HYP: ` line up to the next `SRC: ` line; any
    non-blank line in between is a continuation and is joined with a single
    space. Blank lines are the record separator and are dropped. See the module
    docstring for why this matters for exactly one file.
    """
    out = []
    src = ref = None
    hyp = None

    def flush():
        nonlocal src, ref, hyp
        if src is not None and ref is not None and hyp is not None:
            out.append((src, ref, " ".join(hyp).strip()))
        src = ref = hyp = None

    with open(path, encoding="utf-8") as f:
        for line in f:
            l = line.rstrip("\n")
            if l.startswith("#"):
                continue
            if l.startswith("SRC: "):
                flush()
                src = l[5:].strip()
            elif l.startswith("REF: "):
                ref = l[5:].strip()
            elif l.startswith("HYP: "):
                hyp = [l[5:].strip()]
            elif hyp is not None and l.strip():
                hyp.append(l.strip())
    flush()
    return out


def header_chrf(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                return None
            if line.startswith("# chrF="):
                return float(line.split("=", 1)[1].split()[0])
    return None


# ------------------------------------------------------------- metrics ----
class Scorer:
    def __init__(self):
        from sacrebleu.metrics import BLEU, CHRF
        from rouge_score import rouge_scorer

        self.bleu = BLEU()
        self.chrf = CHRF()
        self.chrf2 = CHRF(word_order=2)          # chrF++
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def __call__(self, refs, hyps):
        from nltk.translate.meteor_score import meteor_score
        from nltk.translate.nist_score import corpus_nist
        from pycocoevalcap.cider.cider import Cider

        out = {
            "bleu":  self.bleu.corpus_score(hyps, [refs]).score,
            "chrf":  self.chrf.corpus_score(hyps, [refs]).score,
            "chrf2": self.chrf2.corpus_score(hyps, [refs]).score,
        }

        rt = [r.split() for r in refs]
        ht = [h.split() for h in hyps]

        # NIST divides by information-weighted counts and raises when a system
        # shares no n-grams with the references at some order -- which the
        # degenerate zero-shot systems genuinely do. Report it as missing rather
        # than as zero, since 0.0 is a real NIST value.
        try:
            out["nist"] = corpus_nist([[r] for r in rt], ht, n=5)
        except (ZeroDivisionError, ValueError):
            out["nist"] = None

        out["meteor"] = 100.0 * sum(
            meteor_score([r], h) for r, h in zip(rt, ht)) / len(ht)
        out["rouge"] = 100.0 * sum(
            self.rouge.score(r, h)["rougeL"].fmeasure
            for r, h in zip(refs, hyps)) / len(hyps)

        gts = {i: [r] for i, r in enumerate(refs)}
        res = {i: [h] for i, h in enumerate(hyps)}
        out["cider"] = float(Cider().compute_score(gts, res)[0])
        return out


# --------------------------------------------------------------- latex ----
# Column order follows the convention these metrics are usually tabulated in
# (character-level first, then word-level, then the caption-derived three), so
# the table reads left to right from most to least appropriate for an
# agglutinative target.
LATEX_COLS = [("chrf2", "chrF++", 2), ("chrf", "chrF", 2), ("bleu", "BLEU", 2),
              ("nist", "NIST", 2), ("meteor", "MET", 2), ("rouge", "ROU", 2),
              ("cider", "CID", 2)]


def write_latex(rows, path):
    """
    Emit the appendix table. The report \\input{}s this file, so the numbers in
    the paper cannot drift from the numbers in the CSV.

    Best value per column is bolded within the fine-tuned conditions only:
    including the zero-shot rows would bold nothing interesting, and including
    the adult-only and 0/100 rows would let a collapsed system win a column it
    has no business winning.
    """
    skip = ("Zero-shot", "Adult-only")
    pool = [r for r in rows
            if not r["group"].startswith(skip)
            and not r["system"].endswith("0/100")
            and not r["system"].startswith("Adult 4-dir")]
    best = {}
    for key, _, _ in LATEX_COLS:
        vals = [r[key] for r in pool if r[key] != ""]
        best[key] = max(vals) if vals else None

    out = []
    add = out.append
    add(r"\begin{table*}[t]")
    add(r"\caption{Every reported condition under seven automatic metrics. "
        r"chrF++, chrF, BLEU, NIST and CIDEr are corpus-level; METEOR and ROUGE "
        r"have no corpus-level definition and are sentence means, so they are "
        r"not comparable in scale with the other five. Three-seed means except "
        r"the zero-shot rows and the adult 4-direction stage, which are single "
        r"runs. Bold marks the best value per column among the fine-tuned "
        r"conditions. Means are taken over unrounded per-seed scores, so a value "
        r"may differ by 0.01 from a table in the body that averaged rounded "
        r"ones.}")
    add(r"\label{tab:allmetrics}")
    add(r"\small")
    add(r"\begin{tabular}{@{}l" + "r" * len(LATEX_COLS) + r"@{}}")
    add(r"\toprule")
    add(r"\textbf{Condition} & " +
        " & ".join(rf"\textbf{{{h}}}" for _, h, _ in LATEX_COLS) + r" \\")

    last = None
    for r in rows:
        if r["group"] != last:
            add(r"\midrule")
            add(rf"\multicolumn{{{len(LATEX_COLS) + 1}}}{{@{{}}l@{{}}}}"
                rf"{{\emph{{{r['group']}}}}} \\")
            last = r["group"]
        cells = []
        for key, _, dp in LATEX_COLS:
            v = r[key]
            if v == "":
                cells.append("---")
                continue
            txt = f"{v:.{dp}f}"
            if best[key] is not None and abs(v - best[key]) < 1e-9:
                txt = rf"\textbf{{{txt}}}"
            cells.append(txt)
        add(rf"\quad {r['system']} & " + " & ".join(cells) + r" \\")

    add(r"\bottomrule")
    add(r"\end{tabular}")
    add(r"\end{table*}")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {path}", file=sys.stderr)


# ---------------------------------------------------------------- main ----
def path_for(stem, seed, directory):
    name = stem.format(seed=seed) if seed is not None else stem
    return os.path.join(directory, PREFIX + name + ".txt")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N sentences (smoke test)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--latex", default=os.path.join("results", "metrics_table.tex"),
                    help="write the appendix table here; the report \\input{}s it, "
                         "so regenerating this file updates the paper")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scorer = Scorer()
    rows = []
    mismatches = []

    for group, entries in RUNS:
        for label, stem, seeds, directory in entries:
            per_seed = []
            for seed in (seeds if seeds else [None]):
                p = path_for(stem, seed, directory)
                if not os.path.isfile(p):
                    sys.exit(f"missing prediction file: {p}")
                trip = read_predictions_multiline(p)
                if args.limit:
                    trip = trip[:args.limit]
                refs = [t[1] for t in trip]
                hyps = [t[2] for t in trip]
                m = scorer(refs, hyps)
                if not args.limit:
                    want = header_chrf(p)
                    if want is not None and abs(m["chrf"] - want) > 0.005:
                        mismatches.append((os.path.basename(p), m["chrf"], want))
                per_seed.append(m)
                print(f"  {os.path.basename(p)}", file=sys.stderr)

            avg = {}
            for k in METRICS:
                vals = [d[k] for d in per_seed if d[k] is not None]
                avg[k] = sum(vals) / len(vals) if vals else None
            rows.append({
                "group": group, "system": label,
                "seeds": len(per_seed),
                **{k: (round(avg[k], 4) if avg[k] is not None else "") for k in METRICS},
            })

    if mismatches:
        for name, got, want in mismatches:
            print(f"  MISMATCH {name}: recomputed {got:.2f} vs header {want}",
                  file=sys.stderr)
        sys.exit("recomputed chrF disagrees with a decode-time header; stop.")

    csv_path = os.path.join(args.out_dir, "metrics_all_runs.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}", file=sys.stderr)

    if args.latex:
        write_latex(rows, args.latex)

    hdr = f"{'system':<30}{'chrF++':>8}{'chrF':>8}{'BLEU':>8}{'NIST':>7}{'MET':>7}{'ROU':>7}{'CID':>7}"
    print(f"\n{hdr}\n" + "-" * len(hdr))
    last = None
    for r in rows:
        if r["group"] != last:
            print(f"\n{r['group']}")
            last = r["group"]
        def f(k, w, p=2):
            v = r[k]
            return f"{'--':>{w}}" if v == "" else f"{v:>{w}.{p}f}"
        print(f"  {r['system']:<28}{f('chrf2',8)}{f('chrf',8)}{f('bleu',8)}"
              f"{f('nist',7,3)}{f('meteor',7)}{f('rouge',7)}{f('cider',7,3)}")
    print("\n  chrF++/chrF/BLEU/NIST/CIDEr corpus-level; MET/ROU sentence means.")


if __name__ == "__main__":
    main()
