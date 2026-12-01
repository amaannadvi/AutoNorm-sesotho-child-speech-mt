"""
Evaluation analyses over existing predictions: speaker split, contamination x
length, vocabulary coverage, and degeneracy (A3 scoring, A5, A6, A7).

No re-decoding: every analysis re-scores the SRC/REF/HYP dumps evaluate.py
already wrote, so results are exact rather than approximations and cost nothing
in GPU time.

Metric note: corpus chrF is used wherever a number is compared against a
headline score (speaker split, length x seen). Sentence-level chrF is used only
where a per-item score is required -- the OOV correlation and the degeneracy
checks -- because those need one value per sentence. The two are not
interchangeable; sentence-level averaging runs ~3.8 points higher on this data.

    python scripts/eval_analysis.py --analysis speaker
    python scripts/eval_analysis.py --analysis all
"""
import argparse
import glob
import os
import re
import sys
import statistics as stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines
from overlap_analysis import read_predictions
from eval_by_length import word_count, bucket_of, BUCKETS

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

R = "outputs/uct/results/test_predictions_"
SYSTEMS = [
    ("AfriByT5 adapt",     R + "afri-byt5-base_adapt-autshumato-seed*.txt"),
    ("AfriByT5 in-domain", R + "afri-byt5-base-seed*.txt"),
    ("ByT5 in-domain",     R + "byt5-base-seed*.txt"),
    ("NLLB in-domain",     R + "nllb-200-distilled-600M-seed*.txt"),
    ("NLLB trilingual v2", R + "nllb-200-distilled-600M_multiling-v2-seed*.txt"),
    ("NLLB zero-shot",     "results/test_predictions_nllb-200-distilled-600M_baseline.txt"),
]


def files_for(pattern):
    # "-greedy" variants share the seed prefix; pooling them would silently mix
    # greedy and 4-beam decoding into one average.
    return [f for f in sorted(glob.glob(pattern)) if "greedy" not in f]


def corpus_chrf(refs, hyps):
    from sacrebleu.metrics import CHRF
    return CHRF().corpus_score(hyps, [refs]).score if hyps else float("nan")


def subset_scores(trip, mask):
    """corpus chrF over the subset of items where mask[i] is True."""
    refs = [t[1] for i, t in enumerate(trip) if mask[i]]
    hyps = [t[2] for i, t in enumerate(trip) if mask[i]]
    return corpus_chrf(refs, hyps), len(refs)


def a3_speaker():
    """Child-produced (CHI) against every other speaker in the transcripts."""
    spk = read_lines("data/test.speaker")
    child = [s == "CHI" for s in spk]
    other = [s not in ("CHI", "UNK") for s in spk]
    print("child-produced: {:,d}   other speakers: {:,d}   unmatched: {}\n".format(
        sum(child), sum(other), sum(1 for s in spk if s == "UNK")))
    print("{:<22} {:>7} {:>8} {:>8} {:>12}".format(
        "system", "all", "child", "adult", "child-adult"))
    print("-" * 62)
    for name, pat in SYSTEMS:
        fs = files_for(pat)
        if not fs:
            continue
        alls, cs, os_ = [], [], []
        for f in fs:
            trip = read_predictions(f)
            alls.append(corpus_chrf([t[1] for t in trip], [t[2] for t in trip]))
            cs.append(subset_scores(trip, child)[0])
            os_.append(subset_scores(trip, other)[0])
        print("{:<22} {:>7.2f} {:>8.2f} {:>8.2f} {:>+12.2f}".format(
            name, stats.mean(alls), stats.mean(cs), stats.mean(os_),
            stats.mean(cs) - stats.mean(os_)))


def a5_seen_length():
    """Is contamination inflation uniform, or concentrated in short utterances?"""
    train = set(read_lines("data/train.st")) | set(read_lines("data/val.st"))
    labels = [b[2] for b in BUCKETS]
    for name, pat in [SYSTEMS[1], SYSTEMS[3]]:
        fs = files_for(pat)
        if not fs:
            continue
        trip = read_predictions(fs[0])
        print("\n{} ({})".format(name, os.path.basename(fs[0])))
        print("  {:>7} {:>7} {:>7}   {:>9} {:>7}   {:>7}".format(
            "bucket", "n seen", "chrF", "n unseen", "chrF", "gap"))
        for b in labels:
            cells = {}
            for seen in (True, False):
                m = [bucket_of(word_count(t[0])) == b and ((t[0] in train) == seen)
                     for t in trip]
                cells[seen] = subset_scores(trip, m)
            gap = cells[True][0] - cells[False][0]
            print("  {:>7} {:>7} {:>7.2f}   {:>9} {:>7.2f}   {:>+7.2f}".format(
                b, cells[True][1], cells[True][0],
                cells[False][1], cells[False][0], gap))


def a6_oov():
    """Does the adult-trained deficit concentrate on out-of-vocabulary source?"""
    from sacrebleu.metrics import CHRF
    chrf = CHRF()
    child_vocab = set(w.lower() for l in read_lines("data/train.st") for w in l.split())
    adult_vocab = set(w.lower() for l in read_lines("data/autshumato/train.st") for w in l.split())
    pairs = [
        ("child-trained (in-domain)", R + "afri-byt5-base-seed42.txt", child_vocab),
        ("adult-trained (ft-autshumato)", R + "afri-byt5-base_ft-autshumato-seed42.txt", adult_vocab),
    ]
    bands = [(0.0, 0.0, "0% OOV"), (0.001, 0.25, "1-25%"),
             (0.25, 0.5, "25-50%"), (0.5, 1.01, "50-100%")]
    for label, path, vocab in pairs:
        if not os.path.isfile(path):
            print("  !! missing " + path)
            continue
        rows = []
        for src, ref, hyp in read_predictions(path):
            toks = [t.lower() for t in src.split() if re.search(r"\w", t)]
            if not toks:
                continue
            oov = sum(1 for t in toks if t not in vocab) / len(toks)
            rows.append((oov, chrf.sentence_score(hyp, [ref]).score))
        print("\n{}  (training vocab {:,d} types)".format(label, len(vocab)))
        print("  {:>10} {:>6} {:>10}".format("OOV band", "n", "sent chrF"))
        for lo, hi, lab in bands:
            if lo == hi == 0.0:
                sel = [s for o, s in rows if o == 0.0]
            else:
                sel = [s for o, s in rows if lo <= o < hi and o > 0]
            if sel:
                print("  {:>10} {:>6} {:>10.2f}".format(lab, len(sel), stats.mean(sel)))


def a7_degenerate():
    """Copy rate, empties and length ratio -- what the collapsed systems do."""
    checks = SYSTEMS + [
        ("AfriByT5 adult-only", R + "afri-byt5-base_ft-autshumato-seed*.txt"),
        ("AfriByT5 0/100 mix",  R + "afri-byt5-base_mix-c0a100-seed*.txt"),
    ]
    print("{:<22} {:>7} {:>7} {:>12}".format("system", "copy%", "empty%", "hyp/ref len"))
    print("-" * 52)
    for name, pat in checks:
        fs = files_for(pat)
        if not fs:
            continue
        trip = read_predictions(fs[0])
        copy = sum(1 for s, r, h in trip if h.strip() and h.strip() == s.strip())
        empty = sum(1 for s, r, h in trip if not h.strip())
        ratio = stats.mean([len(h.split()) / max(1, len(r.split())) for s, r, h in trip])
        n = len(trip)
        print("{:<22} {:>7.2f} {:>7.2f} {:>12.2f}".format(
            name, copy / n * 100, empty / n * 100, ratio))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", required=True,
                    choices=["speaker", "seen-length", "oov", "degenerate", "all"])
    args = ap.parse_args()
    todo = (["speaker", "seen-length", "oov", "degenerate"]
            if args.analysis == "all" else [args.analysis])
    fns = {"speaker": a3_speaker, "seen-length": a5_seen_length,
           "oov": a6_oov, "degenerate": a7_degenerate}
    for a in todo:
        print("\n" + "=" * 62 + "\n" + a + "\n" + "=" * 62)
        fns[a]()


if __name__ == "__main__":
    main()
