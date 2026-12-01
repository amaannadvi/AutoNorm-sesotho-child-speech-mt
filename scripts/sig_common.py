"""
Shared plumbing for the limited-seed significance analyses.

Why this module exists
----------------------
Five analyses (power_analysis.py, nested_bootstrap.py, aso.py) all need the same
three things, and getting any of them subtly different between scripts would make
the numbers disagree for reasons that have nothing to do with the statistics:

    1. the same six comparisons, with the same pairing convention
    2. corpus chrF recomputed from the prediction files, not read from headers
    3. per-sentence chrF sufficient statistics, so that a resample is a matrix
       sum rather than 3,478 re-scorings

On (2): the file headers already carry chrF, and re-reading them would be faster.
We recompute anyway and assert agreement, because the headers are the artefact
under test -- `overlap_analysis.read_predictions` is known to truncate multi-line
hypotheses (only the ByT5 zero-shot file is affected, and it is not used here),
so a silent parse failure elsewhere must not pass unnoticed. `check_headers()`
does that comparison explicitly.

On (3): chrF is a corpus statistic, not a mean of sentence scores, so it cannot
be bootstrapped by resampling sentence-level chrF values. sacrebleu exposes the
per-segment match/total counts that the corpus score is computed from
(`_extract_corpus_statistics`, 18 integers per segment for chrF2 at char order 6);
summing those over a resampled index set and calling `_compute_score_from_stats`
gives exactly the corpus chrF of that resample. That is what sacrebleu's own
PairedTest does internally, and it is what makes 1,000 replicates cost seconds
instead of hours.

The pairing convention
----------------------
Every system was run with the same three seeds (42, 123, 7), and the report's
Table `tab:sig` compares them seed-for-seed. Seed pairing is only *statistically*
meaningful when the seed controls a nuisance factor the two systems share --
data order, batch composition. That holds within a model family (adapt vs
in-domain, tagged vs untagged, NLLB variants vs NLLB in-domain) and across the
two ByT5 variants, which share a training pipeline. It does not hold for
AfriByT5 vs NLLB-200, where the architectures, tokenisers and training code
differ and "seed 42" names two unrelated initialisations.

We keep the paired analysis as primary throughout, because that is what the
published table and earlier report, but every comparison also carries an unpaired
standard deviation so the reader can see when pairing helped and when it did
not. For AfriByT5 - NLLB it does not: paired sd 0.77 against unpaired 0.62,
i.e. pairing by seed number there is worse than ignoring it.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overlap_analysis import read_predictions

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


RESULTS_DIR = os.path.join("outputs", "uct", "results")
PREFIX = "test_predictions_"
SEEDS = (42, 123, 7)
OUT_DIR = os.path.join("results", "significance")


# ---------------------------------------------------------------- systems ----
# key -> filename stem, with {seed} substituted. One entry per system that takes
# part in a comparison below.
SYSTEMS = {
    "afri_adapt":   "afri-byt5-base_adapt-autshumato-seed{seed}",
    "afri_indom":   "afri-byt5-base-seed{seed}",
    "byt5_indom":   "byt5-base-seed{seed}",
    "nllb_indom":   "nllb-200-distilled-600M-seed{seed}",
    "nllb_child4":  "nllb-200-distilled-600M_multiling-v1-seed{seed}",
    "nllb_adapt4":  "nllb-200-distilled-600M_multiling-v2-seed{seed}",
    "afri_tagged":  "afri-byt5-base_domtag-c75a25-seed{seed}",
    "afri_untagged": "afri-byt5-base_mix-c75a25-seed{seed}",
}

SYSTEM_LABELS = {
    "afri_adapt":    "AfriByT5 adapt",
    "afri_indom":    "AfriByT5 in-domain",
    "byt5_indom":    "ByT5 in-domain",
    "nllb_indom":    "NLLB-200 in-domain",
    "nllb_child4":   "NLLB child 4-dir",
    "nllb_adapt4":   "NLLB adult->child",
    "afri_tagged":   "tagged 75/25",
    "afri_untagged": "untagged 75/25",
}


# --------------------------------------------------------------- comparisons -
# (key, A, B, seed-pairing meaningful?, one-line justification)
#
# Ordered as in the earlier table: descending by |delta|, i.e. ascending
# by how many seeds the comparison needs.
COMPARISONS = [
    ("afri_vs_nllb",   "afri_indom",  "nllb_indom",  False,
     "different architectures and tokenisers; a shared seed number names two "
     "unrelated initialisations"),
    ("child4_vs_nllb", "nllb_child4", "nllb_indom",  True,
     "same model and pipeline, seed controls data order"),
    ("adapt4_vs_nllb", "nllb_adapt4", "nllb_indom",  True,
     "same model and pipeline, seed controls data order"),
    ("adapt_vs_indom", "afri_adapt",  "afri_indom",  True,
     "same model and pipeline; the child stage of the adapt run uses the same "
     "seed and data order as the in-domain run"),
    ("afri_vs_byt5",   "afri_indom",  "byt5_indom",  True,
     "different pretrained checkpoints but the same fine-tuning code, data and "
     "shuffling"),
    ("tagged_vs_untagged", "afri_tagged", "afri_untagged", True,
     "same model, same 75/25 mixture, tags are the only difference"),
]

COMPARISON_LABELS = {
    "afri_vs_nllb":       "AfriByT5 - NLLB-200",
    "child4_vs_nllb":     "child 4-dir - NLLB-200",
    "adapt4_vs_nllb":     "adult->child - NLLB-200",
    "adapt_vs_indom":     "adapt - in-domain",
    "afri_vs_byt5":       "AfriByT5 - ByT5",
    "tagged_vs_untagged": "tagged - untagged",
}

# The report writes these with LaTeX arrows and en-dashes; kept apart from the
# ASCII console labels so neither file has to know about the other's encoding.
COMPARISON_LABELS_TEX = {
    "afri_vs_nllb":       r"AfriByT5 $-$ NLLB-200",
    "child4_vs_nllb":     r"child 4-dir $-$ NLLB-200",
    "adapt4_vs_nllb":     r"adult$\rightarrow$child $-$ NLLB-200",
    "adapt_vs_indom":     r"adapt $-$ in-domain",
    "afri_vs_byt5":       r"AfriByT5 $-$ ByT5",
    "tagged_vs_untagged": r"tagged $-$ untagged",
}


def path_for(system, seed, results_dir=RESULTS_DIR):
    return os.path.join(results_dir, PREFIX + SYSTEMS[system].format(seed=seed) + ".txt")


def header_chrf(path):
    """The chrF recorded in the file header at decode time, or None."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if line.startswith("# chrF="):
                return float(line.split("=", 1)[1].split()[0])
    return None


# ------------------------------------------------------------- stats cache ---
class Corpus:
    """
    Per-sentence chrF sufficient statistics for every (system, seed) needed.

    `stats[(system, seed)]` is an int64 array of shape (n_sentences, 18). Corpus
    chrF over any index set `idx` is `score(arr[idx].sum(0))`.

    Extraction costs a few seconds per file and is done once; everything
    downstream is array arithmetic.
    """

    def __init__(self, systems=None, seeds=SEEDS, results_dir=RESULTS_DIR, verbose=True):
        from sacrebleu.metrics import CHRF

        self.metric = CHRF()
        self.seeds = tuple(seeds)
        self.stats = {}
        self.refs = None
        self.header = {}
        systems = list(SYSTEMS) if systems is None else list(systems)

        for sysname in systems:
            for seed in self.seeds:
                path = path_for(sysname, seed, results_dir)
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
                triples = read_predictions(path)
                if not triples:
                    raise ValueError(f"no SRC/REF/HYP triples in {path}")
                refs = [t[1] for t in triples]
                hyps = [t[2] for t in triples]
                if self.refs is None:
                    self.refs = refs
                elif refs != self.refs:
                    raise ValueError(
                        f"references differ in {path} - systems are not comparable")
                self.stats[(sysname, seed)] = np.asarray(
                    self.metric._extract_corpus_statistics(hyps, [refs]), dtype=np.int64)
                self.header[(sysname, seed)] = header_chrf(path)
            if verbose:
                print(f"  loaded {sysname:<16} {len(self.seeds)} seeds", file=sys.stderr)

        self.n = len(self.refs)

    # -- scoring ---------------------------------------------------------
    def score_from_stats(self, summed):
        return float(self.metric._compute_score_from_stats(list(summed)).score)

    def corpus_score(self, system, seed, idx=None):
        arr = self.stats[(system, seed)]
        return self.score_from_stats(arr.sum(0) if idx is None else arr[idx].sum(0))

    def scores_by_seed(self, system):
        return np.array([self.corpus_score(system, s) for s in self.seeds])

    def deltas_by_seed(self, a, b):
        """Paired per-seed differences, in the order of `self.seeds`."""
        return self.scores_by_seed(a) - self.scores_by_seed(b)

    # -- verification ----------------------------------------------------
    def check_headers(self, tol=0.005):
        """
        Recomputed corpus chrF against the value written at decode time.

        Returns a list of (system, seed, recomputed, header) for every mismatch.
        A non-empty return means either a parse failure or a stale file; either
        way, nothing downstream should be trusted.
        """
        bad = []
        for (sysname, seed), arr in self.stats.items():
            got = self.score_from_stats(arr.sum(0))
            want = self.header[(sysname, seed)]
            if want is None or abs(got - want) > tol:
                bad.append((sysname, seed, got, want))
        return bad


# ------------------------------------------------- vectorised chrF scoring ---
# sacrebleu's _compute_f_score is a Python loop over one statistics vector. The
# nested bootstrap needs the corpus score of 24 (system, seed) pairs on each of
# thousands of resamples, so it is reimplemented here to run on a whole array of
# statistics vectors at once. `assert_scorer_matches` below checks the two agree
# on real data before anything uses this; do not change one without rerunning it.
def chrf_from_stats(stats, beta=2.0, order=6):
    """
    chrF over an array of aggregated statistics.

    :param stats: array of shape (..., 3 * order), laid out per order as
        (n_hyp, n_ref, n_match) -- sacrebleu's own layout.
    :return: array of shape (...) of scores in [0, 100].

    Mirrors sacrebleu's effective-order path (eps_smoothing=False, its default).
    At corpus level every order has non-zero counts, so the masking below is
    dead weight on this data; it is kept so the function stays correct if it is
    ever pointed at a single segment.
    """
    a = np.asarray(stats, dtype=np.float64)
    a = a.reshape(*a.shape[:-1], order, 3)
    n_hyp, n_ref, n_match = a[..., 0], a[..., 1], a[..., 2]

    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(n_hyp > 0, n_match / np.where(n_hyp > 0, n_hyp, 1), 0.0)
        rec = np.where(n_ref > 0, n_match / np.where(n_ref > 0, n_ref, 1), 0.0)

    valid = (n_hyp > 0) & (n_ref > 0)
    eff = valid.sum(axis=-1)
    denom = np.where(eff > 0, eff, 1)
    avg_prec = np.where(valid, prec, 0.0).sum(axis=-1) / denom
    avg_rec = np.where(valid, rec, 0.0).sum(axis=-1) / denom

    factor = beta ** 2
    bottom = factor * avg_prec + avg_rec
    score = np.where(bottom > 0,
                     100.0 * (1 + factor) * avg_prec * avg_rec
                     / np.where(bottom > 0, bottom, 1.0),
                     0.0)
    return np.where(eff > 0, score, 0.0)


def assert_scorer_matches(corpus, tol=1e-9):
    """Verify chrf_from_stats against sacrebleu on every loaded (system, seed)."""
    for key, arr in corpus.stats.items():
        summed = arr.sum(0)
        mine = float(chrf_from_stats(summed))
        theirs = corpus.score_from_stats(summed)
        if abs(mine - theirs) > tol:
            raise AssertionError(
                f"vectorised chrF disagrees with sacrebleu on {key}: "
                f"{mine!r} vs {theirs!r}")
    return True


def ensure_out_dir(path=OUT_DIR):
    os.makedirs(path, exist_ok=True)
    return path


def fmt_ci(lo, hi, prec=2):
    return f"[{lo:.{prec}f}, {hi:.{prec}f}]"
