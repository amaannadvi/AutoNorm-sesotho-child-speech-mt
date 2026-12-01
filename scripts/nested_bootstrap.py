"""
Bootstrap and randomisation that resample the SEED as well as the test set.

The problem being fixed
----------------------
A paired bootstrap resamples the test set with the systems held fixed. It
therefore measures test-set sampling uncertainty and nothing else. Everything
about which of the three training runs happened to be picked is outside the
model, so the interval it produces is an interval on "this run against that
run", reported as though it were an interval on "this system against that
system".

On this data that is not a technicality. `power_analysis.py` puts 65-90% of the
variance of every comparison in the seed component. That is why the report can
show three comparisons reaching p < 0.05 in BOTH directions depending on which
seed pair is tested: each of those p-values is correct about a question nobody
asked.

Three intervals, and why there are three
----------------------------------------
    single-seed   resample the test set, seed fixed. The conventional paired
                  bootstrap, reported per seed. Width reflects var_test alone.

    nested-mean   resample the test set, AND draw 3 seeds with replacement;
                  average their deltas on that same resampled test set. This is
                  an interval on the quantity the paper actually reports -- the
                  3-seed mean. Width reflects var_test + var_seed / 3.

    predictive    resample the test set, AND draw ONE seed per system. An
                  interval on what a reader would get by rerunning the
                  experiment once. Width reflects var_test + var_seed, and it is
                  the honest answer to "would this result replicate".

The seeds are resampled INSIDE the test-set resample, sharing one resampled test
set across the drawn seeds, because that is the real dependency structure: every
seed was evaluated on the same 3,478 sentences.

Which interval to compare against which
---------------------------------------
The plan's verification (7.3) says the nested interval must come out wider than
the single-seed one, or the seed resampling is not wired in. That check belongs
on the PREDICTIVE interval, which asks the same question as the single-seed one
-- one run against one run -- and it passes there by a factor of 1.4 to 2.2.

It does not hold for nested-mean, and the reason is worth recording because it
looks like a bug. Averaging three seeds reduces the test-set component as well
as adding a seed component, because the paired delta's residual test-set noise
turns out to be nearly independent across runs: measured cross-seed correlation
of the delta on the SAME resampled test set runs -0.02 to 0.23. Pairing has
already cancelled the shared part of the test-set fluctuation, so what is left
is per-run idiosyncrasy that averages down. For tagged - untagged, the smallest
seed variance of the six, the mean single-seed width is 1.42, the width of the
mean over three FIXED seeds is 0.79, and the nested-mean interval lands at 1.37
-- just inside the single-seed width. Nothing is miswired; the two intervals are
estimates of different quantities.

The practical consequence for the report: adding seeds shrinks the interval on
the mean, but the predictive interval -- whether a rerun would reproduce the
result -- keeps a floor set by var_seed, and that is the one a reader cares
about.

Approximate randomisation (4.5)
-------------------------------
Riezler & Maxwell (2005). Swap the two systems' hypotheses for each sentence
independently with probability 0.5 and recompute the delta; the p-value is the
share of shuffles reaching the observed magnitude. It tests the sharp null
directly rather than inverting an interval, so it is a genuinely different
family of test from the bootstrap and not a restatement of it.

Seed-for-seed, it agrees with the paired bootstrap almost exactly (0.034 vs
0.033, 0.566 vs 0.567, and so on down the table). That agreement is the check
the plan asked for: the report's per-seed conclusions are not an artefact of
choosing the bootstrap.

It does NOT survive nesting, and that is a result rather than a bug. Drawing
seeds around a randomisation test does not put initialisation variance into the
null distribution, because shuffling hypotheses between systems destroys exactly
the systematic seed-level difference that the nesting is supposed to model. The
resulting null is too narrow and the p-values come out anticonservative -- 0.026
against the nested bootstrap's 0.402 for adult->child - NLLB. `ar_p_nested` is
computed and written out so the size of that gap is on the record, but it must
not be reported as a test. The nested bootstrap is the correct instrument here.

The seed-level test that IS valid (and its floor)
-------------------------------------------------
The right randomisation over seeds permutes seed LABELS, not sentences: under
the null that the two systems are equivalent, each paired per-seed difference
d_k is equally likely to have come out as -d_k. Enumerating all 2^3 = 8 sign
patterns gives an exact paired permutation test -- no normality, no asymptotics,
nothing estimated from three points.

Its floor is the headline. The observed pattern and its complete reversal always
both clear the threshold, so the smallest p-value attainable with three seeds is
2/8 = 0.25. At three seeds no comparison can be declared significant at the seed
level by an exact test, whatever the effect size, however clean the data. This
is not a statement about our systems; it is a property of the design, and it
holds for every three-seed comparison in the MT literature.

Implementation note: the swap needs only one matmul. With per-sentence statistic
matrices A and B and a 0/1 mask m, the shuffled totals are

    sum(A*) = m @ (A - B) + colsum(B)        sum(B*) = colsum(A) - m @ (A - B)

so a whole block of shuffles costs one (B x n) @ (n x 18) product. Same trick
for the bootstrap, with multinomial counts in place of the mask.

Verification built in
---------------------
`--self-test` compares a system against itself: every interval must contain 0
and both tests must return no difference. Note the known sacrebleu edge case
(documented in significance.py) -- a strict '>' comparison makes IDENTICAL
systems come back at p = 1/(n+1); the AR implementation here uses '>=' so
identical systems correctly return p = 1.0.

    python scripts/nested_bootstrap.py
    python scripts/nested_bootstrap.py --n-boot 10000 --self-test
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sig_common as S

CONF = 95.0


# ------------------------------------------------------------- resampling ----
def bootstrap_counts(n, n_boot, rng, block=500):
    """Yield (block_size, n) float64 multinomial count matrices."""
    done = 0
    while done < n_boot:
        b = min(block, n_boot - done)
        yield rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float64)
        done += b


def swap_masks(n, b, rng):
    """(b, n) float64 matrix of independent fair coin flips."""
    return rng.integers(0, 2, size=(b, n)).astype(np.float64)


def delta_from_counts(counts, stats_a, stats_b):
    """Delta chrF for each row of a bootstrap count matrix."""
    return (S.chrf_from_stats(counts @ stats_a)
            - S.chrf_from_stats(counts @ stats_b))


def delta_from_swaps(masks, stats_a, stats_b):
    """Delta chrF for each row of a per-sentence swap mask (see module note)."""
    diff = masks @ (stats_a - stats_b)
    return (S.chrf_from_stats(diff + stats_b.sum(0))
            - S.chrf_from_stats(stats_a.sum(0) - diff))


# --------------------------------------------------------------- machinery ---
class Resampler:
    """
    Runs all three interval flavours and both randomisation variants for one
    comparison, sharing resampling work between them.

    `paired` controls how seeds are drawn: paired designs draw ONE seed index
    per replicate and apply it to both systems, so the shared nuisance factor
    (data order) cancels the way it does in the observed data. Unpaired designs
    draw the two seed indices independently. See sig_common.COMPARISONS.
    """

    def __init__(self, corpus, a, b, paired, rng):
        self.rng = rng
        self.paired = paired
        self.n = corpus.n
        self.n_seeds = len(corpus.seeds)
        self.A = [corpus.stats[(a, s)].astype(np.float64) for s in corpus.seeds]
        self.B = [corpus.stats[(b, s)].astype(np.float64) for s in corpus.seeds]
        self.observed_per_seed = np.array(
            [S.chrf_from_stats(self.A[k].sum(0)) - S.chrf_from_stats(self.B[k].sum(0))
             for k in range(self.n_seeds)])
        self.observed_mean = float(self.observed_per_seed.mean())

    def _draw_seeds(self, b, k=1):
        """(b, k) index pairs. Paired designs share the index between systems."""
        ia = self.rng.integers(0, self.n_seeds, size=(b, k))
        ib = ia if self.paired else self.rng.integers(0, self.n_seeds, size=(b, k))
        return ia, ib

    def _delta_mixed(self, mat, ia, ib, fn):
        """
        Apply `fn` (bootstrap or swap) row-wise where each row uses its own
        (seed_a, seed_b) pair, by grouping rows that share a pair.
        """
        out = np.empty(mat.shape[0])
        for ka in range(self.n_seeds):
            for kb in range(self.n_seeds):
                sel = (ia == ka) & (ib == kb)
                if not sel.any():
                    continue
                out[sel] = fn(mat[sel], self.A[ka], self.B[kb])
        return out

    # -- bootstraps -------------------------------------------------------
    def single_seed(self, n_boot, k):
        vals = []
        for counts in bootstrap_counts(self.n, n_boot, self.rng):
            vals.append(delta_from_counts(counts, self.A[k], self.B[k]))
        return np.concatenate(vals)

    def nested(self, n_boot, n_draw):
        """
        n_draw = 3 gives the interval on the 3-seed mean; n_draw = 1 gives the
        predictive interval for a single rerun.
        """
        vals = []
        for counts in bootstrap_counts(self.n, n_boot, self.rng):
            b = counts.shape[0]
            ia, ib = self._draw_seeds(b, n_draw)
            acc = np.zeros(b)
            for j in range(n_draw):
                acc += self._delta_mixed(counts, ia[:, j], ib[:, j],
                                         delta_from_counts)
            vals.append(acc / n_draw)
        return np.concatenate(vals)

    # -- randomisation ----------------------------------------------------
    def ar_single_seed(self, n_iter, k, block=500):
        obs = abs(self.observed_per_seed[k])
        hits = done = 0
        while done < n_iter:
            b = min(block, n_iter - done)
            d = delta_from_swaps(swap_masks(self.n, b, self.rng),
                                 self.A[k], self.B[k])
            hits += int((np.abs(d) >= obs - 1e-12).sum())
            done += b
        return (hits + 1) / (n_iter + 1)

    def ar_nested(self, n_iter, n_draw=3, block=500):
        obs = abs(self.observed_mean)
        hits = done = 0
        while done < n_iter:
            b = min(block, n_iter - done)
            ia, ib = self._draw_seeds(b, n_draw)
            acc = np.zeros(b)
            for j in range(n_draw):
                acc += self._delta_mixed(swap_masks(self.n, b, self.rng),
                                         ia[:, j], ib[:, j], delta_from_swaps)
            hits += int((np.abs(acc / n_draw) >= obs - 1e-12).sum())
            done += b
        return (hits + 1) / (n_iter + 1)


def pct_ci(vals, conf=CONF):
    a = (100.0 - conf) / 2
    lo, hi = np.percentile(vals, [a, 100 - a])
    return float(lo), float(hi)


def signflip_test(deltas):
    """
    Exact paired permutation test over seed labels.

    Under the null that the two systems are equivalent, each per-seed difference
    d_k is exchangeable with -d_k, so the null distribution is the 2^n means
    obtained by flipping signs. Returns (p, floor) where floor = 2 / 2^n is the
    smallest p the design can produce -- the observed pattern and its exact
    reversal always both count.

    At n = 3 the floor is 0.25, so no three-seed comparison can reach p < 0.05
    by this route regardless of effect size.
    """
    d = np.asarray(deltas, dtype=np.float64)
    n = len(d)
    obs = abs(d.mean())
    signs = np.array(np.meshgrid(*[[1.0, -1.0]] * n)).T.reshape(-1, n)
    means = np.abs((signs * d).mean(axis=1))
    return float((means >= obs - 1e-12).mean()), 2.0 / (2 ** n)


def width_ratio(wide, narrow):
    """
    How much wider one interval is than another.

    Undefined when the reference width is 0, which happens only in --self-test:
    a system against itself gives an identically-zero delta on every resample.
    Returns None there rather than dividing, since the self-test is checking
    that the widths ARE zero.
    """
    return None if narrow == 0 else round(wide / narrow, 2)


def boot_p(vals):
    """
    Two-sided bootstrap p: how often the resampled delta crosses zero.

    Clipped at 1.0. The doubled one-sided tail can exceed 1 when the resampled
    deltas sit on zero -- exactly the --self-test case, where both tails are the
    whole distribution and the raw formula returns 2.0.
    """
    v = np.asarray(vals)
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))


# ------------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-ar", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260827)
    ap.add_argument("--out-dir", default=S.OUT_DIR)
    ap.add_argument("--self-test", action="store_true",
                    help="compare a system against itself; every interval must "
                         "contain 0 and both tests must return no difference")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = S.ensure_out_dir(args.out_dir)

    print("loading predictions...", file=sys.stderr)
    corpus = S.Corpus()
    bad = corpus.check_headers()
    if bad:
        sys.exit(f"recomputed chrF disagrees with headers: {bad}")
    S.assert_scorer_matches(corpus)
    print(f"  {corpus.n} sentences; headers and vectorised scorer both verified\n",
          file=sys.stderr)

    if args.self_test:
        comparisons = [("SELF afri in-domain", "afri_indom", "afri_indom", True, "")]
    else:
        comparisons = [(S.COMPARISON_LABELS[k], a, b, paired, k)
                       for k, a, b, paired, _ in S.COMPARISONS]

    boot_rows, ar_rows = [], []
    for label, a, b, paired, key in comparisons:
        print(f"  {label}", file=sys.stderr)
        r = Resampler(corpus, a, b, paired, rng)

        single = {k: r.single_seed(args.n_boot, k) for k in range(r.n_seeds)}
        single_w = float(np.mean([pct_ci(v)[1] - pct_ci(v)[0] for v in single.values()]))
        nested_mean = r.nested(args.n_boot, n_draw=r.n_seeds)
        predictive = r.nested(args.n_boot, n_draw=1)

        nlo, nhi = pct_ci(nested_mean)
        plo, phi = pct_ci(predictive)
        s42lo, s42hi = pct_ci(single[0])

        boot_rows.append({
            "comparison": label,
            "key": key,
            "seed_pairing": "paired" if paired else "unpaired",
            "delta_mean": round(r.observed_mean, 3),
            "single_seed42_lo": round(s42lo, 3),
            "single_seed42_hi": round(s42hi, 3),
            "single_width_mean_over_seeds": round(single_w, 3),
            "nested_mean_lo": round(nlo, 3),
            "nested_mean_hi": round(nhi, 3),
            "nested_mean_width": round(nhi - nlo, 3),
            "predictive_lo": round(plo, 3),
            "predictive_hi": round(phi, 3),
            "predictive_width": round(phi - plo, 3),
            "width_ratio_nested_over_single": width_ratio(nhi - nlo, single_w),
            "width_ratio_predictive_over_single": width_ratio(phi - plo, single_w),
            "nested_p": round(boot_p(nested_mean), 4),
            "nested_excludes_zero": bool(nlo > 0 or nhi < 0),
            "predictive_excludes_zero": bool(plo > 0 or phi < 0),
        })

        row = {"comparison": label, "key": key, "delta_mean": round(r.observed_mean, 3)}
        for k, seed in enumerate(corpus.seeds):
            row[f"delta_seed{seed}"] = round(float(r.observed_per_seed[k]), 3)
            row[f"ar_p_seed{seed}"] = round(r.ar_single_seed(args.n_ar, k), 4)
            row[f"boot_p_seed{seed}"] = round(boot_p(single[k]), 4)
        row["ar_p_nested"] = round(r.ar_nested(args.n_ar, n_draw=r.n_seeds), 4)
        row["boot_p_nested"] = round(boot_p(nested_mean), 4)
        perm_p, perm_floor = signflip_test(r.observed_per_seed)
        row["perm_p_seedlevel"] = round(perm_p, 4)
        row["perm_p_floor"] = round(perm_floor, 4)
        ar_rows.append(row)

    # The self-test produces one degenerate row (a system against itself) which
    # must never land in the deliverable CSVs: its empty key and zero widths
    # would silently replace the real results and break significance_figure.py.
    suffix = "_selftest" if args.self_test else ""
    _write_csv(os.path.join(out_dir, f"nested_bootstrap{suffix}.csv"), boot_rows)
    _write_csv(os.path.join(out_dir, f"randomisation{suffix}.csv"), ar_rows)

    # ---------------------------------------------------------- reporting ---
    print(f"\nbootstrap intervals ({CONF:.0f}%, {args.n_boot} replicates, "
          f"{corpus.n} sentences)\n")
    print(f"{'comparison':<26} {'delta':>7}  {'single-seed (s42)':<20} "
          f"{'nested, 3-seed mean':<22} {'predictive, 1 run':<22} {'x wider':>8}")
    print("-" * 112)
    for r in boot_rows:
        print(f"{r['comparison']:<26} {r['delta_mean']:>+7.2f}  "
              f"{S.fmt_ci(r['single_seed42_lo'], r['single_seed42_hi']):<20} "
              f"{S.fmt_ci(r['nested_mean_lo'], r['nested_mean_hi']):<22} "
              f"{S.fmt_ci(r['predictive_lo'], r['predictive_hi']):<22} "
              f"{'-' if r['width_ratio_predictive_over_single'] is None else format(r['width_ratio_predictive_over_single'], '.2f'):>8}")
    print()
    print("  'x wider' = predictive width / mean single-seed width. A value above 1")
    print("  is how much the conventional procedure understates the uncertainty.")

    # Plan 7.3: if seed resampling is not actually wired in, the nested interval
    # collapses onto the single-seed one. Assert rather than eyeball it.
    ratios = [(r["comparison"], r["width_ratio_nested_over_single"],
               r["width_ratio_predictive_over_single"])
              for r in boot_rows
              if r["width_ratio_nested_over_single"] is not None]
    bad_widths = [c for c, _n, p_ in ratios if p_ <= 1.0]
    if ratios:
        print(f"  VERIFY predictive interval wider than single-seed (plan 7.3): "
              f"{'PASS' if not bad_widths else 'FAIL ' + ', '.join(bad_widths)} "
              f"({len(ratios) - len(bad_widths)}/{len(ratios)})")
        narrower = [c for c, n, _p in ratios if n <= 1.0]
        if narrower:
            print(f"  note: nested-mean is narrower than single-seed for "
                  f"{', '.join(narrower)} -- expected, see module docstring")
    none_of = f"none of the {len(boot_rows)}"
    excl = [r["comparison"] for r in boot_rows if r["predictive_excludes_zero"]]
    print(f"  predictive interval excludes zero: "
          f"{', '.join(excl) if excl else none_of}")
    excl_n = [r["comparison"] for r in boot_rows if r["nested_excludes_zero"]]
    print(f"  nested 3-seed-mean interval excludes zero: "
          f"{', '.join(excl_n) if excl_n else none_of}")

    print(f"\napproximate randomisation vs paired bootstrap "
          f"({args.n_ar} shuffles)\n")
    seeds = corpus.seeds
    head = " ".join(f"{'s' + str(s) + ' AR':>8} {'s' + str(s) + ' BS':>8}" for s in seeds)
    print(f"{'comparison':<26} {head} {'nest AR':>8} {'nest BS':>8}")
    print("-" * 110)
    for r in ar_rows:
        cells = " ".join(f"{r[f'ar_p_seed{s}']:>8.3f} {r[f'boot_p_seed{s}']:>8.3f}"
                         for s in seeds)
        print(f"{r['comparison']:<26} {cells} {r['ar_p_nested']:>8.3f} "
              f"{r['boot_p_nested']:>8.3f}")
    print()
    print("  AR = approximate randomisation, BS = paired bootstrap, both two-sided.")
    print("  Seed-for-seed columns answer the question the report's Table tab:sig asks.")
    print("  nest AR is ANTICONSERVATIVE and is shown only to record the gap: shuffling")
    print("  hypotheses cannot inject seed variance into the null. Use nest BS.")

    print()
    print("exact paired permutation test over seed labels (all 2^n sign patterns)")
    print()
    print(f"{'comparison':<26} {'delta':>7} {'p (exact)':>10} {'floor':>7}")
    print("-" * 54)
    for r in ar_rows:
        print(f"{r['comparison']:<26} {r['delta_mean']:>+7.2f} "
              f"{r['perm_p_seedlevel']:>10.3f} {r['perm_p_floor']:>7.3f}")
    print()
    n_seeds = len(seeds)
    print(f"  With {n_seeds} seeds the smallest attainable p is "
          f"2/2^{n_seeds} = {2 / 2 ** n_seeds:.2f}: the observed sign pattern and its")
    print("  exact reversal always both clear the threshold. No three-seed comparison")
    print("  can reach p < 0.05 by an exact seed-level test, at any effect size.")

    if args.self_test:
        r = boot_rows[0]
        ok = (r["single_seed42_lo"] <= 0 <= r["single_seed42_hi"]
              and r["nested_mean_lo"] <= 0 <= r["nested_mean_hi"]
              and r["predictive_lo"] <= 0 <= r["predictive_hi"]
              and all(ar_rows[0][f"ar_p_seed{s}"] > 0.99 for s in seeds))
        print(f"\nSELF-TEST: {'PASS' if ok else 'FAIL'} -- "
              f"all three intervals contain 0, AR returns p = 1.0")


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
