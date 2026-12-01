"""
How many seeds would each comparison have needed?

The question this answers
-------------------------
The report currently says four of six comparisons reverse sign across three
seeds and declines to claim them. That is honest but it leaves the reader unable
to tell "this experiment was too small" from "these systems are the same". A
retrospective power analysis separates the two: given the observed effect and
the observed seed-to-seed spread, it says how many seeds a study would need
before the comparison could have come out either way.

The answer is the finding, not a step towards one. The headline comparison
(sequential adaptation over in-domain training, +0.31 chrF) needs on the order
of 76 seeds per system at 80% power -- roughly 400 L40S-hours, which no part of
this project could have supplied. That converts "we could not settle this" into
"a study at this scale cannot settle this", which is a claim about the
literature and not just about us.

Design
------
Paired t-test on the per-seed differences, alpha = 0.05 two-tailed, power 0.80.
Effect size is Cohen's d_z = mean(delta) / sd(delta), and required n solves

    P(|T| > t_{0.975, n-1}) = 0.80,   T ~ noncentral t(df = n-1, ncp = d_z sqrt(n))

This corrects the earlier anchor table
------------------------------------
The earlier analysis reported required-n from the normal approximation,
n = (z_{0.975} + z_{0.80})^2 / d_z^2, which is the textbook closed form and is
accurate to a few percent once n reaches the dozens: this script reproduces it
within 2-3% for every comparison needing 40 seeds or more. It fails badly at
small n, because it uses a critical value of 1.96 where the actual two-tailed
critical value at df = 2 is 4.30, and because it ignores the extra spread of the
noncentral t itself.

The one place that matters is the comparison the earlier analysis called settled. AfriByT5 -
NLLB-200 has d_z = 1.66; the approximation returns 3 seeds, the exact
calculation returns 6, and the power actually attained at 3 seeds is 0.37. The
`seeds_needed_normal_approx` column keeps the old figure so the two are
traceable, but `seeds_needed` is the exact one and is what should be reported.

Note what this does and does not say about that comparison. A prospective power
calculation is not a test of the data in hand, so the retrospective paired
t-test over the three seeds is reported next to it (`p_paired_t`). It gives
p = 0.10 for AfriByT5 - NLLB-200: not significant at the seed level either. The
report's claim for that comparison rests on sign stability across all three
seeds and on per-seed bootstrap significance, which is a weaker warrant than a
seed-level test and should be described as such rather than upgraded by this
analysis.

`sig_common.COMPARISONS` records, per comparison, whether pairing by seed number
is meaningful; the unpaired sd is reported alongside so the reader can see where
it is not. For AfriByT5 vs NLLB-200 the paired sd is the larger of the two,
which is what you expect when a "shared" seed shares nothing.

Two things must ship with the numbers
-------------------------------------
1.  Each sd is estimated from three points. (n-1)s^2/sigma^2 ~ chi^2_2, so the
    95% interval on sigma runs from 0.52x to 6.29x the estimate, and required-n
    inherits that. The CI columns propagate it: they are wide on purpose, and
    the integers are order-of-magnitude, not precise. Reporting a bare "76" as
    though it were a measurement would be the same overconfidence this analysis
    exists to criticise.

2.  The interval is a parametric bootstrap around the fitted normal/chi-square,
    not a coverage-calibrated confidence interval. Resampling the three deltas
    non-parametrically is not an option: three points admit ten distinct
    multisets, three of which are constant and give sd = 0 and required n = 2,
    so the percentile interval would be an artefact of that degeneracy rather
    than a statement about seeds.

Also reported: the minimum detectable effect at n = 3, the smallest true
difference this study had an 80% chance of finding. Every comparison except
AfriByT5 - NLLB-200 has an observed effect below its own MDE, which is the
reader-facing way of saying the same thing as the required-n column.

Variance decomposition (4.3)
----------------------------
Splits the uncertainty on each delta into a seed component (between-seed spread,
test set held fixed) and a test-set component (paired bootstrap over sentences,
seed held fixed, averaged over seeds). If seeds dominate, more test data cannot
help and the required-n table is the binding constraint; that is the expected
result and it is what licenses 4.1.

    python scripts/power_analysis.py
    python scripts/power_analysis.py --n-boot 5000 --no-variance
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sig_common as S

ALPHA = 0.05
POWER = 0.80
N_MAX = 100_000


# ------------------------------------------------------------------ power ----
def paired_power(n, d, alpha=ALPHA):
    """Power of a two-tailed paired t-test with n pairs and effect size d_z."""
    if n < 2:
        return 0.0
    df = n - 1
    ncp = abs(d) * np.sqrt(n)
    crit = st.t.ppf(1 - alpha / 2, df)
    # Both tails: the far tail is negligible at any usable effect size but costs
    # nothing and keeps the function honest at d near zero.
    return float(st.nct.sf(crit, df, ncp) + st.nct.cdf(-crit, df, ncp))


def required_n(d, alpha=ALPHA, power=POWER, n_max=N_MAX):
    """Smallest n with power >= target. Returns n_max + 1 as 'unreachable'."""
    if not np.isfinite(d) or d == 0:
        return n_max + 1
    lo, hi = 2, 2
    while paired_power(hi, d, alpha) < power:
        hi *= 2
        if hi > n_max:
            return n_max + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if paired_power(mid, d, alpha) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def required_n_normal(d, alpha=ALPHA, power=POWER):
    """
    The closed-form normal approximation, kept only so the earlier table stays
    traceable. Do not report this: see the module docstring.
    """
    if not np.isfinite(d) or d == 0:
        return None
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return int(np.ceil(z ** 2 / d ** 2))


def mde(n, sd, alpha=ALPHA, power=POWER):
    """Smallest |true difference| detectable with `power` at n pairs."""
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if paired_power(n, mid, alpha) < power:
            lo = mid
        else:
            hi = mid
    return hi * sd


def sd_chi2_interval(sd, n, conf=0.95):
    """Exact interval on sigma from (n-1)s^2/sigma^2 ~ chi^2_{n-1}."""
    df = n - 1
    a = (1 - conf) / 2
    return (sd * np.sqrt(df / st.chi2.ppf(1 - a, df)),
            sd * np.sqrt(df / st.chi2.ppf(a, df)))


def bootstrap_required_n(delta, sd, n_obs, n_boot, rng, alpha=ALPHA, power=POWER):
    """
    Parametric bootstrap on required n, propagating uncertainty in BOTH the
    effect and the sd. See the module docstring for why this is parametric.
    """
    df = n_obs - 1
    mus = rng.normal(delta, sd / np.sqrt(n_obs), size=n_boot)
    sds = sd * np.sqrt(rng.chisquare(df, size=n_boot) / df)
    out = np.empty(n_boot, dtype=np.int64)
    # required_n is a scalar search; n_boot is a few thousand, so a Python loop
    # is fine (~1 s) and far clearer than vectorising the noncentral-t search.
    for i in range(n_boot):
        out[i] = required_n(mus[i] / sds[i] if sds[i] > 0 else np.inf,
                            alpha, power)
    return out


# --------------------------------------------------------------- variance ----
def bootstrap_delta_var(corpus, a, b, seed, n_boot, rng):
    """
    Variance of the delta under test-set resampling, with the systems (and the
    seed) held fixed. This is exactly what a conventional paired bootstrap
    measures -- and, per 4.2, all it measures.
    """
    sa, sb = corpus.stats[(a, seed)], corpus.stats[(b, seed)]
    n = sa.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        j = idx[i]
        vals[i] = (corpus.score_from_stats(sa[j].sum(0))
                   - corpus.score_from_stats(sb[j].sum(0)))
    return float(vals.var(ddof=1)), float(vals.mean())


# ------------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=4000,
                    help="parametric bootstrap replicates for the required-n CI")
    ap.add_argument("--n-boot-test", type=int, default=1000,
                    help="test-set bootstrap replicates for the variance split")
    ap.add_argument("--no-variance", action="store_true",
                    help="skip the variance decomposition (4.3)")
    ap.add_argument("--seed", type=int, default=20260827)
    ap.add_argument("--out-dir", default=S.OUT_DIR)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = S.ensure_out_dir(args.out_dir)

    print("loading predictions...", file=sys.stderr)
    corpus = S.Corpus()
    bad = corpus.check_headers()
    if bad:
        for sysname, seed, got, want in bad:
            print(f"  MISMATCH {sysname} seed{seed}: recomputed {got:.2f} "
                  f"vs header {want}", file=sys.stderr)
        sys.exit("recomputed chrF disagrees with the decode-time headers; stop.")
    print(f"  {corpus.n} sentences, headers agree with recomputation\n",
          file=sys.stderr)

    n_obs = len(corpus.seeds)
    rows = []
    for key, a, b, paired, _why in S.COMPARISONS:
        deltas = corpus.deltas_by_seed(a, b)
        delta = float(deltas.mean())
        sd_paired = float(deltas.std(ddof=1))
        sd_unpaired = float(np.sqrt(corpus.scores_by_seed(a).var(ddof=1)
                                    + corpus.scores_by_seed(b).var(ddof=1)))
        d_z = delta / sd_paired
        n_req = required_n(d_z)
        boot = bootstrap_required_n(delta, sd_paired, n_obs, args.n_boot, rng)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sd_lo, sd_hi = sd_chi2_interval(sd_paired, n_obs)
        rows.append({
            "comparison": S.COMPARISON_LABELS[key],
            "key": key,
            "system_a": S.SYSTEM_LABELS[a],
            "system_b": S.SYSTEM_LABELS[b],
            "seed_pairing_meaningful": paired,
            "delta_chrf": round(delta, 3),
            "sd_paired": round(sd_paired, 3),
            "sd_unpaired": round(sd_unpaired, 3),
            "sd_ci_lo": round(sd_lo, 3),
            "sd_ci_hi": round(sd_hi, 3),
            "cohens_dz": round(d_z, 3),
            "p_paired_t": round(float(st.ttest_1samp(deltas, 0.0).pvalue), 4),
            "power_at_n3": round(paired_power(n_obs, d_z), 3),
            "seeds_needed": int(n_req) if n_req <= N_MAX else None,
            "seeds_needed_normal_approx": required_n_normal(d_z),
            "seeds_needed_ci_lo": int(lo) if lo <= N_MAX else None,
            "seeds_needed_ci_hi": int(hi) if hi <= N_MAX else None,
            "mde_at_n3_chrf": round(mde(n_obs, sd_paired), 3),
            "observed_below_mde": bool(abs(delta) < mde(n_obs, sd_paired)),
        })

    _write_csv(os.path.join(out_dir, "power.csv"), rows)

    print(f"paired power analysis: alpha={ALPHA}, power={POWER}, "
          f"n_observed={n_obs} seeds, {args.n_boot} bootstrap replicates\n")
    print(f"{'comparison':<26} {'delta':>7} {'sd':>6} {'d_z':>6} {'p(t)':>6} "
          f"{'pwr@3':>6} {'seeds':>6} {'z-apx':>6}  {'95% CI on seeds':<18} {'MDE@3':>7}")
    print("-" * 108)
    for r in rows:
        n_s = "-" if r["seeds_needed"] is None else str(r["seeds_needed"])
        ci_lo = "-" if r["seeds_needed_ci_lo"] is None else str(r["seeds_needed_ci_lo"])
        ci_hi = ">1e5" if r["seeds_needed_ci_hi"] is None else str(r["seeds_needed_ci_hi"])
        print(f"{r['comparison']:<26} {r['delta_chrf']:>+7.2f} {r['sd_paired']:>6.2f} "
              f"{r['cohens_dz']:>6.2f} {r['p_paired_t']:>6.2f} "
              f"{r['power_at_n3']:>6.2f} {n_s:>6} "
              f"{r['seeds_needed_normal_approx']:>6}  "
              f"{'[' + ci_lo + ', ' + ci_hi + ']':<18} {r['mde_at_n3_chrf']:>7.2f}")
    print()
    print("  seeds = per system, at 80% power, exact noncentral t. CI propagates the")
    print(f"  chi^2_2 spread on an sd estimated from {n_obs} points -- order of magnitude.")
    print("  z-apx = the normal approximation previously reported; it understates the")
    print("  requirement at small n (3 vs 6 for AfriByT5 - NLLB) and is kept only for")
    print("  traceability. p(t) = retrospective paired t-test over the three seeds.")
    print("  MDE@3 = smallest true difference detectable with 3 seeds.")
    below = [r["comparison"] for r in rows if r["observed_below_mde"]]
    print(f"  observed effect below its own MDE in {len(below)}/{len(rows)}: "
          f"{', '.join(below)}")

    if args.no_variance:
        return

    # ---------------------------------------------------------- variance ----
    print("\nvariance decomposition (seed vs test set)", file=sys.stderr)
    vrows = []
    for key, a, b, paired, _why in S.COMPARISONS:
        deltas = corpus.deltas_by_seed(a, b)
        var_seed = float(deltas.var(ddof=1))
        per_seed = [bootstrap_delta_var(corpus, a, b, s, args.n_boot_test, rng)[0]
                    for s in corpus.seeds]
        var_test = float(np.mean(per_seed))
        total = var_seed + var_test
        vrows.append({
            "comparison": S.COMPARISON_LABELS[key],
            "key": key,
            "sd_seed": round(np.sqrt(var_seed), 3),
            "sd_test": round(np.sqrt(var_test), 3),
            "var_seed": round(var_seed, 4),
            "var_test": round(var_test, 4),
            "seed_share_of_var": round(var_seed / total, 3),
            "sd_ratio_seed_over_test": round(np.sqrt(var_seed / var_test), 2),
        })
        print(f"  {S.COMPARISON_LABELS[key]}", file=sys.stderr)

    _write_csv(os.path.join(out_dir, "variance_components.csv"), vrows)

    print(f"\nvariance of the delta, decomposed ({args.n_boot_test} test-set "
          f"replicates per seed)\n")
    print(f"{'comparison':<26} {'sd seed':>8} {'sd test':>8} {'ratio':>7} "
          f"{'seed share of var':>18}")
    print("-" * 72)
    for r in vrows:
        print(f"{r['comparison']:<26} {r['sd_seed']:>8.2f} {r['sd_test']:>8.2f} "
              f"{r['sd_ratio_seed_over_test']:>7.2f} "
              f"{r['seed_share_of_var'] * 100:>17.1f}%")
    print()
    print("  sd seed = between-seed spread of the delta, test set held fixed.")
    print("  sd test = paired bootstrap over sentences, seed held fixed, mean over seeds.")
    print("  A ratio above 1 means more seeds would help and more test data would not.")


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
