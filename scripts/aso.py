"""
Almost Stochastic Order for the six comparisons.

Why ASO and not a t-test
------------------------
Dror et al. (2019), "Deep Dominance -- How to Properly Compare Deep Neural
Models"; tooling in Ulmer et al. (2022), "deep-significance". ASO asks a
different question from a significance test. Instead of "is the mean difference
non-zero", it asks how far system A is from stochastically dominating B -- how
much of A's score distribution has to be moved before it sits entirely above
B's. It assumes nothing about normality, which matters when the whole sample is
three numbers.

The output is eps_min in [0, 1], an upper confidence bound on that violation
ratio. eps_min = 0 means A dominates B completely. The conventional readings are
eps_min < 0.5 for "A is better" and eps_min < 0.2 for a claim worth making.

Read both directions. eps_min above 0.5 says A-over-B cannot be claimed; it does
not say B is better, which needs the reverse bound below 0.5 in its own right.
At n = 3 both bounds usually exceed 0.5, and "no claim either way" is the right
answer rather than a failure of the method.

ASO is unpaired, and here that matters
--------------------------------------
ASO compares the two marginal score distributions; it never looks at which seed
produced which score. So it can report dominance for a comparison whose paired
per-seed differences change sign. adapt - in-domain is exactly that case: sorted
adapt scores (63.26, 63.73, 64.62) sit above sorted in-domain scores (62.96,
63.69, 64.04) at every quantile, giving a raw violation ratio of 0.000, while
the seed-for-seed differences run -0.78, +0.93, +0.76. Both readings are
correct about different questions. The confidence correction is what stops the
raw ratio being reported as a result: at n = 3 it pushes eps_min to 0.62 and no
claim survives.

Why this is implemented here rather than imported
-------------------------------------------------
The reference package is not installable from PyPI under `deep-significance`,
`deepsignificance` or `deep_significance` (checked 2026-08-26 and again
2026-08-27; PyPI itself reachable). The algorithm is short, so it is written out
below against numpy/scipy, both already in byt5-env.

Method:

    violation ratio  eps = int_{q: dq > 0} dq^2 / int_0^1 dq^2,
                     where dq = F_B^-1(q) - F_A^-1(q)

i.e. the share of the squared quantile gap that runs the wrong way for A.
Quantile functions are the usual linear-interpolated empirical ones, which for
n = 3 are piecewise linear with knots at q = 0, 0.5, 1.

    eps_min = clip(eps + sigma_hat / c * z_{1-alpha}, 0, 1),
    c = sqrt(n_a n_b / (n_a + n_b)),
    sigma_hat = sd of c * (bootstrapped eps - eps)

The correction is ADDED, not subtracted: eps_min is an upper confidence bound,
so uncertainty must make dominance harder to claim. Subtracting it inverts the
method -- it drives eps_min to 0 exactly when the estimate is least reliable,
and would report the +0.10 domain-tagging difference as strong dominance.

Two independent implementations of the violation ratio are kept and checked
against each other on every comparison (skip with `--no-verify`): a grid
trapezoid, which is what the reference implementation does and keeps our numbers
comparable to published ones, and an exact piecewise-quadratic integral, which
has no discretisation error. They agree to ~1e-6 here. The exact one also makes
the plan's hand-check on three points something the code performs rather than
something a human does once and forgets.

The caveat that must ship with the numbers
------------------------------------------
Dror et al. recommend n >= 5 scores per system, and we have 3. The bootstrap
that produces sigma_hat is resampling three points, so eps_min is loose and its
own uncertainty is large. It corroborates the power analysis; it does not
replace it. Read the ordering of the six comparisons, not the third decimal.

    python scripts/aso.py
    python scripts/aso.py --n-boot 5000 --alpha 0.05
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sig_common as S


# ------------------------------------------------------- violation ratio ----
def quantile_curve(scores, qs):
    """Linear-interpolated empirical quantile function, evaluated at `qs`."""
    return np.quantile(np.asarray(scores, dtype=np.float64), qs, method="linear")


def violation_ratio_grid(scores_a, scores_b, dt=0.001):
    """
    Trapezoid rule on a uniform grid -- the reference implementation's approach.

    `dq > 0` marks the region where B's quantile exceeds A's, i.e. where A fails
    to dominate.
    """
    qs = np.arange(0.0, 1.0 + dt, dt)
    dq = quantile_curve(scores_b, qs) - quantile_curve(scores_a, qs)
    denom = np.trapezoid(dq ** 2, qs)
    if denom <= 0:
        return 0.5          # identical distributions: neither dominates
    return float(np.trapezoid(np.where(dq > 0, dq, 0.0) ** 2, qs) / denom)


def violation_ratio_exact(scores_a, scores_b):
    """
    The same integral in closed form.

    Both quantile functions are piecewise linear with knots at i/(n-1), so their
    difference is too, and the integrand dq^2 is piecewise quadratic. On a
    segment of width L where dq runs linearly from u to v,

        int dq^2 = L (u^2 + uv + v^2) / 3

    and if u and v straddle zero the segment is split at the crossing so that
    only the positive part contributes to the numerator. Exact, no grid.
    """
    a = np.sort(np.asarray(scores_a, dtype=np.float64))
    b = np.sort(np.asarray(scores_b, dtype=np.float64))
    if len(a) != len(b):
        raise ValueError("exact form assumes equal sample sizes")
    n = len(a)
    knots = np.linspace(0.0, 1.0, n)
    d = b - a                                    # dq at each knot

    def seg_int(u, v, L):
        return L * (u * u + u * v + v * v) / 3.0

    num = den = 0.0
    for i in range(n - 1):
        u, v, L = d[i], d[i + 1], knots[i + 1] - knots[i]
        den += seg_int(u, v, L)
        if u >= 0 and v >= 0:
            num += seg_int(u, v, L)
        elif u <= 0 and v <= 0:
            pass
        else:
            # straddles zero: split at the root, keep the positive piece
            t = u / (u - v)                      # fraction of the segment
            if u > 0:
                num += seg_int(u, 0.0, L * t)
            else:
                num += seg_int(0.0, v, L * (1 - t))
    if den <= 0:
        return 0.5
    return float(num / den)


# ------------------------------------------------------------- eps_min -----
def aso(scores_a, scores_b, n_boot, rng, alpha=0.05):
    """
    Returns (eps_min, eps_hat). `eps_min` is the confidence-corrected bound;
    `eps_hat` is the raw violation ratio.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    na, nb = len(a), len(b)
    eps_hat = violation_ratio_grid(a, b)

    const = np.sqrt(na * nb / (na + nb))
    samples = np.empty(n_boot)
    for i in range(n_boot):
        samples[i] = violation_ratio_grid(rng.choice(a, na, replace=True),
                                          rng.choice(b, nb, replace=True))
    sigma_hat = float(np.std(const * (samples - eps_hat), ddof=1))
    # eps_min must be an UPPER confidence bound on the violation ratio: more
    # uncertainty has to make dominance harder to claim, not easier. Adding the
    # correction is what makes the n=3 caveat bite -- with three points sigma_hat
    # is large, eps_min is pushed toward 1, and ASO correctly declines to call
    # comparisons that the raw ratio would call dominant.
    eps_min = eps_hat + (sigma_hat / const) * st.norm.ppf(1 - alpha)
    return float(np.clip(eps_min, 0.0, 1.0)), float(eps_hat)


def verdict(eps_min, eps_min_rev):
    """
    Read BOTH bounds. eps_min is an upper bound on how far A is from dominating
    B; a value above 0.5 says only that A-over-B cannot be claimed, NOT that B
    is better. Claiming B requires the reverse bound to fall below 0.5 in its
    own right, and at n = 3 both bounds are usually above 0.5, which is the
    correct answer of "no claim either way".
    """
    if eps_min < 0.2:
        return "A better (strong)"
    if eps_min_rev < 0.2:
        return "B better (strong)"
    if eps_min < 0.5:
        return "A better (weak)"
    if eps_min_rev < 0.5:
        return "B better (weak)"
    return "no claim"


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20260827)
    ap.add_argument("--out-dir", default=S.OUT_DIR)
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the grid-vs-exact cross-check")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = S.ensure_out_dir(args.out_dir)

    print("loading predictions...", file=sys.stderr)
    corpus = S.Corpus()
    if corpus.check_headers():
        sys.exit("recomputed chrF disagrees with headers; stop.")
    print(f"  {corpus.n} sentences\n", file=sys.stderr)

    n_seeds = len(corpus.seeds)
    if n_seeds < 5:
        print(f"NOTE: ASO is recommended at n >= 5 scores per system; this study "
              f"has {n_seeds}.\n      Treat eps_min as corroboration of the power "
              f"analysis, not as a test.\n", file=sys.stderr)

    rows, worst = [], 0.0
    for key, a, b, paired, _why in S.COMPARISONS:
        sa, sb = corpus.scores_by_seed(a), corpus.scores_by_seed(b)
        eps_min, eps_hat = aso(sa, sb, args.n_boot, rng, args.alpha)
        rev_min, rev_hat = aso(sb, sa, args.n_boot, rng, args.alpha)

        if not args.no_verify:
            exact = violation_ratio_exact(sa, sb)
            worst = max(worst, abs(exact - eps_hat))

        rows.append({
            "comparison": S.COMPARISON_LABELS[key],
            "key": key,
            "system_a": S.SYSTEM_LABELS[a],
            "system_b": S.SYSTEM_LABELS[b],
            "delta_chrf": round(float(sa.mean() - sb.mean()), 3),
            "scores_a": " ".join(f"{v:.2f}" for v in sa),
            "scores_b": " ".join(f"{v:.2f}" for v in sb),
            "violation_ratio": round(eps_hat, 4),
            "eps_min_a_over_b": round(eps_min, 4),
            "eps_min_b_over_a": round(rev_min, 4),
            "verdict": verdict(eps_min, rev_min),
        })

    _write_csv(os.path.join(out_dir, "aso.csv"), rows)

    print(f"Almost Stochastic Order, alpha={args.alpha}, {args.n_boot} bootstrap "
          f"samples, n={n_seeds} scores per system\n")
    print(f"{'comparison':<26} {'delta':>7} {'eps':>7} {'eps_min':>8} "
          f"{'eps_min rev':>12}  {'reading':<20}")
    print("-" * 90)
    for r in rows:
        print(f"{r['comparison']:<26} {r['delta_chrf']:>+7.2f} "
              f"{r['violation_ratio']:>7.3f} {r['eps_min_a_over_b']:>8.3f} "
              f"{r['eps_min_b_over_a']:>12.3f}  {r['verdict']:<20}")
    print()
    print("  eps      = violation ratio, the share of the squared quantile gap")
    print("             running against A. 0 = A dominates, 1 = B dominates.")
    print("  eps_min  = confidence-corrected bound. < 0.5 supports 'A better',")
    print("             < 0.2 is the threshold for a strong claim.")
    print("  A bound above 0.5 means 'A better' cannot be claimed -- it does NOT")
    print("  mean B is better; that needs the reverse bound below 0.5 on its own.")
    claimed = [r["comparison"] for r in rows if r["verdict"] != "no claim"]
    print(f"  some claim supported: "
          f"{', '.join(claimed) if claimed else 'none of the six'}")
    print(f"  no claim either way:  "
          f"{len(rows) - len(claimed)}/{len(rows)}")
    print(f"  NOTE n={n_seeds} < 5: eps_min is loose. Corroboration, not a test.")

    if not args.no_verify:
        ok = worst < 1e-4
        print(f"\nVERIFY grid vs exact piecewise integral: max |difference| = "
              f"{worst:.2e}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            sys.exit(1)


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
