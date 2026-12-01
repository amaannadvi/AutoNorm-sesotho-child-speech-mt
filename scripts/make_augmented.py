"""
Build an AUGMENTED training corpus that mixes child (CHILDES) and adult
(Autshumato) parallel data, for the RQ3 domain-adaptation experiments.

Why mix at all
--------------
Adult-only training transfers badly to child speech (~24-27 chrF vs ~63 for
in-domain CHILDES). The two corpora differ on two axes at once:

    median length   CHILDES  4 words   |  Autshumato 20 words
    utterances <4w  CHILDES 40.6%      |  Autshumato  1.0%
    CHILDES Sesotho vocabulary covered by Autshumato:
        26.8% of TYPES but 88.0% of TOKENS

So the adult corpus supplies plenty of common-word evidence but almost none of
the child-specific vocabulary, and it teaches the model to emit long formal
sentences.

Two mixing modes
----------------
**Ratio mode (default)** — AUGMENTATION. Keep the whole child corpus and
add adult pairs on top. Answers "does adding adult data help?". Two knobs:

    --max-adult-len   drop adult pairs longer than N words on either side,
                      which is the cheapest way to close the register gap
    --ratio           how many adult pairs to add per child pair

**Word-budget mode (`--child-frac`)** — SUBSTITUTION. Hold the total
training size fixed at a source-word budget (default: the child corpus's own
word count) and vary only the composition. Answers the sharper question, "word
for word, is adult data worth as much as child data?".

    --child-frac      fraction of the budget drawn from the child corpus.
                      0.75 => 75/25 child:adult BY WORDS.
    --budget-words    override the budget (default = child train word count)

Mixing is by WORDS, not utterances, because utterance counts are not comparable
across the two corpora: the CHILDES median utterance is 4 words and the
Autshumato median is 20, so a nominally 50/50 split by utterance count is really
about 18/82 by content.

Note what substitution costs: every --child-frac below 1.0 DISCARDS child data.
That is the price of a controlled curve, and it is why the two modes coexist
rather than one replacing the other.

Self-contained output
---------------------
The output directory gets its OWN val/test, copied byte-for-byte from the child
corpus. Two reasons: (1) early stopping and the reported score must be measured
on child speech, which is the task; (2) hpc/uct/submit_multi.slurm's
contamination guard requires TRAIN_DATA == EVAL_DATA for any CHILDES-derived
corpus, and copying satisfies it honestly rather than bypassing it. Because the
test file is identical to data/test.*, scores are directly comparable to the
in-domain baseline.

A `train.domain` label file is written alongside train.st/train.en, one label
per line (`child` or `adult`), in the same shuffled order. The domain-tagging
experiment cannot be run without it, and reconstructing it after the
fact would mean re-deriving which pairs came from where — fragile, given the
sampling is a seeded shuffle.

Only the child TRAIN split is ever mixed in, so no test material leaks.

    # ratio mode
    python scripts/make_augmented.py --out data/mixed_short --max-adult-len 10 --ratio 0.5

    # word-budget mode: 75/25 child:adult by words
    python scripts/make_augmented.py --out data/mix_c75a25 --child-frac 0.75
"""

import argparse
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines, write_lines, sha256_file, assert_aligned

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def load_pairs(d, split):
    st = read_lines(os.path.join(d, f"{split}.st"))
    en = read_lines(os.path.join(d, f"{split}.en"))
    assert_aligned(st, en, f"{d}/{split}")
    return [(s, e) for s, e in zip(st, en) if s.strip() and e.strip()]


def length_filter(pairs, max_len):
    """Keep pairs whose BOTH sides are at most max_len whitespace tokens."""
    if not max_len:
        return pairs, 0
    kept = [(s, e) for s, e in pairs
            if len(s.split()) <= max_len and len(e.split()) <= max_len]
    return kept, len(pairs) - len(kept)


def count_words(pairs):
    """Total whitespace tokens on the SOURCE (Sesotho) side."""
    return sum(len(s.split()) for s, _ in pairs)


def take_words(pairs, budget, seed):
    """
    Greedy sample over a seeded shuffle until the source-word budget is met.

    Each side gets its OWN Random(seed) so that a given (seed, corpus, budget)
    always yields the same sample regardless of what the other side did — the
    child sample at --child-frac 0.75 does not depend on how much adult data was
    drawn. Overshoot is at most the length of the final pair, and the actual
    word count is returned so SPLIT.md can record it.
    """
    if budget <= 0:
        return [], 0
    pool = list(pairs)
    random.Random(seed).shuffle(pool)
    out, words = [], 0
    for p in pool:
        if words >= budget:
            break
        out.append(p)
        words += len(p[0].split())
    if words < budget:
        print(f"NOTE: pool exhausted at {words:,d} of {int(budget):,d} requested "
              f"source words ({len(out):,d} pairs) — using all of it.")
    return out, words


def describe(pairs, label):
    lens = sorted(len(s.split()) for s, _ in pairs)
    if not lens:
        print(f"  {label:<28s} EMPTY")
        return
    n = len(lens)
    short = sum(1 for x in lens if x < 4) / n * 100
    print(f"  {label:<28s} n={n:>7,d}  median={lens[n // 2]:>3d}  "
          f"mean={sum(lens) / n:5.1f}  <4w={short:5.1f}%")


def coverage(child_pairs, adult_pairs):
    """
    How much of the child vocabulary the ADULT portion reinforces.

    Measured against the adult side only — the child data trivially covers
    itself, so mixing it in would just report 100%. Types and tokens are both
    reported because they say different things: the adult corpus covers most
    child TOKENS (common function words) but few child TYPES (child-specific
    vocabulary is simply absent from government and magazine text).
    """
    child_types = Counter(w.lower() for s, _ in child_pairs for w in s.split())
    pool = set(w.lower() for s, _ in adult_pairs for w in s.split())
    if not child_types:
        return 0.0, 0.0
    types = sum(1 for w in child_types if w in pool) / len(child_types) * 100
    tokens = (sum(c for w, c in child_types.items() if w in pool)
              / sum(child_types.values()) * 100)
    return types, tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output corpus directory")
    ap.add_argument("--child-dir", default="data")
    ap.add_argument("--adult-dir", default="data/autshumato")
    ap.add_argument("--max-adult-len", type=int, default=0,
                    help="drop adult pairs longer than N words on either side "
                         "(0 = keep all). 10 keeps ~18%% of Autshumato.")
    ap.add_argument("--ratio", type=float, default=1.0,
                    help="RATIO MODE: adult pairs added per child pair. 0.5 = "
                         "half as much adult as child; 0 = child only (control).")
    ap.add_argument("--child-repeat", type=int, default=1,
                    help="RATIO MODE: duplicate the child data K times before "
                         "mixing, to keep the child register dominant without "
                         "discarding adult data.")
    ap.add_argument("--child-frac", type=float, default=None,
                    help="WORD-BUDGET MODE: fraction of the source-word "
                         "budget drawn from the child corpus. 0.75 => 75/25 "
                         "child:adult by words. Selecting this switches modes.")
    ap.add_argument("--budget-words", type=int, default=None,
                    help="WORD-BUDGET MODE: total source words (default: the "
                         "child train split's own word count, so --child-frac 1 "
                         "reproduces the in-domain corpus exactly).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    word_budget_mode = args.child_frac is not None
    if word_budget_mode:
        if not 0.0 <= args.child_frac <= 1.0:
            sys.exit(f"--child-frac must be in [0, 1], got {args.child_frac}")
        # child-repeat duplicates data to a size the budget then overrides, so
        # the two knobs contradict each other outright rather than compose.
        if args.child_repeat != 1:
            sys.exit("--child-repeat is a ratio-mode knob; it has no meaning "
                     "under a fixed word budget. Drop one of the two.")
    elif args.budget_words is not None:
        sys.exit("--budget-words only applies in word-budget mode; pass "
                 "--child-frac as well.")

    rng = random.Random(args.seed)

    child = load_pairs(args.child_dir, "train")
    adult = load_pairs(args.adult_dir, "train")
    print(f"loaded child={len(child):,d} from {args.child_dir}"
          f"  adult={len(adult):,d} from {args.adult_dir}")

    adult_filtered, dropped = length_filter(adult, args.max_adult_len)
    if args.max_adult_len:
        print(f"length filter <= {args.max_adult_len} words: kept "
              f"{len(adult_filtered):,d} ({len(adult_filtered) / len(adult) * 100:.1f}%), "
              f"dropped {dropped:,d}")

    if word_budget_mode:
        budget = args.budget_words if args.budget_words else count_words(child)
        child_want = budget * args.child_frac
        adult_want = budget * (1.0 - args.child_frac)
        print(f"\nword budget: {int(budget):,d} source words  "
              f"(child {args.child_frac:.0%} = {int(child_want):,d}, "
              f"adult {1 - args.child_frac:.0%} = {int(adult_want):,d})")
        child_pool, child_words = take_words(child, child_want, args.seed)
        adult_sample, adult_words = take_words(adult_filtered, adult_want, args.seed)
    else:
        budget = None
        child_pool = child * args.child_repeat
        want = int(round(args.ratio * len(child_pool)))
        if want > len(adult_filtered):
            print(f"NOTE: requested {want:,d} adult pairs but only "
                  f"{len(adult_filtered):,d} available after filtering — using all.")
            adult_sample = list(adult_filtered)
        else:
            adult_sample = rng.sample(adult_filtered, want)
        child_words = count_words(child_pool)
        adult_words = count_words(adult_sample)

    # Domain labels ride along with the pairs so they survive the shuffle. The
    # tagging experiment reads them back per line.
    mixed = ([(s, e, "child") for s, e in child_pool]
             + [(s, e, "adult") for s, e in adult_sample])
    rng.shuffle(mixed)
    if not mixed:
        sys.exit("empty mixture — nothing to write. Check --child-frac/--ratio.")

    total_words = child_words + adult_words
    print("\ncomposition:")
    describe(child_pool, "child (selected)")
    describe(adult_sample, "adult (sampled)")
    describe([(s, e) for s, e, _ in mixed], "MIXED train")
    print(f"  words: child {child_words:,d} + adult {adult_words:,d} "
          f"= {total_words:,d}  "
          f"(child {child_words / total_words * 100:.1f}% BY WORDS)")
    print(f"  pairs: child {len(child_pool):,d} + adult {len(adult_sample):,d} "
          f"= {len(mixed):,d}  "
          f"(child {len(child_pool) / len(mixed) * 100:.1f}% by pairs)")

    cov_types, cov_tokens = coverage(child, adult_sample)
    print(f"  adult portion reinforces {cov_types:.1f}% of child source types, "
          f"{cov_tokens:.1f}% of tokens")

    os.makedirs(args.out, exist_ok=True)
    write_lines(os.path.join(args.out, "train.st"), [s for s, _, _ in mixed])
    write_lines(os.path.join(args.out, "train.en"), [e for _, e, _ in mixed])
    # Per-line provenance, aligned with train.st/train.en after the shuffle.
    write_lines(os.path.join(args.out, "train.domain"), [d for _, _, d in mixed])

    # val/test are copied verbatim from the child corpus: the task is child
    # speech, so both model selection and the reported score must be measured
    # there, and identical files keep scores comparable to the baseline.
    for split in ("val", "test"):
        for ext in ("st", "en"):
            src = os.path.join(args.child_dir, f"{split}.{ext}")
            write_lines(os.path.join(args.out, f"{split}.{ext}"), read_lines(src))

    manifest = os.path.join(args.out, "SPLIT.md")
    with open(manifest, "w", encoding="utf-8") as f:
        f.write(f"# Augmented corpus: {args.out}\n\n")
        f.write("Child (CHILDES) + adult (Autshumato) mixture for RQ3 domain\n"
                "adaptation. Built by `scripts/make_augmented.py`.\n\n")
        f.write("## Recipe\n\n")
        f.write(f"- mode            : {'word-budget' if word_budget_mode else 'ratio'}\n")
        f.write(f"- child-dir       : {args.child_dir}\n")
        f.write(f"- adult-dir       : {args.adult_dir}\n")
        f.write(f"- max-adult-len   : {args.max_adult_len or 'none'}\n")
        if word_budget_mode:
            f.write(f"- child-frac      : {args.child_frac}\n")
            f.write(f"- budget-words    : {int(budget):,d} "
                    f"({'explicit' if args.budget_words else 'child train word count'})\n")
        else:
            f.write(f"- ratio           : {args.ratio}\n")
            f.write(f"- child-repeat    : {args.child_repeat}\n")
        f.write(f"- seed            : {args.seed}\n\n")
        f.write("## Composition\n\n")
        f.write("Words are whitespace tokens on the SOURCE (Sesotho) side — the\n")
        f.write("quantity the mixture is balanced on. Pair counts are reported too\n")
        f.write("because equal words are not equal examples.\n\n")
        f.write(f"- child words used : {child_words:,d}\n")
        f.write(f"- adult words used : {adult_words:,d}\n")
        f.write(f"- train words      : {total_words:,d} "
                f"(child {child_words / total_words * 100:.1f}% by words)\n")
        f.write(f"- child pairs used : {len(child_pool):,d}"
                f"{'' if word_budget_mode else f' ({len(child):,d} unique x {args.child_repeat})'}"
                f" of {len(child):,d} available\n")
        f.write(f"- adult pairs used : {len(adult_sample):,d}\n")
        f.write(f"- train total      : {len(mixed):,d} pairs "
                f"(child {len(child_pool) / len(mixed) * 100:.1f}% by pairs)\n")
        f.write(f"- adult portion reinforces {cov_types:.1f}% of child source "
                f"types, {cov_tokens:.1f}% of tokens\n\n")
        f.write("## Provenance\n\n")
        f.write("val/test are copied verbatim from the child corpus, so scores are\n")
        f.write("directly comparable to the in-domain baseline and no test material\n")
        f.write("enters training (only the child TRAIN split is mixed).\n\n")
        f.write("`train.domain` carries one label (`child`/`adult`) per training\n")
        f.write("line, in the same order, for the domain-tagging experiment.\n\n")
        for name in ("train.st", "train.en", "train.domain",
                     "val.st", "val.en", "test.st", "test.en"):
            p = os.path.join(args.out, name)
            f.write(f"- `{name}` {len(read_lines(p)):,d} lines "
                    f"`sha256:{sha256_file(p)[:16]}`\n")

    print(f"\nwrote {args.out}/ (train/val/test + SPLIT.md)")


if __name__ == "__main__":
    main()
