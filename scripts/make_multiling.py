"""
Assemble a MULTI-DIRECTION training corpus for NLLB from bilingual sources.

Why
---
NLLB selects languages with special tokens, so one model can be trained on
several directions at once. That is what makes an af<->en<->st system a single
model rather than a pipeline: given af->en and en->st supervision, the shared
representation supports af->st directly, with no pivot at inference.

Output contract (read by train.py with MULTILINGUAL=1)
------------------------------------------------------
    train.src / train.tgt          text, one pair per line
    train.srclang / train.tgtlang  NLLB code per line, aligned with the text
    val.st / val.en                the TARGET task only -- Sesotho child speech
    test.st / test.en              likewise

Validation deliberately stays single-direction. Model selection must track
Sesotho child translation; averaging over directions would let a strong af->en
mask a weak st->en, which is the one thing the run exists to measure.

Directions are added in both orders by default (--both-ways). Reverse directions
cost nothing extra in data and generally help the shared representation, but
en->st and en->af are not themselves evaluated here.

    python scripts/make_multiling.py --out data/multiling_v1 \
        --pair data:st:sot_Latn:en:eng_Latn \
        --pair data/afrikaans_childes:af:afr_Latn:en:eng_Latn
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines, write_lines, sha256_file

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def load_pairs(d, split, sext, text):
    sp = os.path.join(d, f"{split}.{sext}")
    tp = os.path.join(d, f"{split}.{text}")
    if not (os.path.isfile(sp) and os.path.isfile(tp)):
        return []
    src, tgt = read_lines(sp), read_lines(tp)
    if len(src) != len(tgt):
        sys.exit(f"misaligned {sp} ({len(src)}) vs {tp} ({len(tgt)})")
    return [(s, t) for s, t in zip(src, tgt) if s.strip() and t.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pair", action="append", required=True,
                    help="DIR:SRCEXT:SRCCODE:TGTEXT:TGTCODE, e.g. "
                         "data:st:sot_Latn:en:eng_Latn")
    ap.add_argument("--both-ways", action="store_true", default=True,
                    help="also add the reverse of every pair (default on)")
    ap.add_argument("--one-way", dest="both_ways", action="store_false")
    ap.add_argument("--eval-dir", default="data",
                    help="corpus supplying val/test -- the target task")
    ap.add_argument("--cap", type=int, default=0,
                    help="max pairs taken per direction (0 = all). Use to stop "
                         "one large corpus swamping the others.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = []          # (src_text, tgt_text, src_code, tgt_code)
    summary = []
    for spec in args.pair:
        parts = spec.split(":")
        if len(parts) != 5:
            sys.exit(f"--pair needs DIR:SRCEXT:SRCCODE:TGTEXT:TGTCODE, got {spec!r}")
        d, sext, scode, text, tcode = parts
        pairs = load_pairs(d, "train", sext, text)
        if not pairs:
            sys.exit(f"no training pairs found in {d} ({sext}/{text})")
        if args.cap and len(pairs) > args.cap:
            pairs = random.Random(args.seed).sample(pairs, args.cap)
        for s, t in pairs:
            rows.append((s, t, scode, tcode))
        summary.append((f"{scode}->{tcode}", len(pairs), d))
        if args.both_ways:
            for s, t in pairs:
                rows.append((t, s, tcode, scode))
            summary.append((f"{tcode}->{scode}", len(pairs), d + " (reversed)"))

    random.Random(args.seed).shuffle(rows)

    os.makedirs(args.out, exist_ok=True)
    write_lines(os.path.join(args.out, "train.src"), [r[0] for r in rows])
    write_lines(os.path.join(args.out, "train.tgt"), [r[1] for r in rows])
    write_lines(os.path.join(args.out, "train.srclang"), [r[2] for r in rows])
    write_lines(os.path.join(args.out, "train.tgtlang"), [r[3] for r in rows])

    # val/test copied verbatim from the target task, so scores stay directly
    # comparable with every single-direction run in the project.
    for split in ("val", "test"):
        for ext in ("st", "en"):
            src = os.path.join(args.eval_dir, f"{split}.{ext}")
            if os.path.isfile(src):
                write_lines(os.path.join(args.out, f"{split}.{ext}"), read_lines(src))

    print(f"wrote {args.out}/  {len(rows):,d} training pairs")
    for name, n, src in summary:
        print(f"  {name:22s} {n:>7,d}  from {src}")

    with open(os.path.join(args.out, "SPLIT.md"), "w", encoding="utf-8") as f:
        f.write(f"# Multi-direction corpus: {args.out}\n\n")
        f.write("Built by `scripts/make_multiling.py` for NLLB multi-direction\n")
        f.write("training (train.py with MULTILINGUAL=1).\n\n## Directions\n\n")
        for name, n, src in summary:
            f.write(f"- `{name}` {n:,d} pairs from {src}\n")
        f.write(f"\nTotal {len(rows):,d} training pairs. Seed {args.seed}.\n\n")
        f.write("## Evaluation\n\nval/test are copied verbatim from "
                f"`{args.eval_dir}` (Sesotho child speech, sot_Latn->eng_Latn).\n")
        f.write("Model selection tracks the target task only, not an average\n")
        f.write("over directions.\n\n## Files\n\n")
        for n in ("train.src", "train.tgt", "train.srclang", "train.tgtlang"):
            p = os.path.join(args.out, n)
            f.write(f"- `{n}` `sha256:{sha256_file(p)[:16]}`\n")


if __name__ == "__main__":
    main()
