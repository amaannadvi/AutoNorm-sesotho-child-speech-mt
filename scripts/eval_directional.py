"""
Score one multi-direction NLLB checkpoint in every direction it was trained on (A2).

Question
--------
Multi-direction training produces a single model claimed to be trilingual. That
claim is only meaningful if the model is competent in more than the one direction
it was selected on: model selection during training tracked sot_Latn->eng_Latn
only (the target task), so the other three directions were never optimised for
and have never been measured.

What can and cannot be scored
-----------------------------
Four of the six directions have references:

    sot->eng   data/test.{st,en}                 3,478
    eng->sot   the same pair, reversed           3,478
    afr->eng   data/afrikaans_childes/test.*     1,572
    eng->afr   the same pair, reversed           1,572

afr<->sot CANNOT be scored. No Afrikaans-Sesotho parallel data exists in the
project, and the two child corpora contain unrelated sentences, so no pivot
alignment can be constructed either. Those directions can only be inspected
qualitatively, and the write-up must say so -- it is the direction a
"trilingual" claim most invites scrutiny on.

Note the asymmetry when reading results: the Sesotho side is child-produced
speech, the Afrikaans side is child-DIRECTED investigator speech (the Southwood
%eng tier translates the adult's turns, not the child's). afr->eng being easier
than sot->eng would therefore be expected from register alone and is not
evidence about the languages.

    python scripts/eval_directional.py --model outputs/uct/outputs/nllb-200-distilled-600M-multiling-v2-seed42/best
"""
import argparse
import os
import subprocess
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# (tag, data_dir, src_ext, tgt_ext, src_code, tgt_code)
DIRECTIONS = [
    ("st2en", "data",                   "st", "en", "sot_Latn", "eng_Latn"),
    ("en2st", "data",                   "en", "st", "eng_Latn", "sot_Latn"),
    ("af2en", "data/afrikaans_childes", "af", "en", "afr_Latn", "eng_Latn"),
    ("en2af", "data/afrikaans_childes", "en", "af", "eng_Latn", "afr_Latn"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the checkpoint's best/ dir")
    ap.add_argument("--slug", default="nllb-200-distilled-600M")
    ap.add_argument("--condition", default="multiling-v2")
    ap.add_argument("--run-tag", default="seed42")
    ap.add_argument("--beams", default="4")
    ap.add_argument("--batch", default="8")
    ap.add_argument("--only", default=None, help="comma-separated tags to run")
    args = ap.parse_args()

    if not os.path.isfile(os.path.join(args.model, "config.json")):
        sys.exit(f"no checkpoint at {args.model}")

    wanted = set(args.only.split(",")) if args.only else None
    for tag, ddir, sx, tx, sc, tc in DIRECTIONS:
        if wanted and tag not in wanted:
            continue
        if not (os.path.isfile(f"{ddir}/test.{sx}") and os.path.isfile(f"{ddir}/test.{tx}")):
            print(f"[{tag}] SKIP - missing {ddir}/test.{sx} or test.{tx}")
            continue

        env = dict(os.environ)
        env.update({
            "MODEL_PATH": args.model,
            "MODEL_SLUG": args.slug,
            "CONDITION": args.condition,
            "RUN_TAG": args.run_tag,
            "DIR_TAG": tag,
            "DATA_DIR": ddir,
            "SRC_LANG": sx,
            "TGT_LANG": tx,
            "NLLB_SRC_CODE": sc,
            "NLLB_TGT_CODE": tc,
            "NUM_BEAMS": args.beams,
            "EVAL_BATCH_SIZE": args.batch,
        })
        # DOMAIN_TAGS must not leak in from the caller: these checkpoints were
        # trained untagged, and a stray tag would prefix every source with text
        # the model never saw.
        env.pop("DOMAIN_TAGS", None)

        print(f"\n=== {tag}: {sc} -> {tc}  ({ddir}/test.{sx} -> test.{tx}) ===")
        r = subprocess.run([sys.executable, "-u", "scripts/evaluate.py"],
                           env=env, capture_output=True, text=True, encoding="utf-8")
        out = (r.stdout or "") + (r.stderr or "")
        # Surface the two lines that prove the run was configured as intended.
        for line in out.splitlines():
            if "NLLB mode" in line or line.startswith(("BLEU   :", "chrF   :", "chrF++ :")):
                print("   " + line.strip())
        if r.returncode != 0:
            print(f"   !! exit {r.returncode}")
            print("   " + "\n   ".join(out.strip().splitlines()[-6:]))


if __name__ == "__main__":
    main()
