#!/usr/bin/env python
"""Decoding-hyperparameter sweep for RQ3.

Scores a TRAINED model on a held-out set (default: CHILDES val) under a grid of
decoding settings -- num_beams x length_penalty x no_repeat_ngram_size -- and
reports chrF per config, so the best decode is picked on VAL (never test) and
applied once at final eval. Tuning on val is what keeps the reported test numbers
honest.

Each config is one full generation pass; only num_beams changes the cost much, so
a val subset (--limit) keeps the whole grid to minutes. length_penalty / min-max
length / no_repeat_ngram_size are ~free to vary.

Usage:
  python scripts/decode_sweep.py \
      --model-path outputs/byt5-base-finetuned-seed42/best \
      --data-dir data --split val --limit 500 \
      --beams 1,4,5,8 --length-penalties 0.6,0.8,1.0,1.2 --no-repeat 0,3
"""
import argparse
import itertools
import os
import random
import sys

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu.metrics import CHRF

# Reuse the byte-safe decode used by evaluate.py when available.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from common import safe_decode  # type: ignore
except Exception:  # pragma: no cover - fallback if common changes
    def safe_decode(out, tok):
        return tok.batch_decode(out, skip_special_tokens=True)

SRC_LANG, TGT_LANG = "st", "en"
TASK_PREFIX = "translate Sesotho to English: "
MAX_INPUT_LEN, MAX_TARGET_LEN = 256, 256


def load_pairs(src, tgt, limit, seed=42):
    with open(src, encoding="utf-8") as f:
        s = [l.rstrip("\n") for l in f]
    with open(tgt, encoding="utf-8") as f:
        t = [l.rstrip("\n") for l in f]
    if len(s) != len(t):
        raise SystemExit(f"length mismatch: {src}={len(s)} vs {tgt}={len(t)}")
    if limit and limit < len(s):
        # RANDOM subset, not the first N. The splits are not shuffled, so a head
        # slice can land on one source file / one child / one age band and is not
        # representative of the split. Seeded so the grid is reproducible and every
        # config in a run is scored on exactly the same sentences.
        idx = sorted(random.Random(seed).sample(range(len(s)), limit))
        s, t = [s[i] for i in idx], [t[i] for i in idx]
    return s, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="trained model dir (…/best)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--limit", type=int, default=500, help="score first N pairs (0 = all)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--beams", default="1,4,5,8")
    ap.add_argument("--length-penalties", default="0.6,0.8,1.0,1.2")
    ap.add_argument("--no-repeat", default="0,3")
    args = ap.parse_args()

    beams = [int(x) for x in args.beams.split(",")]
    lps = [float(x) for x in args.length_penalties.split(",")]
    nrs = [int(x) for x in args.no_repeat.split(",")]

    src = f"{args.data_dir}/{args.split}.{SRC_LANG}"
    tgt = f"{args.data_dir}/{args.split}.{TGT_LANG}"
    sources, refs = load_pairs(src, tgt, args.limit or None)
    n_cfg = len(beams) * len(lps) * len(nrs)
    print(f"model={args.model_path}  split={args.split}  n={len(sources)}  "
          f"grid={len(beams)}x{len(lps)}x{len(nrs)}={n_cfg} configs", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path).to(device).eval()
    model.generation_config.max_length = None

    chrf = CHRF()
    prefixed = [TASK_PREFIX + s for s in sources]

    def gen(beam, lp, nr):
        preds = []
        with torch.no_grad():
            for i in range(0, len(prefixed), args.batch_size):
                batch = prefixed[i:i + args.batch_size]
                enc = tok(batch, return_tensors="pt", truncation=True,
                          max_length=MAX_INPUT_LEN, padding=True).to(device)
                # NOTE: do NOT pass early_stopping here. evaluate.py calls
                # generate() with num_beams only, so beam search runs with the
                # generation_config default early_stopping=False. The first
                # version of this script forced early_stopping=True for beams>1,
                # which made every beam row a configuration production never
                # runs -- the sweep then "found" greedy ~2.3 chrF ahead, and the
                # full-test re-eval (job 1128491) showed the opposite on all 11
                # cells. Keep this call identical to evaluate.py's apart from the
                # dimensions actually being swept, so (beams=4, lp=1.0, nr=0)
                # reproduces production exactly and the grid has a true baseline.
                out = model.generate(
                    **enc, max_new_tokens=MAX_TARGET_LEN,
                    num_beams=beam, length_penalty=lp,
                    no_repeat_ngram_size=nr,
                )
                preds.extend(p.strip() for p in safe_decode(out, tok))
        return preds

    results = []
    for beam, lp, nr in itertools.product(beams, lps, nrs):
        score = chrf.corpus_score(gen(beam, lp, nr), [refs]).score
        results.append((score, beam, lp, nr))
        print(f"  beams={beam} lp={lp} no_repeat={nr}  chrF={score:.2f}", flush=True)

    results.sort(reverse=True)
    print(f"\n==== top configs by chrF ({args.split}, n={len(sources)}) ====")
    for score, beam, lp, nr in results[:10]:
        print(f"  chrF={score:.2f}  num_beams={beam} length_penalty={lp} no_repeat_ngram_size={nr}")
    best = results[0]
    print(f"\nBEST: chrF={best[0]:.2f}  num_beams={best[1]} "
          f"length_penalty={best[2]} no_repeat_ngram_size={best[3]}")
    print("Apply the best config in evaluate.py's generate() for the final TEST run.")


if __name__ == "__main__":
    main()
