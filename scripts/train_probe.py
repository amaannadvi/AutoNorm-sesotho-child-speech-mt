"""
Measure overfitting in the metric that matters: chrF on TRAINING data vs chrF on
held-out data, scored under identical conditions.

Rising eval *loss* is a weak overfitting signal for generation — a model that
merely grows more confident about outputs it was already producing loses a lot of
cross-entropy while its generated text (and so chrF) is unchanged. The direct
analogue of the train-loss/eval-loss gap is therefore the **train-chrF /
eval-chrF gap**, which this script measures.

Both samples use the SAME size, the SAME seed and the SAME decode settings, so
the difference is attributable to seen-vs-unseen data and nothing else. Comparing
a training probe against a headline test score would confound sample size and
decode width.

    python scripts/train_probe.py --model-path outputs/byt5-base-finetuned/best --n 500

A large positive gap (train >> held-out) means the model has memorised training
data. A small gap means it is generalising, whatever the loss curve says.
"""

import argparse
import os
import random
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import sacrebleu
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines, assert_aligned

TASK_PREFIX = "translate Sesotho to English: "
MAX_INPUT_LEN = 256
MAX_TARGET_LEN = 256


def sample_split(data_dir, split, n, seed):
    st = read_lines(os.path.join(data_dir, f"{split}.st"))
    en = read_lines(os.path.join(data_dir, f"{split}.en"))
    assert_aligned(st, en, split)
    pairs = [(s, e) for s, e in zip(st, en) if s and e]
    rng = random.Random(seed)
    return rng.sample(pairs, min(n, len(pairs)))


def translate(pairs, model, tokenizer, device, beams, batch_size):
    preds = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            enc = tokenizer([TASK_PREFIX + s for s, _ in batch],
                            return_tensors="pt", truncation=True,
                            max_length=MAX_INPUT_LEN, padding=True).to(device)
            out = model.generate(**enc, max_new_tokens=MAX_TARGET_LEN, num_beams=beams)
            preds.extend(t.strip() for t in
                         tokenizer.batch_decode(out, skip_special_tokens=True))
            print(f"    {min(i + batch_size, len(pairs))}/{len(pairs)}", end="\r")
    print(" " * 30, end="\r")
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True, help="a trained best/ directory")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--held-out", default="val", choices=["val", "test"],
                    help="which held-out split to compare against (default val, "
                         "so the test set stays untouched)")
    ap.add_argument("--n", type=int, default=500, help="sample size for BOTH splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--beams", type=int, default=1, help="1 = greedy (sweep optimum)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"model  : {args.model_path}")
    print(f"device : {device}  | n={args.n} per split | beams={args.beams}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path).to(device)
    model.generation_config.max_length = None
    model.eval()

    chrf = sacrebleu.CHRF()
    results = {}
    for split in ("train", args.held_out):
        pairs = sample_split(args.data_dir, split, args.n, args.seed)
        print(f"\n  scoring {split} (n={len(pairs)}) ...")
        preds = translate(pairs, model, tokenizer, device, args.beams, args.batch_size)
        refs = [e for _, e in pairs]
        results[split] = chrf.corpus_score(preds, [refs]).score

    tr, ho = results["train"], results[args.held_out]
    gap = tr - ho
    print("\n" + "=" * 58)
    print("OVERFITTING PROBE (matched n, seed and decode)")
    print("=" * 58)
    print(f"  chrF on TRAIN sample     : {tr:.2f}")
    print(f"  chrF on {args.held_out.upper():<4s} (held out)   : {ho:.2f}")
    print(f"  gap (train - held out)   : {gap:+.2f} chrF")
    if gap > 10:
        print("  -> LARGE gap: the model is reproducing training data.")
    elif gap > 4:
        print("  -> Moderate gap: some memorisation; check the seen/unseen split.")
    else:
        print("  -> Small gap: generalising well, whatever the loss curve says.")
    print("=" * 58)
    print("Note: some gap is expected here even without harmful overfitting — the")
    print("CHILDES train and held-out splits share verbatim short utterances (see")
    print("data/SPLIT.md). Compare gaps ACROSS epochs/models, not against zero.")


if __name__ == "__main__":
    main()
