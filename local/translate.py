"""
Demo / inference for the fine-tuned byt5-base Sesotho -> English model.

Loads outputs/byt5-base-finetuned/best (the model trained this project) and
translates Sesotho text to English. Three ways to use it:

    # 1. One-off from the command line
    python local\\translate.py "Dumela, u phela joang?"

    # 2. A whole file, one Sesotho sentence per line
    python local\\translate.py --file data\\test.st

    # 3. Interactive: type a sentence, get a translation, repeat (Ctrl+C to quit)
    python local\\translate.py

MODEL_PATH overrides which model is loaded (defaults to the local best/).
Runs on GPU if one is visible, otherwise CPU (fine for a handful of sentences).
"""
import argparse
import os
import sys

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_PATH  = os.environ.get("MODEL_PATH", "outputs/byt5-base-finetuned/best")
TASK_PREFIX = "translate Sesotho to English: "   # must match training (train.py)
MAX_LEN     = 256
NUM_BEAMS   = 4                                   # matches the reported eval


def translate(texts, tokenizer, model, device):
    """Translate a list of Sesotho strings; returns a list of English strings."""
    inputs = [TASK_PREFIX + t.strip() for t in texts]
    enc = tokenizer(inputs, return_tensors="pt", padding=True,
                    truncation=True, max_length=MAX_LEN).to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_LEN, num_beams=NUM_BEAMS)
    return [s.strip() for s in tokenizer.batch_decode(out, skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser(description="Translate Sesotho to English with the fine-tuned byt5-base.")
    ap.add_argument("text", nargs="*", help="Sesotho text to translate (quote it).")
    ap.add_argument("--file", help="Translate each line of this file.")
    args = ap.parse_args()

    if not os.path.isdir(MODEL_PATH):
        sys.exit(f"No model at {MODEL_PATH}. Train first (local\\run_full.ps1) "
                 f"or set MODEL_PATH to a model directory.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_PATH} on {device}...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device).eval()

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        for src, hyp in zip(lines, translate(lines, tokenizer, model, device)):
            print(f"ST: {src}\nEN: {hyp}\n")
        return

    if args.text:
        src = " ".join(args.text)
        print(translate([src], tokenizer, model, device)[0])
        return

    # Interactive
    print("Sesotho -> English. Type a sentence, or Ctrl+C to quit.", file=sys.stderr)
    try:
        while True:
            src = input("ST> ").strip()
            if src:
                print(f"EN> {translate([src], tokenizer, model, device)[0]}")
    except (KeyboardInterrupt, EOFError):
        print(file=sys.stderr)


if __name__ == "__main__":
    main()
