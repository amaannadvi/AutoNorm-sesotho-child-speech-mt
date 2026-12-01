import os
import sys

# Quiet progress bars in non-interactive runs. setdefault so a caller that
# pipes output (the local run scripts) can turn the verbosity down — see the
# matching note in train.py.
if not sys.stdout.isatty():
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "info")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import sacrebleu
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- Config ----------------
# Mirrors the path derivation in train.py: MODEL_NAME selects which trained run
# to score, so `python scripts/evaluate.py` after a training run needs no
# arguments and cannot accidentally score a different model's checkpoint.
MODEL_NAME     = os.environ.get("MODEL_NAME", "google/byt5-base")
# Overridable for the same reason as in train.py: a local warm-start checkpoint
# path ends in /best, which is not a usable run name. Both scripts must agree,
# since MODEL_PATH below is derived from it.
MODEL_SLUG     = (os.environ.get("MODEL_SLUG", "").strip()
                  or MODEL_NAME.rstrip("/").split("/")[-1])
SMOKE_TEST     = os.environ.get("SMOKE_TEST") == "1"
# Experimental condition tag for the RQ3 matrix: `baseline` (zero-shot, no
# fine-tuning), `ft-autshumato` (adult->child transfer) or `ft-childes`
# (in-domain). It selects BOTH which trained run to score (folded into the
# output dir exactly like train.py) and the results filename, so the
# {model} x {condition} cells never collide. Empty by default -> `-finetuned`,
# which preserves the originally reported byt5-base paths.
CONDITION      = os.environ.get("CONDITION", "").strip()
_COND          = f"-{CONDITION}" if CONDITION else "-finetuned"
_COND_TAG      = f"_{CONDITION}" if CONDITION else ""
# Must mirror train.py's suffix, or the smoke test scores the real run's model
# (or fails to find one at all).
_SUFFIX        = f"{_COND}-smoke" if SMOKE_TEST else _COND
# Run tag: mirrors train.py so a seed / HP-sweep run is scored from its own dir
# and written to its own results file. Empty -> unchanged paths.
RUN_TAG        = os.environ.get("RUN_TAG", "").strip()
_RUNTAG        = f"-{RUN_TAG}" if RUN_TAG else ""
MODEL_PATH     = os.environ.get("MODEL_PATH", f"./outputs/{MODEL_SLUG}{_SUFFIX}{_RUNTAG}/best")
# Source/target sides. Overridable so ONE multi-direction NLLB checkpoint can be
# scored in every direction it was trained on (A2) -- e.g. SRC_LANG=en TGT_LANG=af
# reads test.en as source and test.af as reference. Defaults are the project's
# task (Sesotho->English), so every existing invocation is unchanged.
SRC_LANG       = os.environ.get("SRC_LANG", "st").strip()
TGT_LANG       = os.environ.get("TGT_LANG", "en").strip()
TASK_PREFIX    = "translate Sesotho to English: "

# NLLB: language special tokens instead of a task prefix, and the target
# language must be forced or the model picks one itself. Mirrors the block in
# train.py -- the two scripts are standalone by design, so a change to
# one belongs in the other. Detected from the slug AND the path so that an
# explicit MODEL_PATH override is still recognised.
IS_NLLB        = "nllb" in f"{MODEL_SLUG}{MODEL_PATH}".lower()
# FLORES-200 codes, overridable alongside SRC_LANG/TGT_LANG. These must agree
# with the text actually being read: setting SRC_LANG=en without moving
# NLLB_SRC_CODE off sot_Latn would feed English tagged as Sesotho and silently
# produce a meaningless score rather than an error.
NLLB_SRC_CODE  = os.environ.get("NLLB_SRC_CODE", "sot_Latn").strip()
NLLB_TGT_CODE  = os.environ.get("NLLB_TGT_CODE", "eng_Latn").strip()
EFFECTIVE_PREFIX = "" if IS_NLLB else TASK_PREFIX

# Domain tagging, mirroring train.py. The test set is child speech and
# child speech is the task, so decoding always uses the child tag regardless of
# what mixture the model was trained on -- that is the whole point of tagging:
# adult data contributes evidence during training without dragging the decoded
# register toward adult text. Must match train.py's tag format exactly, or the
# model sees a prefix at test time it never saw in training.
DOMAIN_TAGS    = os.environ.get("DOMAIN_TAGS") == "1"
EVAL_DOMAIN    = "child"
DOMAIN_PREFIX  = f"{EVAL_DOMAIN}: " if DOMAIN_TAGS else ""
# Overridable so an RQ3 condition can point at a different corpus, but for
# evaluation keep the default `data` so every condition is scored on the SAME
# held-out CHILDES test split (data/test.*). The override exists mainly for
# symmetry with train.py.
DATA_DIR       = os.environ.get("DATA_DIR", "data")
MAX_INPUT_LEN  = 256
MAX_TARGET_LEN = 256
# Overridable for the same reason as in train.py: beam search over 256-byte
# targets is the memory peak of the whole pipeline, and a 12GB card may need a
# smaller batch than a 48GB one. NUM_BEAMS changes the *scores*, so it is left
# alone unless deliberately set — 4 beams is what every reported result used.
BATCH_SIZE     = int(os.environ.get("EVAL_BATCH_SIZE", 8))
NUM_BEAMS      = int(os.environ.get("NUM_BEAMS", 4))

# Bootstrap resampling for 95% confidence intervals on the corpus metrics. RQ3
# reports CIs so a ByT5-vs-AfriByT5 gap can be read as significant or not.
# Disabled in smoke tests (20 sentences make a CI meaningless). Seeded for
# reproducibility; set BOOTSTRAP_SAMPLES=0 to skip on a real run too.
BOOTSTRAP_SAMPLES = 0 if SMOKE_TEST else int(os.environ.get("BOOTSTRAP_SAMPLES", 1000))
BOOTSTRAP_SEED    = int(os.environ.get("BOOTSTRAP_SEED", 42))

# Per-model, per-condition results file, so scoring a second size or condition
# does not overwrite the first. The smoke suffix is part of the name for the
# same reason it is part of the output directory: a smoke run scores 20
# sentences from a 3-epoch model, and without the suffix it would overwrite a
# real run's predictions with numbers that must never be reported.
# Direction tag keeps the four directional scorings of a single multi-direction
# checkpoint in separate files; empty by default so existing paths are unchanged.
DIR_TAG        = os.environ.get("DIR_TAG", "").strip()
_DIRTAG        = f"-{DIR_TAG}" if DIR_TAG else ""
OUTPUT_FILE    = f"results/test_predictions_{MODEL_SLUG}{_COND_TAG}{_RUNTAG}{_DIRTAG}{'-smoke' if SMOKE_TEST else ''}.txt"


# ---------------- Helpers ----------------
def load_parallel(src_path, tgt_path):
    with open(src_path, encoding="utf-8") as f:
        src = [line.strip() for line in f]
    with open(tgt_path, encoding="utf-8") as f:
        tgt = [line.strip() for line in f]
    assert len(src) == len(tgt), f"Misaligned: {len(src)} vs {len(tgt)}"
    pairs = [(s, t) for s, t in zip(src, tgt) if s and t]
    return Dataset.from_dict({
        "input":  [s for s, _ in pairs],
        "target": [t for _, t in pairs],
    })


def safe_decode(token_ids, tokenizer):
    """ByT5-safe batch decode: clamp out-of-range IDs to pad before decoding."""
    if hasattr(token_ids, "cpu"):
        token_ids = token_ids.cpu().numpy()
    elif hasattr(token_ids, "numpy"):
        token_ids = token_ids.numpy()
    token_ids = np.asarray(token_ids)
    vocab_size = tokenizer.vocab_size
    token_ids = np.where(
        (token_ids >= 0) & (token_ids < vocab_size),
        token_ids,
        tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(token_ids, skip_special_tokens=True)


def bootstrap_cis(preds, refs, metrics, n_samples, confidence=0.95, seed=42):
    """
    Paired bootstrap confidence intervals for a set of sacreBLEU corpus metrics.

    Resamples sentence indices with replacement `n_samples` times and recomputes
    every metric on the *same* resample each iteration, so the intervals share
    resampling noise and are directly comparable across metrics. Returns
    {name: (lo, hi)} at the given confidence level, or {} when `n_samples <= 0`
    (e.g. smoke tests) so callers can treat CIs as optional.
    """
    if n_samples <= 0 or len(preds) == 0:
        return {}
    rng = np.random.default_rng(seed)
    n = len(preds)
    samples = {name: [] for name in metrics}
    for _ in range(n_samples):
        idx = rng.integers(0, n, size=n)             # sample indices with replacement
        s_preds = [preds[i] for i in idx]
        s_refs  = [refs[i]  for i in idx]
        for name, metric in metrics.items():
            samples[name].append(metric.corpus_score(s_preds, [s_refs]).score)
    lo_q = 100 * (1 - confidence) / 2
    hi_q = 100 * (1 + confidence) / 2
    return {
        name: (float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q)))
        for name, vals in samples.items()
    }


# ---------------- Main ----------------
def main():
    # --- Load data ---
    test = load_parallel(f"{DATA_DIR}/test.{SRC_LANG}", f"{DATA_DIR}/test.{TGT_LANG}")
    if SMOKE_TEST:
        test = test.select(range(min(20, len(test))))
    print(f"model_path={MODEL_PATH}")
    print(f"test={len(test)}  smoke_test={SMOKE_TEST}")

    # --- Load model ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
    model.generation_config.max_length = None
    model.eval()

    # Set before any encoding so the source carries the sot_Latn token. The
    # forced BOS is passed explicitly at generate() below rather than trusted
    # from the checkpoint's generation_config, so that scoring a checkpoint
    # written before this change still emits English instead of silently
    # producing another language.
    gen_kwargs = {}
    if IS_NLLB:
        tokenizer.src_lang = NLLB_SRC_CODE
        tokenizer.tgt_lang = NLLB_TGT_CODE
        gen_kwargs["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids(NLLB_TGT_CODE)
        print(f"NLLB mode: {NLLB_SRC_CODE} -> {NLLB_TGT_CODE} "
              f"(forced_bos={gen_kwargs['forced_bos_token_id']}), no task prefix")

    # --- Generate predictions ---
    preds, refs, sources = [], [], []

    with torch.no_grad():
        for i in range(0, len(test), BATCH_SIZE):
            batch = test[i:i + BATCH_SIZE]
            sources.extend(batch["input"])
            refs.extend(batch["target"])

            inputs = [EFFECTIVE_PREFIX + DOMAIN_PREFIX + x for x in batch["input"]]
            enc = tokenizer(
                inputs,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_INPUT_LEN,
                padding=True,
            ).to(device)

            out = model.generate(
                **enc,
                max_new_tokens=MAX_TARGET_LEN,
                num_beams=NUM_BEAMS,
                **gen_kwargs,
            )
            decoded = safe_decode(out, tokenizer)
            preds.extend(p.strip() for p in decoded)

            if (i // BATCH_SIZE) % 10 == 0:
                print(f"  {i + len(batch)}/{len(test)}")

    # --- Score ---
    from sacrebleu.metrics import BLEU, CHRF

    bleu_metric    = BLEU()
    chrf_metric    = CHRF()
    chrf_pp_metric = CHRF(word_order=2)

    bleu    = bleu_metric.corpus_score(preds, [refs])
    chrf    = chrf_metric.corpus_score(preds, [refs])
    chrf_pp = chrf_pp_metric.corpus_score(preds, [refs])

    # Bootstrap 95% CIs on the same resamples for all three metrics.
    if BOOTSTRAP_SAMPLES > 0:
        print(f"\nBootstrapping CIs ({BOOTSTRAP_SAMPLES} resamples)...")
    cis = bootstrap_cis(
        preds, refs,
        {"BLEU": bleu_metric, "chrF": chrf_metric, "chrF++": chrf_pp_metric},
        n_samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED,
    )

    def ci_str(name):
        if name not in cis:
            return ""
        lo, hi = cis[name]
        return f"  [95% CI {lo:.2f}, {hi:.2f}]"

    cond_label = CONDITION if CONDITION else "(untagged)"
    boot_label = f"{BOOTSTRAP_SAMPLES} resamples" if cis else "off"
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"model     : {MODEL_PATH}")
    print(f"condition : {cond_label}")
    print(f"test size : {len(preds)}   bootstrap : {boot_label}")
    print("-" * 60)
    print(f"BLEU   : {bleu.score:.2f}{ci_str('BLEU')}")
    print(f"chrF   : {chrf.score:.2f}{ci_str('chrF')}")
    print(f"chrF++ : {chrf_pp.score:.2f}{ci_str('chrF++')}")
    print()
    print(f"BLEU signature   : {bleu_metric.get_signature()}")
    print(f"chrF signature   : {chrf_metric.get_signature()}")
    print(f"chrF++ signature : {chrf_pp_metric.get_signature()}")
    print("=" * 60)
    # --- Save predictions ---
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(f"# model={MODEL_PATH}  condition={cond_label}  test_size={len(preds)}\n")
        f.write(f"# BLEU={bleu.score:.2f}{ci_str('BLEU')}\n")
        f.write(f"# chrF={chrf.score:.2f}{ci_str('chrF')}\n")
        f.write(f"# chrF++={chrf_pp.score:.2f}{ci_str('chrF++')}\n")
        f.write(f"# {bleu_metric.get_signature()}\n")
        f.write(f"# {chrf_metric.get_signature()}\n")
        f.write(f"# {chrf_pp_metric.get_signature()}\n\n")
        for s, r, p in zip(sources, refs, preds):
            f.write(f"SRC: {s}\nREF: {r}\nHYP: {p}\n\n")


if __name__ == "__main__":
    main()