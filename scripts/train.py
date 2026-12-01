import hashlib
import os
import sys

# Quiet down progress bars in non-interactive PBS runs — must be before HF imports.
# setdefault, not assignment: a local run pipes stdout through Tee-Object, which
# also makes it a non-TTY, and there `info` buries the loss curve under a config
# dump per model load. The cluster scripts leave these unset and still get `info`.
if not sys.stdout.isatty():
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "info")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import sacrebleu
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# ---------------- Config ----------------
# Override the model with MODEL_NAME=google/byt5-small for a cheaper local run.
MODEL_NAME     = os.environ.get("MODEL_NAME", "google/byt5-base")
SRC_LANG       = "st"
TGT_LANG       = "en"
TASK_PREFIX    = "translate Sesotho to English: "

# NLLB is not a T5 and must not be driven like one. It selects languages
# with dedicated special tokens rather than a natural-language task prefix, so a
# T5 prefix would just be more text for it to translate; and it needs to be told
# which language to emit, or it picks one itself and the run is worthless.
# Detected from the model id so a manifest line needs no extra field — the slug
# carries "nllb" whether MODEL_NAME is the hub id or a local checkpoint path
# fine-tuned from it. Mirrored verbatim in evaluate.py (the two
# scripts are deliberately standalone, so a fix to one must be applied to both).
IS_NLLB        = "nllb" in MODEL_NAME.lower()
NLLB_SRC_CODE  = "sot_Latn"      # Southern Sotho, FLORES-200 code
NLLB_TGT_CODE  = "eng_Latn"
EFFECTIVE_PREFIX = "" if IS_NLLB else TASK_PREFIX

# Domain tagging. With DOMAIN_TAGS=1 every source sentence is prefixed
# with its provenance ("child: " / "adult: "), read per line from the training
# corpus's train.domain file, so the model can condition on register explicitly
# instead of having to infer it. Validation and test are child speech by
# definition and always carry the child tag -- the task is child utterances, so
# that is also what we decode with. Standard multi-domain NMT tagging
# (Kobus et al., 2017). Byte-level models need no vocabulary change for this.
DOMAIN_TAGS    = os.environ.get("DOMAIN_TAGS") == "1"
EVAL_DOMAIN    = "child"

# Multi-direction (trilingual) training. NLLB selects languages with special
# tokens, so a SINGLE model can be trained on several directions at once --
# af->en, en->st, st->en and so on -- provided each example is tokenized with its
# own language pair. tokenizer.src_lang/tgt_lang are global attributes, so this
# cannot be done one example at a time without re-setting them constantly;
# preprocess() instead groups each batch by direction and tokenizes per group.
#
# Enabled when DATA_DIR holds train.srclang / train.tgtlang (one NLLB code per
# line, aligned with the text). Absent, every row takes the single-direction
# defaults below and behaviour is exactly as before.
MULTILINGUAL   = os.environ.get("MULTILINGUAL") == "1"
SRC_FILE       = os.environ.get("SRC_FILE", "")   # e.g. "src" for train.src
TGT_FILE       = os.environ.get("TGT_FILE", "")


def domain_tag(domain):
    """Source-side tag for a provenance label. Empty when tagging is off."""
    return f"{domain}: " if DOMAIN_TAGS else ""

# Overridable so an RQ3 condition can fine-tune on a different corpus without a
# code change: DATA_DIR=data/autshumato for the adult->child transfer condition,
# or the default `data` (the in-domain CHILDES split). The dir must contain
# train.{st,en} and val.{st,en}.
DATA_DIR       = os.environ.get("DATA_DIR", "data")
MAX_INPUT_LEN  = 256
MAX_TARGET_LEN = 256

# The output directory derives from the model so that different sizes never
# share a checkpoint directory. Resume (below) picks up whatever checkpoint it
# finds, and loading a byt5-small checkpoint into byt5-base fails on a shape
# mismatch — keeping them apart makes that impossible rather than merely unlikely.
# MODEL_SLUG may be set explicitly. Needed when MODEL_NAME is a LOCAL checkpoint
# rather than a hub id — warm-starting from outputs/<run>/best would otherwise
# derive the slug "best" for every such run, collapsing them onto one output
# directory and one results file. Sequential adult->child adaptation passes the
# base family name here instead (e.g. MODEL_SLUG=byt5-base).
MODEL_SLUG = (os.environ.get("MODEL_SLUG", "").strip()
              or MODEL_NAME.rstrip("/").split("/")[-1])

SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"

# Experimental condition tag for the RQ3 matrix (mirrors evaluate.py): folded
# into the output dir so, e.g., an adult-transfer run (CONDITION=ft-autshumato)
# lands in outputs/<slug>-ft-autshumato/ and cannot clobber or auto-resume from
# the existing in-domain run at outputs/<slug>-finetuned/. Empty -> `-finetuned`,
# preserving existing paths.
CONDITION = os.environ.get("CONDITION", "").strip()
_COND = f"-{CONDITION}" if CONDITION else "-finetuned"

# Smoke tests get their own directory. They train on 500 examples for 3 epochs
# and still write checkpoints — and the resume logic below cannot tell a
# smoke-test checkpoint from a real one. Sharing a directory would mean a real
# run silently resuming from smoke-test state.
_SUFFIX = f"{_COND}-smoke" if SMOKE_TEST else _COND
# Run tag: separates otherwise-identical cells (a second seed, an LR-sweep point)
# into their own output dir + results file so they neither collide nor auto-resume
# from each other. Empty -> unchanged paths. Mirrored in evaluate.py.
RUN_TAG = os.environ.get("RUN_TAG", "").strip()
_RUNTAG = f"-{RUN_TAG}" if RUN_TAG else ""
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", f"./outputs/{MODEL_SLUG}{_SUFFIX}{_RUNTAG}")

# Training hyperparameters, overridable for seed / HP sweeps (defaults unchanged).
SEED            = int(os.environ.get("SEED", 42))
LEARNING_RATE   = float(os.environ.get("LEARNING_RATE", 3e-4))
LABEL_SMOOTHING = float(os.environ.get("LABEL_SMOOTHING", 0.0))

# Optimizer. Adafactor is T5/ByT5's *native* optimizer -- these models were
# pretrained with it -- and it factors the second moment instead of storing it
# per parameter. For byt5-large that is the difference between a 14.7GB and a
# ~5GB checkpoint, and between 19.6GB and 9.8GB of optimizer+weight VRAM; with
# Adam the model cannot be checkpointed inside the 50GB scratch quota at all.
# Override with OPTIM=adamw_torch to reproduce the older Adam-based runs.
OPTIM = os.environ.get("OPTIM", "adafactor")

# Batch geometry. Defaults are batch 8 x accumulation 4 (effective 32).
# They are overridable because the same script now runs on cards with very
# different VRAM: 48GB L40S at the cluster, 12GB RTX 3060 locally. If the batch
# size is changed, change accumulation the other way so the effective batch
# stays 32 — the learning rate was chosen for it.
TRAIN_BATCH_SIZE = int(os.environ.get("TRAIN_BATCH_SIZE", 8))
EVAL_BATCH_SIZE  = int(os.environ.get("EVAL_BATCH_SIZE", TRAIN_BATCH_SIZE))
GRAD_ACCUM       = int(os.environ.get("GRAD_ACCUM", 4))

# Dataloader workers. 4 on Linux; the local Windows runs override this because
# worker processes there are spawned (not forked) and re-import the whole
# script per epoch, which costs more than the prefetch saves on this data size.
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 0 if SMOKE_TEST else 4))

# Tokenized-dataset cache. ByT5 has no fast (Rust) tokenizer, so tokenizing the
# 62,607-pair training set is ~10 minutes of pure Python (measured locally
# 2026-07-21) on every start — paid again on every auto-resume. The cache key is a content hash of the
# split plus every setting that changes the output (model, prefix, max lengths),
# so a changed corpus or a changed limit produces a different file rather than a
# stale hit. Lives under .cache/ (gitignored).
TOKENIZED_CACHE_DIR = os.environ.get("TOKENIZED_CACHE_DIR", ".cache/tokenized")

# Epoch ceiling. Default 20 (3 in smoke) as before. Overridable so a run can be
# capped without editing the script — used when a run has plateaued and the
# remaining epochs are not worth the wall-clock. Lowering it on resume is safe:
# the loop stops at the new ceiling, and load_best_model_at_end still restores
# the best checkpoint by chrF, so a cap never keeps a worse model than an
# earlier epoch already reached.
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", 3 if SMOKE_TEST else 20))

# T5-family models are pretrained in bf16 and overflow in fp16 (NaN loss), a
# risk that grows with model size -- so fp16 is the one precision to avoid for
# this family. Prefer bf16 where the GPU supports it NATIVELY: Ampere (sm_80) and
# later, which includes the L40S/Ada (sm_89) and the RTX 30-series (sm_86).
#
# Do NOT gate on torch.cuda.is_bf16_supported(): on a V100 (Volta, sm_70) it
# returns True via slow software emulation, not hardware -- confirmed on a CHPC
# V100 on 2026-07-22, where the job diagnostic printed `bf16: True`. Trusting it
# would run the full job through an untested emulated path. Gate on real compute
# capability instead, and on older cards fall back to fp32 -- never fp16 -- since
# fp32 is safe for T5 and was proven to fit byt5-base at batch 8 on a 16GB V100
# by the CHPC smoke test (job 7346585). PRECISION=fp16|bf16|fp32 overrides this.
def _select_precision():
    if not torch.cuda.is_available():
        return "fp32"                        # mixed precision needs a GPU
    override = os.environ.get("PRECISION", "auto").lower()
    if override in ("fp16", "bf16", "fp32"):
        return override                      # explicit request wins
    major = torch.cuda.get_device_capability()[0]
    return "bf16" if major >= 8 else "fp32"  # native bf16 = Ampere+, else safe fp32

PRECISION = _select_precision()
USE_BF16 = PRECISION == "bf16"
USE_FP16 = PRECISION == "fp16"


# ---------------- Helpers ----------------
def load_parallel(src_path, tgt_path, domain_path=None, default_domain=EVAL_DOMAIN,
                  srclang_path=None, tgtlang_path=None,
                  default_src_lang=None, default_tgt_lang=None):
    """
    Load aligned parallel text files; drop empty/misaligned pairs.

    domain_path supplies one provenance label per source line. It is filtered in
    LOCKSTEP with the pairs: empty pairs are dropped here, so labels read
    independently would silently shift by however many blanks preceded them and
    every tag after the first blank line would be wrong. When absent, every row
    gets default_domain (val/test are child speech by definition).
    """
    with open(src_path, encoding="utf-8") as f:
        src = [line.strip() for line in f]
    with open(tgt_path, encoding="utf-8") as f:
        tgt = [line.strip() for line in f]
    assert len(src) == len(tgt), f"Misaligned: {len(src)} vs {len(tgt)}"

    if domain_path:
        with open(domain_path, encoding="utf-8") as f:
            dom = [line.strip() for line in f]
        assert len(dom) == len(src), (
            f"Misaligned domains: {len(dom)} labels vs {len(src)} pairs in {domain_path}")
    else:
        dom = [default_domain] * len(src)

    # Language codes ride along per line for the same reason domains do: the
    # empty-pair filter below drops rows, so anything read separately would
    # shift out of alignment and silently mistranslate whole directions.
    def _lang_column(path, default):
        if not path:
            return [default] * len(src)
        with open(path, encoding="utf-8") as f:
            col = [line.strip() for line in f]
        assert len(col) == len(src), (
            f"Misaligned languages: {len(col)} codes vs {len(src)} pairs in {path}")
        return col

    slang = _lang_column(srclang_path, default_src_lang)
    tlang = _lang_column(tgtlang_path, default_tgt_lang)

    rows = [(s, t, d, sl, tl)
            for s, t, d, sl, tl in zip(src, tgt, dom, slang, tlang) if s and t]
    return Dataset.from_dict({
        "input":    [r[0] for r in rows],
        "target":   [r[1] for r in rows],
        "domain":   [r[2] for r in rows],
        "src_lang": [r[3] for r in rows],
        "tgt_lang": [r[4] for r in rows],
    })


def cache_key(dataset):
    """
    Content hash of a split, mixed with every setting that changes what
    tokenization produces. Used to name the tokenized-dataset cache file:
    `datasets` reuses a cache file purely on its existence, so anything that
    would invalidate it has to be in the name.
    """
    h = hashlib.sha1()
    # EFFECTIVE_PREFIX, not TASK_PREFIX: what actually reaches the tokenizer is
    # what may not be silently reused from an earlier run's cache. The NLLB
    # language codes join it for the same reason.
    for part in (MODEL_NAME, EFFECTIVE_PREFIX, NLLB_SRC_CODE if IS_NLLB else "",
                 NLLB_TGT_CODE if IS_NLLB else "",
                 f"domain_tags={int(DOMAIN_TAGS)}",
                 f"multilingual={int(MULTILINGUAL)}",
                 str(MAX_INPUT_LEN), str(MAX_TARGET_LEN)):
        h.update(part.encode("utf-8"))
        h.update(b"\x1f")
    # The domain column only changes tokenization when tagging is on, but it is
    # hashed then so two runs over the same text with different provenance
    # labels cannot collide on one cache file.
    columns = ["input", "target"]
    if DOMAIN_TAGS:
        columns.append("domain")
    if MULTILINGUAL:
        # Same text under different language codes tokenizes differently, so the
        # codes must be part of the cache identity.
        columns += ["src_lang", "tgt_lang"]
    for column in columns:
        for line in dataset[column]:
            h.update(line.encode("utf-8"))
            h.update(b"\x00")
    return h.hexdigest()[:16]


def safe_decode(token_ids, tokenizer):
    """
    ByT5-safe batch decode.
    The trainer can return padding markers (-100) or out-of-vocab IDs after
    beam search, which crash ByT5's chr()-based decoder. Clamp anything
    invalid to the pad token before decoding.
    """
    if hasattr(token_ids, "numpy"):
        token_ids = token_ids.numpy()
    token_ids = np.asarray(token_ids)
    vocab_size = tokenizer.vocab_size
    token_ids = np.where(
        (token_ids >= 0) & (token_ids < vocab_size),
        token_ids,
        tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(token_ids, skip_special_tokens=True)


# ---------------- Main ----------------
def main():
    # --- Load data ---
    # Only the TRAIN split carries mixed provenance; val/test are child speech.
    train_domains = f"{DATA_DIR}/train.domain"
    if DOMAIN_TAGS and not os.path.isfile(train_domains):
        sys.exit(f"DOMAIN_TAGS=1 but {train_domains} does not exist. Rebuild the "
                 f"corpus with scripts/make_augmented.py, which writes it.")
    # Multi-direction corpora name their text files train.src/train.tgt, since
    # "the source language" is no longer a single language.
    src_ext = SRC_FILE or ("src" if MULTILINGUAL else SRC_LANG)
    tgt_ext = TGT_FILE or ("tgt" if MULTILINGUAL else TGT_LANG)
    train_slang = f"{DATA_DIR}/train.srclang" if MULTILINGUAL else None
    train_tlang = f"{DATA_DIR}/train.tgtlang" if MULTILINGUAL else None
    if MULTILINGUAL:
        for p in (train_slang, train_tlang):
            if not os.path.isfile(p):
                sys.exit(f"MULTILINGUAL=1 but {p} is missing. Build the corpus "
                         f"with scripts/make_multiling.py, which writes it.")

    raw = DatasetDict({
        "train":      load_parallel(f"{DATA_DIR}/train.{src_ext}", f"{DATA_DIR}/train.{tgt_ext}",
                                    domain_path=train_domains if DOMAIN_TAGS else None,
                                    srclang_path=train_slang, tgtlang_path=train_tlang,
                                    default_src_lang=NLLB_SRC_CODE, default_tgt_lang=NLLB_TGT_CODE),
        # Validation stays the TARGET task even for a multi-direction run: model
        # selection must track Sesotho child translation, not an average over
        # directions that would let a strong af->en pull a weak st->en along.
        "validation": load_parallel(f"{DATA_DIR}/val.{SRC_LANG}",   f"{DATA_DIR}/val.{TGT_LANG}",
                                    default_src_lang=NLLB_SRC_CODE, default_tgt_lang=NLLB_TGT_CODE),
    })
    if MULTILINGUAL:
        from collections import Counter as _CD
        dirs = _CD(zip(raw["train"]["src_lang"], raw["train"]["tgt_lang"]))
        print("multi-direction training ON:")
        for (s, t), n in dirs.most_common():
            print(f"  {s} -> {t}: {n:,d} pairs")
        print(f"  validation held at {NLLB_SRC_CODE} -> {NLLB_TGT_CODE} (the target task)")
    if DOMAIN_TAGS:
        from collections import Counter as _C
        counts = _C(raw["train"]["domain"])
        print(f"domain tagging ON: train {dict(counts)}, "
              f"val/test forced to '{EVAL_DOMAIN}'")

    if SMOKE_TEST:
        raw["train"]      = raw["train"].select(range(min(500, len(raw["train"]))))
        raw["validation"] = raw["validation"].select(range(min(50,  len(raw["validation"]))))

    print(f"model={MODEL_NAME}  output={OUTPUT_DIR}  optim={OPTIM}")
    print(f"seed={SEED}  lr={LEARNING_RATE}  label_smoothing={LABEL_SMOOTHING}  run_tag={RUN_TAG or '(none)'}")
    precision = "fp32" if SMOKE_TEST else PRECISION
    print(f"precision={precision}")
    print(f"batch={TRAIN_BATCH_SIZE}x{GRAD_ACCUM} (effective {TRAIN_BATCH_SIZE * GRAD_ACCUM})"
          f"  eval_batch={EVAL_BATCH_SIZE}  workers={NUM_WORKERS}")
    print(f"train={len(raw['train'])}  val={len(raw['validation'])}  smoke_test={SMOKE_TEST}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"gpu={props.name}  vram={props.total_memory / 1024**3:.1f}GiB")

    # --- Tokenizer & model ---
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    if IS_NLLB:
        # Both directions must be set BEFORE any encoding: src_lang puts the
        # sot_Latn token on the source, tgt_lang puts eng_Latn on the labels.
        tokenizer.src_lang = NLLB_SRC_CODE
        tokenizer.tgt_lang = NLLB_TGT_CODE
        # Baked into the model so per-epoch generation during training, the saved
        # best/ checkpoint, and any later evaluate.py run all emit English. Left
        # unset, NLLB chooses its own output language and the run is void.
        model.generation_config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(NLLB_TGT_CODE)
        print(f"NLLB mode: {NLLB_SRC_CODE} -> {NLLB_TGT_CODE} "
              f"(forced_bos={model.generation_config.forced_bos_token_id}), no task prefix")
    else:
        # ByT5-specific: silences the missing-keys warning. NLLB genuinely ties
        # its embeddings, so asserting otherwise there would misdescribe the model.
        model.config.tie_word_embeddings = False

    # --- Preprocess ---
    def preprocess(batch):
        inputs = [EFFECTIVE_PREFIX + domain_tag(d) + x
                  for x, d in zip(batch["input"], batch["domain"])]

        if not (IS_NLLB and MULTILINGUAL):
            model_inputs = tokenizer(inputs, max_length=MAX_INPUT_LEN, truncation=True)
            labels = tokenizer(text_target=batch["target"], max_length=MAX_TARGET_LEN,
                               truncation=True)
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        # Multi-direction: tokenizer.src_lang/tgt_lang are global attributes, so
        # group the batch by direction and tokenize each group once with the
        # right pair. Results are scattered back to their original positions --
        # order matters, because labels must stay aligned with inputs.
        n = len(inputs)
        ids, mask, labs = [None] * n, [None] * n, [None] * n
        groups = {}
        for i, (s, t) in enumerate(zip(batch["src_lang"], batch["tgt_lang"])):
            groups.setdefault((s, t), []).append(i)

        for (s, t), idx in groups.items():
            tokenizer.src_lang, tokenizer.tgt_lang = s, t
            enc = tokenizer([inputs[i] for i in idx],
                            max_length=MAX_INPUT_LEN, truncation=True)
            lab = tokenizer(text_target=[batch["target"][i] for i in idx],
                            max_length=MAX_TARGET_LEN, truncation=True)
            for j, i in enumerate(idx):
                ids[i] = enc["input_ids"][j]
                mask[i] = enc["attention_mask"][j]
                labs[i] = lab["input_ids"][j]

        # Leave the tokenizer on the target direction so anything downstream
        # that encodes without setting it explicitly gets the task, not whatever
        # direction happened to be last in the final batch.
        tokenizer.src_lang, tokenizer.tgt_lang = NLLB_SRC_CODE, NLLB_TGT_CODE
        return {"input_ids": ids, "attention_mask": mask, "labels": labs}

    # The cache is an optimisation, never a requirement. On the clusters the
    # working directory is a scratch or lustre filesystem that can be full,
    # read-only, or — on CHPC's gpu400x nodes — not mounted at all; none of
    # those is a reason to fail a job that can simply tokenize the data again.
    cache_files = None
    try:
        os.makedirs(TOKENIZED_CACHE_DIR, exist_ok=True)
        cache_files = {
            split: os.path.join(TOKENIZED_CACHE_DIR, f"{split}-{cache_key(ds)}.arrow")
            for split, ds in raw.items()
        }
    except OSError as exc:
        print(f"WARNING: tokenized cache unavailable ({exc}); tokenizing from scratch")

    def tokenize(cache):
        return raw.map(
            preprocess,
            batched=True,
            remove_columns=raw["train"].column_names,
            cache_file_names=cache,
        )

    try:
        tokenized = tokenize(cache_files)
    except OSError as exc:
        # Quota exhausted or the filesystem went read-only *during* the write.
        # Re-tokenizing costs ~10 minutes; losing the job costs a queue cycle,
        # which at UCT has averaged 11.4 hours.
        if cache_files is None:
            raise
        print(f"WARNING: tokenized cache write failed ({exc}); tokenizing to memory")
        tokenized = tokenize(None)
    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # --- Metrics ---
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]

        # Replace -100 label markers before decoding
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds  = [p.strip() for p in safe_decode(preds,  tokenizer)]
        decoded_labels = [l.strip() for l in safe_decode(labels, tokenizer)]

        bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
        chrf = sacrebleu.corpus_chrf(decoded_preds, [decoded_labels])
        return {"bleu": bleu.score, "chrf": chrf.score}

    # --- Training args ---
    args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=MAX_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        optim=OPTIM,
        learning_rate=LEARNING_RATE,
        label_smoothing_factor=LABEL_SMOOTHING,
        weight_decay=0.01,
        warmup_steps=5 if SMOKE_TEST else 500,
        max_grad_norm=1.0,

        eval_strategy="epoch",
        save_strategy="epoch",
        # Disk-bound, not preference. A byt5-base checkpoint is ~6.6GB (model +
        # optimizer state; measured by scaling the archived byt5-small run's
        # 3.4GB), and the scratch quota is 50GB total. Rotation writes the new
        # checkpoint before deleting the oldest, so peak usage is (limit+1).
        # The smoke test writes full-size checkpoints despite its tiny dataset --
        # checkpoint size follows the model, not the data -- so it keeps only 1.
        # The Trainer never rotates away the best checkpoint when
        # load_best_model_at_end=True, so a lower limit cannot lose the best model.
        save_total_limit=1 if SMOKE_TEST else 2,

        logging_strategy="steps",
        logging_steps=25,
        logging_first_step=True,

        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LEN,
        generation_num_beams=4,

        fp16=not SMOKE_TEST and USE_FP16,
        bf16=not SMOKE_TEST and USE_BF16,

        load_best_model_at_end=True,
        metric_for_best_model="chrf",
        greater_is_better=True,

        dataloader_pin_memory=not SMOKE_TEST,
        dataloader_num_workers=NUM_WORKERS,

        report_to=["tensorboard"],
        seed=SEED,
        push_to_hub=False,
    )

    # --- Trainer ---
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=3,
                early_stopping_threshold=0.1,
            ),
        ],
    )

    # --- Resume from latest checkpoint if available ---
    resume = None
    if os.path.isdir(OUTPUT_DIR):
        checkpoints = [
            os.path.join(OUTPUT_DIR, d) for d in os.listdir(OUTPUT_DIR)
            if d.startswith("checkpoint-")
        ]
        if checkpoints:
            # Sort by step number in the checkpoint name (more reliable than mtime)
            def step_num(path):
                try:
                    return int(os.path.basename(path).split("-")[-1])
                except ValueError:
                    return -1
            resume = max(checkpoints, key=step_num)
            print(f"Resuming from {resume}")

    # --- Train ---
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(f"{OUTPUT_DIR}/best")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/best")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    best_metric = trainer.state.best_metric
    print(f"Best chrF: {best_metric:.4f}" if best_metric is not None else "Best chrF: (not recorded)")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Total steps: {trainer.state.global_step}")
    print(f"Final epoch: {trainer.state.epoch:.2f}")
    print(f"Saved best model to {OUTPUT_DIR}/best")
    print("=" * 60)


if __name__ == "__main__":
    main()