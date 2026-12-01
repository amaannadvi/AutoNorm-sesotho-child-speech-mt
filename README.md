# Sesotho Child-Speech Translation

Machine translation of **Sesotho child utterances into English**, built to
support child-language research (language norming relies on English glosses of
what children say). The project fine-tunes byte-level transformers (**ByT5**,
**AfriByT5**) and a subword baseline (**NLLB-200**) on the Demuth Sesotho
CHILDES corpus, and asks a practical question for low-resource NLP:

> **Does adult-domain parallel text help when in-domain child data is scarce?**

📄 **Full write-up:** [`docs/report.pdf`](docs/report.pdf)

## Key findings

| Training data (test set: held-out CHILDES child speech) | ByT5 chrF | AfriByT5 chrF | NLLB-200 chrF |
|---|---:|---:|---:|
| Zero-shot (no fine-tuning) | 5.0 | 2.5 | 28.1 |
| Adult-only (Autshumato) | 25.7 | 26.3 | – |
| **Child-only (CHILDES)** | **63.4** | **63.6** | **62.3** |
| Sequential adaptation (adult → child) | 63.4 | 63.9 | 62.8 * |
| Augmented (child + length-filtered adult) | 63.4 | 63.5 | – |

<sub>Means over 3 seeds. \* multi-direction NLLB (af↔en↔st). All 25 systems and 7 metrics: [`results/significance/metrics_all_runs.csv`](results/significance/metrics_all_runs.csv).</sub>

- **Adult data does not transfer to child speech.** Adult-only training scores
  about 26 chrF against 63 for child-only. Vocabulary coverage is not the reason:
  the model does no better on utterances where it has seen every source word.
- **Every word of adult text you swap in costs quality.** In a fixed-budget
  mixture sweep, chrF falls steadily as adult text replaces child text. Domain
  tags recover nothing. A quarter of the child corpus still reaches 90% of the
  full score, which bounds how much annotation a usable system needs.
- **Most rankings are not statistically real.** Almost no system ranking
  survives a change of random seed. A power analysis puts the headline
  comparison at about 78 seeds per system. The project includes seed-aware
  significance tooling (nested bootstrap, Almost Stochastic Order, power analysis).

<p align="center">
  <img src="docs/figures/mixture_sweep.png" width="49%" alt="chrF falls as adult text replaces child text">
  <img src="docs/figures/seed_stability.png" width="49%" alt="Most system rankings flip across seeds">
</p>
<p align="center">
  <img src="docs/figures/by_length.png" width="70%" alt="chrF by utterance length">
</p>

## Tech stack

Python · PyTorch · Hugging Face Transformers (`Seq2SeqTrainer`) · sacreBLEU ·
pandas / matplotlib · SLURM & PBS Pro (UCT HPC, CHPC Lengau) · PowerShell
automation for local GPU runs.

## Repository layout

```
├── scripts/          Training, evaluation, data preparation and analysis (Python)
│   ├── train.py          Fine-tuning entry point (ByT5 / AfriByT5 / NLLB-200)
│   ├── evaluate.py       Test-set scoring: BLEU, chrF, chrF++
│   ├── parse_childes.py  CHILDES .cha transcripts -> parallel corpus
│   ├── make_augmented.py Child/adult mixtures (ratio and word-budget modes)
│   ├── nested_bootstrap.py, aso.py, power_analysis.py   Seed-aware significance
│   └── ...
├── local/            Single-GPU runs on Windows (PowerShell) + inference demo
├── hpc/uct/          SLURM jobs for the UCT HPC cluster (L40S GPUs) + run manifests
├── chpc/             PBS Pro jobs for the national CHPC Lengau cluster (V100 GPUs)
├── data/             Processed train/val/test splits for every experiment
├── results/          Significance analyses and aggregated metrics
└── docs/             Report PDF and figures
```

## Quick start

Requires Python 3.12 and, for training, a CUDA GPU (byt5-base fits in 12 GB
with bf16).

```bash
python -m venv byt5-env
source byt5-env/bin/activate            # Windows: .\byt5-env\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126   # torch >= 2.6
pip install -r requirements.txt
```

On Windows with an NVIDIA GPU, `powershell -File local\setup_env.ps1` does all of the above.

**Smoke test** (~3 min, small subset, checks the whole pipeline):

```bash
SMOKE_TEST=1 python scripts/train.py
SMOKE_TEST=1 python scripts/evaluate.py
```

**Full training and evaluation** (child-only, byt5-base):

```bash
python scripts/train.py      # early stopping on validation chrF; auto-resumes from the last checkpoint
python scripts/evaluate.py   # writes results/test_predictions_<model>.txt and prints BLEU / chrF / chrF++
```

Environment variables select the experiment:

| Variable | Purpose | Example |
|---|---|---|
| `MODEL_NAME` | Base model | `google/byt5-base`, `masakhane/afri-byt5-base`, `facebook/nllb-200-distilled-600M` |
| `DATA_DIR` | Training corpus | `data/autshumato`, `data/mix_c75a25` |
| `CONDITION` | Run label for output and result files | `ft-autshumato` |
| `SEED`, `LEARNING_RATE` | Training hyperparameters | `123`, `3e-4` |
| `DOMAIN_TAGS=1` | Prefix each source line with its provenance (`child:` / `adult:`) | |

Evaluation is always on the held-out CHILDES test set (`data/test.*`).

**Translate with a trained model:**

```powershell
python local/translate.py "Dumela, u phela joang?"
python local/translate.py --file data/test.st
```

### Running on a cluster

`hpc/uct/` (SLURM) and `chpc/` (PBS) wrap the same `train.py` / `evaluate.py`.
Before submitting, set your account, project and e-mail in the job headers
(look for `YOUR_ACCOUNT`, `YOUR_PROJECT`, `YOUR_USER`, `you@example.com`).

```bash
sbatch hpc/uct/submit_smoke_test.slurm
sbatch --export=ALL,MANIFEST=hpc/uct/manifests/indomain_byt5.txt hpc/uct/submit_multi.slurm
```

Each manifest file lists the runs (model, condition, data, seed, learning rate) for one experiment.

## Data

`data/` contains only the **processed** splits that the code reads. Each
derived corpus has a `SPLIT.md` recording how it was built (source files,
filters, seed, checksums). To rebuild from the original corpora, download them
and use the `scripts/prepare_*.py` / `parse_childes.py` scripts.

| Corpus | Use | Source | Licence |
|---|---|---|---|
| CHILDES Sesotho Demuth Corpus (K. Demuth) | Child-speech train/val/test | [doi:10.21415/T57P4N](https://doi.org/10.21415/T57P4N) | TalkBank, CC BY-NC-SA 3.0 |
| Autshumato English–Sesotho v2.0 (CTexT, NWU) | Adult-domain parallel text | [autshumato.sourceforge.net](http://autshumato.sourceforge.net/) | CC BY 4.0 |
| Autshumato English–Afrikaans (CTexT, NWU) | Adult text for multi-direction runs | [autshumato.sourceforge.net](http://autshumato.sourceforge.net/) | CC BY-NC-SA 2.5 ZA |
| CHILDES Afrikaans Southwood/White Corpus (F. Southwood, M. White) | Afrikaans child speech for multi-direction runs | [doi:10.21415/T5WC9B](https://doi.org/10.21415/T5WC9B) | TalkBank, CC BY-NC-SA 3.0 |

The processed data is redistributed for non-commercial research use under the
terms of the source licences. Credit for the corpora belongs to their creators.
See MacWhinney, B. (2000), *The CHILDES Project: Tools for Analyzing Talk*.

## AI assistance

AI coding tools were used for parts of the code, cluster scripts and
documentation. All output was reviewed, and the experiments and analysis are the author's own.

## License

The code is released under the [MIT License](LICENSE). The data in `data/` is
not covered by it: each corpus keeps its own licence, listed under [Data](#data).
