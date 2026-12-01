# Multi-direction corpus: data/multiling_v1

Built by `scripts/make_multiling.py` for NLLB multi-direction
training (train.py with MULTILINGUAL=1).

## Directions

- `sot_Latn->eng_Latn` 62,607 pairs from data
- `eng_Latn->sot_Latn` 62,607 pairs from data (reversed)
- `afr_Latn->eng_Latn` 14,123 pairs from data/afrikaans_childes
- `eng_Latn->afr_Latn` 14,123 pairs from data/afrikaans_childes (reversed)

Total 153,460 training pairs. Seed 42.

## Evaluation

val/test are copied verbatim from `data` (Sesotho child speech, sot_Latn->eng_Latn).
Model selection tracks the target task only, not an average
over directions.

## Files

- `train.src` `sha256:a1861eba848b4a3b`
- `train.tgt` `sha256:cef3678828cf30dc`
- `train.srclang` `sha256:a5a43857a32bae06`
- `train.tgtlang` `sha256:0df1110ae28807b9`
