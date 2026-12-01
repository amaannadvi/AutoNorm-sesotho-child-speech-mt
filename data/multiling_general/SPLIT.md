# Multi-direction corpus: data/multiling_general

Built by `scripts/make_multiling.py` for NLLB multi-direction
training (train.py with MULTILINGUAL=1).

## Directions

- `sot_Latn->eng_Latn` 55,000 pairs from data/autshumato
- `eng_Latn->sot_Latn` 55,000 pairs from data/autshumato (reversed)
- `afr_Latn->eng_Latn` 54,541 pairs from data/autshumato_af
- `eng_Latn->afr_Latn` 54,541 pairs from data/autshumato_af (reversed)

Total 219,082 training pairs. Seed 42.

## Evaluation

val/test are copied verbatim from `data` (Sesotho child speech, sot_Latn->eng_Latn).
Model selection tracks the target task only, not an average
over directions.

## Files

- `train.src` `sha256:b85de7fc0b344c3c`
- `train.tgt` `sha256:154485c4610d5a85`
- `train.srclang` `sha256:4bb89dd74b416982`
- `train.tgtlang` `sha256:1ca8bd88e7d088fc`
