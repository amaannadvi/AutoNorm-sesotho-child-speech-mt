# Augmented corpus: data/mixed_short

Child (CHILDES) + adult (Autshumato) mixture for RQ3 domain
adaptation. Built by `scripts/make_augmented.py`.

## Recipe

- child-dir       : data
- adult-dir       : data/autshumato
- max-adult-len   : 10
- ratio           : 0.5
- child-repeat    : 1
- seed            : 42

## Composition

- child pairs used : 62,607 (62,607 unique x 1)
- adult pairs used : 30,492
- train total      : 93,099
- child share      : 67.2%
- adult portion reinforces 14.5% of child source types, 82.4% of tokens

## Provenance

val/test are copied verbatim from the child corpus, so scores are
directly comparable to the in-domain baseline and no test material
enters training (only the child TRAIN split is mixed).

- `train.st` 93,099 lines `sha256:de04304b7e34a8b0`
- `train.en` 93,099 lines `sha256:a9d69a1cdf691751`
- `val.st` 3,478 lines `sha256:2374613c6281132d`
- `val.en` 3,478 lines `sha256:344258dfa8bbd358`
- `test.st` 3,478 lines `sha256:00373a98ae22742e`
- `test.en` 3,478 lines `sha256:163c0f43d3b06fb1`
