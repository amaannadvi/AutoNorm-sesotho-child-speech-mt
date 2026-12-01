# Augmented corpus: data/mix_c50a50

Child (CHILDES) + adult (Autshumato) mixture for RQ3 domain
adaptation. Built by `scripts/make_augmented.py`.

## Recipe

- mode            : word-budget
- child-dir       : data
- adult-dir       : data/autshumato
- max-adult-len   : none
- child-frac      : 0.5
- budget-words    : 273,607 (child train word count)
- seed            : 42

## Composition

Words are whitespace tokens on the SOURCE (Sesotho) side — the
quantity the mixture is balanced on. Pair counts are reported too
because equal words are not equal examples.

- child words used : 136,805
- adult words used : 136,811
- train words      : 273,616 (child 50.0% by words)
- child pairs used : 31,297 of 62,607 available
- adult pairs used : 6,169
- train total      : 37,466 pairs (child 83.5% by pairs)
- adult portion reinforces 12.8% of child source types, 81.6% of tokens

## Provenance

val/test are copied verbatim from the child corpus, so scores are
directly comparable to the in-domain baseline and no test material
enters training (only the child TRAIN split is mixed).

`train.domain` carries one label (`child`/`adult`) per training
line, in the same order, for the domain-tagging experiment.

- `train.st` 37,466 lines `sha256:c503c19f6d9cbcc8`
- `train.en` 37,466 lines `sha256:11ed11a30362f2e6`
- `train.domain` 37,466 lines `sha256:f87cd1a18e9b8892`
- `val.st` 3,478 lines `sha256:2374613c6281132d`
- `val.en` 3,478 lines `sha256:344258dfa8bbd358`
- `test.st` 3,478 lines `sha256:00373a98ae22742e`
- `test.en` 3,478 lines `sha256:163c0f43d3b06fb1`
