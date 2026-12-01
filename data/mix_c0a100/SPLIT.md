# Augmented corpus: data/mix_c0a100

Child (CHILDES) + adult (Autshumato) mixture for RQ3 domain
adaptation. Built by `scripts/make_augmented.py`.

## Recipe

- mode            : word-budget
- child-dir       : data
- adult-dir       : data/autshumato
- max-adult-len   : none
- child-frac      : 0.0
- budget-words    : 273,607 (child train word count)
- seed            : 42

## Composition

Words are whitespace tokens on the SOURCE (Sesotho) side — the
quantity the mixture is balanced on. Pair counts are reported too
because equal words are not equal examples.

- child words used : 0
- adult words used : 273,622
- train words      : 273,622 (child 0.0% by words)
- child pairs used : 0 of 62,607 available
- adult pairs used : 12,307
- train total      : 12,307 pairs (child 0.0% by pairs)
- adult portion reinforces 15.8% of child source types, 83.7% of tokens

## Provenance

val/test are copied verbatim from the child corpus, so scores are
directly comparable to the in-domain baseline and no test material
enters training (only the child TRAIN split is mixed).

`train.domain` carries one label (`child`/`adult`) per training
line, in the same order, for the domain-tagging experiment.

- `train.st` 12,307 lines `sha256:0104ae7777d20a94`
- `train.en` 12,307 lines `sha256:ec802096ca2effd4`
- `train.domain` 12,307 lines `sha256:7e6be238f3cebae7`
- `val.st` 3,478 lines `sha256:2374613c6281132d`
- `val.en` 3,478 lines `sha256:344258dfa8bbd358`
- `test.st` 3,478 lines `sha256:00373a98ae22742e`
- `test.en` 3,478 lines `sha256:163c0f43d3b06fb1`
