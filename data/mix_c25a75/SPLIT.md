# Augmented corpus: data/mix_c25a75

Child (CHILDES) + adult (Autshumato) mixture for RQ3 domain
adaptation. Built by `scripts/make_augmented.py`.

## Recipe

- mode            : word-budget
- child-dir       : data
- adult-dir       : data/autshumato
- max-adult-len   : none
- child-frac      : 0.25
- budget-words    : 273,607 (child train word count)
- seed            : 42

## Composition

Words are whitespace tokens on the SOURCE (Sesotho) side — the
quantity the mixture is balanced on. Pair counts are reported too
because equal words are not equal examples.

- child words used : 68,403
- adult words used : 205,210
- train words      : 273,613 (child 25.0% by words)
- child pairs used : 15,587 of 62,607 available
- adult pairs used : 9,257
- train total      : 24,844 pairs (child 62.7% by pairs)
- adult portion reinforces 14.5% of child source types, 82.8% of tokens

## Provenance

val/test are copied verbatim from the child corpus, so scores are
directly comparable to the in-domain baseline and no test material
enters training (only the child TRAIN split is mixed).

`train.domain` carries one label (`child`/`adult`) per training
line, in the same order, for the domain-tagging experiment.

- `train.st` 24,844 lines `sha256:12cae17cb12b1a18`
- `train.en` 24,844 lines `sha256:1a3095e9387d0681`
- `train.domain` 24,844 lines `sha256:4d2803906cae8c72`
- `val.st` 3,478 lines `sha256:2374613c6281132d`
- `val.en` 3,478 lines `sha256:344258dfa8bbd358`
- `test.st` 3,478 lines `sha256:00373a98ae22742e`
- `test.en` 3,478 lines `sha256:163c0f43d3b06fb1`
