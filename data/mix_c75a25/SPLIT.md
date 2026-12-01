# Augmented corpus: data/mix_c75a25

Child (CHILDES) + adult (Autshumato) mixture for RQ3 domain
adaptation. Built by `scripts/make_augmented.py`.

## Recipe

- mode            : word-budget
- child-dir       : data
- adult-dir       : data/autshumato
- max-adult-len   : none
- child-frac      : 0.75
- budget-words    : 273,607 (child train word count)
- seed            : 42

## Composition

Words are whitespace tokens on the SOURCE (Sesotho) side — the
quantity the mixture is balanced on. Pair counts are reported too
because equal words are not equal examples.

- child words used : 205,206
- adult words used : 68,426
- train words      : 273,632 (child 75.0% by words)
- child pairs used : 46,915 of 62,607 available
- adult pairs used : 3,086
- train total      : 50,001 pairs (child 93.8% by pairs)
- adult portion reinforces 10.2% of child source types, 79.4% of tokens

## Provenance

val/test are copied verbatim from the child corpus, so scores are
directly comparable to the in-domain baseline and no test material
enters training (only the child TRAIN split is mixed).

`train.domain` carries one label (`child`/`adult`) per training
line, in the same order, for the domain-tagging experiment.

- `train.st` 50,001 lines `sha256:dc2b47ef8fc32d54`
- `train.en` 50,001 lines `sha256:7da543877eef1bc2`
- `train.domain` 50,001 lines `sha256:ee7cd2abc1207fa5`
- `val.st` 3,478 lines `sha256:2374613c6281132d`
- `val.en` 3,478 lines `sha256:344258dfa8bbd358`
- `test.st` 3,478 lines `sha256:00373a98ae22742e`
- `test.en` 3,478 lines `sha256:163c0f43d3b06fb1`
