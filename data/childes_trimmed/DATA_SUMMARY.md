# Trimmed CHILDES data — summary

De-duplicated copy of the CHILDES split: exact duplicate (source, target)
pairs removed, then re-split into the same proportions. All speakers kept.
Produced by `scripts/trim_childes.py` (seed=42).

## Change in counts

| | pairs |
|---|---|
| original total (train+val+test) | 69563 |
| exact duplicate pairs removed | 16172 (23.2%) |
| unique pairs kept | 53391 |
| distinct source utterances | 49697 |

## Split (original → trimmed)

| split | original | trimmed |
|---|---|---|
| train | 62607 | 48224 |
| val | 3478 | 2669 |
| test | 3478 | 2498 |

## Test↔train verbatim source overlap (memorisation)

Target level: data/autshumato (val-in-train 148/3403 = 4.3%)

Distinct test source lines that also occur as a source in train/val:

| stage | overlap | of distinct test sources | % |
|---|---|---|---|
| original split | 705 | 2984 | 23.6% |
| after de-dup | 271 | 2652 | 10.2% |
| final (trimmed) | 108 | 2489 | 4.3% |

De-duplication removed exact repeated pairs (23.6% → 10.2%); targeting
then moved 171 overlapping test pairs into train to reach the natural
Sesotho level set by the adult corpus. No pairs are discarded — the test
just holds fewer already-seen sources. Common utterances (`e ?`) recur even
in clean adult text, so this level is expected, not leakage to eliminate.

## File hashes

| file | lines | sha256 (first 16) |
|---|---|---|
| train.st | 48224 | ab4146c6d117fdc3 |
| train.en | 48224 | 95a8077ced86ee93 |
| val.st | 2669 | 8e2ab2bf2d45a5d3 |
| val.en | 2669 | 675795bfd7d6f77e |
| test.st | 2498 | 214850f2156a1d52 |
| test.en | 2498 | c890076f93e2a4af |
