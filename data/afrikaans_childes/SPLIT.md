# Afrikaans CHILDES (Southwood/White) af->en corpus

Built by `scripts/prepare_afrikaans.py`.

**This is child-DIRECTED speech.** The %eng tier translates the
investigator's turns, not the child's (17,017 of 21,023 investigator
utterances vs 22 of 12,615 child utterances). There is no Afrikaans
child-utterance translation supervision in this corpus.

## Split

Held out BY FILE (one file per child), not by utterance, so a
child's repeated phrases cannot appear on both sides. Seed 42.

- **train**: 14,123 pairs from 39 file(s)
  - `Debbie.cha`
  - `Denver.cha`
  - `Enrico.cha`
  - `Erika.cha`
  - `Kim.cha`
  - `Klaas.cha`
  - `Kobie.cha`
  - `Maatthys.cha`
  - `Owen.cha`
  - `Stefan.cha`
  - `Tildie.cha`
  - `Vivienne.cha`
  - `Aicha.cha`
  - `Ben.cha`
  - `Brad.cha`
  - `Eduard.cha`
  - `Etienne.cha`
  - `Gerhard.cha`
  - `Helena.cha`
  - `Ignatius.cha`
  - `Johan.cha`
  - `Kimberly.cha`
  - `Larissa.cha`
  - `Lester.cha`
  - `Liesl.cha`
  - `Linda.cha`
  - `Maarten.cha`
  - `Maureen.cha`
  - `Mitzi.cha`
  - `Nina.cha`
  - `Petrus.cha`
  - `Renate.cha`
  - `Romano.cha`
  - `Rosie.cha`
  - `Simone.cha`
  - `Susan.cha`
  - `Sylvia.cha`
  - `Tertius.cha`
  - `Tinus.cha`
- **val**: 1,683 pairs from 6 file(s)
  - `Hezali.cha`
  - `Robbie.cha`
  - `Claudia.cha`
  - `Faan.cha`
  - `Gloria.cha`
  - `Schalk.cha`
- **test**: 1,572 pairs from 6 file(s)
  - `Manfred.cha`
  - `Alet.cha`
  - `Erica.cha`
  - `Hannes.cha`
  - `Jaco.cha`
  - `Katrien.cha`

## Leakage check

- val source strings also present in train: 289/1,683 (17.2%)
- test source strings also present in train: 270/1,572 (17.2%)

## Files

- `train.af` `sha256:c2547c9a971ac9ee`
- `train.en` `sha256:54f28e71d17e94e1`
- `val.af` `sha256:31e763c95829c6ff`
- `val.en` `sha256:58e1f8fa4c729d36`
- `test.af` `sha256:852c2357c0cfcd56`
- `test.en` `sha256:710a061990010e9e`
