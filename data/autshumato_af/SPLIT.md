# Autshumato adult fine-tuning split (RQ3)

**Role:** adult-domain fine-tuning source only. Never contributes to the
test set (test is always the held-out CHILDES child split). The Autshumato
README specifies no train/val/test split; this is our own reproducible one.

- source EN : `data/autschumato_en-af/lcontent.DACB.DataVirVrystellingOpWeb.(eng-afr).eng.1.0.0.CAM.2010-09-23.txt`
- source ST : `data/autschumato_en-af/lcontent.DACB.DataVirVrystellingOpWeb.(eng-afr).afr.1.0.0.CAM.2010-09-23.txt`
- filters   : min_len=1, max_len=100, max_ratio=3.0 (dedup + empty-drop always on)
- split     : seed=42, val_frac=0.02

| file | lines | sha256 (first 16) |
|------|-------|-------------------|
| train.af | 54541 | 84ebc45311c1640c |
| train.en | 54541 | 55ca28e978891584 |
| val.af | 1113 | b8b73542f82111a6 |
| val.en | 1113 | 111aa3020286e59d |
