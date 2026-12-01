# Autshumato adult fine-tuning split (RQ3)

**Role:** adult-domain fine-tuning source only. Never contributes to the
test set (test is always the held-out CHILDES child split). The Autshumato
README specifies no train/val/test split; this is our own reproducible one.

- source EN : `data/Autshumato.BilingualCorpus(English-Sesotho).v2.0/Autshumato.BilingualCorpus(English-Sesotho).v2.0/Autshumato.BilingualCorpus(English-Sesotho).v2.0.en.txt`
- source ST : `data/Autshumato.BilingualCorpus(English-Sesotho).v2.0/Autshumato.BilingualCorpus(English-Sesotho).v2.0/Autshumato.BilingualCorpus(English-Sesotho).v2.0.st.txt`
- filters   : min_len=1, max_len=100, max_ratio=3.0 (dedup + empty-drop always on)
- split     : seed=42, val_frac=0.02

| file | lines | sha256 (first 16) |
|------|-------|-------------------|
| train.st | 167005 | df0518a58fd9d190 |
| train.en | 167005 | 20d8abaf97bf1f81 |
| val.st | 3408 | ce998d6b404feaf1 |
| val.en | 3408 | 9d093dbaefadcb3a |
