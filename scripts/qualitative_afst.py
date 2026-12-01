"""
Qualitative Afrikaans<->Sesotho samples for linguist review.

Why this is qualitative only
---------------------------
No Afrikaans-Sesotho parallel data exists in this project, and the two child
corpora contain unrelated sentences, so neither a direct reference nor a pivot
alignment can be constructed. These directions cannot be scored. They are also
the directions a "trilingual" claim most invites scrutiny on, so leaving them
entirely unexamined is worse than examining them without a metric.

Making the sample reviewable rather than merely inspectable
-----------------------------------------------------------
A reviewer who reads Sesotho but not Afrikaans (or the reverse) cannot judge a
bare source/output pair. But both corpora carry an English %eng gloss of the
SOURCE, so every item can be shown as:

    source (af)  ->  its known English gloss  ->  model output (st)

The English line is gold, not model output, so it is a trustworthy bridge: the
reviewer checks whether the target-language output expresses what the English
says. That makes the sample judgeable by a reader of either language alone.

Direct against pivot
--------------------
Two systems are shown per item. DIRECT is af->st in one step, which is what a
multilingual model offers and what the trilingual claim rests on. PIVOT is
af->en->st, translating through English with the model's own intermediate
output. Pivoting compounds errors but has more supervision behind each leg, so
it is the baseline the direct path should beat. Neither can be scored here; the
comparison is for human judgement.

    python scripts/qualitative_afst.py --n 30
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_lines

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

MODEL = "outputs/uct/outputs/nllb-200-distilled-600M-multiling-v2-seed42/best"
CODES = {"af": "afr_Latn", "st": "sot_Latn", "en": "eng_Latn"}


def pick(src, gloss, n, seed=42):
    """Spread the sample across lengths rather than taking the first n."""
    import random
    idx = [i for i, s in enumerate(src) if s.strip() and gloss[i].strip()]
    idx.sort(key=lambda i: len(src[i].split()))
    if len(idx) <= n:
        return idx
    step = len(idx) / n
    chosen = sorted({idx[min(int(k * step), len(idx) - 1)] for k in range(n)})
    rnd = random.Random(seed)
    rnd.shuffle(chosen)
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="results/qualitative_af_st.txt")
    ap.add_argument("--beams", type=int, default=4)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.model} on {device}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device).eval()

    def translate(texts, src_code, tgt_code, batch=8):
        out = []
        tok.src_lang = src_code
        forced = tok.convert_tokens_to_ids(tgt_code)
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=256,
                                   num_beams=args.beams, forced_bos_token_id=forced)
            out.extend(s.strip() for s in tok.batch_decode(g, skip_special_tokens=True))
        return out

    blocks = []

    # --- Afrikaans -> Sesotho -------------------------------------------------
    af = read_lines("data/afrikaans_childes/test.af")
    af_en = read_lines("data/afrikaans_childes/test.en")
    sel = pick(af, af_en, args.n)
    srcs = [af[i] for i in sel]
    gold_en = [af_en[i] for i in sel]
    print(f"af->st: {len(srcs)} items (direct + pivot)")
    direct = translate(srcs, CODES["af"], CODES["st"])
    mid_en = translate(srcs, CODES["af"], CODES["en"])
    pivot = translate(mid_en, CODES["en"], CODES["st"])
    blocks.append(("AFRIKAANS -> SESOTHO", "af", "st", srcs, gold_en, direct, mid_en, pivot))

    # --- Sesotho -> Afrikaans -------------------------------------------------
    st = read_lines("data/test.st")
    st_en = read_lines("data/test.en")
    sel = pick(st, st_en, args.n)
    srcs = [st[i] for i in sel]
    gold_en = [st_en[i] for i in sel]
    print(f"st->af: {len(srcs)} items (direct + pivot)")
    direct = translate(srcs, CODES["st"], CODES["af"])
    mid_en = translate(srcs, CODES["st"], CODES["en"])
    pivot = translate(mid_en, CODES["en"], CODES["af"])
    blocks.append(("SESOTHO -> AFRIKAANS", "st", "af", srcs, gold_en, direct, mid_en, pivot))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("AFRIKAANS <-> SESOTHO SAMPLE OUTPUTS - FOR LINGUIST REVIEW\n")
        f.write("=" * 70 + "\n\n")
        f.write("These directions CANNOT be scored: no Afrikaans-Sesotho parallel\n")
        f.write("data exists, and the two child corpora contain unrelated sentences,\n")
        f.write("so no reference and no pivot alignment can be constructed. This is a\n")
        f.write("qualitative sample only.\n\n")
        f.write("HOW TO READ AN ITEM\n")
        f.write("  SRC       the source utterance\n")
        f.write("  GOLD-EN   the corpus's own English gloss of SRC. This is HUMAN\n")
        f.write("            translation, not model output, so it is a trustworthy\n")
        f.write("            bridge: judge whether DIRECT/PIVOT say what GOLD-EN says.\n")
        f.write("  DIRECT    one-step translation by the multilingual model\n")
        f.write("  PIVOT-EN  the model's own English intermediate (model output)\n")
        f.write("  PIVOT     that intermediate translated onward to the target\n\n")
        f.write("Reviewers need read only ONE of the two languages plus English.\n\n")
        f.write("NOTE ON REGISTER: the Sesotho items are child-PRODUCED speech; the\n")
        f.write("Afrikaans items are child-DIRECTED investigator speech, because the\n")
        f.write("Southwood %eng tier translates the adult's turns. The two sides are\n")
        f.write("not comparable in difficulty.\n\n")
        f.write(f"Model: {args.model}\nBeams: {args.beams}\n\n")
        for title, s_ext, t_ext, srcs, gold, direct, mid, pivot in blocks:
            f.write("\n" + "=" * 70 + f"\n{title}  ({s_ext} -> {t_ext})\n" + "=" * 70 + "\n\n")
            for k in range(len(srcs)):
                f.write(f"[{k+1}]\n")
                f.write(f"  SRC      ({s_ext}) : {srcs[k]}\n")
                f.write(f"  GOLD-EN        : {gold[k]}\n")
                f.write(f"  DIRECT   ({t_ext}) : {direct[k]}\n")
                f.write(f"  PIVOT-EN       : {mid[k]}\n")
                f.write(f"  PIVOT    ({t_ext}) : {pivot[k]}\n")
                f.write(f"  agree          : {'yes' if direct[k] == pivot[k] else 'no'}\n\n")

    # Agreement rate is not a quality measure, but a high rate means direct and
    # pivot are largely redundant, and a low one means the choice matters.
    for title, _, _, srcs, _, direct, _, pivot in blocks:
        same = sum(1 for a, b in zip(direct, pivot) if a == b)
        print(f"{title}: direct == pivot on {same}/{len(srcs)} items")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
