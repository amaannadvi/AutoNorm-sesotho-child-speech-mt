"""
Parse Demuth Sesotho CHILDES .cha transcripts into a Sesotho->English parallel
corpus for the RQ3 evaluation set.

For every main utterance tier (`*CHI:`, `*MOT:`, ...) it pairs the cleaned
Sesotho utterance with the cleaned English translation on the following `%eng:`
dependent tier, and records the speaker code so child-produced (`CHI`) and
child-directed (caregiver) utterances can be separated later.

Usage:
    python scripts/parse_childes.py --input data/raw/childes_sesotho \
                                    --out-prefix data/childes/pairs
    # child-produced only:
    python scripts/parse_childes.py --input <dir> --speakers CHI

Outputs three line-aligned files: <prefix>.st, <prefix>.en, <prefix>.speaker

This targets the `%eng` tier as the reference translation, per the proposal.
It does not attempt morpheme (`%mor`/`%xcod`) parsing — that is the POS streams'
concern, not RQ3's.
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import clean_chat_utterance, write_lines, assert_aligned


def _iter_tiers(path):
    """
    Yield (marker, text) for each CHAT tier in a .cha file, joining continuation
    lines (which begin with a tab or space) onto the tier they extend. `marker`
    is e.g. "*CHI", "%eng"; header lines ("@...") are skipped.
    """
    marker, buf = None, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line:
                continue
            if line[0] in ("*", "%") and ":" in line:
                if marker is not None:
                    yield marker, " ".join(buf)
                head, _, rest = line.partition(":")
                marker, buf = head.strip(), [rest.strip()]
            elif line[0] in ("\t", " ") and marker is not None:
                buf.append(line.strip())            # continuation of current tier
            elif line.startswith("@"):
                if marker is not None:
                    yield marker, " ".join(buf)
                marker, buf = None, []               # header — flush, ignore
    if marker is not None:
        yield marker, " ".join(buf)


def parse_file(path, speakers=None):
    """
    Return a list of (speaker, sesotho, english) triples for one .cha file.
    A record is emitted when a main `*SPK:` tier is immediately followed (before
    the next main tier) by a `%eng:` tier, and both sides survive cleaning.
    """
    records = []
    pending_spk, pending_src = None, None
    for marker, text in _iter_tiers(path):
        if marker.startswith("*"):
            pending_spk = marker[1:]                 # e.g. "CHI"
            pending_src = clean_chat_utterance(text)
        elif marker == "%eng" and pending_spk is not None:
            eng = clean_chat_utterance(text)
            if pending_src and eng and (speakers is None or pending_spk in speakers):
                records.append((pending_spk, pending_src, eng))
            pending_spk, pending_src = None, None     # consumed
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="directory of .cha files (searched recursively) or a single file")
    ap.add_argument("--out-prefix", default="data/childes/pairs",
                    help="output prefix; writes <prefix>.{<src-ext>,en,speaker}")
    ap.add_argument("--src-ext", default="st",
                    help="extension for the source-language file. 'st' for the "
                         "Demuth Sesotho corpus (the default, so existing "
                         "invocations are unchanged); 'af' for the Southwood "
                         "Afrikaans corpus. The parser itself is language-"
                         "agnostic -- it pairs a main tier with the %%eng tier "
                         "that follows it -- so only the filename differs.")
    ap.add_argument("--speakers", default=None,
                    help="comma-separated speaker codes to keep (e.g. CHI). Default: all")
    args = ap.parse_args()

    speakers = set(args.speakers.split(",")) if args.speakers else None

    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, "**", "*.cha"), recursive=True))
    else:
        files = [args.input]
    if not files:
        raise SystemExit(f"No .cha files found under {args.input!r}")

    all_records = []
    for path in files:
        recs = parse_file(path, speakers)
        all_records.extend(recs)
        print(f"{os.path.basename(path)}: {len(recs)} pairs")

    if not all_records:
        raise SystemExit("No (utterance, %eng) pairs extracted — check the tier names.")

    spk = [r[0] for r in all_records]
    st  = [r[1] for r in all_records]
    en  = [r[2] for r in all_records]
    assert_aligned(st, en, "parsed")

    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    write_lines(f"{args.out_prefix}.{args.src_ext}", st)
    write_lines(f"{args.out_prefix}.en", en)
    write_lines(f"{args.out_prefix}.speaker", spk)

    from collections import Counter
    dist = Counter(spk).most_common()
    print(f"\nTotal: {len(all_records)} pairs from {len(files)} file(s)")
    print("By speaker: " + ", ".join(f"{s}={n}" for s, n in dist))
    print(f"Wrote {args.out_prefix}.{{{args.src_ext},en,speaker}}")


if __name__ == "__main__":
    main()
