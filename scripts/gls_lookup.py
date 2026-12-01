"""
Recover the raw Sesotho utterance for a %gls line from the Demuth CHILDES source.

The translation models are trained on the *utterance* tier, not the morpheme
gloss, so a list of %gls strings cannot be fed to them directly. This builds an
index over the raw .cha files mapping each %gls line back to the utterance tier
above it, along with the speaker and the %eng reference where one exists.

A CHAT record looks like:

    *MHL:   ere mphe ntho ena .
    %gls:   er-e m-ph-e ntho ena .
    %xcod:  v^say-m^i om1s-v^give-m^i thing(9 , 10) d9 .
    %eng:   Say give me this thing

Tiers wrap with a leading tab on continuation lines, which are joined here.

Matching is done on a normalised form (lowercased, whitespace collapsed) and
falls back to a hyphen-stripped form, since %gls marks morpheme boundaries that
the utterance tier does not. Ambiguous keys -- the same gloss occurring in
several places -- are reported rather than silently resolved, because child
speech is repetitive enough that this is common.

    python scripts/gls_lookup.py --query "er-e m-ph-e ntho ena ."
    python scripts/gls_lookup.py --file my_gls_lines.txt --out recovered.tsv
    python scripts/gls_lookup.py --stats
"""
import argparse
import os
import re
import sys
import glob
from collections import defaultdict

DEMUTH = os.path.join("data", "Demuth")


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def nohyph(t):
    """Drop morpheme boundaries and parenthesised material the gloss adds."""
    t = re.sub(r"\([^)]*\)", "", t)
    return re.sub(r"\s+", " ", t.replace("-", "").replace("_", " ")).strip().lower()


def nopunct(t):
    """As nohyph, but also without the utterance-final punctuation token.

    Gloss lines quoted out of an annotation tool routinely lose the trailing
    "." or "?" that the corpus carries, which otherwise misses every record.
    """
    t = nohyph(t)
    return re.sub(r"\s*[.?!]+$", "", t).strip()


def parse_file(path):
    """Yield (speaker, utterance, gls, eng) for every record carrying a %gls."""
    with open(path, encoding="utf-8", errors="replace") as f:
        raw = f.read().split("\n")

    # Join tier continuations (lines beginning with a tab).
    lines = []
    for ln in raw:
        if ln.startswith("\t") and lines:
            lines[-1] += " " + ln.strip()
        else:
            lines.append(ln.rstrip("\r"))

    speaker = utt = gls = eng = None
    for ln in lines:
        m = re.match(r"^\*([A-Z0-9]{2,4}):\s*(.*)$", ln)
        if m:
            if gls is not None:
                yield speaker, utt, gls, eng
            speaker, utt = m.group(1), m.group(2).strip()
            gls = eng = None
            continue
        m = re.match(r"^%gls:\s*(.*)$", ln)
        if m:
            gls = m.group(1).strip()
            continue
        m = re.match(r"^%eng:\s*(.*)$", ln)
        if m:
            eng = m.group(1).strip()
            continue
        if ln.startswith("@End") and gls is not None:
            yield speaker, utt, gls, eng
            speaker = utt = gls = eng = None
    if gls is not None:
        yield speaker, utt, gls, eng


def build(root=DEMUTH):
    exact, loose, bare = defaultdict(list), defaultdict(list), defaultdict(list)
    files = sorted(glob.glob(os.path.join(root, "*", "*.cha")))
    n = 0
    for p in files:
        child = os.path.basename(os.path.dirname(p))
        session = os.path.basename(p)
        for speaker, utt, gls, eng in parse_file(p):
            if not gls or not utt:
                continue
            rec = dict(speaker=speaker, utt=utt, gls=gls, eng=eng,
                       child=child, session=session)
            exact[norm(gls)].append(rec)
            loose[nohyph(gls)].append(rec)
            bare[nopunct(gls)].append(rec)
            n += 1
    return exact, loose, bare, n, len(files)


def lookup(q, exact, loose, bare):
    """Return (records, how) for one gloss string, most exact match first."""
    hits = exact.get(norm(q))
    if hits:
        return hits, "exact"
    hits = loose.get(nohyph(q))
    if hits:
        return hits, "hyphen-insensitive"
    hits = bare.get(nopunct(q))
    if hits:
        return hits, "punctuation-insensitive"
    # Fragment: the query is a token sequence inside a longer gloss line.
    needle = nopunct(q)
    if needle:
        for key, recs in bare.items():
            if (" " + needle + " ") in (" " + key + " "):
                return recs, "FRAGMENT of a longer utterance"
    return [], "miss"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", help="a single %%gls string")
    ap.add_argument("--file", help="file of %%gls strings, one per line")
    ap.add_argument("--out", help="write recovered utterances to this TSV")
    ap.add_argument("--stats", action="store_true", help="index statistics only")
    ap.add_argument("--root", default=DEMUTH)
    args = ap.parse_args()

    exact, loose, bare, n, nfiles = build(args.root)
    print("indexed %d records with a %%gls tier from %d transcripts" % (n, nfiles),
          file=sys.stderr)
    print("distinct gloss strings: %d exact, %d hyphen-insensitive"
          % (len(exact), len(loose)), file=sys.stderr)

    if args.stats:
        amb = sum(1 for v in exact.values() if len({r["utt"] for r in v}) > 1)
        print("gloss strings mapping to more than one distinct utterance: %d (%.1f%%)"
              % (amb, 100.0 * amb / max(len(exact), 1)), file=sys.stderr)
        with_eng = sum(1 for v in exact.values() for r in v if r["eng"])
        print("records carrying a %%eng reference: %d (%.1f%%)"
              % (with_eng, 100.0 * with_eng / max(n, 1)), file=sys.stderr)
        return

    queries = []
    if args.query:
        queries.append(args.query)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            queries += [ln.strip() for ln in f if ln.strip()]
    if not queries:
        ap.error("give --query, --file, or --stats")

    rows, missed = [], 0
    for q in queries:
        hits, how = lookup(q, exact, loose, bare)
        if not hits:
            missed += 1
            rows.append((q, "", "", "", "MISS"))
            continue
        utts = {r["utt"] for r in hits}
        r = hits[0]
        note = how if len(utts) == 1 else "%s, %d distinct utterances" % (how, len(utts))
        rows.append((q, r["utt"], r["eng"] or "", "%s/%s" % (r["child"], r["session"]), note))

    out = open(args.out, "w", encoding="utf-8", newline="\n") if args.out else sys.stdout
    print("gls\tutterance\teng_reference\tsource\tnote", file=out)
    for row in rows:
        print("\t".join(row), file=out)
    if args.out:
        out.close()
        print("wrote %s" % args.out, file=sys.stderr)
    print("%d queries, %d recovered, %d missed"
          % (len(queries), len(queries) - missed, missed), file=sys.stderr)


if __name__ == "__main__":
    main()
