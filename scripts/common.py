"""
Shared helpers for the RQ3 data-pipeline scripts (parse_childes.py,
prepare_autshumato.py, make_splits.py, analyze_errors.py).

Deliberately NOT imported by train.py / evaluate.py: those two are kept
standalone so evaluation depends only on a saved model artefact and no training
code. This module is for the surrounding data/analysis tools,
which are new and carry no such constraint.
"""

import hashlib
import re


# ---------------- IO ----------------
def read_lines(path):
    """Read a UTF-8 text file into a list of rstripped lines (newline removed)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def write_lines(path, lines):
    """
    Write an iterable of strings as a UTF-8 file, one per line.

    newline="\\n" is explicit so generated corpora are LF on every platform.
    Without it Windows writes CRLF, which silently makes a generated copy of a
    corpus differ byte-for-byte from its LF source even when the content is
    identical — defeating the SHA-256 provenance manifests. Reading is
    unaffected either way (universal newlines normalises both), which is why
    the existing CRLF corpora under data/ trained correctly; they are left as
    they are so the hashes already reported against them stay valid.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(f"{line}\n")


def sha256_file(path, _bufsize=1 << 20):
    """Streamed SHA-256 of a file, for provenance manifests."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_aligned(src, tgt, name=""):
    """Mirror load_parallel()'s guarantee: source and target must line up 1:1."""
    if len(src) != len(tgt):
        raise ValueError(f"Misaligned {name}: {len(src)} src vs {len(tgt)} tgt lines")


# ---------------- CHAT (CHILDES) cleaning ----------------
# CHAT transcription markup that should be stripped from an utterance before it
# is used as model input/reference. This is intentionally conservative: it
# removes annotation, not content. See the CHAT manual (MacWhinney 2000) for the
# full inventory; the patterns below cover what appears in the Demuth Sesotho
# corpus's main and %eng tiers.
_CHAT_SCOPED       = re.compile(r"\[[^\]]*\]")     # [= gloss], [/], [//], [: text], [* err]
_CHAT_ANGLE        = re.compile(r"[<>]")           # <...> scope markers (keep the words inside)
_CHAT_SPECIAL_FORM = re.compile(r"@[a-zA-Z:]+")    # word@b, word@c family markers
_CHAT_PREFIX_SYM   = re.compile(r"[&+^~%]\S*")     # &=laughs, +..., ^, %... fragments
_CHAT_TIMING       = re.compile(r"\x15\d+_\d+\x15")  # 0_1234 bullet timing marks
_CHAT_UNINTELLIG   = re.compile(r"\b(xxx|yyy|www)\b")  # unintelligible / untranscribed
_CHAT_PUNCT_TOKENS = re.compile(r"[\[\]<>]")       # any stray brackets left over
_WS                = re.compile(r"\s+")


def clean_chat_utterance(text):
    """
    Strip CHAT annotation from a raw utterance line, returning plain text.

    Removes scoped comments/errors ([...]), special-form markers (@b, @c),
    &/+/^ prefixed codes, timing bullets, and xxx/yyy/www placeholders; collapses
    whitespace. Returns "" for a line that was pure annotation, so callers can
    drop empty results.
    """
    if text is None:
        return ""
    t = _CHAT_TIMING.sub(" ", text)
    t = _CHAT_SCOPED.sub(" ", t)
    t = _CHAT_SPECIAL_FORM.sub("", t)
    t = _CHAT_PREFIX_SYM.sub(" ", t)
    t = _CHAT_UNINTELLIG.sub(" ", t)
    t = _CHAT_ANGLE.sub(" ", t)
    t = _CHAT_PUNCT_TOKENS.sub(" ", t)
    return _WS.sub(" ", t).strip()
