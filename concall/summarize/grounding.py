"""Code-level checks that every claim is grounded in the transcript.

Layer 1 (map output): each note's quote must actually occur in the chunk it came from.
         The match is fuzzy so it tolerates whitespace, smart quotes and small OCR noise.
Layer 2 (map output): every number in a note's value or text must occur in its own quote.
Layer 3 (reduce output): every final claim must cite existing note IDs, and every number
         it states must occur in those notes. Anything that fails is dropped and counted.
"""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

QUOTE_THRESHOLD = 88
NUM_RX = re.compile(r"\d+(?:[.,]\d+)*")
# Tokens whose digits are labels rather than facts: Q2, FY26, H1, 9M, 2QFY26 etc.
LABEL_RX = re.compile(r"\b(?:\d?Q[1-4]|Q[1-4]\s*FY\s*'?\d{2,4}|FY\s*'?\d{2,4}|H[12]|[1-9]M)\b", re.I)
# Names that contain digits are not figures: GLP-1, IL-23, PCSK9, COVID-19, Category 2A.
NAME_RX = re.compile(r"\b[A-Za-z]{2,}-?\d+[A-Za-z]?\b|\b\d+[A-Za-z]\b(?!\s*(?:bn|mn|cr|k)\b)")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in_text(quote: str, text_norm: str) -> bool:
    q = norm(quote)
    if len(q) < 12:
        return False
    if q in text_norm:
        return True
    al = fuzz.partial_ratio_alignment(q, text_norm, score_cutoff=QUOTE_THRESHOLD)
    if al is None:
        return False
    # Fuzzy matching forgives typos, never figures: a quote with "41%" must not match a window saying "14%".
    window = text_norm[max(0, al.dest_start - 5) : al.dest_end + 5]
    return numbers(q) <= numbers(window)


def numbers(s: str | None) -> set[str]:
    if not s:
        return set()
    s = LABEL_RX.sub(" ", s)
    s = NAME_RX.sub(" ", s)
    out = set()
    for n in NUM_RX.findall(s):
        n = n.replace(",", "")
        n = n.rstrip(".")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


def numbers_supported(claim: str | None, support: str) -> bool:
    return numbers(claim) <= numbers(support)
