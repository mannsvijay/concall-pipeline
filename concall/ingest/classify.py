"""Decide whether an announcement is a concall transcript.

Exchanges file hundreds of announcements a day. Category alone is not reliable:
the "Analyst / Investor Meet" bucket mixes schedules, presentations, audio
links and transcripts. So we score the subject/headline/category/attachment
name together and return one of four kinds. Keeping AUDIO_ONLY and
INTIMATION (rather than discarding them) lets the UI show "call happened,
transcript pending", which is the bonus case in the brief.
"""

from __future__ import annotations

import re

from ..models import FilingKind

TRANSCRIPT_RX = re.compile(r"\btranscripts?\b|\btranscription\b", re.I)
CALL_RX = re.compile(
    r"earnings?\s*call|conference\s*call|con\.?\s*call|concall|analysts?\s*(/|and|&)?\s*(institutional\s*)?investors?\s*meet|"
    r"investor\s*call|analyst\s*meet|post[- ]results?\s*call|results?\s*call",
    re.I,
)
AUDIO_RX = re.compile(r"audio|recording|webcast|voice\s*clip|weblink", re.I)
INTIMATION_RX = re.compile(r"schedule|intimation\s+of|will\s+(be\s+)?(held|host)|invite|invitation|to\s+be\s+held|upcoming", re.I)
NOT_TRANSCRIPT_RX = re.compile(r"presentation|press\s*release|outcome\s+of\s+board|newspaper", re.I)


def classify(*texts: str | None) -> FilingKind:
    blob = " ".join(t for t in texts if t)
    if not blob.strip():
        return FilingKind.OTHER
    has_call = bool(CALL_RX.search(blob))
    if TRANSCRIPT_RX.search(blob) and (has_call or "meet" in blob.lower()):
        return FilingKind.TRANSCRIPT
    if TRANSCRIPT_RX.search(blob) and not NOT_TRANSCRIPT_RX.search(blob):
        # e.g. "Transcript - Q2 FY26" with the category carrying the call context
        return FilingKind.TRANSCRIPT
    if has_call and AUDIO_RX.search(blob):
        return FilingKind.AUDIO_ONLY
    if has_call and INTIMATION_RX.search(blob):
        return FilingKind.INTIMATION
    return FilingKind.OTHER
