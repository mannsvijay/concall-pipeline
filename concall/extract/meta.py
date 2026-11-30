"""Metadata: quarter and call date, from XBRL when available, else from the transcript text."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date, datetime
from pathlib import Path

MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
DATE_RX = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTHS})[,\s]+(20\d\d)\b|\b({MONTHS})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d\d)\b", re.I)
QTR_RX = re.compile(r"\bQ([1-4])\s*[-' ]?\s*FY\s*'?(20)?(\d\d)\b", re.I)
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
QTR_WORDS_RX = re.compile(r"\b(first|second|third|fourth)\s+quarter\s+(?:of\s+)?(?:fiscal\s+(?:year\s+)?|FY\s*'?)(20)?(\d\d)\b", re.I)


def quarter_from_text(text: str) -> str | None:
    head = text[:8000]
    m = QTR_RX.search(head)
    if m:
        return f"Q{m.group(1)} FY{m.group(3)}"
    m = QTR_WORDS_RX.search(head)
    if m:
        return f"Q{ORD[m.group(1).lower()]} FY{m.group(3)}"
    return None


def quarter_from_call_date(d: date) -> str:
    """Indian FY runs Apr-Mar. A call in Jul-Sep discusses Q1, Oct-Dec Q2, Jan-Mar Q3, Apr-Jun Q4 (of the previous FY)."""
    m, y = d.month, d.year
    if 7 <= m <= 9:
        q, fy = 1, y + 1
    elif 10 <= m <= 12:
        q, fy = 2, y + 1
    elif 1 <= m <= 3:
        q, fy = 3, y
    else:
        q, fy = 4, y
    return f"Q{q} FY{str(fy)[-2:]}"


def call_date_from_text(text: str) -> date | None:
    m = DATE_RX.search(text[:5000])
    if not m:
        return None
    try:
        if m.group(1):
            return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").date()
        return datetime.strptime(f"{m.group(5)} {m.group(4)} {m.group(6)}", "%d %B %Y").date()
    except ValueError:
        return None


def parse_xbrl(path: Path) -> dict:
    """Best-effort, namespace-agnostic read of an exchange announcement XBRL file."""
    want = {
        "company": ("nameofthecompany", "companyname", "nameofcompany"),
        "scrip_code": ("scripcode", "bsescripcode"),
        "nse_symbol": ("nsesymbol", "symbol"),
        "event_date": ("dateofevent", "dateofmeeting", "dateofintimation", "dateofthemeet"),
        "subject": ("subjectofannouncement", "subject", "categoryofannouncement"),
    }
    out: dict = {}
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return out
    for el in root.iter():
        local = el.tag.rsplit("}", 1)[-1].lower()
        val = (el.text or "").strip()
        if not val:
            continue
        for field, names in want.items():
            if field not in out and local in names:
                out[field] = val
    return out
