"""PDF to clean, speaker-tagged transcript text.

Steps:
 1. Read text blocks with positions (PyMuPDF). If a page has two clear columns,
    read the left column fully before the right one.
 2. If the PDF has almost no text layer (it is scanned), OCR it with tesseract.
 3. Remove repeated headers/footers: lines in the top or bottom band that recur on
    many pages after digits are masked, e.g. "Infosys Limited | Page 3 of 22".
 4. Remove page numbers and fix hyphenation; join wrapped lines.
 5. Split into speaker turns on "Name:" labels ("Moderator:", "Salil Parekh:", ...).
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

log = logging.getLogger(__name__)

BAND = 0.08                  # top/bottom 8% of a page is header/footer territory
MIN_CHARS_PER_PAGE = 200     # below this on average we treat the PDF as scanned

PAGE_NO_RX = re.compile(r"^\s*(page\s*)?[-–]?\s*\d{1,3}\s*[-–]?\s*((of|/)\s*\d{1,3})?\s*$", re.I)
SPEAKER_RX = re.compile(
    r"^(?P<name>(?:Mr\.|Ms\.|Mrs\.|Dr\.|Shri\s)?\s?[A-Z][A-Za-z.'’\-]*(?:\s+[A-Z][A-Za-z.'’\-]*){0,5})"
    r"(?:\s*[-–,]\s*[A-Z][\w&.,'’\s\-]{0,60})?\s*:(?:\s+(?P<rest>.*))?\s*$"
)
NAME_LINE_RX = re.compile(r"^(?:Mr\.|Ms\.|Mrs\.|Dr\.)?\s?[A-Z][a-zA-Z.'’\-]+(?:\s+[A-Z][a-zA-Z.'’\-]+){1,3}$")
OPENER_RX = re.compile(r"^(Moderator|Operator)\s*:?$", re.I)
NOT_SPEAKERS = {"MANAGEMENT", "ANALYSTS", "PARTICIPANTS", "Note", "Disclaimer", "Date", "Time", "Page", "Source", "Ref", "Subject", "Sub", "Website", "Email", "Tel", "Fax", "Cin", "Q", "A"}


@dataclass
class Turn:
    speaker: str
    text: str


@dataclass
class Transcript:
    text: str                       # clean text, "Speaker: ..." paragraphs
    turns: list[Turn] = field(default_factory=list)
    pages: int = 0
    ocr_used: bool = False
    raw_chars: int = 0
    first_page: str = ""            # raw page-1 text before header removal (call date often lives in the header)

    @property
    def speakers(self) -> list[str]:
        seen: dict[str, None] = {}
        for t in self.turns:
            seen.setdefault(t.speaker, None)
        return list(seen)


# ---------- page reading ----------

def _page_lines(page: pymupdf.Page) -> list[tuple[float, str]]:
    """(relative_y, line) in reading order, with two-column pages handled."""
    h, w = page.rect.height or 1, page.rect.width or 1
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    mid = w / 2
    left = [b for b in blocks if b[2] <= mid + 5]
    right = [b for b in blocks if b[0] >= mid - 5]
    spanning = [b for b in blocks if b not in left and b not in right]
    two_col = len(left) >= 3 and len(right) >= 3 and len(spanning) <= max(2, len(blocks) // 5)
    if two_col:
        top_span = sorted([b for b in spanning if b[1] < h * 0.2], key=lambda b: b[1])
        rest_span = sorted([b for b in spanning if b[1] >= h * 0.2], key=lambda b: b[1])
        ordered = top_span + sorted(left, key=lambda b: b[1]) + sorted(right, key=lambda b: b[1]) + rest_span
    else:
        ordered = sorted(blocks, key=lambda b: (round(b[1] / 3), b[0]))
    out = []
    for b in ordered:
        for ln in b[4].splitlines():
            if ln.strip():
                out.append((b[1] / h, ln.strip()))
    return out


def _ocr_page(page: pymupdf.Page) -> list[tuple[float, str]]:
    import pytesseract  # optional dependency
    from PIL import Image

    pix = page.get_pixmap(dpi=220)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    data = pytesseract.image_to_string(img)
    lines = [ln.strip() for ln in data.splitlines() if ln.strip()]
    n = max(len(lines), 1)
    return [(i / n, ln) for i, ln in enumerate(lines)]


# ---------- cleaning ----------

def _mask(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower()).strip()


def _strip_headers_footers(pages: list[list[tuple[float, str]]]) -> list[list[str]]:
    n = len(pages)
    counts: Counter[str] = Counter()
    for lines in pages:
        seen = {_mask(t) for y, t in lines if y < BAND or y > 1 - BAND}
        counts.update(seen)
    threshold = max(2, int(n * 0.4)) if n >= 3 else n + 1
    repeated = {k for k, c in counts.items() if c >= threshold}
    cleaned = []
    for lines in pages:
        keep = []
        for y, t in lines:
            if (y < BAND or y > 1 - BAND) and _mask(t) in repeated:
                continue
            if PAGE_NO_RX.match(t):
                continue
            keep.append(t)
        cleaned.append(keep)
    return cleaned


def _is_speaker_line(line: str) -> re.Match | None:
    m = SPEAKER_RX.match(line)
    if not m:
        return None
    name = m.group("name").strip()
    first = name.split()[0].rstrip(".")
    if first in NOT_SPEAKERS or name in NOT_SPEAKERS or len(name) < 2:
        return None
    if name.isupper() and name.lower() not in ("moderator", "operator"):  # "MANAGEMENT:", "CORPORATE PARTICIPANTS:" headings
        return None
    if re.search(r"\d", name):
        return None
    return m


def _candidate_names(pages: list[list[str]]) -> set[str]:
    """Names from the participants list on the first pages. Some transcripts (e.g. Infosys) print the speaker's
    name alone on a line with no colon, so these names are the only way to spot a new turn."""
    names = set()
    for page in pages[:2]:
        for ln in page:
            ln = ln.strip()
            if NAME_LINE_RX.match(ln) and len(ln) <= 40:
                names.add(re.sub(r"^(Mr\.|Ms\.|Mrs\.|Dr\.)\s*", "", ln))
    return names


def _join_lines(lines: list[str], known_names: set[str] | None = None) -> list[Turn]:
    known_names = known_names or set()
    turns: list[Turn] = []
    speaker, buf = "Unknown", []
    started = False  # bare-name labels only count once the call has begun (after "Moderator")

    def flush():
        txt = " ".join(buf)
        txt = re.sub(r"(\w)- (\w)", r"\1\2", txt)  # de-hyphenate wrapped words
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt:
            if turns and turns[-1].speaker == speaker:
                turns[-1].text += " " + txt
            else:
                turns.append(Turn(speaker, txt))

    for ln in lines:
        bare = ln.strip()
        if OPENER_RX.match(bare):
            started = True
            flush()
            buf, speaker = [], "Moderator"
            continue
        if started and bare in known_names:
            flush()
            buf, speaker = [], bare
            continue
        m = _is_speaker_line(ln)
        if m:
            if m.group("name").strip().lower() in ("moderator", "operator"):
                started = True
            flush()
            buf = []
            speaker = re.sub(r"\s+", " ", m.group("name")).strip()
            rest = (m.group("rest") or "").strip()
            if rest:
                buf.append(rest)
        else:
            buf.append(ln)
    flush()
    return turns


def extract_pdf(path: Path, ocr: bool = True) -> Transcript:
    doc = pymupdf.open(path)
    pages = [_page_lines(p) for p in doc]
    raw_chars = sum(len(t) for lines in pages for _, t in lines)
    ocr_used = False
    if ocr and doc.page_count and raw_chars / doc.page_count < MIN_CHARS_PER_PAGE:
        try:
            log.info("%s looks scanned (%d chars/page); running OCR", path.name, raw_chars // max(doc.page_count, 1))
            pages = [_ocr_page(p) for p in doc]
            ocr_used = True
        except Exception as e:  # tesseract missing or failed; keep whatever text we had
            log.warning("OCR unavailable/failed for %s: %s", path.name, e)
    first_page = "\n".join(t for _, t in pages[0]) if pages else ""
    cleaned = _strip_headers_footers(pages)
    flat = [ln for page in cleaned for ln in page]
    turns = _join_lines(flat, _candidate_names(cleaned))
    text = "\n\n".join(f"{t.speaker}: {t.text}" for t in turns)
    return Transcript(text=text, turns=turns, pages=doc.page_count, ocr_used=ocr_used, raw_chars=raw_chars,
                      first_page=first_page)


def is_probably_transcript(t: Transcript) -> bool:
    """Guard against a mislabelled filing (e.g. a 'transcript' that is a 1-page cover letter)."""
    words = len(t.text.split())
    return words > 600 and len(t.speakers) >= 3
