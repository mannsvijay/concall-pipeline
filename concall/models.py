"""Data shapes shared between stages.

`Filing` is what ingest produces. `ConcallSummary` is the public output schema
(JSON on disk, REST, WebSocket). It extends the schema in the brief: every
claim carries the verbatim transcript quote(s) it came from, so a reader or a
downstream service can check any line without opening the PDF.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class FilingKind(str, Enum):
    TRANSCRIPT = "transcript"      # the thing we want
    AUDIO_ONLY = "audio_only"      # recording link filed, transcript not yet up
    INTIMATION = "intimation"      # "call scheduled on ..." notice
    OTHER = "other"


class Filing(BaseModel):
    source: str                    # "NSE" | "BSE"
    exchange_id: str               # NSE seq_id / BSE NEWSID: unique per source
    company_key: str | None = None # internal key from companies.yaml (None in WATCH_ALL mode if unknown)
    company_name: str = ""
    nse_symbol: str | None = None
    scrip_code: str | None = None
    headline: str = ""
    category: str = ""
    filed_at: datetime | None = None
    attachment_url: str | None = None
    xbrl_url: str | None = None
    kind: FilingKind = FilingKind.OTHER

    @property
    def uid(self) -> str:
        return f"{self.source}:{self.exchange_id}"


# ---------------- output schema ----------------

class Evidence(BaseModel):
    quote: str = Field(description="Verbatim excerpt from the transcript")
    speaker: str | None = None


class Claim(BaseModel):
    text: str
    evidence: list[Evidence] = []


class SegmentNote(BaseModel):
    segment: str
    notes: str
    evidence: list[Evidence] = []


class Metric(BaseModel):
    metric: str
    value: str
    period: str | None = None
    context: str | None = None
    evidence: list[Evidence] = []


class QA(BaseModel):
    question: str
    answer: str
    asked_by: str | None = None
    answered_by: str | None = None
    evidence: list[Evidence] = []


class Sentiment(BaseModel):
    score: float = Field(0.0, ge=-1.0, le=1.0, description="-1 very cautious .. +1 very confident")
    label: str = "neutral"
    rationale: Claim | None = None


class PipelineInfo(BaseModel):
    model: str = ""
    chunks: int = 0
    notes_extracted: int = 0
    notes_dropped_ungrounded: int = 0
    claims_dropped_ungrounded: int = 0
    transcript_chars: int = 0
    pages: int = 0
    ocr_used: bool = False
    processed_at: datetime | None = None
    seconds: float = 0.0


class ConcallSummary(BaseModel):
    id: str = ""                         # "<company_key>-<quarter>" e.g. INFY-Q2FY26
    company: str
    company_key: str | None = None
    sector: str | None = None
    scrip_code: str | None = None
    nse_symbol: str | None = None
    quarter: str | None = None           # "Q2 FY26"
    call_date: str | None = None         # ISO date
    source: str                          # exchange we processed first
    source_url: str | None = None
    also_filed_on: list[dict] = []       # duplicates seen on the other exchange
    tldr: list[Claim] = []
    management_commentary: list[Claim] = []
    guidance: list[Claim] = []
    segment_performance: list[SegmentNote] = []
    key_metrics: list[Metric] = []
    notable_qa: list[QA] = []
    risks: list[Claim] = []
    sentiment: Sentiment = Sentiment()
    participants: list[str] = []
    pipeline: PipelineInfo = PipelineInfo()
