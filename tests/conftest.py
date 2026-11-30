"""Shared fixtures: a synthetic transcript PDF and a scripted fake LLM.

The transcript is for a FICTIONAL company ("Example Industries Ltd") and exists only to exercise the
code paths: headers/footers, page numbers, speaker labels, multiple chunks, and grounding.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

SPEAKERS_BODY = [
    ("Moderator", "Ladies and gentlemen, good day and welcome to the Q2 FY26 earnings conference call of Example Industries Limited. "
                  "As a reminder, all participant lines will be in listen-only mode. I now hand the conference over to Mr. Ravi Kumar."),
    ("Ravi Kumar", "Thank you. Good evening everyone. Revenue for the quarter grew 14% year on year to Rs 1,250 crore. "
                   "EBITDA margin expanded to 18.5% driven by better mix and lower input costs. "
                   "Our order book stands at Rs 6,400 crore, which gives us strong visibility for the next eighteen months. "
                   "The industrial segment grew 21% while the consumer segment was flat due to weak rural demand."),
    ("Priya Shah", "On guidance, we expect revenue growth of 12% to 15% for FY26 and we plan capex of Rs 300 crore for the new Pune plant. "
                   "We remain confident about export demand, although we are watching freight costs carefully."),
]
QA = [
    ("Ankit Mehta", "Thanks for the opportunity. My question is on the consumer segment. When do you expect rural demand to recover?"),
    ("Ravi Kumar", "We think rural demand should start improving in the second half, helped by a good monsoon, but we are not building that into our numbers yet."),
    ("Sneha Rao", "Could you talk about working capital? Receivable days seem to have gone up this quarter."),
    ("Priya Shah", "Yes, receivable days went up to 72 days from 65 days because of a few large government projects. We expect this to normalise by year end."),
]
FILLER = ("We continue to invest in people, processes and technology to build a stronger organisation for the long term, "
          "and we thank our employees, customers and shareholders for their continued support. ")


def build_transcript_pdf(path: Path, pages: int = 10, filler_repeat: int = 5) -> Path:
    doc = pymupdf.open()
    turns = list(SPEAKERS_BODY)
    for i in range(pages - 2):
        turns.append(("Ravi Kumar" if i % 2 else "Priya Shah", FILLER * filler_repeat))
    turns += QA
    turns.append(("Moderator", "Thank you. On behalf of Example Industries Limited, that concludes this conference call."))
    per_page = max(1, len(turns) // pages + 1)
    for p in range(pages):
        page = doc.new_page()
        page.insert_text((50, 30), "Example Industries Limited", fontsize=9)
        page.insert_text((400, 30), "November 12, 2025", fontsize=9)
        body = "\n\n".join(f"{s}: {t}" for s, t in turns[p * per_page : (p + 1) * per_page])
        page.insert_textbox(pymupdf.Rect(50, 60, 545, 790), body, fontsize=9.5)
        page.insert_text((280, 820), f"Page {p + 1} of {pages}", fontsize=8)
    doc.save(path)
    return path


@pytest.fixture
def transcript_pdf(tmp_path) -> Path:
    return build_transcript_pdf(tmp_path / "example_q2fy26.pdf")


class FakeLLM:
    """Pretends to be the model. Map: turns sentences containing numbers into metric notes with real quotes,
    plus one FABRICATED note per chunk (must be dropped by grounding).
    Reduce: cites real notes, plus one claim with a bogus id and one with an invented number (both must be dropped)."""

    model = "fake-llm"

    def __init__(self):
        self.calls = {"map": 0, "select": 0, "reduce": 0}

    async def complete_json(self, system: str, user: str) -> dict:
        if "ONE PART" in system:
            self.calls["map"] += 1
            text = user.split("<<<", 1)[1].rsplit(">>>", 1)[0]
            out = {k: [] for k in ("commentary", "guidance", "segments", "metrics", "qa", "risks", "tone")}
            for para in text.split("\n\n"):
                if ":" not in para:
                    continue
                spk, body = para.split(":", 1)
                for sent in re.split(r"(?<=[.?])\s+", body.strip()):
                    if re.search(r"\d", sent) and len(sent) > 30:
                        num = re.search(r"\d[\d,.]*%?", sent).group(0)
                        out["metrics"].append({"metric": sent.split()[0], "value": num, "period": None,
                                               "context": "", "quote": sent, "speaker": spk})
                    if "expect" in sent:
                        out["guidance"].append({"text": sent, "quote": sent, "speaker": spk})
                    if "weak" in sent or "watching" in sent:
                        out["risks"].append({"text": sent, "quote": sent, "speaker": spk})
            out["commentary"].append({"text": "Management announced a 50% dividend hike",
                                      "quote": "we are delighted to announce a fifty percent dividend hike", "speaker": "CEO"})
            return out
        if "Pick the most important" in system:
            self.calls["select"] += 1
            ids = re.findall(r"^(n\d+)", user, re.M)
            return {"keep": ids[: max(5, len(ids) // 2)]}
        self.calls["reduce"] += 1
        notes = re.findall(r"^(n\d+) \[(\w+)\] \(([^)]*)\) (.*)$", user, re.M)
        metric_notes = [n for n in notes if n[1] == "metrics"]
        guid = [n for n in notes if n[1] == "guidance"]
        risks = [n for n in notes if n[1] == "risks"]
        return {
            "tldr": [{"text": n[3][:120], "sources": [n[0]]} for n in metric_notes[:3]]
                    + [{"text": "Profit doubled to Rs 999 crore", "sources": [metric_notes[0][0]]}],
            "management_commentary": [{"text": "Bogus claim", "sources": ["n999"]}],
            "guidance": [{"text": n[3], "sources": [n[0]]} for n in guid],
            "segment_performance": [],
            "key_metrics": [{"metric": n[3].split(":")[0], "value": n[3].split(":")[1].split("(")[0].strip(),
                             "period": None, "context": "", "sources": [n[0]]} for n in metric_notes],
            "notable_qa": [],
            "risks": [{"text": n[3], "sources": [n[0]]} for n in risks],
            "sentiment": {"score": 0.4, "label": "cautiously positive", "rationale": "Management guided to growth.",
                          "sources": [guid[0][0]] if guid else []},
        }


@pytest.fixture
def fake_llm():
    return FakeLLM()
