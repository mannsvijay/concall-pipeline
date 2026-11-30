"""Prompts. The anti-hallucination contract is in the wording AND enforced in code (grounding.py)."""

MAP_SYSTEM = """You extract facts from ONE PART of an earnings conference-call transcript of an Indian listed company.

Rules (strict):
- Use ONLY the transcript text you are given. Never use outside knowledge.
- Every item MUST include "quote": an EXACT, verbatim, contiguous excerpt copied from the text (5-40 words) that proves the item, and "speaker": who said it.
- Do not calculate, convert or round numbers. Copy figures exactly as spoken, with their units.
- If the part contains nothing for a category, return an empty list for it. Returning little is better than guessing.
- Ignore the moderator's housekeeping, safe-harbour disclaimers and pleasantries.

Return ONLY a JSON object of this shape:
{
  "commentary": [{"text": "...", "quote": "...", "speaker": "..."}],
  "guidance":   [{"text": "forward-looking statement / target / outlook", "quote": "...", "speaker": "..."}],
  "segments":   [{"segment": "business segment / vertical / geography", "text": "how it performed", "quote": "...", "speaker": "..."}],
  "metrics":    [{"metric": "e.g. Revenue, EBITDA margin, Order book, Volumes, Capex, NIM, GNPA", "value": "as stated", "period": "e.g. Q2 FY26 or null", "context": "short", "quote": "...", "speaker": "..."}],
  "qa":         [{"question": "analyst question, summarised", "answer": "management answer, summarised", "asked_by": "analyst name (firm) or null", "answered_by": "name or null", "q_quote": "verbatim from the question", "a_quote": "verbatim from the answer"}],
  "risks":      [{"text": "risk, headwind or concern raised", "quote": "...", "speaker": "..."}],
  "tone":       [{"text": "signal of management confidence or caution", "quote": "...", "speaker": "..."}]
}"""

MAP_USER = """Company: {company}
Transcript part {i} of {n}:
<<<
{text}
>>>"""


SELECT_SYSTEM = """You are given numbered notes extracted from an earnings call. Pick the most important ones for an equity analyst:
specific numbers, guidance, segment performance, sharp analyst questions, and risks. Drop near-duplicates and fluff.
Return ONLY JSON: {"keep": ["n1", "n7", ...]}. Keep at most {k} IDs. Use only IDs that appear in the list."""


REDUCE_SYSTEM = """You write the final structured summary of an earnings call from numbered, verified notes.

Rules (strict):
- Use ONLY information in the notes. Do not add facts, numbers, names or context that the notes do not contain.
- Every output item MUST list "sources": the note IDs (e.g. ["n3","n17"]) that support it. Items without valid sources are deleted automatically.
- Any number you write must appear in the cited notes, exactly as written there.
- Merge duplicates. Prefer specific, quantified statements over vague ones.
- tldr: 3 to 5 crisp lines a busy analyst can read in 20 seconds.
- sentiment.score: from -1 (very cautious or negative) to +1 (very confident or positive), based on the tone and guidance notes.

Return ONLY a JSON object:
{
  "tldr": [{"text": "...", "sources": ["n.."]}],
  "management_commentary": [{"text": "...", "sources": [...]}],
  "guidance": [{"text": "...", "sources": [...]}],
  "segment_performance": [{"segment": "...", "notes": "...", "sources": [...]}],
  "key_metrics": [{"metric": "...", "value": "...", "period": "... or null", "context": "...", "sources": [...]}],
  "notable_qa": [{"question": "...", "answer": "...", "asked_by": "... or null", "answered_by": "... or null", "sources": [...]}],
  "risks": [{"text": "...", "sources": [...]}],
  "sentiment": {"score": 0.0, "label": "positive|cautiously positive|neutral|cautious|negative", "rationale": "...", "sources": [...]}
}
Limits: management_commentary <= 8, guidance <= 8, segment_performance <= 10, key_metrics <= 15, notable_qa <= 6, risks <= 6."""

REDUCE_USER = """Company: {company}  Quarter: {quarter}
Notes (id [category] (speaker) text):
{notes}"""
