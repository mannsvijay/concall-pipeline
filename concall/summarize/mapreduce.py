"""Long-transcript strategy: map, verify, (select), reduce, verify.

    transcript ─► chunks ─► MAP (parallel, one per chunk) ─► notes with verbatim quotes
                                   │ grounding check vs the chunk: drop unverifiable notes
                                   ▼
                      verified notes n1..nN (each carries its own evidence)
                                   │ if too many for one context: SELECT rounds pick IDs only
                                   ▼
                      REDUCE ─► final JSON whose every item cites note IDs
                                   │ grounding check: IDs exist and numbers are in those notes
                                   ▼
                      ConcallSummary with evidence attached from the cited notes

The SELECT step only returns note IDs; it never rewrites text, so it cannot introduce
new claims. The final evidence comes from the notes' quotes, never from the model's reduce output.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from ..extract.pdf import Transcript
from ..models import QA, Claim, Evidence, Metric, PipelineInfo, SegmentNote, Sentiment
from . import prompts
from .chunking import chunk_turns, est_tokens
from .grounding import norm, numbers_supported, quote_in_text
from .llm import LLM

log = logging.getLogger(__name__)

REDUCE_BUDGET_TOKENS = 9000
# Fixed order (not a set): note IDs, and therefore reduce prompts and cache keys, must be identical across runs.
LABELS = ("metrics", "qa", "guidance", "risks", "tone", "commentary", "segments")


@dataclass
class Note:
    id: str
    category: str
    data: dict
    evidence: list[Evidence]

    def line(self) -> str:
        d = self.data
        if self.category == "metrics":
            body = f"{d.get('metric')}: {d.get('value')} ({d.get('period') or 'n/a'}) - {d.get('context') or ''}"
        elif self.category == "segments":
            body = f"{d.get('segment')}: {d.get('text')}"
        elif self.category == "qa":
            body = f"Q ({d.get('asked_by') or 'analyst'}): {d.get('question')} | A ({d.get('answered_by') or 'mgmt'}): {d.get('answer')}"
        else:
            body = d.get("text", "")
        spk = d.get("speaker") or d.get("answered_by") or ""
        return f"{self.id} [{self.category}] ({spk}) {body}"

    def support_text(self) -> str:
        return " ".join([self.line()] + [e.quote for e in self.evidence])


def _s(x) -> str:
    return x.strip() if isinstance(x, str) else ""


def verify_map_output(raw: dict, chunk_text: str) -> tuple[list[tuple[str, dict, list[Evidence]]], int]:
    """Keep only items whose quotes are really in the chunk and whose numbers are in the quote."""
    text_n = norm(chunk_text)
    kept, dropped = [], 0
    for cat in LABELS:
        for item in raw.get(cat) or []:
            if not isinstance(item, dict):
                dropped += 1
                continue
            if cat == "qa":
                aq, qq = _s(item.get("a_quote")), _s(item.get("q_quote"))
                ok = aq and quote_in_text(aq, text_n) and (not qq or quote_in_text(qq, text_n))
                ok = ok and numbers_supported(_s(item.get("answer")), f"{aq} {qq}")
                ev = [Evidence(quote=qq, speaker=_s(item.get("asked_by")) or None)] if qq else []
                ev.append(Evidence(quote=aq, speaker=_s(item.get("answered_by")) or None))
            else:
                q = _s(item.get("quote"))
                claim = f"{_s(item.get('value'))} {_s(item.get('text'))}"
                ok = q and quote_in_text(q, text_n) and numbers_supported(claim, q)
                ev = [Evidence(quote=q, speaker=_s(item.get("speaker")) or None)]
            if ok:
                kept.append((cat, item, ev))
            else:
                dropped += 1
    return kept, dropped


async def _map(llm: LLM, company: str, chunks) -> tuple[list[Note], int]:
    async def one(c):
        user = prompts.MAP_USER.format(company=company, i=c.index + 1, n=len(chunks), text=c.text)
        try:
            raw = await llm.complete_json(prompts.MAP_SYSTEM, user)
        except Exception as e:  # one bad chunk should not sink the whole call
            log.warning("map failed for chunk %d: %s", c.index, e)
            return [], 0
        return verify_map_output(raw, c.text)

    results = await asyncio.gather(*(one(c) for c in chunks))
    notes, dropped = [], 0
    for kept, d in results:
        dropped += d
        for cat, item, ev in kept:
            notes.append(Note(id=f"n{len(notes) + 1}", category=cat, data=item, evidence=ev))
    return notes, dropped


PRIORITY = {"metrics": 0, "guidance": 1, "segments": 2, "qa": 3, "risks": 4, "commentary": 5, "tone": 6}


async def _select(llm: LLM, notes: list[Note]) -> list[Note]:
    """Shrink the note set until it fits the reduce budget, choosing IDs only."""
    by_id = {n.id: n for n in notes}
    rounds = 0
    while sum(est_tokens(n.line()) for n in notes) > REDUCE_BUDGET_TOKENS and rounds < 3:
        rounds += 1
        batches, cur, size = [], [], 0
        for n in notes:
            t = est_tokens(n.line())
            if cur and size + t > REDUCE_BUDGET_TOKENS:
                batches.append(cur)
                cur, size = [], 0
            cur.append(n)
            size += t
        batches.append(cur)

        async def pick(batch):
            k = max(5, int(len(batch) * 0.45))
            sys_prompt = prompts.SELECT_SYSTEM.replace("{k}", str(k))
            try:
                out = await llm.complete_json(sys_prompt, "\n".join(n.line() for n in batch))
                ids = [i for i in out.get("keep", []) if i in by_id and by_id[i] in batch][:k]
                if ids:
                    return [by_id[i] for i in ids]
            except Exception as e:
                log.warning("select failed: %s", e)
            return sorted(batch, key=lambda n: PRIORITY.get(n.category, 9))[:k]  # deterministic fallback

        picked = await asyncio.gather(*(pick(b) for b in batches))
        keep_ids = {n.id for group in picked for n in group}
        notes = [n for n in notes if n.id in keep_ids]
    # final hard cap, in case the model refused to shrink
    if sum(est_tokens(n.line()) for n in notes) > REDUCE_BUDGET_TOKENS:
        notes = sorted(notes, key=lambda n: PRIORITY.get(n.category, 9))
        out, size = [], 0
        for n in notes:
            size += est_tokens(n.line())
            if size > REDUCE_BUDGET_TOKENS:
                break
            out.append(n)
        notes = sorted(out, key=lambda n: int(n.id[1:]))
    return notes


def _resolve(item: dict, by_id: dict[str, Note], fields: tuple[str, ...]) -> list[Evidence] | None:
    ids = [s for s in (item.get("sources") or []) if isinstance(s, str) and s in by_id]
    if not ids:
        return None
    support = " ".join(by_id[i].support_text() for i in ids)
    claim = " ".join(_s(item.get(f)) for f in fields)
    if not numbers_supported(claim, support):
        return None
    ev: list[Evidence] = []
    for i in ids:
        for e in by_id[i].evidence:
            if e.quote not in {x.quote for x in ev}:
                ev.append(e)
    return ev[:4]


def build_summary_parts(out: dict, notes: list[Note]) -> tuple[dict, int]:
    by_id = {n.id: n for n in notes}
    dropped = 0
    res: dict = {}

    def claims(key: str, limit: int) -> list[Claim]:
        nonlocal dropped
        acc, seen = [], set()
        for it in (out.get(key) or [])[:limit]:
            if not isinstance(it, dict) or not _s(it.get("text")) or norm(it["text"]) in seen:
                continue
            seen.add(norm(it["text"]))
            ev = _resolve(it, by_id, ("text",))
            if ev is None:
                dropped += 1
                continue
            acc.append(Claim(text=_s(it["text"]), evidence=ev))
        return acc

    res["tldr"] = claims("tldr", 5)
    res["management_commentary"] = claims("management_commentary", 8)
    res["guidance"] = claims("guidance", 8)
    res["risks"] = claims("risks", 6)

    segs = []
    for it in (out.get("segment_performance") or [])[:10]:
        if not isinstance(it, dict) or not _s(it.get("segment")):
            continue
        ev = _resolve(it, by_id, ("notes",))
        if ev is None:
            dropped += 1
            continue
        segs.append(SegmentNote(segment=_s(it["segment"]), notes=_s(it.get("notes")), evidence=ev))
    res["segment_performance"] = segs

    mets, seen_m = [], set()
    for it in (out.get("key_metrics") or [])[:15]:
        if not isinstance(it, dict) or not _s(it.get("metric")) or not _s(it.get("value")):
            continue
        mkey = (norm(_s(it["metric"])), norm(_s(it["value"])), norm(_s(it.get("period"))))
        if mkey in seen_m:
            continue
        seen_m.add(mkey)
        ev = _resolve(it, by_id, ("value", "context"))
        if ev is None:
            dropped += 1
            continue
        mets.append(Metric(metric=_s(it["metric"]), value=_s(it["value"]), period=_s(it.get("period")) or None,
                           context=_s(it.get("context")) or None, evidence=ev))
    res["key_metrics"] = mets

    qas = []
    for it in (out.get("notable_qa") or [])[:6]:
        if not isinstance(it, dict) or not _s(it.get("question")):
            continue
        ev = _resolve(it, by_id, ("question", "answer"))
        if ev is None:
            dropped += 1
            continue
        qas.append(QA(question=_s(it["question"]), answer=_s(it.get("answer")), asked_by=_s(it.get("asked_by")) or None,
                      answered_by=_s(it.get("answered_by")) or None, evidence=ev))
    res["notable_qa"] = qas

    sent = out.get("sentiment") or {}
    try:
        score = max(-1.0, min(1.0, float(sent.get("score", 0))))
    except (TypeError, ValueError):
        score = 0.0
    rationale = None
    if _s(sent.get("rationale")):
        ev = _resolve({"sources": sent.get("sources"), "text": sent.get("rationale")}, by_id, ("text",))
        if ev is not None:
            rationale = Claim(text=_s(sent["rationale"]), evidence=ev)
    res["sentiment"] = Sentiment(score=score if rationale else 0.0, label=_s(sent.get("label")) if rationale else "unknown",
                                 rationale=rationale)
    return res, dropped


async def summarize(llm: LLM, transcript: Transcript, company: str, quarter: str | None, chunk_tokens: int) -> tuple[dict, PipelineInfo]:
    chunks = chunk_turns(transcript.turns, max_tokens=chunk_tokens)
    log.info("%s: %d chars -> %d chunks", company, len(transcript.text), len(chunks))
    notes, map_dropped = await _map(llm, company, chunks)
    if not notes:
        raise RuntimeError("no grounded notes extracted from transcript")
    selected = await _select(llm, notes)
    user = prompts.REDUCE_USER.format(company=company, quarter=quarter or "unknown", notes="\n".join(n.line() for n in selected))
    out = await llm.complete_json(prompts.REDUCE_SYSTEM, user)
    parts, reduce_dropped = build_summary_parts(out, selected)
    info = PipelineInfo(
        model=llm.model,
        chunks=len(chunks),
        notes_extracted=len(notes),
        notes_dropped_ungrounded=map_dropped,
        claims_dropped_ungrounded=reduce_dropped,
        transcript_chars=len(transcript.text),
        pages=transcript.pages,
        ocr_used=transcript.ocr_used,
    )
    return parts, info
