"""One filing end to end: download, extract, dedupe, summarize, store, broadcast."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

import pymupdf

from .config import Settings, Watchlist
from .extract.meta import call_date_from_text, parse_xbrl, quarter_from_call_date, quarter_from_text
from .extract.pdf import Transcript, extract_pdf, is_probably_transcript
from .ingest import bse
from .ingest.http import ExchangeClient, FetchError
from .models import ConcallSummary, Filing, FilingKind
from .store import Store
from .summarize.llm import LLM
from .summarize.mapreduce import summarize
from .summarize.render import to_markdown

log = logging.getLogger(__name__)

Publish = Callable[[str, dict], Awaitable[None]]
URL_RX = re.compile(r"https?://[^\s<>\"')]+", re.I)


class SkipFiling(Exception):
    """Not an error: the filing turned out not to contain a usable transcript."""


async def _noop(_t: str, _d: dict) -> None:
    return None


class Pipeline:
    def __init__(self, settings: Settings, store: Store, client: ExchangeClient, llm: LLM | None,
                 watchlist: Watchlist, publish: Publish = _noop):
        self.s = settings
        self.store = store
        self.client = client
        self.llm = llm
        self.watchlist = watchlist
        self.publish = publish
        self._company_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        for sub in ("summaries", "transcripts"):
            (settings.data_dir / sub).mkdir(parents=True, exist_ok=True)

    # ---------- helpers ----------
    async def _download(self, f: Filing) -> Path:
        if not f.attachment_url:
            raise FetchError("filing has no attachment")
        if f.attachment_url.startswith("file://"):  # local PDF (CLI process-pdf / tests)
            return Path(f.attachment_url[len("file://"):])
        urls = bse.alt_urls(f.attachment_url) if f.source == "BSE" else [f.attachment_url]
        last: Exception | None = None
        for u in urls:
            try:
                return await self.client.download(u)
            except FetchError as e:
                last = e
        raise FetchError(str(last))

    async def _follow_linked_transcript(self, pdf: Path) -> Path | None:
        """Many companies file a one-page letter that only links to the transcript on their website. Follow that link."""
        doc = pymupdf.open(pdf)
        urls = []
        for page in doc:
            urls += [l.get("uri") for l in page.get_links() if l.get("uri")]
            urls += URL_RX.findall(page.get_text())
        cands = [u.rstrip(".,;") for u in urls if "transcript" in u.lower() or u.lower().endswith(".pdf")]
        cands.sort(key=lambda u: ("transcript" not in u.lower(), not u.lower().endswith(".pdf")))
        for u in dict.fromkeys(cands):
            try:
                p = await self.client.download(u)
                if p.read_bytes()[:4] == b"%PDF":
                    return p
            except Exception as e:
                log.info("linked transcript %s not fetchable: %s", u, e)
        return None

    async def _get_transcript(self, f: Filing) -> tuple[Path, Transcript]:
        pdf = await self._download(f)
        if pdf.read_bytes()[:4] != b"%PDF":
            raise SkipFiling("attachment is not a PDF")
        t = await asyncio.to_thread(extract_pdf, pdf)
        if not is_probably_transcript(t):
            linked = await self._follow_linked_transcript(pdf)
            if linked:
                lt = await asyncio.to_thread(extract_pdf, linked)
                if is_probably_transcript(lt):
                    return linked, lt
            raise SkipFiling(f"document does not look like a transcript ({len(t.text.split())} words, {len(t.speakers)} speakers)")
        return pdf, t

    # ---------- main ----------
    async def process(self, f: Filing) -> ConcallSummary | None:
        lock = self._company_locks[f.company_key or f.uid]
        async with lock:  # NSE and BSE copies of one call must not race past dedupe
            return await self._process(f)

    async def _process(self, f: Filing) -> ConcallSummary | None:
        t0 = time.monotonic()
        self.store.set_status(f.uid, "processing")
        await self.publish("filing.processing", f.model_dump(mode="json"))
        try:
            pdf, transcript = await self._get_transcript(f)
            sha = hashlib.sha256(pdf.read_bytes()).hexdigest()

            xbrl: dict = {}
            if f.xbrl_url:
                try:
                    xbrl = parse_xbrl(await self.client.download(f.xbrl_url))
                except Exception as e:
                    log.info("XBRL unavailable for %s: %s", f.uid, e)

            head = transcript.first_page + "\n" + transcript.text
            cd = call_date_from_text(head) or (f.filed_at.date() if f.filed_at else None)
            quarter = quarter_from_text(head) or (quarter_from_call_date(cd) if cd else None)

            dup = self.store.find_duplicate(sha, f.company_key, quarter, transcript.text)
            if dup:
                self.store.add_cross_listing(dup, f.source, f.attachment_url, f.uid)
                self.store.set_status(f.uid, "duplicate", summary_id=dup)
                await self.publish("filing.duplicate", {"uid": f.uid, "summary_id": dup})
                log.info("%s is a duplicate of %s", f.uid, dup)
                return None

            if self.llm is None:
                raise RuntimeError("LLM not configured (set LLM_API_KEY / LLM_BASE_URL)")

            company = self.watchlist.by_key.get(f.company_key or "")
            name = xbrl.get("company") or (company.name if company else f.company_name)
            parts, info = await summarize(self.llm, transcript, name, quarter, self.s.chunk_tokens)
            info.processed_at = datetime.now(timezone.utc)
            info.seconds = round(time.monotonic() - t0, 1)

            sid = re.sub(r"[^A-Za-z0-9]+", "", f"{f.company_key or f.uid}") + "-" + re.sub(r"\s+", "", quarter or sha[:8])
            summary = ConcallSummary(
                id=sid,
                company=name,
                company_key=f.company_key,
                sector=company.sector if company else None,
                scrip_code=xbrl.get("scrip_code") or f.scrip_code,
                nse_symbol=f.nse_symbol or (company.nse_symbol if company else None),
                quarter=quarter,
                call_date=cd.isoformat() if cd else None,
                source=f.source,
                source_url=f.attachment_url,
                participants=[s for s in transcript.speakers if s not in ("Unknown", "Moderator")][:40],
                pipeline=info,
                **parts,
            )
            md = to_markdown(summary)
            (self.s.data_dir / "summaries" / f"{sid}.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
            (self.s.data_dir / "summaries" / f"{sid}.md").write_text(md, encoding="utf-8")
            (self.s.data_dir / "transcripts" / f"{sid}.txt").write_text(transcript.text, encoding="utf-8")
            self.store.save_summary(summary, md)
            self.store.add_document(sha, f.company_key, quarter, sid, transcript.text)
            self.store.set_status(f.uid, "done", summary_id=sid)
            if f.company_key:
                for uid in self.store.awaiting_transcript(f.company_key):
                    self.store.set_status(uid, "transcript_received", summary_id=sid)
            await self.publish("summary.created", summary.model_dump(mode="json"))
            log.info("summarised %s -> %s in %.1fs", f.uid, sid, info.seconds)
            return summary
        except SkipFiling as e:
            self.store.set_status(f.uid, "skipped", error=str(e))
            await self.publish("filing.skipped", {"uid": f.uid, "reason": str(e)})
            log.info("skipped %s: %s", f.uid, e)
        except Exception as e:
            log.exception("failed %s", f.uid)
            self.store.set_status(f.uid, "failed", error=f"{type(e).__name__}: {e}"[:500], bump=True)
            await self.publish("filing.failed", {"uid": f.uid, "error": str(e)[:300]})
        return None


def status_for(kind: FilingKind) -> str:
    return {
        FilingKind.TRANSCRIPT: "queued",
        FilingKind.AUDIO_ONLY: "awaiting_transcript",
        FilingKind.INTIMATION: "call_scheduled",
    }.get(kind, "ignored")
