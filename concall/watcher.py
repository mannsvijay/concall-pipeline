"""The unattended loop: poll NSE and BSE, classify, queue new transcripts, and process them with workers.

Each source is polled independently, so if one exchange is down or blocking us,
the other keeps flowing; health() reports per-source status to the UI.
Failed filings are retried on later polls (up to store.MAX_ATTEMPTS).
"""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import date, datetime, timedelta, timezone

from .config import Settings, Watchlist
from .ingest import bse, nse
from .ingest.http import ExchangeClient
from .models import Filing, FilingKind
from .pipeline import Pipeline, Publish, status_for
from .store import Store

log = logging.getLogger(__name__)


class Watcher:
    def __init__(self, settings: Settings, store: Store, client: ExchangeClient, pipeline: Pipeline,
                 watchlist: Watchlist, publish: Publish, workers: int = 2):
        self.s = settings
        self.store = store
        self.client = client
        self.pipeline = pipeline
        self.watchlist = watchlist
        self.publish = publish
        self.queue: asyncio.Queue[Filing] = asyncio.Queue()
        self._queued: set[str] = set()
        self.n_workers = workers
        self.health_info: dict = {"cycles": 0, "last_cycle": None, "sources": {s: {} for s in settings.sources}}
        self._tasks: list[asyncio.Task] = []

    def health(self) -> dict:
        return {**self.health_info, "queue": self.queue.qsize()}

    async def _fetch_source(self, source: str, d_from: date, d_to: date, company_key: str | None = None) -> list[Filing]:
        company = self.watchlist.by_key.get(company_key) if company_key else None
        if source == "NSE":
            if company_key and not (company and company.nse_symbol):
                return []
            return await nse.fetch(self.client, self.watchlist, self.s.watch_all, d_from, d_to,
                                   symbol=company.nse_symbol if company else None)
        if source == "BSE":
            if company_key and not (company and company.bse_scrip):
                return []
            return await bse.fetch(self.client, self.watchlist, self.s.watch_all, d_from, d_to,
                                   scrip=company.bse_scrip if company else None)
        return []

    async def poll_once(self, d_from: date | None = None, d_to: date | None = None, company_key: str | None = None) -> list[Filing]:
        d_to = d_to or date.today()
        d_from = d_from or d_to - timedelta(days=self.s.lookback_days)
        results = await asyncio.gather(*(self._fetch_source(s, d_from, d_to, company_key) for s in self.s.sources),
                                       return_exceptions=True)
        new: list[Filing] = []
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for source, res in zip(self.s.sources, results):
            h = self.health_info["sources"].setdefault(source, {})
            if isinstance(res, Exception):
                h.update(ok=False, error=str(res)[:300], last_poll=stamp)
                log.warning("%s poll failed: %s", source, res)
                continue
            h.update(ok=True, error=None, last_poll=stamp, last_count=len(res))
            for f in res:
                if f.kind == FilingKind.OTHER:
                    continue
                st = status_for(f.kind)
                if self.store.upsert_new(f, st) and f.uid not in self._queued:
                    self._queued.add(f.uid)
                    self.store.set_status(f.uid, "queued")
                    await self.queue.put(f)
                    new.append(f)
                    await self.publish("filing.detected", f.model_dump(mode="json"))
                elif st == "awaiting_transcript":
                    await self.publish("filing.audio_only", f.model_dump(mode="json"))
        self.health_info["cycles"] += 1
        self.health_info["last_cycle"] = stamp
        if new:
            log.info("queued %d new transcript filing(s)", len(new))
        return new

    async def _worker(self, n: int) -> None:
        while True:
            f = await self.queue.get()
            try:
                await self.pipeline.process(f)
            finally:
                self._queued.discard(f.uid)
                self.queue.task_done()

    async def _loop(self) -> None:
        while True:
            try:
                await self.poll_once()
            except Exception:
                log.exception("poll cycle crashed; continuing")
            await asyncio.sleep(self.s.poll_seconds + random.uniform(0, self.s.poll_seconds * 0.2))

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._worker(i), name=f"worker-{i}") for i in range(self.n_workers)]
        self._tasks.append(asyncio.create_task(self._loop(), name="poller"))

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def backfill(self, company_key: str, d_from: date, d_to: date) -> list[Filing]:
        """Pull historical concalls for one company on demand. Uses the same queue and pipeline."""
        out: list[Filing] = []
        cur = d_from
        while cur <= d_to:  # exchanges cap date ranges, so walk in 30-day windows
            end = min(cur + timedelta(days=30), d_to)
            out += await self.poll_once(cur, end, company_key=company_key)
            cur = end + timedelta(days=1)
        return out
