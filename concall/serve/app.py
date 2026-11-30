"""FastAPI app: minimal UI, REST API, and the /ws real-time feed. The watcher runs inside its lifespan,
so one process (one command) brings up everything."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from ..config import Settings, Watchlist, load_companies
from ..ingest.http import ExchangeClient
from ..pipeline import Pipeline
from ..store import Store
from ..summarize.llm import LLM, OpenAICompatLLM
from ..watcher import Watcher
from .hub import Hub

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class BackfillRequest(BaseModel):
    company: str
    from_date: date
    to_date: date


def create_app(settings: Settings | None = None, llm: LLM | None = None, client: ExchangeClient | None = None,
               run_watcher: bool = True) -> FastAPI:
    settings = settings or Settings()
    hub = Hub()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        watchlist = Watchlist(load_companies(settings.companies_file))
        store = Store(settings.data_dir / "concall.db")
        if settings.seed_samples and (n := store.seed_from(settings.companies_file.parent / "samples")):
            log.info("seeded UI with %d sample summaries from samples/", n)
        http = client or ExchangeClient(settings.data_dir / "raw")
        model = llm
        if model is None and settings.llm_configured:
            model = OpenAICompatLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.llm_concurrency)
        if model is None:
            log.warning("No LLM configured: filings will be detected and extracted but fail at the summary step.")
        pipeline = Pipeline(settings, store, http, model, watchlist, hub.publish)
        watcher = Watcher(settings, store, http, pipeline, watchlist, hub.publish)
        app.state.store, app.state.watcher, app.state.pipeline = store, watcher, pipeline
        app.state.watchlist, app.state.hub, app.state.settings = watchlist, hub, settings
        if run_watcher:
            watcher.start()
            log.info("watcher started: polling %s every %ss for %d companies%s", ",".join(settings.sources),
                     settings.poll_seconds, len(watchlist.companies), " (+ whole market)" if settings.watch_all else "")
        yield
        await watcher.stop()
        if client is None:
            await http.close()
        if llm is None and hasattr(model, "close"):
            await model.close()

    app = FastAPI(title="Concall Pipeline", version="0.1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    async def health():
        w: Watcher = app.state.watcher
        return {"ok": True, "llm": bool(app.state.pipeline.llm), "ws_clients": hub.count, **w.health()}

    @app.get("/api/companies")
    async def companies():
        return [c.__dict__ for c in app.state.watchlist.companies]

    @app.get("/api/summaries")
    async def summaries():
        return app.state.store.list_summaries()

    @app.get("/api/summaries/{sid}")
    async def summary(sid: str):
        s = app.state.store.get_summary(sid)
        if not s:
            raise HTTPException(404, "summary not found")
        return JSONResponse(s.model_dump(mode="json"))

    @app.get("/api/summaries/{sid}/markdown", response_class=PlainTextResponse)
    async def summary_md(sid: str):
        md = app.state.store.get_markdown(sid)
        if md is None:
            raise HTTPException(404, "summary not found")
        return md

    @app.get("/api/filings")
    async def filings(limit: int = Query(100, le=500)):
        return app.state.store.recent_announcements(limit)

    @app.post("/api/backfill")
    async def backfill(req: BackfillRequest):
        key = req.company.upper()
        if key not in app.state.watchlist.by_key:
            raise HTTPException(404, f"{key} is not in companies.yaml")
        task = asyncio.create_task(app.state.watcher.backfill(key, req.from_date, req.to_date))
        app.state.__dict__.setdefault("bg", set()).add(task)
        task.add_done_callback(app.state.bg.discard)
        return {"accepted": True, "company": key}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket, replay: int = 0):
        """Subscribe to live events. ?replay=N first sends the N latest summaries.
        Events: summary.created, filing.detected, filing.processing, filing.audio_only,
        filing.duplicate, filing.skipped, filing.failed."""
        await websocket.accept()
        q = hub.register(websocket)
        try:
            await websocket.send_json({"type": "hello", "data": {"replay": replay}})
            if replay:
                for row in app.state.store.list_summaries()[: min(replay, 50)][::-1]:
                    s = app.state.store.get_summary(row["id"])
                    if s:
                        await websocket.send_json({"type": "summary.created", "replay": True, "data": s.model_dump(mode="json")})

            async def pump():
                while True:
                    await websocket.send_text(await q.get())

            async def drain():  # notice client disconnects; ignore anything a client sends
                while True:
                    await websocket.receive_text()

            done, pending = await asyncio.wait({asyncio.create_task(pump()), asyncio.create_task(drain())},
                                               return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:  # consume the disconnect so it is not logged as an unhandled task error
                if not t.cancelled() and t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                    log.debug("websocket closed: %r", t.exception())
        except WebSocketDisconnect:
            pass
        finally:
            hub.unregister(websocket)

    return app
