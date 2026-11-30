"""Command line.

  python -m concall up                       # watcher + UI + WebSocket (the one command)
  python -m concall backfill INFY --from 2025-10-01 --to 2025-11-30
  python -m concall process-pdf path/to/transcript.pdf --company INFY
  python -m concall poll-once                # one detection cycle, prints what it found (debugging)
  python -m concall export-samples INFY-Q2FY26 HDFCBANK-Q2FY26 ...
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

from .config import ROOT, Settings, Watchlist, load_companies
from .ingest.http import ExchangeClient
from .models import Filing, FilingKind
from .pipeline import Pipeline
from .store import Store
from .summarize.llm import OpenAICompatLLM
from .watcher import Watcher


def _components(s: Settings):
    wl = Watchlist(load_companies(s.companies_file))
    store = Store(s.data_dir / "concall.db")
    client = ExchangeClient(s.data_dir / "raw")
    llm = OpenAICompatLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_concurrency) if s.llm_configured else None

    async def log_event(t: str, d: dict):
        if t == "summary.created":
            print(f"  ✓ summary ready: {d['id']}  ->  {s.data_dir / 'summaries' / (d['id'] + '.md')}")
        elif t in ("filing.failed", "filing.skipped"):
            print(f"  ✗ {t}: {d}")

    pipe = Pipeline(s, store, client, llm, wl, log_event)
    return wl, store, client, llm, pipe, log_event


async def _backfill(s: Settings, company: str, d_from: date, d_to: date):
    wl, store, client, llm, pipe, pub = _components(s)
    if company.upper() not in wl.by_key:
        sys.exit(f"{company} not in companies.yaml")
    w = Watcher(s, store, client, pipe, wl, pub, workers=1)
    workers = [asyncio.create_task(w._worker(0))]
    found = await w.backfill(company.upper(), d_from, d_to)
    print(f"{company}: {len(found)} transcript filing(s) queued")
    await w.queue.join()
    for t in workers:
        t.cancel()
    await client.close()


async def _process_pdf(s: Settings, path: Path, company: str | None, source: str):
    wl, store, client, llm, pipe, _ = _components(s)
    c = wl.by_key.get((company or "").upper())
    f = Filing(
        source=source,
        exchange_id="local-" + hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10],
        company_key=c.key if c else (company or path.stem).upper(),
        company_name=c.name if c else (company or path.stem),
        nse_symbol=c.nse_symbol if c else None,
        scrip_code=c.bse_scrip if c else None,
        headline=f"Local file {path.name}",
        attachment_url=f"file://{path.resolve()}",
        filed_at=datetime.fromtimestamp(path.stat().st_mtime),
        kind=FilingKind.TRANSCRIPT,
    )
    store.upsert_new(f, "queued")
    await pipe.process(f)
    await client.close()


async def _poll_once(s: Settings):
    wl, store, client, llm, pipe, pub = _components(s)
    w = Watcher(s, store, client, pipe, wl, pub)
    found = await w.poll_once()
    print(f"health: {w.health()}")
    for f in found:
        print(f"  {f.source} {f.company_key:12} {f.kind.value:12} {f.headline[:80]}  {f.attachment_url}")
    await client.close()


def _export(s: Settings, ids: list[str], out: Path):
    out.mkdir(parents=True, exist_ok=True)
    store = Store(s.data_dir / "concall.db")
    for sid in ids:
        summ = store.get_summary(sid)
        if not summ:
            print(f"skip {sid}: not found")
            continue
        d = out / sid
        d.mkdir(exist_ok=True)
        for ext in ("json", "md"):
            shutil.copy(s.data_dir / "summaries" / f"{sid}.{ext}", d / f"summary.{ext}")
        shutil.copy(s.data_dir / "transcripts" / f"{sid}.txt", d / "transcript_clean.txt")
        if summ.source_url:
            raw = sorted((s.data_dir / "raw").glob(hashlib.sha256(summ.source_url.encode()).hexdigest()[:24] + ".*"))
            if raw:
                shutil.copy(raw[0], d / "transcript_raw.pdf")
        print(f"exported {sid} -> {d}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="concall")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="run watcher + UI + WebSocket")
    up.add_argument("--host")
    up.add_argument("--port", type=int)
    bf = sub.add_parser("backfill", help="pull historical concalls for one company")
    bf.add_argument("company")
    bf.add_argument("--from", dest="d_from", type=date.fromisoformat, required=True)
    bf.add_argument("--to", dest="d_to", type=date.fromisoformat, default=date.today())
    pp = sub.add_parser("process-pdf", help="summarise a local transcript PDF")
    pp.add_argument("path", type=Path)
    pp.add_argument("--company")
    pp.add_argument("--source", default="LOCAL")
    sub.add_parser("poll-once", help="run one detection cycle and print results")
    ex = sub.add_parser("export-samples", help="copy summaries + transcripts into samples/")
    ex.add_argument("ids", nargs="+")
    ex.add_argument("--out", type=Path, default=ROOT / "samples")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = Settings()

    if a.cmd == "up":
        import uvicorn

        from .serve.app import create_app

        host, port = a.host or s.host, a.port or s.port
        print(f"Concall pipeline: UI http://{host}:{port}  ·  WebSocket ws://{host}:{port}/ws  ·  API docs http://{host}:{port}/docs")
        uvicorn.run(create_app(s), host=host, port=port, log_level="info")
    elif a.cmd == "backfill":
        asyncio.run(_backfill(s, a.company, a.d_from, a.d_to))
    elif a.cmd == "process-pdf":
        asyncio.run(_process_pdf(s, a.path, a.company, a.source))
    elif a.cmd == "poll-once":
        asyncio.run(_poll_once(s))
    elif a.cmd == "export-samples":
        _export(s, a.ids, a.out)


if __name__ == "__main__":
    main()
