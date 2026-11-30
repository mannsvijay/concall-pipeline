"""Build samples/ from local transcript PDFs when no LLM API is reachable from the machine.

    python tools/offline_samples.py INFY=path/infy.pdf HDFCBANK=path/hdfc.pdf ... [--model NAME]

This runs the real pipeline (extract, chunk, map, verify, reduce, verify, render, store) with a
CachedLLM in relay mode. Each run either finishes or lists the prompts still waiting in
.llm_cache/pending/. Answer each one by saving the model's JSON reply as .llm_cache/<key>.json,
then run the script again.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from concall.__main__ import _export  # noqa: E402
from concall.config import ROOT, Settings, Watchlist, load_companies  # noqa: E402
from concall.ingest.http import ExchangeClient  # noqa: E402
from concall.models import Filing, FilingKind  # noqa: E402
from concall.pipeline import Pipeline  # noqa: E402
from concall.store import Store  # noqa: E402
from concall.summarize.cache import CachedLLM  # noqa: E402


async def run(items: list[tuple[str, Path, str | None]], model: str, chunk_tokens: int) -> list[str]:
    s = Settings()
    s.chunk_tokens = chunk_tokens
    wl = Watchlist(load_companies(s.companies_file))
    store = Store(s.data_dir / "concall.db")
    client = ExchangeClient(s.data_dir / "raw")
    llm = CachedLLM(ROOT / ".llm_cache", inner=None, model=model)
    pipe = Pipeline(s, store, client, llm, wl)
    done = []
    for key, pdf, src_url in items:
        c = wl.by_key[key]
        f = Filing(source="LOCAL", exchange_id=f"sample-{key}", company_key=key, company_name=c.name,
                   nse_symbol=c.nse_symbol, scrip_code=c.bse_scrip, headline=f"{c.name} earnings call transcript",
                   attachment_url=f"file://{pdf.resolve()}", kind=FilingKind.TRANSCRIPT)
        store.upsert_new(f, "queued")
        store.set_status(f.uid, "queued")
        summary = await pipe.process(f)
        if summary and src_url:  # record where the PDF really came from, not the local temp path
            from concall.summarize.render import to_markdown
            summary.source, summary.source_url = "Company IR", src_url
            md = to_markdown(summary)
            store.save_summary(summary, md)
            (s.data_dir / "summaries" / f"{summary.id}.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
            (s.data_dir / "summaries" / f"{summary.id}.md").write_text(md, encoding="utf-8")
        if summary:
            done.append(summary.id)
            raw_dir = s.data_dir / "samples_raw"
            raw_dir.mkdir(exist_ok=True)
            shutil.copy(pdf, raw_dir / f"{summary.id}.pdf")
    await client.close()
    pending = sorted((ROOT / ".llm_cache" / "pending").glob("*.json"))
    live = [p for p in pending if not (ROOT / ".llm_cache" / p.name).exists()]
    print(f"done: {done}\npending prompts: {len(live)}")
    for p in live:
        print("  ", p)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", help="KEY=path.pdf[@source_url]")
    ap.add_argument("--model", default="relay")
    ap.add_argument("--chunk-tokens", type=int, default=7000)
    a = ap.parse_args()
    items = []
    for x in a.items:
        k, v = x.split("=", 1)
        path, _, url = v.partition("@")
        items.append((k.upper(), Path(path), url or None))
    done = asyncio.run(run(items, a.model, a.chunk_tokens))
    if done:
        s = Settings()
        _export(s, done, ROOT / "samples")
        for sid in done:
            src = s.data_dir / "samples_raw" / f"{sid}.pdf"
            if src.exists():
                shutil.copy(src, ROOT / "samples" / sid / "transcript_raw.pdf")


if __name__ == "__main__":
    main()
