"""End-to-end without network: local PDF, then pipeline (fake LLM), then store, then REST + WebSocket."""

import asyncio
from datetime import datetime

from fastapi.testclient import TestClient

from concall.config import Settings, Watchlist, load_companies
from concall.ingest.http import ExchangeClient
from concall.models import Filing, FilingKind
from concall.pipeline import Pipeline
from concall.serve.app import create_app
from concall.store import Store
from concall.summarize.mapreduce import summarize
from concall.extract.pdf import extract_pdf


def _settings(tmp_path):
    s = Settings()
    s.data_dir = tmp_path / "data"
    s.chunk_tokens = 700  # force several chunks on the small fixture
    s.seed_samples = False
    return s


def _filing(pdf, source="NSE", eid="1"):
    return Filing(source=source, exchange_id=eid, company_key="INFY", company_name="Infosys Ltd", nse_symbol="INFY",
                  attachment_url=f"file://{pdf}", filed_at=datetime(2025, 11, 12, 18), kind=FilingKind.TRANSCRIPT,
                  headline="Transcript of earnings call")


def test_mapreduce_drops_hallucinations(transcript_pdf, fake_llm):
    t = extract_pdf(transcript_pdf)
    parts, info = asyncio.run(summarize(fake_llm, t, "Example Industries", "Q2 FY26", chunk_tokens=700))
    assert info.chunks > 1 and fake_llm.calls["map"] == info.chunks
    assert info.notes_dropped_ungrounded >= info.chunks          # the fabricated note in every chunk is dropped
    assert info.claims_dropped_ungrounded >= 2                   # bogus source id + invented number
    all_text = " ".join(c.text for c in parts["tldr"] + parts["management_commentary"])
    assert "999" not in all_text and "Bogus" not in all_text and "dividend" not in all_text
    assert parts["key_metrics"] and all(m.evidence for m in parts["key_metrics"])
    assert any("6,400" in m.value or "6,400" in m.evidence[0].quote for m in parts["key_metrics"])
    assert parts["sentiment"].rationale is not None


def test_pipeline_end_to_end_and_cross_exchange_dedupe(tmp_path, transcript_pdf, fake_llm):
    s = _settings(tmp_path)
    store = Store(s.data_dir / "concall.db")
    events = []

    async def pub(t, d):
        events.append(t)

    async def run():
        client = ExchangeClient(s.data_dir / "raw")
        pipe = Pipeline(s, store, client, fake_llm, Watchlist(load_companies(s.companies_file)), pub)
        f1, f2 = _filing(transcript_pdf, "NSE", "1"), _filing(transcript_pdf, "BSE", "2")
        store.upsert_new(f1, "queued")
        store.upsert_new(f2, "queued")
        a, b = await asyncio.gather(pipe.process(f1), pipe.process(f2))
        await client.close()
        return a, b

    a, b = asyncio.run(run())
    summary = a or b
    assert (a is None) != (b is None), "exactly one copy is summarised, the other is a duplicate"
    assert summary.id == "INFY-Q2FY26" and summary.quarter == "Q2 FY26" and summary.call_date == "2025-11-12"
    assert "summary.created" in events and "filing.duplicate" in events
    saved = store.get_summary("INFY-Q2FY26")
    assert len(saved.also_filed_on) == 1
    assert (s.data_dir / "summaries" / "INFY-Q2FY26.md").read_text().startswith("# Infosys Ltd")


def test_server_rest_and_websocket(tmp_path, transcript_pdf, fake_llm):
    s = _settings(tmp_path)
    app = create_app(s, llm=fake_llm, run_watcher=False)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["llm"] is True
        assert "Concall Pipeline" in client.get("/").text
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "hello"
            f = _filing(transcript_pdf)
            app.state.store.upsert_new(f, "queued")
            client.portal.call(app.state.pipeline.process, f)   # run the pipeline on the app's event loop
            types = []
            while "summary.created" not in types:
                msg = ws.receive_json()
                types.append(msg["type"])
            assert msg["data"]["id"] == "INFY-Q2FY26" and msg["data"]["tldr"]
        rows = client.get("/api/summaries").json()
        assert rows[0]["id"] == "INFY-Q2FY26"
        assert client.get("/api/summaries/INFY-Q2FY26/markdown").text.startswith("# ")
        with client.websocket_connect("/ws?replay=1") as ws:
            ws.receive_json()
            assert ws.receive_json()["replay"] is True


def test_skips_cover_letter(tmp_path, fake_llm):
    import pymupdf

    pdf = tmp_path / "letter.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 80), "Sub: Transcript of earnings call. The transcript is available on our website.")
    doc.save(pdf)
    s = _settings(tmp_path)
    store = Store(s.data_dir / "concall.db")

    async def run():
        client = ExchangeClient(s.data_dir / "raw")
        pipe = Pipeline(s, store, client, fake_llm, Watchlist([]))
        f = _filing(pdf, eid="9")
        store.upsert_new(f, "queued")
        r = await pipe.process(f)
        await client.close()
        return r

    assert asyncio.run(run()) is None
    assert store.recent_announcements()[0]["status"] == "skipped"
