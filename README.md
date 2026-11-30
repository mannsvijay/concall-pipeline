# Concall Pipeline — real-time earnings-call summaries from NSE + BSE

This service watches NSE and BSE for new earnings-call transcripts and downloads each one as soon as it is filed.
It turns the PDF into clean speaker-tagged text and asks an LLM for a structured summary in which every
line traces back to a verbatim quote. Each summary goes out over a WebSocket and appears in a small web UI.

```
 [1. WATCH & INGEST]          [2. EXTRACT]                [3. SUMMARIZE]                     [4. SERVE & STREAM]
 NSE + BSE feeds, polled  ─►  PDF ─► text (OCR fallback) ─►  chunk ─► MAP (parallel) ─► verify ─►  SQLite + JSON/MD files
 classify / dedupe / cache    strip headers, page nos,      ─► SELECT ─► REDUCE ─► verify          FastAPI UI · REST · /ws
 retries, rate limit          speaker turns, XBRL meta
```

![UI](docs/ui.png)

## Sample outputs (in `samples/`)

| Company | Sector | Call | Tone | Grounded notes | Folder |
|---|---|---|---|---|---|
| HDFC Bank | Banking | Q2 FY27 · 17 Oct 2026 | cautiously positive | 73 | `samples/HDFCBANK-Q2FY27/` |
| Infosys | IT Services | Q2 FY27 · 23 Oct 2026 | neutral | 74 | `samples/INFY-Q2FY27/` |
| Sun Pharma | Pharma | Q2 FY27 · 30 Oct 2026 | cautiously positive | 62 | `samples/SUNPHARMA-Q2FY27/` |

Each folder has the raw transcript PDF, the cleaned speaker-tagged text, `summary.json` and `summary.md`.
On first start, the UI loads these samples so it is not empty (`SEED_SAMPLES=false` turns this off).

How the samples were produced: the machine I built this on had no outbound access to NSE, BSE or any LLM API.
So the three transcripts were downloaded from the companies' IR pages and run through the **unchanged pipeline**
(`tools/offline_samples.py`) with `CachedLLM` in relay mode: the pipeline wrote each map/reduce prompt to
disk, Claude answered it, and the pipeline then ran its normal grounding checks, rendering and storage on those answers.
The answers are kept in `.llm_cache/`, so `python tools/offline_samples.py ...` reproduces the samples exactly,
with no API key. With a key set, `python -m concall up` / `backfill` run the same code against a live provider.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # put a free Groq or Gemini key in LLM_API_KEY (or point at local Ollama)

python -m concall up            # ONE command: watcher + UI + WebSocket
# UI:        http://127.0.0.1:8000
# WebSocket: ws://127.0.0.1:8000/ws     (add ?replay=5 to get the last 5 summaries on connect)
# API docs:  http://127.0.0.1:8000/docs
```

Optional: the OCR fallback for scanned PDFs needs the `tesseract` binary (`apt install tesseract-ocr` / `brew install tesseract`).
Without it, scanned PDFs are logged and skipped and everything else keeps working.

### Other commands

```bash
python -m concall backfill INFY --from 2025-10-01 --to 2025-11-30   # historical concalls for one company (bonus)
python -m concall process-pdf some_transcript.pdf --company TCS      # run stages 2-3 on a local PDF
python -m concall poll-once -v                                       # one detection cycle, prints what it found
python -m concall export-samples INFY-Q2FY26 HDFCBANK-Q2FY26 SUNPHARMA-Q2FY26   # copy outputs into samples/
python examples/ws_client.py                                         # example downstream subscriber
python tools/offline_samples.py INFY=infy.pdf@<url> ...               # rebuild samples/ from local PDFs (uses .llm_cache)
pytest -q                                                            # 15 tests, no network or API key needed
```

## Layout

```
concall/
  config.py            env settings + companies.yaml watchlist
  models.py            Filing + output schema (pydantic)
  ingest/http.py       polite client: headers, cookie warm-up, per-host throttle, retry/backoff, download cache
  ingest/nse.py        NSE corporate-announcements API
  ingest/bse.py        BSE AnnSubCategoryGetData API (+ AttachLive -> AttachHis fallback)
  ingest/classify.py   transcript vs audio-only vs intimation vs other
  extract/pdf.py       PyMuPDF text, 2-column order, header/footer + page-number removal, speaker turns, OCR fallback
  extract/meta.py      quarter / call date (text first, then filing date), XBRL parsing
  summarize/llm.py     OpenAI-compatible client (Groq, Gemini, OpenRouter, Ollama) with retries
  summarize/chunking.py turn-aware chunking with overlap
  summarize/mapreduce.py map, verify, select, reduce, verify
  summarize/grounding.py quote and number verification
  summarize/render.py  JSON -> Markdown
  summarize/cache.py   disk cache for LLM responses (no paying twice on re-runs) + offline relay mode
  pipeline.py          one filing end-to-end
  watcher.py           unattended poll loop + worker queue + backfill
  store.py             SQLite state + 3-level de-duplication
  serve/               FastAPI app, WebSocket hub, single-file UI
companies.yaml         9 companies: banks, IT, auto, pharma, capital goods, consumer
samples/               sample outputs (raw PDF, clean transcript, JSON, Markdown)
tests/                 unit + end-to-end tests (synthetic fixture PDF, scripted fake LLM)
tools/offline_samples.py  build samples/ from local PDFs through the full pipeline
```

## Design decisions & trade-offs

**Detection is polling, not push.** Neither exchange offers a push feed, so the watcher polls both every 90 s
(with jitter) over a 2-day window. Every announcement is keyed by `source:exchange_id`, so re-reading the
window costs nothing. Each source is polled separately, so one exchange being down or blocking us does not
stop the other. The UI header shows per-source health.

**Scraping friction.** NSE only answers its APIs after the homepage has set cookies, and those cookies expire.
The client warms up first and re-warms automatically on a 401/403. BSE needs `Referer` and `Origin`. Both get a
per-host minimum gap between requests, plus exponential backoff with jitter that honours `Retry-After`. If a site
returns an HTML block page with status 200, it is detected and treated as an error rather than parsed. Downloads
are cached on disk by URL (filings never change), so re-runs and retries do not re-download.

**Which filings are transcripts.** Categories are noisy: "Analyst/Investor Meet" mixes schedules, decks, audio
links and transcripts. `classify.py` scores the category, subject and attachment name together into
`transcript / audio_only / intimation / other`. Audio-only filings are stored as `awaiting_transcript`, and the UI
shows them; when the transcript lands later, they flip to `transcript_received` (bonus: graceful audio-only handling).
After download there is a second check: if the "transcript" is really a one-page cover letter, the pipeline follows
any transcript link inside it, and skips the filing only if that fails.

**De-duplication across NSE and BSE.** The same call is usually filed on both exchanges, often as different PDF
bytes. Duplicates are caught at three levels: the announcement uid, the PDF sha256, and then the same company
and quarter, or a shingle-Jaccard similarity above 0.8 against that company's earlier transcripts. The second
copy is recorded in `also_filed_on` instead of being summarised again. A per-company lock stops the NSE and BSE
copies from racing past the check when both arrive in the same poll.

**Speaker formats.** Real transcripts label speakers in at least three ways: `Name: text` on one line (Sun Pharma),
`Name:` alone on its own line (HDFC Bank), and the bare name with no colon (Infosys). The extractor handles all three.
For the bare-name style, it takes candidate names from the participants list on page 1 and only accepts them after the
Moderator has opened the call. All-caps headings such as `MANAGEMENT:` are not treated as speakers. The call date is read from
the raw first page, because running headers (where the date usually sits) are stripped from the body text.

**Long transcripts: map, verify, select, reduce.** Transcripts run 15-40+ pages, so they are chunked on speaker
turns (about 5k tokens each, never cutting a turn, with the last short turn carried over so a question stays
with its answer). Each chunk is *mapped* in parallel into typed notes. If the notes are still too big for one
context, a *select* pass keeps the most important note IDs. Then one *reduce* call writes the final summary,
citing note IDs. Map-reduce was chosen over "use a 1M-context model" so that any free model works, and because
the notes are what makes grounding checkable.

**No hallucination is enforced in code, not just in the prompt** (`grounding.py`):
1. Every map note must carry a verbatim `quote`, and that quote must actually be found in its chunk. The match
   is fuzzy, so it tolerates whitespace, smart quotes and OCR noise, but numbers are compared exactly
   (a quote saying "41%" never matches text saying "14%").
2. Every number in a note's claim must appear in its own quote. The model is told never to compute or convert figures.
3. Every final claim must cite existing note IDs, and every number in it must appear in the cited notes.
4. The select step only returns IDs. It cannot rewrite text, so it cannot introduce claims.
5. The evidence attached to the output comes from the verified notes, never from the reduce output itself.

Names that contain digits (GLP-1, PCSK9, IL-23) and period labels (Q2 FY27, H1) are not treated as figures.

Anything that fails is dropped and counted (`pipeline.notes_dropped_ungrounded`, `claims_dropped_ungrounded`), so
you can see how often the model tried to invent something. Temperature is 0.

**Schema changes from the brief, and why.**
- Every item is an object with `text` (or its typed fields) **plus `evidence: [{quote, speaker}]`**. An analyst or a
  downstream service can verify any line without opening the PDF, and the UI shows the quote under each bullet.
- `key_metrics` gains `period`, so "Q2" and "FY26 guidance" are not confused. `notable_qa` gains `answered_by`.
- `sentiment {score -1..1, label, rationale + evidence}` (bonus: tone scoring, itself grounded).
- `also_filed_on` (cross-exchange duplicates), `participants`, `sector`, a stable `id` such as `INFY-Q2FY26`, and
  `pipeline` metadata (model, pages, chunks, notes kept and dropped, OCR used, seconds), for auditability.

**Serving.** FastAPI runs the watcher inside its lifespan, so a single process is the whole system. Each
WebSocket subscriber gets its own bounded queue, so a slow consumer loses old messages rather than stalling the
pipeline. Events: `summary.created` (full JSON), `filing.detected / processing / audio_only / duplicate / skipped / failed`.
The UI is one dependency-free HTML file.

**Storage.** SQLite plus plain files (`data/summaries/*.json|md`, `data/transcripts/*.txt`, `data/raw/*.pdf`).
That is enough for one node and keeps setup to zero.

**LLM provider.** A thin httpx client for any OpenAI-compatible endpoint, so Groq, Gemini, OpenRouter or a local
Ollama is a two-line `.env` change. It uses JSON mode when the provider supports it and falls back to prompt-only
JSON with one repair retry. Concurrency is capped (default 2) for free-tier rate limits.

## Limitations / known issues

- **Exchange endpoints change.** The NSE/BSE field names are read defensively, but these are unofficial APIs.
  If a site changes its response shape or adds bot protection, `poll-once -v` shows it and the UI health badge
  turns red. NSE in particular sometimes blocks cloud/datacenter IPs, so run from a residential connection
  where possible.
- **Polling latency** is up to `POLL_SECONDS` plus processing time (about 1-3 minutes per transcript on a free
  LLM tier). It is not sub-second.
- **Speaker detection is regex-based** ("Name:" at line start). Unusual formats ("Q -", names in a separate
  column) fall back to fewer or "Unknown" speakers. The summary still works, but `asked_by` may be missing.
- **Grounding checks support, not interpretation.** Each claim is backed by a real quote, but a model can
  still pick a weaker quote or summarise loosely. Numbers are checked strictly; adjectives are not.
- **Quarter detection** uses the "Q2 FY26" text in the transcript, falling back to the Indian-FY mapping of the
  call date. A company with a non-April fiscal year would get the wrong label from the fallback.
- **Multi-column PDFs:** the 2-column case is handled; 3+ columns or tables-as-text may read out of order.
- OCR needs tesseract installed. OCR'd text is noisier, so more notes get dropped as unverifiable.
- Retries: a failed filing is retried on later polls (max 3 attempts), but only while it is inside the lookback window.

- Exchange endpoints were written against the documented and observed NSE/BSE response shapes, but they could not
  be exercised live from the build machine. The samples were run from company-IR PDFs instead (see above). `poll-once -v` is the
  first thing to run on a normal connection.

## What I'd do with more time

- Replace polling-only detection with polling plus the exchanges' RSS feeds, and adaptive polling (faster during results season and market hours).
- An evaluation set: about 20 hand-checked summaries, scored automatically for metric accuracy, and for coverage vs the investor presentation.
- Better speaker attribution: parse the participants list on page 1 to tag each speaker as management or analyst (with firm).
- Postgres plus a proper job queue (Redis/RQ) for multiple workers. Docker compose. Prometheus metrics.
- Use the investor presentation filed with the results as a cross-check for numbers.
- Quarter-over-quarter diff: what changed in guidance and tone versus the last call.
- Audio-only filings: transcribe the recording with Whisper instead of waiting for the PDF.
