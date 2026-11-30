"""Real-time earnings-call transcript pipeline for NSE/BSE.

Stages (each a separate package):
    ingest/     watch NSE + BSE announcement feeds, classify, download
    extract/    PDF (+OCR fallback) / XBRL -> clean speaker-tagged text
    summarize/  chunked map-reduce LLM summary with evidence grounding
    serve/      FastAPI UI + REST + WebSocket feed
pipeline.py wires one filing through extract -> summarize -> store -> broadcast.
watcher.py is the unattended loop that feeds pipeline.py.
"""

__version__ = "0.1.0"
