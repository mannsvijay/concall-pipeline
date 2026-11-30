# Sample outputs

Each folder holds one processed call:

```
<COMPANY>-<QUARTER>/
  transcript_raw.pdf      the filing as downloaded from NSE/BSE
  transcript_clean.txt    stage-2 output (speaker-tagged clean text)
  summary.json            stage-3 machine-readable output
  summary.md              stage-3 human-readable output
```

These three (HDFC Bank, Infosys, Sun Pharma; Q2 FY27 calls, October 2026) were built from the companies'
IR PDFs with `tools/offline_samples.py`. The LLM answers are cached in `.llm_cache/`, so this reproduces them exactly:

```bash
python tools/offline_samples.py "HDFCBANK=hdfc.pdf@<url>" "SUNPHARMA=sun.pdf@<url>" "INFY=infy.pdf@<url>" --model claude-opus-5-5
```

With an LLM key and exchange access, the same outputs come from the live path:

```bash
python -m concall backfill INFY --from 2026-10-01 --to 2026-11-30
python -m concall export-samples INFY-Q2FY27
```
