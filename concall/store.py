"""SQLite state: announcements seen, documents processed, summaries produced.

It also handles de-duplication. A transcript usually shows up on both NSE and BSE, often
with different PDF bytes (each exchange stamps its own copy), so we check three things in turn:
  1. announcement uid (source:exchange_id): never process the same row twice
  2. sha256 of the PDF: the same file re-filed or cross-posted
  3. same company and quarter, or text near-duplicate (shingle Jaccard): same call, different PDF
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .models import ConcallSummary, Filing

SCHEMA = """
CREATE TABLE IF NOT EXISTS announcements (
    uid TEXT PRIMARY KEY, source TEXT, exchange_id TEXT, company_key TEXT, company_name TEXT,
    kind TEXT, headline TEXT, category TEXT, filed_at TEXT, attachment_url TEXT,
    status TEXT, error TEXT, attempts INTEGER DEFAULT 0, summary_id TEXT,
    created_at TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    sha TEXT PRIMARY KEY, company_key TEXT, quarter TEXT, summary_id TEXT, sample TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS summaries (
    id TEXT PRIMARY KEY, company_key TEXT, company TEXT, quarter TEXT, call_date TEXT, source TEXT,
    json TEXT, markdown TEXT, created_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_ann_status ON announcements(status);
"""

MAX_ATTEMPTS = 3


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def shingles(text: str, k: int = 5, limit_words: int = 4000) -> set[int]:
    words = re.findall(r"[a-z0-9]+", text.lower())[:limit_words]
    return {hash(" ".join(words[i : i + k])) for i in range(max(0, len(words) - k + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)
            self._db.commit()

    def _exec(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._db.execute(sql, args)
            rows = cur.fetchall()
            self._db.commit()
            return rows

    # ---- announcements ----
    def upsert_new(self, f: Filing, status: str) -> bool:
        """Insert if unseen. Returns True if it should be (re)processed."""
        row = self._exec("SELECT status, attempts FROM announcements WHERE uid=?", (f.uid,))
        if row:
            st, att = row[0]["status"], row[0]["attempts"]
            return st == "failed" and att < MAX_ATTEMPTS
        self._exec(
            "INSERT INTO announcements (uid, source, exchange_id, company_key, company_name, kind, headline, category,"
            " filed_at, attachment_url, status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f.uid, f.source, f.exchange_id, f.company_key, f.company_name, f.kind.value, f.headline, f.category,
             f.filed_at.isoformat() if f.filed_at else None, f.attachment_url, status, now(), now()),
        )
        return status == "queued"

    def set_status(self, uid: str, status: str, error: str | None = None, summary_id: str | None = None, bump: bool = False):
        self._exec(
            "UPDATE announcements SET status=?, error=?, summary_id=COALESCE(?, summary_id), updated_at=?,"
            " attempts = attempts + ? WHERE uid=?",
            (status, error, summary_id, now(), 1 if bump else 0, uid),
        )

    def recent_announcements(self, limit: int = 100) -> list[dict]:
        rows = self._exec("SELECT * FROM announcements ORDER BY COALESCE(filed_at, created_at) DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def awaiting_transcript(self, company_key: str) -> list[str]:
        return [r["uid"] for r in self._exec(
            "SELECT uid FROM announcements WHERE company_key=? AND status='awaiting_transcript'", (company_key,))]

    # ---- dedupe ----
    def find_duplicate(self, sha: str, company_key: str | None, quarter: str | None, text: str) -> str | None:
        r = self._exec("SELECT summary_id FROM documents WHERE sha=? AND summary_id IS NOT NULL", (sha,))
        if r:
            return r[0]["summary_id"]
        if not company_key:
            return None
        if quarter:
            r = self._exec("SELECT id FROM summaries WHERE company_key=? AND quarter=?", (company_key, quarter))
            if r:
                return r[0]["id"]
        mine = shingles(text)
        for row in self._exec("SELECT summary_id, sample FROM documents WHERE company_key=? AND summary_id IS NOT NULL", (company_key,)):
            if jaccard(mine, shingles(row["sample"] or "")) > 0.8:
                return row["summary_id"]
        return None

    def add_document(self, sha: str, company_key: str | None, quarter: str | None, summary_id: str | None, text: str):
        self._exec(
            "INSERT OR REPLACE INTO documents (sha, company_key, quarter, summary_id, sample, created_at) VALUES (?,?,?,?,?,?)",
            (sha, company_key, quarter, summary_id, " ".join(text.split()[:4000]), now()),
        )

    # ---- summaries ----
    def save_summary(self, s: ConcallSummary, markdown: str):
        self._exec(
            "INSERT OR REPLACE INTO summaries (id, company_key, company, quarter, call_date, source, json, markdown, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (s.id, s.company_key, s.company, s.quarter, s.call_date, s.source, s.model_dump_json(), markdown, now()),
        )

    def add_cross_listing(self, summary_id: str, source: str, url: str | None, uid: str):
        s = self.get_summary(summary_id)
        if not s:
            return
        if any(x.get("uid") == uid for x in s.also_filed_on):
            return
        s.also_filed_on.append({"source": source, "url": url, "uid": uid})
        self._exec("UPDATE summaries SET json=? WHERE id=?", (s.model_dump_json(), summary_id))

    def seed_from(self, samples_dir: Path) -> int:
        """Load exported samples into an empty database so the UI is not blank on first run."""
        if self.list_summaries() or not samples_dir.exists():
            return 0
        n = 0
        for j in sorted(samples_dir.glob("*/summary.json")):
            s = ConcallSummary.model_validate_json(j.read_text(encoding="utf-8"))
            md = j.with_suffix(".md").read_text(encoding="utf-8") if j.with_suffix(".md").exists() else ""
            self.save_summary(s, md)
            n += 1
        return n

    def get_summary(self, sid: str) -> ConcallSummary | None:
        r = self._exec("SELECT json FROM summaries WHERE id=?", (sid,))
        return ConcallSummary.model_validate_json(r[0]["json"]) if r else None

    def get_markdown(self, sid: str) -> str | None:
        r = self._exec("SELECT markdown FROM summaries WHERE id=?", (sid,))
        return r[0]["markdown"] if r else None

    def list_summaries(self) -> list[dict]:
        rows = self._exec("SELECT id, company_key, company, quarter, call_date, source, created_at, json FROM summaries ORDER BY created_at DESC")
        out = []
        for r in rows:
            d = dict(r)
            j = json.loads(d.pop("json"))
            d["sector"] = j.get("sector")
            d["tldr"] = [c["text"] for c in j.get("tldr", [])][:2]
            d["sentiment"] = j.get("sentiment", {})
            out.append(d)
        return out
