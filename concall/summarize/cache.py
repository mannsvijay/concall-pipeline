"""Disk cache for LLM responses, keyed by a hash of (model, system, user).

Two uses:
  * Production: re-processing a filing (a retry, a schema tweak in render.py) never pays for the same call twice.
  * Offline / relay mode (inner=None): a prompt with no cached answer is written to <dir>/pending/<key>.json
    and PendingPrompt is raised. Whoever answers it (a person, or a model reached some other way) saves the JSON
    reply to <dir>/<key>.json, and the next run picks it up. Grounding checks run exactly as with a live
    provider, so a relayed answer gets no easier treatment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .llm import LLM, parse_json_loose


class PendingPrompt(RuntimeError):
    pass


class CachedLLM:
    def __init__(self, cache_dir: Path, inner: LLM | None = None, model: str | None = None):
        self.dir = cache_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.inner = inner
        self.model = model or (inner.model if inner else "relay")

    def _key(self, system: str, user: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{system}\x00{user}".encode()).hexdigest()[:20]

    async def complete_json(self, system: str, user: str) -> dict:
        key = self._key(system, user)
        hit = self.dir / f"{key}.json"
        if hit.exists():
            return parse_json_loose(hit.read_text(encoding="utf-8"))
        if self.inner is None:
            pend = self.dir / "pending"
            pend.mkdir(exist_ok=True)
            (pend / f"{key}.json").write_text(json.dumps({"key": key, "system": system, "user": user}, indent=1), encoding="utf-8")
            raise PendingPrompt(key)
        out = await self.inner.complete_json(system, user)
        hit.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out
