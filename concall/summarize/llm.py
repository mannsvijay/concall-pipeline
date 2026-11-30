"""Minimal client for any OpenAI-compatible chat-completions API (Groq, Gemini, OpenRouter, Ollama, ...).

It is a deliberately thin wrapper over httpx instead of a vendor SDK, so switching provider is a
two-variable change in .env. It only ever returns parsed JSON.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    model: str

    async def complete_json(self, system: str, user: str) -> dict: ...


def parse_json_loose(s: str) -> dict:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end > start:
            return json.loads(s[start : end + 1])
        raise


class OpenAICompatLLM:
    def __init__(self, base_url: str, api_key: str, model: str, concurrency: int = 2, timeout: float = 120.0, retries: int = 5):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.retries = retries
        self._sem = asyncio.Semaphore(max(1, concurrency))
        self._json_mode = True
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(headers=headers, timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def _post(self, messages: list[dict]) -> str:
        body = {"model": self.model, "messages": messages, "temperature": 0.0}
        if self._json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(self.retries + 1):
            async with self._sem:
                try:
                    r = await self._client.post(f"{self.base_url}/chat/completions", json=body)
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    err, wait = str(e), 2 ** attempt
                else:
                    if r.status_code == 200:
                        return r.json()["choices"][0]["message"]["content"] or ""
                    if r.status_code == 400 and self._json_mode and "response_format" in r.text:
                        log.info("provider rejected JSON mode; falling back to prompt-only JSON")
                        self._json_mode = False
                        body.pop("response_format", None)
                        continue
                    if r.status_code not in (408, 429, 500, 502, 503, 504):
                        raise LLMError(f"LLM HTTP {r.status_code}: {r.text[:300]}")
                    err = f"HTTP {r.status_code}"
                    ra = r.headers.get("retry-after")
                    wait = float(ra) if ra and ra.replace(".", "").isdigit() else 2 ** attempt * 2
            wait = min(wait, 90) + random.uniform(0, 1)
            log.warning("LLM call failed (%s); retry %d/%d in %.1fs", err, attempt + 1, self.retries, wait)
            await asyncio.sleep(wait)
        raise LLMError("LLM: retries exhausted")

    async def complete_json(self, system: str, user: str) -> dict:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        content = await self._post(messages)
        try:
            return parse_json_loose(content)
        except (json.JSONDecodeError, ValueError):
            messages += [
                {"role": "assistant", "content": content[:4000]},
                {"role": "user", "content": "That was not valid JSON. Reply again with ONLY the JSON object, nothing else."},
            ]
            content = await self._post(messages)
            try:
                return parse_json_loose(content)
            except (json.JSONDecodeError, ValueError) as e:
                raise LLMError(f"LLM returned invalid JSON twice: {content[:200]}") from e
