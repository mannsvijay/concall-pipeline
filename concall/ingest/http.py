"""A polite HTTP client for exchange websites.

The exchange sites reject bare requests. This client handles the friction they create:
  * browser-like headers plus per-site Referer/Origin
  * cookie warm-up: NSE APIs only answer after the homepage has set cookies,
    and it re-warms on 401/403 because those cookies expire after a few minutes
  * a per-host minimum gap between requests, so we never hammer a site
  * retries with exponential backoff and jitter on timeouts, 429 and 5xx, honouring Retry-After
  * an on-disk cache for downloaded documents (filings are immutable)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

log = logging.getLogger(__name__)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

SITE_HEADERS = {
    "nseindia.com": {"Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements"},
    "bseindia.com": {"Referer": "https://www.bseindia.com/", "Origin": "https://www.bseindia.com"},
}
WARMUP_URLS = {
    "nseindia.com": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
}
RETRY_STATUS = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    pass


def _site(url: str) -> str:
    host = urlparse(url).hostname or ""
    return ".".join(host.split(".")[-2:])


class ExchangeClient:
    def __init__(self, cache_dir: Path, min_interval: float = 1.5, retries: int = 4, timeout: float = 30.0):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.retries = retries
        self._client = httpx.AsyncClient(
            headers={
                "User-Agent": UA,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=timeout,
            follow_redirects=True,
            http2=False,
        )
        self._last_hit: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._warm: set[str] = set()

    async def close(self) -> None:
        await self._client.aclose()

    async def _throttle(self, site: str) -> None:
        lock = self._locks.setdefault(site, asyncio.Lock())
        async with lock:
            gap = time.monotonic() - self._last_hit.get(site, 0.0)
            if gap < self.min_interval:
                await asyncio.sleep(self.min_interval - gap + random.uniform(0, 0.4))
            self._last_hit[site] = time.monotonic()

    async def _warmup(self, site: str, force: bool = False) -> None:
        url = WARMUP_URLS.get(site)
        if not url or (site in self._warm and not force):
            return
        await self._throttle(site)
        try:
            await self._client.get(url, headers={"Accept": "text/html"})
            self._warm.add(site)
            log.debug("warmed cookies for %s", site)
        except httpx.HTTPError as e:
            log.warning("warm-up for %s failed: %s", site, e)

    async def get(self, url: str, params: dict | None = None, accept: str | None = None) -> httpx.Response:
        site = _site(url)
        headers = dict(SITE_HEADERS.get(site, {}))
        if accept:
            headers["Accept"] = accept
        await self._warmup(site)
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            await self._throttle(site)
            try:
                r = await self._client.get(url, params=params, headers=headers)
                if r.status_code in (401, 403) and site in WARMUP_URLS:
                    log.info("%s returned %s; refreshing cookies", site, r.status_code)
                    self._client.cookies.clear()
                    await self._warmup(site, force=True)
                    last_err = FetchError(f"HTTP {r.status_code}")
                elif r.status_code in RETRY_STATUS:
                    last_err = FetchError(f"HTTP {r.status_code}")
                    ra = r.headers.get("Retry-After")
                    if ra and ra.isdigit():
                        await asyncio.sleep(min(int(ra), 120))
                else:
                    r.raise_for_status()
                    return r
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = e
            except httpx.HTTPStatusError as e:  # 4xx other than auth: retrying will not help
                raise FetchError(f"{url}: {e.response.status_code}") from e
            delay = min(60, 2 ** attempt) + random.uniform(0, 1)
            log.warning("GET %s failed (%s), retry %d/%d in %.1fs", url, last_err, attempt + 1, self.retries, delay)
            await asyncio.sleep(delay)
        raise FetchError(f"{url}: giving up after {self.retries + 1} attempts ({last_err})")

    async def get_json(self, url: str, params: dict | None = None):
        r = await self.get(url, params=params)
        try:
            return r.json()
        except ValueError as e:
            # Exchanges sometimes return an HTML block page with status 200.
            raise FetchError(f"{url}: expected JSON, got {r.headers.get('content-type')}") from e

    async def download(self, url: str) -> Path:
        """Download a document once; later calls are served from the cache."""
        key = hashlib.sha256(url.encode()).hexdigest()[:24]
        suffix = Path(urlparse(url).path).suffix.lower() or ".bin"
        path = self.cache_dir / f"{key}{suffix}"
        if path.exists() and path.stat().st_size > 0:
            return path
        r = await self.get(url, accept="application/pdf,application/xml,*/*")
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return path
