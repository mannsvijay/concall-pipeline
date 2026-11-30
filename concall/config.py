"""Settings come from environment variables (optionally a .env file) and companies.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Company:
    key: str
    name: str
    sector: str = ""
    nse_symbol: str | None = None
    bse_scrip: str | None = None


@dataclass
class Settings:
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"))
    llm_concurrency: int = field(default_factory=lambda: int(os.getenv("LLM_CONCURRENCY", "2")))
    chunk_tokens: int = field(default_factory=lambda: int(os.getenv("CHUNK_TOKENS", "5000")))

    poll_seconds: int = field(default_factory=lambda: int(os.getenv("POLL_SECONDS", "90")))
    lookback_days: int = field(default_factory=lambda: int(os.getenv("LOOKBACK_DAYS", "2")))
    watch_all: bool = field(default_factory=lambda: _bool("WATCH_ALL"))
    sources: tuple[str, ...] = field(
        default_factory=lambda: tuple(s.strip().upper() for s in os.getenv("SOURCES", "NSE,BSE").split(",") if s.strip())
    )

    seed_samples: bool = field(default_factory=lambda: _bool("SEED_SAMPLES", True))
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", str(ROOT / "data"))))
    companies_file: Path = field(default_factory=lambda: Path(os.getenv("COMPANIES_FILE", str(ROOT / "companies.yaml"))))

    @property
    def llm_configured(self) -> bool:
        # Local servers such as Ollama do not need a key.
        return bool(self.llm_api_key) or "localhost" in self.llm_base_url or "127.0.0.1" in self.llm_base_url


def load_companies(path: Path) -> list[Company]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = []
    for c in raw.get("companies", []):
        out.append(
            Company(
                key=str(c["key"]).upper(),
                name=c.get("name", c["key"]),
                sector=c.get("sector", ""),
                nse_symbol=(str(c["nse_symbol"]).upper() if c.get("nse_symbol") else None),
                bse_scrip=(str(c["bse_scrip"]) if c.get("bse_scrip") else None),
            )
        )
    return out


class Watchlist:
    """Lookup helpers to map an exchange identifier back to one internal company key."""

    def __init__(self, companies: list[Company]):
        self.companies = companies
        self.by_key = {c.key: c for c in companies}
        self.by_nse = {c.nse_symbol: c for c in companies if c.nse_symbol}
        self.by_bse = {c.bse_scrip: c for c in companies if c.bse_scrip}

    def match(self, source: str, symbol: str | None, scrip: str | None) -> Company | None:
        if source == "NSE" and symbol:
            return self.by_nse.get(symbol.upper())
        if source == "BSE" and scrip:
            return self.by_bse.get(str(scrip))
        return None
