"""NSE corporate-announcements feed.

Endpoint: https://www.nseindia.com/api/corporate-announcements?index=equities
  optional: &symbol=INFY&from_date=DD-MM-YYYY&to_date=DD-MM-YYYY
It returns a JSON list. The fields we use are symbol, sm_name, desc (the category),
attchmntText (the subject), attchmntFile (PDF/XML URL), an_dt/sort_date
(filing time), seq_id (unique id) and hasXbrl.
The fields are read defensively because NSE renames things now and then.
"""

from __future__ import annotations

import logging
from datetime import date, datetime

from ..config import Watchlist
from ..models import Filing
from .classify import classify
from .http import ExchangeClient

log = logging.getLogger(__name__)

API = "https://www.nseindia.com/api/corporate-announcements"


def _parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d-%b-%Y", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


def parse_rows(rows: list[dict], watchlist: Watchlist, watch_all: bool) -> list[Filing]:
    out: list[Filing] = []
    for r in rows or []:
        symbol = (r.get("symbol") or "").upper()
        company = watchlist.match("NSE", symbol, None)
        if not company and not watch_all:
            continue
        att = r.get("attchmntFile") or ""
        subject = r.get("attchmntText") or r.get("subject") or ""
        category = r.get("desc") or ""
        kind = classify(category, subject, att.rsplit("/", 1)[-1])
        seq = str(r.get("seq_id") or r.get("seqId") or f"{symbol}-{r.get('sort_date') or r.get('an_dt')}")
        is_xml = att.lower().endswith(".xml")
        out.append(
            Filing(
                source="NSE",
                exchange_id=seq,
                company_key=company.key if company else symbol or None,
                company_name=company.name if company else (r.get("sm_name") or symbol),
                nse_symbol=symbol or None,
                scrip_code=company.bse_scrip if company else None,
                headline=subject,
                category=category,
                filed_at=_parse_dt(r.get("sort_date") or r.get("an_dt")),
                attachment_url=None if is_xml else (att or None),
                xbrl_url=att if is_xml else None,
                kind=kind,
            )
        )
    return out


async def fetch(
    client: ExchangeClient,
    watchlist: Watchlist,
    watch_all: bool,
    from_date: date,
    to_date: date,
    symbol: str | None = None,
) -> list[Filing]:
    params = {"index": "equities", "from_date": from_date.strftime("%d-%m-%Y"), "to_date": to_date.strftime("%d-%m-%Y")}
    if symbol:
        params["symbol"] = symbol
    data = await client.get_json(API, params=params)
    rows = data.get("data", data) if isinstance(data, dict) else data
    filings = parse_rows(rows if isinstance(rows, list) else [], watchlist, watch_all)
    log.info("NSE: %d announcements -> %d relevant", len(rows) if isinstance(rows, list) else 0, len(filings))
    return filings
