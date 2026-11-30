"""BSE corporate-announcements API.

Endpoint: https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w
  ?pageno=1&strCat=-1&strPrevDate=YYYYMMDD&strToDate=YYYYMMDD&strScrip=<code>&strSearch=P&strType=C&subcategory=-1
Response: {"Table": [ {NEWSID, SCRIP_CD, SLONGNAME, NEWSSUB, HEADLINE, CATEGORYNAME,
           SUBCATNAME, ATTACHMENTNAME, XML_NAME, NEWS_DT, DT_TM, ...} ], "Table1": [{"ROWCNT": n}]}
PDFs live under /xml-data/corpfiling/AttachLive/ (recent) or /AttachHis/ (older).
BSE needs a Referer and an Origin header, or it answers with an empty body.
"""

from __future__ import annotations

import logging
from datetime import date, datetime

from ..config import Watchlist
from ..models import Filing
from .classify import classify
from .http import ExchangeClient

log = logging.getLogger(__name__)

API = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
ATTACH_LIVE = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"
ATTACH_HIS = "https://www.bseindia.com/xml-data/corpfiling/AttachHis/"
MAX_PAGES = 15


def _parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    s = s.split(".")[0]
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def attachment_url(name: str | None, filed_at: datetime | None) -> str | None:
    if not name:
        return None
    if name.startswith("http"):
        return name
    # BSE moves attachments from AttachLive to AttachHis after a while; we try Live first
    # and the pipeline falls back to His when the download fails (see alt_urls()).
    return ATTACH_LIVE + name


def alt_urls(url: str) -> list[str]:
    if url.startswith(ATTACH_LIVE):
        return [url, url.replace(ATTACH_LIVE, ATTACH_HIS)]
    return [url]


def parse_rows(rows: list[dict], watchlist: Watchlist, watch_all: bool) -> list[Filing]:
    out: list[Filing] = []
    for r in rows or []:
        scrip = str(r.get("SCRIP_CD") or "").strip()
        company = watchlist.match("BSE", None, scrip)
        if not company and not watch_all:
            continue
        subject = r.get("NEWSSUB") or ""
        headline = r.get("HEADLINE") or ""
        category = " / ".join(x for x in (r.get("CATEGORYNAME"), r.get("SUBCATNAME")) if x)
        att_name = r.get("ATTACHMENTNAME")
        kind = classify(category, subject, headline, att_name)
        filed = _parse_dt(r.get("DT_TM") or r.get("NEWS_DT"))
        xml = r.get("XML_NAME")
        out.append(
            Filing(
                source="BSE",
                exchange_id=str(r.get("NEWSID") or f"{scrip}-{r.get('NEWS_DT')}"),
                company_key=company.key if company else (scrip or None),
                company_name=company.name if company else (r.get("SLONGNAME") or scrip),
                nse_symbol=company.nse_symbol if company else None,
                scrip_code=scrip or None,
                headline=subject or headline,
                category=category,
                filed_at=filed,
                attachment_url=attachment_url(att_name, filed),
                xbrl_url=xml if (xml and str(xml).startswith("http")) else None,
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
    scrip: str | None = None,
) -> list[Filing]:
    rows: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        params = {
            "pageno": page,
            "strCat": "-1",
            "strPrevDate": from_date.strftime("%Y%m%d"),
            "strToDate": to_date.strftime("%Y%m%d"),
            "strScrip": scrip or "",
            "strSearch": "P",
            "strType": "C",
            "subcategory": "-1",
        }
        data = await client.get_json(API, params=params)
        table = (data or {}).get("Table") or []
        rows.extend(table)
        total = ((data or {}).get("Table1") or [{}])[0].get("ROWCNT") or 0
        if not table or len(rows) >= int(total or 0):
            break
    filings = parse_rows(rows, watchlist, watch_all)
    log.info("BSE: %d announcements -> %d relevant", len(rows), len(filings))
    return filings
