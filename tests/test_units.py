from datetime import date

from concall.config import Company, Watchlist
from concall.extract.meta import call_date_from_text, quarter_from_call_date, quarter_from_text
from concall.extract.pdf import extract_pdf, is_probably_transcript
from concall.ingest import bse, nse
from concall.ingest.classify import classify
from concall.models import FilingKind
from concall.summarize.chunking import chunk_turns
from concall.summarize.grounding import norm, numbers, numbers_supported, quote_in_text
from concall.summarize.llm import parse_json_loose

WL = Watchlist([Company(key="INFY", name="Infosys Ltd", nse_symbol="INFY", bse_scrip="500209")])


def test_classify():
    assert classify("Analysts/Institutional Investor Meet/Con. Call Updates", "Transcript of the Earnings Call for Q2 FY26") == FilingKind.TRANSCRIPT
    assert classify("Company Update / Earnings Call Transcript", "") == FilingKind.TRANSCRIPT
    assert classify("Analyst / Investor Meet", "Audio recording of earnings call held on Oct 16") == FilingKind.AUDIO_ONLY
    assert classify("Analyst / Investor Meet", "Intimation of schedule of earnings conference call") == FilingKind.INTIMATION
    assert classify("Board Meeting", "Outcome of Board Meeting - financial results") == FilingKind.OTHER
    assert classify("Investor Presentation", "Investor presentation Q2 FY26") == FilingKind.OTHER


def test_nse_parse_filters_watchlist():
    rows = [
        {"symbol": "INFY", "desc": "Analysts/Institutional Investor Meet/Con. Call Updates", "attchmntText": "Transcript of earnings call",
         "attchmntFile": "https://nsearchives.nseindia.com/corporate/INFY_1.pdf", "sort_date": "2025-10-17 18:01:02", "seq_id": "111"},
        {"symbol": "XYZ", "desc": "Con. Call Updates", "attchmntText": "Transcript", "attchmntFile": "x.pdf", "seq_id": "222"},
    ]
    out = nse.parse_rows(rows, WL, watch_all=False)
    assert len(out) == 1 and out[0].company_key == "INFY" and out[0].kind == FilingKind.TRANSCRIPT
    assert out[0].filed_at.year == 2025 and out[0].scrip_code == "500209"
    assert len(nse.parse_rows(rows, WL, watch_all=True)) == 2


def test_bse_parse_and_attachment_fallback():
    rows = [{"NEWSID": "abc", "SCRIP_CD": 500209, "NEWSSUB": "Infosys Ltd - Transcript of Earnings Call", "CATEGORYNAME": "Company Update",
             "SUBCATNAME": "Earnings Call Transcript", "ATTACHMENTNAME": "f00.pdf", "DT_TM": "2025-10-17T18:05:00.123"}]
    out = bse.parse_rows(rows, WL, watch_all=False)
    assert out[0].kind == FilingKind.TRANSCRIPT and out[0].nse_symbol == "INFY"
    assert bse.alt_urls(out[0].attachment_url)[1].endswith("/AttachHis/f00.pdf")


def test_quarter_logic():
    assert quarter_from_text("Welcome to the Q2 FY26 earnings call") == "Q2 FY26"
    assert quarter_from_text("results for the second quarter of fiscal 2026") == "Q2 FY26"
    assert quarter_from_call_date(date(2025, 7, 20)) == "Q1 FY26"
    assert quarter_from_call_date(date(2025, 10, 20)) == "Q2 FY26"
    assert quarter_from_call_date(date(2026, 1, 20)) == "Q3 FY26"
    assert quarter_from_call_date(date(2026, 5, 2)) == "Q4 FY26"
    assert call_date_from_text("Conference call held on November 12, 2025") == date(2025, 11, 12)
    assert call_date_from_text("held on 12th November 2025") == date(2025, 11, 12)


def test_pdf_extraction_cleans_headers_and_finds_speakers(transcript_pdf):
    t = extract_pdf(transcript_pdf)
    assert "Page 1 of" not in t.text and "Page 3 of" not in t.text
    assert t.text.count("Example Industries Limited\n") == 0          # running header gone
    assert {"Moderator", "Ravi Kumar", "Priya Shah", "Ankit Mehta"} <= set(t.speakers)
    assert "Rs 6,400 crore" in t.text
    assert is_probably_transcript(t)


def test_chunking_respects_turns(transcript_pdf):
    t = extract_pdf(transcript_pdf)
    chunks = chunk_turns(t.turns, max_tokens=600)
    assert len(chunks) > 2
    for c in chunks:
        assert all(turn.speaker for turn in c.turns)
    # nothing lost: every turn's text appears in some chunk
    joined = " ".join(c.text for c in chunks)
    for turn in t.turns:
        assert turn.text[:60] in joined


def test_grounding():
    text = norm("Ravi Kumar: Revenue for the quarter grew 14% year on year to Rs 1,250 crore.")
    assert quote_in_text("Revenue for the quarter grew 14% year on year", text)
    assert quote_in_text("revenue for the quarter grew 14%  year-on year", text)  # whitespace/hyphen tolerance
    assert not quote_in_text("Revenue for the quarter grew 41% year on year to Rs 9,999 crore", text)
    assert numbers("Rs 1,250 crore and 18.50% in Q2 FY26") == {"1250", "18.5"}
    assert numbers_supported("1,250", "Rs 1250 crore")
    assert not numbers_supported("Rs 1,300 crore", "Rs 1,250 crore")


def test_parse_json_loose():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('Sure! {"a": [1,2]} hope that helps') == {"a": [1, 2]}


def test_ocr_fallback_on_scanned_pdf(transcript_pdf, tmp_path):
    import shutil

    import pymupdf
    import pytest

    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    src = pymupdf.open(transcript_pdf)
    scanned = pymupdf.open()
    for page in list(src)[:2]:  # image-only copy of the first two pages
        pix = page.get_pixmap(dpi=200)
        p = scanned.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, pixmap=pix)
    out = tmp_path / "scanned.pdf"
    scanned.save(out)
    t = extract_pdf(out)
    assert t.ocr_used and "Ravi Kumar" in t.speakers and "6,400" in t.text


def test_two_column_reading_order(tmp_path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    for i in range(4):
        page.insert_textbox(pymupdf.Rect(40, 80 + i * 120, 280, 190 + i * 120), f"LEFT{i} " + "alpha " * 30, fontsize=9)
        page.insert_textbox(pymupdf.Rect(320, 80 + i * 120, 560, 190 + i * 120), f"RIGHT{i} " + "beta " * 30, fontsize=9)
    path = tmp_path / "cols.pdf"
    doc.save(path)
    text = extract_pdf(path, ocr=False).text
    assert text.index("LEFT3") < text.index("RIGHT0")   # whole left column before the right one


def test_speaker_label_formats():
    from concall.extract.pdf import _candidate_names, _join_lines

    # HDFC style: "Name:" alone on its line, text below
    hdfc = ["Moderator:", "Welcome to the call.", "Sashidhar Jagdishan:", "Thank you, Srini.", "Growth was strong."]
    t = _join_lines(hdfc)
    assert [x.speaker for x in t] == ["Moderator", "Sashidhar Jagdishan"] and "Growth was strong." in t[1].text
    # Infosys style: bare name line, no colon; names come from the participants list on page 1
    page1 = ["CORPORATE PARTICIPANTS:", "Salil Parekh", "Chief Executive Officer", "ANALYSTS", "Ankur Rudra", "JPMorgan"]
    body = ["Moderator", "Ladies and gentlemen, welcome.", "Salil Parekh", "Thanks. Revenue grew 2%.", "Ankur Rudra", "A question on margins."]
    names = _candidate_names([page1])
    t = _join_lines(page1 + body, names)
    spk = [x.speaker for x in t]
    assert spk[-3:] == ["Moderator", "Salil Parekh", "Ankur Rudra"]
    assert "CORPORATE PARTICIPANTS" not in spk
