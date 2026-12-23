"""Offline tests for the openinsider scraper parsing layer.

Uses a captured HTML fixture (no network access in tests).
"""

from datetime import date

import pytest

from src.openinsider.models import parse_number, parse_trade
from src.openinsider.scraper import parse_table

FIXTURE_HTML = """
<html><body>
<table class="tinytable">
<tr><td>X</td><td>Filing&nbsp;Date</td><td>Trade&nbsp;Date</td><td>Ticker</td>
<td>Insider&nbsp;Name</td><td>Title</td><td>Trade&nbsp;Type</td>
<td>Price</td><td>Qty</td><td>Owned</td><td>&Delta;Own</td><td>Value</td></tr>
<tr><td></td><td>2026-12-21 14:21:49</td><td>2026-12-18</td><td>FBNC</td>
<td><a href="/insider/x">Nevin Katharine Caldwell</a></td><td>Dir</td>
<td>P - Purchase</td><td>$55.23</td><td>+281</td><td>1,375</td>
<td>+26%</td><td>+$15,520</td></tr>
<tr><td>A</td><td>2026-11-02 09:00:00</td><td>2026-10-30</td><td>XYZ</td>
<td><a href="/insider/y">Doe Jane</a></td><td>CEO</td>
<td>P - Purchase</td><td>$10.00</td><td>+1,000</td><td>50,000</td>
<td>+2%</td><td>+$10,000</td></tr>
</table>
</body></html>
"""


def test_parse_number_variants():
    assert parse_number("$55.23") == 55.23
    assert parse_number("+281") == 281
    assert parse_number("1,375") == 1375
    assert parse_number("+$15,520") == 15520
    assert parse_number("+26%") == 26
    assert parse_number("") is None
    assert parse_number("-") is None
    assert parse_number(None) is None


def test_parse_table_rows():
    rows = parse_table(FIXTURE_HTML)
    assert len(rows) == 2
    assert rows[0]["Ticker"] == "FBNC"
    assert "Nevin" in rows[0]["Insider Name"]


def test_parse_table_missing():
    assert parse_table("<html><body>nothing</body></html>") == []


def test_parse_trade_normalization():
    rows = parse_table(FIXTURE_HTML)
    trade = parse_trade(rows[0])
    assert trade is not None
    assert trade.ticker == "FBNC"
    assert trade.trade_date == date(2026, 12, 18)
    assert trade.filing_date is not None and trade.filing_date.hour == 14
    assert trade.price == 55.23
    assert trade.quantity == 281
    assert trade.owned_after == 1375
    assert trade.own_chg_pct == 26.0
    assert trade.value == 15520.0
    assert trade.is_purchase is True
    assert trade.note == ""


def test_parse_trade_note_column():
    rows = parse_table(FIXTURE_HTML)
    trade = parse_trade(rows[1])
    assert trade is not None
    assert trade.note == "A"


def test_parse_trade_skips_rows_without_ticker():
    assert parse_trade({"Ticker": "", "Price": "$1"}) is None


@pytest.mark.parametrize("ticker", ["FBNC", "XYZ"])
def test_filter_rows(ticker):
    from src.openinsider.cli import _to_trades

    trades = _to_trades(parse_table(FIXTURE_HTML))
    assert any(t.ticker == ticker for t in trades)