import pytest

from robust_portfolio.data.catalogue import parse_directory

NASDAQ = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
AAAP|Pacer CLO ETF|G|N|N|100|Y|N
IBIT|iShares Bitcoin Trust ETF|G|N|N|100|Y|N
ZXZZT|Test ETF|G|Y|N|100|Y|N
AAPL|Apple Inc. Common Stock|Q|N|N|100|N|N
File Creation Time: 1113202614:01|||||||
"""
OTHER = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
DJP|iPath Bloomberg Commodity Index Total Return ETN|P|DJP|N|100|N|DJP
GLD|SPDR Gold Shares|P|GLD|Y|40|N|GLD
A|Agilent Technologies, Inc. Common Stock|N|A|N|100|N|A
File Creation Time: 1113202614:01||||||
"""


def test_keeps_etfs_and_named_etns_drops_tests_and_stocks():
    listings = parse_directory(NASDAQ, OTHER)
    assert [(x.symbol, x.structure, x.exchange) for x in listings] == [
        ("AAAP", "ETF", "NASDAQ"), ("DJP", "ETN", "NYSE Arca"),
        ("GLD", "ETF", "NYSE Arca"), ("IBIT", "ETF", "NASDAQ")]


def test_truncated_file_is_rejected():
    with pytest.raises(ValueError, match="truncated"):
        parse_directory(NASDAQ.rsplit("File", 1)[0], OTHER)
