from pathlib import Path

from robust_portfolio.data.catalogue import Listing
from robust_portfolio.data.universe import (classify, exclusion, final_size, load_rules,
                                            priority_order, size_bands)

RULES = load_rules(Path(__file__).resolve().parents[2] / "references/b2_universe_rules_v1.json")


def L(symbol, name, structure="ETF"):
    return Listing(symbol, name, "NYSE Arca", structure)


def test_metadata_exclusions():
    assert exclusion(L("SSO", "ProShares Ultra S&P500"), RULES) == "leveraged_or_inverse"
    assert exclusion(L("SH", "ProShares Short S&P500"), RULES) == "leveraged_or_inverse"
    assert exclusion(L("SOXL", "Direxion Daily Semiconductor Bull 3X ETF"), RULES) == "leveraged_or_inverse"
    assert exclusion(L("VIXY", "VIX Short-Term Futures ETF"), RULES) == "volatility"
    assert exclusion(L("QYLD", "Global X NASDAQ 100 Covered Call ETF"), RULES) == "option_income_or_structured"
    assert exclusion(L("DJP", "iPath Bloomberg Commodity Index Total Return ETN", "ETN"), RULES).startswith("structure")
    assert exclusion(L("GCC", "WisdomTree EnhancedContinuous Commodity Index Fund"), RULES).startswith("manual")
    # Short-duration bond funds are not inverse products.
    assert exclusion(L("SHYD", "VanEck Short High Yield Muni ETF"), RULES) is None
    assert exclusion(L("VCSH", "Vanguard Short-Term Corporate Bond ETF"), RULES) is None
    assert exclusion(L("USMV", "iShares MSCI USA Min Vol Factor ETF"), RULES) is None


def test_families():
    cases = {
        ("GLD", "SPDR Gold Shares"): "precious_metals",
        ("GDX", "VanEck Gold Miners ETF"): "equity_sector_theme",
        ("FXE", "Invesco CurrencyShares Euro Currency Trust"): "currencies",
        ("USO", "United States Oil Fund"): "energy_commodities",
        ("TIP", "iShares TIPS Bond ETF"): "bond_inflation",
        ("EMB", "iShares J.P. Morgan USD Emerging Markets Bond ETF"): "bond_international",
        ("MUB", "iShares National Muni Bond ETF"): "bond_muni",
        ("TLT", "iShares 20+ Year Treasury Bond ETF"): "bond_treasury",
        ("EWJ", "iShares MSCI Japan Index Fund"): "equity_country",
        ("AAXJ", "iShares MSCI All Country Asia ex Japan ETF"): "equity_region",
        ("VNQ", "Vanguard Real Estate ETF"): "real_estate_infra",
        ("XLK", "State Street Technology Select Sector SPDR ETF"): "equity_sector_theme",
        ("SPY", "State Street SPDR S&P 500 ETF Trust"): "equity_us_broad",
        ("IJR", "iShares Core S&P Small-Cap ETF"): "equity_us_size_style",
        ("CATH", "Global X S&P 500 Catholic Values ETF"): "equity_us_size_style",
    }
    for (symbol, name), family in cases.items():
        assert classify(L(symbol, name), RULES) == family, symbol


def test_round_robin_priority_puts_verified_first_and_alternates_families():
    families = {"A1": "f1", "A2": "f1", "A3": "f1", "B1": "f2", "C1": "f3", "V": "f2"}
    ranks = {"A1": 2, "A2": 1, "A3": 3, "B1": 1, "C1": 1, "V": 9}
    order = priority_order(families, ranks, ["f1", "f2", "f3"], {"V"})
    assert order == ["A2", "V", "C1", "A1", "B1", "A3"]


def test_size_bands_and_final_size():
    banned = size_bands([63, 126, 252, 504], 0.03)
    assert {61, 62, 63, 122, 125, 128, 244, 258} <= banned
    assert not ({60, 64, 121, 129} & banned)
    assert final_size(400, 200, banned) == 200
    assert final_size(126, 200, banned) == 121
    assert final_size(90, 200, banned) == 90
