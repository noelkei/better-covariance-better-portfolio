from datetime import date

from robust_portfolio.data.calendar import close_time, early_closes, holidays, sessions


def test_known_holidays_and_closures():
    assert date(2016, 3, 25) in holidays(2016)          # Good Friday
    assert date(2017, 1, 2) in holidays(2017)           # New Year observed Monday
    assert date(2021, 12, 31) not in holidays(2021)     # no Friday observance of Jan 1, 2022
    assert date(2022, 6, 20) in holidays(2022)          # Juneteenth observed
    assert date(2021, 6, 18) not in holidays(2021)      # Juneteenth starts 2022
    assert date(2018, 12, 5) in holidays(2018) and date(2025, 1, 9) in holidays(2025)
    assert date(2026, 7, 3) in holidays(2026)           # July 4 on Saturday


def test_session_counts_match_published_nyse_years():
    # Published NYSE trading-day counts.
    assert len(sessions("2017-01-01", "2017-12-31")) == 251
    assert len(sessions("2018-01-01", "2018-12-31")) == 251
    assert len(sessions("2020-01-01", "2020-12-31")) == 253
    assert len(sessions("2022-01-01", "2022-12-31")) == 251


def test_early_closes_and_close_times_in_both_dst_regimes():
    assert date(2019, 7, 3) in early_closes(2019)
    assert date(2020, 7, 3) not in early_closes(2020)   # holiday that year
    assert date(2023, 11, 24) in early_closes(2023)
    assert close_time(date(2023, 11, 24)).hour == 13
    assert close_time(date(2026, 1, 15)).utcoffset().total_seconds() == -5 * 3600
    assert close_time(date(2026, 7, 15)).utcoffset().total_seconds() == -4 * 3600
