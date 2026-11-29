import io
import zipfile

import numpy as np
import pytest

from robust_portfolio.data.french import complete_panel, first_complete_date, parse_french_daily

TEXT = """This file was created by CMPT_IND_RETS_DAILY using the 202412 CRSP database.
Missing data are indicated by -99.99 or -999.


  Average Value Weighted Returns -- Daily
,Agric,Food ,Soda
19700102,   0.50, -99.99,  -1.00
19700105,   1.00,   2.00,  -999
19700106,  -0.25,   0.10,   0.00


  Average Equal Weighted Returns -- Daily
,Agric,Food ,Soda
19700102,   9.00,   9.00,   9.00
"""


def zipped(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("X_Daily.csv", text)
    return buffer.getvalue()


def test_parses_value_weighted_section_in_decimals_with_missing_codes():
    panel = parse_french_daily(zipped(TEXT))
    assert panel.names == ("Agric", "Food", "Soda")
    np.testing.assert_array_equal(
        panel.dates, np.array(["1970-01-02", "1970-01-05", "1970-01-06"], dtype="datetime64[D]"))
    expected = np.array([[0.005, np.nan, -0.01], [0.01, 0.02, np.nan], [-0.0025, 0.001, 0.0]])
    np.testing.assert_allclose(panel.returns, expected, equal_nan=True, rtol=0, atol=1e-15)
    assert panel.missing.sum() == 2
    assert "202412 CRSP" in panel.header
    assert first_complete_date(panel) == np.datetime64("1970-01-06")


def test_complete_panel_refuses_missing_values_and_slices_inclusively():
    panel = parse_french_daily(TEXT.encode())
    with pytest.raises(ValueError, match="missing value at 1970-01-02 column Food"):
        complete_panel(panel, "1970-01-02")
    tail = complete_panel(panel, "1970-01-06", "1970-01-06")
    assert tail.returns.shape == (1, 3)


def test_rejects_ragged_rows_and_unordered_dates():
    with pytest.raises(ValueError, match="fields"):
        parse_french_daily(TEXT.replace("19700106,  -0.25,   0.10,   0.00", "19700106,  -0.25").encode())
    with pytest.raises(ValueError, match="increasing"):
        parse_french_daily(TEXT.replace("19700106", "19700101").encode())
