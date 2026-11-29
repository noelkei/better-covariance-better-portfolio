from datetime import date, datetime, timezone

import numpy as np

from robust_portfolio.data.crypto import read_ohlcvt_csv, sample_at_closes


def ts(*args):
    return int(datetime(*args, tzinfo=timezone.utc).timestamp())


def test_samples_last_candle_ending_by_close_in_both_dst_regimes_and_early_close():
    # 2026-01-15 close 21:00 UTC (EST); 2026-07-15 close 20:00 UTC (EDT);
    # 2026-11-27 early close 13:00 EST = 18:00 UTC.
    rows = [(ts(2026, 1, 15, 19), 10.0), (ts(2026, 1, 15, 20), 11.0), (ts(2026, 1, 15, 21), 99.0),
            (ts(2026, 7, 15, 18), 20.0), (ts(2026, 7, 15, 19), 21.0), (ts(2026, 7, 15, 20), 99.0),
            (ts(2026, 11, 27, 15), 30.0), (ts(2026, 11, 27, 18), 99.0)]
    text = "\n".join(f"{t},0,0,0,{c},1,1" for t, c in rows)
    start, close, _ = read_ohlcvt_csv(text)
    price, stale = sample_at_closes(start, close, 3600, [date(2026, 1, 15), date(2026, 7, 15), date(2026, 11, 27)])
    np.testing.assert_array_equal(price, [11.0, 21.0, 30.0])
    np.testing.assert_array_equal(stale, [0, 0, 2 * 3600])
