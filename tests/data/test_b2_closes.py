"""Fixture tests for regular-session closes and crypto source merging."""

import json
from datetime import date

import numpy as np
import pytest

from robust_portfolio.data.b2_closes import minute_closes
from robust_portfolio.data.crypto import merge_sources


def _write(path, bars):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"bars": bars}))


def test_minute_closes_last_bar_fallback_and_staleness(tmp_path):
    d1, d2 = date(2026, 1, 15), date(2026, 1, 16)          # EST: close 21:00 UTC
    _write(tmp_path / "raw" / "2026-01-15.json",
           {"A": [{"t": "2026-01-15T20:58:00Z", "c": 10.0, "v": 5}, {"t": "2026-01-15T20:59:00Z", "c": 10.5, "v": 7}]})
    _write(tmp_path / "raw" / "2026-01-16.json", {})
    _write(tmp_path / "fallback" / "2026-01-16.json", {"A": [{"t": "2026-01-16T20:30:00Z", "c": 11.0, "v": 1}]})
    bars, stale, missing = minute_closes(tmp_path, [d1, d2], ["A", "B"])
    np.testing.assert_array_equal(bars["A"].close, [10.5, 11.0])
    assert stale["A"][0] == 0 and stale["A"][1] == 29 * 60
    assert missing == [(d1, "B"), (d2, "B")]


def test_minute_closes_rejects_bar_at_close_and_ignores_stale(tmp_path):
    d = date(2026, 1, 15)
    _write(tmp_path / "raw" / "2026-01-15.json", {"A": [{"t": "2026-01-15T21:00:00Z", "c": 1.0, "v": 1}]})
    with pytest.raises(ValueError, match="at or after the official close"):
        minute_closes(tmp_path, [d], ["A"])
    _write(tmp_path / "raw" / "2026-01-15.json", {"A": [{"t": "2026-01-15T19:00:00Z", "c": 1.0, "v": 1}]})
    _, _, missing = minute_closes(tmp_path, [d], ["A"])
    assert missing == [(d, "A")]                           # 2 h old: treated as no trade


def test_merge_sources_switches_at_boundary():
    s1, c1, v1 = np.array([0, 3600, 7200]), np.array([1.0, 2.0, 3.0]), np.ones(3)
    s2, c2, v2 = np.array([0, 14400]), np.array([9.0, 8.0]), np.ones(2)
    s, c, v, w = merge_sources((s1, c1, v1, 3600), (s2, c2, v2, 14400), 7200)
    np.testing.assert_array_equal(s, [0, 3600, 14400])
    np.testing.assert_array_equal(c, [1.0, 2.0, 8.0])
    np.testing.assert_array_equal(w, [3600, 3600, 14400])
