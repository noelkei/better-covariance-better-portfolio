import pytest

from robust_portfolio.inference.multiplicity import holm


def test_holm_textbook_example():
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})
    assert list(adj) == ["a", "b", "c", "d"]


def test_holm_caps_at_one_and_single():
    assert holm({"x": 0.4, "y": 0.6}) == {"x": 0.8, "y": 0.8}
    assert holm({"x": 0.7, "y": 0.9}) == {"x": 1.0, "y": 1.0}
    assert holm({"only": 0.2}) == {"only": 0.2}
    with pytest.raises(ValueError):
        holm({"bad": 1.2})
