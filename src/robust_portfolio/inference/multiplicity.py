"""Holm (1979) step-down adjusted p-values."""

from collections.abc import Mapping


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Adjusted p_(i) = max_{j<=i} min(1, (m-j+1) p_(j)) over the ascending order; ties keep input order."""
    items = list(pvalues.items())
    if any(not 0.0 <= float(p) <= 1.0 for _, p in items):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(items)
    order = sorted(range(m), key=lambda i: float(items[i][1]))
    adjusted, running = {}, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(items[i][1])))
        adjusted[items[i][0]] = running
    return {name: adjusted[name] for name, _ in items}
