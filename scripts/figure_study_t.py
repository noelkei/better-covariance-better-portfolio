"""Study T figure from a run artifact: Monte Carlo versus exact theory.

Usage: python scripts/figure_study_t.py reports/runs/study_t/<id>
Writes figure_study_t.pdf and .png next to results.json. Error bars are
+-3 Monte Carlo standard errors (the acceptance band).
"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#8a8984"


def main(run_dir):
    run_dir = Path(run_dir)
    data = json.loads((run_dir / "results.json").read_text())
    res, man = data["results"], data["manifest"]
    p, ns = man["p"], np.array(man["n_grid"])
    grid = np.linspace(p + 3.5, ns.max() * 1.08, 600)
    qx = lambda n: p / (np.asarray(n, float) - 1)   # x axis: effective concentration q = p/(n-1)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), constrained_layout=True)
    panels = (("T1", "realised", (grid - 2) / (grid - p - 1), "Realised variance / oracle  (T1)"),
              ("T2", "insample", (grid - p) / (grid - 1), "In-sample variance / oracle  (T2)"))
    for ax, (key, t4key, theory, title) in zip(axes, panels):
        ax.plot(qx(grid), theory, color=INK, lw=1.2, label="Exact Gaussian theory", zorder=1)
        for setting, colour, marker, dx in (("A1", BLUE, "o", -0.008), ("A3", ORANGE, "s", 0.008)):
            m = np.array([res["T1_T3"][f"{setting}_n{n}"][key]["mc_mean"] for n in ns])
            e = np.array([res["T1_T3"][f"{setting}_n{n}"][key]["mcse"] for n in ns])
            ax.errorbar(qx(ns) + dx, m, yerr=3 * e, fmt=marker, ms=4.5, color=colour, lw=1, capsize=0,
                        label=f"Monte Carlo, Gaussian {setting}", zorder=3,
                        markeredgecolor="white", markeredgewidth=0.8)
        t4 = res["T4"]
        m = np.array([t4[f"A4_n{n}"][f"mc_{t4key}_over_oracle"] for n in ns])
        e = np.array([t4[f"A4_n{n}"][f"mcse_{t4key}"] for n in ns])
        ek = np.array([t4[f"A4_n{n}"][f"elkaroui_t5_{t4key}"] for n in ns])
        ax.errorbar(qx(ns), m, yerr=3 * e, fmt="^", ms=4.5, color=AQUA, lw=1, capsize=0,
                    label="Monte Carlo, t(5) (A4)", zorder=3, markeredgecolor="white", markeredgewidth=0.8)
        ax.plot(qx(ns), ek, ls="--", color=AQUA, lw=1.2, label="El Karoui t(5) limit", zorder=2)
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"Concentration q = p/(n-1),  p = {p}")
        top = ax.secondary_xaxis("top")
        top.set_xticks(qx(ns))
        top.set_xticklabels([str(n) for n in ns], fontsize=7)
        top.set_xlabel("training window n", fontsize=7, color=MUTED, labelpad=2)
        top.tick_params(colors=MUTED, length=2)
        ax.set_title(title, fontsize=9, loc="left", color=INK, pad=6)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yscale("log")
    axes[0].set_yticks([1, 2, 5, 10])
    axes[0].set_yticklabels(["1", "2", "5", "10"])
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("Ratio to population GMV variance")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(run_dir / f"figure_study_t.{ext}", dpi=200)
    print(run_dir / "figure_study_t.png")


if __name__ == "__main__":
    main(sys.argv[1])
