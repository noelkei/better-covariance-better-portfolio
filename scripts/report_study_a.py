"""Tables and figures for a Study A run (from summary.json only).

Usage: python scripts/report_study_a.py reports/runs/study_a/<id>
Writes tables_study_a.md, figure_study_a_dl.{pdf,png}, figure_study_a_r5.{pdf,png}.
Uncertainty: MCSE = sd/sqrt(R) over replications; error bars are +-2 MCSE.
"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = {"S": "#2a78d6", "LW": "#eb6834", "SPEC": "#1baf7a", "QIS": "#eda100", "ORC": "#e87ba4",
       "EW": "#008300", "SC": "#6250d6"}
MARK = {"S": "o", "LW": "s", "SPEC": "^", "QIS": "D", "ORC": "v", "EW": "x", "SC": "P"}
INK, MUTED = "#1f1f1e", "#8a8984"
DGPS = ("A1", "A2", "A3", "A4", "A5")
TITLE = {"A1": "A1 identity", "A2": "A2 spiked", "A3": "A3 factor", "A4": "A4 factor, t(5)", "A5": "A5 49 industries"}


def style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK})


def tables(cells, ns, out):
    lines = ["# Study A tables", "", "Mean decision loss DL = w'Σw / w*'Σw* − 1 (matched-constraint oracle), "
             "MCSE in parentheses. '—' = not defined (S when n−1 < p; ORC not run in the p>n cell).", ""]
    for c in ("U", "C1", "C2"):
        lines += [f"## Decision loss, constraint {c}", "",
                  "| DGP | n | S | LW | SPEC | QIS | ORC | EW |", "|---|---|---|---|---|---|---|---|"]
        for d in DGPS:
            for n in ns:
                cell = cells.get(f"{d}_n{n}")
                if not cell:
                    continue
                row = []
                for m in ("S", "LW", "SPEC", "QIS", "ORC", "EW"):
                    v = cell["methods"][m][c]
                    row.append("—" if v["defined"] == 0 else f"{v['dl_mean']:.3f} ({v['dl_mcse']:.3f})")
                lines.append(f"| {d} | {n} | " + " | ".join(row) + " |")
        lines.append("")
    lines += ["## R5: predicted / true variance of the chosen portfolio (U), ratio of means (bootstrap SE)", "",
              "| DGP | n | S | SC | LW | SPEC | QIS | ORC |", "|---|---|---|---|---|---|---|---|"]
    for d in DGPS:
        for n in ns:
            cell = cells.get(f"{d}_n{n}")
            if not cell:
                continue
            row = []
            for m in ("S", "SC", "LW", "SPEC", "QIS", "ORC"):
                v = cell["r5"][m]
                row.append("—" if v["ratio_of_means"] != v["ratio_of_means"]
                           else f"{v['ratio_of_means']:.3f} ({v['ratio_of_means_se']:.3f})")
            lines.append(f"| {d} | {n} | " + " | ".join(row) + " |")
    lines += ["", "## R2 rank agreement and R4 attenuation", "",
              "Kendall τ between the Frobenius and DL rankings of S, LW, SPEC, QIS per replication (mean, MCSE); "
              "attenuation = range of mean DL across those four under C1 (C2) divided by the range under U "
              "(bootstrap SE).", "",
              "| DGP | n | τ under U | τ under C1 | share τ=1 (U) | C1/U | C2/U |", "|---|---|---|---|---|---|---|"]
    for d in DGPS:
        for n in ns:
            cell = cells.get(f"{d}_n{n}")
            if not cell:
                continue
            ra, at = cell["rank_agreement"], cell["attenuation"]
            lines.append(f"| {d} | {n} | {ra['U']['kendall_tau_mean']:.2f} ({ra['U']['mcse']:.2f}) | "
                         f"{ra['C1']['kendall_tau_mean']:.2f} ({ra['C1']['mcse']:.2f}) | "
                         f"{ra['U']['share_perfect']:.2f} | {at['C1_over_U']['ratio']:.2f} "
                         f"({at['C1_over_U']['bootstrap_se']:.2f}) | {at['C2_over_U']['ratio']:.2f} "
                         f"({at['C2_over_U']['bootstrap_se']:.2f}) |")
    (out / "tables_study_a.md").write_text("\n".join(lines) + "\n")


def fig_dl(cells, ns, p, out):
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.8), sharex=True, constrained_layout=True)
    q = [p / (n - 1) for n in ns]
    for r, c in enumerate(("U", "C1")):
        for j, d in enumerate(DGPS):
            ax = axes[r, j]
            zero = []
            for m in ("S", "LW", "SPEC", "QIS", "ORC", "EW"):
                y = np.array([cells[f"{d}_n{n}"]["methods"][m][c]["dl_mean"] for n in ns])
                e = np.array([cells[f"{d}_n{n}"]["methods"][m][c]["dl_mcse"] for n in ns])
                if np.nanmax(np.abs(y)) < 1e-9:      # equals the oracle exactly (A1: ORC = I, EW = w*)
                    zero.append(m)
                    ax.plot([], [], color=COL[m], marker=MARK[m], ms=3.2, lw=1.1, label=m)
                    continue
                ax.errorbar(q, y, yerr=2 * e, color=COL[m], marker=MARK[m], ms=3.2, lw=1.1,
                            capsize=0, label=m, markeredgewidth=0.6)
            ax.set_yscale("log")
            if zero:
                ax.text(0.97, 0.05, ", ".join(zero) + ":\nDL = 0 (oracle)", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=6.5, color=MUTED)
            ax.grid(axis="y", color="#e6e5e0", lw=0.5)
            if r == 0:
                ax.set_title(TITLE[d], fontsize=7.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"Decision loss, {c}")
            if r == 1:
                ax.set_xlabel("q = p/(n−1)")
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_study_a_dl.{ext}", dpi=200)


def fig_r5(cells, ns, p, out):
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.4), sharey=True, constrained_layout=True)
    q = [p / (n - 1) for n in ns]
    for j, d in enumerate(DGPS):
        ax = axes[j]
        ax.axhline(1.0, color=INK, lw=0.8)
        for m in ("S", "SC", "LW", "SPEC", "QIS", "ORC"):
            y = np.array([cells[f"{d}_n{n}"]["r5"][m]["ratio_of_means"] for n in ns])
            e = np.array([cells[f"{d}_n{n}"]["r5"][m]["ratio_of_means_se"] for n in ns])
            ax.errorbar(q, y, yerr=2 * e, color=COL[m], marker=MARK[m], ms=3.2, lw=1.1, capsize=0,
                        label=m, markeredgewidth=0.6)
        ax.set_title(TITLE[d], fontsize=7.5, color=INK, loc="left")
        ax.set_xlabel("q = p/(n−1)")
        ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    axes[0].set_ylabel("Predicted / true variance")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_study_a_r5.{ext}", dpi=200)


def main(run_dir):
    run_dir = Path(run_dir)
    s = json.loads((run_dir / "summary.json").read_text())
    cells, p = s["cells"], s["manifest"]["p"]
    ns_all = sorted({int(k.split("_n")[1]) for k in cells})
    ns = [n for n in ns_all if n - 1 >= p]
    style()
    tables(cells, ns_all, run_dir)
    fig_dl(cells, ns, p, run_dir)
    fig_r5(cells, ns, p, run_dir)
    print("written to", run_dir)


if __name__ == "__main__":
    main(sys.argv[1])
