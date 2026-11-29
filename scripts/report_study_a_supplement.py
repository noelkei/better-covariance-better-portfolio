"""Tables and figures for a supplementary Study A run (from summary.json only,
plus read-only reference values from the frozen Study A run and the B1
development outcomes).

Usage: python scripts/report_study_a_supplement.py reports/runs/study_a_supplement/<id>
Writes tables_study_a_supplement.md and figure_supp_{rotation,a6,p200}.{pdf,png}.
Uncertainty: MCSE = sd/sqrt(R) over replications; paired MCSE for differences;
bootstrap SE (1,000 resamples of replications) for ratios and ell; bars +-2 SE.
"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COL = {"S": "#2a78d6", "LW": "#eb6834", "SPEC": "#1baf7a", "QIS": "#eda100", "ORC": "#e87ba4",
       "EW": "#008300", "SC": "#6250d6"}
MARK = {"S": "o", "LW": "s", "SPEC": "^", "QIS": "D", "ORC": "v", "EW": "x", "SC": "P"}
INK, MUTED = "#1f1f1e", "#8a8984"
METHODS = ("S", "LW", "SPEC", "QIS", "ORC", "EW")
ROT = ("A3", "A3R", "A3H", "A5", "A5R", "A5H")
TITLE = {"A3": "A3 factor", "A3R": "A3R rotated (Q1=1)", "A3H": "A3H rotated (Haar)",
         "A5": "A5 49 ind.", "A5R": "A5R rotated (Q1=1)", "A5H": "A5H rotated (Haar)",
         "A6": "A6 GARCH", "A6-0": "A6-0 iid control", "A3p200": "A3, p=200"}
B1_DEV = ROOT / "reports/runs/study_b/2026-11-14-b1-dev/outcomes.json"
HEADER = ("> **Supplementary, added after SF (tag `sf-2026-11-14`) following a review.** Descriptive: not part of the frozen Study A run, not covered by the "
          "protocol 1.0 gates. Stream {stream}, {reps} paired replications per cell.")


def style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK})


def f(v, se=None, d=3):
    if v is None or v != v:
        return "—"
    return f"{v:.{d}f}" if se is None else f"{v:.{d}f} ({se:.{max(d, 4) if se < 0.001 else d}f})"


def dl_cell(cell, m, c):
    v = cell["methods"][m][c]
    return "—" if v["defined"] == 0 else f(v["dl_mean"], v["dl_mcse"])


def ns_of(cells, design):
    return sorted(int(k.split("_n")[1]) for k in cells if k.split("_n")[0] == design)


def dl_tables(cells, designs, lines, constraints=("U", "C1", "C2"), frozen=None):
    for c in constraints:
        lines += [f"### Decision loss, constraint {c}", "",
                  "| design | n | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
        for d in designs:
            for n in ns_of(cells, d):
                lines.append(f"| {d} | {n} | " + " | ".join(dl_cell(cells[f"{d}_n{n}"], m, c) for m in METHODS) + " |")
                if frozen and d in ("A3", "A5") and f"{d}_n{n}" in frozen:
                    lines.append(f"| {d} frozen (stream 33) | {n} | "
                                 + " | ".join(dl_cell(frozen[f"{d}_n{n}"], m, c) for m in METHODS) + " |")
        lines.append("")


def r5_table(cells, designs, lines):
    lines += ["| design | n | S | SC | LW | SPEC | QIS | ORC |", "|---|---|---|---|---|---|---|---|"]
    for d in designs:
        for n in ns_of(cells, d):
            r = cells[f"{d}_n{n}"]["r5"]
            lines.append(f"| {d} | {n} | " + " | ".join(
                f(r[m]["ratio_of_means"], r[m]["ratio_of_means_se"]) for m in ("S", "SC", "LW", "SPEC", "QIS", "ORC")) + " |")
    lines.append("")


def tables(s, frozen, b1, out):
    cells, man = s["cells"], s["manifest"]
    lines = ["# Study A supplement: rotation, dynamic volatility, p = 200", "",
             HEADER.format(stream=man["stream"], reps=man["reps_per_cell"]), "",
             f"Run `{man['run_id']}`, git head at start `{man['git_head_at_start'][:12]}` "
             f"({len(man['git_dirty_at_start'])} dirty paths at start, listed in summary.json), "
             f"{man['seconds']:.0f} s on {man['workers']} workers. Rotation seed {man['seeds']['rotation_seed']}; "
             f"A6 alpha={man['a6']['alpha']}, beta={man['a6']['beta']}, omega={man['a6']['omega']:.2f}, "
             f"burn-in {man['a6']['burn_in']}, horizon {man['a6']['horizon']} days.", "",
             "DL = w'Σw / w*'Σw* − 1 against the matched-constraint oracle of the evaluated population; "
             "MCSE in parentheses; '—' = not defined (S when n−1 < p; ORC is not run in a p > n cell, as in Study A).", ""]

    # ---------------- 1. rotation
    lines += ["## 1. Rotation", "",
              "A3R/A5R: Σ → QΣQ' with Q Haar on the orthogonal complement of 1 (Q1 = 1), so the U problem is "
              "unchanged up to coordinates; A3H/A5H: Q unrestricted Haar on O(p), which also turns the budget "
              "vector into Q'1 and therefore changes the GMV problem for every estimator. Rotated draws are the "
              "base draws times Q' (paired). 'frozen' rows: the frozen Study A scientific run (stream 33), "
              "reference only.", ""]
    lines += ["### Numerical equivariance check (A3R/A5R vs base, max over replications)", "",
              "| design | n | " + " | ".join(f"{m} max|ΔDL_U|" for m in ("S", "LW", "QIS", "ORC", "SPEC")) + " |",
              "|---|---|---|---|---|---|---|"]
    for d in ("A3R", "A5R"):
        for n in ns_of(cells, d):
            e = cells[f"{d}_n{n}"]["supplement"]["equivariance_vs_" + d[:2]]
            lines.append(f"| {d} | {n} | " + " | ".join(f"{e[m]['max_abs_dl_diff_U']:.1e}"
                                                    for m in ("S", "LW", "QIS", "ORC", "SPEC")) + " |")
    lines.append("")
    dl_tables(cells, ROT, lines, frozen=frozen)
    lines += ["### Paired SPEC − LW decision-loss difference (paired MCSE)", "",
              "| design | n | U | C1 | QIS − LW, U | QIS − LW, C1 |", "|---|---|---|---|---|---|"]
    for d in ROT:
        for n in ns_of(cells, d):
            p = cells[f"{d}_n{n}"]["paired_vs_LW"]
            lines.append(f"| {d} | {n} | {f(p['SPEC']['U']['mean'], p['SPEC']['U']['mcse'])} | "
                         f"{f(p['SPEC']['C1']['mean'], p['SPEC']['C1']['mcse'])} | "
                         f"{f(p['QIS']['U']['mean'], p['QIS']['U']['mcse'])} | "
                         f"{f(p['QIS']['C1']['mean'], p['QIS']['C1']['mcse'])} |")
    lines += ["", "### R2: rank agreement between matrix loss and DL", "",
              "Per-replication Kendall τ (mean, MCSE) over S, LW, SPEC, QIS; 'no SPEC' = over S, LW, QIS; "
              "'MVL' = Engle–Ledoit–Wolf MV loss instead of Frobenius. Disagreement = share of replications "
              "in which Frobenius and DL order the pair differently (U).", "",
              "| design | n | τ U | τ C1 | τ U no SPEC | τ_MVL U | "
              "S-LW | S-SPEC | S-QIS | LW-SPEC | LW-QIS | SPEC-QIS |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pairs = ("S-LW", "S-SPEC", "S-QIS", "LW-SPEC", "LW-QIS", "SPEC-QIS")
    for d in ROT + ("A3p200",):
        for n in ns_of(cells, d):
            c = cells[f"{d}_n{n}"]
            ra, sp = c["rank_agreement"], c["supplement"]
            dis = sp["disagreement_frob_dl"]["U"]
            lines.append(f"| {d} | {n} | {f(ra['U']['kendall_tau_mean'], ra['U']['mcse'], 2)} | "
                         f"{f(ra['C1']['kendall_tau_mean'], ra['C1']['mcse'], 2)} | "
                         f"{f(sp['tau_frob_dl_without_SPEC']['U']['kendall_tau_mean'], sp['tau_frob_dl_without_SPEC']['U']['mcse'], 2)} | "
                         f"{f(sp['tau_mvl_dl']['U']['kendall_tau_mean'], sp['tau_mvl_dl']['U']['mcse'], 2)} | "
                         + " | ".join(f(dis[p], d=2) for p in pairs) + " |")
            if frozen and d in ("A3", "A5") and f"{d}_n{n}" in frozen:
                fr = frozen[f"{d}_n{n}"]["rank_agreement"]
                lines.append(f"| {d} frozen | {n} | {f(fr['U']['kendall_tau_mean'], fr['U']['mcse'], 2)} | "
                             f"{f(fr['C1']['kendall_tau_mean'], fr['C1']['mcse'], 2)} | | | | | | | | |")
    lines += ["", "### R5 under rotation: predicted / true variance of the chosen portfolio (U), ratio of means (bootstrap SE)", ""]
    r5_table(cells, ROT, lines)

    # ---------------- 2. A6
    lines += ["## 2. Dynamic volatility bridge A6", "",
              "A6: z_t ~ N(0, Σ_A3) iid, r_t = √h_t z_t, h_t = ω + α e²_{t−1} h_{t−1} + β h_{t−1} with "
              "e_t = z_t'w_m/sd(z_t'w_m), w_m = equal weights, ω = 1 − α − β (E h = 1, E rr' = Σ). "
              "A6-0 is the iid control on the same z draws (h ≡ 1). Training window: n rows after the burn-in; "
              "evaluation on the next 21 rows with fixed weights (no drift). Since a common scalar scale leaves "
              "the GMV oracle unchanged, DL against the conditional covariance h_{n+1}Σ equals DL against Σ.", ""]
    lines += ["| design | n | mean h_{n+1} (MCSE) | mean h over training rows |", "|---|---|---|---|"]
    for d in ("A6", "A6-0"):
        for n in ns_of(cells, d):
            sp = cells[f"{d}_n{n}"]["supplement"]
            lines.append(f"| {d} | {n} | {f(sp['h_next_mean'], sp['h_next_mcse'])} | {f(sp['h_train_mean'])} |")
    lines.append("")
    dl_tables(cells, ("A6", "A6-0"), lines, constraints=("U", "C1"))
    lines += ["### R5, Study A measure: predicted / true unconditional variance (U), ratio of means (bootstrap SE)", ""]
    r5_table(cells, ("A6", "A6-0"), lines)
    for c in ("U", "C1"):
        ms = ("S", "SC", "LW", "SPEC", "QIS", "ORC") if c == "U" else ("S", "LW", "SPEC", "QIS", "ORC")
        lines += [f"### R5, Study B analogue under {c}: ell = log(Σ realised 21-day variance / Σ forecast) "
                  "over replications (bootstrap SE); per-replication sd of log(realised/forecast) in brackets", "",
                  "| design | n | " + " | ".join(ms) + " |", "|---|---|" + "---|" * len(ms)]
        for d in ("A6", "A6-0"):
            for n in ns_of(cells, d):
                e = cells[f"{d}_n{n}"]["supplement"]["ell_B"][c]
                lines.append(f"| {d} | {n} | " + " | ".join(
                    f"{f(e[m]['ell'], e[m]['bootstrap_se'])} [{e[m]['per_rep_log_sd']:.2f}]" for m in ms) + " |")
        lines.append("")
    lines += ["### Predicted / conditional expected 21-day variance (U), ratio of means (bootstrap SE)", "",
              "| design | n | S | SC | LW | SPEC | QIS | ORC |", "|---|---|---|---|---|---|---|---|"]
    for d in ("A6", "A6-0"):
        for n in ns_of(cells, d):
            e = cells[f"{d}_n{n}"]["supplement"]["pred_over_conditional"]["U"]
            lines.append(f"| {d} | {n} | " + " | ".join(f(e[m]["ratio_of_means"], e[m]["bootstrap_se"])
                                                    for m in ("S", "SC", "LW", "SPEC", "QIS", "ORC")) + " |")
    lines += ["", "### EW-portfolio forecast ell (each estimator forecasts the same EW portfolio)", "",
              "| design | n | S | LW | SPEC | QIS | truth (h̄·w'Σw) |", "|---|---|---|---|---|---|---|"]
    for d in ("A6", "A6-0"):
        for n in ns_of(cells, d):
            e = cells[f"{d}_n{n}"]["supplement"]["ell_EWforecast"]
            lines.append(f"| {d} | {n} | " + " | ".join(f(e[m]["ell"], e[m]["bootstrap_se"])
                                                    for m in ("S", "LW", "SPEC", "QIS", "truth")) + " |")
    if b1:
        lines += ["", "Reference, B1 **development** period (1971–1989, run `2026-11-14-b1-dev`, n = 252), ell: "
                  + ", ".join(f"{k} {b1[k]['ell']:.2f}" for k in ("S-U", "SC-U", "LW-U", "SPEC-U", "QIS-U",
                                                                   "S-C1", "LW-C1", "SPEC-C1", "QIS-C1")
                              if k in b1 and "ell" in b1[k])
                  + "; EW forecasts " + ", ".join(f"{k.split('-')[1]} {b1[k]['ell']:.2f}" for k in b1
                                                   if k.startswith("EWforecast") and "ell" in b1[k]) + "."]
    lines.append("")

    # ---------------- 3. p = 200
    lines += ["## 3. Dimension bridge: A3 at p = 200", "",
              "make_population('A3', 200), Gaussian; n = 126 has n − 1 < p, so S (and SC) are not defined and the "
              "cell runs LW, SPEC, QIS and EW only (Study A p > n rule).", ""]
    dl_tables(cells, ("A3p200",), lines)
    lines += ["### R5 at p = 200: predicted / true (U), ratio of means (bootstrap SE)", ""]
    r5_table(cells, ("A3p200",), lines)
    (out / "tables_study_a_supplement.md").write_text("\n".join(lines) + "\n")


def _dl_panel(ax, cells, d, c, p, ylabel=False):
    ns = ns_of(cells, d)
    for m in METHODS:
        y = np.array([cells[f"{d}_n{n}"]["methods"][m][c]["dl_mean"] for n in ns])
        e = np.array([cells[f"{d}_n{n}"]["methods"][m][c]["dl_mcse"] for n in ns])
        x = np.array([p / (n - 1) for n in ns])
        ok = np.isfinite(y)
        ax.errorbar(x[ok], y[ok], yerr=2 * e[ok], color=COL[m], marker=MARK[m], ms=3.2, lw=1.1,
                    capsize=0, label=m, markeredgewidth=0.6)
    ax.set_yscale("log")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    if ylabel:
        ax.set_ylabel(f"Decision loss, {c}")


def fig_rotation(cells, p, out):
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.8), sharex=True, sharey="row", constrained_layout=True)
    for r, c in enumerate(("U", "C1")):
        for j, d in enumerate(ROT):
            _dl_panel(axes[r, j], cells, d, c, p, ylabel=(j == 0))
            if r == 0:
                axes[r, j].set_title(TITLE[d], fontsize=6.5, color=INK, loc="left")
            else:
                axes[r, j].set_xlabel("q = p/(n−1)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False)
    fig.suptitle("Supplementary (post-SF): rotation", fontsize=8, color=MUTED, x=0.01, ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_supp_rotation.{ext}", dpi=200)
    plt.close(fig)


def fig_a6(cells, p, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    for j, (c, title) in enumerate((("U", "ell, U"), ("C1", "ell, C1"))):
        ax = axes[j]
        ax.axhline(0.0, color=INK, lw=0.8)
        ms = ("S", "SC", "LW", "SPEC", "QIS", "ORC") if c == "U" else ("S", "LW", "SPEC", "QIS", "ORC")
        for d, ls in (("A6", "-"), ("A6-0", ":")):
            ns = ns_of(cells, d)
            x = [p / (n - 1) for n in ns]
            for m in ms:
                e = [cells[f"{d}_n{n}"]["supplement"]["ell_B"][c][m] for n in ns]
                ax.errorbar(x, [v["ell"] for v in e], yerr=[2 * v["bootstrap_se"] for v in e], color=COL[m],
                            marker=MARK[m], ms=3, lw=1.0, ls=ls, capsize=0, markeredgewidth=0.6,
                            label=m if d == "A6" else None)
        ax.set_title(f"{title}: log(realised / forecast)", fontsize=7.5, color=INK, loc="left")
        ax.set_xlabel("q = p/(n−1)")
        ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    ax = axes[2]
    ax.axhline(0.0, color=INK, lw=0.8)
    for d, ls in (("A6", "-"), ("A6-0", ":")):
        ns = ns_of(cells, d)
        x = [p / (n - 1) for n in ns]
        for m in ("S", "LW", "SPEC", "QIS"):            # SC = S + log kappa: same sd as S
            y = [cells[f"{d}_n{n}"]["supplement"]["ell_B"]["U"][m]["per_rep_log_sd"] for n in ns]
            ax.plot(x, y, color=COL[m], marker=MARK[m], ms=3, lw=1.0, ls=ls)
    ax.set_title("sd of monthly log ratio, U (SC = S)", fontsize=7.5, color=INK, loc="left")
    ax.set_xlabel("q = p/(n−1)")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False,
               title="solid: A6 GARCH; dotted: A6-0 iid control (same z)", title_fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_supp_a6.{ext}", dpi=200)
    plt.close(fig)


def fig_p200(cells, out):
    p = 200
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    for j, c in enumerate(("U", "C1")):
        _dl_panel(axes[j], cells, "A3p200", c, p, ylabel=True)
        axes[j].set_title(f"A3, p = 200, {c}", fontsize=7.5, color=INK, loc="left")
        axes[j].set_xlabel("q = p/(n−1)")
    ax = axes[2]
    ax.axhline(1.0, color=INK, lw=0.8)
    ns = ns_of(cells, "A3p200")
    for m in ("S", "SC", "LW", "SPEC", "QIS", "ORC"):
        y = np.array([cells[f"A3p200_n{n}"]["r5"][m]["ratio_of_means"] for n in ns])
        e = np.array([cells[f"A3p200_n{n}"]["r5"][m]["ratio_of_means_se"] for n in ns])
        x = np.array([p / (n - 1) for n in ns])
        ok = np.isfinite(y)
        ax.errorbar(x[ok], y[ok], yerr=2 * e[ok], color=COL[m], marker=MARK[m], ms=3.2, lw=1.1, capsize=0,
                    markeredgewidth=0.6, label=m)
    ax.set_yscale("log")
    ax.set_title("R5: predicted / true, U", fontsize=7.5, color=INK, loc="left")
    ax.set_xlabel("q = p/(n−1)")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    h, l = axes[2].get_legend_handles_labels()
    h0, l0 = axes[0].get_legend_handles_labels()
    if "EW" in l0:
        h, l = h + [h0[l0.index("EW")]], l + ["EW"]
    fig.legend(h, l, loc="outside lower center", ncol=7, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_supp_p200.{ext}", dpi=200)
    plt.close(fig)


def main(run_dir):
    run_dir = Path(run_dir)
    s = json.loads((run_dir / "summary.json").read_text())
    frozen_path = ROOT / s["manifest"]["frozen_reference_run"]
    frozen = json.loads(frozen_path.read_text())["cells"] if frozen_path.exists() else None
    b1 = json.loads(B1_DEV.read_text())["outcomes"].get("252") if B1_DEV.exists() else None
    style()
    tables(s, frozen, b1, run_dir)
    fig_rotation(s["cells"], s["manifest"]["p"], run_dir)
    fig_a6(s["cells"], s["manifest"]["p"], run_dir)
    fig_p200(s["cells"], run_dir)
    print("written to", run_dir)


if __name__ == "__main__":
    main(sys.argv[1])
