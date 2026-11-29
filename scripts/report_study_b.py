"""Tables and figures for a Study B run (outcomes.json, paths.npz, optional inference.json).

Usage: python scripts/report_study_b.py reports/runs/study_b/<id> [--inference inference.json]
Writes tables_study_b.md and figure_study_b_{vol,calibration}.{pdf,png}.
The primary inference tables follow the layout fixed before EF: per
contrast Delta with its approximate 95% interval, Holm p, tier, the signs of
the two robustness companions, the equivalence bound and the R6 check.
"""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COL = {"S": "#2a78d6", "LW": "#eb6834", "SPEC": "#1baf7a", "QIS": "#eda100", "EW": "#008300", "SC": "#6250d6"}
MARK = {"S": "o", "LW": "s", "SPEC": "^", "QIS": "D", "EW": "x", "SC": "P"}
INK, MUTED = "#1f1f1e", "#8a8984"
STRATS = ("S", "LW", "SPEC", "QIS")


def fmt(x, d=3):
    return "—" if x is None or x != x else f"{x:.{d}f}"


def sign(x):
    return "—" if x is None or x != x else ("+" if x > 0 else "−" if x < 0 else "0")


def ci(v, key):
    return f"{fmt(v[key])} [{fmt(v['ci_low'])}, {fmt(v['ci_high'])}]"


def inference_tables(inf):
    """Main-text tables of the two primary families (layout fixed before EF) plus short appendix lines."""
    se = inf["size_evidence"]
    r6 = inf.get("transfer_checks_r6", {})
    rng = lambda k: f"{100 * se[k][0]:.1f}–{100 * se[k][1]:.1f}%"   # noqa: E731
    lines = ["## Primary inference (EWC q = 4, Holm per family; amendments A4 and A6)", "",
             f"Joint-null family-wise error at the 5% level (size study v6, {se['length']}, resampled B1 development "
             f"pairs): variance family, tier 1, {rng('variance tier1 all')} under the rescaling null and "
             f"{rng('variance tier1 all exchange_null')} under the exchangeability null; R5 family, tier 1, "
             f"{rng('r5 tier1 all')}. Conditional on a crash in the sample the rates depend on how the null is built "
             f"({rng('variance tier1 crash_in')} and {rng('variance tier1 crash_in exchange_null')}). When crisis days "
             f"dominate the influence series EWC q = 4 cannot reject (|t| at most about 1.3 for one cluster), so a "
             f"significant result rests on ordinary days; the crisis share of each estimate is shown. "
             f"Delta's interval is {inf['delta_interval_note']}.",
             "", "### Family 1: log-variance difference Delta = log var(a) − log var(b), n = 252", "",
             "| contrast | Delta [95% CI] | Holm p | tier | sign Delta_abs | sign crisis+echo | crisis share | equivalence bound | R6 prediction (sign, gap [95% CI]) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, v in inf["family_variance"].items():
        chk = r6.get(k)
        gap = "" if chk is None or "gap" not in chk else \
            f", {chk['gap'][0]:+.3f} [{chk['gap'][1]:+.3f}, {chk['gap'][2]:+.3f}]"
        r6s = "—" if chk is None else f"{chk['predicted']:+.3f} ({'yes' if chk['same_sign'] else 'no'}{gap})"
        label = v["tiers"]["label"] + (" (T1 check)" if "note" in v else "")
        lines.append(f"| {k} | {ci(v, 'delta')} | {fmt(v['p_holm'])} | {label} | "
                     f"{sign(v['robust_abs_scale']['delta_abs'])} | {sign(v['crisis_echo_excluded']['delta'])} | "
                     f"{fmt(v.get('crisis_share_of_estimate'), 2)} | {fmt(v['equivalence_bound'])} | {r6s} |")
    lz = {k: v["lwz_counterpart"] for k, v in inf["family_variance"].items() if "lwz_counterpart" in v}
    if lz:
        lines += ["", "B2 reading rule (A6): each contrast with LW next to its scale-equivariant LWZ counterpart "
                  "(unadjusted, outside Holm):", "", "| primary | LWZ counterpart | Delta [95% CI] | p |", "|---|---|---|---|"]
        for k, v in lz.items():
            lines.append(f"| {k} | {v['contrast']} | {ci(v, 'delta')} | {fmt(v['p_ewc'])} |")
    lines += ["", "Robust contrast Delta_abs (log mean absolute deviation ratio, finite second moments suffice):", "",
              "| contrast | Delta_abs [95% CI] | p (unadjusted) | equivalence bound |", "|---|---|---|---|"]
    for k, v in inf["family_variance"].items():
        a = v["robust_abs_scale"]
        lines.append(f"| {k} | {ci(a, 'delta_abs')} | {fmt(a['p_ewc'])} | {fmt(a['equivalence_bound'])} |")
    lines += ["", "### Family 2 (R5): ell = log Σr² − log Σv̂ = 0, n = 252, U (> 0: risk under-predicted)", "",
              "| method | ell [95% CI] | Holm p | tier | sign crisis+echo | crisis share | equivalence bound | R6 prediction (gap [95% CI]) |",
              "|---|---|---|---|---|---|---|---|"]
    for k, v in inf["family_r5"].items():
        chk = r6.get(f"ell {k} U")
        r6s = "—" if chk is None else (f"Gaussian {chk['predicted_before_tails']:.2f} (gap {chk['gap'][0]:+.3f}); "
                                       f"t(5) {chk['predicted_t5']:.2f} (gap {chk['gap_t5'][0]:+.3f} "
                                       f"[{chk['gap_t5'][1]:+.3f}, {chk['gap_t5'][2]:+.3f}])")
        lines.append(f"| {k} | {ci(v, 'ell')} | {fmt(v['p_holm'])} | {v['tiers']['label']} | "
                     f"{sign(v['crisis_echo_excluded']['ell'])} | {fmt(v.get('crisis_share_of_estimate'), 2)} | "
                     f"{fmt(v['equivalence_bound'])} | {r6s} |")
    s = inf.get("r5_descriptive_S")
    if s:
        lines += ["", f"S (descriptive; ell_S = ell_SC + log kappa by construction): ell {ci(s, 'ell')}."]
    t = inf.get("tail_diagnostics", {})
    if t:
        infl = [v for k, v in t.items() if k.startswith("influence Delta ")]
        absi = [v for k, v in t.items() if k.startswith("influence Delta_abs")]
        ret = [v for k, v in t.items() if k.startswith("returns")]
        span = lambda xs, key: f"{min(x[key] for x in xs):.2f}–{max(x[key] for x in xs):.2f}"   # noqa: E731
        lines += ["", "### Appendix: tail diagnostics (A6 item 2)", "",
                  f"Hill index (top 2.5%): daily returns {span(ret, 'hill_2.5pct')}; influence series of Delta "
                  f"{span(infl, 'hill_2.5pct')}; of Delta_abs {span(absi, 'hill_2.5pct')}. Share of sum(u²) in the "
                  f"top 1% of days, Delta: {span(infl, 'top1pct_share_of_sum_sq')}."]
    bb = inf.get("bond_block_diagnostic")
    if bb:
        lines += ["", "### Bond-block diagnostic (B2, A6 item 8)", "",
                  f"{len(bb['low_vol_products'])} products with warm-up volatility below 2% a year.", "",
                  "| strategy | mean net weight in them | mean gross weight |", "|---|---|---|"]
        for k, v in bb["strategies"].items():
            lines.append(f"| {k} | {fmt(v['net_weight_low_vol_mean'])} | {fmt(v['gross_weight_low_vol_mean'])} |")
    lines += ["", f"Crisis windows {inf['crisis_windows']} plus {inf['crisis_echo_sessions']} sessions after each "
              f"({inf['days_excluded_crisis_echo']} days excluded in the companion)."]
    return lines


def tables(o, inf, out, title):
    windows = sorted(o, key=int)
    lines = [f"# {title}", "", "Annualised volatility of daily gross returns (EW for reference), by window and "
             "constraint. Calibration = realised variance / mean forecast variance; ell = log second-moment "
             "ratio (> 0: risk underpredicted). Turnover = mean one-way monthly turnover.", ""]
    for c in ("U", "C1", "C2"):
        lines += [f"## Constraint {c}", "", "| n | metric | S | LW | SPEC | QIS | SC | EW |", "|---|---|---|---|---|---|---|---|"]
        for n in windows:
            for metric, d in (("ann_vol", 4), ("calibration_ratio", 3), ("ell", 3), ("turnover_one_way_monthly", 3),
                              ("enh", 1), ("max_drawdown_5bp", 3)):
                row = []
                for s in STRATS + ("SC", "EW"):
                    key = "EW" if s == "EW" else f"{s}-{c}"
                    if s == "SC" and c != "U":
                        row.append("—")
                        continue
                    v = o[n].get(key, {}).get(metric)
                    row.append(fmt(v, d))
                lines.append(f"| {n} | {metric} | " + " | ".join(row) + " |")
        lines.append("")
    lines += ["## EW common-target forecasts (QLIKE, ell)", "", "| n | S | LW | SPEC | QIS |", "|---|---|---|---|---|"]
    for n in windows:
        lines.append(f"| {n} | " + " | ".join(
            f"{fmt(o[n].get('EWforecast-' + s, {}).get('qlike'), 4)} / {fmt(o[n].get('EWforecast-' + s, {}).get('ell'), 3)}"
            for s in STRATS) + " |")
    if inf:
        lines = lines[:2] + inference_tables(inf) + [""] + lines[2:]
    (out / "tables_study_b.md").write_text("\n".join(lines) + "\n")


def figures(o, paths, out, man):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    dates = paths["hold_dates"].astype("datetime64[D]")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True, sharey=True)
    for ax, c in zip(axes, ("U", "C1")):
        for s in STRATS + ("EW",):
            key = "EW" if s == "EW" else f"{s}-{c}"
            g = paths.get(f"252|{key}|gross")
            if g is None:
                continue
            roll = np.sqrt(252 * np.convolve(g ** 2, np.ones(252) / 252, mode="valid"))
            ax.plot(dates[251:], roll, color=COL[s], lw=0.9, label=s)
        ax.set_title(f"Rolling 1-year volatility, n = 252, {c}", fontsize=8, loc="left", color=INK)
        ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    axes[0].set_ylabel("annualised volatility")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_study_b_vol.{ext}", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 2.6), constrained_layout=True)
    windows = sorted(o, key=int)
    x = np.arange(len(windows))
    for i, s in enumerate(("S", "SC", "LW", "SPEC", "QIS")):
        y = [o[n].get(f"{s}-U", {}).get("ell", np.nan) for n in windows]
        ax.plot(x + (i - 2) * 0.06, y, marker=MARK[s], color=COL[s], lw=1, ms=4, label=s)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [f"n = {n}" for n in windows])
    ax.set_ylabel("ℓ = log(Σr²) − log(Σv̂)")
    ax.set_title("Risk-forecast calibration under U (ℓ > 0: risk under-predicted)", fontsize=8, loc="left", color=INK)
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    ax.legend(frameon=False, ncol=5, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_study_b_calibration.{ext}", dpi=200)


def main(run_dir, inference_name="inference.json"):
    run_dir = Path(run_dir)
    data = json.loads((run_dir / "outcomes.json").read_text())
    man, o = data["manifest"], data["outcomes"]
    paths = dict(np.load(ROOT / man["paths_npz"] / "paths.npz"))
    inf_path = run_dir / inference_name
    inf = json.loads(inf_path.read_text()) if inf_path.exists() else None
    tables(o, inf, run_dir, f"Study {man['panel']} ({man['period']}), {man['first_holding_day']} to {man['last_holding_day']}")
    figures(o, paths, run_dir, man)
    print("written to", run_dir)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--inference", default="inference.json")
    a = ap.parse_args()
    main(a.run_dir, a.inference)
