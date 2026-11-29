"""Generate LaTeX macros and tables for the report from the frozen run artifacts.

Reads only (plus data-provenance records for the Study B design):
  reports/runs/study_t/2026-11-14-scientific/results.json
  reports/runs/study_a/2026-11-14-scientific/summary.json
  reports/runs/study_a_supplement/2026-11-14-supplement/summary.json   (supplementary, post-SF)
  reports/runs/study_a_supplement/2026-11-14-a5t/summary.json          (supplementary, post-SF)
  reports/runs/study_a_supplement/2026-11-14-selection-regret/summary.json
  reports/runs/size_study/size_study_b{,_v3_ewc,_v6_tiers,_v6x_exchange}.json
  reports/runs/study_b/2026-11-14-b1-dev2/inference_a6_r07.json      (B1 development period only)
and writes reports/paper/generated/*.tex. Standard library only; no study
quantity is recomputed except simple arithmetic on reported summaries
(ratios, ranges, z-scores) and the closed-form constants kappa(n, p) and
(n-2)/(n-p-1) - 1 defined in the protocol. Every number that appears in the
report text is emitted here as a macro so that it can be traced to its source.

Usage (from the repository root or from reports/paper):
    python3 reports/paper/scripts/make_generated.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
T_PATH = ROOT / "reports/runs/study_t/2026-11-14-scientific/results.json"
A_PATH = ROOT / "reports/runs/study_a/2026-11-14-scientific/summary.json"
FR_PATH = ROOT / "reports/provenance/data/french_49_daily_2026-11-13.json"
B2_PATH = ROOT / "reports/provenance/data/b2_universe_2026-11-13.json"
B2V3_PATH = ROOT / "reports/provenance/data/b2_universe_2026-11-14_v3.json"
B2PANEL_PATH = ROOT / "reports/provenance/data/b2_panel_2026-11-14_v3.json"
BOND_PATH = ROOT / "reports/provenance/data/b2_bond_block_warmup_2026-11-14.json"
SUPP_PATH = ROOT / "reports/runs/study_a_supplement/2026-11-14-supplement/summary.json"
A5T_PATH = ROOT / "reports/runs/study_a_supplement/2026-11-14-a5t/summary.json"
REG_PATH = ROOT / "reports/runs/study_a_supplement/2026-11-14-selection-regret/summary.json"
SIZE_DIR = ROOT / "reports/runs/size_study"
EDA_PATH = ROOT / "reports/runs/eda/2026-11-14-dev-b2v3/results.json"
DEV_PATH = ROOT / "reports/runs/study_b/2026-11-14-b1-dev2/inference_a6_r07.json"
H_PATHS = {k: ROOT / f"reports/runs/study_h/2026-11-14-{k.lower()}" for k in ("H40", "H42", "H32")}
SCALE_PATH = ROOT / "reports/runs/study_a_scale/2026-11-14-scale/summary.json"
EVAL_DIR = ROOT / "reports/runs/study_b"
OUT = PAPER / "generated"

DGPS = ["A1", "A2", "A3", "A4", "A5"]
DGP_LABEL = {"A1": "A1 identity", "A2": "A2 spiked", "A3": "A3 factor",
             "A4": "A4 factor $t_5$", "A5": "A5 49 ind."}
N_ALL = [40, 63, 126, 252, 504]
N_MAIN = [63, 126, 252, 504]
EST4 = ["S", "LW", "SPEC", "QIS"]
DL_METHODS = ["S", "LW", "SPEC", "QIS", "ORC", "EW"]
R5_METHODS = ["S", "SC", "LW", "SPEC", "QIS", "ORC"]


def isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def f(x, d=3) -> str:
    """Fixed decimals, '---' for undefined, no negative zero."""
    if isnan(x):
        return "---"
    s = f"{x:.{d}f}"
    if float(s) == 0.0:
        s = f"{0.0:.{d}f}"
    return s.replace("-", "$-$")


def fe(x, d=3, dm=None) -> str:
    """Value with MCSE in parentheses (MCSE with dm decimals, default d)."""
    return f(x[0], d) if isnan(x[1]) else f"{f(x[0], d)} ({f(x[1], d if dm is None else dm)})"


def fm(x) -> str:
    """Value (3 decimals) with MCSE to 4 decimals."""
    return fe(x, 3, 4)


def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}"


def kappa(n: int, p: int) -> float:
    return n * (n - 2) / ((n - p) * (n - p - 1))


class Macros:
    def __init__(self):
        self.lines: list[str] = []
        self.log: list[tuple[str, str, str]] = []

    def add(self, name: str, value: str, source: str):
        assert name.isalpha(), name
        self.lines.append(f"\\newcommand{{\\{name}}}{{{value}}}  % {source}")
        self.log.append((name, value, source))


def write(name: str, text: str):
    (OUT / name).write_text(text)


def table(colspec: str, header: list[str], rows: list[list[str]], midrules=(), extra_header=None) -> str:
    out = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    if extra_header:
        out += extra_header
    out.append(" & ".join(header) + r" \\")
    out.append("\\midrule")
    for i, r in enumerate(rows):
        if i in midrules:
            out.append("\\midrule")
        out.append(" & ".join(r) + r" \\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    T = json.loads(T_PATH.read_text())
    A = json.loads(A_PATH.read_text())
    M = Macros()
    tm, am = T["manifest"], A["manifest"]
    cells = A["cells"]
    p = am["p"]

    # ------------------------------------------------------------------ manifests
    src_t, src_a = "study_t results.json manifest", "study_a summary.json manifest"
    M.add("TRunId", tm["run_id"], src_t)
    M.add("TReps", f"{tm['reps_per_cell']:,}".replace(",", "{,}"), src_t)
    M.add("TStream", str(tm["stream"]), src_t)
    M.add("TNChecks", str(tm["n_checks"]), src_t)
    M.add("TNFailed", str(tm["n_failed"]), src_t)
    M.add("TSeconds", f"{tm['seconds']:.0f}", src_t)
    M.add("TGitHead", tm["git_head"][:7], src_t)
    M.add("TGitDirty", "yes" if tm["git_dirty"] else "no", src_t)
    M.add("TProtocolSha", tm["protocol_sha256"][:12], src_t)
    M.add("TCodeFiles", str(len(tm["code_sha256"])), src_t)
    M.add("TPython", tm["python"], src_t)
    M.add("TNumpy", tm["numpy"], src_t)
    M.add("TStarted", tm["started_utc"][:16].replace("T", " "), src_t)
    M.add("ARunId", am["run_id"], src_a)
    M.add("AReps", f"{am['reps_per_cell']:,}".replace(",", "{,}"), src_a)
    M.add("AStream", str(am["stream"]), src_a)
    M.add("ASeconds", f"{am['seconds']:.0f}", src_a)
    M.add("AWorkers", str(am["workers"]), src_a)
    M.add("AGitHead", am["git_head"][:7], src_a)
    M.add("AGitDirty", "yes" if am["git_dirty"] else "no", src_a)
    M.add("AProtocolSha", am["protocol_sha256"][:12], src_a)
    M.add("AFrenchSha", am["french_archive_sha256"][:12], src_a)
    M.add("ACodeFiles", str(len(am["code_sha256"])), src_a)
    M.add("APython", am["python"], src_a)
    M.add("ANumpy", am["numpy"], src_a)
    M.add("ANCells", str(len(cells)), src_a)
    M.add("AStarted", am["started_utc"][:16].replace("T", " "), src_a)
    M.add("AMcseShare", f"{100 / math.sqrt(am['reps_per_cell']):.1f}", "100/sqrt(reps): MCSE of a mean as % of its SD")
    M.add("PDim", str(p), src_a)
    fails = sum(mm[c]["failures"] for v in cells.values() for mm in v["methods"].values() for c in ("U", "C1", "C2"))
    M.add("AFailures", str(fails), "sum of failures over all cells, methods, constraints")

    # ------------------------------------------------------------------ kappa
    for n, nm in zip(N_MAIN, ["SixtyThree", "OneTwentySix", "TwoFiftyTwo", "FiveOhFour"]):
        M.add(f"Kappa{nm}", f"{kappa(n, p):.3f}" if kappa(n, p) < 10 else f"{kappa(n, p):.2f}", "kappa(n,p)=n(n-2)/((n-p)(n-p-1)), protocol")
    M.add("KappaBTwoTwoFiftyTwo", f"{kappa(252, 200):.2f}", "kappa(252,200), protocol formula")
    M.add("BTwoInflation", f"{(252 - 2) / (252 - 200 - 1):.1f}", "(n-2)/(n-p-1) at n=252, p=200 (T1 formula)")
    M.add("KappaBTwoFiveOhFour", f"{kappa(504, 200):.3f}", "kappa(504,200), protocol formula")

    # ------------------------------------------------------------------ Study T
    r = T["results"]
    t13 = r["T1_T3"]
    M.add("TNChecksTOneThree", str(3 * len(t13)), "T1-T3 checks: 3 per (DGP, n) cell")
    M.add("TNChecksTFive", str(len(r["T5"])), "T5 cells")
    zs = [abs(t13[k][q]["z"]) for k in t13 for q in ("T1", "T2")]
    M.add("TMaxAbsZ", f"{max(zs):.2f}", "max |z| over T1, T2 cells")
    t3 = [(t13[k]["T3"]["relative_frobenius_error"] - t13[k]["T3"]["bootstrap_noise_mean"]) / t13[k]["T3"]["bootstrap_noise_sd"] for k in t13]
    M.add("TThreeMaxSd", f"{max(t3):.2f}", "max (T3 error - noise mean)/noise SD")
    M.add("TThreeMinErr", f(min(t13[k]["T3"]["relative_frobenius_error"] for k in t13)), "T3 rel. Frobenius error, min")
    M.add("TThreeMaxErr", f(max(t13[k]["T3"]["relative_frobenius_error"] for k in t13)), "T3 rel. Frobenius error, max")
    t5 = r["T5"]
    M.add("TFiveDraws", str(t5["A3_n63"]["draws"]), "T5 draws per cell")
    mx = max(v["max_abs_weight_diff"] for v in t5.values())
    mant, ex = f"{mx:.1e}".split("e")
    M.add("TFiveMaxDiff", f"{mant}\\times 10^{{{int(ex)}}}", "T5 max abs weight diff")
    M.add("TFiveActiveSixtyThree", f"{t5['A3_n63']['mean_active_bounds']:.1f}", "T5 mean active bounds, A3 n=63")
    M.add("TFiveActiveTwoFiftyTwo", f"{t5['A3_n252']['mean_active_bounds']:.1f}", "T5 mean active bounds, A3 n=252")
    M.add("TPopVarAOne", f"{tm['population_gmv_variance']['A1']:.4f}", src_t)
    M.add("TPopVarAThree", f"{tm['population_gmv_variance']['A3']:.4f}", src_t)

    t4 = r["T4"]
    exc = {n: t4[f"A4_n{n}"]["mc_realised_over_oracle"] / t4[f"A4_n{n}"]["gaussian_finite_T1"] - 1 for n in [55, 63, 126, 252, 504]}
    M.add("TFourExcessMin", f"{100 * min(exc.values()):.0f}", "T4: MC t5 realised / Gaussian exact T1 - 1, min (%)")
    M.add("TFourExcessMax", f"{100 * max(exc.values()):.0f}", "T4: same, max (%)")
    gap = {n: t4[f"A4_n{n}"]["elkaroui_t5_realised"] / t4[f"A4_n{n}"]["mc_realised_over_oracle"] - 1 for n in [55, 63, 126, 252, 504]}
    gapin = {n: t4[f"A4_n{n}"]["elkaroui_t5_insample"] / t4[f"A4_n{n}"]["mc_insample_over_oracle"] - 1 for n in [55, 63, 126, 252, 504]}
    M.add("TFourGapLargeMax", pct(max(abs(gap[n]) for n in (126, 252, 504))), "T4: max |EK/MC-1| realised, n>=126 (%)")
    M.add("TFourGapFiftyFive", pct(-gap[55]), "T4: EK below MC realised at n=55 (%)")
    M.add("TFourGapSixtyThree", pct(-gap[63]), "T4: EK below MC realised at n=63 (%)")
    M.add("TFourGapInLargeMax", pct(max(abs(gapin[n]) for n in (126, 252, 504))), "T4: max |EK/MC-1| in-sample, n>=126 (%)")
    M.add("TFourInMCOneTwentySix", f(t4["A4_n126"]["mc_insample_over_oracle"]), "T4 MC t5 in-sample, n=126")
    M.add("TFourInGaussOneTwentySix", f(t4["A4_n126"]["gaussian_finite_T2"]), "T2 exact, n=126")

    rows = []
    for n in [55, 63, 126, 252, 504]:
        a1, a3 = t13[f"A1_n{n}"], t13[f"A3_n{n}"]
        z = lambda c, q: f"{f(c[q]['mc_mean'])} ({f(c[q]['z'], 2)})"
        t3c = lambda c: f"{f(c['T3']['relative_frobenius_error'])}/{f(c['T3']['limit'])}"
        rows.append([str(n), f(a1["T1"]["theory"]), z(a1, "T1"), z(a3, "T1"),
                     f(a1["T2"]["theory"]), z(a1, "T2"), z(a3, "T2"), t3c(a1), t3c(a3)])
    write("tab_t13.tex", table(
        "r r r r r r r r r",
        ["$n$", "theory", "A1 (z)", "A3 (z)", "theory", "A1 (z)", "A3 (z)", "A1", "A3"], rows,
        extra_header=["& \\multicolumn{3}{c}{T1: $\\mathrm{E}[\\hat w'\\Sigma\\hat w]/\\sigma^2$} & \\multicolumn{3}{c}{T2: $\\mathrm{E}[\\hat w' S_{n-1}\\hat w]/\\sigma^2$} & \\multicolumn{2}{c}{T3: error/limit} \\\\",
                      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}"]))

    rows = []
    for n in [55, 63, 126, 252, 504]:
        c = t4[f"A4_n{n}"]
        rows.append([str(n), f(c["rho_p_over_n"]),
                     f(c["gaussian_finite_T1"]), fe((c["mc_realised_over_oracle"], c["mcse_realised"])),
                     f(c["elkaroui_t5_realised"]), pct(gap[n]),
                     f(c["gaussian_finite_T2"]), fe((c["mc_insample_over_oracle"], c["mcse_insample"]), 4),
                     f(c["elkaroui_t5_insample"]), pct(gapin[n])])
    write("tab_t4.tex", table(
        "r r r r r r r r r r",
        ["$n$", "$p/n$", "Gauss.", "MC $t_5$", "El Karoui", "gap \\%", "Gauss.", "MC $t_5$", "El Karoui", "gap \\%"], rows,
        extra_header=["& & \\multicolumn{4}{c}{realised variance / $\\sigma^2$} & \\multicolumn{4}{c}{in-sample variance / $\\sigma^2$} \\\\",
                      "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}"]))

    # ------------------------------------------------------------------ Study A helpers
    def dl(dg, n, m, c):
        x = cells[f"{dg}_n{n}"]["methods"][m][c]
        return x["dl_mean"], x["dl_mcse"]

    def r5(dg, n, m):
        return cells[f"{dg}_n{n}"]["r5"][m]

    # S under U versus exact theory T1 - 1 (Gaussian DGPs)
    zS = []
    for dg in ["A1", "A2", "A3", "A5"]:
        for n in N_MAIN:
            mu, se = dl(dg, n, "S", "U")
            th = (n - 2) / (n - p - 1) - 1
            zS.append(abs(mu - th) / se)
    M.add("ASTheoryMaxZ", f"{max(zS):.2f}", "max |S U DL - ((n-2)/(n-p-1)-1)|/MCSE, A1-A3, A5, n>=63")
    M.add("ASTheorySixtyThree", f((63 - 2) / (63 - p - 1) - 1), "(n-2)/(n-p-1)-1 at n=63")
    M.add("ASAOneSixtyThreeU", f(dl("A1", 63, "S", "U")[0], 2), "S U DL A1 n=63")
    M.add("ASAOneSixtyThreeCOne", f(dl("A1", 63, "S", "C1")[0], 2), "S C1 DL A1 n=63")
    M.add("ASAFourSixtyThreeU", f(dl("A4", 63, "S", "U")[0], 2), "S U DL A4 n=63")

    # DL main table: A3 and A5, U and C1
    def dl_rows(dgs, cons):
        rows, mids = [], []
        for c in cons:
            for dg in dgs:
                if rows:
                    mids.append(len(rows))
                for n in N_ALL:
                    rows.append([f"{c}" if n == 40 and dg == dgs[0] else "", dg if n == 40 else "", str(n)]
                                + [fm(dl(dg, n, m, c)) for m in DL_METHODS])
        return rows, mids
    rows, mids = dl_rows(["A3", "A5"], ["U", "C1"])
    write("tab_a_dl_main.tex", table("l l r " + "r " * 6, ["", "DGP", "$n$"] + DL_METHODS, rows, midrules=mids))

    # best estimator grid (S, LW, SPEC, QIS)
    def best(dg, n, c):
        """Best of S, LW, SPEC, QIS; tie if the runner-up is within 2 MCSE of the difference.
        The MCSE is the paired one when LW is one of the two (paired_vs_LW);
        otherwise the paired MCSE is not stored and the unpaired (conservative) one is used, marked *."""
        vals = [(dl(dg, n, m, c)[0], dl(dg, n, m, c)[1], m) for m in EST4 if not isnan(dl(dg, n, m, c)[0])]
        vals.sort()
        (b, bs, bm), (s2, ss, sm) = vals[0], vals[1]
        if "LW" in (bm, sm):
            other = sm if bm == "LW" else bm
            se, mark = cells[f"{dg}_n{n}"]["paired_vs_LW"][other][c]["mcse"], ""
        else:
            se, mark = math.sqrt(bs ** 2 + ss ** 2), "$^*$"
        tie = (s2 - b) < 2 * se
        return f"{bm}$\\approx${sm}{mark}" if tie else bm
    rows = [[DGP_LABEL[dg]] + [best(dg, n, "U") for n in N_ALL] + [best(dg, n, "C1") for n in N_ALL] for dg in DGPS]
    write("tab_a_best.tex", table(
        "l " + "c " * 5 + "@{\\hspace{1.2em}}" + "c " * 5, ["DGP"] + [str(n) for n in N_ALL] * 2, rows,
        extra_header=["& \\multicolumn{5}{c}{U} & \\multicolumn{5}{c}{C1} \\\\", "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}"]))

    # SPEC in A5, QIS/ORC
    M.add("ASpecAFiveUSixtyThree", f(dl("A5", 63, "SPEC", "U")[0]), "SPEC U DL A5 n=63")
    M.add("ASpecAFiveUFiveOhFour", fe(dl("A5", 504, "SPEC", "U")), "SPEC U DL A5 n=504 (MCSE)")
    M.add("AQisAFiveUFiveOhFour", f(dl("A5", 504, "QIS", "U")[0]), "QIS U DL A5 n=504")
    M.add("AOrcAFiveUFiveOhFour", f(dl("A5", 504, "ORC", "U")[0]), "ORC U DL A5 n=504")
    M.add("ALwAFiveUFiveOhFour", f(dl("A5", 504, "LW", "U")[0]), "LW U DL A5 n=504")
    M.add("ASAFiveUFiveOhFour", f(dl("A5", 504, "S", "U")[0]), "S U DL A5 n=504")
    M.add("ASpecAFiveCOneFiveOhFour", f(dl("A5", 504, "SPEC", "C1")[0]), "SPEC C1 DL A5 n=504")
    M.add("ASpecAFiveLOneFiveOhFour", f(cells["A5_n504"]["methods"]["SPEC"]["U"]["l1_mean"], 2), "SPEC U mean L1 to oracle, A5 n=504")
    M.add("ASpecAFiveFrobFiveOhFour", f(cells["A5_n504"]["methods"]["SPEC"]["frob_mean"]), "SPEC rel Frobenius A5 n=504")
    M.add("AQisAFiveFrobFiveOhFour", f(cells["A5_n504"]["methods"]["QIS"]["frob_mean"]), "QIS rel Frobenius A5 n=504")
    spec_beats_orc = all(dl(dg, n, "SPEC", c)[0] < dl(dg, n, "ORC", c)[0] for dg in ("A3", "A4") for n in N_MAIN for c in ("U", "C1"))
    M.add("ASpecBeatsOrcAll", "every" if spec_beats_orc else "not every", "SPEC DL < ORC DL in A3, A4, n>=63, U and C1")
    M.add("ASpecAThreeUFiveOhFour", f(dl("A3", 504, "SPEC", "U")[0]), "SPEC U DL A3 n=504")
    M.add("AOrcAThreeUFiveOhFour", f(dl("A3", 504, "ORC", "U")[0]), "ORC U DL A3 n=504")
    M.add("ASpecAThreeFrobFiveOhFour", f(cells["A3_n504"]["methods"]["SPEC"]["frob_mean"]), "SPEC rel Frobenius A3 n=504")
    M.add("ALwAThreeFrobFiveOhFour", f(cells["A3_n504"]["methods"]["LW"]["frob_mean"]), "LW rel Frobenius A3 n=504")
    M.add("AQisAThreeFrobFiveOhFour", f(cells["A3_n504"]["methods"]["QIS"]["frob_mean"]), "QIS rel Frobenius A3 n=504")
    M.add("ASAThreeFrobFiveOhFour", f(cells["A3_n504"]["methods"]["S"]["frob_mean"]), "S rel Frobenius A3 n=504")
    M.add("AEwAThree", f(dl("A3", 252, "EW", "U")[0]), "EW DL A3 (U)")
    M.add("AEwAFiveU", f(dl("A5", 252, "EW", "U")[0]), "EW DL A5 (U)")
    M.add("AEwAFiveCOne", f(dl("A5", 252, "EW", "C1")[0]), "EW DL A5 (C1)")
    M.add("AEwATwo", f(dl("A2", 252, "EW", "U")[0]), "EW DL A2 (U)")
    M.add("ALwAOneSixtyThree", f(dl("A1", 63, "LW", "U")[0], 4), "LW U DL A1 n=63")
    M.add("ASAFiveCOneMin", f(min(dl("A5", n, "S", "C1")[0] for n in N_MAIN)), "S C1 DL A5, min over n>=63")
    M.add("ASAFiveCOneMax", f(max(dl("A5", n, "S", "C1")[0] for n in N_MAIN)), "S C1 DL A5, max over n>=63")
    s63, sp63 = dl("A5", 63, "S", "C1"), dl("A5", 63, "SPEC", "C1")
    M.add("ASAFiveCOneSixtyThree", fe(s63), "S C1 DL A5 n=63")
    M.add("ASpecAFiveCOneSixtyThree", fe(sp63), "SPEC C1 DL A5 n=63")

    # ------------------------------------------------------------------ R2 / R4
    def ra(dg, n, c="U"):
        return cells[f"{dg}_n{n}"]["rank_agreement"][c]

    def att(dg, n, k="C1_over_U"):
        return cells[f"{dg}_n{n}"]["attenuation"][k]

    def rng_(vals, d=2):
        return f(min(vals), d), f(max(vals), d)

    lo, hi = rng_([ra(dg, n)["kendall_tau_mean"] for dg in ("A1", "A2") for n in (126, 252, 504)])
    M.add("ATauAOneTwoMin", lo, "tau U, A1-A2, n>=126, min"); M.add("ATauAOneTwoMax", hi, "same, max")
    for dg, nm in (("A3", "AThree"), ("A4", "AFour"), ("A5", "AFive")):
        lo, hi = rng_([ra(dg, n)["kendall_tau_mean"] for n in N_MAIN])
        M.add(f"ATau{nm}Min", lo, f"tau U, {dg}, n>=63, min"); M.add(f"ATau{nm}Max", hi, f"tau U, {dg}, n>=63, max")
    M.add("ATauShareMax", f(max(ra(dg, n)["share_perfect"] for dg in ("A3", "A4", "A5") for n in N_MAIN), 2), "share tau=1, A3-A5, n>=63, max")
    M.add("ATauShareAOneMin", f(min(ra(dg, n)["share_perfect"] for dg in ("A1",) for n in N_MAIN), 2), "share tau=1, A1, n>=63, min")
    M.add("ATauMcseMax", f(max(ra(dg, n, c)["mcse"] for dg in DGPS for n in N_ALL for c in ("U", "C1")), 3), "max MCSE of mean tau")
    M.add("ATauAThreeFiveOhFour", f(ra("A3", 504)["kendall_tau_mean"], 2), "tau U A3 n=504")
    lo, hi = rng_([att(dg, 63)["ratio"] for dg in ("A1", "A2", "A3", "A4")])
    M.add("AAttSixtyThreeMin", lo, "C1/U ratio, A1-A4, n=63, min"); M.add("AAttSixtyThreeMax", hi, "same, max")
    lo, hi = rng_([att("A5", n)["ratio"] for n in N_MAIN])
    M.add("AAttAFiveMin", lo, "C1/U ratio, A5, n>=63, min"); M.add("AAttAFiveMax", hi, "same, max")
    lo, hi = rng_([att(dg, n)["ratio"] for dg in ("A1", "A2", "A3", "A4") for n in (252, 504)])
    M.add("AAttLargeMin", lo, "C1/U ratio, A1-A4, n>=252, min"); M.add("AAttLargeMax", hi, "same, max")
    M.add("AAttSeMax", f(max(att(dg, n, k)["bootstrap_se"] for dg in DGPS for n in N_MAIN for k in ("C1_over_U", "C2_over_U")), 3), "max bootstrap SE of attenuation, n>=63")
    lo, hi = rng_([att(dg, 63, "C2_over_U")["ratio"] for dg in ("A1", "A2", "A3", "A4")])
    M.add("AAttCTwoSixtyThreeMin", lo, "C2/U ratio, A1-A4, n=63, min"); M.add("AAttCTwoSixtyThreeMax", hi, "same, max")

    rows = []
    for dg in DGPS:
        rows.append([DGP_LABEL[dg]] + [f(ra(dg, n)["kendall_tau_mean"], 2) for n in N_ALL]
                    + [f(att(dg, n)["ratio"], 2) for n in N_ALL])
    write("tab_a_r2r4.tex", table(
        "l " + "r " * 5 + "@{\\hspace{1.2em}}" + "r " * 5, ["DGP"] + [str(n) for n in N_ALL] * 2, rows,
        extra_header=["& \\multicolumn{5}{c}{R2: mean Kendall $\\tau$ (U)} & \\multicolumn{5}{c}{R4: attenuation C1/U} \\\\",
                      "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}"]))

    # ------------------------------------------------------------------ R5
    sr = [r5(dg, n, "S")["ratio_of_means"] for dg in DGPS for n in N_MAIN]
    M.add("RSMin", f(min(sr), 2), "S ratio of means, min over defined cells")
    M.add("RSMax", f(max(sr), 2), "S ratio of means, max over defined cells")
    scz = []
    for dg in ("A1", "A2", "A3"):
        for n in N_MAIN:
            x = r5(dg, n, "SC")
            scz.append(abs(x["ratio_of_means"] - 1) / x["ratio_of_means_se"])
    M.add("RSCMaxZ", f"{max(scz):.2f}", "SC |ratio-1|/SE, max over A1-A3, n>=63")
    M.add("RSCNCells", str(len(scz)), "number of A1-A3 cells with SC defined")
    M.add("RSCNWithin", str(sum(z <= 3 for z in scz)), "cells within 3 SE")
    sca5 = [abs(r5("A5", n, "SC")["ratio_of_means"] - 1) / r5("A5", n, "SC")["ratio_of_means_se"] for n in N_MAIN]
    M.add("RSCAFiveMaxZ", f"{max(sca5):.2f}", "SC |ratio-1|/SE, A5, max")
    names = {63: "SixtyThree", 126: "OneTwentySix", 252: "TwoFiftyTwo", 504: "FiveOhFour"}
    for n in N_MAIN:
        x = r5("A4", n, "SC")
        M.add(f"RSCAFour{names[n]}", f(x["ratio_of_means"], 2), f"SC ratio of means A4 n={n}")
        M.add(f"RSCAFourSe{names[n]}", f(x["ratio_of_means_se"], 3), f"SE of same")
        c = t4[f"A4_n{n}"]
        scale = kappa(n, p) * (n - 1) / n  # kappa applies to S_n; T4 in-sample uses divisor n-1
        ek = scale * c["elkaroui_t5_insample"] / c["elkaroui_t5_realised"]
        mc = scale * c["mc_insample_over_oracle"] / c["mc_realised_over_oracle"]
        M.add(f"RSCEK{names[n]}", f(ek, 2), f"kappa*(n-1)/n * EK in-sample / EK realised, n={n} (asymptotic)")
        M.add(f"RSCTFourMC{names[n]}", f(mc, 2), f"kappa*(n-1)/n * T4 MC in-sample / MC realised, n={n}")
    lw3 = [r5("A3", n, "LW")["ratio_of_means"] for n in N_MAIN]
    M.add("RLwAThreeMin", f(min(lw3), 2), "LW ratio A3 n>=63 min"); M.add("RLwAThreeMax", f(max(lw3), 2), "max")
    lw5 = [r5("A5", n, "LW")["ratio_of_means"] for n in N_MAIN]
    M.add("RLwAFiveMin", f(min(lw5), 2), "LW ratio A5 n>=63 min"); M.add("RLwAFiveMax", f(max(lw5), 2), "max")
    lw1 = [r5(dg, n, "LW")["ratio_of_means"] for dg in ("A1",) for n in N_MAIN]
    M.add("RLwAOneMin", f(min(lw1), 2), "LW ratio A1 n>=63 min")
    qa5 = [r5("A5", n, "QIS")["ratio_of_means"] for n in N_MAIN]
    M.add("RQisAFiveMin", f(min(qa5), 2), "QIS ratio A5 min"); M.add("RQisAFiveMax", f(max(qa5), 2), "max")
    oa5 = [r5("A5", n, "ORC")["ratio_of_means"] for n in N_MAIN]
    M.add("ROrcAFiveMin", f(min(oa5), 2), "ORC ratio A5 min"); M.add("ROrcAFiveMax", f(max(oa5), 2), "max")
    sp5 = [r5("A5", n, "SPEC")["ratio_of_means"] for n in N_MAIN]
    M.add("RSpecAFiveMin", f(min(sp5), 2), "SPEC ratio A5 min"); M.add("RSpecAFiveMax", f(max(sp5), 2), "max")
    q3 = [r5("A3", n, "QIS")["ratio_of_means"] for n in N_MAIN]
    M.add("RQisAThreeMin", f(min(q3), 2), "QIS ratio A3 min"); M.add("RQisAThreeMax", f(max(q3), 2), "max")
    sp4 = [r5("A4", n, "SPEC")["ratio_of_means"] for n in N_MAIN]
    M.add("RSpecAFourMin", f(min(sp4), 2), "SPEC ratio A4 min"); M.add("RSpecAFourMax", f(max(sp4), 2), "max")
    o4 = [r5("A4", n, "ORC")["ratio_of_means"] for n in N_MAIN]
    M.add("ROrcAFourMin", f(min(o4), 2), "ORC ratio A4 min"); M.add("ROrcAFourMax", f(max(o4), 2), "max")
    # |log| versus SC: count of cells (n>=63, A1-A5) where a shrinkage method has smaller mean |log ratio| than SC
    neg = {m: sum(r5(dg, n, m)["abs_log_minus_SC_mean"] < 0 for dg in DGPS for n in N_MAIN) for m in ("LW", "SPEC", "QIS")}
    M.add("RAbsQisBetter", str(neg["QIS"]), "cells (of 20) with QIS mean |log| below SC")
    M.add("RAbsSpecBetter", str(neg["SPEC"]), "cells (of 20) with SPEC mean |log| below SC")
    M.add("RAbsLwBetter", str(neg["LW"]), "cells (of 20) with LW mean |log| below SC")
    x = r5("A3", 126, "SC")
    M.add("RSCAThreeLogMean", fe((x["log_ratio_mean"], x["log_ratio_mcse"])), "SC mean log ratio A3 n=126")
    x = r5("A3", 126, "QIS")
    M.add("RQisAThreeAbsDiff", fe((x["abs_log_minus_SC_mean"], x["abs_log_minus_SC_mcse"])), "QIS |log| - SC |log|, A3 n=126")

    def r5row(dg, n):
        return [DGP_LABEL[dg] if n == N_ALL[0] else "", str(n)] + [
            fe((r5(dg, n, m)["ratio_of_means"], r5(dg, n, m)["ratio_of_means_se"])) for m in R5_METHODS]
    rows, mids = [], []
    for dg in DGPS:
        if rows:
            mids.append(len(rows))
        rows += [r5row(dg, n) for n in N_ALL]
    write("tab_a_r5.tex", table("l r " + "r " * 6, ["DGP", "$n$"] + R5_METHODS, rows, midrules=mids))

    # ------------------------------------------------------------------ appendix tables
    for c in ("U", "C1", "C2"):
        rows, mids = [], []
        for dg in DGPS:
            if rows:
                mids.append(len(rows))
            rows += [[DGP_LABEL[dg] if n == 40 else "", str(n)] + [fm(dl(dg, n, m, c)) for m in DL_METHODS] for n in N_ALL]
        write(f"tab_app_dl_{c}.tex", table("l r " + "r " * 6, ["DGP", "$n$"] + DL_METHODS, rows, midrules=mids))

    def pv(dg, n, m, c):
        x = cells[f"{dg}_n{n}"]["paired_vs_LW"][m][c]
        return x["mean"], x["mcse"]
    rows, mids = [], []
    for dg in DGPS:
        if rows:
            mids.append(len(rows))
        rows += [[DGP_LABEL[dg] if n == 40 else "", str(n)] + [fm(pv(dg, n, m, c)) for c in ("U", "C1") for m in ("S", "SPEC", "QIS")] for n in N_ALL]
    write("tab_app_paired.tex", table(
        "l r " + "r " * 6, ["DGP", "$n$"] + ["S$-$LW", "SPEC$-$LW", "QIS$-$LW"] * 2, rows, midrules=mids,
        extra_header=["& & \\multicolumn{3}{c}{U} & \\multicolumn{3}{c}{C1} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}"]))

    rows, mids = [], []
    fmcse = []
    for dg in DGPS:
        if rows:
            mids.append(len(rows))
        for n in N_ALL:
            mm = cells[f"{dg}_n{n}"]["methods"]
            rows.append([DGP_LABEL[dg] if n == 40 else "", str(n)]
                        + [f(mm[m]["frob_mean"]) for m in ("S", "LW", "SPEC", "QIS", "ORC")]
                        + [f(mm[m]["mvl_mean"]) for m in ("S", "LW", "SPEC", "QIS", "ORC")])
            fmcse += [mm[m]["frob_mcse"] for m in ("S", "LW", "SPEC", "QIS", "ORC") if not isnan(mm[m]["frob_mcse"])]
    M.add("AFrobMcseMax", f(max(fmcse), 4), "max MCSE of mean relative Frobenius error")
    mvm = [cells[f"{dg}_n{n}"]["methods"][m]["mvl_mcse"] for dg in DGPS for n in N_ALL for m in ("S", "LW", "SPEC", "QIS", "ORC")]
    mvm = [x for x in mvm if not isnan(x)]
    M.add("AMvlMcseMax", f(max(mvm), 3), "max MCSE of mean MV loss")
    def order(mm, key):
        es = [e for e in EST4 if not isnan(mm[e]["frob_mean"])]
        return sorted(es, key=key(mm))
    mv_match = fr_match = 0
    for v in cells.values():
        mm = v["methods"]
        o_dl = order(mm, lambda mm: lambda e: mm[e]["U"]["dl_mean"])
        mv_match += o_dl == order(mm, lambda mm: lambda e: mm[e]["mvl_mean"])
        fr_match += o_dl == order(mm, lambda mm: lambda e: mm[e]["frob_mean"])
    M.add("AMvOrderMatch", str(mv_match), "cells where cell-mean MV-loss ordering of S/LW/SPEC/QIS equals the U decision-loss ordering")
    M.add("AFrobOrderMatch", str(fr_match), "same for relative Frobenius error")
    write("tab_app_matrix.tex", table(
        "l r " + "r " * 10, ["DGP", "$n$"] + ["S", "LW", "SPEC", "QIS", "ORC"] * 2, rows, midrules=mids,
        extra_header=["& & \\multicolumn{5}{c}{relative Frobenius error} & \\multicolumn{5}{c}{MV loss} \\\\", "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}"]))

    rows, mids = [], []
    for dg in DGPS:
        if rows:
            mids.append(len(rows))
        for n in N_ALL:
            u, c1 = ra(dg, n, "U"), ra(dg, n, "C1")
            rows.append([DGP_LABEL[dg] if n == 40 else "", str(n), fe((u["kendall_tau_mean"], u["mcse"]), 2),
                         fe((c1["kendall_tau_mean"], c1["mcse"]), 2), f(u["share_perfect"], 2), f(c1["share_perfect"], 2),
                         fe((att(dg, n)["ratio"], att(dg, n)["bootstrap_se"])),
                         fe((att(dg, n, "C2_over_U")["ratio"], att(dg, n, "C2_over_U")["bootstrap_se"]))])
    write("tab_app_r2r4.tex", table("l r r r r r r r", ["DGP", "$n$", "$\\tau$ U", "$\\tau$ C1", "$\\tau{=}1$ U", "$\\tau{=}1$ C1", "C1/U", "C2/U"], rows, midrules=mids))

    rows, mids = [], []
    for dg in DGPS:
        if rows:
            mids.append(len(rows))
        for n in N_ALL:
            rows.append([DGP_LABEL[dg] if n == 40 else "", str(n)]
                        + [fe((r5(dg, n, m)["log_ratio_mean"], r5(dg, n, m)["log_ratio_mcse"])) for m in R5_METHODS]
                        )
    write("tab_app_r5log.tex", table("l r " + "r " * 6, ["DGP", "$n$"] + R5_METHODS, rows, midrules=mids))
    rows, mids = [], []
    for dg in DGPS:
        if rows:
            mids.append(len(rows))
        for n in N_ALL:
            rows.append([DGP_LABEL[dg] if n == 40 else "", str(n)]
                        + [fe((r5(dg, n, m)["abs_log_minus_SC_mean"], r5(dg, n, m)["abs_log_minus_SC_mcse"])) for m in ("LW", "SPEC", "QIS", "ORC")])
    write("tab_app_r5abs.tex", table("l r r r r r", ["DGP", "$n$", "LW", "SPEC", "QIS", "ORC"], rows, midrules=mids))

    # ------------------------------------------------------------------ data provenance (Study B design only)
    fr = json.loads(FR_PATH.read_text())
    src_fr = "provenance/data/french_49_daily_2026-11-13.json"
    M.add("BOneDevRows", f"{fr['development']['rows']:,}".replace(",", "{,}"), src_fr)
    M.add("BOneEvalRows", f"{fr['evaluation']['rows']:,}".replace(",", "{,}"), src_fr)
    M.add("BOneEvalMonths", str(fr["evaluation"]["months"]), src_fr)
    M.add("BOneArchiveSha", fr["archive_sha256"][:12], src_fr)
    M.add("BOneOutcomes", "no" if not fr["outcomes_computed"] else "yes", src_fr)
    b2 = json.loads(B2_PATH.read_text())
    src_b2 = "provenance/data/b2_universe_2026-11-13.json"
    cnt = b2["counts"]
    M.add("BTwoP", str(b2["p"]), src_b2)
    M.add("BTwoUniverseSha", b2["universe_sha256"][:12], src_b2)
    M.add("BTwoRulesSha", b2["rules_sha256"][:12], src_b2)
    M.add("BTwoDirectory", f"{cnt['directory_etps']:,}".replace(",", "{,}"), src_b2)
    M.add("BTwoBarStart", f"{cnt['bar_on_2016_06_01']:,}".replace(",", "{,}"), src_b2)
    M.add("BTwoEligible", f"{cnt['metadata_eligible']:,}".replace(",", "{,}"), src_b2)
    M.add("BTwoCoverageFailed", str(cnt["coverage_failed"]), src_b2)
    M.add("BTwoLiquidityFailed", str(cnt["liquidity_failed"]), src_b2)
    M.add("BTwoPassedStageOne", str(cnt["passed_stage1_incl_crypto"]), src_b2)
    M.add("BTwoDistinct", str(cnt["distinct_after_dedup"]), src_b2)
    M.add("BTwoValidationFailed", str(cnt["validation_failed"]), src_b2)
    M.add("BTwoFamilies", str(len(b2["families"])), src_b2)
    M.add("BTwoWarmupEnd", b2["warmup_end"], src_b2)
    M.add("BTwoOutcomes", "no" if not b2["outcomes_computed"] else "yes", src_b2)

    # ------------------------------------------------------------------ R2 main table with selection regret, R4 without S
    REG = json.loads(REG_PATH.read_text())["cells"]

    def reg(dg, n, c, k):
        x = REG[f"{dg}_n{n}"][c][k]
        return x["mean"], x["mcse"]
    rows = []
    for dg in DGPS:
        rows.append([DGP_LABEL[dg]] + [f(ra(dg, n)["kendall_tau_mean"], 2) for n in N_ALL]
                    + [f(reg(dg, n, "U", "frob")[0], 3) for n in N_ALL])
    write("tab_a_r2.tex", table(
        "l " + "r " * 5 + "@{\\hspace{1.2em}}" + "r " * 5, ["DGP"] + [str(n) for n in N_ALL] * 2, rows,
        extra_header=["& \\multicolumn{5}{c}{mean Kendall $\\tau$, Frobenius vs.\\ DL (U)} & \\multicolumn{5}{c}{regret of choosing by Frobenius loss (U)} \\\\",
                      "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}"]))
    src_r = "selection-regret summary.json"
    M.add("RegFrobAFiveSixtyThree", f(reg("A5", 63, "U", "frob")[0], 2), src_r + ": Frobenius regret U, A5 n=63")
    M.add("RegFrobAFiveSixtyThreePct", f"{100 * reg('A5', 63, 'U', 'frob')[0]:.0f}", src_r + ": same, in % of oracle variance")
    M.add("RegFrobAFiveOneTwentySix", f(reg("A5", 126, "U", "frob")[0], 2), src_r + ": A5 n=126")
    M.add("RegFrobAFiveTwoFiftyTwo", f(reg("A5", 252, "U", "frob")[0], 2), src_r + ": A5 n=252")
    DEC = json.loads((ROOT / "reports/runs/study_a_supplement/2026-11-14-selection-regret-decomp/summary.json").read_text())["cells"]
    src_dc = "selection-regret-decomp summary.json (exploratory)"
    d63 = DEC["A5_n63"]["U"]
    assert abs(d63["regret_4"] - reg("A5", 63, "U", "frob")[0]) < 1e-12
    M.add("RegDecShareS", f"{100 * d63['share_S_chosen']:.0f}", src_dc + ": A5 n=63 U, % of replications in which S has the smallest Frobenius loss")
    M.add("RegDecContribS", f(d63["contribution_S_chosen"], 2), src_dc + ": A5 n=63 U, contribution of those replications to the mean regret")
    M.add("RegDecNoS", f(d63["regret_without_S"], 2), src_dc + ": A5 n=63 U, regret with LW, SPEC, QIS only")
    M.add("RegDecNoSMax", f(max(DEC[f"{dg}_n{n}"]["U"]["regret_without_S"] for dg in DGPS for n in N_MAIN), 2),
          src_dc + ": max regret without S, U, n>=63, all designs")
    M.add("RegMvlMaxU", f(max(reg(dg, n, "U", "mvl")[0] for dg in DGPS for n in N_ALL), 3), src_r + ": max MV-loss regret U, all cells")
    M.add("RegMvlMaxUPct", f"{100 * max(reg(dg, n, 'U', 'mvl')[0] for dg in DGPS for n in N_ALL):.1f}", src_r + ": same, in %")
    M.add("RegMcseMax", f(max(reg(dg, n, c, k)[1] for dg in DGPS for n in N_ALL for c in ("U", "C1") for k in ("frob", "mvl")), 3), src_r + ": max MCSE")
    a5m = [reg("A5", n, "C1", "mvl")[0] for n in N_ALL]
    a5f = [reg("A5", n, "C1", "frob")[0] for n in N_ALL]
    M.add("RegMvlAFiveCOneMin", f(min(a5m), 3), src_r); M.add("RegMvlAFiveCOneMax", f(max(a5m), 3), src_r)
    M.add("RegFrobAFiveCOneMin", f(min(a5f), 3), src_r); M.add("RegFrobAFiveCOneMax", f(max(a5f), 3), src_r)

    def att_nos(dg, n):
        mm = cells[f"{dg}_n{n}"]["methods"]
        u = [mm[e]["U"]["dl_mean"] for e in ("LW", "SPEC", "QIS")]
        c1 = [mm[e]["C1"]["dl_mean"] for e in ("LW", "SPEC", "QIS")]
        return (max(c1) - min(c1)) / (max(u) - min(u))
    lo, hi = rng_([att_nos(dg, 63) for dg in ("A1", "A2", "A3", "A4")])
    M.add("AAttNoSSixtyThreeMin", lo, "C1/U spread ratio over LW, SPEC, QIS (cell means), A1-A4, n=63, min")
    M.add("AAttNoSSixtyThreeMax", hi, "same, max")
    M.add("AAttNoSAFiveSixtyThree", f(att_nos("A5", 63), 2), "same, A5 n=63")

    # ------------------------------------------------------------------ Study A supplement (post-SF, descriptive)
    SUP = json.loads(SUPP_PATH.read_text())
    sc = SUP["cells"]
    src_s = "study_a_supplement summary.json"

    def sdl(d, n, m, c="U"):
        return sc[f"{d}_n{n}"]["methods"][m][c]["dl_mean"]

    def sr5(d, n, m):
        return sc[f"{d}_n{n}"]["r5"][m]["ratio_of_means"]
    M.add("SupReps", f"{SUP['manifest']['reps_per_cell']:,}".replace(",", "{,}"), src_s)
    M.add("SupStream", str(SUP["manifest"]["stream"]), src_s)
    M.add("SupSpecAThree", f(sdl("A3", 252, "SPEC")), src_s + ": SPEC U DL A3 n=252")
    M.add("SupSpecAThreeR", f(sdl("A3R", 252, "SPEC")), src_s + ": SPEC U DL A3R n=252")
    psl = lambda d: sc[f"{d}_n252"]["paired_vs_LW"]["SPEC"]["U"]["mean"]   # noqa: E731
    M.add("SupSpecLwAThree", f(psl("A3")), src_s + ": paired SPEC-LW U, A3 n=252")
    M.add("SupSpecLwAThreeR", f(psl("A3R")), src_s + ": paired SPEC-LW U, A3R n=252")
    eq = max(sc[f"{d}R_n{n}"]["supplement"][f"equivariance_vs_{d}"][m]["max_abs_dl_diff_U"]
             for d in ("A3", "A5") for n in N_MAIN for m in ("S", "LW", "QIS", "ORC"))
    M.add("SupEquivMax", f"{eq:.0e}".replace("e-", "\\times 10^{-") + "}", src_s + ": max per-draw |DL difference| under U, A3R/A5R vs A3/A5, S/LW/QIS/ORC")
    tauA3R = [sc[f"A3R_n{n}"]["rank_agreement"]["U"]["kendall_tau_mean"] for n in (252, 504)]
    M.add("SupTauAThreeRTwoFiftyTwo", f(tauA3R[0], 2), src_s); M.add("SupTauAThreeRFiveOhFour", f(tauA3R[1], 2), src_s)
    ns = [sc[f"A5_n{n}"]["supplement"]["tau_frob_dl_without_SPEC"]["U"]["kendall_tau_mean"] for n in N_MAIN]
    M.add("SupTauAFiveNoSpecMax", f(max(ns), 2), src_s + ": max tau over S, LW, QIS, A5, n>=63")
    M.add("SupTauAFiveNoSpec", ", ".join(f(x, 2) for x in ns), src_s + ": tau over S, LW, QIS, A5, n=63..504")
    tm5 = [sc[f"A5_n{n}"]["supplement"]["tau_mvl_dl"]["U"]["kendall_tau_mean"] for n in N_MAIN]
    tm3 = [sc[f"A3R_n{n}"]["supplement"]["tau_mvl_dl"]["U"]["kendall_tau_mean"] for n in N_MAIN]
    tma = [sc[k]["supplement"]["tau_mvl_dl"]["U"]["kendall_tau_mean"] for k in sc if "supplement" in sc[k] and "tau_mvl_dl" in sc[k]["supplement"]]
    M.add("SupTauMvlAllMin", f(min(tma), 2), src_s + ": tau_MVL U, min over supplementary cells")
    M.add("SupTauMvlAFiveMin", f(min(tm5), 2), src_s); M.add("SupTauMvlAFiveMax", f(max(tm5), 2), src_s)
    M.add("SupTauMvlAThreeRMin", f(min(tm3), 2), src_s); M.add("SupTauMvlAThreeRMax", f(max(tm3), 2), src_s)
    M.add("SupNearTie", ", ".join(f(dl("A5", 504, m, "U")[0]) for m in ("S", "LW", "QIS")), src_a + ": frozen run, DL U of S, LW, QIS, A5 n=504")
    M.add("SupAFiveRCOne", ", ".join(f(sdl("A5R", 252, m, "C1")) for m in ("S", "LW", "QIS")), src_s + ": DL C1 of S, LW, QIS, A5R n=252")
    M.add("SupAFiveCOne", ", ".join(f(sdl("A5", 252, m, "C1")) for m in ("S", "LW", "QIS")), src_s + ": DL C1 of S, LW, QIS, A5 n=252")

    def rr(d, m, d2=2):
        v = [sr5(d, n, m) for n in N_MAIN]
        return f(min(v), d2), f(max(v), d2)
    M.add("SupOrcAFive", ", ".join(f(sr5("A5", n, "ORC"), 2) for n in N_MAIN), src_s + ": ORC ratio A5 n=63..504")
    M.add("SupOrcAFiveH", ", ".join(f(sr5("A5H", n, "ORC"), 2) for n in N_MAIN), src_s + ": ORC ratio A5H n=63..504")
    same = max(abs(sr5("A5R", n, "ORC") - sr5("A5", n, "ORC")) for n in N_MAIN)
    M.add("SupOrcAFiveRSame", "identical" if same < 5e-4 else f"within {same:.3f}", src_s + ": ORC ratio A5R vs A5")
    for d, nm in (("A3", "AThree"), ("A5", "AFive"), ("A5H", "AFiveH")):
        for m, mn in (("ORC", "Orc"), ("QIS", "Qis"), ("LW", "Lw")):
            lo, hi = rr(d, m)
            M.add(f"Sup{mn}{nm}Min", lo, src_s + f": {m} ratio {d} min"); M.add(f"Sup{mn}{nm}Max", hi, src_s + f": {m} ratio {d} max")
    rows, mids = [], []
    for d in ("A3", "A5", "A5R", "A5H"):
        if rows:
            mids.append(len(rows))
        for n in N_MAIN:
            r = sc[f"{d}_n{n}"]["r5"]
            rows.append([d if n == 63 else "", str(n)] + [fe((r[m]["ratio_of_means"], r[m]["ratio_of_means_se"]), 3, 4) for m in ("SC", "LW", "SPEC", "QIS", "ORC")])
    write("tab_app_supp_r5.tex", table("l r r r r r r", ["design", "$n$", "SC", "LW", "SPEC", "QIS", "ORC"], rows, midrules=mids))
    rows, mids = [], []
    for d in ("A3", "A3R", "A5", "A5R", "A5H"):
        if rows:
            mids.append(len(rows))
        for n in N_MAIN:
            x = sc[f"{d}_n{n}"]
            rows.append([d if n == 63 else "", str(n), fe((x["rank_agreement"]["U"]["kendall_tau_mean"], x["rank_agreement"]["U"]["mcse"]), 2, 3),
                         fe((x["supplement"]["tau_frob_dl_without_SPEC"]["U"]["kendall_tau_mean"], x["supplement"]["tau_frob_dl_without_SPEC"]["U"]["mcse"]), 2, 3),
                         fe((x["supplement"]["tau_mvl_dl"]["U"]["kendall_tau_mean"], x["supplement"]["tau_mvl_dl"]["U"]["mcse"]), 2, 3),
                         f(sdl(d, n, "SPEC")), f(x["paired_vs_LW"]["SPEC"]["U"]["mean"])])
    write("tab_app_supp_r2.tex", table("l r r r r r r", ["design", "$n$", "$\\tau$ (4 est.)", "$\\tau$ (no SPEC)", "$\\tau_{\\mathrm{MV}}$", "DL SPEC", "SPEC$-$LW"], rows, midrules=mids))
    a6e = sc["A6_n252"]["supplement"]["ell_B"]["U"]["SC"]
    M.add("SupGarchEllSC", f(a6e["ell"]), src_s + ": A6 (common GARCH) n=252, Study B analogue ell of SC, U")
    M.add("SupGarchEllSCse", f(a6e["bootstrap_se"]), src_s + ": its bootstrap SE")
    # A3 at p = 200 (direction prediction for B2) and A5t
    dl200 = lambda m, c: sc["A3p200_n252"]["methods"][m][c]["dl_mean"]   # noqa: E731
    pB2U = math.log((1 + dl200("QIS", "U")) / (1 + dl200("LW", "U")))
    pB2C = math.log((1 + dl200("QIS", "C1")) / (1 + dl200("LW", "C1")))
    M.add("PredBTwoQisLwU", f"{pB2U:+.3f}".replace("-", "$-$"), src_s + ": log((1+DL_QIS)/(1+DL_LW)), A3p200 n=252, U")
    M.add("PredBTwoQisLwCOne", f"{pB2C:+.3f}".replace("-", "$-$"), src_s + ": same, C1")
    T5 = json.loads(A5T_PATH.read_text())
    src_t5 = "a5t summary.json"
    M.add("AFivetReps", f"{T5['manifest']['reps']:,}".replace(",", "{,}"), src_t5)
    M.add("AFivetStream", str(T5["manifest"]["stream"]), src_t5)
    ell_t5 = {m: T5["cells"]["A5t"][m]["implied_ell"] for m in ("SC", "LW", "SPEC", "QIS")}
    ell_g = {m: T5["cells"]["A5-gauss"][m]["implied_ell"] for m in ("SC", "LW", "SPEC", "QIS")}
    for m, nm in (("SC", "SC"), ("LW", "Lw"), ("SPEC", "Spec"), ("QIS", "Qis")):
        M.add(f"AFivetEll{nm}", f(ell_t5[m], 2), src_t5 + f": implied ell {m}, A5t")

    # ------------------------------------------------------------------ R6 transfer predictions (A6 item 6), from Study A cell A5, n = 252
    def dlA(m, c):
        return dl("A5", 252, m, c)[0]
    pred_delta = {}
    for c in ("U", "C1"):
        for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW")):
            pred_delta[(a, b, c)] = math.log((1 + dlA(a, c)) / (1 + dlA(b, c)))
    pred_ell = {m: -math.log(r5("A5", 252, m)["ratio_of_means"]) for m in ("LW", "SPEC", "QIS")}
    pred_ell["SC"] = 0.0
    # consistency with the constants recorded before EF in A6 item 6 (scripts/infer_study_b.py)
    rec = {("LW", "S", "U"): -0.030, ("QIS", "LW", "U"): -0.013, ("SPEC", "LW", "U"): 0.095,
           ("LW", "S", "C1"): 0.009, ("QIS", "LW", "C1"): 0.022, ("SPEC", "LW", "C1"): 0.030}
    for k, v in rec.items():
        assert abs(pred_delta[k] - v) < 0.0011, (k, pred_delta[k], v)
    for m, v in {"LW": 0.32, "QIS": 0.22, "SPEC": 0.59}.items():
        assert abs(pred_ell[m] - v) < 0.006, (m, pred_ell[m], v)
    assert abs(pB2U + 0.54) < 0.006 and abs(pB2C + 0.35) < 0.006, (pB2U, pB2C)

    def sgn3(x):
        return f"{x:+.3f}".replace("-", "$-$")

    # ------------------------------------------------------------------ Study B evaluation (run once after EF)
    EV = {pn: json.loads((EVAL_DIR / f"2026-11-14-{rid}-eval" / "inference.json").read_text()) for pn, rid in (("B1", "b1"), ("B2", "b2"))}
    OC = {pn: json.loads((EVAL_DIR / f"2026-11-14-{rid}-eval" / "outcomes.json").read_text()) for pn, rid in (("B1", "b1"), ("B2", "b2"))}
    for pn, e in EV.items():
        assert e["period"] == "eval" and e["panel"] == pn, (pn, e["period"], e["panel"])
        assert e["manifest"]["paths_npz_sha256"] == OC[pn]["manifest"]["paths_npz_sha256"]
    TIER = {"not significant": "n.s.", "significant, robust": "robust", "significant, crisis-dependent": "crisis-dep.",
            "significant, not robust to the scale measure": "scale-dep."}

    def ci(est, lo, hi, d=3):
        return f"{f(est, d)} [{f(lo, d)}, {f(hi, d)}]"

    def ph(x):
        return "$<$0.001" if x < 0.0005 else f(x, 3)

    def sg(x):
        assert x != 0, "sign of an exact zero"
        return "+" if x > 0 else "$-$"
    PN = {"B1": "BOne", "B2": "BTwo"}
    CN = {"U": "U", "C1": "COne"}
    AB = {("LW", "S"): "LwS", ("QIS", "LW"): "QisLw", ("SPEC", "LW"): "SpecLw"}
    rows = []
    for panel in ("B1", "B2"):
        e = EV[panel]
        for c in ("U", "C1"):
            for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW")):
                v = e["family_variance"][f"{a}-{b} {c}"]
                ab, ec = v["robust_abs_scale"], v["crisis_echo_excluded"]
                if panel == "B1":
                    tr = e["transfer_checks_r6"][f"{a}-{b} {c}"]
                    assert abs(tr["predicted"] - pred_delta[(a, b, c)]) < 0.0011
                    pr, gap, lwz = sgn3(tr["predicted"]), ci(*tr["gap"]), "n/a"
                else:
                    pr = (f"{pB2U:+.3f}" if c == "U" else f"{pB2C:+.3f}").replace("-", "$-$") + " (sign)" if (a, b) == ("QIS", "LW") else "---"
                    gap = "---"
                    lz = v["lwz_counterpart"]
                    lwz = sgn3(lz["delta"])
                lab = f"{a}$-${b}"
                if panel == "B2" and (a, b, c) == ("LW", "S", "U"):
                    lab += "$^\\dagger$"
                rows.append([panel if (c, a) == ("U", "LW") else "", c if a == "LW" else "", lab, ci(v["delta"], v["ci_low"], v["ci_high"]),
                             ph(v["p_holm"]), TIER[v["tiers"]["label"]], sg(ab["delta_abs"]), sg(ec["delta"]), f(v["equivalence_bound"]), pr, gap, lwz])
                key = PN[panel] + AB[(a, b)] + CN[c]
                src = f"{panel} eval inference.json family_variance {a}-{b} {c}"
                M.add(key + "Delta", f(v["delta"]), src); M.add(key + "Lo", f(v["ci_low"]), src); M.add(key + "Hi", f(v["ci_high"]), src)
                M.add(key + "PHolm", ph(v["p_holm"]), src); M.add(key + "Tier", v["tiers"]["label"], src)
                M.add(key + "EqB", f(v["equivalence_bound"]), src)
                M.add(key + "Abs", f(ab["delta_abs"]), src + " Delta_abs"); M.add(key + "AbsP", ph(ab["p_ewc"]), src + " Delta_abs unadjusted p")
                M.add(key + "Echo", f(ec["delta"]), src + " crisis+echo excluded")
                M.add(key + "EchoLo", f(ec["ci_low"]), src); M.add(key + "EchoHi", f(ec["ci_high"]), src)
                cs = v.get("crisis_share_of_estimate")
                M.add(key + "CrisisShare", f(cs, 2) if cs is not None else "---", src + " crisis share (only when |est| > se)")
                if panel == "B1":
                    M.add(key + "Gap", f(tr["gap"][0]), src + " R6 gap"); M.add(key + "GapLo", f(tr["gap"][1]), src); M.add(key + "GapHi", f(tr["gap"][2]), src)
                else:
                    M.add(key + "Lwz", f(lz["delta"]), src + " LWZ counterpart"); M.add(key + "LwzLo", f(lz["ci_low"]), src); M.add(key + "LwzHi", f(lz["ci_high"]), src)
    write("tab_b_var.tex", table(
        "l l l c c c c c c r c c", ["", "", "contrast", "$\\Delta$ [95\\% CI]", "Holm $p$", "tier", "$\\Delta_{\\mathrm{abs}}$", "crisis", "eq.\\ bound",
                                    "pred.", "gap [95\\% CI]", "LWZ"], rows, midrules=(6,),
        extra_header=["& & & & & & \\multicolumn{2}{c}{signs of companions} & & \\multicolumn{2}{c}{R6 transfer check} & B2 \\\\",
                      "\\cmidrule(lr){7-8}\\cmidrule(lr){10-11}"]))
    rows = []
    MN = {"SC": "Sc", "LW": "Lw", "SPEC": "Spec", "QIS": "Qis"}
    for panel in ("B1", "B2"):
        e = EV[panel]
        for m in ("SC", "LW", "SPEC", "QIS"):
            v = e["family_r5"][m]
            ec = v["crisis_echo_excluded"]
            key = PN[panel] + "Ell" + MN[m]
            src = f"{panel} eval inference.json family_r5 {m}"
            if panel == "B1":
                tr = e["transfer_checks_r6"][f"ell {m} U"]       # frozen pre-EF constants (A6 item 6)
                assert abs(tr["predicted_t5"] - ell_t5[m]) < 0.0006 and abs(tr["predicted_before_tails"] - pred_ell[m]) < 0.006, (m, tr)
                gt, glo, ghi = tr["gap_t5"]
                pg, pt, gap = f(pred_ell[m], 2), f(ell_t5[m], 2), ci(gt, glo, ghi)
                M.add(key + "GapTfive", f(gt), src + " minus A5t"); M.add(key + "GapTfiveLo", f(glo), src); M.add(key + "GapTfiveHi", f(ghi), src)
                M.add(key + "ShareTfive", f"{100 * tr['predicted_t5'] / v['ell']:.0f}", src + ": A5t ell / eval ell (%)")
            else:
                pg = pt = gap = "---"
            rows.append([panel if m == "SC" else "", m, ci(v["ell"], v["ci_low"], v["ci_high"]), ph(v["p_holm"]), TIER[v["tiers"]["label"]],
                         f(ec["ell"]), f(v["equivalence_bound"]), pg, pt, gap])
            M.add(key, f(v["ell"]), src); M.add(key + "Lo", f(v["ci_low"]), src); M.add(key + "Hi", f(v["ci_high"]), src)
            M.add(key + "PHolm", ph(v["p_holm"]), src); M.add(key + "Echo", f(ec["ell"]), src + " crisis+echo excluded")
            cs = v.get("crisis_share_of_estimate")
            M.add(key + "CrisisShare", f(cs, 2) if cs is not None else "---", src)
        M.add(PN[panel] + "EllS", f(e["r5_descriptive_S"]["ell"]), f"{panel} eval r5_descriptive_S")
        tail = e["tail_diagnostics"]
        for kind, nm in (("influence Delta ", "InflDelta"), ("influence Delta_abs ", "InflAbs"), ("returns ", "Ret")):
            hs = [x["hill_2.5pct"] for k, x in tail.items() if k.startswith(kind) and not (kind == "influence Delta " and k.startswith("influence Delta_abs"))]
            M.add(PN[panel] + "Hill" + nm + "Min", f(min(hs), 2), f"{panel} tail_diagnostics {kind}hill 2.5%"); M.add(PN[panel] + "Hill" + nm + "Max", f(max(hs), 2), "max")
        top = [x["top1pct_share_of_sum_sq"] for k, x in tail.items() if k.startswith("influence Delta ") and not k.startswith("influence Delta_abs")]
        M.add(PN[panel] + "TopOneMin", f(min(top), 2), f"{panel} top-1% share of sum u^2, Delta"); M.add(PN[panel] + "TopOneMax", f(max(top), 2), "max")
        o = OC[panel]["outcomes"]["252"]
        for s, nm in (("S-U", "SU"), ("LW-U", "LwU"), ("SPEC-U", "SpecU"), ("QIS-U", "QisU"), ("LWZ-U", "LwzU"),
                      ("S-C1", "SCOne"), ("LW-C1", "LwCOne"), ("SPEC-C1", "SpecCOne"), ("QIS-C1", "QisCOne"), ("EW", "Ew")):
            M.add(PN[panel] + "Vol" + nm, pct(o[s]["ann_vol"]), f"{panel} eval outcomes n=252 {s} annualised volatility (%)")
        ewl = [o[f"EWforecast-{m}"]["ell"] for m in ("S", "LW", "LWZ", "SPEC", "QIS") if f"EWforecast-{m}" in o]
        M.add(PN[panel] + "EwEllMin", f(min(ewl)), f"{panel} EW common-target ell, n=252, min"); M.add(PN[panel] + "EwEllMax", f(max(ewl)), "max")
        fails = sum(v.get("failures", 0) for n in OC[panel]["outcomes"].values() for v in n.values() if isinstance(v, dict))
        M.add(PN[panel] + "Failures", str(fails), f"{panel} eval outcomes: solver/estimator failures, all cells")
        M.add(PN[panel] + "Decisions", str(OC[panel]["manifest"]["decisions"]), f"{panel} eval manifest")
        M.add(PN[panel] + "HoldingDays", f"{OC[panel]['manifest']['holding_days']:,}".replace(",", "{,}"), f"{panel} eval manifest")
        M.add(PN[panel] + "EvalHead", e["manifest"]["git_head"][:7], f"{panel} eval inference manifest")
    write("tab_b_r5.tex", table(
        "l l c c c c c r r c", ["", "method", "$\\ell$ [95\\% CI]", "Holm $p$", "tier", "excl.\\ crisis", "eq.\\ bound", "Gauss.", "$t_5$", "gap$_{t_5}$ [95\\% CI]"],
        rows, midrules=(4,),
        extra_header=["& & & & & & & \\multicolumn{3}{c}{R6 prediction of $\\ell$} \\\\", "\\cmidrule(lr){8-10}"]))
    rows = []
    for k, lab in [(f"{a}-{b} {c}", f"{a}$-${b}, {c}") for c in ("U", "C1") for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW"))] + \
                  [(f"ell {m} U", f"$\\ell$ {m}, U") for m in ("SC", "LW", "SPEC", "QIS")]:
        r = [lab]
        for pn in ("B1", "B2"):
            v = EV[pn]["as_specified_secondary"]["tests"][k]
            r += [ph(v["p_hac"]), ph(v["p_boot_b10"])]
        r += [ph(EV[pn]["family_variance"][k]["p_ewc"]) if not k.startswith("ell") else ph(EV[pn]["family_r5"][k.split()[1]]["p_ewc"]) for pn in ("B1", "B2")]
        rows.append(r)
    write("tab_app_b_asspec.tex", table(
        "l c c c c c c", ["test", "HAC", "boot.", "HAC", "boot.", "B1", "B2"], rows, midrules=(6,),
        extra_header=["& \\multicolumn{2}{c}{B1, as specified} & \\multicolumn{2}{c}{B2, as specified} & \\multicolumn{2}{c}{EWC $q=4$ (unadj.)} \\\\",
                      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}"]))
    nb = sum(EV["B2"]["as_specified_secondary"]["tests"][f"{a}-{b} {c}"]["p_boot_b10"] >= 0.05
             for c in ("U", "C1") for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW")))
    M.add("BTwoBootNoReject", str(nb), "B2 as-specified block bootstrap (b=10): variance contrasts not rejected at 5% (of 6)")
    V4 = json.loads((SIZE_DIR / "size_study_b_v4_confirm.json").read_text())
    M.add("SizeVFourWorstB", f"{100 * V4['worst_case']['T8817']['4']:.0f}", "size study v4 worst-case EWC q=4 size, T=8817 (%)")
    M.add("SizeVFourWorstBTwo", f"{100 * V4['worst_case']['T2100']['4']:.0f}", "size study v4 worst-case EWC q=4 size, T=2100 (%)")
    for nl, nm in (("N4gauss", "Gauss"), ("N4resid", "Resid")):
        M.add(f"SizeVFourLwS{nm}", f"{100 * V4['results']['T2100'][f'{nl}:LW-U_vs_S-U|delta']['ewc_q4']['size']['rate']:.0f}",
              f"size study v4 {nl}, LW-U vs S-U, T=2100, EWC q=4 size (%)")
    for pn in ("B1", "B2"):
        echo = [EV[pn]["family_r5"][m]["crisis_echo_excluded"]["ell"] for m in ("SC", "LW", "SPEC", "QIS")]
        M.add(PN[pn] + "EllEchoMin", f(min(echo), 2), f"{pn} crisis+echo-excluded ell, min"); M.add(PN[pn] + "EllEchoMax", f(max(echo), 2), "max")
        allell = [EV[pn]["family_r5"][m]["ell"] for m in ("SC", "LW", "SPEC", "QIS")]
        M.add(PN[pn] + "EllMin", f(min(allell), 2), f"{pn} ell, min"); M.add(PN[pn] + "EllMax", f(max(allell), 2), "max")
    shares = [ell_t5[m] / EV["B1"]["family_r5"][m]["ell"] for m in ("SC", "LW", "SPEC", "QIS")]
    M.add("BOneTfiveShareMin", f"{100 * min(shares):.0f}", "A5t ell / B1 eval ell, min (%)"); M.add("BOneTfiveShareMax", f"{100 * max(shares):.0f}", "max")
    eqc1 = [EV["B1"]["family_variance"][f"{a}-{b} C1"]["equivalence_bound"] for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW"))]
    M.add("BOneEqBCOneMin", f(min(eqc1)), "B1 C1 equivalence bounds, min"); M.add("BOneEqBCOneMax", f(max(eqc1)), "max")
    bb = EV["B2"]["bond_block_diagnostic"]["strategies"]
    for s, nm in (("S-U", "SU"), ("LW-U", "LwU"), ("LWZ-U", "LwzU"), ("QIS-U", "QisU")):
        M.add("BTwoBondNet" + nm, f(bb[f"n252 {s}"]["net_weight_low_vol_mean"], 2), f"B2 bond-block mean net weight n=252 {s}")
    stale = [x for s in bb.values() for x in s["top10_share_stale_over_10min"].values() if x is not None]
    M.add("BTwoStaleMax", pct(max(stale)), "B2 max share of sessions with last trade > 10 min before close, top-10 holdings (%)")
    M.add("PredEllLw", f(pred_ell["LW"], 2), "-log ratio of means, Study A A5 n=252"); M.add("PredEllQis", f(pred_ell["QIS"], 2), "same")
    M.add("PredEllSpec", f(pred_ell["SPEC"], 2), "same")

    # ------------------------------------------------------------------ Study B secondary material (appendix; descriptive or unadjusted)
    M.add("BTwoCalSU", f"{OC['B2']['outcomes']['252']['S-U']['calibration_ratio']:.0f}",
          "B2 eval outcomes n=252 S-U calibration ratio (realised / mean forecast variance)")
    for pn in ("B1", "B2"):
        M.add(PN[pn] + "EchoDays", str(EV[pn]["days_excluded_crisis_echo"]), f"{pn} eval inference.json days excluded (crisis + 252-session echo)")
    v1 = [pct(OC["B1"]["outcomes"]["252"][f"{s}-C1"]["ann_vol"]) for s in ("S", "LW", "SPEC", "QIS")]
    M.add("BOneVolCOneRange", v1[0] if len(set(v1)) == 1 else f"{min(v1, key=float)}--{max(v1, key=float)}",
          "B1 eval outcomes n=252 S/LW/SPEC/QIS-C1 annualised volatility (%), common value or range")
    tr1 = EV["B1"]["transfer_checks_r6"]
    out_ev = sum(not (tr1[f"{a}-{b} {c}"]["gap"][1] <= 0 <= tr1[f"{a}-{b} {c}"]["gap"][2])
                 for c in ("U", "C1") for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW")))
    M.add("BOneDeltaOutside", str(out_ev), "B1 eval inference.json transfer_checks_r6: Delta contrasts with prediction outside the 95% CI (of 6)")
    # (a) volatility and ell by window and constraint
    ST = ["S", "LW", "LWZ", "SPEC", "QIS"]
    rows, mids = [], []
    for panel in ("B1", "B2"):
        o = OC[panel]["outcomes"]
        for c in ("U", "C1", "C2"):
            for n in ("63", "126", "252", "504"):
                vol = [pct(o[n][f"{s}-{c}"]["ann_vol"]) if f"{s}-{c}" in o[n] else "---" for s in ST] + [pct(o[n]["EW"]["ann_vol"])]
                ell = [f(o[n][f"{s}-{c}"]["ell"], 2) if f"{s}-{c}" in o[n] else "---" for s in ST]
                sc = f(o[n]["SC-U"]["ell"], 2) if c == "U" and "SC-U" in o[n] else "---"
                lead = [panel if (c, n) == ("U", "63") else "", c if n == "63" else "", n]
                if n == "63" and rows:
                    mids.append(len(rows))
                rows.append(lead + vol + [ell[0], sc] + ell[1:])
    write("tab_app_b_windows.tex", table(
        "l l r rrrrrr rrrrrr", ["", "", "$n$"] + ST + ["EW"] + ["S", "SC"] + ST[1:], rows, midrules=tuple(mids),
        extra_header=["& & & \\multicolumn{6}{c}{annualised volatility (\\%)} & \\multicolumn{6}{c}{$\\ell$ (own forecast)} \\\\",
                      "\\cmidrule(lr){4-9}\\cmidrule(lr){10-15}"]))
    # (b) secondary contrasts at n = 252, unadjusted
    SEC = [("LWZ-S U", "LWZ$-$S, U"), ("QIS-LWZ U", "QIS$-$LWZ, U"), ("SPEC-LWZ U", "SPEC$-$LWZ, U"),
           ("LWZ-S C1", "LWZ$-$S, C1"), ("QIS-LWZ C1", "QIS$-$LWZ, C1"), ("SPEC-LWZ C1", "SPEC$-$LWZ, C1"),
           ("LW-S C2", "LW$-$S, C2"), ("QIS-LW C2", "QIS$-$LW, C2"), ("SPEC-LW C2", "SPEC$-$LW, C2"),
           ("QIS-EW U", "QIS$-$EW, U"), ("QIS-EW C1", "QIS$-$EW, C1"),
           ("QLIKE(EW) S-LW", "S$-$LW"), ("QLIKE(EW) QIS-LW", "QIS$-$LW"), ("QLIKE(EW) SPEC-LW", "SPEC$-$LW"), ("QLIKE(EW) LWZ-LW", "LWZ$-$LW")]
    rows = []
    for k, lab in SEC:
        r = [lab]
        for pn in ("B1", "B2"):
            v = EV[pn]["secondary_unadjusted"][f"n252 {k}"]
            est = v["diff"] if k.startswith("QLIKE") else v["delta"]
            r += [ci(est, v["ci_low"], v["ci_high"]), ph(v["p_ewc"])]
        rows.append(r)
    write("tab_app_b_sec.tex", table(
        "l c c c c", ["contrast", "estimate [95\\% CI]", "$p$", "estimate [95\\% CI]", "$p$"], rows, midrules=(11,),
        extra_header=["& \\multicolumn{2}{c}{B1} & \\multicolumn{2}{c}{B2} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}"]))
    # (c) portfolio descriptives at n = 252 (net of 5 bp) and EW common-target forecasts
    MET = [("turnover_one_way_monthly", "turnover", 2), ("enh", "eff.\\ holdings", 1),
           ("max_drawdown_5bp", "max.\\ drawdown", 2), ("net_wealth_5bp", "final wealth", 2)]
    rows, mids = [], []
    for panel in ("B1", "B2"):
        o = OC[panel]["outcomes"]["252"]
        if rows:
            mids.append(len(rows))
        for c in ("U", "C1"):
            for i, (key, lab, d) in enumerate(MET):
                vals = [f(o[f"{s}-{c}"][key], d) for s in ST] + [f(o["EW"][key], d)]
                rows.append([panel if (c, i) == ("U", 0) else "", c if i == 0 else "", lab] + vals)
            cst = json.loads((EVAL_DIR / f"2026-11-14-{panel.lower()}-eval" / "costs_appendix.json").read_text())
            assert cst["paths_npz_sha256"] == OC[panel]["manifest"]["paths_npz_sha256"]
            for bp in ("0bp", "20bp"):
                vals = [f(cst["costs"]["252"][f"{s}-{c}"][bp]["net_wealth"], 2) for s in ST] + [f(cst["costs"]["252"]["EW"][bp]["net_wealth"], 2)]
                rows.append(["", "", f"final wealth, {bp[:-2]} bp"] + vals)
        ewl = [f(o[f"EWforecast-{s}"]["ell"], 3) if f"EWforecast-{s}" in o else "---" for s in ST]
        rows.append(["", "", "$\\ell$, EW target"] + ewl + ["---"])
    write("tab_app_b_desc.tex", table("l l l rrrrrr", ["", "", ""] + ST + ["EW"], rows, midrules=tuple(mids)))

    # ------------------------------------------------------------------ development reference row (B1 1971-1989, A6 item 6)
    DEV = json.loads(DEV_PATH.read_text())
    assert DEV["period"] == "dev" and DEV["panel"] == "B1"
    src_d = "b1-dev2 inference_a6_r07.json (development period only)"
    rows, out_d = [], 0
    for c in ("U", "C1"):
        for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW")):
            v = DEV["family_variance"][f"{a}-{b} {c}"]
            pr = pred_delta[(a, b, c)]
            inside = v["ci_low"] <= pr <= v["ci_high"]
            out_d += not inside
            rows.append([c if a == "LW" else "", f"{a}$-${b}", f"{f(v['delta'])} [{f(v['ci_low'])}, {f(v['ci_high'])}]", v["tiers"]["label"],
                         sgn3(pr), "yes" if inside else "no"])
    rows_e, out_e = [], 0
    for m in ("SC", "LW", "SPEC", "QIS"):
        v = DEV["family_r5"][m]
        pr = pred_ell[m]
        inside = v["ci_low"] <= pr <= v["ci_high"]
        out_e += not inside
        rows_e.append(["U", m, f"{f(v['ell'])} [{f(v['ci_low'])}, {f(v['ci_high'])}]", v["tiers"]["label"], f(pr, 2) + f" / {f(ell_t5[m], 2)}",
                       ("yes" if inside else "no") + " / " + ("yes" if v["ci_low"] <= ell_t5[m] <= v["ci_high"] else "no")])
    write("tab_app_devref.tex", table("l l l l r l", ["", "statistic", "estimate [95\\% CI]", "tier", "prediction", "inside CI"], rows + rows_e, midrules=(6,)))
    M.add("DevDeltaOutside", str(out_d), src_d + ": Delta contrasts with prediction outside the 95% CI (of 6)")
    M.add("DevEllOutside", str(out_e), src_d + ": ell values with Gaussian prediction outside the 95% CI (of 4)")
    for m, nm in (("SC", "SC"), ("LW", "Lw"), ("SPEC", "Spec"), ("QIS", "Qis")):
        M.add(f"DevEll{nm}", f(DEV["family_r5"][m]["ell"], 2), src_d)
        M.add(f"DevEllEcho{nm}", f(DEV["family_r5"][m]["crisis_echo_excluded"]["ell"], 2), src_d + ": crisis-and-echo excluded")
    shr = [ell_t5[m] / DEV["family_r5"][m]["ell"] for m in ("SC", "LW", "SPEC", "QIS")]
    shr_e = [ell_t5[m] / DEV["family_r5"][m]["crisis_echo_excluded"]["ell"] for m in ("SC", "LW", "SPEC", "QIS")]
    M.add("AFivetShareMin", f"{100 * min(shr):.0f}", "A5t ell / development ell, min (%)"); M.add("AFivetShareMax", f"{100 * max(shr):.0f}", "max")
    M.add("AFivetShareEchoMin", f"{100 * min(shr_e):.0f}", "A5t ell / crisis-and-echo-excluded development ell, min (%)")
    M.add("AFivetShareEchoMax", f"{100 * max(shr_e):.0f}", "max")
    M.add("DevDays", f"{DEV['family_r5']['SC']['days']:,}".replace(",", "{,}"), src_d)

    # ------------------------------------------------------------------ size studies v1, v3, v6, v6x (appendix)
    S1 = json.loads((SIZE_DIR / "size_study_b.json").read_text())["results"]
    S3 = json.loads((SIZE_DIR / "size_study_b_v3_ewc.json").read_text())
    S6 = json.loads((SIZE_DIR / "size_study_b_v6_tiers.json").read_text())
    S6x = json.loads((SIZE_DIR / "size_study_b_v6x_exchange.json").read_text())

    def prng(vals):
        return f"{100 * min(vals):.1f}" if abs(min(vals) - max(vals)) < 5e-4 else f"{100 * min(vals):.1f}--{100 * max(vals):.1f}"
    v1 = lambda k, t: [S1[k][t]["hac_reject"]["rate"]] + [x["reject"]["rate"] for x in S1[k][t]["bootstrap"].values()]   # noqa: E731
    r3 = S3["results"]
    e3 = lambda T, fam, nulls: [r3[T][fam][k]["ewc"]["4"]["size"]["rate"] for k in nulls]   # noqa: E731
    h3 = lambda T, fam, nulls: [r3[T][fam][k]["hac_size"]["rate"] for k in nulls]   # noqa: E731
    dn = ["separate", "common", "portfolio", "regime"]
    en = ["E1_garch", "E1_portfolio", "E2_garch_rolling", "E2_portfolio_rolling", "E3_regime_rolling"]
    rowsA = [
        ["v1", "as specified$^a$", "$\\Delta$", "GARCH, separate volatility", prng(v1("separate_T8817", "var")), prng(v1("separate_T2100", "var"))],
        ["", "", "$\\Delta$", "GARCH, common volatility", prng(v1("common_T8817", "var")), prng(v1("common_T2100", "var"))],
        ["", "", "$\\ell$", "GARCH, true forecast", prng(v1("separate_T8817", "ell")), prng(v1("separate_T2100", "ell"))],
        ["v3", "HAC as specified", "$\\Delta$", "four synthetic nulls$^b$", prng(h3("T8817", "delta", dn)), prng(h3("T2100", "delta", dn))],
        ["", "EWC, $q=4$", "$\\Delta$", "four synthetic nulls$^b$", prng(e3("T8817", "delta", dn)), prng(e3("T2100", "delta", dn))],
        ["", "EWC, $q=4$", "$\\ell$", "five synthetic nulls$^b$", prng(e3("T8817", "ell", en)), prng(e3("T2100", "ell", en))],
    ]
    write("tab_app_size_a.tex", table("l l c l r r", ["study", "test", "stat.", "null", "$T=8{,}817$", "$T=2{,}100$"], rowsA, midrules=(3,)))
    wc = S3["selection"]["core_grid"]
    M.add("SizeVThreeWorstB", f"{100 * wc['T8817']['worst_case_size']['4']:.2f}", "v3 worst-case EWC q=4 size, T=8817 (%)")
    M.add("SizeVThreeWorstBTwo", f"{100 * wc['T2100']['worst_case_size']['4']:.1f}", "v3 worst-case EWC q=4 size, T=2100 (%)")
    M.add("SizeVOneSepMin", f"{100 * min(v1('separate_T8817', 'var') + v1('separate_T2100', 'var')):.0f}", "v1 separate-volatility rejection, min (%)")
    M.add("SizeVOneSepMax", f"{100 * max(v1('separate_T8817', 'var') + v1('separate_T2100', 'var')):.0f}", "max")
    port = [r3[T]["delta"]["portfolio"]["hac_size"]["rate"] for T in ("T8817", "T2100")]
    M.add("SizeVThreePortHacMin", f"{100 * min(port):.0f}", "v3 HAC size under the portfolio null, min (%)")

    def fam(S, T, key, cond):
        return [S["results"][f"{T}|L{b}"]["family_error"][key][cond]["rate"] for b in (21, 63, 250)]
    rowsB = []
    for nm, S, T in (("v6, rescaling", S6, "T2100"), ("", S6, "T8817"), ("v6x, exchangeability", S6x, "T2100"), ("", S6x, "T8817")):
        row = [nm, "$8{,}817$" if T == "T8817" else "$2{,}100$"]
        row += [prng(fam(S, T, "variance tier1", c)) for c in ("all", "crash_in", "crash_out")] + [prng(fam(S, T, "variance tier2", "all"))]
        if "r5 tier1" in S["results"][f"{T}|L21"]["family_error"]:
            row += [prng(fam(S, T, "r5 tier1", c)) for c in ("all", "crash_in", "crash_out")]
        else:
            row += ["---"] * 3
        rowsB.append(row)
    write("tab_app_size_b.tex", table("l r r r r r r r r", ["null", "$T$", "all", "crash in", "crash out", "tier 2, all", "all", "crash in", "crash out"], rowsB,
                                      midrules=(2,),
                                      extra_header=["& & \\multicolumn{4}{c}{variance family (6 tests)} & \\multicolumn{3}{c}{R5 family (4 tests)} \\\\",
                                                    "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}"]))
    allv = fam(S6, "T2100", "variance tier1", "all") + fam(S6, "T8817", "variance tier1", "all")
    allx = fam(S6x, "T2100", "variance tier1", "all") + fam(S6x, "T8817", "variance tier1", "all")
    allr = fam(S6, "T2100", "r5 tier1", "all") + fam(S6, "T8817", "r5 tier1", "all")
    M.add("FwerVarRescale", prng(allv), "v6 variance family tier-1 FWER, all resamples, range (%)")
    M.add("FwerVarExchange", prng(allx), "v6x same (%)")
    M.add("FwerRFive", prng(allr), "v6 R5 family tier-1 FWER, all resamples, range (%)")
    M.add("FwerVarMax", f"{100 * max(allv + allx):.1f}", "max of the two (%)")
    M.add("FwerRFiveBTwo", prng(fam(S6, "T2100", "r5 tier1", "all")), "v6 R5 family tier-1 FWER at T=2100 (B2 length), range (%)")
    M.add("FwerRFiveMax", f"{100 * max(allr):.1f}", "max (%)")
    d12 = []
    for S_ in (S6,):
        for T in ("T2100", "T8817"):
            for fam_ in ("variance", "r5"):
                for cond in ("all", "crash_in", "crash_out"):
                    d12 += [a - b for a, b in zip(fam(S_, T, f"{fam_} tier1", cond), fam(S_, T, f"{fam_} tier2", cond))]
    M.add("TierTwoGain", f"{100 * min(d12):.1f}--{100 * max(d12):.1f}", "v6: tier-1 minus tier-2 FWER, range over cells, families and crash conditions (points)")
    M.add("SizeSims", f"{S6['manifest']['n_sims_per_cell']:,}".replace(",", "{,}"), "v6 resamples per cell")
    M.add("SizeDevRows", f"{S6['manifest']['population']['rows']:,}".replace(",", "{,}"), "v6 population rows")

    # ------------------------------------------------------------------ B2 universe v3, panel v3, bond block
    V3 = json.loads(B2V3_PATH.read_text())
    PN = json.loads(B2PANEL_PATH.read_text())
    BB = json.loads(BOND_PATH.read_text())
    src_v3 = "provenance/data/b2_universe_2026-11-14_v3.json"
    reasons = list(V3["excluded"].values())
    n_act = sum(r.startswith("no regular-session trade") or r.startswith("stale") for r in reasons)
    n_cash = sum(r.startswith("cash-like") for r in reasons)
    assert n_act + n_cash == len(reasons)
    M.add("BTwoVThreeSha", V3["universe_sha256"][:8], src_v3)
    M.add("BTwoActivityExcl", str(n_act), src_v3 + ": no-trade and staleness exclusions")
    M.add("BTwoCashExcl", str(n_cash), src_v3 + ": cash-like exclusions")
    M.add("BTwoDupDropped", str(len(V3["dropped_as_duplicates"])), src_v3)
    M.add("BTwoDupWeekly", str(sum(v == "weekly" for v in V3["dropped_horizon"].values())), src_v3)
    M.add("BTwoValFailed", str(len(V3["validation_failed"])), src_v3)
    M.add("BTwoFamiliesVThree", str(len(V3["families"])), src_v3)
    M.add("BTwoNEtp", str(V3["p"] - V3["families"]["crypto"]), src_v3 + ": exchange-traded products (p minus crypto)")
    M.add("BTwoPanelSha", PN["panel_sha256"][:8], "provenance/data/b2_panel_2026-11-14_v3.json")
    M.add("BTwoT", f"{PN['T']:,}".replace(",", "{,}"), "panel v3 record")
    M.add("BTwoFirstDecision", PN["first_decision_with_full_504_warmup"], "panel v3 record")
    assert not V3["outcomes_computed"] and not PN["outcomes_computed"]
    M.add("BTwoLowVolN", str(len(BB["low_vol_products"])), "bond-block warm-up record")
    nets = [v["net_low_vol"] for k, v in BB["strategies"].items() if k.split()[1].split("-")[0] in ("S", "LW", "QIS")]
    M.add("BTwoBondMin", f(min(nets), 2), "bond-block record: net weight, S/LW/QIS, U/C1, n=252/503, min")
    M.add("BTwoBondMax", f(max(nets), 2), "max")
    for m, nm in (("S", "S"), ("LW", "Lw"), ("LWZ", "Lwz"), ("SPEC", "Spec"), ("QIS", "Qis")):
        M.add(f"BTwoBond{nm}", f(BB["strategies"][f"n252 {m}-U"]["net_low_vol"], 2), f"bond-block record: {m}-U n=252 net weight")

    # ------------------------------------------------------------------ EDA (development data only)
    E = json.loads(EDA_PATH.read_text())
    src_e = "eda 2026-11-14-dev-b2v3 results.json (development data only)"
    M.add("EdaHillBOne", f(E["Q1"]["B1"]["hill_k0.025"]["alpha"]["p50"], 1), src_e + ": median Hill alpha, B1, k=2.5%")
    M.add("EdaHillBTwo", f(E["Q1"]["B2"]["hill_k0.025"]["alpha"]["p50"], 1), src_e + ": median Hill alpha, B2 warm-up")
    M.add("EdaPersistBOne", f(E["Q2"]["B1"]["garch_persistence"]["p50"], 2), src_e + ": median GARCH persistence, B1")
    M.add("EdaLamMin", f(E["Q4"]["lambda1_share"]["p0"], 2), src_e + ": rolling lambda1/p, B1, min")
    M.add("EdaLamMax", f(E["Q4"]["lambda1_share"]["p100"], 2), src_e + ": max")
    M.add("EdaLagOne", f(E["Q2"]["B1"]["asset_lag1_autocorr"]["p50"], 2), src_e + ": median lag-1 autocorrelation, B1 industries")
    M.add("EdaVarRatio", f"{E['Q5']['B2']['max_over_min_variance']:,.0f}".replace(",", "{,}"), src_e + ": B2 max/min variance")
    a_, b_ = SUP["manifest"]["a6"]["alpha"], SUP["manifest"]["a6"]["beta"]
    M.add("SupGarchKurt", f"{3 * (1 - (a_ + b_) ** 2) / (1 - (a_ + b_) ** 2 - 2 * a_ ** 2):.1f}", "kurtosis of Gaussian GARCH(1,1), 3(1-(a+b)^2)/(1-(a+b)^2-2a^2), A6 parameters")

    # ------------------------------------------------------------------ Study H (amendment A7)
    words = {"H40": "Forty", "H42": "FortyTwo", "H32": "ThirtyTwo"}
    keys = {"H-a LW-S U": "LwS", "H-b ell LW U": "EllLw", "H-c ell SC U": "EllSc"}
    for panel, w in words.items():
        hi = json.loads((H_PATHS[panel] / "inference.json").read_text())
        ho = json.loads((H_PATHS[panel] / "outcomes.json").read_text())["manifest"]
        fam = hi["family_h"] if panel == "H40" else hi["family_h_statistics_unadjusted"]
        src_h = f"study_h {panel} inference.json"
        M.add(f"H{w}Decisions", str(ho["decisions"]), f"study_h {panel} outcomes manifest")
        M.add(f"H{w}FirstDecision", ho["first_decision"], f"study_h {panel} outcomes manifest")
        for k, nm in keys.items():
            v = fam[k]
            est = v.get("delta", v.get("ell"))
            M.add(f"H{w}{nm}", f(est), src_h + f": {k}")
            M.add(f"H{w}{nm}Lo", f(v["ci_low"]), src_h + f": {k} 95% CI low")
            M.add(f"H{w}{nm}Hi", f(v["ci_high"]), src_h + f": {k} 95% CI high")
            if panel == "H40":
                M.add(f"H{w}{nm}Holm", f(v["p_holm"], 3), src_h + f": {k} Holm p")
                M.add(f"H{w}{nm}Verdict", v["verdict"] + (f"; {v['reading']}" if v.get("reading") else ""), src_h)
                ce = v["crisis_echo_excluded"]
                M.add(f"H{w}{nm}Excl", f(ce["estimate"]), src_h + f": {k} crisis-and-echo excluded")
                M.add(f"H{w}{nm}ExclLo", f(ce["ci_low"]), src_h)
                M.add(f"H{w}{nm}ExclHi", f(ce["ci_high"]), src_h)
        if panel == "H32":
            lz = hi["descriptive_unadjusted"]["n252 LWZ-S U (target-mismatch reading, A7 item 7)"]
            M.add("HThirtyTwoLwzS", f(lz["delta"]), src_h + ": LWZ-S U, descriptive")
            M.add("HThirtyTwoLwzSLo", f(lz["ci_low"]), src_h)
            M.add("HThirtyTwoLwzSHi", f(lz["ci_high"]), src_h)
        if panel == "H40":
            M.add("HFortySe", f(fam["H-a LW-S U"]["se"], 3), src_h + ": H-a EWC standard error")
            tl = hi["tost_lw_s_c1"]
            M.add("HFortyTostDelta", f(tl["delta"]), src_h + ": LW-S C1")
            M.add("HFortyTostP", f(tl["p_tost"], 3), src_h + ": TOST p, margin 0.05")
            M.add("HTostMargin", f(tl["margin"], 2), src_h + ": TOST margin (A7 item 8)")
            d = hi["descriptive_unadjusted"]
            lz = d["n252 LWZ-S U (target-mismatch reading, A7 item 7)"]
            M.add("HFortyLwzS", f(lz["delta"]), src_h + ": LWZ-S U, descriptive")
            M.add("HFortyLwzSLo", f(lz["ci_low"]), src_h)
            M.add("HFortyLwzSHi", f(lz["ci_high"]), src_h)
            sp = d["n252 SPEC-LW U"]
            M.add("HFortySpecLw", f(sp["delta"]), src_h + ": SPEC-LW U, descriptive")
            M.add("HFortyEllQis", f(d["n252 ell QIS U"]["ell"]), src_h + ": ell QIS U, descriptive")
            ew = [d[f"n252 ell EWforecast {m}"] for m in ("S", "LW", "QIS", "SPEC")]
            M.add("HFortyEwEllMin", f(min(ew)), src_h + ": EW common-target ell, min")
            M.add("HFortyEwEllMax", f(max(ew)), src_h + ": max")
            M.add("HFortyExclDays", f"{hi['days_excluded_crisis_echo']:,}".replace(",", "{,}"), src_h + ": crisis-and-echo sessions excluded")
            M.add("HFortyHoldDays", f"{hi['days']:,}".replace(",", "{,}"), src_h + ": holding sessions")
            M.add("HFortyLwSEqBound", f(fam["H-a LW-S U"]["equivalence_bound"], 3), src_h + ": H-a equivalence bound")
            M.add("HFortyLwSAbs", f(fam["H-a LW-S U"]["companions"]["abs_scale"]), src_h + ": H-a companion Delta_abs")
            M.add("HRefNear", f(-0.024, 3), "A7 item 6: nearer end of the H-a reference range (quoted constant)")
            M.add("HRefFar", f(-0.047, 3), "A7 item 6: farther end of the H-a reference range (quoted constant)")
            M.add("BOneLwSSe", f(EV["B1"]["family_variance"]["LW-S U"]["se"], 4), "B1 eval inference.json: LW-S U EWC standard error")
            from scipy import stats as _st
            _q = _st.t.ppf(0.975, 4)
            _b1se = EV["B1"]["family_variance"]["LW-S U"]["se"]
            _ex = fam["H-a LW-S U"]["crisis_echo_excluded"]
            M.add("HSeRatio", f"{fam['H-a LW-S U']['se'] / _b1se:.1f}", src_h + ": H-a SE over B1 LW-S U SE")
            M.add("HSeRatioExcl", f"{(_ex['ci_high'] - _ex['ci_low']) / (2 * _q) / _b1se:.1f}",
                  src_h + ": crisis-excluded H-a SE (from its t(4) interval) over B1 SE")
            hd = d["H40 family statistics on H42 holding dates"]
            M.add("HFortyOnFortyTwoLwS", f(hd["H-a LW-S U"]), src_h + ": H40 LW-S on H42 dates")
            M.add("HFortyOnFortyTwoEllLw", f(hd["H-b ell LW U"]), src_h + ": H40 ell LW on H42 dates")
            M.add("HFortyOnFortyTwoEllSc", f(hd["H-c ell SC U"]), src_h + ": H40 ell SC on H42 dates")
            for k, nm in (("H-b ell LW U", "EllLw"), ("H-c ell SC U", "EllSc")):
                M.add(f"HForty{nm}CrisisShare", f(fam[k]["crisis_share_of_estimate"], 2), src_h + f": {k} crisis share")
            ll = d["n252 LWZ-LW U"]
            M.add("HFortyLwzLw", f(ll["delta"]), src_h + ": LWZ-LW U, descriptive")
            M.add("HFortyLwzLwLo", f(ll["ci_low"]), src_h)
            M.add("HFortyLwzLwHi", f(ll["ci_high"]), src_h)
            o = json.loads((H_PATHS[panel] / "outcomes.json").read_text())["outcomes"]
            for n, nm in (("63", "SixtyThree"), ("252", "TwoFiftyTwo")):
                for m, mn in (("S-U", "SU"), ("LW-U", "LwU"), ("LW-C1", "LwCOne"), ("EW", "Ew")):
                    M.add(f"HFortyVol{nm}{mn}", pct(o[n][m]["ann_vol"]), f"study_h H40 outcomes: n={n} {m} annualised vol")
    # ------------------------------------------------------------------ Study A scale cell (A7 items 15-19)
    SC = json.loads(SCALE_PATH.read_text())["cells"]
    src_s = "study_a_scale 2026-11-14-scale summary.json (2,000 reps)"
    B2I = json.loads((ROOT / "reports/runs/study_b/2026-11-14-b2-eval/inference.json").read_text())
    b2_implied = {c: -B2I["family_variance"][f"QIS-LW {c}"]["delta"] + B2I["secondary_unadjusted"][f"n252 QIS-LWZ {c}"]["delta"]
                  for c in ("U", "C1")}      # B2 implied LW-LWZ = (LW-QIS) + (QIS-LWZ)
    for c, cn in (("U", "U"), ("C1", "COne")):
        def implied(cell, a, b="LWZ"):
            mm = SC[cell]["methods"]
            return math.log((1 + mm[a][c]["dl_mean"]) / (1 + mm[b][c]["dl_mean"]))
        shift = implied("B2_n252", "LW") - implied("I_n252", "LW")
        M.add(f"ScaleShift{cn}", f(shift, 2), src_s + f": implied LW-LWZ, B2 profile minus D=I, n=252, {c}")
        M.add(f"ScaleShare{cn}", f"{100 * shift / b2_implied[c]:.0f}", src_s + f": share of B2's implied LW-LWZ ({b2_implied[c]:.3f})")
        M.add(f"ScaleQisLwzI{cn}", f(implied("I_n252", "QIS"), 2), src_s + f": implied QIS-LWZ at D=I, {c}")
        M.add(f"ScaleQisLwzBTwo{cn}", f(implied("B2_n252", "QIS"), 2), src_s + f": implied QIS-LWZ at B2 profile, {c}")
        M.add(f"ScaleSpecLwzI{cn}", f(implied("I_n252", "SPEC"), 2), src_s + f": implied SPEC-LWZ at D=I, {c}")
        M.add(f"ScaleSpecLwzBTwo{cn}", f(implied("B2_n252", "SPEC"), 2), src_s + f": implied SPEC-LWZ at B2 profile, {c}")
        for m, mn in (("LW", "Lw"), ("LWZ", "Lwz"), ("QIS", "Qis"), ("SPEC", "Spec")):
            M.add(f"ScaleDl{mn}BTwo{cn}", f(SC["B2_n252"]["methods"][m][c]["dl_mean"], 2), src_s + f": mean DL {m} {c} B2 profile n=252")
            M.add(f"ScaleDl{mn}I{cn}", f(SC["I_n252"]["methods"][m][c]["dl_mean"], 2), src_s + f": mean DL {m} {c} D=I n=252")

    # ------------------------------------------------------------------ Study H main table (same layout logic as B)
    HI = {k: json.loads((H_PATHS[k] / "inference.json").read_text()) for k in H_PATHS}
    VSHORT = {"replicated": "replicated", "contradicted": "contradicted", "not established": "n.e."}
    b1 = {"H-a LW-S U": EV["B1"]["family_variance"]["LW-S U"]["delta"],
          "H-b ell LW U": EV["B1"]["family_r5"]["LW"]["ell"], "H-c ell SC U": EV["B1"]["family_r5"]["SC"]["ell"]}
    LAB = {"H-a LW-S U": "H-a, LW$-$S ($\\Delta$)", "H-b ell LW U": "H-b, $\\ell_{\\mathrm{LW}}$", "H-c ell SC U": "H-c, $\\ell_{\\mathrm{SC}}$"}
    rows = []
    for k in ("H-a LW-S U", "H-b ell LW U", "H-c ell SC U"):
        v = HI["H40"]["family_h"][k]
        est = v.get("delta", v.get("ell"))
        comp = v["companions"]
        absg = sg(comp["abs_scale"]) if "abs_scale" in comp else "---"
        vd = VSHORT[v["verdict"]] + ("$^a$" if v.get("reading") == "uninformative (low precision)" else "")
        o42 = HI["H42"]["family_h_statistics_unadjusted"][k]; o32 = HI["H32"]["family_h_statistics_unadjusted"][k]
        rows.append([LAB[k], ci(est, v["ci_low"], v["ci_high"]), ph(v["p_holm"]), vd, absg, sg(comp["crisis_echo"]),
                     f(v["equivalence_bound"]), f(b1[k]), f(o42.get("delta", o42.get("ell"))), f(o32.get("delta", o32.get("ell")))])
    write("tab_h_main.tex", table(
        "l c c c c c c c c c", ["test", "H40 [95\\% CI]", "Holm $p$", "verdict", "$\\Delta_{\\mathrm{abs}}$", "crisis", "eq.\\ bound",
                               "B1", "H42", "H32"], rows,
        extra_header=["& & & & \\multicolumn{2}{c}{signs of companions} & & & \\multicolumn{2}{c}{sensitivity} \\\\",
                      "\\cmidrule(lr){5-6}\\cmidrule(lr){9-10}"]))
    # descriptive H contrasts at n = 252 (unadjusted) and tails
    d40 = HI["H40"]["descriptive_unadjusted"]
    rows = []
    for c in ("U", "C1"):
        for key, lab in ((f"n252 QIS-LW {c}", "QIS$-$LW"), (f"n252 SPEC-LW {c}", "SPEC$-$LW"), (f"n252 LWZ-LW {c}", "LWZ$-$LW"),
                         (f"n252 LWZ-S {c} (target-mismatch reading, A7 item 7)", "LWZ$-$S"), (f"n252 LW-EW {c}", "LW$-$EW")):
            v = d40[key]
            rows.append([c if lab == "QIS$-$LW" else "", lab, ci(v["delta"], v["ci_low"], v["ci_high"])])
    write("tab_app_h_sec.tex", table("l l c", ["", "contrast", "$\\Delta$ [95\\% CI]"], rows, midrules=(5,)))
    td = HI["H40"]["tail_diagnostics"]
    M.add("HFortyHillMin", f(min(v["hill_2.5pct"] for v in td.values()), 2), "study_h H40 inference.json: Hill (top 2.5%) of GMV returns, U, min")
    M.add("HFortyHillMax", f(max(v["hill_2.5pct"] for v in td.values()), 2), "max")
    M.add("HFortyTopShare", f(max(v["top1pct_share_of_sum_sq"] for v in td.values()), 2), "study_h H40 inference.json: top 1% share of sum of squares, max")
    # scale cell: calibration and prediction 18 at every n
    cal = {m: SC["B2_n252"]["calibration"][m]["U"]["ratio_of_means"] for m in ("LW", "LWZ", "QIS", "SPEC")}
    for m, nm in (("LW", "Lw"), ("LWZ", "Lwz"), ("QIS", "Qis"), ("SPEC", "Spec")):
        M.add(f"ScaleCal{nm}BTwoU", f(cal[m], 2), src_s + f": ratio of mean predicted to mean true variance, {m}, U, B2 profile, n=252")
        M.add(f"ScaleCal{nm}IU", f(SC["I_n252"]["calibration"][m]["U"]["ratio_of_means"], 2), src_s + f": same, D=I")
    PR = json.loads(SCALE_PATH.read_text())["prediction_item18"]
    ch = [PR[n][c]["change"] for n in PR for c in ("U", "C1")]
    assert all(PR[n][c]["holds"] and PR[n][c]["resolved_2mcse"] for n in PR for c in ("U", "C1"))
    M.add("ScaleChangeMin", f(min(ch), 2), src_s + ": item 18 change of paired LW-LWZ DL, min over n and constraint (all > 2 MCSE)")
    M.add("ScaleChangeMax", f(max(ch), 2), src_s + ": max")

    # ------------------------------------------------------------------ v1.1 appendix tables
    # (a) Study H40 by window and constraint (same layout as the Study B table)
    ST = ["S", "LW", "LWZ", "SPEC", "QIS"]
    o = json.loads((H_PATHS["H40"] / "outcomes.json").read_text())["outcomes"]
    rows, mids = [], []
    for c in ("U", "C1"):
        for n in ("63", "126", "252", "504"):
            vol = [pct(o[n][f"{s}-{c}"]["ann_vol"]) for s in ST] + [pct(o[n]["EW"]["ann_vol"])]
            ell = [f(o[n][f"{s}-{c}"]["ell"], 2) for s in ST]
            sc = f(o[n]["SC-U"]["ell"], 2) if c == "U" and "SC-U" in o[n] else "---"
            if n == "63" and rows:
                mids.append(len(rows))
            rows.append([c if n == "63" else "", n] + vol + [ell[0], sc] + ell[1:])
    write("tab_app_h_windows.tex", table(
        "l r rrrrrr rrrrrr", ["", "$n$"] + ST + ["EW"] + ["S", "SC"] + ST[1:], rows, midrules=tuple(mids),
        extra_header=["& & \\multicolumn{6}{c}{annualised volatility (\\%)} & \\multicolumn{6}{c}{$\\ell$ (own forecast)} \\\\",
                      "\\cmidrule(lr){3-8}\\cmidrule(lr){9-14}"]))
    # (b) scale cell: mean DL (MCSE) by population, n, method and constraint
    MS = ["S", "LW", "LWZ", "SPEC", "QIS", "ORC"]
    rows, mids = [], []
    for pop, lab in (("I", "$D=I$"), ("B2", "B2 profile")):
        for c in ("U", "C1"):
            for n in ("126", "252", "504"):
                mm = SC[f"{pop}_n{n}"]["methods"]
                cells = [("---" if mm[m][c]["defined"] == 0 else f"{mm[m][c]['dl_mean']:.2f}") for m in MS]
                if n == "126" and rows and c == "U":
                    mids.append(len(rows))
                rows.append([lab if (c, n) == ("U", "126") else "", c if n == "126" else "", n] + cells)
    write("tab_app_scale.tex", table("l l r rrrrrr", ["population", "", "$n$"] + MS, rows, midrules=tuple(mids)))
    smax = max(SC[k]["methods"][m][c]["dl_mcse"] for k in SC if not k.startswith("A3native")
               for m in MS for c in ("U", "C1") if SC[k]["methods"][m][c]["defined"])
    M.add("ScaleMcseMax", f(smax, 3), src_s + ": largest MCSE in the appendix table")
    SM = json.loads(SCALE_PATH.read_text())["manifest"]
    # (c) v1.1 run manifests
    hm = {k: json.loads((H_PATHS[k] / "outcomes.json").read_text())["manifest"] for k in H_PATHS}
    cols = [("H40", hm["H40"]), ("H42", hm["H42"]), ("H32", hm["H32"])]
    PNv = json.loads(B2PANEL_PATH.read_text())
    rows = [["Run id"] + [f"\\texttt{{{m['run_id']}}}" for _, m in cols] + [f"\\texttt{{{SM['run_id']}}}"],
            ["Started (UTC)"] + [m["started_utc"][:16].replace("T", " ") for _, m in cols] + [SM["started_utc"][:16].replace("T", " ")],
            ["Git commit"] + [f"\\texttt{{{m['git_head_at_start'][:7]}}}" + (" (clean)" if not m.get("dirty_files_at_start") else " (clean$^b$)" if all(
                x.startswith("?? reports/runs/study_h/") for x in m["dirty_files_at_start"]) else " (dirty)") for _, m in cols]
            + [f"\\texttt{{{SM['git_head_at_start'][:7]}}} (dirty$^a$)"],
            ["Tag at start"] + [", ".join(f"\\texttt{{{t}}}" for t in m["git_tags_at_start"] if t.startswith("hf-")) for _, m in cols] + ["---"],
            ["Protocol SHA-256"] + [f"\\texttt{{{m['protocol_sha256'][:12]}}}" for _, m in cols] + [f"\\texttt{{{SM['protocol_sha256'][:12]}}}$^a$"],
            ["Data SHA-256"] + [f"\\texttt{{{m['data_sha256'][:12]}}}" for _, m in cols] + [f"B2 panel \\texttt{{{PNv['panel_sha256'][:12]}}}"],
            ["Code files hashed"] + [str(len(m["code_sha256"])) for _, m in cols] + [str(len(SM["code_sha256"]))],
            ["Decisions / replications"] + [f"{m['decisions']:,}" for _, m in cols] + [f"{SM['reps_per_cell']:,} (stream {SM['stream']})"],
            ["Runtime"] + [f"{m['seconds']:.0f}~s" for _, m in cols] + [f"{SM['seconds']:.0f}~s ({SM['workers']} processes)"],
            ["Python / NumPy"] + [f"{m['python']} / {m['numpy']}" for _, m in cols] + [f"{SM['python']} / {SM['numpy']}"]]
    rows = [[c.replace(",", "{,}") if r[0] != "Tag at start" else c for c in r] for r in rows]
    write("tab_repro_v11.tex", table("l l l l l", ["", "H40", "H42", "H32", "scale cell"], rows))
    M.add("ScaleStream", str(SM["stream"]), src_s + ": random stream")
    M.add("ScaleReps", f"{SM['reps_per_cell']:,}".replace(",", "{,}"), src_s + ": replications per cell")

    # ------------------------------------------------------------------ output
    header ="% Generated by reports/paper/scripts/make_generated.py -- do not edit by hand.\n"
    write("macros.tex", header + "\n".join(M.lines) + "\n")
    print(f"wrote {len(M.lines)} macros and tables to {OUT}")
    for name, value, source in M.log:
        print(f"\\{name} = {value}    [{source}]")


if __name__ == "__main__":
    main()
