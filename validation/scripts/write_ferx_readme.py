#!/usr/bin/env python3
"""Regenerate validation/ferx/README.md from reports/*.json and mapping/tolerance files.
Every table is computed here, never hand-edited. Usage: write_ferx_readme.py REPO_ROOT"""
import collections
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
ferx = root / "validation/ferx"
report = json.loads((ferx / "reports/ferx_fixed_point_report.json").read_text())
sweeps = json.loads((ferx / "reports/ferx_precision_sweeps.json").read_text())
tol = json.loads((ferx / "tolerances.json").read_text())
known = json.loads((ferx / "known_findings.json").read_text())["findings"]
maps = {m["case"]: m for m in (json.loads(p.read_text()) for p in sorted((ferx / "cases").glob("*/mapping.json")))}


def md(headers, rows):
    """A GitHub-flavoured table; a `|` inside a cell or header is escaped so it cannot add a column."""
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    out = ["| " + " | ".join(esc(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


cases = list(maps)
cells = report["cells"]
inv = []
for c in cases:
    m = maps[c]
    cc = [x for x in cells if x["case"] == c]
    gated = m.get("gated", True)
    npass = sum(x["pass"] for x in cc)
    inv.append([f"`{c}`", m["tier"], "gated" if gated else "information arm", m.get("tolerance_class", "default"),
                len({x["point"] for x in cc}), len(cc), npass, len(cc) - npass,
                m["ferx_modification"] if "ferx_modification" in m else m["upstream"]["source"] if "source" in m["upstream"] else "none"])
worst = collections.defaultdict(float)
for x in cells:
    if x["pair"] == ["ferx", "mantra"] and x["gated"]:
        k = (x["quantity"], x["case"])
        worst[k] = max(worst[k], x["max_rel"])
gated_cases = [c for c in cases if maps[c].get("gated", True)]
key_q = [q for q in ("q_at_eta", "mode_eta", "score", "hessian", "laplace_subject", "objective_total_jitter_removed", "population_gradient", "observed_negative_hessian") if q in tol["tolerances"]]
agree = md(["case", *key_q], [[f"`{c}`", *[f"{worst[(q, c)]:.0e}" if (q, c) in worst else "-" for q in key_q]] for c in gated_cases] +
           [["**default tolerance**", *[f"{max(tol['tolerances'][q].get('rtol', 0), tol['tolerances'][q].get('atol', 0)):.0e}" for q in key_q]]])
t0 = collections.defaultdict(float)
for x in cells:
    if x["case"] == "tier0_random_slope" and x["pair"][1] == "analytic":
        t0[(x["quantity"], x["pair"][0])] = max(t0[(x["quantity"], x["pair"][0])], x["max_rel"])
t0q = sorted({k[0] for k in t0})
tier0 = md(["quantity (worst relative diff vs closed form)", "MANTRA", "FeRx"],
           [[q, f"{t0[(q, 'mantra')]:.1e}", f"{t0[(q, 'ferx')]:.1e}"] for q in t0q])
fd = md(["case", "step scale", "max rel Hessian error", "max abs score error"],
        [[r["case"], r["step_scale"], f"{r['max_rel_hessian_error']:.1e}", f"{r['max_abs_score_error']:.1e}"] for r in sweeps["fd_step_sweep"]])
ode = md(["arm", "tool", "quantity", "max rel error vs exact analytical twin"],
         [[r["arm"], r["tool"], r["quantity"], f"{r['max_rel_vs_analytical']:.1e}"] for r in sweeps["ode_solver_error"]])
arms = collections.defaultdict(dict)
for a in report["approximation_arms"]:
    arms[(a["case"], a["point"])][a["objective_id"]] = a["value"]
rows = []
for (case, point), v in sorted(arms.items()):
    if case in gated_cases and point == "perturbed_mode":
        rows.append([case, point, *[f"{v.get(k, float('nan')):.6f}" for k in ("focei_gauss_newton", "agq_exact_hessian_n3", "agq_exact_hessian_n5", "agq_exact_hessian_n9")]])
arm_tbl = md(["case", "point", "FOCEI Gauss-Newton", "AGQ n=3", "AGQ n=5", "AGQ n=9"], rows)
# Issue #222: the lower-Laplace objectives against FeRx's own methods.
LOWER_LABEL = {
    "fo_gaussian": ("FirstOrderGaussianContinuous", "FO emulation (FOCE formula at eta_hat = 0)"),
    "foce_conditional_gaussian": ("FirstOrderConditionalGaussianContinuous", "FOCE (interaction off)"),
    "focei_expected_curvature": ("LaplaceExpectedCurvatureContinuous", "FOCE-I (interaction on)"),
}
lower_cells = [c for c in report["cells"] if c["objective_id"] in LOWER_LABEL]
lower_summary = []
for oid, (mname, fname) in LOWER_LABEL.items():
    cs = [c for c in lower_cells if c["objective_id"] == oid]
    gated_cs = [c for c in cs if c["gated"]]
    known_cs = [c for c in gated_cs if not c["pass"] and c["known_finding"]]
    lower_summary.append([
        f"`{mname}`", fname, len({c["case"] for c in cs}), len(gated_cs),
        sum(c["pass"] for c in gated_cs), len(known_cs), sum(c.get("not_comparable", 0) > 0 for c in cs),
        f"{max((c['max_rel'] for c in gated_cs if c['pass']), default=float('nan')):.1e}",
    ])
lower_tbl = md(["MANTRA objective", "FeRx method", "cases", "gated cells", "passing", "known finding",
                "not comparable", "worst relative difference (passing cells)"], lower_summary)
lower_case_rows = []
by_case = collections.defaultdict(dict)
known_case = collections.defaultdict(set)
for c in lower_cells:
    if c["quantity"] == "subject_nll" and c["gated"]:
        prior = by_case[c["case"]].get(c["objective_id"], 0.0)
        by_case[c["case"]][c["objective_id"]] = max(prior, c["max_rel"])
        if not c["pass"] and c["known_finding"]:
            known_case[c["case"]].add(c["objective_id"])
for case, v in sorted(by_case.items()):
    lower_case_rows.append([case, *[(f"{v[k]:.1e}" + (" (known finding)" if k in known_case[case] else "")) if k in v else "n/a"
                                    for k in LOWER_LABEL]])
lower_case_tbl = md(["case", "FO (vs emulation)", "conditional FO (vs FOCE)", "expected curvature (vs FOCE-I)"],
                    lower_case_rows)
lower_errors = collections.defaultdict(set)
for e in report["evaluation_errors"]:
    if e.get("objective_id") in LOWER_LABEL:
        reason = e["reason"]
        kind = ("censored records" if "censored" in reason else
                "zero residual variance (a proportional error at a zero prediction)" if "variance" in reason and ("0" in reason or "Fisher weight" in reason) else
                "occasion-level random effects" if "occasion" in reason or "kappa" in reason or "not evaluated" in reason else reason[:100])
        lower_errors[(e["case"], kind)].add(LOWER_LABEL[e["objective_id"]][0])
# Issue #222: the method-axis calibration (`just ferx-lower-laplace-calibration`), when it has run.
lower_cal_path = ferx / "reports/calibration_lower_laplace_summary.json"
METHOD_LABEL = {"focei": ("expected-curvature Laplace", "FOCE-I"), "foce": ("conditional FO law", "FOCE"),
                "fo": ("FO law (naive control)", "none")}
if lower_cal_path.exists():
    lower_cal = json.loads(lower_cal_path.read_text())
    cal_rows = []
    order = {"focei": 0, "foce": 1, "fo": 2}
    for name, sc in sorted(lower_cal["scenarios"].items(), key=lambda kv: (kv[0].split("@")[0], order[kv[0].split("@")[1]])):
        base, method = name.split("@")
        for cell in sorted(sc["cells"], key=lambda c: (c["fitter"] != "mantra", c["generator"])):
            tool = (f"MANTRA {METHOD_LABEL[method][0]}" if cell["fitter"] == "mantra" else f"FeRx {METHOD_LABEL[method][1]}")
            for p, stats in cell["parameters"].items():
                if p.startswith("omega[") and p.split("[")[1].split(",")[0] != p.split(",")[1].rstrip("]"):
                    continue  # off-diagonal covariances: their relative errors are noise around small truths
                so, al = stats["successful_only"], stats["all_estimates"]
                if not so["n"] or not stats["truth"]:
                    continue
                rmse = so["rmse"] / abs(stats["truth"]) * 100
                cov = al.get("coverage_95_unconditional")
                cal_rows.append([base, cell["generator"], tool, p, f"{cell['success_probability']:.2f}", so["n"],
                                 f"{so['relative_bias_percent']:+.1f}", f"{rmse:.1f}",
                                 f"{cov['rate']:.2f}" if cov else "n/a"])
    lower_cal_tbl = md(["scenario", "generator", "fitter", "parameter", "success", "successful fits",
                        "bias % (successful)", "RMSE % (successful)", "95% coverage (unconditional)"], cal_rows)
    def _bias(name, fitter, generator, parameter):
        cell = next(c for c in lower_cal["scenarios"][name]["cells"] if c["fitter"] == fitter and c["generator"] == generator)
        return cell["parameters"][parameter]["successful_only"]["relative_bias_percent"]
    def _success(name, fitter, generator):
        return next(c for c in lower_cal["scenarios"][name]["cells"] if c["fitter"] == fitter and c["generator"] == generator)["success_probability"]
    lower_cal_findings = (
        f"On warfarin the expected-curvature term and FeRx's FOCE-I recover the proportional error within "
        f"{max(abs(_bias('warfarin_laplace@focei', f, g, 'PROP_ERR')) for f in ('mantra', 'ferx') for g in ('mantra', 'ferx')):.1f}% "
        f"and the conditional law and FeRx's FOCE within {max(abs(_bias('warfarin_laplace@foce', f, g, 'PROP_ERR')) for f in ('mantra', 'ferx') for g in ('mantra', 'ferx')):.1f}%, "
        f"while the FO law, the naive control, overstates it by {_bias('warfarin_laplace@fo', 'mantra', 'mantra', 'PROP_ERR'):+.0f}% "
        f"(its residual variance is read at the population prediction, so between-subject spread is absorbed as residual error). "
        f"On the Michaelis-Menten ODE both tools converge less often (MANTRA's expected-curvature fits {_success('mm_oral_ode@focei', 'mantra', 'mantra'):.2f} "
        f"on MANTRA's simulator, as its LaplaceContinuous fits did in the Laplace calibration), and every fitter that evaluates the model "
        f"exactly overstates the proportional error on FeRx's simulator "
        f"({_bias('mm_oral_ode@focei', 'mantra', 'ferx', 'PROP_ERR'):+.0f}% here, as for Laplace): the documented departure of that simulator "
        f"from FeRx's own model, not a property of the objective.")
else:
    lower_cal_tbl = "Not run yet (`just ferx-lower-laplace-calibration`)."
    lower_cal_findings = ""
# Issue #222: single-core timing (`just ferx-lower-laplace-timing`), when it has run.
timing_path = ferx / "reports/lower_laplace_timing.json"
if timing_path.exists():
    timing = json.loads(timing_path.read_text())
    TIMING_LABEL = {("laplace", "mantra"): "MANTRA LaplaceContinuous (rtr)", ("laplace", "ferx"): "FeRx laplace",
                    ("focei", "mantra"): "MANTRA expected-curvature Laplace (rtr)", ("focei", "ferx"): "FeRx FOCE-I",
                    ("foce", "mantra"): "MANTRA conditional FO law (trust region)", ("foce", "ferx"): "FeRx FOCE",
                    ("fo", "mantra"): "MANTRA FO law (trust region)",
                    # Issue #434: the affine case on MANTRA's own backend choice (matrix exponential).
                    ("laplace@default-backend", "mantra"): "MANTRA LaplaceContinuous (rtr), default backend"}
    timing_rows = []
    for r in timing["rows"]:
        status = (f"failed: {r.get('reason', '')[:60]}" if r["failed"] else ("converged" if r["converged"] else "not converged"))
        timing_rows.append([r["case"], TIMING_LABEL[(r["method"], r["tool"])], f"{r['median_wall_seconds']:.2f}",
                            "" if r["failed"] else r["iterations"], status,
                            "" if r.get("gap_to_best_nats") is None else f"{r['gap_to_best_nats']:.2g}"])
    timing_tbl = md(["case", "arm", "median wall (s, 1 thread)", "iterations (own unit)", "outcome",
                     "gap to the better tool, same objective (nats)"], timing_rows)
else:
    timing_tbl = "Not run yet (`just ferx-lower-laplace-timing`)."
lower_err_tbl = md(["case", "refused objectives", "reason"],
                   [[case, ", ".join(f"`{o}`" for o in sorted(objs)), kind] for (case, kind), objs in sorted(lower_errors.items())]) if lower_errors else "none"
import glob
raw = collections.defaultdict(dict)
for f in sorted(glob.glob(str(ferx / "reports/*.rows.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        if r["objective_id"] == "laplace_exact_hessian_n1" and r["quantity"] in ("objective_total", "objective_total_jitter_removed") \
                and r["tool"] in ("mantra", "ferx") and r["value"] is not None:
            raw[(r["case"], r["point"], r["quantity"])][r["tool"]] = r["value"]
jw = collections.defaultdict(lambda: collections.defaultdict(float))
for (c, p, q), v in raw.items():
    if len(v) == 2:
        jw[c][q] = max(jw[c][q], abs(v["mantra"] - v["ferx"]) / max(1.0, abs(v["mantra"])))
jit_tbl = md(["case", "raw FeRx agq n=1 total", "jitter removed", "reduction"],
             [[f"`{c}`", f"{jw[c]['objective_total']:.1e}", f"{jw[c]['objective_total_jitter_removed']:.1e}",
               f"{jw[c]['objective_total'] / max(jw[c]['objective_total_jitter_removed'], 1e-16):.0f}x"] for c in sorted(jw)
              # A case where either total is unavailable for every point has no ratio to state.
              if {"objective_total", "objective_total_jitter_removed"} <= set(jw[c])
              and c != "tier0_random_slope" and c not in {t["case"] for f in known for t in f["targets"] if "objective_total" in t.get("quantities", f.get("quantities", []))}])
oracle = json.loads((ferx / "reports/mm_ode_oracle.json").read_text())
mm_tbl = md(["MANTRA stepper", "point", "max rel error of Q vs DOP853", "wall s (full eval)"],
            [[a["method"], a["point"], f"{a['max_relative_error_of_q']:.1e}", a["wall_seconds"]] for a in oracle["mantra_solver_arms"]])
mm_arm = md(["arm", "point", "MANTRA Q error", "FeRx Q error"],
            [[arm, pt, f"{v['mantra']:.1e}", f"{v['ferx']:.1e}"] for arm, d in oracle["max_relative_error_of_q"].items() for pt, v in d.items()])
mm_der = md(["arm", "tool", "score error at mode points", "Hessian error at mode points"],
            [[arm, t, f"{v['score']:.1e}", f"{v['hessian']:.1e}"] for arm, d in oracle["max_relative_error_of_derivatives_at_mode_points"].items() for t, v in d.items()])
scatter = md(["coordinate", "MANTRA exact", *[f"FeRx FD h={h}" for h in sweeps["chart_fd_scatter"][0]["ferx_fd_by_step"]]],
             [[r["coordinate"], f"{r['mantra_exact']:.6f}", *[f"{v:.6f}" for v in r["ferx_fd_by_step"].values()]] for r in sweeps["chart_fd_scatter"]])
errs = md(["case", "point", "tool", "reason"], [[f"`{e['case']}`", e["point"], e["tool"], e["reason"][:160]] for e in report["evaluation_errors"]])
rej = json.loads((ferx / "rejected_ports.json").read_text())["rejected"]
rej_tbl = md(["upstream fixture", "tier", "why it is not ported"], [[f"`{r['upstream']}`", r["tier"], r["reason"]] for r in rej])
bq = json.loads((ferx / "reports/bloq_oracle.json").read_text())
bloq_tbl = md(["case", "point", "censored fraction", "MANTRA Q error vs oracle", "FeRx Q error vs oracle"],
              [[f"`{r['case']}`", r["point"], f"{r['censored_fraction']:.0%}", f"{r['mantra']:.1e}", f"{r['ferx']:.1e}"] for r in bq["q_error_vs_oracle"]])
cdf_tbl = md(["z", "Phi exact", "relative error of FeRx Phi (erf, A&S 7.1.26)", "error in -ln Phi (nats)"],
             [[r["z"], f"{r['phi_exact']:.2e}", f"{r['relative_error_phi']:.1e}", f"{r['nll_error_nats']:.1e}"] for r in bq["normal_cdf_replica"]])
agq = json.loads((ferx / "reports/agq_audit.json").read_text())["results"]
def _agq_cell(r, nodes):
    arm = r.get("mantra_agq", {}).get(str(nodes), {})
    return f"{arm['total_error']:+.2e}" if "total_error" in arm else "n/a"


agq_tbl = md(["case", "point", "q", "oracle floor", "MANTRA n=1", "MANTRA n=3", "MANTRA n=5", "MANTRA n=9",
              "FeRx n=1 (jitter removed)", "FeRx n=3", "FeRx n=5", "FeRx n=9", "MANTRA n=1 worst subject"],
             [[f"`{r['case']}`", r["point"], r["q"], f"{r['oracle_convergence_total']:.0e}", f"{r['mantra_total_error']:+.2e}",
               _agq_cell(r, 3), _agq_cell(r, 5), _agq_cell(r, 9),
               f"{r['ferx_total_error']['laplace_exact_hessian_n1_jitter_removed']:+.2e}", f"{r['ferx_total_error']['agq_exact_hessian_n3']:+.2e}",
               f"{r['ferx_total_error']['agq_exact_hessian_n5']:+.2e}", f"{r['ferx_total_error']['agq_exact_hessian_n9']:+.2e}",
               f"{r['max_abs_subject_laplace_error']:.1e}"] for r in agq])
bench_path = ferx / "reports/optimizer_benchmark.json"
bench_section = ""
if bench_path.exists():
    bench = json.loads(bench_path.read_text())
    parts = []
    for case in dict.fromkeys(r["case"] for r in bench["rows"]):
        trs = []
        for r in (x for x in bench["rows"] if x["case"] == case):
            if r["failed"]:
                trs.append([r["tool"], f"`{r['optimizer']}`", "failed", "-", "-", "-", "-", r["reason"][:70]])
            else:
                trs.append([r["tool"], f"`{r['optimizer']}`", "yes" if r["converged"] else "no", r["iterations"], r.get("objective_evaluations", "-"),
                            f"{r.get('wall_seconds_net_of_fixed', r['wall_seconds']):.2f}", f"{r['gap_to_best_nats']:.1e}" if r.get("gap_to_best_nats") is not None else "-", ""])
        parts.append(f"**`{case}`**\n\n" + md(["tool", "optimizer", "converged", "outer iterations", "objective evaluations", "wall s", "gap to best (nats)", "note"], trs))
    fastest = []
    for case in dict.fromkeys(r["case"] for r in bench["rows"]):
        cells = [case]
        for tool in ("mantra", "ferx"):
            ok = [r for r in bench["rows"] if r["case"] == case and r["tool"] == tool and not r["failed"] and r["converged"]
                  and r.get("gap_to_best_nats") is not None and r["gap_to_best_nats"] <= 1e-3]
            if ok:
                b = min(ok, key=lambda r: r.get("wall_seconds_net_of_fixed", r["wall_seconds"]))
                cells.append(f"`{b['optimizer']}`: {b.get('wall_seconds_net_of_fixed', b['wall_seconds']):.2f} s, {b['iterations']} it")
            else:
                cells.append("none within 1e-3 nats before the timeout")
        fastest.append(cells)
    fastest_tbl = md(["case", "MANTRA fastest converged arm within 1e-3 nats of best", "FeRx fastest converged arm within 1e-3 nats of best"], fastest)
    gap_rows = []
    for case in dict.fromkeys(r["case"] for r in bench["rows"] if r["case"].endswith("_ode_laplace") or r["case"].endswith("_ode")):
        def wall(tool, opt):
            m = [r for r in bench["rows"] if r["case"] == case and r["tool"] == tool and r["optimizer"] == opt and not r["failed"]]
            return m[0]["wall_seconds"] if m else None
        fx = wall("ferx", "nlopt_lbfgs")
        for opt in ("rtr", "rtr@adaptive+predictor", "lbfgs", "rtr@default-backend", "lbfgs@default-backend"):
            w = wall("mantra", opt)
            if w and fx:
                gap_rows.append([case, f"`{opt}`", f"{w:.2f}", f"{fx:.2f}", f"{w / fx:.2f}x"])
    gap_tbl = md(["case", "MANTRA arm", "MANTRA raw wall s", "FeRx `nlopt_lbfgs` wall s", "MANTRA / FeRx"], gap_rows) if gap_rows else ""
    bench_section = ("\n## Optimizer comparison (single core)\n\n![Optimizer benchmark](assets/optimizer_benchmark.png)\n\n"
                     f"Protocol: {bench['protocol']['threads']} thread, median of up to {bench['protocol']['repeats']} runs (1 for the ODE case), start values from the case's declared initial point; "
                     "MANTRA runs `mantra fit --optimizer O --threads 1 --max-iterations 300 --no-uncertainty`, FeRx runs `fit` with `method = laplace`, `n_agq = 1`, the named optimizer, "
                     "`maxiter = 300`, `threads = 1`, and a dense Omega (`block_omega`) because MANTRA always estimates a full Omega. Final parameters of every arm are re-scored by MANTRA's exact "
                     "one-node Laplace objective, so the gap column compares like with like. Iteration counts are each tool's own outer iterations, not the same unit; wall time for MANTRA is net of the "
                     "fixed cost of a one-iteration run (startup, evaluation and report writing), FeRx's is its raw process time. Failed arms are rows, not omissions. Runs are capped at "
                     f"{bench['protocol'].get('timeout_seconds', 900)} s (the ODE cases used 180 s, because several MANTRA optimizers are known to be slow on ODEs and only the fast arms are of interest); a timeout is a recorded failure.\n\n"
                     "**Fastest converged arm per tool**\n\n" + fastest_tbl + "\n\n"
                     "**ODE cases: raw process wall against FeRx's `nlopt_lbfgs`** (same one thread; the tables below report MANTRA net of its fixed one-iteration cost, this one does not)\n\n" + gap_tbl + "\n\n"
                     "Reading and caveats: FeRx's `bfgs` and `lbfgs` both resolve to its `nlopt_lbfgs` (identical rows), and its `trust_region` refuses the Laplace objective"
                     + (" by name (`E_OPTIMIZER_AGQ`: its gradient is the FOCE closed form), so it is left out of the arms (issue #434). "
                        "Arms named `@default-backend` (issue #434) run the affine ODE case on MANTRA's own backend choice, the matrix exponential, beside the forced integrator. "
                        if "ferx_excluded" in bench["protocol"] else ". ") +
                     "MANTRA's `natural-gradient` and `fisher` hit the 300-iteration cap unconverged on every case (up to 13 nats above the best on warfarin). "
                     "`joint-simultaneous` is the cheapest MANTRA arm per fit but counts one evaluation (its closure is not an iterate-by-iterate objective call) and did not converge on the Michaelis-Menten case. "
                     "On the ODE cases FeRx runs at `ode_reltol = 1e-8`, `ode_abstol = 1e-10`, matched to MANTRA's fixed 1e-8; FeRx's own default is 1e-4/1e-6, and one extra arm (`nlopt_lbfgs@default-tol`) shows what that tolerance alone is worth (see the ODE gap table below). "
                     "MANTRA's `euclidean` is the only arm that reaches the cap on the ODE cases (Michaelis-Menten). "
                     "FeRx's looser stopping criteria leave it up to 2e-3 nats above the optimum on `two_cpt_iv` (and 0.03-0.3 nats for `bobyqa`), which is why the gap column matters. "
                     "Iteration counts are not the same unit, and FeRx's per-call analytic gradient path is much cheaper per evaluation than MANTRA's exact implicit closure; this is a cost comparison of two different algorithms, not of one algorithm in two languages.\n\n" + "\n\n".join(parts) + "\n")
par_path = ferx / "reports/parallel_efficiency.json"
par_section = ""
if par_path.exists():
    par = json.loads(par_path.read_text())
    ptables = []
    for case in dict.fromkeys(r["case"] for r in par["rows"]):
        trs = []
        for r in (x for x in par["rows"] if x["case"] == case):
            if r["failed"]:
                trs.append([r["tool"], f"`{r['optimizer']}`", r["threads"], "failed", "-", "-", "-", "-"])
                continue
            trs.append([r["tool"], f"`{r['optimizer']}`", r["threads"], f"{r['wall_seconds']:.2f}", f"{r.get('speedup', float('nan')):.2f}",
                        f"{r.get('efficiency', float('nan')):.2f}",
                        f"{r['karp_flatt_serial_fraction']:.3f}" if r.get("karp_flatt_serial_fraction") is not None else "-",
                        f"{r['lpt_speedup_ceiling']:.2f}" if r.get("lpt_speedup_ceiling") is not None else "-"])
        ptables.append(f"**`{case}`** ({par['protocol']['subjects'][case]} subjects)\n\n" +
                       md(["tool", "optimizer", "threads", "wall s", "speedup", "efficiency", "Karp-Flatt serial fraction", "imbalance ceiling"], trs))
    inv_rows = [[x["case"], x["tool"], f"`{x['optimizer']}`",
                 "not comparable (an arm failed)" if not x["comparable"] else ("bit-identical" if x["bitwise_identical"] else
                 f"differs (max |diff| {x['max_abs_difference']:.1e})" if "max_abs_difference" in x else f"differs ({x['distinct_fit_documents']} distinct fit documents)")]
                for x in par["invariance"]]
    heavy = []
    for case in dict.fromkeys(r["case"] for r in par["per_subject"]):
        for tool in ("mantra", "ferx"):
            ps = [r["wall_seconds"] for r in par["per_subject"] if r["case"] == case and r["tool"] == tool and r["wall_seconds"]]
            if ps:
                heavy.append([case, tool, len(ps), f"{max(ps) / sum(ps):.3f}", f"{max(ps) / min(ps):.1f}x", f"{sum(ps):.2f}"])
    par_section = ("\n## Parallel efficiency (MANTRA vs FeRx)\n\n![Parallel efficiency](assets/parallel_efficiency.png)\n\n"
                   f"Protocol: threads {par['protocol']['threads']}, median of {par['protocol']['repeats']} interleaved repeats, process wall clock, start values from the case's initial point, "
                   "the same arms and tolerances as the single-core comparison (FeRx at `ode_reltol = 1e-8`, `ode_abstol = 1e-10`). "
                   f"Host: {par['protocol']['host']}. Speedup is each arm's own one-thread wall over its wall at T threads; efficiency is speedup / T. "
                   "The Karp-Flatt column is the serial fraction the observed speedup implies, `(1/S - 1/T) / (1 - 1/T)`. "
                   "The imbalance ceiling schedules each subject's measured one-iteration cost (1 thread) onto T workers longest-first and reports `sum(cost) / makespan`: "
                   "the speedup a perfect per-subject scheduler could reach on one parallel phase. The cohorts are small, so the ceiling, not Amdahl's law alone, bounds the speedup. "
                   "A one-iteration cost is a proxy for the whole fit.\n\n" + "\n\n".join(ptables) + "\n\n"
                   "**Per-subject imbalance (one iteration, 1 thread)**\n\n" +
                   md(["case", "tool", "subjects", "heaviest subject share of total", "heaviest / lightest", "sum of per-subject wall s"], heavy) + "\n\n"
                   "**Thread invariance of the final result.** MANTRA's fit document (timing fields removed) is compared bit for bit across the thread counts above; FeRx's objective and "
                   "parameters are compared as observed.\n\n" + md(["case", "tool", "optimizer", "across threads " + str(par["protocol"]["threads"])], inv_rows) + "\n\n"
                   "R parity: `bindings/r` exposes neither `rtr_curvature` nor `eta_predictor`, so the `rtr@adaptive+predictor` rows are reachable only through the CLI and the Rust API.\n")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ferx_readme_stage2 as st2  # noqa: E402

iov_diag_path = ferx / "reports/iov_gradient_diagnostic.json"
iov_section = ""
if iov_diag_path.exists():
    diag = json.loads(iov_diag_path.read_text())
    iov_section = ("\n### Occasion (IOV) population gradient and Hessian\n\n"
                   "MANTRA's `ferx_fixed_point` example reports, for an occasion model, the population gradient of `population_occasion_laplace_nll_closure` (exact conditional term plus a central finite "
                   "difference of the Laplace log-determinant, step 1e-4, taken along the implicit-function-theorem mode path with no mode re-solve; the pre-#257 default re-solved the modes) and the observed Hessian as a central finite difference of that gradient (`hessian_source = central_fd_of_occasion_gradient`). "
                   "FeRx's counterpart is its chart finite difference of the objective. They are compared at the `init_mode` point of each IOV case in the chart `[log fixed; log residual; omega_log_cholesky; pi_log_cholesky]`. "
                   "To say which side a disagreement belongs to, `iov_gradient_diagnostic.py` uses a reference that involves neither gradient, a fourth-order finite difference of MANTRA's own objective along each coordinate, "
                   "and recomputes MANTRA's gradient with the log-determinant candidate, step and conditional-mode tolerance varied:\n\n" +
                   md(["case", "MANTRA gradient setting", "max abs error vs MANTRA objective FD", "worst coordinate", "max abs gap to FeRx chart FD"],
                      [[f"`{c['case']}`", x["setting"], f"{x['max_abs_error_vs_objective_fd']:.2e}", f"`{x['worst_coordinate']}`", f"{x['max_abs_difference_to_ferx_chart_fd']:.2e}"]
                       for c in diag["cases"] for x in c["settings"]]) + "\n\n"
                   "On `warfarin_iov` and `warfarin_iov_uneven` the pre-#257 re-solved-mode default was off by 5.4e-3 on one Omega coordinate: the error grows as the log-determinant step shrinks (1/step) and disappears with a larger step or a tighter "
                   "mode tolerance, so it was mode-solve noise divided by the step. The default now differences `log det H_xx` along `(e_c, dx_hat/dtheta_c)` with no re-solve, which leaves the mode tolerance only as a fixed bias of the base point: "
                   "it agrees with MANTRA's objective finite difference to 2.3e-6 or better at every step tried (1e-5 to 1e-3, default mode tolerance) on all three cases (issue #257, fixed). "
                   "On `warfarin_iov_bloq` MANTRA's gradient agrees with its own objective's "
                   "finite difference to rounding at every setting. At the old FeRx pin its chart difference was 3.5e-4 away, which was FeRx's censored CDF (then the known finding `ferx-censored-normal-cdf-erf-polynomial`, resolved upstream by the 2026-12-16 repin; the table above is the current pin's).\n")

cal_section = st2.calibration_section(ferx, md)
ms_section = st2.multistart_section(ferx, md)
scale_section = st2.scaling_section(ferx, md)
eff_section = st2.efficiency_section(ferx, md)
conclusions = st2.conclusions_section(ferx, md)
finds = "\n".join(f"- **`{f['id']}`** ({'; '.join(t['case'] + ': ' + ', '.join(t['points']) for t in f['targets'])}): {f['summary']}" for f in known)

readme = f"""# FeRx cross-validation of `LaplaceContinuous` (issue #23)

**Status: complete for the declared scope.** Fixed-point gates for Tiers 0-6 (closed form, FeRx warfarin anchors, linear PK ladder, nonlinear/lag/covariate cases, event semantics,
IOV/occasions including a correlated kappa block, censoring, a two-endpoint model), the AGQ audit, the single-core optimizer and parallel-efficiency comparisons, a 250-replicate
cross-generator calibration, a shared multi-start grid and Tier 7 scaling with peak memory. This README is generated by
`validation/scripts/write_ferx_readme.py` from `reports/*.json`; do not hand-edit the tables.

Scope decision (see #23): FeRx-first, like-for-like on the **exact one-node Laplace** objective
(`laplace_exact_hessian_n1`). FeRx's Gauss-Newton FOCEI (`focei_gauss_newton`) and AGQ
(`agq_exact_hessian_nK`) values are separate, labelled arms and never pooled with it. MANTRA is not
trying to reproduce FeRx's estimator or endpoint catalog.

![Fixed-point agreement](assets/ferx_fixed_point_agreement.png)

## What is compared

At identical natural-scale parameters and identical subject etas (MANTRA's eta, passed to FeRx), both
tools report: `Q_i(eta)`, conditional score and Hessian, own conditional mode and its status, per-subject
Laplace term, total objective, population gradient and fixed-effect observed negative Hessian.
FeRx exposes no exact conditional Hessian, score, population gradient or observed Hessian, so those are
finite differences of its own `individual_nll` / `agq_population_nll` (rows say so); MANTRA's are exact.
FeRx drops `(n_obs + q)/2 * log(2 pi)` per subject; the runner adds it back and records the offset.

## Case inventory

{md(["case", "tier", "role", "tolerance class", "points", "cells", "pass", "fail", "FeRx file modification"], inv)}

Each `cases/<case>/mapping.json` declares the semantic port (parameters, omega/sigma form, record and event
mapping, ODE handling, normalization, upstream commit and file SHA-256).

## Tier 0: closed-form control

`y_ij = 1 + (MU + eta_i) t_j + eps_ij` as a one-state ODE with a unit bolus. The conditional density is
exactly Gaussian, so the Laplace term equals the exact marginal.

{tier0}

## Agreement at fixed points (Tiers 1-3, FeRx vs MANTRA, worst relative difference)

{agree}

## Precision sweeps behind the tolerances

FeRx finite-difference step sweep of its conditional Hessian (default scale 0.5; noise-limited on the three-compartment kernel,
which therefore runs at scale 2.0):

{fd}

ODE solver error against the exact analytical-kernel twin. The warfarin ODE is affine in its states, and at the pinned
ferx-core f636379 FeRx's `ode_method = auto` resolves to its exact linear route for it (`OdeSpec::effective_solver_opts`;
a degree-13 Pade matrix exponential, `crates/ferx-model/src/ode/linear.rs`), so no FeRx tolerance enters either arm: the
gated file's `ode_reltol=1e-11`, `ode_abstol=1e-13` and the verbatim file's FeRx default (1e-4/1e-6) give the same rows.
MANTRA's rows are its integrator at a fixed rtol 1e-8:

{ode}

## Approximation arms (not gated)

Objective values on the same convention at `perturbed_mode`. The linear Tier 0 case cannot separate these;
the warfarin cases show how far Gauss-Newton FOCEI and higher-node AGQ sit from one-node Laplace.

{arm_tbl}

## Lower-Laplace objectives against FeRx's own methods (issue #222, gated)

MANTRA's three named lower-Laplace objectives (`docs/lower-laplace.md`) are scored at every point and
held to FeRx's own subject terms (`ferx_core::stats::likelihood::foce_subject_nll`). Each tool uses its
own conditional mode and FeRx its own Jacobian there; FeRx's values get `n_obs/2 ln 2 pi` added back.
FeRx has no FO method, so MANTRA's FO law is compared with an *emulation*: FeRx's FOCE formula at
`eta_hat = 0` with the eta Jacobian at zero. FeRx's analytic Jacobian
(`ferx_core::sens::provider::subject_eta_jacobian`) existed for every case. Had it been missing,
the cell would be reported as not comparable and not gated.
The tolerances are set at five times the worst measured difference or more: the conditional-mode
tolerance for FOCE and FOCE-I, rounding for FO, solver error on the ODE classes. The one case beyond
them is the documented FeRx cold-start wrong-basin finding, whose FOCE and FOCE-I terms read FeRx's
wrong mode.
The verifier's negative controls include FOCE and FOCE-I swapped, an interaction flag read the
wrong way round.

![Lower-Laplace agreement](assets/ferx_lower_laplace.png)

{lower_tbl}

Worst relative difference of the subject terms per case (gated cells):

{lower_case_tbl}

MANTRA refusals (censored records and occasion-level plans are outside these objectives' declared
scope; every such case is listed, never skipped):

{lower_err_tbl}

### Recovery by method (calibration, issue #222)

`just ferx-lower-laplace-calibration` reuses the cross-generator calibration on three scenarios:
warfarin, its block-Omega twin, and the Michaelis-Menten ODE. It runs 250 replicates per generator
(MANTRA's and FeRx's simulators), each fitted from the perturbed start by MANTRA's named objective
and by FeRx's own method of that kind. FeRx has no FO method, so the FO arm is MANTRA's alone: the
naive first-order control the other methods are judged against. Each fit is re-scored under MANTRA's
named objective at its final parameters, and every replicate stays in the denominators.
The censored and occasion scenarios are not on this axis, because they are outside these
objectives' declared scope.

{lower_cal_findings}

{lower_cal_tbl}

### Single-core timing by method (issue #222)

`just ferx-lower-laplace-timing` fits the optimizer benchmark's six cases once per method and tool,
on one thread, from the file's initial point. MANTRA runs `rtr` for the two Laplace terms and the
trust-region fitter for the two first-order laws; FeRx runs `nlopt_lbfgs` with its own method. Wall
time is the median of three repeats. Iterations are each tool's own unit, not comparable across
tools. Each final point is re-scored under the method's MANTRA objective, so the last column says
how far each tool's answer is from the better of the two on one scale.

{timing_tbl}

## AGQ node-ladder audit (q <= 3)

![AGQ audit](assets/agq_audit.png)

MANTRA's `AdaptiveGaussHermiteContinuous` (issue #252, `mantra fit --agq-nodes N`) is scored at the same points, parameters and conditional modes as
FeRx's `n_agq` ladder, against the same independent oracle: an adaptive Gauss-Hermite integral of each subject's exact marginal (`agq_audit.py`;
node counts doubled, "oracle floor" is the self-convergence of the total). Entries are total `-log marginal` minus the oracle, in nats, so a
positive value means the approximation overstates the negative log-likelihood. Points: `init` (the fixed-point parameters), `wide_omega`
(omega x 4) and `weak_data` (omega x 4, sigma x 10: broad, non-Gaussian posteriors). MANTRA n=1 is `LaplaceContinuous` itself. FeRx exposes no
per-subject AGQ term and no AGQ gradient through the pinned harness, so its columns are totals only; MANTRA's per-subject errors are in the report.

{agq_tbl}

Reading: with informative data the one-node error is a few millinats and barely moves with omega (the posterior width is set by the data); with weak
data it grows to 0.4-1.8 nats in total (about 0.04-0.2 nats per subject). Both tools' AGQ converge to the oracle as n grows, and MANTRA n=1 equals
FeRx n=1, which is the like-for-like check. At n > 1 the two differ at the *same* node count (MANTRA's error is smaller on the two-effect cases and
larger on the three-effect `warfarin_laplace`): that is the grid's orientation, not an error in either. A tensor Gauss-Hermite grid is not
rotation-invariant; MANTRA scales it by the lower Cholesky factor of `H^-1`, FeRx by `L_H^-T` with `L_H` the lower Cholesky factor of `H`
(`validation/agq/README.md`, "Grid orientation"; `agq_factor_convention.py` reproduces each tool's reported errors to 3-4 digits with that
factor in an independent numpy implementation). Where an AGQ error is at or below the oracle floor the oracle, not the tool, limits the
resolution (`weak_data` for `warfarin_laplace` and `mm_oral_ode`); MANTRA's `mm_oral_ode` AGQ entries below about 3e-5 are at the `generic_ode`
solver-tolerance floor (default `rtol`), which FeRx's different integrator does not share.

## Findings (reported, not tuned away)

{finds}
- **FeRx's n=1 "exact" Laplace total carries a documented relative proposal jitter** (`build_proposal` factors `H + diag(max(1e-6|H_ii|, 1e-10))`).
  Removing exactly that term with FeRx's own mode Hessian cuts the total-objective disagreement with MANTRA by 100-10,000x in every case
  (table below), so it is the whole gap; it also biases FeRx's chart-FD population gradient by up to 5e-4, which no step size removes. An
  earlier draft of this README attributed a different 3e-6 gap to it; that gap is the noise of FeRx's FD per-subject log-determinants.
- **FeRx's cold-start conditional-mode search can land in a worse stationary point and still report `converged`**: observed on `two_cpt_iv`
  subject 15 at a parameter step of +0.02 in log CL with the harness at `inner_restarts = 0` (eta_Q = -2.6, Q = +929 against about -45 for the others),
  and on the SS warfarin case at the upstream init with FeRx's documented default `inner_restarts = 1` (subject 2: Q 564.49 against MANTRA's 489.04; the
  known finding below). FD stencils are therefore warm-started at MANTRA's mode; point-level mode comparisons stay cold-started with FeRx's default restarts.
- **`bdf` generic_ode accuracy on Michaelis-Menten (issue #251, closed)**: with `bdf` at every order Q is off by up to 3.3e-5 relative and the reported mode has a true score of 7e-3 (tables below).
  The error enters through the second-order solve, so the shipped default now runs `auto` (`tsit45` with a `bdf` fallback) there: `mm_oral_ode_default_solver` is gated and matches the `tsit45` arm
  (score 1e-4, Hessian 4e-8). Its population gradient still differs from FeRx by up to 4.8e-3 relative because the default keeps `bdf` at higher order
  (known finding `mantra-default-higher-order-bdf-population-gradient`; `--generic-ode-solver-higher-order auto` closes it at about 60% more fit time). See `validation/generic_ode_stepper_default/README.md`.
- **Nonsmooth lag**: with an individual lag the prediction `(t - lag)+` has a kink at `lag = t_obs`; at the upstream init (lag 0.5, eta 0, obs at 0.5) the
  comparison point sits on it, so the gated lag case moves it to 0.55 and shrinks the chart-FD stencil to stay inside the 2.4% distance of the nearest mode to a kink.
- **Proportional error with pre-lag predictions of exactly 0 has no density** (issue #312): MANTRA refuses each such record by name
  (`zero_residual_variance`, every row listed; before #312 it scored them against a `1e-24` variance floor, a Laplace total of `1.9e24`),
  FeRx floors the variance at 1e-12. The shipped `oral_with_lagtime` is an information arm and records MANTRA's refusal; the gated arm
  uses additive error; `oral_with_lagtime_excluded` is the same case with those records excluded on both sides, the set
  `--exclude-zero-variance-records` declares (MANTRA `excluded_observation`, FeRx `MDV=1`).
- FeRx's `Q_i` on the affine warfarin ODE sits at roundoff of the exact twin in both arms (table above): at the pinned
  f636379 it takes its exact linear route there and integrates nothing, so the comparison holds MANTRA's integrated `Q_i`
  against an exact one.

### Censoring (Tier 6): MANTRA's tail-stable `ln Phi` and FeRx's erf-polynomial CDF

{bloq_tbl}

MANTRA's built-in censored contribution (`-ln Phi(z)`) uses the tail-stable `ln Phi` of the `log_ndtr` leaf since issue #249; before that it was an
Abramowitz-Stegun 7.1.26 polynomial with no tail branch (a MANTRA finding, now fixed). Its Q error against the oracle is at rounding level in every row above.
At the old pin (`4a9510fe`) FeRx's `log_normal_cdf` took ln of `0.5 (1 + erf(z/sqrt 2))` with the same A&S 7.1.26 erf for z > -5, and nine gated cells failed on its
approximation error (the known finding `ferx-censored-normal-cdf-erf-polynomial`). At the 2026-12-16 repin (`f636379f`) every one of those cells passes and the finding was
removed (`known_findings.json`, `_resolved`). The table below is a replica of the old `normal_cdf` against a 60-digit oracle, kept as the record of that finding:

{cdf_tbl}

{iov_section}
### Event semantics (Tier 4)

| upstream semantic | MANTRA port | status |
|---|---|---|
| `ADDL`/`II` | explicit doses at `t + j*II` written by the port (MANTRA's CSV binding rejects ADDL) | exact |
| `SS=1` | 300 explicit prior doses and a 7200 h time shift (MANTRA has no steady-state dosing) | transformed; matches FeRx's exact steady state to the same tolerance as every other case |
| `RATE>0` mixed with `RATE=0` | per-dose `rate`/`duration` on an `infusion` component | exact |
| `EVID=4` | a `reset` record ordered before the dose | exact |
| same-time dose/observation | FeRx's record-order rule written as explicit `order` (an observation after the dose row sees it) | exact |

### FeRx proposal jitter, evidence

Cases whose total objective is a documented known finding (FeRx's wrong basin, FeRx's censored CDF) are excluded: their gap is not the jitter.

{jit_tbl}

### Michaelis-Menten ODE oracle (SciPy DOP853, rtol 1e-12; no analytical twin exists)

{mm_tbl}

{mm_arm}

{mm_der}

### FeRx chart-FD scatter on `three_cpt_iv` (basis of the `fd_noisy` class)

{scatter}

### MANTRA evaluation refusals (recorded, not skipped)

{errs}

### Upstream fixtures not ported

{rej_tbl}

{bench_section}{par_section}{cal_section}{ms_section}{scale_section}{eff_section}{conclusions}
## Limitations

- Occasion (IOV) cases compare the per-subject quantities over the stacked latent vector (eta, kappa per occasion), the total objective, and, at the `init_mode` point only (the derivatives do not depend on the eta
  choice), the population gradient and the observed Hessian. MANTRA has no analytic observed Hessian for an occasion model, so its Hessian there is a finite difference of its occasion gradient (labelled in the rows); the
  correlated occasion covariance is covered by `warfarin_iov_block_kappa` (derived from `warfarin_iov`: a second kappa on V, `Pi = [[0.01, 0.004], [0.004, 0.006]]`; FeRx `block_kappa`, a dense two-effect MANTRA occasion block).
- The two-endpoint case expresses amount/V as a concentration state with `dose_values.bioavailability = 1/V`; MANTRA's unit check demands a
  dimensionless bioavailability, so the volume parameter is declared dimensionless (recorded in the mapping as a transformed construct).

Tier 0 cannot discriminate Gauss-Newton from exact Hessians (linear model). Tolerances for FD-derived FeRx
quantities are finite-difference floors, and the ODE class tolerances were set after measuring solver error.
The calibration scenarios use the cases' own small designs (10-30 subjects), so Wald coverage is below nominal for both tools; SAEM and importance sampling were not run (non-gating in the issue).

## Reproducing

```sh
FERX_CHECKOUT=/path/to/ferx-core   # at the commit in manifest.json
python3 validation/scripts/generate_ferx_tier0.py .
FERX_CHECKOUT=$FERX_CHECKOUT python3 validation/scripts/generate_ferx_tier1.py .
(cd validation/ferx/harness && cargo build --release)      # nightly toolchain, native nlopt build
cargo build --release -p mantra-api --example ferx_fixed_point
FERX_CHECKOUT=$FERX_CHECKOUT python3 validation/scripts/generate_ferx_tier23.py .
python3 validation/scripts/generate_ferx_block_kappa.py .      # derived from warfarin_iov; no FeRx checkout needed
python3 validation/scripts/run_ferx_fixed_point.py . $(ls validation/ferx/cases)
python3 validation/scripts/iov_gradient_diagnostic.py .
python3 validation/scripts/mm_ode_oracle.py .
python3 validation/scripts/agq_audit.py .
python3 validation/scripts/bloq_oracle.py .
python3 validation/scripts/ferx_precision_sweeps.py .
python3 validation/scripts/summarize_ferx.py . && python3 validation/scripts/verify_ferx_report.py .
python3 validation/scripts/plot_ferx.py . && python3 validation/scripts/plot_agq.py . && python3 validation/scripts/write_ferx_readme.py .
```

On-demand only: it needs the FeRx toolchain, so it is deliberately not part of `just validation`.
"""
(ferx / "README.md").write_bytes(readme.encode())
print("wrote validation/ferx/README.md")
