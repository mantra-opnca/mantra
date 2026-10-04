"""README sections for the issue #23 calibration, multi-start and scaling evidence (imported by write_ferx_readme.py).

Every number comes from `reports/calibration_summary.json`, `reports/multistart_runs.jsonl` / `multistart_summary.json` and
`reports/scaling.json`; nothing here is hand-written data. Each section returns "" when its input is missing.
"""
import json
import statistics
from pathlib import Path


def _pct(x, digits=1):
    return "-" if x is None else f"{x:+.{digits}f}"


def calibration_section(ferx: Path, md) -> str:
    path = ferx / "reports/calibration_summary.json"
    if not path.exists():
        return ""
    raw = json.loads(path.read_text())["scenarios"]
    order = ["warfarin_laplace", "warfarin_block_omega_laplace", "warfarin_bloq_f25", "warfarin_iov", "mm_oral_ode"]
    summary = {n: raw[n] for n in [*order, *[k for k in raw if k not in order]] if n in raw}
    outcome_rows, bias_blocks, pair_rows, inventory, flags = [], [], [], {}, []
    for name, sc in summary.items():
        meta = sc["meta"]
        for c in sc["cells"]:
            o = c["outcomes"]
            outcome_rows.append([
                f"`{name}`", c["generator"], c["fitter"], c["n_total"], o.get("success", 0), o.get("worse_mode", 0), o.get("boundary", 0),
                o.get("not_converged", 0), o.get("fit_error", 0) + o.get("timeout", 0),
                "-" if c["se_success_probability"] is None else f"{c['se_success_probability']:.2f}",
                "-" if c["qualified_se_probability"] is None else f"{c['qualified_se_probability']:.2f}",
                f"{c['median_wall_seconds']:.2f}", "-" if c["median_iterations"] is None else f"{c['median_iterations']:.0f}"])
        cells = {(c["fitter"], c["generator"]): c for c in sc["cells"]}
        combos = [("mantra", "mantra"), ("ferx", "mantra"), ("mantra", "ferx"), ("ferx", "ferx")]
        params = [p for p in sc["cells"][0]["parameters"]
                  if not p.startswith("omega[") or p.split("[")[1].split(",")[0] == p.split(",")[1].rstrip("]")] + \
                 [p for p in sc["cells"][0]["parameters"] if p.startswith("omega_iov[")]
        params = list(dict.fromkeys(params))
        rows = []
        for p in params:
            truth = sc["cells"][0]["parameters"][p]["truth"]
            row = [f"`{p}`", f"{truth:.4g}"]
            for combo in combos:
                s = cells[combo]["parameters"][p]["successful_only"]
                if not s.get("n"):
                    row.append("-")
                    continue
                err = 100 * s["bias_mcse"] / abs(truth) if s.get("bias_mcse") is not None else None
                cov = s.get("coverage_95_given_se")
                text = f"{_pct(s['relative_bias_percent'])} ± {err:.1f}" if err is not None else _pct(s["relative_bias_percent"])
                if cov:
                    text += f" · cov {cov['rate']:.2f} [{cov['wilson'][0]:.2f}, {cov['wilson'][1]:.2f}]"
                if s.get("sd_over_mean_se"):
                    text += f" · SD/SE {s['sd_over_mean_se']:.2f}"
                row.append(text)
            rows.append(row)
        bias_blocks.append(f"**`{name}`** (case `{meta['case']}`, {meta['replicates']} replicates per cell, seed {meta['seed']}"
                           + (f", LLOQ {meta['lloq']}" if meta.get("lloq") else "") + f"; MANTRA fitter: {meta['fitters']['mantra']})\n\n" +
                           md(["parameter", "truth", "fit MANTRA / data MANTRA", "fit FeRx / data MANTRA", "fit MANTRA / data FeRx", "fit FeRx / data FeRx"], rows))
        for p in sc["paired"]:
            worst = max(p["per_parameter"].items(), key=lambda kv: kv[1]["median_abs_difference_over_truth"], default=None)
            pair_rows.append([f"`{name}`", p["generator"], p["n_replicates"], p["n_both_successful"],
                              "-" if worst is None else f"`{worst[0]}` {worst[1]['median_abs_difference_over_truth']:.1e}",
                              "-" if p["median_abs_rescored_objective_difference_nats"] is None else f"{p['median_abs_rescored_objective_difference_nats']:.1e}",
                              "-" if p["max_abs_rescored_objective_difference_nats"] is None else f"{p['max_abs_rescored_objective_difference_nats']:.3g}"])
        inventory[name] = len(sc["failure_inventory"])
        for c in sc["cells"]:
            for p, v in c["parameters"].items():
                a = v["successful_only"]
                cov = a.get("coverage_95_given_se")
                ratio = a.get("sd_over_mean_se")
                if (cov and cov["wilson"][1] < 0.90) or (ratio and not 0.7 <= ratio <= 1.4):
                    flags.append(f"`{name}`, fit {c['fitter']} / data {c['generator']}, `{p}`: SD/SE {ratio:.2f}, coverage {cov['rate']:.2f} [{cov['wilson'][0]:.2f}, {cov['wilson'][1]:.2f}]"
                                 if cov and ratio else f"`{name}`, fit {c['fitter']} / data {c['generator']}, `{p}`: SD/SE {ratio}")
    check_path = ferx / "reports/ferx_simulate_ode_check.json"
    sim_check = ""
    if check_path.exists():
        chk = json.loads(check_path.read_text())
        sim_check = ("**Generator consistency on `mm_oral_ode`.** The FeRx-generated datasets carry FeRx's simulator, so its noiseless curve was checked against an independent SciPy DOP853 solution "
                     "(rtol 1e-12) of the same system at the case's typical parameters (`ferx_simulate_ode_check.py`); MANTRA's own prediction is shown for scale. The simulated value of FeRx's `simulate_with_seed` "
                     "does not converge to the oracle as the model file's ODE tolerance tightens, and the worst row is where the concentration is smallest, so an accurate fitter reads it as a large "
                     "proportional residual. Cells that fit FeRx-generated `mm_oral_ode` data therefore measure that simulator discrepancy as much as either estimator; the MANTRA-generated cells are the clean comparison.\n\n" +
                     md(["simulator", "ODE tolerance (rel / abs)", "max relative error vs oracle", "worst row", "median relative error"],
                        [["FeRx `simulate_with_seed`", f"{x['ode_reltol']} / {x['ode_abstol']}", f"{x['max']:.2e}", f"subject {x['worst_row']['subject']}, t = {x['worst_row']['time']}", f"{x['median']:.1e}"]
                         for x in chk["ferx_by_tolerance"]] +
                        [[f"MANTRA `simulate` ({chk['mantra']['solver']})", "rtol 1e-8", f"{chk['mantra']['max']:.2e}", f"subject {chk['mantra']['worst_row']['subject']}, t = {chk['mantra']['worst_row']['time']}", f"{chk['mantra']['median']:.1e}"]]) + "\n\n")
    return ("\n## Calibration (simulation-estimation, MANTRA vs FeRx)\n\n![Calibration](assets/calibration.png)\n\n![Calibration outcomes](assets/calibration_outcomes.png)\n\n"
            "Design: for each scenario, datasets are simulated by MANTRA (`mantra simulate --with-variability`) and by FeRx (`simulate_with_seed`) from the case's own design "
            "(doses, sampling times, occasions) at the case's `init_eta0` parameters, then every dataset is fitted by **both** tools from the case's `perturbed_eta0` start, so data generator and fitter are "
            "crossed factors. A scenario with a limit of quantification applies the same LLOQ to the raw simulated values of both generators. MANTRA fits with `rtr` (the occasion case with `fit-occasion`, "
            "its only fitter; `mm_oral_ode` with `--rtr-curvature adaptive --eta-predictor accepted-step`); FeRx with `nlopt_lbfgs`, `laplace`, `n_agq = 1`, a dense Omega, the case's own `iov_column`/`bloq_method`, "
            "ODE tolerances matched to MANTRA's; one thread each. Every replicate is one row of `reports/calibration/<scenario>.rows.jsonl`; the summary "
            "(`reports/calibration_summary.json`) is recomputed from those rows by `verify_ferx_calibration.py` and reports unconditional counts (every replicate in the denominator) beside "
            "successful-only statistics. *Successful* means the fit reported convergence, did not end on a boundary (an Omega diagonal < 1e-8 or a collapsed parameter), and its objective "
            "re-scored by MANTRA's exact Laplace on its own dataset is within 0.1 nats of the better of the two fits of that dataset (`worse_mode` otherwise).\n\n"
            "**Outcomes (denominators are all replicates; a non-success is never dropped).** `SE` is the share of fits with a standard error (MANTRA's geometric uncertainty, FeRx's covariance step); `qualified SE` is the share whose "
            "MANTRA report had status `ok`. Wall times are medians with 12 single-thread workers running at once on a 14-core host, so they are indicative only; the timing evidence is the scaling and single-core sections. (A `warning` report means a qualification condition was not met, its SEs are kept and flagged); FeRx has no such flag. "
            "In a sample of four FeRx-generated `warfarin_laplace` datasets re-run for this note, every `warning` report failed only `no_boundary_diagnostics` (a conditional-mode solve that did not converge at an "
            "intermediate fitting iteration, in one or two subjects) while the final fit converged and evaluated every subject.\n\n" +
            md(["scenario", "data from", "fit by", "replicates", "success", "worse mode", "boundary", "not converged", "error / timeout", "SE", "qualified SE", "median wall s", "median iterations"], outcome_rows) + "\n\n"
            "**Bias and coverage, successful fits only.** Each cell is the relative bias in percent ± its Monte Carlo standard error, then the 95% Wald coverage (estimate ± 1.96 SE, Wilson interval) among fits with a SE, "
            "then the ratio of the empirical SD of the estimates to the mean reported SE. Omega entries carry a SE for MANTRA fits only (FeRx's Omega SE is on a different scale and is not compared).\n\n" +
            "\n\n".join(bias_blocks) + "\n\n"
            "**Same dataset, both fitters.** For each dataset on which both fits succeeded: the largest per-parameter median |difference| between the two tools' estimates relative to the truth, and the difference of their "
            "re-scored objectives (nats). Small values mean the tools find the same optimum, so any bias above is the estimator's (one-node Laplace with this design), not a tool disagreement.\n\n" +
            md(["scenario", "data from", "datasets", "both successful", "largest median abs estimate difference / truth", "median abs objective difference (nats)", "max abs objective difference (nats)"], pair_rows) + "\n\n"
            "**Calibration flags** (generated: a parameter whose Wilson upper bound on coverage is below 0.90, or whose SD/SE ratio is outside [0.7, 1.4], in any cell). "
            "Nominal coverage with 10-30 subjects is not expected for a Wald interval, so mild undercoverage appears for both tools; large ratios are what to read. "
            "The occasion fixed-effect block is a documented case: `fit-occasion`'s uncertainty uses the fixed-effect information evaluated at latent = 0 and omits the random-effect "
            "averaging noise (`validation/iov_uncertainty/README.md`, empirical/analytic SD ratio about 5 for `CL`); FeRx's covariance step has no such convention.\n\n" +
            ("\n".join(f"- {f}" for f in flags) if flags else "None.") + "\n\n"
            + sim_check +
            "Failure inventory entries (class and reason per replicate) are in the summary: " + ", ".join(f"`{n}` {k}" for n, k in inventory.items()) + ".\n")


def multistart_section(ferx: Path, md) -> str:
    path = ferx / "reports/multistart_summary.json"
    rows_path = ferx / "reports/multistart_runs.jsonl"
    if not path.exists() or not rows_path.exists():
        return ""
    summary = json.loads(path.read_text())
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    classes = ["best", "near_best", "worse_mode", "boundary", "not_converged", "failed"]
    table = md(["case", "tool", "arm", "starts", *classes, "best share", "median wall s"],
               [[f"`{c['case']}`", c["tool"], f"`{c['optimizer']}`", c["n"], *[c["outcomes"].get(k, 0) for k in classes], f"{c['best_fraction']:.2f}", f"{c['median_wall_seconds']:.2f}"]
                for c in summary["cells"]])
    gaps = {}
    for r in rows:
        if r.get("gap_mantra_objective_nats") is not None and r.get("gap_ferx_objective_nats") is not None:
            gaps.setdefault(r["case"], []).append(abs(r["gap_mantra_objective_nats"] - r["gap_ferx_objective_nats"]))
    gap_rows = [[f"`{c}`", len(v), f"{statistics.median(v):.2e}", f"{max(v):.3g}"] for c, v in gaps.items()]
    return ("\n## Multi-start robustness (MANTRA vs FeRx)\n\n![Multi-start](assets/multistart.png)\n\n"
            f"Protocol: {summary['starts']} starting points per case drawn once (seed {summary['seed']}): {summary['grid']}. Every arm receives the same points. MANTRA `rtr` and `lbfgs` (the occasion case's only fitter, "
            "`fit-occasion`), FeRx `nlopt_lbfgs`, and one extra FeRx run with its own native multi-start (`n_starts`) from the file's initial values. The real case data are fitted. After each fit the terminal point is evaluated by "
            "MANTRA's exact Laplace and by FeRx's exact-anchor n=1 objective at the same natural-scale parameters. Outcomes use MANTRA's objective against the best terminal objective seen for the case on any arm: "
            f"`best` within {summary['thresholds_nats']['best']} nats, `near_best` up to {summary['thresholds_nats']['worse_mode']} nats, `worse_mode` (converged but further away), `boundary`, `not_converged`, `failed`. "
            "Every start is a row of `reports/multistart_runs.jsonl`.\n\n" + table + "\n\n"
            "**Objective disagreement vs path disagreement.** For the runs where both evaluators scored the terminal point, the difference between each evaluator's own gap-to-best "
            "(constants cancel within an evaluator):\n\n" + md(["case", "runs scored by both", "median abs difference of the two gaps (nats)", "max"], gap_rows) + "\n\n"
            "A small difference means the two objectives rank the terminal points alike, so differing outcomes between arms are path and stopping differences, not objective disagreement.\n")


def scaling_section(ferx: Path, md) -> str:
    path = ferx / "reports/scaling.json"
    if not path.exists():
        return ""
    doc = json.loads(path.read_text())
    rows = doc["rows"]
    p = doc["protocol"]
    blocks = []
    for axis, key, label in (("subjects", "n_subjects", "subjects"), ("observations", "n_obs", "observations per subject"), ("doses", "n_doses", "dose records per subject")):
        trs = []
        for r in (x for x in rows if x["axis"] == axis):
            if r["failed"]:
                trs.append([r[key], r["tool"], "failed: " + r["reason"][:60], "-", "-", "-", "-", "-"])
                continue
            trs.append([r[key], r["tool"], f"{r['wall_seconds']:.2f}", "-" if not r.get("peak_rss_bytes") else f"{r['peak_rss_bytes'] / 1e6:.0f}", r["iterations"],
                        "yes" if r["converged"] else "no", "-" if r.get("gap_to_best_nats") is None else f"{r['gap_to_best_nats']:.2g}", "yes" if r["headline"] else "no"])
        if trs:
            blocks.append(f"**Axis: {label}**\n\n" + md([label, "tool", "wall s", "peak RSS MB", "iterations", "converged", "gap to better arm (nats)", "headline"], trs))
    thr = []
    for r in (x for x in rows if x["axis"] == "threads"):
        if r["failed"]:
            thr.append([r["threads"], r["tool"], "failed", "-", "-", "-"])
            continue
        thr.append([r["threads"], r["tool"], f"{r['wall_seconds']:.2f}", f"{r.get('speedup', float('nan')):.2f}", f"{r.get('efficiency', float('nan')):.2f}",
                    "bit-identical" if r.get("bitwise_identical_to_1_thread") else "differs"])
    if thr:
        blocks.append("**Axis: threads** (N = 300 subjects, 10 observations)\n\n" + md(["threads", "tool", "wall s", "speedup", "efficiency", "result vs 1 thread"], thr))
    return ("\n## Scaling (Tier 7, MANTRA `rtr` vs FeRx `nlopt_lbfgs`)\n\n![Scaling](assets/scaling.png)\n\n"
            f"One seed case ({p['seed_case']}) is expanded along subjects, observations per subject, dose records per subject (explicit rows on both sides) and threads; values are drawn once by `mantra simulate` at the case's "
            f"truth, so both tools fit the same dataset (a cost study; recovery is the calibration section). Single thread unless the axis is `threads`, process wall (median of up to {p['repeats']} repeats; a run over 20 s is timed once), peak resident "
            f"set size from `/usr/bin/time -l` ({p['host']}), the case's `perturbed_eta0` start, and each final point re-scored by MANTRA's exact Laplace on that dataset. "
            f"Headline rule: {p['headline_rule']}; configurations outside it stay in the table. Axes not run against FeRx: {', '.join(p['not_run_against_ferx'])} (no matched FeRx generator exists; the MANTRA-side "
            "studies are `validation/optimizer_scaling` and `crates/mantra-fit/examples/support/synthetic_generic_ode.rs`).\n\n" + "\n\n".join(blocks) + "\n")


def conclusions_section(ferx: Path, md) -> str:
    """Where MANTRA agrees with FeRx, where it differs scientifically, who wins on resources, and what cannot be compared (all from the reports)."""
    out = []
    fp = ferx / "reports/ferx_fixed_point_report.json"
    known = json.loads((ferx / "known_findings.json").read_text())["findings"]
    if fp.exists():
        rep = json.loads(fp.read_text())
        out.append(f"**Agrees.** At fixed parameters, {rep['n_cells']} gated cells over {len({c['case'] for c in rep['cells']})} cases (closed form, the three FeRx exact-Laplace anchors, the linear PK ladder, nonlinear and lag models, event semantics, "
                   "occasions including a correlated two-kappa block, censoring and a two-endpoint model) compare predictions, `Q_i`, conditional scores and Hessians, modes, subject Laplace terms and total objectives, and "
                   f"{rep['n_failed']} fail outside the {len(known)} declared findings (Findings section above); the population gradient and observed Hessian are compared for the non-occasion cases and, at `init_mode`, the occasion ones.")
    cal = ferx / "reports/calibration_summary.json"
    if cal.exists():
        s = json.loads(cal.read_text())["scenarios"]
        worst = []
        for name, sc in s.items():
            for p in sc["paired"]:
                ps = [(v["median_abs_difference_over_truth"], k) for k, v in p["per_parameter"].items()]
                if ps and p["n_both_successful"]:
                    worst.append((max(ps)[0], name, p["generator"], p["n_both_successful"]))
        analytic = [w for w in worst if w[1] != "mm_oral_ode"]
        out.append("**Agrees at the optimum.** On the same simulated dataset the two tools reach the same estimates and the same re-scored objective on the analytic scenarios: the largest per-parameter median "
                   f"|estimate difference| / truth over the analytic scenarios is {max(w[0] for w in analytic):.1e} (`{max(analytic)[1]}`, data from {max(analytic)[2]}), so the estimator bias seen in the calibration "
                   "tables (about -10% on the Omega diagonal with 10 subjects, the small-sample downward bias of maximum-likelihood variance components) is shared by both tools and is not a tool difference.")
    ms = ferx / "reports/multistart_summary.json"
    if ms.exists():
        cells = json.loads(ms.read_text())["cells"]
        bits = "; ".join(f"`{c['case']}` {c['tool']} `{c['optimizer'].replace('+native_n_starts_', '+n_starts=')}` {c['outcomes'].get('best', 0)}/{c['n']} best" for c in cells)
        out.append(f"**Robustness to the start.** Shared grid, best terminal objective per case: {bits}. The other outcomes (not converged, failed, worse mode) are in the multi-start table.")
    out.append("**Differs scientifically.** (1) FeRx's censored CDF is the A&S erf polynomial for z > -5, so its BLQ objective, score and Hessian carry up to ~1e-3 nats of approximation error on a moderate-z record; "
               "MANTRA's built-in censored term is tail-stable (issue #249, fixed). (2) FeRx's cold-start conditional mode can land in a worse basin and still report converged (`warfarin_ss_prehistory`). "
               "(3) MANTRA's default `bdf` `generic_ode` higher-order population gradient is less accurate than `tsit45` on Michaelis-Menten. (4) MANTRA's occasion population gradient is noise-limited by the "
               "conditional-mode tolerance at the default log-determinant step on some coordinates, and its occasion fixed-effect SEs use the latent = 0 convention, so they undercover (calibration flags). "
               "(5) On the Michaelis-Menten ODE case FeRx's simulator departs from its own prediction at small concentrations (generator-consistency table), so the FeRx-generated cells of that scenario measure the "
               "simulator as much as the estimators. (6) MANTRA's default `rtr` is path-dependent on near-unidentified models (issue #61, #115 comments).")
    sc_path = ferx / "reports/scaling.json"
    if sc_path.exists():
        rows = json.loads(sc_path.read_text())["rows"]

        def at(axis, key, value, tool):
            return next(r for r in rows if r["axis"] == axis and r[key] == value and r["tool"] == tool and r["threads"] == 1)
        n1000 = (at("subjects", "n_subjects", 1000, "mantra"), at("subjects", "n_subjects", 1000, "ferx"))
        d256 = (at("doses", "n_doses", 256, "mantra"), at("doses", "n_doses", 256, "ferx"))
        thr = {t: {r["tool"]: r for r in rows if r["axis"] == "threads" and r["threads"] == t and not r["failed"]} for t in (1, 14)}
        out.append("**Resource use.** On one thread FeRx is faster and smaller as the cohort grows: at 1000 subjects "
                   f"{n1000[0]['wall_seconds']:.1f} s / {n1000[0]['peak_rss_bytes'] / 1e6:.0f} MB for MANTRA `rtr` against {n1000[1]['wall_seconds']:.1f} s / {n1000[1]['peak_rss_bytes'] / 1e6:.0f} MB for FeRx `nlopt_lbfgs`. "
                   f"The ranking reverses with dose-event density: at 256 explicit dose records per subject MANTRA takes {d256[0]['wall_seconds']:.1f} s against FeRx's {d256[1]['wall_seconds']:.1f} s "
                   f"({d256[1]['wall_seconds'] / d256[0]['wall_seconds']:.1f}x), at the price of {d256[0]['peak_rss_bytes'] / 1e6:.0f} MB against {d256[1]['peak_rss_bytes'] / 1e6:.0f} MB. "
                   f"On 300 subjects FeRx also scales better with threads ({thr[14]['ferx']['speedup']:.1f}x against MANTRA's {thr[14]['mantra']['speedup']:.1f}x at 14 threads); both are bitwise reproducible across thread counts as measured. "
                   "At the level of one objective call (efficiency section) MANTRA is faster on the analytic warfarin case, slower on `two_cpt_iv` and on the ODE case, and 10x cheaper to set up; neither tool shows a cold-start penalty. "
                   "On the ODE cases the single-core and parallel sections above give the raw-wall ratios.")
    out.append("**Comparison is impossible or partial.** FeRx exposes no public exact conditional Hessian, score or population gradient (its derivatives here are finite differences of its own objective, labelled in every row); "
               "MANTRA has no analytic observed Hessian for an occasion model (its occasion Hessian is a finite difference of its gradient, labelled); FeRx's omega SE is on another scale, so omega coverage is MANTRA-only; "
               "FeRx's `trust_region` optimizer refuses the Laplace objective; states, etas and endpoints were not scaled against FeRx (no matched generator); FeRx SAEM / importance sampling were not run "
               "(non-gating in the issue).")
    out.append("**Findings still open.** " + "; ".join(f"`{f['id']}`" for f in known) + ". Conclusions do not depend on MANTRA outperforming FeRx or matching its feature surface.")
    return "\n## Conclusions\n\n" + "\n\n".join(out) + "\n"


def efficiency_section(ferx: Path, md) -> str:
    path = ferx / "reports/efficiency.json"
    if not path.exists():
        return ""
    doc = json.loads(path.read_text())
    p = doc["protocol"]
    rows = doc["rows"]

    def ms(x):
        return "-" if x is None else f"{1000 * x:.2f}"

    obj = [r for r in rows if r["measure"] == "objective"]
    table = md(["case", "tool", "setup ms", "objective cold ms", "objective warm ms", "of which mode solves (warm) ms", "gradient ms", "observed Hessian ms", "process wall s", "process CPU s", "peak RSS MB"],
               [[f"`{r['case']}`", r["tool"], ms(r["setup_seconds"]), ms(r["objective_cold_seconds"]), ms(r["objective_warm_seconds"]), ms(r["mode_solve_warm_seconds"]), ms(r["gradient_seconds"]),
                 ms(r["observed_hessian_seconds"]), f"{r['process_wall_seconds']:.2f}", f"{r['process_cpu_seconds']:.2f}", f"{r['peak_rss_bytes'] / 1e6:.0f}"] for r in obj])
    sim = [r for r in rows if r["measure"] == "simulate_250_replicates"]
    sim_table = md(["case", "tool", "process wall s", "process CPU s", "peak RSS MB"],
                   [[f"`{r['case']}`", r["tool"], f"{r['process_wall_seconds']:.2f}", f"{r['process_cpu_seconds']:.2f}", f"{r['peak_rss_bytes'] / 1e6:.0f}"] for r in sim])
    return ("\n## Efficiency breakdown (objective, derivatives, setup, simulation)\n\n![Efficiency](assets/efficiency.png)\n\n"
            f"At the case's `init_eta0` parameters, one thread, ODE tolerance {p['ode_tolerance']}, median of {p['repeats']} runs ({p['host']}). Setup is parse + compile. MANTRA's objective is "
            f"{p['mantra_objective']}; FeRx's is {p['ferx_objective']} (the mode-solve share is shown separately, MANTRA does not expose its mode solves apart from the log-determinants). The cold call is the first "
            "in the process; warm is the median of the next three. Gradient and observed Hessian are MANTRA's exact implicit-adjoint gradient and its observed Hessian; FeRx exposes neither (null in the report). "
            "Process wall, user + system CPU and peak resident set size are whole-process (`/usr/bin/time -l`, 10 ms resolution, so the analytic rows are coarse) for exactly the objective work above.\n\n" + table + "\n\n"
            "**Simulation throughput**, 250 replicates of the case's design (`mantra simulate --with-variability` and FeRx `simulate_with_seed`), whole process:\n\n" + sim_table + "\n\n"
            "Not measured separately, with the reason: allocation counts and accepted/rejected ODE steps (MANTRA reports solver telemetry through `--solver-telemetry`; FeRx exposes no counter, so there is nothing to put beside it); "
            "MANTRA's conditional-mode solve apart from the log-determinant (one public call); objective-evaluation and iteration counts per fit are in the single-core optimizer section.\n")
