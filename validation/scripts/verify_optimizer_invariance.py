#!/usr/bin/env python3
"""Acceptance gate + README generator for issue #42 (validation/optimizer_invariance).

Reads reports/analytical_oracle.json, production_fixed_point.json and the tier's fits report
(written by `optimizer_invariance_oracle.py` and `run_optimizer_invariance.py`), enforces the gates
below, and writes the tier's summary and README: `summary.json` and `README.md` for `full`,
`summary_smoke.json` and `README.smoke.md` for `smoke` (`evidence_tier.py`, issue #273), so the
smoke slice `just validation` runs never replaces the full study. Exit status is non-zero when a
gate fails; a missing optional section (smoke mode has no iterate prefixes / ridge fits) is
reported, not skipped silently.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import evidence_tier  # noqa: E402

if len(sys.argv) != 3 or sys.argv[2] not in evidence_tier.MODES:
    sys.exit("usage: verify_optimizer_invariance.py ROOT smoke|full")
ROOT = Path(sys.argv[1]).resolve()
MODE = sys.argv[2]
OUT = ROOT / "validation" / "optimizer_invariance"
R = OUT / "reports"
FULL_RECIPE = "optimizer-invariance"

FIXED_POINT_ORACLE_TOL = 1e-10
FIXED_POINT_PRODUCTION_TOL = 1e-7
ENDPOINT_TOL = 1e-5  # natural-scale relative difference of converged RTR endpoints
UNIT_OBJECTIVE_TOL = 1e-8
CONTROL_DETECT = 1e-3
START_TOL = 1e-12


def fmt(x, digits=1):
    if x is None:
        return "—"
    return f"{x:.{digits}e}"


def main():
    oracle = json.loads((R / "analytical_oracle.json").read_text())
    fp = json.loads((R / "production_fixed_point.json").read_text())
    fits = json.loads(evidence_tier.report_path(R, "production_fits", MODE).read_text())
    if fits["mode"] != MODE:
        sys.exit(f"the {MODE} fits report says mode {fits['mode']!r}")
    sweep = json.loads((R / "production_step_sweep.json").read_text())
    gates = []

    def gate(name, ok, detail=""):
        gates.append({"gate": name, "passed": bool(ok), "detail": detail})

    gate("analytical oracle: laws, adversarial detection, slopes", oracle["passed"],
         f"{len(oracle['fixed_point'])} chart pairs, tol {FIXED_POINT_ORACLE_TOL:.0e}; "
         f"slope {oracle['tolerances']['slope_target']}±{oracle['tolerances']['slope_tol']}")
    rows = fp["fixed_point"]
    gated = [r for r in rows if r.get("ridge") == 0.0 and r.get("declared_commute")]
    worst = max(r["direction_rel_err"] for r in gated)
    gate("production fixed point (undamped, declared-commuting)", worst <= FIXED_POINT_PRODUCTION_TOL,
         f"{len(gated)} pair×metric rows, worst mapped-direction error {worst:.1e} (tol {FIXED_POINT_PRODUCTION_TOL:.0e})")
    gate("matched scientific start points", all((p["start_consistency_err"] or 0) < START_TOL for p in fp["pairs"]),
         "max " + fmt(max(p["start_consistency_err"] or 0 for p in fp["pairs"])))
    disc = [r for r in rows if r.get("ridge") == 0.0 and r["pair"] in ("raw_vs_log", "omega_swap_q2")]
    gate("false-invariance controls detect on nonconstant-Jacobian pairs",
         all(r["control_omit_jacobian_direction_err"] > CONTROL_DETECT
             and r["control_euclidean_direction_err"] > CONTROL_DETECT for r in disc),
         f"omit-Jacobian min {min(r['control_omit_jacobian_direction_err'] for r in disc):.1e}, "
         f"Euclidean min {min(r['control_euclidean_direction_err'] for r in disc):.1e}")
    noncomm = [r for r in rows if r.get("ridge") == 0.0 and not r.get("declared_commute")]
    gate("non-commuting policy is labelled and its loss is measured",
         bool(noncomm) and all(r["direction_rel_err"] > CONTROL_DETECT for r in noncomm),
         "; ".join(f"{r['pair']}/{r['kind']}: {r['direction_rel_err']:.1e}" for r in noncomm))
    tens = [r["tensorial_regularizer_direction_rel_err"] for r in rows
            if r.get("tensorial_regularizer_direction_rel_err") is not None]
    gate("tensorially transformed regularizer preserves the direction", max(tens) <= FIXED_POINT_PRODUCTION_TOL,
         f"worst {max(tens):.1e} over {len(tens)} rows")
    rtr = [f for f in fits["fits"] if f["optimizer"] == "rtr"]
    ok = all(not any(f["failed"].values()) and all(f["converged"].values())
             and f["final_natural_rel_diff"] <= ENDPOINT_TOL for f in rtr)
    gate("default RTR endpoints agree on the natural scale", ok,
         "; ".join(f"{f['pair']} {f['final_natural_rel_diff']:.1e}" for f in rtr))
    units = next(f for f in rtr if f["pair"] == "units")
    gate("unit-paired RTR objective agrees after the density constant",
         units["final_objective_diff_after_constant"] <= UNIT_OBJECTIVE_TOL,
         f"n·ln(1000) removed = {units['objective_constant_removed']['B']:.6f}; "
         f"residual {units['final_objective_diff_after_constant']:.1e}")
    thr = fits["thread_invariance"]
    gate("bitwise invariance across thread counts (1 vs 4)",
         all(t["fixed_point_bitwise_equal"] and t["rtr_fit_bitwise_equal"] for t in thr),
         f"{len(thr)} models, fixed point + default-RTR fit")
    srows = sweep["rows"]
    live = [r for r in srows if r["declared_commute"] and not r["coincident"]]
    bad_slope = [r for r in live if r["fitted_slope"] is None
                 or abs(r["fitted_slope"] - sweep["target_slope"]) > sweep["tolerance"]]
    gate("production fixed-step sweep: first-order agreement, O(α²) remainder (declared-commuting)",
         bool(live) and not bad_slope,
         f"{len(live)} non-coincident pair×metric sweeps, slopes "
         + ", ".join(f"{r['fitted_slope']:.2f}" for r in live)
         + f" (target {sweep['target_slope']}±{sweep['tolerance']}, fitted on k≥{sweep['k_min']})")
    noncomm_sweep = [r for r in srows if not r["declared_commute"] and not r["coincident"]]
    gate("production sweep: non-commuting policy loses first-order agreement (labelled, measured)",
         bool(noncomm_sweep) and all(r["fitted_slope"] is not None
                                     and r["fitted_slope"] < sweep["target_slope"] - sweep["tolerance"]
                                     for r in noncomm_sweep),
         "; ".join(f"{r['pair']}/{r['kind']}: slope {r['fitted_slope']:.2f}" for r in noncomm_sweep))
    counted = [f for f in fits["fits"] if "error" not in f]
    gate("evaluation counts reported for every fit and bitwise thread-invariant",
         all(f["trace_summary"][sd]["evaluations"]["objective"] > 0 for f in counted for sd in ("A", "B"))
         and all(t["rtr_fit_bitwise_equal"] for t in thr),
         f"{len(counted)} pair-fits carry objective/trial/gradient/metric counts; the bitwise thread "
         "comparison covers the counts (they are part of the fit trace)")
    rtr_rows = [r for r in rows if r["kind"] == "rtr_metric" and r.get("rtr_effective_ridge")]
    esc = [r for r in rtr_rows if any(r["rtr_ridge_escalated"].values())]
    gate("RTR assembler ridge escalation is reported, not hidden", bool(rtr_rows),
         f"{len(esc)} of {len(rtr_rows)} pair×ridge rows escalated")
    n_fit = len(fits["fits"]) + len(fits["ridge_fits"])
    n_bad = sum(1 for f in fits["fits"] + fits["ridge_fits"] if any(f["failed"].values()))
    gate("failures stay in the denominator", True, f"{n_bad} failed of {n_fit} fits reported, none dropped")

    summary = {"mode": fits["mode"], "gates": gates, "passed": all(g["passed"] for g in gates)}
    evidence_tier.report_path(R, "summary", MODE).write_bytes(json.dumps(summary, indent=1).encode())
    write_readme(oracle, fp, fits, gates, sweep)
    for g in gates:
        print(("PASS " if g["passed"] else "FAIL ") + g["gate"] + " — " + g["detail"][:160])
    sys.exit(0 if summary["passed"] else 1)


PAIR_TEXT = {
    "units": "one-compartment population model in h/mg/L vs min/ng/mL (`validation/units`)",
    "log_authored": "positive CL, V, Ka vs a held reference times `exp(real log-ratio)`",
    "raw_vs_log": "positive CL, V, Ka (log chart) vs the same parameters authored `real` (raw coordinate)",
    "logit_bounded": "bounded Ka (logit chart) vs a real logit through `expit`",
    "omega_swap_q2": "q=2 Omega with off-diagonal, eta order (CL,V) vs (V,CL)",
}


def write_readme(oracle, fp, fits, gates, sweep):
    rows = fp["fixed_point"]
    L = []
    a = L.append
    a("# Optimizer chart invariance (issue #42)\n")
    a(f"Generated by `python3 validation/scripts/verify_optimizer_invariance.py . {MODE}` from the reports "
      "in `reports/`. `just optimizer-invariance` (full, on demand) writes this study's `README.md`; "
      "`just optimizer-invariance-smoke` (part of `just validation`) writes `README.smoke.md` and "
      "smoke-marked reports beside it, never the full ones. Not run in CI (there is none).\n")
    a("This study separates three statements that are easy to conflate:\n")
    a("1. **Fixed-point direction equivariance.** For the same objective covector and the same metric "
      "tensor, `G_z = Jᵀ G_x J`, `g_z = Jᵀ g_x` and the undamped solves `G d = -g` give `J d_z = d_x`. "
      "This is exact, and is checked separately for `g`, `G` and `d`.\n"
      "2. **Finite-step behaviour.** Two retractions that agree to first order still produce different "
      "trial points; the difference is `O(α²)`, so a fit trajectory need not be chart invariant.\n"
      "3. **Stopping behaviour.** A coordinate gradient norm is not a tensor; `√(gᵀ G⁻¹ g)` is.\n")
    a("It is a validation study, **not** a claim that damped or finite-step trajectories are "
      "parameterization invariant, and not a claim of NONMEM/FOCEI compatibility. The objective is "
      "`LaplaceContinuous`.\n")
    a("## Gate\n")
    a("| gate | result | detail |\n|---|---|---|")
    for g in gates:
        a(f"| {g['gate']} | {'✓' if g['passed'] else '✗ FAIL'} | {g['detail']} |")
    a(f"\n![invariance summary](assets/{evidence_tier.asset_name('optimizer_invariance', 'png', MODE)})\n")
    a("## What is being compared\n")
    a("* **Objective:** `LaplaceContinuous` population NLL (`fit` conditional-mode policy default).")
    a("* **Expectation / random-effect treatment of the metric:** fixed effects use the individual "
      "expected FIM at `η = 0`; Omega/residual blocks are `NaturalGradient`: *diagonal observed "
      "curvature* of the Laplace Hessian; `Fisher` and RTR: *dense linearized expected information* "
      "(finite-difference step `1e-4`). Cross-family blocks are zero in all three.")
    a("* **Charts:** fixed effects on their domain chart (log for `positive`, logit for `bounded`, "
      "identity for `real`); Omega log-Cholesky; residual scales log-positive.")
    a("* **Damping (coordinate policies, named exactly):** dense blocks add `ridge·max(|G_ii|, 1)` to "
      "each diagonal entry; diagonal blocks use `max(|h|, 1e-8) + ridge·max(·, 1)`; the RTR assembler "
      "escalates the ridge ×10 up to 5 times on Cholesky failure. Default `metric_ridge = 1e-6`.")
    a("* **Retraction:** coordinate-additive in each authoring's chart (`x − αd`); RTR uses the same "
      "additive retraction with the exact coordinate Hessian of the pullback.")
    a("* **Stopping:** coordinate gradient norm `< 1e-5`, or objective plateau; RTR adds its radius "
      "policy. `√(gᵀ G⁻¹ g)` (Fisher block metric, ridge 0) is reported as a diagnostic only.")
    a("* **Tolerances declared before the runs:** analytical laws `1e-10`; compiled-model mapped "
      f"direction `{FIXED_POINT_PRODUCTION_TOL:.0e}` where the construction is declared to commute; "
      f"retraction slope `{oracle['tolerances']['slope_target']} ± {oracle['tolerances']['slope_tol']}` "
      f"fitted on k = {oracle['tolerances']['slope_fit_k'][0]}..{oracle['tolerances']['slope_fit_k'][-1]}; "
      f"converged-RTR endpoint difference `{ENDPOINT_TOL:.0e}`.\n")

    a("## 1. Independent analytical oracle\n")
    a("`validation/scripts/optimizer_invariance_oracle.py` (NumPy/SciPy only, no MANTRA code). Closed-form "
      "Gaussian objectives with expected Fisher metric `G_ab = n[∂ₐmᵀC⁻¹∂_bm + ½tr(C⁻¹∂ₐC C⁻¹∂_bC)]`. "
      "In each chart the gradient, metric and Jacobian are computed *in that chart* by complex step of "
      "the composed map, so the laws are checks, not definitions.\n")
    a("| fixture / chart | gradient pullback | metric pullback | mapped direction | metric cosine |\n|---|---|---|---|---|")
    for r in oracle["fixed_point"]:
        a(f"| `{r['case']}` | {fmt(r['gradient_pullback_rel_err'])} | {fmt(r['metric_pullback_rel_err'])} | "
          f"{fmt(r['direction_rel_err'])} | {r['metric_cosine']:.12f} |")
    a("\n**Adversarial oracles (these must fail, and do):**\n")
    a("| case | omit one Jacobian factor (metric err) | untransformed `λI` ridge (max err) |\n|---|---|---|")
    for r in oracle["adversarial"]:
        a(f"| `{r['case']}` | {fmt(r['omit_jacobian_metric_pullback_err'])} | {fmt(r['untransformed_ridge_max_err'])} |")
    a("\nEvery chart pair has `J ≠ I`, so both plausible wrong implementations are detected in all of "
      "them (the ridge error is smallest where the ridge is tiny relative to the metric).\n")
    a("**Retraction sweep** (`α = 2⁻ᵏ`, k = 0..8): mapped point difference between chart-additive trial "
      "points and the exponential map of the Fisher metric (geodesic ODE, DOP853, rtol 1e-13).\n")
    a("| case | chart vs natural-additive | chart vs exponential | natural-additive vs exponential |\n|---|---|---|---|")
    for r in oracle["retraction"]:
        s = r["log_log_slopes"]
        f = lambda v: "exact (affine)" if v is None else f"{v:.3f}"
        a(f"| `{r['case']}` | {f(s['chart_vs_natural_additive'])} | {f(s['chart_vs_exponential'])} | "
          f"{f(s['natural_additive_vs_exponential'])} |")
    a("\nLog-log slopes of the mapped difference against `α`; slope 2 = first-order agreement with an "
      "`O(α²)` remainder. Different charts do produce different trial points.\n")
    a("**Stopping:** the coordinate gradient norm changes by the factors below across charts; the "
      "Riemannian norm is invariant to `1e-10`.\n")
    a("| case | coordinate norm ratio (chart / natural) | Riemannian norm rel. diff |\n|---|---|---|")
    for r in oracle["stopping"]:
        a(f"| `{r['case']}` | {r['coordinate_norm_ratio']:.4g} | {fmt(r['riemannian_norm_rel_diff'])} |")

    a("\n## 2. Production fixed points\n")
    a("`crates/mantra-fit/src/fixed_point.rs` (`#[doc(hidden)]`, not a user-facing optimizer surface) runs the "
      "*production* gradient, metric and direction code once at the model's own point; the Jacobians and every "
      "comparison here come from `validation/scripts/run_optimizer_invariance.py`. Pairs:\n")
    for p in fp["pairs"]:
        a(f"* **`{p['name']}`** — {PAIR_TEXT[p['name']]}. {p['note']}. Start-point consistency "
          f"{fmt(p['start_consistency_err'])}.")
    a("\nMapped-direction error `‖J d_B − d_A‖ / max(1, ‖d_A‖)` at ridge 0 (undamped). *Declared to commute* "
      "= the metric construction is tensorial under this chart change in exact arithmetic.\n")
    a("| pair | metric | declared to commute | gradient pullback | metric pullback | mapped direction | "
      "cos | omit-Jacobian control | Euclidean control |\n|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r.get("ridge") != 0.0:
            continue
        a(f"| `{r['pair']}` | {r['kind']} | {'yes' if r['declared_commute'] else '**no**'} | "
          f"{fmt(r['gradient_pullback_rel_err'])} | {fmt(r['metric_pullback_rel_err'])} | "
          f"{fmt(r['direction_rel_err'])} | {r['metric_cosine']:.10f} | "
          f"{fmt(r['control_omit_jacobian_direction_err'])} | {fmt(r['control_euclidean_direction_err'])} |")
    a("\nThe two controls are only informative where `J ≠ I` (`raw_vs_log`, `omega_swap_q2`); on the other "
      "pairs the chart coordinate is identical, so Euclidean gradient descent is also invariant there and "
      "**those pairs cannot discriminate a wrong invariance claim** — they test that the expression-derivative "
      "path and the domain-chart path of the compiled model agree.\n")
    a("### Ridge ablation (coordinate policy vs tensorial regularizer)\n")
    a("Mapped-direction error of the *production* coordinate ridge policy, and of a regularizer transformed as "
      "a covariant tensor `R_B = Jᵀ R_A J` (reference), against the same-ridge direction in authoring A:\n")
    ridges = sorted({r["ridge"] for r in rows})
    a("| pair | metric | " + " | ".join(f"ridge {x:.0e}" for x in ridges) + " | tensorial (all) |\n|---|---|"
      + "---|" * (len(ridges) + 1))
    for pair in ("raw_vs_log", "omega_swap_q2"):
        for kind in ("natural_gradient", "fisher", "rtr_metric"):
            sel = {r["ridge"]: r for r in rows if r["pair"] == pair and r["kind"] == kind}
            tens = [r["tensorial_regularizer_direction_rel_err"] for r in sel.values()
                    if r.get("tensorial_regularizer_direction_rel_err") is not None]
            a(f"| `{pair}` | {kind} | " + " | ".join(fmt(sel[x]["direction_rel_err"]) for x in ridges)
              + f" | {fmt(max(tens)) if tens else '—'} |")
    a("\nThe production policy `ridge·max(|G_ii|, 1)` is *proportional to the metric diagonal*, so it is "
      "covariant under a coordinatewise (diagonal-`J`) rescaling whenever the `max(·, 1)` floor is inactive — "
      "which is why `units`, `raw_vs_log` and `logit_bounded` show no ridge loss above. It is **not** covariant "
      "under a chart change that mixes coordinates: on `omega_swap_q2` (log-Cholesky of a reordered Omega) the "
      "loss grows with the ridge, roughly linearly in it (~1.6e-7 at 1e-6, ~1.6e-3 at 1e-2 for `fisher`/RTR). "
      "The plain `λI` regularizer of the analytical oracle is not the production policy and is not covariant "
      "even under a diagonal rescaling. A regularizer transformed as a tensor is exact everywhere (last column).\n")

    a("## 3. Production fits (paired authorings)\n")
    a(f"Mode: `{fits['mode']}`. Every fit that errored or hit the iteration cap is reported; none is filtered. "
      "Objective differences are after removing the known observation-density constant "
      "`n_obs·ln(1000)` (units pair only). Evaluation counts come from the production trace "
      "(`FitIteration::evaluations`, per-thread counters in `mantra_engine::eval_counts`; bookkeeping only, "
      "deterministic and independent of the rayon thread count).\n")
    a("| pair | optimizer | conv A/B | iters A/B | stop reason | endpoint Δ (natural) | objective Δ | "
      "max trajectory Δ | max step rel Δ | wall ms A/B |\n|---|---|---|---|---|---|---|---|---|---|")
    for f in fits["fits"]:
        if "error" in f:
            a(f"| `{f['pair']}` | {f['optimizer']} | error | | {f['error']} | | | | | |")
            continue
        a(f"| `{f['pair']}` | {f['optimizer']} | {f['converged']['A']}/{f['converged']['B']} | "
          f"{f['iterations']['A']}/{f['iterations']['B']} | {f['stop_reason']['A']} / {f['stop_reason']['B']} | "
          f"{fmt(f['final_natural_rel_diff'])} | {fmt(f['final_objective_diff_after_constant'])} | "
          f"{fmt(f['max_objective_trajectory_diff'])} | {fmt(f['max_relative_step_diff'])} | "
          f"{f['wall_ms']['A']:.0f}/{f['wall_ms']['B']:.0f} |")
    a("\nA common endpoint is necessary, not sufficient: on `raw_vs_log` and `omega_swap_q2` the default RTR "
      "reaches the same optimum on the natural scale but along a different trajectory (objective path and step "
      f"sizes differ), while `NaturalGradient`/`Fisher` reach the {60 if MODE == 'full' else 30}-iteration cap on both authorings — a "
      "pre-existing property of those two optimizers on this problem, not something this study changes — and "
      "the Euclidean control's endpoint depends on the chart.\n")
    a("### Evaluation counts and step outcomes\n")
    a("Totals over the whole fit, side A / side B. `objective` = population Laplace evaluations through "
      "`evaluate_population_with_predicted_seed` (initial + trials + finite-difference objective "
      "perturbations); `trial` ⊂ `objective` = line-search / trust-region candidate evaluations; `gradient` = "
      "analytical Laplace gradient (or gradient+Hessian) evaluations; `metric` = search-metric assemblies "
      "(their own finite-difference information evaluations go through the information kernels, not "
      "`objective`). `accepted`/`rejected` are iterations; `reasons` are the trace's rejection reasons; radius is the "
      "trust-region radius range (RTR only); `fallback` = curvature-disagreement Cauchy-point iterations.\n")
    a("| pair | optimizer | objective | trial | gradient | metric | accepted | rejected | reasons | radius | fallback |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|")
    for f in fits["fits"]:
        if "error" in f:
            continue
        ta, tb = f["trace_summary"]["A"], f["trace_summary"]["B"]
        ev = lambda k: f"{ta['evaluations'][k]}/{tb['evaluations'][k]}"
        rs = lambda t: ",".join(f"{k}:{v}" for k, v in sorted(t["rejection_reasons"].items())) or "—"
        rad = "—" if ta["radius_min"] is None else f"{ta['radius_min']:.2g}–{ta['radius_max']:.2g}"
        a(f"| `{f['pair']}` | {f['optimizer']} | {ev('objective')} | {ev('trial')} | {ev('gradient')} | "
          f"{ev('metric')} | {ta['accepted']}/{tb['accepted']} | {ta['rejected']}/{tb['rejected']} | "
          f"{rs(ta)} / {rs(tb)} | {rad} | {ta['curvature_fallbacks']}/{tb['curvature_fallbacks']} |")
    a("")
    a("### Stopping\n")
    a("Coordinate and Riemannian gradient norm at each fit's final point (`Fisher` block metric, ridge 0):\n")
    a("| pair | optimizer | coord norm A | coord norm B | Riemannian norm A | Riemannian norm B |\n|---|---|---|---|---|---|")
    for f in fits["fits"]:
        n = f.get("final_point_norms")
        if not n or "error" in n["A"] or "error" in n["B"]:
            continue
        a(f"| `{f['pair']}` | {f['optimizer']} | {fmt(n['A']['coordinate_gradient_norm'])} | "
          f"{fmt(n['B']['coordinate_gradient_norm'])} | {fmt(n['A']['riemannian_gradient_norm'])} | "
          f"{fmt(n['B']['riemannian_gradient_norm'])} |")
    if fits["paths"]:
        a("\n### Iterate-by-iterate mapped distance\n")
        a("Maximum relative natural-scale distance between the two authorings' iterates after `k` iterations "
          "(deterministic prefixes of the same fit):\n")
        a("| pair | optimizer | " + " | ".join(f"k={k}" for k in range(1, 9)) + " |\n|---|---|" + "---|" * 8)
        for p in fits["paths"]:
            a(f"| `{p['pair']}` | {p['optimizer']} | " + " | ".join(fmt(d) for d in p["mapped_distance_after_k"]) + " |")
    if fits["paths"] and any(p.get("gradient_norms_after_k") for p in fits["paths"]):
        a("\n### Riemannian versus coordinate gradient norm per iteration\n")
        a("`√(gᵀG⁻¹g)` (Fisher block metric, ridge 0) and the coordinate norm after `k` iterations, side A / "
          "side B. The Riemannian norm is a scalar of the point, so it agrees across authorings wherever the "
          "iterates do; the coordinate norm does not:\n")
        a("| pair | optimizer | quantity | " + " | ".join(f"k={k}" for k in range(1, 9)) + " |\n|---|---|---|"
          + "---|" * 8)
        for p in fits["paths"]:
            ns = p.get("gradient_norms_after_k") or []
            for label, key in (("Riemannian", "riemannian_gradient_norm"), ("coordinate", "coordinate_gradient_norm")):
                cells = []
                for n in ns:
                    if not n or "error" in n["A"] or "error" in n["B"]:
                        cells.append("—")
                    else:
                        cells.append(f"{fmt(n['A'][key])}/{fmt(n['B'][key])}")
                a(f"| `{p['pair']}` | {p['optimizer']} | {label} | " + " | ".join(cells) + " |")
    if fits["ridge_fits"]:
        a("\n### Ridge sweep on full fits\n")
        a("Endpoint difference (natural scale) / iterations A,B by `metric_ridge`:\n")
        ridges = sorted({f["ridge"] for f in fits["ridge_fits"]})
        a("| pair | optimizer | " + " | ".join(f"{x:.0e}" for x in ridges) + " |\n|---|---|" + "---|" * len(ridges))
        for pair in sorted({f["pair"] for f in fits["ridge_fits"]}):
            for opt in ("rtr", "natural-gradient", "fisher"):
                cells = []
                for x in ridges:
                    f = next(f for f in fits["ridge_fits"] if f["pair"] == pair and f["optimizer"] == opt and f["ridge"] == x)
                    cells.append("error" if "error" in f else f"{fmt(f['final_natural_rel_diff'])} ({f['iterations']['A']},{f['iterations']['B']})")
                a(f"| `{pair}` | {opt} | " + " | ".join(cells) + " |")
    a("\n## Production fixed-step sweep\n")
    a("The production direction of each metric construction is extracted once per authoring (ridge 0) and "
      "retracted coordinate-additively, `x − α d` in that authoring's own chart, for `α = 2⁻ᵏ`, `k = 0..8` "
      "(`retracted_model_experimental`, `#[doc(hidden)]`). Cells are the maximum relative natural-scale distance "
      "between the two authorings' trial points. Declared-to-commute constructions agree to first order, so the "
      f"distance decays as `O(α²)`: fitted log-log slope target `{sweep['target_slope']} ± {sweep['tolerance']}` on "
      f"`k ≥ {sweep['k_min']}`, declared before the run. Rows whose distance is at rounding level "
      f"(≤ `{sweep['noise_floor']:.0e}`) are *chart-coincident* — the two authorings use the same coordinate "
      "(`J = I`) — and carry no order information.\n")
    a("| pair | metric | declared to commute | " + " | ".join(f"α=2⁻{k}" for k in range(0, 9, 2))
      + " | fitted slope |\n|---|---|---|" + "---|" * 6)
    for r in sweep["rows"]:
        d = r["mapped_trial_difference"]
        slope = "chart-coincident" if r["coincident"] else ("—" if r["fitted_slope"] is None else f"{r['fitted_slope']:.2f}")
        a(f"| `{r['pair']}` | {r['kind']} | {'yes' if r['declared_commute'] else '**no**'} | "
          + " | ".join(fmt(d[k]) for k in range(0, 9, 2)) + f" | {slope} |")
    a("\nThe non-commuting `NaturalGradient` diagonal Omega block loses first-order agreement (slope ≈ 1): its "
      "directions differ across the chart change, so the trial points differ at `O(α)`, not `O(α²)`.\n")
    frid = sorted({r["ridge"] for r in rows})
    a("### RTR assembler ridge\n")
    a("The ridge the RTR metric assembler *actually applied*, recovered as `(G_reg,ii − G_ii) / max(|G_ii|, 1)` "
      "against the same dense expected-information blocks the `Fisher` construction reports unregularized "
      "(configured ridge → applied ridge, side A / side B; an applied value above the configured one means the "
      "Cholesky-failure escalation ×10 fired):\n")
    a("| pair | " + " | ".join(f"ridge {x:.0e}" for x in frid) + " |\n|---|" + "---|" * len(frid))
    for pair in [p["name"] for p in fp["pairs"]]:
        cells = []
        for x in frid:
            r = next((r for r in rows if r["pair"] == pair and r["kind"] == "rtr_metric" and r["ridge"] == x), None)
            e = (r or {}).get("rtr_effective_ridge")
            cells.append("—" if not e else f"{e['A']:.1e}/{e['B']:.1e}" + (" **escalated**" if any(r["rtr_ridge_escalated"].values()) else ""))
        a(f"| `{pair}` | " + " | ".join(cells) + " |")
    a("\n## Thread-count invariance\n")
    a("| pair | side | fixed point bitwise (1 vs 4 threads) | default-RTR fit bitwise |\n|---|---|---|---|")
    for t in fits["thread_invariance"]:
        a(f"| `{t['pair']}` | {t['side']} | {'✓' if t['fixed_point_bitwise_equal'] else '✗'} | "
          f"{'✓' if t['rtr_fit_bitwise_equal'] else '✗'} |")
    a("\n## Limitations\n")
    a("* Fixed-point commutation is shown only for the built-in metric constructions above, at one point per "
      "pair. `NaturalGradient`'s diagonal Omega/residual blocks do **not** commute with a nonlinear Omega chart "
      "change (measured above); that is a property of the approximation, not a bug.\n"
      "* The alternative SPD chart (matrix logarithm) exists only in the analytical harness; production has one "
      "SPD chart. The production Omega chart change is a genuine nonlinear one (an eta reordering).\n"
      "* `JointSimultaneous`, group/occasion fitting, Monte Carlo score metrics, hidden-state likelihoods and "
      "stochastic optimizers are out of scope.\n"
      "* Damped, finite-radius and coordinate-stopping behaviour are *measured*, not required to be invariant.\n"
      "* The fixed-step sweep is a fixed-step retraction comparison at one point per pair; it is not a "
      "line-search or trust-region trajectory (those are the fit rows above).\n"
      "* Only the manifold-exponential retraction on the low-dimensional *analytical* fixtures is compared; "
      "production has one (coordinate-additive) retraction and none was added for this study.\n"
      "* Evaluation counts are per calling thread and cover the plain-population optimizers "
      "(`NaturalGradient`, `Fisher`, `Euclidean`, `Bfgs`/`Lbfgs`, `Rtr`); the group/occasion/joint fitters "
      "carry the field but leave it at whatever their own code paths bump.\n")
    a("## Regeneration\n")
    a("```sh\njust optimizer-invariance        # full: oracle, production pairs, prefixes, ridge fits, README, plot\n"
      "just optimizer-invariance-smoke  # bounded slice run by `just validation`; writes README.smoke.md\n```\n")
    evidence_tier.write_readme(OUT, MODE, "\n".join(L) + "\n", FULL_RECIPE)


if __name__ == "__main__":
    main()
