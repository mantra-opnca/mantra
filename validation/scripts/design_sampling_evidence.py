#!/usr/bin/env python3
"""Sampling-design (observation-time) D-optimization evidence (issues #45, #49).

`python3 validation/scripts/design_sampling_evidence.py .` regenerates the fixtures and the
independent analytical oracle, runs the real `mantra design-sampling` CLI on the oral (interior
optimum) and IV-bolus (boundary supremum) cases, checks every number the README states against the
reference, draws the figures and rewrites validation/design_sampling/README.md. Exits non-zero on
any disagreement.
"""
import json
import math
import runpy
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/design_sampling"
FIX, REP, ASSETS = DIR / "fixtures", DIR / "reports", DIR / "assets"
for d in (REP, ASSETS):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "generate_design_sampling_fixtures.py"), str(ROOT)], check=True)
oracle_ns = runpy.run_path(str(HERE / "design_sampling_oracle.py"), run_name="oracle", init_globals={})
oracle = json.loads((REP / "oracle.json").read_text())

# Independent numpy generator -> replicate datasets, then the mantra fits of them (heavy test).
subprocess.run([sys.executable, str(HERE / "design_sampling_independent_generator.py"), str(ROOT)], check=True)
subprocess.run([sys.executable, str(HERE / "release.py"), "test", "-p", "mantra-design", "--test", "sampling_design",
                "--", "an_independent_generator", "--ignored"],
               check=True, cwd=ROOT, env={**__import__("os").environ, "MANTRA_WRITE_EVIDENCE": "1"})
indep = json.loads((REP / "independent_generator_recovery.json").read_text())


def cli(kind, request_name, output):
    # The prebuilt binary, never `cargo run`: a relink inside the validation graph removes
    # `target/release/mantra` while another node is executing it.
    cmd = [str(ROOT / "target/release/mantra"), "design-sampling",
           str(FIX / f"{kind}.model.json"), str(FIX / f"{kind}.events.json"),
           str(FIX / request_name), "--output", str(REP / output)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return json.loads((REP / output).read_text())


# The IV-bolus request: K = 2, reference is the boundary supremum's t_2 with t_1 -> 0.
iv_request = {
    "schema_version": "mantra.experimental-design-request/v1alpha3",
    "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                    "local_point": {"coordinates": [
                        {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                        {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0}]}},
    "design": {"horizon": {"start": 0.0, "end": 24.0},
               "groups": [{"id": "all", "subjects": [f"subject-{i}" for i in range(1, 25)],
                           "samples": [{"id": "slot_1", "time": 1.0}, {"id": "slot_2", "time": 6.0}]}]},
    "search": {"starts": 6, "seed": 20260929, "max_iterations": 300, "gradient_tolerance": 1e-6,
               "start_spread": 1.0, "comparators": {"grid_points": 30, "grid_limit": 20000, "euclidean": False}},
    "references": [{"kind": "analytical",
                    "source": "closed form: det G ~ e^{-2k(t1+t2)} (t2-t1)^2, supremum at t1 -> 0, t2 = V/CL",
                    "design": {"id": "supremum", "groups": [{"group": "all", "times": {
                        "slot_1": 1e-3, "slot_2": oracle["iv_bolus_k2"]["supremum_t2"]}}]}}],
}
(FIX / "iv_bolus.design-request.json").write_bytes((json.dumps(iv_request, indent=2) + "\n").encode())

oral = cli("oral", "oral.design-request.json", "oral.design-report.json")
iv = cli("iv_bolus", "iv_bolus.design-request.json", "iv_bolus.design-report.json")

failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
    return "pass" if ok else "**FAIL**"


def times_of(design):
    g = design["groups"][0]
    return [g["times"][f"slot_{i + 1}"] for i in range(len(g["times"]))]


def selected_branch(report):
    search = report["search"]
    return next(b for b in search["branches"] if b["branch"]["id"] == search["selected_branch"])


sel = oral["selected"]
sel_times, sel_value = times_of(sel["design"]), sel["value"]
br = selected_branch(oral)
grid = oral["search"]["grid_comparator"]
o = oracle["oral_k3"]
names = oral["information"]["parameters"]
base_info = oral["baseline"]["worlds"][0]["information"]
sim = oral["simulation_estimation"]
tbl = lambda rows: "\n".join(rows)

# ---- checks ---------------------------------------------------------------------------------
dt = max(abs(a - b) for a, b in zip(sel_times, o["optimum_times"]))
dphi = sel_value - o["optimum_log_det"]
c1 = check(dt < 2e-3, f"selected times within 2e-3 of analytical optimum (got {dt:.2e})")
c2 = check(abs(dphi) < 1e-6, f"selected log det within 1e-6 of analytical (got {dphi:.2e})")
c3 = check(grid["selected_minus_best"] >= -1e-9, "selected >= best grid schedule")
fim_err = max(
    abs(a - b) / max(abs(b), 1.0)
    for ra, rb in zip(base_info, oracle["fixed_schedule_fim"]["oral"]["values"])
    for a, b in zip(ra, rb))
c4 = check(fim_err < 1e-5, f"baseline FIM matches the oracle cell by cell (max rel {fim_err:.2e})")
best = br["starts"][br["best_start"]]
c5 = check(best["converged"] and br["agreeing_starts"] >= 6, "selected converged; >= 6 starts agree")
# The exact time derivative (observation-rate plan, dual numbers) against the oracle's analytic
# gradient (sympy d/dt of the sensitivities) at the non-stationary baseline, and the central
# differences of the criterion converging to it; flipped-sign and 1%-scaled gradients are the controls.
checks = oral["time_derivative_check"]
exact = np.array([c["declared"] for c in checks])
an = np.array(o["analytic_gradient_baseline"])
grad_err = float(np.max(np.abs(an - exact)))
grad_band = 1e-8 * float(np.max(np.abs(an)))
c6b = check(grad_err < grad_band and float(np.min(np.abs(an))) > 0.03,
            f"exact gradient equals the analytic gradient at the baseline (max abs {grad_err:.1e}, band {grad_band:.1e})")
ctl_sign = float(np.max(np.abs(an + exact))); ctl_scale = float(np.max(np.abs(an - 1.01 * exact)))
c6c = check(ctl_sign > grad_band and ctl_scale > grad_band, "sign-flipped and 1%-scaled gradients fail that band")
cd_finest = np.array([c["central_differences"][-1][1] for c in checks])
cd_err = float(np.max(np.abs(cd_finest - exact)))
c6 = check(cd_err < 1e-6 * float(np.max(np.abs(an))), "central differences of the criterion converge to the exact gradient")
sel_gradient = [g for _, g in sel["gradient"]]

# committed request/report artifacts validate against the generated schemas; a mutated report must not
import jsonschema  # noqa: E402
SCHEMAS = ROOT / "schemas"
req_schema = json.loads((SCHEMAS / "experimental-design-request.schema.json").read_text())
rep_schema = json.loads((SCHEMAS / "experimental-design-report.schema.json").read_text())
artifacts = [("fixtures/oral.design-request.json", req_schema), ("fixtures/iv_bolus.design-request.json", req_schema),
             ("reports/oral.design-report.json", rep_schema), ("reports/iv_bolus.design-report.json", rep_schema)]
schema_rows = []
for rel, sch in artifacts:
    errs = list(jsonschema.Draft202012Validator(sch).iter_errors(json.loads((DIR / rel).read_text())))
    schema_rows.append(f"| `{rel}` | {check(not errs, f'{rel} validates against its schema: ' + '; '.join(e.message[:80] for e in errs[:2]))} |")
mutated = json.loads((REP / "oral.design-report.json").read_text())
mutated["baseline"]["design"] = "not-an-object"
c_mut = check(len(list(jsonschema.Draft202012Validator(rep_schema).iter_errors(mutated))) > 0,
              "a mutated report (wrong type at baseline.times) is rejected by the report schema")
schema_table = "\n".join(schema_rows)
iv_sel = iv["selected"]
iv_times = times_of(iv_sel["design"])
c7 = check(iv_times[0] < 0.05 and abs(iv_times[1] - 5.0) < 0.05,
           f"IV bolus approaches the boundary supremum t=(0, V/CL=5): {iv_times}")
c8 = check(iv_sel["value"] < oracle["iv_bolus_k2"]["supremum_log_det"], "IV value stays below the supremum")
def boundary_rows(name, rep):
    b = rep["selected"]["boundary"]
    return "\n".join(
        f"| {name} | `{c['label']}` | {c['gap']:.4g} | {c['gap_fraction_of_horizon']:.2e} | "
        f"{'active' if c['active'] else 'interior'} | {c['closing_derivative']:+.4g} |"
        for c in b["constraints"])


ob, ib = oral["selected"]["boundary"], iv["selected"]["boundary"]
c_b1 = check(ob["active"] == [] and ob["pressing"] == [], "oral optimum has no active boundary constraint")
c_b2 = check(ib["active"] == ["horizon_start:slot_1"] and ib["pressing"] == ["horizon_start:slot_1"],
             "IV bolus: only t_1 -> 0 is active, and the criterion presses into it")
boundary_table = boundary_rows("oral (K=3)", oral) + "\n" + boundary_rows("IV bolus (K=2)", iv)
prov = oral["provenance"]
rt = oral["runtime"]
for s in sim["designs"]:
    d = s["denominators"]
    check(d["converged"] + d["not_converged"] + d["fit_errors"] + d["simulation_failures"] == d["requested"],
          f"{s['label']} denominators sum to requested")

# ---- Ka tail statistics (measured, then described) --------------------------------------------
def ka_tail(label):
    sch = next(x for x in sim["designs"] if x["label"] == label)
    ka_i = sim["parameters"].index("log_Ka")
    rows = [(r["estimates"][ka_i], r["status"]) for r in sch["replicates"] if r["estimates"]]
    err = np.array([e - math.log(oracle["truth"]["Ka"]) for e, _ in rows])
    est = np.array([math.exp(min(e, 700.0)) for e, _ in rows])
    conv = np.array([st == "converged" for _, st in rows])
    out = np.abs(err) > 1.0
    q1, q3 = np.percentile(err, [25, 75])
    return {"n": len(rows), "runaway": int(out.sum()), "runaway_converged": int((out & conv).sum()),
            "max_estimate": float(est.max()), "robust_sd": float((q3 - q1) / 1.349),
            "bulk_sd": float(err[~out].std(ddof=1))}


tail = {lab: ka_tail(lab) for lab in ("baseline", "selected")}
pred_ka = next(p for p in next(x for x in sim["designs"] if x["label"] == "baseline")["summaries"]
               if p["parameter"] == "log_Ka")["predicted_se"]
c9 = check(tail["selected"]["runaway"] == 0, "selected schedule has no runaway Ka replicate")
c10 = check(abs(tail["baseline"]["robust_sd"] / pred_ka - 1) < 0.25,
            "baseline bulk (robust SD) agrees with the FIM-predicted SE of Ka")

# ---- figures ---------------------------------------------------------------------------------
style.use()
logdet = oracle_ns["logdet"]
T = 24.0
t_opt = o["optimum_times"]

# 1. criterion landscape: (t2, t3) with t1 at the optimum, marks
fig, ax = plt.subplots(figsize=(7, 5.2))
g2 = np.linspace(0.3, 12, 170)
g3 = np.linspace(1.0, 23, 170)
Z = np.full((len(g3), len(g2)), np.nan)
for i, b in enumerate(g3):
    for j, a in enumerate(g2):
        if a < b and a > t_opt[0]:
            v = logdet("oral", [t_opt[0], a, b])
            Z[i, j] = v if np.isfinite(v) else np.nan
im = ax.contourf(g2, g3, Z, levels=np.linspace(np.nanmax(Z) - 8, np.nanmax(Z), 17), cmap="viridis", extend="min")
fig.colorbar(im, ax=ax, label=r"$\log\det G$")
ax.plot(t_opt[1], t_opt[2], "*", color=style.ORANGE, ms=16, label="analytical optimum (scipy)")
ax.plot(sel_times[1], sel_times[2], "o", mfc="none", mec=style.PINK, ms=14, mew=2, label="mantra selected")
ax.plot(6.0, 12.0, "s", color=style.BLUE, ms=9, label="baseline (2, 6, 12)")
ax.set_xlabel("t2 (h)"); ax.set_ylabel("t3 (h)")
ax.set_title(f"D-criterion slice at t1 = {t_opt[0]:.2f} h")
ax.legend(loc="lower right", fontsize=8)
fig.savefig(ASSETS / "criterion_landscape.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# 2. optimizer traces
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for s in br["starts"]:
    vals = [-it["value"] for it in s["trace"]]
    axs[0].plot(range(len(vals)), [v - o["optimum_log_det"] for v in vals], label=s["label"])
    axs[1].plot(range(len(s["trace"])), [max(it["gradient_norm"], 1e-16) for it in s["trace"]])
axs[0].set_yscale("symlog", linthresh=1e-6); axs[0].set_xlabel("iteration"); axs[0].set_ylabel(r"$\Phi - \Phi^*_{analytical}$")
axs[0].set_title("D-criterion per iteration, every start"); axs[0].legend(fontsize=7, ncol=2)
axs[1].set_yscale("log"); axs[1].set_xlabel("iteration"); axs[1].set_ylabel("chart gradient norm")
axs[1].set_title("gradient norm (ordered-simplex chart)")
fig.savefig(ASSETS / "optimizer_traces.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# 3. recovery: empirical SD vs design-predicted SE
fig, ax = plt.subplots(figsize=(7.5, 4.4))
labels = ["baseline", "selected"]
x = np.arange(len(names)); w = 0.2
for k, (lab, colour) in enumerate(zip(labels, [style.BLUE, style.TEAL])):
    s = next(s for s in sim["designs"] if s["label"] == lab)
    emp = [next(p for p in s["summaries"] if p["parameter"] == n)["converged_only"]["sd"] for n in names]
    pred = [next(p for p in s["summaries"] if p["parameter"] == n)["predicted_se"] for n in names]
    ax.bar(x + (k * 2 - 1.5) * w, emp, w, color=colour, label=f"{lab}: empirical SD")
    ax.bar(x + (k * 2 - 0.5) * w, pred, w, color=colour, alpha=0.45, hatch="//", label=f"{lab}: FIM-predicted SE")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([q.replace("log_", "") for q in names])
ax.set_ylabel("SD of log estimate"); ax.set_title(f"{sim['spec']['replicates']} keyed replicates per schedule")
ax.legend(fontsize=7)
fig.savefig(ASSETS / "recovery_sd.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# 4. Ka estimates per replicate
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ka = names.index("log_Ka")
lo, hi = -0.4, 1.0
edges = np.linspace(lo, hi, 71)
for lab, colour in zip(["baseline", "selected"], [style.BLUE, style.TEAL]):
    s_ = next(s_ for s_ in sim["designs"] if s_["label"] == lab)
    est = np.array([r["estimates"][ka] for r in s_["replicates"] if r["estimates"]]) / math.log(10.0)
    outside = int(((est < lo) | (est > hi)).sum())
    ax.hist(np.clip(est, lo, hi), bins=edges, alpha=0.75, color=colour,
            label=f"{lab} ({outside} outside the plotted range, piled in the last bin)")
ax.axvline(math.log10(oracle["truth"]["Ka"]), color=style.ORANGE, ls="--", label="truth Ka = 1.2 /h")
ax.set_xlabel("log10 estimated Ka"); ax.set_ylabel("replicates"); ax.legend(fontsize=7)
ax.set_title("absorption-rate estimates (every replicate that returned one)")
fig.savefig(ASSETS / "ka_estimates.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# 5. the central differences of the criterion against its exact time derivative
fig, ax = plt.subplots(figsize=(7, 4.2))
hs = [h for h, _ in checks[0]["central_differences"]]
err = [max(max(abs(c["central_differences"][k][1] - c["declared"]) for c in checks), 1e-16) for k in range(len(hs))]
ax.loglog(hs, err, "o-", color=style.TEAL, label="at the baseline")
ax.set_xlabel("time step (fraction of the horizon)"); ax.set_ylabel(r"max $|g_{cd}(h) - g_{exact}|$")
ax.set_title("central differences of the criterion converge to its exact time derivative"); ax.legend(); ax.invert_xaxis()
fig.savefig(ASSETS / "gradient_step.png", dpi=140, bbox_inches="tight"); plt.close(fig)

# ---- README ----------------------------------------------------------------------------------
fmt = lambda v, n=4: "—" if v is None else f"{v:.{n}f}"
starts = "\n".join(
    f"| {s['index']} | {s['label']} | {', '.join(fmt(t, 3) for t in times_of(s['start']))} | "
    f"{', '.join(fmt(t, 4) for t in times_of(s['final_design']))} | {fmt(s['final_value'], 6)} | {s['reason']} | "
    f"{len(s['trace'])} | {s['optimizer_evaluations']} |"
    for s in br["starts"])
sim_rows = []
for s in sim["designs"]:
    d = s["denominators"]
    for p in s["summaries"]:
        c = p["converged_only"]
        sim_rows.append(
            f"| {s['label']} ({', '.join(fmt(t, 2) for t in times_of(s['design']))}) | {p['parameter']} | "
            f"{d['converged']}/{d['requested']} | {fmt(c['bias'], 4)} ± {fmt(c['bias_mc_error'], 4)} | "
            f"{fmt(c['sd'], 4)} | {fmt(p['predicted_se'], 4)} | {fmt(p['sd_over_predicted_se'], 2)} | "
            f"{fmt(p['coverage_all_requested'], 3)} ± {fmt(p['coverage_mc_error'], 3)} |")
fitse_rows = []
for s in sim["designs"]:
    d = s["denominators"]
    for p in s["summaries"]:
        fitse_rows.append(
            f"| {s['label']} | {p['parameter']} | {fmt(p['mean_fit_se'], 4)} | {fmt(p['sd_over_mean_fit_se'], 2)} | "
            f"{fmt(p['mean_fit_interval_width'], 3)} | {fmt(p['fit_coverage_all_requested'], 3)} | "
            f"{fmt(p['fit_coverage_given_covariance'], 3)} | {fmt(p['relative_bias'], 4)} / {fmt(p['median_relative_bias'], 4)} |")
cov_rows = "\n".join(
    f"| {s['label']} | {s['denominators']['covariance_succeeded']} | {s['denominators']['covariance_failed']} | "
    f"{s['runtime']['wall_seconds']:.1f} | {s['runtime']['fit_iterations']} |"
    for s in sim["designs"])
indep_rows = "\n".join(
    f"| {lab} | {name} | {r['converged']}/200 | {r['bias']:+.4f} | {r['independent_sd']:.4f} | {r['mantra_simulated_sd']:.4f} | {r['ratio']:.2f} |"
    for lab, rows in indep.items() for name, r in rows.items())
den_rows = "\n".join(
    f"| {s['label']} | {s['denominators']['requested']} | {s['denominators']['converged']} | "
    f"{s['denominators']['not_converged']} | {s['denominators']['fit_errors']} | {s['denominators']['simulation_failures']} |"
    for s in sim["designs"])
fim_rows = "\n".join(
    f"| {names[i]} | " + " | ".join(f"{base_info[i][j]:.6g} / {oracle['fixed_schedule_fim']['oral']['values'][i][j]:.6g}" for j in range(3)) + " |"
    for i in range(3))
grad_rows = "\n".join(
    f"| `{c['coordinate']}` | {c['declared']:.10g} | " + " | ".join(f"{v:.10g}" for _, v in c["central_differences"]) + " |"
    for c in checks)
info = oral["information"]

readme = f"""# Sampling-design (observation-time) D-optimization (issues #45, #49)

*Generated by `python3 validation/scripts/design_sampling_evidence.py .` (`just design-sampling`); do not edit by hand.*

Issue #45 is G1 criterion 11. This is the smallest vertical slice: **one compiled model, one group with a fixed
subject count, `K` movable observation times `0 < t_1 < … < t_K < T_max`, and D-optimality
`Φ_D = log det G(ξ, Θ)`**, checked against an independent analytical optimum, a separate comparator
search, and by simulation-estimation against a baseline schedule. It runs on the `v1alpha2` design contract of
#49 (one group, the eta-zero operator, the D-criterion); the rest of #49 has its own pages: the design information
operators (`design_information`), the criteria (`design_criteria`) and the design space, allocation, worlds,
comparisons and simulation-estimation studies beside them.

## The declared information object

Every value below states its expectation, chart and random-effect treatment; a bare "FIM" is not used.

| field | value |
|---|---|
| operator | `{info['operator']}` |
| parameters (chart) | {', '.join(info['parameters'])} — {info['chart']} |
| expectation | {info['expectation']} |
| random-effect treatment | {info['random_effect_treatment']} |
| observation model | {info['observation_model']} |
| censoring / missing | {info['censoring_treatment']}; {info['missing_treatment']} |
| time derivative | {info['time_derivative_provenance']} |
| singularity policy | `non_evaluable`, reciprocal-condition floor 1e-12 — a rank-deficient schedule is reported not evaluable, never scored `-inf` and never silently ridged |

The subjects are 24 identical-design subjects; `G` sums their contributions. The information is a
**conditional design approximation**: it is evaluated at `η = 0` and does not marginalize the IIV (on CL only).
The compiler requires one subject-level random-effect block, so the fixtures carry `ω²_CL = 0.04` although the
eta-zero FIM does not depend on it. See "What the FIM does not know" below for the consequence.

## Fixtures

`fixtures/oral.*` (primary; first-order absorption, CL/V/Ka, additive error, truth CL = 4, V = 20, Ka = 1.2,
σ = 0.25, dose 100, `T_max` = 24 h, `K` = 3) and `fixtures/iv_bolus.*` (CL/V only). Template observation values
are the noise-free closed-form predictions; the information object never reads them. Fixtures come from
`validation/scripts/generate_design_sampling_fixtures.py`.

**Why the oral model is the optimum comparator and IV bolus is not.** For IV bolus with `x = (CL/V) t`,
`det G ∝ e^(−2(x₁+x₂)) (x₂ − x₁)²`, which is strictly decreasing in `x₁`: the K = 2 D-optimum is the boundary
supremum `t₁ → 0`, `t₂ → V/CL = 5 h`, **not attained on the open interval**. An interior optimizer cannot
be validated against a point it cannot reach, so IV bolus is used for the closed-form fixed-schedule check and to
show the search approaches the supremum without exceeding it (below); the oral model has an interior optimum.

## Independent reference

`validation/scripts/design_sampling_oracle.py` shares no code with mantra: sympy derivatives of the closed-form
concentration, its own FIM assembly `N Σ J Jᵀ / σ²`, and scipy BFGS over a plain softmax parameterization of ordered
times (40 starts; all reach `Φ` within {(o['start_values_min_max'][1] - o['start_values_min_max'][0]):.1e} of each other).

| | t₁ | t₂ | t₃ | Φ_D | check |
|---|---|---|---|---|---|
| analytical optimum (scipy) | {o['optimum_times'][0]:.5f} | {o['optimum_times'][1]:.5f} | {o['optimum_times'][2]:.5f} | {o['optimum_log_det']:.8f} | |
| mantra selected | {sel_times[0]:.5f} | {sel_times[1]:.5f} | {sel_times[2]:.5f} | {sel_value:.8f} | max Δt {dt:.1e} {c1}; ΔΦ {dphi:.1e} {c2} |
| best of the {grid['evaluated'] + grid['infeasible']}-schedule grid comparator ({grid['grid_points']} points) | {times_of(grid['best'])[0]:.3f} | {times_of(grid['best'])[1]:.3f} | {times_of(grid['best'])[2]:.3f} | {grid['best_value']:.6f} | selected − best = {grid['selected_minus_best']:.4f} {c3} |
| baseline | 2.0 | 6.0 | 12.0 | {oral['baseline']['value']:.6f} | D-efficiency {oral['baseline_efficiency']:.3f} |

![criterion landscape](assets/criterion_landscape.png)

### Fixed-schedule information: mantra / oracle, baseline schedule

{c4}: max relative difference {fim_err:.1e}.

| | log_CL | log_V | log_Ka |
|---|---|---|---|
{fim_rows}

### Every start is kept

{c5}. Selected start {br['best_start']}; {br['agreeing_starts']} of {len(br['starts'])} starts agree with it.
The run used {oral['information']['evaluations']} information evaluations
({oral['search']['not_evaluable_evaluations']} trials not evaluable).

| # | start | start times | final times | final Φ | reason | iterations | optimizer evals |
|---|---|---|---|---|---|---|---|
{starts}

![optimizer traces](assets/optimizer_traces.png)

## Optimizer wiring

The search runs on the shared `rtr_core::minimize_on_manifold` over an `OrderedSimplex` factor on the slack times
(`ξ_k = ln(Δ_k/Δ_{{K+1}})`, `Δ` the increments to `T_max`), so strict ordering and `T_max` hold by construction. The
core pulls the criterion's time-space gradient back through the chart's **exact** Jacobian; the trust region's
Hessian model is the central difference of that gradient in the chart coordinates (a named model of the
curvature; steps are accepted on the criterion itself).

### The exact time derivative

The criterion's derivative in each time is exact: the observed concentration's time derivative from the system's
right-hand side on its jets (`mantra_information::observation_rate_package`) and the information formula on dual
numbers, contracted with the D-criterion's `G⁻¹`.

**Independent analytic gradient.** The oracle differentiates the sensitivities symbolically
(`∂Φ/∂t_j = tr(G⁻¹ ∂G/∂t_j)`, sympy, no differencing). At the non-stationary baseline it is
({', '.join(f'{g:.6g}' for g in an)}); mantra's exact gradient differs by at most
{grad_err:.1e} (band {grad_band:.1e}): {c6b}. Negative controls: a sign-flipped gradient misses by {ctl_sign:.2g} and a
1%-scaled one by {ctl_scale:.2g}, both outside the band: {c6c}. Central differences of the criterion itself, over moved
event documents, converge to it ({c6}: at 1e-5 of the horizon within {cd_err:.1e}). At the selected schedule the gradient is
{', '.join(f'{g:.1e}' for g in sel_gradient)}; the oracle's analytic gradient there is
{', '.join(f'{g:.1e}' for g in o['analytic_gradient_optimum'])}.

![gradient step](assets/gradient_step.png)

| time | exact | central difference at 1e-2 | 1e-3 | 1e-4 | 1e-5 (fraction of the horizon) |
|---|---|---|---|---|---|
{grad_rows}

## IV bolus: a boundary supremum

K = 2, baseline (1, 6). Closed-form `Φ` at the baseline {oracle['iv_bolus_k2']['closed_form_log_det_baseline']:.6f} vs
mantra {iv['baseline']['value']:.6f}. The supremum is `Φ_sup` = {oracle['iv_bolus_k2']['supremum_log_det']:.6f} at `(0, 5)`.
mantra selects t = ({iv_times[0]:.4f}, {iv_times[1]:.4f}), Φ = {iv_sel['value']:.6f}: {c7}; {c8}.

## Active-boundary diagnostics

Each report lists every constraint of the selected design: each sample's distance to the horizon's start and end and the
spacing between consecutive samples. A constraint is
**active** when its slack is below {oral['selected']['boundary']['active_gap_fraction']:.0%} of the horizon (a recorded definition, not a
tolerance on optimality). `closing derivative` is the criterion's gradient along the direction that closes it
(`horizon_start`: the sample toward 0; `spacing`: the two samples toward each other; `horizon_end`: the sample toward `T_max`); a positive
value on an active constraint means the criterion is still increasing into the boundary, so the value is a boundary
supremum rather than an interior optimum ({c_b1}; {c_b2}).

| case | constraint | gap | gap / horizon | status | closing derivative |
|---|---|---|---|---|---|
{boundary_table}

## Provenance and runtime

Every report records `engine_version` {prov['engine_version']}, `os` {prov['os']}, `arch` {prov['arch']}, `rustc`
{prov['rustc']} (and `git_commit` when the build sets `GIT_HASH`); these are thread-count independent, so the report
stays bitwise identical for 1 vs 4 threads. Stage wall-clock (`runtime`, masked in that comparison), oral run:
search {rt['search_wall_seconds']:.2f} s, comparator {rt['comparator_wall_seconds']:.2f} s, simulation-estimation
{rt['simulation_estimation_wall_seconds']:.2f} s.

## Simulation-estimation

{sim['spec']['replicates']} keyed replicates per schedule (fixed before running: Monte Carlo error of an SD ratio ≈ 1/√(2·400) = 3.5%,
of a coverage ≤ 2.5%), simulated from the truth with seed {sim['spec']['seed']} / run id `{sim['spec']['run_id']}`. The same keys give the
same random effects for each subject and the same standardized residual draw for each record (its own record-keyed
stream) across the baseline, selected and reference schedules (common random numbers). Each replicate is fitted with the default `Rtr` from
{sim['spec']['start_multiplier']}× the truth (not from the truth). **Every replicate stays in its denominator:**

| schedule | requested | converged | not converged | fit errors | simulation failures |
|---|---|---|---|---|---|
{den_rows}

Statistics on the log scale over converged replicates; coverage is of the design-predicted Wald interval
(`±z·√diag(G⁻¹)`) over **all requested** replicates, a non-converged replicate counting as a miss.

| schedule | parameter | converged | bias ± MC error | empirical SD | FIM-predicted SE | SD / SE | coverage ± MC error |
|---|---|---|---|---|---|---|---|
{chr(10).join(sim_rows)}

### Fit-reported standard errors

The predicted SE above is the *design's* (`sqrt(diag(G⁻¹))`, eta = 0). Each converged replicate is also asked for its own
covariance (`mantra_fit::uncertainty`, default: full observed Laplace Hessian in the model-declared chart, random effects
marginalized). Covariance failures are counted, and in "coverage / all requested" a replicate without a fit-reported SE is a
miss. Relative bias is `estimate/truth − 1` on the natural scale, mean / median (the mean is dominated by runaway replicates).

| schedule | parameter | mean fit SE | SD / mean fit SE | mean interval width (log) | coverage / all requested | coverage / covariance succeeded | relative bias (mean / median) |
|---|---|---|---|---|---|---|---|
{chr(10).join(fitse_rows)}

| schedule | covariance succeeded | covariance failed | wall time (s) | fit iterations |
|---|---|---|---|---|
{cov_rows}

Wall time is measured, not computed, and is the only report field that varies between runs and thread counts.

### Independent generator

The replicates above are drawn by mantra's own simulator. `validation/scripts/design_sampling_independent_generator.py`
draws 200 further replicates per schedule with numpy from the closed-form concentration (no mantra code) at the baseline and
the analytical-optimum schedules; mantra fits them (same start, same `Rtr`). Log-scale SD against the mantra-simulated SD of
the table above; a ratio near 1 (Monte Carlo error ≈ 7%) says the two generators agree.

| schedule | parameter | converged | bias | SD (independent data) | SD (mantra-simulated) | ratio |
|---|---|---|---|---|---|---|
{indep_rows}

![recovery](assets/recovery_sd.png)
![Ka estimates](assets/ka_estimates.png)

### Findings

* **The optimized schedule recovers what the baseline cannot, and the failure is a runaway Ka, not a flip-flop.** The
  baseline (2, 6, 12) has no sample before absorption is over, so the likelihood is flat as Ka → ∞. Its bulk is fine: the
  robust SD of log Ka is {tail['baseline']['robust_sd']:.3f} against the FIM-predicted {pred_ka:.3f}. But
  {tail['baseline']['runaway']} of {tail['baseline']['n']} replicates ran away (|log error| > 1, largest Ka = {tail['baseline']['max_estimate']:.3g} /h), and
  {tail['baseline']['runaway_converged']} of those were reported **converged** — a convergence flag at a flat boundary is not evidence of
  identification. Those replicates alone make the baseline's empirical SD {next(p for p in next(x for x in sim['designs'] if x['label']=='baseline')['summaries'] if p['parameter']=='log_Ka')['converged_only']['sd']:.2f}
  (bulk SD without them {tail['baseline']['bulk_sd']:.3f}). The selected schedule has {tail['selected']['runaway']} runaway replicates and SD ≈ the predicted SE with no bias.
  (An earlier draft of this note described the baseline as showing Ka/k flip-flop; the estimates contain no mass near k = 0.2 /h,
  so that description was wrong and is removed.)
* **The selected and reference schedules give the same replicates.** They are the same design to solver tolerance and,
  with common random numbers, their per-replicate estimates agree (asserted to 1e-3 on the log scale in the quick tier).
* **What the FIM does not know.** The eta-zero information is computed without the IIV on CL. Between-subject scatter
  `ω² = 0.04` adds `ω²/N` to the variance of the population CL estimate, so the expected SD is `√(ω²/N + SE²)`, not `SE`:
  for the selected schedule that is {math.sqrt(0.04/24 + sim['designs'][1]['summaries'][0]['predicted_se']**2):.4f} against
  an observed {sim['designs'][1]['summaries'][0]['converged_only']['sd']:.4f}, which is why CL's SD/SE is ≈ 1.76 and its predicted-interval coverage is low. V and Ka
  carry no IIV and match the prediction (SD/SE ≈ 1, coverage ≈ 0.95). The heavy test asserts the derived CL expectation. A first
  guess of "1.0–1.6 × SE" for CL was written before this was worked out and failed at 1.76; it was replaced by the derivation,
  not by a band chosen to pass.
* **The baseline was chosen after looking at the oracle's efficiencies** (candidate schedules were compared by D-efficiency
  only, before any simulation was run), to be a plausible sparse schedule that is inefficient but not hopeless: (2, 6, 12) has
  D-efficiency {oral['baseline_efficiency']:.2f}. A first candidate (6, 12, 18) had efficiency 0.007 and was rejected as a straw man.

## Reproduce

```sh
just design-sampling          # this script (release CLI; a few minutes)
cargo test -p mantra-design --test sampling_design                 # quick tier
cargo test -p mantra-design --test sampling_design -- --ignored    # heavy: 400-replicate recovery (also in just check-heavy)
cargo run -p mantra-cli -- design-sampling validation/design_sampling/fixtures/oral.model.json \\
  validation/design_sampling/fixtures/oral.events.json validation/design_sampling/fixtures/oral.design-request.json \\
  --bundle /tmp/design-bundle
```

`--bundle` writes the request, report and selected event document as a hash-verified run bundle (`mantra verify-bundle`).
The report is bitwise identical for `--threads 1` and `--threads 4` (`crates/mantra-cli/tests/design_sampling_cli.rs`).

## Files

| path | what |
|---|---|
| `fixtures/oral.{{model,events}}.json`, `fixtures/iv_bolus.{{model,events}}.json` | model packages and event templates |
| `fixtures/oral.design-request.json`, `fixtures/iv_bolus.design-request.json` | versioned `mantra.experimental-design-request/v1alpha3` |
| `reports/oracle.json` | independent analytical reference |
| `reports/oral.design-report.json`, `reports/iv_bolus.design-report.json` | `mantra.experimental-design-report/v1alpha2`: fingerprints, every branch, start and trace, comparators, reference, per-world information and criterion, time-derivative check, selected event document with lineage, replicate-level results |
| `assets/*.png` | figures above |

## Schema validation of the committed artifacts

Each committed request and report is validated against the generated Draft 2020-12 schema in `schemas/`
(`jsonschema`). A copy of the oral report with `baseline.design` replaced by a string is rejected: {c_mut}.

| artifact | validates |
|---|---|
{schema_table}

## Beyond this slice

This page is the #45 vertical slice on the #49 contract. Censored, missing, excluded and aggregate template records are
still refused as design samples; the rest of #49 (population information operators, A/c/Ds criteria and charts, windows,
spacing and optional samples, groups and allocation, Bayesian and robust worlds, the PopED/PFIM comparisons and the wider
simulation-estimation) has its own validation pages beside this one.
"""
(DIR / "README.md").write_bytes(readme.encode())
if failures:
    print("FAILED:\n  " + "\n  ".join(failures))
    sys.exit(1)
print("design_sampling evidence ok")
