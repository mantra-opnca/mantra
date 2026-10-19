#!/usr/bin/env python3
"""Uncertainty-aware decision validation (issue #66, stage 5).

`python3 validation/scripts/decision_uncertainty_evidence.py .` runs the real `mantra design` CLI with
the 20 parameter draws of validation/simulation/reports/parameter_uncertainty_source.json (a #24
geometry-provider report) and structural scenarios, and checks every reported number against
references written here with no MANTRA code: the closed-form per-draw loss and its mean / worst /
CVaR aggregates, the per-draw optimum T/A_w, a first-order (delta-method) SD of the optimum from the
draws' own log-covariance, and per-draw best grid values. Regenerates
validation/decision_uncertainty/README.md. Exits non-zero on any disagreement.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

TARGET = 40.0
MODEL = "validation/geometric_uncertainty/fixtures/positive_initial.model.json"
SCENARIO_MODEL = "fixtures/one_compartment_oral.model.json"
EVENTS = "fixtures/one_compartment_oral.events.json"
REPORT = "validation/simulation/reports/parameter_uncertainty_source.json"


def cum_auc(t, p):
    cl, v, ka = p
    k = cl / v
    return ka / (v * (ka - k)) * ((1 - math.exp(-k * t)) / k - (1 - math.exp(-ka * t)) / ka)


def metric(kind):
    return {"target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
            "metric": {"kind": kind}}


def loss(reduction):
    return {"id": "auc", "role": "objective",
            "statistic": {"kind": "target_loss", "metric": metric("integral"), "error": "log_ratio",
                          "target": TARGET, "reduction": reduction}}


def request(treatment, domain, strategy, robustness=None, criteria=None):
    return {"schema_version": "mantra.decision-request/v1alpha1",
            "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"}, "domain": domain, "unit": "mg"}],
            "criteria": criteria or [loss("rmse")], "parameter_treatment": treatment,
            "robustness": robustness or {}, "strategy": strategy, "population": {"kind": "typical"}}


def run(root, name, req, extra=()):
    fx = root / "validation/decision_uncertainty/fixtures"
    (fx / f"{name}.decision-request.json").write_bytes((json.dumps(req, indent=2) + "\n").encode())
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    out = root / f"validation/decision_uncertainty/reports/{name}.json"
    subprocess.run([binary, "design", MODEL, EVENTS, str(fx / f"{name}.decision-request.json"),
                    "--output", str(out), *extra], check=True, cwd=root)
    return json.loads(out.read_text())


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def main(root):
    root = Path(root).resolve()
    style.use()
    failures = []
    draws = json.loads((root / REPORT).read_text())["draws"]
    natural = [d["natural_values"][:3] for d in draws]
    uq = ["--parameter-uncertainty-report", REPORT]

    # A. aggregation of the per-draw loss at a fixed dose
    dose = 60.0
    per = [abs(math.log(dose * cum_auc(24.0, p) / TARGET)) for p in natural]
    srt = sorted(per, reverse=True)
    agg_cases = [("expected_over_parameter_draws", {}, sum(per) / len(per), "mean of 20 draws"),
                 ("worst_case_over_draws", {}, srt[0], "worst draw (minimax)"),
                 ("worst_case_over_draws", {"tail_fraction": 0.25}, sum(srt[:5]) / 5, "CVaR: mean of worst 5 of 20")]
    rows_a = []
    for treatment, robustness, want, label in agg_cases:
        rep = run(root, f"aggregate_{treatment}_{robustness.get('tail_fraction', 'none')}",
                  request(treatment, {"kind": "discrete", "values": [dose]}, {"kind": "enumerate"}, robustness), uq)
        c = rep["candidates"][0]["criteria"][0]
        got = c["value"]
        ok = abs(got - want) <= 1e-5 * max(want, 1e-3) and all(
            abs(w["value"] - x) <= 1e-5 * max(x, 1e-3) for w, x in zip(c["by_world"], per))
        rows_a.append([treatment, label, f"{got:.8g}", f"{want:.8g}", sum(w["in_aggregate"] for w in c["by_world"]), "yes" if ok else "**NO**"])
        if not ok:
            failures.append(f"aggregate {label}: {got} vs {want}")

    # B. draw-and-reoptimize, continuous: per-draw optimum T/A_w and its spread
    rep = run(root, "reoptimize_continuous",
              request("expected_over_parameter_draws",
                      {"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 50.0},
                      {"kind": "optimize"}, {"reoptimize_per_world": True, "decision_covariance": True},
                      [loss("mean_squared_error")]), uq)
    re = rep["reoptimization"]
    wants = [TARGET / cum_auc(24.0, p) for p in natural]
    got = [w["selected"]["dose"][0] for w in re["worlds"]]
    worst_rel = max(abs(g - w) / w for g, w in zip(got, wants))
    mean_log = sum(math.log(cum_auc(24.0, p)) for p in natural) / len(natural)
    main_want = math.exp(math.log(TARGET) - mean_log)
    main_got = rep["optimization"]["starts"][0]["final_point"]["dose"][0]
    emp = re["coordinate_summaries"][0]
    m, s = sum(wants) / len(wants), math.sqrt(sum((x - sum(wants) / len(wants)) ** 2 for x in wants) / len(wants))
    ok_b = worst_rel < 1e-4 and abs(main_got - main_want) < 1e-4 * main_want and abs(emp["standard_deviation"] - s) < 1e-3 * s
    # delta method from the draws' own log-covariance of (CL, V, Ka)
    logs = np.log(np.array(natural))
    cov = np.cov(logs.T, bias=True)
    def ln_dstar(l):
        return math.log(TARGET) - math.log(cum_auc(24.0, [math.exp(x) for x in l]))
    base = logs.mean(axis=0)
    grad = np.array([(ln_dstar(base + e) - ln_dstar(base - e)) / (2e-6) for e in np.eye(3) * 1e-6])
    delta_sd_ln = math.sqrt(float(grad @ cov @ grad))
    emp_sd_ln = math.sqrt(sum((math.log(w) - sum(math.log(x) for x in wants) / len(wants)) ** 2 for w in wants) / len(wants))
    ok_delta = abs(delta_sd_ln - emp_sd_ln) <= 0.15 * emp_sd_ln
    # MANTRA's own implicit-function covariance of the *fitted-point* optimum, against an independent
    # reference: D* = T / A(theta_hat), dD*/dcoordinate_k = -D* d ln A / d coordinate_k in the log
    # chart of each fixed effect, Sigma_D = J Sigma J^T with Sigma the draws' log-covariance.
    dc = rep["decision_covariance"]
    pfit = {p["id"]: p["value"] for p in json.loads((root / MODEL).read_text())["scientific_model"]["parameters"]}
    fitted = [pfit["CL"], pfit["V"], pfit["Ka"]]
    d_fit = TARGET / cum_auc(24.0, fitted)

    def ln_auc(shift):
        return math.log(cum_auc(24.0, [f * math.exp(x) for f, x in zip(fitted, shift)]))

    jac_ref = np.array([-d_fit * (ln_auc(e) - ln_auc(-e)) / 2e-6 for e in np.eye(3) * 1e-6])
    var_ref = float(jac_ref @ cov @ jac_ref)
    if dc["status"] != "computed":
        sys.exit(f"decision covariance was refused for the smooth interior fixture: {dc['reasons']}")
    ok_cov = True
    if ok_cov:
        res = dc["result"]
        jac_got = np.array(res["jacobian"][0])
        var_got = res["covariance"][0][0]
        ok_cov = (np.max(np.abs(jac_got - jac_ref) / (1.0 + np.abs(jac_ref))) <= 2e-3
                  and abs(var_got - var_ref) <= 5e-3 * var_ref
                  and abs(res["optimum"]["dose"][0] - d_fit) <= 1e-4 * d_fit)
        cov_sd, cov_dstar = math.sqrt(var_got), res["optimum"]["dose"][0]
        emp_sd_nat = emp["standard_deviation"]
        ok_cov = ok_cov and abs(cov_sd - emp_sd_nat) <= 0.10 * emp_sd_nat
    if not ok_cov:
        failures.append(f"decision covariance: status {dc['status']} {dc.get('reasons')}, "
                        f"var {dc['result']['covariance'][0][0] if dc.get('result') else None} vs {var_ref}")
    if not ok_b:
        failures.append(f"reoptimize: worst rel {worst_rel}, main {main_got} vs {main_want}")
    if not ok_delta:
        failures.append(f"delta method SD of ln D*: {delta_sd_ln} vs empirical {emp_sd_ln}")

    # C. discrete: selection frequencies
    grid = [5.0 * k for k in range(1, 25)]
    rep = run(root, "reoptimize_discrete",
              request("expected_over_parameter_draws", {"kind": "discrete", "values": grid}, {"kind": "enumerate"},
                      {"reoptimize_per_world": True, "decision_covariance": True}), uq)
    reo = rep["reoptimization"]
    want_counts = {}
    for p in natural:
        best = min(grid, key=lambda d: abs(math.log(d * cum_auc(24.0, p) / TARGET)))
        want_counts[best] = want_counts.get(best, 0) + 1
    got_counts = {f["assignment"]["dose"][0]: f["count"] for f in reo["selection_frequencies"]}
    dcd = rep["decision_covariance"]
    ok_c = (got_counts == want_counts and dcd["status"] == "refused" and "result" not in dcd
            and any("tablet grid" in r for r in dcd["reasons"]))
    if not ok_c:
        failures.append(f"selection frequencies {got_counts} vs {want_counts}")
    main_sel = rep["candidates"][rep["selection"]["selected"]]["assignment"]["dose"][0]

    # D. scenario set
    pa = [p["value"] for p in json.loads((root / SCENARIO_MODEL).read_text())["scientific_model"]["parameters"] if p["id"] in ("CL", "V", "Ka")]
    pa = {p["id"]: p["value"] for p in json.loads((root / SCENARIO_MODEL).read_text())["scientific_model"]["parameters"]}
    pb = {p["id"]: p["value"] for p in json.loads((root / MODEL).read_text())["scientific_model"]["parameters"]}
    la = abs(math.log(dose * cum_auc(24.0, [pa["CL"], pa["V"], pa["Ka"]]) / TARGET))
    lb = abs(math.log(dose * cum_auc(24.0, [pb["CL"], pb["V"], pb["Ka"]]) / TARGET))
    rows_d = []
    for rule, want in (("weighted_mean", 0.7 * la + 0.3 * lb), ("minimax", max(la, lb))):
        rep = run(root, f"scenario_{rule}",
                  request("scenario_set", {"kind": "discrete", "values": [dose]}, {"kind": "enumerate"},
                          {"scenarios": [{"id": "alpha", "weight": 7.0}, {"id": "beta", "weight": 3.0}], "scenario_rule": rule}),
                  ["--scenario", f"alpha={SCENARIO_MODEL}", "--scenario", f"beta={MODEL}"])
        got_v = rep["candidates"][0]["criteria"][0]["value"]
        ok = abs(got_v - want) < 1e-5 * want
        rows_d.append([rule, f"{got_v:.8g}", f"{want:.8g}", "yes" if ok else "**NO**"])
        if not ok:
            failures.append(f"scenario {rule}: {got_v} vs {want}")

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(wants, bins=10, color=style.TEAL, alpha=0.85)
    ax[0].axvline(main_want, color=style.ORANGE, lw=1.5, label=f"expected-loss optimum {main_want:.1f} mg")
    ax[0].set_xlabel("per-draw optimal dose T / A_w (mg)")
    ax[0].set_ylabel("draws")
    ax[0].set_title("Draw-and-reoptimize: distribution of the optimum")
    ax[0].grid(True)
    ax[0].legend(fontsize=8)
    ax[1].bar([str(g) for g in sorted(got_counts)], [got_counts[g] for g in sorted(got_counts)], color=style.PURPLE)
    ax[1].set_xlabel("selected grid dose (mg)")
    ax[1].set_ylabel("draws selecting it")
    ax[1].set_title("Discrete selection frequencies")
    ax[1].grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(root / "validation/decision_uncertainty/assets/reoptimization.png", dpi=140)
    plt.close(fig)

    readme = f"""# Uncertainty-aware decisions (issue #66, stage 5)

Generated by `just decision-uncertainty` (`validation/scripts/decision_uncertainty_evidence.py`). Do
not edit by hand.

Two uncertainty axes stay separate. **Aleatory variability** is the `population` layer: subjects and
keyed latent draws, identical in every world and for every candidate (common random numbers, checked
in `crates/mantra-design/tests/uncertainty.rs`: two candidates of a linear model differ by exactly the
dose ratio in every realisation, and 1 and 4 threads are bitwise identical). **Epistemic uncertainty**
is the set of *worlds*: the 20 parameter draws of a #24 geometry-provider report
(`{REPORT}`, real draws of a fitted covariance, model `{MODEL}`), or declared structural scenarios.
A criterion is reduced *within* a world, then aggregated over worlds by `parameter_treatment`:
`expected_over_parameter_draws` (mean), `worst_case_over_draws` (the worst draw, or the mean of the
worst `ceil(f n)` with `tail_fraction` - CVaR), `scenario_set` (declared weights; weighted mean or
minimax). "Worse" is the criterion's own direction (a higher cost, a lower maximised value, a
violated relation). A world that failed stays in the denominator and makes the criterion not
evaluable; a hard constraint under a worst-case treatment must hold in the worst world.

Scenario: a single {dose:g} mg dose, typical subject, AUC(0-24 h) against a target of {TARGET:g},
log-ratio error. Reference: the Bateman closed form evaluated at each draw's natural parameters.

## A. Aggregation over the 20 draws at a fixed dose

{md_table(["treatment", "aggregate", "MANTRA", "closed form", "worlds in the aggregate", "agrees"], rows_a)}

Every per-draw value in `by_world` also equals its closed form to 1e-5.

## B. Draw-and-reoptimize, continuous decision

The main strategy (`optimize`, mean-square log-ratio loss, expected over draws) finds the dose
{main_got:.6g} mg; closed form `ln D* = ln T - mean_w ln A_w` gives {main_want:.6g} mg. Each draw was then
re-optimized separately: the worst relative deviation from the per-draw optimum `T / A_w` is
{worst_rel:.1e}. The empirical spread of the optimum (mean {emp["mean"]:.5g} mg, SD
{emp["standard_deviation"]:.5g} mg) equals the closed-form spread of the 20 per-draw optima (SD
{s:.5g} mg). Regret of the main selection (its cost in a draw minus that draw's optimum): mean
{re["regret"]["mean"]:.3e}, maximum {re["regret"]["maximum"]:.3e} in `{re["regret"]["worst_world"]}`.

First-order reference: the delta method on the draws' own log-covariance of (CL, V, Ka) gives
SD(ln D*) = {delta_sd_ln:.4f}; the empirical SD over the 20 draws is {emp_sd_ln:.4f}
({abs(delta_sd_ln - emp_sd_ln) / emp_sd_ln:.1%} apart; tolerance 15 %, the delta method being a
first-order approximation of a 20-draw sample).

### B2. MANTRA's implicit-function (delta) covariance of the optimum

`robustness.decision_covariance` asks for `Sigma_z = J Sigma_theta J^T` with `J = -H^-1 dg/dtheta`
at the **fitted-point** optimum (the request's own plan, not the aggregated selection): `g` is the
optimizer's natural-coordinate cost gradient, `H` its central difference in the decision and
`dg/dtheta` its central difference under a perturbed fixed-effect coordinate, `Sigma_theta` the
covariance of the 20 draws' fixed-effect coordinates. Valid only for an isolated interior optimum
with a positive-definite decision Hessian and a stable active set; otherwise the report carries the
reasons it was refused (section C, and the tests) and never a matrix.

{md_table(["quantity", "MANTRA", "independent reference", "note"], [
    ["fitted-point optimum D* (mg)", f"{res['optimum']['dose'][0]:.6g}", f"{d_fit:.6g}", "T / A(theta_hat)"],
    ["dD*/d ln CL", f"{jac_got[0]:.6g}", f"{jac_ref[0]:.6g}", "-D* d ln A / d ln CL"],
    ["dD*/d ln V", f"{jac_got[1]:.6g}", f"{jac_ref[1]:.6g}", ""],
    ["dD*/d ln Ka", f"{jac_got[2]:.6g}", f"{jac_ref[2]:.6g}", ""],
    ["Var(D*) (mg^2)", f"{var_got:.6g}", f"{var_ref:.6g}", "J Sigma J^T, Sigma = draws' log-covariance"],
    ["SD(D*) (mg)", f"{cov_sd:.5g}", f"{math.sqrt(var_ref):.5g}", f"empirical SD of the 20 re-optimized optima: {emp_sd_nat:.5g} mg"],
    ["Hessian condition", f"{res['hessian_condition']:.3g}", "", "one free coordinate"],
])}

The reference differentiates the closed-form AUC written in this script; MANTRA differentiates its
own decision gradient. They agree to 2e-3 relative in `J` and 5e-3 in the variance, and the delta SD
is within 10 % of the empirical SD of the re-optimized optima (a first-order statement about a
20-draw sample).

## C. Draw-and-reoptimize, discrete decision (5 mg tablet grid, 5-120 mg)

Selection frequencies against the independent per-draw best grid value:

{md_table(["selected dose (mg)", "draws (MANTRA)", "draws (independent)"], [[g, got_counts[g], want_counts.get(g, 0)] for g in sorted(got_counts)])}

Main (aggregate) selection: {main_sel:g} mg; it violates no hard constraint (none declared) and its
regret per draw is in `reoptimization.worlds`. No covariance is fabricated for a grid: with
`decision_covariance` requested the report says `refused` with the reason
"{dcd['reasons'][0]}" (a tablet grid has no derivative).

## D. Scenario set

Two structural scenarios (`alpha` = `{SCENARIO_MODEL}`, `beta` = `{MODEL}`), weights 7 : 3.

{md_table(["rule", "MANTRA", "closed form", "agrees"], rows_d)}

![reoptimization](assets/reoptimization.png)
"""
    (root / "validation/decision_uncertainty/README.md").write_bytes(readme.encode())
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)
    print("decision uncertainty evidence agrees with every independent reference")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
