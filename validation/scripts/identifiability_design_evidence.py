#!/usr/bin/env python3
"""Identifiability design screen evidence (issue #61).

`python3 validation/scripts/identifiability_design_evidence.py .` regenerates the fixtures and the
independent numpy/scipy oracle, runs the real `mantra identifiability` CLI on every case, checks each
number the README states against the oracle, validates the committed request/report artifacts
against their generated schemas (a mutated report is rejected), draws the figures and rewrites
validation/identifiability_design/README.md plus evidence_index.json. Exits non-zero on any
disagreement.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import subspace_angles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/identifiability_design"
FIX, REP, ASSETS = DIR / "fixtures", DIR / "reports", DIR / "assets"
ORAL_FIX = ROOT / "validation/design_sampling/fixtures"
PM_FIX = ROOT / "validation/multi_endpoint/fixtures"
for d in (REP, ASSETS):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "generate_identifiability_design_fixtures.py"), str(ROOT)], check=True)
subprocess.run([sys.executable, str(HERE / "identifiability_design_oracle.py"), str(ROOT)], check=True)
oracle = json.loads((REP / "oracle.json").read_text())

failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
    return "pass" if ok else "**FAIL**"


def cli(name, model, events, request, extra=()):
    out = REP / f"{name}.report.json"
    # The prebuilt binary, never `cargo run`: a relink inside the validation graph removes
    # `target/release/mantra` while another node is executing it.
    cmd = [str(ROOT / "target/release/mantra"), "identifiability",
           str(model), str(events), "--request", str(FIX / request), "--output", str(out), *extra]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return json.loads(out.read_text())


ORAL_M, ORAL_E = ORAL_FIX / "oral.model.json", ORAL_FIX / "oral.events.json"
AMT_M, AMT_E = FIX / "amount_one_compartment.model.json", FIX / "amount_one_compartment.events.json"
TWO_M, TWO_E = FIX / "two_compartment_oral.model.json", FIX / "two_compartment_oral.events.json"
PM_TRUTH_M = PM_FIX / "parent_metabolite_two_endpoint.model.json"
PM_START_M = PM_FIX / "parent_metabolite_two_endpoint_initial.model.json"
PM_E = PM_FIX / "parent_metabolite_two_endpoint.population.events.json"
FIT = ROOT / "validation/multi_endpoint/reports/fit.json"

reports = {
    "oral_rich": cli("oral_rich", ORAL_M, FIX / "oral_rich.events.json", "oral.eta_zero.request.json"),
    "oral_sampling_2_6_12": cli("oral_sampling_2_6_12", ORAL_M, ORAL_E, "oral.eta_zero.request.json"),
    "oral_late_only": cli("oral_late_only", ORAL_M, FIX / "oral_late.events.json", "oral.eta_zero.request.json"),
    "oral_early_two": cli("oral_early_two", ORAL_M, FIX / "oral_early_two.events.json", "oral.eta_zero.request.json"),
    "oral_single_time": cli("oral_single_time", ORAL_M, FIX / "oral_single_time.events.json", "oral.eta_zero.request.json"),
    "oral_proportional": cli("oral_proportional", FIX / "oral_proportional.model.json", ORAL_E, "oral.eta_zero.request.json"),
    "amount": cli("amount", AMT_M, AMT_E, "amount_one_compartment.eta_zero.request.json"),
    "amount_probe": cli("amount_probe", AMT_M, AMT_E, "amount_one_compartment.probe.request.json"),
    "amount_ensemble": cli("amount_ensemble", AMT_M, AMT_E, "amount_one_compartment.ensemble.request.json"),
    "oral_flip_flop": cli("oral_flip_flop", ORAL_M, ORAL_E, "oral.flip_flop_probe.request.json"),
    "oral_flip_flop_lm": cli("oral_flip_flop_lm", ORAL_M, ORAL_E, "oral.flip_flop_probe_lm.request.json"),
    "two_compartment_probe": cli("two_compartment_probe", TWO_M, TWO_E, "two_compartment_oral.probe.request.json"),
    "two_compartment_probe_lm": cli("two_compartment_probe_lm", TWO_M, TWO_E,
                                    "two_compartment_oral.probe_lm.request.json"),
    "oral_ensemble": cli("oral_ensemble", ORAL_M, ORAL_E, "oral.ensemble.request.json"),
    "oral_special_point": cli("oral_special_point", FIX / "oral_special_point.model.json", ORAL_E, "oral.ensemble.request.json"),
    "oral_monte_carlo": cli("oral_monte_carlo", ORAL_M, ORAL_E, "oral.monte_carlo.request.json"),
    "pm_pre_fit": cli("pm_pre_fit", PM_TRUTH_M, PM_E, "parent_metabolite.eta_zero.request.json"),
    "pm_post_fit": cli("pm_post_fit", PM_START_M, PM_E, "parent_metabolite.post_fit.request.json",
                       ["--fit-report", str(FIT)]),
}
R = reports
spec = lambda r, i=0: r["points"][i]["spectrum"]
eig = lambda r, i=0: np.array(spec(r, i)["eigenvalues"])


def rel_err(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def null_basis(r, i=0):
    for s in r["points"][i]["subspaces"]:
        if s["class"] == "null":
            return np.array(s["basis"]).T
    return np.zeros((len(r["operator"]["parameters"]), 0))


def max_angle(a, b):
    if a.shape[1] == 0 or b.shape[1] == 0:
        return float("nan")
    return float(np.max(subspace_angles(a, b)))


# ---------------------------------------------------------------------------------------------
# 1. Analytical spectrum, design ablations (independent complex-step oracle).
# ---------------------------------------------------------------------------------------------
design_rows = []
for key, od in [("oral_rich", "rich"), ("oral_sampling_2_6_12", "sampling_2_6_12"),
                ("oral_late_only", "late_only"), ("oral_early_two", "early_two"),
                ("oral_single_time", "single_time")]:
    ref = np.array(oracle["oral_designs"][od]["eigenvalues"])
    got = eig(R[key])
    # absolute floor: eigenvalues at round-off (~1e-12 of the largest) are not compared relatively
    floor = 1e-9 * ref[0]
    err = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), floor)))
    sp = spec(R[key])
    design_rows.append((key, oracle["oral_designs"][od]["times"], R[key]["state"], sp["numerical_rank"],
                        sp["null_dimension"], sp["weak_dimension"], err))
    check(err < 1e-5, f"{key}: spectrum matches the complex-step oracle (max rel/floor error {err:.2e})")
check(R["oral_rich"]["state"] == "locally_identified_at_tested_points", "rich design is locally identified")
check(R["oral_late_only"]["state"] == "locally_unidentifiable_under_design", "late-only design has a resolved null")
late_angle = max_angle(null_basis(R["oral_late_only"]), np.array([oracle["oral_designs"]["late_only"]["weakest_vector"]]).T)
check(late_angle < 1e-3, f"late-only null direction is the oracle's weakest eigenvector, log Ka (angle {late_angle:.1e} rad)")
check(spec(R["oral_early_two"])["numerical_rank"] == 2 and spec(R["oral_single_time"])["numerical_rank"] == 1,
      "early-two design has rank 2 and a single time rank 1, as the oracle predicts")

# ---------------------------------------------------------------------------------------------
# 2. Exact continuous null and its controls.
# ---------------------------------------------------------------------------------------------
amt = R["amount"]["points"][0]
oracle_null = np.array([oracle["amount_readout"]["null_vector"]]).T
amt_angle = max_angle(null_basis(R["amount"]), oracle_null)
c_null = check(amt_angle < 1e-6 and spec(R["amount"])["null_dimension"] == 1,
               f"amount readout: one null direction, the joint (log CL + log V) scale (angle {amt_angle:.1e} rad)")
amt_eig_err = rel_err(eig(R["amount"])[:1], oracle["amount_readout"]["eigenvalues"][:1])
check(amt_eig_err < 1e-6, f"amount readout informed eigenvalue matches the oracle ({amt_eig_err:.1e})")
check(all(not m["isolated_null_coordinate"] and abs(m["null"] - 0.5) < 1e-6 for m in amt["membership"]),
      "neither CL nor V is individually unidentifiable: each axis is half in the null subspace")
nulls = amt["null_combinations"][0]["terms"]
est = amt["estimable_combinations"][0]["terms"]
check(len(nulls) == 2 and abs(nulls[0]["loading"] - nulls[1]["loading"]) < 1e-6
      and abs(est[0]["loading"] + est[1]["loading"]) < 1e-6,
      "null combination is log CL + log V; estimable combination is log CL - log V (the elimination rate)")
control_rank = oracle["concentration_readout_control"]["rank_relative_1e-10"]
check(control_rank == 2 and spec(R["amount"])["numerical_rank"] == 1,
      "control: read as a concentration the same IV bolus has rank 2 (an amount-as-concentration mutation would not report the null)")

# ---------------------------------------------------------------------------------------------
# 3. Parameter-dependent variance (mutation guard).
# ---------------------------------------------------------------------------------------------
prop = oracle["proportional_error"]
got = eig(R["oral_proportional"])
err_with = rel_err(got, prop["eigenvalues_with_variance_term"])
err_without = rel_err(got, prop["eigenvalues_mean_term_only"])
check(err_with < 1e-5, f"proportional error: eigenvalues include the variance-dependence term (rel {err_with:.1e})")
check(abs(err_without - (prop["closed_form_ratio"] - 1.0)) < 0.01 and err_without > 0.05,
      f"control: a mean-term-only implementation would be {err_without:.1%} low (= 2 sigma^2 / (1 + 2 sigma^2) side) and fail")

# ---------------------------------------------------------------------------------------------
# 4. Flip-flop: locally regular, globally ambiguous.
# ---------------------------------------------------------------------------------------------
ff = R["oral_flip_flop"]
probe = ff["ambiguity_probe"]
separated = [c for c in probe["candidates"] if c["kind"] == "separated_alternative"]
check(spec(ff)["null_dimension"] == 0 and spec(ff)["numerical_rank"] == 3,
      "flip-flop reference is full rank (locally regular)")
check(ff["state"] == "candidate_global_ambiguity" and len(separated) == 1,
      "the bounded probe finds exactly one separated alternative and the report is candidate_global_ambiguity")
partner = oracle["flip_flop"]["partner"]
found = {v["name"]: v["value"] for v in separated[0]["natural_values"]}
ff_err = max(abs(found[n] / v - 1) for n, v in zip(["CL", "V", "Ka"], partner))
check(ff_err < 5e-3, f"the found alternative equals the closed-form partner (CL, V k/Ka, k) to {ff_err:.1e} relative")
check(oracle["flip_flop"]["max_abs_curve_difference"] < 1e-12 * oracle["flip_flop"]["peak_concentration"],
      "oracle: the partner's concentration curve equals the reference curve to round-off")
check(min(oracle["flip_flop"]["partner_eigenvalues"]) > 1e-6 * max(oracle["flip_flop"]["partner_eigenvalues"]),
      "oracle: the partner is itself full rank (a second regular solution)")
check(separated[0]["segment_barrier"] > 5 * probe["discrepancy_tolerance"],
      "the chart segment between the two solutions leaves the equivalence region (discrete, not a valley)")
amt_probe = R["amount_probe"]["ambiguity_probe"]
check(len(amt_probe["candidates"]) > 0 and all(c["kind"] == "connected_continuum" for c in amt_probe["candidates"])
      and R["amount_probe"]["state"] == "locally_unidentifiable_under_design",
      "the CL/V invariance is a connected continuum, not labelled a discrete alternative; the state stays the local null")
check(any("not requested" in l for l in R["oral_rich"]["limitations"]), "without the probe the limitation is stated")

# ---------------------------------------------------------------------------------------------
# 4b. Probe recall by inner solver, on two models with a closed-form partner.
# ---------------------------------------------------------------------------------------------
tc_oracle = oracle["two_compartment_flip_flop"]
tc_partner = next(p for p in tc_oracle["partners"] if p["feasible"] and p["assignment"] == "alpha")
check(all(p["max_abs_curve_difference"] < 1e-9 * p["peak_concentration"]
          for p in tc_oracle["partners"] if p["feasible"]),
      "oracle: the two-compartment partner's concentration curve equals the reference curve to round-off")
check([p["feasible"] for p in tc_oracle["partners"]] == [True, True, False],
      "oracle: the third exponent assignment has a negative rate and is outside the model's domain")
recall_rows = []
for key, label, model_name, closed_form in [
        ("oral_flip_flop", "oral 1-cmt (3 coordinates, 48 starts)", "oral", dict(zip(["CL", "V", "Ka"], partner))),
        ("oral_flip_flop_lm", "oral 1-cmt (3 coordinates, 48 starts)", "oral", dict(zip(["CL", "V", "Ka"], partner))),
        ("two_compartment_probe", "oral 2-cmt (5 coordinates, 96 starts)", "two", tc_partner["natural"]),
        ("two_compartment_probe_lm", "oral 2-cmt (5 coordinates, 96 starts)", "two", tc_partner["natural"])]:
    rep_ = R[key]
    pr = rep_["ambiguity_probe"]
    sep = [c for c in pr["candidates"] if c["kind"] == "separated_alternative"]
    check(rep_["state"] == "candidate_global_ambiguity" and spec(rep_)["null_dimension"] == 0 and len(sep) == 1,
          f"{key}: full rank locally, exactly one separated alternative, candidate_global_ambiguity")
    got_ = {v["name"]: v["value"] for v in sep[0]["natural_values"]}
    err_ = max(abs(got_[n] / v - 1) for n, v in closed_form.items())
    check(err_ < 5e-3, f"{key}: the alternative equals the oracle's closed-form partner to {err_:.1e} relative")
    ran = (pr["converged_to_reference"] + pr["converged_elsewhere_not_equivalent"] + pr["stationary_non_equivalent"]
           + pr["not_converged"] + pr["failed"] + sum(c["starts_converging_here"] for c in pr["candidates"]))
    check(ran == pr["starts_run"] and len(pr["starts"]) == pr["starts_requested"]
          and sum(pr["not_converged_by_reason"].values()) == pr["not_converged"],
          f"{key}: every drawn start has exactly one recorded outcome and every stall a reason")
    recall_rows.append((label, pr["solver"], pr["starts_run"], pr["converged_to_reference"],
                        sep[0]["starts_converging_here"], pr["stationary_non_equivalent"],
                        pr["converged_elsewhere_not_equivalent"], pr["not_converged_by_reason"], pr["failed"], err_))
check(recall_rows[1][4] >= recall_rows[0][4] and recall_rows[3][4] >= recall_rows[2][4],
      "the Levenberg-Marquardt inner solver reaches the partner from at least as many starts as BFGS on both models")

# ---------------------------------------------------------------------------------------------
# 5. Point robustness.
# ---------------------------------------------------------------------------------------------
robust = {k: {s["class"]: s for s in R[k]["robustness"]["subspaces"]} for k in
          ("amount_ensemble", "oral_ensemble", "oral_special_point")}
a = robust["amount_ensemble"]["null"]
check(a["verdict"] == "persistent" and a["dimension_by_point"] == [1] * 9
      and max(x for x in a["max_principal_angle_by_point"] if x is not None) < 1e-5,
      "CL/V null: persistent over a 9-point seeded ensemble, subspace fixed to 1e-5 rad")
check(robust["oral_ensemble"]["null"]["verdict"] == "absent" and R["oral_ensemble"]["state"] == "locally_identified_at_tested_points",
      "oral design: no null at any of 9 tested points")
sp_ = robust["oral_special_point"]["null"]
check(sp_["verdict"] == "point_specific" and sp_["dimension_by_point"][0] == 1 and sum(sp_["dimension_by_point"][1:]) == 0,
      "Ka = CL/V: rank loss only at that special point (point-specific), reported as weakly informed over the audit")
check(R["oral_special_point"]["state"] == "weakly_informed_under_design", "special-point audit state is weakly_informed_under_design")
sp_ref = oracle["special_point"]["smallest_over_largest"]
check(abs(sp_ref) < 1e-12 and eig(R["oral_special_point"])[-1] / eig(R["oral_special_point"])[0] < 1e-12,
      "oracle confirms the exact rank drop at Ka = CL/V")

# ---------------------------------------------------------------------------------------------
# 6. Monte Carlo path.
# ---------------------------------------------------------------------------------------------
mc = R["oral_monte_carlo"]
mc_again = cli("oral_monte_carlo_repeat", ORAL_M, ORAL_E, "oral.monte_carlo.request.json", ["--threads", "1"])
check(json.dumps(mc, sort_keys=True) == json.dumps(mc_again, sort_keys=True), "fixed seed reproduces the report exactly (and is thread-count invariant)")
check(mc["operator"]["stochastic"]["samples"] == 60 and all("uncertainty" in d for d in spec(mc)["directions"]),
      "samples, seed and a per-direction uncertainty are in the report")
rank_mc = spec(mc)
mc_classes = [d["class"] for d in rank_mc["directions"]]
os.remove(REP / "oral_monte_carlo_repeat.report.json")

# ---------------------------------------------------------------------------------------------
# 7. #46 parent/metabolite: independent rate-map null space (pre-fit) and the fitted point.
# ---------------------------------------------------------------------------------------------
pm = R["pm_pre_fit"]
pm_oracle = np.array(oracle["parent_metabolite"]["null_basis"]).T
labels = [p.replace("log_", "") for p in pm["operator"]["parameters"]]
check(["log_" + n for n in labels] == oracle["parent_metabolite"]["labels"], "oracle and report use the same 12 coordinates")
pm_angle = max_angle(null_basis(pm), pm_oracle)
check(spec(pm)["numerical_rank"] == 10 and spec(pm)["null_dimension"] == 2 and pm_angle < 1e-6,
      f"#46 pre-fit: rank 10 of 12, null space equals the analytical rate-map kernel (angle {pm_angle:.1e} rad)")
pm_null = next(c for c in pm["points"][0]["contributions"] if c["class"] == "null")
endpoint_null = {r["key"]: r["projected_information"] for r in pm_null["by_endpoint"] if r["key"].startswith("DV_")}
check(len(endpoint_null) == 2 and all(abs(v) < 1e-8 for v in endpoint_null.values()),
      "both endpoints project numerically zero information onto the pre-fit null subspace")
metabolite_only = ["log_CL_MET", "log_V_MET"]
check(all(not m["isolated_null_coordinate"] for m in pm["points"][0]["membership"]),
      "no coordinate is called unidentifiable on its own: both null directions are mixed combinations")

pf = R["pm_post_fit"]
pfp = pf["points"][0]
post = pf["post_fit"]
terms = lambda c: {t["parameter"] for t in c["terms"]}
check(pf["operator"]["kind"] == "population_laplace_nll_observed_hessian"
      and not pf["operator"]["positive_semidefinite_by_construction"],
      "post-fit operator is the exact full Laplace observed Hessian and is not assumed PSD")
check(any({"log_CL_MET", "log_V_MET"} <= terms(c) for c in pfp["null_combinations"])
      and any({"log_V_PARENT", "log_CL_HEPATIC"} <= terms(c) for c in pfp["null_combinations"]),
      "post-fit: CL_MET/V_MET and the parent amount-readout scale recovered as null combinations")
check(spec(pf)["numerical_rank"] < len(pf["operator"]["parameters"]), "post-fit: the converged fit is rank deficient")
flagged = {d["coordinate"] for d in post["displacement"] if d.get("flag") and "consistent with" in d["flag"]}
check(flagged == {"log_Q_TISSUE", "log_V_TISSUE"}, f"boundary runs flagged only where aligned with the deficient subspace: {sorted(flagged)}")
check(all(d.get("flag") is None for d in post["displacement"] if not d["boundary_running"]), "no flag without a boundary run")
null_attr = next(c for c in post["endpoint_attribution"] if c["class"] == "null")
check(all(abs(r["projected_information"]) < 1e-6 for r in null_attr["by_endpoint"] if r["key"].startswith("DV_")),
      "post-fit: both endpoints are numerically zero on the fitted null subspace")
check(post["expected_design_at_start"]["numerical_rank"] == 10 and post["expected_design_at_fitted"]["numerical_rank"] < 10,
      "pre-fit expected design (rank 10) and fitted-point expected design (less) are reported side by side")
check(len(post["directional_probes"]) >= 1 and all(len(p["points"]) == 4 for p in post["directional_probes"]),
      "directional objective probes report every step")

# ---------------------------------------------------------------------------------------------
# 8. Schemas.
# ---------------------------------------------------------------------------------------------
import jsonschema  # noqa: E402

req_schema = json.loads((ROOT / "schemas/identifiability-request.schema.json").read_text())
rep_schema = json.loads((ROOT / "schemas/identifiability-report.schema.json").read_text())
req_files = sorted(FIX.glob("*.request.json"))
rep_files = sorted(REP.glob("*.report.json"))
bad = []
for f in req_files:
    errs = list(jsonschema.Draft202012Validator(req_schema).iter_errors(json.loads(f.read_text())))
    bad += [f"{f.name}: {e.message[:80]}" for e in errs[:1]]
for f in rep_files:
    errs = list(jsonschema.Draft202012Validator(rep_schema).iter_errors(json.loads(f.read_text())))
    bad += [f"{f.name}: {e.message[:80]}" for e in errs[:1]]
check(not bad, f"all {len(req_files)} requests and {len(rep_files)} reports validate against their schemas: {bad}")
mutated = json.loads((REP / "amount.report.json").read_text())
mutated["points"][0]["spectrum"]["numerical_rank"] = "two"
del mutated["operator"]["chart"]
c_mut = check(len(list(jsonschema.Draft202012Validator(rep_schema).iter_errors(mutated))) >= 2,
              "a mutated report (wrong type, missing chart) is rejected")
unknown = json.loads((FIX / "oral.eta_zero.request.json").read_text())
unknown["operator"]["kind"] = "the_fim"
check(len(list(jsonschema.Draft202012Validator(req_schema).iter_errors(unknown))) > 0,
      "an unnamed operator ('the_fim') is rejected by the request schema")

if failures:
    print("FAILURES:\n- " + "\n- ".join(failures))

# ---------------------------------------------------------------------------------------------
# Figures.
# ---------------------------------------------------------------------------------------------
style.use()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
order = ["oral_rich", "oral_sampling_2_6_12", "oral_late_only", "oral_early_two", "oral_single_time"]
labels_short = ["5 times", "2/6/12 h", "late only", "early 2", "1 time"]
width = 0.25
for j in range(3):
    vals = [max(eig(R[k])[j], 1e-16) for k in order]
    ax.bar(np.arange(len(order)) + (j - 1) * width, vals, width, label=f"eigenvalue {j + 1}")
for i, k in enumerate(order):
    cut = spec(R[k])["thresholds"]["null_cutoff"]
    ax.hlines(cut, i - 0.4, i + 0.4, colors=style.PINK, linestyles="--", lw=1)
ax.set_yscale("log"); ax.set_xticks(range(len(order))); ax.set_xticklabels(labels_short, rotation=20)
ax.set_title("Oral design ablations: expected-FIM spectrum\n(dashed: resolved null cutoff)")
ax.set_ylabel("eigenvalue (log-chart FIM)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
grid = np.linspace(0.05, 48, 300)
def oral_c(cl, v, ka, t):
    k = cl / v
    return 100 * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))
ax.plot(grid, oral_c(4, 20, 1.2, grid), color=style.TEAL, lw=3, label="reference (CL 4, V 20, Ka 1.2)")
cand = separated[0]["natural_values"]
cv = {v["name"]: v["value"] for v in cand}
ax.plot(grid, oral_c(cv["CL"], cv["V"], cv["Ka"], grid), color=style.ORANGE, lw=1.5, ls="--",
        label=f"probe candidate (V {cv['V']:.2f}, Ka {cv['Ka']:.3f})")
for t in (2, 6, 12):
    ax.axvline(t, color=style.GRID_COLOR, lw=0.8)
ax.set_title("Flip-flop: two regular solutions, one curve"); ax.set_xlabel("time (h)"); ax.set_ylabel("concentration")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
eg = eig(pf)
classes = [d["class"] for d in spec(pf)["directions"]]
colour = {"null": style.PINK, "weak": style.ORANGE, "informed": style.TEAL, "indeterminate": style.PURPLE}
ax.bar(range(len(eg)), np.log10(np.maximum(eg, 1e-12)), color=[colour[c] for c in classes])
ax.set_title("#46 fitted point: observed Hessian spectrum\n(log10 of max(lambda, 1e-12))")
ax.set_xlabel("direction"); ax.set_ylabel("log10 eigenvalue (floored at 1e-12)")
handles = [plt.Rectangle((0, 0), 1, 1, color=colour[c]) for c in ("informed", "null")]
ax.legend(handles, ["informed", "null (incl. non-positive eigenvalues)"], fontsize=8); ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(ASSETS / "identifiability_design.png", dpi=130)
fig.savefig(ASSETS / "identifiability_design.svg")
plt.close(fig)

# ---------------------------------------------------------------------------------------------
# README + evidence index.
# ---------------------------------------------------------------------------------------------
sci = lambda x: f"{x:.3g}"
design_table = "\n".join(
    f"| `{k}` | {t} | `{s}` | {rk} | {nd} | {wd} | {e:.1e} |" for k, t, s, rk, nd, wd, e in design_rows)
case_rows = []
for k, r in R.items():
    sp = r["points"][0].get("spectrum")
    case_rows.append(f"| `{k}` | `{r['mode']}` | `{r['operator']['kind']}` | {r['denominators']['points_assessed']}/{r['denominators']['points_requested']} | "
                     f"`{r['state']}` | {sp['numerical_rank'] if sp else '-'}/{len(r['operator']['parameters'])} |")
cases_table = "\n".join(case_rows)
ens_rows = "\n".join(
    f"| `{k}` | {c} | `{v['verdict']}` | {v['dimension_by_point']} | "
    f"{max([x for x in v['max_principal_angle_by_point'] if x is not None], default=float('nan')):.1e} |"
    for k, d in robust.items() for c, v in d.items())
cand_rows = "\n".join(
    f"| {c['kind']} | {c['separation']:.2f} | {c['design_discrepancy']:.1e} | {c['dense_max_discrepancy']:.1e} | "
    f"{c['segment_barrier']:.2f} | {c['starts_converging_here']} |" for c in probe["candidates"])
disp_rows = "\n".join(
    f"| `{d['coordinate']}` | {sci(d['start_natural'])} | {sci(d['fitted_natural'])} | {'yes' if d['boundary_running'] else 'no'} | "
    f"{(d.get('flag') or '').split(':')[0][:60]} |" for d in post["displacement"])
null_rows = "\n".join(
    "| " + " ".join(f"{t['loading']:+.3g}·`{t['parameter']}`" for t in c["terms"]) + " |" for c in pfp["null_combinations"])
pm_null_rows = "\n".join(
    "| " + " ".join(f"{t['loading']:+.3g}·`{t['parameter']}`" for t in c["terms"]) + " |" for c in pm["points"][0]["null_combinations"])
mc_line = ", ".join(mc_classes)
recall_table = "\n".join(
    f"| {m} | `{sv}` | {run} | {ref} | {hit} | {stat} | {noneq} | "
    f"{', '.join(f'{k} {v}' for k, v in sorted(stall.items())) or '0'} | {fail} | {e:.1e} |"
    for m, sv, run, ref, hit, stat, noneq, stall, fail, e in recall_rows)
stationary_rms = float(np.median([x["final_rms"] for x in R["oral_flip_flop"]["ambiguity_probe"]["starts"]
                                  if x["outcome"] == "stationary_non_equivalent"] or [float("nan")]))

readme = f"""# Identifiability design screen (issue #61)

`mantra identifiability <model> <events> --request ...` answers, **before fitting**, what the declared
doses, sampling times, endpoints and observation states can *locally* inform about the free
parameters, and (post-fit) whether a converged fit's realized-data geometry agrees. It is generated
from the artifacts in `fixtures/` by `just identifiability-design`
(`validation/scripts/identifiability_design_evidence.py`), which exits non-zero on any disagreement
with the independent oracle.

## What is claimed, and what is not

Every report names its information operator (kind, chart, expectation, random-effect treatment,
observation model, censoring/missing treatment, regularization), the evaluation points, the resolved
null and weak cutoffs and the supplied design. The strongest positive state is
`locally_identified_at_tested_points`: full numerical rank under that operator and chart at the
tested points. It is **not** global uniqueness, structural identifiability or finite-sample
precision. Nothing here proves two isolated solutions are the only ones; the bounded probe can find
a separated alternative, and its silence is not a proof. Eigenvalues, condition numbers, loadings and
the weak cutoff are chart- and scale-dependent; only rank is chart-invariant. The null and weak
cutoffs (`max(abs, rel x lambda_max)`, defaults `1e-10` and `1e-4`) are calibration choices.

![Design ablations, flip-flop and the #46 fitted spectrum](assets/identifiability_design.png)

## Cases

| Case | Mode | Operator | Points assessed | State | Rank |
|---|---|---|---|---|---|
{cases_table}

## Analytical oracle and design ablations (acceptance: full rank, ablations)

The oracle (`identifiability_design_oracle.py`) differentiates the closed-form concentration by
complex step in the log chart and builds `N sum_t w J J^T` with numpy; it shares no code with mantra.

| Design | Times (h) | State | Rank | Null dim | Weak dim | Max relative error vs oracle |
|---|---|---|---|---|---|---|
{design_table}

Removing the late samples leaves `log Ka` as the resolved null direction (angle to the oracle's
weakest eigenvector {late_angle:.1e} rad): past about five absorption half-lives `dC/d log Ka` is
exponentially small. Two early times cannot support three coordinates, and one time gives rank one.

## Exact continuous null (acceptance: CL/V)

An IV bolus read as an **amount** depends on the parameters only through `CL/V`. The report gives
one null *combination*, `log CL + log V`, and the estimable combination `log CL - log V`; neither
`CL` nor `V` is called unidentifiable on its own (each axis is exactly half inside the null
subspace). The same model read as a concentration has rank {control_rank}, so an
amount-treated-as-concentration mutation would fail the amount fixture. Both endpoints/records
project zero information onto the null subspace (`contributions` in the report).

## Parameter-dependent variance (mutation guard)

For `V = (sigma mu)^2` the Fisher weight is `1/V + 2/mu^2`; every eigenvalue is `1 + 2 sigma^2 =
{prop['closed_form_ratio']:.2f}` times the mean-term-only value. The report matches the oracle with the
variance term (relative {err_with:.1e}); a mean-term-only implementation would be {err_without:.1%} off and
fail.

## Flip-flop (acceptance: separated alternatives)

For the oral model `(CL, V, Ka) -> (CL, V k/Ka, k)` with `k = CL/V` produces the same curve to round
off (oracle: {oracle['flip_flop']['max_abs_curve_difference']:.1e} absolute). Both solutions are full rank, so the
local screen alone calls the design `locally_identified_at_tested_points`; with the probe requested
the report is `candidate_global_ambiguity` and the probe's candidate matches the closed-form partner
to {ff_err:.1e}. Search: {probe['starts_run']} of {probe['starts_requested']} starts run; {probe['converged_to_reference']} converged back
to the reference, {probe['converged_elsewhere_not_equivalent']} to a non-equivalent point, {probe['stationary_non_equivalent']} stopped at a stationary
non-equivalent point, {probe['not_converged']} did not converge and {probe['failed']} failed (all counted, none dropped).

| Kind | Separation (chart) | Design discrepancy (SD) | Dense-grid max (SD) | Segment barrier (SD) | Starts here |
|---|---|---|---|---|---|
{cand_rows}

The dense-grid column re-evaluates the candidate on a time grid the search never saw; the segment
barrier distinguishes this discrete alternative from the CL/V continuum (whose candidates are all
`connected_continuum`, so the verdict stays the local null).

## Probe recall by inner solver

The probe's recall is not a property of the model alone: it depends on the starts and on the inner
minimizer. Every drawn start is recorded (`starts` in the report) with its outcome, final RMS, final
gradient and, for a stall, the reason. Two inner solvers are available: `bfgs` (quasi-Newton on `D^2`,
the default) and `levenberg_marquardt` (damped Gauss-Newton on the standardized residual vector).
Both are run on two models whose separated partner is known in closed form from the oracle: the
one-compartment oral flip-flop, and a two-compartment oral model whose absorption rate trades places
with the fast disposition rate (the oracle derives all three exponent assignments; one is the
reference, one a feasible partner, and one has a negative rate and is outside the model's domain).

| Model | Inner solver | Starts run | To reference | To the partner | Stationary, non-equivalent | Converged, non-equivalent | Stalled (by reason) | Failed | Partner error |
|---|---|---|---|---|---|---|---|---|---|
{recall_table}

*Recall* here is the number of starts that reached the closed-form partner out of the starts run; it
is measured on these two models, not a guarantee for another. The earlier "17 of 48 stalled" in the
flip-flop run was mostly not a solver stall: those starts stopped at one stationary point of the
discrepancy (RMS {stationary_rms:.3f}) whose gradient is below finite-difference noise, so the strict
gradient tolerance could not be met; they are now counted as `stationary_non_equivalent`, a local
minimum of `D^2` away from the equivalence region, not as non-convergence. The remaining stalls are in
long curved valleys (`line_search_failed` for BFGS, `max_iterations` for Levenberg-Marquardt). They are reported with
their reason and final gradient, not retried.

## Point robustness

Subspaces at each point are compared with principal angles (not eigenvector signs or order).

| Case | Class | Verdict | Dimension by point | Max angle to anchor (rad) |
|---|---|---|---|---|
{ens_rows}

At `Ka = CL/V` the oral curve is symmetric in `(Ka, k)`, so the information loses rank at that one
point only: the audit reports the null as `point_specific` and the design as
`weakly_informed_under_design`, not as a resolved null.

## Monte Carlo path

60 replicates, fixed seed {mc['operator']['stochastic']['seed']}: the report reproduces byte for byte
(also with `--threads 1`) and every direction carries a delta-method eigenvalue uncertainty; classes
`{mc_line}` (an interval that straddles a cutoff is `indeterminate`, never rounded).

## #46 parent/metabolite

Pre-fit (generating values, eta-zero expected FIM): rank {spec(pm)['numerical_rank']} of 12. The null space equals the
kernel of the analytical rate map (the ten rate constants every amount curve depends on) to
{pm_angle:.1e} rad, and both endpoints are numerically zero on it.

| Null combination (pre-fit, log chart, row-reduced) |
|---|
{pm_null_rows}

Post-fit (`laplace_observed_hessian`, full theta, fitted values of `reports/fit.json`): the converged
fit is rank {spec(pf)['numerical_rank']} of {len(pf['operator']['parameters'])}.

| Null combination (fitted point, row-reduced) |
|---|
{null_rows}

| Coordinate | Start | Fitted | Ran to a boundary | Flag |
|---|---|---|---|---|
{disp_rows}

`Q_TISSUE` and `V_TISSUE` ran to a boundary *and* {100 * post['displacement_alignment']:.0f}% of the fixed-effect
displacement lies in the fitted null/weak subspace; other coordinates are never flagged by contact
alone. The expected design had rank {post['expected_design_at_start']['numerical_rank']} at the start and {post['expected_design_at_fitted']['numerical_rank']} at the fitted
values; the two are different operators at different points and need not agree.

## Event semantics, schemas and mutation controls

Observed, censored, aggregate, missing, excluded and dose records stay distinct
(`crates/mantra-identifiability/tests/event_states.rs`): realized values are never read, missing and
excluded records add exactly zero information but are counted, a censored record is refused unless
the design approximation is declared, and an unsupported expected-information endpoint (a hidden
Markov chain) is reported as `unsupported`. Requests and reports validate against
`schemas/identifiability-{{request,report}}.schema.json`; a mutated report and an unnamed
operator are rejected (both checked above).

## Limitations and open items

* Eta-only plans for the probe and post-fit operators; occasion/group-aware plans support only the
  latent-zero expected screen, which honours held parameters, subject covariates and the caller's
  `generic_ode` solver (`crates/mantra-information/tests/fixed_effect_screens.rs`). The occasion engine
  binds each subject's own covariates itself, so covariate-reading group + occasion plans are scored
  per member at the conditional-mode screen too (issue #262; per-member ground truth in
  `crates/mantra-information/tests/group_occasion_covariates.rs`).
* The probe is a bounded multi-start search: recall is measured above on two models, not guaranteed.
  Some starts stall in long curved valleys under either inner solver.
* The observed Hessian has no additive per-record decomposition: post-fit attribution uses the
  expected information of the same design at the fitted point projected onto the fixed-effect shadow
  of the fitted subspaces, and says so.
* The directional objective probe is a slice, not a profile; use `mantra explore` for profiles.
* R bindings (a separate submodule) are not yet extended; they should consume these schemas.
"""
(DIR / "README.md").write_bytes(readme.encode())

index = {
    "issue": 61,
    "generated_by": "validation/scripts/identifiability_design_evidence.py",
    "criteria": [
        {"criterion": "Analytical full-rank fixture with independent oracle", "status": "done",
         "evidence": ["reports/oracle.json", "crates/mantra-identifiability/tests/oral_oracle.rs"]},
        {"criterion": "Exact continuous null (amount readout depends on CL/V)", "status": "done",
         "evidence": ["reports/amount.report.json", "crates/mantra-identifiability/tests/exact_null.rs"]},
        {"criterion": "Flip-flop: full rank locally, probe finds both, candidate_global_ambiguity", "status": "done",
         "evidence": ["reports/oral_flip_flop.report.json", "crates/mantra-identifiability/tests/flip_flop.rs"]},
        {"criterion": "Probe recall by inner solver on two models with a closed-form partner", "status": "done",
         "evidence": ["reports/oral_flip_flop.report.json", "reports/oral_flip_flop_lm.report.json",
                      "reports/two_compartment_probe.report.json", "reports/two_compartment_probe_lm.report.json",
                      "reports/oracle.json", "crates/mantra-identifiability/tests/flip_flop.rs",
                      "crates/mantra-explore/src/minimize.rs"]},
        {"criterion": "Design ablations (time removal, endpoint removal, route)", "status": "done",
         "evidence": ["reports/oral_late_only.report.json", "crates/mantra-identifiability/tests/design_ablations.rs",
                      "crates/mantra-identifiability/tests/multi_endpoint.rs",
                      "validation/multi_route/README.md"],
         "note": "the route ablation is a design change on one route-set model (#259): Ka is exactly null under an IV-only design; a single-route model still rejects an undeclared route as a failed point"},
        {"criterion": "Held fixed effects, covariates and solver policy through every operator and plan shape", "status": "done",
         "evidence": ["crates/mantra-information/tests/fixed_effect_screens.rs",
                      "crates/mantra-identifiability/tests/occasion_group.rs",
                      "crates/mantra-identifiability/tests/monte_carlo.rs"],
         "note": "covariate-reading occasion and group + occasion plans bind each member's own covariates at both screens (#262)"},
        {"criterion": "Population fixture: individual vs population information", "status": "done",
         "evidence": ["crates/mantra-identifiability/tests/design_ablations.rs"]},
        {"criterion": "Event semantics: observed/censored/aggregate/missing/excluded/dose distinct", "status": "done",
         "evidence": ["crates/mantra-identifiability/tests/event_states.rs"],
         "note": "aggregate records are scored only by an aggregate likelihood; the closed-form operator reports its Fisher-weight support per endpoint"},
        {"criterion": "Robustness: chart-invariant rank, subspace-level comparison", "status": "done",
         "evidence": ["crates/mantra-identifiability/src/classify.rs", "crates/mantra-identifiability/src/subspace.rs",
                      "crates/mantra-identifiability/tests/robustness.rs"]},
        {"criterion": "Stochastic path: uncertainty, seed, failures, threshold overlap", "status": "done",
         "evidence": ["reports/oral_monte_carlo.report.json", "crates/mantra-identifiability/tests/monte_carlo.rs"]},
        {"criterion": "Mutation-sensitive evidence", "status": "done",
         "evidence": ["crates/mantra-identifiability/tests/mutation_guards.rs", "README.md"]},
        {"criterion": "Production and reference paths share contracts, not algorithms", "status": "done",
         "evidence": ["validation/scripts/identifiability_design_oracle.py"]},
        {"criterion": "Post-fit regression on #46", "status": "done",
         "evidence": ["reports/pm_post_fit.report.json", "crates/mantra-identifiability/tests/post_fit.rs"]},
    ],
}
(DIR / "evidence_index.json").write_bytes((json.dumps(index, indent=2) + "\n").encode())

if failures:
    sys.exit(1)
print("identifiability design evidence: all checks passed")
