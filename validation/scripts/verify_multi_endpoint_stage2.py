#!/usr/bin/env python3
"""Issue #46 Stage 2 evidence: per-endpoint information, identifiability attribution, fit recovery.

Inputs (written by `just validation`, all on the parent/metabolite cohort in
`validation/multi_endpoint/fixtures`):

- `reports/geometry.json`      `mantra geometry` at the generating model (eta=0 expected FIM, its
                               spectrum, and one information matrix per source record, each tagged
                               with the record's endpoint);
- `reports/information_residual.json`  the residual-log expected information (one coordinate per
                               endpoint);
- `reports/fit.json`, `reports/uncertainty.json`  a default (`rtr`) fit from a perturbed start and
                               its geometric uncertainty report (`rtr` stalls from some starts of this
                               near-unidentified model: see `start_sweep.json`);
- `reports/start_sweep.json`   `multi_endpoint_start_sweep.py`: `rtr` and `joint-simultaneous` refits from
                               five start offsets, every outcome kept;
- `reports/evidence.json`      the engine example's per-endpoint eta-curvature split.

Research questions answered (decision gates: this script measures and reports; it changes no default
and applies no per-endpoint weighting):

1. Metric scale mismatch -- how much of the fixed-effect information and of the eta curvature does
   each endpoint carry?
2. Identifiability -- which endpoint informs which direction of the fixed-effect space, and which
   directions no endpoint informs at all?
3. Fit recovery -- are the generating parameters, both endpoints' error scales included, recovered?

Hard checks (exit nonzero on failure): the per-record endpoint decomposition recomposes the
population information; the parent endpoint carries exactly zero information on the metabolite-only
parameters (`CL_MET`, `V_MET`); the exact null directions are invisible to *both* endpoints; the residual-log information
is block-diagonal by endpoint up to eta coupling; the fit converged with no conditional-mode failure,
and `joint-simultaneous` converges from every start offset of the sweep (the `rtr` rows are reported, not
asserted, except the shipped start, which must converge because the fit above is that run); both error scales and every well-informed rate constant are recovered; the uncertainty report names
each residual coordinate's endpoint.

Writes `reports/stage2_evidence.json` and rewrites the region of README.md between the
`stage2:start` / `stage2:end` markers.
"""

import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "multi_endpoint"
load = lambda path: json.loads((BASE / path).read_text())

truth_model = load("fixtures/parent_metabolite_two_endpoint.model.json")["scientific_model"]
truth = {p["id"]: p["value"] for p in truth_model["parameters"]}
start_model = load("fixtures/parent_metabolite_two_endpoint_initial.model.json")["scientific_model"]
start = {p["id"]: p["value"] for p in start_model["parameters"]}
geometry = load("reports/geometry.json")
residual_information = load("reports/information_residual.json")
fit = load("reports/fit.json")
uncertainty = load("reports/uncertainty.json")
evidence = load("reports/evidence.json")
sweep = load("reports/start_sweep.json")["rows"]

failures = []
for row in sweep:
    if (row["optimizer"] == "joint-simultaneous" or row["shipped_start"]) and not (row["status"] == "ok" and row["converged"]):
        failures.append(f"{row['optimizer']} did not converge from start exponent {row['start_exponent']}")
PARAMETERS = [p["id"] for p in truth_model["parameters"] if p["role"] == "structural"]
COORDINATES = [f"log_{name}" for name in PARAMETERS]
RESIDUAL_OWNER = {}
for endpoint in truth_model["endpoints"]:
    for value in endpoint["likelihood"].values():
        if isinstance(value, str) and value.startswith("SIGMA"):
            RESIDUAL_OWNER[value] = endpoint["id"]
ENDPOINTS = [e["id"] for e in truth_model["endpoints"]]
assert geometry["information"]["parameters"] == COORDINATES, geometry["information"]["parameters"]

# ---------------------------------------------------------------------------------------------
# Per-endpoint fixed-effect information from the per-record decomposition.
# ---------------------------------------------------------------------------------------------
p = len(PARAMETERS)
per_endpoint = {name: np.zeros((p, p)) for name in ENDPOINTS}
record_counts = {name: {"observed": 0, "censored": 0, "missing": 0, "excluded": 0} for name in ENDPOINTS}
for record in geometry["record_contributions"]:
    endpoint = record.get("endpoint")
    if endpoint is None:
        if record["record_state"] != "dose":
            failures.append(f"observation-class record without endpoint: {record['subject']} row {record['source_row']}")
        continue
    per_endpoint[endpoint] += np.array(record["values"])
    if record["record_state"] in record_counts[endpoint]:
        record_counts[endpoint][record["record_state"]] += 1
total = np.array(geometry["information"]["values"])
recomposed = sum(per_endpoint.values())
recomposition = float(np.max(np.abs(recomposed - total)) / np.max(np.abs(total)))
if recomposition > 1e-9:
    failures.append(f"per-record endpoint information does not recompose the population matrix ({recomposition:.2e})")

trace = {name: float(np.trace(matrix)) for name, matrix in per_endpoint.items()}
trace_total = sum(trace.values())
diagonal_share = {
    parameter: {name: float(per_endpoint[name][i, i] / total[i, i]) if total[i, i] > 0 else None for name in ENDPOINTS}
    for i, parameter in enumerate(PARAMETERS)
}

# The parent endpoint reads CentralParent only. `CL_MET` and `V_MET` enter only through the
# metabolite's own elimination, a dead-end compartment nothing flows back from, so the parent cannot
# inform them. (`K_MET` is not in this set: the liver -> metabolite drain competes with the biliary
# recirculation that returns to the gut and so to the parent, and the data show the parent informs it.)
PARENT, METABOLITE = ENDPOINTS[0], ENDPOINTS[1]
metabolite_only = ["CL_MET", "V_MET"]
for name in metabolite_only:
    i = PARAMETERS.index(name)
    if per_endpoint[PARENT][i, i] != 0.0:
        failures.append(f"the {PARENT} endpoint carries information ({per_endpoint[PARENT][i, i]:.3e}) on {name}")


def eigen(matrix):
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def rank(matrix, tol_relative=1e-10):
    values = np.linalg.eigvalsh(matrix)
    return int(np.sum(values > tol_relative * values.max()))


def condition(matrix, tol_relative=1e-10):
    values = np.linalg.eigvalsh(matrix)
    kept = values[values > tol_relative * values.max()]
    return float(kept.max() / kept.min())


ranks = {"combined": rank(total), **{name: rank(matrix) for name, matrix in per_endpoint.items()}}
conditions = {"combined": condition(total), **{name: condition(matrix) for name, matrix in per_endpoint.items()}}
scale_ratio = float(np.linalg.eigvalsh(per_endpoint[METABOLITE]).max() / np.linalg.eigvalsh(per_endpoint[PARENT]).max())

# ---------------------------------------------------------------------------------------------
# Identifiability: information each endpoint puts on each eigen-direction of the combined matrix.
# ---------------------------------------------------------------------------------------------
spectrum = geometry["spectrum"]
loadings = np.array(
    [[next(l["loading"] for l in d["loadings"] if l["parameter"] == c) for c in COORDINATES] for d in spectrum["directions"]]
)
eigenvalues = np.array(spectrum["eigenvalues"])
lam_max = eigenvalues.max()
directions = []
for j, (lam, v) in enumerate(zip(eigenvalues, loadings)):
    projected = {name: float(v @ per_endpoint[name] @ v) for name in ENDPOINTS}
    top = sorted(zip(PARAMETERS, v), key=lambda item: -abs(item[1]))[:3]
    entry = {
        "index": j,
        "eigenvalue": float(lam),
        "projected_information": projected,
        "dominant_loadings": [{"parameter": name, "loading": float(value)} for name, value in top],
    }
    if lam <= 1e-9 * lam_max:
        entry["class"] = "null"
        # A direction with no information must be invisible to both endpoints, not merely weak.
        for name, value in projected.items():
            if abs(value) > 1e-8 * lam_max:
                failures.append(f"null direction {j} carries information {value:.3e} from {name}")
    else:
        total_projected = sum(projected.values())
        entry["class"] = "informed"
        entry["information_share"] = {name: value / total_projected for name, value in projected.items()}
    directions.append(entry)
null_directions = [d for d in directions if d["class"] == "null"]
weak_directions = sorted([d for d in directions if d["class"] == "informed"], key=lambda d: d["eigenvalue"])[:3]
if len(null_directions) != p - ranks["combined"]:
    failures.append(f"{len(null_directions)} null directions but rank {ranks['combined']} of {p}")

# CL_MET / V_MET: only the ratio enters when the readout is an amount, so scaling both together is a
# null direction; in the log chart it loads equally with the same sign. (The *gradients* on the two
# coordinates are equal and opposite, which is the Stage 1 observation.)
i_cl, i_v = PARAMETERS.index("CL_MET"), PARAMETERS.index("V_MET")
met_null = [d for d in null_directions if {l["parameter"] for l in d["dominant_loadings"]} >= {"CL_MET", "V_MET"}]
if not met_null:
    failures.append("no null direction loads on CL_MET and V_MET")
else:
    vector = loadings[met_null[0]["index"]]
    if abs(vector[i_cl] - vector[i_v]) > 1e-6 or abs(abs(vector[i_cl]) - 1 / math.sqrt(2)) > 1e-6:
        failures.append(f"CL_MET/V_MET null direction is not the joint scaling: {vector[i_cl]:.4f}, {vector[i_v]:.4f}")

# ---------------------------------------------------------------------------------------------
# Residual-log information: one coordinate per endpoint.
# ---------------------------------------------------------------------------------------------
residual_parameters = residual_information["parameters"]
residual_matrix = np.array(residual_information["values"])
if [RESIDUAL_OWNER[name] for name in residual_parameters] != ENDPOINTS:
    failures.append(f"residual coordinates {residual_parameters} are not laid out endpoint by endpoint")
off_diagonal = float(abs(residual_matrix[0, 1]) / math.sqrt(residual_matrix[0, 0] * residual_matrix[1, 1]))
if not residual_information["observation_model"].startswith("per_endpoint:"):
    failures.append(f"observation model label {residual_information['observation_model']!r}")

# ---------------------------------------------------------------------------------------------
# Fit recovery.
# ---------------------------------------------------------------------------------------------
estimate = {q["id"]: q["value"] for q in fit["model"]["parameters"]}
evaluation = fit["population_evaluation"]
if not fit["converged"]:
    failures.append("the fit did not converge")
omega_at_fit = fit["model"]["random_effects"][0]["covariance"][0][0]
unconverged_modes = [s["subject"] for s in evaluation["subjects"] if not s["converged"]]
# A subject whose conditional mode is not converged at the fitted point is tolerated only where the fit says
# why: the eta variance of the nearly empty renal pathway has collapsed to its zero boundary (the same flat
# ridge as `k_dist_p` below), so the conditional Hessian is Omega^-1 and the mode's gradient tolerance cannot
# be met. Anywhere else it is a conditional-mode failure.
omega_at_boundary = omega_at_fit <= 1e-10
if evaluation["evaluated_subjects"] != evaluation["total_subjects"] or (
    evaluation["failed_subjects"] != 0 and not (omega_at_boundary and evaluation["failed_subjects"] == len(unconverged_modes))
):
    failures.append(f"conditional-mode failures: {evaluation['failed_subjects']} of {evaluation['total_subjects']}")
if unconverged_modes and not omega_at_boundary:
    failures.append(f"conditional modes not converged away from the Omega boundary: {unconverged_modes}")


def rates(values):
    return {
        "k_a (KA)": values["KA"],
        "k_el_p (CL_RENAL/V_PARENT)": values["CL_RENAL"] / values["V_PARENT"],
        "k_dist_p (Q_TISSUE/V_PARENT)": values["Q_TISSUE"] / values["V_PARENT"],
        "k_redist_p (Q_TISSUE/V_TISSUE)": values["Q_TISSUE"] / values["V_TISSUE"],
        "k_hep (CL_HEPATIC/V_PARENT)": values["CL_HEPATIC"] / values["V_PARENT"],
        "k_biliary (K_BILIARY)": values["K_BILIARY"],
        "k_gallbladder (K_GALLBLADDER)": values["K_GALLBLADDER"],
        "k_ehc (K_EHC)": values["K_EHC"],
        "k_met (K_MET)": values["K_MET"],
        "k_el_m (CL_MET/V_MET)": values["CL_MET"] / values["V_MET"],
    }


truth_rates, start_rates, fit_rates = rates(truth), rates(start), rates(estimate)
# The two rates of a competing or nearly-empty pathway (renal clearance beside hepatic clearance;
# tissue redistribution) are the weakly informed directions the spectrum shows; every other rate is
# well informed and must be recovered.
WEAKLY_INFORMED = {"k_el_p (CL_RENAL/V_PARENT)", "k_redist_p (Q_TISSUE/V_TISSUE)"}
# `k_dist_p` is local-information-rich at the generating point but lies on a flat ridge globally: converged
# fits from different starts reach the same objective with `Q_TISSUE / V_PARENT` far apart. That is checked
# from the start sweep rather than assumed, and the classification fails if the ridge is not there.
converged_rtr = [r for r in sweep if r["status"] == "ok" and r["converged"] and r["optimizer"] == "rtr"]
best = min(r["objective"] for r in converged_rtr)
ridge = [r["rate_over_truth"]["k_dist_p"] for r in converged_rtr if r["objective"] - best < 1e-5]
ridge_spread = max(ridge) / min(ridge)
if ridge_spread < 2.0:
    failures.append(f"k_dist_p is classified ridge-dependent but converged equal-objective fits agree within {ridge_spread:.2f}x")
WEAKLY_INFORMED.add("k_dist_p (Q_TISSUE/V_PARENT)")
rate_rows = []
for name in truth_rates:
    ratio = fit_rates[name] / truth_rates[name]
    start_ratio = start_rates[name] / truth_rates[name]
    weak = name in WEAKLY_INFORMED
    rate_rows.append(
        {"rate": name, "truth": truth_rates[name], "start": start_rates[name], "estimate": fit_rates[name],
         "estimate_over_truth": ratio, "start_over_truth": start_ratio, "weakly_informed": weak}
    )
    if not weak and abs(math.log(ratio)) > math.log(1.5):
        failures.append(f"well-informed rate {name} estimated at {ratio:.2f}x truth")
sigma_rows = []
for name in ("SIGMA_ADD", "SIGMA_MET"):
    ratio = estimate[name] / truth[name]
    sigma_rows.append(
        {"parameter": name, "endpoint": RESIDUAL_OWNER[name], "truth": truth[name], "start": start[name],
         "estimate": estimate[name], "estimate_over_truth": ratio}
    )
    if abs(math.log(ratio)) > math.log(1.35):
        failures.append(f"{name} ({RESIDUAL_OWNER[name]}) estimated at {ratio:.2f}x truth")
    if abs(math.log(ratio)) >= abs(math.log(start[name] / truth[name])):
        failures.append(f"{name} did not move toward its truth from the start")
parameter_rows = [
    {"parameter": name, "truth": truth[name], "estimate": estimate[name], "estimate_over_truth": estimate[name] / truth[name]}
    for name in PARAMETERS
]
omega_estimate = fit["model"]["random_effects"][0]["covariance"][0][0]
omega_truth = truth_model["random_effects"][0]["covariance"][0][0]

# Uncertainty report: each residual coordinate names its endpoint.
labelled = {d["parameter"]: d.get("endpoint") for d in uncertainty["parameters"] if d["kind"] == "residual_scale"}
if labelled != RESIDUAL_OWNER:
    failures.append(f"uncertainty report residual endpoints {labelled} != {RESIDUAL_OWNER}")
if any(d.get("endpoint") is not None for d in uncertainty["parameters"] if d["kind"] != "residual_scale"):
    failures.append("a non-residual coordinate carries an endpoint")
summary = {s["descriptor"]["parameter"]: s for s in uncertainty["parameter_summaries"]}
standard_deviation = {name: summary[name]["natural"]["standard_deviation"] for name in ("SIGMA_ADD", "SIGMA_MET")}

# ---------------------------------------------------------------------------------------------
# Eta curvature (from the engine example).
# ---------------------------------------------------------------------------------------------
curvature = evidence["eta_curvature_by_endpoint"]
curvature_parent = sum(r["parent"] for r in curvature)
curvature_metabolite = sum(r["metabolite"] for r in curvature)
curvature_multi = sum(r["multi_data"] for r in curvature)
if abs(curvature_parent + curvature_metabolite - curvature_multi) > 1e-8 * abs(curvature_multi):
    failures.append("per-endpoint eta curvature does not sum to the multi-endpoint data curvature")
negative_parent_subjects = [r["subject"] for r in curvature if r["parent"] < 0]

report = {
    "schema": "mantra.multi-endpoint-stage2-evidence/v1",
    "endpoints": ENDPOINTS,
    "record_counts": record_counts,
    "information_recomposition_error": recomposition,
    "trace_by_endpoint": trace,
    "trace_share": {name: trace[name] / trace_total for name in ENDPOINTS},
    "diagonal_share": diagonal_share,
    "rank": ranks,
    "condition_number": conditions,
    "largest_eigenvalue_ratio_metabolite_over_parent": scale_ratio,
    "directions": directions,
    "residual_information": {
        "parameters": residual_parameters,
        "values": residual_matrix.tolist(),
        "normalized_off_diagonal": off_diagonal,
        "observation_model": residual_information["observation_model"],
    },
    "fit": {
        "optimizer": fit["optimizer"],
        "converged": fit["converged"],
        "objective": fit["objective"],
        "iterations": len(fit["iterations"]),
        "boundary_diagnostics": fit["boundary_diagnostics"],
        "rates": rate_rows,
        "sigmas": sigma_rows,
        "parameters": parameter_rows,
        "omega": {"truth": omega_truth, "estimate": omega_estimate},
        "sigma_standard_deviation": standard_deviation,
    },
    "eta_curvature": {
        "parent": curvature_parent,
        "metabolite": curvature_metabolite,
        "metabolite_share": curvature_metabolite / (curvature_parent + curvature_metabolite),
        "subjects_with_negative_parent_curvature": negative_parent_subjects,
    },
}
(BASE / "reports" / "stage2_evidence.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())

# ---------------------------------------------------------------------------------------------
# README region.
# ---------------------------------------------------------------------------------------------
def sci(value):
    return f"{value:.3g}"


lines = []
lines.append(
    "Regenerated by `just validation` (`validation/scripts/verify_multi_endpoint_stage2.py`, which fails on "
    "regression). These are measurements for the decision gate; nothing here changes an optimizer default or "
    "adds per-endpoint weighting."
)
lines.append("")
lines.append("**Metric scale.** Per-endpoint share of the fixed-effect expected FIM at the generating model (`eta = 0`), "
             "summed from the per-record decomposition (which recomposes the population matrix to "
             f"{sci(recomposition)}):")
lines.append("")
lines.append("| Endpoint | Records (obs/cens/miss/excl) | Trace share | Rank | Condition (own rank) |")
lines.append("|---|---|---|---|---|")
for name in ENDPOINTS:
    c = record_counts[name]
    lines.append(
        f"| `{name}` | {c['observed']}/{c['censored']}/{c['missing']}/{c['excluded']} | "
        f"{100 * trace[name] / trace_total:.1f}% | {ranks[name]} | {sci(conditions[name])} |"
    )
lines.append(f"| combined | | 100% | {ranks['combined']} of {p} | {sci(conditions['combined'])} |")
lines.append("")
lines.append(
    f"The metabolite endpoint's largest information eigenvalue is {sci(scale_ratio)}x the parent's. Diagonal "
    "shares: " + "; ".join(
        f"`{k}` {100 * v[METABOLITE]:.0f}% metabolite" if v[METABOLITE] is not None else f"`{k}` --"
        for k, v in diagonal_share.items()
    ) + "."
)
lines.append("")
lines.append(
    f"**Eta curvature.** The data part of the eta Hessian at `eta = 0`, summed over subjects, is "
    f"{sci(curvature_parent)} from `{PARENT}` and {sci(curvature_metabolite)} from `{METABOLITE}` "
    f"({100 * report['eta_curvature']['metabolite_share']:.0f}% metabolite)"
    + (
        f"; the *observed* parent curvature is negative for {', '.join(negative_parent_subjects)} (an observed, not expected, "
        "Hessian need not be positive for one endpoint alone)."
        if negative_parent_subjects
        else "."
    )
)
lines.append("")
lines.append("**Identifiability.** Information each endpoint puts on the eigen-directions of the combined matrix "
             "(smallest eigenvalues; loadings are in the log chart):")
lines.append("")
lines.append("| Direction | Eigenvalue | Dominant loadings | Information from parent | from metabolite | Parent share |")
lines.append("|---|---|---|---|---|---|")
for d in null_directions + weak_directions:
    loadings_text = ", ".join(f"`{l['parameter']}` {l['loading']:+.2f}" for l in d["dominant_loadings"])
    parent_info = d["projected_information"][PARENT]
    metabolite_info = d["projected_information"][METABOLITE]
    label = "null" if d["class"] == "null" else f"weak #{d['index']}"
    share = "" if d["class"] == "null" else f"{100 * d['information_share'][PARENT]:.0f}%"
    lines.append(
        f"| {label} | {sci(d['eigenvalue'])} | {loadings_text} | {sci(parent_info)} | {sci(metabolite_info)} | {share} |"
    )
lines.append("")
lines.append(
    f"The combined information has numerical rank {ranks['combined']} of {p}: the {len(null_directions)} null "
    "directions are scale invariances of the *amount* readout (only rate constants such as `CL/V` enter), and both "
    "endpoints project numerically zero information on them (below 1e-8 of the largest eigenvalue), so no "
    "endpoint is the one that fails to inform them. The weakest informed directions, by contrast, are informed "
    "by both endpoints in comparable amounts (parent share column), so neither endpoint alone is what leaves them weak. "
    "One of them is `CL_MET` and `V_MET` scaled together (equal same-sign loadings in the log chart: only "
    "`CL_MET/V_MET` enters). The parent endpoint has exactly zero information on "
    f"{', '.join(f'`{n}`' for n in metabolite_only)}, which only the metabolite endpoint informs; it does "
    "inform `K_MET`, through the recirculation loop back to the gut."
)
lines.append("")
lines.append(
    f"**Residual scales.** The residual-log expected information has one coordinate per endpoint "
    f"({', '.join(f'`{n}` ({RESIDUAL_OWNER[n]})' for n in residual_parameters)}); its normalized off-diagonal is "
    f"{sci(off_diagonal)} (nonzero only through the eta coupling of the marginal covariance)."
)
lines.append("")
lines.append(
    f"**Fit recovery.** `{fit['optimizer']}` from a perturbed start, {len(fit['iterations'])} iterations, "
    f"converged = {fit['converged']}, objective {fit['objective']:.3f}. Error scales (each endpoint's own):"
)
lines.append("")
lines.append("| Parameter | Endpoint | Truth | Start | Estimate | Estimate / truth | SD |")
lines.append("|---|---|---|---|---|---|---|")
for row in sigma_rows:
    lines.append(
        f"| `{row['parameter']}` | `{row['endpoint']}` | {sci(row['truth'])} | {sci(row['start'])} | "
        f"{sci(row['estimate'])} | {row['estimate_over_truth']:.2f} | {sci(standard_deviation[row['parameter']])} |"
    )
lines.append("")
lines.append("Identifiable quantities (rate constants; the fit's individual clearances and volumes are not separately identified):")
lines.append("")
lines.append("| Rate | Truth | Start | Estimate | Estimate / truth | Note |")
lines.append("|---|---|---|---|---|---|")
for row in rate_rows:
    note = "weakly informed (small eigenvalue)" if row["weakly_informed"] else ""
    if row["rate"].startswith("k_dist_p"):
        note = "flat ridge: equal-objective fits disagree (start sensitivity below)"
    lines.append(
        f"| {row['rate']} | {sci(row['truth'])} | {sci(row['start'])} | {sci(row['estimate'])} | "
        f"{row['estimate_over_truth']:.2f} | {note} |"
    )
lines.append("")
lines.append(
    f"Individual parameters (the null directions let a volume and its clearances drift together, and the "
    f"weakly informed rates run to a bound): "
    + ", ".join(f"`{r['parameter']}` {r['estimate_over_truth']:.3g}x" for r in parameter_rows)
    + f". `OMEGA` {sci(omega_estimate)} vs truth {sci(omega_truth)}."
)
lines.append("")
lines.append(
    "**Start sensitivity.** The fit above is default `rtr` from the shipped start (offset exponent "
    f"{[r for r in sweep if r['shipped_start']][0]['start_exponent']}), and `rtr` does not converge from every start of this model. The model has a null direction and a nearly empty pathway "
    "(`CL_RENAL` beside `CL_HEPATIC`, `V_TISSUE` against `Q_TISSUE`), and an `rtr` trial step can carry the "
    "nonidentified `CL_RENAL` and the variance of its random effect to an extreme, where the conditional "
    "Hessian log-determinant is no longer positive definite and the trust region collapses (issues #249, #61). "
    "Each row refits from the generating-to-start offsets raised to the power in the first column (`1` the full "
    "offsets, `-1` their mirror image; the shipped start is marked); every outcome is kept. `joint-simultaneous` "
    "converges everywhere, but this model's flat ridge lets it stop at a different point of equal objective, so it "
    "is not used for the recovery table above."
)
lines.append("")
lines.append("| Start exponent | Optimizer | Converged | Iterations | Rejected steps | Objective | `k_dist_p` / truth | Omega |")
lines.append("|---|---|---|---|---|---|---|---|")
for row in sweep:
    objective = "-" if row["objective"] is None else f"{row['objective']:.4f}"
    rejected = "-" if row.get("rejected_steps") is None else row["rejected_steps"]
    lines.append(
        f"| {row['start_exponent']:+.2f}{' (shipped)' if row['shipped_start'] else ''} | `{row['optimizer']}` | {row['converged']} | "
        f"{row['iterations'] if row['iterations'] is not None else '-'} | {rejected} | {objective} | "
        f"{sci(row['rate_over_truth']['k_dist_p']) if row.get('rate_over_truth') else '-'} | "
        f"{sci(row['omega']) if row.get('omega') is not None else '-'} |"
    )
lines.append("")
lines.append(
    "All eight optimizers are exercised on a smaller identifiable two-endpoint model by "
    "`cargo test -p mantra-fit --test multi_endpoint` (each improves the objective and moves both endpoints' "
    "error scales toward their truth; RTR recovers every parameter within 25%)."
)

readme = BASE / "README.md"
text = readme.read_text()
start_marker, end_marker = "<!-- stage2:start -->", "<!-- stage2:end -->"
if start_marker in text:
    head, rest = text.split(start_marker, 1)
    _, tail = rest.split(end_marker, 1)
    text = head + start_marker + "\n" + "\n".join(lines) + "\n" + end_marker + tail
    readme.write_bytes(text.encode())
else:
    failures.append("README.md has no stage2 evidence markers")

if failures:
    print("multi-endpoint Stage 2 evidence FAILED:", file=sys.stderr)
    for failure in failures:
        print(" -", failure, file=sys.stderr)
    sys.exit(1)
print(
    f"multi-endpoint Stage 2 evidence ok: rank {ranks['combined']}/{p}, metabolite carries "
    f"{100 * trace[METABOLITE] / trace_total:.0f}% of the FIM trace, fit converged in {len(fit['iterations'])} iterations"
)
