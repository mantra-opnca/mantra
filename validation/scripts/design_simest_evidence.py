#!/usr/bin/env python3
"""Simulation-estimation of population designs (issue #49).

`python3 validation/scripts/design_simest_evidence.py . --mode smoke|full` runs the real
`mantra design-sampling` CLI on a set of scenarios. Each optimizes a design, then simulates keyed
replicates from the truth for the baseline, the rounded and the selected designs and any reference,
on common random numbers, and fits every replicate with the default `Rtr` from a displaced start.
It reports, per parameter: bias conditional and unconditional on convergence, RMSE, the empirical SD
against each information operator's predicted SE, Wald coverage with its Monte Carlo error, and the
fits' own SEs. Per design it reports denominators and the gain over the baseline that each operator
predicted against the gain the replicates realized.

Scenarios: a base design (one group, four samples, FO information, Laplace and eta-zero
comparators); sparse and rich schedules; low and high variability; an allocation over three
elementary designs; two groups of unequal size; a two-endpoint PK/PD model; execution error in the
sampling times; a design point the truth is not at, with designs for a narrow and a wide prior as
references; and the Laplace expected information as the search operator (fresh-draw re-evaluation,
the FO criterion as the Hessian model) against the FO-optimal design.

The full tier (`just design-simest`, on demand) runs 200 replicates per design; the smoke tier
(`just validation`) runs 6 on a subset, writing only smoke-marked files.
"""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/design_simest"
FIX, REP, ASSETS, REQ = DIR / "fixtures", DIR / "reports", DIR / "assets", DIR / "requests"
for d in (FIX, REP, ASSETS, REQ):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
REPLICATES = 6 if SMOKE else 200
SMOKE_SCENARIOS = ["base", "allocation", "misspecified"]


def write_json(path, value, indent=1):
    Path(path).write_bytes((json.dumps(value, indent=indent) + "\n").encode())


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------

ORAL = json.loads((ROOT / "validation/design_information/fixtures/oral_combined.model.json").read_text())
PKPD = json.loads((ROOT / "validation/curvature_geometry/fixtures/pkpd_irm.model.json").read_text())


def oral_variant(name, omega_scale=1.0, sigma_scale=1.0):
    m = copy.deepcopy(ORAL)
    sm = m["scientific_model"]
    sm["id"] = f"design-simest-{name.replace('_', '-')}"
    sm["random_effects"][0]["covariance"] = (np.array(sm["random_effects"][0]["covariance"]) * omega_scale).tolist()
    for p in sm["parameters"]:
        if p["role"] == "residual":
            p["value"] *= sigma_scale
    path = FIX / f"{name}.model.json"
    write_json(path, m, indent=2)
    return path, m


def template(path, schedules, administration="extravascular", endpoints=None):
    """One subject per group template: a dose of 100 at 0 and the samples."""
    records, row = [], 0
    for subject, times in schedules.items():
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": administration, "amount": 100.0})
        row += 1
        for k, t in enumerate(times):
            r = {"subject": subject, "time": t, "order": None, "source_row": row, "kind": "observation", "value": 1.0}
            if endpoints:
                r["endpoint"] = endpoints[subject][k]
            records.append(r)
            row += 1
    records.sort(key=lambda r: (r["subject"], r["time"], r["source_row"]))
    write_json(path, {"schema_version": "mantra.events/v1alpha5",
                      "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}, indent=2)
    return path


def local_point(model):
    """The operator coordinates of the FO / Laplace operators: log fixed effects, log residual SDs,
    log-Cholesky cells of Omega, at the model's values."""
    sm = model["scientific_model"]
    fixed = [p for p in sm["parameters"] if p["role"] != "residual"]
    residual = [p for p in sm["parameters"] if p["role"] == "residual"]
    omega = sm["random_effects"][0]["covariance"]
    n = len(omega)
    coords = [{"label": f"log_{p['id']}", "natural_value": p["value"]} for p in fixed + residual]
    coords += [{"label": f"omega_log_cholesky_{a}_{b}", "natural_value": omega[a][b]} for a in range(n) for b in range(a + 1)]
    return coords


def request(model, groups, operator=None, comparators=None, allocation=None, uncertainty=None,
            simulation=None, references=None, horizon=24.0, search=None):
    operator = operator or {"kind": "first_order_fisher_rao", "variant": "full"}
    out = {
        "schema_version": "mantra.experimental-design-request/v1alpha2",
        "information": {"operator": operator, "local_point": {"coordinates": local_point(model)},
                        "comparators": comparators if comparators is not None else [
                            {"kind": "laplace_expected", "form": "score_outer_product",
                             "draws": {"virtual_subjects": 64 if SMOKE else 256, "seed": 49, "run_id": "design-simest"}}]},
        "design": {"horizon": {"start": 0.0, "end": horizon}, "groups": groups},
        "search": search or {"starts": 4, "seed": 20261023, "max_iterations": 300, "gradient_tolerance": 1e-9,
                             "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
    }
    if allocation:
        out["design"]["allocation"] = allocation
    if uncertainty:
        out["uncertainty"] = uncertainty
    if simulation is not False:
        out["simulation_estimation"] = dict({"replicates": REPLICATES, "seed": 4949, "run_id": "design-simest",
                                             "start_multiplier": 1.2, "max_iterations": 300, "level": 0.95,
                                             "parameters": "all"}, **(simulation or {}))
    if references:
        out["references"] = references
    return out


def group(gid, times, size, role="movable", endpoints=None):
    samples = []
    for i, t in enumerate(times):
        s = {"id": f"{gid}{i + 1}", "time": t, "role": role}
        if endpoints:
            s["endpoint"] = endpoints[i]
        samples.append(s)
    return {"id": gid, "subjects": [gid], "size": size, "samples": samples}


def run(name, model_path, events_path, req):
    path = REQ / f"{name}{'_smoke' if SMOKE else ''}.design-request.json"
    write_json(path, req)
    out = evidence_tier.report_path(REP, f"{name}.design-report", MODE)
    subprocess.run([str(MANTRA), "design-sampling", str(model_path), str(events_path), str(path), "--output", str(out)],
                   check=True, cwd=ROOT)
    return json.loads(out.read_text())


def selected_design(report):
    return report["selected"]["design"]


# ---------------------------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------------------------

def scenarios():
    oral_path, oral = oral_variant("oral")
    base_events = template(FIX / "one_group_four.events.json", {"g": [0.5, 2.0, 6.0, 12.0]})
    base_groups = [group("g", [0.5, 2.0, 6.0, 12.0], 24)]
    out = {}
    out["base"] = (oral_path, base_events, request(oral, base_groups, comparators=[
        {"kind": "laplace_expected", "form": "score_outer_product",
         "draws": {"virtual_subjects": 64 if SMOKE else 256, "seed": 49, "run_id": "design-simest"}},
        {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6}]))
    # Two samples per subject: one schedule gives each subject's law five statistics (two means, three
    # covariance cells) for eleven coordinates, a singular information, so a sparse design is several
    # groups on different schedules.
    sparse = {"a": [0.5, 4.0], "b": [1.0, 8.0], "c": [2.0, 12.0]}
    out["sparse"] = (oral_path, template(FIX / "three_groups_two.events.json", sparse),
                     request(oral, [group(g, t, 16) for g, t in sparse.items()]))
    out["rich"] = (oral_path, template(FIX / "one_group_six.events.json", {"g": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]}),
                   request(oral, [group("g", [0.5, 1.0, 2.0, 4.0, 8.0, 12.0], 16)]))
    low_path, low = oral_variant("low_variability", 0.25, 0.5)
    out["low_variability"] = (low_path, base_events, request(low, base_groups))
    high_path, high = oral_variant("high_variability", 4.0, 2.0)
    out["high_variability"] = (high_path, base_events, request(high, base_groups))
    elementary = {"early": [0.5, 1.0, 2.0], "middle": [2.0, 6.0, 10.0], "late": [8.0, 16.0, 23.0]}
    out["allocation"] = (oral_path, template(FIX / "three_groups.events.json", elementary),
                         request(oral, [dict(group(g, t, 10, role="fixed")) for g, t in elementary.items()],
                                 allocation={"total_subjects": 30, "rounding": "efficient_rounding",
                                             "integer_search": {"exchange": True, "exhaustive_limit": 2000}}))
    unequal = {"a": [0.5, 2.0, 8.0], "b": [1.0, 6.0, 12.0]}
    out["unbalanced"] = (oral_path, template(FIX / "two_groups.events.json", unequal),
                         request(oral, [group("a", unequal["a"], 24), group("b", unequal["b"], 6)]))
    pkpd_path = FIX / "pkpd.model.json"
    write_json(pkpd_path, PKPD, indent=2)
    ends = ["CONC", "RESP", "CONC", "RESP", "CONC", "RESP"]
    pk_times = [0.5, 2.0, 4.0, 8.0, 12.0, 24.0]
    out["two_endpoint"] = (pkpd_path, template(FIX / "pkpd.events.json", {"g": pk_times}, administration="iv",
                                               endpoints={"g": ends}),
                           request(PKPD, [group("g", pk_times, 24, endpoints=ends)], horizon=48.0))
    out["timing"] = (oral_path, base_events, request(oral, base_groups, simulation={"timing": {"half_width": 0.5}}))
    return out, oral, oral_path, base_events, base_groups


def misspecified(oral, oral_path, base_events, base_groups):
    """Designs for a narrow and a wide prior on log CL and log Ka, then the local design's
    simulation-estimation under a truth away from the design point, with both as references."""
    refs = []
    for label, sd in [("bayesian_narrow", 0.1), ("bayesian_wide", 0.5)]:
        req = request(oral, base_groups, comparators=[], simulation=False, uncertainty={
            "kind": "bayesian", "worlds": {"source": "quadrature", "coordinates": [
                {"parameter": "CL", "sd": sd}, {"parameter": "Ka", "sd": sd}], "nodes_per_dimension": 3}})
        report = run(f"misspecified_{label}", oral_path, base_events, req)
        design = selected_design(report)
        refs.append({"kind": "analytical", "source": f"design-simest {label}: Bayesian expected-utility D-optimum, "
                     f"Gauss-Hermite 3 x 3 on log CL and log Ka, sd {sd}",
                     "design": dict(design, id=label)})
    truth = {"id": "CL 50% above and Ka 40% below the design point", "parameters": {"CL": 6.0, "Ka": 0.72}}
    return request(oral, base_groups, simulation={"truth": truth}, references=refs)


def laplace(oral, oral_path, base_events, base_groups, fo_selected):
    draws = {"virtual_subjects": 64 if SMOKE else 256, "seed": 49, "run_id": "design-simest"}
    return request(oral, base_groups,
                   operator={"kind": "laplace_expected", "form": "score_outer_product", "draws": draws,
                             "fresh_draws": dict(draws, seed=50)},
                   comparators=[{"kind": "first_order_fisher_rao", "variant": "full"}],
                   search={"starts": 2 if SMOKE else 4, "seed": 20261023, "max_iterations": 100,
                           "gradient_tolerance": 1e-6, "start_spread": 1.0,
                           "hessian_model": {"kind": "first_order_criterion", "variant": "full"},
                           "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
                   references=[{"kind": "analytical", "source": "design-simest base: the FO-optimal design",
                                "design": dict(fo_selected, id="first_order_optimum")}])


# ---------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------

def summarize(report):
    sim = report["simulation_estimation"]
    out = {"truth_source": sim["truth_source"], "parameters": sim["parameters"], "designs": {}, "gains": sim["gains"]}
    for d in sim["designs"]:
        den = d["denominators"]
        params = {}
        for s in d["summaries"]:
            params[s["parameter"]] = {
                "bias_converged": s["converged_only"]["bias"], "bias_mc_error": s["converged_only"]["bias_mc_error"],
                "bias_all": s["all_returned"]["bias"], "rmse": s["converged_only"]["rmse"], "sd": s["converged_only"]["sd"],
                "predicted": {p["operator"]: {"se": p["predicted_se"], "sd_over_se": p.get("sd_over_predicted_se")}
                              for p in s["predicted_by_operator"]},
                "coverage": s["coverage_all_requested"], "coverage_mc_error": s["coverage_mc_error"],
                "sd_over_mean_fit_se": s["sd_over_mean_fit_se"],
                "fit_coverage_given_covariance": s["fit_coverage_given_covariance"]}
        out["designs"][d["label"]] = {"criterion": d["criterion"], "denominators": den, "parameters": params,
                                      "predicted_log_det_covariance": d["predicted_log_det_covariance"],
                                      "empirical_log_det_covariance": d.get("empirical_log_det_covariance"),
                                      "design": d["design"]}
    out["selected_value"] = report["selected"]["value"]
    out["baseline_value"] = report["baseline"]["value"]
    if report.get("fresh_draws"):
        out["fresh_draws"] = report["fresh_draws"]
    if report.get("allocation"):
        a = report["allocation"]
        out["allocation"] = {"relaxed_weights": a["relaxed_weights"], "rounded": a["rounded"]["sizes"],
                             "selected": a["selected"]["sizes"], "relaxation_gap": a["relaxation_gap"]}
    return out


def main():
    plan, oral, oral_path, base_events, base_groups = scenarios()
    summary = {}
    reports = {}
    for name, (model_path, events_path, req) in plan.items():
        if SMOKE and name not in SMOKE_SCENARIOS:
            continue
        reports[name] = run(name, model_path, events_path, req)
        summary[name] = summarize(reports[name])
    summary["misspecified"] = summarize(run("misspecified", oral_path, base_events,
                                            misspecified(oral, oral_path, base_events, base_groups)))
    if not SMOKE:
        fo_selected = selected_design(reports["base"])
        summary["laplace"] = summarize(run("laplace", oral_path, base_events,
                                           laplace(oral, oral_path, base_events, base_groups, fo_selected)))
    summary = evidence_provenance.stamp({"mode": MODE, "replicates": REPLICATES, "scenarios": summary}, ROOT)
    write_json(evidence_tier.report_path(REP, "summary", MODE), summary)
    figure(summary)
    print("wrote", evidence_tier.report_path(REP, "summary", MODE))


def figure(summary):
    """Empirical SD over each operator's predicted SE, per fixed effect and scenario (selected design)."""
    style.use()
    rows = []
    for name, s in summary["scenarios"].items():
        d = s["designs"].get("selected")
        if not d:
            continue
        for p, v in d["parameters"].items():
            if p.startswith("log_") and not p.startswith("log_SIGMA"):
                for op, pr in v["predicted"].items():
                    if pr["sd_over_se"] is not None:
                        rows.append((name, p, op, pr["sd_over_se"]))
    ops = sorted({r[2] for r in rows})
    labels = sorted({(r[0], r[1]) for r in rows})
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(labels) + 1.5))
    for k, op in enumerate(ops):
        xs = [next((r[3] for r in rows if (r[0], r[1]) == lab and r[2] == op), np.nan) for lab in labels]
        ax.scatter(xs, np.arange(len(labels)) + (k - 1) * 0.2, s=18, label=op)
    ax.axvline(1.0, lw=0.8, color="0.5")
    ax.set_yticks(range(len(labels)), [f"{a}: {b}" for a, b in labels], fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("empirical SD / predicted SE (selected design)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "sd_over_predicted", "png", MODE), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
