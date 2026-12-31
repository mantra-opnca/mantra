#!/usr/bin/env python3
"""Every objective and optimizer with model-triggered events (issue #326, Stage 7).

The #194 recovery study's model (`validation/model_events/fixtures/recovery_start.model.json`: a
5 mg rescue `TRES exp(ETA_T)` after the state start, `k = K exp(ETA_K)`) and its NumPy simulation
(`model_events_recovery.simulate`, 40 subjects), fitted by `mantra fit` once per optimizer,
marginal approximation, population objective, search, prior, saddle policy and by
`mantra fit-pipeline`. Each row is judged by what it estimates:

- the `LaplaceContinuous` fits that converge (`rtr`, `bfgs`, `lbfgs`, `rbfgs`, `joint-simultaneous`
  in both coordinate states, the saddle audit and escape, a multistart's polished fit, the
  pipeline's final stage) reach `rtr`'s optimum: their objective within `1e-3` of it (each stops
  by its own test, `joint-simultaneous` on the gradient over `(theta, w)`);
- `natural-gradient`, `fisher` and `euclidean` exhaust their budgets unconverged, as they do on
  models without events (`validation/ferx`, `validation/adjoint_laplace`): their objective may not
  be below `rtr`'s, and the gap is reported;
- AGQ (3 nodes), the expected-curvature Laplace term, a MAP fit under a prior and the iterative
  two-stage stage estimate other objectives: `K` and `TRES` within 3 standard errors of the truth
  (the `rtr` fit's standard errors);
- `gage` and `cma-es` search `K` and `TRES` with everything else held at the start, on a budget of
  48 evaluations and no gradient test: the best candidate's objective is below the start's;
- the two first-order Gaussian laws and the prior-moment law (on an additive-error twin) are
  estimates of their own laws: reported, and the first-order law's value at the start is checked
  against an independent NumPy computation of the law from the closed form (prediction and its
  eta-derivatives at eta = 0, `V = J Omega J^T + diag((sigma f)^2)`) to `1e-6` relative.

Decision gate 6 (owner, 2026-11-12): the conditional first-order result names each subject whose
decisions differ between its mode and eta = 0; the grazing population of `decision_recovery` is
the case where they do, and the study checks that some are named there.

`--mode smoke` (every commit) runs one replicate; `--mode full` (on demand, `just on-demand
model-events-objectives`) eight. `--check` writes nothing.

Usage: model_events_objectives.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    add_mode_argument,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/model_events/objectives")
START = Path("validation/model_events/fixtures/recovery_start.model.json")
STEM = "objectives"
TITLE = "Model-triggered events: every objective and optimizer"
FULL_RECIPE = "model-events-objectives"
REPLICATES = {"smoke": 1, "full": 8}
Z_BOUND = 3.0
SAME_OPTIMUM = 1e-3
FO_AGREEMENT = 1e-6

COORDINATES = [{"target": {"kind": "parameter", "id": "K"}, "range": {"chart_offset": [-0.3, 0.3]}},
               {"target": {"kind": "parameter", "id": "TRES"}, "range": {"chart_offset": [-0.3, 0.3]}}]
STOPS = {"sigma_tolerance": 1e-6, "flat_window": 4, "flat_resolution": 1e-6,
         "max_consecutive_refusals": 2}
SEARCHES = {
    "gage": {"algorithm": {"kind": "gage", "population": 8, "elite_fraction": 0.5,
                           "max_parents": 8, "archive_size": 4, "initial_population": "sobol",
                           "include_package_start": True,
                           "crossover": {"kind": "uniform", "split": 0.5},
                           "mutation": {"kind": "random_reset", "per_gene_probability": 0.2},
                           "engineering": {}},
             "budget": {"evaluations": 48}, "stops": STOPS},
    "cma-es": {"algorithm": {"kind": "cma_es", "population": 6, "initial_step": 0.2,
                             "initial_mean": "package_start", "restarts": {"kind": "none"},
                             "injection": {"seeded": []}},
               "budget": {"evaluations": 48}, "stops": STOPS},
    "multistart": {"algorithm": {"kind": "multistart", "starts": 4,
                                 "include_package_start": True, "same_optimum_radius": 0.05},
                   "budget": {"evaluations": 5},
                   "polish": {"optimizer": "rtr", "representatives": 2,
                              "alternative_optimum_tolerance": 0.01}},
}
PRIOR = {"schema_version": "mantra.population-prior/v1alpha1",
         "factors": [{"kind": "scalar", "parameter": "K", "measure": "natural",
                      "family": {"kind": "normal", "mean": 0.3, "dispersion": {"sd": 0.1}},
                      "support": "truncate_to_parameter_domain"}]}
PIPELINE = {"schema_version": "mantra.fit-pipeline-request/v1alpha1",
            "stages": [{"id": "fo", "optimizer": "full-fisher-rao-trust-region",
                        "continuation": "allow_finite_seed",
                        "config": {"max_iterations": 200, "population_objective":
                                   {"kind": "first_order_gaussian_continuous"}}},
                       {"id": "laplace", "optimizer": "rtr", "from": "fo",
                        "config": {"max_iterations": 100}}]}

# (name, extra arguments, how it is judged)
ROWS = [
    ("rtr", [], "reference"),
    ("bfgs", ["--optimizer", "bfgs"], "same_optimum"),
    ("lbfgs", ["--optimizer", "lbfgs"], "same_optimum"),
    ("rbfgs", ["--optimizer", "rbfgs"], "same_optimum"),
    ("joint-simultaneous", ["--optimizer", "joint-simultaneous"], "same_optimum"),
    ("joint-simultaneous (non-centered)", ["--optimizer", "joint-simultaneous",
                                           "--latent-coordinates", "non-centered"],
     "same_optimum"),
    ("saddle audit", ["--saddle-policy", "audit"], "same_optimum"),
    ("saddle escape", ["--saddle-policy", "escape"], "same_optimum"),
    ("multistart", ["--optimizer", "multistart", "--search-request", "@multistart"],
     "same_optimum"),
    ("natural-gradient", ["--optimizer", "natural-gradient"], "budget"),
    ("fisher", ["--optimizer", "fisher"], "budget"),
    ("euclidean", ["--optimizer", "euclidean"], "budget"),
    ("AGQ, 3 nodes", ["--agq-nodes", "3"], "recovery"),
    ("expected curvature", ["--expected-curvature"], "recovery"),
    ("MAP under a prior on K", ["--population-prior", "@prior"], "recovery"),
    ("iterative two-stage", ["--optimizer", "iterative-two-stage", "--population-objective",
                             "iterative-two-stage-gaussian"], "recovery"),
    ("gage", ["--optimizer", "gage", "--search-request", "@gage"], "search"),
    ("cma-es", ["--optimizer", "cma-es", "--search-request", "@cma-es"], "search"),
    ("first-order", ["--optimizer", "full-fisher-rao-trust-region", "--population-objective",
                     "first-order-gaussian-continuous"], "law"),
    ("conditional first-order", ["--optimizer", "full-fisher-rao-trust-region",
                                 "--population-objective",
                                 "first-order-conditional-gaussian-continuous"], "law"),
    ("prior-moment, 3 nodes (additive twin)", ["--optimizer", "full-fisher-rao-trust-region",
                                               "--population-objective",
                                               "prior-moment-gaussian-continuous",
                                               "--prior-moment-nodes", "3", "@additive"], "law"),
    ("fit-pipeline (first-order, then Laplace)", ["@pipeline"], "same_optimum"),
]


def mantra(root):
    return str(root / "target" / "release" / "mantra")


def run_fit(root, shared, scratch, model, events, args, label):
    output = scratch / f"{label}.json"
    files = {"@prior": shared / "prior.json", "@additive": shared / "additive.model.json"}
    resolved, model_path = [], model
    for arg in args:
        if arg == "@additive":
            model_path = files["@additive"]
        elif arg in files:
            resolved.append(str(files[arg]))
        elif arg.startswith("@") and arg != "@pipeline":
            resolved.append(str(shared / f"search_{arg[1:]}.json"))
        elif arg != "@pipeline":
            resolved.append(arg)
    if "@pipeline" in args:
        command = [mantra(root), "fit-pipeline", str(model_path), str(events),
                   str(shared / "pipeline.json"), "--output", str(output)]
    else:
        command = [mantra(root), "fit", str(model_path), str(events), "--max-iterations", "200",
                   "--no-uncertainty", "--output", str(output)] + resolved
    run = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if run.returncode != 0:
        lines = [line for line in run.stderr.splitlines() if line.startswith("Error")]
        raise SystemExit(f"{label}: {lines[-1] if lines else run.stderr[-400:]}")
    return json.loads(output.read_text()), scratch


def summary_of(result, _scratch):
    """(converged, objective or None, parameters) of a fit, a stage result or a pipeline."""
    if "header" in result:
        header = result["header"]
        return (bool(header["converged"]), None,
                {p["id"]: p["value"] for p in header["model"]["parameters"]})
    if "stages" in result and "authoritative_stage" in result:
        final = next(stage for stage in result["stages"]
                     if stage["stage_id"] == result["authoritative_stage"])
        stage = final["outcome"]["result"]
        header = stage["header"]
        payload = stage.get("payload", {}).get("result", {})
        return (bool(header["converged"]) and result["failed"] == 0, payload.get("objective"),
                {p["id"]: p["value"] for p in header["model"]["parameters"]})
    return (bool(result["converged"]), result["objective"],
            {p["id"]: p["value"] for p in result["model"]["parameters"]})


def first_order_value_numpy(events, values, omega):
    """The first-order Gaussian law's negative log-likelihood from the closed form, NumPy only."""
    import numpy as np

    k, tau, sigma = values["K"], values["TRES"], values["SIGMA_PROP"]
    subjects = {}
    for record in events["records"]:
        if record["kind"] == "observation":
            subjects.setdefault(record["subject"], []).append((record["time"], record["value"]))
    total = 0.0
    for observations in subjects.values():
        t = np.array([o[0] for o in observations])
        y = np.array([o[1] for o in observations])
        after = t > tau
        f = 10 * np.exp(-k * t) + np.where(after, 5 * np.exp(-k * (t - tau)), 0.0)
        dk = -t * 10 * np.exp(-k * t) + np.where(after, -(t - tau) * 5 * np.exp(-k * (t - tau)), 0)
        dtau = np.where(after, 5 * k * np.exp(-k * (t - tau)), 0.0)
        jac = np.stack([dk * k, dtau * tau], axis=1)
        v = jac @ np.array(omega) @ jac.T + np.diag((sigma * f) ** 2)
        residual = y - f
        _, logdet = np.linalg.slogdet(v)
        total += 0.5 * (logdet + residual @ np.linalg.solve(v, residual)
                        + len(y) * math.log(2 * math.pi))
    return total


def run(root, mode):
    import model_events_decision_recovery as decision
    import model_events_recovery as recovery

    truth = recovery.TRUTH
    start = json.loads((root / START).read_text())["scientific_model"]
    start_values = {p["id"]: p["value"] for p in start["parameters"]}
    replicates = []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / "prior.json").write_bytes((json.dumps(PRIOR)).encode())
        (scratch / "pipeline.json").write_bytes((json.dumps(PIPELINE)).encode())
        for name, request in SEARCHES.items():
            document = {"schema_version": "mantra.global-search-request/v1alpha2",
                        "coordinates": COORDINATES, "held": "package_values",
                        "box_policy": {"kind": "reflect"}, "seed": 326}
            document.update(request)
            (scratch / f"search_{name}.json").write_bytes((json.dumps(document)).encode())
        additive = json.loads((root / START).read_text())
        for parameter in additive["scientific_model"]["parameters"]:
            if parameter["id"] == "SIGMA_PROP":
                parameter["id"], parameter["value"] = "SIGMA_ADD", 0.3
        additive["scientific_model"]["endpoints"][0]["likelihood"] = {
            "kind": "additive_normal", "sigma_add": "SIGMA_ADD"}
        (scratch / "additive.model.json").write_bytes((json.dumps(additive)).encode())
        for index in range(REPLICATES[mode]):
            seed = recovery.SEED + index
            events_doc = recovery.simulate(seed)
            events = scratch / f"events_{index}.json"
            events.write_bytes((json.dumps(events_doc)).encode())
            rows = []
            reference = None
            for name, args, judged in ROWS:
                run_dir = scratch / f"r{index}_{len(rows)}"
                run_dir.mkdir()
                result, _ = run_fit(root, scratch, run_dir, root / START, events, args, "fit")
                try:
                    converged, objective, values = summary_of(result, run_dir)
                except (KeyError, StopIteration) as error:
                    raise SystemExit(f"seed {seed} {name}: an unread result ({error}): "
                                     f"{sorted(result)}") from error
                row = {"name": name, "judged": judged, "converged": converged,
                       "objective": objective,
                       "K": values.get("K"), "TRES": values.get("TRES")}
                if name == "rtr":
                    reference = {"objective": objective, "K": values["K"],
                                 "TRES": values["TRES"]}
                rows.append(row)
            # Standard errors of the reference fit, for the rows judged by recovery.
            uncertainty_run = subprocess.run(
                [mantra(root), "fit", str(root / START), str(events), "--output",
                 str(scratch / f"se_{index}.json")], cwd=root, capture_output=True, text=True)
            se = {}
            if uncertainty_run.returncode == 0:
                fitted = json.loads((scratch / f"se_{index}.json").read_text())
                for entry in fitted["uncertainty"]["parameter_summaries"]:
                    se[entry["descriptor"]["parameter"]] = entry["natural"]["standard_deviation"]
            start_run = subprocess.run(
                [mantra(root), "evaluate-population", str(root / START), str(events),
                 "--output", str(scratch / f"start_{index}.json")],
                cwd=root, capture_output=True, text=True)
            start_objective = json.loads((scratch / f"start_{index}.json").read_text())[
                "objective"] if start_run.returncode == 0 else None
            for row in rows:
                if row["judged"] == "search":
                    row["below_start"] = start_objective - row["objective"]
                if row["judged"] == "same_optimum" and row["objective"] is not None:
                    row["objective_gap"] = row["objective"] - reference["objective"]
                if row["judged"] == "budget":
                    row["objective_gap"] = row["objective"] - reference["objective"]
                if row["judged"] == "recovery":
                    row["z"] = {name: (row[name] - truth[name]) / se[name]
                                for name in ("K", "TRES") if name in se and row[name]}
            # The first-order law's value at the start, MANTRA against NumPy.
            evaluation = subprocess.run(
                [mantra(root), "evaluate-population", str(root / START), str(events),
                 "--population-objective", "first-order-gaussian-continuous", "--output",
                 str(scratch / f"fo_{index}.json")], cwd=root, capture_output=True, text=True)
            mantra_value = json.loads((scratch / f"fo_{index}.json").read_text())[
                "evaluation"]["value"] if evaluation.returncode == 0 else None
            numpy_value = first_order_value_numpy(
                events_doc, start_values, start["random_effects"][0]["covariance"])
            replicates.append({"seed": seed, "rows": rows,
                               "first_order_value": {"mantra": mantra_value,
                                                     "numpy": numpy_value}})
        # Decision gate 6 on the grazing population, where decisions change near the peaks.
        grazing_model = scratch / "grazing.model.json"
        grazing_model.write_bytes((json.dumps(decision.grazing_model(root, decision.GRAZING_TRUTH))).encode())
        import numpy as np
        rng = np.random.default_rng(decision.SEED)
        etas = rng.normal(0.0, math.sqrt(decision.GRAZING_TRUTH["omega_ETA_K"]),
                          decision.SUBJECTS)
        draws = rng.normal(size=(decision.SUBJECTS, len(decision.GRAZING_TIMES)))
        grazing_events = scratch / "grazing.events.json"
        grazing_events.write_bytes(json.dumps(decision.grazing_events(
            decision.SUBJECTS, lambda s: decision.GRAZING_TRUTH["KE"] * math.exp(etas[s - 1]),
            lambda s, t: decision.GRAZING_TRUTH["SIGMA_PROP"]
            * draws[s - 1][decision.GRAZING_TIMES.index(t)])).encode())
        gate = {}
        for label, objective in (("first-order", "first-order-gaussian-continuous"),
                                 ("conditional first-order",
                                  "first-order-conditional-gaussian-continuous")):
            output = scratch / f"gate6_{label}.json"
            subprocess.run([mantra(root), "fit", str(grazing_model), str(grazing_events),
                            "--optimizer", "full-fisher-rao-trust-region",
                            "--population-objective", objective, "--no-uncertainty",
                            "--output", str(output)], cwd=root, capture_output=True, check=True)
            summary = json.loads(output.read_text())["model_events"]
            gate[label] = {"decisions": summary.get("decisions"),
                           "named_subjects": len(summary.get("decision_differences") or [])}
    report = {"schema": "mantra.validation.model-events-objectives/v1", "mode": mode,
              "subjects": recovery.SUBJECTS, "truth": truth, "z_bound": Z_BOUND,
              "same_optimum": SAME_OPTIMUM, "fo_agreement": FO_AGREEMENT,
              "replicates": replicates, "gate6": gate}
    verify(report)
    return report


def verify(report):
    problems = []
    for replicate in report["replicates"]:
        seed = replicate["seed"]
        for row in replicate["rows"]:
            name = row["name"]
            if row["judged"] == "same_optimum":
                if not row["converged"]:
                    problems.append(f"seed {seed} {name}: did not converge")
                elif row.get("objective_gap") is not None and \
                        abs(row["objective_gap"]) > report["same_optimum"]:
                    problems.append(f"seed {seed} {name}: objective {row['objective_gap']:+.2e} "
                                    "from rtr's")
            if row["judged"] == "budget" and row["objective_gap"] < -report["same_optimum"]:
                problems.append(f"seed {seed} {name}: below rtr's optimum")
            if row["judged"] == "search" and not row["below_start"] > 0.0:
                problems.append(f"seed {seed} {name}: its best candidate is not below the start")
            if row["judged"] == "recovery":
                for parameter, z in row.get("z", {}).items():
                    if abs(z) > report["z_bound"]:
                        problems.append(f"seed {seed} {name}: {parameter} z {z:.2f}")
        value = replicate["first_order_value"]
        if value["mantra"] is None or abs(value["mantra"] - value["numpy"]) > \
                report["fo_agreement"] * abs(value["numpy"]):
            problems.append(f"seed {seed}: the first-order law's value {value['mantra']} against "
                            f"NumPy's {value['numpy']}")
    gate = report["gate6"]
    if gate["conditional first-order"]["named_subjects"] == 0:
        problems.append("gate 6: the conditional first-order fit names no subject on the grazing "
                        "population")
    if "eta = 0" not in (gate["first-order"]["decisions"] or ""):
        problems.append("gate 6: the first-order result does not state where it decides")
    if problems:
        raise SystemExit("; ".join(problems))


def blocks(report):
    rows = []
    for replicate in report["replicates"]:
        for row in replicate["rows"]:
            judged = {"reference": "the reference",
                      "same_optimum": "rtr's optimum",
                      "budget": "its budget (known)",
                      "recovery": "the truth",
                      "search": "the start",
                      "law": "its own law"}[row["judged"]]
            detail = "-"
            if "objective_gap" in row:
                detail = f"objective {row['objective_gap']:+.2e} from rtr's"
            if "below_start" in row:
                detail = f"objective {row['below_start']:.2f} below the start's"
            if "z" in row:
                detail = ", ".join(f"z {name} {z:+.2f}" for name, z in row["z"].items())
            rows.append([str(replicate["seed"]), row["name"], judged,
                         "yes" if row["converged"] else "no",
                         "-" if row["K"] is None else f"{row['K']:.4g}",
                         "-" if row["TRES"] is None else f"{row['TRES']:.4g}", detail])
    text = table(["seed", "optimizer or objective", "judged against", "converged", "K", "TRES",
                  ""],
                 ["---:", "---", "---", "---", "---:", "---:", "---"], rows)
    values = [replicate["first_order_value"] for replicate in report["replicates"]]
    worst = max(abs(v["mantra"] - v["numpy"]) / abs(v["numpy"]) for v in values)
    gate = report["gate6"]
    text += (
        f"\n\nTruth `K` {report['truth']['K']:g}, `TRES` {report['truth']['TRES']:g}. The "
        f"first-order law's value at the start agrees with the NumPy computation to {worst:.1e} "
        f"relative (bound {report['fo_agreement']:g}): its estimates are that law's. Decision "
        f"gate 6 on the grazing population: the conditional first-order fit names "
        f"{gate['conditional first-order']['named_subjects']} subject(s) whose decisions differ "
        f"between the mode and eta = 0; the first-order result states \""
        f"{gate['first-order']['decisions']}\"."
    )
    return {"model-events-objectives": text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    path = report_path(root / LAYER / "reports", STEM, args.mode)
    if args.check:
        report = json.loads(path.read_text())
        verify(report)
        check_readme_blocks(root / LAYER, args.mode, blocks(report), TITLE, FULL_RECIPE,
                            "model_events_objectives.py")
        return
    report = run(root, args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    splice_readme_blocks(root / LAYER, args.mode, blocks(report), TITLE, FULL_RECIPE)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
