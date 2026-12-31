#!/usr/bin/env python3
"""Issue #17 stage 5 / issue #270: the stiff `generic_ode` fixtures, and the designs they replaced.

`python3 validation/scripts/execution_stiff_fixture.py .` runs the release `mantra` binary on the
committed fixtures under validation/execution/fixtures/ and writes
validation/execution/reports/stiff_fixture.json (rendered by execution_evidence.py):

  - `mantra identifiability` (individual expected information at eta zero, log chart) of each
    design of one target-mediated disposition model;
  - `mantra fit` at its defaults: the first design from the true values (the fit of issue #270),
    once more for a single iteration to see where its first step goes, and with `KOFF` held; each
    rung of the current ladder from its true values and from a start 20% to 50% away (the far start
    is given 100 iterations, the 1x rung takes 33);
  - the screen a design has to pass before it is a fixture: four further simulated data sets of
    it at each binding speed, each fitted at the defaults from the true values. A fit that does
    not converge, or ends with a covariance at its boundary, is the design's failure. A data set
    of the current design that fails is fitted again by adaptive Gauss-Hermite quadrature, which
    tells a failure of the Laplace approximation from one of the model or the solver.

  - what the second-order default (`auto`: the explicit `tsit45`, then `bdf` when that meets
    stiffness) costs on each rung: a default fit against the same fit with second order set to
    `bdf`, with the solver telemetry's count of explicit attempts, how many fell back, how many
    were given up for their pace, and the steps they had taken by then.

A fit that stops is a row of the report, with its error, not a failure of this script.

The designs, all of free ligand after one intravenous dose:

  stiff_binding.events.json           six dose levels from under to far over the receptor's
  stiff_binding_8x.events.json        capacity, six subjects each, twelve samples from the binding
  stiff_binding_64x.events.json       phase to the terminal phase. The three rungs bind 1, 8 and
                                      64 times as fast (`KON` and `KOFF` scaled together) and take
                                      their first sample that much earlier.
  stiff_binding_one_dose.events.json  the design the stage-5 gate was first measured on, as the
                                      example of commit 68debd2e built it, value for value: one dose
                                      level, sixteen subjects, eight samples from 0.1 to 72. It
                                      samples after binding has equilibrated and is kept as the
                                      negative control of the identifiability screen.

The design of commit 82eae107 (the first four dose levels, 24 subjects) is not a file any more: the
data-set screen rebuilds it from its seed and shows what it did.

`--write-fixtures` rebuilds the model packages and simulates the ladder's observations
(`mantra simulate --with-variability --seed`); the one-dose file is never rewritten. Without it
the committed fixtures are read as they are. On demand (`just execution-stiff-fixture`), not part
of `just validation`.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), ".")).resolve()
FIX = ROOT / "validation/execution/fixtures"
REP = ROOT / "validation/execution/reports"
BIN = ROOT / "target/release/mantra"
SCRATCH = ROOT / "target/execution-stiff-fixture"

TRUTH = {"KEL": 0.05, "R0": 10.0, "KON": 20.0, "KOFF": 2.0, "KINT": 0.1, "KDEG": 0.2}
START = {"KEL": 1.3, "R0": 0.8, "KON": 0.6, "KOFF": 1.5, "KINT": 1.4, "KDEG": 0.7}
RESIDUAL, OMEGA = 0.15, 0.09
SPEEDS = [1, 8, 64]
DOSES, PER_DOSE, SAMPLES, FIRST, LAST = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0], 6, 12, 0.002, 56.0
EARLIER_DOSES = DOSES[:4]
DESIGN_SEED, SIMULATION_SEED, SCREEN_SEEDS = 7, 20261008, [11, 22, 33, 44]
FAR_START_ITERATIONS = 100
QUADRATURE_NODES = 5

ONE_DOSE = FIX / "stiff_binding_one_dose.events.json"


def fixture(speed, kind):
    """`kind` is `model.json`, `start.model.json` or `events.json`."""
    rung = "" if speed == 1 else f"_{speed}x"
    start, _, rest = kind.rpartition("start.")
    return FIX / f"stiff_binding{rung}{'_start' if start or kind.startswith('start.') else ''}.{rest}"


def true_values(speed):
    return {name: value * (speed if name in ("KON", "KOFF") else 1.0) for name, value in TRUTH.items()}


def package(speed=1, scale=None):
    """Free ligand L, free receptor R and their complex C:
    L' = koff C - kon L R - kel L,  R' = koff C - kon L R + kdeg (r0 - R),
    C' = kon L R - (koff + kint) C, with R(0) = r0 and the dose into L."""
    fixed = lambda name: {"op": "fixed", "id": name}
    ind = lambda name: {"op": "individual", "id": name}
    state = lambda name: {"op": "state", "id": name}
    mul = lambda *args: {"op": "multiply", "args": list(args)}
    sub = lambda left, right: {"op": "subtract", "left": left, "right": right}
    add = lambda *args: {"op": "add", "args": list(args)}
    effects = {"kel": "ETA_KEL", "r0": "ETA_R0"}

    def individual(name):
        typical = fixed(name.upper())
        expression = (mul(typical, {"op": "exp", "arg": {"op": "random_effect", "id": effects[name]}})
                      if name in effects else typical)
        return {"id": name, "unit": {"symbol": "1"}, "expression": expression}

    def parameter(name, value, role="structural"):
        return {"id": name, "value": value, "unit": {"symbol": "1"},
                "domain": "nonnegative" if role == "residual" else "positive", "role": role}

    binding = mul(ind("kon"), state("Ligand"), state("Receptor"))
    release = mul(ind("koff"), state("Complex"))
    values = {name: value * (scale or {}).get(name, 1.0)
              for name, value in true_values(speed).items()}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "stiff-binding",
            "parameters": [parameter(name, value) for name, value in values.items()]
            + [parameter("SIG_PROP", RESIDUAL, "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KEL", "ETA_R0"],
                                "covariance": [[OMEGA, 0.0], [0.0, OMEGA]]}],
            "individual_parameters": [individual(name.lower()) for name in TRUTH],
            "components": [{
                "kind": "generic_ode", "id": "PK",
                "compartments": ["Ligand", "Receptor", "Complex"],
                "derivatives": [
                    add(sub(release, binding),
                        {"op": "negate", "arg": mul(ind("kel"), state("Ligand"))}),
                    add(sub(release, binding),
                        mul(ind("kdeg"), sub(ind("r0"), state("Receptor")))),
                    sub(binding, mul(add(ind("koff"), ind("kint")), state("Complex")))],
                "dosing": {"mode": "direct", "dose_compartment": "Ligand"},
                "initial_state": {"Receptor": {"source": "individual", "id": "r0"}}}],
            "endpoints": [{"id": "LIGAND", "component": "PK",
                           "prediction": {"compartment": {"id": "Ligand"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIG_PROP"}}]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}}


def design(speed=1, doses=DOSES):
    """The sampling times: one per twelfth of the log range, jittered inside it."""
    import random
    rng = random.Random(DESIGN_SEED)
    first = FIRST / speed
    records, subject = [], 0
    for dose in doses:
        for _ in range(PER_DOSE):
            name = f"s{subject:02d}"
            subject += 1
            records.append({"subject": name, "time": 0.0, "order": None, "source_row": 0,
                            "kind": "dose", "administration": "iv", "amount": dose})
            for k in range(SAMPLES):
                at = first * (LAST / first) ** ((k + rng.random()) / SAMPLES)
                records.append({"subject": name, "time": at, "order": None, "source_row": k + 1,
                                "endpoint": "LIGAND", "kind": "observation", "value": 1.0})
    return {"schema_version": "mantra.events/v1alpha5", "records": records}


def mantra(*arguments, check=True):
    done = subprocess.run([str(BIN), *map(str, arguments)], capture_output=True, text=True)
    if check and done.returncode:
        raise SystemExit(f"mantra {' '.join(map(str, arguments[:1]))} failed: {done.stderr.strip()}")
    return done


def observed(model, document, seed, tag):
    """`document` with one simulated data set of `model` in place of its placeholder values."""
    planned, simulated = SCRATCH / f"{tag}.planned.events.json", SCRATCH / f"{tag}.simulated.json"
    planned.write_bytes(json.dumps(document).encode())
    mantra("simulate", model, planned, "--with-variability", "--seed", seed, "--output", simulated)
    drawn = {(row["subject"], row["source_row"]): row["simulated_observation"]
             for row in json.loads(simulated.read_text())["records"]}
    for record in document["records"]:
        if record["kind"] == "observation":
            record["value"] = drawn[(record["subject"], record["source_row"])]
            if not record["value"] > 0.0:
                raise SystemExit("a simulated observation is not positive")
    return document


def write_fixtures():
    write = lambda path, document: path.write_bytes((json.dumps(document, indent=2) + "\n").encode())
    for speed in SPEEDS:
        write(fixture(speed, "model.json"), package(speed))
        write(fixture(speed, "start.model.json"), package(speed, START))
        write(fixture(speed, "events.json"),
              observed(fixture(speed, "model.json"), design(speed), SIMULATION_SEED, f"rung_{speed}"))


def described(events):
    records = json.loads(events.read_text())["records"]
    subjects = sorted({record["subject"] for record in records})
    times = [record["time"] for record in records if record["kind"] == "observation"]
    return {
        "events": str(events.relative_to(ROOT)),
        "subjects": len(subjects),
        "observations": len(times),
        "dose_levels": sorted({record["amount"] for record in records if record["kind"] == "dose"}),
        "samples_per_subject": len(times) // len(subjects),
        "first_sample": min(times),
        "last_sample": max(times),
    }


def screened(model, events, tag):
    request = SCRATCH / "eta_zero.request.json"
    request.write_bytes(json.dumps({"schema_version": "mantra.identifiability-request/v1alpha2",
                                   "mode": "pre_fit_design",
                                   "operator": {"kind": "eta_zero_expected_fim"}}).encode())
    out = SCRATCH / f"{tag}.identifiability.json"
    mantra("identifiability", model, events, "--request", request, "--output", out)
    report = json.loads(out.read_text())
    spectrum = report["points"][0]["spectrum"]
    return {
        "operator": report["operator"]["kind"],
        "parameters": report["operator"]["parameters"],
        "state": report["state"],
        "thresholds": report["thresholds"],
        "weak_cutoff": spectrum["thresholds"]["weak_cutoff"],
        "condition_number": spectrum["resolved_condition_number"],
        "weak_dimension": spectrum["weak_dimension"],
        "null_dimension": spectrum["null_dimension"],
        "directions": [{"eigenvalue": direction["eigenvalue"], "class": direction["class"],
                        "loadings": {entry["parameter"]: entry["loading"]
                                     for entry in direction["loadings"]}}
                       for direction in spectrum["directions"]],
    }


def shown(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(FIX) else path.name


def fitted(label, model, events, tag, *flags):
    out = SCRATCH / f"{tag}.fit.json"
    out.unlink(missing_ok=True)
    began = time.time()
    done = mantra("fit", model, events, "--output", out, *flags, check=False)
    row = {"fit": label, "started_from": shown(model),
           "flags": [shown(flag) if isinstance(flag, Path) else flag for flag in flags],
           "wall_seconds": round(time.time() - began)}
    if done.returncode:
        return {**row, "finished": False, "error": done.stderr.strip().split(" (hint:")[0]}
    report = json.loads(out.read_text())
    model_out = report["model"].get("scientific_model", report["model"])
    row.update({
        "finished": True,
        "converged": report["converged"],
        "iterations": len(report["iterations"]),
        "accepted_steps": sum(1 for it in report["iterations"] if it["step"] > 0.0),
        # Issue #270: candidates the trust region would have accepted, at which the derivative
        # pass failed. Before the fix the first of them ended the fit.
        "derivative_rejections": sum(1 for it in report["iterations"]
                                     if it.get("rejection_reason") == "candidate-derivative-error"),
        "objective": report["objective"],
        "gradient_norm": report["iterations"][-1]["gradient_norm"],
        "estimates": {p["id"]: p["value"] for p in model_out["parameters"]},
        "omega": model_out["random_effects"][0]["covariance"],
        "covariance_at_boundary": [line for line in report["boundary_diagnostics"]
                                   if "Omega is near-singular" in line
                                   or "near-boundary IIV correlation" in line],
        # The log-determinant of each subject's conditional Hessian at its mode: the Laplace
        # term. One far below the others is a subject the approximation is failing for.
        "conditional_hessian_log_determinant": (lambda values: {
            "smallest": values[0][0], "subject": values[0][1],
            "median": values[len(values) // 2][0]})(sorted(
                (subject["hessian_log_determinant"], subject["subject"])
                for subject in report["population_evaluation"]["subjects"])),
        # Issue #271: what the fit's own audit names, at its default threshold. Absent when
        # every subject was audited and none was flagged.
        "conditional_hessian_audit": (lambda audit: audit and {
            "flag_below": audit["flag_below"],
            "flagged": [{"block": block["block"], "finding": block["finding"],
                         "eigenvalue": block["smallest_prior_whitened_eigenvalue"],
                         "variance_ratio_to_prior": block.get("variance_ratio_to_prior")}
                        for block in audit["flagged"]],
            "not_audited": len(audit["not_audited"]),
        })(report.get("conditional_hessian_audit")),
    })
    uncertainty = report.get("uncertainty")
    if isinstance(uncertainty, dict) and uncertainty.get("parameter_summaries"):
        row["standard_errors"] = {
            summary["descriptor"]["parameter"]: summary["natural"]["standard_deviation"]
            for summary in uncertainty["parameter_summaries"]
            if summary["descriptor"]["parameter"] in row["estimates"]}
        # The report is unqualified when the fit carries any diagnostic; which one is kept.
        row["uncertainty_status"] = uncertainty["status"]
        row["uncertainty_unqualified_for"] = (
            uncertainty["qualification"]["fit"]["boundary_diagnostics"]
            + uncertainty["qualification"]["fit"]["failures"])
    return row


def data_set_screen():
    """Four more data sets of each design at each speed, fitted at the defaults from the truth."""
    designs = [("the first four dose levels, 24 subjects (commit 82eae107)", EARLIER_DOSES),
               ("six dose levels, 36 subjects (current)", DOSES)]
    rows = []
    for name, doses in designs:
        for speed in SPEEDS:
            model = fixture(speed, "model.json")
            fits = []
            for seed in SCREEN_SEEDS:
                tag = f"screen_{len(doses)}_{speed}_{seed}"
                events = SCRATCH / f"{tag}.events.json"
                events.write_bytes(json.dumps(observed(model, design(speed, doses), seed, tag)).encode())
                fit = fitted(f"seed {seed}", model, events, tag, "--no-uncertainty")
                fit.pop("estimates", None)
                # A data set of the current design whose Laplace fit does not converge is fitted
                # again by adaptive Gauss-Hermite quadrature, to tell the objective's
                # approximation from the model and the solver.
                if doses is DOSES and fit["finished"] and not fit["converged"]:
                    again = fitted(f"seed {seed}, {QUADRATURE_NODES} quadrature nodes", model,
                                   events, f"{tag}_quadrature", "--no-uncertainty",
                                   "--agq-nodes", str(QUADRATURE_NODES))
                    again.pop("estimates", None)
                    fit["by_quadrature"] = {"nodes_per_dimension": QUADRATURE_NODES, **again}
                fits.append({"seed": seed, **fit})
            rows.append({"design": name, "dose_levels": doses, "subjects": len(doses) * PER_DOSE,
                         "speed": speed, "fits": fits})
    return {"seeds": SCREEN_SEEDS, "rows": rows}


def timed_fit(model, events, tag, *flags):
    """A fit from `model` without the uncertainty stage: wall time, result and solver telemetry."""
    out, telemetry = SCRATCH / f"{tag}.fit.json", SCRATCH / f"{tag}.telemetry.json"
    began = time.time()
    mantra("--solver-telemetry", telemetry, *flags, "fit", model, events, "--no-uncertainty",
           "--output", out)
    wall = time.time() - began
    report, counts = json.loads(out.read_text()), json.loads(telemetry.read_text())

    def result(node):
        """The fit report without its evaluation counters, which a fallback does not change."""
        if isinstance(node, dict):
            return {key: result(value) for key, value in node.items() if key != "evaluations"}
        return [result(value) for value in node] if isinstance(node, list) else node

    return {"wall_seconds": round(wall, 2), "converged": report["converged"],
            "iterations": len(report["iterations"]), "objective": report["objective"],
            "explicit_attempts": counts["auto_explicit_attempts"],
            "explicit_fallbacks": counts["auto_explicit_fallbacks"],
            "explicit_given_up_on_pace": counts["auto_explicit_given_up_on_pace"],
            "explicit_steps_discarded": counts["auto_explicit_steps_discarded"]}, result(report)


def second_order_default():
    """Each rung fitted from its true values with second order at its default and at `bdf`."""
    rows = []
    for speed in SPEEDS:
        model, events = fixture(speed, "model.json"), fixture(speed, "events.json")
        default, default_result = timed_fit(model, events, f"second_default_{speed}")
        implicit, implicit_result = timed_fit(model, events, f"second_bdf_{speed}",
                                             "--generic-ode-solver-second-order", "bdf")
        rows.append({"speed": speed, "default": default, "bdf": implicit,
                     "same_result": default_result == implicit_result})
    return {"step_budget": 5000, "rows": rows}


def values_of(model):
    return {p["id"]: p["value"] for p in json.loads(model.read_text())["scientific_model"]["parameters"]}


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if not BIN.exists():
        raise SystemExit("build the release binary first: cargo build --release -p mantra-cli")
    if "--write-fixtures" in sys.argv:
        write_fixtures()
    hold = SCRATCH / "hold_koff.json"
    hold.write_bytes(json.dumps({"schema_version": "mantra.held-parameter-request/v1alpha1",
                                "held": [{"kind": "parameter", "id": "KOFF"}]}).encode())
    model = fixture(1, "model.json")
    rungs = []
    for speed in SPEEDS:
        truth, start, events = (fixture(speed, kind)
                                for kind in ("model.json", "start.model.json", "events.json"))
        rungs.append({
            "design": f"six dose levels, sampled from {FIRST / speed:.3g}", "status": "current",
            "speed": speed, "model": shown(truth), "truth": values_of(truth),
            "start": values_of(start), **described(events),
            "identifiability": screened(truth, events, f"rung_{speed}"),
            "fits": [
                fitted("defaults, from the true values", truth, events, f"rung_{speed}_truth"),
                fitted("defaults, from 20% to 50% away", start, events, f"rung_{speed}_start",
                       "--max-iterations", str(FAR_START_ITERATIONS)),
            ]})
    report = {
        "issue": 270,
        "head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip(),
        "omega_truth": OMEGA,
        "designs": [
            {"design": "one dose level, sampled from 0.1", "status": "withdrawn", "speed": 1,
             "model": shown(model), "truth": values_of(model), **described(ONE_DOSE),
             "identifiability": screened(model, ONE_DOSE, "one_dose"),
             "fits": [
                 fitted("defaults, from the true values", model, ONE_DOSE, "one_dose"),
                 fitted("one iteration of the same", model, ONE_DOSE, "one_dose_first_step",
                        "--max-iterations", "1", "--no-uncertainty"),
                 fitted("KOFF held at its true value", model, ONE_DOSE, "one_dose_held",
                        "--held-request", hold, "--no-uncertainty"),
             ]},
            *rungs,
        ],
        "second_order_default": second_order_default(),
        "data_set_screen": data_set_screen(),
    }
    out = REP / "stiff_fixture.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    for entry in report["designs"]:
        screen = entry["identifiability"]
        print(f"{entry['design']} ({entry['speed']}x): {screen['state']}, "
              f"condition number {screen['condition_number']:.3g}")
        for fit in entry["fits"]:
            print(f"  {fit['fit']}: "
                  + (f"converged={fit['converged']} after {fit['iterations']} iterations, "
                     f"{fit['derivative_rejections']} rejected for a failed derivative pass"
                     if fit["finished"] else fit["error"]))
    for row in report["second_order_default"]["rows"]:
        default = row["default"]
        print(f"second order at {row['speed']}x: default {default['wall_seconds']} s, bdf "
              f"{row['bdf']['wall_seconds']} s, {default['explicit_fallbacks']} of "
              f"{default['explicit_attempts']} explicit attempts fell back")
    for row in report["data_set_screen"]["rows"]:
        passed = sum(1 for fit in row["fits"] if fit["finished"] and fit["converged"]
                     and not fit["covariance_at_boundary"])
        print(f"data sets, {row['design']} at {row['speed']}x: {passed} of {len(row['fits'])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
