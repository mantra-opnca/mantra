#!/usr/bin/env python3
"""Issue #17 stage 5 / issue #270: the stiff `generic_ode` fixture, and the design it replaced.

`python3 validation/scripts/execution_stiff_fixture.py .` runs the release `mantra` binary on the
committed fixtures under validation/execution/fixtures/ and writes
validation/execution/reports/stiff_fixture.json (rendered by execution_evidence.py):

  - `mantra identifiability` (individual expected information at eta zero, log chart) of both
    designs of one target-mediated disposition model at one set of true values;
  - `mantra fit` at its defaults on each: the withdrawn design from the true values (the fit of
    issue #270), once more for a single iteration to see where its first step goes, and with `KOFF`
    held; the current design from the true values and from a start 20% to 50% away.

A fit that stops is a row of the report, with its error, not a failure of this script.

The two designs:

  stiff_binding.events.json           four dose levels around the receptor's capacity, six subjects
                                      each, twelve samples from the binding phase to the terminal
                                      phase (0.002 to 56), free ligand observed.
  stiff_binding_one_dose.events.json  the design the stage-5 gate was first measured on, as the
                                      example of commit 68debd2e built it, value for value: one dose
                                      level, sixteen subjects, eight samples from 0.1 to 72. It
                                      samples after binding has equilibrated and is kept as the
                                      negative control of the screen.

`--write-fixtures` rebuilds the model packages and simulates the current design's observations
(`mantra simulate --with-variability --seed`); the withdrawn design's file is never rewritten.
Without it the committed fixtures are read as they are. About two minutes; on demand
(`just execution-stiff-fixture`), not part of `just validation`.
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
DOSES, PER_DOSE, SAMPLES, FIRST, LAST = [10.0, 30.0, 100.0, 300.0], 6, 12, 0.002, 56.0
DESIGN_SEED, SIMULATION_SEED = 7, 20261008

MODEL = FIX / "stiff_binding.model.json"
START_MODEL = FIX / "stiff_binding_start.model.json"
EVENTS = FIX / "stiff_binding.events.json"
ONE_DOSE = FIX / "stiff_binding_one_dose.events.json"


def package(scale=None):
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
    values = {name: value * (scale or {}).get(name, 1.0) for name, value in TRUTH.items()}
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


def design():
    """The sampling times: one per twelfth of the log range, jittered inside it."""
    import random
    rng = random.Random(DESIGN_SEED)
    records, subject = [], 0
    for dose in DOSES:
        for _ in range(PER_DOSE):
            name = f"s{subject:02d}"
            subject += 1
            records.append({"subject": name, "time": 0.0, "order": None, "source_row": 0,
                            "kind": "dose", "administration": "iv", "amount": dose})
            for k in range(SAMPLES):
                at = FIRST * (LAST / FIRST) ** ((k + rng.random()) / SAMPLES)
                records.append({"subject": name, "time": at, "order": None, "source_row": k + 1,
                                "endpoint": "LIGAND", "kind": "observation", "value": 1.0})
    return {"schema_version": "mantra.events/v1alpha5", "records": records}


def mantra(*arguments, check=True):
    done = subprocess.run([str(BIN), *map(str, arguments)], capture_output=True, text=True)
    if check and done.returncode:
        raise SystemExit(f"mantra {' '.join(map(str, arguments[:1]))} failed: {done.stderr.strip()}")
    return done


def write_fixtures():
    write = lambda path, document: path.write_text(json.dumps(document, indent=2) + "\n")
    write(MODEL, package())
    write(START_MODEL, package(START))
    planned = SCRATCH / "planned.events.json"
    planned.write_text(json.dumps(design()))
    simulated = SCRATCH / "simulated.json"
    mantra("simulate", MODEL, planned, "--with-variability", "--seed", SIMULATION_SEED,
           "--output", simulated)
    drawn = {(row["subject"], row["source_row"]): row["simulated_observation"]
             for row in json.loads(simulated.read_text())["records"]}
    document = design()
    for record in document["records"]:
        if record["kind"] == "observation":
            record["value"] = drawn[(record["subject"], record["source_row"])]
            if not record["value"] > 0.0:
                raise SystemExit("a simulated observation is not positive")
    write(EVENTS, document)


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


def screened(events, tag):
    request = SCRATCH / "eta_zero.request.json"
    request.write_text(json.dumps({"schema_version": "mantra.identifiability-request/v1alpha1",
                                   "mode": "pre_fit_design",
                                   "operator": {"kind": "eta_zero_expected_fim"}}))
    out = SCRATCH / f"{tag}.identifiability.json"
    mantra("identifiability", MODEL, events, "--request", request, "--output", out)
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


def fitted(label, model, events, tag, *flags):
    out = SCRATCH / f"{tag}.fit.json"
    out.unlink(missing_ok=True)
    began = time.time()
    done = mantra("fit", model, events, "--output", out, *flags, check=False)
    row = {"fit": label, "started_from": str(model.relative_to(ROOT)),
           "flags": [str(flag.relative_to(ROOT)) if isinstance(flag, Path) else flag for flag in flags],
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
        "objective": report["objective"],
        "gradient_norm": report["iterations"][-1]["gradient_norm"],
        "estimates": {p["id"]: p["value"] for p in model_out["parameters"]},
        "omega": model_out["random_effects"][0]["covariance"],
    })
    uncertainty = report.get("uncertainty")
    if isinstance(uncertainty, dict) and uncertainty.get("status") == "ok":
        row["standard_errors"] = {
            summary["descriptor"]["parameter"]: summary["natural"]["standard_deviation"]
            for summary in uncertainty["parameter_summaries"]
            if summary["descriptor"]["parameter"] in row["estimates"]}
    return row


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if not BIN.exists():
        raise SystemExit("build the release binary first: cargo build --release -p mantra-cli")
    if "--write-fixtures" in sys.argv:
        write_fixtures()
    hold = SCRATCH / "hold_koff.json"
    hold.write_text(json.dumps({"schema_version": "mantra.held-parameter-request/v1alpha1",
                                "held": [{"kind": "parameter", "id": "KOFF"}]}))
    truth = {p["id"]: p["value"] for p in json.loads(MODEL.read_text())["scientific_model"]["parameters"]}
    start = {p["id"]: p["value"]
             for p in json.loads(START_MODEL.read_text())["scientific_model"]["parameters"]}
    report = {
        "issue": 270,
        "head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip(),
        "model": str(MODEL.relative_to(ROOT)),
        "truth": truth,
        "start": start,
        "omega_truth": OMEGA,
        "designs": [
            {"design": "one dose level, sampled from 0.1", "status": "withdrawn",
             **described(ONE_DOSE), "identifiability": screened(ONE_DOSE, "one_dose"),
             "fits": [
                 fitted("defaults, from the true values", MODEL, ONE_DOSE, "one_dose"),
                 fitted("one iteration of the same", MODEL, ONE_DOSE, "one_dose_first_step",
                        "--max-iterations", "1", "--no-uncertainty"),
                 fitted("KOFF held at its true value", MODEL, ONE_DOSE, "one_dose_held",
                        "--held-request", hold, "--no-uncertainty"),
             ]},
            {"design": "four dose levels, sampled from 0.002", "status": "current",
             **described(EVENTS), "identifiability": screened(EVENTS, "current"),
             "fits": [
                 fitted("defaults, from the true values", MODEL, EVENTS, "current_truth"),
                 fitted("defaults, from 20% to 50% away", START_MODEL, EVENTS, "current_start"),
             ]},
        ],
    }
    out = REP / "stiff_fixture.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    for entry in report["designs"]:
        screen = entry["identifiability"]
        print(f"{entry['design']}: {screen['state']}, condition number {screen['condition_number']:.3g}")
        for fit in entry["fits"]:
            print(f"  {fit['fit']}: "
                  + (f"converged={fit['converged']} after {fit['iterations']} iterations"
                     if fit["finished"] else fit["error"]))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
