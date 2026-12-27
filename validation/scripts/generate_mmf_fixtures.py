#!/usr/bin/env python3
"""The declared inputs of the Model Master File example (issue #328): a synthetic oral drug whose data
are drawn from a known model, the models and data the request pins, and the request, plan and
assessment themselves. Rerun it only to change the example: the plan is dated, and a run made before
that day is reported as made before the plan.

    generate_mmf_fixtures.py ROOT [--binary PATH]
"""
import argparse
import copy
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

LAYER = "validation/mmf"
SOURCE = "examples/models/one-compartment-oral"
DECLARED_ON = "2026-12-27"
START = {"CL": 3.0, "V": 25.0, "Ka": 0.8}
HOLDER = {"name": "Example Holder", "role": "fictional"}
REVIEWER = {"name": "Example Reviewer", "role": "fictional"}


def dump(path, value):
    data = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def started(model, values):
    model = copy.deepcopy(model)
    for parameter in model["scientific_model"]["parameters"]:
        parameter["value"] = values.get(parameter["id"], parameter["value"])
    return model


def without_absorption_effect(model):
    model = copy.deepcopy(model)
    science = model["scientific_model"]
    science["id"] += "-fixed-absorption"
    block = science["random_effects"][0]
    block["effects"] = block["effects"][:2]
    block["covariance"] = [row[:2] for row in block["covariance"][:2]]
    for parameter in science["individual_parameters"]:
        if parameter["id"] == "Ka_i":
            parameter["expression"] = {"op": "fixed", "id": "Ka"}
    return model


def redrawn(binary, truth, events, seed, lloq):
    """The study's design with another draw of its records, those below the limit censored."""
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "simulation.json"
        subprocess.run([binary, "simulate", truth, events, "--seed", str(seed), "--replicates", "1",
                        "--output", out], check=True, capture_output=True)
        records = json.loads(out.read_text())["records"]
    values = {(r["subject"], r["source_row"]): r["simulated_observation"] for r in records}
    document = json.loads(Path(events).read_text())
    for record in document["records"]:
        value = values.get((record["subject"], record["source_row"]))
        if value is None:
            continue
        for key in ("value", "lloq"):
            record.pop(key, None)
        if value < lloq:
            record.update(kind="censored_observation", lloq=lloq)
        else:
            record.update(kind="observation", value=round(value, 6))
    return document


def criterion(name, kind, evidence, statement, rationale, rule, accepts=()):
    out = {"id": name, "class": kind, "context": "adult-single-dose", "statement": statement,
           "rationale": rationale, "evidence": evidence, "rule": rule}
    if accepts:
        out["accepts"] = [{"finding": f, "rationale": why} for f, why in accepts]
    return out


def bounds(quantity, lower=None, upper=None, least=None, **which):
    rule = {"kind": "range", "measure": {"quantity": quantity, **which}}
    for key, value in (("lower", lower), ("upper", upper), ("minimum_denominator", least)):
        if value is not None:
            rule[key] = value
    return rule


def state(name):
    return {"kind": "state", "state": name}


def request(hashes, data, engine):
    return {
        "schema_version": "mantra.mmf-request/v1alpha1",
        "request_id": "synthetic-oral-exposure",
        "title": "Exposure of a synthetic oral drug after one dose",
        "profile": "population_pk_nlme",
        "mmf_type": "product_model",
        "holder": HOLDER,
        "question": "What exposure does one oral dose of the synthetic drug give in adults?",
        "intended_decision": "Choose the dose of a further synthetic study. No person is dosed.",
        "scientific_rationale": "One compartment with first-order absorption and elimination describes the concentrations; between-subject variability enters clearance, volume and absorption.",
        "context_of_use": {
            "id": "adult-single-dose",
            "statement": "Predict concentrations in adults after one oral dose of tablet A.",
            "scope": {
                "population": "adults",
                "product": "synthetic drug, tablet A",
                "formulations": ["immediate-release tablet"],
                "routes": ["extravascular"],
                "dose_amount": {"lower": 50.0, "upper": 150.0, "unit": "mg"},
                "endpoints": ["DV"]},
            "assumptions": ["Clearance does not change with dose between 50 and 150 mg.",
                            "One dose tells nothing of accumulation."]},
        "model_influence": {"level": "medium", "rationale": "The model interpolates between a small number of doses that a study could also test."},
        "decision_consequence": {"level": "low", "rationale": "A wrong choice wastes a synthetic study."},
        "limitations": ["Every subject received 100 mg, so the rest of the dose range rests on linearity.",
                        "No covariate was recorded."],
        "exclusions": ["Children, other formulations, and repeated doses."],
        "subject": {
            "models": [{"id": "final", "role": "assessed", "semantic_hash": hashes["final"]},
                       {"id": "fixed-absorption", "role": "sensitivity_alternative", "semantic_hash": hashes["fixed-absorption"]},
                       {"id": "truth", "role": "simulation_truth", "semantic_hash": hashes["truth"]}],
            "data": [{"id": "study", "role": "development", "sha256": data["study"],
                      "source": "Drawn from `truth` (seed 2361001): 24 subjects, 100 mg, seven samples."},
                     {"id": "redrawn", "role": "simulated", "sha256": data["redrawn"],
                      "source": "The study's design drawn again from `truth` (seed 328)."}],
            "objective": "LaplaceContinuous",
            "engine_version": engine}}


def plan(request_sha256):
    fit = "mantra fit final.model.json study.events.json --threads 1 --bundle runs/fit"
    return {
        "schema_version": "mantra.mmf-evidence-plan/v1alpha1",
        "plan_id": "synthetic-oral-exposure-plan",
        "version": 1,
        "declared_on": DECLARED_ON,
        "declared_by": HOLDER,
        "request_sha256": request_sha256,
        "evidence": [
            {"id": "engine", "class": "software_verification",
             "method": "Compare the engine's predictions for one typical subject with the closed form of the one-compartment oral model, evaluated outside MANTRA.",
             "command": "python3 validation/scripts/mmf_example.py . --only oracle"},
            {"id": "fit", "class": "model_estimation", "method": "Fit the model to the study from displaced starting values.",
             "command": fit},
            {"id": "recovery", "class": "parameter_recovery", "method": "Fit the same model to data drawn again from the truth.",
             "command": "mantra fit final.model.json redrawn.events.json --threads 1 --bundle runs/recovery"},
            {"id": "simulation", "class": "predictive_validation", "method": "Simulate 200 replicates of the study from the fit.",
             "command": "mantra simulate final.model.json study.events.json --fit runs/fit --replicates 200 --seed 328 --threads 1 --bundle runs/simulation",
             "reads": ["fit"]},
            {"id": "vpc", "class": "predictive_validation", "method": "A visual predictive check: 5th, 50th and 95th percentiles at each sampling time against their 90% simulation intervals.",
             "command": "mantra vpc final.model.json study.events.json --fit runs/fit --simulation runs/simulation --request vpc-request.json --output runs/vpc.json",
             "reads": ["fit", "simulation"]},
            {"id": "sensitivity", "class": "sensitivity_uncertainty", "method": "Fit the model without between-subject variability in absorption, on a budget of two iterations.",
             "command": "mantra fit fixed_absorption.model.json study.events.json --max-iterations 2 --threads 1 --bundle runs/sensitivity"},
            {"id": "external", "class": "external_validation", "method": "Check the fitted model on a second study."},
            {"id": "literature", "class": "applicability", "method": "Compare clearance with a published value."}],
        "criteria": [
            criterion("closed-form", "software_verification", "engine", "Predictions agree with the closed form.",
                      "An engine that solves the model wrongly makes every other result wrong.",
                      bounds("reported_value", upper=1e-9, least=7, pointer="/max_relative_error", denominator="/records")),
            criterion("fit-converged", "model_estimation", "fit", "The fit converged.",
                      "Estimates of an unfinished search are not the model's.", state("converged")),
            criterion("fit-modes", "model_estimation", "fit", "Every subject's mode search finished.",
                      "The Laplace approximation is taken at the mode.", state("all_mode_searches_converged")),
            criterion("fit-curvature", "model_estimation", "fit", "The conditional-Hessian audit names no subject.",
                      "A nearly singular block makes the approximation unreliable.", state("conditional_hessian_audit_clear")),
            criterion("clearance-precision", "model_estimation", "fit", "Clearance has a relative standard error of at most 15%.",
                      "Exposure is dose over clearance.", bounds("parameter_rse_percent", upper=15.0, parameter="CL")),
            criterion("absorption-shrinkage", "model_estimation", "fit", "Shrinkage of the absorption effect is at most 5%.",
                      "Individual absorption estimates are to be read. The limit is strict on purpose: this example has a criterion that fails.",
                      bounds("eta_shrinkage_percent", upper=5.0, effect="ETA_KA")),
            criterion("plausible-estimates", "model_estimation", "fit", "The estimates are plausible for the drug.",
                      "No single number decides it.",
                      {"kind": "human_judgement", "rule": "Clearance, volume and absorption lie where the drug's class puts them."}),
            criterion("clearance-recovery", "parameter_recovery", "recovery", "Clearance is recovered within 20% of the truth, 4 L/h.",
                      "The design and the estimator must be able to find a known answer.",
                      bounds("parameter_estimate", lower=3.2, upper=4.8, parameter="CL")),
            criterion("simulation-complete", "predictive_validation", "simulation", "No simulation task failed.",
                      "A failed replicate is not a missing one.", bounds("failed_simulation_fraction", upper=0.0, least=4800)),
            criterion("vpc-coverage", "predictive_validation", "vpc", "At most 20% of the observed percentiles fall outside their intervals.",
                      "About 10% are expected outside a 90% interval; with 21 dependent percentiles the count varies.",
                      bounds("vpc_quantiles_outside_interval", upper=0.2, least=15),
                      [("provenance_not_recorded", "A VPC summary records no engine version or time; the fit and the simulation it names do."),
                       ("undefined_check_cells", "At the late times the lowest percentile can fall below the limit of quantification, in the data or in a replicate.")]),
            criterion("clearance-sensitivity", "sensitivity_uncertainty", "sensitivity", "Without variability in absorption, clearance stays between 3 and 5 L/h.",
                      "The answer should not rest on one random effect.",
                      bounds("parameter_estimate", lower=3.0, upper=5.0, parameter="CL")),
            criterion("external-prediction", "external_validation", "external", "The model predicts a second study.",
                      "Development data cannot show it.",
                      {"kind": "human_judgement", "rule": "The predictive check of the second study shows no trend."}),
            criterion("literature-clearance", "applicability", "literature", "Clearance agrees with a published value.",
                      "A second source would support use outside the study.",
                      {"kind": "human_judgement", "rule": "The published value lies within the fit's uncertainty."})]}


def assessment(plan_sha256):
    def bundle(name):
        return {"evidence": name, "source": {"kind": "run_bundle", "path": f"runs/{name}"}}

    def report(name):
        return {"evidence": name, "source": {"kind": "document", "path": f"runs/{name}.json"}}

    context = {"population": "adults", "product": "synthetic drug, tablet A",
               "formulations": ["immediate-release tablet"], "routes": ["extravascular"],
               "dose_amount": {"lower": 75.0, "upper": 75.0, "unit": "mg"}, "endpoints": ["DV"]}
    return {
        "schema_version": "mantra.mmf-assessment/v1alpha1",
        "assessment_id": "synthetic-oral-exposure-1",
        "assessed_on": DECLARED_ON,
        "plan_sha256": plan_sha256,
        "evidence": [report("engine"), bundle("fit"), bundle("recovery"), bundle("simulation"), report("vpc"),
                     bundle("sensitivity"),
                     {"evidence": "literature", "source": {
                         "kind": "reference", "citation": "A published clearance the holder has not supplied (fictional)",
                         "supplied_by": HOLDER}}],
        "supporting_files": [
            {"id": "truth-model", "path": "truth.model.json", "role": "source_data", "description": "The model the data were drawn from."},
            {"id": "data-dictionary", "path": "data-dictionary.json", "role": "data_dictionary", "description": "The fields of the event documents."},
            {"id": "vpc-request", "path": "vpc-request.json", "role": "script", "description": "The predictive check's own request."}],
        "assertions": [
            {"id": "estimates-read", "by": REVIEWER, "date": DECLARED_ON, "criterion": "plausible-estimates", "verdict": "met",
             "text": "The estimates are close to the values the data were drawn from."}],
        "candidate_uses": [
            {"id": "adult-75-mg", "statement": "The same tablet at 75 mg.", "scope": context},
            {"id": "child-infusion", "statement": "An infusion in children.", "scope": {
                **context, "population": "children", "product": "synthetic drug, solution B",
                "formulations": ["solution"], "routes": ["iv"],
                "dose_amount": {"lower": 5.0, "upper": 20.0, "unit": "mg"}}}],
        "withheld": [{"item": {"kind": "evidence", "id": "simulation"},
                      "reason": "11 MB of simulated records, left out of the repository. The planned command makes them again."}]}


DICTIONARY = {
    "subject": "Subject identifier.",
    "time": "Hours since the dose.",
    "kind": "`dose`, `observation`, or `censored_observation` for a record below the limit of quantification.",
    "amount": "Dose in mg.",
    "value": "Plasma concentration in mg/L.",
    "lloq": "Limit of quantification in mg/L, for a censored record.",
    "source_row": "Row of the source data.",
    "order": "Order of events at one time.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path)
    options = parser.parse_args()
    root = options.root.resolve()
    binary = str((options.binary or root / "target/release/mantra").resolve())
    out = root / LAYER / "fixtures"
    out.mkdir(parents=True, exist_ok=True)
    truth = json.loads((root / SOURCE / "model.json").read_text())
    study = json.loads((root / SOURCE / "events.json").read_text())
    dump(out / "truth.model.json", truth)
    dump(out / "final.model.json", started(truth, START))
    dump(out / "fixed_absorption.model.json", without_absorption_effect(started(truth, START)))
    data = {"study": dump(out / "study.events.json", study)}
    data["redrawn"] = dump(out / "redrawn.events.json", redrawn(
        binary, str(out / "truth.model.json"), str(out / "study.events.json"), 328, 0.1))
    dump(out / "vpc-request.json", json.loads((root / SOURCE / "vpc-request.json").read_text()))
    dump(out / "data-dictionary.json", DICTIONARY)

    def semantic_hash(name):
        done = subprocess.run([binary, "inspect-model", str(out / f"{name}.model.json")], check=True, capture_output=True, text=True)
        return json.loads(done.stdout)["semantic_hash"]

    hashes = {"final": semantic_hash("final"), "truth": semantic_hash("truth"),
              "fixed-absorption": semantic_hash("fixed_absorption")}
    engine = subprocess.run([binary, "--version"], check=True, capture_output=True, text=True).stdout.split()[1]
    pinned = dump(out / "request.json", request(hashes, data, engine))
    pinned = dump(out / "evidence-plan.json", plan(pinned))
    dump(out / "assessment.json", assessment(pinned))


if __name__ == "__main__":
    main()
