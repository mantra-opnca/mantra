#!/usr/bin/env python3
"""Issue #207 (research): aggregate contributions derived from an individual model.

Every reference here is numpy alone (`aggregate_integration_common`): the Emax regression and the
one-compartment oral model in closed form, tensor Gauss-Hermite rules of high order, individuals
drawn one by one. The parts:

- **accuracy**: each method's integrated moments against the reference, by budget, with the
  audit's own error estimate beside the true error;
- **hierarchy**: the nested objective of one study against a nested reference integral;
- **window**: a distributed observation window against the reference, and against the fixed
  nominal visit it would be mistaken for; the refusal of unspecified overlap;
- **threads**: one evaluation under 1, 2 and 8 threads, byte for byte;
- **estimation**: simulated trials fitted from individual records (`mantra fit`), from a mix of
  individual and arm-level studies, and from arm means alone (`mantra aggregate fit`), by the
  integrated moments and by the plug-in and second-order Taylor baselines.

Every failure stays in its row and its denominator. `--mode smoke` is the every-commit slice;
`--mode full --stage pilot` runs the development seeds, `--mode full --stage heldout` the frozen
protocol's held-out seeds and refuses a protocol whose digest does not match.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402
import aggregate_integration_common as c  # noqa: E402

SIMPLE_MODEL = c.ROOT / "validation/basic/fixtures/simple_initial.model.json"
STRUCTURAL = ["E0", "EMAX", "ED50", "THETA_WT"]
LOGGED = {"E0", "EMAX", "ED50"}


def aggregate(leaf, work, name, model, events, population, request, threads=None):
    """One `mantra aggregate` leaf: its report (or None), seconds, and failure words (or None)."""
    paths = {}
    for key, value in (("events", events), ("population", population), ("request", request)):
        paths[key] = work / f"{name}.{key}.json"
        c.write_json(paths[key], value)
    out = work / f"{name}.{leaf}.json"
    result, seconds = c.run(["aggregate", leaf, model, paths["events"], "--population",
                             paths["population"], "--request", paths["request"], "--output", out],
                            threads=threads)
    if result.returncode != 0:
        return None, seconds, c.last_words(result)
    return c.read_json(out), seconds, None


def arm_events(arms):
    """One study of arm-level records with placeholder means: for `moments`, which reads none."""
    rows = [{"study": "S0", "arm": f"S0A{a}", "dose": arm["dose"], "wt": 70.0, "y": 0.0,
             "id": f"S0A{a}I{i}"} for a, arm in enumerate(arms) for i in range(arm["n"])]
    return c.events(rows, set())


def accuracy(work, settings):
    out = []
    for cell in settings["accuracy"]["cells"]:
        truth = {**c.TRUTH, **cell.get("truth", {})}
        model = c.model_at(work / f"accuracy_{cell['name']}.model.json", truth)
        document, summaries = arm_events(cell["arms"])
        arms = []
        reference = {}
        for (subject, summary), arm in zip(summaries.items(), cell["arms"]):
            if "mixture" in arm:
                parts = arm["mixture"]
                law = {"kind": "mixture", "components": [
                    {"weight": p["weight"],
                     "law": {"kind": "multivariate_normal",
                             "covariates": [{"id": "WT", "scale": "log"}],
                             "mean": [p["wt_mean"]], "covariance": [[p["wt_sd"] ** 2]]}}
                    for p in parts]}
                moments = [c.reference_moments(truth, arm["dose"], p["wt_mean"], p["wt_sd"])
                           for p in parts]
                mean = sum(p["weight"] * m for p, (m, _) in zip(parts, moments))
                second = sum(p["weight"] * (v + m * m) for p, (m, v) in zip(parts, moments))
                reference[subject] = (mean, second - mean * mean)
            else:
                law = {"kind": "multivariate_normal", "covariates": [{"id": "WT", "scale": "log"}],
                       "mean": [arm["wt_mean"]], "covariance": [[arm["wt_sd"] ** 2]]}
                reference[subject] = c.reference_moments(truth, arm["dose"], arm["wt_mean"],
                                                         arm["wt_sd"])
            arms.append({"subject": subject, "law": law, "provenance": {"kind": "known"},
                         "sampling": "random_population"})
        population = {"schema_version": c.DESCRIPTION_SCHEMA, "arms": arms}
        for method in settings["accuracy"]["methods"]:
            kind = method["kind"]
            audit = ({"replicates": 0, "doubled_order": True} if kind == "gauss_hermite"
                     else {"replicates": settings["accuracy"]["scrambles"], "doubled_order": False}
                     if kind in ("rqmc", "control_variate") else None)
            label = kind + "".join(f"_{method[k]}" for k in ("order", "points") if k in method)
            report, seconds, failure = aggregate(
                "moments", work, f"accuracy_{cell['name']}_{label}", model, document, population,
                c.request(method, shared_order=5, audit=audit))
            row = {"cell": cell["name"], "method": label, "seconds": seconds, "failure": failure}
            if report is not None:
                mean_error, variance_error, claimed, particles = 0.0, 0.0, None, 0
                for arm in report["arms"]:
                    mean, variance = reference[arm["subject"]]
                    record = arm["records"][0]
                    mean_error = max(mean_error, abs(record["mean"] - mean) / abs(mean))
                    variance_error = max(variance_error,
                                         abs(record["individual_variance"] - variance) / variance)
                    particles = max(particles, arm["particles"])
                    if arm.get("mean_integration_error") is not None:
                        claimed = max(claimed or 0.0, arm["mean_integration_error"][0] / abs(mean))
                row.update(mean_error=mean_error, variance_error=variance_error,
                           audited_mean_error=claimed, particles=particles,
                           variance_ratio=report["arms"][0].get("variance_ratio"))
            out.append(row)
    return out


def hierarchy(work, settings):
    """One study of two arms: the nested objective against a nested reference integral."""
    truth = dict(c.TRUTH)
    model = c.model_at(work / "hierarchy.model.json", truth)
    arms = settings["hierarchy"]["arms"]
    document, summaries = arm_events(arms)
    for record in document["records"]:
        if record["kind"] == "aggregate_observation":
            record["value"] = next(a["mean"] for a, s in zip(arms, summaries)
                                   if s == record["subject"])
    population = c.description(summaries, law="true",
                               design={"studies": [{"wt_mean": arms[0]["wt_mean"],
                                                    "wt_sd": arms[0]["wt_sd"]}]})
    # The reference: trapezoid rules over the study's and each arm's effect, each arm's moments
    # by a tensor rule at every pair.
    grid = np.linspace(-7.0, 7.0, 141)
    weight = np.exp(-0.5 * grid ** 2) / np.sqrt(2.0 * np.pi) * (grid[1] - grid[0])
    nodes, gh = np.polynomial.hermite_e.hermegauss(24)
    gh = gh / gh.sum()
    u, a, b = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    w3 = gh[:, None, None] * gh[None, :, None] * gh[None, None, :]
    total = 0.0
    for x_study, w_study in zip(grid, weight):
        product = 1.0
        for arm in arms:
            shared = (np.sqrt(truth["var_study"]) * x_study
                      + np.sqrt(truth["var_arm"]) * grid)[:, None, None, None]
            m = c.effect(truth, arm["dose"], np.exp(arm["wt_mean"] + arm["wt_sd"] * u)[None],
                         (np.sqrt(truth["var_emax"]) * a)[None],
                         (np.sqrt(truth["var_ed50"]) * b)[None], shared)
            mean = (w3[None] * m).sum(axis=(1, 2, 3))
            variance = ((w3[None] * m * m).sum(axis=(1, 2, 3)) - mean ** 2
                        + truth["SIGMA"] ** 2) / arm["n"]
            density = np.exp(-0.5 * (arm["mean"] - mean) ** 2 / variance) / np.sqrt(
                2.0 * np.pi * variance)
            product *= float((weight * density).sum())
        total += w_study * product
    reference = -np.log(total)
    out = []
    for kind, order in settings["hierarchy"]["rules"]:
        request = c.request({"kind": "gauss_hermite", "order": 7, "node_budget": 400},
                            estimated_law="plug_in")
        request["shared_rule"] = {"kind": kind, "order": order}
        report, seconds, failure = aggregate("evaluate", work, f"hierarchy_{kind}_{order}", model,
                                             document, population, request)
        out.append({"rule": kind, "order": order, "seconds": seconds, "failure": failure,
                    "reference": reference,
                    "value": None if report is None else report["value"],
                    "error": None if report is None else abs(report["value"] - reference)})
    return out


def oral(dose, cl, v, ka, t):
    ke = cl / v
    return dose * ka / (v * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


def window(work, settings):
    """A distributed observation window on the one-compartment oral fixture."""
    package = c.read_json(SIMPLE_MODEL)
    science = package["scientific_model"]
    value = {p["id"]: p["value"] for p in science["parameters"]}
    omega = np.diag(science["random_effects"][0]["covariance"])
    times, weights = settings["window"]["times"], settings["window"]["weights"]
    nominal = settings["window"]["nominal"]
    nodes, gh = np.polynomial.hermite_e.hermegauss(40)
    gh = gh / gh.sum()
    a, b, k = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    w3 = gh[:, None, None] * gh[None, :, None] * gh[None, None, :]

    def moments(at, share):
        mean_i, second_i = 0.0, 0.0
        for t, w in zip(at, share):
            m = oral(100.0, value["CL"] * np.exp(np.sqrt(omega[0]) * a),
                     value["V"] * np.exp(np.sqrt(omega[1]) * b),
                     value["Ka"] * np.exp(np.sqrt(omega[2]) * k), t)
            v = value["SIGMA_ADD"] ** 2 + (value["SIGMA_PROP"] * m) ** 2
            mean_i = mean_i + w * m
            second_i = second_i + w * (v + m * m)
        mean = float((w3 * mean_i).sum())
        return mean, float((w3 * second_i).sum() - mean * mean)

    def document(rows):
        records = [{"subject": "A", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                    "administration": "extravascular", "amount": 100.0}]
        for index, time in enumerate(rows):
            records.append({"subject": "A", "time": time, "order": None, "source_row": index + 1,
                            "kind": "aggregate_observation", "value": 1.0,
                            "statistics": {"n": 30.0}})
        return {"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                "summary_statistics": [{"id": "n", "value": {"type": "numeric", "unit": "1",
                                                              "lower": 1.0},
                                        "missingness": {"policy": "forbidden"}}],
                "records": records}

    def arm(**extra):
        return {"schema_version": c.DESCRIPTION_SCHEMA,
                "arms": [{"subject": "A", "law": {"kind": "none"}, "provenance": {"kind": "known"},
                          "sampling": "random_population", **extra}]}

    request = c.request({"kind": "gauss_hermite", "order": 9, "node_budget": 1000})
    del request["estimated_law"]
    out = {"times": times, "weights": weights, "nominal": nominal}
    windowed, _, failure = aggregate(
        "moments", work, "window", SIMPLE_MODEL, document([nominal]),
        arm(windows=[{"source_row": 1, "times": times, "weights": weights}]), request)
    fixed, _, fixed_failure = aggregate("moments", work, "window_fixed", SIMPLE_MODEL,
                                        document([nominal]), arm(), request)
    out["failure"] = failure or fixed_failure
    if out["failure"] is None:
        reference = moments(times, weights)
        at_nominal = moments([nominal], [1.0])
        got = windowed["arms"][0]["records"][0]
        plain = fixed["arms"][0]["records"][0]
        out.update(
            reference_mean=reference[0], reference_variance=reference[1],
            mean=got["mean"], variance=got["individual_variance"],
            mean_error=abs(got["mean"] - reference[0]) / reference[0],
            variance_error=abs(got["individual_variance"] - reference[1]) / reference[1],
            fixed_visit_mean=plain["mean"], fixed_visit_variance=plain["individual_variance"],
            fixed_visit_mean_error=abs(plain["mean"] - at_nominal[0]) / at_nominal[0],
            fixed_visit_as_window_mean_error=abs(plain["mean"] - reference[0]) / reference[0],
            fixed_visit_as_window_variance_error=abs(
                plain["individual_variance"] - reference[1]) / reference[1])
    # Two records of one arm with nothing said of whether they summarize the same individuals.
    _, _, refusal = aggregate("moments", work, "window_overlap", SIMPLE_MODEL,
                              document([2.0, 6.0]), arm(), request)
    out["unspecified_overlap_refusal"] = refusal
    return out


def threads(work, settings):
    rng = np.random.default_rng(settings["seed"])
    design = settings["estimation"]["scenarios"][0]["design"]
    rows = c.simulate_trials(rng, c.TRUTH, design)
    document, summaries = c.events(rows, set(settings["estimation"]["scenarios"][0]["individual"]))
    model = c.model_at(work / "threads.model.json", c.TRUTH)
    request = c.request({"kind": "rqmc", "points": 64}, shared_order=5, individual_order=5)
    texts = {}
    for count in (1, 2, 8):
        report, _, failure = aggregate("evaluate", work, f"threads_{count}", model, document,
                                       c.description(summaries), request, threads=count)
        texts[count] = failure or (work / f"threads_{count}.evaluate.json").read_text()
    return {"identical": texts[1] == texts[2] == texts[8] and texts[1].lstrip().startswith("{"),
            "threads": [1, 2, 8]}


def natural(report, truth):
    """A fit report's structural estimates with their Wald intervals' verdicts."""
    out = {}
    by_name = {co["name"]: co for co in report["coordinates"]}
    for name in STRUCTURAL:
        coordinate = by_name[name]
        target = np.log(truth[name]) if name in LOGGED else truth[name]
        se = coordinate.get("standard_error")
        out[name] = {"error": coordinate["estimate"] - target, "se": se,
                     "covered": None if se is None else bool(
                         abs(coordinate["estimate"] - target) <= 1.959964 * se)}
    return out


def individual_fit(work, name, model, document, truth, settings):
    """The benchmark: `mantra fit` on individual records, its estimates read from the fitted
    model."""
    events_path = work / f"{name}.events.json"
    c.write_json(events_path, document)
    out = work / f"{name}.fit.json"
    held = work / "benchmark.held-request.json"
    c.write_json(held, {"schema_version": "mantra.held-parameter-request/v1alpha1",
                        "held": [{"kind": "random_effect_group", "block": "IIV",
                                  "effects": ["ETA_EMAX", "ETA_ED50"]}]})
    result, seconds = c.run(["fit", model, events_path, "--held-request", held, "--output", out],
                            threads=settings["threads"])
    if result.returncode != 0:
        return {"seconds": seconds, "failure": c.last_words(result)}
    fit = c.read_json(out)
    values = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
    errors = {n: {"error": (np.log(values[n] / truth[n]) if n in LOGGED else values[n] - truth[n]),
                  "se": None, "covered": None} for n in STRUCTURAL}
    # The group-chain report's chart is the logarithm of a positive parameter and the value of
    # a real one: the chart the errors are on.
    for row in (fit.get("uncertainty") or {}).get("parameter_summaries", []):
        name = row["descriptor"]["parameter"]
        se = (row.get("coordinate") or {}).get("standard_deviation")
        if name in errors and se is not None:
            errors[name]["se"] = se
            errors[name]["covered"] = bool(abs(errors[name]["error"]) <= 1.959964 * se)
    return {"seconds": seconds, "failure": None, "converged": bool(fit.get("converged")),
            "parameters": errors}


def estimation(work, settings, seed):
    """Every scenario's replicates, `estimation.jobs` of them at a time: a replicate is its own
    data and files, and its rows are returned in the serial order."""
    spec = settings["estimation"]
    tasks = []
    for scenario in spec["scenarios"]:
        truth = {**c.TRUTH, **scenario.get("truth", {})}
        start = {k: truth[k] * f for k, f in spec["start_factors"].items()}
        model = c.model_at(work / f"{scenario['name']}.model.json", truth, start)
        tasks += [(scenario, truth, model, replicate) for replicate in range(spec["replicates"])]
    with ThreadPoolExecutor(max_workers=spec.get("jobs", 1)) as pool:
        done = list(pool.map(lambda task: replicate_fits(work, settings, seed, *task), tasks))
    return [row for rows in done for row in rows]


def replicate_fits(work, settings, seed, scenario, truth, model, replicate):
    spec = settings["estimation"]
    out = []
    rng = np.random.default_rng([seed, spec["scenarios"].index(scenario), replicate])
    rows = c.simulate_trials(rng, truth, scenario["design"])
    studies = sorted({row["study"] for row in rows})
    base = {"scenario": scenario["name"], "replicate": replicate}
    if scenario.get("benchmark", True):
        name = f"{scenario['name']}_{replicate}_ipd"
        document, _ = c.events(rows, set(studies))
        out.append({**base, "data": "individual", "method": "mantra_fit",
                    **individual_fit(work, name, model, document, truth, settings)})
    for data, individual in (("mixed", set(scenario["individual"])), ("aggregate", set())):
        if data == "mixed" and not individual:
            continue
        document, summaries = c.events(rows, individual)
        population = c.description(summaries, law=scenario.get("law", "reported"),
                                   design=scenario["design"])
        for method in spec["methods"]:
            label = method["kind"]
            # A baseline whose gradient is differenced is fitted to arm means only: with
            # individual records every difference repeats every subject's integral.
            if individual and label not in spec["mixed_methods"]:
                continue
            request = c.request(method, shared_order=spec["shared_order"],
                                individual_order=spec["individual_order"] if individual
                                else None)
            request["fit"] = {"max_iterations": spec["max_iterations"],
                              "gradient_tolerance": 1e-6, "decrement_tolerance": 1e-5,
                              "held": spec["held"] if individual
                              else spec["held_without_individuals"]}
            report, seconds, failure = aggregate(
                "fit", work, f"{scenario['name']}_{replicate}_{data}_{label}", model,
                document, population, request, threads=settings["threads"])
            row = {**base, "data": data, "method": label, "seconds": seconds,
                   "failure": failure}
            if report is not None:
                row.update(converged=report["converged"], stop=report["stop"],
                           iterations=report["iterations"],
                           gradient_consistency=report.get("gradient_consistency"),
                           covariance=report.get("covariance") is not None,
                           parameters=natural(report, truth))
            out.append(row)
            print(f"  {scenario['name']} {replicate} {data} {label}: "
                  f"{failure or row.get('stop')} {seconds:.1f}s", flush=True)
    return out


def summarize(rows):
    """Bias, RMSE and coverage by scenario, data and method; every run in its denominator."""
    out = []
    keys = sorted({(r["scenario"], r["data"], r["method"]) for r in rows})
    for scenario, data, method in keys:
        cell = [r for r in rows if (r["scenario"], r["data"], r["method"]) == (scenario, data, method)]
        usable = [r for r in cell if r.get("failure") is None and r.get("parameters")]
        entry = {"scenario": scenario, "data": data, "method": method, "runs": len(cell),
                 "failed": sum(r.get("failure") is not None for r in cell),
                 "not_converged": sum(r.get("failure") is None and not r.get("converged")
                                      for r in cell),
                 "median_seconds": float(np.median([r["seconds"] for r in cell])),
                 "parameters": {}}
        for name in STRUCTURAL:
            errors = np.array([r["parameters"][name]["error"] for r in usable])
            covered = [r["parameters"][name]["covered"] for r in usable
                       if r["parameters"][name]["covered"] is not None]
            entry["parameters"][name] = {
                "bias": float(errors.mean()) if len(errors) else None,
                "bias_standard_error": (float(errors.std(ddof=1) / np.sqrt(len(errors)))
                                        if len(errors) > 1 else None),
                "rmse": float(np.sqrt((errors ** 2).mean())) if len(errors) else None,
                "coverage": float(np.mean(covered)) if covered else None,
                "intervals": len(covered)}
        out.append(entry)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    add_mode_argument(parser)
    parser.add_argument("--stage", choices=("pilot", "heldout"), default="heldout")
    parser.add_argument("--only", default=None, help="one part, for development")
    args = parser.parse_args()
    protocol = c.read_json(c.LAYER / "protocol.json")
    if args.mode == "smoke":
        tier, stem, seed = "smoke", "study", protocol["seeds"]["development"]
    elif args.stage == "pilot":
        tier, stem, seed = "pilot", "pilot", protocol["seeds"]["development"]
    else:
        tier, stem, seed = "heldout", "study", protocol["seeds"]["heldout"]
        if protocol.get("frozen_digest") != c.frozen_digest(protocol):
            sys.exit("protocol.json is not frozen (its digest does not match): the held-out run "
                     "reads only a frozen protocol")
    settings = {**protocol["tiers"][tier], "seed": seed}
    report = {"schema_version": "mantra.validation.aggregate-integration/v1alpha1",
              "objective": c.OBJECTIVE, "tier": tier, "seed": seed,
              "protocol_digest": protocol.get("frozen_digest"), "gates": protocol["gates"]}
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        parts = {"accuracy": lambda: accuracy(work, settings),
                 "hierarchy": lambda: hierarchy(work, settings),
                 "window": lambda: window(work, settings),
                 "threads": lambda: threads(work, settings),
                 "estimation": lambda: estimation(work, settings, seed)}
        for name, part in parts.items():
            if args.only in (None, name):
                print(name, flush=True)
                report[name] = part()
    path = report_path(c.LAYER / "reports", stem, args.mode)
    if args.only is not None and path.exists():
        # One part rerun replaces that part of the tier's report and says so.
        earlier = c.read_json(path)
        if earlier.get("tier") == tier:
            rerun = sorted(set(earlier.get("parts_rerun", [])) | {args.only})
            report = {**earlier, **report, "parts_rerun": rerun}
    if "estimation" in report:
        report["estimation_summary"] = summarize(report["estimation"])
    evidence_provenance.stamp(report, c.ROOT)
    c.write_json(path, report)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
