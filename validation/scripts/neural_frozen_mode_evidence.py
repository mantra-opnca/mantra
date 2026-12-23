"""Issue #177, track A: how much a gradient loses that holds every conditional mode fixed.

`LaplaceContinuous` moves its conditional modes with the parameters, and the envelope theorem removes
that movement from the joint density's term only, not from the log determinant. This study measures
the omitted part on two network models and a conventional one, and what a fit loses that leaves it
out, under the limits and budgets of `validation/neural_inference/predeclared_frozen_mode.json`.

    python3 validation/scripts/neural_frozen_mode_evidence.py --mode smoke|full
        [--program PATH] [--threads N] [--output PATH]

`crates/mantra-fit/examples/frozen_mode_ablation.rs` computes; this script writes the cases, holds the
definition to two models whose Laplace gradient is known in closed form (computed here, with nothing
of MANTRA's), and reduces each gradient to its blocks.
"""

import argparse
import copy
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from evidence_provenance import stamp
from evidence_tier import add_mode_argument, report_path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/neural_inference"
PLAN = STUDY / "predeclared_frozen_mode.json"
BLOCKS = ("weights", "structural", "residual", "omega")


def write(path, document):
    path.write_bytes((json.dumps(document) + "\n").encode())


def displaced(package, start):
    """`package` at the predeclared start: every parameter off its value by a fixed factor."""
    package = copy.deepcopy(package)
    science = package["scientific_model"]
    for network in science.get("networks", []):
        # The weights no longer are what the initialization's digest records.
        network.pop("initialization", None)
    for parameter in science["parameters"]:
        parameter["value"] *= start["weights" if parameter["domain"] == "real" else "positive_parameters"]
    for block in science["random_effects"]:
        block["covariance"] = [[v * start["omega"] for v in row] for row in block["covariance"]]
    return package


def thinned(events, keep):
    """`events` with only the observations at the times in `keep`; doses and covariates stay."""
    if keep is None:
        return events
    records = [r for r in events["records"] if r["kind"] != "observation" or r["time"] in keep]
    return {**events, "records": records}


def policy(plan, threads):
    declared = plan["policy"]
    ode = declared["ode"]
    solver = {order: ode["stepper"] for order in ("value_only", "first_order", "second_order", "higher_order")}
    return {"eta_tolerance": declared["eta_tolerance"], "eta_max_iterations": declared["eta_max_iterations"],
            "num_threads": threads,
            "generic_ode_solver": {**solver, "tolerances": {"rtol": ode["rtol"], "atol": ode["atol"]}}}


def run(program, events, points, settings, step, fits=None):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        write(work / "events.json", events)
        for name, package in points.items():
            write(work / f"{name}.model.json", package)
        ode = any(c["kind"] == "generic_ode" for p in points.values() for c in p["scientific_model"]["components"])
        request = {"events": str(work / "events.json"), "policy": settings, "difference_step": step,
                   "contracted_adjoint": ode,
                   "points": {name: str(work / f"{name}.model.json") for name in points}, "fits": fits}
        write(work / "request.json", request)
        done = subprocess.run([str(program), str(work / "request.json")], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{program} failed:\n{done.stderr}")
    return json.loads(done.stdout)


# ------------------------------------------------------------------------------------------------
# Two models with one random effect whose Laplace gradient is known in closed form.

TIMES = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
DOSE = 100.0
TRUTH = {"V": 20.0, "K": 0.2, "SIGMA": 0.3, "SD": 0.25}


def closed_form_model(linear):
    """An intravenous bolus with `V_i = V / (1 + ETA)` (linear) or `V / exp(ETA)`, and `CL_i = K V_i`, so that
    the concentration is `DOSE / V (1 + ETA) exp(-K t)` or `DOSE / V exp(ETA) exp(-K t)`."""
    fixed = lambda name: {"op": "fixed", "id": name}  # noqa: E731
    eta = {"op": "random_effect", "id": "ETA"}
    factor = {"op": "add", "args": [{"op": "constant", "value": 1.0}, eta]} if linear else {"op": "exp", "arg": eta}
    volume = {"op": "divide", "numerator": fixed("V"), "denominator": factor}
    parameter = lambda name, value, role, unit: {  # noqa: E731
        "id": name, "value": value, "unit": {"symbol": unit}, "role": role,
        "domain": "nonnegative" if role == "residual" else "positive"}
    return {
        "schema_version": "mantra.model-package/v1alpha5", "data_bindings": [], "extensions": {},
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus"],
        "scientific_model": {
            "id": "frozen-mode-closed-form",
            "parameters": [parameter("V", TRUTH["V"], "structural", "L"),
                           parameter("K", TRUTH["K"], "structural", "1/h"),
                           parameter("SIGMA", TRUTH["SIGMA"], "residual", "mg/L")],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[TRUTH["SD"] ** 2]]}],
            "individual_parameters": [
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": volume},
                {"id": "CL_i", "unit": {"symbol": "L/h"},
                 "expression": {"op": "multiply", "args": [fixed("K"), volume]}}],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                            "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]}}


def typical():
    return DOSE / TRUTH["V"] * np.exp(-TRUTH["K"] * TIMES)


def closed_form_data(linear, subjects=12):
    rng = np.random.default_rng([177, int(linear)])
    records, values = [], []
    for s in range(subjects):
        draw = TRUTH["SD"] * rng.standard_normal()
        factor = 1 + draw if linear else math.exp(draw)
        y = np.round(factor * typical() + TRUTH["SIGMA"] * rng.standard_normal(len(TIMES)), 6)
        values.append(y)
        subject = f"s{s + 1:02d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": len(records),
                        "kind": "bolus_dose", "amount": DOSE})
        for t, value in zip(TIMES, y):
            records.append({"subject": subject, "time": float(t), "order": None, "source_row": len(records),
                            "kind": "observation", "value": float(value)})
    units = {"time": "h", "amount": "mg", "concentration": "mg/L"}
    return {"schema_version": "mantra.events/v1alpha3", "units": units, "records": records}, values


def linear_gradient(values):
    """Minus the log density of `y ~ N(m, SD^2 m m' + SIGMA^2 I)`, `m = DOSE / V exp(-K t)`, and its gradient in
    the logarithms of V, K, SIGMA and SD: the Laplace objective is exact for this model."""
    sd, mean = TRUTH["SD"], typical()
    variance = sd ** 2 * np.outer(mean, mean) + TRUTH["SIGMA"] ** 2 * np.eye(len(mean))
    inverse = np.linalg.inv(variance)
    d_mean = [-mean, -TRUTH["K"] * TIMES * mean, 0 * mean, 0 * mean]
    d_variance = [sd ** 2 * (np.outer(dm, mean) + np.outer(mean, dm)) for dm in d_mean]
    d_variance[2] = 2 * TRUTH["SIGMA"] ** 2 * np.eye(len(mean))
    d_variance[3] = 2 * sd ** 2 * np.outer(mean, mean)
    value, gradient = 0.0, np.zeros(4)
    for y in values:
        r = inverse @ (y - mean)
        value += 0.5 * ((y - mean) @ r + np.linalg.slogdet(2 * math.pi * variance)[1])
        gradient += [0.5 * np.trace(inverse @ dv) - dm @ r - 0.5 * r @ dv @ r for dm, dv in zip(d_mean, d_variance)]
    return value, gradient, np.zeros(4)


def exponential_gradient(values):
    """The Laplace objective of `y_j = m_j exp(ETA) + error` and, in the same four logarithms, its gradient and
    the omitted term, by hand: with `p = sum m^2 e^(2 ETA) / SIGMA^2` and `r = sum y m e^ETA / SIGMA^2`,
    `U' = p - r + ETA / SD^2`, `H = 2 p - r + 1 / SD^2` and `dH/dETA = 4 p - r`."""
    m, sd = typical(), TRUTH["SD"]
    variance, prior = TRUTH["SIGMA"] ** 2, 1 / sd ** 2
    # d ln(m_j) in the logarithms of V and K.
    slopes = [-np.ones_like(TIMES), -TRUTH["K"] * TIMES]
    value, exact, omitted = 0.0, np.zeros(4), np.zeros(4)
    for y in values:
        eta = 0.0
        for _ in range(200):
            p, r = m ** 2 * math.exp(2 * eta) / variance, y * m * math.exp(eta) / variance
            hessian = 2 * p.sum() - r.sum() + prior
            move = (p.sum() - r.sum() + eta * prior) / hessian
            eta -= move
            if abs(move) < 1e-15:
                break
        p, r = m ** 2 * math.exp(2 * eta) / variance, y * m * math.exp(eta) / variance
        hessian, by_eta = 2 * p.sum() - r.sum() + prior, 4 * p.sum() - r.sum()
        residual = (y - m * math.exp(eta)) @ (y - m * math.exp(eta)) / variance
        n = len(TIMES)
        value += (0.5 * residual + 0.5 * n * math.log(2 * math.pi * variance)
                  + 0.5 * eta ** 2 * prior + math.log(sd) + 0.5 * math.log(hessian))
        by_theta = [*((s @ (p - r)) for s in slopes), n - residual, 1 - eta ** 2 * prior]
        cross = [*((s @ (2 * p - r)) for s in slopes), -2 * (p.sum() - r.sum()), -2 * eta * prior]
        d_hessian = [*((s @ (4 * p - r)) for s in slopes), -2 * (2 * p.sum() - r.sum()), -2 * prior]
        left_out = np.array([-0.5 * by_eta / hessian * c / hessian for c in cross])
        omitted += left_out
        exact += np.array(by_theta) + 0.5 * np.array(d_hessian) / hessian + left_out
    return value, exact, omitted


def closed_forms(program, settings, step):
    out = {}
    for name, linear, reference in (("linear", True, linear_gradient), ("exponential", False, exponential_gradient)):
        package = closed_form_model(linear)
        events, values = closed_form_data(linear)
        found = run(program, events, {"point": package}, settings, step)
        value, exact, omitted = reference(values)
        point = found["points"]["point"]
        out[name] = {"parameters": found["parameters"], "subjects": found["subjects"],
                     **{k: point[k] for k in ("objective", "exact", "frozen", "omitted", "omitted_whitened",
                                              "central_differences")},
                     "closed_form": {"objective": value, "exact": exact.tolist(), "omitted": omitted.tolist()}}
    return out


# ------------------------------------------------------------------------------------------------
# Reductions


def norm(values):
    return float(np.linalg.norm(values))


def by_block(point, blocks):
    """Each block's sizes: what the omission is against the exact gradient and against the score's spread."""
    out = {}
    for block in BLOCKS:
        at = [i for i, b in enumerate(blocks) if b == block]
        if not at:
            continue
        exact, frozen, omitted, whitened, spread = (
            np.array(point[k])[at] for k in ("exact", "frozen", "omitted", "omitted_whitened", "score_sd"))
        out[block] = {"coordinates": len(at), "exact": norm(exact), "omitted": norm(omitted),
                      "relative_error": norm(omitted) / norm(exact) if norm(exact) else None,
                      "cosine": (float(exact @ frozen / (norm(exact) * norm(frozen)))
                                 if norm(exact) and norm(frozen) else None),
                      "omitted_over_score_sd": norm(omitted) / norm(spread),
                      "whitened_over_score_sd": norm(whitened) / norm(spread)}
    return out


def disagreement(a, b, exact):
    return float(np.max(np.abs(np.array(a) - np.array(b))) / max(1.0, np.max(np.abs(exact))))


def point_summary(point, blocks):
    exact = point["exact"]
    checks = {"sum_of_parts": disagreement(np.add(point["frozen"], point["omitted"]), exact, exact),
              "objective_at_modes": abs(point["objective_at_modes"] - point["objective"]),
              "stepped": max(disagreement(point["stepped"][k], point[k], exact) for k in ("exact", "omitted"))}
    differences = point["central_differences"]
    if differences:
        checks["central_difference_exact"] = disagreement(differences["exact"], exact, exact)
        checks["central_difference_frozen"] = disagreement(differences["frozen"], point["frozen"], exact)
    kept = {k: v for k, v in point.items() if k not in ("modes", "stepped")}
    return {**kept, "blocks": by_block(point, blocks), "checks": checks}


def scales(point, parameters, blocks):
    """The random effects' standard deviations and the residual scales at a point."""
    out = {f"omega_{k + 1}": math.sqrt(row[k]) for k, row in enumerate(point["omega"])}
    return {**out, **{p: math.exp(v) for p, v, b in zip(parameters, point["theta"], blocks) if b == "residual"}}


def fitted_arms(found, stage, reference):
    out, base = {}, scales(reference, found["parameters"], found["blocks"])
    for arm, point in found[stage].items():
        if "failed" in point:
            out[arm] = point
            continue
        now = scales(point, found["parameters"], found["blocks"])
        out[arm] = {**point_summary(point, found["blocks"]), "scales": now,
                    "objective_excess": point["objective"] - reference["objective"],
                    "sd_ratio": {k: now[k] / base[k] for k in base},
                    "exact_gradient_norm": norm(point["exact"])}
    return out


def case(program, name, plan, mode, threads):
    spec, start = plan["cases"][name], plan["start"]
    package = json.loads((ROOT / f"fixtures/{spec['model']}.model.json").read_text())
    events = thinned(json.loads((ROOT / f"fixtures/{spec['events']}.events.json").read_text()), spec.get("keep_times"))
    search, schedule = plan["line_search_fit"], plan["fixed_schedule"]
    arms = {k: v for k, v in plan["arms"].items() if k != "weights" or package["scientific_model"].get("networks")}
    fits = {"start": "start", "optimizer": search["optimizer"], "max_iterations": search["max_iterations"][mode],
            "gradient_tolerance": search["gradient_tolerance"], "objective_tolerance": search["objective_tolerance"],
            "arms": arms, "adam_steps": schedule["steps"][mode], "adam_rate": schedule["rate"]}
    began = time.monotonic()
    found = run(program, events, {"package": package, "start": displaced(package, start)}, policy(plan, threads),
                plan["difference_step"], fits)
    print(f"{name}: {time.monotonic() - began:.0f} s", flush=True)
    exact = found["line_search"]["exact"]
    if "failed" in exact:
        raise SystemExit(f"{name}: the exact arm failed, so there is no fitted point: {exact['failed']}")
    blocks = found["blocks"]
    points = {k: point_summary(v, blocks) for k, v in found["points"].items()}
    points["fitted"] = point_summary({k: v for k, v in exact.items() if k not in ("trace", "stop", "converged")}, blocks)
    # The schedule is read against its own exact arm: both carry the schedule's wander.
    after = found["fixed_schedule"]["exact"]
    return {"label": spec["label"], "subjects": found["subjects"],
            "observations": sum(r["kind"] == "observation" for r in events["records"]),
            "parameters": found["parameters"], "coordinate_blocks": blocks, "points": points,
            "line_search": fitted_arms(found, "line_search", exact),
            "fixed_schedule": fitted_arms(found, "fixed_schedule", exact if "failed" in after else after),
            "schedule_wander": None if "failed" in after else after["objective"] - exact["objective"]}


def checks(report, plan):
    """Every check of the definition against its predeclared limit."""
    limits, found = plan["checks"], []

    def add(name, limit, value):
        found.append({"check": name, "limit": limits[limit], "value": value, "passed": bool(value <= limits[limit])})

    for name, row in report["closed_forms"].items():
        reference, exact = row["closed_form"], row["closed_form"]["exact"]
        add(f"{name} model: exact gradient against the closed form", "closed_form",
            disagreement(row["exact"], exact, exact))
        add(f"{name} model: omitted term against the closed form", "closed_form",
            disagreement(row["omitted"], reference["omitted"], exact))
        add(f"{name} model: objective against the closed form", "closed_form",
            abs(row["objective"] - reference["objective"]))
        if name == "linear":
            add("linear model: the omitted term itself", "zero_where_h_is_constant", norm(row["omitted"]))
    every = [p for c in report["cases"].values() for p in c["points"].values()]
    worst = lambda key: max(p["checks"][key] for p in every)  # noqa: E731
    add("network and conventional models: frozen + omitted against the production gradient", "sum_of_parts",
        worst("sum_of_parts"))
    add("the same: the objective read at the modes against the production objective", "production_gradient",
        worst("objective_at_modes"))
    add("the same: the gradient and omission a fit steps on against these", "production_gradient", worst("stepped"))
    add("the same: production gradient against differences of the objective, modes solved again",
        "central_differences", worst("central_difference_exact"))
    add("the same: frozen gradient against differences of the objective, modes held", "central_differences",
        worst("central_difference_frozen"))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_mode_argument(parser)
    parser.add_argument("--program", type=Path, default=ROOT / "target/heavy/examples/frozen_mode_ablation")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, help="write the report here instead of the study's reports")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    began = time.monotonic()
    report = {"schema": "mantra.neural-frozen-mode/v1", "issue": 177, "mode": args.mode,
              "closed_forms": closed_forms(args.program, policy(plan, args.threads), plan["difference_step"]),
              "cases": {name: case(args.program, name, plan, args.mode, args.threads) for name in plan["cases"]}}
    report["checks"] = checks(report, plan)
    stamp(report, ROOT)
    target = args.output or report_path(STUDY / "reports", "frozen_mode", args.mode)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {target} after {time.monotonic() - began:.0f} s")
    failed = [c["check"] for c in report["checks"] if not c["passed"]]
    if failed:
        raise SystemExit("checks outside their predeclared limits: " + "; ".join(failed))


if __name__ == "__main__":
    main()
