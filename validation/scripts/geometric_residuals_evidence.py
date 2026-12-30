#!/usr/bin/env python3
"""Every-commit evidence for issue #501: `mantra` against `geometric_oracle.py`.

The distance, density, moments and probability of each record; the likelihood of a fixed-effects
model and where it is least, beside three wrong laws whose minimum lies elsewhere; the marginal of
one random effect against a direct integral; and a simulation's probability transform and score.

    python3 validation/scripts/geometric_residuals_evidence.py . [--mantra target/release/mantra]
"""

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from geometric_oracle import WRONG, Law, oral

BASIC = "validation/basic/fixtures/simple_population.events.json"
FIXTURES = "validation/geometric_residuals/fixtures"
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 3.0}
S_DIST = 0.4
SCALES = (0.25, 0.3)
END = 12.0
TIMES = [0.1, 0.2, 0.35, 0.6, 1.0, 2.0, 4.0, 8.0, 12.0]
# Where the curve is steep the normalizer moves most with the absorption rate.
ABSORPTION = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]


class Runner:
    def __init__(self, root, binary, scratch, name):
        self.root, self.binary, self.scratch = root, binary, Path(scratch) / name
        self.scratch.mkdir()
        self.count = 0

    def file(self, document):
        self.count += 1
        path = self.scratch / f"{self.count}.json"
        path.write_text(json.dumps(document))
        return str(path)

    def __call__(self, *args):
        done = subprocess.run(
            [self.binary, *args], cwd=self.root, capture_output=True, text=True, timeout=300
        )
        if done.returncode:
            raise SystemExit(f"mantra {' '.join(args)}\n{done.stderr}")
        return json.loads(done.stdout)


def model(root, truth, s, scales, end, effects):
    """The fixture model at `truth`, with random effects on the parameters in `effects` alone."""
    package = json.loads((root / FIXTURES / "oral_distance.model.json").read_text())
    body = package["scientific_model"]
    for parameter in body["parameters"]:
        parameter["value"] = truth.get(parameter["id"], s)
    law = body["endpoints"][0]["likelihood"]
    law["time_scale"]["value"], law["response_scale"]["value"] = scales
    law["interval"]["end"] = end
    for individual in body["individual_parameters"]:
        name = individual["id"].removesuffix("_i")
        if name not in effects:
            individual["expression"] = {"op": "fixed", "id": name}
    names = list(effects)
    body["random_effects"] = (
        [{"id": "IIV", "effects": [f"ETA_{n.upper()}" for n in names],
          "covariance": np.diag([effects[n] for n in names]).tolist()}]
        if names else []
    )
    package["capability_requirements"] = []
    return package


def events(responses, times):
    """One dose and `times` for each row of `responses`."""
    records = []
    for i, row in enumerate(responses):
        def add(time, **event):
            records.append({"subject": f"{i + 1:03d}", "time": time, "order": None,
                            "source_row": len(records), **event})
        add(0.0, kind="dose", administration="extravascular", amount=100.0)
        for time, value in zip(times, row):
            add(time, kind="observation", value=float(value))
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}



def records(run, root):
    """Every record of the committed fixture under the law at random effects of zero."""
    request = json.loads((root / FIXTURES / "model_geometry.request.json").read_text())
    request["random_effects"] = "zero"
    path = f"{FIXTURES}/oral_distance.model.json"
    report = run("geometric-residuals", path, BASIC, run.file(request))
    package = json.loads((root / path).read_text())["scientific_model"]
    value = {p["id"]: p["value"] for p in package["parameters"]}
    law = Law(oral(value["CL"], value["V"], value["Ka"]), 0.0, 24.0, 0.1, 0.1, pieces=16000)
    found, expected = [], []
    for record in report["records"]:
        t, y, s = record["time"], record["observation"], value["S_DIST"]
        table = law.at(t, s, 4001)
        d2 = law.nearest(t, y)[0][0]
        expected.append([np.sqrt(d2), 0.5 * d2 / s**2 + table["log_z"], table["mean"],
                         table["sd"], np.interp(y, table["y"], table["cdf"])])
        own = record["law"]
        found.append([record["distance"], own["negative_log_density"], own["mean"],
                      own["standard_deviation"], own["probability"]])
    gap = np.abs(np.array(found) - np.array(expected)).max(axis=0)
    names = ["distance", "negative_log_density", "mean", "standard_deviation", "probability"]
    return {"records": len(found), "largest_difference": dict(zip(names, gap.tolist())),
            "passed": bool((gap < 2e-4).all())}


def optimum(run, root):
    """`Ka` alone estimated on one curve: the law's optimum is found, and no wrong law shares it."""
    rng = np.random.default_rng(501)
    law = Law(oral(**{k.lower(): v for k, v in TRUTH.items()}), 0.0, END, *SCALES)
    y = np.array([law.draw(t, S_DIST, rng.uniform(size=30)) for t in ABSORPTION]).T
    package = run.file(model(root, TRUTH, S_DIST, SCALES, END, {}))
    data = run.file(events(y, ABSORPTION))
    held = run.file({"schema_version": "mantra.held-parameter-request/v1alpha1",
                     "held": [{"kind": "parameter", "id": i} for i in ("CL", "V", "S_DIST")]})
    fit = run("fit", package, data, "--held-request", held)
    found = next(p["value"] for p in fit["model"]["parameters"] if p["id"] == "Ka")

    def total(log_ka, one):
        at = Law(oral(TRUTH["CL"], TRUTH["V"], np.exp(log_ka)), 0.0, END, *SCALES, pieces=2000)
        return sum(np.sum(one(at, t, y[:, j], S_DIST)) for j, t in enumerate(ABSORPTION))

    def least(one):
        done = optimize.minimize_scalar(total, bounds=(np.log(1.0), np.log(9.0)), args=(one,),
                                        method="bounded", options={"xatol": 1e-6})
        return float(np.exp(done.x))

    right = least(lambda at, t, v, s: at.nll(t, v, s, 801))
    wrong = {name: least(one) for name, one in WRONG.items()}
    evaluated = run("evaluate-population", package, data)
    value = total(np.log(TRUTH["Ka"]), lambda at, t, v, s: at.nll(t, v, s, 801))
    return {
        "records": int(y.size), "generating_ka": TRUTH["Ka"], "mantra_ka": found,
        "oracle_ka": right, "wrong_laws_ka": wrong,
        "objective_name": evaluated["objective_name"],
        "objective_difference": abs(evaluated["objective"] - value),
        "passed": bool(fit["converged"] and abs(found / right - 1) < 1e-3
                       and all(abs(w / right - 1) > 0.02 for w in wrong.values())
                       and abs(evaluated["objective"] - value) < 5e-3),
    }


def marginal(run, root):
    """One random effect on `Ka`: each subject's integral by a direct sum over the effect."""
    rng = np.random.default_rng(502)
    variance, subjects = 0.09, 6
    eta = rng.normal(scale=np.sqrt(variance), size=subjects)
    y = np.array([
        [Law(oral(TRUTH["CL"], TRUTH["V"], TRUTH["Ka"] * np.exp(e)), 0.0, END, *SCALES)
         .draw(t, S_DIST, rng.uniform()) for t in TIMES] for e in eta])
    package = run.file(model(root, TRUTH, S_DIST, SCALES, END, {"Ka": variance}))
    data = run.file(events(y, TIMES))
    grid = np.linspace(-7, 7, 141) * np.sqrt(variance)
    nll = np.zeros((len(grid), subjects))
    for i, e in enumerate(grid):
        law = Law(oral(TRUTH["CL"], TRUTH["V"], TRUTH["Ka"] * np.exp(e)), 0.0, END, *SCALES,
                  pieces=1600)
        for j, t in enumerate(TIMES):
            nll[i] += law.nll(t, y[:, j], S_DIST, 601)
    prior = 0.5 * grid[:, None] ** 2 / variance + 0.5 * np.log(2 * np.pi * variance)
    exact = -np.log(np.exp(-(nll + prior)).sum(axis=0) * (grid[1] - grid[0]))
    out = {"subjects": subjects, "direct_integral": float(exact.sum())}
    for name, extra in (("laplace", []), ("quadrature_25_nodes", ["--agq-nodes", "25"])):
        report = run("evaluate-population", package, data, *extra)
        out[name] = {"objective_name": report["objective_name"], "objective": report["objective"],
                     "difference": abs(report["objective"] - float(exact.sum()))}
    out["passed"] = bool(out["quadrature_25_nodes"]["difference"] < 2e-3
                         and out["laplace"]["difference"] < 0.1 * subjects)
    return out


def simulated(run, root):
    """The simulator's draws: uniform under the oracle's law, with a score of mean zero."""
    replicates = 400
    package = run.file(model(root, TRUTH, S_DIST, SCALES, END, {}))
    data = run.file(events(np.zeros((1, len(TIMES))), TIMES))
    report = run("simulate", package, data, "--replicates", str(replicates), "--seed", "501")
    drawn = {t: [] for t in TIMES}
    for record in report["records"]:
        drawn[record["time"]].append(record["simulated_observation"])

    def law(ka):
        return Law(oral(TRUTH["CL"], TRUTH["V"], ka), 0.0, END, *SCALES, pieces=1600)

    centre, h = law(TRUTH["Ka"]), 1e-3
    up, down = law(TRUTH["Ka"] * np.exp(h)), law(TRUTH["Ka"] * np.exp(-h))
    uniform, vertical, score = [], [], {"ln Ka": [], "ln s": []}
    for t in TIMES:
        y = np.array(drawn[t])
        uniform.extend(centre.cdf(t, y, S_DIST))
        f = float(oral(TRUTH["CL"], TRUTH["V"], TRUTH["Ka"])(t))
        vertical.extend(stats.norm.cdf((y - f) / (S_DIST * SCALES[1])))
        score["ln Ka"].extend((up.nll(t, y, S_DIST) - down.nll(t, y, S_DIST)) / (2 * h))
        score["ln s"].extend((centre.nll(t, y, S_DIST * np.exp(h))
                              - centre.nll(t, y, S_DIST * np.exp(-h))) / (2 * h))
    z = {k: float(np.mean(v) / (np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in score.items()}
    p = float(stats.kstest(uniform, "uniform").pvalue)
    control = float(stats.kstest(vertical, "uniform").pvalue)
    return {"draws": len(uniform), "uniformity_p": p, "vertical_normal_p": control,
            "score_mean_in_standard_errors": z,
            "passed": bool(len(uniform) == replicates * len(TIMES) and p > 0.001
                           and control < 1e-6 and all(abs(v) < 4 for v in z.values()))}


CHECKS = {"records": records, "optimum": optimum, "one_effect_marginal": marginal,
          "simulation": simulated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mantra", default="target/release/mantra")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    binary = str((root / args.mantra).resolve())
    with tempfile.TemporaryDirectory() as scratch:
        with ProcessPoolExecutor(max_workers=len(CHECKS)) as pool:
            waiting = {name: pool.submit(check, Runner(root, binary, scratch, name), root)
                       for name, check in CHECKS.items()}
            checks = {name: future.result() for name, future in waiting.items()}
    report = {"schema_version": "mantra.geometric-residuals-evidence/v1alpha1",
              "passed": all(c["passed"] for c in checks.values()), "checks": checks}
    path = args.output or root / "validation/geometric_residuals/reports/law.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("a check failed")


if __name__ == "__main__":
    main()
