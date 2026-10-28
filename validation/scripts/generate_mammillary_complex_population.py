#!/usr/bin/env python3
"""Issue #171: the population a complex administration is recovered from, generated without
MANTRA.

Each subject takes three 100 mg oral doses 12 h apart. Every dose is split: 70% is absorbed by a
Savic transit input (a Gamma(N, ktr) density into the central compartment) and 30% enters a late
depot at a constant rate over D after a lag, then leaves first-order. The disposition has one
peripheral. Concentrations are integrated by SciPy (`solve_ivp`, LSODA, the transit input from
`scipy.stats.gamma`), segment by segment between doses and release-window edges, and observed under
the combined (variance-additive) residual error. Random effects: log-normal on CL, V and ktr.

Writes, under `validation/mammillary/fixtures/`:

- `complex_population.events.json`: the observations;
- `complex_recovery_start.model.json`: the complex model, from a displaced start;
- `complex_control_no_transit.model.json`: control (a), the transit share replaced by a
  first-order absorption share (same start);
- `complex_control_no_release.model.json`: control (b), the late share entering its depot at once.

    uv run python3 validation/scripts/generate_mammillary_complex_population.py [ROOT]
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import gamma

SEED = 171
SUBJECTS = 40
DOSES = [(0.0, 100.0), (12.0, 100.0), (24.0, 100.0)]
SAMPLES = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 11.5, 23.5,
           24.5, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36, 48]

TRUTH = {
    "CL": 4.0, "V": 30.0, "Q": 6.0, "VP": 50.0, "KTR": 2.5, "NTR": 3.5,
    "KA_LATE": 0.6, "F_LATE": 0.3, "D_LATE": 3.0, "LAG_LATE": 4.0,
    "SIGMA_ADD": 0.02, "SIGMA_PROP": 0.1,
}
OMEGA = {"ETA_CL": 0.09, "ETA_V": 0.04, "ETA_KTR": 0.09}
START = {
    "CL": 5.0, "V": 24.0, "Q": 4.5, "VP": 65.0, "KTR": 1.8, "NTR": 2.4,
    "KA_LATE": 0.9, "F_LATE": 0.45, "D_LATE": 2.0, "LAG_LATE": 3.0,
    "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.2,
}
START_OMEGA = 0.15


def concentrations(p):
    """The central concentration at every sample time for individual values `p`."""
    windows = [(t + p["LAG_LATE"], t + p["LAG_LATE"] + p["D_LATE"],
                a * p["F_LATE"] / p["D_LATE"]) for t, a in DOSES]

    def rhs(t, y):
        central, peripheral, depot = y
        transit = sum((1 - p["F_LATE"]) * a * gamma.pdf(t - d, p["NTR"], scale=1 / p["KTR"])
                      for d, a in DOSES if t > d)
        release = sum(rate for opens, closes, rate in windows if opens <= t < closes)
        k10, k12, k21 = p["CL"] / p["V"], p["Q"] / p["V"], p["Q"] / p["VP"]
        return [transit + p["KA_LATE"] * depot - (k10 + k12) * central + k21 * peripheral,
                k12 * central - k21 * peripheral,
                release - p["KA_LATE"] * depot]

    edges = sorted({0.0, max(SAMPLES)} | {d for d, _ in DOSES}
                   | {e for w in windows for e in w[:2]})
    state = [0.0, 0.0, 0.0]
    out = {}
    for start, end in zip(edges[:-1], edges[1:]):
        inside = [t for t in SAMPLES if start < t <= end]
        solution = solve_ivp(rhs, (start, end), state, method="LSODA", rtol=1e-10, atol=1e-12,
                             t_eval=sorted(set(inside) | {end}))
        for t, central in zip(solution.t, solution.y[0]):
            out[float(t)] = central / p["V"]
        state = solution.y[:, -1]
    return [out[float(t)] for t in SAMPLES]


def events():
    rng = np.random.default_rng(SEED)
    records = []
    row = 0
    for index in range(SUBJECTS):
        subject = f"subject-{index + 1:02d}"
        eta = {k: rng.normal(0.0, np.sqrt(v)) for k, v in OMEGA.items()}
        p = dict(TRUTH)
        p["CL"] *= np.exp(eta["ETA_CL"])
        p["V"] *= np.exp(eta["ETA_V"])
        p["KTR"] *= np.exp(eta["ETA_KTR"])
        predicted = concentrations(p)
        timeline = [(t, 0, {"kind": "dose", "administration": "extravascular", "amount": a})
                    for t, a in DOSES]
        for t, c in zip(SAMPLES, predicted):
            sd = np.sqrt(TRUTH["SIGMA_ADD"] ** 2 + (TRUTH["SIGMA_PROP"] * c) ** 2)
            value = float(c + sd * rng.normal())
            timeline.append((float(t), 1, {"kind": "observation", "value": round(value, 6)}))
        timeline.sort(key=lambda entry: (entry[0], entry[1]))
        for t, rank, event in timeline:
            records.append({"subject": subject, "time": t, "order": 0 if rank == 0 else None,
                            "source_row": row, **event})
            row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }


def start_model(root):
    package = json.loads((root / "fixtures/mammillary_complex_transit_late_depot.model.json")
                         .read_text())
    model = package["scientific_model"]
    model["id"] = "mammillary-complex-recovery"
    for parameter in model["parameters"]:
        parameter["value"] = START[parameter["id"]]
    block = model["random_effects"][0]
    size = len(block["effects"])
    block["covariance"] = [[START_OMEGA if i == j else 0.0 for j in range(size)]
                           for i in range(size)]
    return package


def without(package, parameters):
    model = package["scientific_model"]
    model["parameters"] = [p for p in model["parameters"] if p["id"] not in parameters]
    model["individual_parameters"] = [p for p in model["individual_parameters"]
                                      if p["id"].removesuffix("_i") not in parameters]
    return package


def control_no_transit(package):
    package = copy.deepcopy(package)
    package["scientific_model"]["id"] = "mammillary-complex-control-no-transit"
    dosing = package["scientific_model"]["components"][0]["dosing"]
    dosing["absorption"]["model"] = {
        "model": "first_order", "amount": {"source": "event"},
        "rate": {"source": "individual", "id": "KTR_i"},
        "lag": {"source": "literal", "value": 0.0}, "bioavailability": {"source": "event"},
    }
    return without(package, {"NTR"})


def control_no_release(package):
    package = copy.deepcopy(package)
    package["scientific_model"]["id"] = "mammillary-complex-control-no-release"
    depot = package["scientific_model"]["components"][0]["dosing"]["depots"][0]
    del depot["release"]
    return without(package, {"D_LATE", "LAG_LATE"})


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(document, indent=1) + "\n").encode())
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    root = Path(parser.parse_args().root)
    fixtures = root / "validation/mammillary/fixtures"
    write(fixtures / "complex_population.events.json", events())
    start = start_model(root)
    write(fixtures / "complex_recovery_start.model.json", start)
    write(fixtures / "complex_control_no_transit.model.json", control_no_transit(start))
    write(fixtures / "complex_control_no_release.model.json", control_no_release(start))


if __name__ == "__main__":
    main()
