#!/usr/bin/env python3
"""Independent oracle of the segmented IOV objective (issue #293, `docs/segmented-iov.md`).

Writes the study's fixtures (two models, their events and one segmentation request each), runs
`mantra inspect-segmentation` on them, and recomputes every subject's
`SegmentedIovMixtureLaplace` term here with nothing of MANTRA's algorithm:

- its own candidates, admissibility and canonical enumeration;
- its own prior over segmentations, `ln p_K - ln N_K - ln sum_A p`;
- its own kinetics:
  - the one-compartment IV closed form, the state carried across a cut;
  - the Michaelis-Menten ODE by its exact Lambert W solution (MANTRA integrates it);
- its own Laplace term: the mode by a damped, backtracked Newton search on an exact (complex-step)
  gradient, and `ln|H|` from a Richardson-extrapolated difference of that gradient;
- its own log-sum-exp.

It compares each subject's mixture term, its posterior over counts, every candidate's inclusion
probability and its top segmentations' Laplace terms, and writes
`validation/segmented_iov/reports/oracle.json`.

    python3 validation/scripts/segmented_iov_oracle.py [ROOT]
"""

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.special import lambertw

LAYER = "validation/segmented_iov"


def iv_model():
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-iov-oracle-iv",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.25, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.16]], "level": {"inferred_occasion": {
                    "max_breakpoints": 2,
                    "count_law": {"kind": "fixed", "probabilities": [0.5, 0.3, 0.2]},
                    "location_law": {"kind": "uniform_over_admissible_cut_sets"},
                    "inadmissible_count": "renormalize",
                }}},
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"},
                    ]}},
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                            "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def mm_model():
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-iov-oracle-michaelis-menten",
            "parameters": [
                {"id": "VMAX", "value": 6.0, "unit": {"symbol": "mg/h"}, "domain": "positive", "role": "structural"},
                {"id": "KM", "value": 30.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 1.5, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_VMAX"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_VMAX"], "covariance": [[0.16]], "level": {"inferred_occasion": {
                    "max_breakpoints": 1,
                    "count_law": {"kind": "fixed", "probabilities": [0.6, 0.4]},
                    "location_law": {"kind": "uniform_over_admissible_cut_sets"},
                    "inadmissible_count": "error",
                }}},
            ],
            "individual_parameters": [
                {"id": "VMAX_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "VMAX"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_VMAX"},
                        {"op": "random_effect", "id": "KAPPA_VMAX"},
                    ]}},
                ]}},
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "divide",
                    "numerator": {"op": "multiply", "args": [
                        {"op": "individual", "id": "VMAX_i"}, {"op": "state", "id": "Central"}]},
                    "denominator": {"op": "add", "args": [
                        {"op": "fixed", "id": "KM"}, {"op": "state", "id": "Central"}]}}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"},
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def events(kind):
    """Three subjects per model: none, one and (IV only) two changes of the clearance."""
    rng = np.random.default_rng(20261203)
    records, row = [], 0
    if kind == "iv":
        doses, samples = [0.0, 24.0, 48.0], [1.0, 4.0, 12.0]
        shifts = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7], [0.0, 0.8, -0.3]]
        etas = [0.1, -0.15, 0.05]
    else:
        doses, samples = [0.0, 24.0], [1.0, 3.0, 8.0, 16.0]
        shifts = [[0.0, 0.0], [0.0, 0.9], [0.0, -0.6]]
        etas = [0.0, 0.2, -0.1]
    for subject, (shift, eta) in enumerate(zip(shifts, etas)):
        state, last = 0.0, 0.0
        for d, dose in enumerate(doses):
            if kind == "iv":
                k = 4.0 * math.exp(eta + shift[d]) / 20.0
                state *= math.exp(-k * (dose - last))
            else:
                state = mm_flow(state, dose - last, 6.0 * math.exp(eta + shift[max(d - 1, 0)]))
            state += 100.0
            last = dose
            records.append({"subject": f"s{subject}", "time": dose, "order": 0, "source_row": row,
                            "kind": "dose", "administration": "iv", "amount": 100.0})
            row += 1
            for dt in samples:
                if kind == "iv":
                    value = state * math.exp(-k * dt) / 20.0 + 0.25 * rng.normal()
                else:
                    value = mm_flow(state, dt, 6.0 * math.exp(eta + shift[d])) + 1.5 * rng.normal()
                records.append({"subject": f"s{subject}", "time": dose + dt, "order": 1,
                                "source_row": row, "kind": "observation", "value": round(value, 8)})
                row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def request(kinds, max_configurations):
    return {
        "schema_version": "mantra.segmentation-request/v1alpha1",
        "support": {
            "candidates": {"kind": "before_records", "kinds": kinds},
            "min_records_per_segment": 2,
            "min_included_observations_per_segment": 1,
            "max_configurations": max_configurations,
        },
        "analysis": {"kind": "mixture"},
    }


def mm_flow(amount, duration, vmax, km=30.0):
    """`dA/dt = -vmax A / (km + A)` over `duration` from `amount`, exactly: `A(t) = km W((A0 /
    km) exp((A0 - vmax t) / km))`, `W` the principal Lambert W. Analytic in its arguments, so a
    complex step differentiates it exactly; MANTRA integrates the same ODE numerically."""
    if not isinstance(duration, complex) and duration <= 0.0:
        return amount
    value = km * lambertw((amount / km) * np.exp((amount - vmax * duration) / km))
    if isinstance(amount, complex) or isinstance(vmax, complex) or np.iscomplexobj(vmax):
        return value
    return float(np.real(value))


# ------------------------------------------------------------------------------------------------
# The oracle
# ------------------------------------------------------------------------------------------------


class Case:
    def __init__(self, name, model, events_document, request_document):
        self.name = name
        self.model = model["scientific_model"]
        self.events = events_document
        self.request = request_document
        parameters = {p["id"]: p["value"] for p in self.model["parameters"]}
        self.parameters = parameters
        self.omega = self.model["random_effects"][0]["covariance"][0][0]
        iov = self.model["random_effects"][1]
        self.pi = iov["covariance"][0][0]
        process = iov["level"]["inferred_occasion"]
        self.k_max = process["max_breakpoints"]
        self.probabilities = process["count_law"]["probabilities"]
        self.sigma = parameters["SIGMA_ADD"]
        self.kind = "iv" if self.model["components"][0]["kind"] == "one_compartment_linear" else "mm"

    def subjects(self):
        by = {}
        for record in self.events["records"]:
            by.setdefault(record["subject"], []).append(record)
        for records in by.values():
            records.sort(key=lambda r: (r["time"], r["order"], r["source_row"]))
        return by

    def candidates(self, records):
        kinds = set(self.request["support"]["candidates"]["kinds"])
        return [i for i in range(1, len(records))
                if ("dose" in kinds and records[i]["kind"] == "dose")
                or ("observation" in kinds and records[i]["kind"] == "observation")]

    def admissible(self, records, cuts):
        support = self.request["support"]
        bounds = [0, *cuts, len(records)]
        for start, end in zip(bounds, bounds[1:]):
            if end - start < support["min_records_per_segment"]:
                return False
            observed = sum(1 for r in records[start:end] if r["kind"] == "observation")
            if observed < support["min_included_observations_per_segment"]:
                return False
        return True

    def segmentations(self, records):
        candidates = self.candidates(records)
        found = []
        for k in range(0, min(self.k_max, len(candidates)) + 1):
            for chosen in itertools.combinations(candidates, k):
                if self.admissible(records, list(chosen)):
                    found.append(list(chosen))
        return candidates, found

    def log_prior(self, found):
        counts = [0] * (self.k_max + 1)
        for cuts in found:
            counts[len(cuts)] += 1
        admissible = [k for k in range(self.k_max + 1) if counts[k] > 0]
        total = sum(self.probabilities[k] for k in admissible)
        return {k: math.log(self.probabilities[k]) - math.log(counts[k]) - math.log(total)
                for k in admissible if self.probabilities[k] > 0.0}, counts

    def predictions(self, records, cuts, x):
        """The prediction at every observation: segment `s` of a record is how many cuts lie at or
        before it; the interval up to a record runs under the previous record's segment."""
        segment = [sum(1 for c in cuts if c <= i) for i in range(len(records))]
        eta = x[0]
        state = 0.0 * x[0]
        last = records[0]["time"]
        out = []
        for i, record in enumerate(records):
            if i > 0:
                rate = eta + x[1 + segment[i - 1]]
                dt = record["time"] - last
                if self.kind == "iv":
                    k = self.parameters["CL"] * np.exp(rate) / self.parameters["V"]
                    state = state * np.exp(-k * dt)
                else:
                    state = mm_flow(state, dt, self.parameters["VMAX"] * np.exp(rate))
            last = record["time"]
            if record["kind"] == "dose":
                state = state + record["amount"]
            else:
                value = state / self.parameters["V"] if self.kind == "iv" else state
                out.append((value, record["value"]))
        return out

    def objective(self, records, cuts, x):
        """The conditional objective without its constants: data NLL plus `0.5 x' Sigma^-1 x`."""
        total = 0.0
        for prediction, observed in self.predictions(records, cuts, x):
            total = total + 0.5 * math.log(2 * math.pi * self.sigma ** 2) \
                + 0.5 * (observed - prediction) ** 2 / self.sigma ** 2
        prior = x[0] ** 2 / self.omega + sum(x[i] ** 2 for i in range(1, len(x))) / self.pi
        return total + 0.5 * prior

    def gradient(self, records, cuts, x):
        n = len(x)
        g = np.zeros(n)
        for i in range(n):
            step = np.zeros(n, dtype=complex)
            step[i] = 1e-30j
            g[i] = self.objective(records, cuts, x.astype(complex) + step).imag / 1e-30
        return g

    def hessian(self, records, cuts, x, richardson=True):
        n = len(x)

        def at(h):
            H = np.zeros((n, n))
            for i in range(n):
                e = np.zeros(n)
                e[i] = h
                H[:, i] = (self.gradient(records, cuts, x + e) - self.gradient(records, cuts, x - e)) / (2 * h)
            return 0.5 * (H + H.T)

        h = 1e-3
        if not richardson:
            return at(h)
        return (4 * at(h / 2) - at(h)) / 3

    def laplace(self, records, cuts):
        x = np.zeros(1 + len(cuts) + 1)
        # Newton to the oracle's own gradient accuracy: exact (complex step) for the closed form,
        # central differences of an ODE solved to 1e-10 otherwise.
        # Damped where the Hessian has no Cholesky factor, and backtracked on the objective: a
        # short segment's effect is weakly identified and the objective is not convex from zero.
        tolerance = 1e-12
        value = float(np.real(self.objective(records, cuts, x)))
        for _ in range(200):
            g = self.gradient(records, cuts, x)
            if np.max(np.abs(g)) < tolerance:
                break
            H = self.hessian(records, cuts, x, richardson=False)
            shift = 0.0
            while True:
                try:
                    np.linalg.cholesky(H + shift * np.eye(len(x)))
                    break
                except np.linalg.LinAlgError:
                    shift = max(2 * shift, 1e-6 * max(1.0, np.max(np.abs(np.diag(H)))))
            step = np.linalg.solve(H + shift * np.eye(len(x)), g)
            length = 1.0
            while length > 1e-12:
                trial = x - length * step
                trial_value = float(np.real(self.objective(records, cuts, trial)))
                if trial_value <= value + 1e-14 * max(1.0, abs(value)):
                    break
                length /= 2
            if length <= 1e-12:
                break
            x, value = trial, trial_value
        H = self.hessian(records, cuts, x)
        sign, logdet = np.linalg.slogdet(H)
        assert sign > 0, "the conditional Hessian is not positive definite at the mode"
        log_sigma = math.log(self.omega) + (len(x) - 1) * math.log(self.pi)
        return float(self.objective(records, cuts, x) + 0.5 * log_sigma + 0.5 * logdet)

    def subject(self, records):
        candidates, found = self.segmentations(records)
        log_prior, counts = self.log_prior(found)
        terms = []
        for cuts in found:
            if len(cuts) not in log_prior:
                terms.append(None)
                continue
            terms.append((log_prior[len(cuts)], self.laplace(records, cuts)))
        logs = [lp - nll for (lp, nll) in (t for t in terms if t is not None)]
        top = max(logs)
        lse = top + math.log(sum(math.exp(v - top) for v in logs))
        posterior, by_count = [], [0.0] * (self.k_max + 1)
        inclusion = {c: 0.0 for c in candidates}
        for cuts, term in zip(found, terms):
            p = 0.0 if term is None else math.exp(term[0] - term[1] - lse)
            posterior.append(p)
            by_count[len(cuts)] += p
            for c in cuts:
                inclusion[c] += p
        laplace_by_rows = {
            tuple(records[c]["source_row"] for c in cuts): term[1]
            for cuts, term in zip(found, terms) if term is not None
        }
        return {
            "nll": -lse,
            "admissible_by_count": counts,
            "posterior_by_count": by_count,
            "inclusion": {records[c]["source_row"]: v for c, v in inclusion.items()},
            "laplace_by_rows": laplace_by_rows,
        }


def run(root, case, paths):
    output = subprocess.run(
        [str(root / "target/release/mantra"), "inspect-segmentation", str(paths["model"]),
         str(paths["events"]), "--segmentation-request", str(paths["request"]), "--top", "1000"],
        check=True, capture_output=True, text=True, cwd=root)
    return json.loads(output.stdout)


def compare(case, report):
    subjects = case.subjects()
    rows = []
    worst = {"nll": 0.0, "posterior": 0.0, "inclusion": 0.0, "laplace": 0.0}
    for subject in report["subjects"]:
        oracle = case.subject(subjects[subject["subject"]])
        assert subject["admissible_by_count"] == oracle["admissible_by_count"], subject["subject"]
        nll = abs(subject["mixture_nll"] - oracle["nll"])
        posterior = max(abs(a - b) for a, b in zip(subject["posterior_by_count"], oracle["posterior_by_count"]))
        inclusion = max((abs(c["posterior"] - oracle["inclusion"][c["source_row"]])
                         for c in subject["inclusion"]), default=0.0)
        laplace = max(abs(t["laplace_nll"] - oracle["laplace_by_rows"][tuple(t["cuts"])])
                      for t in subject["top"])
        for key, value in [("nll", nll), ("posterior", posterior), ("inclusion", inclusion), ("laplace", laplace)]:
            worst[key] = max(worst[key], value)
        rows.append({
            "subject": subject["subject"],
            "admissible_by_count": subject["admissible_by_count"],
            "mantra_nll": subject["mixture_nll"],
            "oracle_nll": oracle["nll"],
            "posterior_by_count": subject["posterior_by_count"],
            "nll_difference": nll,
            "posterior_difference": posterior,
            "inclusion_difference": inclusion,
            "laplace_difference": laplace,
        })
    return {"case": case.name, "subjects": rows, "worst": worst}


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    layer = root / LAYER
    (layer / "fixtures").mkdir(parents=True, exist_ok=True)
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    cases = []
    for name, model, kinds, cap in [
        ("iv", iv_model(), ["dose", "observation"], 500),
        ("michaelis_menten", mm_model(), ["dose", "observation"], 50),
    ]:
        kind = "iv" if name == "iv" else "mm"
        paths = {
            "model": layer / f"fixtures/{name}.model.json",
            "events": layer / f"fixtures/{name}.events.json",
            "request": layer / f"fixtures/{name}.segmentation-request.json",
        }
        documents = {"model": model, "events": events(kind), "request": request(kinds, cap)}
        for key, path in paths.items():
            path.write_bytes((json.dumps(documents[key], indent=2) + "\n").encode())
        case = Case(name, model, documents["events"], documents["request"])
        cases.append(compare(case, run(root, case, paths)))
        print(name, {k: f"{v:.2e}" for k, v in cases[-1]["worst"].items()}, flush=True)
    report = {"schema": "mantra.validation.segmented-iov-oracle/v1", "issue": 293, "cases": cases}
    out = layer / "reports/oracle.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
