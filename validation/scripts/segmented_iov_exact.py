#!/usr/bin/env python3
"""Exact checks of the segmented IOV objective on linear-Gaussian cases (issue #293).

Where the prediction is linear in the random effects and the error is additive normal, every
segmentation's Laplace term is the exact marginal likelihood, so `SegmentedIovMixtureLaplace` is the
exact marginal likelihood of the subject under the declared prior over segmentations. Two such cases,
each a `generic_ode` whose rate or level is `R + eta + kappa`:

- `linear_level`: the record observes the level `R_i` itself (an output port). Given `eta`, the
  segments are independent, so the subject's marginal is a product-partition sum. It is computed
  here by a forward-backward recursion over (record, cut count) that never lists a segmentation,
  integrated over `eta` by composite Gauss-Legendre quadrature (Barry and Hartigan's product
  partition, with the prior uniform over admissible cut sets given the count). The same recursion
  gives the posterior over counts and every candidate's inclusion probability.
- `linear_slope`: the record observes the state `A`, with `A' = R_i` from `A = 0`: a continuous
  piecewise-linear trajectory whose slope changes at each cut, the special case of segmented
  regression with random changepoints. The state carries across a cut, so the segments are not
  independent; each segmentation's marginal is the closed-form Gaussian, by brute-force enumeration.

The brute-force enumeration (its own candidates, admissibility and prior, `N(mu, V)` with `V` formed
from the design) runs on both cases. Nothing of MANTRA's algorithm is used: it is compared with
`mantra inspect-segmentation`, and writes `validation/segmented_iov/reports/exact.json`.

    python3 validation/scripts/segmented_iov_exact.py [ROOT]
"""

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

LAYER = "validation/segmented_iov"
K_MAX = 2
COUNT_LAW = [0.5, 0.3, 0.2]

CASES = {
    # name: (R, omega^2, pi^2, sigma, times, the subjects' (eta, kappa per segment, cut times))
    "linear_level": (5.0, 0.25, 0.36, 0.3, [float(t) for t in range(10)], [
        (0.3, [0.0], []),
        (-0.4, [0.2, -0.9], [5.0]),
        (0.1, [-0.3, 0.8, -0.2], [3.0, 7.0]),
        (0.6, [0.1, 0.5], [2.0]),
        (-0.2, [0.0], []),
        (0.0, [0.4, -0.4, 0.4], [4.0, 6.0]),
    ]),
    "linear_slope": (1.0, 0.04, 0.09, 0.3, [2.0 * t for t in range(10)], [
        (0.1, [0.0], []),
        (-0.2, [0.1, -0.5], [10.0]),
        (0.05, [-0.2, 0.4, -0.3], [6.0, 12.0]),
        (0.25, [0.0, 0.35], [4.0]),
        (-0.1, [0.0], []),
        (0.0, [0.3, -0.3, 0.2], [8.0, 14.0]),
    ]),
}


def model(name, r, omega2, pi2, sigma):
    level = name == "linear_level"
    rate = {"op": "add", "args": [{"op": "fixed", "id": "R"}, {"op": "random_effect", "id": "ETA"},
                                  {"op": "random_effect", "id": "KAPPA"}]}
    scientific = {
        "id": f"segmented-iov-exact-{name.replace('_', '-')}",
        "parameters": [
            {"id": "R", "value": r, "unit": {"symbol": "mg/L" if level else "mg/h"}, "domain": "real",
             "role": "structural"},
            {"id": "SIGMA_ADD", "value": sigma, "unit": {"symbol": "mg/L" if level else "mg"},
             "domain": "nonnegative", "role": "residual"},
        ],
        "random_effects": [
            {"id": "IIV", "effects": ["ETA"], "covariance": [[omega2]]},
            {"id": "IOV", "effects": ["KAPPA"], "covariance": [[pi2]], "level": {"inferred_occasion": {
                "max_breakpoints": K_MAX,
                "count_law": {"kind": "fixed", "probabilities": COUNT_LAW},
                "location_law": {"kind": "uniform_over_admissible_cut_sets"},
                "inadmissible_count": "renormalize",
            }}},
        ],
        "individual_parameters": [
            {"id": "R_i", "unit": {"symbol": "mg/L" if level else "mg/h"}, "expression": rate},
        ],
        "components": [{
            "kind": "generic_ode", "id": "TRAJ", "compartments": ["A"],
            "derivatives": [{"op": "constant", "value": 0.0} if level
                            else {"op": "individual", "id": "R_i"}],
            "dosing": {"mode": "routes", "iv": {"compartment": "A"}},
        }],
        "endpoints": [{
            "id": "DV", "component": "TRAJ",
            "prediction": {"output": {"id": "LEVEL"}} if level else {"compartment": {"id": "A"}},
            "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        }],
    }
    if level:
        scientific["interface"] = {"inputs": [], "outputs": [
            {"id": "LEVEL", "expression": {"op": "individual", "id": "R_i"}}]}
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": scientific,
            "data_bindings": [], "capability_requirements": [], "extensions": {}}


def truth(name, r, times, eta, kappas, cuts):
    """The noiseless prediction: the level of the segment a record is in, or the integral of the
    rate, each interval under the segment it starts in."""
    segment = [sum(1 for c in cuts if c <= t) for t in times]
    if name == "linear_level":
        return [r + eta + kappas[s] for s in segment]
    values, state = [], 0.0
    for i, t in enumerate(times):
        if i > 0:
            state += (r + eta + kappas[segment[i - 1]]) * (t - times[i - 1])
        values.append(state)
    return values


def events(name):
    r, _, _, sigma, times, subjects = CASES[name]
    rng = np.random.default_rng(20261203)
    records, row = [], 0
    for s, (eta, kappas, cuts) in enumerate(subjects):
        for t, value in zip(times, truth(name, r, times, eta, kappas, cuts)):
            records.append({"subject": f"s{s}", "time": t, "order": 0, "source_row": row,
                            "kind": "observation", "value": round(value + sigma * rng.normal(), 8)})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def request():
    return {
        "schema_version": "mantra.segmentation-request/v1alpha1",
        "support": {
            "candidates": {"kind": "before_records", "kinds": ["observation"]},
            "min_records_per_segment": 2,
            "min_included_observations_per_segment": 1,
            "max_configurations": 200,
        },
        "analysis": {"kind": "mixture"},
    }


# ------------------------------------------------------------------------------------------------
# Brute force: every admissible segmentation, its exact Gaussian marginal
# ------------------------------------------------------------------------------------------------


def admissible(n, cuts, minimum=2):
    bounds = [0, *cuts, n]
    return all(b - a >= minimum for a, b in zip(bounds, bounds[1:]))


def segmentations(n):
    """Every admissible cut set: a cut is the index of the first record of a new segment."""
    return [list(c) for k in range(K_MAX + 1) for c in itertools.combinations(range(1, n), k)
            if admissible(n, list(c))]


def log_prior(found):
    counts = [0] * (K_MAX + 1)
    for cuts in found:
        counts[len(cuts)] += 1
    total = sum(COUNT_LAW[k] for k in range(K_MAX + 1) if counts[k] > 0)
    return [math.log(COUNT_LAW[k]) - math.log(counts[k]) - math.log(total) if counts[k] else None
            for k in range(K_MAX + 1)], counts


def design(name, times, cuts):
    """`(x, Z)`: the observation is `R x + eta x + Z kappa`, linear in every effect."""
    n = len(times)
    segment = [sum(1 for c in cuts if c <= i) for i in range(n)]
    columns = len(cuts) + 1
    Z = np.zeros((n, columns))
    if name == "linear_level":
        x = np.ones(n)
        for i in range(n):
            Z[i, segment[i]] = 1.0
    else:
        x = np.array(times) - times[0]
        for i in range(1, n):
            Z[i:, segment[i - 1]] += times[i] - times[i - 1]
    return x, Z


def gaussian_nll(y, mean, V):
    sign, logdet = np.linalg.slogdet(V)
    assert sign > 0
    r = y - mean
    return 0.5 * (len(y) * math.log(2 * math.pi) + logdet + r @ np.linalg.solve(V, r))


def brute_force(name, y, times):
    r, omega2, pi2, sigma, _, _ = CASES[name]
    found = segmentations(len(y))
    priors, counts = log_prior(found)
    terms = []
    for cuts in found:
        x, Z = design(name, times, cuts)
        V = omega2 * np.outer(x, x) + pi2 * Z @ Z.T + sigma ** 2 * np.eye(len(y))
        terms.append((cuts, priors[len(cuts)], gaussian_nll(y, r * x, V)))
    logs = np.array([lp - nll for _, lp, nll in terms])
    top = logs.max()
    lse = top + math.log(np.exp(logs - top).sum())
    posterior = np.exp(logs - lse)
    by_count = [float(sum(p for (c, _, _), p in zip(terms, posterior) if len(c) == k))
                for k in range(K_MAX + 1)]
    inclusion = {i: float(sum(p for (c, _, _), p in zip(terms, posterior) if i in c))
                 for i in range(1, len(y))}
    return {"nll": -lse, "counts": counts, "posterior_by_count": by_count, "inclusion": inclusion,
            "terms": {tuple(c): nll for c, _, nll in terms}}


# ------------------------------------------------------------------------------------------------
# Product partition: a recursion over (record, cut count), never a list of segmentations
# ------------------------------------------------------------------------------------------------


def segment_log_marginal(residual, pi2, sigma):
    """`ln N(residual; 0, sigma^2 I + pi^2 1 1')` over the last axis, in closed form."""
    m = residual.shape[-1]
    s2 = sigma ** 2
    total = residual.sum(axis=-1)
    quadratic = ((residual ** 2).sum(axis=-1) - pi2 * total ** 2 / (s2 + m * pi2)) / s2
    return -0.5 * (m * math.log(2 * math.pi * s2) + math.log1p(m * pi2 / s2) + quadratic)


def product_partition(y, eta_nodes, eta_weights):
    """Forward and backward sums over partitions into admissible segments at each node of `eta`,
    then integrated: the subject's marginal, its posterior over counts and every inclusion."""
    r, omega2, pi2, sigma, _, _ = CASES["linear_level"]
    n = len(y)
    nodes = len(eta_nodes)
    residual = y[None, :] - r - eta_nodes[:, None]
    # Every sum in logarithms: far in the tails of `eta` a segment's weight leaves floating range.
    log_f = {(i, j): segment_log_marginal(residual[:, i:j], pi2, sigma)
             for i in range(n) for j in range(i + 2, n + 1)}
    zero = {key: np.zeros(nodes) for key in log_f}

    def forward(weights):
        L = np.full((n + 1, K_MAX + 1, nodes), -np.inf)
        L[0, 0] = 0.0
        for j in range(2, n + 1):
            for i in range(0, j - 1):
                cut = 1 if i > 0 else 0
                for c in range(cut, K_MAX + 1):
                    L[j, c] = np.logaddexp(L[j, c], L[i, c - cut] + weights[(i, j)])
        return L

    def backward(weights):
        R = np.full((n + 1, K_MAX + 1, nodes), -np.inf)
        R[n, 0] = 0.0
        for i in range(n - 2, -1, -1):
            for j in range(i + 2, n + 1):
                cut = 1 if j < n else 0
                for c in range(cut, K_MAX + 1):
                    R[i, c] = np.logaddexp(R[i, c], weights[(i, j)] + R[j, c - cut])
        return R

    counts = np.rint(np.exp(forward(zero)[n, :, 0])).astype(int)
    admissible_counts = [k for k in range(K_MAX + 1) if counts[k] > 0]
    total_law = sum(COUNT_LAW[k] for k in admissible_counts)
    log_w = np.array([math.log(COUNT_LAW[k] / counts[k] / total_law) if counts[k] > 0 else -np.inf
                      for k in range(K_MAX + 1)])
    L, R = forward(log_f), backward(log_f)
    log_node = -0.5 * (math.log(2 * math.pi * omega2) + eta_nodes ** 2 / omega2) + np.log(eta_weights)

    def integrate(log_values):
        top = log_values.max()
        if top == -np.inf:
            return -np.inf
        return top + math.log(np.exp(log_values - top).sum())

    log_by_count = np.array([integrate(log_w[k] + L[n, k] + log_node) if counts[k] > 0 else -np.inf
                             for k in range(K_MAX + 1)])
    log_total = integrate(log_by_count)
    inclusion = {}
    for c in range(1, n):
        terms = [log_w[a + 1 + b] + L[c, a] + R[c, b] + log_node
                 for a in range(K_MAX) for b in range(K_MAX - a) if counts[a + 1 + b] > 0]
        inclusion[c] = float(math.exp(integrate(np.concatenate(terms)) - log_total)) if terms else 0.0
    return {"nll": -log_total, "counts": [int(v) for v in counts],
            "posterior_by_count": [float(math.exp(v - log_total)) for v in log_by_count],
            "inclusion": inclusion}


def composite_gauss_legendre(lower, upper, panels, order=20):
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(lower, upper, panels + 1)
    half = 0.5 * np.diff(edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    return (mid[:, None] + half[:, None] * x[None, :]).ravel(), (half[:, None] * w[None, :]).ravel()


def product_partition_integrated(y, panels):
    omega = math.sqrt(CASES["linear_level"][1])
    nodes, weights = composite_gauss_legendre(-14 * omega, 14 * omega, panels)
    return product_partition(y, nodes, weights)


# ------------------------------------------------------------------------------------------------
# Comparison
# ------------------------------------------------------------------------------------------------


def run(root, paths):
    output = subprocess.run(
        [str(root / "target/release/mantra"), "inspect-segmentation", str(paths["model"]),
         str(paths["events"]), "--segmentation-request", str(paths["request"]), "--top", "1000"],
        check=True, capture_output=True, text=True, cwd=root)
    return json.loads(output.stdout)


def by_subject(document):
    out = {}
    for record in document["records"]:
        out.setdefault(record["subject"], []).append(record)
    return out


def worst(rows, key):
    return max(row[key] for row in rows)


def compare(name, document, report):
    _, _, _, _, times, _ = CASES[name]
    records = by_subject(document)
    rows = []
    for subject in report["subjects"]:
        ordered = records[subject["subject"]]
        y = np.array([r["value"] for r in ordered])
        rows_of = [r["source_row"] for r in ordered]
        brute = brute_force(name, y, times)
        assert subject["admissible_by_count"] == brute["counts"], subject["subject"]
        row = {
            "subject": subject["subject"],
            "admissible_by_count": subject["admissible_by_count"],
            "mantra_nll": subject["mixture_nll"],
            "brute_force_nll": brute["nll"],
            "brute_force": {
                "nll": abs(subject["mixture_nll"] - brute["nll"]),
                "posterior": max(abs(a - b) for a, b in
                                 zip(subject["posterior_by_count"], brute["posterior_by_count"])),
                "inclusion": max(abs(c["posterior"] - brute["inclusion"][rows_of.index(c["source_row"])])
                                 for c in subject["inclusion"]),
                "laplace": max(abs(t["laplace_nll"] - brute["terms"][tuple(rows_of.index(c) for c in t["cuts"])])
                               for t in subject["top"]),
            },
            "segmentations": sum(subject["admissible_by_count"]),
        }
        if name == "linear_level":
            partition = product_partition_integrated(y, 400)
            coarse = product_partition_integrated(y, 200)
            assert partition["counts"] == brute["counts"], subject["subject"]
            row["product_partition_nll"] = partition["nll"]
            row["product_partition"] = {
                "nll": abs(subject["mixture_nll"] - partition["nll"]),
                "posterior": max(abs(a - b) for a, b in
                                 zip(subject["posterior_by_count"], partition["posterior_by_count"])),
                "inclusion": max(abs(c["posterior"] - partition["inclusion"][rows_of.index(c["source_row"])])
                                 for c in subject["inclusion"]),
            }
            row["product_partition_against_brute_force"] = abs(partition["nll"] - brute["nll"])
            row["quadrature_refinement"] = abs(partition["nll"] - coarse["nll"])
        rows.append(row)
    summary = {f"brute_force_{key}": worst([r["brute_force"] for r in rows], key)
               for key in ("nll", "posterior", "inclusion", "laplace")}
    if name == "linear_level":
        summary.update({f"product_partition_{key}": worst([r["product_partition"] for r in rows], key)
                        for key in ("nll", "posterior", "inclusion")})
        summary["product_partition_against_brute_force"] = worst(rows, "product_partition_against_brute_force")
        summary["quadrature_refinement"] = worst(rows, "quadrature_refinement")
    return {"case": name, "subjects": rows, "worst": summary}


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    layer = root / LAYER
    cases = []
    for name, (r, omega2, pi2, sigma, _, _) in CASES.items():
        paths = {
            "model": layer / f"fixtures/{name}.model.json",
            "events": layer / f"fixtures/{name}.events.json",
            "request": layer / f"fixtures/{name}.segmentation-request.json",
        }
        documents = {"model": model(name, r, omega2, pi2, sigma), "events": events(name),
                     "request": request()}
        for key, path in paths.items():
            path.write_bytes((json.dumps(documents[key], indent=2) + "\n").encode())
        cases.append(compare(name, documents["events"], run(root, paths)))
        print(name, {k: f"{v:.2e}" for k, v in cases[-1]["worst"].items()}, flush=True)
    report = {"schema": "mantra.validation.segmented-iov-exact/v1", "issue": 293,
              "count_law": COUNT_LAW, "max_breakpoints": K_MAX, "cases": cases}
    (layer / "reports/exact.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
