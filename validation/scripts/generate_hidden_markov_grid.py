#!/usr/bin/env python3
"""Third-party reference grid for the hidden-Markov likelihood (issue #82, stage 7).

Writes validation/hidden_markov_likelihoods/fixtures/scipy_grid.json: for each of the three scenarios of
crates/mantra-engine/tests/support/hidden_markov_scenarios.rs, the negative log marginal likelihood
`-ln sum over all state paths` of a deterministic set of (prediction, count) sequences, computed by brute
force with scipy.stats.poisson and scipy.special (no forward recursion anywhere). The Rust evidence
compares the production subject-level forward algorithm to this file, so a mistake shared by production
and the in-repo Rust oracle cannot pass. The parameter values below must match the Rust support module
(the file records them, and the Rust side asserts they agree). Deterministic; versions are recorded.
"""
import itertools
import json
import pathlib
import sys

import numpy as np
import scipy
from scipy import special, stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/hidden_markov_likelihoods/fixtures/scipy_grid.json"

DELTA, PI_ACTIVE, T_QA, T_AQ = 1.0, -0.5, -1.5, -0.8
DELTA_B, Z, PI_B, T_QB, T_AB, T_BQ, T_BA = 1.8, 0.4, -1.0, -2.0, -1.2, -0.6, -0.9
BURST, SEIZURE_PI, SEIZURE_T_CB, SEIZURE_T_BC = 6.0, -0.7, -1.4, -0.6
G_QA, G_AQ = 0.6, -0.5
SHIFT_HIGH, SIGMA = 3.0, 0.8

# emission: ("normal", shift, sigma) is Normal(pred + shift, sigma), the only kind a record can be censored
# under (left: y < limit, right: y > limit); ("log", shift) is Poisson(exp(pred + shift)); ("identity", shift) is Poisson(pred + shift);
# ("zi", shift, weight_logit) is a point mass at 0 beside Poisson(exp(pred + shift)).
SCENARIOS = {
    "two_state": dict(
        initial=[0.0, PI_ACTIVE],
        transition=[[0.0, T_QA], [T_AQ, 0.0]],
        emissions=[("log", 0.0), ("log", DELTA)],
    ),
    "three_state_mixed": dict(
        initial=[0.0, PI_ACTIVE, PI_B],
        transition=[[0.0, T_QA, T_QB], [T_AQ, 0.0, T_AB], [T_BQ, T_BA, 0.0]],
        emissions=[("log", 0.0), ("log", DELTA), ("zi", DELTA_B, Z)],
    ),
    "biomarker": dict(
        initial=[0.0, PI_ACTIVE],
        transition=[[0.0, T_QA], [T_AQ, 0.0]],
        emissions=[("normal", 0.0, SIGMA), ("normal", SHIFT_HIGH, SIGMA)],
    ),
    "two_state_gap": dict(
        initial=[0.0, PI_ACTIVE],
        transition=[[0.0, T_QA], [T_AQ, 0.0]],
        emissions=[("log", 0.0), ("log", DELTA)],
        gap_log1p=[[0.0, G_QA], [G_AQ, 0.0]],
    ),
    "seizure_chain": dict(
        initial=[0.0, SEIZURE_PI],
        transition=[[0.0, SEIZURE_T_CB], [SEIZURE_T_BC, 0.0]],
        emissions=[("identity", 0.0), ("identity", BURST)],
    ),
}
LENGTHS = [1, 2, 3, 4, 5, 6]
CASES_PER_LENGTH = 4


def softmax(logits):
    return special.softmax(np.asarray(logits, dtype=float))


def emission_mass(spec, pred, kind, y):
    """Probability (or density) of one record: `kind` is `value`, `left` (y < limit) or `right` (y > limit)."""
    if spec[0] == "normal":
        mu, sd = pred + spec[1], spec[2]
        if kind == "value":
            return stats.norm.pdf(y, mu, sd)
        return stats.norm.cdf(y, mu, sd) if kind == "left" else stats.norm.sf(y, mu, sd)
    assert kind == "value", "only the normal emission has a censored branch"
    if spec[0] == "identity":
        return stats.poisson.pmf(y, pred + spec[1])
    rate = np.exp(pred + spec[1])
    if spec[0] == "log":
        return stats.poisson.pmf(y, rate)
    w = softmax([0.0, spec[2]])[1]
    pois = stats.poisson.pmf(y, rate)
    return (1.0 - w) + w * pois if y == 0 else w * pois


def nll(scenario, preds, ys, kinds=None, times=None):
    k = len(scenario["initial"])
    kinds = kinds or ["value"] * len(preds)
    gap = scenario.get("gap_log1p")
    initial = softmax(scenario["initial"])

    def rows_at(i):
        out = []
        for j, row in enumerate(scenario["transition"]):
            logits = list(row)
            if gap and i >= 1:
                for kk in range(k):
                    logits[kk] += gap[j][kk] * np.log1p(times[i] - times[i - 1])
            out.append(softmax(logits))
        return out

    by_step = [rows_at(i) for i in range(len(preds))]
    total = 0.0
    for path in itertools.product(range(k), repeat=len(preds)):
        p = initial[path[0]]
        for i in range(1, len(path)):
            p *= by_step[i][path[i - 1]][path[i]]
        for t, s in enumerate(path):
            p *= emission_mass(scenario["emissions"][s], preds[t], kinds[t], ys[t])
        total += p
    return float(-np.log(total))


def main():
    rng = np.random.default_rng(20260921)
    out = {
        "schema": "mantra.hidden-markov-scipy-grid/v1",
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "scenarios": {},
    }
    for name, scenario in SCENARIOS.items():
        cases = []
        first = scenario["emissions"][0][0]
        for length in LENGTHS:
            for _ in range(CASES_PER_LENGTH):
                if first == "identity":
                    preds = rng.uniform(0.5, 6.0, length)
                elif first == "normal":
                    preds = rng.uniform(4.0, 6.0, length)
                else:
                    preds = rng.uniform(-0.6, 1.4, length)
                kinds = ["value"] * length
                if first == "normal":
                    ys = preds + rng.choice([0.0, SHIFT_HIGH], length) + rng.normal(0, SIGMA, length)
                    for i in range(length):
                        u = rng.uniform()
                        if u < 0.25:
                            kinds[i], ys[i] = "left", preds[i] + rng.uniform(-0.5, 2.5)
                        elif u < 0.4:
                            kinds[i], ys[i] = "right", preds[i] + rng.uniform(1.5, 4.5)
                elif first == "identity":
                    ys = rng.poisson(preds + 1.0)
                else:
                    ys = rng.poisson(np.exp(preds))
                case = {"predictions": [float(x) for x in preds], "counts": [float(y) for y in ys]}
                times = None
                if scenario.get("gap_log1p"):
                    times = np.cumsum(rng.uniform(0.3, 6.0, length))
                    case["times"] = [float(t) for t in times]
                if first == "normal":
                    case["kinds"] = kinds
                case["nll"] = nll(scenario, preds, ys, kinds, times)
                cases.append(case)
        entry = {
            "initial_logits": scenario["initial"],
            "transition_logits": scenario["transition"],
            "emissions": [list(e) for e in scenario["emissions"]],
            "cases": cases,
        }
        if scenario.get("gap_log1p"):
            entry["gap_log1p"] = scenario["gap_log1p"]
        out["scenarios"][name] = entry
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print(f"wrote {OUT} ({sum(len(s['cases']) for s in out['scenarios'].values())} cases)")


if __name__ == "__main__":
    main()
