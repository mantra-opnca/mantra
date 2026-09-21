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

# emission: ("log", shift) is Poisson(exp(pred + shift)); ("identity", shift) is Poisson(pred + shift);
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


def emission_pmf(spec, pred, y):
    kind, shift = spec[0], spec[1]
    if kind == "identity":
        return stats.poisson.pmf(y, pred + shift)
    rate = np.exp(pred + shift)
    if kind == "log":
        return stats.poisson.pmf(y, rate)
    w = softmax([0.0, spec[2]])[1]
    pois = stats.poisson.pmf(y, rate)
    return (1.0 - w) + w * pois if y == 0 else w * pois


def nll(scenario, preds, ys):
    k = len(scenario["initial"])
    initial = softmax(scenario["initial"])
    rows = [softmax(r) for r in scenario["transition"]]
    total = 0.0
    for path in itertools.product(range(k), repeat=len(preds)):
        p = initial[path[0]]
        for a, b in zip(path, path[1:]):
            p *= rows[a][b]
        for t, s in enumerate(path):
            p *= emission_pmf(scenario["emissions"][s], preds[t], ys[t])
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
        for length in LENGTHS:
            for _ in range(CASES_PER_LENGTH):
                if scenario["emissions"][0][0] == "identity":
                    preds = rng.uniform(0.5, 6.0, length)
                else:
                    preds = rng.uniform(-0.6, 1.4, length)
                ys = rng.poisson(np.exp(preds) if scenario["emissions"][0][0] != "identity" else preds + 1.0)
                cases.append(
                    {
                        "predictions": [float(x) for x in preds],
                        "counts": [float(y) for y in ys],
                        "nll": nll(scenario, preds, ys),
                    }
                )
        out["scenarios"][name] = {
            "initial_logits": scenario["initial"],
            "transition_logits": scenario["transition"],
            "emissions": [list(e) for e in scenario["emissions"]],
            "cases": cases,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT} ({sum(len(s['cases']) for s in out['scenarios'].values())} cases)")


if __name__ == "__main__":
    main()
