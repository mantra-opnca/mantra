#!/usr/bin/env python3
"""Third-party reference grid for the observed-lag likelihoods (issue #82, stage 6).

Writes validation/observed_lag_likelihoods/fixtures/scipy_grid.json: for each of the four scenarios of
crates/mantra-engine/tests/support/observed_lag_scenarios.rs, the natural-scale negative log
probability of every (prediction, previous state, outcome) case, computed with scipy.stats and
scipy.special. The Rust test compares the production expressions to this file, so a mistake shared by
production and the in-repo oracle cannot pass. The scipy mapping of each scenario is written out
below (Stan parametrisations); constants must match the Rust support module. Deterministic; scipy and
numpy versions are recorded.
"""
import json
import pathlib
import sys

import numpy as np
import scipy
from scipy import special, stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/observed_lag_likelihoods/fixtures/scipy_grid.json"

BETA, G1, G2, RHO, TAU, SIG, C1, D2 = 0.9, 0.6, -0.4, 0.35, -0.2, 0.7, -0.5, 1.2
PREDICTIONS = [-0.8, 0.0, 0.45, 1.3]

# (previous value, time gap) per scenario; None is a record with no lag.
LAGS = {
    "binary": [None, (0.0, 1.0), (1.0, 2.5)],
    "ordinal": [None, (1.0, 1.0), (2.0, 1.0), (3.0, 3.0)],
    "count": [None, (0.0, 1.0), (3.0, 1.0), (11.0, 4.0)],
    "gauss": [None, (-1.3, 0.5), (0.0, 2.0), (2.2, 7.5)],
}
OUTCOMES = {
    "binary": [0.0, 1.0],
    "ordinal": [1.0, 2.0, 3.0],
    "count": [0.0, 1.0, 2.0, 5.0, 9.0],
    "gauss": [-2.0, -0.4, 0.3, 1.9],
}


def nll(scenario, pred, lag, y):
    if scenario == "binary":
        # theta = expit(pred + BETA * lag) after a 1, expit(pred) otherwise (state 0 and no lag).
        shift = BETA if lag is not None and lag[0] == 1.0 else 0.0
        return -float(stats.bernoulli.logpmf(int(y), special.expit(pred + shift)))
    if scenario == "ordinal":
        # State 1 is the reference; a previous state s > 1 shifts eta by (its coefficient) * s.
        shift = 0.0
        if lag is not None and lag[0] == 2.0:
            shift = 2.0 * G1
        elif lag is not None and lag[0] == 3.0:
            shift = 3.0 * G2
        eta, c2 = pred + shift, C1 + D2
        # Ordered logistic: P(1) = expit(c1 - eta), P(2) = expit(c2 - eta) - expit(c1 - eta),
        # P(3) = expit(eta - c2).
        p = {
            1.0: special.expit(C1 - eta),
            2.0: special.expit(c2 - eta) - special.expit(C1 - eta),
            3.0: special.expit(eta - c2),
        }[y]
        return -float(np.log(p))
    if scenario == "count":
        log_rate = pred if lag is None else pred + RHO * np.log1p(lag[0])
        return -float(stats.poisson.logpmf(int(y), np.exp(log_rate)))
    if scenario == "gauss":
        mu = pred if lag is None else pred + RHO * lag[0] + TAU * np.log1p(lag[1])
        return -float(stats.norm.logpdf(y, loc=mu, scale=SIG))
    raise KeyError(scenario)


cases = []
for scenario in ["binary", "ordinal", "count", "gauss"]:
    for lag in LAGS[scenario]:
        for pred in PREDICTIONS:
            for y in OUTCOMES[scenario]:
                cases.append(
                    {
                        "scenario": scenario,
                        "prediction": pred,
                        "lag": None if lag is None else {"value": lag[0], "dt": lag[1]},
                        "y": y,
                        "nll": nll(scenario, pred, lag, y),
                    }
                )

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes(
    (json.dumps(
        {
            "generator": "validation/scripts/generate_observed_lag_grid.py",
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "cases": cases,
        },
        indent=1,
    )
    + "\n").encode()
)
print(f"wrote {OUT}: {len(cases)} cases")
