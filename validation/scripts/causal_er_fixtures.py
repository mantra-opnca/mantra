"""Writes the committed fixtures of the causal exposure-response study (issue #281).

`validation/causal_er/fixtures/` holds, per scenario, the popPK package, a small observed trial
from the independent data-generating process (`causal_er_dgp.py`) and the request the paper's
g-formula is declared by, plus a report written by `mantra causal-er` on it (the schema check's
report fixture). The crate's integration tests read the same files.

    uv run python3 validation/scripts/causal_er_fixtures.py .
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import causal_er_dgp as dgp  # noqa: E402
import causal_er_models as models  # noqa: E402
import causal_er_requests as requests  # noqa: E402

SUBJECTS = 60
SEED = {"dose": 20261117, "pk": 20261118}


def write(path, value, indent=2):
    path.write_bytes((json.dumps(value, indent=indent) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    root = Path(parser.parse_args().root)
    out = root / "validation/causal_er/fixtures"
    out.mkdir(parents=True, exist_ok=True)
    for scenario in ("dose", "pk"):
        rng = np.random.default_rng(SEED[scenario])
        pop = dgp.simulate(scenario, SUBJECTS, rng)
        write(out / f"{scenario}.model.json", models.model_package(scenario))
        write(out / f"{scenario}.events.json", dgp.events_document(pop), indent=None)
        write(out / f"{scenario}.request.json", requests.request(scenario, draws=4))
        truth = dgp.truth(pop)
        write(out / f"{scenario}.truth.json", {
            "scenario": scenario,
            "subjects": SUBJECTS,
            "levels": list(truth),
            "cumulative_risk": [list(map(float, v)) for v in truth.values()],
            "individual": {
                "cl0": pop.cl0.tolist(), "v0": pop.v0.tolist(), "b0": pop.b0.tolist(),
            },
        })


if __name__ == "__main__":
    main()
