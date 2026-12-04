#!/usr/bin/env python3
"""Issue #227, a comparator run on demand: PySINDy's sequentially thresholded least squares on
the study's analytic fixtures. PySINDy is a comparator here, never an oracle and never a
dependency of the engine: it lives in the optional `comparators` dependency group.

PySINDy fits dynamics; its optimizer is a sparse regression of a target on library columns. It
is given the same standardized, centred columns and centred teacher values the engine's
thresholding reads, the same thresholds, and the engine's ridge on its own scale (the engine adds
`ridge` to the columns' mean second moments, PySINDy `alpha` to their sums, so `alpha = ridge n`).
The comparison is support by support along the path. Fixtures with interactions (the engine
enforces heredity, PySINDy has no such rule) and with repeated columns (the engine searches one of
them) are left out, by name.

    uv run --group comparators python3 validation/scripts/sindy_effect_pysindy.py .
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from sindy_effect_common import (  # noqa: E402
    LAYER, ROOT, STLSQ, analytic_samples, must, numeric_input, oracle_design, proposal_request,
    read_json, standardized, write_json)
from sindy_effect_evidence import ENGINE_FIXTURES, SEED, draw_inputs  # noqa: E402

FIXTURES = ["linear", "power", "exponential", "saturating", "power_and_saturating",
            "correlated_inputs", "boundary", "weak", "null", "truth_absent", "nonsmooth"]
LEFT_OUT = {"interaction": "heredity", "overcomplete": "heredity", "collinear_terms": "repeated columns",
            "states": "rows in a state (the same regression as `power` on fewer rows)",
            "input_error": "the same regression as `power_and_saturating` on other inputs"}
NOISE, REPLICATES, UNITS = [0.05, 0.15], 10, 100
UNITS_OF = {"WT": "kg", "CRCL": "mL/min", "AGE": "a", "BSA": "m2"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.parse_args()
    import pysindy
    import sklearn

    rows = []
    with tempfile.TemporaryDirectory(prefix="sindy_effect_pysindy_") as scratch:
        work = Path(scratch)
        for name in FIXTURES:
            fixture = ENGINE_FIXTURES[name]
            names = [entry["input"] for entry in fixture["library"]["inputs"]]
            for noise in NOISE:
                for replicate in range(REPLICATES):
                    rng = np.random.default_rng([SEED, sorted(ENGINE_FIXTURES).index(name),
                                                 int(noise * 1000), replicate])
                    values = draw_inputs(rng, UNITS, **fixture.get("draw", {}))
                    teacher = fixture["truth"](values) + rng.normal(0.0, noise, UNITS)
                    samples = analytic_samples([numeric_input(n, UNITS_OF[n]) for n in names],
                                               [values[n] for n in names], teacher)
                    request = proposal_request(fixture["library"]["inputs"], solvers=(STLSQ,),
                                               resamples=0, seed=SEED)
                    write_json(work / "samples.json", samples)
                    write_json(work / "request.json", request)
                    must(["propose-effect", "propose", work / "samples.json", work / "request.json",
                          "--output", work / "proposal.json"])
                    proposal = read_json(work / "proposal.json")
                    labels, columns, y = oracle_design(samples, request)
                    z, centred = standardized(columns), y - y.mean()
                    for entry in proposal["solvers"][0]["path"]:
                        if entry["setting"] is None:
                            continue
                        optimizer = pysindy.STLSQ(threshold=entry["setting"],
                                                  alpha=STLSQ["ridge"] * len(y), max_iter=100,
                                                  fit_intercept=False, normalize_columns=False)
                        optimizer.fit(z, centred.reshape(-1, 1))
                        theirs = sorted(labels[k] for k in np.flatnonzero(optimizer.coef_[0]))
                        ours = None if entry["terms"] is None else sorted(entry["terms"])
                        rows.append({"fixture": name, "noise": noise, "replicate": replicate,
                                     "threshold": entry["setting"], "same_support": ours == theirs,
                                     "engine_terms": None if ours is None else len(ours),
                                     "pysindy_terms": len(theirs)})
            print(f"pysindy {name}: {sum(r['same_support'] for r in rows if r['fixture'] == name)}"
                  f"/{sum(r['fixture'] == name for r in rows)}", flush=True)
    report = {"schema_version": "mantra.effect-discovery-pysindy-comparator/v1",
              "versions": {"pysindy": pysindy.__version__, "scikit_learn": sklearn.__version__,
                           "numpy": np.__version__},
              "units": UNITS, "noise": NOISE, "replicates": REPLICATES, "thresholds": STLSQ["thresholds"],
              "ridge": STLSQ["ridge"], "fixtures": FIXTURES, "left_out": LEFT_OUT,
              "compared": len(rows), "same_support": sum(r["same_support"] for r in rows),
              "differences": [r for r in rows if not r["same_support"]]}
    evidence_provenance.stamp(report, ROOT)
    write_json(LAYER / "reports" / "pysindy.json", report)
    print(f"pysindy: {report['same_support']}/{report['compared']} path settings give the same support")


if __name__ == "__main__":
    main()
