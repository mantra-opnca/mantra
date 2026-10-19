#!/usr/bin/env python3
"""The five declared information operators on the canonical oral fixture (issue #174).

Runs `mantra information` once per operator kind on `fixtures/one_compartment_oral.model.json` with
`fixtures/one_compartment_oral.events.json`, at the model's initial point, and writes
`validation/information/reports/information_metrics.json`: each operator's full matrix, its
diagonal and the factorization status the CLI reports. It is the source of the table in section 2
of `validation/information/README.md` (`validation/scripts/render_information.py`).

The Monte Carlo operator runs with the CLI's own defaults, written out here so the report states
them: 50 replicates, seed 20260904. Needs the release binary; takes a few seconds.

    python3 validation/scripts/information_metrics.py [ROOT]
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
MODEL = "fixtures/one_compartment_oral.model.json"
EVENTS = "fixtures/one_compartment_oral.events.json"
OUT = ROOT / "validation" / "information" / "reports" / "information_metrics.json"
SAMPLES = 50
SEED = 20260904
# (CLI kind, label on the page), in the page's row order.
KINDS = [
    ("individual_expected_fim_at_eta_zero", "Expected at $\\eta=0$"),
    ("conditional_gauss_newton", "Conditional Gauss-Newton"),
    ("population_observed_hessian", "Population Observed Hessian"),
    ("subject_score_outer_product", "Subject Score OPG"),
    ("monte_carlo_expected_fim", "Monte Carlo Expected FIM"),
]


def subject_count():
    document = json.loads((ROOT / EVENTS).read_text())
    return len({record.get("subject") or record.get("subject_id") for record in document["records"]})


def main():
    metrics = []
    parameters = None
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch) / "information.json"
        for kind, label in KINDS:
            output.unlink(missing_ok=True)
            run = subprocess.run(
                [
                    str(ROOT / "target" / "release" / "mantra"),
                    "information",
                    MODEL,
                    EVENTS,
                    "--kind",
                    kind,
                    "--samples",
                    str(SAMPLES),
                    "--seed",
                    str(SEED),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            if run.returncode != 0:
                sys.exit(f"mantra information --kind {kind} failed:\n{run.stderr}")
            matrix = json.loads(output.read_text())
            if parameters is None:
                parameters = matrix["parameters"]
            elif parameters != matrix["parameters"]:
                sys.exit(f"{kind}: parameters {matrix['parameters']} differ from {parameters}")
            values = matrix["values"]
            metrics.append(
                {
                    "kind": kind,
                    "label": label,
                    "chart": matrix["chart"],
                    "expectation": matrix["expectation"],
                    "random_effect_treatment": matrix["random_effect_treatment"],
                    "factorization_status": matrix["factorization_status"],
                    "diagonal": [values[i][i] for i in range(len(values))],
                    "values": values,
                }
            )
            print(kind, metrics[-1]["diagonal"], metrics[-1]["factorization_status"], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(
        (json.dumps(
            {
                "model": MODEL,
                "events": EVENTS,
                "subjects": subject_count(),
                "parameters": parameters,
                "monte_carlo": {"samples": SAMPLES, "seed": SEED},
                "metrics": metrics,
            },
            indent=1,
        )
        + "\n").encode()
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
