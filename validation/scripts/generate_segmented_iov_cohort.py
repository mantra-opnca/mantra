#!/usr/bin/env python3
"""The segmented IOV scaling cohort (issue #293): 300 subjects of the calibration study's base
design, simulated by that study's own generative model (`segmented_iov_calibration.simulate`, numpy's
RNG, never MANTRA's simulator), with the model, segmentation request and truth beside it.

Writes `validation/large_scale/fixtures/segmented_iov_cohort.{model,events,segmentation-request,
truth}.json`; `crates/mantra-fit/examples/segmented_iov_scaling.rs` reads them.

    python3 validation/scripts/generate_segmented_iov_cohort.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segmented_iov_calibration import (  # noqa: E402
    BASE_LAW, REQUEST, SCENARIOS, START, model, segmented_level, simulate)

SUBJECTS = 300
SEED = 20261205


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    fixtures = root / "validation/large_scale/fixtures"
    truth_values = SCENARIOS["base"]
    events, _, truth = simulate(truth_values, SEED, SUBJECTS)
    documents = {
        "model": model(START, segmented_level(BASE_LAW, False)),
        "events": events,
        "segmentation-request": REQUEST,
        "truth": {"schema": "mantra.validation.segmented-iov-cohort-truth/v1", "issue": 293,
                  "seed": SEED, "subjects": SUBJECTS, "values": truth_values, "start": START,
                  "segmentations": truth},
    }
    for name, document in documents.items():
        path = fixtures / f"segmented_iov_cohort.{name}.json"
        if name == "events":
            # One record per line: a reviewable diff for a large document.
            head = {k: v for k, v in document.items() if k != "records"}
            text = json.dumps(head, indent=2)[:-2] + ',\n  "records": [\n' + ",\n".join(
                "    " + json.dumps(r) for r in document["records"]) + "\n  ]\n}\n"
        else:
            text = json.dumps(document, indent=2) + "\n"
        path.write_bytes(text.encode())
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
