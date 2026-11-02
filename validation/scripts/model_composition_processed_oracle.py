#!/usr/bin/env python3
"""Issue #317: the scipy oracle of `validation/model_composition/` section 6.

Reads `reports/processed_oracle.json` (written by the `model_composition_processed_oracle`
example) and recomputes, sharing nothing with the engine, every subject's processed value at the
typical effects and at the report's fixed point, its derivatives in the effects (a fourth-order
central difference of the scipy value), and every prediction of the first subject. The scipy
system and its processed values are `model_composition_processed_generate.simulate`: dense
`solve_ivp`, `quad`, `brentq` and `minimize_scalar`.

Writes `reports/processed_reference.json`; with `--check`, fails unless every comparison is
within its tolerance.

Usage: model_composition_processed_oracle.py ROOT [--check]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_composition_processed_generate as truth  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ".")
REPORTS = ROOT / "validation/model_composition/reports"
VALUE_TOLERANCE = 1e-6
DERIVATIVE_TOLERANCE = 1e-5
STEP = 1e-3

# Which of scipy's effects (CL, V, the downstream or response effect, the clinical effect, the
# dose lag) an engine effect is, by the end of its name.
SLOTS = {"ETA_CL": 0, "ETA_V": 1, "ETA_AUC50": 2, "ETA_EC50R": 2, "ETA_IC50": 2, "ETA_TB50": 3,
         "ETA_ALAG": 4}


def scipy_eta(eta_ids, eta):
    out = [0.0, 0.0, 0.0, 0.0, 0.0]
    for name, value in zip(eta_ids, eta):
        out[SLOTS[name.rsplit(".", 1)[1]]] = value
    return out


def dose_times(name, subject):
    events = json.loads((ROOT / f"validation/model_composition/fixtures/{name}.events.json")
                        .read_text())
    return sorted(r["time"] for r in events["records"]
                  if r["subject"] == subject and r["kind"] == "dose")


def value(name, eta, doses):
    return truth.simulate(name, eta, doses)[1]


def relative(a, b, scale=None):
    scale = max(abs(b), 1e-12) if scale is None else max(scale, 1e-12)
    return abs(a - b) / scale


def main() -> None:
    check = "--check" in sys.argv[1:]
    report = json.loads((REPORTS / "processed_oracle.json").read_text())
    rows = []
    for case in report["cases"]:
        name = case["composition"]
        ids, point = case["eta_ids"], case["eta_point"]
        worst = {"typical": 0.0, "at_point": 0.0, "derivative": 0.0, "prediction": 0.0}
        for entry in case["values"]:
            doses = dose_times(name, entry["subject"])
            typical = value(name, scipy_eta(ids, [0.0] * len(ids)), doses)
            moved = value(name, scipy_eta(ids, point), doses)
            worst["typical"] = max(worst["typical"], relative(entry["typical"], typical))
            worst["at_point"] = max(worst["at_point"], relative(entry["at_point"], moved))
            if entry["subject"] in ("S01", "S02", "S03"):
                for k, exact in enumerate(entry["eta_derivatives"]):
                    def shifted(h, k=k):
                        eta = list(point)
                        eta[k] += h
                        return value(name, scipy_eta(ids, eta), doses)
                    fd = (shifted(-2 * STEP) - 8 * shifted(-STEP) + 8 * shifted(STEP)
                          - shifted(2 * STEP)) / (12 * STEP)
                    worst["derivative"] = max(worst["derivative"],
                                              relative(exact, fd, max(abs(fd), abs(moved))))
        doses = dose_times(name, "S01")
        sweep = []
        for entry in case["sweep"]:
            eta = [0.0] * len(ids)
            eta[0] = entry["eta"]
            sweep.append({"eta": entry["eta"], "scipy": value(name, scipy_eta(ids, eta), doses)})
            worst["typical"] = max(worst["typical"], relative(entry["value"], sweep[-1]["scipy"]))
        for label, eta in (("typical", [0.0] * len(ids)), ("at_point", point)):
            observed, _, _, (_, v) = truth.simulate(name, scipy_eta(ids, eta), doses)
            for prediction in case["first_subject"][label]:
                endpoint = prediction["endpoint"].rsplit(".", 1)[1]
                expected = truth.observations(name, observed, v, prediction["time"])[endpoint]
                worst["prediction"] = max(worst["prediction"],
                                          relative(prediction["prediction"], expected,
                                                   max(abs(expected), 1.0)))
        worst = {k: float(v) for k, v in worst.items()}
        passed = bool(worst["typical"] <= VALUE_TOLERANCE and worst["at_point"] <= VALUE_TOLERANCE
                  and worst["derivative"] <= DERIVATIVE_TOLERANCE
                  and worst["prediction"] <= VALUE_TOLERANCE)
        rows.append({"composition": name, "processed": case["processed"],
                     "subjects": len(case["values"]), "sweep": sweep,
                     "max_relative_gap": worst, "passed": passed})
        print(f"{name}: {worst} {'ok' if passed else 'FAILED'}")
    out = {"issue": 317, "description": "Section 6's processed values, derivatives and "
           "predictions against scipy", "tolerances": {"value": VALUE_TOLERANCE,
                                                        "derivative": DERIVATIVE_TOLERANCE},
           "rows": rows}
    (REPORTS / "processed_reference.json").write_bytes((json.dumps(out, indent=2) + "\n").encode())
    if check and not all(row["passed"] for row in rows):
        raise SystemExit("a processed value disagrees with the scipy oracle")


if __name__ == "__main__":
    main()
