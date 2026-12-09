"""Writes this example's data: `python3 generate.py --output PATH` (deterministic; standard library only).

`mantra simulate` draws a `weibull_ph` event time exactly, but the library's generator applies only a
left-censoring (LLOQ) rule, so administrative right censoring at the end of follow-up is applied here.
The event times are drawn by this script from the model's generating values (written out below), by
inversion: with E ~ Exp(1), T = (E / lambda_i)^(1/k) has S(t) = exp(-lambda_i t^k).

Design: 120 subjects, 30 per arm (placebo, 100, 200 and 400 mg once daily); each subject's CL and V
are covariates (individual estimates of an earlier PK analysis), drawn once from a fixed seed.
Follow-up ends at 364 days: an event after that is written as a right-censored record (uloq 364).

With `--design` it writes the follow-up design instead (followup-design.events.json): the same subjects,
every record right-censored at 364 d. `mantra simulate` on it draws each event time from the model and
reports a draw within follow-up as observed and one beyond it as censored: administrative censoring by
the simulator itself, which the `simulate` workflow shows.
"""
import argparse
import json
import math
import random

# Generating values: the package's own (model.json).
LAMBDA0 = 0.0004   # d^-K
BETA = 0.48        # L/(mg.d), per unit of AUC_ss
K = 1.3
FOLLOW_UP = 364.0  # d (52 weeks)
ARMS = [0.0, 100.0, 200.0, 400.0]
PER_ARM = 30


def build(design=False):
    rng = random.Random(2361106)
    records = []
    row = 0
    for arm_index, dose in enumerate(ARMS):
        for k in range(PER_ARM):
            subject = f"s{arm_index * PER_ARM + k + 1:03d}"
            cl = round(120.0 * math.exp(rng.gauss(0.0, 0.3)), 3)
            v = round(50.0 * math.exp(rng.gauss(0.0, 0.2)), 2)
            for cov, value in (("DOSE", dose), ("CLI", cl), ("VI", v)):
                records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row,
                                "kind": "covariate_value", "covariate": cov, "value": value})
                row += 1
            lam = LAMBDA0 * math.exp(BETA * dose / cl)
            t = (rng.expovariate(1.0) / lam) ** (1.0 / K)
            record = {"subject": subject, "time": 0.0, "order": None, "source_row": row}
            if design or t > FOLLOW_UP:
                record.update({"kind": "censored_observation", "direction": "right", "uloq": FOLLOW_UP})
            else:
                record.update({"kind": "observation", "value": float(f"{t:.6g}")})
            record["endpoint"] = "AE_ONSET"
            records.append(record)
            row += 1
    numeric = lambda i, u, lo, hi: {"id": i, "value": {"type": "numeric", "unit": u, "lower": lo, "upper": hi},
                                     "missingness": {"policy": "forbidden"}}
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "d", "amount": "mg", "concentration": "mg/L"},
            "covariates": [numeric("DOSE", "mg", 0.0, 1000.0), numeric("CLI", "L/d", 10.0, 1200.0),
                           numeric("VI", "L", 5.0, 500.0)],
            "records": records}


def dump(document):
    """One record per line, as examples/tools/examples.py writes events."""
    lines = ["{"]
    items = list(document.items())
    for index, (key, value) in enumerate(items):
        comma = "," if index < len(items) - 1 else ""
        if key == "records":
            lines.append('  "records": [')
            for r_index, record in enumerate(value):
                lines.append("    " + json.dumps(record, separators=(", ", ": ")) + ("," if r_index < len(value) - 1 else ""))
            lines.append("  ]" + comma)
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, separators=(', ', ': '))}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--design", action="store_true",
                        help="write the follow-up design instead: every subject's record right-censored at "
                             "364 d, for `mantra simulate` (followup-design.events.json)")
    arguments = parser.parse_args()
    with open(arguments.output, "w") as handle:
        handle.write(dump(build(design=arguments.design)))
