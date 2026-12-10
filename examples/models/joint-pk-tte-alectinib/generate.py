"""Writes the synthetic data of joint-pk-tte-alectinib (issue #236), independently of MANTRA.

    .venv/bin/python3 examples/models/joint-pk-tte-alectinib/generate.py --output PATH

The data come from the same model written here in closed form, with NumPy and SciPy only (it imports
nothing from MANTRA), so the example's data do not rest on the simulator it exercises:

- concentration of a one-compartment model under a zero-order input R (mg/d) from time 0:
  C_i(t) = R / CL_i * (1 - exp(-CL_i / V * t)), CL_i = CL * exp(eta_i), eta_i ~ N(0, OMEGA2);
- hazard h_i(t) = H0 * exp(BETA * (C_i(t) - 0.6)); cumulative hazard H_i(t) by adaptive quadrature;
- event time T_i solving H_i(T_i) = -ln U_i, U_i ~ U(0, 1), found by Brent's method; administrative
  censoring at the end of follow-up (FOLLOW_UP days) when H_i(FOLLOW_UP) < -ln U_i;
- trough-like concentration samples at the sampling days strictly before T_i (treatment and sampling stop
  at progression), with proportional error: y = C (1 + PROP * e), e ~ N(0, 1).

The output is deterministic for the seed and is written one record per line, as the example harness
writes events.
"""
import argparse
import json

import numpy as np
from scipy import integrate, optimize

SEED = 2365006
SUBJECTS = 30
RATE = 1200.0  # mg/d: 600 mg twice daily as a zero-order input
FOLLOW_UP = 548.0  # d (18 months)
SAMPLE_DAYS = [1.0, 7.0, 28.0, 84.0, 168.0, 336.0]
CL, V, OMEGA2, H0, BETA, PROP = 1966.0, 4016.0, 0.12, 0.0027, -3.0, 0.15
C_REF = 0.6


def concentration(t, cl):
    return RATE / cl * (1.0 - np.exp(-cl / V * t))


def cumulative_hazard(t, cl):
    value, _ = integrate.quad(lambda s: H0 * np.exp(BETA * (concentration(s, cl) - C_REF)), 0.0, t,
                              epsabs=1e-13, epsrel=1e-12, limit=200)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    output = parser.parse_args().output
    rng = np.random.default_rng(SEED)
    records, row = [], 0

    def add(record):
        nonlocal row
        record["source_row"] = row
        records.append(record)
        row += 1

    for index in range(1, SUBJECTS + 1):
        subject = f"s{index:02d}"
        cl = CL * np.exp(rng.normal(0.0, np.sqrt(OMEGA2)))
        target = -np.log(rng.uniform())
        if cumulative_hazard(FOLLOW_UP, cl) < target:
            time, event = FOLLOW_UP, False
        else:
            time = optimize.brentq(lambda t: cumulative_hazard(t, cl) - target, 0.0, FOLLOW_UP, xtol=1e-12)
            time, event = round(float(time), 4), True
        noise = rng.normal(size=len(SAMPLE_DAYS))
        add({"subject": subject, "time": 0.0, "order": 0, "kind": "dose", "administration": "iv",
             "amount": RATE * FOLLOW_UP, "duration": FOLLOW_UP})
        # The end of follow-up, which the model's simulator censors a drawn event time at.
        add({"subject": subject, "time": 0.0, "order": None, "kind": "covariate_value", "covariate": "FU",
             "value": FOLLOW_UP})
        for day, e in zip(SAMPLE_DAYS, noise):
            if day < time:
                value = float(f"{concentration(day, cl) * (1.0 + PROP * e):.6g}")
                add({"subject": subject, "time": day, "order": None, "kind": "observation", "value": value,
                     "endpoint": "CONC"})
        if event:
            add({"subject": subject, "time": time, "order": None, "kind": "observation", "value": time,
                 "endpoint": "PFS"})
        else:
            add({"subject": subject, "time": time, "order": None, "kind": "censored_observation",
                 "direction": "right", "uloq": FOLLOW_UP, "endpoint": "PFS"})

    head = {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "d", "amount": "mg", "concentration": "mg/L"},
            "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "d"},
                            "missingness": {"policy": "forbidden"}}]}
    lines = ["{"]
    for key, value in head.items():
        lines.append(f"  {json.dumps(key)}: {json.dumps(value, separators=(', ', ': '))},")
    lines.append('  "records": [')
    for i, record in enumerate(records):
        ordered = {k: record[k] for k in ("subject", "time", "order", "source_row") if k in record}
        ordered.update({k: v for k, v in record.items() if k not in ordered})
        lines.append("    " + json.dumps(ordered, separators=(", ", ": ")) + ("," if i < len(records) - 1 else ""))
    lines.append("  ]")
    lines.append("}")
    with open(output, "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
