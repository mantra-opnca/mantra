#!/usr/bin/env python3
"""Independent data generator for the sampling-design simulation-estimation (issue #45).

mantra's own stochastic simulator generates the replicates in the main simulation-estimation, so
that stage cannot catch a shared simulator error. This script draws replicate datasets with numpy
from the closed-form one-compartment oral concentration (no mantra code, no sympy): CL_i = CL
exp(eta), eta ~ N(0, omega^2), y = C(t; CL_i, V, Ka) + sigma * z. It writes them for the baseline
and the analytical-optimum schedules of validation/design_sampling/reports/oracle.json, and a Rust
test fits them with mantra and compares the recovery with the mantra-simulated one.

Writes validation/design_sampling/reports/independent_generator.json.
"""
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
N, DOSE, SIGMA, OMEGA2 = 24, 100.0, 0.25, 0.04
CL, V, KA = 4.0, 20.0, 1.2
REPLICATES, SEED = 200, 20260930

oracle = json.loads((ROOT / "validation/design_sampling/reports/oracle.json").read_text())["oral_k3"]
schedules = {"baseline": oracle["baseline_times"], "optimum": oracle["optimum_times"]}


def conc(t, cl):
    k = cl / V
    return DOSE * KA / (V * (KA - k)) * (np.exp(-k * t) - np.exp(-KA * t))


rng = np.random.default_rng(SEED)
out = {"seed": SEED, "subjects": N, "replicates": REPLICATES, "schedules": {}}
for label, times in schedules.items():
    t = np.array(times)
    reps = []
    for _ in range(REPLICATES):
        eta = rng.normal(0.0, np.sqrt(OMEGA2), size=N)
        y = conc(t[None, :], (CL * np.exp(eta))[:, None]) + SIGMA * rng.normal(size=(N, len(t)))
        reps.append(y.reshape(-1).tolist())  # subject-major, then observation slot
    out["schedules"][label] = {"times": list(times), "observations": reps}
p = ROOT / "validation/design_sampling/reports/independent_generator.json"
p.write_bytes((json.dumps(out) + "\n").encode())
print(f"independent generator: {REPLICATES} replicates x {len(schedules)} schedules -> {p}")
