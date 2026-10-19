#!/usr/bin/env python3
"""Independent Python profile optimizer (issue #65, completion item 9).

`python3 validation/scripts/explore_oracle.py .` re-profiles `log_CL` of the simple population fixture with a
profile optimizer that shares nothing with `mantra-explore`: SciPy L-BFGS-B (a different algorithm,
line search and stopping rule from the Rust finite-difference BFGS), started cold from the anchor at every
grid value (not warm-started along the grid), working on the model *package* rather than on chart coordinates
inside the engine. It builds the natural-scale model JSON from the chart vector itself (log for positive
parameters, `omega = L L^T` with `L` the log-diagonal Cholesky factor) and obtains each objective value from
`mantra evaluate-population`, so what is shared is only the Laplace objective being profiled; the optimizer, the
chart-to-model map, the start, the stopping rule and the failure handling are all independent. Agreement with the
Rust profile at every checked grid point, including that Python never finds a *lower* value, would fail under a
profile that stopped early or held a nuisance coordinate.
Writes validation/explore/profile_oracle.md.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
FIX, ASSETS = DIR / "fixtures", DIR / "assets"
BIN = ROOT / "target/release/mantra"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-oracle-"))
CHECK = (0, 3, 6, 9, 12)

# Rust profile (the thing under test), through the bundle path for the point table.
bundle, out = TMP / "bundle", TMP / "report.json"
for args in (["explore", FIX / "simple.model.json", FIX / "simple.events.json", FIX / "cl_profile.request.json",
              "--bundle", bundle, "--output", out], ["verify-bundle", bundle]):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, capture_output=True)
report = json.loads(out.read_text())
rust = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
labels = report["coordinate_labels"]
anchor = np.array(report["anchor"]["coordinates"])

base = json.loads((FIX / "simple.model.json").read_text())
LAB = {l: i for i, l in enumerate(labels)}
CALLS = 0


def model_from_chart(x):
    m = json.loads(json.dumps(base))
    sm = m["scientific_model"]
    val = {"CL": np.exp(x[LAB["log_CL"]]), "V": np.exp(x[LAB["log_V"]]), "Ka": np.exp(x[LAB["log_Ka"]]),
           "SIGMA_ADD": np.exp(x[LAB["log_SIGMA_ADD"]]), "SIGMA_PROP": np.exp(x[LAB["log_SIGMA_PROP"]])}
    for p in sm["parameters"]:
        p["value"] = float(val[p["id"]])
    L = np.zeros((3, 3))
    for i in range(3):
        for j in range(i + 1):
            v = x[LAB[f"omega_log_cholesky_{i}_{j}"]]
            L[i, j] = np.exp(v) if i == j else v
    sm["random_effects"][0]["covariance"] = (L @ L.T).tolist()
    return m


def objective(x):
    global CALLS
    CALLS += 1
    path = TMP / "m.json"
    path.write_bytes(json.dumps(model_from_chart(x)).encode())
    r = subprocess.run([str(BIN), "evaluate-population", str(path), str(FIX / "simple.events.json")],
                       capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        return 1e10  # the oracle's own failure policy: an unevaluable point is rejected by the line search
    return json.loads(r.stdout)["objective"]


# Round trip: the Python chart-to-model map reproduces the engine's anchor objective.
rt = abs(objective(anchor) - report["anchor"]["value"])
assert rt < 1e-9, f"chart-to-model map disagrees with the engine at the anchor: {rt}"

free = [i for i, l in enumerate(labels) if l != "log_CL"]
rows, worst, lower = [], 0.0, float("inf")
for k in CHECK:
    pt = rust[k]
    cl = pt["axis_values"][0]
    calls0 = CALLS

    def f(z, cl=cl):
        x = anchor.copy()
        x[LAB["log_CL"]] = cl
        x[free] = z
        return objective(x)

    res = minimize(f, anchor[free], method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-8})
    diff = res.fun - pt["value"]
    worst = max(worst, abs(diff))
    lower = min(lower, diff)
    rows.append((k, cl, pt["value"], res.fun, diff, res.nit, CALLS - calls0, res.success))
assert worst < 1e-4, f"Python profile optimizer disagrees with the Rust profile: {worst}"
assert lower > -1e-5, f"Python found a lower profile value than Rust: {lower}"

style.use()
fig, ax = plt.subplots(figsize=(7, 4))
x = [r[1] for r in rows]
ax.plot([p["axis_values"][0] for p in rust], [p["value"] for p in rust], "o-", color=style.TEAL, label="mantra explore profile")
ax.plot(x, [r[3] for r in rows], "o", mfc="none", mec=style.PINK, ms=12, label="independent SciPy L-BFGS-B")
ax.set_xlabel("log CL (chart coordinate)")
ax.set_ylabel("profile NLL")
ax.legend()
fig.tight_layout()
fig.savefig(ASSETS / "profile_oracle.png", dpi=140)

table = "\n".join(f"| {k} | {cl:.4f} | {a:.8f} | {b:.8f} | {d:+.2e} | {it} | {n} | {ok} |"
                  for k, cl, a, b, d, it, n, ok in rows)
(DIR / "profile_oracle.md").write_bytes(f"""# Independent profile optimizer (issue #65, item 9)

Generated by `python3 validation/scripts/explore_oracle.py .` (`just explore`); do not edit by hand.

The Rust profile of `log_CL` (13 grid points, ten nuisance coordinates re-optimized) is re-derived at five grid
points by a profile optimizer that shares only the objective with `mantra-explore`: SciPy L-BFGS-B, a different
algorithm, line search and stopping rule; a cold start from the anchor at each point instead of the Rust warm start
along the grid; its own chart-to-model map (log parameters, `omega = L L^T` from the log-diagonal Cholesky factor,
written as natural-scale model JSON); objective values from `mantra evaluate-population`. The chart-to-model map
reproduces the engine's anchor objective to {rt:.1e}.

Max |difference| = {worst:.2e}; smallest (Python - Rust) = {lower:+.2e} (a negative value beyond 1e-5 would mean
the Rust profile stopped above the true profile).

| grid k | log CL | Rust profile NLL | SciPy profile NLL | difference | SciPy iterations | objective calls | SciPy success |
|---|---|---|---|---|---|---|---|
{table}

![profile oracle](assets/profile_oracle.png)

Not independent: the Laplace objective itself (checked against the reference oracles elsewhere under `validation/`).
""".encode())
shutil.rmtree(TMP)
print("profile oracle OK; worst", worst, "lower", lower)
