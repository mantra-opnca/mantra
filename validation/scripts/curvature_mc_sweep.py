#!/usr/bin/env python3
"""Monte Carlo replicate-count sweep for curvature of `monte_carlo_expected_fim` (issue #48).

`python3 validation/scripts/curvature_mc_sweep.py .` runs the Michaelis-Menten multi-dose package
through `mantra geometry` with `curvature.monte_carlo_samples` in {10, 25, 50, 100, 200} at three
master seeds, plus the deterministic eta=0 expected-FIM curvature as the reference, and writes
validation/curvature_geometry/reports/mc_sweep.json.

RECORD, NOT A RECIPE: this produced the committed `mc_sweep.json` before `monte_carlo_expected_fim`
was demoted to unsupported for curvature (the sweep is why). It cannot run against the current
binary: re-running it needs `tensorial_metric_support` in crates/mantra-geometry/src/curvature.rs to
admit `MonteCarloExpectedFim` again and `curvature.monte_carlo_samples` / `monte_carlo_seed` request
fields that thread a `MonteCarloInformationConfig` through `information_decomposition`.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BIN = ROOT / "target/release/mantra"
DIR = ROOT / "validation/curvature_geometry"
MODEL = ROOT / "fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
EVENTS = ROOT / "fixtures/one_compartment_michaelis_menten_multi_dose.events.json"
SAMPLES = [10, 25, 50, 100, 200]
SEEDS = [1, 2, 3]


def geometry(tmp, tag, request):
    rpath = tmp / f"{tag}.request.json"
    rpath.write_bytes(json.dumps(request).encode())
    out = tmp / f"{tag}.json"
    t0 = time.time()
    subprocess.run([str(BIN), "geometry", MODEL, EVENTS, "--request", rpath, "--output", out],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    g = json.loads(out.read_text())
    c = g["curvature"]
    return {"tag": tag, "status": g["status"], "curvature_status": c["status"],
            "scalar_curvature": c["scalar_curvature"], "refined_scalar_curvature": c["refined_scalar_curvature"],
            "scalar_stable": c["scalar_stable"], "seconds": round(time.time() - t0, 1),
            "eigenvalues": g["spectrum"]["eigenvalues"]}


def main():
    base = json.loads((DIR / "fixtures/mm.curvature-request.json").read_text())
    base["curvature"]["geodesic_information_distance"] = None
    rows = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        det = geometry(tmp, "deterministic", base)
        for n in SAMPLES:
            for seed in SEEDS:
                req = json.loads(json.dumps(base))
                req["information_kind"] = "monte_carlo_expected_fim"
                req["curvature"]["monte_carlo_samples"] = n
                req["curvature"]["monte_carlo_seed"] = seed
                row = geometry(tmp, f"mc_{n}_{seed}", req)
                row.update(samples=n, seed=seed)
                print(row["tag"], row["status"], row["scalar_curvature"], row["seconds"], flush=True)
                rows.append(row)
    (DIR / "reports/mc_sweep.json").write_bytes(json.dumps({"deterministic": det, "monte_carlo": rows,
        "samples": SAMPLES, "seeds": SEEDS}, indent=1).encode())


if __name__ == "__main__":
    main()
