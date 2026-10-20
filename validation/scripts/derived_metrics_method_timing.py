#!/usr/bin/env python3
"""Stage 4 gate for issue #64: `ode_output_integral` against the common `adaptive_probe` path.

`python3 validation/scripts/derived_metrics_method_timing.py .` (binary: $MANTRA_BIN or
./target/release/mantra). For every `method_group` in `cases.json` (two cases with identical model, scenario, metrics and latent
draws, differing only in `numerics.integration_method`) it compares the two methods' reports value by value (same model, scenario
and latent draws, so any difference is quadrature) and times only the CLI runs of the pair, best of
`REPEATS`, wall clock. Writes `validation/derived_metrics/reports/method_comparison.json`.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPEATS = 5
TOLERANCE = 1e-5


def run(binary, root, case, output):
    subprocess.run(
        [binary, "metrics", case["model"], case["events"], case["request_path"],
         *case.get("cli_args", []), "--output", str(output)],
        check=True, cwd=root, stdout=subprocess.DEVNULL)


def best_seconds(binary, root, case, scratch):
    best = float("inf")
    for _ in range(REPEATS):
        started = time.perf_counter()
        run(binary, root, case, scratch)
        best = min(best, time.perf_counter() - started)
    return best


def metric_values(report):
    out = {}
    for result in report["results"]:
        for m in result["metrics"]:
            out[(result["subject"], m["id"])] = (m["status"], m.get("value"), m["certificate"]["evaluations"])
    for summary in report.get("population_summaries", []):
        for key in ("mean", "q05", "q50", "q95"):
            if key in summary:
                out[("summary:" + summary["subject"], summary["metric_id"] + ":" + key)] = (
                    "ok", summary[key], 0)
    return out


def main(root):
    root = Path(root)
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    cases = {c["id"]: c for c in json.loads(
        (root / "validation/derived_metrics/fixtures/cases.json").read_text())["cases"]}
    groups = {}
    for case in cases.values():
        if "method_group" in case:
            groups.setdefault(case["method_group"], {})[case["method"]] = case["id"]
    pairs = [(g["adaptive_probe"], g["ode_output_integral"]) for g in groups.values()]
    scratch = root / "validation/derived_metrics/reports/.timing_scratch.json"
    rows = []
    for probe_id, output_id in pairs:
        probe_case, output_case = cases[probe_id], cases[output_id]
        probe = json.loads((root / probe_case["report_path"]).read_text())
        output = json.loads((root / output_case["report_path"]).read_text())
        a, b = metric_values(probe), metric_values(output)
        shared = sorted(k for k in a if k in b and k[1].split(":")[0] in
                        {k2[1].split(":")[0] for k2 in b})
        shared = [k for k in shared if a[k][1] is not None and b[k][1] is not None]
        worst = 0.0
        for key in shared:
            worst = max(worst, abs(a[key][1] - b[key][1]) / max(1.0, abs(a[key][1])))
        probe_time = best_seconds(binary, root, probe_case, scratch)
        output_time = best_seconds(binary, root, output_case, scratch)
        rows.append({
            "probe_case": probe_id, "output_case": output_id, "compared_values": len(shared),
            "max_relative_difference": worst, "tolerance": TOLERANCE,
            "probe_seconds": probe_time, "output_seconds": output_time,
            "passed": bool(shared) and worst <= TOLERANCE,
        })
    scratch.unlink(missing_ok=True)
    (root / "validation/derived_metrics/reports/method_comparison.json").write_bytes(
        (json.dumps(rows, indent=1) + "\n").encode())
    for row in rows:
        print("%-38s vs %-38s max rel diff %.2e  %.3fs -> %.3fs%s" % (
            row["probe_case"], row["output_case"], row["max_relative_difference"],
            row["probe_seconds"], row["output_seconds"], "" if row["passed"] else "  FAIL"))
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
