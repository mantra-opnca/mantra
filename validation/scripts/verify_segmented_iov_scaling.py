#!/usr/bin/env python3
"""Assert what the segmented IOV scaling sections state (issue #293): `validation/parallel/README.md`
section 6b, `validation/large_scale/README.md` section 4b and `validation/optimizer_scaling/README.md`
section 6, from `validation/parallel/reports/segmented_iov_scaling[_memory].json`.

    python3 validation/scripts/verify_segmented_iov_scaling.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_segmented_iov_scaling import amdahl  # noqa: E402

# The criterion is serial seconds, as in validation/parallel: the first run (at 7c392baa's
# successor, 14 threads on this machine) fitted 0.029 s; the bound allows half again over it, a
# margin for a machine that is not quiet, and catches a new serial section or new contention.
SERIAL_TIME_BOUND_S = 0.045


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    reports = root / "validation/parallel/reports"
    report = json.loads((reports / "segmented_iov_scaling.json").read_text())
    memory = json.loads((reports / "segmented_iov_scaling_memory.json").read_text())
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    # Bitwise: every number of the closure, and the fit, the same at every thread count.
    for row in report["closure_sweep"]:
        check(row["max_abs_difference_from_one_thread"] == 0.0,
              f"{row['threads']} threads: the closure differs from one thread")
    check(report["fit_bitwise_identical"], "the fit differs between one thread and every thread")
    serial, _ = amdahl(report["closure_sweep"])
    check(serial <= SERIAL_TIME_BOUND_S, f"Amdahl serial time {serial:.3f} s over {SERIAL_TIME_BOUND_S}")
    # The fit converges, below the objective at the truth, and recovers it.
    truth = report["truth"]
    for fit in report["fits"]:
        check(fit["converged"], f"the fit on {fit['threads']} threads did not converge")
        check(fit["objective"] <= report["objective_at_truth"],
              f"the fit's objective {fit['objective']} is above the truth's {report['objective_at_truth']}")
        for key, tolerance in (("CL", 0.05), ("V", 0.05), ("SIGMA_ADD", 0.05), ("omega2", 0.2),
                               ("pi2", 0.2)):
            error = abs(fit["estimates"][key] - truth[key]) / truth[key]
            check(error <= tolerance, f"{key} off by {error:.3f}")
    # The cost by the number of segmentations, as section 6 states it.
    cost = report["cost_by_segmentations"]
    counts = [row["segmentations"] for row in cost]
    per = [row["per_segmentation_ms"] for row in cost]
    check(max(counts) == 73500 and min(counts) == 1200, f"segmentation counts {min(counts)}..{max(counts)}")
    check(max(per) / min(per) < 3.0, f"the time per segmentation rises {max(per) / min(per):.2f}-fold")
    check(memory["closure"]["peak_incremental_bytes"] > 0 and memory["fit"]["peak_incremental_bytes"] > 0,
          "no peak heap measured")
    if failures:
        print("segmented IOV scaling:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("segmented IOV scaling: every stated claim holds")


if __name__ == "__main__":
    main()
