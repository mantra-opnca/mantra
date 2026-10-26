#!/usr/bin/env python3
"""Independent checks of the saddle-reset study (issue #286), from NumPy and closed forms only.

The analytic families' Hessians and minima are recomputed here: the eigenvalues at each start
(NumPy's `eigvalsh`, not the Jacobi solver the controller uses) and the closed-form minima the
escapes must reach. On S3, the objective-only second differences along the audit's witness,
which the study evaluated from parameter values with no saddle-audit code, are extrapolated to
zero step and compared with the curvature the audit read from the observed Hessian. Writes
`reports/oracle{_smoke}.json` and exits 1 when a check fails.

    python3 validation/scripts/verify_saddle_reset_oracle.py [ROOT] --mode smoke|full
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402

HESSIANS = {
    "strict_saddle": lambda x: np.diag([2.0, -2.0 + 12.0 * x[1] ** 2]),
    "positive_quadratic": lambda x: np.diag([2.0, 6.0]),
    "null_direction": lambda x: np.diag([2.0, 0.0]),
    "higher_order_saddle": lambda x: np.diag([2.0, -12.0 * x[1] ** 2 + 30.0 * x[1] ** 4]),
    "repeated_eigenvalue": lambda x: (
        (-2.0 + 4.0 * (x[0] ** 2 + x[1] ** 2)) * np.eye(2) + 8.0 * np.outer(x, x)
    ),
    "chain": lambda x: np.diag([-2.0 * (i + 1) + 12.0 * x[i] ** 2 for i in range(len(x))]),
    "orthogonal_gradient": lambda x: np.diag([2.0, -2.0 + 12.0 * x[1] ** 2]),
}


def minima(case, run):
    """The closed-form point(s) and value an escape run ends at, or None where it stays."""
    if case in ("strict_saddle", "orthogonal_gradient", "repeated_eigenvalue") and run.startswith("escape") and "replaced" not in run:
        return "ring" if case == "repeated_eigenvalue" else [(0.0, math.sqrt(0.5)), (0.0, -math.sqrt(0.5))], -0.25
    if case == "chain":
        resets = int(run.rsplit(" ", 1)[1])
        # Each reset frees the axis with the most negative remaining curvature: a = 3, 2, 1.
        freed = [2, 1, 0][:resets]
        value = -sum((a + 1) ** 2 / 4.0 for a in freed)
        return freed, value
    return None, 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "saddle_reset"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    checks = []

    def check(name, value, expected, holds):
        checks.append({"check": name, "value": value, "expected": expected, "pass": bool(holds)})

    for record in study["analytic"]:
        name = f"{record['case']} ({record['run']})"
        start = np.array(record["start"], dtype=float)
        audit = record["saddle_audit"]["audits"][0]
        reported = audit["eigenvalues"]
        if reported is not None and not record["hessian_replaced"]:
            expected = sorted(np.linalg.eigvalsh(HESSIANS[record["case"]](start)), reverse=True)
            error = max(abs(a - b) for a, b in zip(reported, expected))
            check(f"{name}: eigenvalues at the start", error, "<= 1e-12", error <= 1e-12)
        target, value = minima(record["case"], record["run"])
        final = np.array(record["final_point"], dtype=float)
        if target is None:
            error = float(np.max(np.abs(final - start)))
            check(f"{name}: the point does not move", error, "0", error == 0.0)
            continue
        if target == "ring":
            radius = float(np.linalg.norm(final))
            check(f"{name}: ends on the ring of minima |x| = 1/sqrt 2", radius, "1/sqrt 2",
                  abs(radius - math.sqrt(0.5)) <= 1e-9)
        elif record["case"] == "chain":
            expected_point = np.zeros(len(final))
            for axis in target:
                expected_point[axis] = math.sqrt((axis + 1) / 2.0)
            error = float(np.max(np.abs(np.abs(final) - expected_point)))
            check(f"{name}: ends at the stationary point the resets free", error, "<= 1e-9", error <= 1e-9)
        else:
            error = min(float(np.max(np.abs(final - np.array(t)))) for t in target)
            check(f"{name}: ends at a minimum (0, +-1/sqrt 2)", error, "<= 1e-9", error <= 1e-9)
        error = abs(record["final_value"] - value)
        check(f"{name}: final value", record["final_value"], value, error <= 1e-12)

    curvature = study["s3"]["curvature_check"]
    steps = np.array([d["step"] for d in curvature["second_differences"]])
    differences = np.array([d["second_difference"] for d in curvature["second_differences"]])
    # D(h) = lambda + c h^2 + O(h^4): fit on the four smallest steps, read the intercept.
    small = np.argsort(steps)[:4]
    design = np.column_stack([np.ones(4), steps[small] ** 2])
    (extrapolated, slope), *_ = np.linalg.lstsq(design, differences[small], rcond=None)
    reported = curvature["witness_curvature"]
    relative = abs(extrapolated - reported) / abs(reported)
    check("S3: objective-only curvature along the witness, extrapolated to zero step, vs the "
          "observed Hessian's", relative, "<= 1e-4", relative <= 1e-4)
    order = np.argsort(steps)
    errors = np.abs(differences[order] - reported)
    check("S3: the second-difference error shrinks with the step (consistent, not rounding)",
          [float(e) for e in errors], "decreasing over steps >= 0.003",
          all(errors[i] <= errors[i + 1] for i in range(1, len(errors) - 1)))
    check("S3: the witness has no component off (log KA, log KE)", curvature["other_components"],
          "<= 1e-9", curvature["other_components"] <= 1e-9)
    direction = np.array(curvature["direction"])
    check("S3: the witness is the antisymmetric direction (+-1, -+1)/sqrt 2",
          float(abs(direction[0] + direction[1])), "<= 1e-9",
          abs(direction[0] + direction[1]) <= 1e-9 and abs(abs(direction[0]) - math.sqrt(0.5)) <= 1e-9)
    profile = curvature["profile"]
    centre = curvature["centre"]
    falls = all(p["objective"] < centre for p in profile if 0 < abs(p["step"]) <= 0.5)
    check("S3: the objective falls on both sides of the start along the witness (a saddle)",
          falls, True, falls)

    references = study["s3"]["references"]
    objectives = [r["objective"] for r in references]
    spread = (max(objectives) - min(objectives)) / min(objectives)
    check("S3: the independent reference fits agree on the minimum", spread, "<= 1e-9", spread <= 1e-9)
    twins = sorted((round(r["KA"], 6), round(r["KE"], 6)) for r in references)
    check("S3: the references include both flip-flop twins (KA and KE exchanged)",
          [list(t) for t in twins], "both orders",
          any(abs(a[0] - b[1]) <= 1e-6 * a[0] and abs(a[1] - b[0]) <= 1e-6 * a[1]
              for a in twins for b in twins))

    report = {
        "schema": "mantra.validation.saddle-reset-oracle/v1",
        "mode": args.mode,
        "checks": checks,
        "passed": all(c["pass"] for c in checks),
        "extrapolated_curvature": float(extrapolated),
    }
    stamp(report, Path(args.root))
    path = report_path(layer / "reports", "oracle", args.mode)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    failed = [c for c in checks if not c["pass"]]
    for c in failed:
        print(f"FAIL {c['check']}: {c['value']} (expected {c['expected']})", file=sys.stderr)
    print(f"wrote {path}: {len(checks) - len(failed)} of {len(checks)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
