#!/usr/bin/env python3
"""Which diffsol closure the first-order solve's tape passes come from (issue #256, gate D stage 3).

Usage: generic_ode_first_order_closures.py REPO_ROOT TAG LABEL SAMPLE_FILE [SAMPLE_FILE ...]
       SAMPLE_FILE = CASE=PATH  (a raw macOS `sample(1)` output of one `rtr` fit, from generic_ode_speed_profile.py --keep-sample)

diffsol's native sensitivity solve calls three mantra closures, each of which is one `generic_ode` tape pass over
`ForwardValue`s: `rhs` (width 0, the value), `jac` (width 1, a Jacobian-vector product `J v`) and `sens` (width 1,
`df/dp . v`; since stage 3 one width-d pass per state, `FirstOrderSensColumns::try_column`). Closures are inlined into
diffsol's `ParameterisedOp<ClosureWithSens>` frames, so each tape pass is attributed to the nearest enclosing frame whose symbol
names `call_inplace` (rhs), `jac_mul_inplace` (jac), `sens_mul_inplace` (sens, one call per coordinate) or `try_column`
(sens, batched). Only samples under a first-order `solve_dense_sensitivities` frame count.

Writes validation/generic_ode_speed/reports/first_order_closures_<TAG>.json: per case the tape-pass samples by closure,
their shares, and the share of the first-order solve's own samples that is tape passes. Shares are good to a few points
(`sample` is a statistical profiler); absolute sample counts from different builds are not a speed comparison.
"""
import collections
import json
import re
import sys
from pathlib import Path

root, tag, label, *files = sys.argv[1:]
NODE = re.compile(r"^([ +!:|]*?)(\d+) (\S+)")
CLOSURE = re.compile(r"(call_inplace|jac_mul_inplace|sens_mul_inplace|try_column)")
NAMES = {"call_inplace": "rhs", "jac_mul_inplace": "jac", "sens_mul_inplace": "sens (one call per coordinate)",
         "try_column": "sens (batched columns)"}


def attribute(path):
    lines = Path(path).read_text().splitlines()
    end = next(k for k, line in enumerate(lines) if line.startswith("Sort by top of stack"))
    stack, by_closure, first_solve = [], collections.Counter(), 0
    in_solve_depth = None
    for k in range(end):
        m = NODE.match(lines[k])
        if not m:
            continue
        depth, count, name = len(m[1]), int(m[2]), m[3]
        while stack and stack[-1][0] >= depth:
            stack.pop()
        stack.append((depth, name))
        names = [n for _, n in stack]
        is_solve = lambda s: "solve_dense_sensitivities" in s and "SensitivitiesOdeSolverMethod" in s
        if not any(is_solve(n) for n in names):
            continue
        if is_solve(name) and not any(is_solve(n) for n in names[:-1]):
            first_solve += count
        if "ode_tape_forward" in name and "ForwardValue" in name:
            for ancestor in reversed(names[:-1]):
                if "ode_tape_forward" in ancestor:
                    continue
                found = CLOSURE.search(ancestor)
                if found:
                    by_closure[NAMES[found[1]]] += count
                    break
            else:
                by_closure["unattributed"] += count
    tape = sum(by_closure.values())
    return {
        "first_order_solve_samples": first_solve,
        "tape_pass_samples": tape,
        "tape_share_of_first_order_solve": tape / first_solve if first_solve else None,
        "tape_samples_by_closure": dict(by_closure),
        "tape_share_by_closure": {k: v / tape for k, v in by_closure.items()} if tape else {},
    }


cases = {}
for spec in files:
    case, path = spec.split("=", 1)
    cases[case] = attribute(path)
report = {"issue": 256, "label": label, "optimizer": "rtr", "method": __doc__.strip().splitlines()[0], "cases": cases}
out = Path(root) / "validation/generic_ode_speed/reports" / f"first_order_closures_{tag}.json"
out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
for case, r in cases.items():
    print(case, f"first-order solve {r['first_order_solve_samples']} samples, tape {100 * (r['tape_share_of_first_order_solve'] or 0):.0f}%:",
          ", ".join(f"{k} {100 * v:.0f}%" for k, v in r["tape_share_by_closure"].items()))
