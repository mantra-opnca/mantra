#!/usr/bin/env python3
"""Check and render the issue #105 error tables.

Reads validation/initial_state/reports/{kernel_error_table,adjoint_vs_forward}.json, written by
`MANTRA_INITIAL_STATE_TABLE_DIR=... cargo test -p mantra-engine --test initial_state_error_table`
(the same test asserts the thresholds on every `cargo test`; this script re-checks them from the
written reports so a stale or hand-edited report cannot pass), then rewrites the region of
validation/initial_state/README.md between the `error-tables` markers with the rendered tables.
Exits nonzero if any error exceeds its stated tolerance or a table is incomplete.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "initial_state"
REPORTS = BASE / "reports"
ORDERS = ["value", "gradient", "hessian", "third"]
ORDER_HEADERS = ["value", "1st", "2nd", "3rd"]
ADJOINT_LIMIT = 1e-4

kernels = json.loads((REPORTS / "kernel_error_table.json").read_text())
adjoint = json.loads((REPORTS / "adjoint_vs_forward.json").read_text())
failures = []


def sci(x):
    return "0" if x == 0 else f"{x:.1e}".replace("e-0", "e-").replace("e+0", "e+")


lines = []
lines.append("Scaled error is `|engine - oracle| / (1 + |oracle|)`, maximised over every observation and "
             "every derivative entry in the joint `[fixed_log; eta]` coordinate (absolute error in "
             "parentheses). Every kernel row carries a parameter-valued baseline; the "
             "'exactly-zero' row uses a baseline of `A0 * eta` at `eta = 0`.")
lines.append("")
lines.append("| Kernel | Scenario | Oracle | " + " | ".join(ORDER_HEADERS) + " | Entries (3rd) |")
lines.append("|---|---|---|" + "---|" * len(ORDERS) + "---|")
expected = {"one_compartment_linear", "mammillary_linear", "matrix_exponential", "generic_ode",
            "one_compartment_michaelis_menten", "one_compartment_zero_order_elimination",
            "transit_absorption_linear"}
seen = set()
for row in kernels["rows"]:
    seen.add(row["kernel"])
    cells = []
    for order in ORDERS:
        measured = row["orders"][order]
        limit = row["tolerance"][order]
        if measured["entries"] == 0:
            failures.append(f"{row['kernel']} {order}: no entries compared")
        if measured["max_scaled"] > limit:
            failures.append(f"{row['kernel']} [{row['scenario']}] {order}: "
                            f"{measured['max_scaled']:.3e} > {limit:.1e}")
        cells.append(f"{sci(measured['max_scaled'])} ({sci(measured['max_abs'])})")
    lines.append(f"| `{row['kernel']}` | {row['scenario']} | {row['oracle']} | "
                 + " | ".join(cells) + f" | {row['orders']['third']['entries']} |")
missing = expected - seen
if missing:
    failures.append(f"kernels missing from the table: {sorted(missing)}")
lines.append("")
lines.append("Tolerances are about two orders of magnitude above the errors measured when the table was "
             "built: `1e-12/1e-11/1e-10/1e-9` (value/1st/2nd/3rd) for the closed-form and Lambert-W kernels, "
             "`1e-8/1e-7/1e-6/1e-6` for the diffsol-backed `generic_ode`, whose default solver tolerance "
             "is amplified by each differentiation. `transit_absorption_linear` is measured on baseline "
             "and reset only: dose-history sensitivities (through the transit count `n`) have no "
             "independent higher-order oracle and are not part of the baseline claim.")

lines.append("")
lines.append("### Adjoint versus forward gradient")
lines.append("")
lines.append("Checkpointed adjoint gradient of the conditional NLL against the forward-mode directional "
             "derivative on a two-compartment `generic_ode` with a parameter-valued baseline in both "
             "compartments. Scaled difference is `|adjoint - forward| / (1 + |forward|)`, maximum over the "
             f"gradient coordinates (limit {ADJOINT_LIMIT:.0e}, the adjoint's own accuracy).")
lines.append("")
lines.append("| Case | What it exercises | Max scaled diff | Worst coordinate |")
lines.append("|---|---|---|---|")
required = {"baseline_only", "dose_without_reset", "full_reset_and_dose", "partial_reset_and_dose",
            "consecutive_partial_resets"}
got = set()
for case in adjoint["cases"]:
    got.add(case["case"])
    worst = max(case["coordinates"], key=lambda c: c["scaled_diff"])
    if case["max_scaled_diff"] > ADJOINT_LIMIT:
        failures.append(f"adjoint {case['case']}: {case['max_scaled_diff']:.3e} > {ADJOINT_LIMIT:.0e}")
    lines.append(f"| `{case['case']}` | {case['description']} | {sci(case['max_scaled_diff'])} | "
                 f"`{worst['coordinate']}` |")
if required - got:
    failures.append(f"adjoint cases missing: {sorted(required - got)}")
lines.append("")
lines.append("The plain-dose row is the accuracy floor of the adjoint itself (its forward pass and "
             "quadrature run at diffsol's tolerance); resets, full or partial, are no worse than it. "
             "For contrast, the earlier design that handed a reset-to-baseline to diffsol's own adjoint "
             "reset step measured ~1e-3 relative error against a finite-difference truth on the same "
             "trajectory that a plain dose reproduced to ~2e-5 (a recorded measurement from the "
             "original investigation of #105, commit 2653190; that code path no longer exists and is "
             "not regenerated here). The checkpointed adjoint therefore never passes a reset to diffsol.")

rendered = "\n".join(lines) + "\n"
readme = BASE / "README.md"
text = readme.read_text()
start, end = "<!-- error-tables:start -->", "<!-- error-tables:end -->"
if start not in text or end not in text:
    failures.append("README.md lacks the error-tables markers")
else:
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_bytes((head + start + "\n" + rendered + end + tail).encode())

if failures:
    print("initial_state error tables FAILED:")
    for failure in failures:
        print("  -", failure)
    sys.exit(1)
print(f"initial_state error tables ok: {len(kernels['rows'])} kernel rows, {len(adjoint['cases'])} adjoint cases")
