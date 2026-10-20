#!/usr/bin/env python3
"""MANTRA's optional grid factor against FeRx's own `n_agq` values (issue #252). Usage: agq_factor_audit.py REPO_ROOT

FeRx scales its adaptive grid by `L_H^-T` (`H = L_H L_H^T`); MANTRA's default is the lower Cholesky factor of `H^-1`. The two are
different finite-n objectives, so their values differ at the same node count (`agq_factor_convention.py` shows that a numpy grid with
each factor reproduces each tool). This is the end-to-end version: MANTRA itself, run with `MANTRA_AGQ_GRID_FACTOR=
inverse_transpose_cholesky` (the `--agq-grid-factor` option) at the identical parameters and conditional modes as the committed FeRx
audit, against the *committed* FeRx numbers and oracle (`validation/ferx/reports/agq_audit.json`), so FeRx is not re-run.

If the orientation explains the whole MANTRA-vs-FeRx difference, MANTRA with the option must agree with FeRx's value to the
precision of the two Hessians (FeRx and MANTRA both use the exact one here), and MANTRA's default must not.

Needs `cargo build --release -p mantra-api --example ferx_fixed_point`. Writes validation/agq/reports/factor_audit.json.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
sys.argv = ["agq_factor_audit", str(root)]
import run_ferx_fixed_point as R  # noqa: E402

R.root = root
ferx = root / "validation/ferx"
audit = {(r["case"], r["point"]): r for r in json.loads((ferx / "reports/agq_audit.json").read_text())["results"]}
os.environ["MANTRA_AGQ_NODES"] = "1,3,5,9"
os.environ["MANTRA_AGQ_GRID_FACTOR"] = "inverse_transpose_cholesky"
CASES = {"one_cpt_iv_bolus": 2, "warfarin_laplace": 3, "mm_oral_ode": 2}
rows = []
for case_name, qdim in CASES.items():
    case = ferx / "cases" / case_name
    mapping = json.loads((case / "mapping.json").read_text())
    template = json.loads((case / "mantra/model.template.json").read_text())
    base = next(p for p in json.loads((case / "points.json").read_text()) if p["id"] == "init_mode")
    R.MAPPING = mapping
    for label, omega_factor, sigma_factor in (("init", 1.0, 1.0), ("wide_omega", 4.0, 1.0), ("weak_data", 4.0, 10.0)):
        reference = audit[(case_name, label)]
        om = [base["ferx"]["omega"][i][i] * omega_factor for i in range(qdim)]
        diag = [[om[i] if i == j else 0.0 for j in range(qdim)] for i in range(qdim)]
        point = json.loads(json.dumps(base))
        point["id"] = f"agq_{label}"
        point["mantra"]["covariance"] = diag
        point["ferx"]["omega"] = diag
        rname = next(k for k in point["mantra"]["parameters"] if k.endswith("_ERR"))
        point["mantra"]["parameters"][rname] = base["mantra"]["parameters"][rname] * sigma_factor
        with tempfile.TemporaryDirectory() as tmp:
            mantra = R.run_mantra(case, template, point, tmp)
        oracle = reference["oracle_total"]
        for entry in mantra["agq"]:
            n = entry["nodes_per_dimension"]
            if n == 1 or "error" in entry:
                continue
            ferx_error = reference["ferx_total_error"][f"agq_exact_hessian_n{n}"]
            default_error = reference["mantra_agq"][str(n)]["total_error"]
            other_error = entry["objective"] - oracle
            exact = {str(sub["subject"]): sub["nll_exact"] for sub in reference["subjects"]}
            other_subject_errors = {str(sub["subject"]): sub["nll"] - exact[str(sub["subject"])] for sub in entry["subjects"] if str(sub["subject"]) in exact}
            rows.append({
                "case": case_name, "point": label, "q": qdim, "nodes_per_dimension": n,
                "mantra_default_error": default_error, "mantra_other_factor_error": other_error, "ferx_error": ferx_error,
                "gap_default_vs_ferx": default_error - ferx_error, "gap_other_factor_vs_ferx": other_error - ferx_error,
                "subject_errors_default": reference["mantra_agq"][str(n)]["subject_errors"],
                "subject_errors_other_factor": other_subject_errors,
            })
            print(case_name, label, n, f"default {default_error:+.3e}", f"other {other_error:+.3e}", f"ferx {ferx_error:+.3e}",
                  f"gap {other_error - ferx_error:+.1e}", flush=True)
out = {
    "note": "MANTRA with --agq-grid-factor inverse_transpose_cholesky against the committed FeRx n_agq values at the identical parameters and modes; errors are total -log marginal minus the committed oracle (nats)",
    "max_abs_gap_default_vs_ferx": max(abs(r["gap_default_vs_ferx"]) for r in rows),
    "max_abs_gap_other_factor_vs_ferx": max(abs(r["gap_other_factor_vs_ferx"]) for r in rows),
    "rows": rows,
}
(root / "validation/agq/reports/factor_audit.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
print("max |gap| default", out["max_abs_gap_default_vs_ferx"], "other factor", out["max_abs_gap_other_factor_vs_ferx"])
