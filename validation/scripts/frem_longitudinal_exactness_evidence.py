#!/usr/bin/env python3
"""Longitudinal FREM exactness (issue #212, Stage 2), every commit: runs `mantra-frem`'s
`frem_longitudinal_exactness` example, which writes
`validation/frem/longitudinal/reports/exactness.json` (see its documentation), and draws each
check's largest error beside its tolerance, and the spectra of the measurement designs'
information.

    python3 validation/scripts/frem_longitudinal_exactness_evidence.py [ROOT]
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/frem/longitudinal/exactness"
REPORT = DIR / "reports/exactness.json"
(DIR / "assets").mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(
    [sys.executable, str(ROOT / "validation/scripts/release.py"), "run", "-p", "mantra-frem", "--example",
     "frem_longitudinal_exactness", "--", str(REPORT)],
    cwd=ROOT, check=True,
)
report = json.loads(REPORT.read_text())

# What the simulator alone says about the model's two approximations (issue #303, Stage 8): how
# far the declared smoothing of the input's switch moves a weight, and how far apart the paper's
# two readings of `koutbase` put one, on the reference population at its true random effects.
import frem_weight_pk as wpk  # noqa: E402


def largest_weight_difference(**changes):
    theta = changes.pop("theta", None)
    base = wpk.simulate(wpk.REFERENCE_SEED, wpk.REFERENCE_SUBJECTS, "rich")
    other = wpk.simulate(wpk.REFERENCE_SEED, wpk.REFERENCE_SUBJECTS, "rich", theta=theta, **changes)
    pairs = [(a, b) for s, t in zip(base, other) for a, b in zip(s["true_wt"], t["true_wt"])]
    return {"kg": max(abs(a - b) for a, b in pairs),
            "relative": max(abs(a - b) / abs(a) for a, b in pairs)}


def dip_and_regain(theta=None):
    """The paper's dip and regain on the reference population: whether every subject's lightest
    weight is neither its first nor its last, the largest loss from birth, and the range of the last
    weight over the birth weight."""
    population = wpk.simulate(wpk.REFERENCE_SEED, wpk.REFERENCE_SUBJECTS, "rich", theta=theta)
    lightest = [min(s["true_wt"]) for s in population]
    return {
        "every_subject": all(0 < s["true_wt"].index(m) < len(s["true_wt"]) - 1
                             for s, m in zip(population, lightest)),
        "largest_loss": max(1.0 - m / s["true_wt"][0] for s, m in zip(population, lightest)),
        "last_over_birth": [min(s["true_wt"][-1] / s["true_wt"][0] for s in population),
                            max(s["true_wt"][-1] / s["true_wt"][0] for s in population)],
    }


scaled = dict(wpk.TRUTH, **{"wt.KOUTBASE": wpk.KOUTBASE_READINGS["scaled"]})
report["simulator"] = {
    "subjects": wpk.REFERENCE_SUBJECTS,
    "smoothing_width_h": wpk.SMOOTHING_WIDTH_H,
    "smoothing": largest_weight_difference(width=wpk.SMOOTHING_WIDTH_H),
    "koutbase_readings": wpk.KOUTBASE_READINGS,
    "koutbase": largest_weight_difference(theta=scaled),
    "dip_and_regain": {"printed": dip_and_regain(), "scaled": dip_and_regain(scaled)},
}
REPORT.write_bytes((json.dumps(report, indent=2) + "\n").encode())

# The checks and the tolerance each is held to (verify_frem_longitudinal.py asserts the same).
TOLERANCES = {
    "oracle: objective": 1e-10, "oracle: mode": 1e-8, "oracle: posterior covariance": 1e-9,
    "prediction: mean": 1e-8, "prediction: variance (4000 draws)": 0.1,
    "integration: weight": 1e-6, "integration: concentration": 1e-5,
    "integration: weight, exact switch": 1e-6, "integration: concentration, exact switch": 1e-5,
    "derivatives: gradient": 1e-4, "derivatives: adjoint gradient": 1e-4,
    "derivatives: Hessian": 1e-4,
}


def checks(r):
    oracle = r["oracle"]["subjects"]
    modes = r["prediction"]["modes"]
    return {
        "oracle: objective": max(s["objective_error"] for s in oracle),
        "oracle: mode": max(s["mode_error"] for s in oracle),
        "oracle: posterior covariance": max(s["covariance_relative_error"] for s in oracle),
        "prediction: mean": max(m["largest_mean_error"] for m in modes),
        "prediction: variance (4000 draws)": max(m["largest_relative_variance_error"] for m in modes),
        "integration: weight": r["integration"]["largest_weight_relative_error"],
        "integration: concentration": r["integration"]["largest_concentration_relative_error"],
        "integration: weight, exact switch":
            r["integration"]["exact_switch"]["largest_weight_relative_error"],
        "integration: concentration, exact switch":
            r["integration"]["exact_switch"]["largest_concentration_relative_error"],
        "derivatives: gradient": r["derivatives"]["largest_gradient_relative_error"],
        "derivatives: adjoint gradient":
            r["derivatives"]["largest_adjoint_closure_gradient_difference"],
        "derivatives: Hessian": r["derivatives"]["largest_hessian_error_over_scale"],
    }


style.use()
values = checks(report)
names = list(values)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(range(len(names)), [max(values[n], 1e-17) for n in names], color=style.TEAL, label="largest error")
ax.scatter([TOLERANCES[n] for n in names], range(len(names)), marker="|", s=200, color=style.ORANGE,
           label="tolerance", zorder=3)
ax.set_xscale("log")
ax.set_yticks(range(len(names)), names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("error (log scale)")
ax.legend(fontsize=7, loc="lower right")
ax.set_title("Longitudinal FREM against its independent references")
fig.tight_layout()
fig.savefig(DIR / "assets/exactness.svg")
plt.close(fig)

designs = report["identification"]["designs"]
fig, ax = plt.subplots(figsize=(8, 3.2))
for k, design in enumerate(designs):
    nulls = len(design["null_directions"])
    ax.bar(k, max(design["relative_eigenvalue"], 1e-17), color=style.ORANGE if nulls else style.TEAL)
    ax.text(k, 3e-17, f"{nulls} null" + ("s" if nulls != 1 else ""), ha="center", va="bottom", fontsize=8,
            color=style.TEXT_LIGHT)
ax.axhline(1e-10, color=style.TEXT_MUTED, lw=0.8, ls="--")
ax.set_yscale("log")
ax.set_xticks(range(len(designs)), [d["design"] for d in designs], fontsize=8)
ax.set_ylabel("smallest relative eigenvalue")
ax.set_title("Which measurement designs identify a trajectory's variances and its error")
fig.tight_layout()
fig.savefig(DIR / "assets/identification.svg")
plt.close(fig)
