#!/usr/bin/env python3
"""Pmetrics's NPAG on the data of NPAG's first evidence layer (issue #304, `validation/nonparametric`).

The first layer's forty subjects (the calibration study's IV bolus with only `ETA_CL`, `V` and the
residual scale held at the truth) are fitted by Pmetrics's `npag`, on its own defaults (cycles,
initial Sobol' points and seed), in the same box of `ETA_CL` and with the proportional error held at
`0.1`. Only the model, the data and the box are matched; no compatibility with Pmetrics is claimed.

Pmetrics's likelihood is not MANTRA's. Its assay error is a polynomial in the *observation*, and
pharmsol, its Rust backend, says that NPAG always computes it so (`AssayErrorModels::sigma`):
here `sd = 0.1 y`, where MANTRA's proportional error is `sd = 0.1 f(eta)`. Each tool maximizes its
own law. The NumPy oracle therefore scores the three supports (MANTRA's, nlmixr2's from
`reports/nlmixr2.json`, Pmetrics's) under both laws, computes each law's NPML on the layer's fine
grid by multiplicative EM, and the directional derivative `D` of each tool's solution over that grid
under the law it maximized. The renderer holds:

- Pmetrics's own objective against the oracle's observation-scale log-likelihood at its support;
- under each law, the other tool's support at most the optimizing tool's own largest `D` above it;
- Pmetrics's shortfall from the fine grid's NPML under its law within its own largest `D`.

Pmetrics's analytical one-compartment structure reads CL and V from a `derive` block; its outputs
read the literal `V` (in pharmsol 0.29.0 a derived value read in an analytical model's outputs is
not the derived value). On demand: needs R with Pmetrics in `MANTRA_PMETRICS_LIB` (default
`~/.mantra-envs/pmetrics/R-lib`); the versions are recorded.

    uv run python3 validation/scripts/nonparametric_pmetrics.py .
"""

import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import nonparametric_evidence as layer  # noqa: E402

LIBRARY = os.environ.get("MANTRA_PMETRICS_LIB", str(Path.home() / ".mantra-envs/pmetrics/R-lib"))

R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
lib <- args[1]; dir <- args[2]; lower <- as.numeric(args[3]); upper <- as.numeric(args[4])
.libPaths(c(lib, .libPaths()))
suppressMessages(library(Pmetrics))
dsl <- sprintf("model npag_iv_bolus_cl {
    kind analytical
    parameters { eta }
    states { central }
    routes { bolus input_1 -> central }
    derive {
        cl = %s * exp(eta)
        v = %s
    }
    analytical {
        structure = one_compartment_cl
    }
    outputs {
        outeq_1 = central / %s
    }
}
", args[5], args[6], args[6])
model <- PM_model$from_dsl(dsl, pri = list(eta = ab(lower, upper)),
                           err = list(proportional(1, c(0, as.numeric(args[7]), 0, 0), fixed = TRUE)),
                           quiet = TRUE)
data <- PM_data$new(file.path(dir, "data.csv"), quiet = TRUE)
model$fit(data = data, path = dir, run = 1, report = "none", quiet = TRUE, overwrite = TRUE)
writeLines(c(as.character(getRversion()), as.character(packageVersion("Pmetrics")),
             system.file("libs", package = "Pmetrics")), file.path(dir, "versions.txt"))
"""


def observation_scale_log_psi(y, eta_cl):
    """`ln p(y_i | eta_k)` under Pmetrics's law: the proportional error's sd from the observation."""
    c = layer.concentrations(np.asarray(eta_cl, float), np.zeros(len(eta_cl)))
    sd = layer.SIGMA * y
    z = (y[:, None, :] - c[None, :, :]) / sd[:, None, :]
    return np.sum(-0.5 * z ** 2 - np.log(sd)[:, None, :] - 0.5 * math.log(2 * math.pi), axis=2)


def prediction_scale_log_psi(y, eta_cl):
    eta_cl = np.asarray(eta_cl, float)
    return layer.log_psi(y, eta_cl, np.zeros_like(eta_cl), layer.SIGMA)


def embedded_crates(libs):
    """The pharmsol and pmcore versions compiled into Pmetrics's shared library."""
    found = {}
    for path in Path(libs).glob("*.so"):
        blob = path.read_bytes()
        for name in ("pharmsol", "pmcore"):
            versions = sorted(set(re.findall(rb"/" + name.encode() + rb"-(\d+\.\d+\.\d+)/", blob)))
            if versions:
                found[name] = ", ".join(v.decode() for v in versions)
    return found


def external_figure(directory):
    """`assets/external.png` from the two on-demand reports: the three supports against the truth,
    and every support's log-likelihood under each law, less that law's fine-grid NPML. Drawn by both
    on-demand studies, so a rerun of either redraws it."""
    reports = directory / "reports"
    if not (reports / "nlmixr2.json").exists() or not (reports / "pmetrics.json").exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    evidence = json.loads((reports / "evidence.json").read_text())["fixed_grid"]
    nlmixr2 = json.loads((reports / "nlmixr2.json").read_text())
    pmetrics = json.loads((reports / "pmetrics.json").read_text())
    tools = [("mantra", "MANTRA npag", style.TEAL, "o"),
             ("nlmixr2", f"nlmixr2est {nlmixr2['versions']['nlmixr2est']} npag", style.BLUE, "s"),
             ("pmetrics", f"Pmetrics {pmetrics['versions']['Pmetrics']} NPAG", style.ORANGE, "^")]
    supports = {"mantra": [(p["eta_cl"], p["weight"]) for p in evidence["support"]],
                "nlmixr2": nlmixr2["nlmixr2"]["support"], "pmetrics": pmetrics["pmetrics"]["support"]}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    for k, (tool, label, colour, marker) in enumerate(tools):
        points = [p for p, _ in supports[tool]]
        weights = [w for _, w in supports[tool]]
        shift = (k - 1) * 0.012   # side by side where the tools' points coincide
        left.vlines([p + shift for p in points], 0, weights, color=colour, lw=1.5)
        left.scatter([p + shift for p in points], weights, color=colour, marker=marker, s=40, zorder=4,
                     label=f"{label} ({len(points)} points)")
    left.scatter([a["eta_cl"] for a in evidence["atoms"]], [a["weight"] for a in evidence["atoms"]], marker="x",
                 s=80, color=style.PINK, zorder=5, label="true atoms (the law's weights)")
    left.set_xlabel("ETA_CL")
    left.set_ylabel("weight")
    left.set_title("Supports on the first layer's data")
    left.legend(loc="upper left", fontsize=9)
    laws = [("prediction", "sd = 0.1 f(eta)\n(MANTRA's law)"), ("observation", "sd = 0.1 y\n(Pmetrics's law)")]
    rows, centres = 0, []
    for law, _ in laws:
        start = rows
        for tool, label, colour, marker in tools:
            value = pmetrics["scores"][law][tool] - pmetrics["fine_grid"][law]["log_likelihood"]
            right.barh(rows, value, 0.8, color=colour, label=label if law == "prediction" else None)
            # The tool's marker at the bar's end, so a bar too short to see is still named.
            right.scatter([value], [rows], color=colour, marker=marker, s=45, zorder=4)
            text = f"{value:+.1e}" if abs(value) < 0.01 else f"{value:+.2f}"
            # The value beside the bar's end, on the side of zero away from the bar.
            right.annotate(text, (min(value, 0.0), rows), xytext=(-10, 0), textcoords="offset points",
                           ha="right", va="center", fontsize=9)
            rows += 1
        centres.append((start + rows - 1) / 2)
        rows += 0.8
    right.axvline(0.0, color=style.TEXT_MUTED, lw=1.0, ls="--")
    right.set_yticks(centres)
    right.set_yticklabels([text for _, text in laws])
    right.invert_yaxis()
    right.set_xlim(-3.2, 0.3)
    right.set_xlabel("log-likelihood less the fine grid's NPML (nats)")
    right.set_title("Each support scored under each law (the NumPy oracle)")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(directory / "assets/external.png", dpi=110)
    plt.close(fig)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    events = json.loads((root / layer.LAYER / "fixtures/fixed_grid.events.json").read_text())
    evidence = json.loads((root / layer.LAYER / "reports/evidence.json").read_text())["fixed_grid"]
    nlmixr2 = json.loads((root / layer.LAYER / "reports/nlmixr2.json").read_text())["nlmixr2"]
    subjects = sorted({r["subject"] for r in events["records"]})
    y = np.array([[r["value"] for r in events["records"] if r["kind"] == "observation" and r["subject"] == s]
                  for s in subjects])
    lower, upper = evidence["box"]
    with tempfile.TemporaryDirectory(prefix="mantra-npag-pmetrics-") as scratch:
        scratch = Path(scratch)
        with open(scratch / "data.csv", "w", newline="") as handle:
            out = csv.writer(handle)
            out.writerow(["ID", "EVID", "TIME", "DUR", "DOSE", "ADDL", "II", "INPUT", "OUT", "OUTEQ"])
            for record in events["records"]:
                i = subjects.index(record["subject"]) + 1
                if record["kind"] == "dose":
                    out.writerow([i, 1, record["time"], 0, record["amount"], ".", ".", 1, ".", "."])
                else:
                    out.writerow([i, 0, record["time"], ".", ".", ".", ".", ".", repr(record["value"]), 1])
        (scratch / "fit.R").write_bytes(R_SCRIPT.encode())
        started = time.monotonic()
        ran = subprocess.run(["Rscript", str(scratch / "fit.R"), LIBRARY, str(scratch), repr(lower), repr(upper),
                              repr(layer.CL), repr(layer.V), repr(layer.SIGMA)], capture_output=True, text=True)
        seconds = time.monotonic() - started
        if ran.returncode != 0:
            sys.exit("Pmetrics failed (this study needs R with Pmetrics in MANTRA_PMETRICS_LIB):\n"
                     + (ran.stderr + ran.stdout)[-3000:])
        outputs = scratch / "1/outputs"
        theta = list(csv.DictReader(open(outputs / "theta.csv")))
        cycles = list(csv.DictReader(open(outputs / "cycles.csv")))
        settings = json.loads((outputs / "settings.json").read_text())
        r_version, pmetrics_version, libs = (scratch / "versions.txt").read_text().split("\n")[:3]

    pm_points = np.array([float(r["eta"]) for r in theta])
    pm_weights = np.array([float(r["prob"]) for r in theta])
    last = cycles[-1]
    supports = {
        "mantra": (np.array([p["eta_cl"] for p in evidence["support"]]),
                   np.array([p["weight"] for p in evidence["support"]])),
        "nlmixr2": (np.array([p for p, _ in nlmixr2["support"]]), np.array([w for _, w in nlmixr2["support"]])),
        "pmetrics": (pm_points, pm_weights),
    }
    fine = np.linspace(lower, upper, layer.FINE_POINTS)
    laws = {"prediction": prediction_scale_log_psi, "observation": observation_scale_log_psi}
    scores, fine_grid, largest_d = {}, {}, {}
    for law, log_psi in laws.items():
        lp_fine = log_psi(y, fine)
        scores[law] = {}
        for tool, (points, weights) in supports.items():
            densities = layer.subject_log_densities(log_psi(y, points), weights / weights.sum())
            scores[law][tool] = float(densities.sum())
            maximizer = {"prediction": "mantra", "observation": "pmetrics"}[law]
            if tool == maximizer:
                largest_d[law] = float(layer.directional_derivative(lp_fine, densities).max())
        if law == "prediction":
            fine_grid[law] = {"log_likelihood": evidence["fine_grid"]["log_likelihood"],
                              "largest_directional_derivative": evidence["fine_grid"]["largest_directional_derivative"]}
        else:
            _, ll, iterations, largest = layer.multiplicative_em(lp_fine)
            fine_grid[law] = {"log_likelihood": ll, "em_iterations": iterations,
                              "largest_directional_derivative": largest}

    report = {
        "schema": "mantra.npag-pmetrics/v1alpha1",
        "issue": 304,
        "data": f"{layer.LAYER}/fixtures/fixed_grid.events.json",
        "subjects": len(subjects),
        "box": [lower, upper],
        "laws": {"prediction": "sd = 0.1 f(eta), MANTRA's and nlmixr2's",
                 "observation": "sd = 0.1 y, Pmetrics's (pharmsol's assay error for NPAG)"},
        "pmetrics": {
            "support": sorted([float(p), float(w)] for p, w in zip(pm_points, pm_weights)),
            "points": len(pm_points),
            "converged": last["converged"] == "true",
            "status": last["status"],
            "cycles": int(last["cycle"]),
            "own_log_likelihood": -float(last["neg2ll"]) / 2.0,
            "seconds": seconds,
            "settings_in_force": settings,
        },
        "scores": scores,
        "fine_grid": fine_grid,
        # Each law's maximizer's largest D over the fine grid: a bound on what any mixture of the
        # fine grid's points can add to it under that law.
        "largest_directional_derivative": largest_d,
        "versions": {"R": r_version, "Pmetrics": pmetrics_version, **embedded_crates(libs)},
    }
    evidence_provenance.stamp(report, root)
    out = root / layer.LAYER / "reports/pmetrics.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    external_figure(root / layer.LAYER)
    print(f"wrote {out.relative_to(root)}: Pmetrics {scores['observation']['pmetrics']:.6f} on its law, "
          f"{scores['prediction']['pmetrics']:.6f} on MANTRA's")


if __name__ == "__main__":
    main()
