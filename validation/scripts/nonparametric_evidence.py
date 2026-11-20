#!/usr/bin/env python3
"""NPAG's evidence (issue #304, `validation/nonparametric/`): `mantra fit --optimizer npag` on data
NumPy generates from discrete mixing laws, held to an oracle that shares no code with MANTRA.

Three layers, each a table and a figure in the README:

1. **The fixed grid and its certificate, in one effect.** Forty subjects of the calibration study's
   IV bolus with only `ETA_CL`, drawn from three atoms. NumPy recomputes every subject's likelihood
   at MANTRA's support from the closed form and the log-likelihood from it; solves the NPML on a
   4001-point fine grid of the box by multiplicative EM, an independent algorithm; and evaluates
   the directional derivative `D(eta)` of MANTRA's solution at every fine-grid point, a brute-force
   check of the certificate off the support.
2. **Recovery, in two effects, with the residual scale shared.** Five datasets of sixty subjects
   from two atoms in `(ETA_CL, ETA_V)`, the residual scale starting at 0.15 against the truth's
   0.1: the mass and location near each atom, the residual scale, the support's size against `N`,
   and the stops.
3. **The bootstrap.** Two hundred `fixed_support` replicates of the first layer: the spread of the
   log-likelihood and of the support's mean, failed replicates counted.

    python3 validation/scripts/nonparametric_evidence.py [ROOT] [--binary target/release/mantra]
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vpc_evidence as vpc  # noqa: E402

LAYER = "validation/nonparametric"
SOURCE_MODEL = "validation/posterior_sbc/fixtures/iv_bolus.model.json"
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
DOSE = 100.0
CL, V = 4.0, 20.0
SIGMA = 0.1
# Layer 1: atoms of ETA_CL and their weights.
ATOMS_1D = [(-0.6, 0.3), (0.0, 0.2), (0.5, 0.5)]
SUBJECTS_1D = 40
BOX_1D = (-2.0, 2.0)
FINE_POINTS = 4001
# Layer 2: atoms of (ETA_CL, ETA_V) and their weights; the residual scale's start.
ATOMS_2D = [((-0.5, -0.2), 1.0 / 3.0), ((0.4, 0.25), 2.0 / 3.0)]
SUBJECTS_2D = 60
DATASETS_2D = 5
SIGMA_START = 0.15
BOX_2D = ([-1.5, -1.0], [1.5, 1.0])
NEAR = 0.3   # a support point within this Euclidean distance of an atom is counted at it
BOOTSTRAP = 200
GENERATOR_SEED = 2304


def write(path, value):
    vpc.write_json(path, value)


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args[:2])} failed: {completed.stderr.strip()[-2000:]}")
    return completed.stdout


def model_documents(root):
    """The one-effect model (`ETA_CL` only) and the two-effect one with the residual scale at its
    start, both from the calibration study's fixture."""
    base = json.loads((root / SOURCE_MODEL).read_text())
    one = json.loads(json.dumps(base))
    sm = one["scientific_model"]
    sm["id"] = "npag_iv_bolus_cl"
    sm["random_effects"][0]["effects"] = ["ETA_CL"]
    sm["random_effects"][0]["covariance"] = [[0.1]]
    for p in sm["individual_parameters"]:
        if p["id"] == "V_i":
            p["expression"] = {"op": "fixed", "id": "V"}
    two = json.loads(json.dumps(base))
    two["scientific_model"]["id"] = "npag_iv_bolus"
    for p in two["scientific_model"]["parameters"]:
        if p["id"] == "SIGMA_PROP":
            p["value"] = SIGMA_START
    return one, two


def concentrations(eta_cl, eta_v):
    t = np.array(TIMES)
    k = CL * np.exp(eta_cl) / (V * np.exp(eta_v))
    return (DOSE / (V * np.exp(eta_v)))[:, None] * np.exp(-k[:, None] * t[None, :])


def draw(rng, atoms, n):
    """`n` subjects' effects from `atoms`, by inverse CDF of their weights."""
    weights = np.array([w for _, w in atoms])
    labels = rng.choice(len(atoms), size=n, p=weights / weights.sum())
    return np.array([atoms[k][0] for k in labels], dtype=float).reshape(n, -1), labels


def events(y):
    records, row = [], 0
    for i in range(y.shape[0]):
        records.append({"subject": f"s{i:03d}", "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        row += 1
        for j, t in enumerate(TIMES):
            records.append({"subject": f"s{i:03d}", "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": float(y[i, j])})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def log_psi(y, eta_cl, eta_v, sigma):
    """`ln p(y_i | eta_k)` for every subject and point, every constant included: the oracle's own
    closed-form likelihood, a row per subject."""
    c = concentrations(np.asarray(eta_cl, float), np.asarray(eta_v, float))  # points x times
    sd = sigma * c
    z = (y[:, None, :] - c[None, :, :]) / sd[None, :, :]
    return np.sum(-0.5 * z ** 2 - np.log(sd)[None, :, :] - 0.5 * math.log(2 * math.pi), axis=2)


def subject_log_densities(lp, weights):
    top = np.max(np.where(weights[None, :] > 0, lp, -np.inf), axis=1)
    return top + np.log(np.sum(weights[None, :] * np.exp(lp - top[:, None]), axis=1))


def multiplicative_em(lp, tolerance=1e-7, max_iterations=200_000):
    """The NPML on a fixed grid by multiplicative EM (Schumitzky 1991)."""
    n, k = lp.shape
    weights = np.full(k, 1.0 / k)
    top = lp.max(axis=1, keepdims=True)
    psi = np.exp(lp - top)
    for iteration in range(max_iterations):
        density = psi @ weights
        ratios = (psi / density[:, None]).sum(axis=0)
        if ratios.max() - n <= tolerance:
            break
        weights = weights * ratios / n
        weights /= weights.sum()
    density = psi @ weights
    largest = float((psi / density[:, None]).sum(axis=0).max() - n)
    return weights, float(np.sum(top[:, 0] + np.log(density))), iteration, largest


def directional_derivative(lp_points, densities):
    """`D(eta) = sum_i p(y_i | eta) / (Psi p)_i - N` at each point, from `ln p` and `ln (Psi p)_i`."""
    return np.exp(lp_points - densities[:, None]).sum(axis=0) - lp_points.shape[0]


def fit(binary, model, events_path, request, bundle=None):
    args = ["fit", str(model), str(events_path), "--optimizer", "npag", "--population-objective",
            "discrete-mixing-continuous", "--support-request", str(request), "--threads", "1"]
    if bundle is not None:
        args += ["--bundle", str(bundle)]
        run(binary, *args)
        return json.loads((bundle / "stage-result.json").read_text())
    return json.loads(run(binary, *args))


def layer_fixed_grid(binary, scratch, fixtures, rng):
    eta, labels = draw(rng, [((x,), w) for x, w in ATOMS_1D], SUBJECTS_1D)
    c = concentrations(eta[:, 0], np.zeros(SUBJECTS_1D))
    y = c * (1.0 + SIGMA * rng.standard_normal(c.shape))
    write(fixtures / "fixed_grid.events.json", events(y))
    request = {"box": {"lower": [BOX_1D[0]], "upper": [BOX_1D[1]]}, "initial_points": 256, "seed": 304,
               "shared": {"update": False},
               "bootstrap": {"replicates": BOOTSTRAP, "seed": 304, "mode": "fixed_support"}}
    write(fixtures / "fixed_grid.request.json", request)
    stage = fit(binary, fixtures / "iv_bolus_cl.model.json", fixtures / "fixed_grid.events.json",
                fixtures / "fixed_grid.request.json")
    result = stage["payload"]["result"]
    support = np.array([p["eta"][0] for p in result["support"]])
    weights = np.array([p["weight"] for p in result["support"]])
    # The oracle's likelihood at MANTRA's support.
    lp = log_psi(y, support, np.zeros_like(support), SIGMA)
    densities = subject_log_densities(lp, weights)
    mantra_densities = np.array([s["log_density"] for s in result["subjects"]])
    # The fine grid's NPML, and D of MANTRA's solution over it.
    fine = np.linspace(BOX_1D[0], BOX_1D[1], FINE_POINTS)
    lp_fine = log_psi(y, fine, np.zeros_like(fine), SIGMA)
    fine_weights, fine_ll, fine_iterations, fine_largest = multiplicative_em(lp_fine)
    d_fine = directional_derivative(lp_fine, densities)
    boot = result["bootstrap"]
    return {
        "subjects": SUBJECTS_1D,
        "atoms": [{"eta_cl": x, "weight": w} for x, w in ATOMS_1D],
        "drawn_per_atom": [int(np.sum(labels == k)) for k in range(len(ATOMS_1D))],
        "box": list(BOX_1D),
        "support": [{"id": p["id"], "eta_cl": p["eta"][0], "weight": p["weight"]} for p in result["support"]],
        "log_likelihood": result["log_likelihood"],
        "oracle_log_likelihood": float(densities.sum()),
        "largest_subject_density_gap": float(np.max(np.abs(densities - mantra_densities))),
        "fine_grid": {"points": FINE_POINTS, "log_likelihood": fine_ll, "em_iterations": fine_iterations,
                      # EM's own certificate: its log-likelihood is within this of the fine grid's maximum.
                      "largest_directional_derivative": fine_largest,
                      "support_points": int(np.sum(fine_weights > 1e-6)),
                      "mass": [{"eta_cl": float(x), "weight": float(w)} for x, w in zip(fine, fine_weights)
                               if w > 1e-6]},
        "largest_directional_derivative_fine": float(d_fine.max()),
        "at": float(fine[int(np.argmax(d_fine))]),
        "directional_derivative": [float(v) for v in d_fine],
        "directional_derivative_points": [float(v) for v in fine],
        "certificate": result["certificate"],
        "probes": result["probes"],
        "grid_stop": result["grid_stop"],
        "shared_stop": result["shared_stop"],
        "cycles": result["cycles"],
        "completed": stage["header"]["terminal_reason"],
        "bootstrap": {
            "replicates": len(boot["replicates"]), "failed": boot["failed"],
            "log_likelihood": [r.get("log_likelihood") for r in boot["replicates"]],
            "mean": [r["mean"][0] if r.get("mean") else None for r in boot["replicates"]],
            "support_points": [r.get("support_points") for r in boot["replicates"]],
        },
        "mean": float(np.sum(weights * support)),
    }


def layer_recovery(binary, scratch, fixtures, rng):
    request = {"box": {"lower": BOX_2D[0], "upper": BOX_2D[1]}, "initial_points": 512, "seed": 304}
    write(fixtures / "recovery.request.json", request)
    rows = []
    for dataset in range(DATASETS_2D):
        eta, labels = draw(rng, ATOMS_2D, SUBJECTS_2D)
        c = concentrations(eta[:, 0], eta[:, 1])
        y = c * (1.0 + SIGMA * rng.standard_normal(c.shape))
        events_path = scratch / f"recovery-{dataset}.events.json"
        write(events_path, events(y))
        stage = fit(binary, fixtures / "iv_bolus.model.json", events_path, fixtures / "recovery.request.json")
        result = stage["payload"]["result"]
        points = np.array([p["eta"] for p in result["support"]])
        weights = np.array([p["weight"] for p in result["support"]])
        atoms = []
        for (location, weight), drawn in zip(ATOMS_2D, [int(np.sum(labels == k)) for k in range(len(ATOMS_2D))]):
            near = np.linalg.norm(points - np.array(location), axis=1) <= NEAR
            mass = float(weights[near].sum())
            centre = (weights[near] @ points[near] / mass).tolist() if mass > 0 else None
            atoms.append({"location": list(location), "weight": weight, "drawn": drawn, "mass": mass,
                          "centre": centre})
        sigma = next(p["value"] for p in result["model"]["parameters"] if p["id"] == "SIGMA_PROP")
        oracle = subject_log_densities(log_psi(y, points[:, 0], points[:, 1], sigma), weights)
        rows.append({
            "dataset": dataset,
            "support_points": len(result["support"]),
            "grid_stop": result["grid_stop"], "shared_stop": result["shared_stop"],
            "shared_rounds": len(result["shared_rounds"]),
            "log_likelihood": result["log_likelihood"],
            "oracle_log_likelihood": float(oracle.sum()),
            "sigma_prop": sigma,
            "held_as_reference": result["held_as_reference"],
            "shared_parameters": result["shared_parameters"],
            "atoms": atoms,
            "unassigned_mass": float(1.0 - sum(a["mass"] for a in atoms)),
            "support": [{"eta": p["eta"], "weight": p["weight"]} for p in result["support"]],
            "cycles": [{"cycle": c["cycle"], "eps": c["eps"], "log_likelihood": c["condensed_log_likelihood"]}
                       for c in result["cycles"]],
            "certificate": result["certificate"],
        })
    return {"subjects": SUBJECTS_2D, "datasets": DATASETS_2D, "sigma_truth": SIGMA, "sigma_start": SIGMA_START,
            "near": NEAR, "atoms": [{"location": list(l), "weight": w} for l, w in ATOMS_2D],
            "box": {"lower": BOX_2D[0], "upper": BOX_2D[1]}, "rows": rows}


def figures(report, assets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import dashboard_style as style
    style.use()
    a = report["fixed_grid"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    fine = a["fine_grid"]["mass"]
    left.vlines([m["eta_cl"] for m in fine], 0, [m["weight"] for m in fine], color=style.TEXT_MUTED, lw=1.0,
                label="fine-grid NPML (NumPy, 4001 points)")
    left.vlines([s["eta_cl"] for s in a["support"]], 0, [s["weight"] for s in a["support"]], color=style.TEAL,
                lw=3.0, label="MANTRA npag support")
    left.scatter([t["eta_cl"] for t in a["atoms"]], [t["weight"] for t in a["atoms"]], marker="x", s=70,
                 color=style.ORANGE, zorder=5, label="true atoms (the law's weights)")
    left.scatter([t["eta_cl"] for t in a["atoms"]], [n / a["subjects"] for n in a["drawn_per_atom"]],
                 marker="o", s=60, facecolors="none", edgecolors=style.PINK, zorder=5,
                 label="share of the subjects drawn there")
    left.set_xlabel("ETA_CL")
    left.set_ylabel("weight")
    left.set_title("Support and weights")
    left.legend(loc="upper left", fontsize=9)
    right.plot(a["directional_derivative_points"], a["directional_derivative"], color=style.BLUE,
               label="D(eta) of MANTRA's solution")
    right.axhline(0.0, color=style.TEXT_MUTED, lw=1.0, ls="--", label="zero: no gain from a new point")
    right.scatter([s["eta_cl"] for s in a["support"]], [0.0] * len(a["support"]), color=style.TEAL, zorder=5,
                  label="support points")
    right.set_xlabel("ETA_CL")
    right.set_ylabel("directional derivative D")
    right.set_title("The certificate off the support")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)
    # D near zero, where the certificate is read: at most its bound everywhere.
    inset = right.inset_axes([0.62, 0.3, 0.27, 0.42])
    inset.plot(a["directional_derivative_points"], a["directional_derivative"], color=style.BLUE, lw=1.0)
    inset.axhline(0.0, color=style.TEXT_MUTED, lw=0.8, ls="--")
    inset.set_ylim(-0.004, 0.002)
    inset.set_yticks([-0.004, -0.002, 0.0, 0.002])
    inset.set_yticklabels(["-0.004", "-0.002", "0", "0.002"])
    inset.set_xlim(-0.8, 0.8)
    inset.set_title(f"zoom: largest D {a['largest_directional_derivative_fine']:.1e}", fontsize=9)
    inset.tick_params(labelsize=9)
    inset.yaxis.tick_right()
    fig.tight_layout()
    fig.savefig(assets / "fixed_grid.png", dpi=110)
    plt.close(fig)

    b = report["recovery"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.0))
    for row, colour in zip(b["rows"], style.SERIES):
        pts = np.array([p["eta"] for p in row["support"]])
        w = np.array([p["weight"] for p in row["support"]])
        left.scatter(pts[:, 0], pts[:, 1], s=600 * w, color=colour, alpha=0.6, label=f"dataset {row['dataset']}")
    for atom in b["atoms"]:
        left.scatter(*atom["location"], marker="x", s=90, color=style.TEXT_LIGHT, zorder=5)
    left.scatter([], [], marker="x", color=style.TEXT_LIGHT, label="true atoms")
    left.set_xlabel("ETA_CL")
    left.set_ylabel("ETA_V")
    left.set_title("Support points, area by weight")
    left.legend(loc="upper left", fontsize=9)
    row = b["rows"][0]
    cycles = [c["cycle"] for c in row["cycles"]]
    final = row["cycles"][-1]["log_likelihood"]
    right.plot(cycles, [c["log_likelihood"] - final for c in row["cycles"]], color=style.TEAL,
               label="log-likelihood less its final value")
    right.set_xlabel("cycle of the last search (dataset 0)")
    right.set_ylabel("log-likelihood less its final value")
    twin = right.twinx()
    twin.step(cycles, [c["eps"] for c in row["cycles"]], color=style.ORANGE, where="post", label="eps")
    twin.set_yscale("log")
    twin.set_ylabel("eps")
    lines = right.get_lines() + twin.get_lines()
    right.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.5, -0.14),
                 ncol=2, fontsize=9)
    right.set_title("The precision schedule")
    fig.tight_layout()
    fig.savefig(assets / "recovery.png", dpi=110)
    plt.close(fig)

    boot = report["fixed_grid"]["bootstrap"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.0))
    means = [m for m in boot["mean"] if m is not None]
    left.hist(means, bins=30, color=style.PURPLE, alpha=0.8, label=f"{len(means)} replicates")
    left.axvline(report["fixed_grid"]["mean"], color=style.TEAL, lw=2, label="the full data")
    left.set_xlabel("mean of ETA_CL under the support")
    left.set_ylabel("replicates")
    left.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    left.set_title("Bootstrap: the support's mean")
    left.legend(loc="upper left", fontsize=9)
    lls = [v for v in boot["log_likelihood"] if v is not None]
    right.hist(lls, bins=30, color=style.BLUE, alpha=0.8, label=f"{len(lls)} replicates")
    right.axvline(report["fixed_grid"]["log_likelihood"], color=style.TEAL, lw=2, label="the full data")
    right.set_xlabel("log-likelihood of the resampled subjects")
    right.set_ylabel("replicates")
    right.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    right.set_title("Bootstrap: the log-likelihood")
    right.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(assets / "bootstrap.png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / LAYER
    fixtures, reports, assets = layer / "fixtures", layer / "reports", layer / "assets"
    for d in (fixtures, reports, assets):
        d.mkdir(parents=True, exist_ok=True)
    one, two = model_documents(root)
    write(fixtures / "iv_bolus_cl.model.json", one)
    write(fixtures / "iv_bolus.model.json", two)
    rng = np.random.default_rng(GENERATOR_SEED)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        report = {
            "schema": "mantra.validation/nonparametric/v1",
            "issue": 304,
            "model": SOURCE_MODEL,
            "truth": {"CL": CL, "V": V, "SIGMA_PROP": SIGMA, "times": TIMES, "dose": DOSE},
            "generator_seed": GENERATOR_SEED,
            "fixed_grid": layer_fixed_grid(args.binary, scratch, fixtures, rng),
            "recovery": layer_recovery(args.binary, scratch, fixtures, rng),
            "versions": {"numpy": np.__version__},
        }
    write(reports / "evidence.json", report)
    figures(report, assets)
    print(f"wrote {LAYER}/reports/evidence.json")


if __name__ == "__main__":
    main()
