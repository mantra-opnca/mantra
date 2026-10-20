"""Plots and tables for `mantra geometry` and `mantra identifiability` on the adaptive Gauss-Hermite
objective (issue #252 follow-up).

Reads validation/agq/reports/agq_consumer_evidence.json (written by
`cargo run --release -p mantra-identifiability --example agq_consumer_evidence`; the oracle is the
true marginal integral by unwindowed composite Simpson, unrelated to Gauss-Hermite) and writes
validation/agq/consumers.md with a figure. The checks are computed from the numbers and the script
exits non-zero when a stated property does not hold.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/agq"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
data = json.loads((DIR / "reports/agq_consumer_evidence.json").read_text())

oracle = np.array(data["oracle_spectrum"])
geometry = data["geometry"]
ident = data["identifiability"]
labels = [g["objective"] for g in geometry]


def spectrum_error(entry):
    return float(np.max(np.abs(np.array(entry["spectrum"]) - oracle)))


def probe_error(rows, key="objective_change"):
    return float(max(abs(r[key] - r["oracle_change"]) for r in rows))


g_spec = [spectrum_error(g) for g in geometry]
i_spec = [spectrum_error(i) for i in ident]
g_probe = [probe_error(g["probes"]) for g in geometry]
i_probe = [probe_error(i["directional_probes"]) for i in ident]

same_operator = all(
    np.allclose(g["spectrum"], i["spectrum"], rtol=1e-9, atol=1e-9) for g, i in zip(geometry, ident)
)
checks = {
    "geometry's operator spectrum error falls at every added node count": all(a > b for a, b in zip(g_spec, g_spec[1:])),
    "geometry's probe objective-change error falls at every added node count": all(
        a > b for a, b in zip(g_probe, g_probe[1:])
    ),
    "identifiability's directional-probe error falls at every added node count": all(
        a > b for a, b in zip(i_probe, i_probe[1:])
    ),
    "the two consumers report the same operator spectrum at every node count": bool(same_operator),
    "every adaptive provenance names the adaptive objective": all(
        "AdaptiveGaussHermiteContinuous" in (g["provenance_objective"] or "")
        for g in geometry
        if g["nodes_per_dimension"] > 1
    )
    and geometry[0]["provenance_objective"] == "LaplaceContinuous",
    "no adaptive observed Hessian is declared positive semidefinite by construction": not any(
        i["positive_semidefinite_by_construction"] for i in ident
    ),
}

style.use()
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
colors = [style.ORANGE, style.PURPLE, style.BLUE, style.TEAL]
x = np.arange(len(labels))
axes[0].bar(x, g_spec, color=colors)
axes[0].set_xticks(x, labels, rotation=20, fontsize=8)
axes[0].set_ylabel("max |eigenvalue - true-integral eigenvalue|")
axes[0].set_title("Operator spectrum")
axes[1].bar(x, g_probe, color=colors)
axes[1].set_xticks(x, labels, rotation=20, fontsize=8)
axes[1].set_ylabel("max |probe change - true change| (nats)")
axes[1].set_title("geometry weak-direction probes")
axes[2].bar(x, i_probe, color=colors)
axes[2].set_xticks(x, labels, rotation=20, fontsize=8)
axes[2].set_ylabel("max |probe change - true change| (nats)")
axes[2].set_title("identifiability directional probes")
fig.savefig(ASSETS / "agq_consumers.png", dpi=150)

lines = [
    "# `mantra geometry` and `mantra identifiability` on the adaptive objective (issue #252)\n",
    "`mantra geometry` with `information_kind = population_agq_nll_observed_hessian` scores its weak-direction probes by the "
    "adaptive objective that operator differentiates (provenance names it); `mantra identifiability` has an "
    "`adaptive_gauss_hermite_observed_hessian` operator whose request declares `marginal_approximation`, and its post-fit "
    "directional probes slice that objective. Curvature/geodesics of an observed Hessian stay rejected by name (away from a "
    "stationary point it is not a metric tensor), as does the Laplace STOP-gradient EBE diagnostic, the Laplace "
    "`score_outer_product` operator and a Laplace-named operator under an adaptive declaration.\n",
    f"Model: {data['model']}. Oracle: {data['oracle']}. Coordinates: {', '.join(data['coordinates'])}. "
    "Regenerate with `just agq-consumers`.\n",
    "![geometry and identifiability on the adaptive objective](assets/agq_consumers.png)\n",
    "## Operator spectrum against the true-integral Hessian\n",
    f"True-integral spectrum: {', '.join(f'{v:.4f}' for v in oracle)}.\n",
    "| objective | geometry spectrum | max abs error | identifiability spectrum | max abs error |",
    "|---|---|---|---|---|",
] + [
    f"| {g['objective']} | {', '.join(f'{v:.4f}' for v in g['spectrum'])} | {ge:.3e} | "
    f"{', '.join(f'{v:.4f}' for v in i['spectrum'])} | {ie:.3e} |"
    for g, i, ge, ie in zip(geometry, ident, g_spec, i_spec)
] + [
    "",
    "## Probes against the true-integral objective changes\n",
    "| objective | geometry probe max abs error | identifiability probe max abs error |", "|---|---|---|",
] + [f"| {l} | {gp:.3e} | {ip:.3e} |" for l, gp, ip in zip(labels, g_probe, i_probe)] + [
    "",
    "| check | result |", "|---|---|",
] + [f"| {name} | {'pass' if ok else 'FAIL'} |" for name, ok in checks.items()] + [
    "",
    "Limits. One-eta model, one fixed small dataset, three coordinates: the table says how close each consumer's operator and "
    "probes are to the true integral on this posterior, not how much the adaptive objective helps in general "
    "([`README.md`](README.md) has the calibration). The identifiability section classifies directions with a deliberately "
    "loose weak threshold (relative 0.999) so the probe has directions to slice; its `null`/`weak` classes are not a finding "
    "about this model. `mantra uncertainty` and `mantra sir` consume the fit's declared objective directly "
    "([`README.md`](README.md)).",
]
(DIR / "consumers.md").write_bytes(("\n".join(lines) + "\n").encode())
for name, ok in checks.items():
    print(("ok   " if ok else "FAIL ") + name)
sys.exit(0 if all(checks.values()) else 1)
