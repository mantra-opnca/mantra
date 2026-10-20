#!/usr/bin/env python3
"""Plots and tables for validation/curvature_geometry/README.md (issue #48).

`python3 validation/scripts/curvature_geometry_evidence.py .` reads the checked-in evidence JSON
(`reports/analytic_fixtures.json` from the `curvature_evidence` example, the oral/MM curvature
reports, and, when present, `reports/pkpd_gate.json` and `reports/mc_sweep.json` from the on-demand
scripts), draws the figures into `assets/` with the shared dashboard palette, and rewrites the
region of README.md between the GENERATED markers. Quick: no model is run here.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

style.use()
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/curvature_geometry"
REP, ASSETS = DIR / "reports", DIR / "assets"
ASSETS.mkdir(exist_ok=True)
BEGIN, END = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"


def load(name):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, digits=4):
    if x is None:
        return "n/a"
    if x == 0:
        return "0"
    return f"{x:.{digits}g}"


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = rank(x), rank(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else float("nan")


out = []

# ---- analytic fixtures -------------------------------------------------------------------------
an = load("analytic_fixtures.json")
if an:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for color, c in zip(style.SERIES * 2, an["curvature"]):
        steps = [r["step"] for r in c["rows"]]
        err = [max(r["sectional_error"], 1e-17) for r in c["rows"]]
        ax[0].loglog(steps, err, "o-", color=color, label=c["fixture"])
    ax[0].set_xlabel("metric derivative step h (relative)")
    ax[0].set_ylabel("|K - K exact|")
    ax[0].set_title("Sectional curvature vs closed form")
    ax[0].legend(fontsize=7)
    ax[0].grid(True, which="both")
    for color, name in zip((style.TEAL, style.ORANGE), ("sphere oblique great circle", "hyperbolic vertical geodesic")):
        rows = [g for g in an["geodesics"] if g["fixture"] == name]
        ax[1].loglog([g["steps"] for g in rows], [max(g["endpoint_error"], 1e-17) for g in rows], "o-",
                     color=color, label=name)
    ax[1].set_xlabel("RK4 steps n")
    ax[1].set_ylabel("endpoint error vs closed form")
    ax[1].set_title("Geodesic endpoint vs closed form")
    ax[1].legend(fontsize=7)
    ax[1].grid(True, which="both")
    fig.tight_layout()
    fig.savefig(ASSETS / "analytic_convergence.png", dpi=140)
    plt.close(fig)

    out += ["## Analytic fixtures (generated)", "",
            "Closed-form references, `cargo run --release -p mantra-manifolds --example curvature_evidence`. "
            "Sectional curvature of the coordinate plane at step `h = 1e-3`; the full table is "
            "`reports/analytic_fixtures.json`.", "",
            "| Fixture | exact K | K at h=1e-3 | exact scalar | scalar at h=1e-3 | antisymmetry resid. | Bianchi resid. |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in an["curvature"]:
        row = next(r for r in c["rows"] if r["step"] == 1e-3)
        out.append(f"| {c['fixture']} | {fmt(c['exact_sectional'])} | {fmt(row['sectional'], 6)} | "
                   f"{fmt(c['exact_scalar'])} | {fmt(row['scalar'], 6)} | {fmt(c['antisymmetry_residual'], 2)} | "
                   f"{fmt(c['bianchi_residual'], 2)} |")
    out += ["", f"One dimension: scalar curvature of `exp(2x) dx^2` is `{fmt(an['one_dimensional']['scalar'])}` "
            "(intrinsic curvature is zero for any 1-D metric even though the Christoffel symbol is not).", "",
            "Wrong implementations the fixtures must reject (unit sphere, exact K = +1, scalar = +2):", "",
            "| Implementation | K | scalar |", "| --- | --- | --- |"]
    for n in an["negative_controls"]:
        out.append(f"| {n['implementation']} | {fmt(n['sectional'], 6)} | {fmt(n['scalar'], 6)} |")
    out += ["", "Geodesic endpoint error against closed form (sphere oblique great circle, `T = 0.9`; "
            "hyperbolic `y = e^t`):", "", "| RK4 steps | sphere endpoint error | sphere norm drift | hyperbolic endpoint error |",
            "| --- | --- | --- | --- |"]
    sph = {g["steps"]: g for g in an["geodesics"] if g["fixture"].startswith("sphere")}
    hyp = {g["steps"]: g for g in an["geodesics"] if g["fixture"].startswith("hyperbolic")}
    for n in sorted(sph):
        out.append(f"| {n} | {fmt(sph[n]['endpoint_error'], 3)} | {fmt(sph[n]['norm_drift'], 3)} | "
                   f"{fmt(hyp[n]['endpoint_error'], 3)} |")
    out += ["", "The error falls as `n^-4` (RK4) until it reaches the metric finite-difference noise floor "
            "(`metric_derivative_step = 1e-4`) at `n >= 32`; the floor is a property of differentiating "
            "the metric numerically, not of the integrator.", "",
            "![analytic fixtures](assets/analytic_convergence.png)", ""]

# ---- NLME baselines ----------------------------------------------------------------------------
nlme = []
for label, name in (("oral (one-compartment)", "oral_curvature_report.json"),
                    ("Michaelis-Menten multi-dose", "mm_curvature_report.json")):
    r = load(name)
    if r:
        nlme.append((label, r))
if nlme:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (label, r) in enumerate(nlme):
        eig = r["spectrum"]["eigenvalues"]
        ax[0].semilogy(range(1, len(eig) + 1), sorted(eig, reverse=True), "o-", color=style.SERIES[i], label=label)
        c = r["curvature"]
        ax[1].bar([i * 3, i * 3 + 1], [abs(c["scalar_curvature"]), abs(c["refined_scalar_curvature"])],
                  color=style.SERIES[i], label=label)
    ax[0].set_title("Information spectrum (eta = 0 expected FIM)")
    ax[0].set_xlabel("eigenvalue rank")
    ax[0].legend(fontsize=7)
    ax[0].grid(True, which="both")
    ax[1].set_title("|scalar curvature| at h and h/2")
    ax[1].set_xticks([0, 1, 3, 4])
    ax[1].set_xticklabels(["oral h", "oral h/2", "MM h", "MM h/2"])
    ax[1].grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(ASSETS / "nlme_baselines.png", dpi=140)
    plt.close(fig)
    out += ["## NLME baselines (generated)", "",
            "| Report | Status | Scalar K (h) | Scalar K (h/2) | Stable | Sectional K | Cond. number | "
            "Metric evals (failed) | Geodesics (done/attempted) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label, r in nlme:
        c, gp, eig = r["curvature"], r["geodesic_probes"], r["spectrum"]["eigenvalues"]
        out.append(f"| {label} | {r['status']} | {fmt(c['scalar_curvature'])} | {fmt(c['refined_scalar_curvature'])} | "
                   f"{c['scalar_stable']} | {', '.join(fmt(s['value'], 3) for s in c['sectional'])} | "
                   f"{fmt(max(eig) / min(eig), 3)} | {c['metric_evaluations']['evaluated']} "
                   f"({c['metric_evaluations']['failed']}) | {gp['completed_branches']}/{gp['attempted_branches']} |")
    out += ["", "![NLME baselines](assets/nlme_baselines.png)", ""]

# ---- PKPD gate ---------------------------------------------------------------------------------
def gate_section(gate, title, stem):
    global out
    rows = gate["scenarios"]
    ok = [r for r in rows if r["geometry_status"] != "failed" and r["profile_asymmetry"] is not None
          and r["scalar_curvature"] is not None]
    predictors = [
        ("|scalar curvature|", lambda r: abs(r["scalar_curvature"])),
        ("max |sectional|", lambda r: r["max_abs_sectional"]),
        ("log10 condition number", lambda r: r["log10_condition"]),
        ("1 / lambda_min", lambda r: 1.0 / r["lambda_min"]),
        ("straight-probe asymmetry", lambda r: r["straight_probe_asymmetry"]),
        ("geodesic departure", lambda r: r["geodesic_departure"]),
    ]
    rho = {}
    for name, f in predictors:
        pairs = [(f(r), r["profile_asymmetry"]) for r in ok if f(r) is not None]
        rho[name] = (spearman([p[0] for p in pairs], [p[1] for p in pairs]), len(pairs)) if len(pairs) > 2 else (float("nan"), len(pairs))
    best_baseline = max((abs(v[0]) for k, v in rho.items() if k not in ("|scalar curvature|", "max |sectional|")
                         and not math.isnan(v[0])), default=float("nan"))
    k_rho = rho["|scalar curvature|"][0]
    met = (not math.isnan(k_rho)) and k_rho >= 0.7 and k_rho > best_baseline

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, (name, f) in zip(axes.flat, predictors):
        for r in rows:
            v = f(r) if r["geometry_status"] != "failed" or name in ("log10 condition number", "1 / lambda_min") else None
            if v is None or r["profile_asymmetry"] is None:
                continue
            ax.scatter(v, r["profile_asymmetry"], s=26 + 14 * math.log10(r["ic50"]) ** 2 / 3 * 3,
                       color={1.0: style.TEAL, 3.0: style.ORANGE, 10.0: style.PURPLE}[r["residual_scale"]],
                       edgecolor=style.TEXT_LIGHT, linewidth=0.4)
        ax.set_title(f"{name}  (rho = {fmt(rho[name][0], 2)}, n={rho[name][1]})", fontsize=9)
        ax.set_xlabel(name)
        ax.set_ylabel("profile asymmetry A")
        ax.grid(True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"residual x{s:g}")
               for s, c in ((1.0, style.TEAL), (3.0, style.ORANGE), (10.0, style.PURPLE))]
    axes.flat[0].legend(handles=handles, fontsize=7)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{stem}.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, r in enumerate(rows):
        x = r["profile_axis_offsets"]
        base = r["profile_values"][len(x) // 2]
        ax.plot(x, [v - base for v in r["profile_values"]], "o-", ms=3, lw=1,
                color={1.0: style.TEAL, 3.0: style.ORANGE, 10.0: style.PURPLE}[r["residual_scale"]],
                alpha=0.45 + 0.1 * (r["ic50"] == 100.0))
    ax.set_xlabel("offset in log IC50 from the anchor")
    ax.set_ylabel("profile NLL - value at the anchor")
    ax.set_title("Nuisance-profiled LaplaceContinuous NLL, all scenarios")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{stem}_profiles.png", dpi=140)
    plt.close(fig)

    out += [f"## {title} (generated)", "",
            f"Design: residual scale x IC50 anchor, {gate['design']['subjects']} subjects, seed "
            f"{gate['design']['seed']}, profile offset +/-{gate['design']['profile_delta']} in log IC50 "
            "(declared above). `reports/" + stem + ".json` carries every number.", "",
            "| Residual x | IC50 | Geometry | Scalar K (h) | Stable | max abs sectional | lambda_min | log10 cond | "
            "Straight asym. | Geodesic dep. | Geodesics | Profile D(-d) | Profile D(+d) | **A** | Profile pts not converged |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        d = r["profile_denominators"]
        out.append(f"| {r['residual_scale']:g} | {r['ic50']:g} | {r['geometry_status']} | {fmt(r['scalar_curvature'], 3)} | "
                   f"{r['scalar_stable']} | {fmt(r['max_abs_sectional'], 3)} | {fmt(r['lambda_min'], 3)} | "
                   f"{fmt(r['log10_condition'], 3)} | {fmt(r['straight_probe_asymmetry'], 3)} | "
                   f"{fmt(r['geodesic_departure'], 3)} | {r['geodesics_completed']}/{r['geodesics_attempted']} | "
                   f"{fmt(r['profile_delta_minus'], 3)} | {fmt(r['profile_delta_plus'], 3)} | {fmt(r['profile_asymmetry'], 3)} | "
                   f"{d['profile_not_converged']}/{d['requested']} |")
    out += ["", "Spearman rank correlation with the profile asymmetry `A` over the scenarios whose geometry did not fail "
            "(a failed scenario stays in the table with its status and is not dropped from the denominator above):", "",
            "| Predictor | Spearman rho | n |", "| --- | --- | --- |"]
    for name, _ in predictors:
        out.append(f"| {name} | {fmt(rho[name][0], 3)} | {rho[name][1]} |")
    out += ["", f"**Predeclared gate: {'MET' if met else 'NOT MET'}.** `rho(|scalar curvature|) = {fmt(k_rho, 3)}` "
            f"(threshold 0.7); best baseline `|rho| = {fmt(best_baseline, 3)}`.", "",
            f"![{title}](assets/{stem}.png)", "", f"![profiles](assets/{stem}_profiles.png)", ""]




for _file, _title, _stem, _note in (
    ("pkpd_gate.json", "PKPD strong-nonlinearity gate, v1: data-generating anchor (predeclared)", "pkpd_gate", ""),
    ("pkpd_gate_mle.json", "PKPD strong-nonlinearity gate, v2: MLE anchor (declared after v1)", "pkpd_gate_mle", ""),
):
    _g = load(_file)
    if _g:
        gate_section(_g, _title, _stem)


# ---- Monte Carlo sweep -------------------------------------------------------------------------
mc = load("mc_sweep.json")
if mc:
    det = mc["deterministic"]["scalar_curvature"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, seed in enumerate(mc["seeds"]):
        pts = sorted((r["samples"], r["scalar_curvature"]) for r in mc["monte_carlo"]
                     if r["seed"] == seed and r["scalar_curvature"] is not None)
        ax.semilogx([p[0] for p in pts], [p[1] for p in pts], "o-", color=style.SERIES[i], label=f"seed {seed}")
    ax.axhline(det, color=style.PINK, ls="--", label="deterministic expected FIM")
    ax.set_xlabel("Monte Carlo replicates per metric evaluation")
    ax.set_ylabel("scalar curvature")
    ax.set_title("MC-FIM curvature vs replicate count (MM, common random numbers)")
    ax.legend(fontsize=7)
    ax.grid(True, which="both")
    fig.tight_layout()
    fig.savefig(ASSETS / "mc_sweep.png", dpi=140)
    plt.close(fig)
    out += ["## Monte Carlo replicate sweep (generated; recorded evidence for the demotion)", "",
            f"Deterministic eta=0 expected-FIM scalar curvature on the same model and point: `{fmt(det)}`.", "",
            "| Replicates | seed | status | scalar K (h) | scalar K (h/2) | stable | seconds |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in mc["monte_carlo"]:
        out.append(f"| {r['samples']} | {r['seed']} | {r['status']} | {fmt(r['scalar_curvature'], 4)} | "
                   f"{fmt(r['refined_scalar_curvature'], 4)} | {r['scalar_stable']} | {r['seconds']} |")
    out += ["", "![MC sweep](assets/mc_sweep.png)", ""]

readme = DIR / "README.md"
text = readme.read_text()
block = f"{BEGIN}\n" + "\n".join(out) + f"\n{END}"
if BEGIN in text:
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    text = head + block + tail
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())
print("wrote", readme)
