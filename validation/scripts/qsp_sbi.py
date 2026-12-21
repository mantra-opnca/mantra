#!/usr/bin/env python3
"""QSP surrogate screening and ABC-SMC against independent references (issue #329, slice 5).

The model is the closed binding `L + R <-> C` (`fixtures/reactions/binding.model.json`). With
conservation, the complex obeys a Riccati equation, `dC/dt = a (C - r1)(C - r2)` with
`a = KON / V` and `r1 < r2` the roots of `a C^2 - (a (L0 + R0) + KOFF) C + a L0 R0`, whose
solution from `C(0) = 0` is `C(t) = r1 r2 (1 - E) / (r2 - r1 E)`, `E = exp(-a (r2 - r1) t)`.
That closed form is the reference simulator here (checked once against scipy's DOP853); no step
reads MANTRA's code.

1. Simulation-based calibration (Talts et al.) of `mantra qsp abc`. Each replicate draws
   `(KON, KOFF)` from the prior, observes the closed form at the protocol's times plus noise
   drawn uniformly in the ball of the final tolerance's radius under the request's distance,
   runs ABC-SMC, and records each axis's weighted probability integral transform (the
   particles' weight below the true value). Under that noise the ABC posterior is the exact
   posterior, so the transforms are uniform when the sampler is right.
2. The ABC posterior of one replicate against a grid quadrature of the same target, the prior
   times the indicator of the tolerance ball, evaluated with the closed form on a fine grid in
   the axes' charts.
3. `mantra qsp surrogate-cohort` at several screens `z` against the plain `mantra qsp cohort`
   of the same candidates: the share of plausible candidates past the hold-out that the screen
   rejected, against the hold-out's estimate of it, and the simulations saved.

Criteria, stated before the first run (`CRITERIA`).

    qsp_sbi.py [ROOT]            run the study and write the report and figures
    qsp_sbi.py [ROOT] --check    check the README against the report only
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/qsp_sbi")
REPORT = LAYER / "reports" / "qsp_sbi.json"
ASSETS = LAYER / "assets"
FIXTURE = Path("fixtures/reactions/binding.model.json")
TIMES = [0.5, 2.0, 8.0, 40.0]
SEED = 20261221
SCALE = 0.1
SCHEDULE = [8.0, 4.0, 2.0, 1.0]
PARTICLES = 100
# The grid replicate's particles: more, so its Monte Carlo error is small beside the grid's.
GRID_PARTICLES = 1000
REPLICATES = 200
GRID = 801
SCREENS = [0.0, 1.0, 2.0]
FLAGS = ["--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-12"]
PRIOR = {"KON": (0.05, 5.0), "KOFF": (0.02, 2.0), "KOFF_median": 0.2, "KOFF_sd_log": 1.0}

# Stated before the first run.
CRITERIA = {
    # Each axis's transforms in ten equal bins: the chi-square test's p-value.
    "sbc_chi_square_p": 0.005,
    # Each axis's transforms: the Kolmogorov-Smirnov test's p-value against the uniform.
    "sbc_ks_p": 0.005,
    # The grid's distribution function at the ABC's weighted quantile `q_p` lies within this
    # many binomial standard errors `sqrt(p (1 - p) / ESS)` of `p`, at p = 0.05, 0.5, 0.95.
    "grid_standard_errors": 4.0,
    # The closed form against scipy's DOP853 at rtol 1e-12 (relative, floored at 1e-12).
    "closed_form": 1e-8,
}


def parameters(kon, koff):
    model = json.loads(FIXTURE.read_text())
    values = {p["id"]: p["value"] for p in model["scientific_model"]["parameters"]}
    values["KON"], values["KOFF"] = kon, koff
    return values


def complex_closed_form(kon, koff, times=TIMES):
    """The complex concentration at `times`, vectorized over arrays of KON and KOFF."""
    p = parameters(1.0, 1.0)
    v, l0, r0 = p["V"], p["L0"] * p["V"], p["R0"] * p["V"]
    kon, koff = np.asarray(kon, dtype=float), np.asarray(koff, dtype=float)
    a = kon / v
    b = a * (l0 + r0) + koff
    disc = np.sqrt(b * b - 4.0 * a * a * l0 * r0)
    r1 = (b - disc) / (2.0 * a)
    r2 = (b + disc) / (2.0 * a)
    out = []
    for t in times:
        e = np.exp(-a * (r2 - r1) * t)
        out.append(r1 * r2 * (1.0 - e) / (r2 - r1 * e) / v)
    return np.stack(out, axis=-1)


def complex_scipy(kon, koff):
    p = parameters(kon, koff)

    def f(_t, y):
        l, r, c = y
        bind = p["KON"] * l * r / p["V"]
        unbind = p["KOFF"] * c
        return [unbind - bind, unbind - bind, bind - unbind]

    y0 = [p["L0"] * p["V"], p["R0"] * p["V"], 0.0]
    solution = solve_ivp(f, (0.0, TIMES[-1]), y0, method="DOP853", t_eval=TIMES,
                         rtol=1e-12, atol=1e-14)
    return solution.y[2] / p["V"]


def protocol():
    return {
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-sbi",
        "context_of_use": {"question": "Which binding constants explain one system's complex?",
                           "intended_outputs": ["complex concentration"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{"id": "baseline", "condition": "baseline", "split": "calibration",
                         "initial_state": {"policy": "declared"}, "interventions": [],
                         "outputs": [{"endpoint": "COMPLEX", "times": TIMES}]}],
    }


def axes():
    return [
        {"parameter": "KON", "unit": "L/(nmol.h)", "lower": PRIOR["KON"][0],
         "upper": PRIOR["KON"][1], "measure": {"kind": "uniform", "chart": "log"}},
        {"parameter": "KOFF", "unit": "1/h", "lower": PRIOR["KOFF"][0], "upper": PRIOR["KOFF"][1],
         "measure": {"kind": "log_normal", "median": PRIOR["KOFF_median"],
                     "sd_log": PRIOR["KOFF_sd_log"]}},
    ]


def abc_request(seed, particles):
    return {
        "schema_version": "mantra.qsp-abc-request/v1alpha1",
        "axes": axes(),
        "distance": {"kind": "scaled_euclidean", "scales": {"COMPLEX": SCALE}},
        "schedule": {"kind": "fixed", "tolerances": SCHEDULE},
        "kernel": {"kind": "gaussian", "covariance_scale": 2.0},
        "particles": particles,
        "max_attempts_per_particle": 5000,
        "levels": [0.05, 0.5, 0.95],
        "seed": seed,
    }


def draw_prior(rng):
    """One prior draw, by rejection on the truncated log-normal axis."""
    lo, hi = np.log(PRIOR["KON"][0]), np.log(PRIOR["KON"][1])
    kon = float(np.exp(rng.uniform(lo, hi)))
    while True:
        koff = float(np.exp(np.log(PRIOR["KOFF_median"]) + PRIOR["KOFF_sd_log"] * rng.standard_normal()))
        if PRIOR["KOFF"][0] <= koff <= PRIOR["KOFF"][1]:
            return kon, koff


def ball_noise(rng, radius, n):
    direction = rng.standard_normal(n)
    direction /= np.linalg.norm(direction)
    return radius * rng.uniform() ** (1.0 / n) * direction


def measurements(values):
    return {
        "schema_version": "mantra.qsp-measurements/v1alpha1",
        "protocol": "binding-sbi",
        "rows": [{"experiment": "baseline", "endpoint": "COMPLEX", "time": t,
                  "record": {"kind": "observation", "value": float(v)}}
                 for t, v in zip(TIMES, values)],
    }


def run_abc(mantra, tmp, name, observed, seed, particles):
    (tmp / f"{name}.measurements.json").write_bytes(json.dumps(measurements(observed)).encode())
    (tmp / f"{name}.request.json").write_bytes(json.dumps(abc_request(seed, particles)).encode())
    out = subprocess.run(
        [mantra, *FLAGS, "qsp", "abc", str(FIXTURE), str(tmp / "protocol.json"),
         str(tmp / f"{name}.measurements.json"), str(tmp / f"{name}.request.json")],
        check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def weighted_pit(report, k, truth):
    return float(sum(p["weight"] for p in report["particles"] if p["point"][k] < truth))


def grid_reference(observed):
    """The target's marginal distribution functions in the charts, on the grid's nodes."""
    lkon = np.linspace(np.log(PRIOR["KON"][0]), np.log(PRIOR["KON"][1]), GRID)
    lkoff = np.linspace(np.log(PRIOR["KOFF"][0]), np.log(PRIOR["KOFF"][1]), GRID)
    kk, ff = np.meshgrid(lkon, lkoff, indexing="ij")
    simulated = complex_closed_form(np.exp(kk), np.exp(ff))
    d = np.sqrt((((simulated - observed) / SCALE) ** 2).sum(axis=-1))
    prior = np.exp(-0.5 * ((ff - np.log(PRIOR["KOFF_median"])) / PRIOR["KOFF_sd_log"]) ** 2)
    mass = prior * (d <= SCHEDULE[-1])
    mass /= mass.sum()
    return lkon, lkoff, mass.sum(axis=1), mass.sum(axis=0), int((d <= SCHEDULE[-1]).sum())


def cohort_request(candidates):
    return {
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": [
            {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
             "measure": {"kind": "uniform", "chart": "log"}},
            {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
             "measure": {"kind": "uniform", "chart": "log"}},
        ],
        "rules": [
            {"id": "late_complex", "experiment": "baseline", "endpoint": "COMPLEX",
             "read": {"kind": "at", "time": 40.0}, "lower": 1.0, "upper": 2.2},
            {"id": "early_peak", "experiment": "baseline", "endpoint": "COMPLEX",
             "read": {"kind": "maximum_over", "times": [0.5, 2.0]}, "lower": 0.6},
        ],
        "candidates": candidates,
        "seed": SEED,
    }


def clopper_pearson(k, n, level=0.99):
    if n == 0:
        return (0.0, 1.0)
    a = (1 - level) / 2
    lo = stats.beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return (float(lo), float(hi))


def surrogate_study(mantra, tmp):
    candidates, pilot, holdout = 2000, 200, 300
    (tmp / "cohort.json").write_bytes(json.dumps(cohort_request(candidates)).encode())
    subprocess.run([mantra, *FLAGS, "qsp", "cohort", str(FIXTURE), str(tmp / "protocol.json"),
                    str(tmp / "cohort.json"), "--ledger", str(tmp / "plain.ndjson")],
                   check=True, capture_output=True)
    plain = [json.loads(line) for line in (tmp / "plain.ndjson").read_text().splitlines()[1:]]
    rows = []
    for z in SCREENS:
        request = {
            "schema_version": "mantra.qsp-surrogate-cohort-request/v1alpha1",
            "cohort": cohort_request(candidates), "pilot": pilot, "holdout": holdout,
            "surrogate": {"length_scales": [0.05, 0.1, 0.2, 0.4, 0.8, 1.6], "sweeps": 2,
                          "nugget": 1e-6, "z": z},
        }
        (tmp / "surrogate.json").write_bytes(json.dumps(request).encode())
        started = time.perf_counter()
        out = subprocess.run(
            [mantra, *FLAGS, "qsp", "surrogate-cohort", str(FIXTURE), str(tmp / "protocol.json"),
             str(tmp / "surrogate.json"), "--ledger", str(tmp / "screened.ndjson")],
            check=True, capture_output=True, text=True)
        seconds = time.perf_counter() - started
        report = json.loads(out.stdout)
        screened = [json.loads(line) for line in (tmp / "screened.ndjson").read_text().splitlines()[1:]]
        rest = range(pilot + holdout, candidates)
        plausible = [k for k in rest if plain[k]["status"]["kind"] == "accepted"]
        lost = [k for k in plausible if screened[k]["status"]["kind"] == "surrogate_screened"]
        identical = all(screened[k] == plain[k] for k in range(candidates)
                        if screened[k]["status"]["kind"] != "surrogate_screened")
        h = report["holdout"]
        h_plausible = h["proposed_accepted"] + h["screened_accepted"]
        interval = clopper_pearson(h["screened_accepted"], h_plausible)
        realized = len(lost) / len(plausible) if plausible else None
        rows.append({
            "z": z,
            "simulations": report["simulations"],
            "plain_simulations": sum(1 for r in plain if r["status"]["kind"] != "impossible_bounds"),
            "screened": report["screened"],
            "holdout_false_reject_rate": h["false_reject_rate"],
            "holdout_false_accept_rate": h["false_accept_rate"],
            "holdout_interval_99": interval,
            "rest_plausible": len(plausible),
            "rest_lost": len(lost),
            "realized_false_reject_rate": realized,
            "unscreened_rows_identical": identical,
            "seconds": round(seconds, 2),
        })
    return {"candidates": candidates, "pilot": pilot, "holdout": holdout, "screens": rows}


def run_study(root_dir, mantra):
    rng = np.random.default_rng(SEED)
    # The closed form against scipy at a few prior draws.
    closed = []
    for _ in range(5):
        kon, koff = draw_prior(rng)
        a, b = complex_closed_form(kon, koff), complex_scipy(kon, koff)
        closed.append(float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12))))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "protocol.json").write_bytes(json.dumps(protocol()).encode())
        # 1. Simulation-based calibration.
        pits = {"KON": [], "KOFF": []}
        ess, simulations = [], []
        started = time.perf_counter()
        truths = []
        for r in range(REPLICATES):
            kon, koff = draw_prior(rng)
            observed = complex_closed_form(kon, koff) + SCALE * ball_noise(rng, SCHEDULE[-1], len(TIMES))
            report = run_abc(mantra, tmp, "sbc", observed, SEED + 1 + r, PARTICLES)
            assert report["status"]["kind"] == "completed", report["status"]
            pits["KON"].append(weighted_pit(report, 0, kon))
            pits["KOFF"].append(weighted_pit(report, 1, koff))
            ess.append(report["generations"][-1]["effective_sample_size"])
            simulations.append(report["simulations"])
            truths.append([kon, koff])
        sbc_seconds = time.perf_counter() - started
        sbc = {"replicates": REPLICATES, "particles": PARTICLES, "schedule": SCHEDULE,
               "seconds": round(sbc_seconds, 1), "truths": truths, "pit": pits,
               "effective_sample_size": {"min": min(ess), "median": float(np.median(ess))},
               "simulations": {"median": float(np.median(simulations)), "max": max(simulations)},
               "axes": {}}
        for axis, values in pits.items():
            counts, _ = np.histogram(values, bins=10, range=(0.0, 1.0))
            sbc["axes"][axis] = {
                "bins": counts.tolist(),
                "chi_square_p": float(stats.chisquare(counts).pvalue),
                "ks_p": float(stats.kstest(values, "uniform").pvalue),
            }
        # 2. One replicate against the grid.
        truth = (0.8, 0.3)
        observed = complex_closed_form(*truth) + SCALE * ball_noise(rng, SCHEDULE[-1], len(TIMES))
        report = run_abc(mantra, tmp, "grid", observed, SEED, GRID_PARTICLES)
        lkon, lkoff, m_kon, m_koff, inside = grid_reference(observed)
        ess_grid = report["generations"][-1]["effective_sample_size"]
        grid = {"truth": truth, "observed": observed.tolist(), "nodes": GRID, "nodes_inside": inside,
                "effective_sample_size": ess_grid, "axes": {}}
        for k, (axis, nodes, mass) in enumerate([("KON", lkon, m_kon), ("KOFF", lkoff, m_koff)]):
            cdf = np.cumsum(mass)
            chart = [np.log(p["point"][k]) for p in report["particles"]]
            weights = [p["weight"] for p in report["particles"]]
            order = np.argsort(chart)
            rows = []
            for level, q in zip(report["levels"], report["summaries"][k]["quantiles"]):
                at = float(np.interp(np.log(q), nodes, cdf))
                se = float(np.sqrt(level * (1 - level) / ess_grid))
                rows.append({"level": level, "abc_quantile": q, "grid_cdf_at_it": at,
                             "standard_errors": abs(at - level) / se})
            grid["axes"][axis] = {
                "levels": rows,
                "grid_nodes": nodes.tolist(), "grid_cdf": cdf.tolist(),
                "abc_chart": np.array(chart)[order].tolist(),
                "abc_cdf": np.cumsum(np.array(weights)[order]).tolist(),
            }
        # 3. The surrogate's screens.
        surrogate = surrogate_study(mantra, tmp)
    report = {
        "schema": "mantra.validation.qsp-sbi/v1",
        "seed": SEED,
        "flags": FLAGS,
        "criteria": CRITERIA,
        "closed_form_against_scipy": max(closed),
        "sbc": sbc,
        "grid": grid,
        "surrogate": surrogate,
    }
    report["holds"] = verdicts(report)
    stamp(report, root_dir)
    (root_dir / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root_dir / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figures(root_dir, report)


def verdicts(report):
    c = report["criteria"]
    out = {"closed_form": report["closed_form_against_scipy"] <= c["closed_form"]}
    for axis, s in report["sbc"]["axes"].items():
        out[f"sbc_{axis}"] = s["chi_square_p"] >= c["sbc_chi_square_p"] and s["ks_p"] >= c["sbc_ks_p"]
    for axis, g in report["grid"]["axes"].items():
        out[f"grid_{axis}"] = all(r["standard_errors"] <= c["grid_standard_errors"] for r in g["levels"])
    for row in report["surrogate"]["screens"]:
        out[f"surrogate_z{row['z']:g}_rows_identical"] = row["unscreened_rows_identical"]
    return out


def figures(root_dir, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    assets = root_dir / ASSETS
    assets.mkdir(parents=True, exist_ok=True)

    sbc = report["sbc"]
    n = sbc["replicates"]
    fig, axes_ = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    expected = n / 10
    band = stats.binom.ppf([0.005, 0.995], n, 0.1)
    for ax, (axis, s), colour in zip(axes_, sbc["axes"].items(), style.SERIES):
        ax.bar(np.arange(10) / 10 + 0.05, s["bins"], width=0.09, color=colour, label="replicates")
        ax.axhspan(band[0], band[1], color=style.TEXT_MUTED, alpha=0.2, label="99% band, uniform")
        ax.axhline(expected, color=style.TEXT_MUTED, ls="--", lw=1)
        ax.set_xlabel(f"weighted rank of the true {axis}")
        ax.set_title(f"{axis}: chi-square p {s['chi_square_p']:.2f}, KS p {s['ks_p']:.2f}")
    axes_[0].set_ylabel(f"replicates of {n}")
    axes_[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(assets / "sbc.svg")
    plt.close(fig)

    grid = report["grid"]
    fig, axes_ = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (axis, g) in zip(axes_, grid["axes"].items()):
        ax.plot(g["grid_nodes"], g["grid_cdf"], color=style.TEXT_MUTED, lw=2, label="grid quadrature")
        ax.step(g["abc_chart"], g["abc_cdf"], where="post", color=style.TEAL, label="ABC-SMC particles")
        lo, hi = g["abc_chart"][0], g["abc_chart"][-1]
        ax.set_xlim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.set_xlabel(f"ln {axis}")
        ax.set_ylabel("posterior distribution function")
        ax.set_title(f"{axis}, ESS {grid['effective_sample_size']:.0f}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(assets / "grid.svg")
    plt.close(fig)

    rows = report["surrogate"]["screens"]
    z = [r["z"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    held = [r["holdout_false_reject_rate"] for r in rows]
    lo = [h - r["holdout_interval_99"][0] for h, r in zip(held, rows)]
    hi = [r["holdout_interval_99"][1] - h for h, r in zip(held, rows)]
    left.errorbar(z, held, yerr=[lo, hi], fmt="o", color=style.ORANGE, capsize=4,
                  label="hold-out estimate, 99% interval")
    left.plot(z, [r["realized_false_reject_rate"] for r in rows], "s", color=style.TEAL,
              label="realized past the hold-out")
    left.set_xlabel("screen z")
    left.set_ylabel("plausible candidates rejected")
    left.legend(fontsize=8)
    right.plot(z, [r["simulations"] / r["plain_simulations"] for r in rows], "o-", color=style.PURPLE)
    right.set_xlabel("screen z")
    right.set_ylabel("simulations, share of the plain cohort's")
    right.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(assets / "surrogate.svg")
    plt.close(fig)


def block(report):
    holds = report["holds"]
    sbc = report["sbc"]
    rows = [["closed form against scipy", f"{report['closed_form_against_scipy']:.1e}",
             f"at most {report['criteria']['closed_form']:.0e}", "yes" if holds["closed_form"] else "no"]]
    for axis, s in sbc["axes"].items():
        rows.append([f"SBC, {axis}", f"chi-square p {s['chi_square_p']:.3f}, KS p {s['ks_p']:.3f}",
                     f"both at least {report['criteria']['sbc_chi_square_p']}",
                     "yes" if holds[f"sbc_{axis}"] else "no"])
    for axis, g in report["grid"]["axes"].items():
        worst = max(r["standard_errors"] for r in g["levels"])
        rows.append([f"grid, {axis}", f"worst level {worst:.2f} standard errors",
                     f"at most {report['criteria']['grid_standard_errors']:g}",
                     "yes" if holds[f"grid_{axis}"] else "no"])
    srows = []
    for r in report["surrogate"]["screens"]:
        lo, hi = r["holdout_interval_99"]
        srows.append([f"{r['z']:g}", f"{r['simulations']} of {r['plain_simulations']}",
                      f"{r['holdout_false_reject_rate']:.3f} [{lo:.3f}, {hi:.3f}]",
                      f"{r['realized_false_reject_rate']:.3f} ({r['rest_lost']} of {r['rest_plausible']})",
                      "yes" if lo <= r["realized_false_reject_rate"] <= hi else "no",
                      "yes" if r["unscreened_rows_identical"] else "no"])
    lines = [
        f"Recorded at {describe(report)}, MANTRA under `{' '.join(report['flags'])}`. SBC: "
        f"{sbc['replicates']} replicates of {sbc['particles']} particles under tolerances "
        f"{', '.join(f'{t:g}' for t in sbc['schedule'])}, final effective sample sizes from "
        f"{sbc['effective_sample_size']['min']:.0f} (median {sbc['effective_sample_size']['median']:.0f}), "
        f"{sbc['seconds']:.0f} s in all.",
        "",
        table(["check", "measured", "criterion", "holds"], ["---", "---", "---", "---"], rows),
        "",
        "![Simulation-based calibration](assets/sbc.svg)",
        "",
        "![The ABC posterior against the grid](assets/grid.svg)",
        "",
        f"The surrogate screen on {report['surrogate']['candidates']} candidates (pilot "
        f"{report['surrogate']['pilot']}, hold-out {report['surrogate']['holdout']}), against the plain "
        "cohort of the same candidates:",
        "",
        table(["z", "simulations", "hold-out false rejects, 99% interval", "realized past the hold-out",
               "inside the interval", "unscreened rows identical"],
              ["---:", "---:", "---", "---", "---", "---"], srows),
        "",
        "![The screen's errors and savings](assets/surrogate.svg)",
    ]
    return "\n".join(lines)


def render(root_dir, check):
    report_path = root_dir / REPORT
    readme = root_dir / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "qsp-sbi:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand qsp-sbi`")
        return
    report = json.loads(report_path.read_text())
    assert report["holds"] == verdicts(report), "the verdicts are not the report's numbers"
    rendered = replace_block(text, "qsp-sbi", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mantra", default="target/release/mantra", help="the binary to run")
    args = parser.parse_args()
    root_dir = Path(args.root).resolve()
    if not args.check:
        run_study(root_dir, str((root_dir / args.mantra).resolve()))
    render(root_dir, args.check)


if __name__ == "__main__":
    main()
