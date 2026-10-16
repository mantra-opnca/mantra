#!/usr/bin/env python3
"""Render the hidden-Markov eta-search spike's numbers into
`validation/hidden_markov_eta_search_spike/README.md` from `reports/evidence.json` (issue #174).
`--check` writes nothing and fails when the page is out of date. The qualitative premises the
page's prose rests on (every converged Hessian positive definite, every TrustRegion miss a
radius-floor exit, ...) are asserted here, so a report that stops supporting them fails the render
instead of leaving the prose behind.

    python3 validation/scripts/render_hidden_markov_eta_search_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

SCENARIOS = [
    ("two_state", "`two_state`"),
    ("two_state_perturbed", "`two_state` (perturbed theta)"),
    ("three_state_mixed", "`three_state_mixed`"),
    ("three_state_mixed_perturbed", "`three_state_mixed` (perturbed theta)"),
    ("seizure_chain", "`seizure_chain` (the worked example's `generic_ode` model)"),
    ("seizure_chain_perturbed", "`seizure_chain` (perturbed theta)"),
]
CHAIN = ["PI", "T_CB", "T_BC"]
WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}


def pct(rate, digits=1):
    value = 100.0 * rate
    if abs(value - round(value)) < 1e-9 and round(value) in (0, 100):
        return f"{round(value)}%"
    return f"{value:.{digits}f}%"


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def exits(reasons):
    if not reasons:
        return "none"
    return ", ".join(f"`{name}` {count}" for name, count in sorted(reasons.items()))


def cells(concavity):
    """Every concavity cell the spike ran: the six scenarios and both ambiguity sweeps."""
    out = [(key, concavity[key]) for key, _ in SCENARIOS]
    for sweep in ("ambiguity_sweep", "ambiguity_sweep_perturbed"):
        out += [(f"{sweep}[{point['delta']}]", point["report"]) for point in concavity[sweep]]
    return out


def premises(concavity):
    for name, cell in cells(concavity):
        assert cell["damped_newton_final_indefinite_rate_overall"] == 0.0, name
        assert cell["trust_region_final_indefinite_rate_overall"] == 0.0, name
        assert cell["certificate_meeting"]["final_indefinite_rate"] == 0.0, name
        assert cell["trust_region_certificate_meeting_final_indefinite_rate"] == 0.0, name
        assert set(cell["trust_region_certificate_missing"]["exit_reasons"]) <= {"radius_floor"}, name
        assert set(cell["certificate_missing"]["exit_reasons"]) <= {"radius_floor", "damping_ceiling"}, name
        for group in ("certificate_missing", "trust_region_certificate_missing"):
            assert cell[group]["final_indefinite_rate"] in (0.0, None), (name, group)
        validation = cell["replica_validation"]
        assert validation["damped_newton_mismatches"] == 0 and validation["trust_region_mismatches"] == 0, name


def by_parameter(point):
    return {item["parameter"]: item for item in point["parameters"]}


def grid_point(grid, subjects, occasions):
    return next(p for p in grid if p["subjects"] == subjects and p["occasions_per_subject"] == occasions)


def summary_block(report):
    concavity = report["concavity"]
    seizure, perturbed = concavity["seizure_chain"], concavity["seizure_chain_perturbed"]
    tr = sorted([seizure["trust_region_certificate_rate"], perturbed["trust_region_certificate_rate"]])
    dn = sorted([seizure["damped_newton_certificate_rate"], perturbed["damped_newton_certificate_rate"]])
    subjects = sum(cell["subjects"] for _, cell in cells(concavity))
    original = report["scaling"]["grid"][0]["max_iterations"]
    raised = report["scaling_max_iterations_followup"]["grid"][0]["max_iterations"]
    return (
        "**Header finding: RQ1's premise does not hold, in an informative way.** Every certificate miss\n"
        "under `DampedNewton` and `TrustRegion` ends at an already **positive-definite** Hessian with\n"
        "**normal-magnitude** curvature, through the search's step-length floor (`radius_floor`, or\n"
        "`damping_ceiling` for some `DampedNewton` misses on the analytical scenarios), never at an\n"
        f"indefinite or flat one: {subjects:,} subjects, each searched under both optimizers. `TrustRegion`,\n"
        "expected to help because it handles indefinite curvature natively, does measurably *worse* than\n"
        "the default `DampedNewton` on the one scenario with a real `generic_ode` component\n"
        f"({pct(tr[0])}–{pct(tr[1])} certificate-pass rate against {pct(dn[0])}–{pct(dn[1])}), and neither a\n"
        "mismatched initial radius nor flat curvature explains why (§8; both tested and refuted). RQ2's\n"
        "short-design chain-logit recovery improves partially and unevenly with scale (the `PI` estimates\n"
        "tighten; `T_CB`/`T_BC` show no consistent trend) and is **not** an iteration-budget artifact:\n"
        f"raising the occasion fitter's `max_iterations` {raised / original:.2f}x ({original} to {raised})\n"
        "changes no certificate count (§9). Both gates land on \"no chain-specific engineering warranted,\n"
        "document as a known limitation\"."
    )


def replica_block(report):
    checked = {cell["replica_validation"]["checked"] for _, cell in cells(report["concavity"])}
    assert len(checked) == 1
    return (
        "Full numbers: `reports/evidence.json` (`concavity` section for RQ1, `scaling` for RQ2). The replica\n"
        f"is validated against `evaluate_subject_detailed` on a {checked.pop()}-subject sample of every cell before any\n"
        "number below is trusted: **0 mismatches** (converged flag or iteration count) in every cell, for\n"
        "both `DampedNewton` and `TrustRegion`."
    )


def certificate_block(report):
    concavity = report["concavity"]
    rows = []
    for key, label in SCENARIOS:
        cell = concavity[key]
        dn, tr = pct(cell["damped_newton_certificate_rate"]), pct(cell["trust_region_certificate_rate"])
        if key.startswith("seizure"):
            dn, tr = f"**{dn}**", f"**{tr}**"
        rows.append([label, str(cell["subjects"]), dn, tr])
    perturbed = concavity["seizure_chain_perturbed"]
    return (
        table(
            ["scenario", "subjects", "`DampedNewton` certificate rate", "`TrustRegion` certificate rate"],
            ["---", "--:", "--:", "--:"],
            rows,
        )
        + "\n\nOn the two analytical (no-ODE) scenarios `DampedNewton` and `TrustRegion` are statistically\n"
        "indistinguishable, at or near 100% either way. On `seizure_chain` (the one scenario with a\n"
        "nonlinear `generic_ode` structural component, the worked example the hidden-Markov recovery and\n"
        "generality evidence uses) `TrustRegion` is markedly *worse*, and worse still at a perturbed theta\n"
        "(a stand-in for a point partway through a real fit rather than the exact simulating truth):\n"
        f"{pct(perturbed['trust_region_certificate_rate'])} certificate-pass rate against `DampedNewton`'s "
        f"{pct(perturbed['damped_newton_certificate_rate'])}."
    )


def exit_block(report):
    concavity = report["concavity"]
    rows = []
    for key, label in SCENARIOS:
        cell = concavity[key]
        dn, tr = cell["certificate_missing"], cell["trust_region_certificate_missing"]
        rows.append(
            [
                label,
                f"{dn['subjects']}: {exits(dn['exit_reasons'])}",
                f"{tr['subjects']}: {exits(tr['exit_reasons'])}",
            ]
        )
    two_state, seizure = concavity["two_state"], concavity["seizure_chain"]
    perturbed = concavity["seizure_chain_perturbed"]
    tr_missing, tr_missing_p = seizure["trust_region_certificate_missing"], perturbed["trust_region_certificate_missing"]
    dn_missing = seizure["certificate_missing"]
    assert set(dn_missing["exit_reasons"]) == {"radius_floor"}
    all_cells = cells(concavity)
    subjects = sum(cell["subjects"] for _, cell in all_cells)
    return (
        f"Across **every** concavity cell ({len(all_cells)}: the six scenarios above and both 7-point ambiguity\n"
        f"sweeps, {subjects:,} subjects, each searched under both optimizers) the observed Hessian at the\n"
        "point either search reports is positive definite **every time**: `final_indefinite_rate` is `0.0`\n"
        "overall, in every certificate-meeting group and in every certificate-missing group, for both\n"
        "optimizers. Indefiniteness is common earlier in the search (`two_state`: "
        f"{pct(two_state['damped_newton_eta_zero_indefinite_rate'], 0)} of subjects\n"
        f"have an indefinite Hessian at `eta = 0`, {pct(two_state['damped_newton_any_iterate_indefinite_rate'], 0)} "
        "at some iterate under `DampedNewton`, the same \"common at the\n"
        "start, resolved by convergence\" pattern the\n"
        "[high-Omega `DampedNewton` spike](../damped_newton_high_omega_spike/README.md) found for\n"
        "`random_effect_transforms` models) but it is never present where a search stops.\n\n"
        "Certificate misses and how each search exited (subjects: exit reasons):\n\n"
        + table(
            ["scenario", "`DampedNewton` misses", "`TrustRegion` misses"],
            ["---", "---", "---"],
            rows,
        )
        + "\n\nEvery one of `TrustRegion`'s misses exits through `radius_floor`; on `seizure_chain` that is "
        f"{tr_missing['exit_reasons']['radius_floor']}/{tr_missing['subjects']}\n"
        f"unperturbed and {tr_missing_p['exit_reasons']['radius_floor']}/{tr_missing_p['subjects']} perturbed, "
        f"at a median final gradient norm of `{sci(tr_missing['median_final_gradient_norm'])}`/"
        f"`{sci(tr_missing_p['median_final_gradient_norm'])}`, close\n"
        "to, not wildly off from, the `1e-5` tolerance, with the Hessian at the exit point still positive\n"
        f"definite. `DampedNewton`'s misses on the same model ({dn_missing['subjects']}/{seizure['subjects']}, "
        f"{pct(dn_missing['subjects'] / seizure['subjects'])}) are the same mechanism: `radius_floor`\n"
        f"exit, median gradient norm `{sci(dn_missing['median_final_gradient_norm'])}`, positive-definite Hessian. "
        "Neither optimizer fails because of\n"
        "curvature; both stop because their step-length bookkeeping shrinks to its floor before the\n"
        "gradient norm formally clears `1e-5` at an already near-converged, well-posed point.\n"
        "`TrustRegion`'s Steihaug-Toint CG steps need many more of these radius-shrink cycles than\n"
        "`DampedNewton`'s Cholesky-damped Newton steps on this `generic_ode` curvature."
    )


def ambiguity_block(report):
    concavity = report["concavity"]
    sweep, perturbed = concavity["ambiguity_sweep"], concavity["ambiguity_sweep_perturbed"]
    deltas = [point["delta"] for point in sweep]
    labels = {max(deltas): " (well separated)", 1.0: " (`two_state`'s own default)", min(deltas): " (nearly indistinguishable)"}
    rows = []
    for point in sweep:
        r = point["report"]
        rows.append(
            [
                f"{point['delta']:g}{labels.get(point['delta'], '')}",
                pct(r["damped_newton_certificate_rate"]),
                pct(r["trust_region_certificate_rate"]),
                pct(r["damped_newton_eta_zero_indefinite_rate"]),
            ]
        )

    def span(points, field):
        values = [point["report"][field] for point in points]
        return f"{100 * min(values):.1f}–{100 * max(values):.1f}%"

    return (
        table(
            ["`DELTA` (state separation)", "`DampedNewton` certificate rate", "`TrustRegion` certificate rate", "eta=0 indefinite rate"],
            ["--:", "--:", "--:", "--:"],
            rows,
        )
        + f"\n\nCertificate rates are flat within noise across a {max(deltas) / min(deltas):.0f}x range of state separation:\n"
        f"`DampedNewton` {span(sweep, 'damped_newton_certificate_rate')} and `TrustRegion` "
        f"{span(sweep, 'trust_region_certificate_rate')} at the true theta,\n"
        f"{span(perturbed, 'damped_newton_certificate_rate')} and {span(perturbed, 'trust_region_certificate_rate')} "
        "at the perturbed theta (`reports/evidence.json`'s `ambiguity_sweep_perturbed`).\n"
        f"Indefiniteness at `eta = 0` does not track separation either: {span(sweep, 'damped_newton_eta_zero_indefinite_rate')} "
        f"at the true theta and\n{span(perturbed, 'damped_newton_eta_zero_indefinite_rate')} at the perturbed one, "
        "with no monotone trend in `DELTA`."
    )


def scaling_block(report):
    grid = report["scaling"]["grid"]
    seeds = {p["seeds_run"] for p in grid}
    budgets = {p["max_iterations"] for p in grid}
    assert len(seeds) == 1 and len(budgets) == 1
    points = ", ".join(f"{p['subjects']}x{p['occasions_per_subject']}" for p in grid)
    pi_truth = by_parameter(grid[0])["PI"]["truth"]
    rows = []
    for p in grid:
        params = by_parameter(p)
        rows.append(
            [
                str(p["subjects"]),
                str(p["occasions_per_subject"]),
                f"{p['certificate_hits']}/{p['seeds_run']}",
                *(pct(params[name]["median_relative_error"]) for name in ("CL", "V", "SHIFT")),
                f"{params['PI']['fitted_median']:.2f}",
                *(pct(params[name]["median_relative_error"]) for name in ("T_CB", "T_BC")),
            ]
        )
    return (
        f"{len(grid)} grid points (subjects x occasions/subject: {points}), {seeds.pop()} independently\n"
        "simulated-and-refit seeds each (`fit_trust_region_occasion_experimental`, "
        f"`max_iterations: {budgets.pop()}`), median of\nthe seeds' estimates per parameter:\n\n"
        + table(
            [
                "subjects",
                "occ./subj.",
                "certificate hits",
                "`CL` rel. err",
                "`V` rel. err",
                "`SHIFT` rel. err",
                f"`PI` median (truth `{pi_truth:g}`)",
                "`T_CB` rel. err",
                "`T_BC` rel. err",
            ],
            ["--:"] * 9,
            rows,
        )
    )


def scaling_prose_block(report):
    grid = report["scaling"]["grid"]
    subjects = sorted({p["subjects"] for p in grid})
    occasions = sorted({p["occasions_per_subject"] for p in grid})

    def err(name, s, o):
        return by_parameter(grid_point(grid, s, o))[name]["median_relative_error"]

    for s in subjects:
        cl = [err("CL", s, o) for o in occasions]
        assert cl == sorted(cl, reverse=True), "CL no longer improves monotonically with occasions"
    cl_text = ", ".join(
        f"{pct(err('CL', s, occasions[0]))} to {pct(err('CL', s, occasions[-1]))} at {s} subjects" for s in subjects
    )
    best = max(grid, key=lambda p: p["certificate_hits"])
    zero = [f"{p['subjects']}x{p['occasions_per_subject']}" for p in grid if p["certificate_hits"] == 0]
    return (
        "`CL`/`V`/`SHIFT`, driven directly by the observed concentrations rather than the latent chain,\n"
        "recover better with more occasions/subject at both subject counts (`CL`: "
        f"{cl_text}), so the harness reproduces the expected qualitative pattern\n"
        "before its answer on the harder question is read. The certificate-pass count reaches\n"
        f"{best['certificate_hits']}/{best['seeds_run']} at {best['subjects']}x{best['occasions_per_subject']} and is "
        f"0/{best['seeds_run']} at {', '.join(zero)}: it rises with scale, unevenly, and stays well short of routine\n"
        "(the baseline at the shipped short design is in\n"
        "[`hidden_markov_likelihoods`' generality table](../hidden_markov_likelihoods/README.md#generality-the-monte-carlo-metric-is-not-hidden-markov-only))."
    )


def fmt_set(values):
    return "{" + ", ".join(f"{v:.2f}" for v in values) + "}"


def chain_block(report):
    grid = report["scaling"]["grid"]
    smallest = grid_point(grid, 30, 2)
    largest = grid_point(grid, 60, 8)
    pi_truth = by_parameter(smallest)["PI"]["truth"]
    negative = {(p["subjects"], p["occasions_per_subject"]): sum(e < 0 for e in by_parameter(p)["PI"]["estimates"]) for p in grid}
    total = sum(len(by_parameter(p)["PI"]["estimates"]) for p in grid)
    medians_positive = all(by_parameter(p)["PI"]["fitted_median"] > 0 for p in grid)
    assert medians_positive and pi_truth < 0
    neg_text = ", ".join(f"{n} at {s}x{o}" for (s, o), n in negative.items() if n)

    def err(name, s, o):
        return by_parameter(grid_point(grid, s, o))[name]["median_relative_error"]

    occasions = sorted({p["occasions_per_subject"] for p in grid})
    comparisons = []
    for name in ("T_CB", "T_BC"):
        parts = []
        for o in occasions:
            small, large = err(name, 30, o), err(name, 60, o)
            word = "worse" if large > small else "better"
            parts.append(f"{pct(small)} to {pct(large)} ({word}) at {o} occasions")
        comparisons.append(f"`{name}` {'; '.join(parts)}")
    tbc = "T_BC"
    return (
        f"- **`PI`** (truth `{pi_truth:g}`): the median estimate is positive, on the wrong side of zero, at every\n"
        f"  grid point; {sum(negative.values())} of the {total} individual estimates are negative ({neg_text}).\n"
        f"  The spread narrows sharply with scale: `{fmt_set(by_parameter(smallest)['PI']['estimates'])}` at 30\n"
        f"  subjects/2 occasions against `{fmt_set(by_parameter(largest)['PI']['estimates'])}` at 60/8. A sign bias in\n"
        "  the median that shrinks in magnitude with more data looks like a real, if slow, identifiability\n"
        "  improvement rather than pure noise; `PI` is set by essentially one initial-state observation per\n"
        "  subject, so it is the thinnest-informed of the three chain parameters by construction.\n"
        "- **`T_CB`/`T_BC`**: no consistent improvement. `T_BC`'s spread is "
        f"`{fmt_set(by_parameter(smallest)[tbc]['estimates'])}` at\n"
        f"  30 subjects/2 occasions and `{fmt_set(by_parameter(largest)[tbc]['estimates'])}` at 60/8, not tighter. Going\n"
        f"  from 30 to 60 subjects moves the median relative error {comparisons[0]}; and\n"
        f"  {comparisons[1]}. With {smallest['seeds_run']} seeds per point no trend is\n"
        "  established on either axis. A parameter whose information comes from *transitions* is not\n"
        "  expected to improve with more subjects at a fixed short design, and this grid did not scale the\n"
        "  transition count per subject with subject count."
    )


def scorecard_block(report):
    concavity = report["concavity"]
    seizure, perturbed = concavity["seizure_chain"], concavity["seizure_chain_perturbed"]
    tr = sorted([seizure["trust_region_certificate_rate"], perturbed["trust_region_certificate_rate"]])
    dn = sorted([seizure["damped_newton_certificate_rate"], perturbed["damped_newton_certificate_rate"]])
    dn_missing = [cell["certificate_missing"]["subjects"] for key, cell in cells(concavity) if not key.startswith("ambiguity")]
    tr_missing = [seizure["trust_region_certificate_missing"]["subjects"], perturbed["trust_region_certificate_missing"]["subjects"]]
    deltas = [p["delta"] for p in concavity["ambiguity_sweep"]]
    grid = report["scaling"]["grid"]
    best = max(grid, key=lambda p: p["certificate_hits"])
    budget = grid[0]["max_iterations"]
    return (
        "**P1 — refuted, and in the wrong direction.** `TrustRegion` does not clear the certificate more\n"
        "often than `DampedNewton`; on the two analytical scenarios the two are statistically\n"
        "indistinguishable, and on `seizure_chain`, the worked example the hidden-Markov recovery and\n"
        f"generality evidence uses, `TrustRegion` is markedly worse ({pct(tr[0])}–{pct(tr[1])} against `DampedNewton`'s\n"
        f"{pct(dn[0])}–{pct(dn[1])}). \"Handles indefinite curvature natively\" is not the relevant property here: neither\n"
        "optimizer ever stops at indefinite curvature (§5.2).\n\n"
        "**P2 — refuted (in the reassuring direction).** Meeting the certificate implies a positive-definite\n"
        "final Hessian **every time**, not merely more than 90% of the time, in every cell and under both\n"
        "optimizers. The strict gradient certificate does correspond to a well-posed Laplace\n"
        "log-determinant here.\n\n"
        "**P3 — refuted on its own terms, but the underlying mechanism is confirmed by a different route.**\n"
        f"The certificate-missing group is too small under `DampedNewton` ({min(dn_missing)}–{max(dn_missing)} subjects per scenario cell) to\n"
        "compare indefiniteness rates against the certificate-meeting group directly. `TrustRegion`'s much\n"
        f"larger missing group on `seizure_chain` ({min(tr_missing)}–{max(tr_missing)} subjects) answers the question the prediction was\n"
        "after: **none** of those subjects has an indefinite final Hessian either, and every miss is\n"
        "`radius_floor`. Indefiniteness does not distinguish missing from meeting subjects under *either*\n"
        "optimizer; the mechanism is step-length bookkeeping, not the curvature the prediction targeted.\n\n"
        "**P4 — refuted.** Certificate-pass rate and eta=0 indefiniteness are flat across a "
        f"{max(deltas) / min(deltas):.0f}x range of\n"
        "state separation (§5.3), with or without a perturbed theta. Instability does not track how easily\n"
        "the states are told apart from data.\n\n"
        "**P5 — mixed; not the clean \"pure data-scaling artifact\" the prediction asked for.** `PI`'s estimates\n"
        "tighten toward truth with scale (§5.4), though its median stays on the wrong side of zero at every\n"
        "grid point. `T_CB`/`T_BC` show no consistent trend on either scaling axis. The prediction was too\n"
        "coarse: it treated the three chain logits as one thing. `PI` (initial-state, thinly informed by one\n"
        "observation per subject) moves toward identifiable; `T_CB`/`T_BC` (transition rates, whose\n"
        "information scales with transition *count*, which this grid did not hold fixed relative to\n"
        "subject count) do not, within the grid tested.\n\n"
        "**P6 — partially held.** The certificate-pass count rises above the shipped short-design baseline\n"
        f"(to {best['certificate_hits']}/{best['seeds_run']} at the largest point), so it is not stuck at 0 the way a hard structural limit would\n"
        "predict, but it does not approach routine either. The occasion fitter's `max_iterations: "
        f"{budget}` cap\nwas the open confound; §9 shows it is not the binding constraint."
    )


def radius_block(report):
    grid = report["trust_region_radius_sensitivity"]["grid"]
    deltas = sorted({g["initial_delta"] for g in grid})
    rows = []
    for delta in deltas:
        truth = next(g for g in grid if g["initial_delta"] == delta and g["eval"] == "truth")
        perturbed = next(g for g in grid if g["initial_delta"] == delta and g["eval"] == "perturbed")
        label = f"{delta:g}" + (" (shipped)" if delta == 1.0 else "")
        rows.append([label, pct(truth["certificate_rate"]), pct(perturbed["certificate_rate"]), f"{truth['mean_iterations']:.1f}"])
    subjects = {g["subjects"] for g in grid}
    assert len(subjects) == 1

    def span(kind):
        values = [g["certificate_rate"] for g in grid if g["eval"] == kind]
        return f"{100 * min(values):.0f}–{100 * max(values):.0f}%"

    truth_rows = sorted((g for g in grid if g["eval"] == "truth"), key=lambda g: g["initial_delta"])
    return (
        f"*Test*: `TrustRegion`'s certificate rate on all {subjects.pop()} `seizure_chain` replicate subjects, sweeping the\n"
        "initial radius (`crates/mantra-fit/examples/hidden_markov_eta_search_spike.rs`'s\n"
        "`trust_region_radius_sensitivity`, `reports/evidence.json`'s `trust_region_radius_sensitivity`):\n\n"
        + table(
            ["initial radius", "certificate rate (truth)", "certificate rate (perturbed)", "mean iterations (truth)"],
            ["--:", "--:", "--:", "--:"],
            rows,
        )
        + f"\n\n**Refuted.** Certificate rate is flat within noise ({span('truth')} / {span('perturbed')}) across a "
        f"{max(deltas) / min(deltas):,.0f}x range of\nstarting radius. A *smaller* starting radius costs more mean iterations "
        f"({truth_rows[0]['mean_iterations']:.1f} at {truth_rows[0]['initial_delta']:g}\nagainst "
        f"{next(g for g in truth_rows if g['initial_delta'] == 1.0)['mean_iterations']:.1f} at 1.0), "
        "the opposite of what \"the radius starts too large\" would predict. The initial\nradius is not the mechanism."
    )


def curvature_block(report):
    seizure = report["concavity"]["seizure_chain"]
    tr_missing = seizure["trust_region_certificate_missing"]
    tr_meeting_n = seizure["subjects"] - tr_missing["subjects"]
    rows = [
        [f"`TrustRegion` certificate-missing (n={tr_missing['subjects']})", f"{tr_missing['median_abs_final_eigenvalue']:.1f}"],
        [f"`TrustRegion` certificate-meeting (n={tr_meeting_n})", f"{seizure['trust_region_certificate_meeting_median_abs_final_eigenvalue']:.1f}"],
        [
            f"`DampedNewton` certificate-meeting (n={seizure['certificate_meeting']['subjects']})",
            f"{seizure['damped_newton_certificate_meeting_median_abs_final_eigenvalue']:.1f}",
        ],
    ]
    return table(["group", "median `abs(H)`"], ["---", "--:"], rows)


def remaining_block(report):
    concavity = report["concavity"]
    tr_missing = concavity["seizure_chain"]["trust_region_certificate_missing"]
    tr_missing_p = concavity["seizure_chain_perturbed"]["trust_region_certificate_missing"]
    return (
        "**What remains, consistent with every measurement here (not independently confirmed; see \"what\n"
        "was not done\" below):** `TrustRegion`'s missing group has a normal final curvature\n"
        f"(median `abs(H)` {tr_missing['median_abs_final_eigenvalue']:.1f}) and a final gradient norm close to the `1e-5` tolerance "
        f"(median `{sci(tr_missing['median_final_gradient_norm'])}`/`{sci(tr_missing_p['median_final_gradient_norm'])}`,\n"
        "§5.2): the search gets *close* to the mode and then cannot close the last small gap, ending at\n"
        f"median radius `{sci(tr_missing['median_final_radius'])}`, at the numerical floor."
    )


def budget_block(report):
    original = {(p["subjects"], p["occasions_per_subject"]): p for p in report["scaling"]["grid"]}
    raised = report["scaling_max_iterations_followup"]["grid"]
    rows = []
    for point in raised:
        key = (point["subjects"], point["occasions_per_subject"])
        before = original[key]
        for p, label in ((before, f"{before['max_iterations']} (original)"), (point, str(point["max_iterations"]))):
            counts = "`[" + ", ".join(str(c) for c in p["iteration_counts"]) + "]`"
            rows.append([str(p["subjects"]), str(p["occasions_per_subject"]), label, f"{p['certificate_hits']}/{p['seeds_run']}", counts, f"{p['seconds']:.0f}"])
        assert point["certificate_hits"] == before["certificate_hits"]
    worst, best = raised[0], raised[-1]
    ratio = worst["max_iterations"] / original[(worst["subjects"], worst["occasions_per_subject"])]["max_iterations"]
    converged = [c for c in best["iteration_counts"] if c < best["max_iterations"]]
    assert len(converged) == best["certificate_hits"]
    assert all(c <= original[(best["subjects"], best["occasions_per_subject"])]["max_iterations"] for c in converged)

    median_rows = []
    for point in raised:
        before = by_parameter(original[(point["subjects"], point["occasions_per_subject"])])
        after = by_parameter(point)
        for name in ("CL", "V", "SHIFT", *CHAIN):
            spread = max(before[name]["estimates"]) - min(before[name]["estimates"])
            moved = abs(after[name]["fitted_median"] - before[name]["fitted_median"])
            assert moved <= spread, (point["subjects"], name)
            median_rows.append(
                [
                    f"{point['subjects']}x{point['occasions_per_subject']}",
                    f"`{name}`",
                    f"{before[name]['fitted_median']:.3f}",
                    f"{after[name]['fitted_median']:.3f}",
                    f"{spread:.3f}",
                ]
            )
    return (
        f"The worst ({worst['subjects']} subjects/{worst['occasions_per_subject']} occasions) and best "
        f"({best['subjects']} subjects/{best['occasions_per_subject']} occasions) grid points were rerun at\n"
        f"`max_iterations: {worst['max_iterations']}` ({ratio:.2f}x), same {worst['seeds_run']} seeds, everything else unchanged\n"
        "(`reports/evidence.json`'s `scaling_max_iterations_followup`):\n\n"
        + table(
            ["subjects", "occ./subj.", "`max_iterations`", "certificate hits", "iteration counts per seed", "wall seconds"],
            ["--:", "--:", "--:", "--:", "---", "--:"],
            rows,
        )
        + "\n\n**The confound is resolved, against \"needs more outer iterations\".** The certificate count is\n"
        f"*identical* at {ratio:.2f}x the iteration budget, at both the worst and the best design point tested.\n"
        f"The {WORDS.get(len(converged), len(converged))} {best['subjects']}/{best['occasions_per_subject']} seeds that converge do so in "
        f"{min(converged)}–{max(converged)} iterations, under the original cap, so they were\n"
        "never budget-constrained; the others make no further progress up to the raised cap. The parameter\n"
        "medians move by less than the original run's seed-to-seed spread (max minus min of the seed\n"
        "estimates) for every parameter at both points:\n\n"
        + table(
            ["design", "parameter", f"median at {original[(worst['subjects'], worst['occasions_per_subject'])]['max_iterations']}", f"median at {worst['max_iterations']}", "seed spread at the original cap"],
            ["---", "---", "--:", "--:", "--:"],
            median_rows,
        )
    )


def decision_block(report):
    original = report["scaling"]["grid"][0]["max_iterations"]
    raised = report["scaling_max_iterations_followup"]["grid"][0]["max_iterations"]
    return (
        f"- **Gate 2.** The `max_iterations` confound is resolved (§9): raising it {raised / original:.2f}x changes no\n"
        "  certificate count, at either the worst or the best design point. **Document as a\n"
        "  fit-time/design limitation** (the hidden-Markov generality table does), not a design-time\n"
        "  warning rule: the three chain logits behave too differently under scaling (§5.4) for a single\n"
        "  simple threshold (subjects, occasions or iterations) to capture, and waiting longer does not\n"
        "  fix it."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "hidden_markov_eta_search_spike"
    report = json.loads((layer / "reports" / "evidence.json").read_text())
    premises(report["concavity"])
    render(
        layer / "README.md",
        {
            "summary": summary_block(report),
            "replica": replica_block(report),
            "certificate-rates": certificate_block(report),
            "exit-reasons": exit_block(report),
            "ambiguity": ambiguity_block(report),
            "scaling": scaling_block(report),
            "scaling-prose": scaling_prose_block(report),
            "chain-logits": chain_block(report),
            "scorecard": scorecard_block(report),
            "radius": radius_block(report),
            "curvature": curvature_block(report),
            "remaining": remaining_block(report),
            "budget": budget_block(report),
            "decision-gate-2": decision_block(report),
        },
        args.check,
        "python3 validation/scripts/render_hidden_markov_eta_search_spike.py",
    )


if __name__ == "__main__":
    main()
