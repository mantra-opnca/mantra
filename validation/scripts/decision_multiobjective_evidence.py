#!/usr/bin/env python3
"""Multi-objective and mixed decision validation (issue #66, stage 6).

`python3 validation/scripts/decision_multiobjective_evidence.py .` runs the real `mantra design` CLI
and checks each result against references written here with no MANTRA code: a brute-force dominance
check of the Pareto front, a closed-form interval solution of the continuous lexicographic search, the
closed-form inner optimum of every discrete-interval branch of a mixed search, a brute-force
search over cutpoints for the fitted-threshold search, and a dense closed-form front for the
nondominated archive of a mixed `pareto_optimize` search (issue #350). Regenerates
validation/decision_multiobjective/README.md. Exits non-zero on any disagreement.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

WTS = [6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0]
GROUP = ["LIGHT"] * 6 + ["HEAVY"] * 6
T12 = 12.0
T40 = 40.0


def params(wt):
    return 4.0 * (wt / 70.0) ** 0.75, 20.0 * wt / 70.0, 1.2


def cum_auc(t, wt):
    if t <= 0:
        return 0.0
    cl, v, ka = params(wt)
    k = cl / v
    return ka / (v * (ka - k)) * ((1 - math.exp(-k * t)) / k - (1 - math.exp(-ka * t)) / ka)


def group_rmse(level, dose):
    logs = [math.log(dose * cum_auc(12.0, w) / T12) for w, g in zip(WTS, GROUP) if g == level]
    return math.sqrt(sum(x * x for x in logs) / len(logs))


def metric(kind, end):
    return {"target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": end}, "event_side": "after"},
            "metric": {"kind": kind}}


def group_loss(cid, level, priority, tol=None):
    c = {"id": cid, "role": "objective", "priority": priority, "scope": {"kind": "dose_tag", "tag": "GROUP", "level": level},
         "statistic": {"kind": "target_loss", "metric": metric("integral", 12.0), "error": "log_ratio",
                       "target": T12, "reduction": "rmse"}}
    if tol is not None:
        c["tie_tolerance"] = tol
    return c


def request(decisions, criteria, strategy, combination=None):
    r = {"schema_version": "mantra.decision-request/v1alpha1", "decisions": decisions, "criteria": criteria, "strategy": strategy}
    if combination:
        r["combination"] = combination
    return r


def dose_decision(domain, bands=None):
    d = {"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"}, "domain": domain, "unit": "mg"}
    if bands:
        d["bands"] = bands
    return d


def run(root, name, req):
    fx = root / "validation/decision_multiobjective/fixtures"
    (fx / f"{name}.decision-request.json").write_bytes((json.dumps(req, indent=2) + "\n").encode())
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    out = root / f"validation/decision_multiobjective/reports/{name}.json"
    src = "validation/decision/fixtures"
    subprocess.run([binary, "design", f"{src}/decision_oral.model.json", f"{src}/decision_oral.events.json",
                    str(fx / f"{name}.decision-request.json"), "--output", str(out)], check=True, cwd=root)
    return json.loads(out.read_text())


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


# Issue #350: the interval enumerated, the dose continuous, an exposure cap that removes the highest doses.
TAUS = [6.0, 8.0, 12.0, 18.0]
DOSE_BOX = (1.0, 300.0)
CAP = 45.0
SEARCH_SEED = 20261226
FRESH_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88]


def archive_costs(tau, dose):
    """Closed form: the two groups' losses over 0-24 h and the highest child's AUC over 0-12 h."""
    auc = lambda t, w: dose * (cum_auc(t, w) + cum_auc(t - tau, w))
    loss = lambda level: math.sqrt(sum(math.log(auc(24.0, w) / T40) ** 2 for w, g in zip(WTS, GROUP) if g == level) / 6)
    return loss("LIGHT"), loss("HEAVY"), max(auc(12.0, w) for w in WTS)


def archive_request(population=None):
    losses = [group_loss("light", "LIGHT", 1), group_loss("heavy", "HEAVY", 2)]
    for c in losses:
        c["statistic"].update(metric=metric("integral", 24.0), target=T40)
    cap = {"id": "highest_auc12", "role": "hard_constraint", "relation": "<=", "bound": CAP,
           "statistic": {"kind": "metric_summary", "summary": "maximum", "metric": metric("integral", 12.0)}}
    strategy = {"kind": "pareto_optimize",
                "algorithm": {"kind": "epsilon_constraint", "primary_objective": "light", "caps_per_objective": 12}}
    r = request([{"id": "interval", "kind": "dose_interval", "selector": {"kind": "all_doses"},
                  "domain": {"kind": "discrete", "values": TAUS}, "unit": "h"},
                 dose_decision({"kind": "continuous", "lower": DOSE_BOX[0], "upper": DOSE_BOX[1], "initial": 30.0})],
                losses + [cap], strategy, {"kind": "pareto"})
    if population:
        r["population"] = {"kind": "population", "draws": population, "seed": SEARCH_SEED}
        # A cap on the highest of many random children is not a design rule: the mean stands in for it.
        cap["statistic"]["summary"] = "mean"
        # Every evaluation solves each child under each draw, so the population front has fewer caps.
        strategy["algorithm"]["caps_per_objective"] = 6
        strategy["verification"] = {"seeds": FRESH_SEEDS}
        strategy["selection"] = {"kind": "weights", "weights": {"light": 1.0, "heavy": 1.0}}
    return r


def archive_section(root, failures):
    """The archive of a mixed search against a dense closed form, then its fresh draws."""
    rep = run(root, "pareto_archive", archive_request())
    search, cands = rep["pareto_search"], rep["candidates"]
    point = lambda c: (c["assignment"]["interval"][0], c["assignment"]["dose"][0])
    archive = [cands[i] for i in rep["selection"]["front"]]
    got = [archive_costs(*point(c)) for c in archive]
    # The report's own numbers, and the constraint, at every member.
    value_gap = max(abs(g[k] - c["cost_vector"][k]) for g, c in zip(got, archive) for k in (0, 1))
    cap_ok = all(g[2] <= CAP * (1 + 1e-9) for g in got)
    n = 4000
    lo, hi = (math.log(x) for x in DOSE_BOX)
    dense = [(tau, d, *archive_costs(tau, d)) for tau in TAUS
             for d in (math.exp(lo + (hi - lo) * k / n) for k in range(n + 1))]
    feasible = sorted((r for r in dense if r[4] <= CAP), key=lambda r: (r[2], r[3]))
    front, best = [], math.inf
    for r in feasible:
        if r[3] < best:
            front.append(r)
            best = r[3]
    # How far inside the dense front's dominated region a member is, and how far the archive leaves
    # the dense front uncovered, both in the objectives' own units.
    behind = max(max(min(g[0] - f[2], g[1] - f[3]) for f in front) for g in got)
    uncovered = max(min(max(g[0] - f[2], g[1] - f[3]) for g in got) for f in front)
    converged = search["counts"]["subproblems_converged"], search["counts"]["subproblems"]
    ok = value_gap < 1e-7 and cap_ok and behind < 1e-5 and uncovered < 0.05
    if not ok:
        failures.append(f"archive: value gap {value_gap}, cap {cap_ok}, behind {behind}, uncovered {uncovered}")

    pop = run(root, "pareto_archive_population", archive_request(50))
    ps = pop["pareto_search"]
    members = pop["selection"]["front"]
    sets = ps["verification"]["sets"]
    if any([m["candidate"] for m in s["members"]] != members for s in sets):
        failures.append("a fresh-draw set left out an archive member")
    rows = [[s["seed"], len(s["members"]), s["failed"], s["infeasible"], s["dominance_reversals"],
             f"{max((m.get('regret') or 0.0) for m in s['members']):.2g}"] for s in sets]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ax.plot([f[2] for f in front], [f[3] for f in front], color=style.TEXT_MUTED, lw=4, alpha=0.5,
            label="closed form, dense")
    ax.scatter([g[0] for g in got], [g[1] for g in got], color=style.TEAL, s=26, zorder=3,
               label=f"archive ({len(got)} regimens)")
    ax.set_title("Archive of a mixed search")
    ax = axes[1]
    cost = {m: pop["candidates"][m]["cost_vector"] for m in members}
    for k, s in enumerate(sets):
        kept = [m for m in s["members"] if m["costs"]]
        ax.scatter([m["costs"][0] for m in kept], [m["costs"][1] for m in kept], color=style.TEXT_MUTED, s=8, alpha=0.6,
                   label=f"each of {len(sets)} fresh populations" if k == 0 else None)
    ax.scatter([cost[m][0] for m in members], [cost[m][1] for m in members], color=style.TEAL, s=26, zorder=3,
               label="search population")
    ax.set_title("The same regimens on fresh draws")
    for ax in axes:
        ax.set_xlabel("LIGHT group: RMSE of log(AUC/target)")
        ax.set_ylabel("HEAVY group: RMSE of log(AUC/target)")
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "validation/decision_multiobjective/assets/pareto_archive.png", dpi=140)
    plt.close(fig)

    c = search["counts"]
    intervals = sorted({point(a)[0] for a in archive})
    return f"""
## E. A nondominated archive over a continuous dose (issue #350)

`strategy: pareto_optimize`: the interval ({', '.join(f'{t:g}' for t in TAUS)} h) is enumerated and the dose is
continuous on {DOSE_BOX[0]:g}-{DOSE_BOX[1]:g} mg. The objectives are the two groups' losses over 0-24 h against {T40:g}, and
no child's AUC(0-12) may exceed {CAP:g}. The reference is the closed form on {n + 1} doses at each interval,
filtered by the cap and by dominance in the script.

{md_table(["quantity", "value"], [
    ["subproblems converged", f"{converged[0]} of {converged[1]}"],
    ["candidates: attempted / failed / infeasible / repeated / dominated / nondominated",
     f"{c['attempted']} / {c['failed']} / {c['evaluated'] - c['feasible']} / {c['duplicate']} / {c['dominated']} / {c['nondominated']}"],
    ["intervals in the archive (h)", ', '.join(f'{t:g}' for t in intervals)],
    ["largest difference of a reported loss from the closed form", f"{value_gap:.1e}"],
    ["every member meets the cap", "yes" if cap_ok else "**NO**"],
    ["furthest a member lies behind the dense front (loss units)", f"{max(behind, 0.0):.1e}"],
    ["largest gap the archive leaves in the dense front (loss units)", f"{uncovered:.3f}"],
    ["agrees", "yes" if ok else "**NO**"]])}

A subproblem that did not converge is usually one whose cap no regimen of its interval meets
together with the exposure cap. It is reported with its reason, and its last point is a candidate
like any other.

![nondominated archive](assets/pareto_archive.png)

The right panel repeats the search over 200 population draws per child, with the cap on the mean,
and scores the {len(members)} archive members again on {len(sets)} fresh populations. A *reversal* is a member that
another member dominates on the fresh draws. Its regret is the share of the search's objective ranges by
which that other member is better on every objective.

{md_table(["seed", "members", "failed", "infeasible", "reversals", "largest regret"], rows)}
"""


def main(root):
    root = Path(root).resolve()
    style.use()
    failures = []

    # A. Pareto front
    grid = [2.0 * k for k in range(1, 61)]
    rep = run(root, "pareto", request([dose_decision({"kind": "discrete", "values": grid})],
                                      [group_loss("light", "LIGHT", 1), group_loss("heavy", "HEAVY", 2)],
                                      {"kind": "enumerate"}, {"kind": "pareto"}))
    pts = [(d, group_rmse("LIGHT", d), group_rmse("HEAVY", d)) for d in grid]
    dom = lambda a, b: b[1] <= a[1] and b[2] <= a[2] and (b[1] < a[1] or b[2] < a[2])
    want_front = sorted(a[0] for a in pts if not any(dom(a, b) for b in pts))
    got_front = sorted(rep["candidates"][i]["assignment"]["dose"][0] for i in rep["selection"]["front"])
    ok_a = got_front == want_front and rep["selection"]["status"] == "pareto_front" and rep["selection"].get("selected") is None
    if not ok_a:
        failures.append(f"pareto front {got_front} vs {want_front}")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    front_set = set(got_front)
    ax.scatter([p[1] for p in pts if p[0] not in front_set], [p[2] for p in pts if p[0] not in front_set],
               color=style.TEXT_MUTED, s=18, label="dominated")
    ax.scatter([p[1] for p in pts if p[0] in front_set], [p[2] for p in pts if p[0] in front_set],
               color=style.TEAL, s=30, zorder=3, label=f"non-dominated ({len(front_set)} doses)")
    ax.set_xlabel("LIGHT group: RMSE of log(AUC/target)")
    ax.set_ylabel("HEAVY group: RMSE of log(AUC/target)")
    ax.set_title("Pareto front of a shared dose")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "validation/decision_multiobjective/assets/pareto_front.png", dpi=140)
    plt.close(fig)

    # B. continuous lexicographic
    tol = 0.05
    logs_l = [math.log(cum_auc(12.0, w)) for w, g in zip(WTS, GROUP) if g == "LIGHT"]
    logs_h = [math.log(cum_auc(12.0, w)) for w, g in zip(WTS, GROUP) if g == "HEAVY"]
    d_light = math.exp(math.log(T12) - sum(logs_l) / len(logs_l))
    d_heavy = math.exp(math.log(T12) - sum(logs_h) / len(logs_h))
    cap = group_rmse("LIGHT", d_light) + tol

    def bisect(a, b, f):
        for _ in range(200):
            m = 0.5 * (a + b)
            if f(m) > 0:
                b = m
            else:
                a = m
        return 0.5 * (a + b)

    hi = bisect(d_light, 1e4, lambda d: group_rmse("LIGHT", d) - cap)
    want_lex = hi if d_heavy > hi else d_heavy
    rep = run(root, "lexicographic",
              request([dose_decision({"kind": "continuous", "lower": 5.0, "upper": 500.0, "initial": 30.0})],
                      [group_loss("light", "LIGHT", 1, tol), group_loss("heavy", "HEAVY", 2)],
                      {"kind": "optimize", "max_iterations": 200}, {"kind": "lexicographic"}))
    st_lex = rep["optimization"]["starts"][0]
    got_lex = st_lex["final_point"]["dose"][0]
    ok_b = abs(got_lex - want_lex) < 2e-3 * want_lex and st_lex["levels"][0]["converged"] and st_lex["levels"][1]["reason"] in ("radius_collapsed", "gradient_tolerance", "objective_plateau")
    if not ok_b:
        failures.append(f"lexicographic {got_lex} vs {want_lex}")

    # C. mixed: discrete interval x continuous dose
    taus = [6.0, 8.0, 12.0, 18.0]
    unit = lambda w, tau: cum_auc(24.0, w) + cum_auc(24.0 - tau, w)
    rep = run(root, "mixed_interval_dose",
              request([{"id": "interval", "kind": "dose_interval", "selector": {"kind": "all_doses"},
                        "domain": {"kind": "discrete", "values": taus}, "unit": "h"},
                       dose_decision({"kind": "continuous", "lower": 1.0, "upper": 500.0, "initial": 30.0})],
                      [{"id": "auc", "role": "objective",
                        "statistic": {"kind": "target_loss", "metric": metric("integral", 24.0), "error": "log_ratio",
                                      "target": T40, "reduction": "rmse"}}], {"kind": "optimize"}))
    rows_c, ok_c = [], True
    best = (1e9, None)
    for tau in taus:
        logs = [math.log(unit(w, tau)) for w in WTS]
        mean = sum(logs) / len(logs)
        sd = math.sqrt(sum((x - mean) ** 2 for x in logs) / len(logs))
        dose = math.exp(math.log(T40) - mean)
        b = next(s for s in rep["optimization"]["starts"] if s["branch"]["interval"][0] == tau)
        ok = b["converged"] and abs(b["final_point"]["dose"][0] - dose) < 1e-4 * dose and abs(b["cost"] - sd) < 1e-6
        ok_c &= ok
        rows_c.append([tau, f"{b['final_point']['dose'][0]:.6g}", f"{dose:.6g}", f"{b['cost']:.8g}", f"{sd:.8g}", "yes" if ok else "**NO**"])
        if sd < best[0]:
            best = (sd, tau)
    sel = rep["candidates"][rep["selection"]["selected"]]["assignment"]["interval"][0]
    ok_c &= sel == best[1]
    if not ok_c:
        failures.append("mixed interval x dose disagrees")

    # D. fitted thresholds with continuous band doses
    logs = [math.log(unit(w, 12.0)) for w in WTS]
    best_edge, best_total = None, 1e9
    sse = lambda v: sum((x - sum(v) / len(v)) ** 2 for x in v)
    for edge in WTS[1:]:
        lo = [l for w, l in zip(WTS, logs) if w < edge]
        hi_ = [l for w, l in zip(WTS, logs) if w >= edge]
        if len(lo) < 2 or len(hi_) < 2:
            continue
        total = math.sqrt((sse(lo) + sse(hi_)) / len(WTS))
        if total < best_total:
            best_edge, best_total = edge, total
    rep = run(root, "fitted_cutpoints",
              request([dose_decision({"kind": "continuous", "lower": 1.0, "upper": 500.0, "initial": 30.0},
                                     {"covariate": "WT", "cutpoints": [30.0]})],
                      [{"id": "auc", "role": "objective",
                        "statistic": {"kind": "target_loss", "metric": metric("integral", 24.0), "error": "log_ratio",
                                      "target": T40, "reduction": "rmse"}}],
                      {"kind": "optimize", "fit_cutpoints": {"decision": "dose", "min_group_size": 2}}))
    sel_c = rep["candidates"][rep["selection"]["selected"]]
    st = next(s for s in rep["optimization"]["starts"] if s["candidate"] == sel_c["index"])
    want_doses = [math.exp(math.log(T40) - sum(v) / len(v)) for v in
                  ([l for w, l in zip(WTS, logs) if w < best_edge], [l for w, l in zip(WTS, logs) if w >= best_edge])]
    got_doses = sel_c["assignment"]["dose"]
    ok_d = (st["cutpoints"] == [best_edge] and abs(st["cost"] - best_total) < 1e-6
            and all(abs(g - w) < 1e-4 * w for g, w in zip(got_doses, want_doses)))
    if not ok_d:
        failures.append(f"fitted cutpoints {st['cutpoints']} vs {best_edge}")

    archive = archive_section(root, failures)

    readme = f"""# Multi-objective and mixed decisions (issue #66, stage 6)

Generated by `just decision-multiobjective` (`validation/scripts/decision_multiobjective_evidence.py`).
Do not edit by hand.

The scenario is the twelve-child one-compartment model of `validation/decision/`, two doses. Every
reference below is written in the script without MANTRA code.

## A. Pareto front - no scalar weight

Two objectives on one shared dose (5-120 mg grid, 2 mg steps): the LIGHT and the HEAVY group's RMSE of
`log(AUC(0-12)/{T12:g})`. `combination: pareto` returns the non-dominated set of the feasible
candidates with each objective's direction folded in; there is no single winner and soft constraints,
whose penalty would need an undeclared allocation, are rejected. A brute-force dominance check over
the {len(grid)} grid doses gives the same {len(want_front)}-dose front ({want_front[0]:g}-{want_front[-1]:g} mg): **{'agrees' if ok_a else 'DISAGREES'}**.
Each dominated candidate reports how many candidates dominate it and one dominator; a hard constraint
removes infeasible candidates from the comparison but not from the report.

![pareto front](assets/pareto_front.png)

## B. Continuous lexicographic search

`combination: lexicographic` with `optimize`: level 1 minimises the LIGHT loss, level 2 the HEAVY
loss under the feasibility cap `level-1 cost + tie_tolerance` ({tol}); every non-final level needs a
positive tolerance because its feasible set would otherwise be one point. The losses are convex in
`ln D`, so the closed form is the point of the band `L(D) <= min L + tol` nearest the HEAVY optimum
({d_heavy:.5g} mg, outside the band): the band's upper edge.

{md_table(["quantity", "MANTRA", "closed form"], [["dose (mg)", f"{got_lex:.7g}", f"{want_lex:.7g}"], ["level 1 stopped", st_lex["levels"][0]["reason"], "converged (gradient or plateau)"], ["level 2 stopped", st_lex["levels"][1]["reason"], "on the cap (constraint-limited)"], ["level 2 cap (level-1 cost + tol)", f"{st_lex['levels'][1]['caps'][0][1]:.7g}", f"{cap:.7g}"]])}

## C. Mixed decisions - discrete interval x continuous dose

The interval (6, 8, 12, 18 h) is an outer branch; the dose is optimised inside each. Per branch the
closed form is `ln D = ln T - mean(ln A_i(tau))` with loss the SD of `ln A_i(tau)`.

{md_table(["interval (h)", "MANTRA dose (mg)", "closed-form dose (mg)", "MANTRA loss", "closed-form loss", "agrees"], rows_c)}

Selected interval: {sel:g} h (closed form {best[1]:g} h). Every branch is attempted and reported in
`optimization.starts[*].branch`.

## D. Fitted thresholds with continuous band doses

A two-band weight policy whose cutpoint is searched over every admissible weight (`min_group_size`
2) as an outer branch, with the two band doses optimised inside. A brute-force search over the same
cutpoints with the closed-form inner optimum selects cutpoint {best_edge:g} kg (loss {best_total:.8g});
MANTRA selects {st['cutpoints']} (loss {st['cost']:.8g}), band doses {[round(x, 5) for x in got_doses]}
against {[round(x, 5) for x in want_doses]}: **{'agrees' if ok_d else 'DISAGREES'}**.
{archive}"""
    (root / "validation/decision_multiobjective/README.md").write_bytes(readme.encode())
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)
    print("multi-objective evidence agrees with every independent reference")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
