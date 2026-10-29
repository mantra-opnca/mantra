#!/usr/bin/env python3
"""Render the IOV inner-treatment study into `validation/iov_fitting/README.md` from
`reports/iov_fitting_inner_treatments.json` (`just iov-fitting-spike`; issue #174): the header
findings, the fixture values, the inner-treatment table, the fitted values and the reading of the
table. Wall times are the run's own (machine-dependent). `--check` writes nothing and fails when
the page is out of date.

    python3 validation/scripts/render_iov_fitting.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

FD = ["cold_start", "warm_start", "warm_start_with_predictor", "inexact_inner_1", "inexact_inner_3"]
EXCLUDED = "warm_start/logdet_excluded"
SAME_OBJECTIVE = 1e-3  # verify_iov_fitting.py's agreement tolerance


def minus(value, digits):
    return f"{value:.{digits}f}".replace("-", "−")


def cohort_label(case):
    return f"{case['subjects']} × {case['occasions_per_subject']} occasions"


def short(case):
    return f"{case['subjects']}×{case['occasions_per_subject']}"


def arms(case):
    found = {arm["arm"]: arm for arm in case["arms"]}
    return [found[f"{name}/fd_logdet"] for name in FD], found[EXCLUDED]


def reference(case):
    fd, _ = arms(case)
    return fd[1]  # warm_start: every fd arm reaches it (asserted below)


def excluded_outcome(case):
    fd, excluded = arms(case)
    if not excluded["converged"]:
        return "no"
    gap = excluded["objective"] - reference(case)["objective"]
    return "yes" if abs(gap) < SAME_OBJECTIVE else "elsewhere"


def ratio(a, b):
    return a / b


def percent_range(values):
    low, high = round(min(values)), round(max(values))
    return f"{low}%" if low == high else f"{low}–{high}%"


def fold_range(values, digits=0):
    low, high = min(values), max(values)
    return f"{low:.{digits}f}–{high:.{digits}f}×"


def stats(report):
    out = []
    for case in report["iov"]:
        fd, excluded = arms(case)
        cold, warm, predictor, inexact_1, _ = fd
        out.append(
            {
                "case": case,
                "warm_inner": ratio(cold["counters"]["inner_newton_iterations"], warm["counters"]["inner_newton_iterations"]),
                "warm_wall": ratio(cold["wall_ms"], warm["wall_ms"]),
                "predictor": 100.0 * (1.0 - predictor["counters"]["inner_newton_iterations"] / warm["counters"]["inner_newton_iterations"]),
                "inexact_same": inexact_1["counters"]["inner_newton_iterations"] == predictor["counters"]["inner_newton_iterations"],
                "outer_same": len({arm["outer_iterations"] for arm in fd}) == 1,
                "objective_spread": max(arm["objective"] for arm in fd) - min(arm["objective"] for arm in fd),
                "all_converged": all(arm["converged"] for arm in fd),
                "excluded": excluded_outcome(case),
                "excluded_gap": excluded["objective"] - warm["objective"],
                "excluded_arm": excluded,
                "warm": warm,
            }
        )
    return out


def header_block(report):
    s = stats(report)
    if not all(item["all_converged"] and item["objective_spread"] < SAME_OBJECTIVE for item in s):
        raise SystemExit("an inner treatment no longer reaches the common objective; rewrite the header")
    inexact = all(item["inexact_same"] for item in s)
    never = sum(item["excluded"] == "no" for item in s)
    elsewhere = [item for item in s if item["excluded"] == "elsewhere"]
    tail = ""
    if elsewhere:
        tail = " and converges to a different point on the rest (" + ", ".join(
            f"objective {item['excluded_gap']:.1f} nats worse at {short(item['case'])}" for item in elsewhere) + ")"
    return (
        f"- **Warm-started latent modes cut inner Newton work "
        f"{min(i['warm_inner'] for i in s):.1f}–{max(i['warm_inner'] for i in s):.1f}×; the latent row of the "
        f"joint step, used as a seed, cuts a further {percent_range([i['predictor'] for i in s])}; the "
        "inexact-inner \"simultaneous\" direction "
        + ("adds nothing beyond that on these fixtures.** " if inexact else "changes the inner work on some fixtures.** ")
        + "All four inner treatments reach the same objective"
        + (" in the same number of outer iterations." if all(i["outer_same"] for i in s) else ".")
        + " The warm start needed one engine fix to work at all (§2.1).\n"
        f"- **The Laplace log-determinant gradient cannot be dropped.** With it excluded the fit "
        + ("never converges" if never else "converges")
        + f" on {never} of {len(s)} cohorts{tail}. The linearized-mode central-finite-difference "
        "candidate (the default since issue #257) is exact enough (§1) and re-solves no mode: it "
        "costs `2·theta_dim` second-order passes per subject per closure; a scalable directional "
        "form is Research Question A (§4)."
    )


def fixture_block(report):
    cases = report["iov"]
    first = cases[0]
    for case in cases:
        if case["truth"] != first["truth"] or case["start"] != first["start"] or case["theta_dim"] != first["theta_dim"]:
            raise SystemExit("cohorts no longer share truth/start; render per cohort")
    names = {"omega_variance": "ω²", "pi_variance": "π²", "SIGMA_ADD": "σ"}

    def values(entries):
        return ", ".join(f"{names.get(k, k)} {entries[k]:g}" for k in ["CL", "V", "omega_variance", "pi_variance", "SIGMA_ADD"])

    return (
        f"Truth `{values(first['truth'])}`; every fit starts from `{values(first['start'])}`; "
        f"`theta_dim = {first['theta_dim']}`; at most {report['max_iterations']} outer iterations. "
        "Cohorts: " + ", ".join(f"{cohort_label(c)} (latent width {c['latent_width']})" for c in cases) + "."
    )


def table_block(report):
    rows = []
    for case in report["iov"]:
        fd, excluded = arms(case)
        for index, arm in enumerate(fd + [excluded]):
            name = arm["arm"].split("/")[0]
            if arm is excluded:
                label = f"`{name}`, log-det gradient **excluded**"
                outcome = {"no": "**no**", "elsewhere": "yes, **elsewhere**", "yes": "yes"}[excluded_outcome(case)]
            else:
                label = f"`{name}`"
                outcome = "yes" if arm["converged"] else "**no**"
            rows.append(
                [
                    cohort_label(case) if index == 0 else "",
                    label,
                    outcome,
                    str(arm["outer_iterations"]),
                    minus(arm["objective"], 4),
                    str(arm["counters"]["closure_evaluations"]),
                    str(arm["counters"]["inner_newton_iterations"]),
                    str(arm["non_converged_subjects"]),
                    f"{arm['wall_ms']:.0f} ms",
                ]
            )
    return (
        table(
            ["cohort", "arm", "converged", "outer", "objective", "closures", "inner Newton iterations",
             "subjects off their mode at the fit", "wall"],
            ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
            rows,
        )
        + "\n\nThe second-to-last column is the report's `non_converged_subjects`: subjects whose "
        "`[eta; kappa]` mode search did not converge at the fitted point (the arm's boundary "
        "diagnostics name them)."
    )


def fitted_block(report):
    lines = []
    for case in report["iov"]:
        fd, _ = arms(case)
        converged = [arm for arm in fd if arm["converged"]]

        def spread(read):
            values = [read(arm) for arm in converged]
            return (max(values) - min(values)) / max(abs(v) for v in values)

        readers = [lambda a: a["parameters"]["CL"], lambda a: a["parameters"]["V"], lambda a: a["omega_variance"],
                   lambda a: a["pi_variance"], lambda a: a["parameters"]["SIGMA_ADD"]]
        worst = max(spread(read) for read in readers)
        arm = converged[0]
        lines.append(
            f"| {cohort_label(case)} | {arm['parameters']['CL']:.4g} | {arm['parameters']['V']:.4g} | "
            f"{arm['omega_variance']:.3g} | {arm['pi_variance']:.3g} | {arm['parameters']['SIGMA_ADD']:.3g} | "
            f"{worst:.1e} |"
        )
    head = ("| cohort | CL | V | ω² | π² | σ | largest relative spread across the converging arms |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n")
    return (
        "Fitted values of the converging finite-difference arms:\n\n" + head + "\n".join(lines)
        + "\n\nThe σ estimate reflects the fixture's fixed noise pattern, not a defect (the pattern's "
        "own sample standard deviation is not in the report)."
    )


def reading_block(report):
    s = stats(report)
    spread = max(i["objective_spread"] for i in s)
    outer_same = all(i["outer_same"] for i in s)
    inexact = all(i["inexact_same"] for i in s)
    widths = ", ".join(str(i["case"]["latent_width"]) for i in s)
    folds = ", ".join(f"{i['warm_inner']:.1f}×" for i in s)
    savings = ", ".join(f"{i['predictor']:.0f}%" for i in s)
    never = [i for i in s if i["excluded"] == "no"]
    elsewhere = [i for i in s if i["excluded"] == "elsewhere"]
    bullets = [
        ("- **The outer path is identical across inner treatments** (same outer iterations, same objective "
         f"to {spread:.0e}): none of the four changes what is estimated or how many population steps it "
         "takes. They differ only in inner work.") if outer_same else
        (f"- **The outer path differs across inner treatments** (objectives agree to {spread:.0e}, outer "
         "iteration counts do not)."),
        f"- **Warm start** is the large effect: {folds} fewer inner Newton iterations at latent widths "
        f"{widths}, and {fold_range([i['warm_wall'] for i in s])} less wall time — the cold start's wall "
        "time is dominated by line-search backtracking from the zero start at the wider latent block, not "
        "by the iteration count alone. This is what the K = 181 cohort (latent width 184) needs first.",
        f"- **The predictor seed** buys a further {savings}: the latent row of the joint Newton step is "
        "worth having as a seed.",
        ("- **The inexact-inner direction adds nothing** here: with the predicted seed the capped inner "
         "search is already at the mode, so the arrow correction is zero and `inexact_inner_1` coincides "
         "with the predictor arm to the iteration. On fixtures whose modes move nonlinearly with `theta` "
         "(stiff `generic_ode`, sparse occasions) the correction is nonzero by construction and is not "
         "measured here (§4).") if inexact else
        "- **The inexact-inner direction changes the inner work** on some cohorts (see the table).",
    ]
    parts = []
    if never:
        parts.append(f"{len(never)} of {len(s)} fits never converge")
    for i in elsewhere:
        x = i["excluded_arm"]
        t = i["case"]["truth"]
        parts.append(
            f"the {short(i['case'])} fit converges to a point {i['excluded_gap']:.1f} nats worse with `ω²` "
            f"{x['omega_variance']:.3g} and `π²` {x['pi_variance']:.3g} (truth {t['omega_variance']:g}, "
            f"{t['pi_variance']:g}; the full fit's {i['warm']['omega_variance']:.3g}, {i['warm']['pi_variance']:.3g})"
        )
    bullets.append(
        "- **Excluding the log-determinant gradient** makes the gradient inconsistent with the objective the "
        "trust region accepts against: " + " and ".join(parts) + ". The term is not optional."
    )
    return "\n".join(bullets)


def k181_block(layer):
    """Section 5 from `reports/k181_fit_summary.json` (`just iov-fit-k181`), or that it has not run."""
    path = layer / "reports" / "k181_fit_summary.json"
    if not path.is_file():
        return "Not run yet (`just on-demand iov-fit-k181`)."
    k = json.loads(path.read_text())
    if k.get("working_tree_dirty") is not False or not k.get("head"):
        raise SystemExit(f"{path} is not stamped at a clean tree")
    c = k["counters"]
    rows = [
        ["subjects", str(k["subjects"])],
        ["converged", "yes" if k["converged"] else f"**no** (budget {k['max_iterations']})"],
        ["iterations", str(k["iterations"])],
        ["objective (start, final)", f"{k['start_objective']:.4f}, {k['objective']:.4f}"],
        ["final gradient norm", f"{k['final_gradient_norm']:.3g}"],
        ["`π²` (start 0.1; the data hold no IOV)", f"{k['pi_variance']:.4g}"],
        ["subjects whose mode search had not converged at the end", str(k["non_converged_subjects"])],
        ["objective evaluations, closure evaluations", f"{c['objective_evaluations']}, {c['closure_evaluations']}"],
        ["inner Newton iterations", str(c["inner_newton_iterations"])],
        ["wall time", f"{k['wall_seconds'] / 60:.1f} min ({k['wall_seconds'] / max(1, k['iterations']):.0f} s per iteration)"],
    ]
    return (f"Computed at `{k['head'][:10]}` (clean tree), `{k['optimizer']}`, default threads.\n\n"
            + table(["", "K = 181 occasion fit"], ["---", "---:"], rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "iov_fitting"
    report = json.loads((layer / "reports" / "iov_fitting_inner_treatments.json").read_text())
    render(
        layer / "README.md",
        {
            "header-findings": header_block(report),
            "fixture": fixture_block(report),
            "inner-treatments": table_block(report),
            "fitted-values": fitted_block(report),
            "reading": reading_block(report),
            "k181": k181_block(layer),
        },
        args.check,
        "python3 validation/scripts/render_iov_fitting.py",
    )


if __name__ == "__main__":
    main()
