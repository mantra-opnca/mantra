#!/usr/bin/env python3
"""Render the measured tables of `validation/generic_ode_speed/README.md` from its reports (issue #174;
the study is issues #253, #254 and #256).

Most tables of that page are the `reports/*_tables.md` files that the study's own scripts write from
the matching `reports/*.json`; a block here splices the chosen tables of such a file in verbatim, so
the page cannot state a number its report does not. The rest are built from the JSON reports: fit-arm
tables (`rows` of `arm`, `wall_seconds`, ...), the sampled profiles, the per-stage solve counts, the
stage records of the bit-identical changes and the predictor study. What the page asserts about the
reports (which arm `auto` picks, that the non-`generic_ode` kernels are byte-identical, ...) is
checked here, so a rerun that moves one fails instead of leaving the page stale.

`--check` writes nothing and fails when the page is not what the committed reports render to.

    python3 validation/scripts/render_generic_ode_speed.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LAYER = Path("validation/generic_ode_speed")
CASES = ("warfarin_ode_laplace", "mm_oral_ode")


class Reports:
    def __init__(self, root):
        self.dir = Path(root) / LAYER / "reports"

    def json(self, name):
        return json.loads((self.dir / f"{name}.json").read_text())

    def md(self, name):
        """The blocks of a `*_tables.md` file, split on blank lines."""
        text = (self.dir / f"{name}_tables.md").read_text().strip("\n")
        return [block.strip("\n") for block in text.split("\n\n") if block.strip()]


def demote(block):
    """A heading inside a spliced table file becomes bold text, so the page keeps its own outline."""
    return "\n".join(f"**{line.lstrip('# ').strip()}**" if line.startswith("#") else line for line in block.split("\n"))


def pick(blocks, *indices):
    return "\n\n".join(demote(blocks[i]) for i in indices)


def sci(value, digits=1):
    if value is None:
        return ""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def parse_table(block):
    lines = [line for line in block.split("\n") if line.startswith("|")]
    cells = lambda line: [cell.strip() for cell in line.strip().strip("|").split("|")]
    return cells(lines[0]), [cells(line) for line in lines[2:]]


def case_title(case):
    return f"**{case}**"


# ---- fit-arm tables ----

def arm_rows(report):
    shift = "objective_shift_vs_reference" in report["rows"][0] or any("objective_shift_vs_reference" in r for r in report["rows"])
    rows = []
    for r in report["rows"]:
        if r.get("failed"):
            rows.append([f"`{r['arm']}`", "failed"] + [""] * (7 if shift else 6))
            continue
        deviation = next((r[k] for k in ("max_rel_param_dev_vs_reference", "max_rel_param_dev_vs_first_arm") if k in r), None)
        solves = r.get("solves_by_order", {})
        row = [f"`{r['arm']}`", f"{r['wall_seconds']:.1f}", r["iterations"], "yes" if r["converged"] else "no", f"{r['objective']:.6f}"]
        if shift:
            row.append(sci(r.get("objective_shift_vs_reference"), 1) if r.get("objective_shift_vs_reference") is not None else "")
        row.append(sci(deviation, 1) if deviation is not None else "")
        row.append(f"{r['mode_searches_unconverged']} / {r['mode_searches']}" if "mode_searches" in r else "")
        row.append(" / ".join(f"{solves.get(k, 0):,}" for k in ("value", "first", "second", "higher")) if solves else "")
        rows.append(row)
    return shift, rows


def arms_table(report):
    shift, rows = arm_rows(report)
    header = ["arm", "wall (s)", "outer iterations", "converged", "objective"]
    header += ["objective shift (nats)"] if shift else []
    header += ["max param. dev.", "unconverged mode searches", "value / first / second / higher solves"]
    return table(header, ["---", "---:", "---:", "---", "---:"] + (["---:"] if shift else []) + ["---:", "---:", "---:"], rows)


def arms_sections(reports, stem, cases=CASES):
    out = []
    for case in cases:
        report = reports.json(f"{stem}_{case}")
        note = f" ({report['commit_note']})" if report.get("commit_note") else ""
        out.append(f"{case_title(case)}{note}\n\n{arms_table(report)}")
    return "\n\n".join(out)


# ---- blocks ----

def gap_now_block(reports):
    data = reports.json("gap_now_256")
    return (pick(reports.md("gap_now_256"), 0)
            + f"\n\nMedian of {data['repeats']} runs, one thread, each arm alone, process wall for both tools "
            "(`reports/gap_now_256.json`). Every MANTRA arm converges.")


def profile_now_block(reports):
    rows = []
    for case in CASES:
        for label, name in (("`rtr --rtr-curvature adaptive`", f"profile_{case}_post256_adaptive_rtr"),
                            ("`lbfgs` (adjoint)", f"profile_{case}_post256_gateA_lbfgs")):
            p = reports.json(name)
            shares = {o["order"]: o["sampled_time_share"] for o in p["by_order"]}
            fam = p["self_time_by_family"]
            rows.append([case, label, p["sampled_solve_samples"],
                         f"{100 * fam['tape execution']:.0f}%", f"{100 * fam['jet tensor indexing/products']:.0f}%",
                         f"{100 * fam['allocation']:.0f}%", f"{100 * fam['solver / linear algebra']:.0f}%",
                         f"{100 * fam['other']:.0f}%",
                         " / ".join(f"{100 * shares[o]:.0f}" for o in ("value", "first", "second", "higher"))])
    return table(["case", "arm", "samples", "tape execution", "jet products", "allocation", "solver / linear algebra", "other",
                  "value / first / second / higher share of solve time"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def stage_solves_block(reports):
    stage_rows, orders = {}, ("first", "second", "higher")
    for case in CASES:
        data = reports.json(f"rtr_stage_solves_{case}")
        per_stage = {s["stage"]: s["solves_by_order"] for s in data["stages"]}
        for stage, solves in per_stage.items():
            stage_rows.setdefault(stage, {})[case] = (solves, data["subjects"])
    rows = []
    for stage, by_case in stage_rows.items():
        row = [stage]
        for case in CASES:
            solves, subjects = by_case[case]
            row.append(" / ".join(f"{solves.get(o, 0) / subjects:g}" for o in orders))
        rows.append(row)
    return table(["stage entered at every subject's converged mode"] + [f"{c} (first / second / higher per subject)" for c in CASES],
                 ["---", "---:", "---:"], rows)


def noise_floor_block(reports):
    return arms_sections(reports, "noise_floor")


def noise_floor_invariance_block(reports):
    data = reports.json("noise_floor_analytical_invariance")
    rows = data["rows"]
    invariant = [r for r in rows if r["role"] == "invariant"]
    controls = [r for r in rows if r["role"] == "positive_control"]
    if not data["non_generic_ode_all_identical"] or not data["a_generic_ode_control_differs"]:
        raise SystemExit("noise_floor_analytical_invariance: the page says the other kernels are byte-identical and the control differs")
    models = sorted({r["model"] for r in invariant})
    return (f"Non-`generic_ode` kernels are byte-identical to the baseline binary: {len(invariant)} comparisons over {len(models)} fixtures "
            f"({', '.join(f'`{m}`' for m in models)}), each through `evaluate-population` (full-dimension and identifiability-subspace searches) "
            f"and a 30-iteration `lbfgs` fit. The {len(controls)} comparisons of the `generic_ode` positive controls "
            f"({', '.join(sorted({f'`{m}`' for m in {r['model'] for r in controls}}))}) do differ in at least one, so the comparison can detect a change "
            "(`reports/noise_floor_analytical_invariance.json`).")


def backend_block(reports):
    parts = []
    for case in CASES:
        backend = reports.json(f"noise_floor_backend_{case}")
        auto = reports.json(f"noise_floor_auto_{case}")
        picks = {r["arm"]: r["gradient_backend"] for r in auto["rows"] if not r.get("failed")}
        for arm, chosen in picks.items():
            expected = "implicit_adjoint" if arm in ("bfgs", "lbfgs", "rbfgs") else "full_implicit_closure"
            if chosen != expected:
                raise SystemExit(f"noise_floor_auto_{case}: `auto` resolved `{arm}` to {chosen}, the page says {expected}")
        parts.append(f"{case_title(case)}: explicit backends\n\n{arms_table(backend)}\n\n{case_title(case)}: `auto`, which resolved "
                     + ", ".join(f"`{arm}` to the {'adjoint' if c == 'implicit_adjoint' else 'closure'}" for arm, c in picks.items())
                     + f"\n\n{arms_table(auto)}")
    return "\n\n".join(parts)


def rtol_block(reports):
    return arms_sections(reports, "noise_floor_rtol")


def pl254_block(reports):
    parts = []
    for title, stem in (("Slot plans for jet products (stage 1)", "jet_product_plans"),
                        ("Buffer reuse in the tape evaluator and the jet right-hand sides (stage 3)", "tape_allocation"),
                        ("Hessian products reused and the third-order jet shared, `rtr` with the adjoint (stage 5)", "rtr_product_reuse")):
        parts.append(f"*{title}*\n\n{arms_sections(reports, stem)}")
    return "\n\n".join(parts)


def outer_floor_block(reports):
    invariance = reports.json("outer_noise_floor_invariance")
    if not invariance["non_generic_ode_all_identical"]:
        raise SystemExit("outer_noise_floor_invariance: the page says the other kernels are byte-identical")
    controls = [r for r in invariance["rows"] if r["role"] == "positive_control"]
    control = ("the `generic_ode` positive controls do differ, so the comparison can detect a change" if invariance["a_generic_ode_control_differs"]
               else f"the {len(controls)} `generic_ode` positive controls do **not** differ in this run, so it shows that nothing unchanged moved but did not show that "
                    "it could detect a change")
    return (f"{arms_sections(reports, 'outer_noise_floor')}\n\n"
            f"Non-`generic_ode` kernels: {sum(r['role'] == 'invariant' for r in invariance['rows'])} comparisons, all byte-identical to the baseline binary; "
            f"{control} (`reports/outer_noise_floor_invariance.json`).")


def stage_names():
    return [("stage1_256", "1: owned operations, state-leaf map reuse, recycled slots"),
            ("stage2_256", "2: fixed-width second-order jets"),
            ("stage2c_256", "2c: unrolled higher-order products"),
            ("stage3_256", "3: first-order sensitivity matrix in one pass")]


def stages_bitwise_block(reports):
    rows, header = [], None
    for stem, label in stage_names():
        invariance = reports.json(f"{stem}_invariance")
        if not invariance["all_bitwise_identical"]:
            raise SystemExit(f"{stem}: the page says the stage is bit-identical")
        header, data = parse_table(reports.md(stem)[0])
        rows += [[label] + row for row in data]
    return table(["stage"] + header, ["---"] + ["---"] * len(header), rows)


def stages_us_block(reports):
    rows, header = [], None
    for stem, label in stage_names():
        header, data = parse_table(reports.md(stem)[2])
        rows += [[label] + row for row in data]
    return table(["stage"] + header, ["---"] + ["---"] * len(header), rows)


def dense_jacobian_block(reports):
    return pick(reports.md("dense_jacobian_256"), 0)


def dense_closures_block(reports):
    return pick(reports.md("dense_jacobian_256"), 3)


def atol_block(name, indices):
    return lambda reports: pick(reports.md(name), *indices)


def atol_cells_block(reports):
    return pick(reports.md("deriv_atol_250_cells"), 1, 2, 3, 4, 5, 6, 7, 8, 9)


def rtr_jet_grading_block(reports):
    rows = []
    for case in CASES:
        data = reports.json(f"rtr_jet_grading_{case}")
        second = sum(r["second_order_ms"] for r in data["rows"])
        third = sum(r["gradient_graded_third_order_ms"] for r in data["rows"])
        fourth = sum(r["hessian_graded_fourth_order_ms"] for r in data["rows"])
        rows.append([case, len(data["rows"]), f"{second:.0f}", f"{third:.0f}", f"{fourth:.0f}", f"{fourth / third:.1f}x"])
    return table(["case", "subjects", "second-order joint pass, all subjects (ms)", "Gradient-graded third-order jet (ms)",
                  "Hessian-graded fourth-order jet (ms)", "fourth over third"], ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def rtr_curvature_block(reports):
    data = reports.json("rtr_curvature_256")
    cell = lambda case, point, variant: next(r for r in data["rows"] if r["case"] == case and r["point"] == point)["variants"][variant]
    # What the page says of the cases: `excluded` never switches on a generic_ode case, `adaptive` loses
    # warfarin_ss_prehistory start 2 and ends start 0 at a worse objective, and nothing converges
    # oral_with_lagtime.
    for r in data["rows"]:
        if r["ode"] and r["variants"]["adaptive"].get("switched_at") is not None:
            raise SystemExit(f"rtr_curvature_256: adaptive switched on the generic_ode case {r['case']}")
    if not (cell("warfarin_ss_prehistory", 2, "exact")["converged"] and cell("warfarin_ss_prehistory", 2, "adaptive")["error"]):
        raise SystemExit("rtr_curvature_256: the page says warfarin_ss_prehistory start 2 converges under exact and errors under adaptive")
    if not (not cell("warfarin_ss_prehistory", 0, "exact")["converged"] and not cell("warfarin_ss_prehistory", 0, "adaptive")["converged"]
            and cell("warfarin_ss_prehistory", 0, "adaptive")["objective"] > cell("warfarin_ss_prehistory", 0, "exact")["objective"]):
        raise SystemExit("rtr_curvature_256: the page says warfarin_ss_prehistory start 0 fails under both, worse under adaptive")
    if not (all(cell("oral_with_lagtime", 0, v)["error"] for v in ("exact", "excluded", "adaptive"))
            and not any(cell("oral_with_lagtime", 2, v).get("converged") for v in ("exact", "excluded", "adaptive"))):
        raise SystemExit("rtr_curvature_256: the page says oral_with_lagtime errors at start 0 and does not converge at start 2")
    lost = [(r["case"], r["point"]) for r in data["rows"] if not r["ode"] and r["variants"]["exact"].get("converged")
            and not r["variants"]["excluded"].get("converged")]
    return pick(reports.md("rtr_curvature_256"), 3, 4, 5) + (
        f"\n\n`excluded` loses {len(lost)} of the fits `exact` converges on the analytic kernels: "
        + ", ".join(f"`{c}` start {p}" for c, p in lost) + ".")


def verified_block(reports):
    return pick(reports.md("verified_modes_256"), 2) + "\n\n" + pick(reports.md("uncertainty_pred_256"), 0)


def predictor_block(reports):
    data = reports.json("predictor_256")
    # The pairs the page names as moved by the predictor: some outcome differs from the arm without it.
    by_pair = {}
    for r in data["rows"]:
        by_pair.setdefault((r["case"], r["point"]), {})[r["arm"]] = r
    differs = lambda a, b: (a.get("converged") != b.get("converged") or a.get("iterations") != b.get("iterations"))
    for pair in (("oral_with_lagtime_additive", 2), ("warfarin_ss_prehistory", 0), ("warfarin_ss_prehistory", 2),
                 ("oral_with_lagtime", 2), ("one_cpt_infusion", 2)):
        arms = by_pair[pair]
        if not (differs(arms["exact"], arms["exact+pred"]) or differs(arms["adaptive"], arms["adaptive+pred"])):
            raise SystemExit(f"predictor_256: the page says the predictor moves {pair}")
    arms = ("exact", "exact+pred", "adaptive", "adaptive+pred")
    rows = []
    for case in CASES:
        for point in sorted({r["point"] for r in data["rows"] if r["case"] == case}):
            by = {r["arm"]: r for r in data["rows"] if r["case"] == case and r["point"] == point}
            rows.append([case, point] + [f"{by[a]['wall_s']:.2f}" for a in arms]
                        + [f"{by['exact']['mode_iterations']:,} / {by['exact+pred']['mode_iterations']:,}",
                           "yes" if all(by[a]["converged"] for a in arms) else "no"])
    summary = pick(reports.md("predictor_256"), 1)
    scope = pick(reports.md("predictor_scope_256"), 2)
    return (table(["case", "start", "`exact` (s)", "`exact+pred` (s)", "`adaptive` (s)", "`adaptive+pred` (s)",
                   "mode iterations `exact` / `exact+pred`", "all converged"], ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---"], rows)
            + f"\n\n{summary}\n\nThe predictor scope (`reports/predictor_scope_256.json`): {scope.splitlines()[0]}")


def qn_block(reports):
    return pick(reports.md("gap_256"), 8, 9)


def fd_block(reports):
    return pick(reports.md("fd_third_order_256"), 1, 3, 4, 5)


def ferx_jets_block(reports):
    return pick(reports.md("gap_256"), 0, 1, 2, 3)


def jet_rhs_block(reports):
    md = reports.md("jet_rhs_256")
    return pick(md, 1, 3, 4, 6)


BLOCKS = {
    "gap-now": gap_now_block,
    "profile-now": profile_now_block,
    "stage-solves": stage_solves_block,
    "noise-floor": noise_floor_block,
    "noise-floor-invariance": noise_floor_invariance_block,
    "backend": backend_block,
    "rtol": rtol_block,
    "pl254": pl254_block,
    "outer-floor": outer_floor_block,
    "stages-bitwise": stages_bitwise_block,
    "stages-us": stages_us_block,
    "dense-jacobian": dense_jacobian_block,
    "dense-closures": dense_closures_block,
    "atol-factor": atol_block("deriv_atol_default_256", (0,)),
    "atol-identity": atol_block("deriv_atol_default_256", (3, 4)),
    "atol-convergence": atol_block("deriv_atol_default_256", (5, 6)),
    "atol-scan": atol_block("deriv_atol_scan_256", (0,)),
    "atol-f100": atol_block("deriv_atol_default_256_f100", (0, 3, 4)),
    "atol-cells": atol_cells_block,
    "rtr-jet-grading": rtr_jet_grading_block,
    "rtr-curvature": rtr_curvature_block,
    "verified": verified_block,
    "predictor": predictor_block,
    "qn": qn_block,
    "fd": fd_block,
    "ferx-jets": ferx_jets_block,
    "jet-rhs": jet_rhs_block,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    reports = Reports(args.root)
    render(Path(args.root) / LAYER / "README.md", {name: build(reports) for name, build in BLOCKS.items()}, args.check,
           "python3 validation/scripts/render_generic_ode_speed.py")


if __name__ == "__main__":
    main()
