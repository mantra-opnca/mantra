#!/usr/bin/env python3
"""Render `validation/laplace_fit_cost/README.md` from its report (issue #434), and fail where a
stage changed a result: every arm must give the same output bytes at every stage, since #434
changes the cost of a fit and never what it computes. `--check` writes nothing and fails when the
page is out of date.

    python3 validation/scripts/render_laplace_fit_cost.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from laplace_fit_cost import CASES, DECLARED, FERX_PAIRS  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "The cost of a LaplaceContinuous fit on the FeRx cases (issue #434)"
RECIPE = "laplace-fit-cost"


def fail(message):
    raise SystemExit(f"validation/laplace_fit_cost: {message}")


def key(row):
    return (row["case"], row["optimizer"], row["backend"])


def gate(report):
    first = report["stages"][0]["result"]["arms"]
    for stage in report["stages"]:
        for row in stage["result"]["arms"]:
            if "failed" in row:
                fail(f"{stage['label']}: {key(row)} failed: {row['failed']}")
        bytes_ = {key(r): r["output_sha256"] for r in stage["result"]["arms"]}
        for row in first:
            if bytes_.get(key(row)) != row["output_sha256"]:
                fail(f"{stage['label']}: {key(row)} gave other output bytes than {report['stages'][0]['label']}")


def provenance(report):
    ferx = report["ferx"]
    return (f"Run at `{(report.get('head') or 'unknown')[:8]}`"
            + (" on a modified tree" if report.get("working_tree_dirty") else "")
            + f", every stage on {report['threads']} thread in one sitting on {report['host']} "
            f"(load average {report['load_average_at_start'][0]:.2f} at the start). FeRx's rows are "
            f"`{ferx['report']}`" + (f" (run at `{ferx['head'][:8]}`)" if ferx.get("head") else "") + ".")


def stages_block(report):
    rows = [[s["label"], f"`{s['revision'][:8]}`", s["change"]] for s in report["stages"]]
    return table(["stage", "commit", "change"], ["---", "---", "---"], rows)


def arm(stage, case, optimizer, backend="plan"):
    return next(r for r in stage["result"]["arms"]
                if r["case"] == case and r["optimizer"] == optimizer and r["backend"] == backend)


def ferx_wall(report, case, optimizer):
    pair = FERX_PAIRS.get(optimizer)
    row = next((r for r in report["ferx"]["rows"] if r["case"] == case and r["optimizer"] == pair), None)
    return row


def cost_block(report):
    first, last = report["stages"][0], report["stages"][-1]
    rows = []
    for case in CASES:
        backends = sorted({r["backend"] for r in first["result"]["arms"] if r["case"] == case},
                          key=lambda b: b != "plan")
        for backend in backends:
            for optimizer in ("lbfgs", "bfgs", "rtr", "rtr conventional"):
                a, b = arm(first, case, optimizer, backend), arm(last, case, optimizer, backend)
                ferx = ferx_wall(report, case, optimizer) if backend == "plan" else None
                rows.append([
                    f"`{case}`" + ("" if backend == "plan" else " (integrator)"),
                    f"`{optimizer}`",
                    f"{a['wall_seconds'] * 1000:.1f}",
                    f"{b['wall_seconds'] * 1000:.1f}",
                    f"{a['wall_seconds'] / b['wall_seconds']:.2f}x",
                    str(b["iterations"]),
                    f"{b['wall_seconds'] * 1000 / b['iterations']:.2f}",
                    f"{b['evaluations'].get('objective', 0)} / {b['evaluations'].get('gradient', 0)} / "
                    f"{b['evaluations'].get('metric', 0)}",
                    "" if ferx is None else f"{ferx['wall_seconds'] * 1000:.1f} (`{FERX_PAIRS[optimizer]}`, "
                                            f"{ferx['iterations']} it)",
                    "" if ferx is None else f"{b['wall_seconds'] / ferx['wall_seconds']:.2f}",
                ])
    head = ["case", "optimizer", f"{first['label']}: ms", f"{last['label']}: ms", "speed-up", "iterations",
            "ms per iteration", "objective / gradient / metric evaluations", "FeRx ms", "MANTRA / FeRx"]
    return table(head, ["---", "---"] + ["---:"] * (len(head) - 2), rows)


def declared(stage, realization, case, optimizer):
    return next((r for r in stage["result"].get("declared", []) if r["realization"] == realization
                 and r["case"] == case and r["optimizer"] == optimizer), None)


def declared_block(report):
    last = report["stages"][-1]
    rows, refusals = [], {}
    for case in CASES:
        for optimizer in ("lbfgs", "bfgs", "rtr", "rtr conventional"):
            base = arm(last, case, optimizer)
            cells = [f"`{case}`", f"`{optimizer}`",
                     f"{base['wall_seconds'] * 1000:.1f} ({base['iterations']} it)"]
            differences = []
            for realization in DECLARED:
                row = declared(last, realization, case, optimizer)
                if row is None:
                    cells.append("")
                elif "failed" in row:
                    cells.append("refused")
                    refusals.setdefault(case, row["failed"])
                else:
                    cells.append(f"{row['wall_seconds'] * 1000:.1f} ({base['wall_seconds'] / row['wall_seconds']:.2f}x, "
                                 f"{row['iterations']} it)")
                    differences.append(abs(row["objective"] - base["objective"]))
            cells.append(f"{max(differences):.1e}" if differences else "")
            rows.append(cells)
    head = ["case", "optimizer", f"{last['label']}: default ms",
            *[f"{realization}: ms" for realization in DECLARED], "largest objective difference (nats)"]
    text = table(head, ["---", "---"] + ["---:"] * (len(head) - 2), rows)
    if refusals:
        text += "\n\nRefused by name, before any evaluation: " + "; ".join(
            f"`{case}` ({message.replace('`', '').replace('|', '/')})" for case, message in refusals.items()) + "."
    return text


def fixed_block(report):
    rows = []
    for case in CASES:
        walls = [next(f for f in s["result"]["fixed"] if f["case"] == case)["wall_seconds"] * 1000
                 for s in report["stages"]]
        rows.append([f"`{case}`", *[f"{w:.1f}" for w in walls]])
    return table(["case", *[f"{s['label']}: ms" for s in report["stages"]]],
                 ["---"] + ["---:"] * len(report["stages"]), rows)


def bits_block(report):
    count = len(report["stages"][0]["result"]["arms"])
    return (f"Every stage gives each of the {count} arms the same output bytes (the fit's whole JSON "
            f"result, hashed), which this page's renderer checks, and every repeat of an arm gave the "
            f"same bytes as its first run.")


def reading_block(report):
    first, last = report["stages"][0], report["stages"][-1]

    def ratio(case, optimizer, backend="plan"):
        return arm(first, case, optimizer, backend)["wall_seconds"] / arm(last, case, optimizer, backend)["wall_seconds"]

    closed = ["one_cpt_iv_bolus", "warfarin_laplace", "warfarin_block_omega_laplace", "two_cpt_iv"]
    lbfgs = [ratio(c, "lbfgs") for c in closed]
    gaps = []
    for case in CASES:
        ferx = ferx_wall(report, case, "lbfgs")
        if ferx:
            gaps.append(arm(last, case, "lbfgs")["wall_seconds"] / ferx["wall_seconds"])
    conventional = [arm(last, c, "rtr")["iterations"] / arm(last, c, "rtr conventional")["iterations"] for c in closed]
    text = (f"On the four closed-form cases the landed stages make an `lbfgs` fit "
            f"{min(lbfgs):.2f}x to {max(lbfgs):.2f}x faster, and the affine `warfarin_ode_laplace` on its own "
            f"(matrix-exponential) backend {ratio('warfarin_ode_laplace', 'lbfgs'):.2f}x. Against FeRx's "
            f"`nlopt_lbfgs` from the committed benchmark, MANTRA's `lbfgs` now takes {min(gaps):.2f} to "
            f"{max(gaps):.2f} times FeRx's wall time. The conventional trust-region step takes "
            f"{min(conventional):.1f} to {max(conventional):.1f} times fewer iterations than `rtr`'s own step "
            f"on the closed-form cases, at the same result.")
    if not last["result"].get("declared"):
        return text

    def wall(realization, case, optimizer):
        return declared(last, realization, case, optimizer)["wall_seconds"]

    def speedup(realization, optimizer):
        return [arm(last, c, optimizer)["wall_seconds"] / wall(realization, c, optimizer) for c in closed]

    factored_lbfgs, factored_rtr = speedup("factored", "lbfgs"), speedup("factored", "rtr")
    adjoint = [wall("factored closure", c, "lbfgs") / wall("factored", c, "lbfgs") for c in closed]
    factored_gaps = [wall("factored", c, "lbfgs") / ferx_wall(report, c, "lbfgs")["wall_seconds"]
                     for c in closed if ferx_wall(report, c, "lbfgs")]
    integrated = ""
    ferx_ode = ferx_wall(report, "mm_oral_ode", "lbfgs")
    jets = {optimizer: declared(last, "factored tsit45_jet", "mm_oral_ode", optimizer)
            for optimizer in ("lbfgs", "bfgs", "rtr", "rtr conventional")}
    if ferx_ode and all(row and "failed" not in row for row in jets.values()):
        parts = ", ".join(f"`{optimizer}` {row['wall_seconds'] * 1000:.0f} ms ({row['iterations']} iterations, "
                          f"{row['wall_seconds'] / ferx_ode['wall_seconds']:.2f} times FeRx)"
                          for optimizer, row in jets.items())
        integrated = (
            f"\n\nOn the integrated `mm_oral_ode`, where the factored pass refuses the default integrator by "
            f"name, the declared `tsit45_jet` stepper at every derivative order (steps read from the state "
            f"alone, so every order takes the value pass's steps) is covered, and with the factored pass "
            f"it gives {parts}, against FeRx's `nlopt_lbfgs` at {ferx_ode['wall_seconds'] * 1000:.0f} ms "
            f"({ferx_ode['iterations']} iterations). These are fits of another solve of the same ODE, not "
            f"the default's bits; the table above gives each one's objective difference.")
        predicted = [(realization, optimizer, declared(last, realization, "mm_oral_ode", optimizer))
                     for realization, optimizer in (("factored tsit45_jet adaptive predictor", "rtr"),
                                                    ("factored tsit45_jet predictor", "rtr conventional"))]
        predicted = [(r, o, row) for r, o, row in predicted if row and "failed" not in row]
        if predicted:
            integrated += " With the declared eta predictor as well, " + ", ".join(
                f"`{optimizer}` (`{realization}`) takes {row['wall_seconds'] * 1000:.0f} ms "
                f"({row['wall_seconds'] / ferx_ode['wall_seconds']:.2f} times FeRx)"
                for realization, optimizer, row in predicted) + "."
    ode_factored = [declared(last, "factored", "warfarin_ode_laplace", optimizer) for optimizer in ("lbfgs", "bfgs")]
    ferx_affine = {optimizer: ferx_wall(report, "warfarin_ode_laplace", optimizer) for optimizer in ("lbfgs", "bfgs")}
    if all(row and "failed" not in row for row in ode_factored) and all(ferx_affine.values()):
        integrated += (
            "\n\nOn the affine `warfarin_ode_laplace`, on its own (matrix-exponential) backend under the "
            "factored pass, " + ", ".join(
                f"`{optimizer}` takes {row['wall_seconds'] * 1000:.1f} ms against FeRx's "
                f"`{FERX_PAIRS[optimizer]}` {ferx_affine[optimizer]['wall_seconds'] * 1000:.1f} ms"
                for optimizer, row in zip(("lbfgs", "bfgs"), ode_factored)) + ".")
    return text + integrated + (
        f"\n\nUnder the declared factored joint pass, a realization whose derivatives are the default's to "
        f"rounding and whose fits are not its bits, an `lbfgs` fit on the closed-form cases is "
        f"{min(factored_lbfgs):.2f}x to {max(factored_lbfgs):.2f}x faster than the last stage's default and "
        f"an `rtr` fit {min(factored_rtr):.2f}x to {max(factored_rtr):.2f}x. Within it the adjoint gradient, "
        f"which `auto` takes there, makes `lbfgs` {min(adjoint):.2f}x to {max(adjoint):.2f}x faster than the "
        f"factored closure. Factored `lbfgs` takes {min(factored_gaps):.2f} to {max(factored_gaps):.2f} times "
        f"FeRx's `nlopt_lbfgs` wall time.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/laplace_fit_cost"
    report = json.loads((layer / "reports" / "laplace_fit_cost.json").read_text())
    gate(report)
    blocks = {"provenance": provenance(report), "stages": stages_block(report), "cost": cost_block(report),
              "declared": declared_block(report), "fixed": fixed_block(report), "bits": bits_block(report),
              "reading": reading_block(report)}
    if args.check:
        evidence_tier.check_readme_blocks(layer, "full", blocks, TITLE, RECIPE, "render_laplace_fit_cost.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE))


if __name__ == "__main__":
    main()
