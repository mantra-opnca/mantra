#!/usr/bin/env python3
"""Render the hand-written numbers of validation/execution/README.md from its reports (issue #174).

`execution_evidence.py` owns the `generated:*` blocks (tables, figures, findings). This script owns
the prose that reads them: every range, ratio and count a bullet states, in `<!-- r-NAME:start -->`
blocks, taken from the same committed reports. A sentence a report no longer supports stops the
render (`stop`), so the page cannot go on saying what the reports have stopped saying. It reads only
committed files and measures nothing. `--check` writes nothing and fails when the page is out of
date.

    python3 validation/scripts/render_execution.py [ROOT] [--check]
"""

import argparse
import json
import statistics
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render  # noqa: E402

COMMAND = "python3 validation/scripts/render_execution.py"
ANY = object()
ROOT = Path(".")


def reports(name):
    return json.loads((ROOT / "validation/execution/reports" / name).read_text())


def stop(message):
    raise SystemExit(f"execution: {message}; restate the README's prose")


# --- formatting ------------------------------------------------------------------------------------


def x(value, digits=2):
    return f"{value:.{digits}f}x"


def span(values, digits=2, suffix="x", joiner=" to "):
    """`a to b`, or `a` where they read the same."""
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return f"{low}{suffix}" if low == high else f"{low}{suffix}{joiner}{high}{suffix}"


def pct_span(values, digits=0):
    return span([100 * v for v in values], digits, "%")


def bullets(items, width=100):
    """A bullet list, each item wrapped under its dash."""
    return "\n".join(textwrap.fill(item, width, initial_indent="- ", subsequent_indent="  ",
                                   break_long_words=False, break_on_hyphens=False)
                     for item in items)


def times(value):
    return "twice" if round(value) == 2 else f"{value:.1f} times"


def paragraph(text, width=100):
    return textwrap.fill(text, width, break_long_words=False, break_on_hyphens=False)


# --- selecting rows of a timing report -----------------------------------------------------------------


def ratios(report, case=None, threads=ANY, key=None):
    """before / after of each row whose case `case` selects (a substring, or a predicate)."""
    out = []
    for row in report["rows"]:
        name = row["case"]
        if case is not None and not (case(name) if callable(case) else case in name):
            continue
        if threads is not ANY and row["threads"] != threads:
            continue
        out.append(row["before_s"] / row["after_s"])
    if not out:
        stop(f"no row of the timing report matches {case!r} at {threads!r} threads")
    return out


def not_300(name):
    return "300 subjects" not in name


def is_occasion(name):
    return name.startswith("fit-occasion")


def is_plain_fit(name):
    return name.startswith("fit,") or name.startswith("fit ")


# --- section 0: the page's own header ----------------------------------------------------------------


def machine_block():
    cores = reports("execution_baseline.json")["logical_cores"]
    return paragraph(
        f"Everything measured below was measured on one machine: {cores} logical cores "
        "(10 performance, 4 efficiency), Apple Silicon. Timings are medians with raw samples in "
        "the reports and are not portable guarantees.")


# --- section 4: the execution layer ------------------------------------------------------------------


def agq_cells():
    path = ROOT / "validation/agq/reports/agq_efficiency.json"
    return json.loads(path.read_text())["parallel"]["execution_layer"]["derivative_cells"]


def agq_intro_block():
    cells = [c for c in agq_cells() if "24 subjects" in c["cell"]]
    before = [c["gradient_efficiency"]["8"]["before"] for c in cells]
    return paragraph(
        "The adaptive Gauss-Hermite objective was the workload whose efficiency the issue's plan "
        f"singled out: 24 subjects on 8 threads reached {pct_span(before)}, and the explanation "
        "on record was that the subject is the only unit of work. `just agq-parallel-scaling` "
        "re-measures the grid (`validation/agq/efficiency.md` has every thread count, the value "
        "and the observed Hessian, and complete fits); the report from before the layer is kept "
        "beside it.")


def agq_bullets_block():
    cells = [c["gradient_efficiency"]["8"] for c in agq_cells()]
    ceiling = [c["whole_subject_ceiling"] for c in cells]
    gaps = [100 * (c["whole_subject_ceiling"] - c["after"]) for c in cells]
    calibrated = [row for row in reports("execution_baseline.json")["calibrated_ceiling"]
                  if row["threads"] == 8]
    if len(calibrated) != 1:
        stop("the baseline report has no calibrated ceiling at 8 threads")
    if not all(c["after"] > c["before"] for c in cells):
        stop("the pool kept by the caller is no longer better on every cell")
    return bullets([
        "**Keeping the pool recovered most of what was lost.** Nothing about the kernels or the "
        "unit of work changed; each call used to build its own pool, and the caller's thread now "
        "keeps the one it entered. Results are bitwise equal to the one-thread result in every "
        "cell, before and after.",
        "**One task per subject is not the remaining limit.** The ceiling column assigns whole "
        "subjects to threads as evenly as each subject's own one-thread gradient time allows "
        "(longest first onto the least-loaded thread). It is "
        f"{pct_span(ceiling)} on every cell, so splitting subjects into quadrature-node tasks "
        "could recover at most the few points between that ceiling and 100%.",
        f"**The {min(gaps):.0f} to {max(gaps):.0f} points between measured and the ceiling are "
        "not explained here.** The machine delivers "
        f"{calibrated[0]['speedup']:.1f}x on 8 threads for pure computation (section 3), and the "
        "Laplace closure shows the same shortfall at two threads already (finding 1 of section "
        "4). Granularity is ruled out by the ceiling; allocation and per-subject plan binding, "
        "which stage 2 removes, are candidates and have not been isolated.",
    ])


# --- section 6/7: the sum plan -----------------------------------------------------------------------


def attribution_share(workload, category):
    for item in reports("execution_attribution.json")["workloads"]:
        if item["workload"] == workload:
            for entry in item["categories"]:
                if entry["category"] == category:
                    return entry["share"]
    stop(f"the attribution report has no {category} for {workload}")


def jet_sum_block():
    report = reports("execution_jet_sum_timing.json")
    big1 = ratios(report, "300 subjects", 1)
    big = ratios(report, "300 subjects", 8) + ratios(report, "300 subjects", None)
    small = ratios(report, lambda n: "48 subjects" in n or "60 subjects" in n, 1)
    occasion = ratios(report, is_occasion)
    if max(occasion) > 1.05:
        stop("the occasion fits now move under the sum plan")
    index300 = attribution_share("fit: pooled design, 300 subjects", "jet index arithmetic")
    index48 = attribution_share("fit: no covariate, 48 subjects", "jet index arithmetic")
    return bullets([
        "**What the sum plan gained**, against the commit before it and with identical outputs "
        f"(table below): the 300-subject fit is {x(big1[0])} faster on one thread and "
        f"{span(big)} on eight threads and on every core; fits of 48 to 60 subjects gain "
        f"{span(small)} on one thread; the occasion fits do not move ({span(occasion)}), because "
        "their time is not in these sums. In the table of section 3, taken after the change, the "
        f"index arithmetic is {100 * index300:.0f}% of the 300-subject fit and "
        f"{100 * index48:.0f}% of the 48-subject fit."])


# --- section 7: the prepared timing --------------------------------------------------------------------


def prepared_block():
    report = reports("execution_prepared_timing.json")
    big = ratios(report, "300 subjects")
    return bullets([
        "**At 300 subjects the gain is the sum plan's.** The recompilations were a small share of "
        "that fit; its gain over the stage 1 build is "
        f"{span(big)}, and the table of the sum plan above is most of it."])


# --- section 8: carriers of fixed width --------------------------------------------------------------------


def fixed_carrier_block():
    report = reports("execution_fixed_carrier_timing.json")
    return bullets([
        "**The 300-subject fit gains most** "
        f"({x(ratios(report, '300 subjects', 1)[0], 1)} on one thread, its joint coordinate eight "
        "wide). What remains of its time is mostly the closure's fourth-order pass (section 3), "
        "which this step does not touch."])


def occasion_carrier_block():
    report = reports("execution_occasion_carrier_timing.json")
    fifty = ratios(report, "fit-occasion, 50 subjects")
    others = [r for r in ratios(report, lambda n: not n.startswith("fit-occasion, 50"), 1)]
    return bullets([
        f"**The 50-subject occasion fit is {span(fifty)} faster** and writes identical output. "
        "Its conditional-mode search runs the one-compartment occasion pass at a width the stack "
        "carrier has.",
        "**The period-block fit does not move.** Which share of that fit its passes are was not "
        "examined.",
        "**The other rows are fits this step does not change.** At one thread they sit within "
        f"{100 * max(abs(r - 1) for r in others):.0f}% of 1x either way; at several threads most "
        "sit a little under it. The next table measures that."])


def added_code_block():
    report = reports("execution_added_code.json")
    rows = {(r["case"], r["threads"]): r for r in report["rows"]}
    wide = rows[("fit, no covariate, 48 subjects", 8)]
    cov = rows[("fit, numeric covariate, 60 subjects", 8)]
    one = rows[("fit, no covariate, 48 subjects", 1)]
    small = rows[("fit, no covariate, 8 subjects", 8)]
    gap = 1e3 * (wide["after_s"] - wide["before_s"])
    control = 1e3 * abs(wide["after_copy_s"] - wide["after_s"])
    cov_gap = 1e3 * (cov["after_s"] - cov["before_s"])
    cov_control = 1e3 * abs(cov["after_copy_s"] - cov["after_s"])
    if not (gap > 0 and control < gap / 5):
        stop("the 48-subject fit at eight threads is no longer measurably slower than its control")
    if not (one["after_s"] <= one["before_s"] * 1.01 and small["after_s"] <= small["before_s"] * 1.02):
        stop("the one-thread or smallest fit is now slower")
    return bullets([
        f"**One fit is measurably slower at eight threads**, by about {gap:.1f} ms in "
        f"{1e3 * wide['before_s']:.0f} ms, where the same binary against its own copy differs by "
        f"under a tenth of that ({control:.2f} ms). The same fit at one thread is not slower, and "
        "the smallest fit is not slower at eight threads. The covariate fit's difference "
        f"({cov_gap:.2f} ms) is {times(cov_gap / cov_control)} its control's "
        f"({cov_control:.2f} ms), which this measurement does not resolve.",
        "**It is not that fit's own code.** With its second-order pass put back exactly as the "
        "commit before had it, and the rest of this step kept, the fit took the same time "
        "(one run, not regenerated; producer change pending). What remains is the code added "
        "beside it: under the release profile (thin link-time optimization, one unit per crate) "
        "more instantiations can change how the rest is laid out and inlined.",
        "**The mechanism is not identified.** System time and page faults are the same on both "
        "builds, so it is user time in the parallel part. It is a cost to keep measuring as later "
        "steps instantiate more: the 300-subject fit of the table above does not show it."])


def after_carrier_block():
    attribution = reports("execution_attribution.json")["workloads"]
    fits = [w for w in attribution if w["workload"].startswith("fit:")
            and "occasion" not in w["workload"]]
    closure = [next(p["share"] for p in w["phases"]
                    if p["phase"] == "Laplace closure: gradient and Hessian") for w in fits]
    evaluation = next(w for w in attribution
                      if w["workload"] == "pooled design, 300 subjects: evaluation")
    lowering = attribution_share("pooled design, 300 subjects: evaluation",
                                 "event lowering and scheduling")
    of_fit = attribution_share("fit: pooled design, 300 subjects",
                               "event lowering and scheduling")
    if min(closure) < 0.5:
        stop("a fit is no longer mostly its closure")
    if lowering < 0.4:
        stop("an evaluation is no longer mostly event preparation")
    return bullets([
        f"**A fit is its closure.** {pct_span(closure)} of a default-optimizer fit's samples are "
        "in the Laplace closure, whose fourth-order pass no step here touches.",
        "**An evaluation is now half event preparation.** With the second-order passes on the "
        f"stack, a 300-subject evaluation takes {1e3 * evaluation['mean_run_time_s']:.0f} ms, and "
        f"{100 * lowering:.0f}% of its samples are event lowering and scheduling "
        f"({100 * of_fit:.0f}% of the fit's). That work is the prepared event stream stage 2 left "
        "unbuilt when it measured a few percent. These are sample counts, not timings: section 3 "
        "says why a share is confirmed by removing the work before anything is built on it."])


def kernel_step_block():
    report = reports("execution_kernel_step_timing.json")
    big = ratios(report, "300 subjects")
    small = ratios(report, lambda n: not_300(n) and not is_occasion(n), 1)
    occasion = ratios(report, is_occasion)
    return bullets([
        f"**The 300-subject fit is {span(big)} faster at one thread, at eight and on every core**, "
        "and every fit writes identical output. The work removed is per subject, so it leaves the "
        "scaling where it was.",
        f"**The smaller fits gain {span(small)} on one thread** and less on several, where their "
        "serial parts weigh more.",
        f"**The occasion fits barely move** ({span(occasion)}): their loops take the same step, "
        "and what share of those fits the step is was not examined.",
        "**Only this kernel.** The other closed-form kernels have steps of their own. The "
        "`mammillary_linear` step forms a spectral decomposition of its parameters on every step "
        "and at every observation, which is the same repeat at a larger price; the next "
        "subsection takes it."])


def mammillary_step_block():
    report = reports("execution_mammillary_step_timing.json")
    three = ratios(report, "three compartments")
    two = ratios(report, "two compartments")
    return bullets([
        f"**The three-compartment fit is {span(three)} faster and the two-compartment fit "
        f"{span(two)}**, at one thread, at eight and on every core, and both write identical "
        "output. The gain grows with the number of compartments because the decomposition does.",
        "**The other rows are fits of other kernels**, which this step does not change: they are "
        "its control."])


def schedule_block():
    report = reports("execution_schedule_timing.json")
    big = ratios(report, "300 subjects")
    others1 = ratios(report, lambda n: not_300(n) and "mammillary" not in n
                     and "compartments" not in n, 1)
    every = [r["before_s"] / r["after_s"] for r in report["rows"]]
    return bullets([
        f"**The 300-subject fit is {span(big)} faster** and every fit writes identical output. "
        "Its subjects have 188 records each, against 10 to 14 in the smaller fits, so ordering "
        "them is a larger share of a pass there.",
        f"**The other fits gain up to {x(max(others1))} on one thread** and about nothing on "
        f"several. No row is slower than {x(min(every))}.",
        "**The mammillary fits do not move**: sixteen subjects of twelve records, and a step that "
        "costs far more than its scheduling."])


# --- section 9: a population prepared once per run ---------------------------------------------------------


def prepared_population_block():
    report = reports("execution_prepared_population_timing.json")
    big1 = ratios(report, "300 subjects", 1)
    big8 = ratios(report, "300 subjects", 8)
    bigall = ratios(report, "300 subjects", None)
    others1 = ratios(report, not_300, 1)
    every = [r["before_s"] / r["after_s"] for r in report["rows"]]
    every_core = ("on every core" if x(bigall[0]) == x(big8[0])
                  else f"{x(bigall[0])} on every core")
    return bullets([
        f"**The 300-subject fit is {x(big1[0])} faster on one thread and {x(big8[0])} on eight "
        f"and {every_core}**, and every fit writes identical output. It gains "
        "more on several threads than on one because part of what went was serial: the copy of "
        "the population after every accepted step.",
        f"**The other fits gain up to {x(max(others1))} on one thread** and little on several. "
        f"No row is slower than {x(min(every))}.",
        "**The gain is modest because the work removed was**: lowering was a few percent of a "
        "fit's samples when this was chosen (section 8). The reason to build it is the columns."])


def memory_bullets_block():
    report = reports("execution_prepared_population_memory.json")
    cohorts = {c["subjects"]: c for c in report["cohorts"]}
    small, large = cohorts[300], cohorts[10000]
    per_record = [(c["after"]["evaluation"]["peak_incremental_bytes"]
                   - c["before"]["evaluation"]["peak_incremental_bytes"]) / c["records"]
                  for c in report["cohorts"]]
    held = lambda c: c["after"]["evaluation"]["peak_incremental_bytes"] / 2**20
    population = large["population"]["peak_incremental_bytes"] / 2**20
    if not 0.3 < held(large) / population < 0.5:
        stop("the held streams are no longer a little under half of the population")
    for c in report["cohorts"]:
        if c["after"]["closure"]["peak_incremental_bytes"] != c["before"]["closure"]["peak_incremental_bytes"]:
            stop("the closure's peak with its report moved")
    return bullets([
        f"**A run holds about {statistics.mean(per_record):.0f} bytes per lowered record that it "
        f"did not**, at every cohort size: {held(small):.0f} MiB for 300 subjects and "
        f"{held(large):.0f} MiB for 10,000, a little under half of what the population itself "
        "occupies. A stream is a copy of the subject's records in the form the scalar kernels "
        "read, and that form is the event document's own record, with its subject identifier and "
        "the widest variant of the record kind in every row.",
        "**The closure's peak with its report did not move.** That peak is the report (one entry "
        "per source record), and it not moving says it is reached where the streams are no longer "
        "held; where exactly was not traced. Without the report the closure's peak rises as the "
        "evaluation's does (the 300-subject study of `validation/large_scale`; see its "
        "[memory characterization](../large_scale/README.md#memory-characterization)).",
        "**It is the length of the outermost region, not of the process.** The streams go when the "
        "fit, the closure or the evaluation that opened the region returns."])


def pediatric_block():
    census = reports("shape_census.json")
    fixtures = [f for f in census["fixtures"] if "pediatric_ads" in f["fixture"]]
    subjects = sum(f["subjects"] for f in fixtures)
    return bullets([
        "**It reaches the streams that keep a dose whole.** A model that resolves doses at "
        "execution and a kernel that reads an absorption history step through the document's own "
        "records, and a subject with no declared-value record is that stream as it stands. The "
        "row counts every subject that would be, whichever model it is fitted with, and most are "
        "fitted with a model that asks for the lowered stream. It is most fixtures and few of the "
        f"subjects: {subjects:,} of the subjects counted are the two virtual populations of "
        "`validation/pediatric_ads`, each subject of which carries covariate values."])


def shared_step_block():
    report = reports("execution_shared_step_timing.json")
    every = [r["before_s"] / r["after_s"] for r in report["rows"]]
    one = ratios(report, threads=1)
    return paragraph(
        "How to read it: nothing moved. Every fit writes identical output, and the ratios run "
        f"from {x(min(every))} to {x(max(every))} with a median of {x(statistics.median(every))}, "
        "on both sides of one; on one thread, where a row is least noisy, from "
        f"{x(min(one))} to {x(max(one))}. The step a scalar loop runs is the step it ran, reached "
        "through one more generic function.")


def lane_carrier_block():
    report = reports("execution_lane_carrier_timing.json")
    every = [r["before_s"] / r["after_s"] for r in report["rows"]]
    one = ratios(report, threads=1)
    big = next(r for r in report["rows"] if "300 subjects" in r["case"] and r["threads"] == 1)
    return paragraph(
        "How to read it: nothing moved here either. Every fit writes identical output; the ratios "
        f"run from {x(min(every))} to {x(max(every))} with a median of "
        f"{x(statistics.median(every))}, and on one thread from {x(min(one))} to {x(max(one))}. "
        "The 300-subject fit on one thread, which spends most of its time in this carrier, took "
        f"{big['before_s']:.2f} s before and {big['after_s']:.2f} s after. The carrier a scalar "
        "pass runs is the carrier it ran.")


BLOCKS = {
    "r-machine": machine_block,
    "r-agq-intro": agq_intro_block,
    "r-agq-bullets": agq_bullets_block,
    "r-jet-sum": jet_sum_block,
    "r-prepared": prepared_block,
    "r-fixed-carrier": fixed_carrier_block,
    "r-occasion-carrier": occasion_carrier_block,
    "r-added-code": added_code_block,
    "r-after-carrier": after_carrier_block,
    "r-kernel-step": kernel_step_block,
    "r-mammillary-step": mammillary_step_block,
    "r-schedule": schedule_block,
    "r-prepared-population": prepared_population_block,
    "r-memory-bullets": memory_bullets_block,
    "r-pediatric": pediatric_block,
    "r-shared-step": shared_step_block,
    "r-lane-carrier": lane_carrier_block,
}


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ROOT = Path(args.root)
    render(ROOT / "validation/execution/README.md", {name: fn() for name, fn in BLOCKS.items()},
           args.check, COMMAND)


if __name__ == "__main__":
    main()
