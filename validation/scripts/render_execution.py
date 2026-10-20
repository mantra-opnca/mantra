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
import math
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


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def word(count):
    return spell(count) if 0 <= count < 100 else f"{count:,}"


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
        "**It is probably not that fit's own code.** An earlier one-off run put its second-order "
        "pass back exactly as the commit before had it, kept the rest of this step, and the fit "
        "took the same time (History, `96dc3c08`). That leaves the code added beside it: under "
        "the release profile (thin link-time optimization, one unit per crate) more "
        "instantiations can change how the rest is laid out and inlined.",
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
    readable = [f for f in census["fixtures"] if "error" not in f]
    total = sum(f["subjects"] for f in readable)
    whole = sum(f["in_place"]["doses_whole"]["subjects"] for f in readable)
    fixtures = sum(1 for f in readable if f["in_place"]["doses_whole"]["subjects"] == f["subjects"])
    pediatric = [f for f in readable if "pediatric_ads" in f["fixture"]]
    held = sum(f["subjects"] - f["in_place"]["doses_whole"]["subjects"] for f in pediatric)
    populations = ("the virtual population" if len(pediatric) == 1
                   else f"the {len(pediatric)} virtual populations")
    return bullets([
        "**It reaches the streams that keep a dose whole.** A model that resolves doses at "
        "execution and a kernel that reads an absorption history step through the document's own "
        "records, and a subject with no declared-value record is that stream as it stands. The "
        "row counts every subject that would be, whichever model it is fitted with, and most are "
        f"fitted with a model that asks for the lowered stream. It is {fixtures} of "
        f"{len(readable)} fixtures and {whole:,} of {total:,} subjects; of the {total - whole:,} "
        f"subjects that are not, {held:,} are {populations} of `validation/pediatric_ads`, each "
        "subject of which carries covariate values."])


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


# --- section 10: lane passes and fits ------------------------------------------------------------------


def lane_case(report, fragment, pass_name):
    found = [c for c in report["cases"] if fragment in c["case"] and c["pass"].startswith(pass_name)]
    if len(found) != 1:
        stop(f"expected one lane-pass case for {fragment!r} {pass_name!r}, found {len(found)}")
    return found[0]


def lane_speedups(case, lanes=(2, 4, 8)):
    by = {row["lanes"]: row["speedup"] for row in case["rows"]}
    return [by[n] for n in lanes]


def triple(values, digits=2):
    return ", ".join(x(v, digits) for v in values[:-1]) + f" and {x(values[-1], digits)}"


def lane_pass_block():
    report = reports("execution_lane_pass.json")
    for case in report["cases"]:
        if not all(row["identical_to_per_subject"] for row in case["rows"]):
            stop(f"{case['case']} no longer writes the per-subject pass's numbers")
    fourth = "fourth order"
    second = "second order"
    big4 = lane_case(report, "300 subjects", fourth)
    one_shape = lane_speedups(lane_case(report, "8 subjects of one shape", fourth))
    mammillary2 = lane_speedups(lane_case(report, "two compartments and a depot", fourth))
    mammillary3 = lane_speedups(lane_case(report, "three compartments and a depot", fourth))
    mm4 = lane_speedups(lane_case(report, "Michaelis-Menten", fourth))
    zero4_case = lane_case(report, "zero-order", fourth)
    zero4 = lane_speedups(zero4_case)
    zero_us = 1e6 * zero4_case["rows"][0]["median_s"] / zero4_case["subjects"]
    big_ms = 1e3 * big4["rows"][0]["median_s"]
    sweep = json.loads((ROOT / "validation/parallel/reports/parallel_scaling_report.json")
                       .read_text())["scaling_sweep"]
    closure_s = next(row["closure_time_s"] for row in sweep if row["threads"] == 1)
    if closure_s <= big4["rows"][0]["median_s"]:
        stop("the closure of the 300-subject study no longer takes longer than its fourth-order pass")
    if any(m <= max(a, b) for m, a, b in zip(mm4, mammillary2, mammillary3)):
        stop("Michaelis-Menten elimination no longer gains the most")
    big2 = lane_speedups(lane_case(report, "300 subjects", second))
    mm2 = lane_speedups(lane_case(report, "Michaelis-Menten", second))
    others = [c for c in report["cases"] if c["pass"] == second and "300 subjects" not in c["case"]
              and "Michaelis" not in c["case"] and "matrix exponential" not in c["case"]]
    other_values = [v for c in others for v in lane_speedups(c)]
    two_comp = lane_case(report, "two compartments and a depot", second)
    lowest = min(lane_speedups(two_comp))
    if lowest != min(other_values):
        stop("the lowest second-order cell is no longer the two-compartment pass at eight lanes")
    two_us = 1e6 * two_comp["rows"][0]["median_s"] / two_comp["subjects"]
    me2 = lane_speedups(lane_case(report, "matrix exponential of two compartments", second))
    if max(me2) >= 1:
        stop("the matrix exponential's second-order pass is no longer slower in lanes at every count")
    none = [c for c in report["cases"] if c["pass"] == second
            and not any(row["passes_in_lanes"] for row in c["rows"])]
    none_values = [v for c in none for v in lane_speedups(c)]
    covariate = lane_speedups(lane_case(report, "a covariate per subject", fourth))
    return bullets([
        "**Every number is the per-subject pass's number**, at every lane count, for both passes "
        "and every kernel.",
        "**The fourth-order pass is where lanes pay.** On the 300-subject study it runs "
        f"{x(lane_speedups(big4)[0])} faster at two lanes, {x(lane_speedups(big4)[1])} at four and "
        f"{x(lane_speedups(big4)[2])} at eight, on one thread; the eight subjects of one shape "
        f"reach {span(one_shape)}. This pass takes {big_ms:.0f} ms for the study here, and a "
        "closure of that study, which takes this pass once per subject, takes longer on one "
        "thread ([`validation/parallel/README.md`](../parallel/README.md)), so it is the one a "
        "fit can gain from.",
        "**The mammillary kernel gains as much.** Its fourth-order pass is "
        f"{triple(mammillary2)} with two compartments and {triple(mammillary3)} with three, the "
        "decomposition of each subject formed outside the lanes in both. Sixteen subjects are two "
        "lane passes at eight lanes.",
        f"**Michaelis-Menten elimination gains the most**: {triple(mm4)}. Its step is fifteen "
        "iterations of carrier arithmetic and nothing else, which is the part lanes share. "
        "Zero-order elimination, whose step is a subtraction and a comparison, gains "
        f"{span(zero4)} on a pass of {word(round(zero_us))} microseconds a subject.",
        "**Those two rows are one subject at sixteen dose levels**, and the copies' doses differ: "
        "the code that scales a copy's dose reads the unified dose records a loaded document "
        "holds. With sixteen dose levels the zero-order lanes reach zero at different steps and "
        "both arms of the step run. (The numbers measured on sixteen identical copies are in the "
        "History section.)",
        f"**The second-order pass barely moves**: {x(big2[0])} at two lanes on the large study, "
        f"{x(big2[1])} and {x(big2[2])} beyond, {span(mm2)} under Michaelis-Menten elimination, "
        f"and {span(other_values)} on the other small populations of the kernels of this section, "
        "where a pass is a few microseconds per subject and seeding and reading out are most of "
        f"the time measured. The lowest of those, {x(lowest)}, is the two-compartment pass at "
        "eight lanes, which gathers a decomposition of every subject into lanes for a pass of "
        f"{round(two_us)} microseconds a subject. The matrix exponential's second-order pass is "
        "slower in lanes at every lane count, and no closure takes it (section 11).",
        f"**A pass with no lane carrier costs up to {100 * (1 - min(none_values)):.0f}% to be "
        "asked.** The three-compartment second-order pass is eleven coordinates wide and the "
        "seven-compartment one thirteen, past the widest fixed-width carrier, so every subject "
        "takes the per-subject pass whatever lanes are asked for: "
        f"{x(min(none_values))} and {x(max(none_values))}.",
        f"**A covariate-bound population gains less** ({span(covariate)} at fourth order): its "
        "width is four, its subjects have few records, and each subject is seeded from its own "
        "plan outside the lanes.",
        "**Why lanes are faster on a machine whose vector unit holds two doubles has not been "
        "examined.** The arithmetic is the scalar arithmetic per lane, with no fused or reordered "
        "operation. An inference, not a measurement: the fourth-order carrier's cost is largely "
        "walking index plans and allocating its tensors, which a lane carrier does once for all "
        "its lanes, and that would also explain why the gain keeps growing past two lanes.",
        "**These are times of the pass alone.** What they do to a fit is the next table.",
    ])


def lane_fit_ratio(row, cell):
    return row["per_subject_s"] / cell["time_s"]


def fit_rows(report, fragment, threads=ANY):
    match = (lambda c: c.startswith(fragment)) if fragment.startswith("fit,") else (
        lambda c: fragment in c)
    found = [row for row in report["rows"] if match(row["case"])
             and (threads is ANY or row["threads"] == threads)]
    if not found:
        stop(f"no lane-fit row matches {fragment!r} at {threads!r} threads")
    return found


def fit_ratios(report, fragment, threads):
    (row,) = fit_rows(report, fragment, threads)
    return [lane_fit_ratio(row, cell) for cell in row["lanes"]]


def fit_time(report, fragment, threads, lanes_index):
    (row,) = fit_rows(report, fragment, threads)
    times_ = [cell["time_s"] for cell in row["lanes"]]
    return row["per_subject_s"], (min(times_) if lanes_index is None else times_[lanes_index])


def sweep_ratios(report, predicate, threads=ANY):
    out = []
    for row in report["sweep"]:
        if predicate(row) and (threads is ANY or row["threads"] == threads):
            out += [lane_fit_ratio(row, cell) for cell in row["lanes"]]
    if not out:
        stop("no sweep row matches")
    return out


def lane_fits_block():
    report = reports("execution_lane_fits.json")
    lane_pass = reports("execution_lane_pass.json")
    rows, sweep = report["rows"], report["sweep"]
    cells = lambda rows_: sum(len(row["lanes"]) for row in rows_)
    for row in rows + sweep:
        for cell in row["lanes"]:
            if not cell["output_identical"]:
                stop("a fit with lanes no longer writes the fit without them")
    big_pass = lane_speedups(lane_case(lane_pass, "300 subjects", "fourth order"))
    big1 = fit_ratios(report, "fit, no covariate, 300 subjects", 1)
    big1_base, big1_time = fit_time(report, "fit, no covariate, 300 subjects", 1, 2)
    big8_base, _ = fit_time(report, "fit, no covariate, 300 subjects", 8, 2)
    big8 = fit_ratios(report, "fit, no covariate, 300 subjects", 8)
    pooled1 = [lane_fit_ratio(r, c) for r in fit_rows(report, "pooled design", 1) for c in r["lanes"]]
    pooled8 = [lane_fit_ratio(r, c) for r in fit_rows(report, "pooled design", 8) for c in r["lanes"]]
    two1 = fit_ratios(report, "fit, two compartments, 16 subjects", 1)
    two8 = fit_ratios(report, "fit, two compartments, 16 subjects", 8)
    two_base, two_lane = fit_time(report, "fit, two compartments, 16 subjects", 1, 2)
    three1 = fit_ratios(report, "fit, three compartments, 16 subjects", 1)
    three8 = fit_ratios(report, "fit, three compartments, 16 subjects", 8)
    three_base, three_lane = fit_time(report, "fit, three compartments, 16 subjects", 1, 2)
    quad_big1 = fit_ratios(report, "(3 nodes), no covariate, 300", 1)
    quad_big8 = fit_ratios(report, "(3 nodes), no covariate, 300", 8)
    quad_two1 = fit_ratios(report, "(2 nodes), two compartments", 1)
    quad_two8 = fit_ratios(report, "(2 nodes), two compartments", 8)
    (quad_row,) = fit_rows(report, "(3 nodes), no covariate, 300", 1)
    offered = quad_row["lanes"][0]["passes_offered"]
    at_two = quad_row["lanes"][0]["passes_in_lanes"]
    mix1_base, mix1_time = fit_time(report, "two-class mixture", 1, None)
    mix8_base, mix8_time = fit_time(report, "two-class mixture", 8, None)
    (mix_row,) = fit_rows(report, "two-class mixture", 1)
    mix = [lane_fit_ratio(r, c) for r in fit_rows(report, "two-class mixture") for c in r["lanes"]]
    short = [r for r in rows if r["threads"] == 1 and any(c["passes_in_lanes"] for c in r["lanes"])
             and ("no covariate, 8 subjects" in r["case"] or "no covariate, 48" in r["case"]
                  or "60 subjects" in r["case"])]
    short_ratios = [lane_fit_ratio(r, c) for r in short for c in r["lanes"]]
    short_ms = [1e3 * r["per_subject_s"] for r in short]
    short8 = [r for r in rows if r["threads"] == 8 and ("no covariate, 48" in r["case"]
                                                           or "60 subjects" in r["case"])]
    short8_ratios = [lane_fit_ratio(r, c) for r in short8 for c in r["lanes"]]
    loss_ms = max(1e3 * (c["time_s"] - r["per_subject_s"]) for r in short8 for c in r["lanes"])
    nothing1 = []
    nothing8 = []
    for r in rows:
        if "marker covariate" in r["case"] or "series-backed" in r["case"] or (
                "no covariate, 8 subjects" in r["case"] and r["threads"] == 8):
            if any(c["passes_in_lanes"] for c in r["lanes"]):
                stop(f"{r['case']} now takes passes in lanes")
            (nothing1 if r["threads"] == 1 else nothing8).extend(
                lane_fit_ratio(r, c) for c in r["lanes"])
    first25 = lambda r: r["population"].startswith("the 300-subject study") and r["subjects"] == 25
    first300 = [r for r in sweep if r["population"].startswith("the 300-subject study")
                and r["subjects"] == 300]
    copies = lambda r: not r["population"].startswith("the 300-subject study")
    long8_300 = [lane_fit_ratio(r, r["lanes"][-1]) for r in first300 if r["threads"] == 8]
    long14_300 = [lane_fit_ratio(r, r["lanes"][-1]) for r in first300 if r["threads"] == 14]
    if sum(1 for r in sweep if first25(r) and r["threads"] == 14
           for c in r["lanes"] if c["passes_in_lanes"]):
        stop("25 subjects on fourteen threads now take passes in lanes")
    sizes = sorted({r["subjects"] for r in sweep if copies(r)})
    items = [
        "**Every fit writes what it wrote without lanes.** All "
        f"{cells(rows)} fits with lanes in the first table ({len(rows)} rows, three lane counts) "
        f"and all {cells(sweep)} of the sweep are identical to the fit beside them in everything "
        "but the record of lane use, and a fit that asks for none writes no such record.",
        "**Fits of long records gain what their share of the pass allows.** The 300-subject study "
        f"on one thread: {big1_base:.2f} s without lanes, {x(big1[0])} with two, {x(big1[1])} with "
        f"four, {x(big1[2])} with eight ({big1_time:.2f} s); on eight threads {big8_base:.2f} s "
        f"and {x(big8[0])}, {x(big8[1])}, {x(big8[2])}. The two pooled-design cohorts, which are "
        f"another design and another mix of record counts: {span(pooled1)} on one thread, "
        f"{span(pooled8)} on eight. That is less than the {x(big_pass[0])} to {x(big_pass[2])} of "
        "the pass alone above, as it must be: the mode searches and the assembly around the pass "
        "are per subject as before. All three have about 190 records per subject (181 daily "
        "doses and their observations).",
        "**The mammillary fits gain the same way with sixteen subjects.** Two compartments: "
        f"{two_base:.2f} s to {two_lane:.2f} s on one thread at eight lanes ({triple(two1)} by "
        f"lane count) and {span(two8)} on eight threads. Three compartments: {three_base:.2f} s "
        f"to {three_lane:.2f} s ({triple(three1)}) and {span(three8)} on eight threads. Their "
        "records are short; what is long is the pass, whose fourth-order carrier is eight and "
        "eleven coordinates wide and whose step sums over two and three modes. On eight threads "
        "the thread rule gives sixteen subjects two lanes whatever is asked (eight tasks), so the "
        "three lane counts are one measurement there.",
        "**A fit by adaptive quadrature gains at its mode and at its nodes.** With three nodes a "
        f"dimension (27 a subject) the 300-subject fit is {triple(quad_big1)} on one thread and "
        f"{span(quad_big8)} on eight; with two nodes a dimension the two-compartment fit is "
        f"{triple(quad_two1)}, and {span(quad_two8)} on eight threads. `Passes in lanes` counts "
        f"both kinds: of the 300-subject fit's {offered:,} passes, 1,200 are at a mode and "
        f"{offered - 1200:,} at a node (that split is the fit's own count and is not in the "
        f"report), and at two lanes {offered - at_two:,} node passes are taken alone (the node "
        "beside the centre of each grid and the last one). The node passes are second order, "
        "which lanes gain little on (the pass table above): with the mode passes alone in lanes "
        "the 300-subject fit gained less (an earlier run; History), so the nodes add points to "
        "it and nothing measurable to the two-compartment fit of eight nodes a subject.",
        f"**A mixture gains {100 * (min(mix) - 1):.0f}% to {100 * (max(mix) - 1):.0f}%.** The "
        f"two-class fit of 80 subjects takes {mix_row['lanes'][0]['passes_offered']:,} class "
        f"passes, every one in a lane pass of two with its subject's other class: "
        f"{mix1_base:.2f} s to {mix1_time:.2f} s on one thread and {mix8_base:.2f} s to "
        f"{mix8_time:.2f} s on eight, at every lane count asked for, since a subject has two "
        "classes to seat. The gain is small because the records are short (seven a subject): "
        "each class of each subject searches a mode twice over before its pass, and that is most "
        "of this closure.",
        "**Fits of short records under the one-compartment kernel gain a few percent on one "
        "thread and lose a few on eight.** Where a lane pass computes the passes, the fits of 8 "
        f"to 60 subjects (10 to 14 records each) are {span(short_ratios)} on one thread; these "
        f"runs are {min(short_ms):.0f} to {max(short_ms):.0f} ms of wall time, process start and "
        f"loading included. On eight threads the fits of 48 and 60 subjects are "
        f"{span(short8_ratios)}, a loss of up to {loss_ms:.0f} ms.",
        "**A request costs nothing where it reaches no pass.** The two fits whose covariate "
        "binding has no lane form (`0 of ...`), and the eight subjects on eight threads that the "
        "thread rule gives a task each, run every subject in turn as with no request: "
        f"{span(nothing1)} on one thread, {span(nothing8)} on eight. Two measurements made before "
        "those rules were written say what they are for (History).",
        "**The sweep separates the two things a small fit is.** Subjects and records per subject "
        "are varied apart, under the one-compartment kernel:",
    ]
    sub = [
        "*Long records, few subjects* gain at every size: the first 25 subjects of the study are "
        f"{span(sweep_ratios(report, first25, 1))} on one thread and "
        f"{span(sweep_ratios(report, first25, 8))} on eight, and the gain grows with the "
        f"population ({x(long8_300[0])} on eight threads and {x(long14_300[0])} on fourteen at 300 "
        "subjects and eight lanes). On fourteen threads 25 subjects take no pass in lanes, by the "
        f"thread rule, and are {span(sweep_ratios(report, first25, 14))}.",
        f"*Short records* gain {span(sweep_ratios(report, copies, 1))} on one thread at every size "
        f"from {sizes[0]} subjects to {sizes[-1]}, and that is all the lanes have to give them. "
        "On eight threads they are "
        f"{span(sweep_ratios(report, lambda r: copies(r) and r['subjects'] <= 96, 8))} "
        "up to 96 subjects and "
        f"{span(sweep_ratios(report, lambda r: copies(r) and r['subjects'] >= 192, 8))} "
        "from 192; on fourteen, "
        f"{span(sweep_ratios(report, lambda r: copies(r) and r['subjects'] <= 240, 14))} "
        "up to 240 subjects and "
        f"{span(sweep_ratios(report, lambda r: copies(r) and r['subjects'] >= 384, 14))} "
        "from 384.",
    ]
    tail = ("So it is the work of a pass that decides, not the size of the population: with ten "
            "records a subject and a one-compartment step the pass is a small part of a closure, "
            "and what a request adds around it is of the same size.")
    text = bullets(items)
    text += "\n" + "\n".join(textwrap.fill(s_, 100, initial_indent="  - ", subsequent_indent="    ",
                                            break_long_words=False, break_on_hyphens=False)
                             for s_ in sub)
    text += "\n" + textwrap.fill(tail, 100, initial_indent="  ", subsequent_indent="  ",
                                 break_long_words=False, break_on_hyphens=False)
    return text


def compiled_once_block():
    report = reports("execution_lane_fits.json")
    big = fit_ratios(report, "fit, no covariate, 300 subjects", 1)
    two = fit_ratios(report, "fit, two compartments, 16 subjects", 1)
    return "\n".join([
        "  | How a kernel's lane pass is compiled | 300 subjects | Two compartments |",
        "  |---|---|---|",
        "  | Once, never inlined into a caller, with the fifth kernel on the lane loop: this "
        f"report | {', '.join(x(v) for v in big)} | {', '.join(x(v) for v in two)} |",
    ])


def lane_bar_block():
    report = reports("execution_lane_fits.json")
    gain, floor = 1.25, 0.95
    one = [r for r in report["rows"] if r["threads"] == 1]
    clearing = [sum(lane_fit_ratio(r, r["lanes"][i]) >= gain for r in one) for i in range(3)]
    lanes = [c["lanes"] for c in one[0]["lanes"]]
    under = [(r["case"], r["threads"], c["lanes"], lane_fit_ratio(r, c))
             for r in report["rows"] for c in r["lanes"] if lane_fit_ratio(r, c) < floor]
    if any(threads != 8 for _, threads, _, _ in under):
        stop("a cell under the floor is no longer on eight threads")
    sweep_low = {n: min(lane_fit_ratio(r, c) for r in report["sweep"] if r["threads"] == n
                        for c in r["lanes"]) for n in (8, 14)}
    cov = [u for u in under if "60 subjects" in u[0]]
    wide = [u for u in under if "no covariate, 48" in u[0]]
    if len(cov) != 2 or len(wide) != 2:
        stop("the cells under the floor are no longer the two 60-subject fits and the 48-subject fit")
    return bullets([
        f"**Against the bar.** {word(clearing[0]).capitalize()} fits clear {gain}x on one thread at "
        f"{word(lanes[0])} lanes and {word(clearing[1])} at {word(lanes[1])} and at "
        f"{word(lanes[2])}, where "
        "the bar asks for two workloads: three long-record designs under the one-compartment "
        "kernel, the two mammillary fits, the two fits by quadrature of those kernels (one of "
        "them from four lanes) and the seven-compartment matrix exponential of section 11. The "
        f"floor is another matter. {word(len(under)).capitalize()} cells of this run are under {floor}x, all "
        "on eight threads: the two 60-subject covariate fits at two lanes "
        f"({', '.join(f'{u[3]:.3f}x' for u in sorted(cov, key=lambda u: u[3]))}) and the "
        "48-subject fit at four lanes and at eight "
        f"({', '.join(f'{u[3]:.3f}x' for u in sorted(wide, key=lambda u: u[3]))}). The "
        "short-record fits on eight threads sit on the floor and fall to either side of it by the "
        "noise of a 40 ms run (earlier runs of this report are in History). The sweep has the "
        f"same kind of population at {x(sweep_low[8])} on eight threads and {x(sweep_low[14])} on "
        "fourteen. So the gain the bar asks for is there, and lanes as they are cost a "
        "short-record one-compartment fit on many threads a few percent. A default would need a "
        "rule that leaves those fits per subject, on something like the work a pass has to "
        "carry. None is built, and nothing here is measured between 14 records per subject and "
        "190."])


# --- section 11: matrix exponential lanes ---------------------------------------------------------------


def stage4_block():
    lane_pass = reports("execution_lane_pass.json")
    fits = reports("execution_lane_fits.json")
    fourth, second = "fourth order", "second order"
    two = lane_speedups(lane_case(lane_pass, "matrix exponential of two compartments", fourth))
    seven = lane_speedups(lane_case(lane_pass, "matrix exponential of seven compartments", fourth))
    two2 = lane_speedups(lane_case(lane_pass, "matrix exponential of two compartments", second))
    other_second = [v for c in lane_pass["cases"] if c["pass"].startswith(second)
                    and "matrix exponential" not in c["case"] for v in lane_speedups(c)]
    if max(two2) >= 1:
        stop("the matrix exponential's second-order pass is no longer slower at every lane count")
    me = [r for r in fits["rows"] if "matrix exponential" in r["case"]]
    me1 = [r for r in me if r["threads"] == 1]
    me8 = [r for r in me if r["threads"] == 8]
    all1 = [lane_fit_ratio(r, c) for r in me1 for c in r["lanes"]]
    seven_row = next(r for r in me1 if "seven compartments" in r["case"])
    seven1 = [lane_fit_ratio(seven_row, c) for c in seven_row["lanes"]]
    seven8_row = next(r for r in me8 if "seven compartments" in r["case"])
    seven8 = [lane_fit_ratio(seven8_row, c) for c in seven8_row["lanes"]]
    if any(c["passes_in_lanes"] for c in seven8_row["lanes"]):
        stop("the seven-compartment fit now takes passes in lanes on eight threads")

    def cells(rows_, predicate):
        return [lane_fit_ratio(r, c) for r in rows_ if predicate(r["case"]) for c in r["lanes"]]

    laplace = lambda n: "adaptive quadrature" not in n and "seven compartments" not in n
    quadrature = lambda n: "adaptive quadrature" in n
    at24 = cells(me1, lambda n: laplace(n) and "24 subjects" in n)
    at96 = cells(me1, lambda n: laplace(n) and "96 subjects" in n)
    quad1 = cells(me1, quadrature)
    quad_offered = {r["case"].split(", ")[-1]: r["lanes"][0]["passes_offered"]
                    for r in me1 if quadrature(r["case"])}
    quad_taken = {r["case"].split(", ")[-1]: r["lanes"][0]["passes_in_lanes"]
                  for r in me1 if quadrature(r["case"])}
    (quad96_row,) = [r for r in me1 if quadrature(r["case"]) and "96 subjects" in r["case"]]
    quad96 = [lane_fit_ratio(quad96_row, c) for c in quad96_row["lanes"]]
    lap8 = cells(me8, lambda n: laplace(n))
    quad8 = cells(me8, quadrature)
    runs_ms = [1e3 * r["per_subject_s"] for r in me8 if "seven compartments" not in r["case"]]
    clearing = [r for r in me1 if all(lane_fit_ratio(r, c) >= 1.25 for c in r["lanes"])]
    if len(clearing) != 1:
        stop("this kernel no longer adds exactly one fit over 1.25x on one thread")
    under = [lane_fit_ratio(r, c) for r in me for c in r["lanes"] if lane_fit_ratio(r, c) < 0.95]
    if under:
        stop("a matrix exponential cell is now under 0.95x")
    small, large = sorted(quad_offered.values())
    taken_small, taken_large = sorted(quad_taken.values())
    return bullets([
        "**The fourth-order pass gains as the other kernels' does.** A two-compartment system, one "
        f"subject at sixteen dose levels: {x(two[0])} at two lanes, {x(two[1])} at four, "
        f"{x(two[2])} at eight. The seven-compartment system of `validation/multi_endpoint`, "
        f"twelve subjects: {triple(seven)}. Twelve subjects at eight lanes are one full pass and "
        "one half empty, which is why the last is below the one before it.",
        f"**The second-order pass is slower in lanes at every lane count**: {triple(two2)} for the "
        f"two-compartment system. The other kernels' second-order passes are between "
        f"{x(min(other_second))} and {x(max(other_second))}. *Inference, not measured:* a "
        "fixed-width carrier is already one vector operation over its derivative entries, so "
        "lanes add nothing to share there, and this kernel moves whole matrices of carriers that "
        "are as many times larger as there are lanes.",
        "**So no closure takes that pass in lanes.** The one caller of a second-order lane pass is "
        "the quadrature closure's observed Hessian, at the nodes of a subject's grid. The "
        "capability table says for each kernel whether a closure takes it "
        "(`second_order_in_lanes`), and for this kernel it does not; the pass is still built, "
        "tested and timed, so the row that says why is regenerated with the others. With the node "
        "passes in lanes as well, the quadrature fit of the 96-subject cell below gained less "
        f"than the {triple(quad96)} of the table by lane count on one thread (a one-off run of "
        "three repetitions with a temporary switch; its figures are in History).",
        f"**Fits gain {100 * (min(all1) - 1):.0f}% to {100 * (max(all1) - 1):.0f}% on one "
        f"thread.** The seven-compartment fit, {seven_row['per_subject_s']:.2f} s without lanes: "
        f"{triple(seven1)}. The two-compartment, two-endpoint cell the quadrature benchmarks of "
        f"issue #252 were timed on, with thirteen records a subject: {span(at24)} at 24 subjects "
        f"and {span(at96)} at 96 under the Laplace objective, and {span(quad1)} by quadrature "
        f"with three nodes, where {taken_small:,} or {taken_large:,} of the {small:,} or "
        f"{large:,} passes are at a mode and the rest are the node passes that stay per subject.",
        f"**On eight threads they are within {100 * max(abs(v - 1) for v in lap8 + quad8 + seven8):.0f}% "
        "of the fit without lanes, on both sides.** The seven-compartment fit takes no pass in "
        "lanes there: twelve subjects on eight threads are a task each by the thread rule "
        f"({span(seven8)}). The cells are {span(lap8)} under the Laplace objective and "
        f"{span(quad8)} by quadrature, on runs of {min(runs_ms):.0f} to {max(runs_ms):.0f} ms.",
        f"**Against the bar of section 10**, this kernel adds {word(len(clearing))} fit over 1.25x "
        "on one thread (the seven-compartment system, at every lane count) and no cell under "
        "0.95x.",
        "**The lane loop's changes cost the kernels of stage 3 nothing measurable.** The loop now "
        "keeps a kernel at rest and gathers seeds through one function, and the dispatch has a "
        "fifth kernel. The 300-subject fit and the two-compartment fit are where they were (the "
        "build of section 10's table above).",
    ])


# --- section 12: the ODE gate -----------------------------------------------------------------------------

ORDERS = ["value", "first", "second", "fourth"]


def fx(value):
    """A ratio the way the page writes it in prose: one decimal below ten, none above."""
    return f"{value:.1f}x" if value < 10 else f"{value:.0f}x"


def fx_span(values):
    low, high = fx(min(values)), fx(max(values))
    return low if low == high else f"{low} to {high}"


ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen"]
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty",
        9: "ninety"}


def spell(n):
    if n < 20:
        return ONES[n]
    tens, ones = divmod(n, 10)
    return TENS[tens] + (f"-{ONES[ones]}" if ones else "")


def ode_gate():
    return reports("ode_gate.json")


def is_stiff(fixture):
    return fixture["fixture"].startswith("stiff")


def is_one_step(fixture):
    return "tier0" in fixture["fixture"]


def pre(fixture, order):
    return next(cell for cell in fixture["precondition"] if cell["order"] == order)


def lanes_row(fixture, key, lanes):
    return next(row for row in fixture[key] if row["lanes"] == lanes)


def ode_fixtures_block():
    report = ode_gate()
    fixtures = report["fixtures"]
    attempts = [f["first_subject_attempts"]["second_order_jet"]
                / f["first_subject_attempts"]["value"] for f in fixtures]
    designs = [d for d in reports("stiff_fixture.json")["designs"] if d["status"] == "current"]
    rates = [d["truth"]["KON"] * d["truth"]["R0"] for d in designs]
    elimination = designs[0]["truth"]["KEL"]
    return paragraph(
        f"All {word(len(fixtures))} are checked in or built by an existing benchmark. The stiff "
        "cases are target-mediated disposition with fast binding "
        "(`validation/execution/fixtures/stiff_binding*`, the next subsection): the ligand binds "
        f"its receptor at {', '.join(f'{r:,.0f}' for r in rates[:-1])} and {rates[-1]:,.0f} per "
        f"unit time while the receptor is free, and is eliminated at {elimination:g}. The two "
        "`validation/ferx` cases that differ from another only in their solver setting are left "
        "out. The last column is a control for what follows: the step attempts are counted on "
        "the value pass, and the jet stepper, which steps on the values alone, makes within "
        f"{math.ceil(100 * (max(attempts) - 1) - 1e-9):.0f}% of the same number (it differences its Jacobian where "
        "the value stepper has it exactly).")


def stiff_first_block():
    stiff = reports("stiff_fixture.json")
    design = next(d for d in stiff["designs"] if d["status"] == "withdrawn")
    truth = design["truth"]
    free = next(f for f in design["fits"] if f["fit"].startswith("defaults"))
    one = next(f for f in design["fits"] if f["fit"].startswith("one iteration"))
    held = next(f for f in design["fits"] if f["fit"].startswith("KOFF held"))
    ratio = lambda fit, name: fit["estimates"][name] / truth[name]
    first_step = (ratio(one, "KON") + ratio(one, "KOFF")) / 2
    others = [ratio(one, n) for n in truth if n not in ("KON", "KOFF", "SIG_PROP")]
    if max(abs(v - 1) for v in others) > 0.1:
        stop("the first step now moves another structural parameter by more than a few percent")
    after = min(ratio(free, "KON"), ratio(free, "KOFF"))
    drift = ratio(free, "KOFF") / ratio(free, "KON") - 1
    kon_held = abs(ratio(held, "KON") - 1)
    return paragraph(
        "The fit of the issue is the first row. It no longer stops, and what it does shows the "
        f"design. Its first step multiplies `KON` and `KOFF` by about {spell(round(first_step))} and moves "
        "no other structural parameter by more than a few percent. "
        f"{spell(free['iterations']).capitalize()} iterations later the two rates are over "
        f"{int(after // 1000) * 1000:,} times their true values, their ratio still within "
        f"{math.ceil(100 * abs(drift) - 1e-9):.0f}% of the true one, for an objective "
        f"{one['objective'] - free['objective']:.1f} lower than after the first step. With `KOFF` "
        f"held at its true value the same fit keeps `KON` within {math.ceil(100 * kon_held - 1e-9):.0f}% and ends at "
        f"an objective {abs(held['objective'] - free['objective']):.2f} from the free one. Before "
        "the fixes above this fit stopped on the retry count (1), and with that fixed in the "
        "fourth-order pass's step budget (3), at a model eight times stiffer than the true one.")


def stiff_screen_block():
    screen = reports("stiff_fixture.json")["data_set_screen"]
    passed = lambda fit: fit["finished"] and fit["converged"] and not fit["covariance_at_boundary"]
    old = [r for r in screen["rows"] if "82eae107" in r["design"]]
    new = [r for r in screen["rows"] if "current" in r["design"]]
    count = len(screen["seeds"])
    failing = [count - sum(passed(f) for f in r["fits"]) for r in old]
    if min(failing) < 1:
        stop("the replaced design passes every data set at some speed")
    new_by_speed = {r["speed"]: [f for f in r["fits"] if not passed(f)] for r in new}
    easy = [s for s, bad in new_by_speed.items() if not bad]
    hard = {s: bad for s, bad in new_by_speed.items() if bad}
    if len(hard) != 1 or len(hard[max(hard)]) != 1 or max(hard) != max(new_by_speed):
        stop("the current stiff design's failing data set is no longer one fit at the fastest rung")
    seed = hard[max(hard)][0]
    if seed["converged"]:
        stop("the failing data set of the current design now converges")
    old_subjects = old[0]["subjects"]
    number_words = {1: "one", 2: "two", 3: "three", 4: "four"}
    fails = (number_words[min(failing)] if min(failing) == max(failing)
             else f"{number_words[min(failing)]} or {number_words[max(failing)]}")
    speeds = ", ".join(f"{s}x" for s in easy[:-1]) + f" and {easy[-1]}x"
    return paragraph(
        f"The design of commit `82eae107` fits its own data set and fails {fails} of "
        f"{number_words[count]} others at every speed. The fit does not converge in the default "
        "thirty iterations and ends with the correlation of the two random effects at one. "
        f"{spell(old_subjects).capitalize()} subjects are too few for this model's two-by-two "
        "covariance.") + "\n\n" + paragraph(
        f"The current design passes {number_words[count]} of {number_words[count]} at {speeds}. "
        f"At {max(hard)}x one data set (seed {seed['seed']}) does not converge, and it is "
        "neither the solver nor the optimizer. **The Laplace approximation fails for one subject "
        "of that data set**, and the fit follows the failure:")


def precondition_block():
    report = ode_gate()
    before = reports("ode_gate_before_gate_g5a.json")
    fixtures = report["fixtures"]
    limit = report["thresholds"]["precondition_ratio"]
    plain = [f for f in fixtures if not is_stiff(f) and not is_one_step(f)]
    if len(plain) != 6:
        stop("the fixtures that are not stiff are no longer six")
    non_one_step = [f for f in fixtures if not is_one_step(f)]
    by = lambda group, order: [pre(f, order)["matched_ratio"] for f in group
                               if pre(f, order)["matched_ratio"] is not None]
    value, first = by(non_one_step, "value"), by(non_one_step, "first")
    second = by(plain, "second")
    fourth = by(non_one_step, "fourth")
    same = [pre(f, o)["same_tolerance_ratio"] for f in non_one_step for o in ORDERS
            if not (is_stiff(f) and o == "second")]
    tier0 = next(f for f in fixtures if is_one_step(f))
    within = [o for o in ORDERS if pre(tier0, o)["matched_ratio"] <= limit]
    stiff = [f for f in fixtures if is_stiff(f)]
    stiff_now = [pre(f, "second")["matched_ratio"] for f in stiff]
    earlier = {f["fixture"]: f for f in before["fixtures"]}
    stiff_then = [pre(earlier[f["fixture"]], "second")["matched_ratio"] for f in stiff]
    if not all(v < limit for v in stiff_then) or not all(v > limit for v in stiff_now):
        stop("the stiff fixtures at second order are not inside the bar before and outside it now")
    # The two tightest rungs of the ladder exceed the Rosenbrock stepper's budget on the stiff ones.
    for f in stiff:
        for o in ORDERS:
            tight = [r for r in pre(f, o)["rosenbrock"] if r["rtol"] <= 1.5e-9]
            if len(tight) != 2 or not all(r["failure"] for r in tight):
                stop(f"{f['fixture']} at {o} order no longer fails its two tightest rungs")
    references = [pre(stiff[0], o)["reference"] for o in ORDERS]
    if references.count("shipped default") != 3:
        stop("the stiff references are no longer the default at three of four orders")
    faster = stiff[1:]
    no_match = [f for f in faster if pre(f, "fourth")["matched_rtol"] is None]
    if len(no_match) != 2:
        stop("the two faster stiff fixtures now have a matched tolerance at fourth order")
    def rung(f, rtol):
        return next(r for r in pre(f, "fourth")["rosenbrock"] if r["rtol"] == rtol)
    errors = [rung(f, 1e-8)["error"] for f in faster]
    defaults = [pre(f, "fourth")["default"]["error"] for f in faster]
    costs = [pre(f, "fourth")["same_tolerance_ratio"] for f in faster]
    seconds = [pre(f, "fourth")["default"]["median_seconds"] for f in stiff]
    subjects = stiff[0]["subjects"]
    sci2 = lambda v: f"{v:.1e}".replace("e-0", "e-")
    return "\n\n".join([
        paragraph(
            "The scalar Rosenbrock stepper is not close to the default. Leaving out "
            "`tier0_random_slope`, whose solve is one step, it costs "
            f"{fx_span(value)} the default at value order, {fx_span(first)} at first order, "
            f"{fx_span(second)} at second order on the six fixtures that are not stiff, and "
            f"{fx_span(fourth)} at fourth order. At the same tolerance it is {fx_span(same)}, the "
            "stiff fixtures at second order apart. The second-order gap is the widest because "
            "the default there is `tsit45`, which is both cheaper and more accurate than `bdf` on "
            "a model that is not stiff (`validation/generic_ode_stepper_default/README.md`), so "
            "the Rosenbrock stepper has to tighten to 1e-9 or 1e-10 to match it."),
        paragraph(
            f"`tier0_random_slope` is within the bar at {word(len(within))} orders and is not a "
            "workload. The closest any workload comes is the three stiff fixtures at second "
            f"order, at {', '.join(fx(v) for v in stiff_now[:-1])} and {fx(stiff_now[-1])} as "
            "binding gets faster. The default there is `auto`: its explicit attempt is given up "
            "for its pace and `bdf` takes over. Before that attempt was cut short (the eighth "
            "entry of the table above) it ran its whole budget on every solve, and the Rosenbrock "
            "stepper was faster than the default on these three, at "
            f"{', '.join(f'{v:.2f}x' for v in stiff_then[:-1])} and {stiff_then[-1]:.2f}x "
            '("After gate G5a", below, has the two side by side).'),
        "The stiff fixtures have three more things to report.",
        bullets([
            "Their tightest two rungs (`rtol` 1e-9 and 1e-10) exceed the Rosenbrock stepper's "
            "budget of 5,000 steps per run, at every order and every speed.",
            "Their reference is the default at a tighter tolerance at three of the four orders, "
            "because `tsit45` exceeds its own step budget on a stiff model at every order but the "
            "first. There the default is measured against itself.",
            "At fourth order on the two faster ones the Rosenbrock stepper has no matched "
            f"tolerance. At 1e-8, the tightest rung it finishes, its error is {sci2(errors[0])} "
            f"and {sci2(errors[1])} where the default's is {sci2(defaults[0])} and "
            f"{sci2(defaults[1])}. Those two cells are counted as outside the bar and shown as not "
            f"measured; at the same tolerance the Rosenbrock stepper costs {costs[0]:.1f}x and "
            f"{costs[1]:.1f}x there."]),
        paragraph(
            f"The default's fourth-order pass takes {min(seconds):.1f} to {max(seconds):.1f} s on "
            f"the {subjects} subjects at every speed. Before the exact Newton matrix of issue "
            "#270 (above) it exceeded its step budget on these subjects at every speed."),
    ])


def utilisation_block():
    fixtures = ode_gate()["fixtures"]
    cells = lambda key, wait: [(f["fixture"], r["lanes"], r["utilisation"][wait])
                               for f in fixtures for r in f[key]]
    waits = ("waiting_at_every_record", "waiting_at_every_run", "waiting_at_the_end")
    nodes = [v for w in waits for _, _, v in cells("random_effect_lanes", w)]
    every_record = [v for _, _, v in cells("subject_lanes", waits[0])]
    every_run = [v for _, _, v in cells("subject_lanes", waits[1])]
    low = min(cells("subject_lanes", waits[0]), key=lambda c: c[2])
    if not (low[0].startswith("stiff") and low[1] == 8):
        stop("the lowest subject utilisation is no longer a stiff fixture at eight lanes")
    return paragraph(
        f"The nodes of one subject use {pct_span(nodes)} of their lane slots wherever the lanes "
        "wait: the nodes sit within a few posterior standard deviations of one mode, and the "
        "curves they integrate are alike. Subjects are less alike. Waiting at every record, as "
        f"the lane loop does today, they use {pct_span(every_record)}; waiting only where a run "
        f"ends they use {pct_span(every_run)}. The low ends are the stiff fixtures at eight "
        "lanes. *Inference, not measured:* their six dose levels put subjects of very different "
        "step counts in one group.")


def lockstep_cells(report):
    out = []
    for f in report["fixtures"]:
        for key in ("random_effect_lanes", "subject_lanes"):
            for row in f[key]:
                out.append((f, key, row))
    return out


def lockstep_block():
    report = ode_gate()
    ceiling = report["thresholds"]["lockstep_waste_ceiling"]
    cells = lockstep_cells(report)
    nodes = [(f, row) for f, key, row in cells if key == "random_effect_lanes"]
    subjects = [(f, row) for f, key, row in cells if key == "subject_lanes"]
    stacked = [row["lockstep"]["waste_stacked_norm"] for _, row in nodes]
    largest = sorted(((row["lockstep"]["waste_largest_norm"], f["fixture"], row["lanes"])
                      for f, row in nodes), key=lambda c: c[0])
    if max(stacked) > ceiling:
        stop("the stacked norm's waste is outside the ceiling")
    top, rest = largest[-1], largest[:-1]
    if not top[1].startswith("stiff binding, 64x") or top[2] != 8 or top[0] <= ceiling:
        stop("the largest norm's one cell outside the ceiling is no longer the 64x fixture at eight lanes")
    if rest[-1][0] > ceiling:
        stop("more than one cell is outside the ceiling under the largest norm")
    if any(row["lockstep"]["groups_not_on_one_schedule"] for _, row in nodes):
        stop("a group of nodes is no longer on one schedule")
    groups = sum(row["lockstep"]["groups"] + row["lockstep"]["groups_that_left_step"]
                 for _, row in nodes)
    left_by = {}
    for f, row in nodes:
        left_by[f["fixture"]] = left_by.get(f["fixture"], 0) + row["lockstep"]["groups_that_left_step"]
    left = sum(left_by.values())
    if sorted(n for n, v in left_by.items() if v) != ["stiff binding, 64x", "stiff binding, 8x"]:
        stop("the groups that left step are no longer on the two faster stiff fixtures")
    sub_stacked = [row["lockstep"]["waste_stacked_norm"] for _, row in subjects
                   if row["lockstep"]["waste_stacked_norm"] is not None]
    sub_largest = [row["lockstep"]["waste_largest_norm"] for _, row in subjects
                   if row["lockstep"]["waste_largest_norm"] is not None]
    unscheduled = {f["fixture"] for f, row in subjects
                   if row["lockstep"]["waste_stacked_norm"] is None}
    only_unscheduled = [f for f in report["fixtures"]
                        if all(row["lockstep"]["waste_stacked_norm"] is None
                               for row in f["subject_lanes"])]
    return paragraph(
        f"For the nodes of one subject the waste is at most {x(max(stacked))} under the stacked "
        f"norm, inside the ceiling of {ceiling}x at every lane count. Under the largest norm it is "
        f"at most {x(rest[-1][0])} in every cell but one, the 64x stiff fixture at eight lanes, at "
        f"{x(top[0])}. Every group was on one schedule. Of the {groups:,} groups, {left} did not "
        "stay in step, all on the two faster stiff fixtures: a lane did not finish under the "
        "shared norm, or the lanes' attempts came apart. They are left out of the ratios and "
        f"counted in the table. For subjects the waste reaches {x(max(sub_stacked))} and "
        f"{x(max(sub_largest))}, and {word(len(only_unscheduled))} of the "
        f"{word(len(report['fixtures']))} fixtures have no group of subjects on one schedule.")


def tape_block():
    report = ode_gate()
    fixtures = report["fixtures"]
    if not all(f["tape"].get("lane_form") for f in fixtures):
        stop("a tape has no lane form")
    speed = lambda f, order, lanes: next(c["speedup"] for c in f["tape"][order]
                                         if c["lanes"] == lanes)
    four = lambda order: [speed(f, order, 4) for f in fixtures]
    second_all = [speed(f, "second", n) for f in fixtures for n in (2, 4, 8)]
    first_fall = sum(speed(f, "first", 8) < speed(f, "first", 4) for f in fixtures)
    if first_fall < len(fixtures) - 1:
        stop("the first-order carrier no longer falls back at eight lanes")
    return paragraph(
        f"All {word(len(fixtures))} tapes have a lane form. The value alone and the fourth-order "
        f"carrier gain the most ({fx_span(four('value'))} and {fx_span(four('fourth'))} at four "
        f"lanes); the second-order carrier gains {fx_span(second_all)} and does not grow with the "
        "lane count, and the first-order carrier falls back at eight lanes. This is the tape and "
        "nothing else: a stage's linear solve is left out, and stage 4 measured a solve with "
        "per-lane pivoting on the second-order carrier as slower in lanes than out (section 11).")


def rule_numbers(report):
    limits = report["thresholds"]
    fixtures = report["fixtures"]
    holds = lambda cell: (cell.get("matched_ratio") is not None
                          and cell["matched_ratio"] <= limits["precondition_ratio"])
    held = {o: sum(holds(pre(f, o)) for f in fixtures) for o in ORDERS}
    sigma = lambda f, order, lanes: next(c["speedup"] for c in f["tape"][order]
                                         if c["lanes"] == lanes)
    used = lambda f, lanes: lanes_row(f, "random_effect_lanes", lanes)["utilisation"][
        "waiting_at_every_record"]
    def median(values):
        values = sorted(values)
        n = len(values)
        return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2
    cells = {}
    for order in ORDERS:
        for lanes in (2, 4, 8):
            shares = [used(f, lanes) for f in fixtures]
            products = {f["fixture"]: sigma(f, order, lanes) * used(f, lanes) for f in fixtures}
            enough = sum(p >= limits["speedup_times_utilisation_floor"] for p in products.values())
            nets = {f["fixture"]: products[f["fixture"]] / pre(f, order)["matched_ratio"]
                    for f in fixtures if pre(f, order).get("matched_ratio") is not None}
            cells[order, lanes] = {"median_used": median(shares), "enough": enough, "nets": nets,
                                   "net_median": median(list(nets.values()))}
    return held, cells, limits


def rule_block():
    report = ode_gate()
    held, cells, limits = rule_numbers(report)
    n = len(report["fixtures"])
    needed = limits["share_of_fixtures"] * n
    plain = [o for o in ORDERS if held[o] == n]
    if plain or max(held.values()) > needed:
        stop("the precondition now holds on enough fixtures")
    medians = [c["median_used"] for c in cells.values()]
    enough = lambda order, lanes: cells[order, lanes]["enough"]
    value_passes = all(enough("value", l) >= needed for l in (2, 4, 8))
    fourth_passes = [enough("fourth", l) for l in (2, 4, 8)]
    first_passes = [l for l in (2, 4, 8) if enough("first", l) >= needed]
    if not value_passes or first_passes != [4] or any(enough("second", l) >= needed for l in (2, 4, 8)):
        stop("the speedup-times-utilisation test no longer passes where the prose says")
    if min(fourth_passes[1:]) != n or not 6 < fourth_passes[0] < n:
        stop("the fourth-order cells no longer pass at eight of ten, ten of ten and ten of ten")
    eight = lambda order: cells[order, 8]["net_median"]
    others = [eight(o) for o in ("first", "second", "fourth")]
    above = [(name, order, lanes, v) for (order, lanes), c in cells.items()
             for name, v in c["nets"].items() if v >= 1 and "tier0" not in name]
    if any(order == "second" for _, order, _, _ in above):
        stop("the lane estimate is now above one at second order for a workload")
    places = "; ".join(f"`{name}` at {order} order with {word(lanes)} lanes, at {x(v)}"
                       for name, order, lanes, v in sorted(above, key=lambda a: (a[0], a[2])))
    held_values = sorted(set(held.values()))
    lockstep = [row["lockstep"]["waste_largest_norm"] for f in report["fixtures"]
                for row in f["random_effect_lanes"]]
    over = sum(v > limits["lockstep_waste_ceiling"] for v in lockstep)
    if over != 1:
        stop("lockstep no longer passes its ceiling in every cell but one")
    zero_orders = [o for o in ORDERS if held[o] == 0]
    one_orders = [o for o in ORDERS if held[o] == 1]
    names = {"value": "value", "first": "first", "second": "second", "fourth": "fourth"}
    return bullets([
        f"**The precondition fails.** It holds on {word(held_values[-1])} of "
        f"{word(n)} fixtures at {', '.join(names[o] for o in one_orders[:-1])} and "
        f"{names[one_orders[-1]]} order and on none at {names[zero_orders[0]]} order. Reading "
        "\"holds\" as two thirds of the fixtures, or as all of them, gives the same answer.",
        f"**Utilisation passes** with room: its median is {min(medians):.2f} to {max(medians):.2f} "
        f"against a floor of {limits['utilisation_floor']:.2f}.",
        f"**`sigma(L) * U` passes at value order** at every lane count, **at fourth order** "
        f"({word(fourth_passes[0])} of {word(n)} fixtures at two lanes, {word(fourth_passes[1])} "
        f"of {word(n)} at four and eight) and at first order with four lanes; it does not at "
        "second order.",
        f"**Lanes do not make up the difference.** The median fixture's lane pass would run at "
        f"{x(eight('value'))} the scalar default at value order with eight lanes, and at "
        f"{x(min(others))} to {x(max(others))} for the passes above it. Apart from the one-step "
        f"fixture, the estimate is above one in {word(len(above))} places, none at second order: "
        f"{places}.",
        "**Lockstep passes its own ceiling** for the nodes of one subject in every cell but one "
        "(above). It is the same stepper, so it starts from the same precondition.",
    ])


def device_boundary_block():
    report = ode_gate()
    fixtures = report["fixtures"]
    n = len(fixtures)
    nodes = [row for f in fixtures for row in f["random_effect_lanes"]]
    groups = sum(r["lockstep"]["groups"] + r["lockstep"]["groups_that_left_step"] for r in nodes)
    floor = min(r["utilisation"][w] for r in nodes
                for w in ("waiting_at_every_record", "waiting_at_every_run", "waiting_at_the_end"))
    plain = [f for f in fixtures if not is_stiff(f) and not is_one_step(f)]
    ratios = [pre(f, o)["matched_ratio"] for f in plain for o in ORDERS]
    return bullets([
        f"The right-hand side lowers to lanes with the scalar walk's bits, for all {word(n)} "
        "fixtures.",
        "The nodes of one subject are on one schedule of runs and written times in every group "
        f"measured ({groups:,} groups), so their event semantics are one stream's and only the "
        "step size differs by lane.",
        f"With a step size per lane, {100 * floor:.0f}% or more of the lane slots do work.",
        "The stepper a device would run is the Rosenbrock one, and it does "
        f"{fx(min(ratios))} to {fx(max(ratios))} the work of the CPU default for the same "
        "accuracy on the fixtures that are not stiff. A device has to be that much faster per "
        "lane step before it is level.",
    ])


def thirteen_block():
    report = ode_gate()
    nodes = [row for f in report["fixtures"] for row in f["random_effect_lanes"]]
    groups = sum(r["lockstep"]["groups"] + r["lockstep"]["groups_that_left_step"] for r in nodes)
    left = sum(r["lockstep"]["groups_that_left_step"] for r in nodes)
    return paragraph(
        "The lockstep exchange in the example is not unit tested. Its result is counted only "
        "when every lane reports the same attempts at every record as the others and the number "
        "of rounds equals that count, and a group that fails either is reported, not dropped. "
        f"{word(left).capitalize()} of {groups:,} did, on the two faster stiff fixtures.")


def since_block():
    after = ode_gate()
    before = reports("ode_gate_before_gate_g5a.json")
    earlier = {f["fixture"]: f for f in before["fixtures"]}
    changes = {"first": [], "second": [], "fourth": []}
    stiff_second = []
    for fixture in after["fixtures"]:
        if is_one_step(fixture):
            continue
        for order in changes:
            now, then = pre(fixture, order), pre(earlier[fixture["fixture"]], order)
            at = lambda cell: next((r for r in cell["rosenbrock"]
                                    if r["rtol"] == cell["default"]["rtol"]), None)
            a, b = at(now), at(then)
            if a and b and a["median_seconds"] and b["median_seconds"]:
                changes[order].append(a["median_seconds"] / b["median_seconds"])
        if is_stiff(fixture):
            stiff_second.append(pre(fixture, "second")["default"]["median_seconds"]
                                / pre(earlier[fixture["fixture"]], "second")["default"]["median_seconds"])
    med = lambda v: statistics.median(v)
    gains = {o: 100 * (1 - med(v)) for o, v in changes.items()}
    stiff_now = [pre(f, "second")["matched_ratio"] for f in after["fixtures"] if is_stiff(f)]
    held = {o: sum(pre(f, o)["matched_ratio"] is not None and pre(f, o)["matched_ratio"] <= 1.25
                   for f in after["fixtures"]) for o in ORDERS}
    crossing = [f["fixture"] for f in after["fixtures"] for o in ORDERS
                if (pre(f, o)["matched_ratio"] or 0) > 1.25
                and (pre(earlier[f["fixture"]], o)["matched_ratio"] or 9) <= 1.25
                and not (is_stiff(f) and o == "second")]
    if crossing:
        stop(f"{crossing} cross the bar the other way")
    if gains["first"] < 1 or gains["second"] < 1 or gains["fourth"] < 1:
        stop("the Rosenbrock stepper's passes no longer take less time")
    tier0 = [o for o in ORDERS if held[o]]
    return bullets([
        f"**The Rosenbrock stepper's passes take {gains['first']:.0f}%, {gains['second']:.0f}% "
        f"and {gains['fourth']:.0f}% less time** at first, second and fourth order (medians). "
        "Value order is another stepper (`rodas4`), which this did not touch.",
        f"**The default's second-order pass on the stiff fixtures takes {min(stiff_second):.2f} to "
        f"{max(stiff_second):.2f} times what it took.** So the three cells in which the "
        "Rosenbrock stepper had been inside the bar, because the default was wasting its "
        f"explicit attempt, are outside it now, at {fx(min(stiff_now))} to {fx(max(stiff_now))}.",
        "**Nothing crosses the bar the other way.** The precondition holds on the one-step "
        f"fixture at {word(len(tier0))} orders and on no workload at any.",
    ])


def ode_limits_block():
    report = ode_gate()
    fixtures = report["fixtures"]
    attempts = [f["first_subject_attempts"]["second_order_jet"]
                / f["first_subject_attempts"]["value"] for f in fixtures]
    subjects = [f["subjects"] for f in fixtures]
    n = len(fixtures)
    nodes = [row for f in fixtures for row in f["random_effect_lanes"]]
    left = sum(r["lockstep"]["groups_that_left_step"] for r in nodes)
    no_match = sum(pre(f, "fourth")["matched_ratio"] is None for f in fixtures)
    stiff = reports("stiff_fixture.json")["designs"]
    rates = sorted(d["truth"]["KON"] * d["truth"]["R0"] for d in stiff if d["status"] == "current")
    slow = stiff[0]["truth"]["KEL"]
    stiff_count = sum(is_stiff(f) for f in fixtures)
    return bullets([
        "`sigma(L)` is the tape alone, on carriers stored dense at fourth order where the "
        "production pass uses a graded one, with states seeded dense in every coordinate.",
        "Step attempts are from the value pass; the jet stepper's differ by up to "
        f"{100 * (max(attempts) - 1):.0f}% on these fixtures.",
        "The random-effect lanes are quadrature nodes at three per dimension. Mixture classes and "
        "wider grids are not measured.",
        f"{word(n).capitalize()} fixtures of {min(subjects)} to {max(subjects)} subjects, "
        f"{word(stiff_count)} of them one stiff model at {word(stiff_count)} binding speeds, one "
        "machine.",
        "The matched tolerance is a rung of a ladder a decade apart, so a matched ratio is good "
        "to about the cost of half a decade of tolerance.",
        "The stiff fixtures' value, second-order and fourth-order references are the default at "
        "a tighter tolerance, the only tight solve that finished: there the default is measured "
        "against itself.",
        f"{word(no_match).capitalize()} of the {word(n)} fixtures have no matched ratio at fourth "
        f"order, and {word(left)} lockstep groups are left out (both above).",
        f"The stiff fixtures are one model. Its stiffness runs from a fast rate of "
        f"{rates[0]:,.0f} to one of {rates[-1]:,.0f} against a slow rate of {slow:g}; no other "
        "stiff mechanism is measured.",
    ])


# --- section 13: the sweep, the relaxed mode ------------------------------------------------------------


def scaling_numbers():
    scaling = reports("execution_scaling.json")
    baseline = reports("execution_baseline.json")
    before = {c["subjects"]: c for c in baseline["cohorts"]}
    out = []
    for cohort in scaling["cohorts"]:
        then = {r["threads"]: r for r in before[cohort["subjects"]]["sweep"]}
        strict = [r for r in cohort["sweep"] if r["numerical_mode"] == "strict"]
        alone = {r["threads"]: r for r in strict if r["lanes"] is None}
        laned = {r["threads"]: r for r in strict if r["lanes"] is not None}
        out.append((cohort, then, alone, laned))
    return scaling, baseline, out


def sweep_block():
    scaling, baseline, cohorts = scaling_numbers()
    first = min(cohorts[0][2])
    widest = max(cohorts[0][2])
    ceiling_now = {r["threads"]: r["speedup"] for r in scaling["calibrated_ceiling"]}
    ceiling_then = {r["threads"]: r["speedup"] for r in baseline["calibrated_ceiling"]}
    one = [then[first]["closure_time_s"] / alone[first]["closure_time_s"]
           for _, then, alone, _ in cohorts]
    one_lanes = [then[first]["closure_time_s"] / laned[first]["closure_time_s"]
                 for _, then, _, laned in cohorts]
    wide = [then[widest]["closure_time_s"] / alone[widest]["closure_time_s"]
            for _, then, alone, _ in cohorts]
    wide_lanes = [then[widest]["closure_time_s"] / laned[widest]["closure_time_s"]
                  for _, then, _, laned in cohorts]
    big = cohorts[-1]
    big_now = big[2][widest]["closure_time_s"]
    big_lanes = big[3][widest]["closure_time_s"]
    big_then = big[1][widest]["closure_time_s"]
    evaluation = [then[first]["evaluation_time_s"] / alone[first]["evaluation_time_s"]
                  for _, then, alone, _ in cohorts]
    eval_then, eval_now = big[1][first]["evaluation_time_s"], big[2][first]["evaluation_time_s"]
    scale_now = [alone[first]["closure_time_s"] / alone[widest]["closure_time_s"]
                 for _, _, alone, _ in cohorts]
    scale_then = [then[first]["closure_time_s"] / then[widest]["closure_time_s"]
                  for _, then, _, _ in cohorts]
    share_now = [s / ceiling_now[widest] for s in scale_now]
    share_then_now_ceiling = [s / ceiling_now[widest] for s in scale_then]
    share_then_own = [s / ceiling_then[widest] for s in scale_then]
    lpt = [min(r["speedup_ceiling"] for r in c["lpt_ceiling"] if r["threads"] == widest)
           for c, _, _, _ in cohorts]
    if not (2.5 < min(one) and max(one) < 3.3):
        stop("the one-thread closure is no longer about a third of its stage-0 time")
    if any(abs(a - b) / a > 0.05 for a, b in zip(
            [alone[first]["evaluation_time_s"] for _, _, alone, _ in cohorts],
            [laned[first]["evaluation_time_s"] for _, _, _, laned in cohorts])):
        stop("lanes now change the evaluation")
    return "\n\n".join([
        paragraph(
            f"On one thread the closure takes about a third of what it took at stage 0 "
            f"({x(min(one))} to {x(max(one))} faster), and a fifth with its passes in four lanes "
            f"({x(min(one_lanes))} to {x(max(one_lanes))}). At fourteen threads it is "
            f"{x(min(wide))} to {x(max(wide))} faster per "
            f"subject and {x(min(wide_lanes))} to {x(max(wide_lanes))} in lanes: the "
            f"{big[0]['subjects']:,}-subject closure takes {big_now:.1f} s, or {big_lanes:.1f} s "
            f"in lanes, where it took {big_then:.1f} s. One evaluation of the objective is "
            f"{x(min(evaluation), 1)} to {x(max(evaluation), 1)} faster on one thread "
            f"({eval_then:.2f} s to {eval_now:.2f} s on {big[0]['subjects']:,} subjects); lanes do "
            "not change it, because no value pass is taken in lanes."),
        paragraph(
            "The same closure scales less far across threads than it did: "
            f"{x(min(scale_now), 1)} to {x(max(scale_now), 1)} over one thread at fourteen, where "
            f"stage 0 reached {x(min(scale_then), 1)} to {x(max(scale_then), 1)}. The machine's "
            f"own ceiling was measured at {ceiling_now[widest]:.1f}x in this run, so stage 0's "
            f"{x(min(scale_then), 1)} to {x(max(scale_then), 1)} is {pct_span(share_then_now_ceiling)} "
            f"of it (the table above) and the closure now reaches {pct_span(share_now)}; against "
            f"the ceiling stage 0 measured for itself, {ceiling_then[widest]:.1f}x, stage 0 "
            f"reached {pct_span(share_then_own)}. The scheduling ceiling from per-subject costs "
            f"is {min(lpt):.1f}x or more at fourteen threads, so the order tasks are handed out in "
            "is not the limit. What does limit it was not measured. An inference, not a "
            "measurement: a pass that takes a third of the time leaves a larger share to what "
            "does not divide among threads. The table:"),
    ])


def relaxed_fixed_bullets_block():
    scaling = reports("execution_scaling.json")
    cohorts = scaling["cohorts"]
    audits = [c["relaxed_against_strict"] for c in cohorts]
    other = [a["entries_with_other_bits"] for a in audits]
    total = [sum(a["entries"].values()) for a in audits]
    worst = max(v for a in audits
                for v in a["largest_difference_from_strict_relative_to_largest_entry"].values())
    big = audits[-1]["ulps_from_exact_sum"]
    objective = lambda mode: [a["ulps_from_exact_sum"][mode]["objective"] for a in audits]
    strict_obj, relaxed_obj = objective("strict"), objective("relaxed")
    if big["relaxed"]["objective"] != 0:
        stop("the relaxed objective is no longer the exact sum at the largest cohort")
    if not (strict_obj == sorted(strict_obj) and max(relaxed_obj) <= 1):
        stop("the strict objective's distance no longer grows while the relaxed one's stays flat")
    for q in ("objective", "gradient", "hessian"):
        if big["relaxed"][q] >= big["strict"][q]:
            stop("the tree is no longer the closer to the exact sum at 10,000 subjects")
    hessian = [a["ulps_from_exact_sum"]["strict"]["hessian"] for a in audits]
    if hessian == sorted(hessian):
        stop("the Hessian counts are now ordered by cohort size")
    fmt = lambda v: f"{int(v):,}"
    return bullets([
        f"The two modes differ in {min(other)} to {max(other)} of the {total[0]} entries and by at "
        f"most `{sci(worst)}` of the largest entry of a quantity.",
        f"The tree is the closer of the two to the exact sum at every size. At "
        f"{cohorts[-1]['subjects']:,} subjects the strict objective is {fmt(big['strict']['objective'])} "
        "representable numbers from it and the relaxed objective is the exact sum; the gradient's "
        f"worst entry is {fmt(big['strict']['gradient'])} away against {fmt(big['relaxed']['gradient'])}, "
        f"and the Hessian's {fmt(big['strict']['hessian'])} against {fmt(big['relaxed']['hessian'])}.",
        "The strict objective's distance grows with the cohort "
        f"({', '.join(fmt(v) for v in strict_obj)}) and the relaxed one's does not "
        f"({', '.join(fmt(v) for v in relaxed_obj)}), which is the textbook behaviour of the two "
        "orders.",
        "The Hessian's counts are the largest and are not ordered by cohort size. They are counts "
        "of the worst entry in its own spacing, so an entry whose terms nearly cancel would "
        "dominate them; that is the likely reason and was not checked entry by entry.",
    ])


def sci(value, digits=1):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def relaxed_cost_block():
    scaling = reports("execution_scaling.json")
    ratios = []
    for cohort in scaling["cohorts"]:
        rows = {(r["numerical_mode"], r["threads"]): r for r in cohort["sweep"] if r["lanes"] is None}
        widths = sorted({t for _, t in rows})
        ratios += [rows["relaxed", w]["closure_time_s"] / rows["strict", w]["closure_time_s"]
                   for w in widths]
    if not (0.8 < min(ratios) and max(ratios) < 1.2):
        stop("the relaxed mode now costs something this measurement resolves")
    return paragraph(
        f"No cost this measurement resolves: between {x(min(ratios))} and {x(max(ratios))} over "
        f"the {word(len(ratios))} cells, each a median of three. The sum is a few thousand "
        "additions beside a closure.")


def relaxed_fits_bullets_block():
    fits = reports("relaxed_fits.json")["fits"]
    floor = 1e-10
    total = len(fits)
    rows = []
    for fit in fits:
        ours = fit["relaxed_against_strict"]
        control = fit["strict_from_a_nudged_start"]["against_strict"]
        diff = ours["largest_relative_estimate_difference"]
        parted = ours["traces_part_at_iteration"] is not None and diff > floor
        rows.append((fit, ours, control, diff, parted))
    same = [r for r in rows if not r[4]]
    parted = [r for r in rows if r[4]]
    mixtures = [r for r in rows if "mixture" in r[0]["case"]]
    if sorted(id(r) for r in mixtures) != sorted(id(r) for r in parted):
        stop("the fits whose traces part are no longer the four mixture fits")
    first_order = [r for r in same if r[0]["optimizer"] in ("NaturalGradient", "Fisher", "Euclidean")]
    joint = [r for r in same if r[0]["optimizer"] == "JointSimultaneous"]
    if len(joint) != 1 or joint[0][3] != 0:
        stop("the joint simultaneous optimizer's relaxed fit is no longer its strict fit bit for bit")
    iterations_equal = all(r[0]["strict"]["iterations"] == r[0]["relaxed"]["iterations"] for r in same)
    if not iterations_equal:
        stop("a fit whose trace does not part now takes another number of iterations")
    converge = [r for r in parted if r[0]["strict"]["converged"]]
    fixed = [r for r in parted if not r[0]["strict"]["converged"]]
    same_start = [r for r in fixed if "start the same" in r[0]["case"]]
    if len(same_start) != 1 or len(converge) != 2 or len(fixed) != 2:
        stop("the mixture fits are no longer two that converge and two with fixed weights that do not")
    start = same_start[0][0]
    parts = [r[1]["traces_part_at_iteration"] for r in parted]
    nudged_parts = [r[0]["strict_from_a_nudged_start"]["against_strict"]["traces_part_at_iteration"]
                    for r in parted]
    estimate = lambda r: r[3]
    nudged = lambda r: r[2]["largest_relative_estimate_difference"]
    objective_same = max(r[1]["objective_difference"] for r in same)
    objective_converge = sorted(r[1]["objective_difference"] for r in converge)
    return bullets([
        f"**{word(len(same)).capitalize()} of the {word(total)} fits are the same fit in both "
        f"modes, to rounding.** The same number of iterations, estimates within "
        f"`{sci(max(estimate(r) for r in same))}` of each other and objectives within "
        f"`{sci(objective_same)}`. The moved start does the same to them (at most "
        f"`{sci(max(nudged(r) for r in same))}`). {word(len(first_order)).capitalize()} of these "
        "are first-order optimizers that stop at the 300-iteration cap in every run; a relaxed "
        "fit that does not converge is still its strict fit's twin there.",
        "**The joint simultaneous optimizer's relaxed fit is its strict fit bit for bit.** It "
        "takes its steps from sums of its own, which are left folds in both modes (the table "
        "above).",
        f"**The {word(len(parted))} mixture fits end elsewhere, and the moved start sends them as "
        f"far.** Their traces part from the strict fit's between iterations {min(parts)} and "
        f"{max(parts)} and their estimates end `{sci(min(estimate(r) for r in parted))}` to "
        f"`{sci(max(estimate(r) for r in parted), 1)}` apart, relative to each estimate. The "
        f"strict fit from the moved start parts at the same iterations ({min(nudged_parts)} to "
        f"{max(nudged_parts)}) and ends `{sci(min(nudged(r) for r in parted))}` to "
        f"`{sci(max(nudged(r) for r in parted))}` away. These are ten subjects with three random "
        "effects each, and these fits amplify a change in the last bit, whatever makes it.",
        f"**The two mixture fits that converge do so in every run**, to objectives "
        f"`{sci(objective_converge[-1])}` and `{sci(objective_converge[0])}` apart between the "
        "modes. The two with fixed weights converge in no run. From the start where the two "
        f"classes are the same, the strict run stops after {start['strict']['iterations']} "
        f"iterations and the relaxed one after {start['relaxed']['iterations']}, "
        f"{same_start[0][1]['objective_difference']:.1f} apart in objective.",
    ])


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
    "r-lane-pass": lane_pass_block,
    "r-lane-fits": lane_fits_block,
    "r-lane-bar": lane_bar_block,
    "r-compiled-once": compiled_once_block,
    "r-stage4": stage4_block,
    "r-ode-fixtures": ode_fixtures_block,
    "r-stiff-first": stiff_first_block,
    "r-stiff-screen": stiff_screen_block,
    "r-precondition": precondition_block,
    "r-utilisation": utilisation_block,
    "r-lockstep": lockstep_block,
    "r-tape": tape_block,
    "r-rule": rule_block,
    "r-device-boundary": device_boundary_block,
    "r-thirteen": thirteen_block,
    "r-since": since_block,
    "r-ode-limits": ode_limits_block,
    "r-sweep": sweep_block,
    "r-relaxed-fixed": relaxed_fixed_bullets_block,
    "r-relaxed-cost": relaxed_cost_block,
    "r-relaxed-fits": relaxed_fits_bullets_block,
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
