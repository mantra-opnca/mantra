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


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def word(count):
    return NUMBER_WORDS.get(count, str(count))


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
