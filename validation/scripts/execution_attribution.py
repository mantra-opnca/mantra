#!/usr/bin/env python3
"""Issue #17: where single-thread time goes, by wall-clock sampling of the working thread.

Each workload of the `execution_baseline` example (`--workload NAME`) is run in a loop in its own
process while macOS `sample(1)` suspends that process every millisecond and records every
thread's stack. A sample is attributed by its stack, and only samples of threads that were
working are counted: a thread parked in a wait is reported separately and never enters a share.

Why not an in-process profiler. The first version of this evidence used a SIGPROF sampler inside
the process. Its shares were not shares of time: the signal lands on whichever thread the kernel
picks, so the caller's thread waiting on its one worker was sampled as work, and allocator frames
were counted far above their cost (removing one allocation site moved its sampled share from 42%
to 16% of a fit while the fit's wall time moved 2%). A share reported here is still a sample
count, so a finding that matters is confirmed by timing the code with the work removed.

Usage: execution_attribution.py ROOT [REPORT_NAME]
Writes ROOT/validation/execution/reports/REPORT_NAME (default execution_attribution.json).
"""

import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

SECONDS = 6  # sampled per workload, at one sample per millisecond

# A thread whose innermost frame is one of these was parked, not working.
WAITING = ("__psynch_cvwait", "__ulock_wait", "__semwait_signal", "semaphore_wait_trap",
           "mach_msg2_trap", "mach_msg_trap", "kevent", "__workq_kernreturn", "__select",
           "__psynch_mutexwait", "read", "__read_nocancel")

# A structural frame anywhere in the stack claims the sample: that work is repeated per call and
# is what a prepared population or a shared plan removes, whatever it was doing inside.
STRUCTURAL = [
    ("model compilation", ["compile_desugared"]),
    ("plan binding", ["bind_subject_covariates", "bind_mixture_class", "with_covariates",
                      "with_categorical_covariates", "with_mixture_class"]),
    ("event lowering and scheduling", ["lower_doses", "nominal_events_for_execution",
                                       "events_for_execution", "lowered_events",
                                       "absorption_history_events", "EventScheduler",
                                       "lower_for_execution"]),
    ("record placeholders", ["subject_only_record_contributions"]),
]
# Otherwise the innermost frame that names a category decides. Symbols are Rust-mangled, so a
# pattern is an identifier as it appears inside the mangled name.
LEAF = [
    ("allocation and copying", ["RawVec", "drop_glue", "drop_in_place", "5clone5Clone5clone",
                                "rdl_alloc", "rdl_dealloc", "rdl_realloc", "rust_alloc",
                                "5alloc5alloc", "from_elem", "to_vec"]),
    ("ordered maps and identifiers", ["5btree", "BTreeMap", "SemanticId"]),
    ("jet index arithmetic", ["6tensor8binomial", "colex_rank", "7Grading", "multiset_len",
                              "retained_indices"]),
    ("jet arithmetic", ["HigherOrderDual", "higher_order_dual", "SecondOrderDual", "ForwardValue",
                        "fixed_jet", "leibniz", "Tensor3", "Tensor4", "6tensor", "FlatSquare",
                        "DualNumber"]),
    ("structural kernel", ["propagate_to", "simulate_subject", "one_minus_exp", "mammillary",
                           "kernel"]),
    ("likelihood", ["observation_nll", "likelihood", "record_nll", "residual"]),
    ("expression evaluation", ["evaluate_expression", "individual_values", "seed_value"]),
    ("mode search and linear algebra", ["cholesky", "eta_search", "line_search", "logdet",
                                        "solve_", "eta_prior"]),
    ("closure assembly", ["population_conditional_nll_closure", "implicit_function_theorem",
                          "laplace"]),
]
SCHEDULING = ["rayon", "crossbeam", "pthread", "thread_start", "sched_yield", "swtch_pri"]

# Which part of a fit a sample was in: the first rule any frame of the stack satisfies. A pattern
# must name the phase's own code and nothing above it: the default optimizer's entry point is
# `fit_rtr_with_hessian_action`, and a pattern that matched it once labelled every sample of a
# fit as a Hessian-vector product (`test_execution_attribution.py`).
PHASES = [
    ("model compilation", ["compile_desugared"]),
    ("metric: expected information", ["expected_information", "metric_blocks", "expected_block"]),
    ("Hessian-vector products", ["laplace_hessian_vector", "LaplaceHessianVector",
                                 "hessian_vector_jet"]),
    ("Laplace closure: gradient and Hessian", ["implicit_function_theorem_closure",
                                               "laplace_closure", "_laplace_nll_closure"]),
    ("objective evaluation and mode search", ["evaluate_population", "evaluate_subject",
                                              "joint_mode_search"]),
    ("fit driver", ["10mantra_fit"]),
]

# `<tree drawing><count> <symbol>  (in <binary>) + <offsets>  [<addresses>]`; a thread's own line
# has no binary.
LINE = re.compile(r"^(?P<prefix>[ +!:|]*)(?P<count>\d+) (?P<symbol>.+?)(?:  \(in (?P<binary>[^)]*)\).*)?$")


def classify(stack):
    """`stack` is innermost first, each frame `(symbol, binary)`."""
    for category, patterns in STRUCTURAL:
        if any(pattern in symbol for symbol, _ in stack for pattern in patterns):
            return category
    for symbol, binary in stack:
        if binary.startswith("libsystem_malloc"):
            return "allocation and copying"
        if binary.startswith("libsystem_platform") and any(
                name in symbol for name in ("memmove", "memcpy", "bzero", "memset")):
            return "allocation and copying"
        if binary.startswith("libsystem_m."):
            return "elementary functions"
        for category, patterns in LEAF:
            if any(pattern in symbol for pattern in patterns):
                return category
        # Once a MANTRA frame is reached the sample was MANTRA work no category above names.
        if "mantra_" in symbol:
            return "other"
        if any(pattern in symbol for pattern in SCHEDULING):
            return "thread pool"
    return "other"


def phase(stack):
    for name, patterns in PHASES:
        if any(pattern in symbol for symbol, _ in stack for pattern in patterns):
            return name
    return "outside the fit"


def self_samples(text):
    """Yields `(stack, samples)` for every frame at which samples ended, innermost first."""
    graph = text.split("Call graph:", 1)[1].split("Total number in stack", 1)[0]
    frames = []  # (depth, count, symbol, binary, samples of children)
    out = []

    def close(depth):
        while frames and frames[-1][0] >= depth:
            _, count, _, _, children = frames[-1]
            own = count - children
            if own > 0:
                out.append(([(f[2], f[3]) for f in reversed(frames)], own))
            frames.pop()

    for line in graph.splitlines():
        match = LINE.match(line)
        if not match:
            continue
        depth = len(match["prefix"])
        close(depth)
        count = int(match["count"])
        if frames:
            parent = frames[-1]
            frames[-1] = (parent[0], parent[1], parent[2], parent[3], parent[4] + count)
        frames.append((depth, count, match["symbol"].strip(), match["binary"] or "", 0))
    close(0)
    return out


def attribute(example, name, tmp):
    process = subprocess.Popen(
        [str(example), "--workload", name, "--seconds", str(SECONDS + 3)],
        stdout=subprocess.PIPE, text=True)
    if process.stdout.readline().strip() != "ready":
        sys.exit(f"{name}: the workload did not start")
    out = tmp / "sample.txt"
    subprocess.run(["sample", str(process.pid), str(SECONDS), "1", "-file", str(out)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    summary = json.loads(process.stdout.read().strip().splitlines()[-1])
    if process.wait() != 0:
        sys.exit(f"{name}: the workload failed")

    categories, phases, waiting = Counter(), Counter(), 0
    leaves = {}
    for stack, samples in self_samples(out.read_text()):
        innermost = stack[0][0]
        if any(innermost.startswith(wait) or innermost.lstrip("_") == wait.lstrip("_")
               for wait in WAITING):
            waiting += samples
            continue
        category = classify(stack)
        categories[category] += samples
        phases[phase(stack)] += samples
        leaves.setdefault(category, Counter())[innermost] += samples
    total = sum(categories.values())
    if total < 1000:
        sys.exit(f"{name}: only {total} working samples")
    print(f"  {name}: {total} working samples, {waiting} waiting, "
          f"{summary['sampled_repetitions']} sampled runs", flush=True)
    share = lambda samples: samples / total
    return {
        "workload": name,
        "timed_repetitions": summary["timed_repetitions"],
        "mean_run_time_s": summary["mean_time_s"],
        "sampled_repetitions": summary["sampled_repetitions"],
        "samples": total,
        "waiting_samples": waiting,
        "categories": [
            {"category": category, "samples": samples, "share": share(samples),
             "top_innermost_frames": [{"frame": frame, "samples": count}
                                      for frame, count in leaves[category].most_common(6)]}
            for category, samples in categories.most_common()],
        "phases": [{"phase": name, "samples": samples, "share": share(samples)}
                   for name, samples in phases.most_common()],
    }


def main():
    root = Path(sys.argv[1]).resolve()
    report_name = sys.argv[2] if len(sys.argv) > 2 else "execution_attribution.json"
    print("building ...", flush=True)
    subprocess.run(["cargo", "build", "-q", "--profile", "profiling", "-p", "mantra-fit",
                    "--example", "execution_baseline"], cwd=root, check=True)
    example = root / "target/profiling/examples/execution_baseline"
    names = subprocess.run([str(example), "--list-workloads"], cwd=root, check=True,
                           capture_output=True, text=True).stdout.split("\n")
    names = [name for name in names if name]
    print("sampling ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        workloads = [attribute(example, name, Path(tmp)) for name in names]
    report = {
        "issue": 17,
        "description": "Where single-thread time goes: each workload looped in its own process "
                       "under macOS sample(1), one sample per millisecond of every thread, "
                       f"{SECONDS} s per workload. Waiting threads are counted apart and enter no "
                       "share. The mean run time is taken over about two seconds of runs before "
                       "the sampler attaches. Sampling varies run to run and a share is a sample "
                       "count, not a timing: a finding is confirmed by timing the code with the "
                       "work removed.",
        "rule": "A structural frame (model compilation, plan binding, event lowering and "
                "scheduling, record placeholders) anywhere in the stack claims the sample; "
                "otherwise the innermost frame naming a category decides, a system allocator or "
                "memory-copy frame is allocation and copying, a MANTRA frame naming none is "
                "`other`. A fit's phase is the first phase rule any frame satisfies.",
        "workloads": workloads,
    }
    out = root / "validation/execution/reports" / report_name
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
