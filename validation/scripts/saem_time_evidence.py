#!/usr/bin/env python3
"""Issue #462: where `StochasticApproximationEm`'s time goes on a neural ODE with a random effect on
every weight, before and after its cost work, beside nlmixr2's SAEM.

Reads two of issue #448's splits (`validation/saem_time/splits`, the Theoph data under the source's
network; not under a `fixtures/` folder, every model of which the kernel-program tests sweep) and
runs, one fit at a time: both schedules three times with each tool, a short schedule at 1, 3, 4 and
8 threads, a sampled one-thread profile (macOS `sample`), and the residual SDs' path at three
seeds. Every MANTRA fit is held to the earlier binary's bytes.

    python3 validation/scripts/saem_time_evidence.py --before BINARY [--mode smoke|full]

`--before` is a release `mantra` built at 1f82b4f07, the revision before the work. The smoke tier
runs short schedules once and writes only smoke-marked files.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402

STUDY = ROOT / "validation/saem_time"
BEFORE_REVISION = "1f82b4f07"
THREADS = 4
# A limit against a hang: the longest fit takes a few minutes, and one past it ends the study by name.
FIT_LIMIT_SECONDS = 1200
PLAN = {
    "full": {"schedules": [(120, 60), (300, 200)], "repeats": 3, "thread_schedule": (40, 20),
             "threads": [1, 3, 4, 8], "profile": (120, 60), "sample_seconds": 10,
             "residual_schedules": [(120, 60), (300, 200)], "seeds": [1, 2, 3]},
    "smoke": {"schedules": [(4, 2)], "repeats": 1, "thread_schedule": (4, 2), "threads": [1, 4],
              "profile": (40, 20), "sample_seconds": 3, "residual_schedules": [(4, 2)], "seeds": [1]},
}


def saem_request(schedule, seed):
    """#448's settings: nlmixr2's chains, proposals, steps and annealing."""
    burn_in, averaging = schedule
    return {"seed": seed, "chains": 3, "sweeps_per_iteration": 1, "prior_independence_proposals": 2,
            "random_walk_proposals": 2, "coordinate_walk_passes": 2, "acceptance_target": 0.4,
            "adaptation_iterations": burn_in, "burn_in_iterations": burn_in,
            "accumulation_iterations": averaging, "step_exponent": 1.0,
            "retained_iterations": averaging, "conditional_maximization_steps": 3,
            "stationarity_test": False, "stationarity_tolerance": 0.01, "marginal_evaluation": False,
            "annealing": {"iterations": round(0.75 * burn_in), "factor": 0.95}}


def mantra_command(binary, split, schedule, seed, threads, folder):
    request, output = Path(folder) / "saem.json", Path(folder) / "fit.json"
    request.write_bytes(json.dumps(saem_request(schedule, seed)).encode())
    output.unlink(missing_ok=True)
    return output, [
        str(binary), "fit", str(STUDY / f"splits/split_{split:02d}.model.json"),
        str(STUDY / f"splits/split_{split:02d}.events.json"), "--generic-ode-solver-value-only",
        "tsit45_jet", "--generic-ode-rtol", "1e-6", "--optimizer", "saem", "--population-objective",
        "stochastic-approximation-em", "--saem-request", str(request), "--threads", str(threads),
        "--no-uncertainty", "--output", str(output)]


def without_runtime(value):
    """A result without what records how it was run."""
    if isinstance(value, dict):
        return {k: without_runtime(v) for k, v in value.items()
                if k not in ("execution", "lanes", "wall_seconds", "total_wall_seconds")}
    return [without_runtime(v) for v in value] if isinstance(value, list) else value


def read_fit(output):
    document = json.loads(output.read_text())
    digest = hashlib.sha256(json.dumps(without_runtime(document), sort_keys=True).encode())
    iterations = document.get("payload", {}).get("result", document)["iterations"]
    parameters = json.loads(json.dumps(document))
    parameters = parameters.get("payload", {}).get("result", parameters)["model"]
    parameters = parameters.get("scientific_model", parameters)["parameters"]
    residual = [k for k, p in enumerate(q for q in parameters if q.get("role") != "covariate_mean")
                if p.get("role") == "residual"]
    path = [[math.exp(i["coordinates"][k]) for k in residual] for i in iterations]
    return digest.hexdigest(), [parameters[k]["id"] for k in residual], path


def run_mantra(binary, split, schedule, seed, threads):
    with tempfile.TemporaryDirectory() as folder:
        output, command = mantra_command(binary, split, schedule, seed, threads, folder)
        before = os.times()
        start = time.monotonic()
        subprocess.run(command, check=True, capture_output=True, timeout=FIT_LIMIT_SECONDS)
        seconds, after = time.monotonic() - start, os.times()
        digest, names, path = read_fit(output)
    return {"seconds": seconds, "digest": digest, "residual_names": names, "residual_path": path,
            "processor_seconds": after.children_user - before.children_user
            + after.children_system - before.children_system}


def run_nlmixr2(split, schedule, seed, threads):
    request = json.loads((STUDY / f"splits/split_{split:02d}.nlmixr2.json").read_text())
    request |= {"nBurn": schedule[0], "nEm": schedule[1], "seed": seed, "cores": threads}
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "request.json", Path(folder) / "result.json"
        source.write_bytes(json.dumps(request).encode())
        subprocess.run(["Rscript", str(ROOT / "validation/scripts/neural_published_nlmixr2.R"),
                        str(source), str(target)], check=True, capture_output=True, cwd=folder,
                       timeout=FIT_LIMIT_SECONDS)
        result = json.loads(target.read_text())
    if result["status"] != "completed_schedule":
        raise SystemExit(f"nlmixr2 failed: {result.get('reason')}")
    return {"seconds": result["seconds"], "versions": result["versions"],
            "residual": [result["estimates"]["add_sd"], result["estimates"]["prop_sd"]]}


# The first of these with a name in a sampled stack is its phase; only stacks under the fit count.
PHASES = [("evaluating the network's right-hand side", ("tape_program", "TapeProgram")),
          ("gathering the network's weights", ("resolve_from",)),
          ("placing the switch times", ("switch_jumps",)),
          ("recompiling the model", ("recompile_carrying", "with_free_residual_log_coordinates",
                                     "with_free_fixed_coordinates", "with_free_omega_factor",
                                     "with_fixed_values")),
          ("the rest of the sampler's solves", ("conditional_sampler",))]
OTHER = "the rest of the M-step and driver"


def phases(text):
    """Self samples of the fit's worker thread, by phase: the frames under the fit's own function."""
    counts, stack = collections.Counter(), []
    body = text.split("Total number in stack")[0].splitlines()
    rows = []
    for line in body:
        found = re.match(r"^([ +!:|]*)(\d+) (.+?)  \(in", line)
        if found:
            rows.append((len(found[1]), int(found[2]), found[3]))
    for at, (depth, count, name) in enumerate(rows):
        while stack and stack[-1][0] >= depth:
            stack.pop()
        stack.append((depth, name))
        below = 0
        for later_depth, later_count, _ in rows[at + 1:]:
            if later_depth <= depth:
                break
            if later_depth == min(d for d, _, _ in rows[at + 1:at + 2]):
                below += later_count
        names = [n for _, n in stack]
        if not any("4saem" in n for n in names) or "wait" in name:
            continue
        phase = next((p for p, keys in PHASES if any(k in n for n in names for k in keys)), OTHER)
        counts[phase] += max(count - below, 0)
    total = sum(counts.values())
    if not total:
        raise SystemExit("the profile holds no sample of the fit")
    return {p: counts[p] / total for p in [*(p for p, _ in PHASES), OTHER]} | {"samples": total}


def profile(binary, schedule, seconds):
    with tempfile.TemporaryDirectory() as folder:
        _, command = mantra_command(binary, 0, schedule, 1, 1, folder)
        target = Path(folder) / "stacks.txt"
        running = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(3)
            subprocess.run(["sample", str(running.pid), str(seconds), "-file", str(target)],
                           check=True, capture_output=True)
        finally:
            running.kill()
            running.wait()
        return phases(target.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, default=ROOT / "target/release/mantra")
    args = parser.parse_args()
    plan = PLAN[args.mode]
    binaries = {"before": args.before, "after": args.after}
    report = {"schema": "mantra.saem-time-evidence/v1", "issue": 462, "mode": args.mode,
              **provenance(ROOT), "before_revision": BEFORE_REVISION, "processors": os.cpu_count(),
              "threads": THREADS, "fits": [], "startup": [], "scaling": [], "profiles": {},
              "residual": []}
    digests = {}

    def mantra(name, split, schedule, seed, threads):
        found = run_mantra(binaries[name], split, schedule, seed, threads)
        key = (split, tuple(schedule), seed)
        if digests.setdefault(key, found["digest"]) != found["digest"]:
            raise SystemExit(f"{name} at {threads} threads moved a byte of {key}")
        return found

    arms = ("nlmixr2", "before", "after")
    for repeat in range(plan["repeats"]):
        report["startup"].append(run_nlmixr2(0, (1, 1), 1, THREADS)["seconds"])
        for schedule in plan["schedules"]:
            # A different tool goes first each time, so that a drift of the machine favours none.
            for arm in arms[repeat % 3:] + arms[:repeat % 3]:
                run = (run_nlmixr2(0, schedule, 1, THREADS) if arm == "nlmixr2"
                       else mantra(arm, 0, schedule, 1, THREADS))
                report["fits"].append({"tool": arm, "schedule": list(schedule), "repeat": repeat} | {
                    k: v for k, v in run.items() if k in ("seconds", "processor_seconds")})
                report.setdefault("versions", {}).update(run.get("versions", {}))
                print(repeat, schedule, arm, round(run["seconds"], 1), flush=True)
    for threads in plan["threads"]:
        for arm in arms:
            schedule = plan["thread_schedule"]
            run = (run_nlmixr2(0, schedule, 1, threads) if arm == "nlmixr2"
                   else mantra(arm, 0, schedule, 1, threads))
            report["scaling"].append({"tool": arm, "threads": threads, "schedule": list(schedule),
                                      "seconds": run["seconds"]})
            print("threads", threads, arm, round(run["seconds"], 1), flush=True)
    for name, binary in binaries.items():
        report["profiles"][name] = profile(binary, plan["profile"], plan["sample_seconds"])
    for split in (0, 17):
        for schedule in plan["residual_schedules"]:
            report["residual"].append({"tool": "nlmixr2", "split": split, "seed": 1,
                                       "schedule": list(schedule),
                                       "final": run_nlmixr2(split, schedule, 1, THREADS)["residual"]})
        schedule = plan["residual_schedules"][0]
        for seed in plan["seeds"]:
            run = mantra("after", split, schedule, seed, THREADS)
            report["residual"].append({"tool": "after", "split": split, "seed": seed,
                                       "schedule": list(schedule), "names": run["residual_names"],
                                       "end_of_burn_in": run["residual_path"][schedule[0] - 1],
                                       "final": run["residual_path"][-1],
                                       "path": run["residual_path"]})
    report["bytes_identical"] = {"fits": len(digests), "before_and_after": True,
                                 "threads": plan["threads"]}
    target = report_path(STUDY / "reports", "saem_time", args.mode)
    target.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
