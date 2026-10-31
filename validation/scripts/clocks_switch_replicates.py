#!/usr/bin/env python3
"""Replicated recovery of a switch instant that moves with the parameters (issue #303, Stage 7).

`clocks_switch_recovery.py` fits one simulated population. This repeats that design on independent
populations, so the page can say how often each Wald interval covers the truth, not just whether one
fit lands near it. Each replicate simulates 40 subjects with NumPy from a closed form (no MANTRA
code), with seed `SEED_BASE + replicate`, and fits them with `mantra fit` (the default optimizer) from
the perturbed start of the single-population study. There are two arms:

- `kink`: the kink `dA/dt = (R / TLAG) relu(t - T) - k A` fitted on its own data (well specified);
- `smoothed_jump`: data simulated from the jump `dA/dt = H(t - T) R exp(c t) - k A`, fitted with the
  same jump under the declared `smoothing: {width: 0.5 h}` (a declared approximation).

Every replicate stays in the denominators. A fit that fails, does not converge or has no qualified
uncertainty report counts as not covering, and is named in the report with its reason.

    clocks_switch_replicates.py [ROOT] --mode smoke|full [--jobs N]

The smoke tier (1 replicate per arm, every commit) writes `reports/switch_replicates_smoke.json`.
The full tier (100 replicates per arm, on demand, `just clocks-replicates`) writes the stamped
`reports/switch_replicates.json`. Per-replicate data and fits go under `target/` and are not kept.
`render_clocks_replicates.py` renders the page and asserts what it states.
"""

import argparse
import concurrent.futures
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clocks_switch_recovery as single  # noqa: E402
import evidence_provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402

LAYER = Path("validation/clocks/replicates")
REPLICATES = {"smoke": 1, "full": 100}
SEED_BASE = 303_000
# A Wald interval at 95%: `|estimate - truth| <= Z95 * SE` covers.
Z95 = 1.959963984540054
ARMS = {
    "kink": {"amount": single.kink_amount, "skip": ("C",)},
    "smoothed_jump": {"amount": single.jump_amount, "skip": ()},
}


def run_replicate(root, work, arm, replicate, start):
    seed = SEED_BASE + replicate
    events = work / f"{arm}_{replicate:03d}.events.json"
    output = work / f"{arm}_{replicate:03d}.fit.json"
    single.write_json(events, single.simulate(ARMS[arm]["amount"], seed))
    if output.exists():
        output.unlink()
    code, message = single.fit(root, start, output, events, check=False,
                               extra=("--threads", "1"))
    entry = {"arm": arm, "replicate": replicate, "seed": seed, "exit_code": code}
    if code != 0 or not output.exists():
        entry["failure"] = message.splitlines()[-1] if message else f"exit code {code}"
        return entry
    result = json.loads(output.read_text())
    entry["converged"] = bool(result["converged"])
    entry["objective"] = result["objective"]
    uncertainty = result.get("uncertainty") or {}
    entry["qualified"] = bool(uncertainty.get("qualification", {}).get("qualified"))
    try:
        entry["rows"] = [{key: row[key] for key in ("parameter", "estimate", "standard_error", "z")}
                         for row in single.recovered(result, skip=ARMS[arm]["skip"])]
    except (KeyError, TypeError) as error:
        entry["failure"] = f"no uncertainty summary ({error})"
    return entry


def usable(entry):
    return ("failure" not in entry and entry.get("converged") and entry.get("qualified")
            and all(row["standard_error"] is not None for row in entry["rows"]))


def summarize_arm(arm, entries):
    good = [e for e in entries if usable(e)]
    parameters = []
    names = [name for name in single.TRUTH if name not in ARMS[arm]["skip"]]
    for name in names:
        truth = single.TRUTH[name]
        rows = [next(r for r in e["rows"] if r["parameter"] == name) for e in good]
        estimates = [r["estimate"] for r in rows]
        zs = [r["z"] for r in rows]
        covered = sum(1 for z in zs if abs(z) <= Z95)
        n = len(entries)
        mean = sum(estimates) / len(estimates) if estimates else None
        parameters.append({
            "parameter": name,
            "truth": truth,
            "mean_estimate": mean,
            "relative_bias": None if mean is None else (mean - truth) / truth,
            "relative_rmse": None if not estimates else
            math.sqrt(sum((x - truth) ** 2 for x in estimates) / len(estimates)) / abs(truth),
            "covered": covered,
            "coverage": covered / n,
            "coverage_mc_se": math.sqrt(max(covered / n * (1 - covered / n), 1e-12) / n),
            "mean_z": None if not zs else sum(zs) / len(zs),
            "sd_z": None if len(zs) < 2 else
            math.sqrt(sum((z - sum(zs) / len(zs)) ** 2 for z in zs) / (len(zs) - 1)),
        })
    return {
        "arm": arm,
        "replicates": len(entries),
        "fitted": sum(1 for e in entries if e["exit_code"] == 0),
        "converged": sum(1 for e in entries if e.get("converged")),
        "usable": len(good),
        "not_usable": [{"replicate": e["replicate"], "seed": e["seed"],
                        "reason": e.get("failure") or
                        ("not converged" if not e.get("converged") else "uncertainty not qualified")}
                       for e in entries if not usable(e)],
        "parameters": parameters,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    count = REPLICATES[args.mode]
    jobs = args.jobs or (2 if args.mode == "smoke" else max(1, min(8, (os.cpu_count() or 2) - 2)))
    work = root / "target" / "clocks-replicates" / args.mode
    work.mkdir(parents=True, exist_ok=True)
    kink_start, _ = single.starting_models(root)
    _, _, smoothed_start = single.jump_models(root)
    starts = {"kink": work / "kink_start.model.json",
              "smoothed_jump": work / "smoothed_jump_start.model.json"}
    single.write_json(starts["kink"], kink_start)
    single.write_json(starts["smoothed_jump"], smoothed_start)
    tasks = [(arm, r) for r in range(count) for arm in ARMS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        entries = list(pool.map(
            lambda task: run_replicate(root, work, task[0], task[1], starts[task[0]]), tasks))
    report = {
        "issue": 303,
        "mode": args.mode,
        "design": {"subjects": single.SUBJECTS, "times": single.TIMES, "truth": single.TRUTH,
                   "start": single.START_VALUES, "seed_base": SEED_BASE, "replicates": count,
                   "smoothing_width": single.SMOOTHING_WIDTH, "z95": Z95},
        "arms": [summarize_arm(arm, [e for e in entries if e["arm"] == arm]) for arm in ARMS],
        "replicates": entries,
    }
    if args.mode == "full":
        evidence_provenance.stamp(report, root)
    path = root / report_path(root / LAYER / "reports", "switch_replicates", args.mode)
    single.write_json(path, report)
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
