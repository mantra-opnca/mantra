#!/usr/bin/env python3
"""Issue #231 decision study: the group-family fitters under either plateau rule.

The group, group+occasion and group-chain fitters stop on a *relative* objective plateau with no
step gate; RTR, the intrinsic comparator and the occasion fitter stop on an *absolute* one with a
tiny-step gate (the occasion fitter moved under issue #246). This script measures what the group
family would do under the other rule, without changing any production code: it checks out the
commit where the three fitters first share one trust-region controller into a worktree under
target/, applies `validation/optimizer_consolidation/plateau_rule_study.patch` (an environment
switch for the rule plus a one-line log per fit), and runs every test and evidence suite that
reaches a group fitter under both rules.

Fits are paired across the two runs by their initial objective (bit pattern) and dimension, which
do not depend on the rule. Writes `validation/optimizer_consolidation/reports/plateau_rule_study.json`,
the figure beside it, and the table in the README. On demand (`just plateau-rule-study`).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

STUDY_COMMIT = "e2c40cbb"
RULES = ("relative", "absolute")

TEST = ["--", "--include-ignored", "--test-threads=1"]
SUITES = {
    "tests/group_fit": ["test", "-p", "mantra-fit", "--test", "group_fit"] + TEST,
    "tests/group_hub_recovery": ["test", "-p", "mantra-fit", "--test", "group_hub_recovery"] + TEST,
    "tests/group_occasion_fit": ["test", "-p", "mantra-fit", "--test", "group_occasion_fit"] + TEST,
    "tests/group_occasion_recovery":
        ["test", "-p", "mantra-fit", "--test", "group_occasion_recovery"] + TEST,
    "tests/group_chain_fit": ["test", "-p", "mantra-fit", "--test", "group_chain_fit"] + TEST,
    "tests/group_chain_uncertainty":
        ["test", "-p", "mantra-fit", "--test", "group_chain_uncertainty"] + TEST,
    "cli/fit_group_occasion_cli":
        ["test", "-p", "mantra-cli", "--test", "fit_group_occasion_cli"] + TEST,
    "evidence/fit_characterization (group cases)":
        ["run", "-p", "mantra-fit", "--example", "fit_characterization", "--",
         "--out", "{tmp}/characterization", "--filter", "group"],
    "evidence/group_hub_mbma_recovery (smoke)":
        ["run", "-p", "mantra-fit", "--example", "group_hub_mbma_recovery_evidence", "--",
         "--mode", "smoke"],
    "evidence/group_occasion_recovery (smoke)":
        ["run", "-p", "mantra-fit", "--example", "group_occasion_recovery_evidence", "--",
         "--mode", "smoke"],
    "evidence/group_uncertainty_monte_carlo":
        ["run", "-p", "mantra-fit", "--example", "group_uncertainty_monte_carlo"],
}


def sh(cmd, cwd, env=None, check=True):
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if check and result.returncode:
        sys.exit(f"command failed in {cwd}: {' '.join(map(str, cmd))}\n{result.stderr[-3000:]}")
    return result


def read_log(path):
    """One row per fit: the controller's closing line (see the patch)."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        key, dim, converged, stop, iterations, accepted, objective, grad_norm, point = line.split("\t")
        rows.append({
            "key": f"{key}/{dim}",
            "converged": converged == "true",
            "stop": stop,
            "iterations": int(iterations),
            "accepted": int(accepted),
            "objective": float(objective),
            "gradient_norm": float(grad_norm),
            "point": [float(v) for v in point.split(",")] if point else [],
        })
    return rows


def pair(relative, absolute):
    """Pairs fits by (initial objective bits, dimension), in order of occurrence."""
    queues = defaultdict(list)
    for row in absolute:
        queues[row["key"]].append(row)
    pairs, unpaired = [], 0
    for row in relative:
        if queues[row["key"]]:
            pairs.append((row, queues[row["key"]].pop(0)))
        else:
            unpaired += 1
    unpaired += sum(len(q) for q in queues.values())
    return pairs, unpaired


def summarize(pairs):
    def side(index):
        rows = [p[index] for p in pairs]
        stops = defaultdict(int)
        for row in rows:
            stops[row["stop"]] += 1
        norms = [row["gradient_norm"] for row in rows]
        return {
            "converged": sum(row["converged"] for row in rows),
            "stopped_by": dict(sorted(stops.items())),
            "iterations": sum(row["iterations"] for row in rows),
            "median_gradient_norm_at_stop": statistics.median(norms) if norms else None,
            "max_gradient_norm_at_stop": max(norms) if norms else None,
        }

    differing = [(r, a) for r, a in pairs if r["point"] != a["point"]]
    objective_shift = [a["objective"] - r["objective"] for r, a in differing]
    point_shift = [max((abs(x - y) for x, y in zip(r["point"], a["point"])), default=0.0)
                   for r, a in differing]
    return {
        "fits": len(pairs),
        "relative": side(0),
        "absolute": side(1),
        "fits_ending_at_a_different_point": len(differing),
        # absolute minus relative: negative means the absolute rule ended lower.
        "min_objective_shift": min(objective_shift, default=0.0),
        "max_objective_shift": max(objective_shift, default=0.0),
        "max_coordinate_shift": max(point_shift, default=0.0),
    }


def cell(text):
    return str(text).replace("|", "\\|")


def fmt(value):
    if value is None:
        return "–"
    if value == 0:
        return "0"
    return f"{value:.2e}" if (abs(value) < 1e-3 or abs(value) >= 1e4) else f"{value:.4g}"


def stops(side):
    names = {"gradient": "gradient tolerance", "plateau": "plateau rule", "budget": "iteration budget",
             "collapsed": "radius collapse"}
    return ", ".join(f"{count} on the {names[stop]}" for stop, count in side["stopped_by"].items())


BEGIN, END = "<!-- plateau-study:begin -->", "<!-- plateau-study:end -->"


def write_readme(root, report):
    lines = [
        BEGIN,
        f"Measured at `{report['study_commit']}` (the three group fitters on the shared controller, "
        "behavior unchanged) with the study patch applied. *Relative* is what ships today.",
        "",
        "| Suite | Outcome (relative) | Outcome (absolute) | Fits | Converged (rel / abs) | "
        "Iterations (rel / abs) | Fits ending elsewhere | Objective shift, abs − rel (min … max) | "
        "Largest coordinate shift | Largest gradient norm at stop (rel / abs) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, suite in report["suites"].items():
        s = suite["summary"]
        lines.append(
            f"| `{cell(name)}` | {cell(suite['relative']['outcome'])} | "
            f"{cell(suite['absolute']['outcome'])} | {s['fits']} | "
            f"{s['relative']['converged']} / {s['absolute']['converged']} | "
            f"{s['relative']['iterations']} / {s['absolute']['iterations']} | "
            f"{s['fits_ending_at_a_different_point']} | "
            f"{fmt(s['min_objective_shift'])} … {fmt(s['max_objective_shift'])} | "
            f"{fmt(s['max_coordinate_shift'])} | "
            f"{fmt(s['relative']['max_gradient_norm_at_stop'])} / "
            f"{fmt(s['absolute']['max_gradient_norm_at_stop'])} |")
    total = report["total"]
    lines += [
        "",
        f"Across all suites: {total['fits']} fits; "
        f"{total['relative']['converged']} report convergence under the relative rule, "
        f"{total['absolute']['converged']} under the absolute rule; "
        f"{total['fits_ending_at_a_different_point']} end at a different point. "
        f"How each rule stopped: relative — {stops(total['relative'])}; "
        f"absolute — {stops(total['absolute'])}.",
        "",
        "![Group-family fits under either plateau rule](reports/plateau_rule_study.png)",
        END,
    ]
    readme = root / "validation/optimizer_consolidation/README.md"
    text = readme.read_text()
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        readme.write_bytes((head + "\n".join(lines) + rest.split(END, 1)[1]).encode())


def plot(root, report):
    sys.path.insert(0, str(root / "validation/scripts"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style
    dashboard_style.use()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    colors = dashboard_style.SERIES
    for index, (name, suite) in enumerate(report["suites"].items()):
        color = colors[index % len(colors)]
        marker = "osD^v"[(index // len(colors)) % 5]
        pairs = suite["pairs"]
        if not pairs:
            continue
        label = name.split("/", 1)[1]
        axes[0].scatter([p["relative"]["iterations"] for p in pairs],
                        [p["absolute"]["iterations"] for p in pairs],
                        s=26, color=color, marker=marker, alpha=0.8, label=label)
        axes[1].scatter([max(p["relative"]["gradient_norm"], 1e-12) for p in pairs],
                        [max(p["absolute"]["gradient_norm"], 1e-12) for p in pairs],
                        s=26, color=color, marker=marker, alpha=0.8)
        shifts = [abs(p["absolute"]["objective"] - p["relative"]["objective"]) for p in pairs]
        axes[2].scatter([max(p["relative"]["gradient_norm"], 1e-12) for p in pairs],
                        [max(s, 1e-16) for s in shifts],
                        s=26, color=color, marker=marker, alpha=0.8)
    for ax in axes[:2]:
        low, high = ax.get_xlim()[0], max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], color=dashboard_style.TEXT_MUTED, lw=0.8, ls="--")
        ax.grid(True)
    axes[0].set(title="Iterations run", xlabel="relative rule (shipped)", ylabel="absolute rule")
    axes[1].set(title="Gradient norm at stop", xlabel="relative rule (shipped)",
                ylabel="absolute rule", xscale="log", yscale="log")
    axes[2].set(title="Objective difference between the rules",
                xlabel="gradient norm at stop, relative rule", ylabel="|objective shift| (floor 1e-16)",
                xscale="log", yscale="log")
    axes[2].grid(True)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Group-family fits: relative plateau rule versus absolute rule with step gate")
    fig.tight_layout()
    fig.savefig(root / "validation/optimizer_consolidation/reports/plateau_rule_study.png", dpi=140)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--only", default=None, help="substring of the suite names to run")
    parser.add_argument("--replot", action="store_true", help="redraw from the committed report")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    report_path = root / "validation/optimizer_consolidation/reports/plateau_rule_study.json"

    if args.replot:
        report = json.loads(report_path.read_text())
        plot(root, report)
        write_readme(root, report)
        return

    commit = sh(["git", "rev-parse", "--verify", f"{STUDY_COMMIT}^{{commit}}"], root).stdout.strip()
    worktree = root / "target/plateau-study"
    if not worktree.exists():
        sh(["git", "worktree", "add", "-q", "--detach", str(worktree), commit], root)
    sh(["git", "checkout", "-q", "--detach", commit], worktree)
    sh(["git", "checkout", "-q", "--", "."], worktree)
    sh(["git", "apply", str(root / "validation/optimizer_consolidation/plateau_rule_study.patch")],
       worktree)

    base_env = dict(os.environ, CARGO_TARGET_DIR=str(root / "target/plateau-study-target"))
    print("building the patched study tree ...", flush=True)
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-fit", "-p", "mantra-cli", "--tests",
        "--examples", "--bins"], worktree, base_env)

    report = {"issue": 231, "study_commit": commit, "suites": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, arguments in SUITES.items():
            if args.only and args.only not in name:
                continue
            suite = {}
            logs = {}
            for rule in RULES:
                log = tmp / f"{re.sub(r'[^a-z_]', '_', name)}.{rule}.log"
                env = dict(base_env, MANTRA_STUDY_PLATEAU_RULE=rule, MANTRA_STUDY_FIT_LOG=str(log))
                cmd = ["cargo", arguments[0], "--release"] + [
                    a.replace("{tmp}", str(tmp / rule)) for a in arguments[1:]]
                started = time.time()
                result = sh(cmd, worktree, env, check=False)
                failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", result.stdout, re.M)))
                counts = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed", result.stdout)
                if counts:
                    passed = sum(int(p) for p, _ in counts)
                    outcome = f"{passed} passed, {sum(int(f) for _, f in counts)} failed"
                    if failed:
                        outcome += " (" + ", ".join(failed) + ")"
                else:
                    outcome = "ran" if result.returncode == 0 else f"exit {result.returncode}"
                suite[rule] = {"outcome": outcome, "returncode": result.returncode,
                               "seconds": round(time.time() - started, 1)}
                logs[rule] = read_log(log)
                print(f"  {name} [{rule}]: {outcome}, {len(logs[rule])} fits, "
                      f"{suite[rule]['seconds']} s", flush=True)
            pairs, unpaired = pair(logs["relative"], logs["absolute"])
            suite["unpaired_fits"] = unpaired
            suite["summary"] = summarize(pairs)
            suite["pairs"] = [
                {"relative": {k: v for k, v in r.items() if k != "key"},
                 "absolute": {k: v for k, v in a.items() if k != "key"}}
                for r, a in pairs]
            report["suites"][name] = suite

    everything = [(p["relative"], p["absolute"]) for s in report["suites"].values() for p in s["pairs"]]
    report["total"] = summarize(everything)
    if args.only:
        print(json.dumps({n: s["summary"] for n, s in report["suites"].items()}, indent=1))
        return
    report_path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    plot(root, report)
    write_readme(root, report)
    print(json.dumps(report["total"], indent=1))


if __name__ == "__main__":
    main()
