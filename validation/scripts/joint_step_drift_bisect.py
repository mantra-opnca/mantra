#!/usr/bin/env python3
"""Issue #279: which commits moved the joint-simultaneous-step study between two revisions.

`validation/joint_simultaneous_step/reports/drift_bisect.json` is the recorded result of this
script. It is history: `just validation` does not run it, and a later run answers a different
question (its newer end moves with the report it is given). The recorded run's newer end was the
report of 12 October 2026, kept since as `joint_simultaneous_step_spike_360e4956.json`; to
replay it from the build cache, pass that file as `--newer-report` with `--no-build`.

The study (`joint_simultaneous_step_spike`) was computed in September at `b264b1da` and again at
the revision the newer report is stamped with. Between them its arms stop elsewhere. This builds
and runs the study at commits in between, each commit's own example against its own fixtures in a
detached worktree with its own target directory (a worktree that shares the main target directory
serves stale artifacts), keeps every run, and narrows each named move to the pair of adjacent
commits it happens between.

A move is named by a key, a function of one run that takes few values (`KEYS`). The search visits
both ends, then repeatedly the midpoint of the widest gap between two visited commits that differ
in some key, taking the keys in turn, until every such pair is adjacent or the budget of visits is
spent. It therefore finds every boundary whose two sides differ. A key that leaves a value and
returns to it between two visited commits is not seen, and neither is a change in a quantity no
key reads; the report keeps every visited commit's arms so a reader can look.

Only commits that can change the result are candidates: first-parent commits touching the crates
the example links, the workspace manifest and lock, or the fixtures it reads.

From `68ed316c` on the tree also has `joint_simultaneous_stationarity_reaudit`, which evaluates the
Laplace gradient and Hessian at the September report's recorded points. That is run too where it
exists: a change in its numbers is a change in the function at a fixed point, with no optimizer
path in it.

Controls, recorded in the report: the older end reproduces the September report in every leaf but
the wall times; the newer end reproduces the newer report likewise
(`controls.bad_reproduces_current_report`, named when that report was the current one); both ends
give the same numbers on one thread.

Wall times are not recorded for the visited commits: the builds run one after another alongside
whatever else the machine is doing, so a visited commit's wall time says nothing about the commit.
The two ends are timed instead, rebuilt and run back to back when the search is over
(`controls.end_wall_ms`), which separates what the code costs from what the machine was doing in
September.

Usage:
    joint_step_drift_bisect.py [ROOT] [--good REV] [--bad REV] [--newer-report PATH]
                               [--anchor REV ...] [--budget N]

Builds are kept under `target/joint-step-drift/` and reused, so a rerun only renders the report.
About four minutes per commit not yet built.
"""

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = "validation/joint_simultaneous_step"
SEPTEMBER = f"{LAYER}/reports/joint_simultaneous_step_spike_b264b1da.json"
CURRENT = f"{LAYER}/reports/joint_simultaneous_step_spike.json"
SPIKE = "joint_simultaneous_step_spike"
REAUDIT = "joint_simultaneous_stationarity_reaudit"
# What the example's result can depend on.
CANDIDATE_PATHS = [
    *(f"crates/mantra-{crate}" for crate in ("types", "exec", "data", "model", "engine", "information", "manifolds", "fit")),
    "crates/support",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "fixtures/one_compartment_oral.model.v1alpha1.json",
    "validation/optimizer_scaling/fixtures",
    "validation/geometric_uncertainty/fixtures",
    "validation/basic/fixtures",
    "validation/calibration_ladder/fixtures",
]
# The fits whose wall time is compared between the two ends.
TIMED = [
    ("tier6_generic_ode_nonlinear", "rtr"),
    ("tier6_generic_ode_nonlinear", "simultaneous/laplace_at_eta/modes"),
    ("tier4_moderate", "rtr"),
    ("tier4_moderate", "simultaneous/laplace_at_eta/modes"),
    ("tier1_well_conditioned", "rtr"),
    ("tier1_well_conditioned", "simultaneous/laplace_at_eta/modes"),
]
# Leaves that differ between two runs of one binary.
VOLATILE = {"wall_ms", "total_wall_ms", "head", "working_tree_dirty", "logical_cores"}

# What a boundary's first commit changed, written after reading its diff. Keyed by full commit.
CAUSES = {
    "9b2ea40df7aacdf738c2f72773e1e4b6ac8a436f": "Issue #190. The damped-Newton conditional-mode search now relaxes its damping on every well-predicted step. Before, the damping an indefinite cold start set stayed in place, the search crept at steepest-descent length and could stop at its iteration cap unconverged. Every arm reads its marginal objective through that search.",
    "c9347b6d41fb951b020516987d18612b2aeb4038": "Issue #81. The Omega block of RTR's metric is replaced by the empirical outer product of scores whenever one of its diagonal entries is negligible, which is the case at a collapsing variance. The optimizer's metric, not the objective.",
    "409f5ac681856c1d698c4f7cc60b341bbc6a22cb": "Issue #253. A `generic_ode` mode search stops at the solver's noise floor instead of spending its budget on steps the integrator's error cannot resolve.",
    "3ac4ed676126898a30aa4b9b3b8d70c802ea495b": "Issue #273. The conditional-mode search has a rounding floor on every kernel, so a singular Omega ends a search at its resolution instead of by rounding luck. This is the tree issue #279 measured.",
    "2c58ef53eee0b1a7a89b617e9e86c1bb10a0a30f": "Issue #272. The empirical scores replace the expected Omega information only in a coordinate they inform and it does not; the rule of `c9347b6d` is narrowed. The optimizer's metric again.",
    "31c7687d690f0f01ae4874c2a1964fa0c4e4d2e0": "Issue #280. The single-level Laplace closure eliminates the random effects in the basis where Omega is the identity, never through `Omega^-1`, which lost the gradient in the Omega coordinates as `1/lambda_min^2`. The gradient and Hessian RTR steps on, and the ones the re-audit reads.",
    "6bb5ae14602771b199782ebc16856743016450a5": "Issue #280. Every conditional-mode search runs in the basis where the prior is the identity and takes a Newton step the objective can neither confirm nor refuse. The simultaneous arms' one initial mode search, and the log-determinant read at the carried eta.",
    "f0ca19fce988e459d46a999056500b8f559a47ab": "Issue #280. The simultaneous step's own joint blocks are assembled, and its step solved, in the basis where the eta prior is the identity, with the Levenberg-Marquardt damping `lambda L^T L`. The arm's trace is identical through iteration 63 on either side of this commit; see the text.",
}


def sh(*args, cwd=None, env=None, check=True):
    return subprocess.run(args, cwd=cwd, env=env, check=check, capture_output=True, text=True).stdout.strip()


def arms_of(report, fixture):
    for entry in report["fixtures"]:
        if entry["fixture"] == fixture:
            return {arm["arm"]: arm for arm in entry["arms"]}
    return {}


def last_rejection(arm):
    trace = arm.get("trace") or []
    return trace[-1].get("rejection_reason") if trace else None


def run_shape(arm):
    """Whether an arm ran, converged, and in how many iterations."""
    if not arm:
        return "absent"
    if "error" in arm:
        return "error: " + arm["error"].split(":")[0]
    return ("converged" if arm["converged"] else "not converged", arm["outer_iterations"])


def tier4_rtr(run):
    arm = arms_of(run["spike"], "tier4_moderate").get("rtr", {})
    if "marginal_objective" not in arm:
        return run_shape(arm)
    return (*run_shape(arm), last_rejection(arm), round(arm["marginal_objective"], 4))


def reaudit_point(arm_name):
    def key(run):
        if run.get("reaudit") is None:
            return None
        arm = next((arm for arm in run["reaudit"]["arms"] if arm["arm"] == arm_name), None)
        if arm is None or "rebuilt_point" not in arm:
            return None
        point = arm["rebuilt_point"]
        spectrum = point["converged_solver"]
        low, high = spectrum["hessian_min_eigenvalue"], spectrum["hessian_max_eigenvalue"]
        shape = "indefinite" if low < -1e-4 * max(abs(high), 1.0) else ("negative within 1e-4 of the largest" if low < 0 else "positive semidefinite")
        return (shape, float(f"{point['marginal_gradient_norm']:.2e}"))

    return key


# name -> (what it reads, key). The order is the order the search takes them in.
KEYS = {
    "tier4_rtr": ("`rtr` on `tier4_moderate`: convergence, iterations, last rejection, objective to 1e-4", tier4_rtr),
    "tier6_rtr": ("`rtr` on `tier6_generic_ode_nonlinear`: convergence and iterations", lambda run: run_shape(arms_of(run["spike"], "tier6_generic_ode_nonlinear").get("rtr", {}))),
    "tier4_joint_penalized": ("`simultaneous/joint_penalized/modes` on `tier4_moderate`: error, or convergence and iterations", lambda run: run_shape(arms_of(run["spike"], "tier4_moderate").get("simultaneous/joint_penalized/modes", {}))),
    "tier4_exact_curvature": ("`simultaneous/laplace_at_eta/modes/exact_curvature` on `tier4_moderate`: convergence and iterations", lambda run: run_shape(arms_of(run["spike"], "tier4_moderate").get("simultaneous/laplace_at_eta/modes/exact_curvature", {}))),
    "september_rtr_point": ("the Laplace Hessian and gradient norm at September's `rtr` stall point on `tier4_moderate` (re-audit example; from `68ed316c`)", reaudit_point("rtr")),
    "september_restart_point": ("the same at September's restarted-RTR point", reaudit_point("rtr_restarted_from_laplace_at_eta_point")),
}


def leaves(value, path=""):
    if isinstance(value, dict):
        for name, child in value.items():
            if name not in VOLATILE:
                yield from leaves(child, f"{path}/{name}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from leaves(child, f"{path}/{index}")
    else:
        yield path, value


def differing_leaves(a, b):
    left, right = dict(leaves(a)), dict(leaves(b))
    return sorted(path for path in left.keys() | right.keys() if left.get(path) != right.get(path))


class NotBuilt(Exception):
    """A commit the search wants next that is not in the cache, under `--no-build`."""


class Bisect:
    def __init__(self, root, build=True):
        self.root = root
        self.build = build
        self.work = root / "target" / "joint-step-drift"
        self.tree = self.work / "worktree"
        self.out = self.work / "out"
        self.out.mkdir(parents=True, exist_ok=True)
        self.env = {**os.environ, "CARGO_TARGET_DIR": str(self.work / "target")}
        self.runs = {}

    def checkout(self, commit):
        if not self.tree.exists():
            sh("git", "-C", str(self.root), "worktree", "add", "--detach", str(self.tree), commit)
        sh("git", "-C", str(self.tree), "checkout", "--quiet", "--force", "--detach", commit)

    def build_and_run(self, commit, example, output, single_thread=False):
        """Builds one example at the checked-out commit and runs it; `None` on success."""
        log = self.out / f"{commit}.{example}.log"
        build = subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "-p", "mantra-fit", "--example", example],
            cwd=self.tree, env=self.env, capture_output=True, text=True,
        )
        log.write_bytes((build.stdout + build.stderr).encode())
        if build.returncode != 0:
            return "unbuildable"
        binary = self.work / "target" / "release" / "examples" / example
        env = {**self.env, "RAYON_NUM_THREADS": "1"} if single_thread else self.env
        try:
            ran = subprocess.run([str(binary), "--output", str(output)], cwd=self.tree, env=env, capture_output=True, text=True, timeout=3600)
        except subprocess.TimeoutExpired:
            return "run timed out"
        with log.open("a", newline="\n") as handle:
            handle.write(ran.stdout + ran.stderr)
        return None if ran.returncode == 0 and output.exists() else "run failed"

    def visit(self, commit, single_thread_control=False):
        """One commit's run, from the cache or built now. `None` if it could not be built or run."""
        if commit in self.runs and not single_thread_control:
            return self.runs[commit]
        status = self.out / f"{commit}.status"
        spike = self.out / f"{commit}.json"
        reaudit = self.out / f"{commit}.reaudit.json"
        single = self.out / f"{commit}.single.json"
        timed = self.out / f"{commit}.wall.json"
        needs_single = single_thread_control and not (single.exists() and timed.exists())
        if not self.build and not status.exists():
            raise NotBuilt(commit)
        if self.build and (not status.exists() or needs_single):
            print(f"  building {commit[:10]} {sh('git', '-C', str(self.root), 'show', '-s', '--format=%ad %s', '--date=short', commit)[:90]}", flush=True)
            self.checkout(commit)
            if not status.exists():
                failure = self.build_and_run(commit, SPIKE, spike)
                if failure is None and (self.tree / "crates/mantra-fit/examples" / f"{REAUDIT}.rs").exists():
                    if self.build_and_run(commit, REAUDIT, reaudit) is not None:
                        reaudit.unlink(missing_ok=True)
                status.write_bytes((failure or "ok").encode())
            if needs_single and status.read_text() == "ok":
                self.build_and_run(commit, SPIKE, single, single_thread=True)
                self.build_and_run(commit, SPIKE, timed)
        if status.read_text() != "ok":
            self.runs[commit] = None
            return None
        run = {"spike": json.loads(spike.read_text()), "reaudit": json.loads(reaudit.read_text()) if reaudit.exists() else None}
        run["keys"] = {name: key(run) for name, (_, key) in KEYS.items()}
        self.runs[commit] = run
        return run

    def single_thread_identical(self, commit):
        self.visit(commit, single_thread_control=True)
        single = self.out / f"{commit}.single.json"
        if not single.exists():
            return None
        return not differing_leaves(json.loads((self.out / f"{commit}.json").read_text()), json.loads(single.read_text()))

    def end_wall_ms(self, commit):
        """Wall time of the `TIMED` fits at an end of the range, from its back-to-back rerun."""
        timed = self.out / f"{commit}.wall.json"
        if not timed.exists():
            return None
        report = json.loads(timed.read_text())
        return {f"{fixture}/{arm}": arms_of(report, fixture).get(arm, {}).get("wall_ms") for fixture, arm in TIMED}


def search(bisect, chain, anchors, budget):
    """Visits commits of `chain` until every pair of neighbouring visited commits that differ in a
    key is adjacent in the chain, or `budget` builds are spent. Returns the visited positions."""
    position = {commit: index for index, commit in enumerate(chain)}
    visited, failed = set(), set()

    def attempt(index):
        if bisect.visit(chain[index]) is None:
            failed.add(index)
            return False
        visited.add(index)
        return True

    for commit in [chain[0], chain[-1], *anchors]:
        if commit in position and not attempt(position[commit]) and commit in (chain[0], chain[-1]):
            sys.exit(f"an end of the range could not be built or run: {commit}")
    spent = len(visited)
    turn = 0
    while spent < budget:
        order = sorted(visited)
        gaps = {}
        for name in KEYS:
            comparable = [i for i in order if bisect.runs[chain[i]]["keys"][name] is not None]
            for low, high in zip(comparable, comparable[1:]):
                inside = [i for i in range(low + 1, high) if i not in failed]
                if inside and bisect.runs[chain[low]]["keys"][name] != bisect.runs[chain[high]]["keys"][name]:
                    gaps.setdefault(name, []).append((len(inside), low, high, inside))
        if not gaps:
            break
        names = [name for name in KEYS if name in gaps]
        name = names[turn % len(names)]
        turn += 1
        _, low, high, inside = max(gaps[name])
        middle = (low + high) / 2
        # The midpoint, or the nearest commit to it that builds.
        try:
            for index in sorted(inside, key=lambda i: abs(i - middle)):
                spent += 1
                if attempt(index):
                    break
        except NotBuilt as next_commit:
            print(f"  the search would build {str(next_commit)[:10]} next; stopping at the cache")
            break
    return sorted(visited), sorted(failed)


def describe(root, commit):
    date, subject = sh("git", "-C", str(root), "show", "-s", "--format=%ad%x09%s", "--date=short", commit).split("\t", 1)
    return {"commit": commit, "date": date, "subject": subject}


def moves(bisect, root, chain, visited, failed):
    out = []
    for name, (what, _) in KEYS.items():
        comparable = [i for i in visited if bisect.runs[chain[i]]["keys"][name] is not None]
        regimes, boundaries = [], []
        for index in comparable:
            value = bisect.runs[chain[index]]["keys"][name]
            if regimes and regimes[-1]["value"] == value:
                regimes[-1]["through"] = chain[index]
                regimes[-1]["visited"] += 1
            else:
                regimes.append({"from": chain[index], "through": chain[index], "value": value, "visited": 1})
        for low, high in zip(comparable, comparable[1:]):
            before, after = bisect.runs[chain[low]]["keys"][name], bisect.runs[chain[high]]["keys"][name]
            if before == after:
                continue
            between = [i for i in range(low + 1, high)]
            boundaries.append({
                "last_old": chain[low],
                "first_new": describe(root, chain[high]),
                "old_value": before,
                "new_value": after,
                "resolved": not between,
                "unvisited_between": len([i for i in between if i not in failed]),
                "unbuildable_between": len([i for i in between if i in failed]),
                "cause": CAUSES.get(chain[high]) if not between else None,
            })
        out.append({"id": name, "reads": what, "regimes": regimes, "boundaries": boundaries})
    return out


def arm_histories(bisect, chain, visited):
    """Every arm's convergence and iteration count along the visited commits, as the values it took
    in order. A change is `resolved` when the two commits it lies between are adjacent candidates;
    the search only drives the `KEYS` there, so the others are resolved where they share a commit."""
    names = {}
    for index in visited:
        for fixture in bisect.runs[chain[index]]["spike"]["fixtures"]:
            for arm in fixture["arms"]:
                names.setdefault(f"{fixture['fixture']}/{arm['arm']}", None)
    out = []
    for name in names:
        fixture, arm_name = name.split("/", 1)
        history, previous = [], None
        for index in visited:
            value = run_shape(arms_of(bisect.runs[chain[index]]["spike"], fixture).get(arm_name, {}))
            if history and history[-1]["value"] == value:
                previous = index
                continue
            history.append({"value": value, "first_seen": chain[index], "resolved": previous is None or index - previous == 1})
            previous = index
        if len(history) > 1:
            out.append({"arm": name, "history": history})
    return out


# Arms whose two traces are set side by side at each boundary of their key: (key, fixture, arm).
TRACED = [("tier4_exact_curvature", "tier4_moderate", "simultaneous/laplace_at_eta/modes/exact_curvature")]


def correlation_min_eigenvalue(omega):
    """Smallest eigenvalue of a covariance's correlation matrix (unit-free; zero where singular)."""
    import numpy

    matrix = numpy.array(omega, dtype=float)
    scale = numpy.sqrt(numpy.diag(matrix))
    return float(numpy.linalg.eigvalsh(matrix / numpy.outer(scale, scale))[0])


def trace_divergences(bisect, all_moves):
    """Where an arm's trace first differs across a resolved boundary, and how each side ends.

    Two builds that agree for many iterations and then part at one are a sharper statement than
    two different iteration counts: the state is the same and the step is not.
    """
    out = []
    for key, fixture, arm_name in TRACED:
        move = next(move for move in all_moves if move["id"] == key)
        for boundary in move["boundaries"]:
            if not boundary["resolved"]:
                continue
            sides = {}
            for side, commit in (("old", boundary["last_old"]), ("new", boundary["first_new"]["commit"])):
                sides[side] = arms_of(bisect.runs[commit]["spike"], fixture)[arm_name]
            old, new = sides["old"]["trace"], sides["new"]["trace"]
            same = 0
            # The same path: merit, gradient norm and step length agree to six digits. Two builds in
            # different bases do not agree to the bit, and a path that has parted differs in the first.
            while same < min(len(old), len(new)) and all(
                abs(old[same][field] - new[same][field]) <= 1e-6 * max(abs(old[same][field]), abs(new[same][field]), 1e-300) for field in ("objective", "gradient_norm", "step")
            ):
                same += 1
            entry = {"move": key, "last_old": boundary["last_old"], "first_new": boundary["first_new"]["commit"], "identical_iterations": same, "agreement": "merit, gradient norm and step length each within 1e-6 (relative)"}
            for side, arm in sides.items():
                trace = arm["trace"]
                first = trace[same] if same < len(trace) else None
                entry[side] = {
                    "converged": arm["converged"],
                    "outer_iterations": arm["outer_iterations"],
                    "gradient_norm_before_first_differing_iteration": trace[same - 1]["gradient_norm"] if same else None,
                    "first_differing_iteration": first and {"step": first["step"], "gradient_norm": first["gradient_norm"], "objective": first["objective"], "rejection_reason": first["rejection_reason"]},
                    "merit_value": arm["merit_value"],
                    "marginal_objective": arm["marginal_objective"],
                    "omega_correlation_min_eigenvalue": correlation_min_eigenvalue(arm["omega"]),
                    "rejected_trials": sum(1 for step in trace if step["rejected"]),
                    "final_damping": arm["final_damping"],
                    "final_gradient_norm": trace[-1]["gradient_norm"],
                }
            out.append(entry)
    return out


def arm_rows(report):
    rows = {}
    for fixture in report["fixtures"]:
        for arm in fixture["arms"]:
            rows[f"{fixture['fixture']}/{arm['arm']}"] = {
                "status": "error" if "error" in arm else ("converged" if arm["converged"] else "not_converged"),
                "outer_iterations": arm.get("outer_iterations"),
                "marginal_objective": arm.get("marginal_objective"),
                "last_rejection": last_rejection(arm),
                "marginal_gradient_norm": (arm.get("stationarity") or {}).get("marginal_gradient_norm"),
            }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--good", default="b264b1da", help="the older end (default: where the September report was committed)")
    parser.add_argument("--bad", help="the newer end (default: the revision the newer report is stamped with)")
    parser.add_argument("--newer-report", default=CURRENT, help="the stamped report the newer end must reproduce, relative to ROOT (default: the current one)")
    parser.add_argument("--anchor", action="append", default=["c741f1a6"], help="a commit to visit first (default: where issue #279 measured)")
    parser.add_argument("--budget", type=int, default=40, help="commits to build at most, cached ones included")
    parser.add_argument("--no-build", action="store_true", help="build nothing: replay the search over the cache and write the report from it")
    parser.add_argument("--search-only", action="store_true", help="stop after the search: no controls at the ends, no report (to run the search in pieces)")
    parser.add_argument("--time-end", choices=("good", "bad"), help="only rebuild one end and rerun it on one thread and back to back, for the controls")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    current = json.loads((root / args.newer_report).read_text())
    resolve = lambda revision: sh("git", "-C", str(root), "rev-parse", f"{revision}^{{commit}}")  # noqa: E731
    good, bad = resolve(args.good), resolve(args.bad or current["head"])
    between = sh("git", "-C", str(root), "rev-list", "--first-parent", "--reverse", f"{good}..{bad}", "--", *CANDIDATE_PATHS).split()
    chain = [good, *between] + ([] if between and between[-1] == bad else [bad])
    anchors = [resolve(anchor) for anchor in args.anchor]

    bisect = Bisect(root, build=not args.no_build)
    if args.time_end:
        bisect.visit({"good": good, "bad": bad}[args.time_end], single_thread_control=True)
        return
    print(f"{len(chain)} candidate commits from {good[:10]} to {bad[:10]}", flush=True)
    visited, failed = search(bisect, chain, anchors, args.budget)
    if args.search_only:
        for move in moves(bisect, root, chain, visited, failed):
            open_gaps = [boundary["unvisited_between"] for boundary in move["boundaries"] if not boundary["resolved"]]
            print(f"{move['id']}: {len(move['boundaries'])} boundaries, unvisited commits inside the unresolved ones: {open_gaps}")
        return

    september = json.loads((root / SEPTEMBER).read_text())
    good_difference = differing_leaves(bisect.runs[good]["spike"], september)
    bad_difference = differing_leaves(bisect.runs[bad]["spike"], current)
    report = {
        "issue": 279,
        "what": "the commits between which named results of the joint-simultaneous-step study moved",
        "method": "each visited commit's own example built and run against its own fixtures in a detached worktree; the midpoint of the widest gap between visited commits that differ in a key, keys in turn, until adjacent or the budget is spent",
        "recorded": datetime.date.today().isoformat(),
        "range": {
            "good": good,
            "bad": bad,
            "first_parent_commits": int(sh("git", "-C", str(root), "rev-list", "--first-parent", "--count", f"{good}..{bad}")),
            "candidate_commits": len(chain) - 1,
            "candidate_paths": CANDIDATE_PATHS,
        },
        "controls": {
            "good_reproduces_september_report": not good_difference,
            "good_differing_leaves": len(good_difference),
            "good_first_differing_leaves": good_difference[:12],
            "bad_reproduces_current_report": not bad_difference,
            "bad_differing_leaves": len(bad_difference),
            "bad_first_differing_leaves": bad_difference[:12],
            "single_thread_identical": {"good": bisect.single_thread_identical(good), "bad": bisect.single_thread_identical(bad)},
            "end_wall_ms": {"good": bisect.end_wall_ms(good), "bad": bisect.end_wall_ms(bad)},
        },
        "moves": moves(bisect, root, chain, visited, failed),
        "arm_histories": arm_histories(bisect, chain, visited),
        "unbuildable": [describe(root, chain[index]) for index in failed],
        "commits": [
            {**describe(root, chain[index]), "position": index, "keys": bisect.runs[chain[index]]["keys"], "arms": arm_rows(bisect.runs[chain[index]]["spike"])}
            for index in visited
        ],
    }
    report["trace_divergences"] = trace_divergences(bisect, report["moves"])
    evidence_provenance.stamp(report, root)
    output = root / LAYER / "reports" / "drift_bisect.json"
    # One visited commit per line: the file is a record to be read by a script and diffed by a person.
    commits = report.pop("commits")
    head = json.dumps(report, indent=1)[:-2]
    lines = ",\n".join("  " + json.dumps(commit) for commit in commits)
    output.write_bytes(f'{head},\n "commits": [\n{lines}\n ]\n}}\n'.encode())
    report["commits"] = commits
    for move in report["moves"]:
        print(f"{move['id']}:")
        for boundary in move["boundaries"]:
            first = boundary["first_new"]
            state = "at" if boundary["resolved"] else f"somewhere in the {boundary['unvisited_between']} unvisited commits up to"
            print(f"  {boundary['old_value']} -> {boundary['new_value']} {state} {first['commit'][:10]} {first['date']} {first['subject'][:80]}")
    print(f"visited {len(visited)} commits ({len(failed)} could not be built or run); wrote {output}")


if __name__ == "__main__":
    main()
