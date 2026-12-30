#!/usr/bin/env python3
"""`mantra exchange petab-import` against the PEtab benchmark collection (issue #479).

The collection (Benchmarking-Initiative/Benchmark-Models-PEtab, commit pinned below) holds published
ODE calibration problems as PEtab v1. Nothing of it is committed here: this script fetches the
commit's archive, refuses it if its sha256 differs from the pinned digest, and reads it in a
temporary directory. `petab_v1.py` writes each problem as PEtab v2, or refuses by name what it does
not convert.

Each problem is imported as it stands, with `--allow-lossy` (the tables carry no units; priors are
dropped, the reference being the likelihood alone). Its log-likelihood at the nominal values is
then read from a copy whose parameter table estimates nothing: the same model, data and values,
with no derivative to solve for. It is evaluated at two solver tolerances, and their difference is
reported beside the comparison as the solver's own error.

Stated before the recorded run. The reference is the log-likelihood AMICI's authors record for the
collection (`llh`, AMICI commit pinned below). A problem

- `holds` when it imports and the evaluation at the tighter tolerance is within 1e-3 nats of it;
- `differs` when it imports and evaluates and is not: the import or the engine is wrong on it, or
  the reference is, and the README says which where it was found;
- is `unverified` when AMICI records no value for it: a number and never evidence;
- is `not_converted` or `refused` when a construct is refused by name, the sentence recorded;
- is `not_evaluated` when it imports and gives no value, for the recorded reason (a time limit
  included).

No problem may be left out of the table.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402
import capped_run  # noqa: E402
import petab_v1  # noqa: E402

LAYER = Path("validation/petab_exchange")
REPORT = LAYER / "reports" / "collection.json"
COMMIT = "49900951a5594a757ad5e651684c7f0a59272881"
ARCHIVE = f"https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab/archive/{COMMIT}.tar.gz"
ARCHIVE_SHA256 = "0acf9d5e21af7c8370d4c139a66e542668b139cacafa2cfd1a6ea308fb2f5f55"
AMICI_COMMIT = "3470cbae9a696a4c687b95873d1bc1b498772d0f"
AMICI = (f"https://raw.githubusercontent.com/AMICI-dev/AMICI/{AMICI_COMMIT}"
         "/tests/benchmark_models/benchmark_models.yaml")
AMICI_SHA256 = "4202325be0e26885222dab5eed6d0880bc3b015dd5c9c8b3155b524c37ae73d2"
TOLERANCE = 1e-3
LOOSE = ["--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-12"]
# A tighter tolerance takes more steps, so the budget goes with it: it bounds a solve, never its accuracy.
TIGHT = ["--generic-ode-rtol", "1e-12", "--generic-ode-atol", "1e-16",
         "--generic-ode-step-budget", "200000"]
LIMIT_S = 600
WORKERS = 4
# Of each worker's process.
LIMIT_GIB = 8


def download(url, digest):
    with urllib.request.urlopen(url, timeout=300) as response:
        body = response.read()
    found = hashlib.sha256(body).hexdigest()
    if found != digest:
        raise SystemExit(f"{url} has sha256 {found}, not the pinned {digest}")
    return body


def unpack(body, directory):
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as opened:
        members = []
        for member in opened.getmembers():
            target = (directory / member.name).resolve()
            if directory.resolve() not in target.parents:
                raise SystemExit(f"the archive names a path outside its directory: {member.name}")
            if member.isfile() or member.isdir():
                members.append(member)
        opened.extractall(directory, members=members)


def references(text):
    found, name = {}, None
    for line in text.splitlines():
        if line and not line[0].isspace():
            name = line.split(":")[0].strip()
        match = re.match(r"\s+llh:\s*(\S+)", line)
        if match:
            found[name] = float(match.group(1))
    return found


def run(arguments):
    """`(exit code, last line of stderr, seconds)`, the code `None` at the time limit."""
    start = time.monotonic()
    try:
        done, _ = capped_run.run(arguments, limit=LIMIT_S, gib=LIMIT_GIB)
    except subprocess.TimeoutExpired:
        return None, f"no answer within the time limit of {LIMIT_S} s", float(LIMIT_S)
    except capped_run.OverMemory as stopped:
        return None, str(stopped), round(time.monotonic() - start, 1)
    lines = [x for x in done.stderr.strip().splitlines() if not x.startswith("warning:")]
    sentence = re.sub(r"^Error: \S*?problem\.yaml: ", "", lines[-1] if lines else "?")
    return done.returncode, sentence, round(time.monotonic() - start, 1)


def held(problem):
    """The converted problem's parameter table, estimating nothing."""
    path = problem.parent / "parameters.tsv"
    rows = list(csv.reader(path.open(newline=""), delimiter="\t"))
    column = rows[0].index("estimate")
    for row in rows[1:]:
        row[column] = "false"
    petab_v1.write_tsv(path, rows[0], rows[1:])


def evaluate(mantra, inputs, flags, output):
    code, sentence, seconds = run([
        mantra, "qsp", "fit",
        *(str(inputs / n) for n in ("model.json", "protocol.json", "measurements.json", "evaluate.json")),
        *flags, "--output", str(output)])
    if not output.exists():
        return None, sentence, seconds
    fit = json.loads(output.read_text())
    if fit.get("total") is None:
        reasons = [f["reason"] for f in fit.get("failures", [])]
        return None, (reasons or [sentence])[0], seconds
    return -fit["total"], None, seconds


def run_problem(mantra, source, reference):
    name = source.parent.name
    result = {"problem": name, "amici_llh": reference}
    problem = source / f"{name}.yaml"
    if not problem.exists():
        problem = sorted(source.glob("*.yaml"))[0]
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        try:
            converted, dropped = petab_v1.write(problem, scratch / "v2")
        except petab_v1.Refused as refused:
            return {**result, "outcome": "not_converted", "reason": str(refused)}
        result["dropped"] = dropped
        # Read only where the model declares no time unit the import knows.
        flags = ["--allow-lossy", "--time-unit", "s"]

        def imported(target):
            return run([mantra, "exchange", "petab-import", str(converted), "--output-dir",
                        str(target), *flags])

        code, sentence, seconds = imported(scratch / "estimated")
        result["import_s"] = seconds
        if code != 0:
            outcome = "not_evaluated" if code is None else "refused"
            result.update(outcome=outcome, reason=sentence)
        else:
            entries = json.loads((scratch / "estimated" / "certificate.json").read_text())["entries"]
            result["lossy_entries"] = sorted(e["construct"] for e in entries if e["class"] == "lossy")
        # A refusal may be about estimation alone (a start on a bound its chart cannot hold): the
        # value is read all the same, and the problem stays refused.
        held(converted)
        code, sentence, _ = imported(scratch / "held")
        if code != 0:
            if "outcome" not in result:
                result.update(outcome="refused", reason=sentence)
            return result
        inputs = scratch / "held"
        request = json.loads((inputs / "request.json").read_text())
        request["max_iterations"] = 0
        request.pop("trust_region_step", None)
        (inputs / "evaluate.json").write_bytes(json.dumps(request).encode())
        rows = json.loads((inputs / "measurements.json").read_text())["rows"]
        result["records"] = len(rows)
        loose, why, seconds = evaluate(mantra, inputs, LOOSE, scratch / "loose.json")
        result["evaluate_s"] = seconds
        tight, why_tight, _ = evaluate(mantra, inputs, TIGHT, scratch / "tight.json")
    result["llh_loose"] = loose
    result["llh"] = tight
    if tight is None:
        if "outcome" not in result:
            result.update(outcome="not_evaluated", reason=why_tight)
        return result
    if loose is not None:
        result["solver_difference"] = abs(tight - loose)
    if reference is not None:
        result["error"] = abs(tight - reference)
    if "outcome" not in result:
        result["outcome"] = ("unverified" if reference is None
                             else "holds" if result["error"] <= TOLERANCE else "differs")
    return result


def study(root, only):
    mantra = str(root / "target" / "release" / "mantra")
    reference = references(download(AMICI, AMICI_SHA256).decode())
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        unpack(download(ARCHIVE, ARCHIVE_SHA256), directory)
        sources = sorted(directory.glob("*/problems/*/v1")) or sorted(
            directory.glob("*/Benchmark-Models/*/v1"))
        sources = [s for s in sources if not only or s.parent.name in only]
        if not sources:
            raise SystemExit("no problem was found")
        with ThreadPoolExecutor(WORKERS) as pool:
            results = []
            for result in pool.map(
                    lambda s: run_problem(mantra, s, reference.get(s.parent.name)), sources):
                print(result["problem"], result["outcome"], result.get("error", ""),
                      result.get("reason", "")[:200], file=sys.stderr, flush=True)
                results.append(result)
    return {
        "schema": "mantra.validation.petab-collection/v1",
        "issue": 479,
        "commit": COMMIT,
        "source": {"archive": ARCHIVE, "sha256": ARCHIVE_SHA256},
        "reference": {"commit": AMICI_COMMIT, "file": AMICI, "sha256": AMICI_SHA256},
        "criterion": f"|llh - AMICI's llh| <= {TOLERANCE} nats at {' '.join(TIGHT)}",
        "solver_flags": {"loose": LOOSE, "tight": TIGHT},
        "time_limit_s": LIMIT_S,
        "counts": dict(sorted(Counter(r["outcome"] for r in results).items())),
        "problems": results,
    }


WORDS = [
    ("holds", "within 1e-3 nats of AMICI's value"),
    ("differs", "evaluated, and further than 1e-3 nats from AMICI's value"),
    ("unverified", "evaluated, and AMICI records no value: not evidence"),
    ("not_evaluated", "imported, and no value"),
    ("refused", "refused by name at import"),
    ("not_converted", "refused by name by the conversion from PEtab v1"),
]


def number(value, form):
    return "" if value is None else format(value, form)


def block(report):
    problems = report["problems"]
    counts = Counter(p["outcome"] for p in problems)
    holds = [p for p in problems if p["outcome"] == "holds"]
    worst = max((p["error"] for p in holds), default=0.0)
    return "\n".join([
        f"Recorded at {describe(report)} on the collection at `{report['commit'][:12]}` (archive "
        f"`{report['source']['sha256'][:12]}`, fetched and checked, never committed) against AMICI's "
        f"values at `{report['reference']['commit'][:12]}`: {len(problems)} problems.",
        "",
        table(["outcome", "problems"], ["---", "---:"],
              [[f"{words} (`{name}`)", str(counts[name])] for name, words in WORDS]),
        "",
        f"The largest error of a problem that holds is {worst:.2g} nats. \"Solver\" is the difference "
        f"between the evaluations at `{' '.join(report['solver_flags']['loose'])}` and "
        f"`{' '.join(report['solver_flags']['tight'])}`; the error is the second's.",
        "",
        table(["problem", "outcome", "records", "log L", "AMICI", "error", "solver", "detail"],
              ["---", "---", "---:", "---:", "---:", "---:", "---:", "---"],
              [[p["problem"], p["outcome"].replace("_", " "), number(p.get("records"), "d"),
                number(p.get("llh"), ".6g"), number(p["amici_llh"], ".6g"),
                number(p.get("error"), ".2g"), number(p.get("solver_difference"), ".2g"),
                p.get("reason", "").replace("|", "/")] for p in problems]),
    ])


def render(root, check):
    path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not path.exists():
        if check and "petab-collection:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand petab-collection`")
        return
    rendered = replace_block(text, "petab-collection", block(json.loads(path.read_text())), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", nargs="+", default=[],
                        help="these problems alone, printed and never written")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.only:
        print(json.dumps(study(root, set(args.only)), indent=1))
        return
    if not args.check:
        report = study(root, set())
        stamp(report, root)
        (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
        (root / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    render(root, args.check)


if __name__ == "__main__":
    main()
