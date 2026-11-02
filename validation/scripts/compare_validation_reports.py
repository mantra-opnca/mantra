#!/usr/bin/env python3
"""Which regenerated validation reports changed in substance, against a git revision.

`just validation` rewrites a few hundred JSON reports, and most of the raw `git diff` is wall
times, hardware descriptions and timestamps. This compares each changed `validation/**/*.json`
with its version at a revision (default `HEAD`) after dropping those fields, and reports the
numeric leaves that moved by more than a relative tolerance and any non-numeric leaf that changed.

    python3 validation/scripts/compare_validation_reports.py . [--rev HEAD] [--rtol 1e-9]
        [--path validation/nested_random_effects] [--show 8]

Read that way the exit status is 0 either way: a reading aid for a human deciding what to commit.

Issue #174 adds the gate `just validation` runs around itself:

    compare_validation_reports.py . --begin     # first: note the tree the run starts from
    compare_validation_reports.py . --gate      # last: fail on anything the run moved in substance

`--begin` records `HEAD` and a copy of every file under `validation/` and `fixtures/` that already
differs from it (a change of the user's, which the gate must neither judge nor discard).
`--gate` then classifies every file the run left different from where it started:

* a JSON or JSONL report: its leaves with the timing and machine fields dropped (`NOISE`), numbers
  to `--rtol`;
* an SVG figure: with its date and its generated element ids normalized;
* anything else (a README, a PNG, a CSV table): it follows its study (`validation/<study>/`), and is
  noise only when the study rewrote a report and every report it rewrote was noise;
* a new or a deleted file is always substantive.

What is noise is put back as it was (from `HEAD`, or from the copy `--begin` took), so a run that
moved nothing leaves the tree where it found it. A study in which anything moved in substance is kept
whole (issue #321): its noise is left as the run wrote it too, so a README or figure rendered from a
report that moved at the rounding floor is never committed beside the report's old numbers. Git's
index lock held when the gate is about to put files back fails it by name, with nothing put back;
the `--begin` record stays, so the gate can be rerun once the lock is gone.

Off the platform the evidence is recorded on (`validation/evidence_platform.json`, issue #294), a
report may still move in its last bits: the engine's transcendentals are libm's on every platform
(issue #296), and the Rust goldens compare bit for bit on Windows, but the full evidence has not
been regenerated off this platform, and the SIMD kernels its linear algebra picks by CPU differ. There a report whose every
moved leaf is a number, and a derived file of a study whose reports moved only so, is platform
drift: it is put back like noise and summarized with its largest relative change, and does not fail
the gate. A changed string, a changed shape and a new or deleted file still do. Anything substantive is listed with its leaves and
fails the gate (exit 1): the run says the committed evidence is not what the engine computes now,
and the change is committed or the cause fixed. `--dry-run` classifies without restoring. The gate
refuses to judge a run during which `HEAD` moved.
"""
import argparse
import hashlib
import os
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Keys whose values are expected to differ between two runs on one machine.
NOISE = re.compile(
    r"(seconds|_ms$|_us$|_ns$|millis|elapsed|wall|duration|runtime|time_s$|timing|timestamp|"
    r"generated_at|date$|hostname|hardware|cpu|cores|threads_available|rustc|git_|commit|"
    r"speedup|throughput|per_second|per_sec$|per_eval$|ns_per|evaluations_per|^head$|_head$|"
    r"working_tree_dirty|bundle_id|created_at|"
    # the platform a run was on (issue #294): a machine field like `hardware`
    r"^os$|^arch$|"
    # a sentence built from wall times (matrix_exponential_benchmark.rs)
    r"^key_takeaway$)",
    re.IGNORECASE,
)

# The executable a bundle's command ran as (`environment/cli_args[0]`) is how the system named it
# (`./target/release/mantra`, or `C:\...\mantra.exe` on Windows), never a result (issue #294).
# The threads a run was given: a thread count never changes a result, and a parallel `just validation`
# gives each study a share of the cores. Only where a report records its own run: a `threads` that is a
# study's design (a scaling sweep's rows) is a leaf like any other.
RUN_THREADS = re.compile(r"(^|/)(provenance|settings)/threads$|(^|/)environment/cli_args\[0\]$")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evidence_platform  # noqa: E402

WATCHED = ("validation", "fixtures")
GATE_DIRECTORY = Path("target") / "validation-gate"
SVG_DATE = re.compile(r"<dc:date>[^<]*</dc:date>")
# matplotlib names clip paths `p<10 hex>` and markers `<name>_<10 hex>`, hashed from the salt and the
# content: a run that draws the same figure under another salt renames them all.
SVG_ID = re.compile(r'(?<=id=")[A-Za-z0-9_]*?[0-9a-f]{10}(?=")')


def leaves(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            if NOISE.search(key) or RUN_THREADS.search(f"{path}/{key}"):
                continue
            yield from leaves(child, f"{path}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            if RUN_THREADS.search(f"{path}[{index}]"):
                continue
            yield from leaves(child, f"{path}[{index}]")
    else:
        yield path, value


# Two numbers closer than this are the same number: the rounding floor of a double computation
# (a residual of 2e-16 against one of 2.5e-16 is the same finding, "at rounding level").
ATOL = 1e-12


def differs(old, new, rtol):
    numeric = (int, float)
    if isinstance(old, bool) or isinstance(new, bool):
        return old != new
    if isinstance(old, numeric) and isinstance(new, numeric):
        if math.isnan(old) and math.isnan(new):
            return False
        return abs(old - new) > max(rtol * max(abs(old), abs(new)), ATOL)
    return old != new


def moved_leaves(old, new, rtol):
    old, new = dict(leaves(old)), dict(leaves(new))
    moved = []
    for key in sorted(set(old) | set(new)):
        if key not in old or key not in new:
            moved.append((key, old.get(key, "(absent)"), new.get(key, "(absent)")))
        elif differs(old[key], new[key], rtol):
            moved.append((key, old[key], new[key]))
    return moved


def print_moved(name, moved, show):
    print(f"\n{name}: {len(moved)} leaves")
    for key, old, new in moved[:show]:
        if isinstance(old, float) and isinstance(new, float) and old:
            print(f"  {key}: {old!r} -> {new!r}  ({(new - old) / abs(old):+.2e} rel)")
        else:
            print(f"  {key}: {old!r} -> {new!r}")
    if len(moved) > show:
        print(f"  ... {len(moved) - show} more")


def git(root, *arguments, binary=False):
    completed = subprocess.run(["git", *arguments], cwd=root, capture_output=True, check=True)
    return completed.stdout if binary else completed.stdout.decode()


def head(root):
    return git(root, "rev-parse", "HEAD").strip()


def differing_paths(root):
    """Files under the watched directories that differ from HEAD, untracked ones included. The
    scripts that produce the evidence are code, not evidence: a change to one is a change of the
    working tree, which `--begin` records and the commit gate of `just check` holds."""
    output = git(root, "--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", *WATCHED)
    entries = output.split("\0")
    paths, index = [], 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if not entry:
            continue
        status, path = entry[:2], entry[3:]
        if "R" in status or "C" in status:
            index += 1  # the source path of a rename follows
        if not path.startswith("validation/scripts/"):
            paths.append(path)
    return sorted(set(paths))


LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def committed_blob(root, rev, path):
    """The bytes of `path` at `rev`, or None where it is absent; a file kept in Git LFS is read
    as its content, never as its pointer (`.gitattributes`)."""
    completed = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=root, capture_output=True)
    if completed.returncode:
        return None
    if completed.stdout.startswith(LFS_POINTER):
        return subprocess.run(["git", "lfs", "smudge", "--", path], cwd=root, input=completed.stdout,
                              capture_output=True, check=True).stdout
    return completed.stdout


def at_head(root, path):
    return committed_blob(root, "HEAD", path)


def index_lock(root):
    """Git's index lock of the repository at `root` (a worktree's own where `root` is one)."""
    return root / git(root, "rev-parse", "--git-path", "index.lock").strip()


def digest(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def read(path):
    return path.read_bytes() if path.is_file() else None


def normalized_svg(data):
    text = SVG_DATE.sub("<dc:date/>", data.decode("utf-8", "replace"))
    names = {}
    for found in SVG_ID.findall(text):
        names.setdefault(found, f"id{len(names)}")
    for found, name in names.items():
        text = re.sub(rf"(?<![0-9A-Za-z]){re.escape(found)}(?![0-9A-Za-z])", name, text)
    return text


def parse_report(path, data):
    text = data.decode()
    if path.endswith(".jsonl") or path.endswith(".ndjson"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def study_of(path):
    parts = Path(path).parts
    if parts[0] == "validation":
        return "/".join(parts[:2]) if len(parts) > 2 else None
    return parts[0]


def classify(path, base, now, rtol):
    """('equal'|'noise'|'substantive'|'derived', leaves) for one file against its base."""
    if base == now:
        return "equal", []
    if base is None:
        return "substantive", [("(file)", "(absent)", "added")]
    if now is None:
        return "substantive", [("(file)", "present", "(deleted)")]
    # Issue #294: git stores text LF (`.gitattributes`), so a file a library wrote with CRLF (matplotlib's
    # SVGs on Windows) is the committed file; a CSV keeps its own row endings and is compared as bytes.
    if not path.endswith(".csv") and base.replace(b"\r\n", b"\n") == now.replace(b"\r\n", b"\n"):
        return "noise", []
    if path.endswith((".json", ".jsonl", ".ndjson")):
        try:
            moved = moved_leaves(parse_report(path, base), parse_report(path, now), rtol)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return "substantive", [("(file)", "parsed", "unreadable")]
        return ("substantive", moved) if moved else ("noise", [])
    if path.endswith(".svg") and normalized_svg(base) == normalized_svg(now):
        return "noise", []
    return "derived", []


def begin(root):
    gate = root / GATE_DIRECTORY
    if gate.exists():
        shutil.rmtree(gate)
    before = gate / "before"
    dirty = {}
    for path in differing_paths(root):
        data = read(root / path)
        dirty[path] = digest(data)
        if data is not None:
            (before / path).parent.mkdir(parents=True, exist_ok=True)
            (before / path).write_bytes(data)
    (gate / "begin.json").parent.mkdir(parents=True, exist_ok=True)
    (gate / "begin.json").write_bytes((json.dumps({"head": head(root), "dirty": dirty}, indent=2) + "\n").encode())
    print(f"validation gate: begins at {head(root)[:12]}; {len(dirty)} file(s) already differ and are left alone")


def gate(root, rtol, show, dry_run):
    marker = root / GATE_DIRECTORY / "begin.json"
    if not marker.exists():
        sys.exit("validation gate: no --begin record; run the gate around a whole `just validation`")
    started = json.loads(marker.read_text())
    if head(root) != started["head"]:
        sys.exit(f"validation gate: HEAD moved during the run ({started['head'][:12]} -> {head(root)[:12]}); rerun")
    before = root / GATE_DIRECTORY / "before"
    off_platform = off_evidence_platform(root)
    results = {}
    for path in differing_paths(root):
        now = read(root / path)
        if path in started["dirty"]:
            if digest(now) == started["dirty"][path]:
                continue  # the user's own change, untouched by the run
            base = read(before / path)
            source = "begin"
        else:
            base = at_head(root, path)
            source = "head"
        verdict, moved = classify(path, base, now, rtol)
        if verdict == "substantive" and off_platform and moved and all(platform_move(m) for m in moved):
            verdict = "platform"
        if verdict != "equal":
            results[path] = [verdict, moved, source]
    # A derived file follows its study's reports.
    reports_by_study = {}
    for path, (verdict, _, _) in results.items():
        if verdict in ("noise", "platform", "substantive") and path.endswith((".json", ".jsonl", ".ndjson")):
            reports_by_study.setdefault(study_of(path), []).append(verdict)
    for path, result in results.items():
        if result[0] == "derived":
            verdicts = reports_by_study.get(study_of(path), [])
            if verdicts and all(v == "noise" for v in verdicts):
                result[0] = "noise"
            elif verdicts and all(v in ("noise", "platform") for v in verdicts):
                result[0] = "platform"
            else:
                result[0] = "substantive"
            if result[0] == "substantive":
                why = "its study's reports moved" if verdicts else "no report of its study moved"
                result[1] = [("(file)", "derived", f"differs; {why}")]
    # A study that moved in substance is kept whole: its pages and figures agree with every report.
    moved_studies = {study_of(path) for path, (verdict, _, _) in results.items() if verdict == "substantive"}
    moved_studies.discard(None)
    for path, result in results.items():
        if result[0] in ("noise", "platform") and study_of(path) in moved_studies:
            result[0] = "kept"
    kept = sorted(path for path, (verdict, _, _) in results.items() if verdict == "kept")
    noise = sorted(path for path, (verdict, _, _) in results.items() if verdict == "noise")
    platform = sorted(path for path, (verdict, _, _) in results.items() if verdict == "platform")
    substantive = sorted(path for path, (verdict, _, _) in results.items() if verdict == "substantive")
    if not dry_run:
        from_head = [path for path in noise + platform if results[path][2] == "head"]
        lock = index_lock(root)
        if from_head and lock.exists():
            sys.exit(
                f"validation gate: {lock} exists, so git cannot put back the {len(from_head)} file(s) that moved"
                " only in noise; nothing was put back. If no git process is running, remove it and rerun"
                " `python3 validation/scripts/compare_validation_reports.py . --gate`."
            )
        if from_head:
            restored = subprocess.run(
                ["git", "restore", "--source=HEAD", "--worktree", "--pathspec-from-file=-", "--pathspec-file-nul"],
                cwd=root,
                input="\0".join(from_head).encode(),
                capture_output=True,
            )
            if restored.returncode:
                sys.exit(
                    f"validation gate: `git restore` could not put back the {len(from_head)} file(s) that moved only"
                    f" in noise: {restored.stderr.decode(errors='replace').strip()}"
                )
        for path in noise + platform:
            if results[path][2] == "begin":
                shutil.copyfile(before / path, root / path)
    print(
        f"validation gate: {len(noise)} file(s) differed in timing or machine fields only"
        + (" and were put back" if not dry_run else " (dry run: left as they are)")
        + f"; {len(substantive)} moved in substance"
    )
    if kept:
        studies = sorted({study_of(path) for path in kept})
        print(
            f"validation gate: {len(kept)} file(s) that moved only in noise were kept with their study, which"
            f" moved in substance: {', '.join(studies)}"
        )
    if platform:
        largest = max((relative_move(m) for path in platform for m in results[path][1] if numeric_move(m)), default=0.0)
        print(
            f"validation gate: {len(platform)} file(s) moved only in numbers on {evidence_platform.current()}, off the"
            f" evidence platform {evidence_platform.recorded(root)}; largest relative change {largest:.2e}"
            + (" (put back)" if not dry_run else " (dry run: left as they are)")
        )
        for path in platform:
            moved = results[path][1]
            numbers = [m for m in moved if numeric_move(m)]
            if moved:
                largest = f", largest {max(relative_move(m) for m in numbers):.2e}" if numbers else ""
                print(f"  {path}: {len(moved)} leaves ({len(moved) - len(numbers)} digests or sentences){largest}")
            else:
                print(f"  {path}: follows its study")
    for path in substantive:
        print_moved(path, results[path][1], show)
    if substantive:
        sys.exit(
            f"\nvalidation gate: {len(substantive)} file(s) moved in substance. The committed evidence is"
            " not what the engine computes now: commit the change it shows, or fix its cause."
        )


def off_evidence_platform(root):
    """Whether this run is off the platform the evidence is recorded on; a tree that declares none
    holds every platform to the bits."""
    if not (root / evidence_platform.DECLARATION).exists():
        return False
    return not evidence_platform.on_evidence_platform(root)


# A string that hashes numbers, and a number written into a sentence: off the evidence platform these
# move with the numbers they are made of.
HASH_KEY = re.compile(r"(hash|sha256|fingerprint)[^/]*$")
HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def platform_move(move):
    """A moved leaf that is the platform's math library at work: a number, a digest of numbers, or a
    sentence whose words are unchanged and only its numbers moved."""
    key, old, new = move
    if numeric_move(move):
        return True
    if isinstance(old, str) and isinstance(new, str):
        if HASH_KEY.search(key) and HEX_DIGEST.match(old) and HEX_DIGEST.match(new):
            return True
        return NUMBER.sub("#", old) == NUMBER.sub("#", new)
    return False


def numeric_move(move):
    _, old, new = move
    numeric = (int, float)
    return (isinstance(old, numeric) and isinstance(new, numeric)
            and not isinstance(old, bool) and not isinstance(new, bool))


def relative_move(move):
    _, old, new = move
    scale = max(abs(old), abs(new))
    return 0.0 if scale == 0 or math.isnan(scale) else abs(new - old) / scale


def read_against(root, rev, path_filter, rtol, show):
    changed = subprocess.run(
        ["git", "diff", "--name-only", rev, "--", path_filter],
        cwd=root, capture_output=True, text=True, check=True).stdout.split()
    reports = [name for name in changed if name.endswith(".json")]
    other = [name for name in changed if not name.endswith(".json")]

    substantive, noise_only, unreadable = [], [], []
    for name in reports:
        path = root / name
        old_bytes = committed_blob(root, rev, name)
        if old_bytes is None or not path.exists():
            substantive.append((name, [("(file)", "added" if path.exists() else "removed", "")]))
            continue
        try:
            moved = moved_leaves(json.loads(old_bytes.decode()), json.loads(path.read_text()), rtol)
        except json.JSONDecodeError:
            unreadable.append(name)
            continue
        (substantive if moved else noise_only).append((name, moved))

    print(f"{len(reports)} JSON reports differ from {rev} under {path_filter}: "
          f"{len(substantive)} in substance, {len(noise_only)} in timing/hardware fields only"
          + (f", {len(unreadable)} unreadable" if unreadable else "")
          + (f"; {len(other)} non-JSON files also differ" if other else ""))
    for name, moved in substantive:
        print_moved(name, moved, show)
    if noise_only:
        print("\nTiming/hardware only (safe to revert):")
        for name, _ in noise_only:
            print(f"  {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--path", default="validation")
    parser.add_argument("--show", type=int, default=6, help="leaves to print per file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--begin", action="store_true", help="record the tree a validation run starts from")
    mode.add_argument("--gate", action="store_true", help="fail on what the run moved in substance")
    parser.add_argument("--dry-run", action="store_true", help="with --gate: classify, restore nothing")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.begin:
        begin(root)
    elif args.gate:
        gate(root, args.rtol, args.show, args.dry_run)
    else:
        read_against(root, args.rev, args.path, args.rtol, args.show)


if __name__ == "__main__":
    main()
