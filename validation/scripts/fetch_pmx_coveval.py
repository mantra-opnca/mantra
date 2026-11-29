"""Fetch the PMX-CovEval benchmark (issue #318, Stage 8) at its pinned commit into a git-ignored cache.

Upstream is `sanofi-public/PMX-CovEval` (MIT). Nothing of it is committed here: this script checks out
the files the port reads, sparsely and at the commit `validation/pmx_coveval/pin.json` names, into
`.cache/pmx_coveval/<commit>`, then checks every file against its recorded SHA-256 and refuses a
mismatch, an extra file or a missing one. Upstream is never modified.

    python3 validation/scripts/fetch_pmx_coveval.py .                     # fetch (if absent) and verify
    python3 validation/scripts/fetch_pmx_coveval.py . --source PATH       # clone from a local mirror
    python3 validation/scripts/fetch_pmx_coveval.py . --write-pin         # record the hashes (once)

Upstream's reference results (`benchmark.csv`: COSSAC and covSAMBA on every scenario) were deleted at
`b7e52e80` as corrupted and the promised fixed file never landed; the two versions earlier commits held
are read from the same clone into `.cache/pmx_coveval/historical/<commit>/` and checked against their
recorded SHA-256 too (`HISTORICAL`). They are a withdrawn file, read as such (docs/postre.md section 11).

`--source` may be any git URL or path holding the pinned commit (default: the upstream URL, or the
`PMX_COVEVAL_SOURCE` environment variable). `--write-pin` records the hashes of what the pinned commit
holds and is only for creating the pin; a later change to the file set is a reviewed edit of it.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

UPSTREAM = "https://github.com/sanofi-public/PMX-CovEval.git"
COMMIT = "4ace651bed2225fa2ba6f18bb4dab51623166261"
# Files only earlier commits hold, read from the same clone: upstream's withdrawn reference results.
HISTORICAL = {
    "580a70e6fd9a6c1b18c5387b3d7fdfc375a4d374": ["benchmark.csv"],
    "5b624c49a6895c0ec30776177f1883fa55512535": ["benchmark.csv"],
}
# What the port reads. BM_Monolix (670 MB of Monolix projects, no results) and the appendix's plots
# are left out.
SPARSE = [
    "/LICENSE",
    "/README.md",
    "/scenario_table.csv",
    "/datasets/",
    "/BM_NONMEM/",
    "/EBEs/",
    "/appendix/ind_params/",
    "/appendix/FM_NONMEM/",
    "/appendix/BM_NONMEM_runs_minimization_check.csv",
    "/appendix/FM_NONMEM_runs_minimization_check.csv",
]


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def checkout(source, target):
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    git("clone", "--quiet", "--no-checkout", "--filter=blob:none", source, str(partial))
    git("sparse-checkout", "set", "--no-cone", *SPARSE, cwd=partial)
    git("checkout", "--quiet", COMMIT, cwd=partial)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=partial, check=True, capture_output=True,
                          text=True).stdout.strip()
    if head != COMMIT:
        sys.exit(f"pmx_coveval: checked out {head}, not the pinned {COMMIT}")
    partial.rename(target)


def listing(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and ".git" not in p.relative_to(root).parts)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_dir(root):
    return Path(root).resolve() / ".cache" / "pmx_coveval" / COMMIT


def historical_dir(root):
    return Path(root).resolve() / ".cache" / "pmx_coveval" / "historical"


def historical(root, checkout, pin):
    """The withdrawn files earlier commits held, verified against the pin; `{commit: {path: Path}}`."""
    out = {}
    for commit, paths in HISTORICAL.items():
        for name in paths:
            path = historical_dir(root) / commit / name
            if not path.exists():
                blob = subprocess.run(["git", "show", f"{commit}:{name}"], cwd=checkout, check=True,
                                      capture_output=True).stdout
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
            expected = pin.get("historical", {}).get(commit, {}).get(name)
            if expected is not None and digest(path) != expected:
                sys.exit(f"pmx_coveval: {path} does not match pin.json's SHA-256")
            out.setdefault(commit, {})[name] = path
    return out


def ensure(root, source=None):
    """The verified checkout's directory, fetched first if absent."""
    target = cache_dir(root)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        checkout(source or os.environ.get("PMX_COVEVAL_SOURCE") or UPSTREAM, target)
    pin = json.loads((Path(root) / "validation" / "pmx_coveval" / "pin.json").read_text())
    if pin["commit"] != COMMIT:
        sys.exit(f"pmx_coveval: pin.json names {pin['commit']}, this script {COMMIT}")
    files = listing(target)
    expected = pin["files"]
    missing = sorted(set(expected) - set(files))
    extra = sorted(set(files) - set(expected))
    wrong = [name for name in files if name in expected and digest(target / name) != expected[name]]
    if missing or extra or wrong:
        sys.exit(f"pmx_coveval: the checkout at {target} does not match pin.json: "
                 f"{len(missing)} missing {missing[:3]}, {len(extra)} extra {extra[:3]}, "
                 f"{len(wrong)} with another SHA-256 {wrong[:3]}")
    missing_historical = [f"{c}:{n}" for c, names in HISTORICAL.items() for n in names
                          if n not in pin.get("historical", {}).get(c, {})]
    if missing_historical:
        sys.exit(f"pmx_coveval: pin.json records no SHA-256 for {missing_historical}")
    historical(root, target, pin)
    return target


def write_pin(root, source):
    target = cache_dir(root)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        checkout(source or os.environ.get("PMX_COVEVAL_SOURCE") or UPSTREAM, target)
    license_text = (target / "LICENSE").read_text()
    pin = {
        "schema_version": "mantra.pmx-coveval-pin/v1",
        "issue": 318,
        "upstream": UPSTREAM,
        "commit": COMMIT,
        "license": "MIT",
        "license_text": license_text,
        "sparse_paths": SPARSE,
        "notes": [
            "Upstream's benchmark.csv (COSSAC and covSAMBA on every scenario) was deleted as corrupted at b7e52e80 and the promised fixed file never landed (main is still this commit). The versions 580a70e6 and 5b624c49 held are recorded under `historical` and read as a withdrawn file: their selection metrics, iRSE50 and times agree row for row; their concentration rMPE/rRMSE differ in every row, BIC in 9 and the AUC_ss metrics in up to 50, and those columns are not read. No NONMEM output (.lst/.ext) is published.",
            "BM_Monolix (Monolix projects, no results) and the appendix's figures are not fetched.",
        ],
        "files": {name: digest(target / name) for name in listing(target)},
        "historical": {commit: {name: digest(path) for name, path in names.items()}
                       for commit, names in historical(root, target, {}).items()},
    }
    out = Path(root) / "validation" / "pmx_coveval" / "pin.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(pin, indent=1) + "\n").encode())
    print(f"wrote {out} ({len(pin['files'])} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--source", help="git URL or path holding the pinned commit")
    parser.add_argument("--write-pin", action="store_true")
    args = parser.parse_args()
    if args.write_pin:
        write_pin(args.root, args.source)
    target = ensure(args.root, args.source)
    print(f"pmx_coveval: {target} matches pin.json")


if __name__ == "__main__":
    main()
