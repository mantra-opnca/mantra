"""Issue #448, arm B: the EB-VAE of Baaz et al. (doi:10.1002/psp4.70280), the authors' own program.

Nothing here reimplements the model. The authors' repository is cloned outside this one at a pinned
commit, run unmodified in its own `uv` environment, and its metrics are recomputed here from the raw
predictions and from R's `Theoph`.

    prepare   clone both pinned commits, build the environment, write the data file
    pilot     run splits 0..N-1 of the later commit (`run_all`)
    probe-tag run the paper tag's clinical script with every training loop capped at 2 epochs, to
              see whether the script reaches its metric (its numbers mean nothing)
    manifest  the 100 splits' subject IDs, by the authors' rule, without training anything
    recompute the metrics of a run directory, independently

The authors' code runs only after its hash is checked. Test scores are the authors' protocol's own;
no MANTRA result is scored here.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPOSITORY = "https://github.com/FraunhoferChalmersCentre/neuralODEpopulation"
PAPER_TAG = "b960138458a2281c1dc3c28a9016cbbb4d958aef"
LATER = "b4cad610bcdcd1026b58ef40d2a92150ea82411f"
REQUIREMENTS = ("torch==2.16.0", "torchdiffeq==0.2.5", "numpy==2.5.5", "pandas==3.1.2",
                "scipy==1.18.1", "scikit-learn==1.10.0", "matplotlib==3.11.2", "tqdm==4.70.2",
                "openpyxl==3.1.5")
MODULE = "experiments.psp4.main_clinical_data.theophylline_truncation"
HIDDEN, SPLITS, SEED = 3, 100, 1

# Runs the tag's script as it is, with its library's training loop capped.
PROBE = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import lib.utils.utils_training as training
original = training.train_loop_model
def capped(*args, **kwargs):
    if "n_epochs" in kwargs:
        kwargs["n_epochs"] = 2
    else:
        args = args[:8] + (2,) + args[9:]
    return original(*args, **kwargs)
training.train_loop_model = capped
runpy.run_path(sys.argv[1] + "/scripts/main_clinical_data.py", run_name="__main__")
"""

MANIFEST = """
import json, sys, torch
ids = json.loads(sys.argv[1])
out = []
for split in range(int(sys.argv[2])):
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(int(sys.argv[3]) + split))
    order = [ids[i] for i in order.tolist()]
    out.append({"split": split, "train": order[:9], "test": order[9:12]})
print(json.dumps(out))
"""


def sh(argv, cwd=None, env=None, check=True, **kwargs):
    return subprocess.run([str(a) for a in argv], cwd=cwd, env=env, check=check, text=True, **kwargs)


def python(work):
    return Path(work) / "env/bin/python"


def theoph(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def prepare(work, theoph_csv):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "repo").exists():
        sh(["git", "clone", "-q", REPOSITORY, work / "repo"])
        sh(["git", "-C", work / "repo", "checkout", "-q", PAPER_TAG])
        sh(["git", "-C", work / "repo", "worktree", "add", "-q", work / "later", LATER])
    for folder, commit in (("repo", PAPER_TAG), ("later", LATER)):
        head = sh(["git", "-C", work / folder, "rev-parse", "HEAD"], stdout=subprocess.PIPE).stdout
        changed = sh(["git", "-C", work / folder, "diff", "--stat", "HEAD"],
                     stdout=subprocess.PIPE).stdout
        if head.strip() != commit or changed:
            raise SystemExit(f"{work / folder} is not an unmodified checkout of {commit}")
    if not python(work).exists():
        sh(["uv", "venv", "-q", "--python", "3.12", work / "env"])
        sh(["uv", "pip", "install", "-q", "--python", python(work), *REQUIREMENTS])
    sh([python(work), "scripts/data/make_theophylline.py", Path(theoph_csv).resolve()],
       cwd=work / "later")
    made = (work / "later/data/theophylline/theophylline.csv").read_text().splitlines()
    # The tag reads a file it does not ship, with a covariate column no source describes. Zero is
    # what the later commit uses when the column is absent.
    target = work / "repo/lib/data/theophylline_data_formatted.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(("\n".join([made[0] + ";COV_IND"] + [r + ";0" for r in made[1:]]) + "\n").encode())


def pilot(work, run_dir, splits, workers):
    """(exit code, seconds). `run_all` gives each split one thread and one seed."""
    start = time.monotonic()
    done = sh([python(work), "-m", f"{MODULE}.run_all", "--n-splits", splits, "--workers", workers,
               "--run-dir", Path(run_dir).resolve()], cwd=Path(work) / "later", check=False)
    return done.returncode, time.monotonic() - start


def probe_tag(work):
    repo = (Path(work) / "repo").resolve()
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1")
    done = sh([python(work), "-c", PROBE, repo], cwd=repo, env=env, check=False,
              capture_output=True)
    lines = done.stderr.strip().splitlines()
    frames = [s.strip() for s in lines if s.strip().startswith("File ") and "/repo/" in s]
    return {"commit": PAPER_TAG, "returncode": done.returncode, "error": lines[-1] if lines else "",
            "raised_in": frames[-1].split("/repo/")[-1].replace('"', "") if frames else None,
            "epochs_per_loop": 2}


def manifest(work, rows):
    ids = sorted({int(r["Subject"]) for r in rows})
    done = sh([python(work), "-c", MANIFEST, json.dumps(ids), SPLITS, SEED], stdout=subprocess.PIPE)
    return json.loads(done.stdout)


# The splits whose held-out scores were read before the plan was reviewed.
SEEN = (0, 1)
# The article's value and how close the rule calls agreement: 15% of an error, 0.03 of an R squared.
ARTICLE = {"pooled_median_absolute_prediction_error": (0.42, 0.15), "trimmed_mean_squared_error": (0.40, 0.15),
           "trimmed_r2": (0.88, 0.03)}


def recompute(run_dir, rows, requested):
    """The authors' summary from their raw predictions, with the observations taken from R's data
    and not from their file. A split without a complete result stays in the count as failed."""
    curves = {}
    for r in rows:
        if float(r["Time"]) > 0:
            curves.setdefault(int(r["Subject"]), []).append((float(r["Time"]), float(r["conc"])))
    by_split, failed, worst = {}, [], 0.0
    for split in range(requested):
        folder = Path(run_dir) / f"splits/split_{split:03d}"
        if not (folder / "worker_complete.json").is_file():
            failed.append(split)
            continue
        with open(folder / "withheld_predictions.csv", newline="") as f:
            predictions = list(csv.DictReader(f))
        assigned = json.loads((folder / "worker_complete.json").read_text())
        expected = [(s, t, y) for s in assigned["test_subject_ids"]
                    for t, y in sorted(curves[s])[-HIDDEN:]]
        if len(predictions) != len(expected):
            raise SystemExit(f"split {split}: {len(predictions)} predictions, not {len(expected)}")
        for p, (subject, t, y) in zip(predictions, expected, strict=True):
            if int(p["subject_id"]) != subject or abs(float(p["time"]) - t) > 1e-4:
                raise SystemExit(f"split {split}: a prediction is not at its subject's last times")
            worst = max(worst, abs(float(p["observed"]) - y))
            by_split.setdefault(split, []).append((y, float(p["predicted"])))
    values = {split: np.array(kept) for split, kept in by_split.items()}
    unseen = {split: v for split, v in values.items() if split not in SEEN}
    return {
        "requested_splits": requested, "failed_splits": failed, "predictions": sum(map(len, values.values())),
        "largest_difference_of_an_observation_from_R": worst, **metrics(list(values.values())),
        "agreement": agreement(list(values.values())) if len(values) > len(SEEN) else None,
        "agreement_without_the_pilot_splits": agreement(list(unseen.values())) if unseen else None,
        "observed_and_predicted": {split: v.tolist() for split, v in values.items()}}


def metrics(splits):
    """The authors' pooled metrics of a list of splits, each its `[observed, predicted]` rows."""
    observed, predicted = np.concatenate(splits).T
    error = np.abs(observed - predicted)
    keep = np.argsort(error, kind="stable")[:max(1, len(error) - math.ceil(0.05 * len(error)))]
    r_squared = lambda o, p: float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))  # noqa: E731
    by_split = [np.abs(s[:, 0] - s[:, 1]) for s in splits]
    return {
        "pooled_median_absolute_prediction_error": float(np.median(error)),
        "median_split_mean_absolute_error": float(np.median([e.mean() for e in by_split])),
        "median_split_median_absolute_error": float(np.median([np.median(e) for e in by_split])),
        "pooled_mean_squared_error": float(np.mean(error ** 2)),
        "pooled_r2": r_squared(observed, predicted),
        "trimmed_mean_squared_error": float(np.mean(error[keep] ** 2)),
        "trimmed_r2": r_squared(observed[keep], predicted[keep])}


def agreement(splits):
    """The frozen rule of `predeclared.json`: the article's value lies in the 95% interval from
    redrawing whole splits, or close to the recomputed value."""
    rng, found = np.random.default_rng(1), metrics(splits)
    redrawn = [metrics([splits[k] for k in rng.integers(len(splits), size=len(splits))]) for _ in range(2000)]
    out = {}
    for name, (article, close) in ARTICLE.items():
        low, high = np.quantile([m[name] for m in redrawn], [0.025, 0.975])
        near = abs(found[name] - article) <= close * (1 if name == "trimmed_r2" else found[name])
        out[name] = {"article": article, "recomputed": found[name], "interval_95": [float(low), float(high)],
                     "inside": bool(low <= article <= high), "close": bool(near),
                     "agrees": bool(low <= article <= high or near)}
    return out


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "pilot", "probe-tag", "manifest", "recompute"))
    parser.add_argument("--work", required=True, help="a directory outside this repository")
    parser.add_argument("--theoph", required=True, help="R's datasets::Theoph as CSV")
    parser.add_argument("--run-dir")
    parser.add_argument("--splits", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.work, args.theoph)
    elif args.step == "pilot":
        code, seconds = pilot(args.work, args.run_dir, args.splits, args.workers)
        print(json.dumps({"returncode": code, "seconds": seconds}))
        return code
    elif args.step == "probe-tag":
        print(json.dumps(probe_tag(args.work), indent=1))
    elif args.step == "manifest":
        print(json.dumps(manifest(args.work, theoph(args.theoph))))
    else:
        print(json.dumps(recompute(args.run_dir, theoph(args.theoph), args.splits), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
