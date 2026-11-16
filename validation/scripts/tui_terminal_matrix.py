#!/usr/bin/env python3
"""The terminal matrix of validation/tui/README.md (issue #189): the workspace's real-terminal rows
in tmux, kitty, iTerm2, Terminal.app and tmux over ssh.

    python3 validation/scripts/tui_terminal_matrix.py [ROOT] [--terminals tmux,kitty,...]

The over-ssh row runs in the remote-execution site's container (`validation/remote_execution/
docker`, the image `just remote-slurm` builds from the committed tree, with `mantra-ui` in it):
the container is started with a fresh key, the row's inputs are copied in, and tmux's shell is
an `ssh -t` into it. A terminal that is not installed, or whose image is not built, is reported
by the test as an error for that terminal, never skipped silently.
"""

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

IMAGE = "mantra-slurm-site"
CONTAINER = "mantra-tui-terminal-site"
PORT = 2223


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def ssh_argv(key):
    return ["ssh", "-p", str(PORT), "-i", str(key), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "mantra@127.0.0.1"]


def start_site(root, work):
    keys = work / "keys"
    keys.mkdir()
    run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(keys / "id")])
    shutil.copy(keys / "id.pub", keys / "authorized_keys")
    run(["docker", "rm", "-f", CONTAINER])
    started = run(["docker", "run", "-d", "--name", CONTAINER, "--hostname", "localhost",
                   "-p", f"{PORT}:22", "-v", f"{keys}:/keys:ro", IMAGE])
    if started.returncode != 0:
        raise SystemExit(f"the site image {IMAGE} did not start (run `just remote-slurm` first): {started.stderr.strip()}")
    ssh = ssh_argv(keys / "id")
    for _ in range(60):
        if run([*ssh, "true"]).returncode == 0:
            break
        time.sleep(1)
    else:
        raise SystemExit("the site's sshd did not answer")
    at = "/home/mantra/terminal-rows"
    files = {
        "golden_bundle": root / "validation/run-bundle/golden_bundle",
        "one_compartment_oral.model.json": root / "fixtures/one_compartment_oral.model.json",
        "one_compartment_oral.events.json": root / "fixtures/one_compartment_oral.events.json",
        "sparse_multidose_study_initial.model.json": root / "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
        "sparse_multidose_study.events.json": root / "validation/large_scale/fixtures/sparse_multidose_study.events.json",
    }
    stage = work / "stage"
    stage.mkdir()
    for name, source in files.items():
        (shutil.copytree if source.is_dir() else shutil.copy)(source, stage / name)
    # macOS tar writes a file's extended attributes as AppleDouble `._*` entries, which the site
    # would unpack beside each file: a bundle carrying them is refused as having untracked files.
    tar = subprocess.run(["tar", "--no-mac-metadata", "--no-xattrs", "-C", str(stage), "-cf", "-", "."],
                         capture_output=True, check=True, env=dict(os.environ, COPYFILE_DISABLE="1")).stdout
    subprocess.run([*ssh, f"mkdir -p {at}/scratch && tar -C {at} -xf -"], input=tar, check=True)
    return ssh, at


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--terminals", default="tmux,kitty,iterm2,terminal-app,tmux-ssh")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    env = dict(os.environ, MANTRA_TUI_TERMINALS=args.terminals)
    work = pathlib.Path(tempfile.mkdtemp(prefix="mantra-tui-matrix-"))
    try:
        if "tmux-ssh" in args.terminals.split(","):
            ssh, at = start_site(root, work)
            env["MANTRA_TUI_SSH"] = " ".join(ssh)
            env["MANTRA_TUI_SSH_ROOT"] = at
        test = subprocess.run(["cargo", "test", "--release", "-p", "mantra-tui", "--test", "terminal", "--",
                               "--ignored", "--nocapture"], cwd=root, env=env)
    finally:
        run(["docker", "rm", "-f", CONTAINER])
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(test.returncode)


if __name__ == "__main__":
    main()
