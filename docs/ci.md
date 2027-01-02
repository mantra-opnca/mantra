# Continuous integration and releases

## What GitHub Actions runs

| Workflow | When | What |
|---|---|---|
| `ci.yml` | every pull request, and `main` | formatting and the consistency scripts, clippy, and a build with one fit, on Linux |
| `platforms.yml` | weekly and by hand | `just check` on Linux; the release binary built and checked on Linux (x64, arm64), macOS and Windows |
| `release.yml` | a `vX.Y.Z` tag, or by hand | the executables, each checked, then their manifest and the release |

`.github/scripts/release_checks.sh` checks a built executable from outside: one compile, simulation
and fit, then the quick tier of the example library against its recorded results. It compiles
nothing and needs only `uv`.

The Linux executables need glibc 2.28 or later (#518). `.github/scripts/build_linux.sh` builds them
in the `manylinux_2_28` image with the runner's Rust toolchain, `glibc_floor.sh` fails on a program
that asks for a newer glibc and names the symbols, and `release_checks_el8.sh` runs the checks on
Enterprise Linux 8, whose glibc is 2.28. Both images are pinned by digest. `platforms.yml` does the
same on GitHub's free runners; its `linux-binaries` scope runs the two Linux programs alone.

Five of the six executables are built on paid Blacksmith runners: both macOS, both Linux and
Windows x64. Windows arm64, the Intel macOS checks, signing and publishing run on GitHub's runners.
A manual run takes a `scope`: `all` rehearses the release and leaves a draft, `linux-windows` builds
and checks those four programs, and `intel-mac` does the same for the Intel macOS program alone.
The last two publish nothing. Every scope bills Blacksmith.

Pull request checks run no tests. A first `just check` on a hosted runner takes hours, against
minutes on a developer's machine, so run it before opening a pull request.

`just validation`, `just check-heavy`, `just coverage` and the execution-invariance recipes are run
by hand and never by GitHub Actions: they need hours, a quiet machine or a device. A green check
is not scientific validation evidence; that is what `validation/` records.

`just check-r`, `just check-agents` and `just adapter-check` cover the submodules; each
submodule's repository runs its own workflows.

## Changing `main`

Every change goes through a pull request. No approval is required; a direct push is refused.

## Releasing

1. Set `version` in the workspace `Cargo.toml`, update `Cargo.lock`, `CITATION.cff` and add the
   `CHANGELOG.md` section. Merge that pull request.
2. Run `release.yml` by hand. It builds everything and leaves a draft release,
   `rehearsal-vX.Y.Z`. Read its assets and delete it.
3. Tag the merged commit `vX.Y.Z` and push the tag. The tag must equal the workspace version. A
   published release is never changed; a fix is a new version.

The manifest is signed with an Ed25519 key held as the `MANTRA_RELEASE_SIGNING_KEY` secret of the
`release` environment. Its public half is `.github/release-key.pub.pem`, which consumers pin.
