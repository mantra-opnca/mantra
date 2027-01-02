#!/usr/bin/env bash
# Builds a Linux program of a release against glibc 2.28 (issue #518): `cargo build` inside the
# manylinux_2_28 image, with the runner's own Rust toolchain and registry mounted, so the swap, the
# memory log and the caches of the job still apply. Usage: build_linux.sh CARGO_BUILD_ARGUMENT...
set -euo pipefail
case "$(uname -m)" in
  x86_64) image=quay.io/pypa/manylinux_2_28_x86_64@sha256:8b07e7e2192a5b19e30453e93b3e7298989f8f8170a1b067a4c997d94a721851 ;;
  aarch64) image=quay.io/pypa/manylinux_2_28_aarch64@sha256:b646bdac16619cbb3eb9aa48439b707942ec821a51803d12df3478cb1c2739cb ;;
  *) echo "no manylinux_2_28 image for $(uname -m)"; exit 1 ;;
esac
cargo_home=${CARGO_HOME:-$HOME/.cargo}
rustup_home=${RUSTUP_HOME:-$HOME/.rustup}
# The toolchain `rust-toolchain.toml` pins is installed here, by the runner's rustup.
rustc --version
mkdir -p "$cargo_home/registry" "$cargo_home/git" target
docker run --rm --user "$(id -u):$(id -g)" \
  --volume "$PWD:$PWD" --workdir "$PWD" \
  --volume "$cargo_home:$cargo_home" --volume "$rustup_home:$rustup_home" \
  --env HOME=/tmp --env CARGO_HOME="$cargo_home" --env RUSTUP_HOME="$rustup_home" \
  --env CARGO_BUILD_JOBS --env CARGO_INCREMENTAL --env CARGO_TERM_COLOR \
  "$image" bash -c 'export PATH="$CARGO_HOME/bin:$PATH"; ldd --version | head -1; cc --version | head -1; exec cargo build "$@"' bash "$@"
