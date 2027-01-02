#!/usr/bin/env bash
# Runs `release_checks.sh` on Enterprise Linux 8, whose glibc is 2.28, the oldest MANTRA supports
# (issue #518). Needs Docker and the runner's `uv`. Usage: release_checks_el8.sh BINARY [VERSION]
set -euo pipefail
image=almalinux@sha256:768bedc30fe0a536adb0a65d2eddb7caad364e514fbddd0ae9e026975f590342
docker run --rm --volume "$PWD:/mantra:ro" --volume "$(command -v uv):/usr/local/bin/uv:ro" \
  --workdir /mantra "$image" bash -c '
    set -euo pipefail
    ldd --version | head -1
    uv python install --quiet 3.12
    # `smoke.sh` takes the first `python3` it finds, and the image has none.
    ln -s "$(uv python find 3.12)" /usr/local/bin/python3
    bash .github/scripts/release_checks.sh "$@"' bash "$@"
