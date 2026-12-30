#!/bin/zsh
# Issue #502: build times and binary sizes around the contracted adjoint's widths, as
# validation/contracted_adjoint_width/protocol.json declares them. Run from the repository root:
#
#     validation/scripts/contracted_adjoint_width_build.sh before|after
#
# `before` is run at the protocol's commit (b6c4b298a), `after` at the tree under study. Each writes
# target/contracted_adjoint_width/LABEL/build.jsonl and keeps the example it built beside it. A rebuild
# is what `cargo build` takes after contracted_adjoint.rs is touched: three times each in the heavy
# profile, once for the release binary.
set -u
LABEL=$1
OUT=target/contracted_adjoint_width/$LABEL
mkdir -p $OUT
LOG=$OUT/build.jsonl
: > $LOG
F=crates/mantra-engine/src/contracted_adjoint.rs
t() {
  local name=$1; shift
  local s=$(python3 -c 'import time;print(time.time())')
  "$@" >> $OUT/cargo.log 2>&1
  local rc=$?
  local e=$(python3 -c 'import time;print(time.time())')
  echo "{\"what\":\"$name\",\"seconds\":$(python3 -c "print(round($e-$s,2))"),\"exit\":$rc,\"load\":\"$(sysctl -n vm.loadavg)\"}" >> $LOG
}
t heavy_example cargo build --profile heavy -p mantra-kernel-jit --example contracted_adjoint_cost
cp target/heavy/examples/contracted_adjoint_cost $OUT/contracted_adjoint_cost
t heavy_cli_first cargo build --profile heavy -p mantra-cli
for i in 1 2 3; do touch $F; t heavy_engine_$i cargo build --profile heavy -p mantra-engine; done
for i in 1 2 3; do touch $F; t heavy_cli_$i cargo build --profile heavy -p mantra-cli; done
stat -f '{"what":"heavy_binary_bytes","bytes":%z}' target/heavy/mantra >> $LOG
# The release profile (thin LTO, one codegen unit) takes about ten minutes a rebuild, so it is timed once:
# the whole binary after the touch.
touch $F; t release_cli_1 cargo build --release -p mantra-cli
stat -f '{"what":"release_binary_bytes","bytes":%z}' target/release/mantra >> $LOG
