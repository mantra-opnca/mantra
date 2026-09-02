# diffsol-solver-spike

Ephemeral spike crate for issue #4 (diffsol vs. pharmsol time-box). See
[`validation/solver-spike/README.md`](../../validation/solver-spike/README.md)
in the main repo for the decision this crate's output feeds.

Deliberately outside the root Cargo workspace (`[workspace] members = []`
below) so `just check` never depends on it — `diffsol` may or may not end up
adopted as a production dependency, and a spike shouldn't force that choice
on every contributor ahead of time. Not depended on by any production
MANTRA crate.

```sh
cargo test                                    # oracle/adapter/adjoint unit tests
cargo run --release --bin run_diffsol_spike -- /path/to/mantra
```
