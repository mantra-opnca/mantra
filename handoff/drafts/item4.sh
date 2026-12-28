cd /Users/jprybylski/mantra-wt-events
f='^test result|FAILED|panicked|^error|Running|assert'
cargo test -p mantra-engine --lib -- a_truncated_window occasion lumped switch_jumps model_event 2>&1 | grep -E "$f"
T=$(ls crates/mantra-engine/tests | grep -E "model_event|occasion|lumped" | sed 's/\.rs$//' | sed 's/^/--test /' | tr '\n' ' ')
cargo test -p mantra-engine $T --no-fail-fast 2>&1 | grep -E "$f"
cargo test -p mantra-model --test model_events_compile 2>&1 | grep -E "$f"
cargo test -p mantra-fit --lib -- occasion_replicas expectation 2>&1 | grep -E "$f"
cargo test -p mantra-fit --test occasion_em_stages --test model_event_stages --test model_events_fit 2>&1 | grep -E "$f"
cargo clippy -p mantra-model -p mantra-engine -p mantra-fit --all-targets -- -D warnings 2>&1 | tail -30
echo DONE
