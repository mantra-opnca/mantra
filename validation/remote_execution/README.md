# Remote execution through a site's job manager (issue #189, Stage 4)

`docs/remote-execution.md` is the contract. A job runs at another site through the site's own
job manager. It is staged there and run by the same supervisor, and its records come back. A site
is described by an execution profile with no secret in it. An uncertain submission is resolved
by asking the manager, never by submitting again, and what the site says is never read as an
outcome until the job's exit record is back.

Two layers of evidence:

- **Every commit**: `crates/mantra-cli/tests/remote_jobs.rs` runs the lifecycle against a site
  that is this machine, behind a stand-in transport that fails the way `ssh` fails and a small
  batch manager with a queue and its own ways of misleading. The cases are:
  - a site check, passing and with refused credentials;
  - the whole lifecycle, with its result equal to the same command run here;
  - a queued job withdrawn, and an unreachable site;
  - credentials refused at submission;
  - a lost acknowledgement resolved by name, with one job at the manager;
  - completion reported before the exit record, and an unmapped word;
  - a copy cut short and a bundle changed at the site;
  - a profile read by Lua hooks, and a scheduler-less site.

  `crates/mantra-jobs/tests/state.rs` holds the state table. `crates/mantra-sites`' own tests
  hold the templates and the Lua sandbox: no `io`, `os`, `require`, `load` or `dofile`, an
  instruction budget and a memory limit. `crates/mantra-tui/tests/remote.rs` runs the same
  lifecycle from the workspace.
- **On demand** (`just on-demand remote-slurm`, needs Docker): a container with Slurm (one node,
  munge) and sshd. The site's `mantra` is built inside it from `git archive` of the committed
  revision. One fit runs through `mantra job submit --profile`, `job sync` and `job retrieve`
  under three profiles:
  - Slurm read by a pattern and a status table;
  - Slurm read by the Lua hooks in `docker/hooks.lua`;
  - the same site with no manager.

  Each result is compared byte for byte with the same command run directly at the site, and its
  estimates with this machine's run, which is another platform. Then the faults a real site
  gives: a key the site does not accept, a port nothing listens on, a job held in Slurm's queue
  and withdrawn, and a running Slurm job cancelled.

## Runs

<!-- runs:start -->
Not run yet: `just on-demand remote-slurm` writes [`reports/remote_slurm.json`](reports/remote_slurm.json).
<!-- runs:end -->

## Faults at a real site

<!-- faults:start -->
Not run yet: `just on-demand remote-slurm` writes [`reports/remote_slurm.json`](reports/remote_slurm.json).
<!-- faults:end -->

A lost acknowledgement, a misleading completion, an unmapped status and a copy cut short are
not produced against the container. A real network does not drop on cue, so those are the
contract tests' stand-ins, every commit.
