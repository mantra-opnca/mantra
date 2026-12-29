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
  - a profile read by Lua hooks, and a scheduler-less site;
  - a profile written in Lua, its resources reaching the manager, and answers that submit nothing.

  `crates/mantra-jobs/tests/state.rs` holds the state table. `crates/mantra-sites`' own tests
  hold the templates and the Lua sandbox: no `io`, `os`, `require`, `load` or `dofile`, an
  instruction budget and a memory limit. `crates/mantra-tui/tests/remote.rs` runs the same
  lifecycle from the workspace.
- **On demand** (`just on-demand remote-slurm`, needs Docker here, or on another machine under
  `DOCKER_HOST=ssh://NAME`): a container with Slurm (one node,
  munge) and sshd. The site's `mantra` is built inside it from `git archive` of the committed
  revision. One fit runs through `mantra job submit --profile`, `job sync` and `job retrieve`
  under four profiles:
  - Slurm read by a pattern and a status table;
  - Slurm read by the Lua hooks in `docker/hooks.lua`;
  - the same Slurm described by one Lua file, `fixtures/slurm_ssh.lua` with this container's
    address, whose functions choose the partition, processors and time limit;
  - the same site with no manager.

  Each result is compared byte for byte with the same command run directly at the site, and its
  estimates with this machine's run, which is another platform. Then the faults a real site
  gives: a key the site does not accept, a port nothing listens on, a job held in Slurm's queue
  and withdrawn, and a running Slurm job cancelled.

## Runs

<!-- runs:start -->
Revision `32d0b90f88e8`; the site a `linux/x86_64` container on another machine. Rendered from [`reports/remote_slurm.json`](reports/remote_slurm.json) by `validation/scripts/render_remote_execution.py`.

| Profile | Site check | Submission | Observations (state:raw) | Job | Estimates identical to the site's direct run | Largest relative difference to this machine's run |
|---|---|---|---|---|---|---:|
| slurm (pattern and table) | usable | acknowledged (id 1) | absent: | completed | yes | 0.0e+00 |
| slurm (Lua hooks) | usable | acknowledged (id 2) | ended:the exit record was retrieved, queued:PD | completed | yes | 0.0e+00 |
| no manager (direct) | usable | acknowledged | ended:the exit record was retrieved | completed | yes | 0.0e+00 |
| slurm (one Lua file) | usable | acknowledged (id 3) | ended:the exit record was retrieved, running:R | completed | yes | 0.0e+00 |

| Profile | Resources its function chose | What Slurm says of the job |
|---|---|---|
| slurm (one Lua file) | queue batch, cpus 1, time_limit_minutes 60 | TimeLimit=01:00:00, Partition=batch, CPUs/Task=1, Comment=fit |
<!-- runs:end -->

## Faults at a real site

<!-- faults:start -->
| Fault | Outcome | What was said |
|---|---|---|
| a key the site does not accept | submission refused, job failed | Error: the site refused the job: while staging: the site refused the credentials: mantra@127.0.0.1: Permission denied (publickey,password). (authentication is the transport's own: renew the key, ticket or agent and try again) |
| a port nothing listens on (site check) | transport failed, staging root skipped | the site was not reached: ssh: connect to host 127.0.0.1 port 2299: Connection refused |
| a job held in Slurm's queue, cancelled | site said PENDING (queued); job cancelled | warning: the cancellation is requested here; warning: and at the site, where the supervisor ends the command; warning: withdrawn from slurm's queue |
| a running Slurm job cancelled | job cancelled (states seen: cancelled); exit record cancelled: True | the exit record was retrieved |
<!-- faults:end -->

A lost acknowledgement, a misleading completion, an unmapped status and a copy cut short are
not produced against the container. A real network does not drop on cue, so those are the
contract tests' stand-ins, every commit.
