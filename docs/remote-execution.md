# Remote execution through a site's own job manager

Issue #189, Stage 4. A job can run at another site, through the job manager and the access
arrangements the site already has, from the CLI, R and the workspace alike. MANTRA ships no
scheduler and no queue. A site is described by an **execution profile**, and the job contract
(`docs/job-contract.md`) is unchanged: a remote job is the same job directory, staged at the site
and run there by the same supervisor, its records mirrored back. The code is
`crates/mantra-sites`; only the CLI reaches it (`only_the_cli_reaches_the_execution_sites_and_their_lua`).

## 1. The execution profile

`mantra.execution-profile/v1alpha1` (`schemas/execution-profile.schema.json`; the example is
`validation/remote_execution/fixtures/slurm_ssh.profile.json`):

- `transport`: `local`, commands run here by `sh -c` (a site that is this machine); or `command`,
  an argument vector that runs one shell command at the site, as `ssh` takes it, with
  `unreachable_exit` (255 by default, `ssh`'s) the status that means the transport failed rather
  than the command. Authentication is the transport's own: keys, an agent, a Kerberos ticket, an
  institutional wrapper. **No secret is ever a field**; a word in `argv` that looks like a
  credential is refused by name.
- `site`: `staging_root` (absolute; one directory per job id under it), `mantra` (the executable
  at the site), `environment` (shell lines run before the job: modules, variables) and
  `timeout_seconds` (one call to the site; past it the site is unreachable).
- `manager`: `direct`, no manager (the supervisor is started in the background at the site and
  the job's own records are its status); or `batch`, command templates with `{script}`,
  `{job_id}`, `{remote_dir}` and `{manager_id}`, each value quoted for the shell: `submit`, a
  `submit_id_pattern` whose first group is the manager's id, `status` with a `status_map` from the
  manager's first word to `queued`, `running`, `ended`, `absent` or `unknown`
  (`empty_status_is_absent` for a manager that answers nothing for a job it forgot), and the
  optional `cancel` (withdraw a queued job), `find` (the ids of the jobs named `{job_id}`),
  `script_header` (`#SBATCH ...` lines) and `resubmit` (`every_seconds`,
  `give_up_after_seconds`: how long a job the manager did not take is offered again; needs
  `find`; section 4).
- `hooks`: a Lua file beside the profile, by its SHA-256 (section 3).

A profile may instead be **one Lua file** (`--profile site.lua`, section 3), wherever a JSON one is
taken. It resolves to this same contract and passes the same checks.

What a profile lets a job do is its **capabilities** (`submit`, `status`, `cancel_running`,
`logs`, `retrieve`, plus `cancel_queued` with a `cancel` template and `find` with a `find`
template). An operation a site lacks is refused by name, never approximated.

## 2. The lifecycle

| Command | Does |
|---|---|
| `mantra site check PROFILE` | `mantra.site-check/v1alpha1`: the transport reaches the site, the staging root is writable, the site's `mantra` is this version and runs `supervise-job`, each manager command is on the site's `PATH`, the hooks load; checks after a failed transport are `skipped`. Exit status failure unless every check passed |
| `mantra job submit --profile PROFILE -- COMMAND...` | writes the job directory here as any job, stages every input file at the site (each copy checked against its digest there), the request with its paths rewritten to the site's, and `run.sh` (the header, the environment, `exec mantra supervise-job --job-dir ...`), then submits `run.sh` under the job id as its name; writes `remote.json` |
| `mantra job sync JOB` | copies the job's records back (`supervisor.json`, `progress.jsonl`, the logs, `exit.json` last), carries a cancellation request to the site, asks the manager how the job stands and appends the observation, raw beside normalized, to `remote-status.jsonl` |
| `mantra job retrieve JOB` | copies the ended job's result to the result path the request names; a bundle must verify (`verify_run_bundle`) or it is kept beside the path as `.corrupt` and nothing is at the path; never writes over a path |
| `mantra job cancel JOB` | the `cancel` file here and at the site (the supervisor ends the command); a queued job is withdrawn from the manager where the profile can, and then the job is `cancelled` with an exit record saying it never started |
| `mantra job reconcile JOB` | for an uncertain submission (section 4): asks the manager for the job by its name |
| `mantra job status JOB` | the job's report, with `remote` and `remote_status` |

Every copy from the site is a snapshot: the file is copied at the site and its digest and bytes
are both of that copy, so a live feed still being appended arrives whole, and a copy that
arrives short is refused, never written in place.

## 3. Lua

Lua has two uses here: hooks beside a JSON profile (API version 1), and a whole profile in one file
(API version 2). Both run in one sandbox (`mantra-lua`).

### Hooks beside a JSON profile

Where a pattern and a table cannot say what a site's manager means, a profile may name a Lua
file. The host API is version 1 (`api_version = 1` in the file) and has three optional
functions: `parse_submit(stdout, stderr)` (the manager's id, or nil), `map_status(raw)` (one of
the normalized words) and `environment(job)` (shell lines before the job; `job.job_id`,
`job.command`, `job.remote_dir`). The hooks run in a Lua 5.4 state with `table`, `string`,
`math` and `utf8` only: no `io`, `os`, `package`, `require`, `debug`, `load`, `dofile` or
`loadfile`, so a hook reads no file, starts no process and reaches no network. It has 8 MiB of
memory and a budget of ten million instructions per call, and each answer is checked against the
API. A hook is a function of its arguments that reads a site's text. It can never become a
likelihood, a derivative or an optimizer callback, nor skip a check. This is a separate use of Lua
from issue #19's model macros (`docs/model-macros.md`), which expand a model before it is compiled.
A hooks file that is not the bytes the profile names is refused.

### A whole profile in Lua

`validation/remote_execution/fixtures/slurm_ssh.lua` is the example. The file sets
`api_version = 2`, a table `profile` with the fields of section 1 under the same names
(`schema_version` is filled in, `hooks` is refused), and any of these functions:

| Function | Answers |
|---|---|
| `parse_submit(stdout, stderr)`, `map_status(raw)` | as the hooks above |
| `resources(job)` | what this job asks for: `queue`, `cpus`, `memory_mb`, `time_limit_minutes` |
| `header(job)` | script lines after the table's `script_header` (`#SBATCH ...`) |
| `environment(job)` | shell lines after the table's `environment` |

- **What `job` holds:** `job_id`, `command`, `argv`, `remote_dir`, `threads` (the command's
  `--threads`), `subjects` and `records` (of the events among the inputs), `inputs`, `input_bytes`,
  and in `header` and `environment` the `resources` already answered. A fact that is not known is
  `nil`, never a guess.
- **Resources reach the manager through the template:** `submit` may name `{queue}`, `{cpus}`,
  `{memory_mb}` and `{time_limit_minutes}`. A template that names one the function did not give is
  refused, and nothing is submitted.
- **What the file resolved to stays with the job.** The job directory gets
  `execution-profile.json` (the typed settings) and the `run.sh` that was submitted, and
  `remote.json` records the file's digest, the resolved profile's digest and the resources.
  `mantra site check` prints the resolved profile.
- **The file is run again** by every later command on the job, and one that has changed since the
  submission is refused, as a changed JSON profile is.
- Settings cannot be computed from the time, the environment or chance: the sandbox has none, and
  `pairs` visits keys in a fixed order.

## 4. State, and what is never coerced

`remote.json` (`mantra.job-remote/v1alpha1`) holds the profile's name, path and digest, the
hooks' digest, for a Lua profile the resolved settings' digest and the job's resources, the adapter (`mantra-sites/<version>`), the site's description, the staged
directory, the manager and its id for the job, and the submission's outcome:

- `acknowledged`: the manager answered with the job's id;
- `refused`: the credentials were refused, or the site was unreachable while staging (nothing
  had reached the manager), or the manager did not take the job and, asked by its name, holds
  none (with no resubmission window left). The job is `failed`, with the reason;
- `not_accepted`: the manager did not take the job, holds none by its name, and the profile
  declares a `resubmit` window. The job is `submitted`, waiting for the site to take it;
- `uncertain`: the submission was sent and its answer was lost (a dropped connection, an output
  with no id). The job is `unknown`. It is **never submitted again on its own**: `job reconcile`
  asks the manager for the job by name. Found once, it is acknowledged with the manager's id.
  Not found, the submission is recorded as refused and nothing runs. Found several times, it is
  refused by name.

**A manager's refusal is not taken from its words.** An elastic site that starts compute
nodes as jobs arrive can answer `sbatch` or `qsub` with an error ("no queue can run this job",
SGE's "rejected", a node configuration "not available") for a job it will run once nodes are up.
Some wrappers answer with an error and queue the job anyway. So any answer that is not an
acknowledgement with an id (a non-zero exit, an id that does not read) is checked by asking the
manager for the job by its name, which is the job's unique id. Every attempt is kept in
`remote.json` with the manager's own answer.

- **Found:** the job is acknowledged and followed.
- **Not found, inside the `resubmit` window:** the job is `not_accepted`. Each `job sync` after
  `every_seconds` asks by name again and offers the job again under the same name only when the
  manager still holds none, so a job the manager took late is never offered twice. When the
  window closes, it is `refused`.
- **Not found, with no window:** `refused`.
- **The profile has no `find`, the question fails, or several jobs carry the name:** the outcome
  is `uncertain`, never `failed`.

A cancellation of a job not yet accepted ends it here, and it is not offered again.

Until the exit record is mirrored, the state is what the site says: `queued` is `submitted`,
`running` is `running` (`cancelling` with a request), and everything else is `unknown`. That
covers a manager reporting the job ended without its exit record at the site, a job the manager
no longer knows, an unreachable site and a word nobody mapped. Unknown connectivity is never read
as a success or a failure. Once mirrored, the exit record decides, whatever the site last said.
Retries are of observation and transfer only, never of a submission or of a scientific run.

A project attempt (`project submit`) is recorded by the project on this machine. A profile on a
project submission is refused by name; run the analysis at the site as a one-off job and ingest
its bundle.

## 5. Evidence

`crates/mantra-cli/tests/remote_jobs.rs`, every commit, runs the lifecycle against a site that is
this machine. A stand-in transport (`tests/fixtures/remote/fake-transport`) fails the way `ssh`
fails, and a small batch manager (`fakebatch`) has a queue and its own ways of misleading. The
tests cover:

- a site check, passing and with refused credentials;
- the whole lifecycle with the result equal to the same command run here;
- a queued job withdrawn, and an unreachable site;
- credentials refused at submission;
- a lost acknowledgement resolved by name, with one job at the manager;
- completion reported before the exit record, and an unmapped word;
- a copy cut short and a bundle changed at the site;
- a profile read by Lua hooks, and a scheduler-less (`direct`) site;
- a profile written in Lua: the queue and processors its function chose reaching the manager, the
  records it leaves, and five answers that submit nothing.

`validation/remote_execution/README.md` is the on-demand run against Slurm over ssh in a
container (`just on-demand remote-slurm`).
