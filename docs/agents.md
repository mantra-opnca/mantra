# Writing an agent for `mantra ui`

The terminal workspace (`mantra ui`, `docs/tui.md`) can ask an agent a question and show its answer
for review. This page is for someone writing such an agent. MANTRA owns the contract described
here; the agents MANTRA's authors keep live in the `mantra-agents` hub, which is the `agents/`
submodule (issue #335).

An agent is a program. It computes no science, changes no file and starts no job. It reads one
request and answers with a message and proposed workspace commands, which run only if the user
accepts them.

## The exchange

1. The user starts the workspace with `--agent CMD` (or `MANTRA_UI_AGENT=CMD`). `CMD` is a program
   and its arguments, split like a shell line. None is configured by default.
2. `@TEXT` (or `ask TEXT`) starts `CMD` once for that question. The program is given one
   `mantra.ui-agent-request/v1alpha2` document on its standard input.
3. The program writes one `mantra.ui-agent-response/v1alpha1` object on its standard output, then
   exits with status 0. Text around the object is ignored, as a model may write some.
4. The workspace reads the answer and opens the agent page. Nothing runs until `accept N`. An
   accepted proposal runs once, through the same dispatch as a typed command, and is journaled with
   the source `agent`.

**Limits:**
- The agent has **300 s**. Past that, it is stopped and the user is told.
- `Esc` stops it at any time.
- It runs in its own process group on Unix. Stopping it, or leaving the workspace while it runs,
  stops every process it started.
- A non-zero exit, an answer with no JSON object, an object that does not read as the response, or
  another response version is shown as a failure by name. The workspace stays as it was.

## The request (`schemas/ui-agent-request.schema.json`)

| Field | What it holds |
| --- | --- |
| `schema_version` | `mantra.ui-agent-request/v1alpha2` |
| `session_id` | Sixteen hex digits, the same for every question of one workspace run. It says nothing about the user or the machine. |
| `question` | The text after `@` |
| `rules` | The rules to answer by, as sentences (see below) |
| `commands` | Every workspace command an agent may propose: `id`, the `argument` form, `description`, `available` and `unavailable_because` |
| `history` | Earlier questions of this session, oldest first, at most 8. Each holds `agent`, `question`, `message` (cut at 1000 characters, `truncated` says when) and `proposals`, each with `command`, `argument`, `status` (`pending`, `accepted`, `rejected`, `refused`) and `ok` for an accepted one |
| `history_dropped` | How many older exchanges were left out |
| `reported` | One entry per opened artifact: its `status`, and its fit's own statements where it holds a fit (`objective`, `converged`, `stopped_at_noise_floor`, `optimizer`, `total_subjects`, `failed_subjects`, `conditional_hessian_audit`, `uncertainty_unavailable`) and its uncertainty's `qualified` and `metric_outcome` where it holds an uncertainty report |
| `screen` | The diagnostic record, `mantra.ui-diagnostic/v1alpha1` (`schemas/ui-diagnostic.schema.json`), always in its redacted form |

**Redaction.** The redacted screen holds no directory (a path is reduced to its file name), no
subject id (`<subject>`), no typed text and no record value. The request adds none of these. An
agent that needs a path or an id asks the user in its message. It never guesses one.

**Status.** `reported` is read from each artifact's own records and never derived by the workspace.
A `completed` bundle is not a converged fit. A fit is converged only where its own `converged` flag
says so, and its objective is named exactly as MANTRA names it (`LaplaceContinuous`,
`AdaptiveGaussHermiteContinuous` with its nodes, `FirstOrderGaussianContinuous`, ...).

**The rules** an agent is sent (`crates/mantra-tui/src/agent.rs`, `RULES`):

- answer with one response object;
- propose only commands from `commands`, by id, each with its argument as typed after the id;
- nothing runs until accepted, so propose the smallest sequence, in order;
- for an unavailable command, propose what makes it available first, or say so;
- MANTRA's objectives are named; never call a fit NONMEM- or FOCEI-compatible, and never call an
  information matrix "the FIM" without its definition;
- the screen omits paths, subject ids and typed text, so ask rather than guess;
- `reported` is the artifacts' own word, and `completed` is not converged;
- `history` holds earlier exchanges, and an accepted proposal there has already run.

An example request, with `commands` and `screen` shortened:

```json
{
  "schema_version": "mantra.ui-agent-request/v1alpha2",
  "session_id": "8c1f0a4e2b7d9356",
  "question": "did this fit converge?",
  "rules": ["Answer with one JSON object: ...", "..."],
  "commands": [
    {"id": "fit", "argument": "[FLAGS]", "description": "fit the model to the data ...", "available": true},
    {"id": "decide", "description": "record a decision ...", "available": false,
     "unavailable_because": "no comparison is open (`compare` builds one from marked runs)"}
  ],
  "history": [],
  "history_dropped": 0,
  "reported": [
    {"artifact": 1, "status": "completed",
     "fit": {"objective": "LaplaceContinuous", "converged": true, "stopped_at_noise_floor": null,
             "optimizer": "rtr", "total_subjects": 40, "failed_subjects": 0,
             "conditional_hessian_audit": null, "uncertainty_unavailable": null},
     "uncertainty": {"status": "completed", "qualified": true, "metric_outcome": "full_rank"}}
  ],
  "screen": {"schema_version": "mantra.ui-diagnostic/v1alpha1", "full": false, "...": "..."}
}
```

## The response (`schemas/ui-agent-response.schema.json`)

```json
{
  "schema_version": "mantra.ui-agent-response/v1alpha1",
  "message": "The fit reports converged = true under LaplaceContinuous; its uncertainty is qualified. The details pane shows the iterations.",
  "proposals": [
    {"command": "details", "argument": "", "rationale": "the fit's iterations and audit"}
  ]
}
```

- `message` is required. `schema_version` is optional, but when given it must be
  `mantra.ui-agent-response/v1alpha1`.
- `proposals` may be empty. Each proposal needs a `command`; `argument` and `rationale` default to
  empty. An unknown field is refused.
- A proposal of `ask`, `accept`, `reject` or `quit`, or of a command that does not exist, is shown
  as refused and never runs.
- On the review page, a proposal that writes or starts something says so (`it submits a job`, `it
  records a decision in the project`).

## Failing well

An agent that cannot answer still answers, with a valid response whose message says why: an
unknown request version, a provider error, a timeout of its own. The workspace names a broken agent
too, but an agent should not rely on that.

## Testing an agent

- **Contract:** validate the requests you read and the answers you write against the generated
  schemas under `schemas/` (`ui-agent-request`, `ui-agent-response`, `ui-diagnostic`).
  `just schemas-check` keeps them in step with the Rust types (`crates/mantra-cli/src/ui_contract.rs`).
- **A real request without a model:** `crates/mantra-tui/tests/fixtures/fake-agent` answers
  `echo ...` with the request it was sent. Run
  `mantra-ui MODEL EVENTS --agent PATH/fake-agent --headless 160x50 --script 'palette,type:@echo hi,enter,wait-agent:30' --dump`.
- **Headless sessions:** a `--script` action `wait-agent` (or `wait-agent:SECONDS`) holds the script
  until the agent has answered, failed or been stopped. Then `palette,type:accept 1,enter` reviews
  a proposal as a user would. Past the wait's limit, the status line says so and the agent keeps
  running.
- **The hub:** `just check-agents` runs `mantra-agents`' offline tests against this tree's `mantra`
  and `mantra-ui` (`MANTRA_CLI`, `MANTRA_UI`) and its `schemas/` (`MANTRA_SCHEMAS`). No model is
  called. `just on-demand tui-agent` asks a real model once through the hub's `navigator` and
  records the session in `validation/tui/reports/agent_session.json`.

## Versions

- The request is `v1alpha2`. It adds `session_id`, `history`, `history_dropped` and `reported` to
  `v1alpha1`, which no longer has a writer.
- The response and the diagnostic record are unchanged at `v1alpha1`.
- A change to any of the three follows the schema gates (`just schemas`, `just schemas-check`).
- An unredacted-path opt-in was considered for `v1alpha2` and not added, because no evaluation has
  needed it (issue #335).
