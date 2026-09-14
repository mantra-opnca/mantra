# Executable CSV data bindings

`mantra.data-binding/v1alpha1` is a standalone executable artifact. It maps common
long-form pharmacometric CSV columns to `mantra.events/v1alpha4` without becoming part of
the scientific model package or its semantic hash.

The profile declares column roles, EVID classes, boolean MDV/CENS codes, route and
compartment codes, simultaneous-event priorities, and multiplicative unit conversions.
Every conversion names its source unit, canonical unit, and positive finite factor. Empty
units, unsupported codes, malformed or nonfinite numbers, inconsistent infusion triples,
contradictory observation states, and ambiguous simultaneous actions/observations are fatal.
Unknown profile fields are rejected.

Each observation source row compiles to exactly one observed, censored, missing, or excluded
event. Every dose row compiles to exactly one `dose` event using the common `amount`, `rate`, and
`duration` fields; its `administration` is `iv` or `extravascular`. With AMT plus either RATE or
DUR, the missing quantity is derived; a supplied triple must agree within a scale-aware numerical
tolerance. AMT alone is retained for a model-resolved dose. No source row is skipped. A route of
`infusion` derives `iv` administration for a finite dose; `extravascular_infusion` derives
`extravascular` administration instead, for a finite dose the model must route to a
zero-order-eligible depot rather than a central compartment.

`mantra bind-data SOURCE.csv --binding PROFILE.json` writes canonical events to stdout, or
atomically to `--output`. `--report-output` atomically writes a
`mantra.data-binding-report/v1alpha1` report with hashes, state and conversion counts,
zero-based lineage, diagnostics, and a semantic event fingerprint. The fingerprint excludes
source-row layout but includes canonical units, multiplicity, event order, routes, values,
and observation states. A fatal binding emits no partial event document and exits nonzero;
the failure report is still written when requested.

The executable G0 scope is deliberately limited to one continuous endpoint and the existing
one-component kernels. Covariates, occasions, resets, ADDL/SS, multiple endpoints, nominal
time derivations, offset conversions, and other unsupported semantics are rejected rather
than partially interpreted. The model package's retained inline `data_bindings` field is a
deprecated wire-compatibility placeholder; nonempty values are non-executable and direct the
caller to this standalone artifact.
