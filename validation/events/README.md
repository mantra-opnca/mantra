# Event fixtures

Executable fixtures in `mantra-data` and `mantra-engine` cover:

- deterministic migration from the v1alpha1 bare record array and v1alpha2 document to
  `mantra.events/v1alpha3` without dropping, merging, or reordering records;
- exact compilation of the checked-in long-form oral CSV through the standalone
  `mantra.data-binding/v1alpha1` profile to the canonical oral event fixture;
- semantic fingerprints that ignore CSV row layout while retaining multiplicity, explicit
  event order, units, values, routes, and observation states;
- zero-based source-row lineage, including both canonical indices and derivations for an
  expanded infusion start/stop pair;
- declared multiplicative time, amount, concentration/LLOQ, and rate conversions, with
  profile validation before CSV ingestion and rejection of nonpositive factors or nonfinite
  results;
- explicit pre-dose and post-dose observations at one timestamp;
- rejection of ambiguous action/observation ties and duplicate explicit order keys;
- retention and additive execution of repeated simultaneous doses;
- observations tied to infusion start and stop, checked against a piecewise closed form;
- rejection of nonpositive rates and stops larger than the active infusion rate; and
- preservation of observed, censored, missing, and excluded observations as distinct
  prediction and information-report records. Missing and excluded records contribute exactly
  zero likelihood and direct information; censored records retain their declared likelihood.

[`oral.binding-report.json`](oral.binding-report.json) is checked-in binding evidence. It
records source/profile hashes, the semantic event fingerprint, state and conversion counts,
and complete source-to-canonical lineage. Fatal ingestion tests assert that no partial event
document is returned.

Each assertion targets event identity, ordering, an analytical value, or a specific
error. No source record is silently dropped.
