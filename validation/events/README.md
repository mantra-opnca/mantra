# Event fixtures

Executable fixtures in `mantra-data` and `mantra-engine` cover:

- deterministic migration from v1alpha1-v1alpha4 inputs to `mantra.events/v1alpha5`, replacing
  legacy route-specific dose kinds with one `dose` contract while retaining source rows; v1alpha4
  upgrades by version rewrite alone and older documents cannot carry series or dose tags;
- declared event series (marker, categorical, numeric with bounds) and categorical dose tags
  (issue #52): undeclared series/levels/tags, absent tags, undeclared missing states, missing
  states colliding with levels, and out-of-bounds values are fatal; simultaneous series events
  need explicit order relative to actions and observations, and one series cannot change twice
  at one timestamp;
- exact compilation of the checked-in long-form oral CSV through the standalone
  `mantra.data-binding/v1alpha2` profile (and the read-only v1alpha1 form) to the canonical
  oral event fixture;
- lowering of a bound `OCC` column to series events at value changes only (including a return to
  an earlier level and a declared blank-cell missing state), per-row dose-tag resolution, and
  rejection of unmapped codes, undeclared blanks, unordered ties, and unbound `OCC` columns;
- semantic fingerprints that ignore CSV row layout while retaining multiplicity, explicit
  event order, units, values, routes, and observation states;
- zero-based source-row lineage and explicit derivations for amount/rate/duration calculations;
- declared multiplicative time, amount, concentration/LLOQ, and rate conversions, with
  profile validation before CSV ingestion and rejection of nonpositive factors or nonfinite
  results;
- explicit pre-dose and post-dose observations at one timestamp;
- rejection of ambiguous action/observation ties and duplicate explicit order keys;
- retention and additive execution of repeated simultaneous doses;
- additional doses (`ADDL`/`II`, issue #318), bound as explicit dose records:
  - each repeat gets a row of its own after the last data row, and a `dose_expansion` table maps
    it back to its data row;
  - infusion repeats keep their rate and duration, and II is converted in TIME's unit;
  - each meaningless combination is refused by name, and `SS` stays refused;
  - a source with ADDL evaluates to the bit like the same doses written out row by row
    (`crates/mantra-data/tests/additional_doses.rs`, `crates/mantra-engine/tests/additional_doses.rs`);
- observations at finite-dose boundaries, checked against a piecewise closed form;
- rejection of nonpositive rates and inconsistent amount/rate/duration triples; and
- preservation of observed, censored, missing, and excluded observations as distinct
  prediction and information-report records. Missing and excluded records contribute exactly
  zero likelihood and direct information; censored records retain their declared likelihood.

[`oral.binding-report.json`](oral.binding-report.json) is checked-in binding evidence. It
records source/profile hashes, the semantic event fingerprint, state and conversion counts,
and complete source-to-canonical lineage. Fatal ingestion tests assert that no partial event
document is returned.

Each assertion targets event identity, ordering, an analytical value, or a specific
error. No source record is silently dropped.
