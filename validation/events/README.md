# Event fixtures

Executable fixtures in `mantra-data` and `mantra-engine` cover:

- deterministic migration from the v1alpha1 bare record array to the self-versioned
  `mantra.events/v1alpha2` document without dropping, merging, or reordering records;
- explicit pre-dose and post-dose observations at one timestamp;
- rejection of ambiguous action/observation ties and duplicate explicit order keys;
- retention and additive execution of repeated simultaneous doses;
- observations tied to infusion start and stop, checked against a piecewise closed form;
- rejection of nonpositive rates and stops larger than the active infusion rate; and
- preservation of missing observations as explicit prediction records.

Each assertion targets event identity, ordering, an analytical value, or a specific
error. No source record is silently dropped.
