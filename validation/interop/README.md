# Interoperability fixtures

Model-package tests distinguish the scientific-model hash from the complete package
hash, so rebinding cannot silently change the scientific identity. The PharmPy
adapter emits construct-level translation classes and currently labels its evidence
`semantic_round_trip_only` rather than implying external estimator execution.
The bounded adapter consumes the v1alpha4 typed grammar and explicitly rejects
unsupported component, route, endpoint, or likelihood constructs.
