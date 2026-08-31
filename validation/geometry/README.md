# Geometry fixtures

Expected information declares its log-positive chart, eta-zero expectation point,
and lack of random-effect marginalization. Property tests cover symmetry, positive
definiteness on informative designs, log-Cholesky round trips, and SPD-preserving
retractions.

The checked-in `oral_geometry_report.json` adds a deterministic eigenspectrum,
numerical and entropy effective rank, condition numbers, parameter loadings, and
additive subject/source-record contributions. Every canonical record remains in
the report: action and missing records have explicit zero direct contributions.

Weak-direction evidence includes both a fixed `0.1` radius in the declared
log-positive chart and a unit-information-distance probe with a `0.5` chart-radius
cap. Each plus/minus branch reports eta-zero prediction changes and the realized
`LaplaceContinuous` objective change; these are not presented as the expected
information operator itself.

The fixture contains one censored record. Its sampling time is retained under the
explicit uncensored continuous-outcome design approximation, its LLOQ is ignored,
and the report status is therefore `warning`. This is not an LLOQ-aware expected
information calculation.
