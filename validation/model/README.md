# Model grammar validation

The current v1alpha4 model fixture and its retained v1alpha1/v1alpha2/v1alpha3 predecessors
demonstrate lossless model-package migrations. Regression tests require identical canonical
v1alpha4 scientific graphs, semantic hashes, predictions, `LaplaceContinuous`
population evaluations, declared individual expected information at eta zero, and
geometry reports after either input is loaded.

Adversarial tests reject duplicate and unresolved semantic IDs, individual-expression
cycles and invalid arity, invalid log domains, covariance dimension mismatches,
route/absorption mismatches, and unsupported multi-component execution.
