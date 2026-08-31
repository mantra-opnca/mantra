# Model grammar validation

The current v1alpha2 model fixture and its retained v1alpha1 predecessor demonstrate
a lossless model-package migration. Regression tests require identical canonical
v1alpha2 scientific graphs, semantic hashes, predictions, `LaplaceContinuous`
population evaluations, declared individual expected information at eta zero, and
geometry reports after either input is loaded.

Adversarial tests reject duplicate and unresolved semantic IDs, individual-expression
cycles and invalid arity, invalid log domains, covariance dimension mismatches,
route/absorption mismatches, and unsupported multi-component execution.
