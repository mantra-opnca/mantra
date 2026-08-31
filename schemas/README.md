# Schemas

Run `just schemas` to regenerate the type-derived Draft 2020-12 JSON schemas, or
`just schemas-check` to meta-validate them, detect checked-in drift, and validate
the model, current event, standalone data-binding profile/report, geometry-request,
and geometry-report artifacts. The legacy v1alpha1 bare event array and v1alpha2
event document are migration inputs and are not valid against the current v1alpha3
event-document schema. The retained v1alpha1 model package is likewise migration
evidence; generated model schemas describe v1alpha2 output only.
