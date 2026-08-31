# Schemas

Run `just schemas` to regenerate the type-derived Draft 2020-12 JSON schemas, or
`just schemas-check` to meta-validate them, detect checked-in drift, and validate
the model, current event, geometry-request, and geometry-report artifacts. The
legacy v1alpha1 bare event array is migration evidence and is not valid against
the current v1alpha2 event-document schema. The retained v1alpha1 model package is
likewise migration evidence; generated model schemas describe v1alpha2 output only.
