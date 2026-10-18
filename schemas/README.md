# Schemas

Run `just schemas` to regenerate the type-derived Draft 2020-12 JSON schemas, or
`just schemas-check` to meta-validate them, detect checked-in drift, and validate
the model, current event, standalone data-binding profile/report, geometry, explicit
parameter-uncertainty request/report, derived-metric request/report (issue #64), output-trace request/report (issue #100), decision request/report (issue #66), surface-exploration request/report/point-row (issue #65), identifiability request/report (issue #61), local-sensitivity request/report and output-trace sensitivity report (issue #65), model composition, composition record, and composition stage request/record (issue #34; `mantra compose`, `mantra compose-stage`), and
uncertainty-driven simulation artifacts, the project contract's manifests (issue #274, Stage 0:
project, refs, model revision, data artifact, data view, analysis, attempt, run record, step and
step receipt; `validation/project/fixtures/`; the step analysis request of issue #288,
`validation/project/fixtures/store/steps/step-001/source/analysis.json`; and the Stage 2 records
of issue #290: the comparison, the decision, the run table and the project archive), the job records (issue
#189: request, supervisor, exit) and the plot specification. Legacy
v1alpha1-v1alpha3 event inputs migrate to the
current v1alpha5 unified-dose document and are not valid against its generated schema.
The retained v1alpha1 through v1alpha4 model packages are likewise migration
evidence; generated model schemas describe v1alpha5 output only (the dose-route set,
`routes`, issue #259, is an additive v1alpha5 field that older versions cannot declare).
