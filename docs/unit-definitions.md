# Declared unit definitions (issue #240)

A UCUM code cannot carry a molar mass or a potency. MANTRA keeps amount of substance as its own
dimension (issue #71), so `mg` against `nmol` is refused, and `mg{morphine}` reads as `mg`,
because UCUM ignores annotations. A unit-definitions document is the compound data a unit code
cannot carry. Under it:

- an annotation naming a declared substance is part of the unit;
- a conversion that crosses a molar mass or a potency equivalence can be declared and verified.

Nothing converts a value on its own:

- a binding profile writes its factor, and the definitions check it;
- a model reads a factor only through a `conversion_factor` leaf it wrote.

## The document

`mantra.unit-definitions/v1alpha1` (`schemas/unit-definitions.schema.json`,
`crates/mantra-types/src/unit_definitions.rs`; `fixtures/opioids.unit-definitions.json`):

```json
{
  "schema_version": "mantra.unit-definitions/v1alpha1",
  "substances": [
    {"id": "morphine", "molar_mass": {"value": 285.34, "unit": {"symbol": "g/mol"}}, "reference": true},
    {"id": "hydromorphone", "molar_mass": {"value": 285.34, "unit": {"symbol": "g/mol"}}},
    {"id": "creatinine", "molar_mass": {"value": 113.12, "unit": {"symbol": "g/mol"}}}
  ],
  "equivalences": [
    {"substance": "hydromorphone", "reference": "morphine", "factor": 4, "basis": "mass"}
  ]
}
```

- **Substances.** A substance has an `id` (the annotation text, case-sensitive), an optional
  `molar_mass` in a unit of mass per amount of substance, and `reference: true` when potency
  equivalences may convert to it. `source` is free text and is never interpreted.
- **Equivalences.** An equivalence reads `1 [basis] of substance = factor [basis] of reference`.
  The `basis` is `mass` (milligram equivalents) or `amount` (molar equivalents). A factor declared
  on an amount basis but used between masses needs both molar masses, and the reverse holds too.
- **What is refused, by name:**
  - a duplicate id;
  - a molar mass that is not mass per amount, or is not positive and finite;
  - an equivalence to a substance not declared `reference`;
  - two equivalences for one pair;
  - an unknown field.
- **Digest.** The document's digest is SHA-256 over its JCS canonical form. This is the form
  population priors and bound events use.

The definitions are **fixed constants**, never estimated. To estimate a relative potency, make it
an ordinary model parameter whose unit is a substance ratio (`mg{morphine}/mg{hydromorphone}`).
The unit check types it like any other parameter.

## Reading a unit under definitions

- **Declared annotations.** An annotation naming a declared substance adds a base dimension to the
  unit. Each substance has two such dimensions, its mass and its amount: `mg{morphine}` has
  mass¹·`morphine:mass`¹, and `nmol{morphine}` has amount¹·`morphine:amount`¹. So:
  - morphine and hydromorphone masses never add;
  - a tagged quantity never adds to an untagged one ("declare the substance");
  - a molar mass keeps its substance. `g{morphine}/mol{morphine}`, and the unit
    `nmol{morphine}/mg{morphine}` of a molar `conversion_factor`, turn morphine into morphine
    only. Applied to an oxycodone mass, or to an untagged one, the result matches no declared
    unit and is refused.
- **Placement.** A declared annotation must follow a mass or amount atom, and its exponent is that
  atom's: `umol{creatinine}/L` is right. `umol/L{creatinine}` is refused, because it would read as
  per litre of creatinine.
- **Other annotations.** Every other annotation (`{au}`, `{1.73_m2}`) keeps UCUM's meaning, which
  is none. It is listed as ignored: by `mantra units`, in a model's unit report, and by
  `inspect-model`.

## Conversions

A conversion between two units is either:

- **UCUM:** the same substances, so a plain unit ratio;
- **molar mass:** for each substance, mass ↔ amount through its molar mass;
- **equivalence:** one substance ↔ its reference, through the declared factor;
- **both:** an equivalence and molar-mass steps together.

At most one equivalence step is taken. Two substances neither of which is the other's reference
never convert. The result records the factor, its basis and every step (`Conversion`).

```sh
mantra units "mg{morphine}" --to "nmol{morphine}" --unit-definitions fixtures/opioids.unit-definitions.json
# factor 3504.59..., basis molar_mass
mantra units "mg{oxycodone}" --to "umol{morphine}" --unit-definitions fixtures/opioids.unit-definitions.json
# factor 1.5 x 1000/285.34, basis equivalence_and_molar_mass
```

## Where definitions are read

- **Data binding** (`docs/data-binding.md`). A profile names its definitions by digest
  (`unit_definitions: {digest}`), and `mantra bind-data --unit-definitions FILE` supplies them. Each
  declared `factor` must equal the definitions' factor; serum creatinine `mg/dL` to
  `umol{creatinine}/L` is `1e4/113.12`, and the clinical rounding 88.4 is refused. The bound event
  document embeds the definitions, and the binding report records the basis and steps of each
  conversion that crosses one.
- **Model package** (`docs/model-ir.md`, "Units"). `scientific_model.unit_definitions` embeds the
  document, so it is part of the semantic hash; a package without it hashes as before.
  - The `conversion_factor` leaf `{"op": "conversion_factor", "from": U1, "to": U2}` has unit
    `U2/U1` and the declared factor as its value.
  - The unit check types the leaf on the desugared model, which is then lowered to a literal
    before anything else compiles, so it has no derivative. The plan keeps the authored leaf.
  - In authoring text it is `conversion_factor("mg{morphine}", "nmol{morphine}")`.
- **Model/data boundary.** Every unit on both sides is read under the model's and the events'
  definitions merged. One substance or equivalence that the two declare differently is refused by
  name.
- **Composition** (`docs/model-composition.md`). The composition may carry `unit_definitions`, and
  they are merged with every child's own. A link may declare `conversion: {from, to}` instead of a
  literal `scale`; it flattens to a `conversion_factor` leaf. The flattened package embeds the
  merged set.
- **FREM.** A FREM covariate recorded in another unit is rescaled by the UCUM ratio alone, never
  across a molar mass or an equivalence. That conversion belongs to the data binding.

`validation/units/README.md` ("Declared definitions") is the evidence.
