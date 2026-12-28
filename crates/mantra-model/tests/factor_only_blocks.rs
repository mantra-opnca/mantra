//! A random-effect block declared by its Cholesky factor alone (`covariance_cholesky` without
//! `covariance`, issue #278) loads, validates and compiles at every level a block can be declared
//! at: subject, occasion, period and group (issue #493). The package that gives the factor alone
//! and the one that gives the factor beside its product are one model (one semantic hash), and a
//! covariance that is not the factor's product is refused by name at each level.
//!
//! Fails under: a validator that reads a block's matrix before the declared factor's product is
//! written out (what #493 reported: the occasion, period and group blocks compared the factor with
//! an empty covariance and refused the package), or one that accepts a stated covariance that
//! disagrees with the factor.

use mantra_model::{load_model_package, ModelPackage};

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every level the fixtures declare: the fixture, the block id and its level.
fn cases() -> Vec<(&'static str, &'static str, &'static str)> {
    vec![
        (
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "IIV",
            "subject",
        ),
        (
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "IOV",
            "occasion",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "IOV",
            "occasion",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "IOG",
            "group",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "IOG",
            "group",
        ),
        (
            "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
            "IOP",
            "period",
        ),
    ]
}

fn package_value(fixture: &str) -> serde_json::Value {
    let bytes = std::fs::read(root().join(fixture)).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn block_mut<'a>(value: &'a mut serde_json::Value, block: &str) -> &'a mut serde_json::Value {
    value["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|candidate| candidate["id"] == block)
        .unwrap_or_else(|| panic!("fixture has no block {block}"))
}

/// A diagonal factor with `0.5` on the diagonal (the issue's reproduction used `0.3`; `0.5` is
/// used here because its square is exact, so the product written out is the number stated).
fn diagonal_factor(dimension: usize) -> serde_json::Value {
    let rows: Vec<Vec<f64>> = (0..dimension)
        .map(|i| {
            (0..dimension)
                .map(|j| if i == j { 0.5 } else { 0.0 })
                .collect()
        })
        .collect();
    serde_json::to_value(rows).unwrap()
}

fn load(value: serde_json::Value) -> mantra_types::Result<ModelPackage> {
    let bytes = serde_json::to_vec(&value).unwrap();
    load_model_package(&bytes).map(|loaded| loaded.package)
}

#[test]
fn a_factor_alone_compiles_at_every_level_and_hashes_as_the_factor_with_its_product() {
    for (fixture, block_id, level) in cases() {
        let mut factor_only = package_value(fixture);
        let dimension = {
            let block = block_mut(&mut factor_only, block_id);
            let dimension = block["effects"].as_array().unwrap().len();
            block.as_object_mut().unwrap().remove("covariance");
            block["covariance_cholesky"] = diagonal_factor(dimension);
            dimension
        };
        let package = load(factor_only).unwrap_or_else(|error| {
            panic!(
                "{fixture}: the {level}-level block {block_id} given by its factor alone is \
                 refused: {error}"
            )
        });
        let plan = package
            .compile()
            .unwrap_or_else(|error| panic!("{fixture} {block_id}: {error}"));
        let factor_hash = package.semantic_hash().unwrap();

        let mut with_product = package_value(fixture);
        {
            let block = block_mut(&mut with_product, block_id);
            block["covariance_cholesky"] = diagonal_factor(dimension);
            let product: Vec<Vec<f64>> = (0..dimension)
                .map(|i| {
                    (0..dimension)
                        .map(|j| if i == j { 0.25 } else { 0.0 })
                        .collect()
                })
                .collect();
            block["covariance"] = serde_json::to_value(product).unwrap();
        }
        let with_product = load(with_product).unwrap();
        assert_eq!(
            with_product.semantic_hash().unwrap(),
            factor_hash,
            "{fixture} {block_id}: the factor alone and the factor beside its product are one model"
        );
        assert_eq!(
            with_product.compile().unwrap().model,
            plan.model,
            "{fixture} {block_id}: both compile to one plan model"
        );
        // The model the plan carries has the product written out, and the factor is kept.
        let compiled_block = plan
            .model
            .random_effects
            .iter()
            .find(|block| block.id.0 == block_id)
            .unwrap();
        assert!(compiled_block.covariance_cholesky.is_some());
        assert_eq!(compiled_block.covariance.len(), dimension);
        assert_eq!(compiled_block.covariance[0][0], 0.25);
    }
}

#[test]
fn a_covariance_that_is_not_the_factors_product_is_refused_at_every_level() {
    for (fixture, block_id, level) in cases() {
        let mut disagreeing = package_value(fixture);
        {
            let block = block_mut(&mut disagreeing, block_id);
            let dimension = block["effects"].as_array().unwrap().len();
            block["covariance_cholesky"] = diagonal_factor(dimension);
            // The fixture's own covariance is not `0.25` on the diagonal in any of the cases.
            assert_ne!(
                block["covariance"][0][0], 0.25,
                "{fixture} {block_id}: control"
            );
        }
        let error = load(disagreeing).expect_err(&format!(
            "{fixture}: the {level}-level block {block_id} states a covariance that is not its \
             factor's product"
        ));
        let message = error.to_string();
        assert!(
            message.contains(block_id) && message.contains("disagree"),
            "{fixture} {block_id}: {message}"
        );
    }
}
