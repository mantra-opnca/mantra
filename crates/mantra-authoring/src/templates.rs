//! Complete, compiling starting points for `mantra model new --template` (issue #59). Each is a
//! package of its own with neutral ids and values, kept apart from the repository's fixtures so a
//! fixture can change without moving what a user starts from; a test compiles every one.

/// One template.
#[derive(Debug, Clone, Copy)]
pub struct Template {
    pub name: &'static str,
    pub description: &'static str,
    pub bytes: &'static str,
}

/// Every template, by name.
pub const TEMPLATES: &[Template] = &[
    Template {
        name: "one_compartment_oral",
        description: "one compartment, first-order oral absorption, CL/V/Ka with log-normal IIV, \
                      combined residual error",
        bytes: include_str!("../templates/one_compartment_oral.model.json"),
    },
    Template {
        name: "one_compartment_iv_bolus",
        description: "one compartment, intravenous bolus, CL/V with log-normal IIV, combined \
                      residual error",
        bytes: include_str!("../templates/one_compartment_iv_bolus.model.json"),
    },
    Template {
        name: "two_compartment_iv",
        description: "two compartments (mammillary), intravenous bolus, CL/V/Q/V2, IIV on CL and V",
        bytes: include_str!("../templates/two_compartment_iv.model.json"),
    },
    Template {
        name: "two_compartment_oral",
        description: "two compartments (mammillary) with a first-order depot, CL/V/Ka/Q/V2, IIV \
                      on CL and V",
        bytes: include_str!("../templates/two_compartment_oral.model.json"),
    },
    Template {
        name: "generic_ode_one_compartment",
        description: "one compartment written as a generic ODE, d(Central)/dt = -(CL_i / V_i) * \
                      Central, intravenous bolus, the amount observed",
        bytes: include_str!("../templates/generic_ode_one_compartment.model.json"),
    },
];

/// The template called `name`.
pub fn template(name: &str) -> Option<&'static Template> {
    TEMPLATES.iter().find(|t| t.name == name)
}

/// The model `mantra model new` writes without a template: every list empty, to be built up.
pub fn empty_document(id: &str) -> serde_json::Value {
    serde_json::json!({
        "schema_version": mantra_model::MODEL_PACKAGE_SCHEMA,
        "scientific_model": {
            "id": id,
            "parameters": [],
            "random_effects": [],
            "individual_parameters": [],
            "components": [],
            "endpoints": []
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_template_compiles_and_is_named_after_its_file() {
        for template in TEMPLATES {
            let package = mantra_model::load_model_package(template.bytes.as_bytes())
                .unwrap_or_else(|e| panic!("{}: {e}", template.name))
                .package;
            package
                .compile()
                .unwrap_or_else(|e| panic!("{}: {e}", template.name));
            assert_eq!(
                package.scientific_model.id.0,
                template.name.replace('_', "-"),
                "{}",
                template.name
            );
            assert!(!template.description.is_empty());
        }
        assert_eq!(
            template("one_compartment_oral").map(|t| t.name),
            Some("one_compartment_oral")
        );
        assert!(template("nonsense").is_none());
    }
}
