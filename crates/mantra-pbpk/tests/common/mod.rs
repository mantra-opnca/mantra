#![allow(dead_code)]

use mantra_model::RuntimePolicy;
use mantra_pbpk::{compile, Compiled, PbpkCompound, PbpkModel, PbpkProtocol, PbpkSystem};
use std::path::PathBuf;

pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pbpk")
        .join(name)
}

pub fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let bytes = std::fs::read(fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"))
}

pub fn system(name: &str) -> PbpkSystem {
    read(name)
}

pub fn compound(name: &str) -> PbpkCompound {
    read(name)
}

pub fn model(name: &str) -> PbpkModel {
    read(name)
}

pub fn protocol(name: &str) -> PbpkProtocol {
    read(name)
}

pub fn policy() -> RuntimePolicy {
    RuntimePolicy::default()
}

pub struct Demo {
    pub system: PbpkSystem,
    pub model: PbpkModel,
    pub compounds: Vec<PbpkCompound>,
    pub compiled: Compiled,
}

pub fn demo_iv() -> Demo {
    let system = system("adult_reduced.system.json");
    let model = model("demo_iv.model.json");
    let compounds = vec![compound("demo_iv.compound.json")];
    let compiled = compile(&system, &model, &compounds).expect("demo_iv compiles");
    Demo {
        system,
        model,
        compounds,
        compiled,
    }
}

pub fn demo_oral() -> Demo {
    let system = system("adult_whole_body.system.json");
    let model = model("demo_oral.model.json");
    let compounds = vec![compound("demo_oral.compound.json")];
    let compiled = compile(&system, &model, &compounds).expect("demo_oral compiles");
    Demo {
        system,
        model,
        compounds,
        compiled,
    }
}

pub fn demo_ddi() -> Demo {
    let system = system("adult_reduced.system.json");
    let model = model("demo_ddi.model.json");
    let compounds = vec![
        compound("demo_oral.compound.json"),
        compound("demo_inhibitor.compound.json"),
    ];
    let compiled = compile(&system, &model, &compounds).expect("demo_ddi compiles");
    Demo {
        system,
        model,
        compounds,
        compiled,
    }
}

impl Demo {
    pub fn trial_inputs<'a>(
        &'a self,
        protocol: &'a PbpkProtocol,
        policy: &'a RuntimePolicy,
    ) -> mantra_pbpk::trial::TrialInputs<'a> {
        mantra_pbpk::trial::TrialInputs {
            system: &self.system,
            model: &self.model,
            compounds: &self.compounds,
            compiled: &self.compiled,
            protocol,
            ledger: None,
            policy,
        }
    }
}
