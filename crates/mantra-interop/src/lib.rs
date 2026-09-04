pub mod bundle;

pub use bundle::*;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationClass {
    Exact,
    EquivalentRewrite,
    Lossy,
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranslationEntry {
    pub construct: String,
    pub class: TranslationClass,
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranslationCertificate {
    pub adapter: String,
    pub adapter_version: String,
    pub source_hash: String,
    pub destination_hash: Option<String>,
    pub entries: Vec<TranslationEntry>,
    pub lossy_approved: bool,
}

impl TranslationCertificate {
    pub fn accepted(&self) -> bool {
        self.entries.iter().all(|e| {
            matches!(
                e.class,
                TranslationClass::Exact | TranslationClass::EquivalentRewrite
            ) || (matches!(e.class, TranslationClass::Lossy) && self.lossy_approved)
        })
    }
}
