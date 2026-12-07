pub mod bundle;
pub mod checkpoint;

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

#[cfg(test)]
mod tests {
    use super::*;

    fn certificate(classes: &[TranslationClass], lossy_approved: bool) -> TranslationCertificate {
        TranslationCertificate {
            adapter: "adapter".into(),
            adapter_version: "1".into(),
            source_hash: "abc".into(),
            destination_hash: None,
            entries: classes
                .iter()
                .enumerate()
                .map(|(i, class)| TranslationEntry {
                    construct: format!("construct-{i}"),
                    class: *class,
                    explanation: String::new(),
                })
                .collect(),
            lossy_approved,
        }
    }

    #[test]
    fn exact_and_equivalent_entries_are_accepted_without_any_approval() {
        use TranslationClass::*;
        assert!(certificate(&[], false).accepted());
        assert!(certificate(&[Exact, EquivalentRewrite, Exact], false).accepted());
    }

    #[test]
    fn a_lossy_entry_is_accepted_only_when_the_caller_approved_it() {
        use TranslationClass::*;
        assert!(!certificate(&[Exact, Lossy], false).accepted());
        assert!(certificate(&[Exact, Lossy], true).accepted());
    }

    #[test]
    fn an_unsupported_entry_is_never_accepted_even_with_lossy_approval() {
        use TranslationClass::*;
        assert!(!certificate(&[Exact, Unsupported], true).accepted());
        assert!(!certificate(&[Lossy, Unsupported], true).accepted());
    }

    #[test]
    fn translation_classes_use_the_snake_case_wire_names() {
        let json = serde_json::to_string(&[
            TranslationClass::Exact,
            TranslationClass::EquivalentRewrite,
            TranslationClass::Lossy,
            TranslationClass::Unsupported,
        ])
        .unwrap();
        assert_eq!(
            json,
            r#"["exact","equivalent_rewrite","lossy","unsupported"]"#
        );
    }
}
