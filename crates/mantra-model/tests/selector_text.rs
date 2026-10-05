//! Issue #231: the runtime-policy selectors have one text form, shared by the command line,
//! bindings and serialized policies.

use mantra_model::{EtaOptimizerMode, EtaPredictorMode, LaplaceGradientBackend, RtrCurvature};

/// Every name parses back to its variant, displays as itself, and is the serialized name with
/// hyphens for underscores, so no caller needs its own spelling table.
macro_rules! round_trips {
    ($type:ty) => {
        for name in <$type>::NAMES {
            let value: $type = name.parse().unwrap();
            assert_eq!(value.to_string(), *name);
            let serialized = serde_json::to_value(value).unwrap();
            let serialized = serialized.as_str().unwrap();
            assert_eq!(serialized.replace('_', "-"), *name);
            assert_eq!(serialized.parse::<$type>().unwrap(), value);
        }
        let distinct: std::collections::BTreeSet<_> = <$type>::NAMES.iter().collect();
        assert_eq!(distinct.len(), <$type>::NAMES.len());
    };
}

#[test]
fn every_selector_name_round_trips_and_matches_its_serialized_form() {
    round_trips!(EtaOptimizerMode);
    round_trips!(LaplaceGradientBackend);
    round_trips!(EtaPredictorMode);
    round_trips!(RtrCurvature);
    assert_eq!(EtaOptimizerMode::NAMES.len(), 3);
    assert_eq!(LaplaceGradientBackend::NAMES.len(), 3);
    assert_eq!(EtaPredictorMode::NAMES.len(), 3);
    assert_eq!(RtrCurvature::NAMES.len(), 2);
}

/// An unknown spelling is an error that names the accepted ones, not a silent default.
#[test]
fn an_unknown_selector_is_an_error_naming_the_choices() {
    let error = "newton"
        .parse::<EtaOptimizerMode>()
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("unknown eta optimizer 'newton'")
            && error.contains("'damped-newton', 'fisher-scoring', 'trust-region'"),
        "{error}"
    );
    assert!("".parse::<LaplaceGradientBackend>().is_err());
    assert!("Adaptive".parse::<RtrCurvature>().is_err());
    assert!("on".parse::<EtaPredictorMode>().is_err());
}
