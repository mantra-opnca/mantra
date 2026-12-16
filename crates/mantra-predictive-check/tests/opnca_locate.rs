//! Where opnca is looked for when the request does not name it (issue #87, `docs/nca-check.md`):
//! `MANTRA_OPNCA`, then `opnca` on `PATH`, refused by name where neither has it. This binary holds
//! one test only, since it sets the process environment.

#![cfg(unix)]

use mantra_predictive_check::opnca::Opnca;
use std::time::Duration;

#[test]
fn opnca_is_found_by_the_environment_then_on_the_path_and_refused_by_name_where_absent() {
    let root = std::env::temp_dir().join(format!("mantra-opnca-locate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (empty, shadow, holder) = (root.join("empty"), root.join("shadow"), root.join("bin"));
    // A directory named `opnca` earlier on the path is not a binary and is passed over.
    std::fs::create_dir_all(shadow.join("opnca")).unwrap();
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::create_dir_all(&holder).unwrap();
    let binary = holder.join("opnca");
    std::fs::write(&binary, "#!/bin/sh\n").unwrap();
    let saved = (std::env::var_os("PATH"), std::env::var_os("MANTRA_OPNCA"));
    let timeout = Duration::from_secs(3);

    std::env::remove_var("MANTRA_OPNCA");
    std::env::set_var(
        "PATH",
        std::env::join_paths([&empty, &shadow, &holder]).unwrap(),
    );
    let found = Opnca::locate(None, timeout);
    std::env::set_var("PATH", std::env::join_paths([&empty, &shadow]).unwrap());
    let absent = Opnca::locate(None, timeout);
    std::env::set_var("MANTRA_OPNCA", &binary);
    let by_variable = Opnca::locate(None, timeout);
    std::env::set_var("MANTRA_OPNCA", root.join("nowhere"));
    let named_missing = Opnca::locate(None, timeout);

    match saved.0 {
        Some(path) => std::env::set_var("PATH", path),
        None => std::env::remove_var("PATH"),
    }
    match saved.1 {
        Some(v) => std::env::set_var("MANTRA_OPNCA", v),
        None => std::env::remove_var("MANTRA_OPNCA"),
    }
    let _ = std::fs::remove_dir_all(&root);

    let found = found.unwrap();
    assert_eq!(found.binary, binary);
    assert_eq!(found.timeout, timeout);
    assert_eq!(
        absent.unwrap_err(),
        "the request names opnca as a provider and no opnca binary was found (give --opnca, set \
         MANTRA_OPNCA, or put opnca on PATH)"
    );
    assert_eq!(by_variable.unwrap().binary, binary);
    let error = named_missing.unwrap_err();
    assert!(error.ends_with("nowhere does not exist"), "{error}");
}
