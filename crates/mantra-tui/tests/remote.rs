//! A request run at another site from the workspace (issue #189, Stage 4): `submit --profile`
//! submits it through the site's manager, the monitor says what the site says beside the
//! job's state, `sync` brings it back and `retrieve` opens its verified result. The site is
//! this machine behind the stand-in transport and manager of `mantra-cli`'s contract tests.

// Off Unix the tests that use some of these are compiled out (issue #294).
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use mantra_tui::theme::Theme;
use mantra_tui::{App, MainView};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra_executable() -> PathBuf {
    let exe = root().join(format!(
        "target/debug/mantra{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(exe.is_file(), "{} is not built", exe.display());
    exe
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

#[test]
#[cfg(unix)]
fn a_request_runs_at_a_site_is_synced_and_its_result_retrieved_from_the_workspace() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-remote-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    for sub in ["faults", "manager", "site", "jobs"] {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let fake = root().join("crates/mantra-cli/tests/fixtures/remote");
    let batch = s(&fake.join("fakebatch"));
    let m = s(&dir.join("manager"));
    let profile = dir.join("profile.json");
    fs::write(
        &profile,
        serde_json::to_vec_pretty(&json!({
            "schema_version": "mantra.execution-profile/v1alpha1",
            "name": "fake-site",
            "transport": {"kind": "command", "argv": [s(&fake.join("fake-transport")), s(&dir.join("faults"))]},
            "site": {"staging_root": s(&dir.join("site")), "mantra": s(&mantra_executable())},
            "manager": {
                "kind": "batch", "name": "fakebatch",
                "submit": format!("{batch} {m} submit {{job_id}} {{script}}"),
                "submit_id_pattern": "Submitted batch job (\\d+)",
                "status": format!("{batch} {m} status {{manager_id}}"),
                "status_map": {"PENDING": "queued", "RUNNING": "running", "COMPLETED": "ended"},
                "find": format!("{batch} {m} find {{job_id}}")
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let mut app = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        Theme::plain(),
    );
    app.jobs_root = Some(dir.join("jobs"));
    app.mantra = Ok(mantra_executable());
    assert!(!app.dispatch("sync", "", "palette"));
    assert!(
        app.status.contains("not a job at another site"),
        "{}",
        app.status
    );
    let result = dir.join("results/fit");
    assert!(app.dispatch(
        "fit",
        &format!("--max-iterations 2 --bundle {}", s(&result)),
        "palette"
    ));
    assert!(!app.dispatch("submit", "--profile /nowhere.json", "palette"));
    assert!(
        app.dispatch("submit", &format!("--profile {}", s(&profile)), "palette"),
        "{}",
        app.status
    );
    assert!(app
        .request
        .as_ref()
        .unwrap()
        .text(false)
        .contains("runs at    the site"));
    assert_eq!(app.view, MainView::Monitor);
    let inspector = mantra_tui::views::monitor::inspector_lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        inspector.contains("acknowledged") && inspector.contains("fakebatch"),
        "{inspector}"
    );
    assert!(inspector.contains("site says"), "{inspector}");
    let start = Instant::now();
    loop {
        assert!(app.dispatch("sync", "", "palette"), "{}", app.status);
        if app.selected_entry().unwrap().status_word() == "completed" {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(120), "{}", app.status);
        std::thread::sleep(Duration::from_millis(200));
    }
    assert!(
        app.status.contains("the job is completed"),
        "{}",
        app.status
    );
    assert!(app.dispatch("retrieve", "", "palette"), "{}", app.status);
    assert!(app.status.contains("files verified"), "{}", app.status);
    assert_eq!(app.selected_entry().unwrap().kind_word(), "bundle");
    // Verified on opening; a two-iteration fit's bundle is `partial` by its own word.
    assert_ne!(app.selected_entry().unwrap().status_word(), "invalid");
}
