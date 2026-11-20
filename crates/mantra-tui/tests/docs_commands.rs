//! `docs/tui.md` lists every palette command, and only those (issue #347): the list is a mirror of
//! `command::COMMANDS`, held to it here.

use mantra_tui::command::COMMANDS;
use std::collections::BTreeSet;

#[test]
fn the_documented_commands_are_the_palette_commands() {
    let docs = include_str!("../../../docs/tui.md");
    let start = docs
        .find("The commands are")
        .expect("docs/tui.md lists the commands");
    let end = start
        + docs[start..]
            .find("(`crates/mantra-tui/src/command.rs`")
            .expect("the list ends at its source");
    let mut documented = BTreeSet::new();
    for (index, chunk) in docs[start..end].split('`').enumerate() {
        // Odd pieces are inside backticks: the command's own head, before its arguments.
        if index % 2 == 0 {
            continue;
        }
        let head = chunk.trim().split([' ', '[']).next().unwrap_or_default();
        // `@TEXT` is the agent's shorthand for `ask TEXT`, not a command of its own.
        if head.starts_with('@') {
            continue;
        }
        documented.extend(head.split('|').map(str::to_string));
    }
    let palette: BTreeSet<String> = COMMANDS.iter().map(|c| c.id.to_string()).collect();
    assert_eq!(
        palette.difference(&documented).collect::<Vec<_>>(),
        Vec::<&String>::new(),
        "commands docs/tui.md does not list"
    );
    assert_eq!(
        documented.difference(&palette).collect::<Vec<_>>(),
        Vec::<&String>::new(),
        "documented names that are no command"
    );
}
