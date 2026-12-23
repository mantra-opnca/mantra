//! Terminal events map to actions one to one, a release is nothing, and every scripted action
//! name parses to the action it names.

use crossterm::event::{
    Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use mantra_tui::action::Action;
use mantra_tui::keys::action_for;

fn key(code: KeyCode, modifiers: KeyModifiers) -> Event {
    Event::Key(KeyEvent::new(code, modifiers))
}

#[test]
fn every_key_maps_to_its_action_and_a_release_or_a_mouse_event_to_none() {
    let none = KeyModifiers::NONE;
    let ctrl = KeyModifiers::CONTROL;
    let table: Vec<(Event, Action)> = vec![
        (key(KeyCode::Char('c'), ctrl), Action::Quit),
        (key(KeyCode::Char('p'), ctrl), Action::FocusPalette),
        (key(KeyCode::Char('a'), ctrl), Action::Home),
        (key(KeyCode::Char('e'), ctrl), Action::End),
        (key(KeyCode::Char('u'), ctrl), Action::KillLine),
        (key(KeyCode::Char('w'), ctrl), Action::KillWord),
        (key(KeyCode::Left, ctrl), Action::WordLeft),
        (key(KeyCode::Right, KeyModifiers::ALT), Action::WordRight),
        (key(KeyCode::Char('b'), KeyModifiers::ALT), Action::WordLeft),
        (
            key(KeyCode::Char('f'), KeyModifiers::ALT),
            Action::WordRight,
        ),
        (key(KeyCode::Tab, none), Action::FocusNext),
        (key(KeyCode::BackTab, none), Action::FocusPrev),
        (key(KeyCode::Up, none), Action::Up),
        (key(KeyCode::Down, none), Action::Down),
        (key(KeyCode::Left, none), Action::Left),
        (key(KeyCode::Right, none), Action::Right),
        (key(KeyCode::PageUp, none), Action::PageUp),
        (key(KeyCode::PageDown, none), Action::PageDown),
        (key(KeyCode::Home, none), Action::Home),
        (key(KeyCode::End, none), Action::End),
        (key(KeyCode::Enter, none), Action::Enter),
        (key(KeyCode::Esc, none), Action::Escape),
        (key(KeyCode::Backspace, none), Action::Backspace),
        (key(KeyCode::Delete, none), Action::Delete),
        (key(KeyCode::Char('x'), none), Action::Char('x')),
        (Event::Paste("fit".into()), Action::Paste("fit".into())),
        (Event::Resize(90, 30), Action::Resize(90, 30)),
    ];
    for (event, expected) in table {
        assert_eq!(action_for(event.clone()), Some(expected), "{event:?}");
    }
    let mut release = KeyEvent::new(KeyCode::Char('q'), none);
    release.kind = KeyEventKind::Release;
    assert_eq!(action_for(Event::Key(release)), None);
    assert_eq!(action_for(key(KeyCode::F(5), none)), None);
    assert_eq!(action_for(key(KeyCode::Char('z'), ctrl)), None);
    assert_eq!(action_for(Event::FocusGained), None);
    assert_eq!(action_for(Event::FocusLost), None);
    // The primary button and the wheel are actions at the pointer's cell; a move, a drag, a
    // release and the other buttons are nothing.
    let mouse = |kind| {
        action_for(Event::Mouse(MouseEvent {
            kind,
            column: 7,
            row: 3,
            modifiers: none,
        }))
    };
    assert_eq!(
        mouse(MouseEventKind::Down(MouseButton::Left)),
        Some(Action::Click(7, 3))
    );
    assert_eq!(mouse(MouseEventKind::ScrollUp), Some(Action::WheelUp(7, 3)));
    assert_eq!(
        mouse(MouseEventKind::ScrollDown),
        Some(Action::WheelDown(7, 3))
    );
    for kind in [
        MouseEventKind::Moved,
        MouseEventKind::Drag(MouseButton::Left),
        MouseEventKind::Up(MouseButton::Left),
        MouseEventKind::Down(MouseButton::Right),
    ] {
        assert_eq!(mouse(kind), None, "{kind:?}");
    }
}

#[test]
fn every_scripted_action_name_parses_and_a_bad_one_does_not() {
    let table: Vec<(&str, Action)> = vec![
        ("quit", Action::Quit),
        ("tab", Action::FocusNext),
        ("backtab", Action::FocusPrev),
        ("palette", Action::FocusPalette),
        ("up", Action::Up),
        ("down", Action::Down),
        ("left", Action::Left),
        ("right", Action::Right),
        ("pageup", Action::PageUp),
        ("pagedown", Action::PageDown),
        ("home", Action::Home),
        ("end", Action::End),
        ("enter", Action::Enter),
        ("escape", Action::Escape),
        ("esc", Action::Escape),
        ("backspace", Action::Backspace),
        ("delete", Action::Delete),
        ("tick", Action::Tick),
        ("char:n", Action::Char('n')),
        ("type:plot fit", Action::Paste("plot fit".into())),
        ("resize:40x12", Action::Resize(40, 12)),
    ];
    for (name, expected) in table {
        assert_eq!(Action::parse(name), Some(expected), "{name}");
    }
    for bad in ["char:", "resize:40", "resize:ax12", "fly", ""] {
        assert_eq!(Action::parse(bad), None, "{bad}");
    }
}
