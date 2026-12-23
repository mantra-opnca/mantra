//! Terminal events to actions. A release event is nothing; a paste is one action.

use crate::action::Action;
use crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind};

pub fn action_for(event: Event) -> Option<Action> {
    match event {
        Event::Key(key) => {
            if key.kind == KeyEventKind::Release {
                return None;
            }
            let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
            let alt = key.modifiers.contains(KeyModifiers::ALT);
            Some(match key.code {
                KeyCode::Char('c') if ctrl => Action::Quit,
                KeyCode::Char('p') if ctrl => Action::FocusPalette,
                // A line editor's keys, as a shell reads them.
                KeyCode::Char('a') if ctrl => Action::Home,
                KeyCode::Char('e') if ctrl => Action::End,
                KeyCode::Char('u') if ctrl => Action::KillLine,
                KeyCode::Char('w') if ctrl => Action::KillWord,
                KeyCode::Left if ctrl || alt => Action::WordLeft,
                KeyCode::Right if ctrl || alt => Action::WordRight,
                KeyCode::Char('b') if alt => Action::WordLeft,
                KeyCode::Char('f') if alt => Action::WordRight,
                KeyCode::Tab => Action::FocusNext,
                KeyCode::BackTab => Action::FocusPrev,
                KeyCode::Up => Action::Up,
                KeyCode::Down => Action::Down,
                KeyCode::Left => Action::Left,
                KeyCode::Right => Action::Right,
                KeyCode::PageUp => Action::PageUp,
                KeyCode::PageDown => Action::PageDown,
                KeyCode::Home => Action::Home,
                KeyCode::End => Action::End,
                KeyCode::Enter => Action::Enter,
                KeyCode::Esc => Action::Escape,
                KeyCode::Backspace => Action::Backspace,
                KeyCode::Delete => Action::Delete,
                KeyCode::Char(c) if !ctrl => Action::Char(c),
                _ => return None,
            })
        }
        Event::Paste(text) => Some(Action::Paste(text)),
        Event::Resize(w, h) => Some(Action::Resize(w, h)),
        Event::Mouse(mouse) => match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => Some(Action::Click(mouse.column, mouse.row)),
            MouseEventKind::ScrollUp => Some(Action::WheelUp(mouse.column, mouse.row)),
            MouseEventKind::ScrollDown => Some(Action::WheelDown(mouse.column, mouse.row)),
            _ => None,
        },
        Event::FocusGained | Event::FocusLost => None,
    }
}
