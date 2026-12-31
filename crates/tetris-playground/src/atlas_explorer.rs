//! Shared terminal explorer for the in-memory and RocksDB placement tables.
//! Each backend decides whether the remaining bag participates in its lookup key.

use crate::bags::{PIECES_PER_BAG, next_bag_state};
use TetrisPiece::{I, J, L, O, S, T, Z};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use rand::seq::IteratorRandom;
use ratatui::{
    Frame,
    layout::{Constraint, Layout},
    style::Color,
    widgets::{Block, List, ListItem, Paragraph},
};
use std::io;
use tetris_game::{
    TetrisBoard, TetrisPiece, TetrisPieceBagState, TetrisPieceOrientation, TetrisPiecePlacement,
};

// These numbers are keyboard shortcuts. They differ from the engine's piece indices.
const SHORTCUTS: [(char, TetrisPiece); PIECES_PER_BAG] = [
    ('O', O),
    ('I', I),
    ('L', L),
    ('J', J),
    ('S', S),
    ('Z', Z),
    ('T', T),
];

type Choices = [Option<TetrisPiecePlacement<10>>; PIECES_PER_BAG];

/// Both formats store a rotation-major byte. Only canonical, fitting placements
/// from the engine catalog can be offered to the user.
pub fn decode_orientation(piece: TetrisPiece, index: u8) -> io::Result<TetrisPieceOrientation<10>> {
    let mask = TetrisPieceOrientation::<10>::bitmask_from_piece(piece);
    if index as usize >= TetrisPieceOrientation::<10>::TOTAL_NUM_ORIENTATIONS
        || mask.inner() & (1u64 << index) == 0
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid orientation {index} for {piece}"),
        ));
    }
    Ok(TetrisPieceOrientation::from_index(index))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Position {
    board: TetrisBoard<10, 20>,
    bag: TetrisPieceBagState,
    lines: u64,
}

impl Position {
    fn choices(
        self,
        mut lookup: impl FnMut(
            TetrisBoard<10, 20>,
            TetrisPieceBagState,
            TetrisPiece,
        ) -> io::Result<Option<TetrisPieceOrientation<10>>>,
    ) -> io::Result<Choices> {
        let mut choices = [None; PIECES_PER_BAG];
        for (slot, (_, piece)) in choices.iter_mut().zip(SHORTCUTS) {
            if self.bag.contains(piece)
                && let Some(orientation) = lookup(self.board, self.bag, piece)?
            {
                *slot = Some(TetrisPiecePlacement { piece, orientation });
            }
        }
        Ok(choices)
    }
}

struct Timeline {
    entries: Vec<Position>,
    cursor: usize,
}

impl Timeline {
    fn new() -> Self {
        Self {
            entries: vec![Position::default()],
            cursor: 0,
        }
    }

    fn current(&self) -> Position {
        self.entries[self.cursor]
    }

    fn play(&mut self, placement: TetrisPiecePlacement<10>) -> bool {
        let mut next = self.current();
        let Some(bag) = next_bag_state(next.bag, placement.piece) else {
            return false;
        };
        let outcome = next.board.apply_piece_placement(placement);
        if outcome.is_lost {
            return false;
        }
        next.bag = bag;
        next.lines += u64::from(outcome.lines_cleared);
        self.cursor += 1;
        self.entries.truncate(self.cursor);
        self.entries.push(next);
        true
    }

    fn navigate(&mut self, code: KeyCode, choices: &Choices) -> bool {
        match code {
            KeyCode::Left if self.cursor > 0 => self.cursor -= 1,
            KeyCode::Right if self.cursor + 1 < self.entries.len() => self.cursor += 1,
            KeyCode::Char(key) => {
                let chosen = match key.to_ascii_uppercase() {
                    'R' => choices.iter().flatten().copied().choose(&mut rand::rng()),
                    digit @ '1'..='7' => choices[digit as usize - '1' as usize],
                    letter => SHORTCUTS
                        .iter()
                        .position(|&(name, _)| name == letter)
                        .and_then(|index| choices[index]),
                };
                return chosen.is_some_and(|placement| self.play(placement));
            }
            _ => return false,
        }
        true
    }

    fn render(&self, frame: &mut Frame, choices: &Choices) {
        use Constraint::{Length, Min, Percentage};
        let [main, controls] = Layout::vertical([Min(0), Length(3)]).areas(frame.area());
        let [board_area, sidebar] =
            Layout::horizontal([Percentage(50), Percentage(50)]).areas(main);
        let [stats, pieces] = Layout::vertical([Length(8), Min(0)]).areas(sidebar);
        let Position { board, bag, lines } = self.current();

        frame.render_widget(
            Paragraph::new(board.to_string()).block(Block::bordered().title("Board")),
            board_area,
        );
        let text = format!(
            "Position: {}/{}\nFilled Cells: {}\nHeight: {}\nHoles: {}\nLines Cleared: {lines}",
            self.cursor,
            self.entries.len() - 1,
            board.count(),
            board.height(),
            board.total_holes()
        );
        frame.render_widget(
            Paragraph::new(text).block(Block::bordered().title("Statistics")),
            stats,
        );
        let rows = SHORTCUTS.iter().enumerate().map(|(index, &(_, piece))| {
            let (label, color) = if !bag.contains(piece) {
                ("not in bag", Color::DarkGray)
            } else if choices[index].is_some() {
                ("in DB", Color::Green)
            } else {
                ("NOT in DB", Color::Red)
            };
            ListItem::new(format!("{}. {piece} ({label})", index + 1)).style(color)
        });
        frame.render_widget(
            List::new(rows).block(Block::bordered().title("Select Piece")),
            pieces,
        );
        frame.render_widget(
            Paragraph::new("← → Navigate | 1-7 or O/I/L/J/S/Z/T Select Piece | R Random | Q Quit")
                .block(Block::bordered().title("Controls")),
            controls,
        );
    }
}

/// Explore a table from an empty board. Each visit resolves one choice for
/// each remaining piece. Repainting on resize never queries the table again.
pub fn explore(
    mut lookup: impl FnMut(
        TetrisBoard<10, 20>,
        TetrisPieceBagState,
        TetrisPiece,
    ) -> io::Result<Option<TetrisPieceOrientation<10>>>,
) -> io::Result<()> {
    ratatui::run(|terminal| {
        let mut timeline = Timeline::new();
        let mut choices = timeline.current().choices(&mut lookup)?;
        loop {
            terminal.draw(|frame| timeline.render(frame, &choices))?;
            loop {
                match event::read()? {
                    Event::Resize(..) => break,
                    Event::Key(key) if key.kind != KeyEventKind::Release => match key.code {
                        KeyCode::Esc | KeyCode::Char('q' | 'Q') => return Ok(()),
                        code if timeline.navigate(code, &choices) => {
                            choices = timeline.current().choices(&mut lookup)?;
                            break;
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};

    fn first(piece: TetrisPiece) -> TetrisPiecePlacement<10> {
        TetrisPiecePlacement::all_from_piece(piece)[0]
    }

    #[test]
    fn stored_bytes_accept_exactly_the_engine_catalog() {
        for piece in TetrisPiece::all() {
            let catalog = TetrisPiecePlacement::<10>::all_from_piece(piece);
            for index in u8::MIN..=u8::MAX {
                let expected = catalog
                    .iter()
                    .map(|p| p.orientation)
                    .find(|o| o.index() == index);
                let result = decode_orientation(piece, index);
                if let Err(error) = &result {
                    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                }
                assert_eq!(result.ok(), expected, "{piece} {index}");
            }
        }
    }

    #[test]
    fn shortcuts_agree_on_piece_board_and_bag() -> io::Result<()> {
        let choices =
            Position::default().choices(|_, _, piece| Ok(Some(first(piece).orientation)))?;
        for (piece, keys) in [
            (O, "1Oo"),
            (I, "2Ii"),
            (L, "3Ll"),
            (J, "4Jj"),
            (S, "5Ss"),
            (Z, "6Zz"),
            (T, "7Tt"),
        ] {
            for key in keys.chars() {
                let mut history = Timeline::new();
                assert!(history.navigate(KeyCode::Char(key), &choices));
                let mut expected = Position::default();
                expected.bag.remove(piece);
                assert!(!expected.board.apply_piece_placement(first(piece)).is_lost);
                assert_eq!(history.current(), expected, "{key}");
            }
        }
        Ok(())
    }

    #[test]
    fn missing_moves_and_undrawable_pieces_cannot_be_selected() -> io::Result<()> {
        let mut history = Timeline::new();
        history.entries[0].bag = TetrisPieceBagState::from_pieces([O, S]);
        let start = history.current();
        let mut queries = vec![];
        let choices = start.choices(|board, bag, piece| {
            assert_eq!((board, bag), (start.board, start.bag));
            queries.push(piece);
            Ok((piece == S).then(|| first(S).orientation))
        })?;
        assert_eq!(queries, [O, S]);
        assert_eq!(
            choices.iter().flatten().copied().collect::<Vec<_>>(),
            [first(S)]
        );
        for code in [
            KeyCode::Left,
            KeyCode::Right,
            KeyCode::Enter,
            KeyCode::Char('0'),
            KeyCode::Char('8'),
            KeyCode::Char('I'),
            KeyCode::Char('O'),
            KeyCode::Char('1'),
        ] {
            assert!(!history.navigate(code, &choices));
        }
        assert!(!history.navigate(KeyCode::Char('r'), &[None; 7]));
        assert_eq!(history.current(), start);
        assert!(history.navigate(KeyCode::Char('R'), &choices));
        assert_eq!(history.current().bag, TetrisPieceBagState::from_pieces([O]));
        let failure = start.choices(|_, _, _| Err(io::Error::from(io::ErrorKind::Interrupted)));
        assert_eq!(
            failure.expect_err("lookup failure").kind(),
            io::ErrorKind::Interrupted
        );
        Ok(())
    }

    #[test]
    fn history_restores_lines_and_refill_and_only_branches_on_success() {
        let mut history = Timeline::new();
        let before = Position {
            board: TetrisBoard::from_limbs([0, 0, 3, 3, 3, 3, 3, 3, 3, 3]),
            bag: TetrisPieceBagState::from_pieces([O]),
            lines: 5,
        };
        history.entries[0] = before;
        assert!(history.play(first(O)));
        let cleared = Position {
            lines: 7,
            ..Position::default()
        };
        assert_eq!(history.current(), cleared);
        assert!(history.navigate(KeyCode::Left, &[None; 7]));
        assert_eq!(history.current(), before);
        assert!(!history.play(first(T)));
        assert!(history.navigate(KeyCode::Right, &[None; 7]));
        assert_eq!(history.current(), cleared);
        assert!(history.play(first(T)));
        assert!(history.navigate(KeyCode::Left, &[None; 7]));
        assert!(history.play(first(I)));
        assert!(!history.navigate(KeyCode::Right, &[None; 7]));
        assert_eq!(history.entries.len(), 3);
        assert!(!history.current().bag.contains(I));
        assert!(history.current().bag.contains(T));
    }

    #[test]
    fn a_losing_move_leaves_the_timeline_untouched() {
        let mut history = Timeline::new();
        history.entries[0].board =
            TetrisBoard::from_limbs([(1 << 20) - 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(history.play(TetrisPiecePlacement::all_from_piece(O)[1]));
        assert!(history.navigate(KeyCode::Left, &[None; 7]));
        let original = history.entries.clone();
        assert!(!history.play(first(O)));
        assert_eq!(history.entries, original);
        assert_eq!(history.cursor, 0);
        assert!(history.navigate(KeyCode::Right, &[None; 7]));
    }

    #[test]
    fn render_distinguishes_bag_lookup_and_missing_moves_even_after_resize() -> anyhow::Result<()> {
        let mut history = Timeline::new();
        assert!(history.play(first(O)));
        let choices = history
            .current()
            .choices(|_, _, piece| Ok((piece == L).then(|| first(L).orientation)))?;
        let mut terminal = Terminal::new(TestBackend::new(88, 30))?;
        terminal.draw(|frame| history.render(frame, &choices))?;
        let buffer = terminal.backend().buffer();
        let rows = buffer
            .content
            .chunks(88)
            .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
            .collect::<Vec<_>>();
        for label in [
            "Position: 1/1",
            "Filled Cells: 4",
            "Lines Cleared: 0",
            "R Random",
            "Q Quit",
        ] {
            assert!(rows.iter().any(|row| row.contains(label)), "{label}");
        }
        for (label, color) in [
            ("1. O (not in bag)", Color::DarkGray),
            ("2. I (NOT in DB)", Color::Red),
            ("3. L (in DB)", Color::Green),
        ] {
            let line = rows
                .iter()
                .position(|row| row.contains(label))
                .expect("piece label");
            assert_eq!(buffer.content[line * 88 + 45].fg, color);
        }
        let mut tiny = Terminal::new(TestBackend::new(5, 3))?;
        tiny.draw(|frame| history.render(frame, &choices))?;
        Ok(())
    }
}
