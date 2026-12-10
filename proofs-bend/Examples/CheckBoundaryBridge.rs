use std::collections::BTreeMap;
use std::error::Error;
use std::io::{self, BufRead};

use tetris_game::{
    Column, Rotation, TetrisBoard, TetrisPiece, TetrisPieceBagState, TetrisPieceOrientation,
    TetrisPiecePlacement,
};

const COLS: usize = 10;
const ROWS: usize = 20;
type Board = TetrisBoard<COLS, ROWS>;
type Placement = TetrisPiecePlacement<COLS>;
type Panel = BTreeMap<[u32; COLS], Vec<Placement>>;

fn placement(p: &str, r: &str, c: &str) -> Result<Placement, Box<dyn Error>> {
    let piece = *TetrisPiece::all()
        .get(p.parse::<usize>()?)
        .ok_or("invalid piece index")?;
    let rotation = *Rotation::ALL
        .get(r.parse::<usize>()?)
        .ok_or("invalid rotation index")?;
    // The two engines give the vertical J sprites opposite rotation labels.
    let rotation = match (piece, rotation) {
        (TetrisPiece::J, Rotation::R90) => Rotation::R270,
        (TetrisPiece::J, Rotation::R270) => Rotation::R90,
        _ => rotation,
    };
    let column = c.parse::<u8>()?;
    if usize::from(column) + usize::from(piece.width(rotation)) > COLS {
        return Err("out-of-bounds column in legal-placement panel".into());
    }

    Ok(Placement {
        piece,
        orientation: TetrisPieceOrientation {
            rotation,
            column: Column::new(column),
        },
    })
}

fn board(fields: &[&str]) -> Result<[u32; COLS], Box<dyn Error>> {
    let mut values = [0; COLS];
    if fields.len() != COLS {
        return Err("invalid board width".into());
    }
    for (value, field) in values.iter_mut().zip(fields) {
        *value = field.parse()?;
    }
    Ok(values)
}

fn reveal(mask: u8, piece: TetrisPiece) -> Result<Option<u8>, Box<dyn Error>> {
    let mut bag = TetrisPieceBagState::try_from(mask)?;
    if bag.empty() {
        bag.fill();
    }
    if !bag.contains(piece) {
        return Ok(None);
    }
    bag.remove(piece);
    Ok(Some(u8::from(bag)))
}

fn check_placement(fields: &[&str], panels: &mut Panel) -> Result<bool, Box<dyn Error>> {
    let prefix = fields.get(..14).ok_or("missing placement fields")?;
    let limbs = board(&prefix[..COLS])?;
    let mut state = Board::from_limbs(limbs);
    if state.is_lost() || limbs.into_iter().fold(u32::MAX, |a, b| a & b) != 0 {
        return Err("panel requires normalized, live source boards".into());
    }

    let action = placement(prefix[10], prefix[11], prefix[12])?;
    let remaining =
        reveal(prefix[13].parse()?, action.piece)?.ok_or("placement used an unavailable draw")?;
    let next = state.apply_piece_placement(action);
    match &fields[14..] {
        ["lost"] if next.is_lost => {}
        ["played", lines, mask, rest @ ..]
            if !next.is_lost
                && remaining == mask.parse::<u8>()?
                && next.lines_cleared == lines.parse::<u32>()?
                && *state.as_limbs() == board(rest)? => {}
        _ => return Err("placement result mismatch".into()),
    }
    panels.entry(limbs).or_default().push(action);
    Ok(next.is_lost)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut masks = [[false; 7]; 128];
    let mut panels = Panel::new();
    let mut draws = 0;
    let mut places = 0;
    let mut losses = 0;
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let fields: Vec<_> = line.split(',').collect();
        match fields.as_slice() {
            ["b", mask, piece, next] => {
                let mask = mask.parse::<u8>()?;
                let id = piece.parse::<usize>()?;
                let seen = masks
                    .get_mut(usize::from(mask))
                    .and_then(|row| row.get_mut(id))
                    .ok_or("invalid bag case")?;
                if *seen {
                    return Err("duplicate bag case".into());
                }
                match reveal(mask, TetrisPiece::all()[id])? {
                    Some(remaining) if remaining == next.parse::<u8>()? => {}
                    None if *next == "-" => {}
                    _ => return Err("draw result mismatch".into()),
                }
                *seen = true;
                draws += 1;
            }
            ["p", rest @ ..] => {
                losses += usize::from(
                    check_placement(rest, &mut panels)
                        .map_err(|error| format!("line {}: {error}: {line}", index + 1))?,
                );
                places += 1;
            }
            _ => return Err("unrecognized panel record".into()),
        }
    }
    if masks.iter().flatten().any(|seen| !seen) || panels.is_empty() || losses == 0 {
        return Err("incomplete bridge panel".into());
    }
    let expected: std::collections::BTreeSet<_> =
        Placement::ALL_PLACEMENTS.iter().copied().collect();
    for actions in panels.values() {
        let actual: std::collections::BTreeSet<_> = actions.iter().copied().collect();
        if actions.len() != expected.len() || actual != expected {
            return Err("Bend and Rust legal placement catalogues differ".into());
        }
    }

    println!(
        "agreed on {draws} draws and {places} placements across {} boards ({losses} losses)",
        panels.len()
    );
    Ok(())
}
