//! Replay a PRUNE_STREAM chunk with the canonical Rust game.
//!
//! Run `replay FAMILY.txt ROOTS.txt STREAM.bin`. Roots must be a nonempty subset
//! of the family. Each record covers one whole bag from one root, in any order.
//! The solid six-row encoding applies only at bag boundaries. Inside each bag
//! the exact 20×10 board and remaining kinds determine the next decisions.

use std::collections::HashSet;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;
use std::slice;

use tetris_game::{
    TetrisBoard, TetrisPiece as Piece, TetrisPieceBagState as Bag, TetrisPiecePlacement,
};

type Board = TetrisBoard<10, 20>;
type Placement = TetrisPiecePlacement<10>;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

const DRAW_ORDER: [Piece; 7] = [
    Piece::I,
    Piece::J,
    Piece::L,
    Piece::O,
    Piece::S,
    Piece::T,
    Piece::Z,
];
const _: () = assert!(Bag::from_pieces(DRAW_ORDER).count() == 7);

// Without even a single shared position, one edge per nonempty draw prefix.
const MAX_MOVES: usize = 7 + 42 + 210 + 840 + 2_520 + 5_040 + 5_040;

/// Derive the stream's orientation ranks from drops at column zero, without
/// relying on either the producer's rotation labels or a hand-written mapping.
fn move_catalog() -> Result<[[Option<Placement>; 256]; 7]> {
    let mut catalog = [[None; 256]; 7];
    for piece in DRAW_ORDER {
        let placements = Placement::all_from_piece(piece);
        let mut shapes = Vec::new();
        for &placement in placements {
            if placement.orientation.column.inner() != 0 {
                continue;
            }
            let mut board = Board::new();
            let result = board.apply_piece_placement(placement);
            if result.is_lost || result.lines_cleared != 0 {
                return Err(format!("invalid empty-board drop for {placement:?}").into());
            }
            let mut mask = 0u16;
            for y in 0..4 {
                for x in 0..4 {
                    mask |= u16::from(board.get_bit(x, y)) << (4 * y + x);
                }
            }
            if mask.count_ones() != 4 || shapes.iter().any(|&(other, _)| other == mask) {
                return Err(format!("invalid or duplicate orientation for {piece:?}").into());
            }
            shapes.push((mask, placement.orientation.rotation));
        }
        shapes.sort_unstable();

        for &placement in placements {
            let rank = shapes
                .iter()
                .position(|&(_, r)| r == placement.orientation.rotation)
                .ok_or("missing orientation at column zero")?;
            let code = rank * 16 + usize::from(placement.orientation.column.inner());
            catalog[usize::from(piece.index())][code] = Some(placement);
        }
    }
    Ok(catalog)
}

/// Every accepted column is uniquely determined by its height. Ten base-7
/// digits give an exact index in 0..7^10, using about 34 MiB per bitset.
fn boundary_bit(board: &Board) -> Option<(usize, u64)> {
    let mut index = 0;
    for &column in board.as_limbs() {
        if column > 63 || column & (column + 1) != 0 {
            return None;
        }
        index = 7 * index + column.count_ones() as usize;
    }
    Some((index / 64, 1 << (index % 64)))
}

struct Boundaries {
    words: Vec<u64>,
    count: u64,
}

impl Boundaries {
    fn read(path: &Path, family: Option<&Self>) -> Result<Self> {
        let mut input = BufReader::new(File::open(path)?);
        let mut set = Self {
            words: vec![0; 7usize.pow(10).div_ceil(64)],
            count: 0,
        };
        let mut line = String::new();
        loop {
            line.clear();
            let n = input.by_ref().take(513).read_line(&mut line)?;
            if n == 0 {
                break;
            }
            if n > 512 {
                return Err(format!("{}:{}: overlong line", path.display(), set.count + 1).into());
            }
            set.insert(&line, family)
                .map_err(|e| format!("{}:{}: {e}", path.display(), set.count + 1))?;
        }
        if set.count == 0 {
            return Err(format!("{}: empty board list", path.display()).into());
        }
        Ok(set)
    }

    fn insert(&mut self, line: &str, family: Option<&Self>) -> Result<()> {
        let mut fields = line.split_ascii_whitespace();
        let mut columns = [0; 10];
        for column in &mut columns {
            *column = fields.next().ok_or("missing column")?.parse()?;
        }
        if fields.next().is_some() {
            return Err("extra column".into());
        }
        let (word, bit) = boundary_bit(&Board::from_limbs(columns))
            .ok_or("expected solid columns of height at most six")?;
        if !columns.contains(&0) {
            return Err("full bottom row".into());
        }
        if family.is_some_and(|set| set.words[word] & bit == 0) {
            return Err("root outside the family".into());
        }
        if self.words[word] & bit != 0 {
            return Err("duplicate board".into());
        }
        self.words[word] |= bit;
        self.count += 1;
        Ok(())
    }
}

struct Replay {
    family: Boundaries,
    catalog: [[Option<Placement>; 256]; 7],
    seen: HashSet<(Board, Bag)>,
    positions: u64,
    edges: u64,
    leaves: u64,
    lines: u64,
    digest: u32,
}

impl Replay {
    fn walk(&mut self, board: Board, mut bag: Bag, moves: &mut slice::Iter<'_, u8>) -> Result<()> {
        // Only a root starts exhausted. The last draw ends at a family lookup.
        if bag.empty() {
            bag.fill();
        }
        if !self.seen.insert((board, bag)) {
            return Ok(());
        }
        self.positions += 1;

        for piece in DRAW_ORDER {
            if !bag.contains(piece) {
                continue;
            }
            let &code = moves.next().ok_or("missing move")?;
            let Some(placement) = self.catalog[usize::from(piece.index())][usize::from(code)]
            else {
                return Err(format!("illegal move {code:#04x} for {piece:?}").into());
            };
            let mut rest = bag;
            rest.remove(piece);
            let mut next = board;
            let result = next.apply_piece_placement(placement);
            if result.is_lost {
                return Err(format!("losing placement {placement:?}").into());
            }

            // Hash every post-clear edge in DFS order, including repeated
            // successors. Rust and Bend both store the raw mask in OISZTLJ order.
            self.edges += 1;
            self.lines += u64::from(result.lines_cleared);
            let suffix = [u32::from(u8::from(rest)), result.lines_cleared];
            for value in next.as_limbs().iter().copied().chain(suffix) {
                self.digest = (self.digest ^ value).wrapping_mul(16_777_619);
            }

            if rest.empty() {
                self.leaves += 1;
                if boundary_bit(&next).is_none_or(|(i, bit)| self.family.words[i] & bit == 0) {
                    return Err(
                        format!("endpoint outside the family: {:?}", next.as_limbs()).into(),
                    );
                }
            } else {
                self.walk(next, rest, moves)?;
            }
        }
        Ok(())
    }

    fn stream(&mut self, mut pending: Boundaries, mut input: impl Read) -> Result<()> {
        let mut buffer = [0; MAX_MOVES];
        let mut records = 0u64;
        loop {
            match read_bytes(&mut input)? {
                [b'R'] => {}
                [b'Z'] => break,
                [b'L'] => return Err("producer found no strategy".into()),
                [b'X'] => return Err("producer walk failed".into()),
                [tag] => return Err(format!("unknown tag {tag:#04x}").into()),
            }
            records += 1;
            let mut columns = [0; 10];
            for column in &mut columns {
                *column = u32::from_le_bytes(read_bytes(&mut input)?);
            }
            let root = Board::from_limbs(columns);
            let (word, bit) = boundary_bit(&root).ok_or("invalid stream root")?;
            if pending.words[word] & bit == 0 {
                return Err(format!("duplicate or unexpected root {columns:?}").into());
            }
            pending.words[word] &= !bit;
            pending.count -= 1;

            let n = u64::from_le_bytes(read_bytes(&mut input)?);
            let bytes = buffer
                .get_mut(..usize::try_from(n)?)
                .ok_or("too many moves")?;
            input.read_exact(bytes)?;
            let mut moves = bytes.iter();
            self.seen.clear();
            self.walk(root, Bag::try_from(0)?, &mut moves)
                .map_err(|e| {
                    format!(
                        "record {records}, root {columns:?}, after {} moves: {e}",
                        bytes.len() - moves.len()
                    )
                })?;
            if moves.len() != 0 {
                return Err(format!("record {records}: extra moves").into());
            }
        }
        if u64::from_le_bytes(read_bytes(&mut input)?) != records {
            return Err("incorrect end record count".into());
        }
        if pending.count != 0 {
            return Err(format!("missing {} roots", pending.count).into());
        }
        if input.read(&mut [0])? != 0 {
            return Err("data after end record".into());
        }
        Ok(())
    }
}

fn read_bytes<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    let [_, family, roots, stream] = args.as_slice() else {
        return Err("usage: replay FAMILY.txt ROOTS.txt STREAM.bin".into());
    };

    let family = Boundaries::read(Path::new(family), None)?;
    let pending = Boundaries::read(Path::new(roots), Some(&family))?;
    let root_count = pending.count;
    let mut replay = Replay {
        family,
        catalog: move_catalog()?,
        seen: HashSet::new(),
        positions: 0,
        edges: 0,
        leaves: 0,
        lines: 0,
        digest: 0,
    };
    replay.stream(pending, BufReader::new(File::open(stream)?))?;
    println!(
        "RUST_REPLAY_OK family={} roots={root_count} positions={} edges={} leaves={} lines={} digest={}",
        replay.family.count,
        replay.positions,
        replay.edges,
        replay.leaves,
        replay.lines,
        replay.digest
    );
    Ok(())
}
