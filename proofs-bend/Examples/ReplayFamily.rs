//! Replay PRUNE_STREAM certificates with the canonical Rust game.
//!
//! Run `replay FAMILY.txt ROOTS.txt STREAM.bin`. Roots must be a nonempty subset
//! of the family. Each record covers one whole bag from one root, in any order.
//!
//! Run `replay --full FAMILY.txt STREAM.bin ...` for a family containing the
//! empty board. Supply exactly one representative of each reflection orbit
//! across all streams. Each move is also replayed on the reflected state.
//! Counts and digests cover the original edges in stream order. Individual
//! stream receipts do not establish coverage. Only RUST_FULL_OK does.
//!
//! The solid six-row encoding applies only at bag boundaries. Inside each bag
//! the exact 20×10 board and remaining kinds determine the next decisions.

use std::collections::{HashMap, HashSet};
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
type Catalog = [[Option<(Placement, Placement)>; 256]; 7];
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

fn mirror_board(board: &Board) -> Board {
    let mut columns = *board.as_limbs();
    columns.reverse();
    Board::from_limbs(columns)
}

fn mirror_piece(piece: Piece) -> Piece {
    match piece {
        Piece::S => Piece::Z,
        Piece::Z => Piece::S,
        Piece::L => Piece::J,
        Piece::J => Piece::L,
        Piece::O | Piece::I | Piece::T => piece,
    }
}

fn mirror_bag(bag: Bag) -> Bag {
    let mut reflected = Bag::full();
    for piece in DRAW_ORDER {
        if !bag.contains(piece) {
            reflected.remove(mirror_piece(piece));
        }
    }
    reflected
}

/// Drops at column zero determine orientation ranks. Reflecting the complete
/// empty-board footprint identifies a unique legal move for the opposite side,
/// independently of the producer's rotation labels and column arithmetic.
fn move_catalog() -> Result<Catalog> {
    let mut footprints = HashMap::new();
    let mut shapes: [Vec<_>; 7] = std::array::from_fn(|_| Vec::new());
    for &placement in Placement::ALL_PLACEMENTS {
        let piece = placement.piece;
        let mut board = Board::new();
        let result = board.apply_piece_placement(placement);
        if result.is_lost || result.lines_cleared != 0 {
            return Err(format!("invalid empty-board drop for {placement:?}").into());
        }
        if footprints.insert((piece, board), placement).is_some() {
            return Err(format!("duplicate placement for {piece:?}").into());
        }

        if placement.orientation.column.inner() == 0 {
            let mut mask = 0u16;
            for y in 0..4 {
                for x in 0..4 {
                    mask |= u16::from(board.get_bit(x, y)) << (4 * y + x);
                }
            }
            if mask.count_ones() != 4 {
                return Err(format!("invalid orientation for {piece:?}").into());
            }
            shapes[usize::from(piece.index())].push((mask, placement.orientation.rotation));
        }
    }
    for orientations in &mut shapes {
        orientations.sort_unstable();
    }

    let mut catalog = [[None; 256]; 7];
    for (&(piece, board), &placement) in &footprints {
        let index = usize::from(piece.index());
        let rank = shapes[index]
            .iter()
            .position(|&(_, r)| r == placement.orientation.rotation)
            .ok_or("missing orientation at column zero")?;
        let code = rank * 16 + usize::from(placement.orientation.column.inner());
        let &reflected = footprints
            .get(&(mirror_piece(piece), mirror_board(&board)))
            .ok_or("missing reflected placement")?;
        catalog[index][code] = Some((placement, reflected));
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

#[derive(Clone)]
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

    fn contains(&self, board: &Board) -> bool {
        boundary_bit(board).is_some_and(|(word, bit)| self.words[word] & bit != 0)
    }

    fn consume(&mut self, board: &Board) -> Result<()> {
        let (word, bit) = boundary_bit(board).ok_or("invalid stream root")?;
        if self.words[word] & bit == 0 {
            return Err(format!("duplicate or unexpected root {:?}", board.as_limbs()).into());
        }
        self.words[word] &= !bit;
        self.count -= 1;
        Ok(())
    }

    fn check_complete(&self) -> Result<()> {
        if self.count != 0 || self.words.iter().any(|&word| word != 0) {
            return Err(format!("missing {} roots", self.count).into());
        }
        Ok(())
    }
}

#[derive(Default)]
struct Counts {
    roots: u64,
    symmetric: u64,
    positions: u64,
    edges: u64,
    leaves: u64,
    lines: u64,
}

struct Replay<'a> {
    family: &'a Boundaries,
    catalog: &'a Catalog,
    full: bool,
    seen: HashSet<(Board, Bag)>,
    counts: Counts,
    digest: u32,
}

impl Replay<'_> {
    fn walk(&mut self, board: Board, mut bag: Bag, moves: &mut slice::Iter<'_, u8>) -> Result<()> {
        // Only a root starts exhausted. The last draw ends at a family lookup.
        if bag.empty() {
            bag.fill();
        }
        if !self.seen.insert((board, bag)) {
            return Ok(());
        }
        self.counts.positions += 1;
        let mirror = self.full.then(|| (mirror_board(&board), mirror_bag(bag)));

        for piece in DRAW_ORDER {
            if !bag.contains(piece) {
                continue;
            }
            let &code = moves.next().ok_or("missing move")?;
            let Some((placement, reflected)) =
                self.catalog[usize::from(piece.index())][usize::from(code)]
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

            // This includes edges into shared states and moves from symmetric
            // roots. The reflected child must be the reflection of the actual
            // child, so the same DFS also covers all reflected continuations.
            if let Some((mut other, mut other_rest)) = mirror {
                if reflected.piece != mirror_piece(piece) || !other_rest.contains(reflected.piece) {
                    return Err("invalid reflected draw".into());
                }
                other_rest.remove(reflected.piece);
                let other_result = other.apply_piece_placement(reflected);
                if other_result != result
                    || other != mirror_board(&next)
                    || other_rest != mirror_bag(rest)
                {
                    return Err(format!("reflected transition mismatch for {placement:?}").into());
                }
                if other_rest.empty() && !self.family.contains(&other) {
                    return Err(format!(
                        "reflected endpoint outside the family: {:?}",
                        other.as_limbs()
                    )
                    .into());
                }
            }

            // Hash every post-clear edge in DFS order, including repeated
            // successors. Rust and Bend both store the raw mask in OISZTLJ order.
            self.counts.edges += 1;
            self.counts.lines += u64::from(result.lines_cleared);
            let suffix = [u32::from(u8::from(rest)), result.lines_cleared];
            for value in next.as_limbs().iter().copied().chain(suffix) {
                self.digest = (self.digest ^ value).wrapping_mul(16_777_619);
            }

            if rest.empty() {
                self.counts.leaves += 1;
                if !self.family.contains(&next) {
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

    fn stream(&mut self, pending: &mut Boundaries, mut input: impl Read) -> Result<()> {
        let mut buffer = [0; MAX_MOVES];
        loop {
            match read_bytes(&mut input)? {
                [b'R'] => {}
                [b'Z'] => break,
                [b'L'] => return Err("producer found no strategy".into()),
                [b'X'] => return Err("producer walk failed".into()),
                [tag] => return Err(format!("unknown tag {tag:#04x}").into()),
            }
            self.counts.roots += 1;
            let records = self.counts.roots;
            let mut columns = [0; 10];
            for column in &mut columns {
                *column = u32::from_le_bytes(read_bytes(&mut input)?);
            }
            let root = Board::from_limbs(columns);
            pending.consume(&root)?;
            if self.full {
                let reflected = mirror_board(&root);
                if reflected == root {
                    self.counts.symmetric += 1;
                } else {
                    pending.consume(&reflected)?;
                }
            }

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
        if u64::from_le_bytes(read_bytes(&mut input)?) != self.counts.roots {
            return Err("incorrect end record count".into());
        }
        if self.full && self.counts.roots == 0 {
            return Err("empty stream".into());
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
    const USAGE: &str = "usage: replay FAMILY.txt ROOTS.txt STREAM.bin
       replay --full FAMILY.txt STREAM.bin ...";

    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (family, roots, streams) = match args.as_slice() {
        [flag, family, streams @ ..] if flag == "--full" && !streams.is_empty() => {
            (family, None, streams)
        }
        [family, roots, stream] => (family, Some(roots), slice::from_ref(stream)),
        _ => return Err(USAGE.into()),
    };

    let family = Boundaries::read(Path::new(family), None)?;
    let full = roots.is_none();
    let mut pending = if let Some(roots) = roots {
        Boundaries::read(Path::new(roots), Some(&family))?
    } else {
        if !family.contains(&Board::new()) {
            return Err("family does not contain the empty board".into());
        }
        family.clone()
    };
    let catalog = move_catalog()?;
    let mut total = Counts::default();
    for stream in streams {
        let mut replay = Replay {
            family: &family,
            catalog: &catalog,
            full,
            seen: HashSet::new(),
            counts: Counts::default(),
            digest: 0,
        };
        let path = Path::new(stream);
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        replay
            .stream(&mut pending, BufReader::new(file))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !full {
            pending.check_complete()?;
        }
        let counts = replay.counts;
        println!(
            "RUST_REPLAY_OK family={} roots={} positions={} edges={} leaves={} lines={} digest={}",
            family.count,
            counts.roots,
            counts.positions,
            counts.edges,
            counts.leaves,
            counts.lines,
            replay.digest
        );
        total.roots += counts.roots;
        total.symmetric += counts.symmetric;
        total.positions += counts.positions;
        total.edges += counts.edges;
        total.leaves += counts.leaves;
        total.lines += counts.lines;
    }
    if full {
        pending.check_complete()?;
        if 2 * total.roots - total.symmetric != family.count {
            return Err("inconsistent reflection orbit count".into());
        }
        println!(
            "RUST_FULL_OK family={} streams={} roots={} symmetric={} positions={} edges={} leaves={} lines={}",
            family.count,
            streams.len(),
            total.roots,
            total.symmetric,
            total.positions,
            total.edges,
            total.leaves,
            total.lines
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflection_commutes_with_every_draw() -> Result<()> {
        for bits in 0..=Bag::FULL_MASK {
            let mut bag = Bag::try_from(bits)?;
            let mut other = mirror_bag(bag);
            assert_eq!(mirror_bag(other), bag);
            if bag.empty() {
                bag.fill();
            }
            if other.empty() {
                other.fill();
            }
            for piece in Piece::all() {
                let reflected = mirror_piece(piece);
                assert_eq!(bag.contains(piece), other.contains(reflected));
                if bag.contains(piece) {
                    let (mut rest, mut other_rest) = (bag, other);
                    rest.remove(piece);
                    other_rest.remove(reflected);
                    assert_eq!(mirror_bag(rest), other_rest);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn every_legal_placement_has_an_inverse_reflection() -> Result<()> {
        let catalog = move_catalog()?;
        let pairs: HashMap<_, _> = catalog.into_iter().flatten().flatten().collect();
        assert_eq!(pairs.len(), Placement::ALL_PLACEMENTS.len());
        for placement in Placement::ALL_PLACEMENTS {
            let reflected = pairs[placement];
            assert_eq!(reflected.piece, mirror_piece(placement.piece));
            assert_eq!(pairs[&reflected], *placement);
            let width = placement.piece.width(placement.orientation.rotation);
            let left = placement.orientation.column.inner();
            assert_eq!(reflected.orientation.column.inner(), 10 - width - left);
        }
        Ok(())
    }
}
