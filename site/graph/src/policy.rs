//! Recompute the site's first winning placement using the workspace game.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
pub use tetris_game::TetrisPiece as Piece;
use tetris_game::{StandardTetris, TetrisGameConfig, TetrisPieceBagState};

pub const COLUMNS: usize = StandardTetris::COLS;
pub type Board = tetris_game::TetrisBoard<COLUMNS, { StandardTetris::ROWS }>;
type Move = tetris_game::TetrisPiecePlacement<COLUMNS>;
pub const BAG_SIZE: usize = Piece::all().len();
pub const FULL: u8 = TetrisPieceBagState::FULL_MASK;
pub const PIECE_CELLS: u32 = 4;

// Each digit stores one solid column's height, including the empty column.
const MAX_REFILL_HEIGHT: u32 = 6;
const HEIGHT_RADIX: usize = MAX_REFILL_HEIGHT as usize + 1;
const KEY_SPACE: usize = HEIGHT_RADIX.pow(COLUMNS as u32);
const REFILL_BOARDS: u32 = 1_045_374;
pub const FAMILY_DIGEST: &str = "ecfbe731f7daa8e7cb470a328fbbe70e56521b2cdeb820a8ea327ba3d28285b3";

// A bounded per-worker memo. A collision only evicts an answer, and a hit
// requires equality of every column and the remaining pieces.
const SLOTS: usize = 1 << 15;
const HASH_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
const SUBSETS: usize = 1 << COLUMNS;
const BAGS: usize = FULL as usize + 1;
const RECORDED_TURNS: usize = 3584;

// To test whether *all* draws can be answered, try awkward shapes first.
// This order never changes the placement order for the actual draw.
const DRAW_ORDER: [Piece; BAG_SIZE] = [
    Piece::O,
    Piece::S,
    Piece::Z,
    Piece::T,
    Piece::J,
    Piece::L,
    Piece::I,
];

// Each entry is either zero or a single bit in that piece's catalog. A
// placement found on one branch is often useful after a different draw.
// A hint affects search order only. Each candidate still has to win.
type Hints = [u64; BAG_SIZE];

#[derive(Clone, Copy)]
struct Answer {
    board: Board,
    mask: u8,
    wins: bool,
}

thread_local! {
    static MEMO: std::cell::RefCell<Vec<Answer>> = std::cell::RefCell::new(
        vec![Answer { board: Board::new(), mask: 0, wins: false }; SLOTS]
    );
}

fn slot(board: Board, mask: u8) -> usize {
    let mut key = u64::from(mask);
    for pair in board.as_limbs().chunks_exact(2) {
        key = key.wrapping_mul(HASH_MULTIPLIER) ^ ((u64::from(pair[0]) << 32) | u64::from(pair[1]));
    }
    (key.wrapping_mul(HASH_MULTIPLIER) >> (64 - SLOTS.ilog2())) as usize
}

/// A set of missing columns must be covered by the horizontal spans of the
/// remaining placements. Ignore vertical alignment, so this is necessary only.
/// One bit per placement keeps first-winning order even after filtering.
struct Spans {
    allowed: Vec<[u64; SUBSETS]>,
}

impl Spans {
    fn new(catalog: &[Vec<Move>; BAG_SIZE]) -> Self {
        let mut covered = vec![[false; SUBSETS]; BAGS];
        covered[0][0] = true;
        let mut allowed = vec![[0; SUBSETS]; BAG_SIZE * BAGS];
        for mask in 1..=FULL {
            for piece in Piece::all() {
                let flag = piece.mask();
                if mask & flag == 0 {
                    continue;
                }
                let rest = (mask ^ flag) as usize;
                let row = &mut allowed[mask as usize * BAG_SIZE + piece.index() as usize];
                for (ordinal, m) in catalog[piece.index() as usize].iter().enumerate() {
                    let width = piece.width(m.orientation.rotation);
                    let span = ((1 << width) - 1) << m.orientation.column.inner();
                    for (gaps, bits) in row.iter_mut().enumerate() {
                        if covered[rest][gaps & !span] {
                            covered[mask as usize][gaps] = true;
                            *bits |= 1 << ordinal;
                        }
                    }
                }
            }
        }
        Self { allowed }
    }
}

pub struct Policy {
    spans: Spans,
    membership: Vec<u64>,
    catalog: [Vec<Move>; BAG_SIZE],
}

impl Policy {
    pub fn load() -> Result<Self> {
        let bytes = include_bytes!("../../src/family/leaf.gaps");
        ensure!(
            format!("{:x}", Sha256::digest(bytes)) == FAMILY_DIGEST,
            "unexpected refill list"
        );
        let mut membership = vec![0_u64; KEY_SPACE.div_ceil(64)];
        let mut half = 0;
        let mut shift = 0;
        for byte in bytes {
            half += usize::from(byte & 127) << shift;
            if *byte >= 128 {
                shift += 7;
                continue;
            }
            let key = 2 * half;
            let mut mirror = 0;
            let mut digits = key;
            for _ in 0..COLUMNS {
                mirror = HEIGHT_RADIX * mirror + digits % HEIGHT_RADIX;
                digits /= HEIGHT_RADIX;
            }
            for k in [key, mirror] {
                membership[k / 64] |= 1 << (k % 64);
            }
            half += 1;
            shift = 0;
        }
        ensure!(membership.iter().map(|v| v.count_ones()).sum::<u32>() == REFILL_BOARDS);

        // The two vertical J names are swapped between Bend and Rust.
        let catalog = Piece::all().map(|piece| {
            let mut placements = Move::all_from_piece(piece).to_vec();
            if piece == Piece::J {
                placements.sort_by_key(|m| match m.orientation.rotation.index() {
                    1 => 3,
                    3 => 1,
                    other => other,
                });
            }
            placements
        });
        Ok(Self {
            spans: Spans::new(&catalog),
            membership,
            catalog,
        })
    }

    #[inline(always)]
    pub fn listed(&self, board: Board) -> bool {
        let mut key = 0;
        for &bits in board.as_limbs() {
            if bits >> MAX_REFILL_HEIGHT != 0 || bits & (bits + 1) != 0 {
                return false;
            }
            key = key * HEIGHT_RADIX + bits.count_ones() as usize;
        }
        self.membership[key / 64] & (1 << (key % 64)) != 0
    }

    fn wins(&self, board: Board, mask: u8, hints: &mut Hints) -> bool {
        let Some(gaps) = forced(board, mask) else {
            return false;
        };
        let i = slot(board, mask);
        let saved = MEMO.with_borrow(|cache| cache[i]);
        if saved.mask == mask && saved.board == board {
            return saved.wins;
        }
        let wins = DRAW_ORDER.into_iter().all(|piece| {
            mask & piece.mask() == 0 || self.reply(board, mask, piece, gaps, hints).is_some()
        });
        MEMO.with_borrow_mut(|cache| cache[i] = Answer { board, mask, wins });
        wins
    }

    pub fn choose(&self, board: Board, mask: u8, piece: Piece) -> Option<(Move, Board)> {
        if mask > FULL {
            return None;
        }
        // The span table leaves every absent draw with zero allowed moves.
        // The actual draw must always take the first winning placement
        // in catalog order, regardless of previous boards or worker order.
        let gaps = forced(board, mask)?;
        self.reply(board, mask, piece, gaps, &mut Hints::default())
    }

    fn reply(
        &self,
        board: Board,
        mask: u8,
        piece: Piece,
        gaps: usize,
        hints: &mut Hints,
    ) -> Option<(Move, Board)> {
        let remaining = mask ^ piece.mask();
        let p = piece.index() as usize;
        let mut allowed = self.spans.allowed[mask as usize * BAG_SIZE + p][gaps];

        if remaining == 0 {
            // No recursive call or hints are needed on the final draw.
            while allowed != 0 {
                let m = self.catalog[p][allowed.trailing_zeros() as usize];
                let previous = allowed;
                allowed &= allowed - 1;
                debug_assert_eq!(allowed.count_ones() + 1, previous.count_ones());
                let mut next = board;
                if !next.apply_piece_placement(m).is_lost && self.listed(next) {
                    return Some((m, next));
                }
            }
            return None;
        }

        // A stale hint outside this mask is a miss. Once tried, remove
        // only that bit and continue with the untouched catalog order.
        let preferred = allowed & hints[p];
        let mut choices = if preferred == 0 { allowed } else { preferred };
        while choices != 0 {
            let i = choices.trailing_zeros();
            let bit = 1 << i;
            let previous = allowed;
            allowed &= !bit;
            debug_assert_eq!(allowed.count_ones() + 1, previous.count_ones());
            choices = allowed;
            let m = self.catalog[p][i as usize];
            let mut next = board;
            if !next.apply_piece_placement(m).is_lost && self.wins(next, remaining, hints) {
                hints[p] = bit;
                return Some((m, next));
            }
        }
        None
    }
}

// As in player.ts, cells above a buried hole must disappear before refill.
// Drop a candidate if it needs more columns or cells than the bag provides.
#[inline(always)]
fn forced(board: Board, mask: u8) -> Option<usize> {
    let columns = board.as_limbs();
    let rows = columns.iter().fold(0, |m, c| m | (c & (c + 1)));
    if rows == 0 {
        return Some(0);
    }
    let left = mask.count_ones();
    let mut cost = 0;
    let mut gaps = 0;
    for (i, &bits) in columns.iter().enumerate() {
        let missing = rows & !bits;
        gaps |= usize::from(missing != 0) << i;
        cost += missing.count_ones();
    }
    (cost <= PIECE_CELLS * left).then_some(gaps)
}

pub fn replay() -> Result<()> {
    let policy = Policy::load()?;
    let mut board = Board::new();
    let mut mask = FULL;
    let start = std::time::Instant::now();
    let mut game = include_str!("../../tests/fixtures/ready-game.txt").lines();
    ensure!(game.next() == Some("READY"), "invalid replay header");
    let mut count = 0;
    for (i, line) in game.enumerate() {
        let values = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<u32>, _>>()?;
        ensure!(values.len() == 14, "malformed row at {i}");
        let remaining = u8::try_from(values[3])?;
        let piece = Piece::all()
            .into_iter()
            .find(|p| p.mask() == mask ^ remaining)
            .with_context(|| format!("bad draw at {i}"))?;
        let (m, next) = policy
            .choose(board, mask, piece)
            .with_context(|| format!("no reply at {i}"))?;
        let result = board.apply_piece_placement(m);
        ensure!(
            u32::from(m.orientation.rotation.index()) * 90 == values[0]
                && u32::from(m.orientation.column.inner()) == values[1]
                && result.lines_cleared == values[2]
                && !result.is_lost
                && board == next
                && next.as_limbs() == &values[4..],
            "different move at {i}"
        );
        mask = if remaining == 0 { FULL } else { remaining };
        count += 1;
    }
    ensure!(count == RECORDED_TURNS, "truncated replay");
    eprintln!("matched {count} in {:.3}s", start.elapsed().as_secs_f32());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_order_visits_every_draw_once() {
        let mut order = DRAW_ORDER.map(|piece| piece.index());
        order.sort_unstable();
        assert_eq!(order, Piece::all().map(|piece| piece.index()));
    }

    #[test]
    fn collisions_require_both_the_bag_and_all_columns_to_match() -> Result<()> {
        let policy = Policy::load()?;
        // Five drops into the native recording. Two draws suffice to test
        // both cache keys, even with all search optimizations disabled.
        let board = Board::from_limbs([7, 7, 3, 7, 4, 3, 1, 1, 4, 7]);
        let mask = Piece::T.mask() | Piece::Z.mask();
        let i = slot(board, mask);
        let mut hints = [0; 7];
        let other = Board::from_limbs([7, 7, 3, 7, 4, 3, 1, 1, 4, 6]);
        for (wrong_board, wrong_mask) in [(other, mask), (board, Piece::O.mask())] {
            MEMO.with_borrow_mut(|cache| {
                cache[i] = Answer {
                    board: wrong_board,
                    mask: wrong_mask,
                    wins: false,
                };
            });
            assert!(policy.wins(board, mask, &mut hints));
            let saved = MEMO.with_borrow(|cache| cache[i]);
            assert_eq!((saved.board, saved.mask, saved.wins), (board, mask, true));
        }
        // An exact cache hit never enters the placement search.
        let mut fresh = [0; 7];
        assert!(policy.wins(board, mask, &mut fresh));
        assert_eq!(fresh, [0; 7]);
        // Exercise the upper boundary without searching an entire bag.
        let empty = Board::new();
        let m = policy.catalog[Piece::O.index() as usize][0];
        let mut next = empty;
        assert!(!next.apply_piece_placement(m).is_lost);
        let rest = FULL ^ Piece::O.mask();
        MEMO.with_borrow_mut(|cache| {
            cache[slot(next, rest)] = Answer {
                board: next,
                mask: rest,
                wins: true,
            };
        });
        assert_eq!(policy.choose(empty, FULL, Piece::O), Some((m, next)));
        Ok(())
    }

    #[test]
    fn hints_preserve_exhaustive_two_draw_answers() -> Result<()> {
        let policy = Policy::load()?;
        let mut multiple = 0;
        let mut fallback = 0;
        let mut draws = 0;
        for line in include_str!("../../tests/fixtures/ready-game.txt")
            .lines()
            .skip(1)
        {
            let values = line
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<u32>, _>>()?;
            let mask = u8::try_from(values[3])?;
            if mask.count_ones() != 2 {
                continue;
            }
            let board = Board::from_limbs(values[4..].try_into()?);
            for piece in Piece::all().into_iter().filter(|p| p.mask() & mask != 0) {
                // Independent reference: try every pair of placements without
                // the cache, cost test, span filter or search-order hints.
                let p = piece.index() as usize;
                let q = (mask ^ piece.mask()).trailing_zeros() as usize;
                let mut winners = Vec::new();
                for (i, &m) in policy.catalog[p].iter().enumerate() {
                    let mut next = board;
                    if !next.apply_piece_placement(m).is_lost
                        && policy.catalog[q].iter().any(|&last| {
                            let mut end = next;
                            !end.apply_piece_placement(last).is_lost && policy.listed(end)
                        })
                    {
                        winners.push((i, (m, next)));
                    }
                }
                let &(_, first) = winners.first().context("missing second-to-last reply")?;
                assert_eq!(policy.choose(board, mask, piece), Some(first));
                // Excluding the requested draw must fail even when adding
                // it to the bag would give a solvable position.
                assert_eq!(policy.choose(board, mask ^ piece.mask(), piece), None);
                draws += 1;

                let gaps = forced(board, mask).context("rejected a solvable board")?;
                let mut hints = [1 << 63; 7];
                assert_eq!(
                    policy.reply(board, mask, piece, gaps, &mut hints),
                    Some(first)
                );
                assert_eq!(hints[p], 1 << winners[0].0);
                if let Some(&(i, other)) = winners.get(1) {
                    hints[p] = 1 << i;
                    assert_eq!(
                        policy.reply(board, mask, piece, gaps, &mut hints),
                        Some(other)
                    );
                    assert_eq!(policy.choose(board, mask, piece), Some(first));
                    multiple += 1;
                }
                let mut losing = policy.spans.allowed[mask as usize * 7 + p][gaps];
                for (i, _) in winners {
                    losing &= !(1 << i);
                }
                if losing != 0 {
                    hints[p] = 1 << losing.trailing_zeros();
                    assert_eq!(
                        policy.reply(board, mask, piece, gaps, &mut hints),
                        Some(first)
                    );
                    fallback += 1;
                }
            }
        }
        assert_eq!(draws, 2 * RECORDED_TURNS / 7);
        assert!(multiple > 0 && fallback > 0);
        Ok(())
    }

    #[test]
    fn a_refill_is_a_listed_solid_board() -> Result<()> {
        let policy = Policy::load()?;
        assert!(policy.listed(Board::new()));
        let mut columns = [0; 10];
        for bits in [2, 5, 127] {
            columns[3] = bits;
            assert!(!policy.listed(Board::from_limbs(columns)));
        }
        assert!(
            policy
                .choose(Board::new(), Piece::O.mask(), Piece::J)
                .is_none()
        );
        assert!(policy.choose(Board::new(), 255, Piece::O).is_none());
        Ok(())
    }

    #[test]
    fn forced_row_cost_and_span_follow_the_board() -> Result<()> {
        let policy = Policy::load()?;
        let mut columns = [0; 10];
        columns[0] = 2;
        let board = Board::from_limbs(columns);
        assert_eq!(forced(board, Piece::O.mask()), None);
        assert_eq!(forced(board, FULL), Some(0b1111111110));
        assert_eq!(forced(Board::new(), FULL), Some(0));
        columns[1] = 2;
        // Two overhangs on the same row. Exactly eight material cells
        // suffice for the row, regardless of whether a placement fits.
        let board = Board::from_limbs(columns);
        assert_eq!(forced(board, 3), Some(0b1111111100));
        assert_eq!(forced(board, 1), None);
        for p in Piece::all() {
            for mask in 0..=FULL {
                if mask & p.mask() == 0 {
                    assert_eq!(
                        policy.spans.allowed[mask as usize * 7 + p.index() as usize],
                        [0; SUBSETS]
                    );
                }
            }
            let choices = &policy.catalog[p.index() as usize];
            let spans = &policy.spans.allowed[p.mask() as usize * 7 + p.index() as usize];
            for (i, m) in choices.iter().enumerate() {
                let span =
                    ((1 << p.width(m.orientation.rotation)) - 1) << m.orientation.column.inner();
                for (mask, bits) in spans.iter().enumerate() {
                    assert_eq!(bits & (1 << i) != 0, mask & !span == 0);
                }
            }
        }
        Ok(())
    }
}
