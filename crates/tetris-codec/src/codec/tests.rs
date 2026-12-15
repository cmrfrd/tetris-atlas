//! Admission, round-trip and table audits against an independent engine oracle.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "Test dimensions are bounded; random-word casts intentionally retain low bits."
)]

use super::*;
use crate::decision_table::{StoredNode, StoredNodes, rank, unrank};
use crate::table_format::{ACCEPT, NarrowNode, REJECT, WideNode};
use std::sync::LazyLock;
use tetris_game::{
    StandardTetris, TetrisGame, TetrisPiece, TetrisPieceBagState, TetrisPiecePlacement,
};

/// A full-bag test game with configurable dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Game<const COLS: usize, const ROWS: usize>;

impl<const COLS: usize, const ROWS: usize> TetrisGameConfig for Game<COLS, ROWS> {
    const ROWS: usize = ROWS;
    const COLS: usize = COLS;
    const PIECE_SET: TetrisPieceBagState = TetrisPieceBagState::full();
}

type Standard = BoardCodec<StandardTetris, 4, 2>;
const CODEC: Standard = Standard::new();

/// Plain-integer shorthands over the public interface, for tests that enumerate or
/// sample IDs. Each converts through [`BoardId`], so out-of-range integers are errors.
impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> BoardCodec<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    fn len(&self) -> u64 {
        Self::BOARD_COUNT
    }

    fn id_u64(&self, board: &TetrisBoard<{ C::COLS }, { C::ROWS }>) -> Result<u64, Error>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        self.encode(board).map(u64::from)
    }

    fn id_rows_u64(&self, rows: &[u16; ROWS]) -> Result<u64, Error> {
        self.encode_rows(rows).map(u64::from)
    }

    fn board_from_u64(&self, id: u64) -> Result<TetrisBoard<{ C::COLS }, { C::ROWS }>, Error>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        Ok(self.decode(BoardId::try_from(id)?))
    }

    fn rows_from_u64(&self, id: u64) -> Result<[u16; ROWS], Error> {
        Ok(self.decode_rows(BoardId::try_from(id)?))
    }
}

/// Checks that typed codec handles retain no per-instance configuration storage.
#[test]
fn codec_handles_are_zero_sized() {
    assert_eq!(std::mem::size_of::<Standard>(), 0);
    assert_eq!(std::mem::size_of::<BoardCodec<StandardTetris, 4, 1>>(), 0);
    assert_eq!(std::mem::size_of::<BoardCodec<Game<6, 20>, 3, 2>>(), 0);
    assert_eq!(std::mem::size_of::<BoardCodec<StandardTetris, 20, 0>>(), 0);
}

/// Recomputes every stored zero-branch count bottom-up with u128 arithmetic, and checks
/// that every path decides every cell in order.
fn check_table_counts(table: &DecisionTable, cells: usize) {
    let records: Vec<_> = match table.nodes {
        StoredNodes::Narrow(nodes) => nodes
            .iter()
            .map(|n| (n.zero(), n.one(), n.zero_count()))
            .collect(),
        StoredNodes::Wide(nodes) => nodes
            .iter()
            .map(|n| (n.zero(), n.one(), n.zero_count()))
            .collect(),
    };
    assert!(records.len() >= 2);

    // The accepting terminal sits after the last cell; every node decides the cell
    // before its children's.
    let mut cell_of = vec![cells; records.len()];
    let mut boards = vec![0u128; records.len()];
    boards[ACCEPT as usize] = 1;

    for (index, &(zero, one, zero_count)) in records.iter().enumerate().skip(2) {
        let zero = zero as usize;
        let one = one as usize;
        assert!(zero < index && one < index, "children precede their parent");

        let accepting_child = if zero == REJECT as usize { one } else { zero };
        assert_ne!(
            accepting_child, REJECT as usize,
            "a node accepts some board"
        );
        let cell = cell_of[accepting_child] - 1;
        for child in [zero, one] {
            assert!(
                child == REJECT as usize || cell_of[child] == cell + 1,
                "node {index} skips a cell"
            );
        }
        cell_of[index] = cell;

        assert_eq!(u128::from(zero_count), boards[zero], "node {index}");
        boards[index] = boards[zero] + boards[one];
        assert!(boards[index] > 0 && boards[index] <= u128::from(u64::MAX));
    }

    let root = table.root as usize;
    assert!(root < records.len());
    assert_eq!(cell_of[root], 0, "the root decides the first cell");
    assert_eq!(boards[root], u128::from(table.board_count));
}

/// Covers both record widths, odd widths with undecided cells, and one-column boards.
#[test]
fn stored_counts_match_independent_bottom_up_counting() {
    check_table_counts(BoardCodec::<Game<1, 20>, 3, 2>::TABLE, 3);
    check_table_counts(BoardCodec::<Game<3, 20>, 3, 2>::TABLE, 9);
    check_table_counts(BoardCodec::<Game<5, 20>, 2, 1>::TABLE, 10);
    check_table_counts(BoardCodec::<Game<6, 20>, 3, 2>::TABLE, 18);
    check_table_counts(Standard::TABLE, 40);
    check_table_counts(BoardCodec::<Game<9, 20>, 20, 0>::TABLE, 180);
    check_table_counts(BoardCodec::<StandardTetris, 20, 0>::TABLE, 200);
}

/// Ensures the audit rejects a deliberately incorrect stored zero-branch count.
#[test]
#[should_panic(expected = "node 2")]
fn count_audit_rejects_a_corrupt_zero_branch_count() {
    const TERMINAL: NarrowNode = NarrowNode {
        zero: 0,
        one: 0,
        zero_count: 0,
    };
    // The only node accepts one board through its zero branch but stores a count of zero.
    static NODES: [NarrowNode; 3] = [
        TERMINAL,
        TERMINAL,
        NarrowNode {
            zero: 1,
            one: 0,
            zero_count: 0,
        },
    ];
    let table = DecisionTable {
        max_holes: 0,
        root: 2,
        board_count: 1,
        nodes: StoredNodes::Narrow(&NODES),
        prefix: &[],
    };

    check_table_counts(&table, 1);
}

/// Compares encoding through the prefix jumps with the plain walk on the same graph.
fn check_prefix_ranking<const R: usize, const H: usize>()
where
    GameDimensions<StandardTetris, R, H>: SupportedConfiguration,
{
    let codec = BoardCodec::<StandardTetris, R, H>::new();
    let table = BoardCodec::<StandardTetris, R, H>::TABLE;
    assert!(!table.prefix.is_empty());
    let without_prefix = DecisionTable {
        max_holes: table.max_holes,
        root: table.root,
        board_count: table.board_count,
        nodes: table.nodes,
        prefix: &[],
    };

    let samples = if codec.len() <= 32_768 {
        codec.len()
    } else {
        4096
    };
    let mut seed = 0x38d1_a45b_c701_942e;
    for id in [0, codec.len() - 1]
        .into_iter()
        .chain((0..samples).map(|index| {
            if codec.len() <= 32_768 {
                index
            } else {
                random(&mut seed) % codec.len()
            }
        }))
    {
        let rows = codec.rows_from_u64(id).expect("valid prefix fixture");
        let is_occupied = |cell: usize| rows[R - 1 - cell % R] & (1 << (cell / R)) != 0;
        assert_eq!(without_prefix.rank(10 * R, is_occupied), Some(id));
        assert_eq!(table.rank(10 * R, is_occupied), Some(id));
    }
}

/// Exhausts a small configuration and samples larger ones, including a tall board.
#[test]
fn prefix_jumps_preserve_ids() {
    check_prefix_ranking::<2, 0>();
    check_prefix_ranking::<4, 2>();
    check_prefix_ranking::<6, 0>();
    check_prefix_ranking::<20, 0>();

    // A board with fewer cells than a prefix covers stores none.
    assert!(BoardCodec::<Game<1, 20>, 3, 2>::TABLE.prefix.is_empty());
}

/// Encodes the boards pictured in the README and in `generator/admission_rules.rs`.
///
/// Row masks are listed bottom row first; bit `x` is column `x`.
#[test]
fn documented_rule_pictures_have_the_outcomes_shown() {
    let four_columns = BoardCodec::<Game<4, 20>, 4, 0>::new();
    assert_eq!(
        four_columns.encode_rows(&[0b0111, 0b0110, 0b0111, 0]),
        Err(Error::TooManyHoles)
    );
    assert_eq!(
        four_columns.encode_rows(&[0b1101, 0b1111, 0, 0]),
        Err(Error::FullRow)
    );
    assert_eq!(
        four_columns.encode_rows(&[0b1011, 0, 0b1001, 0]),
        Err(Error::EmptyInternalRow)
    );

    let six_columns = BoardCodec::<Game<6, 20>, 4, 2>::new();
    assert_eq!(
        six_columns.encode_rows(&[0b110111, 0b110111, 0b100010, 0b010001]),
        Err(Error::UnsupportedTopRun)
    );
    assert_eq!(
        six_columns.encode_rows(&[0b001101, 0b000101, 0b000100, 0b000101]),
        Err(Error::ImpossibleBoard)
    );
    assert!(
        six_columns
            .encode_rows(&[0b110111, 0b110001, 0b010001, 0b010001])
            .is_ok()
    );
}

/// A canonical placement applied to an empty standard board.
struct Footprint {
    placement: TetrisPiecePlacement<{ crate::limits::MAX_COLS }>,
    columns: [u32; crate::limits::MAX_COLS],
    height: usize,
}
static FOOTPRINTS: LazyLock<Vec<Footprint>> = LazyLock::new(|| {
    TetrisPiecePlacement::<{ crate::limits::MAX_COLS }>::ALL_PLACEMENTS
        .iter()
        .copied()
        .map(|placement| {
            let mut b = TetrisBoard::<{ crate::limits::MAX_COLS }, { StandardTetris::ROWS }>::new();
            b.apply_piece_placement(placement);
            Footprint {
                placement,
                columns: b.as_limbs().to_owned(),
                height: b.height() as usize,
            }
        })
        .collect()
});

/// Independent engine oracle. Tests use widths <= the engine's placement inventory.
pub(crate) fn has_predecessor<C: TetrisGameConfig, const R: usize>(rows: &[u16; R]) -> bool
where
    [(); C::COLS]:,
    [(); C::ROWS]:,
{
    let columns =
        std::array::from_fn(|x| (0..R).fold(0u32, |v, y| v | (u32::from((rows[y] >> x) & 1) << y)));

    let target = TetrisBoard::<{ C::COLS }, { C::ROWS }>::from_limbs(columns);
    for shape in FOOTPRINTS.iter() {
        if shape.height > R
            || shape
                .columns
                .iter()
                .enumerate()
                .any(|(x, &v)| x >= C::COLS && v != 0)
        {
            continue;
        }

        for dy in 0..=R - shape.height {
            if !(0..C::COLS)
                .all(|x| (shape.columns[x] << dy) & columns[x] == shape.columns[x] << dy)
            {
                continue;
            }

            let mut before =
                TetrisBoard::<{ C::COLS }, { C::ROWS }>::from_limbs(std::array::from_fn(|x| {
                    columns[x] & !(shape.columns[x] << dy)
                }));
            let cols = before.as_limbs().to_owned();
            if (0..before.height()).any(|y| cols.iter().all(|c| c & (1 << y) == 0)) {
                continue;
            }

            let result = before.apply_piece_placement(tetris_game::TetrisPiecePlacement {
                piece: shape.placement.piece,
                orientation: tetris_game::TetrisPieceOrientation {
                    rotation: shape.placement.orientation.rotation,
                    column: tetris_game::Column::new(shape.placement.orientation.column.inner()),
                },
            });

            if result.lines_cleared == 0 && before == target {
                return true;
            }
        }
    }

    false
}

/// Checks admission with independent cell scans and engine predecessor replay.
pub(crate) fn admitted<C: TetrisGameConfig, const R: usize, const H: usize>(rows: &[u16; R]) -> bool
where
    [(); C::COLS]:,
    [(); C::ROWS]:,
{
    let full = (1u16 << C::COLS) - 1;
    if rows.iter().any(|&r| r & !full != 0) {
        return false;
    }

    let height = rows.iter().rposition(|&r| r != 0).map_or(0, |y| y + 1);
    if rows[..height].iter().any(|&r| r == 0 || r == full) {
        return false;
    }

    let (mut divisor, mut width) = (4, C::COLS);
    while width != 0 {
        (divisor, width) = (width, divisor % width);
    }

    if rows.iter().map(|r| r.count_ones() as usize).sum::<usize>() % divisor != 0 {
        return false;
    }

    let mut holes = 0;
    for x in 0..C::COLS {
        if let Some(top) = rows.iter().rposition(|r| r & (1 << x) != 0) {
            holes += rows[..top].iter().filter(|r| **r & (1 << x) == 0).count();
        }
    }

    if holes > H {
        return false;
    }

    if C::COLS > 4 && R >= 4 && holes == 1 {
        let columns: [u32; C::COLS] = std::array::from_fn(|x| {
            rows.iter().enumerate().fold(0, |column, (y, row)| {
                column | (u32::from((row >> x) & 1) << y)
            })
        });
        let hole_col = columns
            .iter()
            .position(|&column| column.count_ones() < 32 - column.leading_zeros())
            .expect("one hole has a column");
        let hole_height = (32 - columns[hole_col].leading_zeros()) as usize;
        let hole_row = (((1u32 << hole_height) - 1) ^ columns[hole_col]).trailing_zeros() as usize;
        let mut cap_mask = 0u16;
        let mut family = hole_height == R && hole_row > 0 && hole_row + 4 >= R;
        for (x, &column) in columns.iter().enumerate() {
            let column_height = (32 - column.leading_zeros()) as usize;
            if column_height == R {
                cap_mask |= 1 << x;
            } else {
                family &= column_height <= hole_row;
            }
        }

        if family && cap_mask.count_ones() > 1 && cap_mask & (cap_mask << 1) == 0 {
            return false;
        }
    }

    if C::COLS >= 4 && height == R && R >= 2 {
        let mut unsupported = 0;
        let mut x = 0;
        while x < C::COLS {
            if rows[R - 1] & (1 << x) == 0 {
                x += 1;
                continue;
            }

            let start = x;
            let mut supported = false;
            while x < C::COLS && rows[R - 1] & (1 << x) != 0 {
                supported |= rows[R - 2] & (1 << x) != 0;
                x += 1;
            }

            if !supported {
                unsupported += 1;
                if unsupported > 1 || x - start > 3 {
                    return false;
                }
            }
        }
    }
    !(height == R
        && R <= 28
        && C::COLS > 4
        && (rows[R - 1] & !(rows[R - 1] << 1)).count_ones() > 1
        && !has_predecessor::<C, R>(rows))
}

/// Checks known one-hole counts, typed IDs and graph traversal boundaries.
fn one_hole_api<const R: usize>(count: u64, bits: u32)
where
    GameDimensions<StandardTetris, R, 1>: SupportedConfiguration,
{
    let codec = BoardCodec::<StandardTetris, R, 1>::new();
    assert_eq!(codec.len(), count);
    assert_eq!(BoardCodec::<StandardTetris, R, 1>::ID_BITS, bits);
    assert!(codec.table_payload_bytes() > 0);
    assert_eq!(BoardCodec::<StandardTetris, R, 1>::ID_BYTES, 4);

    let mut seed = 0xb38a_8f21_0731_c42d;
    for id in [0, 1, count / 2, count - 1]
        .into_iter()
        .chain((0..256).map(|_| random(&mut seed) % count))
    {
        let board = codec
            .board_from_u64(id)
            .expect("valid fixture in one_hole_api");
        let rows = codec
            .rows_from_u64(id)
            .expect("valid fixture in one_hole_api");
        assert_eq!(codec.id_u64(&board), Ok(id));
        assert_eq!(codec.id_rows_u64(&rows), Ok(id));

        let typed = codec.encode(&board).expect("valid fixture in one_hole_api");
        assert_eq!(u64::from(typed), id);
        assert_eq!(codec.decode(typed), board);
        assert_eq!(codec.encode_rows(&rows), Ok(typed));
        assert_eq!(codec.decode_rows(typed), rows);
    }

    assert_eq!(codec.board_from_u64(count), Err(Error::InvalidId));
    assert_eq!(codec.rows_from_u64(count), Err(Error::InvalidId));
    assert_eq!(codec.rows_from_u64(u64::MAX), Err(Error::InvalidId));
    assert_eq!(codec.id_rows_u64(&[1 << 10; R]), Err(Error::InvalidRowMask));
    assert_eq!(
        codec.id_u64(&TetrisBoard::from_limbs([1 << R; 10])),
        Err(Error::HeightExceeded)
    );
}

#[test]
fn one_hole_graphs_preserve_counts_and_use_dense_u32_ids() {
    one_hole_api::<4>(58_149_719, 26);
    one_hole_api::<5>(459_948_915, 29);
    one_hole_api::<6>(2_551_894_523, 32);
    let codec = BoardCodec::<StandardTetris, 4, 1>::new();
    let impossible = TetrisBoard::from_limbs([11, 0, 15, 0, 3, 3, 0, 0, 1, 0]);
    assert_eq!(codec.id_u64(&impossible), Err(Error::ImpossibleBoard));
}

/// Checks the shared family across hole budgets using a small even-width game.
fn closed_family<const H: usize>()
where
    GameDimensions<Game<6, 20>, 4, H>: SupportedConfiguration,
{
    let codec = BoardCodec::<Game<6, 20>, 4, H>::new();
    let before = [11, 0, 15, 1, 0, 0];
    let target = [11, 0, 15, 1, 3, 3];
    for columns in [before, target] {
        let board = TetrisBoard::from_limbs(columns);
        assert_eq!(codec.id_u64(&board), Err(Error::ImpossibleBoard));
    }

    // A legal final move does not establish that its predecessor is reachable.
    let action = TetrisPiecePlacement::<6>::ALL_PLACEMENTS
        .iter()
        .copied()
        .find(|p| p.piece == TetrisPiece::O && usize::from(p.orientation.column.inner()) == 4)
        .expect("O placement at column four exists");
    let mut replay = TetrisBoard::<6, 20>::from_limbs(before);
    assert_eq!(replay.apply_piece_placement(action).lines_cleared, 0);
    assert_eq!(*replay.as_limbs(), target);
}

#[test]
fn closed_family_rejection_is_shared_across_hole_budgets() {
    closed_family::<1>();
    closed_family::<2>();
    closed_family::<3>();
    closed_family::<4>();
}

#[test]
fn odd_width_floor_hole_still_requires_a_nonempty_predecessor() {
    let codec = BoardCodec::<Game<5, 20>, 4, 1>::new();
    let board = TetrisBoard::from_limbs([14, 0, 15, 0, 0]);
    assert_eq!(codec.id_u64(&board), Err(Error::ImpossibleBoard));

    let reachable = TetrisBoard::from_limbs([3, 3, 0, 0, 0]);
    let id = codec.id_u64(&reachable).expect("a floor O is admitted");
    assert_eq!(codec.board_from_u64(id), Ok(reachable));
}

/// Advances the fixed-seed xorshift stream used by mutation tests.
fn random(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Compares every small raw board with the independent admission oracle.
fn exhaustive<C: TetrisGameConfig, const R: usize, const H: usize>()
where
    GameDimensions<C, R, H>: SupportedConfiguration,
    [(); C::COLS]:,
    [(); C::ROWS]:,
{
    let codec = BoardCodec::<C, R, H>::new();
    let mut seen = vec![false; codec.len() as usize];
    for bits in 0..1u64 << (C::COLS * R) {
        let rows = std::array::from_fn(|y| ((bits >> (y * C::COLS)) & ((1 << C::COLS) - 1)) as u16);
        let result = codec.id_rows_u64(&rows);
        assert_eq!(result.is_ok(), admitted::<C, R, H>(&rows), "{rows:?}");

        if let Ok(id) = result {
            assert!(!seen[id as usize], "collision: {rows:?}");
            seen[id as usize] = true;
            assert_eq!(codec.rows_from_u64(id), Ok(rows));

            let b = codec
                .board_from_u64(id)
                .expect("valid fixture in exhaustive");
            assert_eq!(codec.id_u64(&b), Ok(id));
        }
    }

    assert!(seen.into_iter().all(|x| x));
    assert_eq!(codec.rows_from_u64(codec.len()), Err(Error::InvalidId));
}

#[test]
/// Compares every small raw board with the independent admission oracle.
fn exhaustive_small_carriers_match_engine_rule_with_dense_coverage() {
    exhaustive::<Game<2, 20>, 3, 1>();
    exhaustive::<Game<3, 20>, 3, 2>();
    exhaustive::<Game<4, 20>, 2, 1>();
    exhaustive::<Game<5, 20>, 2, 1>();
    exhaustive::<Game<5, 20>, 2, 4>();
    exhaustive::<Game<6, 20>, 2, 1>();
    exhaustive::<Game<5, 20>, 4, 1>();
}

/// Audits freshly built graphs for every hole cap of one odd-width board: admission
/// matches the oracle, and IDs follow the lexicographic order of the cells.
#[test]
fn fresh_graphs_match_engine_admission_across_hole_caps() {
    use crate::generator::{CodecConfiguration, build_graph};

    let predicates: [fn(&[u16; 3]) -> bool; 5] = [
        admitted::<Game<5, 20>, 3, 0>,
        admitted::<Game<5, 20>, 3, 1>,
        admitted::<Game<5, 20>, 3, 2>,
        admitted::<Game<5, 20>, 3, 3>,
        admitted::<Game<5, 20>, 3, 4>,
    ];

    for (holes, admitted) in predicates.into_iter().enumerate() {
        let graph = build_graph(CodecConfiguration::new(5, 3, holes))
            .expect("supported configurations build");
        let nodes: Vec<WideNode> = graph
            .nodes
            .iter()
            .map(|node| WideNode {
                zero: node.zero,
                one: node.one,
                zero_count: node.zero_count,
            })
            .collect();
        let mut next_id = 0;

        // Counting upward visits boards in the codec's order: by column, top cell first.
        for code in 0u32..1 << 15 {
            let rows = std::array::from_fn(|y| {
                (0..5).fold(0u16, |row, x| {
                    row | ((((code >> ((4 - x) * 3 + y)) & 1) as u16) << x)
                })
            });
            let actual = rank(&nodes, graph.root, &[], 15, |cell| {
                code & (1 << (14 - cell)) != 0
            });

            if !admitted(&rows) {
                assert_eq!(actual, None, "holes={holes}, rows={rows:?}");
                continue;
            }
            assert_eq!(actual, Some(next_id), "holes={holes}, rows={rows:?}");

            let mut decoded = 0u32;
            unrank(&nodes, graph.root, next_id, 15, |cell, occupied| {
                decoded |= u32::from(occupied) << (14 - cell)
            });
            assert_eq!(decoded, code, "holes={holes}, id={next_id}");
            next_id += 1;
        }

        assert_eq!(next_id, graph.board_count, "holes={holes}");
    }
}

/// Checks deterministic ID round-trips and exact board mirrors.
fn sampled<C: TetrisGameConfig, const R: usize, const H: usize>()
where
    GameDimensions<C, R, H>: SupportedConfiguration,
    [(); C::COLS]:,
    [(); C::ROWS]:,
{
    let codec = BoardCodec::<C, R, H>::new();
    let mut seed = 0xb04d_c0de;
    for id in [0, 1, codec.len() / 2, codec.len() - 1]
        .into_iter()
        .chain((0..512).map(|_| random(&mut seed) % codec.len()))
    {
        let rows = codec.rows_from_u64(id).expect("valid fixture in sampled");
        assert!(admitted::<C, R, H>(&rows));
        assert_eq!(codec.id_rows_u64(&rows), Ok(id));

        let native = codec.board_from_u64(id).expect("valid fixture in sampled");
        assert_eq!(codec.id_u64(&native), Ok(id));

        let typed = codec.encode(&native).expect("valid fixture in sampled");
        assert_eq!(codec.decode(typed), native);

        let reflected = std::array::from_fn(|y| rows[y].reverse_bits() >> (16 - C::COLS));
        let mirror = codec
            .id_rows_u64(&reflected)
            .expect("valid fixture in sampled");
        assert_eq!(codec.rows_from_u64(mirror), Ok(reflected));
        assert_eq!(mirror == id, reflected == rows);
    }
}

#[test]
/// Checks deterministic ID round-trips and exact board mirrors.
fn sampled_roundtrips_include_native_wide_boards_and_exact_mirrors() {
    sampled::<StandardTetris, 2, 0>();
    sampled::<StandardTetris, 4, 2>();
    sampled::<Game<6, 20>, 3, 2>();
    sampled::<Game<7, 20>, 3, 1>();
    sampled::<Game<6, 20>, 4, 2>();
    sampled::<Game<9, 20>, 20, 0>();
    sampled::<StandardTetris, 20, 0>();
    sampled::<Game<7, 20>, 7, 1>();
    sampled::<Game<14, 20>, 10, 0>();
}

#[test]
fn compiler_derives_counts_widths_and_compact_tables() {
    type Minimum = BoardCodec<StandardTetris, 2, 0>;
    assert_eq!(Minimum::BOARD_COUNT, 25_635);
    assert_eq!(Minimum::ID_BITS, 15);
    assert_eq!(Minimum::ID_BYTES, 2);
    assert_eq!(Standard::BOARD_COUNT, 392_054_014);
    assert_eq!(Standard::ID_BITS, 29);
    assert_eq!(Standard::ID_BYTES, 4);
    assert_eq!(BoardCodec::<Game<6, 20>, 3, 2>::BOARD_COUNT, 26_365);
    assert_eq!(
        BoardCodec::<StandardTetris, 20, 0>::BOARD_COUNT,
        3_219_940_489_101
    );
    assert!(CODEC.table_payload_bytes() <= 384_424);
    assert_eq!(std::mem::size_of::<Standard>(), 0);
    assert_eq!(CODEC.id_rows_u64(&[0; 4]), Ok(0));
}

#[test]
fn engine_shapes_satisfy_the_exclusion_proof_premises() {
    for action in TetrisPiecePlacement::<10>::ALL_PLACEMENTS.iter().copied() {
        let width = action.piece.width(action.orientation.rotation);
        let mut footprint = TetrisBoard::<10, 20>::new();
        footprint.apply_piece_placement(TetrisPiecePlacement {
            orientation: tetris_game::TetrisPieceOrientation {
                column: tetris_game::Column::new(0),
                ..action.orientation
            },
            ..action
        });

        let columns = &footprint.as_limbs()[..usize::from(width)];
        assert_eq!(columns.iter().map(|c| c.count_ones()).sum::<u32>(), 4);

        let shift = columns
            .iter()
            .map(|c| c.trailing_zeros())
            .min()
            .expect("valid fixture in engine_shapes_satisfy_the_exclusion_proof_premises");
        let occupied = columns.iter().fold(0, |mask, c| mask | (c >> shift));
        let height = 32 - occupied.leading_zeros();
        let row = |y| {
            columns.iter().enumerate().fold(0u16, |mask, (x, c)| {
                mask | ((((c >> shift) >> y) & 1) as u16) << x
            })
        };

        for y in 0..height {
            let mask = row(y);
            assert_eq!((mask & !(mask << 1)).count_ones(), 1);
        }

        if height > 1 {
            assert_ne!(row(height - 1) & row(height - 2), 0);
        } else {
            assert_eq!(row(0), 0b1111);
        }
    }
}

#[test]
fn all_reachable_three_column_two_row_bag_states_are_admitted() {
    use std::collections::{HashSet, VecDeque};

    type Narrow = Game<3, 20>;
    let codec = BoardCodec::<Narrow, 2, 2>::new();
    let empty = TetrisBoard::<{ Narrow::COLS }, { Narrow::ROWS }>::new();
    let full_bag = u8::from(tetris_game::TetrisPieceBagState::full());
    let mut seen = HashSet::from([(empty.as_limbs().to_owned(), full_bag)]);
    let mut pending = VecDeque::from([(empty, full_bag)]);

    // Independent forward reachability: do not prune parents by codec admission
    // or hole count, which could otherwise hide an unsound carrier constraint.
    while let Some((board, bag)) = pending.pop_front() {
        for action in TetrisPiecePlacement::<3>::ALL_PLACEMENTS.iter().copied() {
            let bit = 1 << action.piece.index();
            if bag & bit == 0
                || usize::from(action.orientation.column.inner())
                    + usize::from(action.piece.width(action.orientation.rotation))
                    > Narrow::COLS
            {
                continue;
            }

            let mut next = board;
            next.apply_piece_placement(action);
            if next.is_lost() || next.height() > 2 {
                continue;
            }

            if next.total_holes() <= 2 {
                assert!(
                    codec.id_u64(&next).is_ok(),
                    "{:?}",
                    next.as_limbs().to_owned()
                );
            }

            let remaining = if bag & !bit == 0 {
                full_bag
            } else {
                bag & !bit
            };

            if seen.insert((next.as_limbs().to_owned(), remaining)) {
                pending.push_back((next, remaining));
            }
        }
    }

    assert!(seen.len() > 1);
}

/// Enumerates arbitrary-piece-order engine successors under the height cap.
fn forward_closure<C: TetrisGameConfig, const R: usize, const H: usize>()
where
    GameDimensions<C, R, H>: SupportedConfiguration,
    [(); C::COLS]:,
    [(); C::ROWS]:,
{
    use std::collections::HashSet;
    let codec = BoardCodec::<C, R, H>::new();
    let empty = TetrisBoard::<{ C::COLS }, { C::ROWS }>::new();
    let mut seen = HashSet::from([empty.as_limbs().to_owned()]);
    let mut arena = vec![(empty, usize::MAX, usize::MAX)];
    let mut head = 0;
    let mut checks = 0u64;
    let mut checked_boards = 0u64;
    let mut hole_returns = 0u64;

    // Allow every piece at every step: this contains all legal bag histories.
    // Neither the codec nor the target hole budget filters exploration.
    while head < arena.len() {
        let parent = arena[head].0;
        for (index, action) in TetrisPiecePlacement::<{ C::COLS }>::ALL_PLACEMENTS
            .iter()
            .copied()
            .enumerate()
        {
            if usize::from(action.orientation.column.inner())
                + usize::from(action.piece.width(action.orientation.rotation))
                > C::COLS
            {
                continue;
            }

            let mut next = parent;
            next.apply_piece_placement(action);
            if next.is_lost() || next.height() as usize > R {
                continue;
            }

            let fresh = seen.insert(next.as_limbs().to_owned());
            if next.total_holes() as usize <= H {
                checks += 1;
                hole_returns += u64::from(parent.total_holes() as usize > H);
                if fresh {
                    checked_boards += 1;
                }

                let id = codec.id_u64(&next);
                if id.is_err() {
                    let mut path = vec![index];
                    let mut node = head;
                    while arena[node].1 != usize::MAX {
                        path.push(arena[node].2);
                        node = arena[node].1;
                    }
                    path.reverse();
                    assert!(
                        id.is_ok(),
                        "false exclusion: cols={} R={R} H={H} board={:?} error={id:?} placement_indices={path:?}",
                        C::COLS,
                        next.as_limbs().to_owned()
                    );
                }

                assert_eq!(
                    codec.board_from_u64(id.expect("valid fixture in forward_closure")),
                    Ok(next)
                );
            }

            if fresh {
                arena.push((next, head, index));
            }
        }
        head += 1;
    }
    eprintln!(
        "FORWARD_CLOSURE cols={} R={R} H={H} reachable_boards={} target_boards={} target_edges={checks} hole_return_edges={hole_returns}",
        C::COLS,
        arena.len(),
        checked_boards + 1
    );
}

#[test]
#[ignore = "complete forward engine closure across multiple small board universes"]
fn all_piece_order_forward_closures_have_no_false_exclusions() {
    forward_closure::<Game<1, 20>, 3, 2>();
    forward_closure::<Game<2, 20>, 3, 1>();
    forward_closure::<Game<3, 20>, 3, 2>();
    forward_closure::<Game<4, 20>, 3, 2>();
    forward_closure::<Game<5, 20>, 3, 2>();
    forward_closure::<Game<6, 20>, 3, 2>();
    forward_closure::<Game<7, 20>, 3, 1>();
    forward_closure::<StandardTetris, 2, 2>();
}

/// Samples legal bag histories while retaining parents above the target hole budget.
fn legal_histories<C: TetrisGameConfig, const R: usize, const H: usize>()
where
    GameDimensions<C, R, H>: SupportedConfiguration,
    [(); C::COLS]:,
    [(); C::ROWS]:,
{
    let codec = BoardCodec::<C, R, H>::new();
    let full_bag = u8::from(C::PIECE_SET);
    let mut checks = 0u64;
    let mut at_cap = 0u64;
    let mut clears = 0u64;
    let mut hole_returns = 0u64;
    let mut max_history = 0;
    let mut unique = std::collections::HashSet::new();
    for seed in [
        1,
        7,
        42,
        127,
        0xb04d_c0de,
        0xdead_beef,
        0x1234_5678,
        u64::MAX,
    ] {
        let mut state = seed;
        let mut board = TetrisBoard::<{ C::COLS }, { C::ROWS }>::new();
        let mut bag = full_bag;
        let mut history = Vec::new();
        for _ in 0..16_384 {
            let piece_bit = {
                let draw = random(&mut state) % u64::from(bag.count_ones());
                (0..7)
                    .filter(|p| bag & (1 << p) != 0)
                    .nth(draw as usize)
                    .expect("valid fixture in legal_histories")
            };

            let mut successors = Vec::new();
            for (index, action) in TetrisPiecePlacement::<{ C::COLS }>::ALL_PLACEMENTS
                .iter()
                .copied()
                .enumerate()
            {
                if action.piece.index() as usize != piece_bit
                    || usize::from(action.orientation.column.inner())
                        + usize::from(action.piece.width(action.orientation.rotation))
                        > C::COLS
                {
                    continue;
                }

                let mut next = board;
                let outcome = next.apply_piece_placement(action);
                if next.is_lost() || next.height() as usize > R {
                    continue;
                }

                if next.total_holes() as usize <= H {
                    checks += 1;
                    at_cap += u64::from(next.height() as usize == R);
                    clears += u64::from(outcome.lines_cleared > 0);
                    hole_returns += u64::from(board.total_holes() as usize > H);
                    unique.insert(next.as_limbs().to_owned());
                    let id = codec.id_u64(&next);
                    assert!(
                        id.is_ok(),
                        "false exclusion: cols={} R={R} H={H} seed={seed} history={history:?} next_index={index} board={:?} error={id:?}",
                        C::COLS,
                        next.as_limbs().to_owned()
                    );
                    assert_eq!(
                        codec.board_from_u64(id.expect("valid fixture in legal_histories")),
                        Ok(next)
                    );
                }
                successors.push((next, index));
            }

            if successors.is_empty() {
                board = TetrisBoard::<{ C::COLS }, { C::ROWS }>::new();
                bag = full_bag;
                history.clear();
                continue;
            }

            // Mix unconstrained choices with low-hole choices. Both are actual
            // legal play; even the latter never filters by codec membership.
            if !random(&mut state).is_multiple_of(3) {
                let min_holes = successors
                    .iter()
                    .map(|(b, _)| b.total_holes())
                    .min()
                    .expect("valid fixture in legal_histories");
                successors.retain(|(b, _)| b.total_holes() == min_holes);
            }

            let (next, index) = successors[random(&mut state) as usize % successors.len()];
            history.push(index);
            max_history = max_history.max(history.len());
            board = next;
            bag &= !(1 << piece_bit);
            if bag == 0 {
                bag = full_bag;
            }
        }
    }

    assert!(checks > 0);
    eprintln!(
        "LEGAL_HISTORIES cols={} R={R} H={H} seeds=8 steps_per_seed=16384 target_edges={checks} unique_targets={} cap_edges={at_cap} clearing_edges={clears} hole_return_edges={hole_returns} max_history={max_history}",
        C::COLS,
        unique.len()
    );
}

#[test]
#[ignore = "fixed-seed canonical engine audit of the one-hole graph configurations"]
fn one_hole_legal_histories_have_no_false_exclusions() {
    legal_histories::<StandardTetris, 4, 1>();
    legal_histories::<StandardTetris, 5, 1>();
    legal_histories::<StandardTetris, 6, 1>();
}

#[test]
#[ignore = "fixed-seed legal engine histories with unconstrained hole excursions"]
fn legal_seven_bag_histories_have_no_false_exclusions() {
    legal_histories::<StandardTetris, 4, 2>();
    legal_histories::<Game<6, 20>, 4, 2>();
    legal_histories::<Game<7, 20>, 3, 1>();
    legal_histories::<StandardTetris, 20, 0>();
    legal_histories::<Game<9, 20>, 20, 0>();
}

#[test]
fn three_column_line_clear_can_create_two_unsupported_top_runs() {
    type Narrow = Game<3, 20>;
    let codec = BoardCodec::<Narrow, 2, 2>::new();

    // Two full seven-bags, followed by J from the third bag. Its full
    // three-cell row clears above the history cap and leaves a cell behind.
    let actions = [
        [0, 0, 0],
        [1, 1, 2],
        [2, 0, 0],
        [5, 2, 0],
        [6, 0, 0],
        [3, 1, 1],
        [4, 0, 0],
        [1, 1, 0],
        [0, 0, 1],
        [2, 0, 0],
        [5, 2, 0],
        [4, 1, 1],
        [3, 1, 0],
        [6, 0, 0],
        [6, 2, 0],
    ];
    let mut board = TetrisBoard::<{ Narrow::COLS }, { Narrow::ROWS }>::new();
    let mut bag = tetris_game::TetrisPieceBagState::full();
    for action in actions {
        let placement = *TetrisPiecePlacement::<3>::ALL_PLACEMENTS
            .iter()
            .find(|p| {
                [
                    p.piece.index(),
                    p.orientation.rotation.index(),
                    usize::from(p.orientation.column.inner()) as u8,
                ] == action
            })
            .expect("valid fixture in three_column_line_clear_can_create_two_unsupported_top_runs");
        assert!(bag.contains(placement.piece));
        bag.remove(placement.piece);
        if bag.empty() {
            bag = tetris_game::TetrisPieceBagState::full();
        }
        board.apply_piece_placement(placement);
        assert!(!board.is_lost());
        assert!(board.height() <= 2);

        let id = codec
            .id_u64(&board)
            .expect("valid fixture in three_column_line_clear_can_create_two_unsupported_top_runs");
        assert_eq!(codec.board_from_u64(id), Ok(board));
    }

    assert_eq!(board.as_limbs().to_owned(), [2, 1, 2]);
    assert_eq!(board.total_holes(), 2);
    assert_eq!(codec.len(), 43);
}

#[test]
fn cap_boundary_stacks_and_four_column_self_clears_roundtrip() {
    let vertical = *TetrisPiecePlacement::<4>::ALL_PLACEMENTS
        .iter()
        .find(|p| {
            usize::from(p.orientation.column.inner()) == 0
                && p.piece.width(p.orientation.rotation) == 1
                && p.piece.height(p.orientation.rotation) == 4
        })
        .expect("valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip");
    let horizontal = *TetrisPiecePlacement::<4>::ALL_PLACEMENTS
        .iter()
        .find(|p| {
            usize::from(p.orientation.column.inner()) == 0
                && p.piece.width(p.orientation.rotation) == 4
        })
        .expect("valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip");
    // Arbitrary piece orders are a superset of bag histories. These isolate
    // the exact upper cap and the exceptional above-cap clear at width four.
    let codec = BoardCodec::<Game<4, 28>, 4, 0>::new();
    let mut board = TetrisBoard::<4, 28>::new();
    board.apply_piece_placement(vertical);
    assert_eq!(board.height(), 4);

    let before = board;
    assert_eq!(board.apply_piece_placement(horizontal).lines_cleared, 1);
    assert_eq!(board, before);
    assert_eq!(
        codec.board_from_u64(
            codec.id_u64(&board).expect(
                "valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip"
            )
        ),
        Ok(board)
    );

    // Exercise spawn non-overlap at the maximum supported cap independently
    // of a large diagram's compile-time construction budget.
    for n in 2..=7 {
        board.apply_piece_placement(vertical);
        assert_eq!(board.height(), n * 4);
        assert_eq!(board.as_limbs().to_owned()[0].count_ones(), n * 4);
    }

    assert_eq!(board.height(), 28);

    let codec = BoardCodec::<StandardTetris, 20, 0>::new();
    let mut board = TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::new();
    for _ in 0..5 {
        board.apply_piece_placement(
            TetrisPiecePlacement::<10>::ALL_PLACEMENTS
                .iter()
                .copied()
                .find(|p| {
                    p.piece == vertical.piece
                        && p.orientation.rotation == vertical.orientation.rotation
                        && p.orientation.column.inner() == 0
                })
                .expect(
                    "valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip",
                ),
        );
        let id = codec
            .id_u64(&board)
            .expect("valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip");
        assert_eq!(codec.board_from_u64(id), Ok(board));
    }

    assert_eq!(board.height(), 20);
}

#[test]
fn boards_above_the_height_cap_are_rejected() {
    // The tallest supported cap constructs: 28 rows leave the engine room for a piece.
    let _ = BoardCodec::<Game<1, 28>, 28, 0>::new();

    // An earlier engine accepted this board, whose columns reach row 31, after a
    // placement overlapped existing cells. No codec admits a board above its cap.
    let old = TetrisBoard::<10, 20>::from_limbs([
        8_388_607,
        268_435_455,
        2_147_483_647,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]);
    assert_eq!(old.count(), 82);
    assert_eq!(CODEC.id_u64(&old), Err(Error::HeightExceeded));
}

#[test]
fn invalid_inputs_preserve_precise_errors_and_are_never_truncated() {
    for (rows, error) in [
        ([1024, 0, 0, 0], Error::InvalidRowMask),
        ([1024, 0, 1023, 0], Error::InvalidRowMask),
        ([0, 3, 0, 0], Error::EmptyInternalRow),
        ([1023, 0, 1, 0], Error::EmptyInternalRow),
        ([1023, 0, 0, 0], Error::FullRow),
        ([1023, 1, 0, 0], Error::FullRow),
        ([1, 0, 0, 0], Error::OccupancyResidue),
        ([5, 1, 1, 5], Error::ImpossibleBoard),
    ] {
        assert_eq!(CODEC.id_rows_u64(&rows), Err(error));
    }

    for x in 0..10 {
        for y in 4..32 {
            let mut cols = [0; 10];
            cols[x] = 1 << y;
            assert_eq!(
                CODEC.id_u64(&TetrisBoard::<
                    { StandardTetris::COLS },
                    { StandardTetris::ROWS },
                >::from_limbs(cols)),
                Err(Error::HeightExceeded)
            );
        }
    }

    assert_eq!(CODEC.board_from_u64(u64::MAX), Err(Error::InvalidId));
}

#[test]
fn mutations_match_independent_cell_and_engine_oracle() {
    let mut s = 0x58a1_2095;
    for _ in 0..2048 {
        let mut rows = CODEC
            .rows_from_u64(random(&mut s) % CODEC.len())
            .expect("valid fixture in mutations_match_independent_cell_and_engine_oracle");
        let bit = random(&mut s) as usize % 40;
        rows[bit / 10] ^= 1 << (bit % 10);
        assert_eq!(
            CODEC.id_rows_u64(&rows).is_ok(),
            admitted::<StandardTetris, 4, 2>(&rows),
            "{rows:?}"
        );
    }
}

#[test]
fn known_impossible_family_is_intrinsically_absent() {
    for a in 0usize..10 {
        for b in 0usize..10 {
            if a.abs_diff(b) < 2 {
                continue;
            }

            for low in 0..3 {
                let board =
                    TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs(
                        std::array::from_fn(|x| {
                            if x == a {
                                15
                            } else if x == b {
                                8 | (1 << low)
                            } else {
                                0
                            }
                        }),
                    );
                assert_eq!(CODEC.id_u64(&board), Err(Error::ImpossibleBoard));
            }
        }
    }
}

#[test]
fn seeded_legal_play_survives_the_filter() {
    let mut seed = 0x8013_2261;
    for _ in 0..512 {
        let mut board = TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::new();
        for _ in 0..32 {
            let mut choices = Vec::new();
            for p in TetrisPiecePlacement::<10>::ALL_PLACEMENTS.iter().copied() {
                let mut next = board;
                next.apply_piece_placement(p);
                if !next.is_lost() && next.height() <= 4 && next.total_holes() <= 2 {
                    choices.push(next);
                }
            }

            if choices.is_empty() {
                break;
            }
            board = choices[random(&mut seed) as usize % choices.len()];
            let id = CODEC
                .id_u64(&board)
                .expect("valid fixture in seeded_legal_play_survives_the_filter");
            assert_eq!(CODEC.board_from_u64(id), Ok(board));
        }
    }
}

/// Keeps low boards reached through taller histories available under larger caps.
#[test]
fn a_low_target_after_a_higher_history_is_not_excluded_from_larger_caps() {
    let wanted = TetrisPiece::I.mask() | TetrisPiece::T.mask() | TetrisPiece::L.mask();
    let mut witness = None;
    for seed in 1..=1024 {
        let mut game = TetrisGame::<StandardTetris>::new_with_seed(seed);
        let mut played = 0;
        for _ in 0..3 {
            let piece = game.current_piece();
            let column = match piece {
                TetrisPiece::I => 0,
                TetrisPiece::T => 4,
                TetrisPiece::L => 7,
                _ => break,
            };

            let placement = TetrisPiecePlacement::<10>::ALL_PLACEMENTS
                .iter()
                .copied()
                .find(|p| {
                    if p.piece != piece || p.orientation.column.inner() != column {
                        return false;
                    }

                    let width = p.piece.width(p.orientation.rotation);
                    if usize::from(width) != if piece == TetrisPiece::I { 4 } else { 3 } {
                        return false;
                    }

                    let mut footprint = TetrisBoard::<10, 20>::new();
                    footprint.apply_piece_placement(*p);
                    let start = usize::from(p.orientation.column.inner());
                    footprint.as_limbs()[start..start + usize::from(width)]
                        .iter()
                        .all(|col| col & 1 == 1)
                })
                .expect("piece can tile its disjoint floor interval");
            assert!(!game.apply_placement(placement).is_lost);
            assert!(game.board.height() <= 2);
            played |= piece.mask();
        }

        if played == wanted {
            witness = Some((seed, game.board));
            break;
        }
    }

    let (seed, board) = witness.expect("fixed seeds include an I/T/L first-bag prefix");
    assert_eq!(board.height(), 1);
    assert_eq!(board.count(), 2);

    let higher = BoardCodec::<StandardTetris, 2, 0>::new();
    let id = higher
        .id_u64(&board)
        .expect("legal capped-history witness encodes");
    assert_eq!(higher.board_from_u64(id), Ok(board));
    assert!(
        BoardCodec::<StandardTetris, 4, 1>::new()
            .id_u64(&board)
            .is_ok()
    );
    assert!(
        BoardCodec::<StandardTetris, 5, 1>::new()
            .id_u64(&board)
            .is_ok()
    );
    assert!(
        BoardCodec::<StandardTetris, 6, 1>::new()
            .id_u64(&board)
            .is_ok()
    );
    eprintln!("HIGHER_HISTORY_LOW_TARGET seed={seed} max_height=2 target_height=1");
}
/// Checks the impossible-family geometry against local engine footprints.
fn local_engine_geometry<const R: usize>() {
    use tetris_game::{TetrisBoard, TetrisPiecePlacement};
    let mut checked = 0;
    for action in TetrisPiecePlacement::<10>::ALL_PLACEMENTS.iter().copied() {
        if usize::from(action.orientation.column.inner()) != 3 {
            continue;
        }

        let width = usize::from(action.piece.width(action.orientation.rotation));
        let mut shape = TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::new();
        shape.apply_piece_placement(action);
        let height = shape.height() as usize;
        let mask = shape.as_limbs().to_owned();
        for y in R - 4..R - 1 {
            for raw in 0..(y + 3).pow(width as u32) {
                let mut raw = raw;
                let mut cols = [0u32; 10];
                let mut hole = 0;
                let mut holes = 0;
                let mut caps = 0u16;
                for (x, col) in cols.iter_mut().enumerate().skip(3).take(width) {
                    let digit = raw % (y + 3);
                    raw /= y + 3;
                    *col = if digit <= y {
                        (1 << digit) - 1
                    } else if digit == y + 1 {
                        (1 << R) - 1
                    } else {
                        hole = x;
                        holes += 1;
                        ((1 << R) - 1) ^ (1 << y)
                    };

                    if digit > y {
                        caps |= 1 << x;
                    }
                }

                if holes > 1 || caps & (caps << 1) != 0 {
                    continue;
                }
                cols[0] = if holes == 0 {
                    ((1 << R) - 1) ^ (1 << y)
                } else {
                    (1 << R) - 1
                };
                cols[9] = (1 << R) - 1;
                let target =
                    TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs(
                        cols,
                    );
                for dy in 0..=R - height {
                    let cells = mask.map(|c| c << dy);
                    if !(3..3 + width).all(|x| cols[x] & cells[x] == cells[x]) {
                        continue;
                    }

                    let before = std::array::from_fn(|x| cols[x] & !cells[x]);
                    let mut replay = TetrisBoard::<
                        { StandardTetris::COLS },
                        { StandardTetris::ROWS },
                    >::from_limbs(before);
                    let result = replay.apply_piece_placement(action);
                    if result.lines_cleared != 0 || replay != target {
                        continue;
                    }

                    assert_eq!(
                        before[hole], cols[hole],
                        "hole fragment removed R={R} y={y} action={action:?}"
                    );

                    for (x, &column) in before.iter().enumerate().skip(3).take(width) {
                        if x == hole {
                            continue;
                        }

                        let h = (32 - column.leading_zeros()) as usize;
                        assert!(
                            h <= y || h == R,
                            "intermediate column created R={R} y={y} action={action:?}"
                        );
                        assert_eq!(column, (1 << h) - 1);
                    }
                    checked += 1;
                }
            }
        }
    }

    assert!(checked > 0);
}

#[test]
fn every_local_engine_footprint_preserves_the_impossible_family_geometry() {
    local_engine_geometry::<4>();
    local_engine_geometry::<5>();
    local_engine_geometry::<6>();
    local_engine_geometry::<7>();
    local_engine_geometry::<8>();
}
