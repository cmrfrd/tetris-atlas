//! The public codec: converts engine boards and row masks to and from dense IDs.

use crate::board_id::BoardId;
use crate::decision_table::DecisionTable;
use crate::embedded_tables::table;
use crate::error::Error;
use std::marker::PhantomData;
use tetris_game::config::constants::BackingColType;
use tetris_game::{TetrisBoard, TetrisGameConfig};
use tetris_macros::inline_conditioned;

/// Converts boards to dense IDs and back for one supported configuration.
///
/// `C` supplies the board width and the engine's board height. `ROWS` is the height
/// cap: the codec assumes play that never leaves a board taller than this after a
/// clear. `MAX_HOLES` caps the holes of an encoded board.
///
/// An ID is a board's position among the admitted boards, ordered by column and within
/// a column from the top cell down. IDs fill `0..BOARD_COUNT` and the empty board is 0.
/// Admission checks necessary conditions and does not establish reachability. The rules
/// consider all seven tetrominoes, even if `C::PIECE_SET` is smaller.
///
/// A codec value is zero-sized; its type selects the embedded table.
///
/// ```text
///     A 4-column board with a height cap of 3. The numbers give the order in which
///     the table decides cells, which is also the order IDs sort boards by.
///
///     row 2 (top)      0   3   6   9
///     row 1            1   4   7  10
///     row 0 (floor)    2   5   8  11
///
///                     col col col col
///                      0   1   2   3
///
///     engine board: one mask per column, bit y = row y      [c0, c1, c2, c3]
///     row masks:    one mask per row, bit x = column x      [r0, r1, r2]
/// ```
///
/// ```
/// use tetris_codec::{board_id::BoardId, codec::BoardCodec};
/// use tetris_game::{StandardTetris, TetrisBoard};
///
/// const CODEC: BoardCodec<StandardTetris, 4, 2> = BoardCodec::new();
///
/// let board = TetrisBoard::from_limbs([3, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
/// let id = CODEC.encode(&board)?;
/// assert_eq!(CODEC.decode(id), board);
///
/// // An ID converts to and from a plain integer; the conversion back is range-checked.
/// let raw = u64::from(id);
/// assert_eq!(BoardId::try_from(raw)?, id);
/// # Ok::<(), tetris_codec::error::Error>(())
/// ```
///
/// Only the configurations listed in `generator/codec_configuration.rs` build. Any
/// other one stops the build with a message that names that file:
///
/// ```compile_fail,E0080
/// use tetris_codec::codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let _ = BoardCodec::<StandardTetris, 3, 2>::new();
/// ```
///
/// The height cap must fit the engine's board:
///
/// ```compile_fail,E0080
/// use tetris_codec::codec::BoardCodec;
/// use tetris_game::{TetrisGameConfig, TetrisPieceBagState};
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
/// struct ThreeRows;
/// impl TetrisGameConfig for ThreeRows {
///     const COLS: usize = 10;
///     const ROWS: usize = 3;
///     const PIECE_SET: TetrisPieceBagState = TetrisPieceBagState::full();
/// }
/// let _ = BoardCodec::<ThreeRows, 4, 2>::new();
/// ```
#[derive(Clone, Copy)]
pub struct BoardCodec<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> {
    game: PhantomData<C>,
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
    BoardCodec<C, ROWS, MAX_HOLES>
{
    /// The embedded table of this configuration.
    ///
    /// Evaluating it for a configuration that is not listed stops the build.
    const TABLE: &'static DecisionTable = table(C::COLS, ROWS, MAX_HOLES);

    /// Number of cells the table decides.
    const CELLS: usize = C::COLS * ROWS;

    /// Stops compilation when the height cap is taller than the game's board.
    pub(crate) const GAME_FITS: () = assert!(
        ROWS <= C::ROWS,
        "the codec's height cap must not exceed the game's rows"
    );

    /// Number of boards this configuration admits.
    pub const BOARD_COUNT: u64 = Self::TABLE.board_count;

    /// Creates the codec. Every check happens at compile time.
    #[inline_conditioned]
    pub const fn new() -> Self {
        let () = Self::GAME_FITS;
        let _: &DecisionTable = Self::TABLE;
        Self { game: PhantomData }
    }

    /// Returns the ID of an engine board.
    ///
    /// # Errors
    ///
    /// Returns [`Error::HeightExceeded`] if the board rises above the height cap, and
    /// otherwise the rule the board breaks if the configuration does not admit it.
    #[inline_conditioned]
    pub fn encode(
        &self,
        board: &TetrisBoard<{ C::COLS }, { C::ROWS }>,
    ) -> Result<BoardId<C, ROWS, MAX_HOLES>, Error>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let columns = board.as_limbs();
        if columns.iter().any(|&column| column >> ROWS != 0) {
            return Err(Error::HeightExceeded);
        }

        // Cells are decided by column, top cell first. A board of at most 64 cells is
        // packed into one word in that order, which makes each cell a single bit test.
        let rank = if Self::CELLS <= u64::BITS as usize {
            let packed = columns
                .iter()
                .fold(0u64, |packed, &column| (packed << ROWS) | u64::from(column));
            Self::TABLE.rank(Self::CELLS, |cell| {
                packed & (1 << (Self::CELLS - 1 - cell)) != 0
            })
        } else {
            Self::TABLE.rank(Self::CELLS, |cell| {
                columns[cell / ROWS] & (1 << (ROWS - 1 - cell % ROWS)) != 0
            })
        };

        match rank {
            Some(rank) => Ok(BoardId::from_rank(rank)),
            None => Err(Self::rejection(&rows_of(columns))),
        }
    }

    /// Returns the board with the given ID.
    #[inline_conditioned]
    pub fn decode(&self, id: BoardId<C, ROWS, MAX_HOLES>) -> TetrisBoard<{ C::COLS }, { C::ROWS }>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let mut columns: [BackingColType; C::COLS] = [0; C::COLS];
        if Self::CELLS <= u64::BITS as usize {
            let mut packed = 0u64;
            Self::TABLE.unrank(id.into(), Self::CELLS, |_, occupied| {
                packed = (packed << 1) | u64::from(occupied)
            });

            let column_mask = (1u64 << ROWS) - 1;
            for (x, column) in columns.iter_mut().enumerate() {
                let bits = (packed >> ((C::COLS - 1 - x) * ROWS)) & column_mask;
                *column = BackingColType::try_from(bits)
                    .expect("a masked column fits the engine's column type");
            }
        } else {
            Self::TABLE.unrank(id.into(), Self::CELLS, |cell, occupied| {
                columns[cell / ROWS] |= BackingColType::from(occupied) << (ROWS - 1 - cell % ROWS)
            });
        }

        TetrisBoard::from_limbs(columns)
    }

    /// Returns the ID of a board given as row masks, bottom row first.
    ///
    /// Bit `x` of a mask is the cell in column `x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRowMask`] if a mask has a bit outside the board's
    /// columns, and otherwise the rule the board breaks if it is not admitted.
    #[inline_conditioned]
    pub fn encode_rows(&self, rows: &[u16; ROWS]) -> Result<BoardId<C, ROWS, MAX_HOLES>, Error> {
        let full_row = (1u16 << C::COLS) - 1;
        if rows.iter().any(|&row| row & !full_row != 0) {
            return Err(Error::InvalidRowMask);
        }

        let rank = Self::TABLE.rank(Self::CELLS, |cell| {
            rows[ROWS - 1 - cell % ROWS] & (1 << (cell / ROWS)) != 0
        });
        match rank {
            Some(rank) => Ok(BoardId::from_rank(rank)),
            None => Err(Self::rejection(rows)),
        }
    }

    /// Returns the board with the given ID as row masks, bottom row first.
    #[inline_conditioned]
    pub fn decode_rows(&self, id: BoardId<C, ROWS, MAX_HOLES>) -> [u16; ROWS] {
        let mut rows = [0; ROWS];
        Self::TABLE.unrank(id.into(), Self::CELLS, |cell, occupied| {
            rows[ROWS - 1 - cell % ROWS] |= u16::from(occupied) << (cell / ROWS)
        });
        rows
    }

    /// Names the first rule a board the table rejected breaks.
    ///
    /// The table only answers whether a board is admitted. This restates the simple
    /// rules to give callers a specific error, and reports every other rejection as
    /// [`Error::ImpossibleBoard`].
    fn rejection(rows: &[u16; ROWS]) -> Error {
        let full_row = (1u16 << C::COLS) - 1;
        let height = rows.iter().rposition(|&row| row != 0).map_or(0, |y| y + 1);
        let occupied_rows = &rows[..height];

        if occupied_rows.contains(&0) {
            return Error::EmptyInternalRow;
        }
        if occupied_rows.contains(&full_row) {
            return Error::FullRow;
        }

        let cells: u32 = rows.iter().map(|row| row.count_ones()).sum();
        if !(cells as usize).is_multiple_of(Self::TABLE.occupancy_modulus) {
            return Error::OccupancyResidue;
        }

        // Scanning down, an empty cell under a column's occupied cell is a hole.
        let mut occupied_above = 0u16;
        let mut holes = 0;
        for &row in occupied_rows.iter().rev() {
            holes += (occupied_above & !row).count_ones() as usize;
            occupied_above |= row;
        }
        if holes > Self::TABLE.max_holes {
            return Error::TooManyHoles;
        }

        if C::COLS >= 4
            && height == ROWS
            && !top_runs_are_supported(rows[height - 1], rows[height - 2], C::COLS)
        {
            return Error::UnsupportedTopRun;
        }

        Error::ImpossibleBoard
    }
}

/// Converts column masks to row masks, bottom row first.
fn rows_of<const COLS: usize, const ROWS: usize>(columns: &[BackingColType; COLS]) -> [u16; ROWS] {
    std::array::from_fn(|y| {
        columns.iter().enumerate().fold(0, |row, (x, &column)| {
            row | u16::from((column >> y) & 1 == 1) << x
        })
    })
}

/// Returns whether the top row obeys the support rule at the height cap.
///
/// At most one run of top-row cells may have no occupied cell directly below it, and
/// that run may have at most three cells. The caller applies this only to boards that
/// reach the cap, at widths of at least four.
const fn top_runs_are_supported(top: u16, below: u16, cols: usize) -> bool {
    let mut unsupported_runs = 0;
    let mut x = 0;
    while x < cols {
        if top & (1 << x) == 0 {
            x += 1;
            continue;
        }

        let start = x;
        let mut supported = false;
        while x < cols && top & (1 << x) != 0 {
            supported |= below & (1 << x) != 0;
            x += 1;
        }

        if !supported {
            unsupported_runs += 1;
            if unsupported_runs > 1 || x - start > 3 {
                return false;
            }
        }
    }

    true
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> Default
    for BoardCodec<C, ROWS, MAX_HOLES>
{
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "Test dimensions are bounded; random-word casts intentionally retain low bits."
)]
pub(crate) mod tests {
    use super::*;
    use crate::generator::admission_rules::tests::admitted;
    use tetris_game::{StandardTetris, TetrisPieceBagState, TetrisPiecePlacement};

    /// A full-bag test game with configurable dimensions.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub(crate) struct Game<const COLS: usize, const ROWS: usize>;

    impl<const COLS: usize, const ROWS: usize> TetrisGameConfig for Game<COLS, ROWS> {
        const ROWS: usize = ROWS;
        const COLS: usize = COLS;
        const PIECE_SET: TetrisPieceBagState = TetrisPieceBagState::full();
    }

    pub(crate) type Standard = BoardCodec<StandardTetris, 4, 2>;

    pub(crate) const CODEC: Standard = Standard::new();

    /// Plain-integer shorthands over the public interface, for tests that enumerate or
    /// sample IDs. Each converts through [`BoardId`], so out-of-range integers are errors.
    impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
        BoardCodec<C, ROWS, MAX_HOLES>
    {
        pub(crate) fn len(&self) -> u64 {
            Self::BOARD_COUNT
        }

        pub(crate) fn id_u64(
            &self,
            board: &TetrisBoard<{ C::COLS }, { C::ROWS }>,
        ) -> Result<u64, Error>
        where
            [(); C::COLS]:,
            [(); C::ROWS]:,
        {
            self.encode(board).map(u64::from)
        }

        pub(crate) fn id_rows_u64(&self, rows: &[u16; ROWS]) -> Result<u64, Error> {
            self.encode_rows(rows).map(u64::from)
        }

        pub(crate) fn board_from_u64(
            &self,
            id: u64,
        ) -> Result<TetrisBoard<{ C::COLS }, { C::ROWS }>, Error>
        where
            [(); C::COLS]:,
            [(); C::ROWS]:,
        {
            Ok(self.decode(BoardId::try_from(id)?))
        }

        pub(crate) fn rows_from_u64(&self, id: u64) -> Result<[u16; ROWS], Error> {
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

    /// Checks known one-hole counts, typed IDs and graph traversal boundaries.
    fn one_hole_api<const R: usize>(count: u64) {
        let codec = BoardCodec::<StandardTetris, R, 1>::new();
        assert_eq!(codec.len(), count);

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
    fn one_hole_graphs_preserve_counts_and_dense_ids() {
        one_hole_api::<4>(58_149_719);
        one_hole_api::<5>(459_948_915);
        one_hole_api::<6>(2_551_894_523);
        let codec = BoardCodec::<StandardTetris, 4, 1>::new();
        let impossible = TetrisBoard::from_limbs([11, 0, 15, 0, 3, 3, 0, 0, 1, 0]);
        assert_eq!(codec.id_u64(&impossible), Err(Error::ImpossibleBoard));
    }

    /// Advances the fixed-seed xorshift stream used by mutation tests.
    pub(crate) fn random(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Checks deterministic ID round-trips and exact board mirrors.
    fn sampled<C: TetrisGameConfig, const R: usize, const H: usize>()
    where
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
    fn compiler_derives_counts_and_zero_sized_codecs() {
        type Minimum = BoardCodec<StandardTetris, 2, 0>;
        assert_eq!(Minimum::BOARD_COUNT, 25_635);
        assert_eq!(Standard::BOARD_COUNT, 392_054_014);
        assert_eq!(BoardCodec::<Game<6, 20>, 3, 2>::BOARD_COUNT, 26_365);
        assert_eq!(
            BoardCodec::<StandardTetris, 20, 0>::BOARD_COUNT,
            3_219_940_489_101
        );
        assert_eq!(std::mem::size_of::<Standard>(), 0);
        assert_eq!(CODEC.id_rows_u64(&[0; 4]), Ok(0));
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
            codec.board_from_u64(codec.id_u64(&board).expect(
                "valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip"
            )),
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
            let id = codec.id_u64(&board).expect(
                "valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip",
            );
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

    /// Builds the standard engine board with the given row masks, bottom row first.
    fn board_of<const R: usize>(
        rows: [u16; R],
    ) -> TetrisBoard<{ StandardTetris::COLS }, { StandardTetris::ROWS }> {
        let mut columns = [0; StandardTetris::COLS];
        for (x, column) in columns.iter_mut().enumerate() {
            for (y, row) in rows.iter().enumerate() {
                *column |= BackingColType::from((row >> x) & 1) << y;
            }
        }
        TetrisBoard::from_limbs(columns)
    }

    /// Both encoders name the same rule for a rejected board.
    #[test]
    fn engine_boards_and_row_masks_report_the_same_rejection() {
        for (rows, error) in [
            ([0b00_1111, 0, 0b00_0011, 0], Error::EmptyInternalRow),
            ([1023, 0b00_0011, 0, 0], Error::FullRow),
            ([0b00_0001, 0, 0, 0], Error::OccupancyResidue),
            ([0b01_1111, 0b00_1000, 0b00_1111, 0], Error::TooManyHoles),
            (
                [0b11_0111, 0b11_0111, 0b10_0010, 0b01_0001],
                Error::UnsupportedTopRun,
            ),
            ([5, 1, 1, 5], Error::ImpossibleBoard),
        ] {
            assert_eq!(CODEC.encode_rows(&rows), Err(error), "rows={rows:?}");
            assert_eq!(CODEC.encode(&board_of(rows)), Err(error), "rows={rows:?}");
        }
    }

    /// A top run's support is the row directly below it, at any height cap.
    #[test]
    fn unsupported_top_runs_are_judged_by_the_row_directly_below() {
        // Columns 0 and 4 reach the cap of five over a hole in row 3. Row 2 has cells
        // in both columns, but they are not directly below the top row.
        let rows = [0b1_0011, 0b1_0011, 0b1_0011, 0b0_0010, 0b1_0001];
        let codec = BoardCodec::<StandardTetris, 5, 2>::new();
        assert_eq!(codec.encode_rows(&rows), Err(Error::UnsupportedTopRun));
        assert_eq!(codec.encode(&board_of(rows)), Err(Error::UnsupportedTopRun));
    }

    #[test]
    fn top_run_support_allows_one_unsupported_run_of_at_most_three_cells() {
        const COLS: usize = 10;
        for (top, below, supported) in [
            (0, 0, true),
            // One unsupported run: three cells are allowed, four are not.
            (0b0000_0111, 0, true),
            (0b0000_1111, 0, false),
            (0b11_1000_0000, 0, true),
            (0b11_1100_0000, 0, false),
            // One cell below any part of a run supports the whole run.
            (0b0000_1111, 0b0000_1000, true),
            (0b0000_1111, 0b0001_0000, false),
            // Two unsupported runs are not allowed; supporting either one is enough.
            (0b0010_0001, 0, false),
            (0b0010_0001, 0b0010_0000, true),
            (0b0010_0001, 0b0000_0001, true),
        ] {
            assert_eq!(
                top_runs_are_supported(top, below, COLS),
                supported,
                "top={top:#012b} below={below:#012b}"
            );
        }
    }

    /// Folds a fixed sample of ID-to-board mappings into one number.
    ///
    /// The sample is the first ID, the last ID and 1,024 IDs drawn from a fixed seed.
    fn id_mapping_digest<const R: usize, const H: usize>() -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0100_0000_01b3;

        let codec = BoardCodec::<StandardTetris, R, H>::new();
        let mut seed = 0x1d5f_ee5a_2c9b_7d43;
        let ids = [0, codec.len() - 1]
            .into_iter()
            .chain((0..1024).map(|_| random(&mut seed) % codec.len()));

        let mut digest = FNV_OFFSET;
        for id in ids {
            let rows = codec.rows_from_u64(id).expect("sampled ID is in range");
            let bytes = id
                .to_le_bytes()
                .into_iter()
                .chain(rows.iter().flat_map(|row| row.to_le_bytes()));
            for byte in bytes {
                digest = (digest ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
            }
        }
        digest
    }

    /// Pins which board every ID names in the ten-column configurations.
    ///
    /// Stored IDs keep their meaning only while these digests hold. Round trips and
    /// counts would not notice a consistent renumbering; this test does. Change a value
    /// here only together with a rule change that is meant to renumber boards.
    #[test]
    fn ids_of_the_ten_column_configurations_are_pinned() {
        macro_rules! digests {
            ($(($rows:literal, $holes:literal)),* $(,)?) => {
                [$((($rows, $holes), id_mapping_digest::<$rows, $holes>())),*]
            };
        }
        let actual: [((usize, usize), u64); 20] = digests![
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 4),
            (4, 0),
            (4, 1),
            (4, 2),
            (4, 3),
            (4, 4),
            (5, 0),
            (5, 1),
            (5, 2),
            (5, 3),
            (5, 4),
            (6, 0),
            (6, 1),
            (6, 2),
            (6, 3),
            (6, 4),
            (20, 0)
        ];

        // ((height cap, hole cap), digest)
        let expected = [
            ((2, 0), 0xfc07_4e31_5e5e_97ed),
            ((2, 1), 0x7f53_abb9_d17f_a93a),
            ((2, 2), 0xbd23_4b87_6649_055d),
            ((2, 4), 0x446b_4759_864b_9057),
            ((4, 0), 0xda98_227a_a00b_2f37),
            ((4, 1), 0xd5c3_885a_699a_23df),
            ((4, 2), 0x9906_754a_f871_12b0),
            ((4, 3), 0xecaa_aca8_35cb_db3d),
            ((4, 4), 0xe671_fd19_938e_7efd),
            ((5, 0), 0x3297_1c47_d910_36ee),
            ((5, 1), 0xa5cc_9d01_b311_00ae),
            ((5, 2), 0x8aef_4132_3336_3644),
            ((5, 3), 0x9503_87f1_9f3d_6aec),
            ((5, 4), 0xa9fc_a234_a682_bd9e),
            ((6, 0), 0x591c_459a_1f74_2879),
            ((6, 1), 0x7d42_666b_4714_3a90),
            ((6, 2), 0x5324_5cba_3403_0153),
            ((6, 3), 0x301d_e50f_a813_881c),
            ((6, 4), 0xd003_7c78_bcf1_7336),
            ((20, 0), 0x8f2a_455d_665b_e924),
        ];
        assert_eq!(actual, expected);
    }

    /// Checks that larger IDs name later boards in the documented order.
    fn check_id_order<const R: usize, const H: usize>() {
        let codec = BoardCodec::<StandardTetris, R, H>::new();
        let mut seed = 0x6a09_e667_f3bc_c908;
        let mut ids: Vec<u64> = (0..1024).map(|_| random(&mut seed) % codec.len()).collect();
        ids.extend([0, codec.len() - 1]);
        ids.sort_unstable();
        ids.dedup();

        // Column 0 is compared first. Within a column a higher row is a higher bit, so
        // comparing the masks as numbers compares the cells from the top down.
        let columns = |id| {
            *codec
                .board_from_u64(id)
                .expect("sampled ID is in range")
                .as_limbs()
        };
        for pair in ids.windows(2) {
            assert!(
                columns(pair[0]) < columns(pair[1]),
                "IDs {} and {} name boards in the wrong order",
                pair[0],
                pair[1]
            );
        }
    }

    /// IDs sort boards by column, and within a column from the top cell down.
    #[test]
    fn ids_sort_boards_by_column_then_from_the_top_cell_down() {
        check_id_order::<2, 0>();
        check_id_order::<4, 2>();
        check_id_order::<6, 4>();
        check_id_order::<20, 0>();
    }
}
