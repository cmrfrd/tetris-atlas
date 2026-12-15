//! The public codec: converts engine boards and row masks to and from dense IDs.

use crate::decision_table::DecisionTable;
use crate::limits::{MAX_ROWS, occupancy_modulus};
use crate::{BoardId, Error, GameDimensions, SupportedConfiguration};
use const_format::formatcp;
use std::{fmt, marker::PhantomData};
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
/// use tetris_codec::{BoardCodec, BoardId};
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
/// # Ok::<(), tetris_codec::Error>(())
/// ```
///
/// Only the configurations listed in `generator/codec_configuration.rs` compile:
///
/// ```compile_fail,E0277
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let _: Option<BoardCodec<StandardTetris, 3, 2>> = None;
/// ```
///
/// The height cap must fit the engine's board:
///
/// ```compile_fail,E0080
/// use tetris_codec::BoardCodec;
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
pub struct BoardCodec<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    game: PhantomData<C>,
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> BoardCodec<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    const TABLE: &'static DecisionTable =
        <GameDimensions<C, ROWS, MAX_HOLES> as SupportedConfiguration>::TABLE;

    /// Number of cells the table decides.
    const CELLS: usize = C::COLS * ROWS;

    /// Stops compilation when the height cap does not fit the game's board.
    ///
    /// The engine needs room above the cap for a whole piece. Without it a placement
    /// can overlap existing cells, which breaks even the cell-count rule.
    pub(crate) const GAME_FITS: () = assert!(
        ROWS <= C::ROWS && C::ROWS <= MAX_ROWS,
        "{}",
        formatcp!(
            "the codec's height cap must fit the game's rows, \
             and the game must have at most {MAX_ROWS} rows"
        )
    );

    /// Number of boards this configuration admits.
    pub const BOARD_COUNT: u64 =
        <GameDimensions<C, ROWS, MAX_HOLES> as SupportedConfiguration>::BOARD_COUNT;

    /// Fewest bits that hold every ID.
    pub const ID_BITS: u32 = u64::BITS - (Self::BOARD_COUNT - 1).leading_zeros();

    /// Size in bytes of [`BoardId`]'s backing integer.
    pub const ID_BYTES: usize = size_of::<BoardId<C, ROWS, MAX_HOLES>>();

    /// Creates the codec. Every check happens at compile time.
    #[inline_conditioned]
    pub const fn new() -> Self {
        let () = Self::GAME_FITS;
        Self { game: PhantomData }
    }

    /// Returns the bytes of the embedded node and prefix arrays, excluding metadata.
    pub fn table_payload_bytes(&self) -> usize {
        Self::TABLE.payload_bytes()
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
        let mut columns = [0u32; C::COLS];
        if Self::CELLS <= u64::BITS as usize {
            let mut packed = 0u64;
            Self::TABLE.unrank(id.into(), Self::CELLS, |_, occupied| {
                packed = (packed << 1) | u64::from(occupied)
            });

            let column_mask = (1u64 << ROWS) - 1;
            for (x, column) in columns.iter_mut().enumerate() {
                let bits = (packed >> ((C::COLS - 1 - x) * ROWS)) & column_mask;
                *column = u32::try_from(bits).expect("a masked column fits u32");
            }
        } else {
            Self::TABLE.unrank(id.into(), Self::CELLS, |cell, occupied| {
                columns[cell / ROWS] |= u32::from(occupied) << (ROWS - 1 - cell % ROWS)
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
        if !(cells as usize).is_multiple_of(occupancy_modulus(C::COLS)) {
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
fn rows_of<const COLS: usize, const ROWS: usize>(columns: &[u32; COLS]) -> [u16; ROWS] {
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
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> fmt::Debug
    for BoardCodec<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BoardCodec")
            .field("columns", &C::COLS)
            .field("rows", &ROWS)
            .field("max_holes", &MAX_HOLES)
            .field("board_count", &Self::BOARD_COUNT)
            .finish()
    }
}

#[cfg(test)]
pub(crate) mod tests;
