//! The public codec: converts engine boards and row masks to and from dense IDs.

use crate::decision_table::{Nodes, Tables};
use crate::limits::{MAX_PLAYABLE_ROWS, MIN_ROWS, occupancy_modulus};
use crate::{CompiledConfig, Error, GameDimensions};
use std::{fmt, marker::PhantomData};
use tetris_game::{TetrisBoard, TetrisGameConfig};
use tetris_macros::inline_conditioned;

/// Checks the top-row support restriction at the capped-history boundary.
///
/// At widths >=4, at most one top-row run may lack support underneath;
/// that unsupported run can have at most three cells. The caller applies this
/// restriction only at the history cap and widths of at least four.
#[inline_conditioned]
pub(crate) const fn top_supported(top: u16, below: u16, cols: usize) -> bool {
    let mut unsupported = 0;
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
            unsupported += 1;
            if unsupported > 1 || x - start > 3 {
                return false;
            }
        }
    }

    true
}

/// Dense board IDs for a game's width, a history height cap and a target hole budget.
///
/// `C` supplies the native board dimensions. `ROWS` is the assumed cap on every
/// post-clear board in a history; `MAX_HOLES` limits only the encoded target.
/// The rules consider all seven tetrominoes, even if `C::PIECE_SET` is smaller.
/// Admission checks necessary conditions and does not establish reachability.
///
/// IDs order boards lexicographically by column, top cell first.
/// Codec values are zero-sized; their type supplies the shared compiled tables.
///
/// Only supported configurations compile. A supported one names its type freely:
///
/// ```
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let _: Option<BoardCodec<StandardTetris, 4, 2>> = None;
/// ```
///
/// An unlisted combination is rejected even when no value is constructed:
///
/// ```compile_fail,E0277
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let _: Option<BoardCodec<StandardTetris, 3, 2>> = None;
/// ```
///
/// Height caps below two are never supported:
///
/// ```compile_fail,E0277
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let _ = BoardCodec::<StandardTetris, 1, 0>::try_new();
/// ```
#[derive(Clone, Copy)]
pub struct BoardCodec<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
where
    GameDimensions<C, ROWS, MAX_HOLES>: CompiledConfig,
{
    config: PhantomData<C>,
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> BoardCodec<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: CompiledConfig,
{
    /// Tables fixed by the codec's type-level configuration.
    const TABLES: &'static Tables = <GameDimensions<C, ROWS, MAX_HOLES> as CompiledConfig>::TABLES;

    // All four cells must start above the previous board. Near the top of the
    // engine's u32 columns, abs_diff-based placement can overlap existing cells,
    // invalidating even the occupancy residue invariant, not just the last-move rule.
    const VALID_CONFIGURATION: bool = ROWS >= MIN_ROWS
        && ROWS <= MAX_PLAYABLE_ROWS
        && ROWS <= C::ROWS
        && C::ROWS <= MAX_PLAYABLE_ROWS;

    /// Number of boards represented by this configuration.
    pub const BOARD_COUNT: u64 = {
        assert!(
            Self::VALID_CONFIGURATION,
            "codec cap must be 2..=28 and fit a game with at most 28 rows"
        );
        <GameDimensions<C, ROWS, MAX_HOLES> as CompiledConfig>::BOARD_COUNT
    };

    /// Minimum packed width of a dense board ID.
    pub const ID_BITS: u32 = 64 - (Self::BOARD_COUNT - 1).leading_zeros();

    /// Board width supplied by the game configuration.
    pub const COLS: usize = C::COLS;

    /// Cell-count modulus preserved by placements and line clears.
    pub const OCCUPANCY_MODULUS: usize = occupancy_modulus(C::COLS);

    /// Creates a codec whose rules and counts are evaluated at compile time.
    ///
    /// # Panics
    ///
    /// Panics if `ROWS > C::ROWS`, `ROWS > 28`, or `C::ROWS > 28`.
    #[inline_conditioned]
    pub const fn new() -> Self {
        assert!(
            Self::VALID_CONFIGURATION,
            "codec cap must be 2..=28 and fit a game with at most 28 rows"
        );
        Self {
            config: PhantomData,
        }
    }

    /// Creates a codec after checking the game and history height bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] if `ROWS > C::ROWS`, `ROWS > 28`,
    /// or `C::ROWS > 28`. Unsupported configurations are rejected at compile time.
    #[inline_conditioned]
    pub const fn try_new() -> Result<Self, Error> {
        if !Self::VALID_CONFIGURATION {
            return Err(Error::InvalidConfiguration);
        }

        Ok(Self {
            config: PhantomData,
        })
    }

    /// Returns total bytes for densely packed entries of `bits_per_entry` bits per board.
    #[inline_conditioned]
    pub const fn required_bytes(bits_per_entry: u32) -> u128 {
        (Self::BOARD_COUNT as u128 * bits_per_entry as u128).div_ceil(8)
    }

    /// Returns the number of boards in the dense ID range.
    #[inline_conditioned]
    pub const fn len(&self) -> u64 {
        Self::BOARD_COUNT
    }

    /// Returns whether the dense ID range is empty.
    #[inline_conditioned]
    pub const fn is_empty(&self) -> bool {
        Self::BOARD_COUNT == 0
    }

    /// Returns the retained bytes of the node, level and prefix arrays.
    ///
    /// Excludes table metadata and compiler scratch space.
    #[inline_conditioned]
    pub fn table_payload_bytes(&self) -> usize {
        let nodes = match Self::TABLES.nodes {
            Nodes::Small(n) => std::mem::size_of_val(n),
            Nodes::Medium(n) => std::mem::size_of_val(n),
            Nodes::Wide(n) => std::mem::size_of_val(n),
        };

        nodes
            + std::mem::size_of_val(Self::TABLES.levels)
            + std::mem::size_of_val(Self::TABLES.prefix)
    }

    /// Encodes a native board as a dense ID, rejecting boards outside the configured language.
    #[inline_conditioned]
    pub fn id_u64(&self, board: &TetrisBoard<{ C::COLS }, { C::ROWS }>) -> Result<u64, Error>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let cols = board.as_limbs();
        if cols.iter().any(|&col| col >> ROWS != 0) {
            return Err(Error::HeightExceeded);
        }

        let result = if C::COLS * ROWS <= 64 {
            let code = cols
                .iter()
                .fold(0u64, |code, &col| (code << ROWS) | u64::from(col));
            Self::TABLES.rank(
                |level| code & (1 << (C::COLS * ROWS - 1 - level)) != 0,
                C::COLS * ROWS,
            )
        } else {
            Self::TABLES.rank(
                |level| cols[level / ROWS] & (1 << (ROWS - 1 - level % ROWS)) != 0,
                C::COLS * ROWS,
            )
        };

        result.ok_or_else(|| {
            let rows = std::array::from_fn(|y| {
                cols.iter()
                    .enumerate()
                    .fold(0, |row, (x, &col)| row | (((col >> y) & 1) as u16) << x)
            });

            self.rejection(&rows)
        })
    }

    /// Encodes bottom-first rows as a dense ID, rejecting invalid masks or inadmissible boards.
    #[inline_conditioned]
    pub fn id_rows_u64(&self, rows: &[u16; ROWS]) -> Result<u64, Error> {
        let full = (1u16 << C::COLS) - 1;
        if rows.iter().any(|&row| row & !full != 0) {
            return Err(Error::InvalidRowMask);
        }

        Self::TABLES
            .rank(
                |level| rows[ROWS - 1 - level % ROWS] & (1 << (level / ROWS)) != 0,
                C::COLS * ROWS,
            )
            .ok_or_else(|| self.rejection(rows))
    }

    /// Diagnoses width-checked rows rejected by the decision graph.
    #[inline_conditioned]
    fn rejection(&self, rows: &[u16; ROWS]) -> Error {
        let full = (1u16 << C::COLS) - 1;
        let height = rows.iter().rposition(|&row| row != 0).map_or(0, |i| i + 1);
        if rows[..height].contains(&0) {
            return Error::EmptyInternalRow;
        }

        if rows[..height].contains(&full) {
            return Error::FullRow;
        }

        let occupied: u32 = rows.iter().map(|row| row.count_ones()).sum();
        if !(occupied as usize).is_multiple_of(Self::OCCUPANCY_MODULUS) {
            return Error::OccupancyResidue;
        }

        let mut seen = 0u16;
        let mut holes = 0;
        for &row in rows[..height].iter().rev() {
            holes += (seen & !row).count_ones() as usize;
            seen |= row;
        }

        if holes > Self::TABLES.holes {
            return Error::TooManyHoles;
        }

        if C::COLS >= 4
            && height == ROWS
            && !top_supported(rows[height - 1], rows[height - 2], C::COLS)
        {
            return Error::UnsupportedTopRun;
        }

        Error::ImpossibleBoard
    }

    /// Decodes a range-checked ID into the exact native board.
    #[inline_conditioned]
    pub fn board_from_u64(&self, id: u64) -> Result<TetrisBoard<{ C::COLS }, { C::ROWS }>, Error>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        if C::COLS * ROWS <= 64 {
            let mut code = 0u64;
            Self::TABLES.select(id, C::COLS * ROWS, |_, one| {
                code = (code << 1) | u64::from(one)
            })?;

            Ok(TetrisBoard::<{ C::COLS }, { C::ROWS }>::from_limbs(
                std::array::from_fn(|x| {
                    u32::try_from((code >> ((C::COLS - 1 - x) * ROWS)) & ((1u64 << ROWS) - 1))
                        .expect("masked codec column fits u32")
                }),
            ))
        } else {
            let mut cols = [0u32; C::COLS];
            Self::TABLES.select(id, C::COLS * ROWS, |level, one| {
                cols[level / ROWS] |= u32::from(one) << (ROWS - 1 - level % ROWS)
            })?;

            Ok(TetrisBoard::<{ C::COLS }, { C::ROWS }>::from_limbs(cols))
        }
    }

    /// Decodes a range-checked ID into bottom-first row masks.
    #[inline_conditioned]
    pub fn rows_from_u64(&self, id: u64) -> Result<[u16; ROWS], Error> {
        let mut rows = [0; ROWS];
        Self::TABLES.select(id, C::COLS * ROWS, |level, one| {
            rows[ROWS - 1 - level % ROWS] |= u16::from(one) << (level / ROWS)
        })?;

        Ok(rows)
    }
}

/// Encoding and decoding with IDs tied to this codec configuration.
impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> BoardCodec<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: CompiledConfig,
{
    /// Storage width of the selected integer, independent of packed `ID_BITS`.
    pub const ID_BYTES: usize = std::mem::size_of::<crate::BoardId<C, ROWS, MAX_HOLES>>();

    /// Encodes a board into a range-checked ID belonging to this configuration.
    #[inline_conditioned]
    pub fn id(
        &self,
        board: &TetrisBoard<{ C::COLS }, { C::ROWS }>,
    ) -> Result<crate::BoardId<C, ROWS, MAX_HOLES>, Error>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        crate::BoardId::try_from(self.id_u64(board)?)
    }

    /// Encodes bottom-first rows into an ID belonging to this configuration.
    #[inline_conditioned]
    pub fn id_rows(&self, rows: &[u16; ROWS]) -> Result<crate::BoardId<C, ROWS, MAX_HOLES>, Error> {
        crate::BoardId::try_from(self.id_rows_u64(rows)?)
    }

    /// Recovers the exact native board from an ID belonging to this configuration.
    #[inline_conditioned]
    pub fn board_from_id(
        &self,
        id: crate::BoardId<C, ROWS, MAX_HOLES>,
    ) -> Result<TetrisBoard<{ C::COLS }, { C::ROWS }>, Error>
    where
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        self.board_from_u64(id.into())
    }

    /// Recovers bottom-first rows from an ID belonging to this configuration.
    #[inline_conditioned]
    pub fn rows_from_id(
        &self,
        id: crate::BoardId<C, ROWS, MAX_HOLES>,
    ) -> Result<[u16; ROWS], Error> {
        self.rows_from_u64(id.into())
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> Default
    for BoardCodec<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: CompiledConfig,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> fmt::Debug
    for BoardCodec<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: CompiledConfig,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Result::unwrap_err and Result's Debug instantiate this even when
        // try_new rejected C::ROWS. Do not evaluate the guarded BOARD_COUNT.
        let dimension_count = <GameDimensions<C, ROWS, MAX_HOLES> as CompiledConfig>::BOARD_COUNT;
        f.debug_struct("BoardCodec")
            .field("columns", &C::COLS)
            .field("rows", &ROWS)
            .field("max_holes", &MAX_HOLES)
            .field("board_count", &dimension_count)
            .finish()
    }
}

#[cfg(test)]
pub(crate) mod tests;
