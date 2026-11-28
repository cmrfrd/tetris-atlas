//! Board admission, native board conversion, and dense ID lookup.

use tetris_macros::inline_conditioned;

use crate::{IdConfig, private};
use std::{fmt, marker::PhantomData};
use tetris_game::{TetrisBoard, TetrisGameConfig};

/// Returns `gcd(4, cols)`, the cell-count modulus preserved by play.
///
/// A tetromino adds four cells; each cleared line removes `cols` cells.
pub(crate) const fn occupancy_modulus(cols: usize) -> usize {
    if cols.is_multiple_of(4) {
        4
    } else if cols.is_multiple_of(2) {
        2
    } else {
        1
    }
}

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

/// Reports invalid codec configurations, malformed boards and out-of-range IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The codec height cap does not fit a supported game configuration.
    InvalidConfiguration,
    /// The board extends above the codec height cap.
    HeightExceeded,
    /// A supplied row contains cells outside the configured columns.
    InvalidRowMask,
    /// An empty row lies below an occupied row.
    EmptyInternalRow,
    /// The board contains a full row that should have been cleared.
    FullRow,
    /// The occupied cell count violates the placement and line-clear modulus.
    OccupancyResidue,
    /// The board exceeds the configured hole limit.
    TooManyHoles,
    /// The top row violates the capped-history support restriction.
    UnsupportedTopRun,
    /// The board violates another capped-history reachability restriction.
    ImpossibleBoard,
    /// The ID is outside the dense range for this codec.
    InvalidId,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidConfiguration => {
                "codec cap must be 2..=28 and fit a game with at most 28 rows"
            }
            Self::HeightExceeded => "board exceeds the codec height cap",
            Self::InvalidRowMask => "row has occupied cells outside C::COLS",
            Self::EmptyInternalRow => "board has an empty row below an occupied row",
            Self::FullRow => "board has an uncleared full row",
            Self::OccupancyResidue => "occupied cells violate the tetromino/line-clear residue",
            Self::TooManyHoles => "board exceeds the hole cap",
            Self::UnsupportedTopRun => "top row violates the capped-history support restriction",
            Self::ImpossibleBoard => "board violates the capped-history reachability restrictions",
            Self::InvalidId => "ID is outside the codec's dense range",
        })
    }
}

impl std::error::Error for Error {}

/// Type-level geometry sharing a compiled necessary-condition carrier.
pub struct Dimensions<const COLS: usize, const ROWS: usize, const MAX_HOLES: usize>;

/// Compiled dimensions derived from the game configuration.
pub type GameDimensions<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> =
    Dimensions<{ C::COLS }, ROWS, MAX_HOLES>;

/// A compiled carrier with a board count and shared rule storage.
pub trait CompiledConfig: private::Sealed {
    /// Number of admitted boards, including the empty board.
    const BOARD_COUNT: u64;

    /// Shared rule storage used by [`BoardCodec`].
    ///
    /// Retains packed decision records and optional level and encoding-prefix tables.
    const TABLES: &'static Tables;
}

/// Decision record with u16 child indices and completion counts.
#[derive(Clone, Copy)]
pub(crate) struct SmallNode {
    pub zero: u16,
    pub one: u16,
    pub weight: u16,
}

/// Decision record with u16 children and u32 completion counts.
///
/// Eight-byte alignment permits combined child/count loads.
#[derive(Clone, Copy)]
#[repr(align(8))]
pub(crate) struct MediumNode {
    pub zero: u16,
    pub one: u16,
    pub weight: u32,
}

/// Decision record with u32 child indices and u64 completion counts.
#[derive(Clone, Copy)]
pub(crate) struct WideNode {
    pub zero: u32,
    pub one: u32,
    pub weight: u64,
}

/// Reads packed fields using the traversal's index and count types.
trait Decision: Copy {
    /// Returns the zero-branch child index.
    fn zero(self) -> u32;

    /// Returns the one-branch child index.
    fn one(self) -> u32;

    /// Returns the zero-branch completion count.
    fn weight(self) -> u64;
}

macro_rules! impl_decision {
    ($($ty:ty),+) => {
        $(impl Decision for $ty {
            /// Returns the zero-branch child index.
            #[inline_conditioned(always)]
            fn zero(self) -> u32 {
                u32::from(self.zero)
            }

            /// Returns the one-branch child index.
            #[inline_conditioned(always)]
            fn one(self) -> u32 {
                u32::from(self.one)
            }

            /// Returns the zero-branch completion count.
            #[inline_conditioned(always)]
            fn weight(self) -> u64 {
                u64::from(self.weight)
            }
        })+
    };
}

impl_decision!(SmallNode, MediumNode, WideNode);

/// Borrows the losslessly packed records selected during construction.
#[derive(Clone, Copy)]
pub(crate) enum Nodes {
    Small(&'static [SmallNode]),
    Medium(&'static [MediumNode]),
    Wide(&'static [WideNode]),
}

/// Number of leading decisions covered by the encoding jump table.
pub(crate) const PREFIX_BITS: usize = 8;

/// A compiled decision prefix and its preceding completion count.
#[derive(Clone, Copy)]
pub(crate) struct PrefixJump {
    pub edge: u32,
    pub rank: u64,
}

/// Compiled decision records, completion counts and optional traversal tables.
///
/// Fields are private because their layout depends on the carrier. Use
/// [`BoardCodec`] for encoding, decoding, counts, and storage statistics.
pub struct Tables {
    pub(crate) holes: usize,
    pub(crate) root: u32,
    pub(crate) count: u64,
    pub(crate) nodes: Nodes,
    pub(crate) levels: &'static [u16],
    pub(crate) prefix: &'static [PrefixJump],
}

/// Traverses completion counts to rank the supplied board bits.
#[inline_conditioned]
fn rank_nodes<T: Decision>(
    nodes: &[T],
    levels: &[u16],
    root: u32,
    total: u64,
    vars: usize,
    prefix: &[PrefixJump],
    mut bit: impl FnMut(usize) -> bool,
) -> Option<u64> {
    #[cfg(debug_assertions)]
    {
        debug_assert!(total > 0, "a graph carrier must contain the empty board");
        debug_assert!((root as usize) < nodes.len(), "root must be a stored node");
        debug_assert!(
            levels.is_empty() || levels.len() == nodes.len(),
            "node levels are inconsistent"
        );
    }

    let mut edge = root;
    let mut rank = 0;

    if levels.is_empty() {
        // A nontrivial occupancy modulus makes every live bit significant.
        let start = if prefix.is_empty() {
            0
        } else {
            debug_assert_eq!(prefix.len(), 1 << PREFIX_BITS);
            debug_assert!(vars >= PREFIX_BITS, "prefix exceeds the board bit count");
            let mut index = 0;
            for level in 0..PREFIX_BITS {
                index = (index << 1) | usize::from(bit(level));
            }
            let jump = prefix[index];
            edge = jump.edge;
            rank = jump.rank;
            PREFIX_BITS
        };

        for level in start..vars {
            if edge == 0 {
                return None;
            }

            #[cfg(debug_assertions)]
            {
                debug_assert!(
                    edge > 1,
                    "significant variables must not skip to a terminal"
                );
            }

            let node = nodes[edge as usize];
            if bit(level) {
                rank += node.weight();
                edge = node.one();
            } else {
                edge = node.zero();
            }
        }

        #[cfg(debug_assertions)]
        {
            debug_assert!(edge != 1 || rank < total, "rank must fit the carrier");
        }

        return (edge == 1).then_some(rank);
    }

    let mut count = total;
    for level in 0..vars {
        if count == 0 {
            return None;
        }

        let node = nodes[edge as usize];
        let decision = edge > 1 && levels[edge as usize] as usize == level;
        let zero = if decision { node.weight() } else { count / 2 };

        #[cfg(debug_assertions)]
        {
            debug_assert!(zero <= count, "zero branch exceeds the remaining count");
            debug_assert!(
                decision || count.is_multiple_of(2),
                "free bits must split evenly"
            );
        }

        if bit(level) {
            rank += zero;
            count -= zero;
            if decision {
                edge = node.one();
            }
        } else {
            count = zero;
            if decision {
                edge = node.zero();
            }
        }
    }

    (edge == 1 && count == 1).then_some(rank)
}

/// Decodes a dense ID by emitting its board bits to the callback.
#[inline_conditioned]
fn select_nodes<T: Decision>(
    nodes: &[T],
    levels: &[u16],
    root: u32,
    total: u64,
    mut rank: u64,
    vars: usize,
    mut bit: impl FnMut(usize, bool),
) -> Result<(), Error> {
    if rank >= total {
        return Err(Error::InvalidId);
    }

    #[cfg(debug_assertions)]
    {
        debug_assert!((root as usize) < nodes.len(), "root must be a stored node");
        debug_assert!(
            levels.is_empty() || levels.len() == nodes.len(),
            "node levels are inconsistent"
        );
    }

    let mut edge = root;

    if levels.is_empty() {
        for level in 0..vars {
            #[cfg(debug_assertions)]
            {
                debug_assert!(
                    edge > 1,
                    "significant variables must not skip to a terminal"
                );
            }

            let node = nodes[edge as usize];
            let one = rank >= node.weight();
            if one {
                rank -= node.weight();
                edge = node.one();
            } else {
                edge = node.zero();
            }

            bit(level, one);
        }

        return if edge == 1 && rank == 0 {
            Ok(())
        } else {
            Err(Error::InvalidId)
        };
    }

    let mut count = total;
    for level in 0..vars {
        let node = nodes[edge as usize];
        let decision = edge > 1 && levels[edge as usize] as usize == level;
        let zero = if decision { node.weight() } else { count / 2 };

        #[cfg(debug_assertions)]
        {
            debug_assert!(zero <= count, "zero branch exceeds the remaining count");
            debug_assert!(
                decision || count.is_multiple_of(2),
                "free bits must split evenly"
            );
            debug_assert!(rank < count, "rank must fit the remaining suffix");
        }

        let one = rank >= zero;
        if one {
            rank -= zero;
            count -= zero;
            if decision {
                edge = node.one();
            }
        } else {
            count = zero;
            if decision {
                edge = node.zero();
            }
        }

        bit(level, one);
    }

    if edge == 1 && rank == 0 && count == 1 {
        Ok(())
    } else {
        Err(Error::InvalidId)
    }
}

impl Tables {
    /// Ranks board bits using the configured node representation.
    #[inline_conditioned]
    fn rank(&self, bit: impl FnMut(usize) -> bool, vars: usize) -> Option<u64> {
        match self.nodes {
            Nodes::Small(n) => rank_nodes(
                n,
                self.levels,
                self.root,
                self.count,
                vars,
                self.prefix,
                bit,
            ),
            Nodes::Medium(n) => rank_nodes(
                n,
                self.levels,
                self.root,
                self.count,
                vars,
                self.prefix,
                bit,
            ),
            Nodes::Wide(n) => rank_nodes(
                n,
                self.levels,
                self.root,
                self.count,
                vars,
                self.prefix,
                bit,
            ),
        }
    }

    /// Emits the board bits selected by a range-checked dense ID.
    #[inline_conditioned]
    fn select(&self, rank: u64, vars: usize, bit: impl FnMut(usize, bool)) -> Result<(), Error> {
        match self.nodes {
            Nodes::Small(n) => select_nodes(n, self.levels, self.root, self.count, rank, vars, bit),
            Nodes::Medium(n) => {
                select_nodes(n, self.levels, self.root, self.count, rank, vars, bit)
            }
            Nodes::Wide(n) => select_nodes(n, self.levels, self.root, self.count, rank, vars, bit),
        }
    }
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
/// Symbolic workspace or count overflows can fail const evaluation before construction.
///
/// Height caps below two are rejected by the type's compiled-configuration bound,
/// including when the type is named without constructing a value:
///
/// ```compile_fail
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let _: Option<BoardCodec<StandardTetris, 1, 0>> = None;
/// ```
///
/// The fallible constructor also requires at least two rows at compile time:
///
/// ```compile_fail
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let _ = BoardCodec::<StandardTetris, 0, 0>::try_new();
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
    const VALID_CONFIGURATION: bool = ROWS >= 2 && ROWS <= 28 && ROWS <= C::ROWS && C::ROWS <= 28;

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
    /// or `C::ROWS > 28`. Compile-time dimension and workspace checks still apply.
    #[inline_conditioned]
    pub const fn try_new() -> Result<Self, Error> {
        if !Self::VALID_CONFIGURATION {
            return Err(Error::InvalidConfiguration);
        }

        Ok(Self::new())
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

    /// Returns the most specific admission error available for these rows.
    #[inline_conditioned]
    fn rejection(&self, rows: &[u16; ROWS]) -> Error {
        self.validate(rows).err().unwrap_or(Error::ImpossibleBoard)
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

    /// Checks the structural rules and returns the occupied height.
    #[inline_conditioned]
    fn validate(&self, rows: &[u16; ROWS]) -> Result<usize, Error> {
        let full = (1u16 << C::COLS) - 1;
        if rows.iter().any(|&r| r & !full != 0) {
            return Err(Error::InvalidRowMask);
        }

        let height = rows.iter().rposition(|&row| row != 0).map_or(0, |i| i + 1);
        if rows[..height].contains(&0) {
            return Err(Error::EmptyInternalRow);
        }

        if rows[..height].contains(&full) {
            return Err(Error::FullRow);
        }

        let occupied: u32 = rows.iter().map(|row| row.count_ones()).sum();
        if !(occupied as usize).is_multiple_of(Self::OCCUPANCY_MODULUS) {
            return Err(Error::OccupancyResidue);
        }

        let mut seen = 0u16;
        let mut holes = 0;
        for &row in rows[..height].iter().rev() {
            holes += (seen & !row).count_ones() as usize;
            seen |= row;
        }

        if holes > Self::TABLES.holes {
            return Err(Error::TooManyHoles);
        }

        if C::COLS >= 4
            && height == ROWS
            && !top_supported(rows[height - 1], rows[height - 2], C::COLS)
        {
            return Err(Error::UnsupportedTopRun);
        }

        Ok(height)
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
    GameDimensions<C, ROWS, MAX_HOLES>: IdConfig,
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
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "Test dimensions are bounded; random-word casts intentionally retain low bits."
)]
pub(crate) mod tests {
    use super::*;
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

    /// Checks that typed codec handles retain no per-instance configuration storage.
    #[test]
    fn codec_handles_are_zero_sized() {
        assert_eq!(std::mem::size_of::<Standard>(), 0);
        assert_eq!(std::mem::size_of::<BoardCodec<StandardTetris, 4, 1>>(), 0);
        assert_eq!(std::mem::size_of::<BoardCodec<Game<6, 20>, 3, 2>>(), 0);
        assert_eq!(std::mem::size_of::<BoardCodec<StandardTetris, 20, 0>>(), 0);
    }

    /// Recomputes packed graph counts with u128 arithmetic and independent level inference.
    fn check_table_counts(tables: &Tables, vars: usize) {
        let records: Vec<_> = match tables.nodes {
            Nodes::Small(nodes) => nodes
                .iter()
                .map(|n| (n.zero(), n.one(), n.weight()))
                .collect(),
            Nodes::Medium(nodes) => nodes
                .iter()
                .map(|n| (n.zero(), n.one(), n.weight()))
                .collect(),
            Nodes::Wide(nodes) => nodes
                .iter()
                .map(|n| (n.zero(), n.one(), n.weight()))
                .collect(),
        };

        assert!(records.len() >= 2);
        let mut levels = vec![vars; records.len()];
        let mut totals = vec![0u128; records.len()];
        totals[1] = 1;

        for (index, &(zero, one, weight)) in records.iter().enumerate().skip(2) {
            let zero = zero as usize;
            let one = one as usize;
            assert!(zero < index && one < index, "children precede their parent");
            assert_ne!(zero, one, "stored decisions must be reduced");

            let level = if tables.levels.is_empty() {
                levels[if zero == 0 { one } else { zero }] - 1
            } else {
                usize::from(tables.levels[index])
            };
            assert!(level < vars);
            levels[index] = level;

            let count = |child: usize| {
                if child == 0 {
                    return 0;
                }

                assert!(levels[child] > level);
                if tables.levels.is_empty() {
                    assert_eq!(levels[child], level + 1, "all live bits are significant");
                }
                totals[child] << (levels[child] - level - 1)
            };

            let zero_count = count(zero);
            let one_count = count(one);
            assert_eq!(u128::from(weight), zero_count, "node {index}");
            totals[index] = zero_count + one_count;
            assert!(totals[index] > 0 && totals[index] <= u128::from(u64::MAX));
        }

        let root = tables.root as usize;
        assert!(root < records.len());
        assert_eq!(totals[root] << levels[root], u128::from(tables.count));
    }

    /// Covers narrow, medium and wide records, free variables, and terminal-only carriers.
    #[test]
    fn packed_graph_counts_match_independent_bottom_up_counting() {
        check_table_counts(BoardCodec::<Game<1, 20>, 3, 2>::TABLES, 3);
        check_table_counts(BoardCodec::<Game<3, 20>, 3, 2>::TABLES, 9);
        check_table_counts(BoardCodec::<Game<5, 20>, 2, 1>::TABLES, 10);
        check_table_counts(BoardCodec::<Game<6, 20>, 3, 2>::TABLES, 18);
        check_table_counts(Standard::TABLES, 40);
        check_table_counts(BoardCodec::<Game<9, 20>, 20, 0>::TABLES, 180);
        check_table_counts(BoardCodec::<StandardTetris, 20, 0>::TABLES, 200);
    }

    /// Ensures the graph audit rejects a deliberately incorrect stored branch count.
    #[test]
    #[should_panic(expected = "node 2")]
    fn packed_graph_audit_rejects_corrupt_completion_counts() {
        let tables = Tables {
            holes: 0,
            root: 2,
            count: 1,
            nodes: Nodes::Small(&[
                SmallNode {
                    zero: 0,
                    one: 0,
                    weight: 0,
                },
                SmallNode {
                    zero: 0,
                    one: 0,
                    weight: 0,
                },
                SmallNode {
                    zero: 1,
                    one: 0,
                    weight: 0,
                },
            ]),
            levels: &[],
            prefix: &[],
        };

        check_table_counts(&tables, 1);
    }

    /// Compares jump-table ranking with the original scalar walk on the same graph.
    fn check_prefix_ranking<const R: usize, const H: usize>()
    where
        GameDimensions<StandardTetris, R, H>: CompiledConfig,
    {
        let codec = BoardCodec::<StandardTetris, R, H>::new();
        let tables = BoardCodec::<StandardTetris, R, H>::TABLES;
        assert!(!tables.prefix.is_empty());
        let scalar = Tables {
            holes: tables.holes,
            root: tables.root,
            count: tables.count,
            nodes: tables.nodes,
            levels: tables.levels,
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
            let bit = |level: usize| rows[R - 1 - level % R] & (1 << (level / R)) != 0;
            assert_eq!(scalar.rank(bit, 10 * R), Some(id));
            assert_eq!(tables.rank(bit, 10 * R), Some(id));
        }
    }

    /// Exhausts the small carrier, samples larger IDs, and preserves the wide-board fallback.
    #[test]
    fn prefix_ranking_preserves_scalar_ids() {
        check_prefix_ranking::<2, 0>();
        check_prefix_ranking::<4, 2>();
        check_prefix_ranking::<6, 0>();
        assert!(
            BoardCodec::<StandardTetris, 20, 0>::TABLES
                .prefix
                .is_empty()
        );
    }

    /// A canonical placement applied to an empty standard board.
    struct Footprint {
        placement: TetrisPiecePlacement<{ crate::decision::MAX_COLS }>,
        columns: [u32; crate::decision::MAX_COLS],
        height: usize,
    }
    static FOOTPRINTS: LazyLock<Vec<Footprint>> = LazyLock::new(|| {
        TetrisPiecePlacement::<{ crate::decision::MAX_COLS }>::ALL_PLACEMENTS
            .iter()
            .copied()
            .map(|placement| {
                let mut b =
                    TetrisBoard::<{ crate::decision::MAX_COLS }, { StandardTetris::ROWS }>::new();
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
        let columns = std::array::from_fn(|x| {
            (0..R).fold(0u32, |v, y| v | (u32::from((rows[y] >> x) & 1) << y))
        });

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
                        column: tetris_game::Column::new(
                            shape.placement.orientation.column.inner(),
                        ),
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
    pub(crate) fn admitted<C: TetrisGameConfig, const R: usize, const H: usize>(
        rows: &[u16; R],
    ) -> bool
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
            let hole_row =
                (((1u32 << hole_height) - 1) ^ columns[hole_col]).trailing_zeros() as usize;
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
        GameDimensions<StandardTetris, R, 1>: IdConfig,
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

            let typed = codec.id(&board).expect("valid fixture in one_hole_api");
            assert_eq!(codec.board_from_id(typed), Ok(board));

            let typed_rows = codec.id_rows(&rows).expect("valid fixture in one_hole_api");
            assert_eq!(codec.rows_from_id(typed_rows), Ok(rows));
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
        GameDimensions<Game<6, 20>, 4, H>: IdConfig,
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
        GameDimensions<C, R, H>: IdConfig,
        [(); C::COLS]:,
        [(); C::ROWS]:,
    {
        let codec = BoardCodec::<C, R, H>::new();
        let mut seen = vec![false; codec.len() as usize];
        for bits in 0..1u64 << (C::COLS * R) {
            let rows =
                std::array::from_fn(|y| ((bits >> (y * C::COLS)) & ((1 << C::COLS) - 1)) as u16);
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

    /// Audits admission, dense ranks, and decoding without another const-generated carrier.
    #[test]
    fn runtime_graphs_match_engine_admission_across_hole_budgets() {
        // The bounded builder uses fixed scratch arrays larger than the test runner's stack.
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                let predicates: [fn(&[u16; 3]) -> bool; 5] = [
                    admitted::<Game<5, 20>, 3, 0>,
                    admitted::<Game<5, 20>, 3, 1>,
                    admitted::<Game<5, 20>, 3, 2>,
                    admitted::<Game<5, 20>, 3, 3>,
                    admitted::<Game<5, 20>, 3, 4>,
                ];

                for (holes, admitted) in predicates.into_iter().enumerate() {
                    // A local call executes at test runtime, avoiding const graph instantiation.
                    let graph = crate::decision::build::<32_768, 65_536, 65_536>(5, 3, holes);
                    let nodes: Vec<WideNode> = graph.nodes[..graph.len]
                        .iter()
                        .map(|node| WideNode {
                            zero: node.zero,
                            one: node.one,
                            weight: node.zero_count,
                        })
                        .collect();
                    let levels: Vec<u16> = graph.nodes[..graph.len]
                        .iter()
                        .map(|node| node.var)
                        .collect();
                    let mut next_id = 0;

                    // Numeric bit order is the codec's column-major lexicographic rank order.
                    for code in 0u32..1 << 15 {
                        let rows = std::array::from_fn(|y| {
                            (0..5).fold(0u16, |row, x| {
                                row | ((((code >> ((4 - x) * 3 + y)) & 1) as u16) << x)
                            })
                        });
                        let actual = rank_nodes(
                            &nodes,
                            &levels,
                            graph.root,
                            graph.count,
                            15,
                            &[],
                            |level| code & (1 << (14 - level)) != 0,
                        );

                        if !admitted(&rows) {
                            assert_eq!(actual, None, "holes={holes}, rows={rows:?}");
                            continue;
                        }

                        assert_eq!(actual, Some(next_id), "holes={holes}, rows={rows:?}");

                        let mut decoded = 0u32;
                        select_nodes(
                            &nodes,
                            &levels,
                            graph.root,
                            graph.count,
                            next_id,
                            15,
                            |level, one| decoded |= u32::from(one) << (14 - level),
                        )
                        .expect("an admitted board has a decodable rank");
                        assert_eq!(decoded, code, "holes={holes}, id={next_id}");
                        next_id += 1;
                    }

                    assert_eq!(next_id, graph.count, "holes={holes}");

                    let mut emitted = false;
                    assert_eq!(
                        select_nodes(
                            &nodes,
                            &levels,
                            graph.root,
                            graph.count,
                            graph.count,
                            15,
                            |_, _| emitted = true,
                        ),
                        Err(Error::InvalidId)
                    );
                    assert!(!emitted, "an invalid ID must not emit partial board bits");
                }
            })
            .expect("graph audit thread starts")
            .join()
            .expect("graph audit succeeds");
    }

    /// Checks deterministic ID round-trips and exact board mirrors.
    fn sampled<C: TetrisGameConfig, const R: usize, const H: usize>()
    where
        GameDimensions<C, R, H>: IdConfig,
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

            let typed = codec.id(&native).expect("valid fixture in sampled");
            assert_eq!(codec.board_from_id(typed), Ok(native));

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
        assert_eq!(Standard::required_bytes(64), 3_136_432_112);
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
        GameDimensions<C, R, H>: IdConfig,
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
        GameDimensions<C, R, H>: IdConfig,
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
                .expect(
                    "valid fixture in three_column_line_clear_can_create_two_unsupported_top_runs",
                );
            assert!(bag.contains(placement.piece));
            bag.remove(placement.piece);
            if bag.empty() {
                bag = tetris_game::TetrisPieceBagState::full();
            }
            board.apply_piece_placement(placement);
            assert!(!board.is_lost());
            assert!(board.height() <= 2);

            let id = codec.id_u64(&board).expect(
                "valid fixture in three_column_line_clear_can_create_two_unsupported_top_runs",
            );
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
                    .expect("valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip"),
            );
            let id = codec.id_u64(&board).expect(
                "valid fixture in cap_boundary_stacks_and_four_column_self_clears_roundtrip",
            );
            assert_eq!(codec.board_from_u64(id), Ok(board));
        }

        assert_eq!(board.height(), 20);
    }

    #[test]
    fn unsupported_spawn_overlap_heights_are_rejected() {
        assert!(BoardCodec::<Game<1, 28>, 28, 0>::try_new().is_ok());
        assert_eq!(
            BoardCodec::<Game<1, 31>, 28, 0>::try_new()
                .expect_err("invalid fixture must be rejected"),
            Error::InvalidConfiguration
        );
        assert_eq!(
            BoardCodec::<Game<1, 28>, 29, 0>::try_new()
                .expect_err("invalid fixture must be rejected"),
            Error::InvalidConfiguration
        );
        assert_eq!(
            BoardCodec::<Game<1, 28>, 30, 0>::try_new()
                .expect_err("invalid fixture must be rejected"),
            Error::InvalidConfiguration
        );
        assert_eq!(
            BoardCodec::<Game<1, 28>, 31, 0>::try_new()
                .expect_err("invalid fixture must be rejected"),
            Error::InvalidConfiguration
        );

        // The previous engine accepted this spawn-overlap board after a 31-row
        // replay. Current gameplay rejects those dimensions before placement.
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

        type Invalid = BoardCodec<Game<10, 2>, 4, 2>;
        let error = Invalid::try_new().expect_err("invalid fixture must be rejected");
        assert_eq!(error, Error::InvalidConfiguration);
        assert!(!format!("{error:?}").is_empty());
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
                        TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs(std::array::from_fn(|x| {
                            if x == a {
                                15
                            } else if x == b {
                                8 | (1 << low)
                            } else {
                                0
                            }
                        }));
                    assert_eq!(CODEC.id_u64(&board), Err(Error::ImpossibleBoard));
                }
            }
        }
    }

    #[test]
    fn seeded_legal_play_survives_the_filter() {
        let mut seed = 0x8013_2261;
        for _ in 0..512 {
            let mut board =
                TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::new();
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

    #[test]
    #[ignore = "bounded release-only traversal ablation"]
    fn profile_parity_traversal() -> Result<(), String> {
        use std::{hint::black_box, time::Instant};

        type D = GameDimensions<StandardTetris, 4, 2>;
        let levels: Vec<_> = <D as crate::decision::Source>::NODES
            [..<D as crate::decision::Source>::LEN]
            .iter()
            .map(|n| n.var)
            .collect();
        let Nodes::Medium(nodes) = Standard::TABLES.nodes else {
            return Err("expected medium nodes".into());
        };

        let mut seed = 0xb04d_c0de;
        let mut codes = Vec::new();
        for _ in 0..256 {
            let board = CODEC
                .board_from_u64(random(&mut seed) % CODEC.len())
                .expect("valid fixture in profile_parity_traversal");
            codes.push(
                board
                    .as_limbs()
                    .to_owned()
                    .iter()
                    .fold(0u64, |code, &col| (code << 4) | u64::from(col)),
            );
        }

        for &code in &codes {
            let a = rank_nodes(
                nodes,
                &levels,
                Standard::TABLES.root,
                CODEC.len(),
                40,
                &[],
                |level| code & (1 << (39 - level)) != 0,
            );
            let b = rank_nodes(
                nodes,
                &[],
                Standard::TABLES.root,
                CODEC.len(),
                40,
                &[],
                |level| code & (1 << (39 - level)) != 0,
            );
            assert_eq!(a, b);
        }

        for (trial, generic) in [false, true, true, false, true, false, false, true]
            .into_iter()
            .enumerate()
        {
            let selected = black_box(if generic { levels.as_slice() } else { &[] });
            let start = Instant::now();
            let mut checksum = 0u64;
            for _ in 0..4096 {
                for &code in &codes {
                    let code = black_box(code);
                    let rank = rank_nodes(
                        black_box(nodes),
                        selected,
                        black_box(Standard::TABLES.root),
                        black_box(CODEC.len()),
                        40,
                        &[],
                        |level| code & (1 << (39 - level)) != 0,
                    )
                    .expect("valid fixture in profile_parity_traversal");
                    checksum = checksum.wrapping_add(black_box(rank));
                }
            }
            println!(
                "{{\"trial\":{trial},\"generic\":{generic},\"ns_per_call\":{},\"checksum\":{checksum}}}",
                start.elapsed().as_secs_f64() * 1e9 / (4096.0 * 256.0)
            );
        }

        Ok(())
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
            let mut shape =
                TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::new();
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
                    let target = TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs(cols);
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
}
