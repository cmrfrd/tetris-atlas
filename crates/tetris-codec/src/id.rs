//! Compile-time integer storage and configuration-specific board IDs.
//!
//! The width predicate and bridge types must be public because they occur in the
//! public `IdConfig::Id` definition. This module stays private; callers use `BoardId`.

use crate::{BoardCodec, CompiledConfig, Error, GameDimensions};
use std::{fmt, hash::Hash, marker::PhantomData};
use tetris_game::TetrisGameConfig;
use tetris_macros::inline_conditioned;

/// Returns the smallest integer width in bytes that fits every ID in `0..board_count`.
///
/// Supported widths are 1, 2, 4, and 8 bytes. Selection uses the largest ID,
/// `board_count - 1`, so a count of 256 still fits in one byte.
///
/// # Panics
///
/// Panics if `board_count` is zero: every codec must contain the empty board.
pub const fn id_bytes(board_count: u64) -> usize {
    assert!(board_count > 0, "a codec must contain the empty board");

    let max_id = board_count - 1;
    if max_id <= u8::MAX as u64 {
        1
    } else if max_id <= u16::MAX as u64 {
        2
    } else if max_id <= u32::MAX as u64 {
        4
    } else {
        8
    }
}

/// Type-level bridge from a const-evaluated byte width to an integer type.
///
/// [`IdStorage`] maps widths 1, 2, 4, and 8 to their unsigned integers. This bridge
/// must be public because it occurs in [`IdConfig`]'s associated type definition;
/// the containing module remains private. Callers use [`BoardId`] instead.
pub struct IdWidth<const BYTES: usize>;

/// Maps the four supported [`IdWidth`] values to `u8`, `u16`, `u32`, or `u64`.
///
/// This public bridge is required by [`IdConfig`]'s associated type definition.
/// Const evaluation selects the width; these implementations supply the Rust type.
pub trait IdStorage {
    /// Unsigned integer with exactly the selected number of bytes.
    type Id: Copy + fmt::Debug + Eq + Ord + Hash + TryFrom<u64> + Into<u64>;
}

// Rust macros cannot evaluate BOARD_COUNT. Const evaluation chooses the width;
// this macro supplies the four type mappings, entirely within this crate.
macro_rules! integer_storage {
    ($($bytes:literal => $integer:ty),+ $(,)?) => {
        $(impl IdStorage for IdWidth<$bytes> {
            type Id = $integer;
        })+
    };
}

integer_storage!(1 => u8, 2 => u16, 4 => u32, 8 => u64);

/// Dimensions with automatically selected `u8`, `u16`, `u32`, or `u64` ID storage.
/// Implemented automatically from [`CompiledConfig::BOARD_COUNT`]. The const count
/// selects a byte width, and the crate's type-level mapping selects the integer.
/// Callers do not implement this trait or configure a storage width themselves.
pub trait IdConfig: CompiledConfig {
    /// Smallest supported unsigned integer that fits every admitted board ID.
    type Id: Copy + fmt::Debug + Eq + Ord + Hash + TryFrom<u64> + Into<u64>;
}

impl<T: CompiledConfig> IdConfig for T
where
    IdWidth<{ id_bytes(T::BOARD_COUNT) }>: IdStorage,
{
    type Id = <IdWidth<{ id_bytes(T::BOARD_COUNT) }> as IdStorage>::Id;
}

/// A range-checked board ID belonging to one codec configuration.
///
/// The backing integer is selected at compile time. This transparent wrapper has
/// the same size and alignment as that integer. Fields are private so safe callers
/// create IDs through encoding or checked conversion from `u64`.
///
/// Changing the hole limit produces a different type, even with the same backing width:
///
/// ```compile_fail
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// fn change_holes(id: BoardId<StandardTetris, 2, 1>) -> BoardId<StandardTetris, 2, 2> {
///     id
/// }
/// ```
///
/// Changing the height cap also produces a different type:
///
/// ```compile_fail
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// fn change_height(id: BoardId<StandardTetris, 2, 1>) -> BoardId<StandardTetris, 3, 1> {
///     id
/// }
/// ```
///
/// Game configurations remain distinct even when their dimensions match:
///
/// ```compile_fail
/// use tetris_codec::BoardId;
/// use tetris_game::{StandardTetris, TetrisGameConfig, TetrisPieceBagState};
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
/// struct OtherTetris;
/// impl TetrisGameConfig for OtherTetris {
///     const COLS: usize = 10;
///     const ROWS: usize = 20;
///     const PIECE_SET: TetrisPieceBagState = TetrisPieceBagState::full();
/// }
/// fn change_game(id: BoardId<StandardTetris, 2, 0>) -> BoardId<OtherTetris, 2, 0> {
///     id
/// }
/// ```
///
/// Callers cannot construct an ID by writing its fields:
///
/// ```compile_fail
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// let _ = BoardId::<StandardTetris, 2, 0> {
///     value: 0u16,
///     config: std::marker::PhantomData,
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct BoardId<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
where
    GameDimensions<C, ROWS, MAX_HOLES>: IdConfig,
{
    value: <GameDimensions<C, ROWS, MAX_HOLES> as IdConfig>::Id,
    config: PhantomData<fn() -> C>,
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> BoardId<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: IdConfig,
{
    /// Returns the selected backing integer without the configuration type.
    #[inline_conditioned]
    pub fn get(self) -> <GameDimensions<C, ROWS, MAX_HOLES> as IdConfig>::Id {
        self.value
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> TryFrom<u64>
    for BoardId<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: IdConfig,
{
    type Error = Error;

    /// Checks the game configuration and rejects values outside `0..BOARD_COUNT`.
    #[inline_conditioned]
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        BoardCodec::<C, ROWS, MAX_HOLES>::try_new()?;

        // Fitting the integer width alone does not establish a valid dense rank.
        if value >= <GameDimensions<C, ROWS, MAX_HOLES> as CompiledConfig>::BOARD_COUNT {
            return Err(Error::InvalidId);
        }

        let value = <GameDimensions<C, ROWS, MAX_HOLES> as IdConfig>::Id::try_from(value)
            .map_err(|_| Error::InvalidId)?;
        Ok(Self {
            value,
            config: PhantomData,
        })
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
    From<BoardId<C, ROWS, MAX_HOLES>> for u64
where
    GameDimensions<C, ROWS, MAX_HOLES>: IdConfig,
{
    /// Returns the raw numeric ID without its configuration type.
    #[inline_conditioned]
    fn from(id: BoardId<C, ROWS, MAX_HOLES>) -> Self {
        id.value.into()
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> fmt::Display
    for BoardId<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: IdConfig,
{
    /// Formats the numeric ID using decimal notation.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&u64::from(*self), formatter)
    }
}

/// Names a codec's configuration-specific ID type.
///
/// ```
/// use tetris_codec::board_id_type;
/// use tetris_game::StandardTetris;
/// let id: board_id_type!(StandardTetris, 2, 0) = 0u64.try_into()?;
/// let raw: u16 = id.get();
/// assert_eq!(raw, 0);
/// assert_eq!(std::mem::size_of_val(&id), 2);
/// # Ok::<(), tetris_codec::Error>(())
/// ```
///
/// ID types also reject one-row configurations at compile time:
///
/// ```compile_fail
/// use tetris_codec::board_id_type;
/// use tetris_game::StandardTetris;
/// let _: Option<board_id_type!(StandardTetris, 1, 0)> = None;
/// ```
///
/// The default decoder requires a configuration-specific ID; use `board_from_u64` for an
/// external `u64` value, which is range-checked before decoding.
///
/// ```compile_fail
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let codec = BoardCodec::<StandardTetris, 2, 0>::new();
/// let external_id: u64 = 0;
/// codec.board_from_id(external_id).expect("valid fixture in id_bytes");
/// ```
#[macro_export]
macro_rules! board_id_type {
    ($game:ty, $rows:expr, $max_holes:expr $(,)?) => {
        $crate::BoardId<$game, { $rows }, { $max_holes }>
    };
}

#[cfg(test)]
mod tests {
    use super::{BoardId, id_bytes};
    use crate::{BoardCodec, Error, GameDimensions, IdConfig, board::tests::Game};
    use tetris_game::{StandardTetris, TetrisGameConfig};

    #[test]
    fn integer_selection_handles_exact_capacity_boundaries() {
        for (count, bytes) in [
            (1, 1),
            (u8::MAX as u64, 1),
            (u8::MAX as u64 + 1, 1),
            (u8::MAX as u64 + 2, 2),
            (u16::MAX as u64, 2),
            (u16::MAX as u64 + 1, 2),
            (u16::MAX as u64 + 2, 4),
            (u32::MAX as u64, 4),
            (u32::MAX as u64 + 1, 4),
            (u32::MAX as u64 + 2, 8),
            (u64::MAX, 8),
        ] {
            assert_eq!(id_bytes(count), bytes);
        }
    }

    /// Checks transparent layout and exact integer extraction for every backing width.
    #[test]
    fn ids_retain_the_selected_integer_layout() {
        fn check<C: TetrisGameConfig, const R: usize, const H: usize>()
        where
            GameDimensions<C, R, H>: IdConfig,
        {
            assert_eq!(
                std::mem::size_of::<BoardId<C, R, H>>(),
                std::mem::size_of::<<GameDimensions<C, R, H> as IdConfig>::Id>(),
            );
            assert_eq!(
                std::mem::align_of::<BoardId<C, R, H>>(),
                std::mem::align_of::<<GameDimensions<C, R, H> as IdConfig>::Id>(),
            );
        }

        check::<Game<1, 2>, 2, 0>();
        check::<Game<6, 12>, 3, 2>();
        check::<StandardTetris, 4, 2>();
        check::<StandardTetris, 20, 0>();

        let byte = BoardId::<Game<1, 2>, 2, 0>::try_from(0).expect("empty board ID fits");
        let small = BoardId::<Game<6, 12>, 3, 2>::try_from(159).expect("small ID fits");
        let medium: board_id_type!(StandardTetris, 4, 2) =
            2559u64.try_into().expect("medium ID fits");
        let large = BoardId::<StandardTetris, 20, 0>::try_from(3_219_940_489_100)
            .expect("last tall-board ID fits");
        let _: u8 = byte.get();
        let _: u16 = small.get();
        let _: u32 = medium.get();
        let _: u64 = large.get();

        assert_eq!(std::mem::size_of_val(&[byte; 3]), 3);
        assert_eq!(std::mem::size_of_val(&[small; 3]), 6);
        assert_eq!(std::mem::size_of_val(&[medium; 3]), 12);
        assert_eq!(std::mem::size_of_val(&[large; 3]), 24);
        assert_eq!(u64::from(small), 159);
        assert_eq!(medium.get(), 2559);
        assert_eq!(large.get(), 3_219_940_489_100);
    }

    /// Rejects values beyond the dense range, including values fitting the backing integer.
    #[test]
    fn raw_ids_check_dense_range_before_integer_narrowing() {
        fn check<C: TetrisGameConfig, const R: usize, const H: usize>()
        where
            GameDimensions<C, R, H>: IdConfig,
        {
            let count = BoardCodec::<C, R, H>::BOARD_COUNT;
            for raw in [0, count / 2, count - 1] {
                let id = BoardId::<C, R, H>::try_from(raw).expect("rank is inside the dense range");
                assert_eq!(u64::from(id), raw);
                let stored: u64 = id.get().into();
                assert_eq!(stored, raw);
            }

            assert_eq!(BoardId::<C, R, H>::try_from(count), Err(Error::InvalidId));
            assert_eq!(
                BoardId::<C, R, H>::try_from(u64::MAX),
                Err(Error::InvalidId)
            );
        }

        check::<Game<1, 2>, 2, 0>();
        check::<Game<6, 12>, 3, 2>();
        check::<StandardTetris, 4, 2>();
        check::<StandardTetris, 20, 0>();
    }

    /// Keeps checked construction unavailable when the native game cannot fit the codec.
    #[test]
    fn invalid_game_configuration_cannot_create_an_id() {
        type Invalid = BoardId<Game<10, 2>, 4, 2>;
        let _: Option<Invalid> = None;
        assert_eq!(Invalid::try_from(0), Err(Error::InvalidConfiguration));
        assert_eq!(
            BoardId::<Game<1, 31>, 2, 0>::try_from(0),
            Err(Error::InvalidConfiguration),
        );
    }

    /// Preserves ordinary value traits without exposing mutation of the numeric ID.
    #[test]
    fn copied_ids_preserve_order_hashing_and_display() {
        type Id = BoardId<StandardTetris, 2, 0>;
        let zero = Id::try_from(0).expect("empty ID fits");
        let one = Id::try_from(1).expect("second ID fits");
        let two = Id::try_from(2).expect("third ID fits");
        let mut ordered = [two, zero, one];
        ordered.sort_unstable();
        assert_eq!(ordered, [zero, one, two]);
        assert_eq!(two.to_string(), "2");

        let mut values = std::collections::HashMap::new();
        values.insert(one, "original");
        values.insert(Id::try_from(1).expect("same ID fits"), "replacement");
        assert_eq!(values.len(), 1);
        assert_eq!(values.get(&one), Some(&"replacement"));

        let codec = BoardCodec::<StandardTetris, 4, 2>::new();
        let id = codec.id_rows(&[3, 3, 0, 0]).expect("floor O encodes");
        assert_eq!(codec.rows_from_id(id), Ok([3, 3, 0, 0]));
        assert_eq!(BoardId::try_from(u64::from(id)), Ok(id));
    }
}
