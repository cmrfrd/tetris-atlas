//! Board IDs that carry their codec configuration in their type.

use crate::{BoardCodec, Error, GameDimensions, SupportedConfiguration};
use std::{fmt, hash::Hash, marker::PhantomData};
use tetris_game::TetrisGameConfig;
use tetris_macros::inline_conditioned;

/// The ID of one admitted board under one codec configuration.
///
/// An ID is always below the configuration's board count. It wraps the smallest of
/// `u8`, `u16`, `u32` and `u64` that holds every ID, and has that integer's size and
/// alignment. Encoding returns IDs; [`TryFrom<u64>`] checks a plain integer.
///
/// ```
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// let id: BoardId<StandardTetris, 2, 0> = 0u64.try_into()?;
/// let raw: u16 = id.get();
/// assert_eq!(raw, 0);
/// assert_eq!(std::mem::size_of_val(&id), 2);
/// assert_eq!(u64::from(id), 0);
/// # Ok::<(), tetris_codec::Error>(())
/// ```
///
/// The configuration is part of the type, so an ID cannot be used with another codec.
/// A different hole cap is a different type, even when the backing integer matches:
///
/// ```compile_fail
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// fn change_holes(id: BoardId<StandardTetris, 2, 1>) -> BoardId<StandardTetris, 2, 2> {
///     id
/// }
/// ```
///
/// So is a different height cap:
///
/// ```compile_fail
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// fn change_height(id: BoardId<StandardTetris, 4, 1>) -> BoardId<StandardTetris, 5, 1> {
///     id
/// }
/// ```
///
/// And a different game, even with the same dimensions:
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
/// An ID cannot be built from its fields:
///
/// ```compile_fail
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// let _ = BoardId::<StandardTetris, 2, 0> {
///     value: 0u16,
///     game: std::marker::PhantomData,
/// };
/// ```
///
/// ID types exist only for supported configurations:
///
/// ```compile_fail,E0277
/// use tetris_codec::BoardId;
/// use tetris_game::StandardTetris;
/// let _: Option<BoardId<StandardTetris, 3, 2>> = None;
/// ```
///
/// Decoding takes an ID, not a plain integer:
///
/// ```compile_fail
/// use tetris_codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let codec = BoardCodec::<StandardTetris, 2, 0>::new();
/// let plain: u64 = 0;
/// codec.decode(plain);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct BoardId<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    value: <GameDimensions<C, ROWS, MAX_HOLES> as SupportedConfiguration>::Id,
    game: PhantomData<fn() -> C>,
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> BoardId<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    /// Wraps a rank that the configuration's table produced.
    ///
    /// # Panics
    ///
    /// Panics if `rank` is not below the board count, which a table never produces.
    #[inline_conditioned]
    pub(crate) fn from_rank(rank: u64) -> Self {
        debug_assert!(rank < BoardCodec::<C, ROWS, MAX_HOLES>::BOARD_COUNT);
        let Ok(value) = rank.try_into() else {
            unreachable_rank()
        };
        Self {
            value,
            game: PhantomData,
        }
    }

    /// Returns the ID as its backing integer.
    #[inline_conditioned]
    pub fn get(self) -> <GameDimensions<C, ROWS, MAX_HOLES> as SupportedConfiguration>::Id {
        self.value
    }
}

/// Reports a rank outside the ID integer, kept out of line from the encoding path.
#[cold]
#[inline(never)]
#[allow(clippy::panic, reason = "a table that returns such a rank is corrupt")]
fn unreachable_rank() -> ! {
    panic!("a decision table returned a rank outside its ID range")
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> TryFrom<u64>
    for BoardId<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    type Error = Error;

    /// Accepts integers below the board count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidId`] for any other integer, including one that fits the
    /// backing integer.
    #[inline_conditioned]
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        let () = BoardCodec::<C, ROWS, MAX_HOLES>::GAME_FITS;

        if value >= BoardCodec::<C, ROWS, MAX_HOLES>::BOARD_COUNT {
            return Err(Error::InvalidId);
        }
        Ok(Self::from_rank(value))
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize>
    From<BoardId<C, ROWS, MAX_HOLES>> for u64
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    /// Returns the ID as a plain integer, without its configuration.
    #[inline_conditioned]
    fn from(id: BoardId<C, ROWS, MAX_HOLES>) -> Self {
        id.value.into()
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> fmt::Display
    for BoardId<C, ROWS, MAX_HOLES>
where
    GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration,
{
    /// Formats the ID as a decimal number.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&u64::from(*self), formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::BoardId;
    use crate::configuration::id_bytes;
    use crate::{BoardCodec, Error, GameDimensions, SupportedConfiguration, codec::tests::Game};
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
            GameDimensions<C, R, H>: SupportedConfiguration,
        {
            assert_eq!(
                std::mem::size_of::<BoardId<C, R, H>>(),
                std::mem::size_of::<<GameDimensions<C, R, H> as SupportedConfiguration>::Id>(),
            );
            assert_eq!(
                std::mem::align_of::<BoardId<C, R, H>>(),
                std::mem::align_of::<<GameDimensions<C, R, H> as SupportedConfiguration>::Id>(),
            );
        }

        check::<Game<1, 2>, 2, 0>();
        check::<Game<6, 12>, 3, 2>();
        check::<StandardTetris, 4, 2>();
        check::<StandardTetris, 20, 0>();

        let byte = BoardId::<Game<1, 2>, 2, 0>::try_from(0).expect("empty board ID fits");
        let small = BoardId::<Game<6, 12>, 3, 2>::try_from(159).expect("small ID fits");
        let medium: BoardId<StandardTetris, 4, 2> = 2559u64.try_into().expect("medium ID fits");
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
            GameDimensions<C, R, H>: SupportedConfiguration,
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
        let id = codec.encode_rows(&[3, 3, 0, 0]).expect("floor O encodes");
        assert_eq!(codec.decode_rows(id), [3, 3, 0, 0]);
        assert_eq!(BoardId::try_from(u64::from(id)), Ok(id));
    }
}
