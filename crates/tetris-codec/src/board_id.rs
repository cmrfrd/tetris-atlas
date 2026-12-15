//! Board IDs that carry their codec configuration in their type.

use crate::codec::BoardCodec;
use crate::error::Error;
use std::{fmt, hash::Hash, marker::PhantomData};
use tetris_game::TetrisGameConfig;
use tetris_macros::inline_conditioned;

/// The ID of one admitted board under one codec configuration.
///
/// An ID is always below the configuration's board count. It wraps a `u64` and has
/// that integer's size and alignment. Encoding returns IDs; [`TryFrom<u64>`] checks a
/// plain integer, and `u64::from` gives the plain integer back.
///
/// ```
/// use tetris_codec::board_id::BoardId;
/// use tetris_game::StandardTetris;
/// let id: BoardId<StandardTetris, 2, 0> = 0u64.try_into()?;
/// assert_eq!(u64::from(id), 0);
/// # Ok::<(), tetris_codec::error::Error>(())
/// ```
///
/// The configuration is part of the type, so an ID cannot be used with another codec.
/// A different hole cap is a different type:
///
/// ```compile_fail
/// use tetris_codec::board_id::BoardId;
/// use tetris_game::StandardTetris;
/// fn change_holes(id: BoardId<StandardTetris, 2, 1>) -> BoardId<StandardTetris, 2, 2> {
///     id
/// }
/// ```
///
/// So is a different height cap:
///
/// ```compile_fail
/// use tetris_codec::board_id::BoardId;
/// use tetris_game::StandardTetris;
/// fn change_height(id: BoardId<StandardTetris, 4, 1>) -> BoardId<StandardTetris, 5, 1> {
///     id
/// }
/// ```
///
/// And a different game, even with the same dimensions:
///
/// ```compile_fail
/// use tetris_codec::board_id::BoardId;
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
/// use tetris_codec::board_id::BoardId;
/// use tetris_game::StandardTetris;
/// let _ = BoardId::<StandardTetris, 2, 0> {
///     value: 0u64,
///     game: std::marker::PhantomData,
/// };
/// ```
///
/// An ID can only be made for a supported configuration:
///
/// ```compile_fail,E0080
/// use tetris_codec::board_id::BoardId;
/// use tetris_game::StandardTetris;
/// let _ = BoardId::<StandardTetris, 3, 2>::try_from(0);
/// ```
///
/// Decoding takes an ID, not a plain integer:
///
/// ```compile_fail
/// use tetris_codec::codec::BoardCodec;
/// use tetris_game::StandardTetris;
/// let codec = BoardCodec::<StandardTetris, 2, 0>::new();
/// let plain: u64 = 0;
/// codec.decode(plain);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct BoardId<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> {
    value: u64,
    game: PhantomData<fn() -> C>,
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> BoardId<C, ROWS, MAX_HOLES> {
    /// Wraps a rank that the configuration's table produced, which is always below the
    /// board count.
    #[inline_conditioned]
    pub(crate) fn from_rank(rank: u64) -> Self {
        debug_assert!(rank < BoardCodec::<C, ROWS, MAX_HOLES>::BOARD_COUNT);
        Self {
            value: rank,
            game: PhantomData,
        }
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> TryFrom<u64>
    for BoardId<C, ROWS, MAX_HOLES>
{
    type Error = Error;

    /// Accepts integers below the board count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidId`] for any other integer.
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
{
    /// Returns the ID as a plain integer, without its configuration.
    #[inline_conditioned]
    fn from(id: BoardId<C, ROWS, MAX_HOLES>) -> Self {
        id.value
    }
}

impl<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> fmt::Display
    for BoardId<C, ROWS, MAX_HOLES>
{
    /// Formats the ID as a decimal number.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&u64::from(*self), formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::BoardId;
    use crate::codec::{BoardCodec, tests::Game};
    use crate::error::Error;
    use tetris_game::{StandardTetris, TetrisGameConfig};

    /// An ID is a `u64` in memory, whatever its configuration.
    #[test]
    fn ids_have_the_layout_of_a_u64() {
        fn check<C: TetrisGameConfig, const R: usize, const H: usize>() {
            assert_eq!(size_of::<BoardId<C, R, H>>(), size_of::<u64>());
            assert_eq!(align_of::<BoardId<C, R, H>>(), align_of::<u64>());
        }

        check::<Game<1, 2>, 2, 0>();
        check::<StandardTetris, 4, 2>();
        check::<StandardTetris, 20, 0>();
    }

    /// Accepts exactly the integers below the board count.
    #[test]
    fn plain_integers_are_checked_against_the_board_count() {
        fn check<C: TetrisGameConfig, const R: usize, const H: usize>() {
            let count = BoardCodec::<C, R, H>::BOARD_COUNT;
            for raw in [0, count / 2, count - 1] {
                let id = BoardId::<C, R, H>::try_from(raw).expect("rank is inside the dense range");
                assert_eq!(u64::from(id), raw);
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
