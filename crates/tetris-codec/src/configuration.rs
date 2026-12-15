//! Type-level codec configurations and the trait that marks the supported ones.
//!
//! ```text
//!     BoardCodec<C, ROWS, MAX_HOLES>
//!                 |  width = C::COLS
//!                 v
//!     Dimensions<COLS, ROWS, MAX_HOLES>: SupportedConfiguration
//!                 |
//!                 +-- TABLE        embedded_tables::table(COLS, ROWS, MAX_HOLES)
//!                 |                a compile error if the configuration is not listed
//!                 +-- BOARD_COUNT  the table's board count
//!                 +-- Id           IdWidth<{ id_bytes(BOARD_COUNT) }>
//!                                  1 -> u8,  2 -> u16,  4 -> u32,  8 -> u64
//! ```

use crate::decision_table::DecisionTable;
use crate::embedded_tables::{board_count, table};
use id_integer::{IdStorage, IdWidth, id_bytes};
use std::{fmt, hash::Hash};
use tetris_game::TetrisGameConfig;

/// Type-level codec configuration: board width, height cap and hole cap.
pub struct Dimensions<const COLS: usize, const ROWS: usize, const MAX_HOLES: usize>;

/// The codec configuration of a game: its width with a height cap and a hole cap.
pub type GameDimensions<C: TetrisGameConfig, const ROWS: usize, const MAX_HOLES: usize> =
    Dimensions<{ C::COLS }, ROWS, MAX_HOLES>;

/// A supported configuration: its board count, ID integer and embedded table.
///
/// Holds only for the configurations listed in `generator/codec_configuration.rs`.
/// Requiring it of any other [`Dimensions`] stops compilation with a message that
/// names that file. Generic code states the bound as
/// `GameDimensions<C, ROWS, MAX_HOLES>: SupportedConfiguration`.
pub trait SupportedConfiguration {
    /// Number of admitted boards, including the empty board.
    const BOARD_COUNT: u64;

    /// Smallest of `u8`, `u16`, `u32` and `u64` that holds every ID below the board count.
    type Id: Copy + fmt::Debug + Eq + Ord + Hash + TryFrom<u64, Error: fmt::Debug> + Into<u64>;

    /// The decision graph [`BoardCodec`](crate::codec::BoardCodec) walks to encode and decode.
    const TABLE: &'static DecisionTable;
}

impl<const C: usize, const R: usize, const H: usize> SupportedConfiguration for Dimensions<C, R, H>
where
    IdWidth<{ id_bytes(board_count(C, R, H)) }>: IdStorage,
{
    const BOARD_COUNT: u64 = board_count(C, R, H);
    const TABLE: &'static DecisionTable = table(C, R, H);
    type Id = <IdWidth<{ id_bytes(board_count(C, R, H)) }> as IdStorage>::Id;
}

/// Chooses the integer a [`BoardId`](crate::board_id::BoardId) stores.
///
/// The implementation of [`SupportedConfiguration`] names these items in its bounds, so
/// they are `pub`. The module is private to the crate: callers only see `BoardId`.
pub(crate) mod id_integer {
    use std::{fmt, hash::Hash};

    /// Returns the size in bytes of the smallest unsigned integer that holds every ID in
    /// `0..board_count`.
    ///
    /// The choice depends on the bits the largest ID needs, so a count of 256 still fits `u8`.
    ///
    /// # Panics
    ///
    /// Panics if `board_count` is zero: every codec must contain the empty board.
    pub const fn id_bytes(board_count: u64) -> usize {
        assert!(board_count > 0, "a codec must contain the empty board");

        let largest_id = board_count - 1;
        let id_bits = u64::BITS - largest_id.leading_zeros();
        match id_bits {
            bits if bits <= u8::BITS => size_of::<u8>(),
            bits if bits <= u16::BITS => size_of::<u16>(),
            bits if bits <= u32::BITS => size_of::<u32>(),
            _ => size_of::<u64>(),
        }
    }

    /// Type-level bridge from a const-evaluated integer size to the integer type.
    ///
    /// [`IdStorage`] maps each size [`id_bytes`] returns to the unsigned integer of that size.
    /// Callers use [`BoardId`](crate::board_id::BoardId) instead.
    pub struct IdWidth<const BYTES: usize>;

    /// Names the unsigned integer whose size is the [`IdWidth`]'s `BYTES`.
    ///
    /// Const evaluation selects the size; these implementations supply the Rust type.
    pub trait IdStorage {
        /// Unsigned integer with exactly the selected number of bytes.
        type Id: Copy + fmt::Debug + Eq + Ord + Hash + TryFrom<u64, Error: fmt::Debug> + Into<u64>;
    }

    // One implementation per ID integer, keyed by that integer's own size.
    macro_rules! integer_storage {
        ($($integer:ty),+ $(,)?) => {
            $(impl IdStorage for IdWidth<{ size_of::<$integer>() }> {
                type Id = $integer;
            })+
        };
    }

    integer_storage!(u8, u16, u32, u64);
}
