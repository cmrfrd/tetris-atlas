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
use crate::private;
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
pub trait SupportedConfiguration: private::Sealed {
    /// Number of admitted boards, including the empty board.
    const BOARD_COUNT: u64;

    /// Smallest of `u8`, `u16`, `u32` and `u64` that holds every ID below the board count.
    type Id: Copy + fmt::Debug + Eq + Ord + Hash + TryFrom<u64, Error: fmt::Debug> + Into<u64>;

    /// The decision graph [`BoardCodec`](crate::BoardCodec) walks to encode and decode.
    const TABLE: &'static DecisionTable;
}

impl<const C: usize, const R: usize, const H: usize> private::Sealed for Dimensions<C, R, H> {}

impl<const C: usize, const R: usize, const H: usize> SupportedConfiguration for Dimensions<C, R, H>
where
    IdWidth<{ id_bytes(board_count(C, R, H)) }>: IdStorage,
{
    const BOARD_COUNT: u64 = board_count(C, R, H);
    const TABLE: &'static DecisionTable = table(C, R, H);
    type Id = <IdWidth<{ id_bytes(board_count(C, R, H)) }> as IdStorage>::Id;
}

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
/// [`IdStorage`] maps widths 1, 2, 4, and 8 to their unsigned integers.
/// Callers use [`BoardId`] instead.
pub struct IdWidth<const BYTES: usize>;

/// Maps the four supported [`IdWidth`] values to `u8`, `u16`, `u32`, or `u64`.
///
/// Const evaluation selects the width; these implementations supply the Rust type.
pub trait IdStorage {
    /// Unsigned integer with exactly the selected number of bytes.
    type Id: Copy + fmt::Debug + Eq + Ord + Hash + TryFrom<u64, Error: fmt::Debug> + Into<u64>;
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
