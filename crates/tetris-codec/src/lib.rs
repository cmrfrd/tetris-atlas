#![feature(generic_const_exprs)]
#![allow(
    long_running_const_eval,
    reason = "Unregistered configurations use a const fallback that can exceed the progress threshold."
)]
#![doc(test(attr(
    feature(generic_const_exprs),
    allow(incomplete_features, long_running_const_eval)
)))]
//! Reversible, dense integer IDs for bounded families of canonical engine boards.
//!
//! [`BoardCodec<C, ROWS, MAX_HOLES>`] uses `C::COLS` and accepts native
//! [`tetris_game::TetrisBoard`] values. Counts are available as compile-time constants.
//! Every configuration uses a compiled decision graph with shared admission rules.
//! Runtime construction and lookup do not allocate.
//! Height caps must be at least two. Counts describe admissible patterns, not
//! proven reachable or winning states.
//!
//! ```
//! use tetris_codec::BoardCodec;
//! use tetris_game::{StandardTetris, TetrisBoard, TetrisGameConfig};
//! type Codec = BoardCodec<StandardTetris, 2, 0>;
//! const CODEC: Codec = Codec::new();
//! const COUNT: u64 = Codec::BOARD_COUNT;
//! const BYTES: u128 = Codec::required_bytes(64);
//! assert!(COUNT > 0);
//! assert_eq!(BYTES, u128::from(COUNT) * 8);
//! let board = TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs([3, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
//! let id = CODEC.id(&board)?;
//! assert_eq!(CODEC.board_from_id(id)?, board);
//! # Ok::<(), tetris_codec::Error>(())
//! ```

pub mod binary_table;
pub mod board;

#[cfg(test)]
#[path = "../codegen/cache.rs"]
mod cache;

#[cfg(test)]
#[path = "../codegen/codec_configuration.rs"]
mod codec_configuration;

mod construction;
mod decision;
mod id;
mod packing;

pub use board::{BoardCodec, CompiledConfig, Dimensions, Error, GameDimensions, Tables};
pub use id::{BoardId, IdConfig};

mod private {
    /// Restricts compiled carriers to the implementations supplied by this crate.
    pub trait Sealed {}
}
