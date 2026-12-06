#![feature(generic_const_exprs)]
#![doc(test(attr(feature(generic_const_exprs), allow(incomplete_features))))]
//! Reversible, dense integer IDs for bounded families of canonical engine boards.
//!
//! [`BoardCodec<C, ROWS, MAX_HOLES>`] uses `C::COLS` and accepts native
//! [`tetris_game::TetrisBoard`] values. Counts are available as compile-time constants.
//! Each supported configuration has a decision graph that the build script generates and
//! the library embeds; `generator/codec_configuration.rs` lists them. A codec for any other
//! configuration does not compile. Runtime lookup does not allocate.
//! Counts describe admissible patterns, not proven reachable or winning states.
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

mod board_id;
mod codec;
mod configuration;
mod decision_table;
mod embedded_tables;
mod error;
mod limits;
pub mod table_format;

// The build script generates each supported configuration's table with this module.
// Unit tests compile it too, to audit the embedded tables against freshly built graphs.
#[cfg(test)]
#[path = "../generator/mod.rs"]
mod generator;

pub use board_id::BoardId;
pub use codec::BoardCodec;
pub use configuration::{CompiledConfig, Dimensions, GameDimensions};
pub use decision_table::DecisionTable;
pub use error::Error;

mod private {
    /// Restricts compiled carriers to the implementations supplied by this crate.
    pub trait Sealed {}
}
