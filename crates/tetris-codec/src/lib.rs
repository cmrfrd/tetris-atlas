#![feature(generic_const_exprs)]
#![doc(test(attr(feature(generic_const_exprs), allow(incomplete_features))))]
//! Reversible, dense integer IDs for bounded families of canonical engine boards.
//!
//! [`codec::BoardCodec<C, ROWS, MAX_HOLES>`] converts [`tetris_game::TetrisBoard`] values
//! to [`board_id::BoardId`]s and back. Counts are available as compile-time constants.
//! Each supported configuration has a decision graph that the build script generates and
//! the library embeds; `generator/codec_configuration.rs` lists them. A codec for any other
//! configuration does not compile. Runtime lookup does not allocate.
//! Counts describe admissible patterns, not proven reachable or winning states.
//!
//! ```
//! use tetris_codec::codec::BoardCodec;
//! use tetris_game::{StandardTetris, TetrisBoard, TetrisGameConfig};
//! type Codec = BoardCodec<StandardTetris, 2, 0>;
//! const CODEC: Codec = Codec::new();
//! const COUNT: u64 = Codec::BOARD_COUNT;
//! assert_eq!(COUNT, 25_635);
//! let board = TetrisBoard::<{ StandardTetris::COLS }, { StandardTetris::ROWS }>::from_limbs([3, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
//! let id = CODEC.encode(&board)?;
//! assert_eq!(CODEC.decode(id), board);
//! # Ok::<(), tetris_codec::error::Error>(())
//! ```

pub mod board_id;
pub mod codec;
pub mod configuration;
pub mod error;

mod decision_table;
mod embedded_tables;
mod table_format;

// The build script generates each supported configuration's table with this module.
// Unit tests compile it too, to audit the embedded tables against freshly built graphs.
#[cfg(test)]
#[path = "../generator/mod.rs"]
mod generator;
