#![allow(
    clippy::panic,
    reason = "Panicking error handling is accepted in the TensorBoard logging crate."
)]

pub mod tensorboard;
#[allow(
    clippy::all,
    reason = "Generated protobuf bindings retain generator formatting."
)]
#[allow(
    rustdoc::broken_intra_doc_links,
    rustdoc::invalid_html_tags,
    reason = "Generated protobuf comments retain upstream links and angle-bracket notation."
)]
pub mod tensorboard_generated {
    include!(concat!(env!("OUT_DIR"), "/tensorboard_generated/mod.rs"));
}

pub use tensorboard::*;
