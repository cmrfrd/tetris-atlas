//! The stored form of a configuration's decision table: its records and their file layout.
//!
//! A table stores one decision graph. Node 0 rejects and node 1 accepts. Every other
//! node decides one board cell and refers to earlier nodes, and every accepting path
//! decides every cell in order. A node's zero-branch count is the number of admitted
//! boards that leave its cell empty.
//!
//! The build script writes one file per configuration (`generator/counted_graph.rs`),
//! and the library embeds it with [`records`]. A file holds only records. Everything
//! else about a table (its root, board count, record type and record counts) is written
//! into the generated catalogue as literals, so the file needs no header.
//!
//! ```text
//!     OUT_DIR/tables/<columns>-<height cap>-<hole cap>.bin
//!
//!     +---------------------------------------------+  offset 0
//!     | N nodes, all NarrowNode or all WideNode     |
//!     |                                             |
//!     |   NarrowNode (8 bytes)    WideNode (16)     |
//!     |   zero_count  u32         zero_count  u64   |
//!     |   zero        u16         zero        u32   |
//!     |   one         u16         one         u32   |
//!     +---------------------------------------------+  offset N * node size
//!     | PrefixJumps, if the board has at least      |
//!     | PREFIX_CELLS cells (3072 bytes)             |
//!     |   ranks  [u64; 256]                         |
//!     |   nodes  [u32; 256]                         |
//!     +---------------------------------------------+  end of file
//!
//!     Integers are little-endian, the native order of every supported target.
//! ```

use bytemuck::{Pod, Zeroable};

#[cfg(target_endian = "big")]
compile_error!("tetris-codec embeds little-endian tables and does not support big-endian targets");

/// Index of the node that rejects a board.
pub(crate) const REJECT: u32 = 0;
/// Index of the node that accepts a board.
pub(crate) const ACCEPT: u32 = 1;

/// Number of leading cells the prefix jumps cover.
pub(crate) const PREFIX_CELLS: usize = 8;
/// Number of prefix jumps: one per pattern of the leading cells.
pub(crate) const PREFIX_ENTRIES: usize = 1 << PREFIX_CELLS;

/// Stored node with `u16` children and a `u32` count.
///
/// The count comes first and the record is aligned to its eight bytes, so one load
/// fetches the whole node.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(8))]
pub(crate) struct NarrowNode {
    pub zero_count: u32,
    pub zero: u16,
    pub one: u16,
}

/// Stored node with `u32` children and a `u64` count.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct WideNode {
    pub zero_count: u64,
    pub zero: u32,
    pub one: u32,
}

/// Where the first [`PREFIX_CELLS`] decisions lead, for every pattern of those cells.
///
/// A pattern's most significant bit is the first cell. `nodes[pattern]` is the node
/// reached and `ranks[pattern]` the sum of the zero-branch counts passed on the way, so
/// encoding can replace those steps with one lookup. A pattern the graph rejects early
/// keeps the rejecting node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct PrefixJumps {
    pub ranks: [u64; PREFIX_ENTRIES],
    pub nodes: [u32; PREFIX_ENTRIES],
}

/// Copies `N` records of `W` bytes each out of an embedded file, starting at `offset`.
///
/// `W` must be the size of `T`. The library calls this during constant evaluation.
///
/// # Panics
///
/// Panics if the file is too short for the records, which stops compilation.
#[allow(
    clippy::panic,
    reason = "a table that does not match its catalogue entry must stop compilation"
)]
pub(crate) const fn records<const N: usize, const W: usize, T: Pod>(
    bytes: &[u8],
    offset: usize,
) -> [T; N] {
    let (_, from_offset) = bytes.split_at(offset);
    let (section, _) = from_offset.split_at(N * W);
    let (chunks, _) = section.as_chunks::<W>();
    let Some((records, _)) = chunks.split_first_chunk::<N>() else {
        panic!("embedded codec table is shorter than its catalogue entry")
    };
    bytemuck::must_cast(*records)
}

#[cfg(test)]
mod tests {
    use super::{NarrowNode, PrefixJumps, WideNode};

    #[test]
    fn record_layouts_match_the_documented_widths() {
        assert_eq!(size_of::<NarrowNode>(), 8);
        assert_eq!(align_of::<NarrowNode>(), 8);
        assert_eq!(size_of::<WideNode>(), 16);
        assert_eq!(size_of::<PrefixJumps>(), 3072);
        assert_eq!(std::mem::offset_of!(NarrowNode, zero_count), 0);
        assert_eq!(std::mem::offset_of!(WideNode, zero_count), 0);
    }
}
