//! A configuration's embedded decision graph and the two walks over it.
//!
//! Every node decides one board cell, in the same order along every path. A node's
//! zero-branch count is the number of admitted boards that leave its cell empty. An ID
//! is therefore the sum of the counts a board skips by taking one-branches:
//! [`DecisionTable::rank`] computes that sum from a board's cells, and
//! [`DecisionTable::unrank`] recovers the cells from the sum.

use crate::table_format::{
    ACCEPT, NarrowNode, PREFIX_CELLS, PREFIX_ENTRIES, PrefixJump, REJECT, WideNode,
};
use tetris_macros::inline_conditioned;

/// Field access shared by the two stored node widths.
pub(crate) trait StoredNode: Copy {
    /// Returns the node taken when the cell is empty.
    fn zero(self) -> u32;

    /// Returns the node taken when the cell is occupied.
    fn one(self) -> u32;

    /// Returns the number of admitted boards below the zero branch.
    fn zero_count(self) -> u64;
}

macro_rules! impl_stored_node {
    ($($record:ty),+) => {
        $(impl StoredNode for $record {
            #[inline_conditioned(always)]
            fn zero(self) -> u32 {
                u32::from(self.zero)
            }

            #[inline_conditioned(always)]
            fn one(self) -> u32 {
                u32::from(self.one)
            }

            #[inline_conditioned(always)]
            fn zero_count(self) -> u64 {
                u64::from(self.zero_count)
            }
        })+
    };
}

impl_stored_node!(NarrowNode, WideNode);

/// A table's nodes in the record width chosen when the table was generated.
#[derive(Clone, Copy)]
pub(crate) enum StoredNodes {
    Narrow(&'static [NarrowNode]),
    Wide(&'static [WideNode]),
}

/// One supported configuration's decision graph, embedded at compile time.
///
/// Fields are private to the crate. Use [`BoardCodec`](crate::BoardCodec) for encoding,
/// decoding, counts and storage statistics.
pub struct DecisionTable {
    pub(crate) max_holes: usize,
    pub(crate) root: u32,
    pub(crate) board_count: u64,
    pub(crate) nodes: StoredNodes,

    /// One jump per pattern of the first [`PREFIX_CELLS`] cells, or empty for a board
    /// with fewer cells. Encoding uses it to skip those decisions.
    pub(crate) prefix: &'static [PrefixJump],
}

impl DecisionTable {
    /// Returns the ID of the board whose cells `is_occupied` reports, in decision order.
    ///
    /// Returns `None` when the configuration does not admit the board.
    #[inline_conditioned]
    pub(crate) fn rank(&self, cells: usize, is_occupied: impl FnMut(usize) -> bool) -> Option<u64> {
        match self.nodes {
            StoredNodes::Narrow(nodes) => rank(nodes, self.root, self.prefix, cells, is_occupied),
            StoredNodes::Wide(nodes) => rank(nodes, self.root, self.prefix, cells, is_occupied),
        }
    }

    /// Reports every cell of the board with ID `id` to `emit`, in decision order.
    ///
    /// `id` must be below the table's board count.
    #[inline_conditioned]
    pub(crate) fn unrank(&self, id: u64, cells: usize, emit: impl FnMut(usize, bool)) {
        debug_assert!(id < self.board_count, "ID is outside the dense range");
        match self.nodes {
            StoredNodes::Narrow(nodes) => unrank(nodes, self.root, id, cells, emit),
            StoredNodes::Wide(nodes) => unrank(nodes, self.root, id, cells, emit),
        }
    }

    /// Returns the bytes held by the node and prefix arrays.
    pub(crate) fn payload_bytes(&self) -> usize {
        let nodes = match self.nodes {
            StoredNodes::Narrow(nodes) => size_of_val(nodes),
            StoredNodes::Wide(nodes) => size_of_val(nodes),
        };
        nodes + size_of_val(self.prefix)
    }
}

/// Walks from the root along the board's cells and sums the skipped zero-branch counts.
#[inline_conditioned]
pub(crate) fn rank<N: StoredNode>(
    nodes: &[N],
    root: u32,
    prefix: &[PrefixJump],
    cells: usize,
    mut is_occupied: impl FnMut(usize) -> bool,
) -> Option<u64> {
    let mut node = root;
    let mut rank = 0;
    let mut first_cell = 0;

    // A prefix jump replaces the walk over the leading cells with one lookup.
    if !prefix.is_empty() {
        debug_assert_eq!(prefix.len(), PREFIX_ENTRIES);
        debug_assert!(cells >= PREFIX_CELLS, "prefix exceeds the board's cells");

        let mut pattern = 0;
        for cell in 0..PREFIX_CELLS {
            pattern = (pattern << 1) | usize::from(is_occupied(cell));
        }
        let jump = prefix[pattern];
        node = jump.node;
        rank = jump.rank;
        first_cell = PREFIX_CELLS;
    }

    for cell in first_cell..cells {
        if node == REJECT {
            return None;
        }
        debug_assert!(node != ACCEPT, "a path must decide every cell");

        let decision = nodes[node as usize];
        if is_occupied(cell) {
            rank += decision.zero_count();
            node = decision.one();
        } else {
            node = decision.zero();
        }
    }

    (node == ACCEPT).then_some(rank)
}

/// Walks from the root, choosing at each node the branch that contains `rank`.
#[inline_conditioned]
pub(crate) fn unrank<N: StoredNode>(
    nodes: &[N],
    root: u32,
    mut rank: u64,
    cells: usize,
    mut emit: impl FnMut(usize, bool),
) {
    let mut node = root;
    for cell in 0..cells {
        debug_assert!(node > ACCEPT, "a path must decide every cell");

        // IDs below the zero-branch count belong to boards that leave this cell empty.
        let decision = nodes[node as usize];
        let occupied = rank >= decision.zero_count();
        if occupied {
            rank -= decision.zero_count();
            node = decision.one();
        } else {
            node = decision.zero();
        }
        emit(cell, occupied);
    }

    debug_assert!(node == ACCEPT && rank == 0, "ID does not name a board");
}
