//! A configuration's embedded decision graph and the two walks over it.
//!
//! Every node decides one board cell, in the same order along every path. A node's
//! zero-branch count is the number of admitted boards that leave its cell empty. An ID
//! is therefore the sum of the counts a board skips by taking one-branches:
//! [`DecisionTable::rank`] computes that sum from a board's cells, and
//! [`DecisionTable::unrank`] recovers the cells from the sum.
//!
//! ```text
//!     A made-up table over three cells that admits four boards.
//!     Each node shows the cell it decides and its zero-branch count.
//!
//!                        root: cell 0, count 3
//!                       0 /                 \ 1
//!             A: cell 1, count 2         D: cell 1, count 1
//!             0 /           \ 1          0 /           \ 1
//!     B: cell 2,       C: cell 2,     E: cell 2,       reject
//!        count 1          count 0        count 1
//!      0 /   \ 1       0 /   \ 1      0 /   \ 1
//!    accept accept   reject accept  accept reject
//!
//!     board    path               counts added on one-branches     ID
//!     000      root, A, B         none                              0
//!     001      root, A, B         B: 1                              1
//!     011      root, A, C         A: 2, then C: 0                   2
//!     100      root, D, E         root: 3                           3
//!
//!     unrank(2):  root  2 < 3   cell 0 empty
//!                 A     2 >= 2  cell 1 occupied, 0 remains
//!                 C     0 >= 0  cell 2 occupied            ->  board 011
//! ```
//!
//! The test at the end of this module builds exactly this table.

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

#[cfg(test)]
mod tests {
    use super::{DecisionTable, rank, unrank};
    use crate::codec::tests::{Game, random};
    use crate::table_format::{ACCEPT, REJECT, WideNode};
    use crate::{BoardCodec, GameDimensions, SupportedConfiguration};
    use tetris_game::StandardTetris;

    /// Builds the table drawn in the module documentation and checks every row of it.
    #[test]
    fn documented_example_ranks_and_unranks_its_four_boards() {
        const fn node(zero: u32, one: u32, zero_count: u64) -> WideNode {
            WideNode {
                zero_count,
                zero,
                one,
            }
        }
        let terminal = node(REJECT, REJECT, 0);
        const B: u32 = 2;
        const C: u32 = 3;
        const E: u32 = 4;
        const A: u32 = 5;
        const D: u32 = 6;
        const ROOT: u32 = 7;
        let nodes = [
            terminal,
            terminal,
            node(ACCEPT, ACCEPT, 1), // B
            node(REJECT, ACCEPT, 0), // C
            node(ACCEPT, REJECT, 1), // E
            node(B, C, 2),           // A
            node(E, REJECT, 1),      // D
            node(A, D, 3),           // root
        ];

        let admitted = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 0]];
        for board in 0..8u64 {
            let cells = [board >> 2 & 1, board >> 1 & 1, board & 1];
            let expected = admitted.iter().position(|&b| b == cells);
            let id = rank(&nodes, ROOT, &[], 3, |cell| cells[cell] == 1);
            assert_eq!(id, expected.map(|id| id as u64), "board {cells:?}");

            if let Some(id) = id {
                let mut decoded = [0; 3];
                unrank(&nodes, ROOT, id, 3, |cell, occupied| {
                    decoded[cell] = u64::from(occupied)
                });
                assert_eq!(decoded, cells);
            }
        }
    }

    /// Compares encoding through the prefix jumps with the plain walk on the same graph.
    fn check_prefix_ranking<const R: usize, const H: usize>()
    where
        GameDimensions<StandardTetris, R, H>: SupportedConfiguration,
    {
        let codec = BoardCodec::<StandardTetris, R, H>::new();
        let table = <GameDimensions<StandardTetris, R, H> as SupportedConfiguration>::TABLE;
        assert!(!table.prefix.is_empty());
        let without_prefix = DecisionTable {
            max_holes: table.max_holes,
            root: table.root,
            board_count: table.board_count,
            nodes: table.nodes,
            prefix: &[],
        };

        let samples = if codec.len() <= 32_768 {
            codec.len()
        } else {
            4096
        };
        let mut seed = 0x38d1_a45b_c701_942e;
        for id in [0, codec.len() - 1]
            .into_iter()
            .chain((0..samples).map(|index| {
                if codec.len() <= 32_768 {
                    index
                } else {
                    random(&mut seed) % codec.len()
                }
            }))
        {
            let rows = codec.rows_from_u64(id).expect("valid prefix fixture");
            let is_occupied = |cell: usize| rows[R - 1 - cell % R] & (1 << (cell / R)) != 0;
            assert_eq!(without_prefix.rank(10 * R, is_occupied), Some(id));
            assert_eq!(table.rank(10 * R, is_occupied), Some(id));
        }
    }

    /// Exhausts a small configuration and samples larger ones, including a tall board.
    #[test]
    fn prefix_jumps_preserve_ids() {
        check_prefix_ranking::<2, 0>();
        check_prefix_ranking::<4, 2>();
        check_prefix_ranking::<6, 0>();
        check_prefix_ranking::<20, 0>();

        // A board with fewer cells than a prefix covers stores none.
        assert!(
            <GameDimensions<Game<1, 20>, 3, 2> as SupportedConfiguration>::TABLE
                .prefix
                .is_empty()
        );
    }
}
