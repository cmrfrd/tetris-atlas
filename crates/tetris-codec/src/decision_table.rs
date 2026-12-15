//! A configuration's decision table: the two walks over it, and the table embedded for
//! each supported configuration.
//!
//! # The walks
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
//! A test at the end of this module builds exactly this table.
//!
//! # The embedded tables
//!
//! The build script writes one table file per configuration listed in
//! `generator/codec_configuration.rs`, and a catalogue, `codec-tables.rs`, that invokes
//! `register_tables!` with one entry per file. Each entry becomes a module holding its
//! embedded table, and [`table`] maps the three dimensions to it. The codec evaluates
//! `table` at compile time, so a codec for an unlisted configuration does not build.
//!
//! ```text
//!     OUT_DIR/codec-tables.rs                          OUT_DIR/tables/10-4-2.bin
//!     register_tables! {                               records only, no header
//!         c10_r4_h2(10, 4, 2) => {                                |
//!             file: "/tables/10-4-2.bin",                         | include_bytes!
//!             root: ...,                                          v
//!             board_count: ...,                        mod c10_r4_h2
//!             occupancy_modulus: 2,                      NODES   its nodes
//!             nodes: Narrow[NarrowNode; ...],            PREFIX  its prefix jumps
//!             prefix_jumps: 1,                           TABLE   &DecisionTable over
//!         },                                                     them, with the
//!         ...                                                    entry's other values
//!     }
//!               |
//!               v
//!     table(10, 4, 2) -> c10_r4_h2::TABLE
//!     table(10, 3, 0) -> stops the build: the configuration is not listed
//! ```

use crate::table_format::{ACCEPT, NarrowNode, PREFIX_CELLS, PrefixJumps, REJECT, WideNode};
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
enum StoredNodes {
    Narrow(&'static [NarrowNode]),
    Wide(&'static [WideNode]),
}

/// One supported configuration's decision graph, embedded at compile time.
///
/// [`table`] returns the table of a configuration. [`BoardCodec`](crate::codec::BoardCodec)
/// is the public interface over it.
pub(crate) struct DecisionTable {
    /// The configuration's hole cap, and the number every admitted board's cell count
    /// is a multiple of. The walks do not use them; the codec reads them to name the
    /// rule a rejected board breaks.
    pub(crate) max_holes: usize,
    pub(crate) occupancy_modulus: usize,

    /// Number of boards the table admits.
    pub(crate) board_count: u64,

    root: u32,
    nodes: StoredNodes,

    /// Where the first [`PREFIX_CELLS`] decisions lead, or `None` for a board with fewer
    /// cells. Encoding uses it to skip those decisions.
    prefix: Option<&'static PrefixJumps>,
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
}

/// Walks from the root along the board's cells and sums the skipped zero-branch counts.
#[inline_conditioned]
pub(crate) fn rank<N: StoredNode>(
    nodes: &[N],
    root: u32,
    prefix: Option<&PrefixJumps>,
    cells: usize,
    mut is_occupied: impl FnMut(usize) -> bool,
) -> Option<u64> {
    let mut node = root;
    let mut rank = 0;
    let mut first_cell = 0;

    // A prefix jump replaces the walk over the leading cells with one lookup.
    if let Some(jumps) = prefix {
        debug_assert!(cells >= PREFIX_CELLS, "prefix exceeds the board's cells");

        let mut pattern = 0;
        for cell in 0..PREFIX_CELLS {
            pattern = (pattern << 1) | usize::from(is_occupied(cell));
        }
        node = jumps.nodes[pattern];
        rank = jumps.ranks[pattern];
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

/// Embeds one table per entry and defines [`table`], which maps a configuration to its
/// table. The build script's catalogue invokes this once, with every supported
/// configuration.
macro_rules! register_tables {
    ($(
        $module:ident($cols:literal, $rows:literal, $holes:literal) => {
            file: $file:literal,
            root: $root:literal,
            board_count: $board_count:literal,
            occupancy_modulus: $occupancy_modulus:literal,
            nodes: $kind:ident[$record:ident; $node_count:literal],
            prefix_jumps: $prefix_jumps:literal,
        },
    )*) => {
        $(
            mod $module {
                use super::{DecisionTable, StoredNodes};
                use crate::table_format::{$record, PrefixJumps, records};

                const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), $file));
                const NODE_BYTES: usize = $node_count * size_of::<$record>();
                const _: () = assert!(
                    BYTES.len() == NODE_BYTES + $prefix_jumps * size_of::<PrefixJumps>(),
                    "embedded codec table does not have the size its catalogue entry states"
                );

                static NODES: [$record; $node_count] =
                    records::<$node_count, { size_of::<$record>() }, _>(BYTES, 0);
                static PREFIX: [PrefixJumps; $prefix_jumps] =
                    records::<$prefix_jumps, { size_of::<PrefixJumps>() }, _>(BYTES, NODE_BYTES);

                pub(super) const TABLE: &DecisionTable = &DecisionTable {
                    max_holes: $holes,
                    occupancy_modulus: $occupancy_modulus,
                    root: $root,
                    board_count: $board_count,
                    nodes: StoredNodes::$kind(&NODES),
                    prefix: match PREFIX.as_slice() {
                        [jumps, ..] => Some(jumps),
                        [] => None,
                    },
                };
            }
        )*

        /// Returns the embedded table of a supported configuration.
        ///
        /// # Panics
        ///
        /// Panics for any other configuration. The codec evaluates this at compile time,
        /// so an unsupported configuration stops the build with this message.
        #[allow(
            clippy::panic,
            reason = "an unsupported configuration must stop the build with this message"
        )]
        pub(crate) const fn table(
            cols: usize,
            rows: usize,
            max_holes: usize,
        ) -> &'static DecisionTable {
            match (cols, rows, max_holes) {
                $(($cols, $rows, $holes) => $module::TABLE,)*
                _ => panic!(
                    "unsupported board codec configuration: add this width, height cap and \
                     hole cap to crates/tetris-codec/generator/codec_configuration.rs"
                ),
            }
        }
    };
}

include!(concat!(env!("OUT_DIR"), "/codec-tables.rs"));

#[cfg(test)]
mod tests {
    use super::{DecisionTable, StoredNode, StoredNodes, rank, table, unrank};
    use crate::codec::BoardCodec;
    use crate::codec::tests::random;
    use crate::generator::admission_rules::occupancy_modulus;
    use crate::generator::counted_graph::{has_prefix_jumps, prefix_jumps};
    use crate::generator::{
        CodecConfiguration, CountedGraph, SUPPORTED_CONFIGURATIONS, build_graph,
    };
    use crate::table_format::{ACCEPT, NarrowNode, REJECT, WideNode};
    use tetris_game::{StandardTetris, TetrisGameConfig};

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
            let id = rank(&nodes, ROOT, None, 3, |cell| cells[cell] == 1);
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
    fn check_prefix_ranking<const R: usize, const H: usize>() {
        let codec = BoardCodec::<StandardTetris, R, H>::new();
        let table = table(StandardTetris::COLS, R, H);
        assert!(table.prefix.is_some());
        let without_prefix = DecisionTable {
            max_holes: table.max_holes,
            occupancy_modulus: table.occupancy_modulus,
            root: table.root,
            board_count: table.board_count,
            nodes: table.nodes,
            prefix: None,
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
        assert!(table(1, 3, 2).prefix.is_none());
    }

    /// Compares every embedded field with a freshly built graph.
    fn compare(configuration: CodecConfiguration, graph: &CountedGraph) {
        let CodecConfiguration {
            cols,
            rows,
            max_holes,
        } = configuration;
        let table = table(cols, rows, max_holes);
        assert_eq!(table.board_count, graph.board_count);
        assert_eq!(table.root, graph.root);
        assert_eq!(table.max_holes, max_holes);
        assert_eq!(table.occupancy_modulus, occupancy_modulus(cols));
        let nodes = &graph.nodes;

        macro_rules! check_records {
            ($records:expr) => {{
                assert_eq!($records.len(), nodes.len());
                for (stored, original) in $records.iter().zip(nodes) {
                    assert_eq!(u32::from(stored.zero), original.zero);
                    assert_eq!(u32::from(stored.one), original.one);
                    assert_eq!(u64::from(stored.zero_count), original.zero_count);
                }
            }};
        }
        match table.nodes {
            StoredNodes::Narrow(records) => check_records!(records),
            StoredNodes::Wide(records) => check_records!(records),
        }

        let expected = has_prefix_jumps(cols * rows).then(|| prefix_jumps(nodes, graph.root));
        assert_eq!(table.prefix, expected.as_ref());
    }

    #[test]
    fn embedded_tables_match_freshly_built_graphs() {
        for &configuration in SUPPORTED_CONFIGURATIONS {
            compare(configuration, &build_graph(configuration));
        }
    }

    /// Asking for an unlisted configuration panics with the message that stops a build.
    #[test]
    fn unlisted_configurations_have_no_table() {
        // The second hole cap is more than a one-column board can hold. Hole caps are
        // not clamped to the geometry: each cap is its own configuration.
        for (cols, rows, max_holes) in [(10, 3, 0), (1, 3, 3)] {
            let panic = std::panic::catch_unwind(|| table(cols, rows, max_holes))
                .err()
                .expect("an unlisted configuration has no table");
            let message = panic.downcast_ref::<&str>().expect("a literal message");
            assert!(message.contains("unsupported board codec configuration"));
        }
    }

    /// Recomputes every stored zero-branch count bottom-up with u128 arithmetic, and checks
    /// that every path decides every cell in order.
    fn check_table_counts(table: &DecisionTable, cells: usize) {
        let records: Vec<_> = match table.nodes {
            StoredNodes::Narrow(nodes) => nodes
                .iter()
                .map(|n| (n.zero(), n.one(), n.zero_count()))
                .collect(),
            StoredNodes::Wide(nodes) => nodes
                .iter()
                .map(|n| (n.zero(), n.one(), n.zero_count()))
                .collect(),
        };
        assert!(records.len() >= 2);

        // The accepting terminal sits after the last cell; every node decides the cell
        // before its children's.
        let mut cell_of = vec![cells; records.len()];
        let mut boards = vec![0u128; records.len()];
        boards[ACCEPT as usize] = 1;

        for (index, &(zero, one, zero_count)) in records.iter().enumerate().skip(2) {
            let zero = zero as usize;
            let one = one as usize;
            assert!(zero < index && one < index, "children precede their parent");

            let accepting_child = if zero == REJECT as usize { one } else { zero };
            assert_ne!(
                accepting_child, REJECT as usize,
                "a node accepts some board"
            );
            let cell = cell_of[accepting_child] - 1;
            for child in [zero, one] {
                assert!(
                    child == REJECT as usize || cell_of[child] == cell + 1,
                    "node {index} skips a cell"
                );
            }
            cell_of[index] = cell;

            assert_eq!(u128::from(zero_count), boards[zero], "node {index}");
            boards[index] = boards[zero] + boards[one];
            assert!(boards[index] > 0 && boards[index] <= u128::from(u64::MAX));
        }

        let root = table.root as usize;
        assert!(root < records.len());
        assert_eq!(cell_of[root], 0, "the root decides the first cell");
        assert_eq!(boards[root], u128::from(table.board_count));
    }

    /// Covers both record widths, odd widths with undecided cells, and one-column boards.
    #[test]
    fn stored_counts_match_independent_bottom_up_counting() {
        check_table_counts(table(1, 3, 2), 3);
        check_table_counts(table(3, 3, 2), 9);
        check_table_counts(table(5, 2, 1), 10);
        check_table_counts(table(6, 3, 2), 18);
        check_table_counts(table(10, 4, 2), 40);
        check_table_counts(table(9, 20, 0), 180);
        check_table_counts(table(10, 20, 0), 200);
    }

    /// Ensures the audit rejects a deliberately incorrect stored zero-branch count.
    #[test]
    #[should_panic(expected = "node 2")]
    fn count_audit_rejects_a_corrupt_zero_branch_count() {
        const TERMINAL: NarrowNode = NarrowNode {
            zero: 0,
            one: 0,
            zero_count: 0,
        };
        // The only node accepts one board through its zero branch but stores a count of zero.
        static NODES: [NarrowNode; 3] = [
            TERMINAL,
            TERMINAL,
            NarrowNode {
                zero: 1,
                one: 0,
                zero_count: 0,
            },
        ];
        let table = DecisionTable {
            max_holes: 0,
            occupancy_modulus: 1,
            root: 2,
            board_count: 1,
            nodes: StoredNodes::Narrow(&NODES),
            prefix: None,
        };

        check_table_counts(&table, 1);
    }
}
