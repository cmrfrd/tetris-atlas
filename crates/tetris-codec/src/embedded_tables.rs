//! Embeds the table that the build script generated for each supported configuration.
//!
//! `codec-tables.rs` in Cargo's `OUT_DIR` invokes `register_tables!` with one entry per
//! configuration listed in `generator/codec_configuration.rs`. Each entry becomes a module
//! holding the parsed table, and `lookup` maps the three dimensions to it. The lookup is
//! evaluated at compile time, so a codec for an unlisted configuration does not compile.
//!
//! ```text
//!     OUT_DIR/codec-tables.rs                     OUT_DIR/tables/10-4-2.bin
//!     register_tables! {                                      |
//!         c10_r4_h2(10, 4, 2) => "/tables/10-4-2.bin",        | include_bytes!
//!         ...                                                 v
//!     }                                           mod c10_r4_h2
//!               |                                   BYTES   the file
//!               v                                   NARROW  or WIDE: its nodes
//!     lookup(10, 4, 2) -> Some(c10_r4_h2::TABLE)    PREFIX  its prefix jumps
//!     lookup(10, 3, 0) -> None                      TABLE   &DecisionTable over them
//! ```

use crate::decision_table::DecisionTable;

macro_rules! include_table {
    ($file:literal) => {
        use crate::{
            decision_table::{DecisionTable, StoredNodes},
            table_format::{BinaryTable, NarrowNode, NodeKind, PrefixJump, TableHeader, WideNode},
        };

        pub(crate) const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), $file));

        #[allow(
            clippy::panic,
            reason = "invalid generated blobs must fail constant evaluation"
        )]
        const DATA: BinaryTable<'static> = match BinaryTable::parse(BYTES) {
            Ok(table) => table,
            Err(_) => panic!("invalid embedded codec table"),
        };
        const HEADER: TableHeader = DATA.header();

        // A table stores one record width, so the array of the other width is empty.
        static NARROW: [NarrowNode; DATA.node_count_for(NodeKind::Narrow)] = DATA.narrow_nodes();
        static WIDE: [WideNode; DATA.node_count_for(NodeKind::Wide)] = DATA.wide_nodes();
        static PREFIX: [PrefixJump; DATA.prefix_count()] = DATA.prefix_jumps();

        pub(super) const TABLE: &DecisionTable = &DecisionTable {
            max_holes: HEADER.max_holes as usize,
            root: HEADER.root,
            board_count: HEADER.board_count,
            nodes: if WIDE.is_empty() {
                StoredNodes::Narrow(&NARROW)
            } else {
                StoredNodes::Wide(&WIDE)
            },
            prefix: &PREFIX,
        };
    };
}

macro_rules! register_tables {
    ($($module:ident($cols:literal, $rows:literal, $holes:literal) => $file:literal,)*) => {
        $(
            pub(crate) mod $module {
                include_table!($file);
            }
        )*

        /// Returns the embedded table of a supported configuration.
        pub(super) const fn lookup(
            cols: usize,
            rows: usize,
            holes: usize,
        ) -> Option<&'static $crate::decision_table::DecisionTable> {
            match (cols, rows, holes) {
                $(($cols, $rows, $holes) => Some($module::TABLE),)*
                _ => None,
            }
        }
    };
}

pub(crate) mod supported {
    include!(concat!(env!("OUT_DIR"), "/codec-tables.rs"));
}

/// Returns the embedded table of a supported configuration.
///
/// # Panics
///
/// Panics for any other configuration. Every caller evaluates this at compile time, so
/// an unsupported configuration stops compilation with this message.
#[allow(
    clippy::panic,
    reason = "an unsupported configuration must fail compilation with this message"
)]
pub const fn table(cols: usize, rows: usize, max_holes: usize) -> &'static DecisionTable {
    match supported::lookup(cols, rows, max_holes) {
        Some(table) => table,
        None => panic!(
            "unsupported board codec configuration: add this width, height cap and hole cap \
             to crates/tetris-codec/generator/codec_configuration.rs"
        ),
    }
}

/// Returns the number of boards a supported configuration represents.
pub const fn board_count(cols: usize, rows: usize, max_holes: usize) -> u64 {
    table(cols, rows, max_holes).board_count
}

#[cfg(test)]
mod tests {
    use super::{supported, table};
    use crate::{
        decision_table::{DecisionTable, StoredNode, StoredNodes},
        generator::{CodecConfiguration, CountedGraph, SUPPORTED_CONFIGURATIONS, build_graph},
        table_format::{ACCEPT, NarrowNode, PREFIX_CELLS, REJECT, prefix_jumps},
    };

    /// Compares every embedded field with a freshly built graph.
    fn compare(configuration: CodecConfiguration, graph: &CountedGraph) {
        let CodecConfiguration {
            cols,
            rows,
            max_holes,
        } = configuration;
        let table = supported::lookup(cols, rows, max_holes).expect("supported configuration");
        assert_eq!(table.board_count, graph.board_count);
        assert_eq!(table.root, graph.root);
        assert_eq!(table.max_holes, max_holes);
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

        if cols * rows >= PREFIX_CELLS {
            assert_eq!(table.prefix, prefix_jumps(nodes, graph.root));
        } else {
            assert!(table.prefix.is_empty());
        }
    }

    #[test]
    fn embedded_tables_match_freshly_built_graphs() {
        for &configuration in SUPPORTED_CONFIGURATIONS {
            let graph = build_graph(configuration).expect("supported configurations build");
            compare(configuration, &graph);
        }
    }

    #[test]
    fn only_listed_configurations_have_tables() {
        assert!(supported::lookup(10, 4, 2).is_some());
        assert!(supported::lookup(10, 3, 0).is_none());
        // Hole caps are not clamped to the geometry: each cap is its own configuration.
        assert!(supported::lookup(1, 3, 3).is_none());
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
            root: 2,
            board_count: 1,
            nodes: StoredNodes::Narrow(&NODES),
            prefix: &[],
        };

        check_table_counts(&table, 1);
    }
}
