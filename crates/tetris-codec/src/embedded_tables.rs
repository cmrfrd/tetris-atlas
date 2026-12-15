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
    use super::supported;
    use crate::{
        decision_table::StoredNodes,
        generator::{CodecConfiguration, CountedGraph, SUPPORTED_CONFIGURATIONS, build_graph},
        table_format::{PREFIX_CELLS, prefix_jumps},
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
}
