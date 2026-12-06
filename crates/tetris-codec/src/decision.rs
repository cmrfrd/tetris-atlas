//! Embeds the table that the build script generated for each supported configuration.
//!
//! `codec-tables.rs` in Cargo's `OUT_DIR` invokes `register_tables!` with one entry per
//! configuration listed in `codegen/codec_configuration.rs`. Each entry becomes a module
//! holding the parsed table, and `lookup` maps the three dimensions to it. `CompiledConfig`
//! is implemented through that lookup, which is evaluated at compile time: a codec for an
//! unlisted configuration does not compile.

use crate::id::{IdStorage, IdWidth, id_bytes};
use crate::{CompiledConfig, Dimensions, Tables, private};

macro_rules! include_table {
    ($file:literal) => {
        use crate::{
            binary_table::{BinaryTable, TableHeader},
            board::Nodes,
            packing::{MediumNode, NodeKind, PrefixJump, SmallNode, WideNode},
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

        // Exactly one node array is non-empty: the width recorded in the header.
        const SMALL: [SmallNode; DATA.node_count_for(NodeKind::Small)] = DATA.small_nodes();
        static NODES: [MediumNode; DATA.node_count_for(NodeKind::Medium)] = DATA.medium_nodes();
        const WIDE: [WideNode; DATA.node_count_for(NodeKind::Wide)] = DATA.wide_nodes();
        const LEVELS: [u16; DATA.level_count()] = DATA.levels();
        const PREFIX: [PrefixJump; DATA.prefix_count()] = DATA.prefix_jumps();

        const HEADER: TableHeader = DATA.header();
        pub(super) const TABLES: &crate::Tables = &crate::Tables {
            holes: HEADER.max_holes as usize,
            root: HEADER.root,
            count: HEADER.board_count,
            nodes: if !SMALL.is_empty() {
                Nodes::Small(&SMALL)
            } else if !NODES.is_empty() {
                Nodes::Medium(&NODES)
            } else {
                Nodes::Wide(&WIDE)
            },
            levels: &LEVELS,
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

        /// Returns the embedded tables of a supported configuration.
        pub(super) const fn lookup(
            cols: usize,
            rows: usize,
            holes: usize,
        ) -> Option<&'static $crate::Tables> {
            match (cols, rows, holes) {
                $(($cols, $rows, $holes) => Some($module::TABLES),)*
                _ => None,
            }
        }
    };
}

pub(crate) mod supported {
    include!(concat!(env!("OUT_DIR"), "/codec-tables.rs"));
}

/// Returns the embedded tables of a supported configuration.
///
/// # Panics
///
/// Panics for any other configuration. Every caller evaluates this at compile time, so
/// an unsupported configuration stops compilation with this message.
#[allow(
    clippy::panic,
    reason = "an unsupported configuration must fail compilation with this message"
)]
pub const fn tables(cols: usize, rows: usize, max_holes: usize) -> &'static Tables {
    match supported::lookup(cols, rows, max_holes) {
        Some(tables) => tables,
        None => panic!(
            "unsupported board codec configuration: add this width, height cap and hole cap \
             to crates/tetris-codec/codegen/codec_configuration.rs"
        ),
    }
}

/// Returns the number of boards a supported configuration represents.
pub const fn board_count(cols: usize, rows: usize, max_holes: usize) -> u64 {
    tables(cols, rows, max_holes).count
}

impl<const C: usize, const R: usize, const H: usize> private::Sealed for Dimensions<C, R, H> {}

impl<const C: usize, const R: usize, const H: usize> CompiledConfig for Dimensions<C, R, H>
where
    IdWidth<{ id_bytes(board_count(C, R, H)) }>: IdStorage,
{
    const BOARD_COUNT: u64 = board_count(C, R, H);
    const TABLES: &'static Tables = tables(C, R, H);
    type Id = <IdWidth<{ id_bytes(board_count(C, R, H)) }> as IdStorage>::Id;
}

#[cfg(test)]
mod tests {
    use super::supported;
    use crate::{
        binary_table::prefix_jumps,
        board::Nodes,
        codec_configuration::{
            CONSTRUCTION_STACK_BYTES, CodecConfiguration, NativeGraph, registered,
        },
        limits::occupancy_modulus,
        packing::PREFIX_BITS,
    };

    /// Compares every embedded field with a freshly constructed graph.
    fn compare(configuration: CodecConfiguration, graph: NativeGraph<'_>) {
        let CodecConfiguration {
            cols,
            rows,
            max_holes: holes,
        } = configuration;
        let table = supported::lookup(cols, rows, holes).expect("supported configuration");
        assert_eq!(table.count, graph.count);
        assert_eq!(table.root, graph.root);
        assert_eq!(table.holes, holes);
        let nodes = graph.nodes;

        macro_rules! check_records {
            ($records:expr) => {{
                assert_eq!($records.len(), nodes.len());
                for (packed, original) in $records.iter().zip(nodes) {
                    assert_eq!(u32::from(packed.zero), original.zero);
                    assert_eq!(u32::from(packed.one), original.one);
                    assert_eq!(u64::from(packed.weight), original.zero_count);
                }
            }};
        }
        match table.nodes {
            Nodes::Small(records) => check_records!(records),
            Nodes::Medium(records) => check_records!(records),
            Nodes::Wide(records) => check_records!(records),
        }
        if occupancy_modulus(cols) == 1 {
            assert_eq!(table.levels.len(), nodes.len());
            for (level, node) in table.levels.iter().zip(nodes) {
                assert_eq!(*level, node.var);
            }
        } else {
            assert!(table.levels.is_empty());
        }

        if occupancy_modulus(cols) > 1
            && (PREFIX_BITS..=u64::BITS as usize).contains(&(cols * rows))
        {
            let expected = prefix_jumps(nodes, graph.root);
            assert_eq!(table.prefix.len(), expected.len());
            for (actual, expected) in table.prefix.iter().zip(expected) {
                assert_eq!(actual.edge, expected.edge);
                assert_eq!(actual.rank, expected.rank);
            }
        } else {
            assert!(table.prefix.is_empty());
        }
    }

    #[test]
    fn embedded_tables_preserve_every_supported_graph_and_rank_weight() {
        std::thread::Builder::new()
            .stack_size(CONSTRUCTION_STACK_BYTES)
            .spawn(|| {
                for configuration in registered() {
                    configuration
                        .with_graph(|graph| {
                            compare(configuration, graph);
                            Ok(())
                        })
                        .expect("build supported codec graph");
                }
            })
            .expect("start embedded table comparison")
            .join()
            .expect("embedded tables match the graph constructor");
    }

    #[test]
    fn only_listed_configurations_have_tables() {
        assert!(supported::lookup(10, 4, 2).is_some());
        assert!(supported::lookup(10, 3, 0).is_none());
        // Hole caps are not clamped to the geometry: each cap is its own configuration.
        assert!(supported::lookup(1, 3, 3).is_none());
    }
}
