//! Selects native cached tables or constructs and packs an unregistered const configuration.

use crate::board::Nodes;
use crate::construction::{Diagram, Node, build, capacity, clamp_holes, hash_slots, record_slots};
use crate::packing::{
    NodeKind, level_count, levels, medium, prefix, prefix_count, small, storage_kind, wide,
};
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

        const SMALL: [SmallNode; DATA.node_count_for(NodeKind::Small)] = DATA.small_nodes();
        static NODES: [MediumNode; DATA.node_count_for(NodeKind::Medium)] = DATA.medium_nodes();
        const WIDE: [WideNode; DATA.node_count_for(NodeKind::Wide)] = DATA.wide_nodes();
        const LEVELS: [u16; DATA.level_count()] = DATA.levels();
        const PREFIX: [PrefixJump; DATA.prefix_count()] = DATA.prefix_jumps();

        const HEADER: TableHeader = DATA.header();
        pub(super) const COUNT: u64 = HEADER.board_count;
        pub(super) const TABLES: &crate::Tables = &crate::Tables {
            holes: HEADER.max_holes as usize,
            root: HEADER.root,
            count: COUNT,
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

        use crate::construction::{MIN_ROWS, clamp_holes};

        // Count queries can evaluate the header without unpacking the table records.
        pub(super) const fn count(cols: usize, rows: usize, holes: usize) -> Option<u64> {
            if rows < MIN_ROWS {
                return None;
            }
            match (cols, rows, clamp_holes(cols, rows, holes)) {
                $(($cols, $rows, $holes) => Some($module::COUNT),)*
                _ => None,
            }
        }

        pub(super) const fn lookup(
            cols: usize,
            rows: usize,
            holes: usize,
        ) -> Option<&'static crate::Tables> {
            if rows < MIN_ROWS {
                return None;
            }
            match (cols, rows, clamp_holes(cols, rows, holes)) {
                $(($cols, $rows, $holes) => Some($module::TABLES),)*
                _ => None,
            }
        }
    };
}

pub(crate) mod cached {
    include!(concat!(env!("OUT_DIR"), "/codec-tables.rs"));
}

/// Returns the type-level switch without borrowing inside a generic const expression.
const fn needs_construction(cols: usize, rows: usize, holes: usize) -> bool {
    cached::count(cols, rows, holes).is_none()
}

/// Keeps the compiler from eagerly evaluating the unused const-construction branch.
struct Fallback<const C: usize, const R: usize, const H: usize, const BUILD: bool>;

/// Borrows the live uncompressed fallback graph, without imposing its workspace type.
struct RawGraph {
    nodes: &'static [Node],
    root: u32,
    count: u64,
}

impl RawGraph {
    const fn packed_len(&self, kind: NodeKind) -> usize {
        if storage_kind(self.nodes.len(), self.count) as u8 == kind as u8 {
            self.nodes.len()
        } else {
            0
        }
    }
}

/// Selects an empty placeholder or the actual constructor at the type level.
trait Construct {
    const RAW: RawGraph;
}

impl<const C: usize, const R: usize, const H: usize> Construct for Fallback<C, R, H, false> {
    const RAW: RawGraph = RawGraph {
        nodes: &[],
        root: 0,
        count: 0,
    };
}

impl<const C: usize, const R: usize, const H: usize> Fallback<C, R, H, true>
where
    [(); capacity(C, R, H)]:,
    [(); hash_slots(capacity(C, R, H))]:,
    [(); record_slots(capacity(C, R, H))]:,
{
    /// Only unregistered configurations instantiate this expensive const constructor.
    const GRAPH: Diagram<{ record_slots(capacity(C, R, H)) }> = build::<
        { capacity(C, R, H) },
        { hash_slots(capacity(C, R, H)) },
        { record_slots(capacity(C, R, H)) },
    >(C, R, H);
}

impl<const C: usize, const R: usize, const H: usize> Construct for Fallback<C, R, H, true>
where
    [(); capacity(C, R, H)]:,
    [(); hash_slots(capacity(C, R, H))]:,
    [(); record_slots(capacity(C, R, H))]:,
{
    const RAW: RawGraph = {
        let graph = &Self::GRAPH;
        RawGraph {
            nodes: graph.nodes.split_at(graph.len).0,
            root: graph.root,
            count: graph.count,
        }
    };
}

/// Projects a shared diagram into the lengths and data needed for runtime packing.
trait Source: private::Sealed {
    /// Finished native tables when the configuration is registered.
    const CACHED: Option<&'static Tables>;
    /// Hole budget clamped to the configured geometry.
    const HOLES: usize;
    /// Live fallback graph, or an empty placeholder when native tables are available.
    const FALLBACK: RawGraph;
    /// Number of assignments accepted by the root.
    const COUNT: u64;

    /// Live record count when u16 children and counts are selected; otherwise zero.
    const SMALL: usize = Self::FALLBACK.packed_len(NodeKind::Small);
    /// Live record count when u16 children and u32 counts are selected; otherwise zero.
    const MEDIUM: usize = Self::FALLBACK.packed_len(NodeKind::Medium);
    /// Live record count when u32 children and u64 counts are selected; otherwise zero.
    const WIDE: usize = Self::FALLBACK.packed_len(NodeKind::Wide);
    /// Decision-level entries needed when variables can be skipped; otherwise zero.
    const LEVELS: usize;
    /// Encoding-prefix entries when the prefix optimization applies; otherwise zero.
    const PREFIX: usize;
}

impl<const C: usize, const R: usize, const H: usize> private::Sealed for Dimensions<C, R, H> {}

impl<const C: usize, const R: usize, const H: usize> Source for Dimensions<C, R, H>
where
    Fallback<C, R, H, { needs_construction(C, R, H) }>: Construct,
    [(); capacity(C, R, H)]:,
    [(); hash_slots(capacity(C, R, H))]:,
    [(); record_slots(capacity(C, R, H))]:,
{
    const CACHED: Option<&'static Tables> = cached::lookup(C, R, H);
    const HOLES: usize = clamp_holes(C, R, H);

    const FALLBACK: RawGraph =
        <Fallback<C, R, H, { needs_construction(C, R, H) }> as Construct>::RAW;
    const COUNT: u64 = match cached::count(C, R, H) {
        Some(count) => count,
        None => Self::FALLBACK.count,
    };

    const PREFIX: usize = if !needs_construction(C, R, H) {
        0
    } else {
        prefix_count(C, R)
    };

    const LEVELS: usize = level_count(C, Self::FALLBACK.nodes.len());
}

impl<T: Source> CompiledConfig for T
where
    [(); T::SMALL]:,
    [(); T::MEDIUM]:,
    [(); T::WIDE]:,
    [(); T::LEVELS]:,
    [(); T::PREFIX]:,
{
    const BOARD_COUNT: u64 = T::COUNT;
    const TABLES: &'static Tables = match T::CACHED {
        Some(tables) => tables,
        None => &Tables {
            holes: T::HOLES,
            root: T::FALLBACK.root,
            count: T::COUNT,
            nodes: if T::SMALL != 0 {
                Nodes::Small(&small::<{ T::SMALL }>(T::FALLBACK.nodes))
            } else if T::MEDIUM != 0 {
                Nodes::Medium(&medium::<{ T::MEDIUM }>(T::FALLBACK.nodes))
            } else {
                Nodes::Wide(&wide::<{ T::WIDE }>(T::FALLBACK.nodes))
            },
            levels: &levels::<{ T::LEVELS }>(T::FALLBACK.nodes),
            prefix: if T::PREFIX == 0 {
                &[]
            } else {
                &prefix::<{ T::PREFIX }>(T::FALLBACK.nodes, T::FALLBACK.root)
            },
        },
    };
}

#[cfg(test)]
mod tests {
    use super::{Source, cached};
    use crate::{
        CompiledConfig, Dimensions,
        board::Nodes,
        codec_configuration::{
            CONSTRUCTION_STACK_BYTES, CodecConfiguration, NativeGraph, registered,
        },
        construction::occupancy_modulus,
        packing::{self, PREFIX_BITS, PREFIX_ENTRIES},
    };

    /// Compares every emitted field with the original constructor and packing rules.
    fn compare(configuration: CodecConfiguration, graph: NativeGraph<'_>) {
        let CodecConfiguration {
            cols,
            rows,
            max_holes: holes,
        } = configuration;
        let table = cached::lookup(cols, rows, holes).expect("registered native configuration");
        assert_eq!(table.count, graph.count);
        assert_eq!(cached::count(cols, rows, holes), Some(graph.count));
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
            let expected = packing::prefix::<PREFIX_ENTRIES>(nodes, graph.root);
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
    fn native_tables_preserve_every_registered_graph_and_rank_weight() {
        std::thread::Builder::new()
            .stack_size(CONSTRUCTION_STACK_BYTES)
            .spawn(|| {
                for configuration in registered() {
                    configuration
                        .with_graph(|graph| {
                            compare(configuration, graph);
                            Ok(())
                        })
                        .expect("build registered codec graph");
                }
            })
            .expect("start native table comparison")
            .join()
            .expect("native tables match the original constructor");
    }

    #[test]
    fn cached_types_skip_const_construction_and_other_parameters_keep_the_fallback() {
        assert!(<Dimensions<10, 4, 2> as Source>::FALLBACK.nodes.is_empty());
        assert!(cached::lookup(3, 2, 0).is_none());
        const { assert!(!<Dimensions<3, 2, 0> as Source>::FALLBACK.nodes.is_empty()) };
        let codec = crate::BoardCodec::<crate::board::tests::Game<3, 20>, 2, 0>::new();
        for id in 0..codec.len() {
            let rows = codec.rows_from_u64(id).expect("fallback ID decodes");
            assert_eq!(codec.id_rows_u64(&rows), Ok(id));
        }
        assert_eq!(
            codec.len(),
            <Dimensions<3, 2, 0> as CompiledConfig>::BOARD_COUNT
        );
    }
}
