//! Selects native cached tables or constructs and packs an unregistered const configuration.

use crate::board::Nodes;
use crate::construction::{Diagram, Node, build, capacity, occupancy_modulus, slots};
use crate::packing::{PREFIX_BITS, levels, medium, prefix, small, storage_kind, wide};
use crate::{CompiledConfig, Dimensions, Tables, private};

mod cached {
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
    len: usize,
    root: u32,
    count: u64,
}

/// Selects an empty placeholder or the actual constructor at the type level.
trait Construct {
    const RAW: RawGraph;
}

impl<const C: usize, const R: usize, const H: usize> Construct for Fallback<C, R, H, false> {
    const RAW: RawGraph = RawGraph {
        nodes: &[],
        len: 0,
        root: 0,
        count: 0,
    };
}

impl<const C: usize, const R: usize, const H: usize> Fallback<C, R, H, true>
where
    [(); capacity(C, R, H)]:,
    [(); slots(C, R, H)]:,
    [(); capacity(C, R, H) * 2]:,
{
    /// Only unregistered configurations instantiate this expensive const constructor.
    const GRAPH: Diagram<{ capacity(C, R, H) * 2 }> =
        build::<{ capacity(C, R, H) }, { slots(C, R, H) }, { capacity(C, R, H) * 2 }>(C, R, H);
}

impl<const C: usize, const R: usize, const H: usize> Construct for Fallback<C, R, H, true>
where
    [(); capacity(C, R, H)]:,
    [(); slots(C, R, H)]:,
    [(); capacity(C, R, H) * 2]:,
{
    const RAW: RawGraph = RawGraph {
        nodes: &Self::GRAPH.nodes,
        len: Self::GRAPH.len,
        root: Self::GRAPH.root,
        count: Self::GRAPH.count,
    };
}

/// Projects a shared diagram into the lengths and data needed for runtime packing.
pub(crate) trait Source: private::Sealed {
    /// Finished native tables when the configuration is registered.
    const CACHED: Option<&'static Tables>;
    /// Hole budget clamped to the configured geometry.
    const HOLES: usize;
    /// Uncompressed fallback storage; empty when native tables are available.
    const NODES: &'static [Node];
    /// Live fallback record count, or zero when native tables are available.
    const LEN: usize;
    /// Direct index of the root decision or terminal.
    const ROOT: u32;
    /// Number of assignments accepted by the root.
    const COUNT: u64;

    /// Live record count when u16 children and counts are selected; otherwise zero.
    const SMALL: usize;
    /// Live record count when u16 children and u32 counts are selected; otherwise zero.
    const MEDIUM: usize;
    /// Live record count when u32 children and u64 counts are selected; otherwise zero.
    const WIDE: usize;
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
    [(); slots(C, R, H)]:,
    [(); capacity(C, R, H) * 2]:,
{
    const CACHED: Option<&'static Tables> = cached::lookup(C, R, H);
    const HOLES: usize = if H < C * (R - 1) { H } else { C * (R - 1) };

    const NODES: &'static [Node] =
        <Fallback<C, R, H, { needs_construction(C, R, H) }> as Construct>::RAW.nodes;
    const LEN: usize = <Fallback<C, R, H, { needs_construction(C, R, H) }> as Construct>::RAW.len;
    const ROOT: u32 = <Fallback<C, R, H, { needs_construction(C, R, H) }> as Construct>::RAW.root;
    const COUNT: u64 = match cached::count(C, R, H) {
        Some(count) => count,
        None => <Fallback<C, R, H, { needs_construction(C, R, H) }> as Construct>::RAW.count,
    };

    const SMALL: usize = if !needs_construction(C, R, H) {
        0
    } else if storage_kind(Self::LEN, Self::COUNT) == 0 {
        Self::LEN
    } else {
        0
    };

    const MEDIUM: usize = if !needs_construction(C, R, H) {
        0
    } else if storage_kind(Self::LEN, Self::COUNT) == 1 {
        Self::LEN
    } else {
        0
    };

    const WIDE: usize = if !needs_construction(C, R, H) {
        0
    } else if storage_kind(Self::LEN, Self::COUNT) == 2 {
        Self::LEN
    } else {
        0
    };

    const PREFIX: usize = if !needs_construction(C, R, H) {
        0
    } else if occupancy_modulus(C) > 1 && C * R >= PREFIX_BITS && C * R <= u64::BITS as usize {
        1 << PREFIX_BITS
    } else {
        0
    };

    const LEVELS: usize = if !needs_construction(C, R, H) {
        0
    } else if occupancy_modulus(C) == 1 {
        Self::LEN
    } else {
        0
    };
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
            root: T::ROOT,
            count: T::COUNT,
            nodes: if T::SMALL != 0 {
                Nodes::Small(&small::<{ T::SMALL }>(T::NODES))
            } else if T::MEDIUM != 0 {
                Nodes::Medium(&medium::<{ T::MEDIUM }>(T::NODES))
            } else {
                Nodes::Wide(&wide::<{ T::WIDE }>(T::NODES))
            },
            levels: &levels::<{ T::LEVELS }>(T::NODES),
            prefix: if T::PREFIX == 0 {
                &[]
            } else {
                &prefix::<{ T::PREFIX }>(T::NODES, T::ROOT)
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
        construction::{build, capacity, occupancy_modulus},
        packing::{self, PREFIX_BITS},
    };

    /// Compares every emitted field with the original constructor and packing rules.
    fn compare<const N: usize, const M: usize, const OUT: usize>(
        cols: usize,
        rows: usize,
        holes: usize,
    ) {
        let graph = build::<N, M, OUT>(cols, rows, holes);
        let table = cached::lookup(cols, rows, holes).expect("registered native configuration");
        assert_eq!(table.count, graph.count);
        assert_eq!(cached::count(cols, rows, holes), Some(graph.count));
        assert_eq!(table.root, graph.root);
        assert_eq!(table.holes, holes);
        let nodes = &graph.nodes[..graph.len];

        macro_rules! check_records {
            ($records:expr) => {{
                assert_eq!($records.len(), graph.len);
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
            assert_eq!(table.levels.len(), graph.len);
            for (level, node) in table.levels.iter().zip(nodes) {
                assert_eq!(*level, node.var);
            }
        } else {
            assert!(table.levels.is_empty());
        }

        if occupancy_modulus(cols) > 1 && (PREFIX_BITS..=64).contains(&(cols * rows)) {
            let expected = packing::prefix::<{ 1 << PREFIX_BITS }>(nodes, graph.root);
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
            .stack_size(1024 * 1024 * 1024)
            .spawn(|| {
                for (c, r, h) in crate::configurations::registered() {
                    match capacity(c, r, h) {
                        8_192 => compare::<8_192, 16_384, 16_384>(c, r, h),
                        16_384 => compare::<16_384, 32_768, 32_768>(c, r, h),
                        32_768 => compare::<32_768, 65_536, 65_536>(c, r, h),
                        65_536 => compare::<65_536, 131_072, 131_072>(c, r, h),
                        131_072 => compare::<131_072, 262_144, 262_144>(c, r, h),
                        262_144 => compare::<262_144, 524_288, 524_288>(c, r, h),
                        524_288 => compare::<524_288, 1_048_576, 1_048_576>(c, r, h),
                        1_048_576 => compare::<1_048_576, 2_097_152, 2_097_152>(c, r, h),
                        _ => panic!("unregistered workspace size"),
                    }
                }
            })
            .expect("start native table comparison")
            .join()
            .expect("native tables match the original constructor");
    }

    #[test]
    fn cached_types_skip_const_construction_and_other_parameters_keep_the_fallback() {
        assert_eq!(<Dimensions<10, 4, 2> as Source>::LEN, 0);
        assert!(<Dimensions<10, 4, 2> as Source>::NODES.is_empty());
        assert!(cached::lookup(3, 2, 0).is_none());
        const { assert!(<Dimensions<3, 2, 0> as Source>::LEN > 0) };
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
