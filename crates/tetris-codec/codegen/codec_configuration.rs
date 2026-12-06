//! The codec configurations this crate supports, and how to build each one's graph.
//!
//! [`registered`] is the single list. The build script generates one embedded table per
//! entry, and the library implements the codec for exactly those dimensions. To support
//! another combination of width, height cap and hole cap, add it here.

use crate::construction::{
    MAX_WORKSPACE_NODES, MIN_WORKSPACE_NODES, build, capacity, hash_slots, record_slots,
};
use crate::table_format::Node;
use anyhow::Result;
use std::fmt;

/// Stack for native construction of the largest fixed-array workspace.
pub(super) const CONSTRUCTION_STACK_BYTES: usize = 1 << 30;

const _: () = assert!(MIN_WORKSPACE_NODES << 7 == MAX_WORKSPACE_NODES);

/// One supported configuration: board width, height cap and hole cap.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CodecConfiguration {
    pub cols: usize,
    pub rows: usize,
    pub max_holes: usize,
}

/// The live records and metadata of the newly constructed graph.
pub(super) struct NativeGraph<'a> {
    pub nodes: &'a [Node],
    pub root: u32,
    pub count: u64,
}

impl CodecConfiguration {
    const fn new(cols: usize, rows: usize, max_holes: usize) -> Self {
        Self {
            cols,
            rows,
            max_holes,
        }
    }

    /// Builds the graph and lends its live records to the caller without copying them.
    pub(super) fn with_graph<T>(
        self,
        use_graph: impl FnOnce(NativeGraph<'_>) -> Result<T>,
    ) -> Result<T> {
        let size = capacity(self.cols, self.rows, self.max_holes);

        // Select a compiled constructor whose fixed arrays match the requested capacity.
        macro_rules! build_for_sizes {
            ($($nodes:expr),+ $(,)?) => {
                match size {
                    $(
                        slots if slots == $nodes => self.build_in::<
                            { $nodes },
                            { hash_slots($nodes) },
                            { record_slots($nodes) },
                            _,
                        >(use_graph),
                    )+
                    _ => anyhow::bail!("unsupported workspace size {size} for {self}"),
                }
            };
        }

        build_for_sizes!(
            MIN_WORKSPACE_NODES,
            MIN_WORKSPACE_NODES << 1,
            MIN_WORKSPACE_NODES << 2,
            MIN_WORKSPACE_NODES << 3,
            MIN_WORKSPACE_NODES << 4,
            MIN_WORKSPACE_NODES << 5,
            MIN_WORKSPACE_NODES << 6,
            MAX_WORKSPACE_NODES,
        )
    }

    fn build_in<const N: usize, const M: usize, const OUT: usize, T>(
        self,
        use_graph: impl FnOnce(NativeGraph<'_>) -> Result<T>,
    ) -> Result<T> {
        let graph = build::<N, M, OUT>(self.cols, self.rows, self.max_holes);
        use_graph(NativeGraph {
            nodes: &graph.nodes[..graph.len],
            root: graph.root,
            count: graph.count,
        })
    }
}

impl fmt::Display for CodecConfiguration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}-{}-{}", self.cols, self.rows, self.max_holes)
    }
}

/// Every supported configuration, sorted and without duplicates.
pub(super) fn registered() -> Vec<CodecConfiguration> {
    let mut configs = Vec::new();
    for rows in 4..=6 {
        for holes in 0..=4 {
            configs.push(CodecConfiguration::new(10, rows, holes));
        }
    }

    // Narrow and tall cases exercise skipped variables, integer widths and engine limits.
    configs.extend([
        CodecConfiguration::new(1, 2, 0),
        CodecConfiguration::new(1, 3, 2),
        CodecConfiguration::new(1, 28, 0),
        CodecConfiguration::new(1, 29, 0),
        CodecConfiguration::new(1, 30, 0),
        CodecConfiguration::new(1, 31, 0),
        CodecConfiguration::new(2, 3, 1),
        CodecConfiguration::new(3, 2, 2),
        CodecConfiguration::new(3, 3, 2),
        CodecConfiguration::new(4, 2, 1),
        CodecConfiguration::new(4, 3, 2),
        CodecConfiguration::new(4, 4, 0),
        CodecConfiguration::new(5, 2, 1),
        CodecConfiguration::new(5, 2, 4),
        CodecConfiguration::new(5, 3, 0),
        CodecConfiguration::new(5, 3, 1),
        CodecConfiguration::new(5, 3, 2),
        CodecConfiguration::new(5, 3, 3),
        CodecConfiguration::new(5, 3, 4),
        CodecConfiguration::new(5, 4, 1),
        CodecConfiguration::new(6, 2, 1),
        CodecConfiguration::new(6, 3, 2),
        CodecConfiguration::new(6, 4, 1),
        CodecConfiguration::new(6, 4, 2),
        CodecConfiguration::new(6, 4, 3),
        CodecConfiguration::new(6, 4, 4),
        CodecConfiguration::new(7, 3, 1),
        CodecConfiguration::new(7, 7, 1),
        CodecConfiguration::new(9, 20, 0),
        CodecConfiguration::new(10, 2, 0),
        CodecConfiguration::new(10, 2, 1),
        CodecConfiguration::new(10, 2, 2),
        CodecConfiguration::new(10, 2, 4),
        CodecConfiguration::new(14, 10, 0),
        CodecConfiguration::new(10, 20, 0),
    ]);
    configs.sort_unstable();
    configs.dedup();
    configs
}
