//! Build-time generation of each supported configuration's decision graph.
//!
//! The build script compiles this module to write the tables the library embeds. The
//! library itself never runs it: only its unit tests compile it, to compare the
//! embedded tables with freshly built graphs.
//!
//! A graph is built in three steps, one module each:
//!
//! 1. `decision_diagram` is a general engine for Boolean functions.
//! 2. `admission_rules` uses it to express which boards a configuration admits.
//! 3. `counted_graph` converts the result into table nodes with board counts.

mod admission_rules;
pub(crate) mod cache;
mod codec_configuration;
mod counted_graph;
mod decision_diagram;

pub(crate) use codec_configuration::{CodecConfiguration, SUPPORTED_CONFIGURATIONS};
pub(crate) use counted_graph::CountedGraph;

/// Builds the decision graph of one configuration.
///
/// # Panics
///
/// Panics if the configuration is outside the codec's limits or its board count does
/// not fit `u64`.
pub(crate) fn build_graph(configuration: CodecConfiguration) -> CountedGraph {
    configuration.assert_within_limits();
    let (diagram, boards) = admission_rules::admitted_boards(configuration);
    CountedGraph::new(&diagram, boards, configuration.cols, configuration.rows)
}
