//! Build-time generation of each supported configuration's decision graph.
//!
//! The build script compiles this module to write the tables the library embeds. The
//! library itself never runs it: only its unit tests compile it, to compare the
//! embedded tables with freshly built graphs.
//!
//! A table is produced in four steps, one module each:
//!
//! 1. `decision_diagram` is a general engine for Boolean functions.
//! 2. `admission_rules` uses it to express which boards a configuration admits.
//! 3. `counted_graph` converts the result into table nodes with board counts.
//! 4. `table_writer` serializes those nodes as the file the library embeds.

pub(crate) mod admission_rules;
mod codec_configuration;
mod counted_graph;
mod decision_diagram;
pub(crate) mod table_writer;

pub(crate) use codec_configuration::{CodecConfiguration, SUPPORTED_CONFIGURATIONS};
pub(crate) use counted_graph::CountedGraph;

/// Builds the decision graph of one configuration.
///
/// # Panics
///
/// Panics if the configuration admits more boards than a `u64` ID can number, or if a
/// piece shape of the canonical engine breaks an assumption the admission rules rely on.
/// The build script generates every table, so either stops the build.
pub(crate) fn build_graph(configuration: CodecConfiguration) -> CountedGraph {
    let (diagram, boards) = admission_rules::admitted_boards(configuration);
    CountedGraph::new(&diagram, boards, configuration)
}
