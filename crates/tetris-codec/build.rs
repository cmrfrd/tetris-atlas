//! Generates the decision table of every supported codec configuration.
//!
//! For each entry of `generator/codec_configuration.rs` this script builds the
//! configuration's decision graph and writes it as a table file under `OUT_DIR`. It
//! then writes `codec-tables.rs`, a catalogue the library includes to embed the tables.
//!
//! The modules below are shared with the library by path: `table_format` is part of the
//! library, and `generator` is compiled into its unit tests.

#[path = "generator/mod.rs"]
mod generator;
#[path = "src/table_format.rs"]
#[allow(
    dead_code,
    reason = "The build script writes tables and never reads them back"
)]
mod table_format;

use anyhow::{Context, Result, bail};
use generator::counted_graph::{self, ByteOrder, NodeKind};
use generator::{CodecConfiguration, SUPPORTED_CONFIGURATIONS};
use quote::{format_ident, quote};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

/// Directory under `OUT_DIR` that holds one table file per configuration.
const TABLE_DIRECTORY: &str = "tables";

/// Returns the byte order of the target the library is being compiled for.
///
/// This script runs on the build machine, whose own byte order can differ when
/// cross-compiling. Cargo reports the target's.
fn target_byte_order() -> Result<ByteOrder> {
    let order = env::var("CARGO_CFG_TARGET_ENDIAN")
        .context("Cargo did not supply CARGO_CFG_TARGET_ENDIAN")?;
    match order.as_str() {
        "little" => Ok(ByteOrder::Little),
        "big" => Ok(ByteOrder::Big),
        other => bail!("unknown target byte order `{other}`"),
    }
}

/// Writes a file unless it already holds `contents`.
///
/// Leaving an unchanged file alone keeps its timestamp, so the compiler does not
/// rebuild the library when a rerun of this script produces the same tables.
fn write_if_changed(path: &Path, contents: &[u8]) -> Result<()> {
    if fs::read(path).is_ok_and(|existing| existing == contents) {
        return Ok(());
    }
    fs::write(path, contents).with_context(|| format!("write {}", path.display()))
}

fn main() -> Result<()> {
    for input in ["build.rs", "generator", "src/table_format.rs"] {
        println!("cargo::rerun-if-changed={input}");
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").context("Cargo did not supply OUT_DIR")?);
    let tables = out.join(TABLE_DIRECTORY);
    fs::create_dir_all(&tables).context("create codec table directory")?;

    // The catalogue invokes `register_tables!` with one entry per configuration. A table
    // file holds only records, so the entry carries everything else about the table.
    let byte_order = target_byte_order()?;
    let mut entries = Vec::new();
    for &configuration in SUPPORTED_CONFIGURATIONS {
        let CodecConfiguration {
            cols,
            rows,
            max_holes,
        } = configuration;
        let cells = cols * rows;

        let graph = generator::build_graph(configuration);
        let table = counted_graph::encode(
            &graph.nodes,
            graph.root,
            graph.board_count,
            cells,
            byte_order,
        );
        write_if_changed(&tables.join(format!("{configuration}.bin")), &table)?;

        let module = format_ident!("c{cols}_r{rows}_h{max_holes}");
        let file = format!("/{TABLE_DIRECTORY}/{configuration}.bin");
        let root = graph.root;
        let board_count = graph.board_count;
        let occupancy_modulus = generator::admission_rules::occupancy_modulus(cols);
        let (kind, record) = match NodeKind::for_graph(graph.nodes.len(), board_count) {
            NodeKind::Narrow => (format_ident!("Narrow"), format_ident!("NarrowNode")),
            NodeKind::Wide => (format_ident!("Wide"), format_ident!("WideNode")),
        };
        let node_count = graph.nodes.len();
        let prefix_jumps = usize::from(counted_graph::has_prefix_jumps(cells));

        entries.push(quote! {
            #module(#cols, #rows, #max_holes) => {
                file: #file,
                root: #root,
                board_count: #board_count,
                occupancy_modulus: #occupancy_modulus,
                nodes: #kind[#record; #node_count],
                prefix_jumps: #prefix_jumps,
            },
        });
    }

    let catalogue = quote! {
        register_tables! {
            #(#entries)*
        }
    };
    write_if_changed(
        &out.join("codec-tables.rs"),
        catalogue.to_string().as_bytes(),
    )
}
