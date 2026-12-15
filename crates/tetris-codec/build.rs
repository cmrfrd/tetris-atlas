//! Generates the decision table of every supported codec configuration.
//!
//! For each entry of `generator/codec_configuration.rs` this script builds the
//! configuration's decision graph and writes it as a binary table under `OUT_DIR`. It
//! then writes `codec-tables.rs`, a catalogue the library includes to embed the tables.
//!
//! The modules below are shared with the library by path: `limits` and `table_format`
//! are part of the library, and `generator` is compiled into its unit tests.

#[path = "generator/mod.rs"]
mod generator;
#[path = "src/limits.rs"]
mod limits;
#[path = "src/table_format.rs"]
#[allow(
    dead_code,
    reason = "The build script uses only the writer half of this shared module"
)]
mod table_format;

use anyhow::{Context, Result};
use generator::{CodecConfiguration, SUPPORTED_CONFIGURATIONS};
use std::{
    env,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

/// Directory under `OUT_DIR` that holds one table file per configuration.
const TABLE_DIRECTORY: &str = "tables";

/// Builds one configuration's decision graph and serializes it as a binary table.
fn generate_table(configuration: CodecConfiguration) -> Result<Vec<u8>> {
    let graph = generator::build_graph(configuration)?;
    Ok(table_format::encode(
        configuration.cols,
        configuration.rows,
        configuration.max_holes,
        graph.root,
        graph.board_count,
        &graph.nodes,
    ))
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
    for input in [
        "build.rs",
        "generator",
        "src/limits.rs",
        "src/table_format.rs",
    ] {
        println!("cargo::rerun-if-changed={input}");
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").context("Cargo did not supply OUT_DIR")?);
    let tables = out.join(TABLE_DIRECTORY);
    fs::create_dir_all(&tables).context("create codec table directory")?;

    // The catalogue invokes `register_tables!` with one entry per configuration.
    let mut catalogue = String::from("register_tables! {\n");
    let mut report = String::from("columns\trows\tholes\tseconds\tbytes\n");
    for &configuration in SUPPORTED_CONFIGURATIONS {
        let CodecConfiguration {
            cols,
            rows,
            max_holes,
        } = configuration;

        let start = Instant::now();
        let table = generate_table(configuration).with_context(|| {
            format!(
                "generate codec table for {cols} columns, height cap {rows}, hole cap {max_holes}"
            )
        })?;
        let seconds = start.elapsed().as_secs_f64();
        write_if_changed(&tables.join(format!("{configuration}.bin")), &table)?;

        writeln!(
            catalogue,
            "    c{cols}_r{rows}_h{max_holes}({cols}, {rows}, {max_holes}) \
             => \"/{TABLE_DIRECTORY}/{configuration}.bin\","
        )?;
        writeln!(
            report,
            "{cols}\t{rows}\t{max_holes}\t{seconds:.6}\t{}",
            table.len()
        )?;
    }
    catalogue.push_str("}\n");

    write_if_changed(&out.join("codec-tables.rs"), catalogue.as_bytes())?;
    fs::write(out.join("codec-build.tsv"), report).context("write codec build measurements")?;
    Ok(())
}
