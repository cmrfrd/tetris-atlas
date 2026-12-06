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
use generator::{CodecConfiguration, SUPPORTED_CONFIGURATIONS, cache};
use quote::{format_ident, quote};
use std::{env, fmt::Write, fs, path::PathBuf, time::Instant};

#[derive(serde::Serialize)]
struct BuildMeasurement {
    columns: usize,
    rows: usize,
    holes: usize,
    cache_hit: bool,
    seconds: String,
    bytes: usize,
}

/// Builds one configuration's decision graph and serializes it as a binary table.
fn generate_table(configuration: CodecConfiguration) -> Result<Vec<u8>> {
    let graph = generator::build_graph(configuration);
    Ok(table_format::encode(
        u8::try_from(configuration.cols)?,
        u8::try_from(configuration.rows)?,
        u16::try_from(configuration.max_holes)?,
        graph.root,
        graph.board_count,
        &graph.nodes,
    )?)
}

/// Writes the `register_tables!` invocation that tells the library where each table is.
fn table_catalogue(cache_key: &str) -> Result<String> {
    let mut source = String::from("register_tables! {\n");
    for &configuration in SUPPORTED_CONFIGURATIONS {
        let CodecConfiguration {
            cols,
            rows,
            max_holes,
        } = configuration;
        let module = format_ident!("c{cols}_r{rows}_h{max_holes}");
        let file = format!("/cache/{cache_key}/{configuration}.bin");
        let entry = quote! { #module(#cols, #rows, #max_holes) => #file, };
        writeln!(source, "    {entry}")?;
    }
    source.push_str("}\n");
    Ok(source)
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
    let executable_path = env::current_exe().context("locate codec generator")?;
    let generator_modified = fs::metadata(&executable_path)
        .and_then(|metadata| metadata.modified())
        .context("read codec generator timestamp")?;
    let executable = fs::read(executable_path).context("read compiled codec generator")?;
    let key = cache::digest(&executable);
    let directory = out.join("cache").join(&key);
    fs::create_dir_all(&directory).context("create codec cache directory")?;

    let mut report = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .from_writer(Vec::new());
    for &configuration in SUPPORTED_CONFIGURATIONS {
        let start = Instant::now();
        let path = directory.join(format!("{configuration}.bin"));
        println!("cargo::rerun-if-changed={}", path.display());
        println!(
            "cargo::rerun-if-changed={}",
            path.with_extension(cache::CHECKSUM_EXTENSION).display()
        );

        let cached = cache::verified_size(&path)?;
        let size = if let Some(size) = cached {
            size
        } else {
            let contents = generate_table(configuration)
                .with_context(|| format!("generate codec table {configuration}"))?;
            cache::write(&path, &contents, generator_modified)?;
            contents.len()
        };
        report.serialize(BuildMeasurement {
            columns: configuration.cols,
            rows: configuration.rows,
            holes: configuration.max_holes,
            cache_hit: cached.is_some(),
            seconds: format!("{:.6}", start.elapsed().as_secs_f64()),
            bytes: size,
        })?;
    }

    let catalogue = table_catalogue(&key)?;
    cache::stage(&out.join("codec-tables.rs"), catalogue.as_bytes())
        .context("stage codec table catalogue")?;
    let report = report
        .into_inner()
        .context("finish codec build measurements")?;
    fs::write(out.join("codec-build.tsv"), report).context("write codec build measurements")?;
    Ok(())
}
