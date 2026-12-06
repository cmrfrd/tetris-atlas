//! Builds the routine codec configurations natively and reuses content-checked output.

#[path = "src/binary_table.rs"]
#[allow(
    dead_code,
    reason = "The build script uses the writer from this shared module"
)]
mod binary_table;
#[path = "codegen/cache.rs"]
mod cache;
#[path = "codegen/codec_configuration.rs"]
mod codec_configuration;
#[path = "codegen/construction.rs"]
mod construction;
#[path = "src/limits.rs"]
mod limits;
#[path = "src/packing.rs"]
mod packing;

use anyhow::{Context, Result};
use codec_configuration::{CONSTRUCTION_STACK_BYTES, CodecConfiguration};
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

/// Encodes the live records for one registered configuration.
fn generate_table(configuration: CodecConfiguration) -> Result<Vec<u8>> {
    configuration.with_graph(|graph| {
        Ok(binary_table::encode(
            u8::try_from(configuration.cols)?,
            u8::try_from(configuration.rows)?,
            u16::try_from(configuration.max_holes)?,
            graph.root,
            graph.count,
            graph.nodes,
        )?)
    })
}

fn table_catalogue(configurations: &[CodecConfiguration], cache_key: &str) -> Result<String> {
    let mut source = String::from("register_tables! {\n");
    for &configuration in configurations {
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

/// Generates or validates each independently linkable table and writes the catalogue.
fn generate_tables() -> Result<()> {
    let out = PathBuf::from(env::var_os("OUT_DIR").context("Cargo did not supply OUT_DIR")?);
    let executable_path = env::current_exe().context("locate codec generator")?;
    let generator_modified = fs::metadata(&executable_path)
        .and_then(|metadata| metadata.modified())
        .context("read codec generator timestamp")?;
    let executable = fs::read(executable_path).context("read compiled codec generator")?;
    let key = cache::digest(&executable);
    let directory = out.join("cache").join(&key);
    fs::create_dir_all(&directory).context("create codec cache directory")?;

    let configurations = codec_configuration::registered();
    let mut report = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .from_writer(Vec::new());
    for &configuration in &configurations {
        let start = Instant::now();
        let filename = format!("{configuration}.bin");
        let path = directory.join(&filename);
        println!("cargo::rerun-if-changed={}", path.display());
        println!(
            "cargo::rerun-if-changed={}",
            path.with_extension(cache::CHECKSUM_EXTENSION).display()
        );
        let cached = cache::verified_size(&path)?;
        let hit = cached.is_some();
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
            cache_hit: hit,
            seconds: format!("{:.6}", start.elapsed().as_secs_f64()),
            bytes: size,
        })?;
    }
    let catalogue = table_catalogue(&configurations, &key)?;
    cache::stage(&out.join("codec-tables.rs"), catalogue.as_bytes())
        .context("stage codec table catalogue")?;
    let report = report
        .into_inner()
        .context("finish codec build measurements")?;
    fs::write(out.join("codec-build.tsv"), report).context("write codec build measurements")?;
    Ok(())
}

/// Gives the existing bounded fixed-array builder sufficient temporary stack space.
fn main() -> Result<()> {
    for input in [
        "build.rs",
        "codegen",
        "src/binary_table.rs",
        "src/limits.rs",
        "src/packing.rs",
    ] {
        println!("cargo::rerun-if-changed={input}");
    }
    std::thread::Builder::new()
        .name("codec-generator".into())
        .stack_size(CONSTRUCTION_STACK_BYTES)
        .spawn(generate_tables)
        .context("start native codec generator")?
        .join()
        .map_err(|_| anyhow::anyhow!("native codec generator panicked"))?
}
