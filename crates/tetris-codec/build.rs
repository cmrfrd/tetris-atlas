//! Builds the routine codec configurations natively and reuses content-checked source.

#[path = "codegen/cache.rs"]
mod cache;
#[path = "codegen/configurations.rs"]
mod configurations;
#[path = "src/construction.rs"]
mod construction;
#[path = "src/packing.rs"]
mod packing;

use anyhow::{Context, Result, ensure};
use construction::{Diagram, build, capacity, occupancy_modulus, slots};
use std::{env, fmt::Write, fs, path::PathBuf, time::Instant};

/// Emits the original packed records and traversal accelerators for one graph.
fn emit<const N: usize>(
    graph: &Diagram<N>,
    cols: usize,
    rows: usize,
    holes: usize,
) -> Result<String> {
    let nodes = &graph.nodes[..graph.len];
    let kind = match packing::storage_kind(graph.len, graph.count) {
        0 => "Small",
        1 => "Medium",
        _ => "Wide",
    };
    let mut source = String::new();
    writeln!(source, "pub(super) const COUNT: u64 = {};", graph.count)?;
    writeln!(
        source,
        "pub(super) const TABLES: &crate::Tables = &crate::Tables {{ holes: {holes}, root: {}, count: {},",
        graph.root, graph.count
    )?;
    writeln!(source, "nodes: crate::board::Nodes::{kind}(&[")?;
    for &node in nodes {
        // Reuse the fallback's exact packing assertions and conversions.
        let (zero, one, weight) = match kind {
            "Small" => {
                let packed = packing::small::<1>(&[node])[0];
                (
                    u32::from(packed.zero),
                    u32::from(packed.one),
                    u64::from(packed.weight),
                )
            }
            "Medium" => {
                let packed = packing::medium::<1>(&[node])[0];
                (
                    u32::from(packed.zero),
                    u32::from(packed.one),
                    u64::from(packed.weight),
                )
            }
            _ => {
                let packed = packing::wide::<1>(&[node])[0];
                (packed.zero, packed.one, packed.weight)
            }
        };
        writeln!(
            source,
            "crate::packing::{kind}Node {{ zero: {zero}, one: {one}, weight: {weight} }},"
        )?;
    }
    source.push_str("]), levels: &[");
    if occupancy_modulus(cols) == 1 {
        for node in nodes {
            write!(source, "{},", packing::levels::<1>(&[*node])[0])?;
        }
    }
    source.push_str("], prefix: &[");

    // Preserve the original eight-bit encoding accelerator and its exact rank order.
    if occupancy_modulus(cols) > 1 && (packing::PREFIX_BITS..=64).contains(&(cols * rows)) {
        for jump in packing::prefix::<{ 1 << packing::PREFIX_BITS }>(nodes, graph.root) {
            writeln!(
                source,
                "crate::packing::PrefixJump {{ edge: {}, rank: {} }},",
                jump.edge, jump.rank
            )?;
        }
    }
    source.push_str("] };\n");
    Ok(source)
}

/// Runs the unchanged constructor in native code, keeping dimensions as runtime inputs.
fn generate<const N: usize, const M: usize, const OUT: usize>(
    cols: usize,
    rows: usize,
    holes: usize,
) -> Result<String> {
    let graph = build::<N, M, OUT>(cols, rows, holes);
    emit(&graph, cols, rows, holes)
}

/// Instantiates only the eight workspace sizes, rather than one builder per configuration.
fn dispatch(cols: usize, rows: usize, holes: usize) -> Result<String> {
    let size = capacity(cols, rows, holes);
    ensure!(
        slots(cols, rows, holes) == size * 2,
        "invalid unique-table capacity"
    );
    match size {
        8_192 => generate::<8_192, 16_384, 16_384>(cols, rows, holes),
        16_384 => generate::<16_384, 32_768, 32_768>(cols, rows, holes),
        32_768 => generate::<32_768, 65_536, 65_536>(cols, rows, holes),
        65_536 => generate::<65_536, 131_072, 131_072>(cols, rows, holes),
        131_072 => generate::<131_072, 262_144, 262_144>(cols, rows, holes),
        262_144 => generate::<262_144, 524_288, 524_288>(cols, rows, holes),
        524_288 => generate::<524_288, 1_048_576, 1_048_576>(cols, rows, holes),
        1_048_576 => generate::<1_048_576, 2_097_152, 2_097_152>(cols, rows, holes),
        _ => anyhow::bail!("unsupported workspace size {size}"),
    }
}

/// Generates or validates each independently linkable table and writes the const selector.
fn prepare() -> Result<()> {
    let out = PathBuf::from(env::var_os("OUT_DIR").context("Cargo did not supply OUT_DIR")?);
    let executable = fs::read(env::current_exe().context("locate codec generator")?)
        .context("fingerprint codec generator and linked rule dependencies")?;
    let key = cache::fingerprint(
        &executable,
        &[
            include_bytes!("build.rs"),
            include_bytes!("codegen/cache.rs"),
            include_bytes!("codegen/configurations.rs"),
            include_bytes!("src/construction.rs"),
            include_bytes!("src/packing.rs"),
        ],
    );
    let directory = out.join("cache").join(&key);
    fs::create_dir_all(&directory).context("create codec cache directory")?;

    let staged = out.join("tables");
    fs::create_dir_all(&staged).context("create verified compiler-input directory")?;

    let mut selector = String::new();
    let mut count_arms = String::new();
    let mut table_arms = String::new();
    let mut report = String::from("columns\trows\tholes\tcache_hit\tseconds\tbytes\n");
    for (cols, rows, holes) in configurations::registered() {
        let start = Instant::now();
        let name = format!("{cols}-{rows}-{holes}.rs");
        let path = directory.join(&name);
        let cached = cache::read(&path)?;
        let hit = cached.is_some();
        let source = if let Some(source) = cached {
            source
        } else {
            let source = dispatch(cols, rows, holes)
                .with_context(|| format!("generate codec {cols}/{rows}/{holes}"))?;
            cache::write(&path, &source)?;
            source
        };
        cache::stage(&staged.join(&name), &source)?;
        let module = format!("c{cols}_r{rows}_h{holes}");
        writeln!(
            selector,
            "mod {module} {{ include!(concat!(env!(\"OUT_DIR\"), \"/tables/{name}\")); }}"
        )?;
        writeln!(
            count_arms,
            "({cols}, {rows}, {holes}) => Some({module}::COUNT),"
        )?;
        writeln!(
            table_arms,
            "({cols}, {rows}, {holes}) => Some({module}::TABLES),"
        )?;
        writeln!(
            report,
            "{cols}\t{rows}\t{holes}\t{hit}\t{:.6}\t{}",
            start.elapsed().as_secs_f64(),
            source.len()
        )?;
    }
    for (name, ty, arms) in [
        ("count", "u64", count_arms),
        ("lookup", "&'static crate::Tables", table_arms),
    ] {
        writeln!(
            selector,
            "pub(super) const fn {name}(cols: usize, rows: usize, holes: usize) -> Option<{ty}> {{"
        )?;
        selector.push_str("if rows < 2 { return None; }\nlet max = cols * (rows - 1);\nlet holes = if holes < max { holes } else { max };\nmatch (cols, rows, holes) {\n");
        selector.push_str(&arms);
        selector.push_str("_ => None,\n}\n}\n");
    }
    cache::stage(&out.join("codec-tables.rs"), &selector).context("stage codec selector")?;
    fs::write(out.join("codec-build.tsv"), report).context("write codec build measurements")?;
    Ok(())
}

/// Gives the existing bounded fixed-array builder sufficient temporary stack space.
fn main() -> Result<()> {
    for input in [
        "build.rs",
        "codegen",
        "src/construction.rs",
        "src/packing.rs",
    ] {
        println!("cargo::rerun-if-changed={input}");
    }
    std::thread::Builder::new()
        .name("codec-generator".into())
        .stack_size(1024 * 1024 * 1024)
        .spawn(prepare)
        .context("start native codec generator")?
        .join()
        .map_err(|_| anyhow::anyhow!("native codec generator panicked"))?
}
