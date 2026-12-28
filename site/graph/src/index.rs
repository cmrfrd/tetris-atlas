//! Make exact states addressable without copying the graph. Each depth has
//! a fixed row width and is sorted by (bag, physical board). Store one
//! directory entry per page, and a range of pages per bag at that depth.
use crate::policy::{FAMILY_DIGEST, FULL};
use crate::walk::{self, KEY_BYTES};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

const PAGE_ROWS: usize = 1024;
const DIGEST_BYTES: usize = 32;
const GROUPS: usize = FULL as usize * 5;
const FORMAT: &str = "atlas/1";

#[derive(Default)]
struct Directory {
    rows: usize,
    pages: usize,
    draws: usize,
    groups: Vec<serde_json::Value>,
}

impl Directory {
    fn append(&mut self, root: &Path, depth: usize, out: &mut impl Write) -> Result<()> {
        let choices = 7 - depth % 7;
        let stride = KEY_BYTES + choices;
        let layer = File::open(root.join(format!("layer-{depth}")))?;
        let bytes = usize::try_from(layer.metadata()?.len())?;
        ensure!(
            bytes.is_multiple_of(stride) && bytes != 0,
            "invalid layer length"
        );
        let mut input = BufReader::with_capacity(128 * 1024, layer);
        let mut buffer = vec![0; stride * PAGE_ROWS];
        let mut previous = None;
        let mut offset = 0;
        let mut count = 0;
        let mut mask = 0;

        // The mask is the most significant byte. A page never straddles
        // masks, so a page read after a directory lookup stays contiguous.
        for _ in 0..bytes / stride {
            let start = (count % PAGE_ROWS) * stride;
            let row = &mut buffer[start..start + stride];
            input.read_exact(row)?;
            let key = u128::from_le_bytes(row[..KEY_BYTES].try_into()?);
            let bag = row[KEY_BYTES - 1];
            ensure!(
                bag <= FULL && bag.count_ones() as usize == choices,
                "invalid bag"
            );
            ensure!(previous.is_none_or(|p| key > p), "unsorted keys");
            previous = Some(key);
            if mask != 0 && bag != mask {
                let saved = row.to_vec();
                self.finish(out, depth, offset, mask, count, &buffer[..start])?;
                buffer[..stride].copy_from_slice(&saved);
                offset += count;
                count = 0;
            }
            mask = bag;
            count += 1;
            if count.is_multiple_of(PAGE_ROWS) {
                page(out, &buffer)?;
            }
        }
        self.finish(
            out,
            depth,
            offset,
            mask,
            count,
            &buffer[..count % PAGE_ROWS * stride],
        )?;
        self.rows += bytes / stride;
        self.draws += bytes / stride * choices;
        Ok(())
    }

    fn finish(
        &mut self,
        out: &mut impl Write,
        depth: usize,
        offset: usize,
        mask: u8,
        count: usize,
        last: &[u8],
    ) -> Result<()> {
        if !last.is_empty() {
            page(out, last)?;
        }
        let id = depth * 4 % 10 / 2 * FULL as usize + mask as usize - 1;
        ensure!(id < GROUPS);
        self.groups
            .push(json!([id, depth, offset, count, self.pages]));
        self.pages += count.div_ceil(PAGE_ROWS);
        Ok(())
    }
}

fn page(out: &mut impl Write, bytes: &[u8]) -> Result<()> {
    out.write_all(&bytes[..KEY_BYTES])?;
    out.write_all(&Sha256::digest(bytes))?;
    Ok(())
}

pub fn build(root: &Path, preview: Option<usize>) -> Result<()> {
    let mut directory = Directory::default();
    let (layers, expected) = if let Some(n) = preview {
        ensure!(
            !root.join("complete").exists(),
            "cannot replace a completed graph with a preview"
        );
        (n, None)
    } else {
        let checked = walk::check(root)?;
        (checked.layers, Some(checked))
    };
    ensure!(layers > 0);
    let tmp = root.join("pages.partial");
    let mut pages = BufWriter::new(File::create(&tmp)?);
    for i in 0..layers {
        directory
            .append(root, i, &mut pages)
            .with_context(|| format!("indexing layer {i}"))?;
    }
    pages.flush()?;
    drop(pages);
    if let Some(ref counts) = expected {
        ensure!(
            counts.nodes == directory.rows && counts.edges == directory.draws,
            "completion counts differ"
        );
    }
    let ranges = fs::read(&tmp)?;
    ensure!(ranges.len() == directory.pages * (KEY_BYTES + DIGEST_BYTES));
    let mut hashes = Vec::new();
    for group in &directory.groups {
        let first = group[4].as_u64().context("no page")? as usize;
        let count = group[3].as_u64().context("no rows")? as usize;
        let size = KEY_BYTES + DIGEST_BYTES;
        let entries = &ranges[first * size..(first + count.div_ceil(PAGE_ROWS)) * size];
        ensure!(
            entries.len() <= 1 << 20,
            "group directory exceeds browser limit"
        );
        hashes.push(format!("{:x}", Sha256::digest(entries)));
    }
    let manifest = json!({
        "format": FORMAT, "family": FAMILY_DIGEST, "complete": expected.is_some(),
        "nodes": directory.rows, "edges": directory.draws, "pageRows": PAGE_ROWS,
        "runs": directory.groups, "hashes": hashes
    });
    fs::write(root.join("index.partial"), serde_json::to_vec(&manifest)?)?;
    fs::rename(tmp, root.join("pages"))?;
    fs::rename(root.join("index.partial"), root.join("index.json"))?;
    eprintln!(
        "indexed {} positions, {} moves, {} pages across {} layers, complete={}",
        directory.rows,
        directory.draws,
        directory.pages,
        layers,
        expected.is_some()
    );
    Ok(())
}
