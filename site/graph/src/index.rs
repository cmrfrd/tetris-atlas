//! Make exact states addressable without copying the graph. Each depth has
//! a fixed row width and is sorted by (bag, physical board). Store one
//! directory entry per page, and one run per bag at that depth.
use crate::layer::{CELL_CLASSES, CELL_STEP, KEY_BYTES, RowLayout};
use crate::policy::{COLUMNS, FAMILY_DIGEST, FULL, PIECE_CELLS};
use crate::walk;
use anyhow::{Context, Result, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

const PAGE_ROWS: usize = 1024;
const PAGE_ENTRY_BYTES: usize = KEY_BYTES + 32;
const MAX_DIRECTORY_BYTES: usize = 1 << 20;
const GROUPS: usize = FULL as usize * CELL_CLASSES;
const FORMAT: &str = "atlas/1";

/// A contiguous part of one layer. Row numbers restart at each depth.
/// Page numbers span the entire directory.
struct Run {
    partition: usize,
    depth: usize,
    first_row: usize,
    row_count: usize,
    first_page: usize,
}

impl Run {
    fn page_count(&self) -> usize {
        self.row_count.div_ceil(PAGE_ROWS)
    }
}

#[derive(Default)]
struct Directory {
    rows: usize,
    pages: usize,
    draws: usize,
    runs: Vec<Run>,
}

impl Directory {
    fn append(&mut self, root: &Path, depth: usize, out: &mut impl Write) -> Result<()> {
        let RowLayout { replies, stride } = RowLayout::at_depth(depth);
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
                bag <= FULL && bag.count_ones() as usize == replies,
                "invalid bag"
            );
            ensure!(previous.is_none_or(|p| key > p), "unsorted keys");
            previous = Some(key);
            if mask != 0 && bag != mask {
                self.finish(out, depth, offset, mask, count, &buffer[..start])?;
                // The new run's first row is already in the buffer. At an
                // exact page boundary it is already at offset zero.
                buffer.copy_within(start..start + stride, 0);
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
        self.draws += bytes / stride * replies;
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
        let residue = depth * PIECE_CELLS as usize % COLUMNS;
        let partition = residue / CELL_STEP * FULL as usize + mask as usize - 1;
        ensure!(partition < GROUPS);
        let run = Run {
            partition,
            depth,
            first_row: offset,
            row_count: count,
            first_page: self.pages,
        };
        self.pages += run.page_count();
        self.runs.push(run);
        Ok(())
    }

    fn manifest(&self, path: &Path, complete: bool) -> Result<Vec<u8>> {
        let mut pages = File::open(path)?;
        ensure!(usize::try_from(pages.metadata()?.len())? == self.pages * PAGE_ENTRY_BYTES);

        // Runs follow the append order of the pages file. Read back one
        // directory at a time and pair its digest with the same wire record.
        let mut entries = Vec::new();
        let mut runs = Vec::with_capacity(self.runs.len());
        let mut hashes = Vec::with_capacity(self.runs.len());
        for run in &self.runs {
            let size = run.page_count() * PAGE_ENTRY_BYTES;
            ensure!(
                size <= MAX_DIRECTORY_BYTES,
                "group directory exceeds browser limit"
            );
            entries.resize(size, 0);
            pages.read_exact(&mut entries)?;
            hashes.push(format!("{:x}", Sha256::digest(&entries)));
            runs.push([
                run.partition,
                run.depth,
                run.first_row,
                run.row_count,
                run.first_page,
            ]);
        }

        let manifest = json!({
            "format": FORMAT, "family": FAMILY_DIGEST, "complete": complete,
            "nodes": self.rows, "edges": self.draws, "pageRows": PAGE_ROWS,
            "runs": runs, "hashes": hashes
        });
        Ok(serde_json::to_vec(&manifest)?)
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
    let manifest = directory.manifest(&tmp, expected.is_some())?;
    fs::write(root.join("index.partial"), manifest)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_checks_directory_length_and_read_budget() -> Result<()> {
        let path = std::env::temp_dir().join(format!("atlas-pages-{}", std::process::id()));
        let pages = File::create_new(&path)?;
        let max_pages = MAX_DIRECTORY_BYTES / PAGE_ENTRY_BYTES;
        let mut directory = Directory {
            pages: max_pages,
            runs: vec![Run {
                partition: 316,
                depth: 1,
                first_row: 0,
                row_count: max_pages * PAGE_ROWS,
                first_page: 0,
            }],
            ..Directory::default()
        };
        let size = (max_pages * PAGE_ENTRY_BYTES) as u64;
        for length in [size - 1, size + 1] {
            pages.set_len(length)?;
            assert!(directory.manifest(&path, false).is_err());
        }
        pages.set_len(size)?;
        directory.manifest(&path, false)?;

        directory.runs[0].row_count += 1;
        directory.pages += 1;
        pages.set_len(size + PAGE_ENTRY_BYTES as u64)?;
        let error = directory.manifest(&path, false).unwrap_err();
        assert!(error.to_string().contains("browser limit"));
        drop(pages);
        fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn every_page_keeps_its_first_key_and_exact_reply_bytes() -> Result<()> {
        let root = std::env::temp_dir().join(format!("atlas-rows-{}", std::process::id()));
        fs::create_dir(&root)?;
        let result = check_page_bytes(&root);
        fs::remove_dir_all(&root)?;
        result
    }

    fn check_page_bytes(root: &Path) -> Result<()> {
        const REPLIES: usize = 6;
        const STRIDE: usize = KEY_BYTES + REPLIES;
        // Each mask gets a fresh page even if the previous page has spare room.
        // Nonzero replies catch a key-only copy at the start of a run.
        let mut layer = Vec::new();
        let mut expected = Vec::new();
        for (bag, rows) in [
            (63_u128, 1),
            (95, PAGE_ROWS - 1),
            (111, PAGE_ROWS),
            (119, PAGE_ROWS + 1),
            (123, 2 * PAGE_ROWS),
            (125, 2 * PAGE_ROWS + 2),
            (126, 1),
        ] {
            let start = layer.len();
            for row in 0..rows {
                let key = (bag << 120) | row as u128;
                layer.extend(key.to_le_bytes());
                layer.extend([bag as u8, row as u8, 2, 3, 4, 5]);
            }
            for page in layer[start..].chunks(PAGE_ROWS * STRIDE) {
                expected.extend_from_slice(&page[..KEY_BYTES]);
                expected.extend(Sha256::digest(page));
            }
        }
        fs::write(root.join("layer-1"), &layer)?;
        let mut directory = Directory::default();
        let mut actual = Vec::new();
        directory.append(root, 1, &mut actual)?;
        assert_eq!(actual, expected);
        assert_eq!(directory.rows, layer.len() / STRIDE);
        assert_eq!(directory.draws, directory.rows * REPLIES);
        assert_eq!(directory.runs.len(), 7);
        Ok(())
    }

    #[test]
    fn preview_preserves_page_and_run_boundaries() -> Result<()> {
        let root = std::env::temp_dir().join(format!("atlas-runs-{}", std::process::id()));
        fs::create_dir(&root)?;
        let result = check_preview(&root);
        fs::remove_dir_all(&root)?;
        result
    }

    fn check_preview(root: &Path) -> Result<()> {
        assert!(build(root, Some(0)).is_err());
        let mut first = [0; 23];
        first[15..].copy_from_slice(&[127, 0, 9, 26, 43, 77, 94, 128]);
        fs::write(root.join("layer-0"), first)?;

        // Sorted synthetic keys. Switch bags on an exact page boundary,
        // after one extra row, and finally end on a one-row run.
        let mut layer = Vec::new();
        for (bag, rows) in [(63_u128, 1024), (95, 1025), (111, 1)] {
            for row in 0..rows {
                layer.extend(((bag << 120) | row).to_le_bytes());
                layer.extend([0; 6]);
            }
        }
        fs::write(root.join("layer-1"), &layer)?;
        build(root, Some(2))?;

        let manifest = fs::read(root.join("index.json"))?;
        let pages = fs::read(root.join("pages"))?;
        let parsed: serde_json::Value = serde_json::from_slice(&manifest)?;
        assert_eq!(
            parsed["runs"],
            json!([
                [126, 0, 0, 1, 0],
                [316, 1, 0, 1024, 1],
                [348, 1, 1024, 1025, 2],
                [364, 1, 2049, 1, 4]
            ])
        );
        // Byte-for-byte compatibility with the original atlas/1 writer.
        assert_eq!(
            format!("{:x}", Sha256::digest(&manifest)),
            "2df75c180b94f4d353b6636b67ac2a790797c2833aa5861fb963fd8ae64ed4a0"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&pages)),
            "ca311807711edbe4876680b408f65593ca371c52c1e12b81bf40501ba827634d"
        );

        // A failed re-index must leave both published files unchanged.
        let mut invalid_bag = [0; 22];
        invalid_bag[15] = 159; // Six pieces, but the high bit is outside the bag.
        for bad in [
            &layer[..21],
            &[0; 22],
            &invalid_bag,
            &layer[..22].repeat(2),
            &layer[..44].repeat(2),
        ] {
            fs::write(root.join("layer-1"), bad)?;
            assert!(build(root, Some(2)).is_err());
            assert_eq!(fs::read(root.join("index.json"))?, manifest);
            assert_eq!(fs::read(root.join("pages"))?, pages);
        }
        Ok(())
    }
}
