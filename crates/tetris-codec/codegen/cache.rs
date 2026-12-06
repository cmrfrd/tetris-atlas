//! Content-checked generated-file cache under Cargo's private output directory.

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{ErrorKind, Write},
    path::Path,
    time::SystemTime,
};
use tempfile::NamedTempFile;

pub const CHECKSUM_EXTENSION: &str = "sha256";

/// Returns a stable hexadecimal digest of the supplied bytes.
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Returns the size of a blob whose bytes match its recorded digest.
/// Missing or partially written entries are cache misses and can be regenerated.
pub fn verified_size(path: &Path) -> Result<Option<usize>> {
    let Some(contents) = read_if_exists(path)? else {
        return Ok(None);
    };
    let Some(checksum) = read_if_exists(&path.with_extension(CHECKSUM_EXTENSION))? else {
        return Ok(None);
    };

    if checksum != digest(&contents).as_bytes() {
        return Ok(None);
    }

    Ok(Some(contents.len()))
}

/// Writes a compiler input only when its contents change.
pub fn stage(path: &Path, contents: &[u8]) -> Result<()> {
    if read_if_exists(path)?.as_deref() == Some(contents) {
        return Ok(());
    }
    replace(path, contents, None)
}

/// Publishes data before its checksum, so interrupted writes cannot validate stale data.
pub fn write(path: &Path, contents: &[u8], generator_modified: SystemTime) -> Result<()> {
    // These files are immutable for a generator fingerprint. A write-time timestamp
    // would make Cargo rerun the generator on the next unchanged build.
    let modified = Some(generator_modified);
    replace(path, contents, modified)?;
    replace(
        &path.with_extension(CHECKSUM_EXTENSION),
        digest(contents).as_bytes(),
        modified,
    )
}

fn read_if_exists(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

/// Replaces a file through a temporary sibling on the same filesystem.
fn replace(path: &Path, bytes: &[u8], modified: Option<SystemTime>) -> Result<()> {
    let parent = path.parent().context("cache file must have a parent")?;
    let mut temporary = NamedTempFile::new_in(parent)
        .with_context(|| format!("create temporary file for {}", path.display()))?;
    temporary
        .write_all(bytes)
        .with_context(|| format!("write temporary file for {}", path.display()))?;
    if let Some(modified) = modified {
        temporary
            .as_file()
            .set_modified(modified)
            .with_context(|| format!("set timestamp for {}", path.display()))?;
    }
    temporary
        .persist(path)
        .with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CHECKSUM_EXTENSION, stage, verified_size, write};
    use std::{fs, time::SystemTime};

    const GENERATOR_MODIFIED: SystemTime = SystemTime::UNIX_EPOCH;

    #[test]
    fn valid_tables_and_checksums_keep_the_generator_timestamp() {
        let directory = tempfile::tempdir().expect("create cache test directory");
        let path = directory.path().join("table.bin");
        assert_eq!(verified_size(&path).expect("read absent cache"), None);

        write(&path, b"first graph", GENERATOR_MODIFIED).expect("publish graph");
        assert_eq!(
            verified_size(&path).expect("read valid graph"),
            Some(b"first graph".len())
        );
        for published in [&path, &path.with_extension(CHECKSUM_EXTENSION)] {
            assert_eq!(
                fs::metadata(published)
                    .expect("inspect published file")
                    .modified()
                    .expect("read published timestamp"),
                GENERATOR_MODIFIED,
            );
        }
        write(&path, b"replacement graph", GENERATOR_MODIFIED).expect("replace graph");
        assert_eq!(
            verified_size(&path).expect("read replacement"),
            Some(b"replacement graph".len())
        );
    }

    #[test]
    fn staging_preserves_the_timestamp_of_unchanged_bytes() {
        let directory = tempfile::tempdir().expect("create cache test directory");
        let staged = directory.path().join("compiler-input.rs");
        stage(&staged, b"first graph").expect("stage verified bytes");
        fs::File::options()
            .write(true)
            .open(&staged)
            .expect("open staged source")
            .set_modified(GENERATOR_MODIFIED)
            .expect("mark staged source timestamp");
        stage(&staged, b"first graph").expect("reuse staged source");
        assert_eq!(
            fs::metadata(&staged)
                .expect("inspect staged source")
                .modified()
                .expect("read staged timestamp"),
            GENERATOR_MODIFIED
        );
        stage(&staged, b"new graph").expect("replace staged source");
        assert_eq!(
            fs::read_to_string(&staged).expect("read updated compiler input"),
            "new graph"
        );
    }

    #[test]
    fn corrupted_or_incomplete_entries_are_regenerated() {
        let directory = tempfile::tempdir().expect("create cache test directory");
        let path = directory.path().join("table.bin");
        write(&path, b"good graph", GENERATOR_MODIFIED).expect("publish graph");
        fs::write(&path, "evil graph").expect("corrupt graph");
        assert_eq!(verified_size(&path).expect("reject corrupt graph"), None);

        write(&path, b"good graph", GENERATOR_MODIFIED).expect("repair graph");
        fs::remove_file(path.with_extension(CHECKSUM_EXTENSION))
            .expect("interrupt cache publication");
        assert_eq!(verified_size(&path).expect("reject incomplete graph"), None);
    }
}
