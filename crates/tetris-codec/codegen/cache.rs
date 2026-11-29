//! Content-checked generated-source cache under Cargo's private output directory.

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

/// Returns a stable hexadecimal digest of the supplied bytes.
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Fingerprints the host generator and its source inputs, including linked engine changes.
pub fn fingerprint(executable: &[u8], sources: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for input in std::iter::once(executable).chain(sources.iter().copied()) {
        hash.update(input.len().to_le_bytes());
        hash.update(input);
    }
    format!("{:x}", hash.finalize())
}

/// Reads cached source only when its recorded digest still matches its contents.
/// Missing or partially written entries are cache misses and can be regenerated.
pub fn read(path: &Path) -> Result<Option<String>> {
    let source = match fs::read(path) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    };
    let checksum_path = path.with_extension("sha256");
    let checksum = match fs::read_to_string(&checksum_path) {
        Ok(checksum) => checksum,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("read {}", checksum_path.display()));
        }
    };

    if checksum != digest(&source) {
        return Ok(None);
    }

    String::from_utf8(source)
        .map(Some)
        .with_context(|| format!("decode cached Rust source {}", path.display()))
}

/// Stages verified source without changing its timestamp when the contents are unchanged.
pub fn stage(path: &Path, source: &str) -> Result<()> {
    match fs::read(path) {
        Ok(existing) if existing == source.as_bytes() => return Ok(()),
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    }
    replace(path, source.as_bytes())
}

/// Publishes source before its checksum, so interrupted writes cannot validate stale data.
pub fn write(path: &Path, source: &str) -> Result<()> {
    replace(path, source.as_bytes())?;
    replace(
        &path.with_extension("sha256"),
        digest(source.as_bytes()).as_bytes(),
    )
}

/// Replaces a file through a temporary sibling on the same filesystem.
fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&temporary, bytes).with_context(|| format!("write {}", temporary.display()))?;
    fs::rename(&temporary, path).with_context(|| format!("publish {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::{fingerprint, read, stage, write};
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Directory(PathBuf);

    impl Directory {
        /// Creates a distinct scratch directory for parallel cache tests.
        fn new() -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tetris-codec-cache-{}-{id}", std::process::id()));
            fs::create_dir(&path).expect("create cache test directory");
            Self(path)
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).expect("remove cache test directory");
        }
    }

    #[test]
    fn valid_source_round_trips_and_content_keys_change_with_inputs() {
        let directory = Directory::new();
        let path = directory.0.join("tables.rs");
        assert_eq!(read(&path).expect("read absent cache"), None);

        write(&path, "first graph").expect("publish graph");
        assert_eq!(
            read(&path).expect("read valid graph").as_deref(),
            Some("first graph")
        );
        assert_ne!(
            fingerprint(b"old generator", &[b"rules"]),
            fingerprint(b"new generator", &[b"rules"])
        );
        assert_ne!(
            fingerprint(b"generator", &[b"old rules"]),
            fingerprint(b"generator", &[b"new rules"])
        );
        assert_ne!(fingerprint(b"a", &[b"bc"]), fingerprint(b"ab", &[b"c"]));

        let staged = directory.0.join("compiler-input.rs");
        stage(&staged, "first graph").expect("stage verified source");
        fs::File::options()
            .write(true)
            .open(&staged)
            .expect("open staged source")
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .expect("mark staged source timestamp");
        stage(&staged, "first graph").expect("reuse staged source");
        assert_eq!(
            fs::metadata(&staged)
                .expect("inspect staged source")
                .modified()
                .expect("read staged timestamp"),
            std::time::SystemTime::UNIX_EPOCH
        );
        stage(&staged, "new graph").expect("replace staged source");
        assert_eq!(
            fs::read_to_string(&staged).expect("read updated compiler input"),
            "new graph"
        );

        write(&path, "replacement graph").expect("replace graph");
        assert_eq!(
            read(&path).expect("read replacement").as_deref(),
            Some("replacement graph")
        );
    }

    #[test]
    fn corrupted_or_incomplete_entries_are_regenerated() {
        let directory = Directory::new();
        let path = directory.0.join("tables.rs");
        write(&path, "good graph").expect("publish graph");
        fs::write(&path, "damaged graph").expect("corrupt graph");
        assert_eq!(read(&path).expect("reject corrupt graph"), None);

        write(&path, "good graph").expect("repair graph");
        fs::remove_file(path.with_extension("sha256")).expect("interrupt cache publication");
        assert_eq!(read(&path).expect("reject incomplete graph"), None);
    }
}
