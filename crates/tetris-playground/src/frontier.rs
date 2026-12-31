//! Worker ownership of RocksDB frontier keys, ordered by cost and then by hash.

use anyhow::{Context, Result};
use rocksdb::{
    AsColumnFamilyRef, MultiThreaded, OptimisticTransactionDB, ReadOptions,
    WriteBatchWithTransaction, WriteOptions,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tetris_game::TetrisBoard;

type Database = OptimisticTransactionDB<MultiThreaded>;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;
const KEY_BYTES: usize = 9;
const IDLE_DELAY: Duration = Duration::from_millis(100);
const HASH_BUCKETS: usize = 256;
const READ_AHEAD_BYTES: usize = 256 * 1024;

/// Persisted ordering: one priority byte followed by the big-endian FNV-style
/// hash. Mix whole columns in order, then the builder's bag or permutation tag.
#[must_use]
#[inline]
pub fn frontier_key(board: TetrisBoard<10, 20>, tag: u64) -> [u8; KEY_BYTES] {
    let mut hash = FNV_OFFSET;
    for &column in board.as_limbs() {
        hash = (hash ^ u64::from(column)).wrapping_mul(FNV_PRIME);
    }
    hash = (hash ^ tag).wrapping_mul(FNV_PRIME);
    let mut key = [0; KEY_BYTES];
    key[0] = u8::try_from(board.height() + board.total_holes()).unwrap_or(u8::MAX);
    key[1..].copy_from_slice(&hash.to_be_bytes());
    key
}

/// Half-open interval of the first hash byte, repeated at every cost.
#[derive(Debug, Clone, Copy)]
pub struct FrontierPartition {
    start: u8,
    end: u16,
}

impl FrontierPartition {
    /// Divide the entire hash byte among workers, including any remainder.
    pub fn split(workers: usize) -> impl Iterator<Item = Self> {
        assert!(
            (1..=HASH_BUCKETS).contains(&workers),
            "worker count must be in 1..=256"
        );
        let boundary = move |id| id * HASH_BUCKETS / workers;
        (0..workers).map(move |worker| Self {
            start: u8::try_from(boundary(worker)).expect("start is a hash byte"),
            end: u16::try_from(boundary(worker + 1)).expect("end is at most 256"),
        })
    }

    /// Commit the results and queue removals together. On failure leave this batch
    /// untouched and ask the other workers to stop after their current batch.
    pub fn run(
        self,
        db: &Database,
        cf: &impl AsColumnFamilyRef,
        limit: usize,
        stop: &AtomicBool,
        deleted: &AtomicU64,
        mut expand: impl FnMut(&mut WriteBatchWithTransaction<true>, &[u8]) -> Result<()>,
    ) -> Result<()> {
        assert!(limit > 0, "a worker batch must be nonempty");
        let mut opts = WriteOptions::default();
        // The frontier is rebuildable. A crash may lose unflushed batches.
        opts.disable_wal(true);
        opts.set_sync(false);
        let mut process_batch = || -> Result<usize> {
            let mut batch = WriteBatchWithTransaction::default();
            let count = self.scan(db, cf, limit, |key, value| {
                expand(&mut batch, value).with_context(|| format!("frontier key {key:?}"))?;
                batch.delete_cf(cf, key);
                Ok(())
            })?;
            if count > 0 {
                db.write_opt(batch, &opts)?;
            }
            Ok(count)
        };
        while !stop.load(Ordering::Acquire) {
            let count = process_batch().inspect_err(|_| stop.store(true, Ordering::Release))?;
            if count == 0 {
                std::thread::sleep(IDLE_DELAY);
            } else {
                deleted.fetch_add(count as u64, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Visit at most `limit` owned entries in priority order, borrowing the database buffers.
    /// A cost prefix precedes the hash, so each cost needs its own hash interval.
    fn scan(
        self,
        db: &Database,
        cf: &impl AsColumnFamilyRef,
        limit: usize,
        mut visit: impl FnMut(&[u8], &[u8]) -> Result<()>,
    ) -> Result<usize> {
        let mut opts = ReadOptions::default();
        opts.set_total_order_seek(true);
        opts.set_readahead_size(READ_AHEAD_BYTES);
        opts.fill_cache(false);
        opts.set_verify_checksums(false);
        let mut cursor = db.raw_iterator_cf_opt(cf, opts);
        cursor.seek_to_first();
        let mut seen = 0;
        while seen < limit {
            let Some((key, value)) = cursor.item() else {
                cursor.status()?;
                break;
            };
            let &[cost, bucket, ..] =
                <&[u8; KEY_BYTES]>::try_from(key).context("invalid frontier key length")?;
            if bucket < self.start {
                cursor.seek([cost, self.start]);
            } else if u16::from(bucket) >= self.end {
                let Some(next) = cost.checked_add(1) else {
                    break;
                };
                cursor.seek([next, self.start]);
            } else {
                visit(key, value)?;
                seen += 1;
                cursor.next();
            }
        }
        Ok(seen)
    }
}

/// A positive Bloom filter result without a value still needs an exact lookup.
pub fn lookup_exists(
    db: &Database,
    cf: &impl AsColumnFamilyRef,
    key: &[u8],
    opts: &ReadOptions,
) -> Result<bool> {
    match db.key_may_exist_cf_opt_value(cf, key, opts) {
        (false, _) => Ok(false),
        (true, Some(_)) => Ok(true),
        (true, None) => Ok(db.get_pinned_cf_opt(cf, key, opts)?.is_some()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitions_cover_every_hash_byte_once_for_all_worker_counts() {
        for workers in 1..=256 {
            let mut previous_end = 0;
            for (id, FrontierPartition { start, end }) in
                FrontierPartition::split(workers).enumerate()
            {
                assert_eq!(u16::from(start), previous_end);
                assert!(end > u16::from(start));
                assert_eq!(usize::from(end), (id + 1) * 256 / workers);
                previous_end = end;
            }
            assert_eq!(previous_end, 256);
        }
    }

    #[test]
    fn invalid_worker_counts_are_rejected() {
        for workers in [0, 257, usize::MAX] {
            assert!(std::panic::catch_unwind(|| FrontierPartition::split(workers)).is_err());
        }
    }

    fn database(path: &std::path::Path) -> Result<Database> {
        let mut options = rocksdb::Options::default();
        options.create_if_missing(true);
        options.create_missing_column_families(true);
        Ok(Database::open_cf(&options, path, ["frontier", "lookup"])?)
    }

    #[test]
    fn failed_batch_stops_workers_and_leaves_inputs_available_for_retry() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let db = database(temp.path())?;
        let cf = db.cf_handle("frontier").expect("test fixture");
        let lookup = db.cf_handle("lookup").expect("test fixture");
        let opts = ReadOptions::default();
        let partition = FrontierPartition::split(1).next().expect("test fixture");
        let stop = AtomicBool::new(false);
        let deleted = AtomicU64::new(0);
        for id in [0, 1] {
            db.put_cf(&cf, [id; 9], [id])?;
        }
        let fail = partition.run(&db, &cf, 2, &stop, &deleted, |batch, value| {
            batch.put_cf(&lookup, value, value);
            anyhow::ensure!(value != [1], "malformed state");
            Ok(())
        });
        assert!(format!("{:#}", fail.expect_err("invalid batch")).contains("malformed state"));
        assert!(stop.load(Ordering::Acquire));
        assert_eq!(deleted.load(Ordering::Relaxed), 0);
        for id in [0, 1] {
            assert_eq!(db.get_cf(&cf, [id; 9])?, Some(vec![id]));
            assert!(!lookup_exists(&db, &lookup, &[id], &opts)?);
        }

        stop.store(false, Ordering::Release);
        let mut next = 0;
        partition.run(&db, &cf, 1, &stop, &deleted, |batch, value| {
            assert_eq!(value, [next]);
            batch.put_cf(&lookup, value, value);
            next += 1;
            stop.store(next == 2, Ordering::Release);
            Ok(())
        })?;
        assert_eq!(deleted.load(Ordering::Relaxed), 2);
        db.flush_cf(&lookup)?;
        for id in [0, 1] {
            assert!(db.get_cf(&cf, [id; 9])?.is_none());
            assert!(lookup_exists(&db, &lookup, &[id], &opts)?);
        }
        Ok(())
    }

    #[test]
    fn malformed_key_lengths_fail_before_any_deletion() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let db = database(temp.path())?;
        let cf = db.cf_handle("frontier").expect("test fixture");
        let partition = FrontierPartition::split(1).next().expect("test fixture");
        for len in [0, 1, 2, 8, 10] {
            let key = vec![0; len];
            db.put_cf(&cf, &key, [1])?;
            let result = partition.scan(&db, &cf, 1, |_, _| panic!("invalid key visited"));
            assert!(result.is_err(), "length {len}");
            db.delete_cf(&cf, &key)?;
        }
        Ok(())
    }

    #[test]
    fn scans_own_disjoint_keys_at_each_cost_and_apply_the_limit_after_filtering() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let db = database(temp.path())?;
        let cf = db.cf_handle("frontier").expect("test column family");
        let mut keys = Vec::new();
        for cost in [0, 1, 13, 254, 255] {
            for hash in 0..=255 {
                let mut key = [255; 9];
                key[0] = cost;
                key[1] = hash;
                db.put_cf(&cf, key, key)?;
                keys.push(key);
            }
        }
        for workers in [3, 1, 16, 255, 256] {
            let mut all = Vec::new();
            for (id, partition) in FrontierPartition::split(workers).enumerate() {
                let owned = |hash: u8| {
                    (id * 256 / workers..(id + 1) * 256 / workers).contains(&usize::from(hash))
                };
                let mut actual = Vec::new();
                let count = partition.scan(&db, &cf, usize::MAX, |key, value| {
                    assert_eq!(key, value);
                    assert!(owned(key[1]), "worker {id} of {workers} read {key:?}");
                    actual.push(<[u8; 9]>::try_from(key)?);
                    Ok(())
                })?;
                assert_eq!(count, actual.len());
                let mut prefix = Vec::new();
                let n = partition.scan(&db, &cf, 3, |key, _| {
                    prefix.push(<[u8; 9]>::try_from(key)?);
                    Ok(())
                })?;
                assert_eq!(n, 3);
                assert_eq!(prefix, actual[..3]);
                all.extend(actual);
            }
            all.sort_unstable();
            assert_eq!(all, keys, "worker count {workers}");
        }
        Ok(())
    }
}
