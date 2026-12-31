#![feature(generic_const_exprs)]
#![feature(const_convert)]
#![feature(const_trait_impl)]
#![feature(impl_trait_in_bindings)]
#![feature(const_index)]
#![feature(const_cmp)]
//! # Tetris Atlas Builder — Known-Sequence (Bag-State) Edition
//!
//! The player sees the full ordered 7-piece bag before placing anything.
//! Atlas key = `(board, perm_index)`, value = `[placement_index; 7]`.
//!
//! For each (board, bag_permutation), beam search plans all 7 placements
//! looking ahead at the full sequence. The atlas stores the complete plan.

use clap::{Parser, Subcommand};
use rocksdb::{
    ColumnFamilyDescriptor, MultiThreaded, OptimisticTransactionDB, Options, ReadOptions,
};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tetris_game::{Major, StandardTetris, TetrisBoard, TetrisGameConfig, TetrisPieceBagState};
use tetris_playground::bags::{BAG_PERMUTATION_COUNT, BAG_PERMUTATIONS};
use tetris_playground::frontier::{FrontierPartition, lookup_exists};
use tetris_search::{BeamTetrisState, TetrisMultiBeamSearch, height_mse_beam_tetris_score};
use tetris_utils::repeat_idx_unroll;

// --- Beam Search Parameters ---
const N: usize = 8;
const TOP_N_PER_BEAM: usize = 64;
const BEAM_WIDTH: usize = 64;
const MAX_DEPTH: usize = 6;
const MAX_MOVES: usize = <tetris_game::TetrisPieceOrientation<10>>::TOTAL_NUM_ORIENTATIONS;

const fn filter_fn(state: &BeamTetrisState) -> bool {
    let height = state.0.board.height();
    let holes = state.0.board.total_holes();
    height <= 6 && holes <= 4
}

// --- Threading ---
const NUM_WORKERS: usize = 16;
const WORKER_FRONTIER_BATCH_SIZE: usize = 128;
const WORKER_STACK_BYTES: usize = 256 * 1024 * 1024;

// --- Persistence ---
const LOG_EVERY_SECS: u64 = 3;
const STATS_CSV_PATH: &str = "tetris_atlas_bagstate_stats.csv";
const BASE_SEED: u64 = 42;

const CF_LOOKUP: &str = "lookup";
const CF_FRONTIER: &str = "frontier";
const CF_SEEDED: &str = "seeded"; // tracks which boards have been seeded with 5040 perms
const CF_META: &str = "meta";

// ---------------------------------------------------------------------------
// Key/Value types
// ---------------------------------------------------------------------------

/// Lookup key: (board, perm_index) = 42 bytes.
/// Value: [placement_index; 7] = 7 bytes — the full 7-move plan for this bag.
const LOOKUP_KEY_LEN: usize = 42;

#[inline(always)]
#[allow(
    clippy::out_of_bounds_indexing,
    reason = "The constant unroller is bounded by the board column count; Clippy also visits unreachable expanded indices."
)]
const fn hash_board_perm(board: TetrisBoard<10, 20>, perm_index: u16) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let board_bytes = board.as_limbs();
    let mut hash = FNV_OFFSET;
    repeat_idx_unroll!(StandardTetris::COLS, I, {
        hash ^= board_bytes[I] as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    });
    hash ^= perm_index as u64;
    hash = hash.wrapping_mul(FNV_PRIME);
    hash
}

fn make_lookup_key(board: TetrisBoard<10, 20>, perm_index: u16) -> [u8; LOOKUP_KEY_LEN] {
    let board_bytes = board.to_bytes(Major::Col);
    let mut key = [0u8; LOOKUP_KEY_LEN];
    key[0..40].copy_from_slice(&board_bytes);
    key[40..42].copy_from_slice(&perm_index.to_le_bytes());
    key
}

/// Frontier item: (board, perm_index). Serialized as 42 bytes.
/// The frontier key includes a priority prefix for ordered processing.
fn make_frontier_key(board: TetrisBoard<10, 20>, perm_index: u16) -> [u8; 9] {
    let height = board.height();
    let holes = board.total_holes();
    let cost = (height + holes).min(255) as u8;
    let hash = hash_board_perm(board, perm_index);
    let mut key = [0u8; 9];
    key[0] = cost;
    key[1..9].copy_from_slice(&hash.to_be_bytes());
    key
}

fn parse_frontier_value(v: &[u8]) -> anyhow::Result<(TetrisBoard<10, 20>, u16)> {
    let Some((&bytes, [lo, hi])) = v.split_first_chunk::<40>() else {
        anyhow::bail!("invalid board and permutation record length");
    };
    let board = TetrisBoard::from_bytes(bytes, Major::Col);
    let index = u16::from_le_bytes([*lo, *hi]);
    anyhow::ensure!(
        !board.is_lost() && usize::from(index) < BAG_PERMUTATION_COUNT,
        "invalid frontier state"
    );
    Ok((board, index))
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(name = "tetris-atlas-bagstate")]
#[command(about = "Bag-State Tetris Atlas — key=(board, perm), value=[placement; 7]")]
struct Cli {
    #[arg(short, long)]
    db_path: String,
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    Create,
    Explore,
}

// ---------------------------------------------------------------------------
// DB wrapper
// ---------------------------------------------------------------------------

pub struct AtlasDB {
    db: Arc<OptimisticTransactionDB<MultiThreaded>>,
    stop: Arc<AtomicBool>,
    lookup_hits: Arc<AtomicU64>,
    lookup_misses: Arc<AtomicU64>,
    lookup_inserts: Arc<AtomicU64>,
    frontier_enqueued: Arc<AtomicU64>,
    frontier_consumed: Arc<AtomicU64>,
    frontier_deleted: Arc<AtomicU64>,
    games_lost: Arc<AtomicU64>,
    boards_expanded: Arc<AtomicU64>,
}

impl AtlasDB {
    pub fn new(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let mut opts = Options::default();
        opts.create_if_missing(true);
        opts.create_missing_column_families(true);
        opts.set_max_background_jobs(i32::try_from(num_cpus::get())?);
        opts.set_write_buffer_size(256 * 1024 * 1024);
        opts.set_max_write_buffer_number(6);
        opts.set_min_write_buffer_number_to_merge(2);
        opts.set_target_file_size_base(256 * 1024 * 1024);
        opts.set_compression_type(rocksdb::DBCompressionType::None);
        opts.set_allow_concurrent_memtable_write(true);

        let cache = rocksdb::Cache::new_lru_cache(2 * 1024 * 1024 * 1024);
        let mut block_opts = rocksdb::BlockBasedOptions::default();
        block_opts.set_block_size(16 * 1024);
        block_opts.set_cache_index_and_filter_blocks(true);
        block_opts.set_bloom_filter(10.0, false);
        block_opts.set_block_cache(&cache);
        opts.set_block_based_table_factory(&block_opts);

        let mut cf_lookup = Options::default();
        cf_lookup.set_write_buffer_size(512 * 1024 * 1024);
        let mut blk_lookup = rocksdb::BlockBasedOptions::default();
        blk_lookup.set_block_cache(&cache);
        blk_lookup.set_bloom_filter(10.0, false);
        cf_lookup.set_block_based_table_factory(&blk_lookup);

        let mut cf_frontier = Options::default();
        cf_frontier.set_write_buffer_size(128 * 1024 * 1024);
        cf_frontier.set_compaction_style(rocksdb::DBCompactionStyle::Universal);

        let mut cf_seeded = Options::default();
        cf_seeded.set_write_buffer_size(64 * 1024 * 1024);
        let mut blk_seeded = rocksdb::BlockBasedOptions::default();
        blk_seeded.set_bloom_filter(10.0, false);
        blk_seeded.set_block_cache(&cache);
        cf_seeded.set_block_based_table_factory(&blk_seeded);

        let cfs = vec![
            ColumnFamilyDescriptor::new(CF_LOOKUP, cf_lookup),
            ColumnFamilyDescriptor::new(CF_FRONTIER, cf_frontier),
            ColumnFamilyDescriptor::new(CF_SEEDED, cf_seeded),
            ColumnFamilyDescriptor::new(CF_META, Options::default()),
        ];

        let db: OptimisticTransactionDB<MultiThreaded> =
            OptimisticTransactionDB::open_cf_descriptors(&opts, path, cfs)?;

        Ok(Self {
            db: Arc::new(db),
            stop: Arc::new(AtomicBool::new(false)),
            lookup_hits: Arc::new(AtomicU64::new(0)),
            lookup_misses: Arc::new(AtomicU64::new(0)),
            lookup_inserts: Arc::new(AtomicU64::new(0)),
            frontier_enqueued: Arc::new(AtomicU64::new(0)),
            frontier_consumed: Arc::new(AtomicU64::new(0)),
            frontier_deleted: Arc::new(AtomicU64::new(0)),
            games_lost: Arc::new(AtomicU64::new(0)),
            boards_expanded: Arc::new(AtomicU64::new(0)),
        })
    }

    fn cf_handle(&self, name: &str) -> Arc<rocksdb::BoundColumnFamily<'_>> {
        self.db.cf_handle(name).expect("missing column family")
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn flush(&self) {
        self.db
            .flush()
            .expect("bag-state Atlas database flush must succeed");
    }

    /// Seed the empty board with all 5040 bag permutations.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "The fixed seven-piece bag has 5040 permutations, which fits u16."
    )]
    fn seed_board(&self, board: TetrisBoard<10, 20>) -> Result<bool, Box<dyn std::error::Error>> {
        let board_bytes = board.to_bytes(Major::Col);
        let cf_seeded = self.cf_handle(CF_SEEDED);
        let cf_frontier = self.cf_handle(CF_FRONTIER);

        // Check if already seeded (exact check, not bloom filter)
        if self.db.get_cf(&cf_seeded, board_bytes)?.is_some() {
            return Ok(false); // already seeded
        }

        // Mark as seeded FIRST (prevents races)
        self.db.put_cf(&cf_seeded, board_bytes, [1u8])?;

        // Add all 5040 permutations to frontier
        for perm_idx in 0..BAG_PERMUTATION_COUNT as u16 {
            let fk = make_frontier_key(board, perm_idx);
            let fv = make_lookup_key(board, perm_idx);
            self.db.put_cf(&cf_frontier, fk, fv)?;
        }
        self.frontier_enqueued
            .fetch_add(BAG_PERMUTATION_COUNT as u64, Ordering::Relaxed);
        Ok(true)
    }

    fn seed_starting_state(&self) -> Result<(), Box<dyn std::error::Error>> {
        let empty = TetrisBoard::<10, 20>::new();
        println!(
            "Seeding {} permutations from empty board...",
            BAG_PERMUTATION_COUNT
        );
        self.seed_board(empty)?;
        println!("Seeded.");
        Ok(())
    }

    fn seeded_count(&self) -> u64 {
        let cf = self.cf_handle(CF_SEEDED);
        self.db
            .property_int_value_cf(&cf, "rocksdb.estimate-num-keys")
            .ok()
            .flatten()
            .unwrap_or(0)
    }

    fn frontier_size(&self) -> u64 {
        let cf = self.cf_handle(CF_FRONTIER);
        self.db
            .property_int_value_cf(&cf, "rocksdb.estimate-num-keys")
            .ok()
            .flatten()
            .unwrap_or(0)
    }

    fn lookup_size(&self) -> u64 {
        let cf = self.cf_handle(CF_LOOKUP);
        self.db
            .property_int_value_cf(&cf, "rocksdb.estimate-num-keys")
            .ok()
            .flatten()
            .unwrap_or(0)
    }

    // -----------------------------------------------------------------------
    // Worker loop
    // -----------------------------------------------------------------------

    #[allow(
        clippy::cast_possible_truncation,
        reason = "The fixed permutation catalog fits u16."
    )]
    fn run_worker_loop(&self, num_workers: usize) -> Vec<JoinHandle<anyhow::Result<()>>> {
        FrontierPartition::split(num_workers)
            .enumerate()
            .map(|(worker_id, partition)| {
                let db = Arc::clone(&self.db);
                let stop = Arc::clone(&self.stop);
                let lookup_hits = Arc::clone(&self.lookup_hits);
                let lookup_misses = Arc::clone(&self.lookup_misses);
                let lookup_inserts = Arc::clone(&self.lookup_inserts);
                let frontier_enqueued = Arc::clone(&self.frontier_enqueued);
                let frontier_consumed = Arc::clone(&self.frontier_consumed);
                let frontier_deleted = Arc::clone(&self.frontier_deleted);
                let games_lost = Arc::clone(&self.games_lost);
                let boards_expanded = Arc::clone(&self.boards_expanded);

                thread::Builder::new()
                    .name(format!("atlas-worker-{worker_id}"))
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn(move || {
                        let mut beam_search =
                            TetrisMultiBeamSearch::<
                                N,
                                TOP_N_PER_BEAM,
                                BEAM_WIDTH,
                                MAX_DEPTH,
                                MAX_MOVES,
                            >::new(height_mse_beam_tetris_score);

                        let mut game = <tetris_game::TetrisGame>::new();

                        let cf_frontier = db.cf_handle(CF_FRONTIER).expect("missing frontier cf");
                        let cf_lookup = db.cf_handle(CF_LOOKUP).expect("missing lookup cf");
                        let lookup = ReadOptions::default();

                        partition.run(
                            &db,
                            &cf_frontier,
                            WORKER_FRONTIER_BATCH_SIZE,
                            &stop,
                            &frontier_deleted,
                            |wb, value| {
                                let (board, perm_idx) = parse_frontier_value(value)?;
                                frontier_consumed.fetch_add(1, Ordering::Relaxed);
                                boards_expanded.fetch_add(1, Ordering::Relaxed);
                                if lookup_exists(&db, &cf_lookup, value, &lookup)? {
                                    lookup_hits.fetch_add(1, Ordering::Relaxed);
                                    return Ok(());
                                }
                                let perm = &BAG_PERMUTATIONS[usize::from(perm_idx)];
                                lookup_misses.fetch_add(1, Ordering::Relaxed);

                                // Plan all 7 placements via sequential beam search
                                let mut plan = [0u8; 7];
                                let mut sim_board = board;
                                let mut plan_ok = true;

                                for step in 0..7 {
                                    let piece = perm[step];
                                    // Build bag state for remaining pieces
                                    let mut bag_mask = 0u8;
                                    for remaining_piece in &perm[step..7] {
                                        bag_mask |= remaining_piece.mask();
                                    }
                                    let bag = TetrisPieceBagState::try_from(bag_mask)
                                        .expect("valid bag mask");
                                    let mut next_bag = bag;
                                    next_bag.remove(piece);
                                    if next_bag.count() == 0 {
                                        next_bag.fill();
                                    }

                                    game.board = sim_board;
                                    game.set_bag_piece_seeded(next_bag, piece, BASE_SEED);

                                    let state = BeamTetrisState::new(game);
                                    let result = beam_search
                                        .search_with_seeds(state, BASE_SEED, MAX_DEPTH, BEAM_WIDTH);

                                    match result {
                                        Some(placement) => {
                                            game.board = sim_board;
                                            let r = game.apply_placement(placement);
                                            if r.is_lost {
                                                games_lost.fetch_add(1, Ordering::Relaxed);
                                                plan_ok = false;
                                                break;
                                            }
                                            // Filter: reject boards that violate constraints
                                            let next_state = BeamTetrisState::new(game);
                                            if !filter_fn(&next_state) {
                                                games_lost.fetch_add(1, Ordering::Relaxed);
                                                plan_ok = false;
                                                break;
                                            }
                                            plan[step] = placement.orientation.index();
                                            sim_board = game.board;
                                        }
                                        None => {
                                            games_lost.fetch_add(1, Ordering::Relaxed);
                                            plan_ok = false;
                                            break;
                                        }
                                    }
                                }

                                if plan_ok {
                                    // Store (board, perm) → [placement; 7]
                                    wb.put_cf(&cf_lookup, value, plan);
                                    lookup_inserts.fetch_add(1, Ordering::Relaxed);

                                    // After completing a bag, seed the resulting
                                    // board with all 5040 new permutations.
                                    // Uses the CF_SEEDED column family for
                                    // exact dedup (no false positives).
                                    // Only seed boards that pass the filter
                                    let seed_state = BeamTetrisState::new(game);
                                    game.board = sim_board; // restore after BeamTetrisState consumed it
                                    let passes_filter = filter_fn(&seed_state);

                                    let board_bytes = sim_board.to_bytes(Major::Col);
                                    let cf_seeded =
                                        db.cf_handle(CF_SEEDED).expect("missing seeded cf");
                                    let already = db.get_cf(&cf_seeded, board_bytes)?.is_some();
                                    if passes_filter && !already {
                                        // Persist the marker and its queue entries together.
                                        wb.put_cf(&cf_seeded, board_bytes, [1u8]);
                                        for next_perm in 0..BAG_PERMUTATION_COUNT as u16 {
                                            let nfk = make_frontier_key(sim_board, next_perm);
                                            let nfv = make_lookup_key(sim_board, next_perm);
                                            wb.put_cf(&cf_frontier, nfk, nfv);
                                        }
                                        frontier_enqueued.fetch_add(
                                            BAG_PERMUTATION_COUNT as u64,
                                            Ordering::Relaxed,
                                        );
                                    }
                                }
                                Ok(())
                            },
                        )
                    })
                    .expect("Failed to spawn worker")
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Create mode
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_precision_loss,
    reason = "Throughput is an approximate reporting statistic; exact counts remain integers."
)]
fn run_create(db_path: &str) {
    tetris_search::set_global_threadpool();
    let start = Instant::now();

    let atlas = AtlasDB::new(db_path).expect("Failed to create atlas");
    atlas.seed_starting_state().expect("Failed to seed");

    let handles = atlas.run_worker_loop(NUM_WORKERS);

    {
        let stop = Arc::clone(&atlas.stop);
        ctrlc::set_handler(move || {
            if !stop.swap(true, Ordering::Release) {
                eprintln!("\nShutting down...");
            }
        })
        .expect("Error setting Ctrl-C handler");
    }

    let csv_file = std::fs::File::create(STATS_CSV_PATH).expect("Failed to create CSV");
    let mut csv = std::io::BufWriter::new(csv_file);
    writeln!(
        csv,
        "t,boards,lookup,frontier,rate,inserts,lost,hits,misses"
    )
    .expect("CSV header");
    csv.flush().expect("flush");

    let mut last_log = Instant::now();
    loop {
        thread::sleep(Duration::from_millis(50));
        if atlas.is_stopped() {
            break;
        }
        if last_log.elapsed() >= Duration::from_secs(LOG_EVERY_SECS) {
            let secs = start.elapsed().as_secs_f64().max(1e-9);
            let boards = atlas.boards_expanded.load(Ordering::Relaxed);
            let inserts = atlas.lookup_inserts.load(Ordering::Relaxed);
            let lost = atlas.games_lost.load(Ordering::Relaxed);
            let hits = atlas.lookup_hits.load(Ordering::Relaxed);
            let misses = atlas.lookup_misses.load(Ordering::Relaxed);
            let lsize = atlas.lookup_size();
            let fsize = atlas.frontier_size();
            let ssize = atlas.seeded_count();
            let rate = boards as f64 / secs;

            println!(
                "t={secs:.1}s boards={boards} lookup={lsize} frontier={fsize} seeded={ssize} rate={rate:.1}/s inserts={inserts} lost={lost} hits={hits} misses={misses}"
            );
            writeln!(
                csv,
                "{secs:.1},{boards},{lsize},{fsize},{rate:.1},{inserts},{lost},{hits},{misses}"
            )
            .expect("CSV write");
            csv.flush().expect("flush");
            last_log = Instant::now();
            atlas.flush();
        }
    }

    for h in handles {
        h.join()
            .expect("bag-state Atlas worker must finish without panicking")
            .expect("Atlas frontier processing failed");
    }
    println!("Finished in {:.2}s", start.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------------------
// Explore mode (simplified)
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Coverage is an approximate reporting percentage; the fixed 5040-permutation catalog fits u16."
)]
fn run_explore(db_path: &str) {
    let atlas = AtlasDB::new(db_path).expect("Failed to open atlas");
    let cf_lookup = atlas.cf_handle(CF_LOOKUP);

    println!("Atlas explore mode. Lookup size ≈ {}", atlas.lookup_size());
    println!("Checking empty board coverage...");

    let empty = TetrisBoard::<10, 20>::new();
    let mut covered = 0u32;
    for perm_idx in 0..BAG_PERMUTATION_COUNT as u16 {
        let lk = make_lookup_key(empty, perm_idx);
        if atlas.db.get_cf(&cf_lookup, lk).ok().flatten().is_some() {
            covered += 1;
        }
    }
    println!(
        "Empty board: {covered}/{BAG_PERMUTATION_COUNT} permutations covered ({:.1}%)",
        covered as f64 / BAG_PERMUTATION_COUNT as f64 * 100.0
    );

    // Show a sample plan
    if covered > 0 {
        for perm_idx in 0..BAG_PERMUTATION_COUNT as u16 {
            let lk = make_lookup_key(empty, perm_idx);
            if let Ok(Some(value)) = atlas.db.get_cf(&cf_lookup, lk) {
                let perm = &BAG_PERMUTATIONS[perm_idx as usize];
                println!("\nSample plan for perm {perm_idx}:");
                print!("  Pieces: ");
                for p in perm {
                    print!("{p} ");
                }
                println!();
                print!("  Placements: ");
                for (i, &orient_idx) in value.iter().enumerate() {
                    if i < 7 {
                        print!("{orient_idx} ");
                    }
                }
                println!();
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let cli = Cli::parse();
    match cli.mode {
        Mode::Create => run_create(&cli.db_path),
        Mode::Explore => run_explore(&cli.db_path),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_records_use_the_lookup_key_and_little_endian_index() -> anyhow::Result<()> {
        let mut bytes = [0; 42];
        bytes[..4].copy_from_slice(&5u32.to_ne_bytes());
        bytes[36..40].copy_from_slice(&2u32.to_ne_bytes());
        bytes[40..].copy_from_slice(&[0xaf, 0x13]);
        let (board, index) = parse_frontier_value(&bytes)?;
        assert_eq!(index, 5039);
        assert_eq!(
            make_frontier_key(board, index),
            [5, 212, 250, 82, 3, 93, 225, 1, 171]
        );
        for permutation in 0..=index {
            let key = make_lookup_key(board, permutation);
            assert_eq!(parse_frontier_value(&key)?, (board, permutation));
        }
        Ok(())
    }

    #[test]
    fn malformed_frontier_values_are_rejected_before_indexing() {
        let mut bytes = [0; 43];
        for len in (0..=41).chain([43]) {
            assert!(parse_frontier_value(&bytes[..len]).is_err());
        }
        for index in [5040, 5041, u16::MAX] {
            bytes[40..42].copy_from_slice(&index.to_le_bytes());
            assert!(parse_frontier_value(&bytes[..42]).is_err());
        }
        bytes[40..42].fill(0);
        bytes[..4].copy_from_slice(&(1u32 << 20).to_ne_bytes());
        assert!(parse_frontier_value(&bytes[..42]).is_err());
    }
}
