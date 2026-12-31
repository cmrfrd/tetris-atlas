#![feature(generic_const_exprs)]
//! # Tetris Atlas Builder - RocksDB Implementation
//!
//! Workers read disjoint hash ranges at each frontier priority. For each board
//! and drawable piece, beam search proposes one placement for the lookup table.
//! The bag belongs to the frontier state, while lookup keys contain only board
//! and piece. A stored move alone does not guarantee survival.
//!
//! Each completed batch writes new entries and removes consumed keys together.
//! Unflushed work can be lost on a crash. See the playground README for features.

use clap::{Parser, Subcommand};
use rocksdb::{
    ColumnFamilyDescriptor, MultiThreaded, OptimisticTransactionDB, Options, ReadOptions,
};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tetris_game::{
    Major, StandardTetris, TetrisBoard, TetrisGameConfig, TetrisPiece, TetrisPieceBagState,
    TetrisPieceOrientation,
};
use tetris_playground::bags::piece_branches;
use tetris_playground::frontier::{FrontierPartition, frontier_key, lookup_exists};
use tetris_search::set_global_threadpool;
use tetris_search::{BeamTetrisState, TetrisMultiBeamSearch, height_mse_beam_tetris_score};

const N: usize = 16;
const TOP_N_PER_BEAM: usize = 32;
const BEAM_WIDTH: usize = 256;
const MAX_DEPTH: usize = 4;
const MAX_MOVES: usize = <tetris_game::TetrisPieceOrientation<10>>::TOTAL_NUM_ORIENTATIONS;

const STATS_CSV_PATH: &str = "tetris_atlas_stats_rocksdb.csv";
const LOG_EVERY_SECS: u64 = 3;

const BASE_SEED: u64 = 42;
const NUM_WORKERS: usize = 16;
const WORKER_FRONTIER_BATCH_SIZE: usize = 512;
const WORKER_STACK_BYTES: usize = 256 * 1024 * 1024;

// Column family names
const CF_LOOKUP: &str = "lookup";
const CF_FRONTIER: &str = "frontier";
const CF_META: &str = "meta";

#[derive(Parser)]
#[command(name = "tetris-atlas-rocksdb")]
#[command(about = "Tetris Atlas (RocksDB) - Build and explore optimal Tetris lookup tables")]
struct Cli {
    /// Path to the database directory
    #[arg(short, long)]
    db_path: String,

    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Create a new atlas database by exhaustively exploring the state space
    Create,
    /// Explore an existing atlas database interactively
    Explore,
}

/// The lookup uses a piece mask. The frontier uses a nonempty bag mask.
fn board_key(board: TetrisBoard<10, 20>, mask: u8) -> [u8; 41] {
    let mut key = [0; 41];
    key[..40].copy_from_slice(&board.to_bytes(Major::Col));
    key[40] = mask;
    key
}

#[derive(Clone, Copy)]
struct FrontierState {
    board: TetrisBoard<10, 20>,
    bag: TetrisPieceBagState,
}

impl FrontierState {
    fn key_bytes(self) -> [u8; 9] {
        // The original database repeated the bag mask across all eight bytes.
        frontier_key(self.board, u64::from_ne_bytes([u8::from(self.bag); 8]))
    }

    fn value_bytes(self) -> [u8; 41] {
        board_key(self.board, self.bag.into())
    }

    fn from_value_bytes(v: &[u8]) -> anyhow::Result<Self> {
        let Some((&bytes, [mask])) = v.split_first_chunk::<40>() else {
            anyhow::bail!("invalid board and bag record length");
        };
        let board = TetrisBoard::from_bytes(bytes, Major::Col);
        let bag = TetrisPieceBagState::try_from(*mask)?;
        anyhow::ensure!(!board.is_lost() && !bag.empty(), "invalid frontier state");
        Ok(Self { board, bag })
    }
}

// ----------------------------- DB Wrapper ----------------------------------

pub struct TetrisAtlasDB {
    db: OptimisticTransactionDB<MultiThreaded>,
    stop: Arc<AtomicBool>,

    // Performance counters
    lookup_hits: AtomicU64,
    lookup_misses: AtomicU64,
    lookup_inserts: AtomicU64,
    frontier_enqueued: AtomicU64,
    frontier_consumed: AtomicU64,
    frontier_deleted: AtomicU64,
    games_lost: AtomicU64,
    boards_expanded: AtomicU64,
}

impl TetrisAtlasDB {
    pub fn new(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let mut opts = Options::default();
        opts.create_if_missing(true);
        opts.create_missing_column_families(true);

        // Performance tuning
        opts.set_max_background_jobs(i32::try_from(num_cpus::get())?);
        opts.set_write_buffer_size(256 * 1024 * 1024); // 256MB
        opts.set_max_write_buffer_number(6); // Increased from 4 for better write throughput
        opts.set_min_write_buffer_number_to_merge(2);
        opts.set_target_file_size_base(256 * 1024 * 1024);
        opts.set_level_zero_file_num_compaction_trigger(4);
        opts.set_compression_type(rocksdb::DBCompressionType::None);

        // Optimize for bulk writes
        opts.set_allow_concurrent_memtable_write(true);
        opts.set_enable_write_thread_adaptive_yield(true);

        // Optimize compaction
        opts.set_max_bytes_for_level_base(256 * 1024 * 1024);
        opts.set_max_bytes_for_level_multiplier(4.0);

        // Block cache optimization
        let cache = rocksdb::Cache::new_lru_cache(2 * 1024 * 1024 * 1024); // 2GB cache
        let mut block_opts = rocksdb::BlockBasedOptions::default();
        block_opts.set_block_size(16 * 1024);
        block_opts.set_cache_index_and_filter_blocks(true);
        block_opts.set_bloom_filter(10.0, false);
        block_opts.set_block_cache(&cache);
        opts.set_block_based_table_factory(&block_opts);

        // Lookup CF: Optimized for random reads, mostly inserts
        let mut cf_opts_lookup = Options::default();
        cf_opts_lookup.set_write_buffer_size(512 * 1024 * 1024); // Larger buffer for inserts
        cf_opts_lookup.set_compaction_style(rocksdb::DBCompactionStyle::Level); // Default, good for random reads
        let mut block_opts_lookup = rocksdb::BlockBasedOptions::default();
        block_opts_lookup.set_block_cache(&cache);
        block_opts_lookup.set_bloom_filter(10.0, false);
        cf_opts_lookup.set_block_based_table_factory(&block_opts_lookup);

        // Frontier CF: Optimized for sequential access and high delete rate
        let mut cf_opts_frontier = Options::default();
        cf_opts_frontier.set_write_buffer_size(128 * 1024 * 1024); // Smaller buffer
        cf_opts_frontier.set_level_compaction_dynamic_level_bytes(true); // Better for deletes
        cf_opts_frontier.set_compaction_style(rocksdb::DBCompactionStyle::Universal); // Good for queue pattern

        let cf_opts_meta = Options::default();
        let cfs = vec![
            ColumnFamilyDescriptor::new(CF_LOOKUP, cf_opts_lookup),
            ColumnFamilyDescriptor::new(CF_FRONTIER, cf_opts_frontier),
            ColumnFamilyDescriptor::new(CF_META, cf_opts_meta),
        ];

        let db: OptimisticTransactionDB<MultiThreaded> =
            OptimisticTransactionDB::open_cf_descriptors(&opts, path, cfs)?;

        Ok(Self {
            db,
            stop: Arc::new(AtomicBool::new(false)),
            lookup_hits: AtomicU64::new(0),
            lookup_misses: AtomicU64::new(0),
            lookup_inserts: AtomicU64::new(0),
            frontier_enqueued: AtomicU64::new(0),
            frontier_consumed: AtomicU64::new(0),
            frontier_deleted: AtomicU64::new(0),
            games_lost: AtomicU64::new(0),
            boards_expanded: AtomicU64::new(0),
        })
    }

    #[inline(always)]
    fn cf_handle(&self, name: &str) -> Arc<rocksdb::BoundColumnFamily<'_>> {
        self.db.cf_handle(name).expect("missing column family")
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn flush(&self) {
        self.db.flush().expect("Atlas database flush must succeed");
    }

    /// Check if a board+piece combination exists in the lookup table
    pub fn lookup_exists(&self, board: TetrisBoard<10, 20>, piece: TetrisPiece) -> bool {
        let key = board_key(board, piece.mask());
        let cf_lookup = self.cf_handle(CF_LOOKUP);
        self.db.get_cf(&cf_lookup, key).ok().flatten().is_some()
    }

    /// Get the optimal orientation for a board+piece combination
    pub fn lookup_orientation(
        &self,
        board: TetrisBoard<10, 20>,
        piece: TetrisPiece,
    ) -> Option<TetrisPieceOrientation<10>> {
        let key = board_key(board, piece.mask());
        let cf_lookup = self.cf_handle(CF_LOOKUP);

        match self.db.get_cf(&cf_lookup, key) {
            Ok(Some(value)) => {
                if value.len() == 1 {
                    Some(<TetrisPieceOrientation<10>>::from_index(value[0]))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn seed_starting_state(&self) -> Result<(), Box<dyn std::error::Error>> {
        let empty_board = TetrisBoard::<10, 20>::new();
        let bag = TetrisPieceBagState::full();
        let frontier_item = FrontierState {
            board: empty_board,
            bag,
        };

        let cf_frontier = self.cf_handle(CF_FRONTIER);
        self.db.put_cf(
            &cf_frontier,
            frontier_item.key_bytes(),
            frontier_item.value_bytes(),
        )?;
        self.frontier_enqueued.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn run_worker_loop(
        self: &Arc<Self>,
        num_workers: usize,
    ) -> Vec<JoinHandle<anyhow::Result<()>>> {
        FrontierPartition::split(num_workers)
            .enumerate()
            .map(|(worker_id, partition)| {
                let atlas = Arc::clone(self);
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

                        let cf_frontier = atlas.cf_handle(CF_FRONTIER);
                        let cf_lookup = atlas.cf_handle(CF_LOOKUP);
                        let lookup = ReadOptions::default();

                        partition.run(
                            &atlas.db,
                            &cf_frontier,
                            WORKER_FRONTIER_BATCH_SIZE,
                            &atlas.stop,
                            &atlas.frontier_deleted,
                            |wb, value| {
                                let item = FrontierState::from_value_bytes(value)?;
                                atlas.frontier_consumed.fetch_add(1, Ordering::Relaxed);
                                atlas.boards_expanded.fetch_add(1, Ordering::Relaxed);
                                for branch in piece_branches(item.bag) {
                                    let piece = branch.piece;
                                    let bag_state = branch.next_bag;
                                    let lookup_key = board_key(item.board, piece.mask());
                                    if lookup_exists(&atlas.db, &cf_lookup, &lookup_key, &lookup)? {
                                        atlas.lookup_hits.fetch_add(1, Ordering::Relaxed);
                                        continue;
                                    }

                                    // Cache miss - run beam search
                                    atlas.lookup_misses.fetch_add(1, Ordering::Relaxed);

                                    game.board = item.board;
                                    game.set_bag_piece_seeded(bag_state, piece, BASE_SEED);

                                    let state = BeamTetrisState::new(game);
                                    let search_result = beam_search
                                        .search_with_seeds(state, BASE_SEED, MAX_DEPTH, BEAM_WIDTH);

                                    let best_placement = match search_result {
                                        Some(result) => result,
                                        None => {
                                            // Beam search failed (no valid placements at all)
                                            atlas.games_lost.fetch_add(1, Ordering::Relaxed);
                                            continue;
                                        }
                                    };

                                    // Skip if game is lost
                                    if game.apply_placement(best_placement).is_lost {
                                        atlas.games_lost.fetch_add(1, Ordering::Relaxed);
                                        continue;
                                    }

                                    // Insert the new lookup entry
                                    wb.put_cf(
                                        &cf_lookup,
                                        lookup_key,
                                        [best_placement.orientation.index()],
                                    );
                                    atlas.lookup_inserts.fetch_add(1, Ordering::Relaxed);

                                    // Add resulting board to frontier
                                    let new_frontier_kv = FrontierState {
                                        board: game.board,
                                        bag: bag_state,
                                    };
                                    wb.put_cf(
                                        &cf_frontier,
                                        new_frontier_kv.key_bytes(),
                                        new_frontier_kv.value_bytes(),
                                    );
                                    atlas.frontier_enqueued.fetch_add(1, Ordering::Relaxed);
                                }
                                Ok(())
                            },
                        )
                    })
                    .expect("Failed to spawn worker")
            })
            .collect()
    }

    /// Get frontier queue size
    fn frontier_size(&self) -> Result<u64, Box<dyn std::error::Error>> {
        let cf_frontier = self.cf_handle(CF_FRONTIER);
        let count = self
            .db
            .property_int_value_cf(&cf_frontier, "rocksdb.estimate-num-keys")?
            .unwrap_or(0);
        Ok(count)
    }

    /// Get lookup table size
    fn lookup_size(&self) -> Result<u64, Box<dyn std::error::Error>> {
        let cf_lookup = self.cf_handle(CF_LOOKUP);
        let count = self
            .db
            .property_int_value_cf(&cf_lookup, "rocksdb.estimate-num-keys")?
            .unwrap_or(0);
        Ok(count)
    }

    /// Get all performance statistics (RocksDB doesn't have as many built-in stats as FeoxDB)
    #[allow(
        clippy::type_complexity,
        reason = "The stats tuple preserves the existing named counter order used by reporting."
    )]
    pub fn stats(
        &self,
    ) -> Result<
        (
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64,
            u64, // App counters
        ),
        Box<dyn std::error::Error>,
    > {
        let lookup_hits = self.lookup_hits.load(Ordering::Relaxed);
        let lookup_misses = self.lookup_misses.load(Ordering::Relaxed);
        let lookup_inserts = self.lookup_inserts.load(Ordering::Relaxed);
        let frontier_enqueued = self.frontier_enqueued.load(Ordering::Relaxed);
        let frontier_consumed = self.frontier_consumed.load(Ordering::Relaxed);
        let frontier_deleted = self.frontier_deleted.load(Ordering::Relaxed);
        let games_lost = self.games_lost.load(Ordering::Relaxed);
        let boards_expanded = self.boards_expanded.load(Ordering::Relaxed);

        // Print stats to stderr for visibility
        eprintln!("=== RocksDB Stats ===");
        eprintln!("App Counters:");
        eprintln!("  Lookup hits: {}", lookup_hits);
        eprintln!("  Lookup misses: {}", lookup_misses);
        eprintln!("  Lookup inserts: {}", lookup_inserts);
        eprintln!("  Frontier enqueued: {}", frontier_enqueued);
        eprintln!("  Frontier consumed: {}", frontier_consumed);
        eprintln!("  Frontier deleted: {}", frontier_deleted);
        eprintln!("  Games lost: {}", games_lost);
        eprintln!("  Boards expanded: {}", boards_expanded);
        eprintln!("===================");

        Ok((
            lookup_hits,
            lookup_misses,
            lookup_inserts,
            frontier_enqueued,
            frontier_consumed,
            frontier_deleted,
            games_lost,
            boards_expanded,
        ))
    }
}

// ----------------------------- Board Statistics ----------------------------------

#[derive(Clone, Copy, Debug)]
struct BoardStats {
    filled_cells: usize,
    height: usize,
    holes: usize,
    lines_cleared: usize,
}

impl BoardStats {
    fn calculate(board: &TetrisBoard<10, 20>, lines_cleared: usize) -> Self {
        let mut filled_cells = 0;
        let mut height = 0;
        let mut holes = 0;

        // Calculate filled cells and height
        for y in 0..StandardTetris::ROWS {
            let mut row_has_filled = false;
            for x in 0..StandardTetris::COLS {
                if board.get_bit(x, y) {
                    filled_cells += 1;
                    row_has_filled = true;
                }
            }
            if row_has_filled {
                height = y + 1;
            }
        }

        // Calculate holes (empty cells with filled cells above them)
        for x in 0..StandardTetris::COLS {
            let mut found_filled = false;
            for y in (0..StandardTetris::ROWS).rev() {
                if board.get_bit(x, y) {
                    found_filled = true;
                } else if found_filled {
                    holes += 1;
                }
            }
        }

        Self {
            filled_cells,
            height,
            holes,
            lines_cleared,
        }
    }
}

// ----------------------------- Timeline Tracking ----------------------------------

#[derive(Clone)]
struct TimelineEntry {
    board: TetrisBoard<10, 20>,
    bag: TetrisPieceBagState,
    lines_cleared: usize,
}

struct Timeline {
    entries: Vec<TimelineEntry>,
    current_position: usize,
}

impl Timeline {
    fn new(_board: TetrisBoard<10, 20>, _bag: TetrisPieceBagState) -> Self {
        Self {
            entries: vec![],
            current_position: 0,
        }
    }

    fn current_board(&self) -> TetrisBoard<10, 20> {
        if self.current_position == 0 {
            TetrisBoard::<10, 20>::new()
        } else {
            self.entries[self.current_position - 1].board
        }
    }

    fn current_bag(&self) -> TetrisPieceBagState {
        if self.current_position == 0 {
            TetrisPieceBagState::full()
        } else {
            self.entries[self.current_position - 1].bag
        }
    }

    fn total_lines_cleared(&self) -> usize {
        if self.current_position == 0 {
            0
        } else {
            self.entries[self.current_position - 1].lines_cleared
        }
    }

    fn push(&mut self, board: TetrisBoard<10, 20>, bag: TetrisPieceBagState, lines_cleared: usize) {
        // Truncate timeline at current position (discard future if we branched)
        self.entries.truncate(self.current_position);

        self.entries.push(TimelineEntry {
            board,
            bag,
            lines_cleared,
        });
        self.current_position = self.entries.len();
    }

    fn go_back(&mut self) -> bool {
        if self.current_position > 0 {
            self.current_position -= 1;
            true
        } else {
            false
        }
    }

    fn go_forward(&mut self) -> bool {
        if self.current_position < self.entries.len() {
            self.current_position += 1;
            true
        } else {
            false
        }
    }

    fn position_string(&self) -> String {
        format!("{}/{}", self.current_position, self.entries.len())
    }
}

// ----------------------------- Explore Mode ----------------------------------

pub fn run_tetris_atlas_explore(db_path: &str) {
    use crossterm::{
        event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode},
        execute,
        terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
    };
    use ratatui::{
        Terminal,
        backend::CrosstermBackend,
        layout::{Constraint, Direction, Layout},
        style::{Color, Style},
        widgets::{Block, Borders, List, ListItem, Paragraph},
    };
    use std::io;

    let atlas = TetrisAtlasDB::new(db_path).expect("Failed to open atlas database");
    let mut timeline = Timeline::new(TetrisBoard::<10, 20>::new(), TetrisPieceBagState::full());
    let mut game = <tetris_game::TetrisGame>::new();

    // Setup terminal
    enable_raw_mode().expect("Failed to enable raw mode");
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture).expect("Failed to setup terminal");
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).expect("Failed to create terminal");

    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        loop {
            let board = timeline.current_board();
            let bag = timeline.current_bag();
            let stats = BoardStats::calculate(&board, timeline.total_lines_cleared());

            terminal.draw(|f| {
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Min(0), Constraint::Length(3)])
                    .split(f.area());

                let main_chunks = Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .split(chunks[0]);

                // Left panel: Board visualization
                let board_str = format!("{}", board);
                let board_widget = Paragraph::new(board_str)
                    .block(Block::default().borders(Borders::ALL).title("Board"));
                f.render_widget(board_widget, main_chunks[0]);

                // Right panel: Stats and Bag
                let right_chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Length(8), Constraint::Min(0)])
                    .split(main_chunks[1]);

                // Stats
                let stats_text = format!(
                    "Position: {}\nFilled Cells: {}\nHeight: {}\nHoles: {}\nLines Cleared: {}",
                    timeline.position_string(),
                    stats.filled_cells,
                    stats.height,
                    stats.holes,
                    stats.lines_cleared,
                );
                let stats_widget = Paragraph::new(stats_text)
                    .block(Block::default().borders(Borders::ALL).title("Statistics"));
                f.render_widget(stats_widget, right_chunks[0]);

                // Bag and piece selection
                let mut piece_items: Vec<ListItem> = vec![];

                for (idx, piece) in [
                    TetrisPiece::O,
                    TetrisPiece::I,
                    TetrisPiece::L,
                    TetrisPiece::J,
                    TetrisPiece::S,
                    TetrisPiece::Z,
                    TetrisPiece::T,
                ]
                .iter()
                .enumerate()
                {
                    let in_bag = bag.contains(*piece);
                    let in_db = if in_bag {
                        atlas.lookup_exists(board, *piece)
                    } else {
                        false
                    };

                    let style = if !in_bag {
                        Style::default().fg(Color::DarkGray)
                    } else if in_db {
                        Style::default().fg(Color::Green)
                    } else {
                        Style::default().fg(Color::Red)
                    };

                    let status = if !in_bag {
                        " (not in bag)"
                    } else if in_db {
                        " (in DB)"
                    } else {
                        " (NOT in DB)"
                    };

                    piece_items.push(
                        ListItem::new(format!("{}. {:?}{}", idx + 1, piece, status)).style(style),
                    );
                }

                let bag_widget = List::new(piece_items)
                    .block(Block::default().borders(Borders::ALL).title("Select Piece"));
                f.render_widget(bag_widget, right_chunks[1]);

                // Controls at bottom
                let controls = Paragraph::new(
                    "← → Navigate | 1-7 or O/I/L/J/S/Z/T Select Piece | R Random | Q Quit",
                )
                .block(Block::default().borders(Borders::ALL).title("Controls"));
                f.render_widget(controls, chunks[1]);
            })?;

            // Handle input
            if event::poll(Duration::from_millis(100))?
                && let Event::Key(key) = event::read()?
            {
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => break,
                    KeyCode::Left => {
                        timeline.go_back();
                    }
                    KeyCode::Right => {
                        timeline.go_forward();
                    }
                    KeyCode::Char(c) => {
                        let piece_opt = match c {
                            '1' => Some(TetrisPiece::O),
                            '2' => Some(TetrisPiece::I),
                            '3' => Some(TetrisPiece::L),
                            '4' => Some(TetrisPiece::J),
                            '5' => Some(TetrisPiece::S),
                            '6' => Some(TetrisPiece::Z),
                            '7' => Some(TetrisPiece::T),
                            'o' | 'O' => Some(TetrisPiece::O),
                            'i' | 'I' => Some(TetrisPiece::I),
                            'l' | 'L' => Some(TetrisPiece::L),
                            'j' | 'J' => Some(TetrisPiece::J),
                            's' | 'S' => Some(TetrisPiece::S),
                            'z' | 'Z' => Some(TetrisPiece::Z),
                            't' | 'T' => Some(TetrisPiece::T),
                            'r' | 'R' => {
                                // Random piece from available pieces in DB
                                let available: Vec<TetrisPiece> = [
                                    TetrisPiece::O,
                                    TetrisPiece::I,
                                    TetrisPiece::L,
                                    TetrisPiece::J,
                                    TetrisPiece::S,
                                    TetrisPiece::Z,
                                    TetrisPiece::T,
                                ]
                                .iter()
                                .copied()
                                .filter(|&p| bag.contains(p) && atlas.lookup_exists(board, p))
                                .collect();

                                if !available.is_empty() {
                                    use rand::RngExt;
                                    let mut rng = rand::rng();
                                    let idx = rng.random_range(0..available.len());
                                    Some(available[idx])
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };

                        if let Some(piece) = piece_opt {
                            // Check if piece is valid (in bag and in DB)
                            if bag.contains(piece)
                                && atlas.lookup_exists(board, piece)
                                && let Some(orientation) = atlas.lookup_orientation(board, piece)
                            {
                                // Apply the move
                                game.board = board;
                                game.set_bag_piece_seeded(bag, piece, 42);

                                let placement =
                                    tetris_game::TetrisPiecePlacement { piece, orientation };
                                let result = game.apply_placement(placement);
                                if !result.is_lost {
                                    let mut new_bag = bag;
                                    new_bag.remove(piece);
                                    // Auto-refill bag if empty (matches create mode behavior)
                                    if new_bag.count() == 0 {
                                        new_bag.fill();
                                    }
                                    let lines_cleared = timeline.total_lines_cleared()
                                        + result.lines_cleared as usize;
                                    timeline.push(game.board, new_bag, lines_cleared);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        Ok(())
    })();

    // Restore terminal
    disable_raw_mode().expect("Failed to disable raw mode");
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    )
    .expect("Failed to restore terminal");
    terminal.show_cursor().expect("Failed to show cursor");

    if let Err(e) = result {
        eprintln!("Error: {}", e);
    }
}

fn main() {
    let cli = Cli::parse();

    match cli.mode {
        Mode::Create => run_tetris_atlas_create(&cli.db_path),
        Mode::Explore => run_tetris_atlas_explore(&cli.db_path),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "Throughput and hit rates are approximate reporting statistics; exact counters remain integers."
)]
pub fn run_tetris_atlas_create(db_path: &str) {
    set_global_threadpool();

    let start = Instant::now();

    let atlas = Arc::new(TetrisAtlasDB::new(db_path).expect("Failed to create atlas"));
    atlas
        .seed_starting_state()
        .expect("Failed to seed starting state");

    let handles = atlas.run_worker_loop(NUM_WORKERS);

    {
        let shutdown_requested = Arc::clone(&atlas.stop);
        ctrlc::set_handler(move || {
            // Only print message once
            if !shutdown_requested.swap(true, Ordering::Release) {
                eprintln!("\nSIGINT received, shutting down gracefully...");
            }
        })
        .expect("Error setting Ctrl-C handler");
    }

    // Initialize CSV file with headers
    let csv_file = std::fs::File::create(STATS_CSV_PATH).expect("Failed to create CSV file");
    let mut csv_writer = std::io::BufWriter::new(csv_file);
    writeln!(
        csv_writer,
        "timestamp_secs,boards_expanded,lookup_hits,lookup_misses,lookup_inserts,\
        frontier_enqueued,frontier_consumed,frontier_deleted,games_lost,lookup_size,frontier_size,\
        boards_per_sec,cache_hit_rate,total_lookups,\
        frontier_consumption_rate,frontier_expansion_rate,frontier_expansion_ratio"
    )
    .expect("Failed to write CSV header");
    csv_writer.flush().expect("Failed to flush CSV header");

    let mut last_log = Instant::now();

    loop {
        thread::sleep(Duration::from_millis(50));

        // Check for shutdown first
        if atlas.is_stopped() {
            eprintln!("Shutdown initiated, waiting for workers to finish...");
            break;
        }

        if last_log.elapsed() >= Duration::from_secs(LOG_EVERY_SECS) {
            let secs = start.elapsed().as_secs_f64().max(1e-9);
            let (
                lookup_hits,
                lookup_misses,
                lookup_inserts,
                frontier_enqueued,
                frontier_consumed,
                frontier_deleted,
                games_lost,
                boards_expanded,
            ) = atlas.stats().expect("Failed to get stats");

            let frontier_size = atlas.frontier_size().unwrap_or(0);
            let lookup_size = atlas.lookup_size().unwrap_or(0);

            let boards_per_sec = boards_expanded as f64 / secs;

            // Calculate rates and ratios
            let total_lookups = lookup_hits + lookup_misses;
            let cache_hit_rate = if total_lookups > 0 {
                (lookup_hits as f64 / total_lookups as f64) * 100.0
            } else {
                0.0
            };

            let frontier_consumption_rate = if secs > 0.0 {
                frontier_consumed as f64 / secs
            } else {
                0.0
            };

            let frontier_expansion_rate = if secs > 0.0 {
                frontier_enqueued as f64 / secs
            } else {
                0.0
            };

            let frontier_expansion_ratio =
                frontier_enqueued as f64 / frontier_consumed.max(1) as f64;

            println!(
                "t={secs:.1}s boards={boards_expanded} lookup={lookup_size} frontier={frontier_size} | \
                boards_rate={boards_per_sec:.1}/s inserts={lookup_inserts} lost={games_lost} | \
                cache_hit={cache_hit_rate:.1}% ({lookup_hits}/{total_lookups}) | \
                f_consume={frontier_consumption_rate:.1}/s f_expand={frontier_expansion_rate:.1}/s f_ratio={frontier_expansion_ratio:.2}"
            );

            // Write to CSV
            writeln!(
                csv_writer,
                "{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{},{:.6},{:.6},{:.6}",
                secs,
                boards_expanded,
                lookup_hits,
                lookup_misses,
                lookup_inserts,
                frontier_enqueued,
                frontier_consumed,
                frontier_deleted,
                games_lost,
                lookup_size,
                frontier_size,
                boards_per_sec,
                cache_hit_rate,
                total_lookups,
                frontier_consumption_rate,
                frontier_expansion_rate,
                frontier_expansion_ratio
            )
            .expect("Failed to write CSV row");
            csv_writer.flush().expect("Failed to flush CSV");

            last_log = Instant::now();

            atlas.flush();
        }
    }

    // Wait for all worker threads to finish
    for h in handles {
        h.join()
            .expect("Atlas worker must finish without panicking")
            .expect("Atlas frontier processing failed");
    }

    eprintln!("All workers stopped.");
    println!("Finished in {:.2} seconds", start.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_records_preserve_column_order_and_bag_mask() -> anyhow::Result<()> {
        let mut bytes = [0; 41];
        bytes[..4].copy_from_slice(&5u32.to_ne_bytes());
        bytes[36..40].copy_from_slice(&2u32.to_ne_bytes());
        bytes[40] = 5;
        let item = FrontierState::from_value_bytes(&bytes)?;
        assert_eq!(item.value_bytes(), bytes);
        assert_eq!(item.key_bytes(), [5, 189, 252, 155, 138, 215, 170, 4, 153]);
        for mask in 1..=127 {
            bytes[40] = mask;
            assert_eq!(
                FrontierState::from_value_bytes(&bytes)?.value_bytes(),
                bytes
            );
        }
        Ok(())
    }

    #[test]
    fn invalid_frontier_records_never_reach_the_worker() {
        let decode = FrontierState::from_value_bytes;
        let mut bytes = [0; 42];
        bytes[40] = 1;
        for len in (0..=40).chain([42]) {
            assert!(decode(&bytes[..len]).is_err());
        }
        for mask in [0, 128, 255] {
            bytes[40] = mask;
            assert!(decode(&bytes[..41]).is_err());
        }
        bytes[40] = 1;
        bytes[..4].copy_from_slice(&(1u32 << 20).to_ne_bytes());
        assert!(decode(&bytes[..41]).is_err());
    }
}
