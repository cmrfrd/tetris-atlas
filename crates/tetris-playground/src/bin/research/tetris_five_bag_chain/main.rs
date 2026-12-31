#![feature(generic_const_exprs)]
//! Search for empty-to-empty returns on a reproducible stream of known five-bag sequences.
//! Each new sequence clears the tree and reuses its allocations. The filter and the
//! search budget are heuristics. Independent replay checks each reported return.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use clap::{Parser, Subcommand};
use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyModifiers},
    terminal,
};
use rustc_hash::FxHasher;
use tetris_game::{
    StandardTetris, TetrisBoard, TetrisGameConfig, TetrisPiece, TetrisPiecePlacement,
};
use tetris_playground::bags::BAG_PERMUTATION_COUNT;
use tetris_playground::five_bag::{
    BAG_COUNT, TOTAL_PIECES, build_sequence, next_random_word, parse_bag_tuple, replay_witness,
};
use tetris_search::{
    TetrisBoardScoreState, height_mse_board_score, height_mse_distance_from_empty,
};

#[allow(
    clippy::cast_possible_truncation,
    reason = "Keep the existing machine-width stream before reducing to a bag index."
)]
fn random_bags(rng: &mut u64) -> [usize; BAG_COUNT] {
    std::array::from_fn(|_| next_random_word(rng) as usize % BAG_PERMUTATION_COUNT)
}

// --- PUCT/MCTS search (same as bench, but with tree-pruning support) ---

const MCTS_EXPLORATION: f32 = 0.8;
#[allow(
    clippy::cast_possible_truncation,
    reason = "StandardTetris has twenty playable rows."
)]
const MAX_HEIGHT: u32 = StandardTetris::ROWS as u32;
const MAX_CHILDREN: usize = 64;
const PRIOR_NOISE_AMPLITUDE: f32 = 0.2;

/// Max nodes in the arena. Keeps tree cache-friendly.
/// ~2M nodes × ~24 bytes ≈ 48MB — fits comfortably in L3.
const NODE_BUDGET: usize = 2_000_000;

#[allow(
    clippy::cast_precision_loss,
    reason = "Rank priors are approximate heuristic probabilities."
)]
const RANK_PRIORS: [f32; MAX_CHILDREN] = {
    let mut raw = [0.0f32; MAX_CHILDREN];
    let mut sum = 0.0f32;
    let mut i = 0;
    while i < MAX_CHILDREN {
        raw[i] = 1.0 / (i as f32 + 1.0);
        sum += raw[i];
        i += 1;
    }
    let mut j = 0;
    while j < MAX_CHILDREN {
        raw[j] /= sum;
        j += 1;
    }
    raw
};

const DEFAULT_PLACEMENT: TetrisPiecePlacement<10> = <TetrisPiecePlacement<10>>::from_index(0);
const DEFAULT_CANDIDATE: Candidate = Candidate {
    placement: DEFAULT_PLACEMENT,
    board: TetrisBoard::<10, 20>::new(),
    prior_score: f32::NEG_INFINITY,
};

#[derive(Clone, Copy, Debug)]
struct SearchState {
    board: TetrisBoard<10, 20>,
    step: u8,
}

#[derive(Clone, Copy, Debug)]
struct SearchNode {
    state: SearchState,
    visits: u32,
    value_sum: f32,
    expanded: bool,
    children_start: u32,
    children_len: u16,
}

impl SearchNode {
    fn new(state: SearchState) -> Self {
        Self {
            state,
            visits: 0,
            value_sum: 0.0,
            expanded: false,
            children_start: 0,
            children_len: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ActionEdge {
    placement: TetrisPiecePlacement<10>,
    child: usize,
    visits: u32,
    value_sum: f32,
    prior: f32,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    placement: TetrisPiecePlacement<10>,
    board: TetrisBoard<10, 20>,
    prior_score: f32,
}

/// Filter function: given a board and the step it was reached at,
/// return `true` to keep the board or `false` to prune it.
type FilterFn = fn(board: TetrisBoard<10, 20>, step: u8) -> bool;

struct PuctSearch {
    pieces: [TetrisPiece; TOTAL_PIECES],
    nodes: Vec<SearchNode>,
    edges: Vec<ActionEdge>,
    witness_placements: Option<[TetrisPiecePlacement<10>; TOTAL_PIECES]>,
    noise_seed: u64,
    filter_fn: Option<FilterFn>,
    // Scratch space
    path_edges: [(usize, usize); TOTAL_PIECES],
    path_placements: [TetrisPiecePlacement<10>; TOTAL_PIECES],
    expand_candidates: [Candidate; <TetrisPiecePlacement<10>>::MAX_PIECE_PLACEMENT_COUNT],
}

impl PuctSearch {
    fn new(pieces: [TetrisPiece; TOTAL_PIECES]) -> Self {
        let root_state = SearchState {
            board: TetrisBoard::<10, 20>::new(),
            step: 0u8,
        };
        let mut nodes = Vec::with_capacity(NODE_BUDGET);
        nodes.push(SearchNode::new(root_state));
        Self {
            pieces,
            nodes,
            edges: Vec::with_capacity(NODE_BUDGET * MAX_CHILDREN / 2),
            witness_placements: None,
            noise_seed: 0,
            filter_fn: None,
            path_edges: [(usize::MAX, usize::MAX); TOTAL_PIECES],
            path_placements: [DEFAULT_PLACEMENT; TOTAL_PIECES],
            expand_candidates: [DEFAULT_CANDIDATE;
                <TetrisPiecePlacement<10>>::MAX_PIECE_PLACEMENT_COUNT],
        }
    }

    fn set_filter(&mut self, f: FilterFn) {
        self.filter_fn = Some(f);
    }

    /// Reset for a new sequence, reusing allocated memory.
    fn reset(&mut self, pieces: [TetrisPiece; TOTAL_PIECES]) {
        self.nodes.clear();
        self.edges.clear();
        self.nodes.push(SearchNode::new(SearchState {
            board: TetrisBoard::<10, 20>::new(),
            step: 0u8,
        }));
        self.pieces = pieces;
        self.witness_placements = None;
        self.noise_seed = 0;
    }

    /// Returns true if node arena is full.
    fn is_arena_full(&self) -> bool {
        self.nodes.len() >= NODE_BUDGET
    }

    /// Allocate a node within the arena budget.
    fn alloc_node(&mut self, node: SearchNode) -> Option<usize> {
        if self.nodes.len() < NODE_BUDGET {
            let slot = self.nodes.len();
            self.nodes.push(node);
            Some(slot)
        } else {
            None // arena full
        }
    }

    /// Restart the tree with a new noise seed, reusing allocated memory.
    fn restart_with_noise(&mut self, noise_seed: u64) {
        self.nodes.clear();
        self.edges.clear();
        self.nodes.push(SearchNode::new(SearchState {
            board: TetrisBoard::<10, 20>::new(),
            step: 0u8,
        }));
        self.witness_placements = None;
        self.noise_seed = noise_seed;
    }

    /// Restart with a new noise seed when the arena fills up.
    fn handle_arena_full(&mut self, restart_count: &mut u32) {
        *restart_count += 1;
        self.restart_with_noise(*restart_count as u64);
    }

    /// Run iterations until deadline or solution found. Returns (solved, iterations).
    fn run_until_deadline(
        &mut self,
        deadline: Instant,
        progress_every: u64,
        mut on_progress: impl FnMut(u64, &Self),
    ) -> (bool, u64) {
        let mut iterations = 0u64;
        let mut restart_count = 0u32;
        loop {
            if self.is_arena_full() {
                self.handle_arena_full(&mut restart_count);
            }

            self.run_iteration();
            iterations += 1;
            if self.witness_placements.is_some() {
                return (true, iterations);
            }
            if progress_every > 0 && iterations.is_multiple_of(progress_every) {
                on_progress(iterations, self);
            }
            if iterations & 0x1FFF == 0x1FFF && Instant::now() >= deadline {
                return (false, iterations);
            }
        }
    }

    #[inline(always)]
    fn node_edge(&self, node_id: usize, edge_idx: usize) -> &ActionEdge {
        &self.edges[self.nodes[node_id].children_start as usize + edge_idx]
    }

    #[inline(always)]
    fn node_edge_mut(&mut self, node_id: usize, edge_idx: usize) -> &mut ActionEdge {
        &mut self.edges[self.nodes[node_id].children_start as usize + edge_idx]
    }

    fn run_iteration(&mut self) {
        let mut node_id = 0usize;
        let mut path_len = 0usize;

        let value = loop {
            if self.is_terminal(node_id) {
                break self.evaluate_terminal(node_id, path_len);
            }

            if !self.nodes[node_id].expanded {
                if self.expand_node(node_id) {
                    break self.evaluate_leaf(node_id);
                }
                break -1.0;
            }

            if self.nodes[node_id].children_len == 0 {
                break -1.0;
            }

            let edge_id = self.select_child(node_id);
            let edge = *self.node_edge(node_id, edge_id);
            if path_len == TOTAL_PIECES {
                break -1.0;
            }

            self.path_edges[path_len] = (node_id, edge_id);
            self.path_placements[path_len] = edge.placement;
            path_len += 1;
            node_id = edge.child;
        };

        self.nodes[node_id].visits = self.nodes[node_id].visits.saturating_add(1);
        self.nodes[node_id].value_sum += value;

        for i in 0..path_len {
            let (parent_id, edge_id) = self.path_edges[i];
            self.nodes[parent_id].visits = self.nodes[parent_id].visits.saturating_add(1);
            self.nodes[parent_id].value_sum += value;

            let edge = self.node_edge_mut(parent_id, edge_id);
            edge.visits = edge.visits.saturating_add(1);
            edge.value_sum += value;
        }
    }

    fn is_terminal(&self, node_id: usize) -> bool {
        self.nodes[node_id].state.step as usize == self.pieces.len()
    }

    fn evaluate_terminal(&mut self, node_id: usize, prefix_len: usize) -> f32 {
        let board = self.nodes[node_id].state.board;
        if board.count() == 0 && prefix_len == self.pieces.len() {
            self.witness_placements = Some(self.path_placements);
            return 1.0;
        }
        if board.count() == 0 {
            1.0
        } else {
            terminal_failure_value(board)
        }
    }

    fn evaluate_leaf(&self, node_id: usize) -> f32 {
        let state = self.nodes[node_id].state;
        nonterminal_value(state.board, state.step as usize, self.pieces.len())
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "Indices align ranked candidates with priors or copy the fixed elite prefix; preserve the existing traversal."
    )]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "child_len is bounded by the fixed 10-column engine placement catalog and fits u16; edge offsets are checked separately."
    )]
    fn expand_node(&mut self, node_id: usize) -> bool {
        let state = self.nodes[node_id].state;
        let piece = self.pieces[state.step as usize];
        let mut candidate_len = 0usize;

        for &placement in <TetrisPiecePlacement<10>>::all_from_piece(piece) {
            let mut next = state.board;
            let result = next.apply_piece_placement(placement);
            if result.is_lost || next.height() > MAX_HEIGHT {
                continue;
            }

            // Apply filter — prune undesirable boards early
            if let Some(f) = self.filter_fn
                && !f(next, state.step + 1)
            {
                continue;
            }

            let mut prior_score = scorer_prior(next, result.lines_cleared);
            if self.noise_seed != 0 {
                prior_score +=
                    PRIOR_NOISE_AMPLITUDE * prior_noise(state, placement, self.noise_seed);
            }

            self.expand_candidates[candidate_len] = Candidate {
                placement,
                board: next,
                prior_score,
            };
            candidate_len += 1;
        }

        self.expand_candidates[..candidate_len].sort_unstable_by(|left, right| {
            right
                .prior_score
                .partial_cmp(&left.prior_score)
                .unwrap_or(Ordering::Equal)
        });

        let child_len = candidate_len
            .min(MAX_CHILDREN)
            .min(<TetrisPiecePlacement<10>>::MAX_PIECE_PLACEMENT_COUNT);

        let edges_start = u32::try_from(self.edges.len()).expect("MCTS edge offset must fit u32");
        for idx in 0..child_len {
            let candidate = self.expand_candidates[idx];
            let child_state = SearchState {
                board: candidate.board,
                step: state.step + 1u8,
            };
            let child = match self.alloc_node(SearchNode::new(child_state)) {
                Some(slot) => slot,
                None => break, // arena full, no free slots
            };

            self.edges.push(ActionEdge {
                placement: candidate.placement,
                child,
                visits: 0,
                value_sum: 0.0,
                prior: RANK_PRIORS[idx],
            });
        }

        self.nodes[node_id].children_start = edges_start;
        self.nodes[node_id].children_len = child_len as u16;
        self.nodes[node_id].expanded = true;
        child_len > 0
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
    )]
    fn select_child(&self, node_id: usize) -> usize {
        let node = &self.nodes[node_id];
        let parent_visits = node.visits.max(1) as f32;
        let exploration_scale = MCTS_EXPLORATION * parent_visits.sqrt();
        let start = node.children_start as usize;
        let len = node.children_len as usize;
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        for idx in 0..len {
            let edge = &self.edges[start + idx];
            let q = if edge.visits == 0 {
                0.0
            } else {
                edge.value_sum / edge.visits as f32
            };
            let u = exploration_scale * edge.prior / (1.0 + edge.visits as f32);
            let score = q + u;

            if score > best_score {
                best_idx = idx;
                best_score = score;
            }
        }

        best_idx
    }
}

// --- Scoring functions ---

fn scorer_prior(board: TetrisBoard<10, 20>, recent_lines_cleared: u32) -> f32 {
    height_mse_board_score(&TetrisBoardScoreState {
        board,
        recent_lines_cleared,
    })
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
)]
fn nonterminal_value(board: TetrisBoard<10, 20>, step: usize, total_steps: usize) -> f32 {
    let scorer_value = score_value_from_empty_distance(board);
    let depth_value = step as f32 / total_steps.max(1) as f32;
    (scorer_value * 0.85 + depth_value * 0.15).clamp(-1.0, 0.99)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
)]
fn terminal_failure_value(board: TetrisBoard<10, 20>) -> f32 {
    let distance = height_mse_distance_from_empty(board);
    let cells = board.count();
    let height = board.height();
    let holes = board.total_holes();
    (-1.0 - cells as f32 / 40.0 - distance / 400.0 - height as f32 / 80.0 - holes as f32 / 80.0)
        .max(-8.0)
}

fn score_value_from_empty_distance(board: TetrisBoard<10, 20>) -> f32 {
    let distance = height_mse_distance_from_empty(board);
    (1.0 - distance / 200.0).clamp(-1.0, 1.0)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "Normalized hash noise lies in the unit interval; rounding to f32 is intentional."
)]
fn prior_noise(state: SearchState, placement: TetrisPiecePlacement<10>, seed: u64) -> f32 {
    let mut hasher = FxHasher::default();
    seed.hash(&mut hasher);
    state.board.hash(&mut hasher);
    state.step.hash(&mut hasher);
    placement.index().hash(&mut hasher);
    let bits = hasher.finish();
    (bits as f64 / u64::MAX as f64) as f32 * 2.0 - 1.0
}

// --- Filters ---

/// Default filter for empty-to-empty 5-bag search.
/// Applies a necessary line bound followed by a heuristic hole threshold.
#[allow(
    clippy::cast_possible_truncation,
    reason = "The fixed five-bag sequence contains exactly 35 pieces."
)]
fn empty_cycle_filter(board: TetrisBoard<10, 20>, step: u8) -> bool {
    let cells = board.count();
    let remaining = TOTAL_PIECES as u32 - step as u32;
    let cells_to_add = remaining * 4;

    // Total cells that need to be cleared via line clears.
    // Each line clear removes 10 cells. Need total / 10 lines.
    // Each piece can clear at most 4 lines.
    let total_cells_to_clear = cells + cells_to_add;
    let lines_needed = total_cells_to_clear.div_ceil(10);
    let max_lines_possible = remaining * 4;
    if lines_needed > max_lines_possible {
        return false;
    }

    // Too many holes makes clearing very unlikely.
    // Each hole typically needs at least 1 piece to uncover.
    let holes = board.total_holes();
    if holes > remaining / 2 {
        return false;
    }

    true
}

// --- CLI ---

#[derive(Parser)]
#[command(name = "tetris_five_bag_chain")]
#[command(about = "5-bag chain solver with PUCT/MCTS")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run the chain solver (default). Solve random 5-bags until global timeout.
    Run {
        /// Per-sequence timeout in seconds.
        #[arg(long, default_value_t = 60)]
        timeout: u64,
        /// Global timeout in seconds.
        #[arg(long, default_value_t = 360)]
        global_timeout: u64,
        /// RNG seed for bag generation.
        #[arg(long, default_value_t = 0xCAFE_BABE)]
        seed: u64,
    },
    /// Spot-check a single 5-bag sequence. Runs until solved (no time limit).
    Spotcheck {
        /// Five comma-separated bag permutation indices (0-5039).
        #[arg(value_name = "BAGS")]
        bags: String,
        /// Log progress every N iterations (0 to disable).
        #[arg(long, default_value_t = 500_000)]
        log_every: u64,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        None | Some(Command::Run { .. }) => {
            let (timeout, global_timeout, seed) = match cli.command {
                Some(Command::Run {
                    timeout,
                    global_timeout,
                    seed,
                }) => (timeout, global_timeout, seed),
                _ => (60, 360, 0xCAFE_BABE),
            };
            cmd_run(timeout, global_timeout, seed);
        }
        Some(Command::Spotcheck { bags, log_every }) => {
            let bag_indices = match parse_bag_tuple(&bags) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            cmd_spotcheck(bag_indices, log_every);
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
)]
fn cmd_run(per_seq_timeout: u64, global_timeout: u64, seed: u64) {
    let overall_start = Instant::now();
    let global_deadline = overall_start + std::time::Duration::from_secs(global_timeout);
    let mut rng = seed;
    let mut solved = 0usize;
    let mut attempted = 0usize;

    // Preserve the initial allocation draw so existing seeds produce the same workloads.
    let mut search = PuctSearch::new(build_sequence(random_bags(&mut rng)));
    search.set_filter(empty_cycle_filter);

    loop {
        if Instant::now() >= global_deadline {
            break;
        }
        attempted += 1;

        let bag_indices = random_bags(&mut rng);
        search.reset(build_sequence(bag_indices));

        let seq_start = Instant::now();
        let seq_deadline =
            (seq_start + std::time::Duration::from_secs(per_seq_timeout)).min(global_deadline);

        let (found, iterations) = search.run_until_deadline(seq_deadline, 0, |_, _| {});
        let seq_elapsed = seq_start.elapsed().as_secs_f64();

        let status = if found {
            match search.witness_placements {
                Some(ref p) if replay_witness(&search.pieces, p, MAX_HEIGHT).is_some() => {
                    solved += 1;
                    " true"
                }
                _ => "INVAL",
            }
        } else {
            "false"
        };

        eprintln!(
            "chain={:<4} solved={:<5} time={:>7.3}s iters={:>12} bags=[{:>4},{:>4},{:>4},{:>4},{:>4}] nodes={:>12} edges={:>12}",
            attempted,
            status,
            seq_elapsed,
            iterations,
            bag_indices[0],
            bag_indices[1],
            bag_indices[2],
            bag_indices[3],
            bag_indices[4],
            search.nodes.len(),
            search.edges.len(),
        );
    }

    let total_elapsed = overall_start.elapsed().as_secs_f64();
    eprintln!("=== chain complete ===");
    eprintln!("solved={solved}/{attempted} wall={total_elapsed:.1}s");
    eprintln!(
        "solve_rate={:.1}%",
        100.0 * solved as f64 / attempted.max(1) as f64
    );
    println!("{solved}");
}

#[allow(
    clippy::let_underscore_must_use,
    reason = "Interactive status output is best effort; losing the terminal does not change search state."
)]
fn print_raw(s: &str) {
    use std::io::Write;
    let mut stderr = std::io::stderr().lock();
    let _ = stderr.write_all(s.as_bytes());
    let _ = stderr.flush();
}

fn interactive_viewer(
    pieces: &[TetrisPiece; TOTAL_PIECES],
    placements: &[TetrisPiecePlacement<10>; TOTAL_PIECES],
) {
    // Pre-compute all board states
    let mut boards: [TetrisBoard<10, 20>; TOTAL_PIECES + 1] =
        [TetrisBoard::<10, 20>::new(); TOTAL_PIECES + 1];
    let mut lines_at_step = [0u32; TOTAL_PIECES];
    for (step, placement) in placements.iter().copied().enumerate() {
        let mut board = boards[step];
        let result = board.apply_piece_placement(placement);
        boards[step + 1] = board;
        lines_at_step[step] = result.lines_cleared;
    }

    let mut cursor: usize = 0; // 0 = empty board, 1..=35 = after step 0..34

    terminal::enable_raw_mode().ok();
    eprintln!("\x1b[2J\x1b[H"); // clear screen

    loop {
        // Clear and redraw
        eprint!("\x1b[H\x1b[2J");

        let board = boards[cursor];

        if cursor == 0 {
            print_raw("=== Step: START (empty board) ===\r\n");
        } else {
            let step = cursor - 1;
            print_raw(&format!(
                "=== Step {step:>2}/{TOTAL_PIECES}: piece={} placement={:>3} lines={} ===\r\n",
                pieces[step],
                placements[step].index(),
                lines_at_step[step],
            ));
        }

        print_raw(&format!(
            "cells={:>2} height={:>2}\r\n",
            board.count(),
            board.height()
        ));

        // Render board with \r\n line endings for raw mode
        let board_str = format!("{board}");
        for line in board_str.lines() {
            print_raw(line);
            print_raw("\r\n");
        }

        if cursor == TOTAL_PIECES {
            print_raw("\r\n  ** EMPTY BOARD — witness complete! **\r\n");
        }

        print_raw(&format!(
            "\r\n[→/Enter] next  [←/Backspace] prev  [q/Ctrl-C] quit  [{cursor}/{}]\r\n",
            TOTAL_PIECES
        ));

        // Wait for key
        match event::read() {
            Ok(Event::Key(KeyEvent {
                code, modifiers, ..
            })) => match code {
                KeyCode::Right | KeyCode::Enter | KeyCode::Char(' ') => {
                    if cursor < TOTAL_PIECES {
                        cursor += 1;
                    }
                }
                KeyCode::Left | KeyCode::Backspace => {
                    cursor = cursor.saturating_sub(1);
                }
                KeyCode::Home => cursor = 0,
                KeyCode::End => cursor = TOTAL_PIECES,
                KeyCode::Char('q') => break,
                KeyCode::Char('c') if modifiers.contains(KeyModifiers::CONTROL) => break,
                _ => {}
            },
            Ok(_) => {}
            Err(_) => break,
        }
    }

    terminal::disable_raw_mode().ok();
    eprintln!();
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These casts produce approximate heuristic scores or reporting statistics; state identities and counters stay integer-valued."
)]
fn cmd_spotcheck(bag_indices: [usize; BAG_COUNT], log_every: u64) {
    let pieces = build_sequence(bag_indices);
    let mut search = PuctSearch::new(pieces);
    search.set_filter(empty_cycle_filter);

    eprintln!(
        "spotcheck bags=[{},{},{},{},{}] — running until solved (no time limit)...",
        bag_indices[0], bag_indices[1], bag_indices[2], bag_indices[3], bag_indices[4],
    );

    let start = Instant::now();
    // Effectively no deadline — 1 year
    let deadline = Instant::now() + std::time::Duration::from_secs(365 * 24 * 3600);
    let (found, iterations) = search.run_until_deadline(deadline, log_every, |iters, s| {
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "  progress iters={:>12} time={:>7.1}s nodes={:>12} edges={:>12} iters/s={:.0}",
            iters,
            elapsed,
            s.nodes.len(),
            s.edges.len(),
            iters as f64 / elapsed.max(1e-9),
        );
    });
    let elapsed = start.elapsed().as_secs_f64();

    if found {
        if let Some(ref p) = search.witness_placements
            && replay_witness(&search.pieces, p, MAX_HEIGHT).is_some()
        {
            eprintln!(
                "SOLVED time={elapsed:.3}s iters={iterations} nodes={} edges={}",
                search.nodes.len(),
                search.edges.len()
            );
            eprintln!();
            // Print summary, then launch interactive viewer
            let mut board: TetrisBoard<10, 20> = TetrisBoard::<10, 20>::new();
            for (step, placement) in p.iter().copied().enumerate() {
                let result = board.apply_piece_placement(placement);
                eprintln!(
                    "  step={step:>2} piece={} placement={:>3} lines={} cells={:>2} height={:>2}",
                    pieces[step],
                    placement.index(),
                    result.lines_cleared,
                    board.count(),
                    board.height(),
                );
            }
            eprintln!();
            interactive_viewer(&pieces, p);
            return;
        }
        eprintln!("INVALID WITNESS");
    } else {
        eprintln!("NOT SOLVED (should not happen with no deadline) iters={iterations}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn default_chain_stream_keeps_the_original_first_two_sequences() {
        let mut rng = 0xCAFE_BABE;
        let _initial = random_bags(&mut rng);
        assert_eq!(random_bags(&mut rng), [2358, 4587, 2603, 1095, 1332]);
        assert_eq!(random_bags(&mut rng), [60, 3309, 4482, 3005, 3258]);
    }
}
