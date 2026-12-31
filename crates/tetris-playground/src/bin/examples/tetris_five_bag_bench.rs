#![feature(generic_const_exprs)]
//! Benchmark: solve 10 fixed random 5-bag sequences and report total time.
//!
//! This binary is the autoresearch verification target.
//! It picks 10 deterministic random ordinals (seeded from 0xCAFE_BABE),
//! const-computes the full piece sequences at compile time, runs the
//! PUCT/MCTS search on each (single-threaded, serial), and prints the
//! total elapsed seconds as the last line of output.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use rustc_hash::FxHasher;
use tetris_game::{
    StandardTetris, TetrisBoard, TetrisGameConfig, TetrisPiece, TetrisPiecePlacement,
};
use tetris_playground::five_bag::{
    TOTAL_FIVE_BAG_SEQUENCES, TOTAL_PIECES, bag_tuple_from_ordinal, build_sequence,
};
use tetris_search::{
    TetrisBoardScoreState, height_mse_board_score, height_mse_distance_from_empty,
};

const NUM_SEQUENCES: usize = 10;

const fn splitmix64(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    (s, z)
}

/// 10 random piece sequences, const-computed from seed 0xCAFE_BABE.
/// Never change this — it defines the benchmark workload.
const BENCH_SEQUENCES: [[TetrisPiece; TOTAL_PIECES]; NUM_SEQUENCES] = {
    let mut sequences = [[TetrisPiece::O; TOTAL_PIECES]; NUM_SEQUENCES];
    let mut state = 0xCAFE_BABE_u64;
    let mut i = 0;
    while i < NUM_SEQUENCES {
        let (s1, lo) = splitmix64(state);
        let (s2, hi) = splitmix64(s1);
        state = s2;
        let raw = ((hi as u128) << 64) | (lo as u128);
        let ordinal = raw % TOTAL_FIVE_BAG_SEQUENCES;
        sequences[i] = build_sequence(bag_tuple_from_ordinal(ordinal));
        i += 1;
    }
    sequences
};

// --- PUCT/MCTS search ---

const BEAM_ROLLOUT_WIDTH: usize = 8;
const BEAM_ROLLOUT_MIN_DEPTH: u8 = 28; // only do rollout for last bag (step >= 28)

const MCTS_EXPLORATION: f32 = 1.0;
#[allow(
    clippy::cast_possible_truncation,
    reason = "StandardTetris has twenty playable rows."
)]
const MAX_HEIGHT: u32 = StandardTetris::ROWS as u32;
const MAX_CHILDREN: usize = 20;
const PRIOR_NOISE_AMPLITUDE: f32 = 1.0;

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
    children_start: u32, // index into edge arena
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

struct SearchResult {
    placements: Option<[TetrisPiecePlacement<10>; TOTAL_PIECES]>,
    iterations: u64,
    restarts: u32,
    nodes: usize,
}

struct PuctSearch<'a> {
    pieces: &'a [TetrisPiece],
    nodes: Vec<SearchNode>,
    edges: Vec<ActionEdge>, // flat arena for all edges
    witness_placements: Option<[TetrisPiecePlacement<10>; TOTAL_PIECES]>,
    noise_seed: u64,
    // Reusable scratch space (avoids re-init each call)
    path_edges: [(usize, usize); TOTAL_PIECES],
    path_placements: [TetrisPiecePlacement<10>; TOTAL_PIECES],
    expand_candidates: [Candidate; <TetrisPiecePlacement<10>>::MAX_PIECE_PLACEMENT_COUNT],
    beam_scratch: BeamRolloutScratch,
}

impl<'a> PuctSearch<'a> {
    fn new(pieces: &'a [TetrisPiece]) -> Self {
        let root_state = SearchState {
            board: TetrisBoard::<10, 20>::new(),
            step: 0u8,
        };
        let mut nodes = Vec::with_capacity(64 * 1024);
        nodes.push(SearchNode::new(root_state));
        Self {
            pieces,
            nodes,
            edges: Vec::with_capacity(64 * 1024),
            witness_placements: None,
            noise_seed: 0,
            path_edges: [(usize::MAX, usize::MAX); TOTAL_PIECES],
            path_placements: [DEFAULT_PLACEMENT; TOTAL_PIECES],
            expand_candidates: [DEFAULT_CANDIDATE;
                <TetrisPiecePlacement<10>>::MAX_PIECE_PLACEMENT_COUNT],
            beam_scratch: BeamRolloutScratch::new(),
        }
    }

    /// Clear the tree for a new restart, reusing allocated memory.
    fn reset(&mut self, noise_seed: u64) {
        self.nodes.clear();
        self.edges.clear();
        self.nodes.push(SearchNode::new(SearchState {
            board: TetrisBoard::<10, 20>::new(),
            step: 0u8,
        }));
        self.witness_placements = None;
        self.noise_seed = noise_seed;
    }

    /// Run MCTS with noise-based restarts until deadline or solution found.
    fn search_until_deadline(
        &mut self,
        deadline: Instant,
        max_iters_per_restart: u64,
        max_restarts: u32,
    ) -> SearchResult {
        let mut total_iters = 0u64;
        let mut total_nodes = 0usize;
        for restart in 0..max_restarts {
            let noise_seed = if restart == 0 { 0 } else { restart as u64 };
            self.reset(noise_seed);
            for iter in 0..max_iters_per_restart {
                self.run_iteration();
                if self.witness_placements.is_some() {
                    total_iters += iter + 1;
                    total_nodes += self.nodes.len();
                    return SearchResult {
                        placements: self.witness_placements,
                        iterations: total_iters,
                        restarts: restart + 1,
                        nodes: total_nodes,
                    };
                }
                if iter & 0x1FFF == 0x1FFF && Instant::now() >= deadline {
                    total_iters += iter + 1;
                    total_nodes += self.nodes.len();
                    return SearchResult {
                        placements: None,
                        iterations: total_iters,
                        restarts: restart + 1,
                        nodes: total_nodes,
                    };
                }
            }
            total_iters += max_iters_per_restart;
            total_nodes += self.nodes.len();
            if Instant::now() >= deadline {
                return SearchResult {
                    placements: None,
                    iterations: total_iters,
                    restarts: restart + 1,
                    nodes: total_nodes,
                };
            }
        }
        SearchResult {
            placements: None,
            iterations: total_iters,
            restarts: max_restarts,
            nodes: total_nodes,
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
                    break self.evaluate_leaf(node_id, path_len);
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

    fn evaluate_leaf(&mut self, node_id: usize, path_len: usize) -> f32 {
        let state = self.nodes[node_id].state;

        // For deep nodes, use beam rollout for better value estimate
        if state.step >= BEAM_ROLLOUT_MIN_DEPTH {
            let (value, witness) = self.beam_scratch.rollout(
                state.board,
                state.step as usize,
                self.pieces,
                &self.path_placements,
            );
            if let Some(placements) = witness
                && path_len == state.step as usize
            {
                self.witness_placements = Some(placements);
            }
            return value;
        }

        nonterminal_value(state.board, state.step as usize, self.pieces.len())
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "Indices align board coordinates or parallel buffers; retain the existing traversal and independent reference calculation."
    )]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "child_len is bounded by the fixed 10-column placement catalog, well below u16::MAX."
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

            let mut prior_score = scorer_prior(next, result.lines_cleared);

            // Add deterministic noise to break ties differently per restart.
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

        let edges_start = u32::try_from(self.edges.len())
            .expect("graph index must fit its packed representation");
        for idx in 0..child_len {
            let candidate = self.expand_candidates[idx];
            let child_state = SearchState {
                board: candidate.board,
                step: state.step + 1u8,
            };
            let child = self.nodes.len();
            self.nodes.push(SearchNode::new(child_state));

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
        reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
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

/// Pre-allocated scratch memory for beam rollout.
const MAX_BEAM_CANDS: usize =
    BEAM_ROLLOUT_WIDTH * <TetrisPiecePlacement<10>>::MAX_PIECE_PLACEMENT_COUNT;

struct BeamRolloutScratch {
    beam_boards: [TetrisBoard<10, 20>; BEAM_ROLLOUT_WIDTH],
    beam_actions: [[TetrisPiecePlacement<10>; TOTAL_PIECES]; BEAM_ROLLOUT_WIDTH],
    cand_boards: [TetrisBoard<10, 20>; MAX_BEAM_CANDS],
    cand_scores: [f32; MAX_BEAM_CANDS],
    cand_parent: [u8; MAX_BEAM_CANDS],
    cand_action: [TetrisPiecePlacement<10>; MAX_BEAM_CANDS],
}

impl BeamRolloutScratch {
    fn new() -> Self {
        Self {
            beam_boards: [TetrisBoard::<10, 20>::new(); BEAM_ROLLOUT_WIDTH],
            beam_actions: [[DEFAULT_PLACEMENT; TOTAL_PIECES]; BEAM_ROLLOUT_WIDTH],
            cand_boards: [TetrisBoard::<10, 20>::new(); MAX_BEAM_CANDS],
            cand_scores: [f32::NEG_INFINITY; MAX_BEAM_CANDS],
            cand_parent: [0u8; MAX_BEAM_CANDS],
            cand_action: [DEFAULT_PLACEMENT; MAX_BEAM_CANDS],
        }
    }

    /// Run beam rollout from (board, start_step) over remaining pieces.
    /// Returns (value, optional witness placements).
    #[allow(
        clippy::cast_precision_loss,
        reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "Indices align board coordinates or parallel buffers; retain the existing traversal and independent reference calculation."
    )]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "Parent indices are below the fixed beam width of eight."
    )]
    fn rollout(
        &mut self,
        board: TetrisBoard<10, 20>,
        start_step: usize,
        pieces: &[TetrisPiece],
        path_so_far: &[TetrisPiecePlacement<10>; TOTAL_PIECES],
    ) -> (f32, Option<[TetrisPiecePlacement<10>; TOTAL_PIECES]>) {
        const K: usize = BEAM_ROLLOUT_WIDTH;
        let mut beam_len = 1usize;

        self.beam_boards[0] = board;
        // Copy the PUCT path for steps 0..start_step into beam element 0
        self.beam_actions[0] = *path_so_far;

        for step in start_step..pieces.len() {
            let piece = pieces[step];
            let mut cand_len = 0usize;

            for bi in 0..beam_len {
                for &placement in <TetrisPiecePlacement<10>>::all_from_piece(piece) {
                    let mut next = self.beam_boards[bi];
                    let result = next.apply_piece_placement(placement);
                    if result.is_lost || next.height() > MAX_HEIGHT {
                        continue;
                    }
                    if cand_len < MAX_BEAM_CANDS {
                        self.cand_boards[cand_len] = next;
                        self.cand_scores[cand_len] = scorer_prior(next, result.lines_cleared);
                        self.cand_parent[cand_len] = bi as u8;
                        self.cand_action[cand_len] = placement;
                        cand_len += 1;
                    }
                }
            }

            if cand_len == 0 {
                return (-1.0, None);
            }

            let keep = cand_len.min(K);
            for i in 0..keep {
                let mut best = i;
                for j in (i + 1)..cand_len {
                    if self.cand_scores[j] > self.cand_scores[best] {
                        best = j;
                    }
                }
                if best != i {
                    self.cand_boards.swap(i, best);
                    self.cand_scores.swap(i, best);
                    self.cand_parent.swap(i, best);
                    self.cand_action.swap(i, best);
                }
            }

            // A parent may supply several children, in any rank order. Read
            // every history from the previous beam, including for swaps.
            let parents = self.beam_actions;
            beam_len = keep;
            for i in 0..keep {
                let pi = self.cand_parent[i] as usize;
                self.beam_actions[i] = parents[pi];
                self.beam_actions[i][step] = self.cand_action[i];
                self.beam_boards[i] = self.cand_boards[i];
            }
        }

        // Check for empty board
        for bi in 0..beam_len {
            if self.beam_boards[bi].count() == 0 {
                return (1.0, Some(self.beam_actions[bi]));
            }
        }

        let mut best_cells = u32::MAX;
        for bi in 0..beam_len {
            best_cells = best_cells.min(self.beam_boards[bi].count());
        }
        ((-(best_cells as f32) / 20.0).max(-1.0), None)
    }
}

fn scorer_prior(board: TetrisBoard<10, 20>, recent_lines_cleared: u32) -> f32 {
    height_mse_board_score(&TetrisBoardScoreState {
        board,
        recent_lines_cleared,
    })
}

#[allow(
    clippy::cast_precision_loss,
    reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
)]
fn nonterminal_value(board: TetrisBoard<10, 20>, step: usize, total_steps: usize) -> f32 {
    let scorer_value = score_value_from_empty_distance(board);
    let depth_value = step as f32 / total_steps.max(1) as f32;
    (scorer_value * 0.85 + depth_value * 0.15).clamp(-1.0, 0.99)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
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
    reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "The normalized hash is an approximate unit-interval noise value; rounding to f32 is intentional."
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

fn replay_witness(
    pieces: &[TetrisPiece; TOTAL_PIECES],
    placements: &[TetrisPiecePlacement<10>; TOTAL_PIECES],
) -> bool {
    let mut board: TetrisBoard<10, 20> = TetrisBoard::<10, 20>::new();
    let mut lines_cleared = 0u32;
    for (idx, placement) in placements.iter().copied().enumerate() {
        if placement.piece != pieces[idx] {
            return false;
        }
        let result = board.apply_piece_placement(placement);
        if result.is_lost {
            return false;
        }
        lines_cleared += result.lines_cleared;
    }
    board.count() == 0 && lines_cleared == 14
}

const PER_SEQ_TIMEOUT_SECS: u64 = 10;
const GLOBAL_TIMEOUT_SECS: u64 = 360;
const DEFAULT_MAX_ITERS_PER_RESTART: u64 = u64::MAX;
const DEFAULT_MAX_RESTARTS: u32 = u32::MAX;

#[allow(
    clippy::cast_precision_loss,
    reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
)]
fn main() {
    let overall_start = Instant::now();
    let global_deadline = overall_start + std::time::Duration::from_secs(GLOBAL_TIMEOUT_SECS);
    let mut solved = 0usize;
    let mut total_solve_time = 0.0f64;

    let mut search = PuctSearch::new(&BENCH_SEQUENCES[0]);

    for (seq_idx, pieces) in BENCH_SEQUENCES.iter().enumerate() {
        if Instant::now() >= global_deadline {
            eprintln!("seq={seq_idx} skipped (global deadline)");
            total_solve_time += PER_SEQ_TIMEOUT_SECS as f64;
            continue;
        }

        search.pieces = pieces;
        let seq_start = Instant::now();
        let seq_deadline =
            (seq_start + std::time::Duration::from_secs(PER_SEQ_TIMEOUT_SECS)).min(global_deadline);
        let result = search.search_until_deadline(
            seq_deadline,
            DEFAULT_MAX_ITERS_PER_RESTART,
            DEFAULT_MAX_RESTARTS,
        );
        let seq_elapsed = seq_start.elapsed().as_secs_f64();

        match result.placements {
            Some(placements) if replay_witness(pieces, &placements) => {
                solved += 1;
                total_solve_time += seq_elapsed;
                eprintln!(
                    "seq={seq_idx} solved=true time={seq_elapsed:.3}s iters={} restarts={} nodes={}",
                    result.iterations, result.restarts, result.nodes,
                );
            }
            _ => {
                total_solve_time += PER_SEQ_TIMEOUT_SECS as f64;
                eprintln!(
                    "seq={seq_idx} solved=false time={seq_elapsed:.3}s iters={} restarts={} nodes={}",
                    result.iterations, result.restarts, result.nodes,
                );
            }
        }
    }

    let total_elapsed = overall_start.elapsed().as_secs_f64();
    eprintln!(
        "solved={solved}/{NUM_SEQUENCES} wall={total_elapsed:.3}s metric={total_solve_time:.3}s"
    );
    println!("{total_solve_time:.3}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use tetris_playground::bags::BAG_PERMUTATIONS;

    #[test]
    fn final_bag_rollout_returns_a_replayable_witness_for_the_first_workload() {
        // Prefix reached on iteration 167087. In-place beam promotion used to
        // find an empty board here but return a different history for it.
        let prefix = [
            150, 15, 0, 44, 63, 111, 42, 80, 133, 95, 48, 42, 16, 1, 122, 40, 76, 43, 148, 7, 19,
            98, 145, 25, 75, 4, 57, 35,
        ];
        let pieces = &BENCH_SEQUENCES[0];
        let mut path = [DEFAULT_PLACEMENT; TOTAL_PIECES];
        let mut board = TetrisBoard::new();
        for (i, index) in prefix.into_iter().enumerate() {
            path[i] = TetrisPiecePlacement::from_index(index);
            assert_eq!(path[i].piece, pieces[i]);
            assert!(!board.apply_piece_placement(path[i]).is_lost);
        }
        let (value, witness) =
            BeamRolloutScratch::new().rollout(board, prefix.len(), pieces, &path);
        let witness = witness.expect("rollout should reach the empty board");
        assert_eq!(value, 1.0);
        assert_eq!(witness[..prefix.len()], path[..prefix.len()]);
        assert!(replay_witness(pieces, &witness));
    }

    #[test]
    fn promoted_beam_histories_replay_to_their_own_boards() {
        let mut scratch = BeamRolloutScratch::new();
        let path = [DEFAULT_PLACEMENT; TOTAL_PIECES];
        for pieces in BENCH_SEQUENCES {
            for depth in 1..=7 {
                let _ = scratch.rollout(TetrisBoard::new(), 0, &pieces[..depth], &path);
                for (slot, actions) in scratch.beam_actions.iter().enumerate() {
                    let mut board = TetrisBoard::new();
                    for (index, &placement) in actions[..depth].iter().enumerate() {
                        assert_eq!(placement.piece, pieces[index]);
                        assert!(!board.apply_piece_placement(placement).is_lost);
                    }
                    assert_eq!(
                        board, scratch.beam_boards[slot],
                        "depth={depth} slot={slot}"
                    );
                }
            }
        }
    }

    #[test]
    fn benchmark_keeps_all_ten_original_workloads() {
        let expected = [
            [4449, 3599, 3928, 4243, 763],
            [1036, 1564, 585, 3418, 140],
            [859, 2272, 2740, 3068, 4276],
            [875, 4595, 1287, 3476, 1426],
            [2247, 693, 3860, 623, 3257],
            [2604, 682, 4290, 3823, 3597],
            [2162, 3582, 397, 265, 3064],
            [4282, 1434, 4432, 3825, 229],
            [863, 4487, 4499, 4883, 888],
            [4185, 2696, 4666, 202, 1279],
        ];
        assert_eq!(BENCH_SEQUENCES.len(), expected.len());
        for (pieces, indices) in BENCH_SEQUENCES.iter().zip(expected) {
            for (bag, index) in pieces.chunks_exact(7).zip(indices) {
                assert_eq!(bag, BAG_PERMUTATIONS[index]);
            }
        }
    }
}
