#![feature(generic_const_exprs)]
//! Benchmark: solve 10 fixed random 5-bag sequences and report total time.
//!
//! This binary is the autoresearch verification target.
//! It picks 10 deterministic random ordinals (seeded from 0xCAFE_BABE),
//! const-computes the full piece sequences at compile time, runs the
//! PUCT/MCTS search on each (single-threaded, serial), and prints the
//! total elapsed seconds as the last line of output.

use std::time::Instant;

use tetris_game::{
    StandardTetris, TetrisBoard, TetrisGameConfig, TetrisPiece, TetrisPiecePlacement,
};
use tetris_playground::five_bag::search::{
    DEFAULT_PLACEMENT, nonterminal_value, rank_priors, scorer_prior,
};
use tetris_playground::five_bag::tree::{DEADLINE_CHECK_MASK, Placements, PuctTree, TreeOptions};
use tetris_playground::five_bag::{
    TOTAL_FIVE_BAG_SEQUENCES, TOTAL_PIECES, bag_tuple_from_ordinal, build_sequence,
    next_random_word, replay_witness,
};

const PER_SEQ_TIMEOUT_SECS: u64 = 10;
const GLOBAL_TIMEOUT_SECS: u64 = 360;
const DEFAULT_MAX_ITERS_PER_RESTART: u64 = u64::MAX;
const DEFAULT_MAX_RESTARTS: u32 = u32::MAX;

const NUM_SEQUENCES: usize = 10;

/// 10 random piece sequences, const-computed from seed 0xCAFE_BABE.
/// Never change this — it defines the benchmark workload.
const BENCH_SEQUENCES: [[TetrisPiece; TOTAL_PIECES]; NUM_SEQUENCES] = {
    let mut sequences = [[TetrisPiece::O; TOTAL_PIECES]; NUM_SEQUENCES];
    let mut rng = 0xCAFE_BABE;
    let mut i = 0;
    while i < NUM_SEQUENCES {
        let lo = next_random_word(&mut rng);
        let hi = next_random_word(&mut rng);
        let raw = ((hi as u128) << 64) | (lo as u128);
        let ordinal = raw % TOTAL_FIVE_BAG_SEQUENCES;
        sequences[i] = build_sequence(bag_tuple_from_ordinal(ordinal));
        i += 1;
    }
    sequences
};

// --- PUCT/MCTS search ---

const ROLLOUT_CELL_SCALE: f32 = 20.0;
const BEAM_ROLLOUT_WIDTH: usize = 8;
const BEAM_ROLLOUT_MIN_DEPTH: usize = TOTAL_PIECES - tetris_playground::bags::PIECES_PER_BAG;

const MCTS_EXPLORATION: f32 = 1.0;
#[allow(
    clippy::cast_possible_truncation,
    reason = "StandardTetris has twenty playable rows."
)]
const MAX_HEIGHT: u32 = StandardTetris::ROWS as u32;
const MAX_CHILDREN: usize = 20;
const PRIOR_NOISE_AMPLITUDE: f32 = 1.0;

const OPTIONS: TreeOptions = TreeOptions {
    exploration: MCTS_EXPLORATION,
    rank_priors: &rank_priors::<MAX_CHILDREN>(),
    noise_amplitude: PRIOR_NOISE_AMPLITUDE,
    max_nodes: u32::MAX as usize,
};

#[derive(Default)]
struct SearchResult {
    placements: Option<Placements>,
    iterations: u64,
    restarts: u32,
    nodes: usize,
}

/// Restart on the same sequence with new deterministic noise until the
/// iteration limit, deadline or first candidate witness.
fn search_until_deadline(
    tree: &mut PuctTree,
    beam: &mut BeamRolloutScratch,
    pieces: &[TetrisPiece; TOTAL_PIECES],
    deadline: Instant,
    max_iters_per_restart: u64,
    max_restarts: u32,
) -> SearchResult {
    let mut result = SearchResult::default();
    for restart in 0..max_restarts {
        tree.reset(*pieces, u64::from(restart));
        result.restarts += 1;
        for iter in 0..max_iters_per_restart {
            result.placements = tree.iterate(
                |board, _| board.height() <= MAX_HEIGHT,
                |board, path| {
                    if path.len() >= BEAM_ROLLOUT_MIN_DEPTH {
                        beam.rollout(board, pieces, path)
                    } else {
                        (nonterminal_value(board, path.len(), TOTAL_PIECES), None)
                    }
                },
            );
            result.iterations += 1;
            if result.placements.is_some()
                || (iter & DEADLINE_CHECK_MASK == DEADLINE_CHECK_MASK && Instant::now() >= deadline)
            {
                result.nodes += tree.node_count();
                return result;
            }
        }
        result.nodes += tree.node_count();
        if Instant::now() >= deadline {
            break;
        }
    }
    result
}

const MAX_BEAM_CANDS: usize =
    BEAM_ROLLOUT_WIDTH * <TetrisPiecePlacement<10>>::MAX_PIECE_PLACEMENT_COUNT;

/// Pre-allocated scratch memory for beam rollout.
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

    /// Continue a PUCT prefix over the remaining pieces.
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
        pieces: &[TetrisPiece],
        path_so_far: &[TetrisPiecePlacement<10>],
    ) -> (f32, Option<Placements>) {
        const K: usize = BEAM_ROLLOUT_WIDTH;
        let mut beam_len = 1usize;

        self.beam_boards[0] = board;
        let start_step = path_so_far.len();
        self.beam_actions[0][..start_step].copy_from_slice(path_so_far);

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
        ((-(best_cells as f32) / ROLLOUT_CELL_SCALE).max(-1.0), None)
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
)]
fn main() {
    let overall_start = Instant::now();
    let global_deadline = overall_start + std::time::Duration::from_secs(GLOBAL_TIMEOUT_SECS);
    let mut solved = 0usize;
    let mut total_solve_time = 0.0f64;

    let mut tree = PuctTree::new(BENCH_SEQUENCES[0], OPTIONS);
    let mut beam = BeamRolloutScratch::new();

    for (seq_idx, pieces) in BENCH_SEQUENCES.iter().enumerate() {
        if Instant::now() >= global_deadline {
            eprintln!("seq={seq_idx} skipped (global deadline)");
            total_solve_time += PER_SEQ_TIMEOUT_SECS as f64;
            continue;
        }

        let seq_start = Instant::now();
        let seq_deadline =
            (seq_start + std::time::Duration::from_secs(PER_SEQ_TIMEOUT_SECS)).min(global_deadline);
        let result = search_until_deadline(
            &mut tree,
            &mut beam,
            pieces,
            seq_deadline,
            DEFAULT_MAX_ITERS_PER_RESTART,
            DEFAULT_MAX_RESTARTS,
        );
        let seq_elapsed = seq_start.elapsed().as_secs_f64();

        match result.placements {
            Some(placements) if replay_witness(pieces, &placements, MAX_HEIGHT).is_some() => {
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
    fn bounded_restarts_reset_the_tree_and_accumulate_only_actual_work() {
        let mut tree = PuctTree::new(BENCH_SEQUENCES[0], OPTIONS);
        let mut beam = BeamRolloutScratch::new();
        let pieces = &BENCH_SEQUENCES[1];
        for limit in [0, 1, 2] {
            let result = search_until_deadline(
                &mut tree,
                &mut beam,
                pieces,
                Instant::now() + std::time::Duration::from_secs(60),
                1,
                limit,
            );
            assert_eq!(result.placements, None);
            assert_eq!(result.iterations, u64::from(limit));
            assert_eq!(result.restarts, limit);
            let width = TetrisPiecePlacement::<10>::all_from_piece(pieces[0])
                .len()
                .min(MAX_CHILDREN);
            assert_eq!(result.nodes, (1 + width) * limit as usize);
        }
    }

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
            BeamRolloutScratch::new().rollout(board, pieces, &path[..prefix.len()]);
        let witness = witness.expect("rollout should reach the empty board");
        assert_eq!(value, 1.0);
        assert_eq!(witness[..prefix.len()], path[..prefix.len()]);
        assert!(replay_witness(pieces, &witness, MAX_HEIGHT).is_some());
    }

    #[test]
    fn promoted_beam_histories_replay_to_their_own_boards() {
        let mut scratch = BeamRolloutScratch::new();
        for pieces in BENCH_SEQUENCES {
            for depth in 1..=7 {
                let _ = scratch.rollout(TetrisBoard::new(), &pieces[..depth], &[]);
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
