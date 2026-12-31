//! Common PUCT mechanics for the fixed five-bag experiments.
//!
//! A candidate is one legal hard drop. Each caller chooses its own pruning,
//! exploration, noise, prior distribution and leaf evaluation.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use rustc_hash::FxHasher;
use tetris_game::{TetrisBoard, TetrisPiece, TetrisPiecePlacement};
use tetris_search::{
    TetrisBoardScoreState, height_mse_board_score, height_mse_distance_from_empty,
};
use tetris_utils::HeaplessVec;

// Preserve the original empty-return heuristics. A verified clear scores 1,
// every other leaf is below it, and terminal failures start at -1.
const LEAF_DISTANCE_SCALE: f32 = 200.0;
const LEAF_DISTANCE_WEIGHT: f32 = 0.85;
const LEAF_DEPTH_WEIGHT: f32 = 0.15;
const BEST_NONTERMINAL: f32 = 0.99;
const FAILURE_CELL_SCALE: f32 = 40.0;
const FAILURE_DISTANCE_SCALE: f32 = 400.0;
const FAILURE_HEIGHT_SCALE: f32 = 80.0;
const FAILURE_HOLE_SCALE: f32 = 80.0;
const WORST_FAILURE: f32 = -8.0;

pub const DEFAULT_PLACEMENT: TetrisPiecePlacement<10> = TetrisPiecePlacement::from_index(0);

/// One parent’s choice and the statistics of simulations through it.
#[derive(Clone, Copy, Debug)]
pub struct ActionEdge {
    pub placement: TetrisPiecePlacement<10>,
    pub child: usize,
    visits: u32,
    value_sum: f32,
    prior: f32,
}

impl ActionEdge {
    pub const fn new(placement: TetrisPiecePlacement<10>, child: usize, prior: f32) -> Self {
        Self {
            placement,
            child,
            visits: 0,
            value_sum: 0.0,
            prior,
        }
    }

    pub fn record(&mut self, value: f32) {
        self.visits = self.visits.saturating_add(1);
        self.value_sum += value;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub placement: TetrisPiecePlacement<10>,
    pub board: TetrisBoard<10, 20>,
    pub prior_score: f32,
}

pub type Candidates =
    HeaplessVec<Candidate, { TetrisPiecePlacement::<10>::MAX_PIECE_PLACEMENT_COUNT }>;

#[derive(Clone, Copy, Debug)]
pub struct PriorNoise {
    pub seed: u64,
    pub amplitude: f32,
}

/// Refill the scratch buffer in descending score order. Equal-score order
/// follows the original unstable sort of the engine’s placement catalog.
pub fn ranked_candidates(
    scratch: &mut Candidates,
    board: TetrisBoard<10, 20>,
    piece: TetrisPiece,
    step: usize,
    noise: Option<PriorNoise>,
    keep: impl Fn(TetrisBoard<10, 20>) -> bool,
) -> &[Candidate] {
    scratch.clear();
    for &placement in TetrisPiecePlacement::<10>::all_from_piece(piece) {
        let mut next = board;
        let result = next.apply_piece_placement(placement);
        if result.is_lost || !keep(next) {
            continue;
        }
        let mut prior_score = scorer_prior(next, result.lines_cleared);
        if let Some(noise) = noise {
            prior_score += noise.amplitude * prior_noise(board, step, placement, noise.seed);
        }
        scratch.push(Candidate {
            placement,
            board: next,
            prior_score,
        });
    }
    let candidates = scratch.as_mut_slice();
    candidates.sort_unstable_by(|left, right| {
        right
            .prior_score
            .partial_cmp(&left.prior_score)
            .unwrap_or(Ordering::Equal)
    });
    candidates
}

/// Normalize the full search width once. A short candidate list still uses
/// the prefix of these weights, preserving the exploration scale.
#[allow(
    clippy::cast_precision_loss,
    reason = "Rank priors are approximate heuristic probabilities."
)]
pub const fn rank_priors<const N: usize>() -> [f32; N] {
    let mut raw = [0.0f32; N];
    let mut sum = 0.0f32;
    let mut i = 0;
    while i < N {
        raw[i] = 1.0 / (i as f32 + 1.0);
        sum += raw[i];
        i += 1;
    }
    let mut j = 0;
    while j < N {
        raw[j] /= sum;
        j += 1;
    }
    raw
}

/// Maximize the mean value plus a prior-weighted exploration bonus.
/// An unvisited edge has zero mean. Ties keep the earliest ranked move.
#[allow(
    clippy::cast_precision_loss,
    reason = "Visit counts scale an approximate exploration bonus."
)]
pub fn select_child(parent_visits: u32, edges: &[ActionEdge], exploration: f32) -> Option<usize> {
    let exploration_scale = exploration * (parent_visits.max(1) as f32).sqrt();
    let mut best = None;
    let mut best_score = f32::NEG_INFINITY;

    for (index, edge) in edges.iter().enumerate() {
        let visits = edge.visits as f32;
        let mean = if edge.visits == 0 {
            0.0
        } else {
            edge.value_sum / visits
        };
        let score = mean + exploration_scale * edge.prior / (1.0 + visits);
        if score > best_score {
            best = Some(index);
            best_score = score;
        }
    }
    best
}

pub fn scorer_prior(board: TetrisBoard<10, 20>, recent_lines_cleared: u32) -> f32 {
    height_mse_board_score(&TetrisBoardScoreState {
        board,
        recent_lines_cleared,
    })
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These quantities only affect the heuristic score."
)]
pub fn nonterminal_value(board: TetrisBoard<10, 20>, step: usize, total_steps: usize) -> f32 {
    let scorer_value =
        (1.0 - height_mse_distance_from_empty(board) / LEAF_DISTANCE_SCALE).clamp(-1.0, 1.0);
    let depth_value = step as f32 / total_steps.max(1) as f32;
    (scorer_value * LEAF_DISTANCE_WEIGHT + depth_value * LEAF_DEPTH_WEIGHT)
        .clamp(-1.0, BEST_NONTERMINAL)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These quantities only affect the heuristic score."
)]
pub fn terminal_failure_value(board: TetrisBoard<10, 20>) -> f32 {
    let distance = height_mse_distance_from_empty(board);
    let cells = board.count();
    let height = board.height();
    let holes = board.total_holes();
    (-1.0
        - cells as f32 / FAILURE_CELL_SCALE
        - distance / FAILURE_DISTANCE_SCALE
        - height as f32 / FAILURE_HEIGHT_SCALE
        - holes as f32 / FAILURE_HOLE_SCALE)
        .max(WORST_FAILURE)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "These quantities only affect the heuristic score."
)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "The normalized hash is an approximate unit-interval noise value; rounding to f32 is intentional."
)]
fn prior_noise(
    board: TetrisBoard<10, 20>,
    step: usize,
    placement: TetrisPiecePlacement<10>,
    seed: u64,
) -> f32 {
    let mut hasher = FxHasher::default();
    seed.hash(&mut hasher);
    board.hash(&mut hasher);
    step.hash(&mut hasher);
    placement.index().hash(&mut hasher);
    let bits = hasher.finish();
    (bits as f64 / u64::MAX as f64) as f32 * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_balances_prior_mean_and_exact_ties() {
        assert_eq!(select_child(0, &[], 1.0), None);
        let mut edges =
            [0.25, 0.75, 0.75].map(|prior| ActionEdge::new(DEFAULT_PLACEMENT, 1, prior));
        assert_eq!(select_child(0, &edges, 1.0), Some(1));
        edges[1].record(-1.0);
        assert_eq!(select_child(1, &edges, 1.0), Some(2));
        edges[0].record(1.0);
        edges[0].record(0.0);
        edges[2].record(0.6);
        assert_eq!(select_child(4, &edges, 0.0), Some(2));
        edges[2].record(-0.6);
        assert_eq!(select_child(5, &edges, 0.5), Some(0));
        assert_eq!(select_child(100, &edges, 0.5), Some(2));
        assert_eq!(edges[0].visits, 2);
        assert_eq!(edges[0].value_sum.to_bits(), 1.0f32.to_bits());
    }

    #[test]
    fn rank_weights_use_the_full_width() {
        let priors = rank_priors::<4>();
        for (actual, expected) in priors.into_iter().zip([0.48, 0.24, 0.16, 0.12]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert!(rank_priors::<20>()[0] > rank_priors::<64>()[0]);
    }

    #[test]
    fn candidates_match_engine_replay_across_filters_and_scratch_reuse() {
        let mut scratch = Candidates::new();
        for board in [
            TetrisBoard::new(),
            TetrisBoard::from_limbs([1, 3, 1, 0, 0, 0, 0, 1, 1, 1]),
            TetrisBoard::from_limbs([0xfffff, 0, 0, 0, 0xfffff, 0, 0, 0, 0, 0xfffff]),
        ] {
            for piece in TetrisPiece::all() {
                for height in [20, 2, 0] {
                    let candidates =
                        ranked_candidates(&mut scratch, board, piece, 0usize, None, |b| {
                            b.height() <= height
                        });
                    let mut expected = Vec::new();
                    for &placement in TetrisPiecePlacement::<10>::all_from_piece(piece) {
                        let mut next = board;
                        let result = next.apply_piece_placement(placement);
                        if !result.is_lost && next.height() <= height {
                            expected.push((placement.index(), next));
                        }
                    }
                    let mut actual: Vec<_> = candidates
                        .iter()
                        .map(|c| (c.placement.index(), c.board))
                        .collect();
                    actual.sort_by_key(|&(placement, _)| placement);
                    expected.sort_by_key(|&(placement, _)| placement);
                    assert_eq!(actual, expected);
                    assert!(
                        candidates
                            .windows(2)
                            .all(|w| w[0].prior_score >= w[1].prior_score)
                    );
                    for candidate in candidates {
                        let expected = -height_mse_distance_from_empty(candidate.board);
                        assert_eq!(candidate.prior_score.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn noise_is_reproducible_and_uses_seed_step_board_and_move() {
        let board = TetrisBoard::new();
        let other = TetrisBoard::from_limbs([0, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
        let moves = TetrisPiecePlacement::<10>::all_from_piece(TetrisPiece::O);
        let first = prior_noise(board, 0usize, moves[0], 0);
        // A shrunken or one-sided distribution can still be deterministic.
        let values = (0..128).map(|seed| prior_noise(board, 0, moves[0], seed));
        assert!(values.clone().any(|v| v > 0.8));
        assert!(values.clone().any(|v| v < -0.8));
        assert!(values.clone().all(|v| (-1.0..=1.0).contains(&v)));
        for value in [
            prior_noise(board, 0usize, moves[0], 1),
            prior_noise(board, 1usize, moves[0], 0),
            prior_noise(other, 0usize, moves[0], 0),
            prior_noise(board, 0usize, moves[1], 0),
        ] {
            assert!((-1.0..=1.0).contains(&value));
            assert_ne!(value.to_bits(), first.to_bits());
        }
        let mut scratch = Candidates::new();
        let noise = Some(PriorNoise {
            seed: 0,
            amplitude: 2.5,
        });
        let candidates =
            ranked_candidates(&mut scratch, board, TetrisPiece::O, 0usize, noise, |_| true);
        let selected = candidates
            .iter()
            .find(|c| c.placement == moves[0])
            .expect("every O can drop on the empty board");
        let expected = scorer_prior(selected.board, 0) + 2.5 * first;
        assert_eq!(selected.prior_score.to_bits(), expected.to_bits());
    }

    #[test]
    fn empty_return_scores_keep_failure_and_success_separate() {
        let board = TetrisBoard::from_limbs([1, 0, 0, 2, 0, 0, 0, 0, 0, 0]);
        let distance = height_mse_distance_from_empty(board);
        let leaf = (1.0 - distance / 200.0) * 0.85 + 0.5 * 0.15;
        let loss = -1.0 - 2.0 / 40.0 - distance / 400.0 - 2.0 / 80.0 - 1.0 / 80.0;
        assert_eq!(nonterminal_value(board, 1, 2).to_bits(), leaf.to_bits());
        assert_eq!(terminal_failure_value(board).to_bits(), loss.to_bits());
        assert_eq!(
            nonterminal_value(TetrisBoard::new(), 35, 35).to_bits(),
            0.99f32.to_bits()
        );
        let tower = TetrisBoard::from_limbs([
            0xfffff, 0xfffff, 0xfffff, 0xfffff, 0xfffff, 0xfffff, 0xfffff, 0xfffff, 0xfffff, 0,
        ]);
        assert_eq!(terminal_failure_value(tower).to_bits(), (-8.0f32).to_bits());
        assert_eq!(
            nonterminal_value(tower, 0, 35).to_bits(),
            (-0.85f32).to_bits()
        );
    }
}
