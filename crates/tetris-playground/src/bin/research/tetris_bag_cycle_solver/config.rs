use clap::ValueEnum;
use serde::Serialize;
use tetris_game::{TetrisBoard, TetrisPieceBagState};
pub use tetris_playground::bag_graph::BoardAdmissibility;

pub const BAG_LEN: u32 = TetrisPieceBagState::FULL_MASK.count_ones();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ValueEnum)]
pub enum SearchAlgorithm {
    /// Memoized recursive AND-OR search.
    Dfs,
    /// Forward finite universe plus bottom-up dynamic programming.
    Retrograde,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ValueEnum)]
pub enum TargetMode {
    /// The terminal board must be exactly empty.
    Empty,
    /// The terminal board may be any board satisfying `closed_set_admissibility`.
    LowClean,
}

/// Configuration for the bag-cycle reset solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SolverConfig {
    /// Number of complete bag cycles. Must be a multiple of 5 for strict empty reset.
    pub bag_cycles: u32,
    /// Board admissibility constraints for pruning.
    pub admissibility: BoardAdmissibility,
    /// Terminal target predicate.
    pub target_mode: TargetMode,
    /// Terminal board constraints when `target_mode == TargetMode::LowClean`.
    pub closed_set_admissibility: BoardAdmissibility,
}

impl SolverConfig {
    #[inline]
    pub const fn total_pieces(self) -> u32 {
        self.bag_cycles * BAG_LEN
    }

    #[inline]
    pub fn target_contains(self, board: &TetrisBoard<10, 20>) -> bool {
        match self.target_mode {
            TargetMode::Empty => *board == TetrisBoard::<10, 20>::new(),
            TargetMode::LowClean => self.closed_set_admissibility.contains(board),
        }
    }

    #[inline]
    pub const fn uses_empty_reset(self) -> bool {
        matches!(self.target_mode, TargetMode::Empty)
    }
}
