use tetris_game::TetrisPieceBagState;
pub use tetris_playground::bag_graph::BoardAdmissibility;

/// Configuration for the full 7-bag adversarial solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolverConfig {
    pub admissibility: BoardAdmissibility,
    /// Maximum states to expand before halting (safety cap).
    pub max_states: usize,
    /// Root bag state (defaults to full bag).
    pub root_bag: TetrisPieceBagState,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            admissibility: BoardAdmissibility::default(),
            max_states: usize::MAX,
            root_bag: TetrisPieceBagState::full(),
        }
    }
}
