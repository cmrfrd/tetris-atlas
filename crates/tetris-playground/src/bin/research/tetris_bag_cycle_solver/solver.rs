use std::time::Instant;

use rustc_hash::FxHashMap;
use serde::Serialize;
use tetris_game::{TetrisBoard, TetrisPiece, TetrisPieceBagState, TetrisPiecePlacement};

use tetris_playground::bags::{PIECES_PER_BAG, PieceBranch, piece_branches};
use tetris_utils::HeaplessVec;

use crate::config::{BAG_LEN, SolverConfig};
use crate::state::{BoardCache, BoardId, MemoKey, WitnessKey};
use crate::transition::{TransitionCache, TransitionStats};

/// Statistics collected during the search.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct SolveStats {
    pub nodes_explored: u64,
    pub memo_hits: u64,
    pub memo_true: u64,
    pub memo_false: u64,
    pub cell_prunes: u64,
    pub target_hits: u64,
    pub piece_branches_attempted: u64,
    pub piece_branches_proven: u64,
    pub piece_branches_failed: u64,
    pub placement_branches_scanned: u64,
    pub witness_placements_selected: u64,
    pub deepest_ply_reached: u32,
    pub total_plies: u32,
    pub transition_cache_entries: usize,
    pub transition: TransitionStats,
    pub retrograde_states: usize,
    pub retrograde_edges: usize,
    pub retrograde_winning_states: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct WitnessEntry {
    pub placement_index: u8,
    pub child_board_id: Option<BoardId>,
    pub terminal: bool,
}

pub type WitnessPolicy = FxHashMap<WitnessKey, WitnessEntry>;

#[derive(Debug, Clone, Serialize)]
pub struct RootPieceDiagnostic {
    pub piece_index: u8,
    pub piece_name: String,
    pub proven: bool,
    pub placement_index: Option<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RootDiagnostics {
    pub proven_pieces: usize,
    pub total_pieces: usize,
    pub piece_coverage: f64,
    pub pieces: Vec<RootPieceDiagnostic>,
}

impl RootDiagnostics {
    pub fn from_witnesses(
        bag: TetrisPieceBagState,
        mut witness: impl FnMut(PieceBranch) -> Option<WitnessEntry>,
    ) -> Self {
        let total = bag.count();
        let mut proven = 0u8;
        let mut pieces = Vec::with_capacity(usize::from(total));
        for branch in piece_branches(bag) {
            let placement_index = witness(branch).map(|entry| entry.placement_index);
            proven += u8::from(placement_index.is_some());
            pieces.push(RootPieceDiagnostic {
                piece_index: branch.piece.index(),
                piece_name: branch.piece.to_string(),
                proven: placement_index.is_some(),
                placement_index,
            });
        }
        Self {
            proven_pieces: usize::from(proven),
            total_pieces: usize::from(total),
            piece_coverage: if total == 0 {
                1.0
            } else {
                f64::from(proven) / f64::from(total)
            },
            pieces,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RootPieceStatus {
    NotStarted,
    Running,
    Proven,
    Failed,
}

impl RootPieceStatus {
    fn short(self) -> &'static str {
        match self {
            RootPieceStatus::NotStarted => ".",
            RootPieceStatus::Running => "*",
            RootPieceStatus::Proven => "+",
            RootPieceStatus::Failed => "x",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RootProgress {
    pub statuses: [RootPieceStatus; PIECES_PER_BAG],
}

impl Default for RootProgress {
    fn default() -> Self {
        Self {
            statuses: [RootPieceStatus::NotStarted; PIECES_PER_BAG],
        }
    }
}

impl RootProgress {
    pub fn proven_count(self) -> usize {
        self.statuses
            .iter()
            .filter(|&&status| status == RootPieceStatus::Proven)
            .count()
    }

    pub fn failed_count(self) -> usize {
        self.statuses
            .iter()
            .filter(|&&status| status == RootPieceStatus::Failed)
            .count()
    }

    fn running_piece(self) -> Option<TetrisPiece> {
        TetrisPiece::all()
            .into_iter()
            .find(|piece| self.statuses[piece.index() as usize] == RootPieceStatus::Running)
    }

    pub fn compact(self) -> String {
        TetrisPiece::all()
            .into_iter()
            .map(|piece| format!("{piece}:{}", self.statuses[piece.index() as usize].short()))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Result of the solver run.
pub struct SolveResult {
    pub winning: bool,
    pub stats: SolveStats,
    pub boards: BoardCache,
    pub memo_entries: usize,
    pub policy: WitnessPolicy,
    pub root_diagnostics: Option<RootDiagnostics>,
    pub root_progress: RootProgress,
}

impl SolveResult {
    #[inline]
    pub fn boards_interned(&self) -> usize {
        self.boards.len()
    }
}

/// Core AND-OR memoized search solver.
pub struct Solver {
    config: SolverConfig,
    boards: BoardCache,
    memo: FxHashMap<MemoKey, bool>,
    policy: WitnessPolicy,
    transitions: TransitionCache,
    empty_board_id: BoardId,
    stats: SolveStats,
    root_progress: RootProgress,
    last_report: Instant,
    start_time: Instant,
    diagnostics_enabled: bool,
}

impl Solver {
    pub fn new(config: SolverConfig, diagnostics_enabled: bool) -> Self {
        let mut boards = BoardCache::new();
        let empty_board_id = boards.get_or_insert(TetrisBoard::<10, 20>::new());
        let now = Instant::now();
        Self {
            config,
            boards,
            memo: FxHashMap::default(),
            policy: FxHashMap::default(),
            transitions: TransitionCache::new(config.admissibility),
            empty_board_id,
            stats: SolveStats {
                total_plies: config.total_pieces(),
                ..SolveStats::default()
            },
            root_progress: RootProgress::default(),
            last_report: now,
            start_time: now,
            diagnostics_enabled,
        }
    }

    pub fn solve(mut self) -> SolveResult {
        self.start_time = Instant::now();
        self.last_report = self.start_time;

        let bag = TetrisPieceBagState::full();
        let cycles = self.config.bag_cycles;
        let winning = self.search(self.empty_board_id, bag, cycles);
        let root_diagnostics = self
            .diagnostics_enabled
            .then(|| self.diagnose_root_piece_coverage());
        self.stats.transition_cache_entries = self.transitions.len();
        self.stats.transition = self.transitions.stats();
        let memo_entries = self.memo.len();

        SolveResult {
            winning,
            stats: self.stats,
            boards: self.boards,
            memo_entries,
            policy: self.policy,
            root_diagnostics,
            root_progress: self.root_progress,
        }
    }

    /// Recursive AND-OR search.
    ///
    /// Every draw must have a reply that reaches the target at the end of the last bag.
    fn search(
        &mut self,
        board_id: BoardId,
        bag: TetrisPieceBagState,
        cycles_remaining: u32,
    ) -> bool {
        // Progress reporting
        self.stats.nodes_explored += 1;
        let pieces_remaining =
            u32::from(bag.count()) + cycles_remaining.saturating_sub(1) * BAG_LEN;
        let ply = self.stats.total_plies.saturating_sub(pieces_remaining);
        self.stats.deepest_ply_reached = self.stats.deepest_ply_reached.max(ply);
        if self.stats.nodes_explored.is_multiple_of(100_000) {
            self.maybe_report();
        }

        // 1. Memo lookup
        let key = MemoKey::new(board_id, bag, cycles_remaining);
        if let Some(&result) = self.memo.get(&key) {
            self.stats.memo_hits += 1;
            return result;
        }

        let board = self.boards.boards[board_id as usize];

        // 2. Cell-count feasibility prune.
        //    Total cells after placing all remaining pieces = current + 4*pieces_remaining.
        //    To reach empty board, must clear complete rows of 10. So the total must be
        //    divisible by 10.
        if self.config.uses_empty_reset() {
            let total_cells = u64::from(board.count()) + 4 * u64::from(pieces_remaining);
            if !total_cells.is_multiple_of(10) {
                self.stats.cell_prunes += 1;
                self.stats.memo_false += 1;
                self.memo.insert(key, false);
                return false;
            }
        }

        // Try the smallest placement catalogs first so losing branches fail early.
        let mut draws = HeaplessVec::<PieceBranch, PIECES_PER_BAG>::new();
        for branch in piece_branches(bag) {
            draws.push(branch);
        }
        draws.as_mut_slice().sort_unstable_by_key(|branch| {
            <TetrisPiecePlacement<10>>::all_from_piece(branch.piece).len()
        });

        let is_root = self.is_root_state(board_id, bag, cycles_remaining);
        for &branch in draws.to_slice() {
            let piece = branch.piece;
            if is_root {
                self.root_progress.statuses[piece.index() as usize] = RootPieceStatus::Running;
            }
            let witness = self.prove_piece_branch(board_id, board, bag, cycles_remaining, branch);
            if witness.is_none() {
                if is_root {
                    self.root_progress.statuses[piece.index() as usize] = RootPieceStatus::Failed;
                }
                self.stats.memo_false += 1;
                self.memo.insert(key, false);
                return false;
            }
            if is_root {
                self.root_progress.statuses[piece.index() as usize] = RootPieceStatus::Proven;
            }
        }

        self.stats.memo_true += 1;
        self.memo.insert(key, true);
        true
    }

    /// Try clears first. Only the last draw of the last bag checks the terminal target.
    fn prove_piece_branch(
        &mut self,
        board_id: BoardId,
        board: TetrisBoard<10, 20>,
        bag: TetrisPieceBagState,
        cycles_remaining: u32,
        branch: PieceBranch,
    ) -> Option<WitnessEntry> {
        self.stats.piece_branches_attempted += 1;
        let cycles_after = cycles_remaining - u32::from(bag.count() == 1);

        // Own the candidates while the recursive search updates the same cache.
        let mut moves = self.transitions.successors(board, branch.piece).to_vec();
        self.stats.placement_branches_scanned += moves.len() as u64;
        moves.sort_unstable_by(|a, b| b.lines_cleared.cmp(&a.lines_cleared));

        for candidate in moves {
            let child_board_id = if cycles_after == 0 {
                if !self.config.target_contains(&candidate.board) {
                    continue;
                }
                self.stats.target_hits += 1;
                self.stats.deepest_ply_reached = self.stats.total_plies;
                None
            } else {
                let child = self.boards.get_or_insert(candidate.board);
                if !self.search(child, branch.next_bag, cycles_after) {
                    continue;
                }
                Some(child)
            };
            let witness = WitnessEntry {
                placement_index: candidate.placement.index(),
                child_board_id,
                terminal: child_board_id.is_none(),
            };
            self.policy.insert(
                WitnessKey::new(board_id, bag, cycles_remaining, branch.piece),
                witness,
            );
            self.stats.witness_placements_selected += 1;
            self.stats.piece_branches_proven += 1;
            return Some(witness);
        }

        self.stats.piece_branches_failed += 1;
        None
    }

    fn diagnose_root_piece_coverage(&mut self) -> RootDiagnostics {
        let bag = TetrisPieceBagState::full();
        let cycles = self.config.bag_cycles;
        let board_id = self.empty_board_id;
        let board = self.boards.boards[board_id as usize];
        RootDiagnostics::from_witnesses(bag, |branch| {
            self.prove_piece_branch(board_id, board, bag, cycles, branch)
        })
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
    )]
    fn maybe_report(&mut self) {
        if self.last_report.elapsed().as_secs() >= 2 {
            let elapsed = self.start_time.elapsed().as_secs_f64();
            let rate = self.stats.nodes_explored as f64 / elapsed;
            let memo_resolved = self.stats.memo_true + self.stats.memo_false;
            let memo_win_pct = percentage(self.stats.memo_true, memo_resolved);
            let branch_win_pct = percentage(
                self.stats.piece_branches_proven,
                self.stats.piece_branches_proven + self.stats.piece_branches_failed,
            );
            let depth_pct = percentage(
                self.stats.deepest_ply_reached as u64,
                self.stats.total_plies as u64,
            );
            eprintln!(
                "[search] {:.1}s | nodes={} memo_hits={} memo_size={} memo_true={} memo_false={} memo_win={:.1}% boards={} depth={}/{} ({:.1}%) root=[{}] root_done={}/{PIECES_PER_BAG} root_failed={} running={} target_hits={} branch_win={:.1}% placements_scanned={} witnesses={} cell_prunes={} lost_prunes={} adm_prunes={} transition_cache={} cache_hits={} cache_misses={} ({:.0} nodes/s)",
                elapsed,
                self.stats.nodes_explored,
                self.stats.memo_hits,
                self.memo.len(),
                self.stats.memo_true,
                self.stats.memo_false,
                memo_win_pct,
                self.boards.len(),
                self.stats.deepest_ply_reached,
                self.stats.total_plies,
                depth_pct,
                self.root_progress.compact(),
                self.root_progress.proven_count(),
                self.root_progress.failed_count(),
                self.root_progress
                    .running_piece()
                    .map_or_else(|| "-".to_owned(), |p| p.to_string()),
                self.stats.target_hits,
                branch_win_pct,
                self.stats.placement_branches_scanned,
                self.stats.witness_placements_selected,
                self.stats.cell_prunes,
                self.transitions.stats().lost_prunes,
                self.transitions.stats().admissibility_prunes,
                self.transitions.len(),
                self.transitions.stats().cache_hits,
                self.transitions.stats().cache_misses,
                rate,
            );
            self.last_report = Instant::now();
        }
    }

    #[inline]
    fn is_root_state(
        &self,
        board_id: BoardId,
        bag: TetrisPieceBagState,
        cycles_remaining: u32,
    ) -> bool {
        board_id == self.empty_board_id
            && bag == TetrisPieceBagState::full()
            && cycles_remaining == self.config.bag_cycles
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "Floating-point values here are approximate scores, tensor math, or reporting statistics; exact state identifiers remain integers."
)]
fn percentage(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 * 100.0 / denominator as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BoardAdmissibility, TargetMode};
    use crate::fixtures::{empty_target_config, single_i_bag, single_i_clear_board};
    use crate::retrograde::solve_with_retrograde;
    use crate::verifier::verify_witness_policy;

    #[test]
    fn dfs_checks_the_target_only_on_the_final_draw_of_the_final_cycle() {
        let config = empty_target_config();
        let mut solver = Solver::new(config, false);
        let board_id = solver.boards.get_or_insert(single_i_clear_board());
        assert!(!solver.search(board_id, single_i_bag(), 2));
        assert!(solver.search(board_id, single_i_bag(), 1));
        let replay = verify_witness_policy(
            config,
            &solver.boards,
            &solver.policy,
            board_id,
            single_i_bag(),
            1,
        );
        assert!(replay.is_clean());
        assert_eq!(replay.terminal_target_hits, 1);
        assert_eq!(solver.stats.target_hits, 1);
        assert_eq!(solver.stats.placement_branches_scanned, 1);
        assert_eq!(solver.stats.witness_placements_selected, 1);
        assert_eq!(solver.stats.piece_branches_proven, 1);
    }

    #[test]
    fn dfs_and_retrograde_agree_under_independent_board_and_target_caps() {
        for max_height in 1..=2 {
            for max_count in [8, 18] {
                let config = SolverConfig {
                    bag_cycles: 1,
                    admissibility: BoardAdmissibility {
                        max_height,
                        max_count,
                        max_holes: 0,
                        ..BoardAdmissibility::default()
                    },
                    target_mode: TargetMode::LowClean,
                    closed_set_admissibility: BoardAdmissibility {
                        max_height: 1,
                        ..BoardAdmissibility::default()
                    },
                };
                // Verify the first frontier before expanding the full bag.
                let mut cache = TransitionCache::new(config.admissibility);
                let first = cache.successors(TetrisBoard::new(), TetrisPiece::I);
                assert_eq!(first.len(), 7);
                let dfs = Solver::new(config, true).solve();
                let retro = solve_with_retrograde(config);
                assert_eq!(dfs.winning, retro.winning);
                let diagnostics = dfs.root_diagnostics.expect("DFS diagnostics enabled");
                assert_eq!(diagnostics.total_pieces, 7);
                assert_eq!(
                    diagnostics.proven_pieces,
                    retro.root_progress.proven_count()
                );
                for (left, right) in diagnostics.pieces.iter().zip(
                    retro
                        .root_diagnostics
                        .expect("retrograde diagnostics")
                        .pieces,
                ) {
                    assert_eq!(left.piece_index, right.piece_index);
                    assert_eq!(left.proven, right.proven);
                }
                assert_eq!(
                    dfs.stats.piece_branches_attempted,
                    dfs.stats.piece_branches_failed + dfs.stats.piece_branches_proven
                );
                assert_eq!(
                    dfs.stats.piece_branches_proven,
                    dfs.stats.witness_placements_selected
                );
                assert_eq!(
                    dfs.stats.transition.cache_hits + dfs.stats.transition.cache_misses,
                    dfs.stats.piece_branches_attempted
                );
                assert_eq!(
                    dfs.stats.transition_cache_entries as u64,
                    dfs.stats.transition.cache_misses
                );
                assert_eq!(
                    dfs.stats.memo_true + dfs.stats.memo_false,
                    dfs.memo_entries as u64
                );
            }
        }
    }
}
