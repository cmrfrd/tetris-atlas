use rustc_hash::FxHashMap;
use tetris_game::{TetrisBoard, TetrisPieceBagState};

use tetris_playground::bags::{PIECES_PER_BAG, piece_branches};

use crate::config::{BAG_LEN, SolverConfig};
use crate::solver::{
    RootDiagnostics, RootPieceStatus, RootProgress, SolveResult, SolveStats, WitnessEntry,
};
use crate::state::{BoardCache, BoardId, WitnessKey};
use crate::transition::TransitionCache;

type StateId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TimedStateKey {
    board_id: BoardId,
    bag: TetrisPieceBagState,
    plies_remaining: u32,
}

#[derive(Debug, Clone, Copy)]
struct Edge {
    placement_index: u8,
    succ: StateId,
}

#[derive(Debug, Default)]
struct StateEdges {
    piece_edges: [Vec<Edge>; PIECES_PER_BAG],
}

pub fn solve_with_retrograde(config: SolverConfig) -> SolveResult {
    solve_state_with_retrograde(
        config,
        TetrisBoard::<10, 20>::new(),
        TetrisPieceBagState::full(),
        config.total_pieces(),
    )
}

pub fn solve_state_with_retrograde(
    config: SolverConfig,
    initial_board: TetrisBoard<10, 20>,
    initial_bag: TetrisPieceBagState,
    plies_remaining: u32,
) -> SolveResult {
    let solver = RetrogradeSolver::new(config);
    solver.solve(initial_board, initial_bag, plies_remaining)
}

struct RetrogradeSolver {
    config: SolverConfig,
    boards: BoardCache,
    state_to_id: FxHashMap<TimedStateKey, StateId>,
    states: Vec<TimedStateKey>,
    edges: Vec<StateEdges>,
    transitions: TransitionCache,
}

impl RetrogradeSolver {
    fn new(config: SolverConfig) -> Self {
        Self {
            config,
            boards: BoardCache::new(),
            state_to_id: FxHashMap::default(),
            states: Vec::new(),
            edges: Vec::new(),
            transitions: TransitionCache::new(config.admissibility),
        }
    }

    fn solve(
        mut self,
        initial_board: TetrisBoard<10, 20>,
        initial_bag: TetrisPieceBagState,
        plies_remaining: u32,
    ) -> SolveResult {
        let root_board_id = self.boards.get_or_insert(initial_board);
        let root_state = TimedStateKey {
            board_id: root_board_id,
            bag: initial_bag,
            plies_remaining,
        };
        let root_index = self.get_or_insert_state(root_state) as usize;
        self.expand_universe();

        let mut winning = vec![false; self.states.len()];
        let mut root_diagnostics = None;
        let mut policy = FxHashMap::default();
        let mut target_hits = 0;
        let mut root_progress = RootProgress::default();

        // Breadth-first insertion puts every child after its parents. A timed key
        // includes the remaining plies, so a child cannot alias an earlier layer.
        for (state_id, state) in self.states.iter().enumerate().rev() {
            if state.plies_remaining == 0 {
                let board = self.boards.boards[state.board_id as usize];
                winning[state_id] = self.config.target_contains(&board);
                continue;
            }

            // Every edge consumes one ply and only depth zero can reach the target.
            // All winning replies have the same depth. Keep the first in catalog order.
            let mut replies = [None; PIECES_PER_BAG];
            let mut all_proven = true;
            for piece in state.bag.iter_pieces() {
                let index = piece.index() as usize;
                let edges = &self.edges[state_id].piece_edges[index];
                if let Some(edge) = edges.iter().find(|edge| winning[edge.succ as usize]) {
                    let child = self.states[edge.succ as usize];
                    let terminal = child.plies_remaining == 0;
                    replies[index] = Some(WitnessEntry {
                        placement_index: edge.placement_index,
                        child_board_id: (!terminal).then_some(child.board_id),
                        terminal,
                    });
                } else {
                    all_proven = false;
                    if state_id != root_index {
                        break;
                    }
                }
            }

            // Report individual replies even when a different draw loses the root.
            if state_id == root_index {
                root_diagnostics = Some(RootDiagnostics::from_witnesses(state.bag, |branch| {
                    let index = branch.piece.index() as usize;
                    root_progress.statuses[index] = if replies[index].is_some() {
                        RootPieceStatus::Proven
                    } else {
                        RootPieceStatus::Failed
                    };
                    replies[index]
                }));
            }
            if !all_proven {
                continue;
            }
            winning[state_id] = true;
            if let Some(cycles) = cycles_remaining_from_plies(state.plies_remaining, state.bag) {
                for piece in state.bag.iter_pieces() {
                    let reply = replies[piece.index() as usize].expect("every draw has a reply");
                    target_hits += u64::from(reply.terminal);
                    policy.insert(
                        WitnessKey::new(state.board_id, state.bag, cycles, piece),
                        reply,
                    );
                }
            }
        }

        let stats = SolveStats {
            nodes_explored: self.states.len() as u64,
            target_hits,
            deepest_ply_reached: plies_remaining,
            total_plies: plies_remaining,
            retrograde_states: self.states.len(),
            retrograde_edges: self
                .edges
                .iter()
                .flat_map(|state_edges| state_edges.piece_edges.iter())
                .map(Vec::len)
                .sum(),
            retrograde_winning_states: winning.iter().filter(|&&is_winning| is_winning).count(),
            transition_cache_entries: self.transitions.len(),
            transition: self.transitions.stats(),
            ..SolveStats::default()
        };

        SolveResult {
            winning: winning[root_index],
            stats,
            boards: self.boards,
            memo_entries: self.state_to_id.len(),
            policy,
            root_diagnostics,
            root_progress,
        }
    }

    fn expand_universe(&mut self) {
        let mut cursor = 0;
        while cursor < self.states.len() {
            let state = self.states[cursor];
            if state.plies_remaining == 0 {
                cursor += 1;
                continue;
            }

            let board = self.boards.boards[state.board_id as usize];
            for branch in piece_branches(state.bag) {
                let piece = branch.piece;
                let successors = self.transitions.successors(board, piece).to_vec();
                for transition in successors {
                    let child_board_id = self.boards.get_or_insert(transition.board);
                    let child_key = TimedStateKey {
                        board_id: child_board_id,
                        bag: branch.next_bag,
                        plies_remaining: state.plies_remaining - 1,
                    };
                    let child_state_id = self.get_or_insert_state(child_key);
                    self.edges[cursor].piece_edges[piece.index() as usize].push(Edge {
                        placement_index: transition.placement.index(),
                        succ: child_state_id,
                    });
                }
            }

            cursor += 1;
        }
    }

    fn get_or_insert_state(&mut self, key: TimedStateKey) -> StateId {
        if let Some(&id) = self.state_to_id.get(&key) {
            return id;
        }

        let id = StateId::try_from(self.states.len())
            .expect("graph index must fit its packed representation");
        self.state_to_id.insert(key, id);
        self.states.push(key);
        self.edges.push(StateEdges::default());
        id
    }
}

fn cycles_remaining_from_plies(plies_remaining: u32, bag: TetrisPieceBagState) -> Option<u32> {
    if plies_remaining == 0 {
        return Some(0);
    }

    let pieces_in_bag = u32::from(bag.count());
    if pieces_in_bag == 0 || plies_remaining < pieces_in_bag {
        return None;
    }
    let completed_full_bags = plies_remaining - pieces_in_bag;
    if !completed_full_bags.is_multiple_of(BAG_LEN) {
        return None;
    }
    Some(completed_full_bags / BAG_LEN + 1)
}

#[cfg(test)]
mod tests {
    use tetris_game::{TetrisPiece, TetrisPiecePlacement};

    use crate::config::{BoardAdmissibility, TargetMode};
    use crate::fixtures::{empty_target_config, single_i_bag, single_i_clear_board};
    use crate::verifier::verify_witness_policy;

    use super::*;

    #[test]
    fn breadth_first_layers_put_every_child_after_all_its_parents() {
        let mut config = empty_target_config();
        config.admissibility.max_height = 2;
        config.admissibility.max_count = 8;
        let mut graph = RetrogradeSolver::new(config);
        let board_id = graph.boards.get_or_insert(TetrisBoard::new());
        graph.get_or_insert_state(TimedStateKey {
            board_id,
            bag: single_i_bag(),
            plies_remaining: 8,
        });
        // A bad bound must fail here before creating a huge eight-ply universe.
        let first = graph
            .transitions
            .successors(TetrisBoard::new(), TetrisPiece::I);
        assert_eq!(first.len(), 7);
        graph.expand_universe();
        let mut incoming = vec![0; graph.states.len()];
        for (index, parent) in graph.states.iter().enumerate() {
            for edge in graph.edges[index].piece_edges.iter().flatten() {
                let child = edge.succ as usize;
                assert!(child > index);
                assert_eq!(
                    graph.states[child].plies_remaining + 1,
                    parent.plies_remaining
                );
                if index == 0 {
                    assert_eq!(graph.states[child].bag, TetrisPieceBagState::full());
                }
                incoming[child] += 1;
            }
        }
        assert!(incoming.iter().any(|&parents| parents > 1));
    }

    #[test]
    fn cycles_remaining_from_plies_tracks_partial_bag_state() {
        assert_eq!(
            cycles_remaining_from_plies(35, TetrisPieceBagState::full()),
            Some(5)
        );
        assert_eq!(cycles_remaining_from_plies(1, single_i_bag()), Some(1));
        assert_eq!(cycles_remaining_from_plies(2, single_i_bag()), None);
        assert_eq!(cycles_remaining_from_plies(0, single_i_bag()), Some(0));
        assert_eq!(
            cycles_remaining_from_plies(6, TetrisPieceBagState::full()),
            None
        );
        assert_eq!(
            cycles_remaining_from_plies(7, TetrisPieceBagState::from_pieces([])),
            None
        );
    }

    #[test]
    fn retrograde_solves_one_piece_empty_reset() {
        let config = empty_target_config();
        let result = solve_state_with_retrograde(config, single_i_clear_board(), single_i_bag(), 1);

        assert!(result.winning);
        // Only the horizontal I in the four-cell gap survives these caps.
        let stats = result.stats;
        assert_eq!(stats.total_plies, 1);
        assert_eq!(stats.deepest_ply_reached, 1);
        assert_eq!(stats.nodes_explored, 2);
        assert_eq!(stats.retrograde_states, 2);
        assert_eq!(stats.retrograde_edges, 1);
        assert_eq!(stats.retrograde_winning_states, 2);
        assert_eq!(stats.transition_cache_entries, 1);
        assert_eq!(stats.transition.successors_generated, 1);
        assert_eq!(stats.target_hits, 1);
        let verification =
            verify_witness_policy(config, &result.boards, &result.policy, 0, single_i_bag(), 1);
        assert!(verification.is_clean());
    }

    #[test]
    fn expected_one_piece_witness_is_legal() {
        let placement = <TetrisPiecePlacement<10>>::all_from_piece(TetrisPiece::I)[0];
        let mut board = single_i_clear_board();
        let result = board.apply_piece_placement(placement);

        assert_eq!(result.lines_cleared, 1);
        assert_eq!(board, TetrisBoard::<10, 20>::new());
    }

    #[test]
    fn reports_each_initial_draw_even_when_the_other_order_fails() {
        let config = SolverConfig {
            bag_cycles: 1,
            admissibility: BoardAdmissibility {
                max_height: 2,
                max_holes: 0,
                ..BoardAdmissibility::default()
            },
            target_mode: TargetMode::LowClean,
            closed_set_admissibility: BoardAdmissibility::default(),
        };
        let mut mixed = 0;
        let mut checked = 0;
        for first in TetrisPiece::all() {
            for second in TetrisPiece::all() {
                if first.index() >= second.index() {
                    continue;
                }
                checked += 1;
                let bag = TetrisPieceBagState::from_pieces([first, second]);
                let result = solve_state_with_retrograde(config, TetrisBoard::new(), bag, 2);
                let root = result.root_diagnostics.expect("two possible draws");
                assert_eq!(root.pieces.len(), 2);
                assert_eq!(root.total_pieces, 2);
                let mut expected = 0;
                for (entry, (a, b)) in root.pieces.iter().zip([(first, second), (second, first)]) {
                    // Replay both placements directly. No cache, branch ordering or policy lookup.
                    let mut valid = Vec::new();
                    for &move_a in <TetrisPiecePlacement<10>>::all_from_piece(a) {
                        let mut board = TetrisBoard::<10, 20>::new();
                        if board.apply_piece_placement(move_a).is_lost
                            || board.height() > 2
                            || board.total_holes() != 0
                        {
                            continue;
                        }
                        if <TetrisPiecePlacement<10>>::all_from_piece(b)
                            .iter()
                            .any(|&move_b| {
                                let mut next = board;
                                !next.apply_piece_placement(move_b).is_lost
                                    && next.height() <= 2
                                    && next.total_holes() == 0
                            })
                        {
                            valid.push(move_a.index());
                        }
                    }
                    assert_eq!(entry.piece_index, a.index());
                    assert_eq!(entry.piece_name, a.to_string());
                    assert_eq!(entry.proven, !valid.is_empty(), "order {a} then {b}");
                    assert_eq!(entry.placement_index, valid.first().copied());
                    expected += usize::from(!valid.is_empty());
                }
                mixed += usize::from(expected == 1);
                assert_eq!(root.proven_pieces, expected);
                assert_eq!(root.piece_coverage, [0.0, 0.5, 1.0][expected]);
                assert_eq!(result.root_progress.proven_count(), expected);
                assert_eq!(result.root_progress.failed_count(), 2 - expected);
                assert_eq!(result.winning, expected == 2);
                for piece in [first, second] {
                    let key = WitnessKey::new(0, bag, 1, piece);
                    assert_eq!(result.policy.contains_key(&key), result.winning);
                }
            }
        }
        assert_eq!(checked, 21);
        assert!(mixed > 0);
    }
}
