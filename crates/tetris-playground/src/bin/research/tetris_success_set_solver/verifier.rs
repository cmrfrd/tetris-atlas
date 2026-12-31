use std::collections::{HashMap, HashSet};

use serde::Serialize;
use tetris_game::TetrisPiecePlacement;

use crate::admissibility::board_is_admissible;
use crate::config::SolverConfig;
use crate::proof::{BagKey, BagNodeId, NodeResolution, PieceNode, ProofSolveResult};
use tetris_playground::bags::{next_bag_state, piece_branches};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct ReplayVerification {
    pub won_bags_checked: usize,
    pub won_pieces_checked: usize,
    pub lost_pieces_checked: usize,
    pub witness_replays: usize,
    pub lost_piece_placements_checked: usize,
    pub replay_failures: usize,
    pub missing_node_failures: usize,
    pub bag_transition_failures: usize,
    pub resolution_failures: usize,
}

impl ReplayVerification {
    pub const fn is_clean(self) -> bool {
        self.replay_failures == 0
            && self.missing_node_failures == 0
            && self.bag_transition_failures == 0
            && self.resolution_failures == 0
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "Proof node IDs originate from checked interning and proof extraction preserves a subset of those nodes."
)]
pub fn verify_replay(config: SolverConfig, result: &ProofSolveResult) -> ReplayVerification {
    let mut verification = ReplayVerification::default();
    let Some(root) = result.bag_nodes.get(result.root_bag as usize) else {
        verification.missing_node_failures += 1;
        return verification;
    };
    if root.key.board != config.root.board || root.key.bag != config.root.bag {
        verification.resolution_failures += 1;
    }
    let mut bag_by_key = HashMap::<BagKey, BagNodeId>::with_capacity(result.bag_nodes.len());
    let mut won_bag_keys = HashSet::<BagKey>::new();

    for (bag_id, bag) in result.bag_nodes.iter().enumerate() {
        if bag.key.bag.empty()
            || bag.key.board.is_lost()
            || !board_is_admissible(bag.key.board, config.admissibility)
        {
            verification.resolution_failures += 1;
        }
        if bag_by_key.insert(bag.key, bag_id as BagNodeId).is_some() {
            verification.resolution_failures += 1;
        }
        if bag.resolution == NodeResolution::Won {
            won_bag_keys.insert(bag.key);
        }
    }

    for (bag_id, bag) in result.bag_nodes.iter().enumerate() {
        if bag.resolution != NodeResolution::Won {
            continue;
        }
        verification.won_bags_checked += 1;
        for branch in piece_branches(bag.key.bag) {
            let Some(piece_id) = bag.piece_nodes[branch.piece.index() as usize] else {
                verification.missing_node_failures += 1;
                continue;
            };
            let Some(piece) = result.piece_nodes.get(piece_id as usize) else {
                verification.missing_node_failures += 1;
                continue;
            };
            if piece.resolution != NodeResolution::Won
                || piece.parent_bag as usize != bag_id
                || piece.key.board != bag.key.board
                || piece.key.bag != bag.key.bag
                || piece.key.piece != branch.piece
            {
                verification.resolution_failures += 1;
                continue;
            }

            verification.won_pieces_checked += 1;
            verify_winning_piece(
                config,
                result,
                &bag_by_key,
                bag.key,
                piece,
                &mut verification,
            );
        }
    }

    for piece in &result.piece_nodes {
        if piece.resolution != NodeResolution::Lost {
            continue;
        }
        verification.lost_pieces_checked += 1;
        verify_lost_piece(config, &won_bag_keys, piece, &mut verification);
    }

    verification
}

fn verify_winning_piece(
    config: SolverConfig,
    result: &ProofSolveResult,
    bag_key: &HashMap<BagKey, BagNodeId>,
    parent_key: BagKey,
    piece: &PieceNode,
    verification: &mut ReplayVerification,
) {
    let Some(best_action) = piece.best_action else {
        verification.missing_node_failures += 1;
        return;
    };
    if best_action as usize >= <tetris_game::TetrisPiecePlacement<10>>::NUM_PLACEMENTS {
        verification.replay_failures += 1;
        return;
    }
    let placement = <TetrisPiecePlacement<10>>::from_index(best_action);
    if placement.piece != piece.key.piece {
        verification.replay_failures += 1;
        return;
    }
    let Some(expected_next_bag) = next_bag_state(parent_key.bag, piece.key.piece) else {
        verification.bag_transition_failures += 1;
        return;
    };

    let mut replayed_board = parent_key.board;
    let outcome = replayed_board.apply_piece_placement(placement);
    verification.witness_replays += 1;
    if outcome.is_lost || !board_is_admissible(replayed_board, config.admissibility) {
        verification.replay_failures += 1;
        return;
    }

    let expected_key = BagKey {
        board: replayed_board,
        bag: expected_next_bag,
    };

    if let Some(best_child) = piece.best_child {
        let Some(child) = result.bag_nodes.get(best_child as usize) else {
            verification.missing_node_failures += 1;
            return;
        };
        if child.key.board != expected_key.board {
            verification.replay_failures += 1;
            return;
        }
        if child.key.bag != expected_key.bag {
            verification.bag_transition_failures += 1;
            return;
        }
        if child.resolution != NodeResolution::Won {
            verification.resolution_failures += 1;
            return;
        }
        return;
    }

    let Some(&target_id) = bag_key.get(&expected_key) else {
        verification.missing_node_failures += 1;
        return;
    };
    if result.bag_nodes[target_id as usize].resolution != NodeResolution::Won {
        verification.resolution_failures += 1;
    }
}

fn verify_lost_piece(
    config: SolverConfig,
    won_bag_keys: &HashSet<BagKey>,
    piece: &PieceNode,
    verification: &mut ReplayVerification,
) {
    let Some(next_bag) = next_bag_state(piece.key.bag, piece.key.piece) else {
        verification.bag_transition_failures += 1;
        return;
    };

    for &placement in <TetrisPiecePlacement<10>>::all_from_piece(piece.key.piece) {
        let mut next_board = piece.key.board;
        let outcome = next_board.apply_piece_placement(placement);
        if outcome.is_lost || !board_is_admissible(next_board, config.admissibility) {
            continue;
        }
        verification.lost_piece_placements_checked += 1;
        if won_bag_keys.contains(&BagKey {
            board: next_board,
            bag: next_bag,
        }) {
            verification.resolution_failures += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::config::{BoardAdmissibility, RootStateConfig};
    use crate::proof::solve_root;

    use super::*;

    fn no_move_config() -> SolverConfig {
        SolverConfig {
            admissibility: BoardAdmissibility {
                max_height: 0,
                max_holes: 0,
                max_cells: 0,
                max_roughness: u32::MAX,
                max_height_spread: u32::MAX,
            },
            root: RootStateConfig::default(),
        }
    }

    #[test]
    fn replay_verifier_accepts_small_no_proof() {
        let config = no_move_config();
        let result = solve_root(config).expect("solver should produce a proof result");
        let verification = verify_replay(config, &result);

        assert!(verification.is_clean());
        assert!(verification.lost_pieces_checked > 0);
    }

    #[test]
    fn replay_requires_the_requested_root_even_when_no_placement_can_survive() -> anyhow::Result<()>
    {
        let config = no_move_config();
        let mut result = solve_root(config)?;
        let mut other = config;
        other.root.bag =
            tetris_game::TetrisPieceBagState::from_pieces([tetris_game::TetrisPiece::O]);
        assert_eq!(verify_replay(other, &result).resolution_failures, 1);
        other = config;
        other.root.board = tetris_game::TetrisBoard::from_limbs([1; 10]);
        assert_eq!(verify_replay(other, &result).resolution_failures, 1);
        result.root_bag = u32::MAX;
        assert_eq!(verify_replay(config, &result).missing_node_failures, 1);
        Ok(())
    }

    #[test]
    fn matching_a_malformed_root_cannot_make_it_valid() -> anyhow::Result<()> {
        let mut config = no_move_config();
        let mut result = solve_root(config)?;
        config.root.bag = tetris_game::TetrisPieceBagState::try_from(0)?;
        result.bag_nodes[0].key.bag = config.root.bag;
        assert_eq!(verify_replay(config, &result).resolution_failures, 1);
        config.root.bag.fill();
        result.bag_nodes[0].key.bag = config.root.bag;
        config.root.board = tetris_game::TetrisBoard::from_limbs([1; 10]);
        result.bag_nodes[0].key.board = config.root.board;
        assert_eq!(verify_replay(config, &result).resolution_failures, 1);
        Ok(())
    }
}
