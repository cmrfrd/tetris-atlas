use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;
use serde::Serialize;

use tetris_game::{TetrisBoard, TetrisPiece, TetrisPiecePlacement};

use crate::config::BoardAdmissibility;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardTransition {
    pub placement: TetrisPiecePlacement<10>,
    pub board: TetrisBoard<10, 20>,
    pub lines_cleared: u32,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TransitionStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub successors_generated: u64,
    pub lost_prunes: u64,
    pub admissibility_prunes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TransitionKey {
    board: TetrisBoard<10, 20>,
    piece: TetrisPiece,
}

pub struct TransitionCache {
    admissibility: BoardAdmissibility,
    cache: FxHashMap<TransitionKey, Vec<BoardTransition>>,
    stats: TransitionStats,
}

impl TransitionCache {
    pub fn new(admissibility: BoardAdmissibility) -> Self {
        Self {
            admissibility,
            cache: FxHashMap::default(),
            stats: TransitionStats::default(),
        }
    }

    pub fn successors(
        &mut self,
        board: TetrisBoard<10, 20>,
        piece: TetrisPiece,
    ) -> &[BoardTransition] {
        let key = TransitionKey { board, piece };
        let vacant = match self.cache.entry(key) {
            Entry::Occupied(entry) => {
                self.stats.cache_hits += 1;
                return entry.into_mut();
            }
            Entry::Vacant(entry) => entry,
        };

        self.stats.cache_misses += 1;
        let mut successors = Vec::new();
        for &placement in <TetrisPiecePlacement<10>>::all_from_piece(piece) {
            let mut next_board = board;
            let result = next_board.apply_piece_placement(placement);
            if result.is_lost {
                self.stats.lost_prunes += 1;
                continue;
            }
            if !self.admissibility.contains(&next_board) {
                self.stats.admissibility_prunes += 1;
                continue;
            }
            self.stats.successors_generated += 1;
            successors.push(BoardTransition {
                placement,
                board: next_board,
                lines_cleared: result.lines_cleared,
            });
        }

        vacant.insert(successors)
    }

    #[inline]
    pub const fn stats(&self) -> TransitionStats {
        self.stats
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cache.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_cache_reuses_board_piece_successors() {
        let mut cache = TransitionCache::new(BoardAdmissibility::default());
        let board = TetrisBoard::<10, 20>::new();

        let first_count = cache.successors(board, TetrisPiece::O).len();
        let after_first = cache.stats();
        let second_count = cache.successors(board, TetrisPiece::O).len();
        let after_second = cache.stats();

        assert_eq!(first_count, 9);
        assert_eq!(first_count, second_count);
        assert_eq!(after_first.successors_generated, 9);
        assert_eq!(after_second.successors_generated, 9);
        assert_eq!(after_first.cache_misses, 1);
        assert_eq!(after_second.cache_hits, 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn cache_distinguishes_loss_from_a_board_rejected_by_the_search_caps() {
        let mut board = TetrisBoard::new();
        board.set_bit(0, 19);
        let mut cache = TransitionCache::new(BoardAdmissibility {
            max_height: 2,
            ..BoardAdmissibility::default()
        });
        // The first O overlaps the tower's column and tops out. The rest leave it standing.
        assert!(cache.successors(board, TetrisPiece::O).is_empty());
        let stats = cache.stats();
        assert_eq!(stats.lost_prunes, 1);
        assert_eq!(stats.admissibility_prunes, 8);
        assert_eq!(stats.successors_generated, 0);
        assert!(cache.successors(board, TetrisPiece::O).is_empty());
        assert_eq!(cache.stats().lost_prunes, 1);
        assert_eq!(cache.stats().admissibility_prunes, 8);
    }
}
