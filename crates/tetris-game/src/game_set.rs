use std::ops::{Index, IndexMut};

use tetris_utils::HeaplessVec;

use crate::tetris::{
    TetrisBoard, TetrisGame, TetrisPiece, TetrisPieceOrientation, TetrisPiecePlacement,
};

/// Maximum number of games in a [`TetrisGameSet`].
///
/// This limit exists because `TetrisGameSet` is stack-allocated for performance.
/// Adjust this constant if you need larger batch sizes.
pub const MAX_GAMES: usize = 1024;

/// Error type for `TetrisGameSet` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TetrisGameSetError {
    /// The requested number of games exceeds the maximum capacity.
    TooManyGames { requested: usize, max: usize },
}

impl std::fmt::Display for TetrisGameSetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooManyGames { requested, max } => {
                write!(f, "requested {requested} games, but maximum is {max}")
            }
        }
    }
}

impl std::error::Error for TetrisGameSetError {}

/// A collection of Tetris games for parallel/batch operations.
///
/// This struct enables efficient batch processing of multiple games simultaneously,
/// useful for:
/// - Monte Carlo simulations
/// - Reinforcement learning with parallel environments
/// - Batch evaluation of AI agents
///
/// The set is stack-allocated with a maximum capacity of [`MAX_GAMES`].
#[derive(Clone, Copy, Debug)]
pub struct TetrisGameSet(pub HeaplessVec<TetrisGame, MAX_GAMES>);

impl TetrisGameSet {
    /// Create a new TetrisGameSet with N default games.
    pub fn new(num_games: usize) -> Self {
        assert!(
            num_games <= MAX_GAMES,
            "Too many games. MAX_GAMES = {}",
            MAX_GAMES
        );
        let mut games = HeaplessVec::new();
        (0..num_games).for_each(|_| games.push(<TetrisGame>::new()));
        Self(games)
    }

    /// Create a new TetrisGameSet with N games using the provided seed.
    ///
    /// Each game gets a slightly different seed (seed + index).
    ///
    pub fn new_with_seed(seed: u64, num_games: usize) -> Self {
        assert!(
            num_games <= MAX_GAMES,
            "Too many games. MAX_GAMES = {}",
            MAX_GAMES
        );
        let mut games = HeaplessVec::new();
        (0..num_games).for_each(|i| games.push(<TetrisGame>::new_with_seed(seed + i as u64)));
        Self(games)
    }

    /// Create a new TetrisGameSet with N games using the same seed.
    pub fn new_with_same_seed(seed: u64, num_games: usize) -> Self {
        assert!(
            num_games <= MAX_GAMES,
            "Too many games. MAX_GAMES = {}",
            MAX_GAMES
        );
        let mut games = HeaplessVec::new();
        (0..num_games).for_each(|_| games.push(<TetrisGame>::new_with_seed(seed)));
        Self(games)
    }

    /// Returns the number of games in the set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the set contains no games.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Create a `TetrisGameSet` from a slice of games.
    pub fn from_games(games: &[TetrisGame]) -> Self {
        assert!(
            games.len() <= MAX_GAMES,
            "games.len() must be less than or equal to MAX_GAMES"
        );
        let mut input_games = HeaplessVec::new();
        input_games.fill_from_slice(games);
        Self(input_games)
    }

    /// Returns all boards as a vector.
    #[must_use]
    pub fn boards(&self) -> HeaplessVec<TetrisBoard<10, 20>, MAX_GAMES> {
        self.0.map(|game| game.board)
    }

    /// Returns all current pieces as a vector.
    #[must_use]
    pub fn current_pieces(&self) -> HeaplessVec<TetrisPiece, MAX_GAMES> {
        self.0.map(|game| game.current_piece())
    }

    /// Returns all piece counts as a vector.
    #[must_use]
    pub fn piece_counts(&self) -> HeaplessVec<u32, MAX_GAMES> {
        self.0.map(|game| game.piece_count)
    }

    /// Get the current placements for all games.
    ///
    /// These are the placements that can be applied to the current piece.
    #[must_use]
    pub fn current_placements(&self) -> Vec<&[TetrisPiecePlacement<10>]> {
        self.0
            .into_iter()
            .map(|game| game.current_placements())
            .collect()
    }

    /// Applies placements to the corresponding games and returns their loss flags.
    /// Each game updates its line counts and draws its next piece if play continues.
    pub fn apply_placement(&mut self, placements: &[TetrisPiecePlacement<10>]) -> Vec<bool> {
        self.0
            .into_iter_mut()
            .zip(placements)
            .map(|(game, &placement)| game.apply_placement(placement).is_lost)
            .collect()
    }

    /// Places each game's current piece at its corresponding orientation.
    /// Returns loss flags in game order; surviving games draw their next piece.
    pub fn apply_placement_from_orientations(
        &mut self,
        orientations: &[TetrisPieceOrientation<10>],
    ) -> Vec<bool> {
        self.0
            .into_iter_mut()
            .zip(orientations)
            .map(|(game, &orientation)| {
                game.apply_placement(TetrisPiecePlacement {
                    piece: game.current_piece(),
                    orientation,
                })
                .is_lost
            })
            .collect()
    }

    /// Resets any games that are in a lost state.
    ///
    /// Each lost game is reset with a new seed derived from its RNG.
    /// Returns the number of games that were reset.
    pub fn reset_lost_games(&mut self) -> usize {
        self.0
            .into_iter_mut()
            .map(|game| {
                if game.board.is_lost() {
                    let next_seed = game.rng.next_u64();
                    game.reset(Some(next_seed));
                    1
                } else {
                    0
                }
            })
            .sum()
    }

    /// Resets all games to their initial state (original seeds).
    pub fn reset_all(&mut self) {
        self.0.into_iter_mut().for_each(|game| game.reset(None));
    }

    /// Permute the gameset using the provided permutation vector.
    ///
    /// The permutation vector must be the same length as the gameset and contain
    /// valid indices (0..len). Each index should appear exactly once.
    pub fn permute(&mut self, permutation: &[usize]) {
        assert_eq!(permutation.len(), self.len(), "Permutation length mismatch");
        let mut new_games = HeaplessVec::new();
        for &idx in permutation {
            new_games.push(*self.0.get(idx).expect("permutation index out of bounds"));
        }
        self.0 = new_games;
    }

    /// Removes all games that are in a lost state from the set.
    pub fn drop_lost_games(&mut self) {
        self.0.retain(|game| !game.board.is_lost());
    }
}

impl Index<usize> for TetrisGameSet {
    type Output = TetrisGame;

    fn index(&self, index: usize) -> &Self::Output {
        self.0
            .get(index)
            .expect("TetrisGameSet index out of bounds")
    }
}

impl IndexMut<usize> for TetrisGameSet {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.0
            .get_mut(index)
            .expect("TetrisGameSet index out of bounds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_preserve_count_and_seed_assignment() {
        let empty = TetrisGameSet::new(0);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());

        let defaults = TetrisGameSet::new(3);
        assert_eq!(defaults.len(), 3);
        assert!(!defaults.is_empty());
        assert_eq!(defaults.0.to_slice(), &[TetrisGame::new(); 3]);

        let distinct = TetrisGameSet::new_with_seed(17, 3);
        let expected = [
            TetrisGame::new_with_seed(17),
            TetrisGame::new_with_seed(18),
            TetrisGame::new_with_seed(19),
        ];
        assert_eq!(distinct.0.to_slice(), &expected);
        let same = TetrisGameSet::new_with_same_seed(17, 3);
        assert_eq!(same.0.to_slice(), &[expected[0]; 3]);
    }

    #[test]
    fn projections_preserve_game_order_and_current_state() {
        let mut games = [
            TetrisGame::new_with_seed(23),
            TetrisGame::new_with_seed(47),
            TetrisGame::new_with_seed(71),
        ];
        for (index, game) in games.iter_mut().enumerate() {
            for _ in 0..index {
                let placement = game.current_placements()[0];
                assert!(!game.apply_placement(placement).is_lost);
            }
        }
        let set = TetrisGameSet::from_games(&games);
        assert_eq!(set.0.to_slice(), &games);
        assert_eq!(set.boards().to_slice(), &games.map(|game| game.board));
        assert_eq!(
            set.current_pieces().to_slice(),
            &games.map(|game| game.current_piece())
        );
        assert_eq!(set.piece_counts().to_slice(), &[0, 1, 2]);
        assert_eq!(
            set.current_placements(),
            games
                .iter()
                .map(TetrisGame::current_placements)
                .collect::<Vec<_>>()
        );
        for (index, game) in games.iter().enumerate() {
            assert_eq!(&set[index], game);
        }
    }

    #[test]
    fn batch_moves_match_individual_games_including_losses() {
        let mut games = [TetrisGame::new_with_seed(23); 3];
        games[0].board.fill();
        let placements = games.map(|game| game.current_placements()[0]);
        let orientations = placements.map(|placement| placement.orientation);
        let mut by_placement = TetrisGameSet::from_games(&games);
        let mut by_orientation = TetrisGameSet::from_games(&games);

        for (game, placement) in games.iter_mut().zip(placements) {
            game.apply_placement(placement);
        }
        assert_eq!(
            by_placement.apply_placement(&placements),
            [true, false, false]
        );
        assert_eq!(
            by_orientation.apply_placement_from_orientations(&orientations),
            [true, false, false]
        );
        assert_eq!(by_placement.0.to_slice(), &games);
        assert_eq!(by_orientation.0.to_slice(), &games);
    }

    #[test]
    fn reset_lost_games_preserves_survivors_and_reseeds_only_losses() {
        let mut games = [
            TetrisGame::new_with_seed(23),
            TetrisGame::new_with_seed(47),
            TetrisGame::new_with_seed(71),
        ];
        let placement = games[1].current_placements()[0];
        assert!(!games[1].apply_placement(placement).is_lost);
        games[0].board.fill();
        games[2].board.fill();
        let mut set = TetrisGameSet::from_games(&games);
        let expected = [
            TetrisGame::new_with_seed(games[0].rng.next_u64()),
            games[1],
            TetrisGame::new_with_seed(games[2].rng.next_u64()),
        ];

        assert_eq!(set.reset_lost_games(), 2);
        assert_eq!(set.0.to_slice(), &expected);
        assert_eq!(set.reset_lost_games(), 0);
        assert_eq!(set.0.to_slice(), &expected);
    }

    #[test]
    fn reset_all_restores_original_seeded_games() {
        let fresh = [TetrisGame::new_with_seed(23), TetrisGame::new_with_seed(47)];
        let mut set = TetrisGameSet::from_games(&fresh);
        let placements = fresh.map(|game| game.current_placements()[0]);
        assert_eq!(set.apply_placement(&placements), [false, false]);
        set[0].board.fill();

        set.reset_all();
        assert_eq!(set.0.to_slice(), &fresh);
    }

    #[test]
    fn permutation_mutable_indexing_and_removal_preserve_surviving_games() {
        let games = [
            TetrisGame::new_with_seed(23),
            TetrisGame::new_with_seed(47),
            TetrisGame::new_with_seed(71),
        ];
        let mut set = TetrisGameSet::from_games(&games);
        set.permute(&[2, 0, 1]);
        assert_eq!(set.0.to_slice(), &[games[2], games[0], games[1]]);

        set[1].board.fill();
        assert!(set.0.get(1).expect("second game exists").board.is_lost());
        set.drop_lost_games();
        assert_eq!(set.0.to_slice(), &[games[2], games[1]]);
        set.drop_lost_games();
        assert_eq!(set.0.to_slice(), &[games[2], games[1]]);

        set[0].board.fill();
        set[1].board.fill();
        set.drop_lost_games();
        assert!(set.is_empty());
    }

    #[test]
    fn capacity_error_display_reports_requested_and_supported_counts() {
        let error = TetrisGameSetError::TooManyGames {
            requested: 9,
            max: 8,
        };
        assert_eq!(error.to_string(), "requested 9 games, but maximum is 8");
    }
}
