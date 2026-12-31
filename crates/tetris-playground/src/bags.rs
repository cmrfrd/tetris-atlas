//! Stable permutation indices shared by the known-sequence tools and the bag-state database.

use tetris_game::TetrisPiece;

pub const PIECES_PER_BAG: usize = TetrisPiece::all().len();
pub const BAG_PERMUTATION_COUNT: usize = 5_040;

/// Lexicographic order by engine piece index. Persisted keys depend on this order.
pub static BAG_PERMUTATIONS: [[TetrisPiece; PIECES_PER_BAG]; BAG_PERMUTATION_COUNT] = {
    let mut bag = TetrisPiece::all();
    let mut permutations = [bag; BAG_PERMUTATION_COUNT];
    let mut next = 1;
    while next < BAG_PERMUTATION_COUNT {
        // Increase the pivot before the descending suffix, then minimize the suffix.
        let mut suffix = PIECES_PER_BAG - 1;
        while bag[suffix - 1].index() >= bag[suffix].index() {
            suffix -= 1;
        }
        let pivot = suffix - 1;
        let mut successor = PIECES_PER_BAG - 1;
        while bag[successor].index() <= bag[pivot].index() {
            successor -= 1;
        }
        bag.swap(pivot, successor);
        bag.split_at_mut(suffix).1.reverse();
        permutations[next] = bag;
        next += 1;
    }
    permutations
};

#[cfg(test)]
mod tests {
    use super::*;
    use TetrisPiece::{I, J, L, O, S, T, Z};
    use itertools::Itertools;

    #[test]
    fn every_persisted_index_matches_the_original_permutation_order() {
        let expected = [O, I, S, Z, T, L, J].into_iter().permutations(7);
        assert_eq!(BAG_PERMUTATIONS.len(), 5_040);
        for (index, (actual, bag)) in BAG_PERMUTATIONS.iter().zip_eq(expected).enumerate() {
            assert_eq!(actual.as_slice(), bag, "permutation {index}");
        }
    }
}
