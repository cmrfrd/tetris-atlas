//! Known five-bag sequences used by the empty-return experiments.

use crate::bags::{BAG_PERMUTATION_COUNT, BAG_PERMUTATIONS, PIECES_PER_BAG};
use tetris_game::TetrisPiece;

const BAGS_PER_SEQUENCE: u32 = 5;
pub const BAG_COUNT: usize = BAGS_PER_SEQUENCE as usize;
pub const TOTAL_PIECES: usize = BAG_COUNT * PIECES_PER_BAG;
pub const TOTAL_FIVE_BAG_SEQUENCES: u128 = (BAG_PERMUTATION_COUNT as u128).pow(BAGS_PER_SEQUENCE);

/// Decode an enumeration ordinal, varying the first bag fastest.
#[must_use]
pub const fn bag_tuple_from_ordinal(mut ordinal: u128) -> [usize; BAG_COUNT] {
    let mut tuple = [0; BAG_COUNT];
    let base = BAG_PERMUTATION_COUNT as u128;
    let mut i = 0;
    while i < BAG_COUNT {
        tuple[i] = (ordinal % base) as usize;
        ordinal /= base;
        i += 1;
    }
    tuple
}

/// Expand five validated permutation indices in play order.
#[must_use]
pub const fn build_sequence(indices: [usize; BAG_COUNT]) -> [TetrisPiece; TOTAL_PIECES] {
    let mut pieces = [TetrisPiece::O; TOTAL_PIECES];
    let (bags, _) = pieces.as_chunks_mut::<PIECES_PER_BAG>();
    let mut i = 0;
    while i < BAG_COUNT {
        bags[i] = BAG_PERMUTATIONS[indices[i]];
        i += 1;
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_carries_into_each_bag_and_stops_at_five_bags() {
        assert_eq!(bag_tuple_from_ordinal(0), [0; 5]);
        let mut ordinal = 1;
        for bag in 0..5 {
            let mut expected = [0; 5];
            expected[bag] = 1;
            assert_eq!(bag_tuple_from_ordinal(ordinal), expected);
            ordinal *= 5_040;
        }
        assert_eq!(ordinal, TOTAL_FIVE_BAG_SEQUENCES);
        assert_eq!(bag_tuple_from_ordinal(ordinal - 1), [5_039; 5]);
    }

    #[test]
    fn explicit_indices_expand_in_play_order_including_repeated_bags() {
        const INDICES: [usize; 5] = [0, 1, 5_039, 0, 91];
        const SEQUENCE: [TetrisPiece; 35] = build_sequence(INDICES);
        for (pieces, index) in SEQUENCE.chunks_exact(7).zip(INDICES) {
            assert_eq!(pieces, BAG_PERMUTATIONS[index]);
        }
    }
}
