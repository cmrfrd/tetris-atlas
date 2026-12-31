//! Seven-bag draws and the stable permutation indices used by known-sequence tools.

use tetris_game::{TetrisPiece, TetrisPieceBagState};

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

/// One branch of the adversary's choice: a drawable piece and the resulting bag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PieceBranch {
    pub piece: TetrisPiece,
    pub next_bag: TetrisPieceBagState,
}

/// Compute the bag state after drawing `piece`. Returns `None` if piece is not
/// in the bag. Refills to a full bag when the last piece is drawn.
#[inline]
#[must_use]
pub const fn next_bag_state(
    bag: TetrisPieceBagState,
    piece: TetrisPiece,
) -> Option<TetrisPieceBagState> {
    if !bag.contains(piece) {
        return None;
    }
    let mut next = bag;
    next.remove(piece);
    if next.empty() {
        next.fill();
    }
    Some(next)
}

/// Iterate over all piece branches drawable from the given bag.
#[inline]
pub fn piece_branches(bag: TetrisPieceBagState) -> impl Iterator<Item = PieceBranch> {
    TetrisPiece::all().into_iter().filter_map(move |piece| {
        next_bag_state(bag, piece).map(|next_bag| PieceBranch { piece, next_bag })
    })
}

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

    #[test]
    fn draws_match_the_mask_and_refill_only_after_the_last_piece() {
        for mask in 0u8..=127 {
            let bag = TetrisPieceBagState::try_from(mask).expect("seven-bit mask");
            let mut branches = piece_branches(bag);
            for (bit, piece) in [O, I, S, Z, T, L, J].into_iter().enumerate() {
                let draw = 1 << bit;
                let next = next_bag_state(bag, piece);
                if mask & draw == 0 {
                    assert_eq!(next, None);
                } else {
                    let expected = if mask == draw { 127 } else { mask ^ draw };
                    assert_eq!(next.map(u8::from), Some(expected));
                    let branch = branches.next().expect("drawable piece");
                    assert_eq!(branch.piece, piece);
                    assert_eq!(u8::from(branch.next_bag), expected);
                }
            }
            assert!(branches.next().is_none());
        }
    }
}
