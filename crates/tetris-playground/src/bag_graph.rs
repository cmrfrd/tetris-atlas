//! Flat state and successor records shared by the two seven-bag graph builders.
//! Each builder keeps its own predecessor layout and traversal algorithm.

use crate::bags::PIECES_PER_BAG;
use tetris_game::TetrisPieceBagState;

pub type BoardId = u32;
pub type StateId = u32;
pub type PackedPlacement = u8;

/// A state in the 7-bag graph: a board paired with the remaining bag contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateKey {
    pub board_id: BoardId,
    pub bag: TetrisPieceBagState,
}

impl StateKey {
    #[must_use]
    pub const fn new(board_id: BoardId, bag: TetrisPieceBagState) -> Self {
        Self { board_id, bag }
    }

    /// Pack into a `StateKeyPacked` for fast hashing.
    #[inline]
    #[must_use]
    pub fn pack(self) -> StateKeyPacked {
        StateKeyPacked((u64::from(self.board_id) << 8) | u64::from(u8::from(self.bag)))
    }
}

/// Packed representation of `StateKey` as a single u64 for fast hashing.
/// Layout: `[unused (24 bits) | board_id (32 bits) | bag (8 bits)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateKeyPacked(u64);

/// A contiguous range of edges in the flat edge array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EdgeRange {
    pub start: u32,
    pub len: u32,
}

impl EdgeRange {
    pub const EMPTY: Self = Self { start: 0, len: 0 };
}

/// Per-state metadata: the bag and per-piece edge ranges.
///
/// `piece_ranges[i]` contains the edge range for piece with `index() == i`.
/// Pieces not in the bag have `EdgeRange::EMPTY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateIndex {
    pub bag: TetrisPieceBagState,
    pub piece_ranges: [EdgeRange; PIECES_PER_BAG],
}

impl Default for StateIndex {
    fn default() -> Self {
        Self {
            bag: TetrisPieceBagState::from_pieces([]),
            piece_ranges: [EdgeRange::EMPTY; PIECES_PER_BAG],
        }
    }
}

/// A successor edge: the resulting state and the placement that produced it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatEdge {
    pub succ: StateId,
    pub placement: PackedPlacement,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tetris_game::TetrisPiecePlacement;

    #[test]
    fn key_preserves_all_bag_bits_and_the_full_board_id() {
        for board in [0, 1, 255, 256, 12345, u32::MAX >> 8, u32::MAX] {
            for mask in 0..=TetrisPieceBagState::FULL_MASK {
                let bag = TetrisPieceBagState::try_from(mask).expect("valid mask");
                let key = StateKey::new(board, bag).pack();
                assert_eq!(key.0.to_le_bytes()[0], mask);
                assert_eq!(key.0 >> 8, u64::from(board));
            }
        }
    }

    #[test]
    fn packed_edges_use_the_engine_placement_catalog() {
        for (id, &placement) in <TetrisPiecePlacement<10>>::ALL_PLACEMENTS
            .iter()
            .enumerate()
        {
            let index: PackedPlacement = placement.index();
            assert_eq!(usize::from(index), id);
            assert_eq!(<TetrisPiecePlacement<10>>::from_index(index), placement);
        }
    }
}
