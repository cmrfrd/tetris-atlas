//! Known five-bag sequences used by the empty-return experiments.

use crate::bags::{BAG_PERMUTATION_COUNT, BAG_PERMUTATIONS, PIECES_PER_BAG};
use anyhow::{Context, Result, ensure};
use tetris_game::{
    StandardTetris, TetrisBoard, TetrisGameConfig, TetrisPiece, TetrisPiecePlacement,
};

pub mod search;
pub mod tree;

const BAGS_PER_SEQUENCE: u32 = 5;
pub const BAG_COUNT: usize = BAGS_PER_SEQUENCE as usize;
pub const TOTAL_PIECES: usize = BAG_COUNT * PIECES_PER_BAG;
pub const TOTAL_FIVE_BAG_SEQUENCES: u128 = (BAG_PERMUTATION_COUNT as u128).pow(BAGS_PER_SEQUENCE);
const LINES_PER_CYCLE: usize = TOTAL_PIECES * 4 / StandardTetris::COLS;

/// Advance the SplitMix64 stream shared by compile-time and runtime workloads.
pub const fn next_random_word(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Parse the comma-separated permutation indices accepted by the two CLIs.
pub fn parse_bag_tuple(input: &str) -> Result<[usize; BAG_COUNT]> {
    let mut parts = input.split(',').map(str::trim);
    let mut tuple = [0; BAG_COUNT];
    for slot in &mut tuple {
        let token = parts.next().context("expected five bag indices")?;
        *slot = token
            .parse::<usize>()
            .with_context(|| format!("invalid bag permutation index {token:?}"))?;
        ensure!(
            *slot < BAG_PERMUTATION_COUNT,
            "bag index {slot} outside 0..{BAG_PERMUTATION_COUNT}"
        );
    }
    ensure!(
        parts.next().is_none(),
        "expected exactly {BAG_COUNT} bag indices"
    );
    Ok(tuple)
}

/// Measurements from a replay that reaches the empty board.
#[derive(Debug, PartialEq, Eq)]
pub struct Replay {
    pub lines_cleared: u32,
    pub max_height: u32,
}

/// Check a fixed sequence against the engine. Callers build the sequence from
/// five valid bag indices. This check only covers the supplied draw order.
#[must_use]
pub fn replay_witness(
    pieces: &[TetrisPiece; TOTAL_PIECES],
    placements: &[TetrisPiecePlacement<10>; TOTAL_PIECES],
    max_height: u32,
) -> Option<Replay> {
    let mut board = TetrisBoard::<10, 20>::new();
    let mut replay = Replay {
        lines_cleared: 0,
        max_height: 0,
    };
    for (&piece, &placement) in pieces.iter().zip(placements) {
        if placement.piece != piece
            || !TetrisPiecePlacement::all_from_piece(piece).contains(&placement)
        {
            return None;
        }
        let result = board.apply_piece_placement(placement);
        let height = board.height();
        if result.is_lost || height > max_height {
            return None;
        }
        replay.max_height = replay.max_height.max(height);
        replay.lines_cleared += result.lines_cleared;
    }
    (board.count() == 0 && replay.lines_cleared as usize == LINES_PER_CYCLE).then_some(replay)
}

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
fn known_return() -> ([TetrisPiece; TOTAL_PIECES], tree::Placements) {
    let pieces = build_sequence([4449, 3599, 3928, 4243, 763]);
    let moves = [
        150, 15, 0, 44, 63, 111, 42, 80, 133, 95, 48, 42, 16, 1, 122, 40, 76, 43, 148, 7, 19, 98,
        145, 25, 75, 4, 57, 35, 16, 2, 59, 132, 32, 112, 64,
    ]
    .map(TetrisPiecePlacement::from_index);
    (pieces, moves)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tetris_game::TetrisPieceOrientation;

    #[test]
    fn tuple_parser_accepts_only_five_in_range_indices() -> Result<()> {
        assert_eq!(parse_bag_tuple(" 0,5039, 21 ,0, 2")?, [0, 5039, 21, 0, 2]);
        for bad in [
            "",
            "0,1,2,3",
            "0,1,2,3,4,5",
            "0,1,2,3,4,",
            "1, ,2,3,4",
            "1,-1,2,3,4",
            "0,1,2,3,5040",
            "0,1,2,a,4",
        ] {
            assert!(parse_bag_tuple(bad).is_err(), "{bad}");
        }
        Ok(())
    }

    #[test]
    fn replay_checks_every_piece_and_the_post_clear_height_limit() {
        let (pieces, moves) = known_return();
        let replay = replay_witness(&pieces, &moves, 20).expect("first benchmark sequence");
        assert_eq!(replay.lines_cleared, 14);
        assert_eq!(
            replay_witness(&pieces, &moves, replay.max_height),
            Some(Replay {
                lines_cleared: 14,
                max_height: replay.max_height
            })
        );
        assert_eq!(replay_witness(&pieces, &moves, replay.max_height - 1), None);
        for step in 0..TOTAL_PIECES {
            let mut wrong = pieces;
            wrong[step] = if pieces[step] == TetrisPiece::I {
                TetrisPiece::O
            } else {
                TetrisPiece::I
            };
            assert!(replay_witness(&wrong, &moves, 20).is_none());
        }
        let mut broken = moves;
        broken[2].orientation = TetrisPieceOrientation::from_index(9);
        assert!(replay_witness(&pieces, &broken, 20).is_none());
        // Incorrect parent history previously emitted by the benchmark.
        broken = moves;
        broken[29] = TetrisPiecePlacement::from_index(5);
        broken[30] = TetrisPiecePlacement::from_index(44);
        assert!(replay_witness(&pieces, &broken, 20).is_none());
        let stacked = pieces.map(|p| TetrisPiecePlacement::all_from_piece(p)[0]);
        assert!(replay_witness(&pieces, &stacked, u32::MAX).is_none());
    }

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
