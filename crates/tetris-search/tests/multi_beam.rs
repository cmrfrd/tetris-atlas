#![feature(generic_const_exprs)]
//! The public multi-beam API must agree with independently seeded single searches.

use tetris_game::{
    TetrisBoard, TetrisGame, TetrisGameRng, TetrisPiece, TetrisPieceBagState,
    TetrisPieceOrientation, TetrisPiecePlacement,
};
use tetris_search::{
    BeamScoreMode, BeamTetrisState, TetrisBeamSearch, TetrisMultiBeamSearch,
    height_mse_beam_tetris_score,
};

const MOVES: usize = TetrisPieceOrientation::<10>::TOTAL_NUM_ORIENTATIONS;
const WIDTH: usize = 12;
const DEPTH: usize = 4;
const BEAMS: usize = 4;
const SEED: u64 = 541;
type Search<const TOP: usize> = TetrisMultiBeamSearch<BEAMS, TOP, WIDTH, DEPTH, MOVES>;
type Single = TetrisBeamSearch<WIDTH, DEPTH, MOVES>;
type Score = fn(&BeamTetrisState) -> f32;

fn position(piece: TetrisPiece, remaining: u8) -> BeamTetrisState {
    BeamTetrisState::new(TetrisGame::new_with_board_bag_piece_seeded(
        TetrisBoard::from_limbs([1, 3, 1, 0, 1, 1, 3, 1, 0, 0]),
        TetrisPieceBagState::try_from(remaining).expect("valid partial bag"),
        piece,
        37,
    ))
}

fn favor_left(state: &BeamTetrisState) -> f32 {
    let left = state.0.board.as_limbs()[0].count_ones();
    height_mse_beam_tetris_score(state) + 128.0 * f32::from(u8::try_from(left).expect("one column"))
}

fn reference<const TOP: usize>(
    base: BeamTetrisState,
    seed: u64,
    width: usize,
    depth: usize,
    scores: [Score; BEAMS],
) -> [u32; MOVES] {
    let mut votes = [0; MOVES];
    for (index, score) in scores.into_iter().enumerate() {
        let mut game = base.0;
        game.rng = TetrisGameRng::new(seed + index as u64);
        let mut beam = Single::new(score);
        beam.set_beam_width(width);
        if index == 1 {
            beam.set_score_mode(BeamScoreMode::Cumulative);
        }
        if index == 2 {
            beam.set_filter(|_| false);
        }
        let mut vote = |placement: TetrisPiecePlacement<10>| {
            assert!(game.current_placements().contains(&placement));
            votes[usize::from(placement.orientation.index())] += 1;
        };
        if TOP == 1 {
            if let Some(action) = beam
                .search_top_with_state(BeamTetrisState(game), depth)
                .and_then(|state| state.root_action)
            {
                vote(action);
            }
        } else if let Some(states) =
            beam.search_top_n_with_state::<TOP>(BeamTetrisState(game), depth)
        {
            for action in states.into_iter().filter_map(|s| s.root_action) {
                vote(action);
            }
        }
    }
    votes
}

fn compare_votes<const TOP: usize>() {
    let mut search = Search::<TOP>::new(height_mse_beam_tetris_score);
    search.searches[1].set_score_mode(BeamScoreMode::Cumulative);
    search.searches[2].set_filter(|_| false);
    // Public searches may have different configured scorers, modes and filters.
    search.searches[3] = Single::new(favor_left);
    let scores: [Score; BEAMS] = [
        height_mse_beam_tetris_score,
        height_mse_beam_tetris_score,
        height_mse_beam_tetris_score,
        favor_left,
    ];
    let mut distinct = false;
    for (piece, remaining, width, depth) in [
        (TetrisPiece::I, 0, WIDTH, DEPTH),
        (TetrisPiece::T, 1, 5, 3),
        (TetrisPiece::L, 0b11, TOP, DEPTH),
        (TetrisPiece::O, 0, WIDTH, 1),
        (TetrisPiece::S, 0, TOP, 0),
    ] {
        let state = position(piece, remaining & !(1u8 << piece.index()));
        let expected = reference::<TOP>(state, SEED, width, depth, scores);
        let with_override = reference::<TOP>(state, SEED, width, depth, [favor_left; BEAMS]);
        distinct |= expected != with_override;
        let winner = |votes: [u32; MOVES]| {
            state
                .0
                .current_placements()
                .iter()
                .copied()
                .filter(|p| votes[usize::from(p.orientation.index())] > 0)
                .max_by_key(|p| {
                    (
                        votes[usize::from(p.orientation.index())],
                        p.orientation.index(),
                    )
                })
        };
        assert_eq!(
            search
                .search_count_actions_with_seeds(state, SEED, depth, width)
                .inner(),
            expected
        );
        assert_eq!(
            search.search_with_seeds(state, SEED, depth, width),
            winner(expected)
        );
        assert_eq!(
            search
                .search_count_actions_with_seeds_using(state, SEED, depth, width, favor_left)
                .inner(),
            with_override
        );
        assert_eq!(
            search.search_with_seeds_using(state, SEED, depth, width, favor_left),
            winner(with_override)
        );
        assert!(search.searches.iter().all(|s| s.beam_width() == width));
        assert_eq!(
            search
                .search_count_actions_with_seeds(state, SEED, depth, width)
                .inner(),
            expected
        );
    }
    assert!(distinct, "the override must affect at least one vote");
}

#[test]
fn single_winner_matches_independent_beams() {
    compare_votes::<1>();
}

#[test]
fn multiple_votes_match_independent_beams() {
    compare_votes::<3>();
}

#[test]
fn no_votes_for_a_short_beam_filtered_board_or_root_only_search() {
    let state = position(TetrisPiece::O, 0);
    let mut short = Search::<WIDTH>::new(height_mse_beam_tetris_score);
    assert!(state.0.current_placements().len() < WIDTH);
    assert_eq!(short.search_with_seeds(state, SEED, 1, WIDTH), None);

    let mut search = Search::<1>::new(height_mse_beam_tetris_score).with_filter(|_| false);
    assert_eq!(search.search_with_seeds(state, SEED, 1, WIDTH), None);
    search.clear_filter();
    assert!(search.search_with_seeds(state, SEED, 1, WIDTH).is_some());
    assert_eq!(search.search_with_seeds(state, SEED, 0, WIDTH), None);
    assert_eq!(
        search.search_with_seeds_using(state, SEED, 1, WIDTH, |_| f32::NAN),
        None
    );
    assert!(search.search_with_seeds(state, SEED, 1, WIDTH).is_some());
}

#[test]
fn ties_use_the_highest_orientation_index_even_with_different_scores() {
    let state = BeamTetrisState(TetrisGame::new_with_board_bag_piece_seeded(
        TetrisBoard::new(),
        TetrisPieceBagState::try_from(0).expect("refill"),
        TetrisPiece::O,
        37,
    ));
    let mut search = Search::<1>::new(|s| {
        if s.0.board.as_limbs()[0] > 0 {
            100.0
        } else {
            0.0
        }
    });
    for beam in &mut search.searches[2..] {
        *beam = Single::new(|s| {
            if s.0.board.as_limbs()[9] > 0 {
                1.0
            } else {
                0.0
            }
        });
    }
    let counts = search.search_count_actions_with_seeds(state, SEED, 1, WIDTH);
    let mut tied = counts.nonzero_orientations();
    let first = tied.next().expect("left").0;
    let second = tied.next().expect("right").0;
    assert!(tied.next().is_none());
    assert!(first.index() < second.index());
    assert_eq!(counts.top_orientation(), (second, 2));
    assert_eq!(
        search.search_with_seeds(state, SEED, 1, WIDTH),
        Some(TetrisPiecePlacement {
            piece: TetrisPiece::O,
            orientation: second
        })
    );
}

#[test]
fn invalid_search_limits_reject_before_starting_any_beam() {
    for (depth, width) in [(1, 0), (1, WIDTH + 1), (DEPTH + 1, 4), (2, 2)] {
        for override_score in [false, true] {
            let mut search = Search::<3>::new(height_mse_beam_tetris_score);
            let state = position(TetrisPiece::L, 0);
            let invalid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if override_score {
                    search.search_with_seeds_using(state, SEED, depth, width, favor_left)
                } else {
                    search.search_with_seeds(state, SEED, depth, width)
                }
            }));
            assert!(invalid.is_err());
            assert!(search.searches.iter().all(|s| s.beam_width() == WIDTH));
        }
    }
}
