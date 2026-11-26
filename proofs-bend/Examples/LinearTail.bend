# Four admitted positions with T revealed and only O left in the bag.
# Bits in each column run from floor to ceiling. The two swapped
# positions differ only by exchanging column zero of the originals.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Linear.bend as L
import ../Tetris/State.bend as State
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C

def lower_front_original() -> G.Board:
  G.Board{262137, 0, 458752, 458752, 786432, 786432, 786432, 786432, 786432, 1048575}

def upper_front_original() -> G.Board:
  G.Board{131069, 0, 524291, 524291, 786432, 786432, 786432, 786432, 786432, 1048575}

def lower_front_swapped() -> G.Board:
  G.Board{131069, 0, 458752, 458752, 786432, 786432, 786432, 786432, 786432, 1048575}

def upper_front_swapped() -> G.Board:
  G.Board{262137, 0, 524291, 524291, 786432, 786432, 786432, 786432, 786432, 1048575}

def board_turn(board: G.Board) -> G.Turn:
  G.Turn{board, 1, G.T{}}

def survives(outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{state, lines}: True{}
    case _: False{}

def any_play(moves: +List<P.AtlasMove>, +turn: G.Turn) -> Bool:
  match moves:
    case Nil{}: False{}
    case Con{move, rest}: P.member_next(survives(P.play_move(turn, move)), unit => any_play(rest, turn))

def o_can_play(drawn: Maybe<&2, G.Turn>) -> Bool:
  match drawn:
    case None{}: False{}
    case Some{turn}: any_play(C.actions(G.O{}), turn)

def completes_tail(outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{state, lines}: o_can_play(G.draw(state, G.O{}))
    case _: False{}

def keep_first(move: P.AtlasMove, rest: +List<P.AtlasMove>, accepted: Bool) -> +List<P.AtlasMove>:
  match accepted:
    case False{}: rest
    case True{}: Con{move, rest}

def two_drop_candidates(moves: +List<P.AtlasMove>, +turn: G.Turn) -> +List<P.AtlasMove>:
  match moves:
    case Nil{}: Nil{}
    case Con{+move, rest}:
      keep_first(move, two_drop_candidates(rest, turn), completes_tail(P.play_move(turn, move)))

def survives_bag_end(board: G.Board) -> +List<P.AtlasMove>:
  two_drop_candidates(C.actions(G.T{}), board_turn(board))

def admitted_t_draw(+board: G.Board) -> Data:
  Sigma<&2, &2, {P.node_valid(G.State{board, 17}) == True{} : Bool}, _ =>
    {G.draw(G.State{board, 17}, G.T{}) == Some{board_turn(board)} : Maybe<&2, G.Turn>}>

law linear_tail_all_four_admitted:
  admitted_t_draw(lower_front_original()) & admitted_t_draw(upper_front_original()) &
  admitted_t_draw(lower_front_swapped()) & admitted_t_draw(upper_front_swapped())

def linear_tail_all_four_admitted():
  (({==}, {==}), ({==}, {==}), ({==}, {==}), ({==}, {==}))

law linear_tail_originals_require_r90:
  {survives_bag_end(lower_front_original()) == [P.AtlasMove{G.R90{}, 0n}] : +List<P.AtlasMove>} &
  {survives_bag_end(upper_front_original()) == [P.AtlasMove{G.R90{}, 0n}] : +List<P.AtlasMove>}

def linear_tail_originals_require_r90():
  ({==}, {==})

law linear_tail_swaps_require_r270:
  {survives_bag_end(lower_front_swapped()) == [P.AtlasMove{G.R270{}, 0n}] : +List<P.AtlasMove>} &
  {survives_bag_end(upper_front_swapped()) == [P.AtlasMove{G.R270{}, 0n}] : +List<P.AtlasMove>}

def linear_tail_swaps_require_r270():
  ({==}, {==})

law linear_tail_r90_can_play_but_strands_o:
  {survives(P.play_move(board_turn(lower_front_swapped()), P.AtlasMove{G.R90{}, 0n})) == True{} : Bool} &
  {completes_tail(P.play_move(board_turn(lower_front_swapped()), P.AtlasMove{G.R90{}, 0n})) == False{} : Bool}

def linear_tail_r90_can_play_but_strands_o():
  ({==}, {==})

law linear_tail_common_area:
  {State.board_cells(lower_front_original()) == 52n : Nat} &
  {State.board_cells(upper_front_original()) == 52n : Nat} &
  {State.board_cells(lower_front_swapped()) == 52n : Nat} &
  {State.board_cells(upper_front_swapped()) == 52n : Nat}

def linear_tail_common_area():
  ({==}, {==}, {==}, {==})

law linear_tail_candidate_order:
  {List.length(&2, P.AtlasMove, C.actions(G.T{})) == 34n : Nat} &
  {List.length(&2, P.AtlasMove, C.actions(G.O{})) == 9n : Nat} &
  {List.get(&2, P.AtlasMove, C.actions(G.T{}), 8n) == Some{P.AtlasMove{G.R90{}, 0n}} : Maybe<&2, P.AtlasMove>} &
  {List.get(&2, P.AtlasMove, C.actions(G.T{}), 25n) == Some{P.AtlasMove{G.R270{}, 0n}} : Maybe<&2, P.AtlasMove>}

def linear_tail_candidate_order():
  ({==}, {==}, {==}, {==})

# x is row 17 of column zero. y is row 19 of column two.
# At R90 use max(x + 1 - y, 1 - x + y). At R270 use 2.
# The stable tie prefers R90 exactly when the bits differ.
def repaired_t_banks() -> +List<+List<L.Affine>>:
  +x_not_y = {L.Affine{0n, [L.Term{0n, 17n, True{}, 1n}, L.Term{2n, 19n, False{}, 1n}]} : L.Affine}
  +y_not_x = {L.Affine{0n, [L.Term{0n, 17n, False{}, 1n}, L.Term{2n, 19n, True{}, 1n}]} : L.Affine}
  +unscored_before = List.replicate(List<&2, L.Affine>, 8n, [])
  +unscored_between = List.replicate(List<&2, L.Affine>, 16n, [])
  List.append(&2, List<&2, L.Affine>, unscored_before,
    Con{[x_not_y, y_not_x], List.append(&2, List<&2, L.Affine>, unscored_between, [[L.Affine{2n, []}]])})

def repaired_choice(board: G.Board) -> P.AtlasMove:
  L.choose_banks(repaired_t_banks(), board_turn(board))

law linear_tail_score_bank_repair:
  {repaired_choice(lower_front_original()) == P.AtlasMove{G.R90{}, 0n} : P.AtlasMove} &
  {repaired_choice(upper_front_original()) == P.AtlasMove{G.R90{}, 0n} : P.AtlasMove} &
  {repaired_choice(lower_front_swapped()) == P.AtlasMove{G.R270{}, 0n} : P.AtlasMove} &
  {repaired_choice(upper_front_swapped()) == P.AtlasMove{G.R270{}, 0n} : P.AtlasMove}

def linear_tail_score_bank_repair():
  ({==}, {==}, {==}, {==})
