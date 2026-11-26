import Base
import ../Tetris/Game.bend as G
import ../Tetris/Linear.bend as L
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V

def board_bit_policy() -> +List<L.Context>:
  [L.Context{G.O{}, 16, [L.Affine{1n, []}, L.Affine{0n, [L.Term{9n, 0n, True{}, 2n}]}]}]

law linear_board_bit_changes_move:
  {L.choose(board_bit_policy(), G.Turn{G.empty(), 16, G.O{}}) == P.AtlasMove{G.R0{}, 0n} : P.AtlasMove} &
  {L.choose(board_bit_policy(), G.Turn{G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, 16, G.O{}}) ==
    P.AtlasMove{G.R0{}, 1n} : P.AtlasMove}

def linear_board_bit_changes_move():
  ({==}, {==})

def one_o_turn() -> G.Turn:
  G.Turn{G.empty(), 16, G.O{}}

def one_o_support() -> +List<G.Turn>:
  [G.Turn{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 0, G.T{}}]

def prefer_column_one() -> +List<L.Context>:
  [L.Context{G.O{}, 16, [L.Affine{0n, []}, L.Affine{1n, []}]}]

# The available column-zero move preserves this support under either model.
# The verifier accepts only when the selector really plays it.
law linear_checks_the_selected_move:
  {L.keeps(L.Certificate{board_bit_policy(), one_o_support()}, one_o_turn()) == True{} : Bool} &
  {L.keeps(L.Certificate{prefer_column_one(), one_o_support()}, one_o_turn()) == False{} : Bool}

def linear_checks_the_selected_move():
  ({==}, {==})

# Zero scores select the first in-bounds action on every draw.
law linear_zero_scores_lose:
  {V.run(~L.Certificate, ~L.choose_cert, L.Certificate{[], []},
    List.append(&2, G.Piece, G.pieces(), G.pieces()))(G.init()) == False{} : Bool}

def linear_zero_scores_lose():
  {==}
