import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C

def after_o() -> G.State:
  G.State{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}

def after_i() -> G.State:
  G.State{G.Board{0, 0, 0, 0, 0, 0, 1, 1, 1, 1}, 125}

def shared() -> G.State:
  G.State{G.Board{3, 3, 0, 0, 0, 0, 1, 1, 1, 1}, 124}

def after_t() -> G.State:
  G.State{G.Board{3, 3, 0, 2, 3, 2, 1, 1, 1, 1}, 108}

law markov_two_orders_share_a_suffix:
  H.GameHistory([H.PlayRecord{G.O{}, G.R0{}, 0n, after_o(), 0n},
    H.PlayRecord{G.I{}, G.R0{}, 6n, shared(), 0n}], G.init(), shared()) &
  H.GameHistory([H.PlayRecord{G.I{}, G.R0{}, 6n, after_i(), 0n},
    H.PlayRecord{G.O{}, G.R0{}, 0n, shared(), 0n}], G.init(), shared()) &
  H.GameHistory([H.PlayRecord{G.T{}, G.R0{}, 3n, after_t(), 0n}], shared(), after_t())

def markov_two_orders_share_a_suffix():
  (({==}, {==}, {==}), ({==}, {==}, {==}), ({==}, {==}))

law markov_same_board_distinct_bags:
  {G.draw(G.State{G.empty(), 1}, G.I{}) == None{} : Maybe<&2, G.Turn>} &
  {G.draw(G.State{G.empty(), 3}, G.I{}) == Some{G.Turn{G.empty(), 1, G.I{}}} : Maybe<&2, G.Turn>}

def markov_same_board_distinct_bags():
  ({==}, {==})

law markov_first_preserving_reply:
  {C.choose_in_set([after_o()], G.Turn{G.empty(), 126, G.O{}}) == P.AtlasMove{G.R0{}, 0n} : P.AtlasMove} &
  {C.choose_in_set([], G.Turn{G.empty(), 126, G.O{}}) == P.AtlasMove{G.R0{}, 10n} : P.AtlasMove}

def markov_first_preserving_reply():
  ({==}, {==})
