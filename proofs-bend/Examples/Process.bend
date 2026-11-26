import Base
import ../Tetris/Game.bend as G
import ../Tetris/Process.bend as T
import ../Tetris/State.bend as S

def all_states(context: Unit, state: G.State) -> Bool:
  True{}

def o_left(context: Unit, state: G.State) -> Bool:
  U32.is_ne(U32.and(S.state_bag(state), G.piece_mask(G.O{})), 0)

def o_used(context: Unit, state: G.State) -> Bool:
  Bool.not(o_left(context, state))

# The two targets partition all successors by O in the remaining bag.
# The union is controllable from init, while each part has an opposing draw.
law process_pre_union_strict:
  {T.can_stay(T.table(~Unit, ~all_states, G.pieces(), Unit{}, G.init())) == True{} : Bool} &
  {T.can_stay(T.table(~Unit, ~o_left, G.pieces(), Unit{}, G.init())) == False{} : Bool} &
  {T.can_stay(T.table(~Unit, ~o_used, G.pieces(), Unit{}, G.init())) == False{} : Bool}

def process_pre_union_strict():
  ({==}, {==}, {==})

def uses_left_column(context: Unit, state: G.State) -> Bool:
  G.State{G.Board{first, b, c, d, e, f, g, h, i, j}, remaining} = state
  U32.is_ne(first, 0)

def avoids_left_column(context: Unit, state: G.State) -> Bool:
  Bool.not(uses_left_column(context, state))

def no_states(context: Unit, state: G.State) -> Bool:
  False{}

# With only O available the player can achieve either target separately.
# A single move cannot achieve their empty intersection.
law process_pre_intersection_strict:
  {T.can_stay(T.table(~Unit, ~uses_left_column, G.pieces(), Unit{}, G.State{G.empty(), 1})) == True{} : Bool} &
  {T.can_stay(T.table(~Unit, ~avoids_left_column, G.pieces(), Unit{}, G.State{G.empty(), 1})) == True{} : Bool} &
  {T.can_stay(T.table(~Unit, ~no_states, G.pieces(), Unit{}, G.State{G.empty(), 1})) == False{} : Bool}

def process_pre_intersection_strict():
  ({==}, {==}, {==})
