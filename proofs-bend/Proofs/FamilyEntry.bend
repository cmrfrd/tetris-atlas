import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ./Equality.bend as Equality
import ./BoardSet.bend as BoardLaws
import ./BoundaryFamily.bend as Family
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# The new game is State{empty, 127}; a boundary state is State{board, 0}.
# `G.draw` refills an exhausted bag to 127 before drawing, and
# `P.node_valid` accepts both masks, so a full bag and an exhausted bag play
# the same whole bag. When the empty board is a member of a closed family,
# the closure check already contains the entry check.
#
#   closed(boards) ── empty ∈ boards ──> wins(7, State{empty, 0})
#                                              │ fresh_bag
#                                              v
#                                        wins(7, State{empty, 127}) = entry
#
# Depth zero is excluded: there the landing test reads the mask itself.

# One level of `F.wins` with the state replaced by what the level reads from
# it: its validity bit and its seven draws.
def level(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, valid: Bool,
  o: Maybe<&2, G.Turn>, i: Maybe<&2, G.Turn>, s: Maybe<&2, G.Turn>, z: Maybe<&2, G.Turn>,
  t: Maybe<&2, G.Turn>, l: Maybe<&2, G.Turn>, j: Maybe<&2, G.Turn>) -> Bool:
  F.both(valid, unit => F.evaluate(~cands, ~mem, n,
    F.All{F.draw_goal(~cands, o), F.All{F.draw_goal(~cands, i),
      F.All{F.draw_goal(~cands, s), F.All{F.draw_goal(~cands, z),
        F.All{F.draw_goal(~cands, t), F.All{F.draw_goal(~cands, l),
          F.draw_goal(~cands, j)}}}}}}))

def level_of(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +a: G.State) -> Bool:
  level(~cands, ~mem, n, P.node_valid(a), G.draw(a, G.O{}), G.draw(a, G.I{}), G.draw(a, G.S{}),
    G.draw(a, G.Z{}), G.draw(a, G.T{}), G.draw(a, G.L{}), G.draw(a, G.J{}))

# Guarantees: two states with the same validity bit and the same seven draws win the same positive depths.
# Why it matters: the proof never normalises a candidate list or a play, so it stays cheap when the candidates and the family are concrete.
law wins_same_draws:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for +n: Nat
  for +a: G.State
  for +b: G.State
  for valid: {P.node_valid(a) == P.node_valid(b) : Bool}
  for o: {G.draw(a, G.O{}) == G.draw(b, G.O{}) : Maybe<&2, G.Turn>}
  for i: {G.draw(a, G.I{}) == G.draw(b, G.I{}) : Maybe<&2, G.Turn>}
  for s: {G.draw(a, G.S{}) == G.draw(b, G.S{}) : Maybe<&2, G.Turn>}
  for z: {G.draw(a, G.Z{}) == G.draw(b, G.Z{}) : Maybe<&2, G.Turn>}
  for t: {G.draw(a, G.T{}) == G.draw(b, G.T{}) : Maybe<&2, G.Turn>}
  for l: {G.draw(a, G.L{}) == G.draw(b, G.L{}) : Maybe<&2, G.Turn>}
  for j: {G.draw(a, G.J{}) == G.draw(b, G.J{}) : Maybe<&2, G.Turn>}
  {F.wins(~cands, ~mem, 1n+n, a) == F.wins(~cands, ~mem, 1n+n, b) : Bool}
def wins_same_draws(cands, mem, n, a, b, valid, o, i, s, z, t, l, j):
  %Equal.sym(Bool, P.node_valid(a), P.node_valid(b), valid) :
    {level(~cands, ~mem, n, _, G.draw(a, G.O{}), G.draw(a, G.I{}), G.draw(a, G.S{}), G.draw(a, G.Z{}), G.draw(a, G.T{}), G.draw(a, G.L{}), G.draw(a, G.J{})) == level_of(~cands, ~mem, n, b) : Bool}
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(a, G.O{}), G.draw(b, G.O{}), o) :
    {level(~cands, ~mem, n, P.node_valid(b), _, G.draw(a, G.I{}), G.draw(a, G.S{}), G.draw(a, G.Z{}), G.draw(a, G.T{}), G.draw(a, G.L{}), G.draw(a, G.J{})) == level_of(~cands, ~mem, n, b) : Bool}
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(a, G.I{}), G.draw(b, G.I{}), i) :
    {level(~cands, ~mem, n, P.node_valid(b), G.draw(b, G.O{}), _, G.draw(a, G.S{}), G.draw(a, G.Z{}), G.draw(a, G.T{}), G.draw(a, G.L{}), G.draw(a, G.J{})) == level_of(~cands, ~mem, n, b) : Bool}
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(a, G.S{}), G.draw(b, G.S{}), s) :
    {level(~cands, ~mem, n, P.node_valid(b), G.draw(b, G.O{}), G.draw(b, G.I{}), _, G.draw(a, G.Z{}), G.draw(a, G.T{}), G.draw(a, G.L{}), G.draw(a, G.J{})) == level_of(~cands, ~mem, n, b) : Bool}
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(a, G.Z{}), G.draw(b, G.Z{}), z) :
    {level(~cands, ~mem, n, P.node_valid(b), G.draw(b, G.O{}), G.draw(b, G.I{}), G.draw(b, G.S{}), _, G.draw(a, G.T{}), G.draw(a, G.L{}), G.draw(a, G.J{})) == level_of(~cands, ~mem, n, b) : Bool}
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(a, G.T{}), G.draw(b, G.T{}), t) :
    {level(~cands, ~mem, n, P.node_valid(b), G.draw(b, G.O{}), G.draw(b, G.I{}), G.draw(b, G.S{}), G.draw(b, G.Z{}), _, G.draw(a, G.L{}), G.draw(a, G.J{})) == level_of(~cands, ~mem, n, b) : Bool}
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(a, G.L{}), G.draw(b, G.L{}), l) :
    {level(~cands, ~mem, n, P.node_valid(b), G.draw(b, G.O{}), G.draw(b, G.I{}), G.draw(b, G.S{}), G.draw(b, G.Z{}), G.draw(b, G.T{}), _, G.draw(a, G.J{})) == level_of(~cands, ~mem, n, b) : Bool}
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(a, G.J{}), G.draw(b, G.J{}), j) :
    {level(~cands, ~mem, n, P.node_valid(b), G.draw(b, G.O{}), G.draw(b, G.I{}), G.draw(b, G.S{}), G.draw(b, G.Z{}), G.draw(b, G.T{}), G.draw(b, G.L{}), _) == level_of(~cands, ~mem, n, b) : Bool}
  {==}

# Guarantees: at every positive depth, a board with a full bag wins exactly when the same board with an exhausted bag wins.
# Why it matters: the entry obligation from the new game is the closure obligation at the empty board.
law fresh_bag:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for +n: Nat
  for +board: G.Board
  {F.wins(~cands, ~mem, 1n+n, G.State{board, 127}) == F.wins(~cands, ~mem, 1n+n, G.State{board, 0}) : Bool}
def fresh_bag(cands, mem, n, board):
  wins_same_draws(~cands, ~mem, n, G.State{board, 127}, G.State{board, 0}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==})

# Guarantees: if a board list is closed, every listed board wins one whole bag from its exhausted-bag state.
# Why it matters: membership of the empty board in a closed family yields the first-bag win.
law closed_member_wins:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for +boards: +List<G.Board>
  for +board: G.Board
  for closed: {F.closed(~cands, ~mem, boards) == True{} : Bool}
  for listed: E.Member(G.Board, board, boards)
  {F.wins(~cands, ~mem, 7n, G.State{board, 0}) == True{} : Bool}
def closed_member_wins(cands, mem, boards, board, closed, listed):
  match boards:
    case Nil{}: Empty.absurd({F.wins(~cands, ~mem, 7n, G.State{board, 0}) == True{} : Bool}, listed)
    case Con{+head, +tail}:
      match listed:
        case Inl{equal}:
          %Equal.sym(G.Board, board, head, equal) : {F.wins(~cands, ~mem, 7n, G.State{_, 0}) == True{} : Bool}
          Equality.and_left(F.wins(~cands, ~mem, 7n, G.State{head, 0}), F.closed(~cands, ~mem, tail), closed)
        case Inr{later}:
          closed_member_wins(~cands, ~mem, tail, board,
            Equality.and_right(F.wins(~cands, ~mem, 7n, G.State{head, 0}), F.closed(~cands, ~mem, tail), closed),
            later)

# The new game wins its first bag whenever the empty board's boundary state does.
# The states are compared through `wins_same_draws` and the result is chained
# with `Equal.trans`, so no step rewrites inside a concrete `F.wins` term.
def entry_from_boundary(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool,
  won: {F.wins(~cands, ~mem, 7n, G.State{G.empty(), 0}) == True{} : Bool}) ->
  {F.wins(~cands, ~mem, 7n, G.init()) == True{} : Bool}:
  Equal.trans(Bool, F.wins(~cands, ~mem, 7n, G.init()), F.wins(~cands, ~mem, 7n, G.State{G.empty(), 0}), True{},
    wins_same_draws(~cands, ~mem, 6n, G.init(), G.State{G.empty(), 0}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}),
    won)

# Guarantees: if a board set holding the empty board is closed under the computed strategy, one bank and entry survive every finite legal draw sequence from the new game.
# Why it matters: the open theorem needs a family and its closure only; entry and covering follow.
law closed_family_plays_forever:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~rest: Boards.BoardSet
  for closed: {F.closed(~cands, ~(board => Boards.has(Boards.insert(rest, G.empty()), board)),
    Boards.boards(Boards.insert(rest, G.empty()))) == True{} : Bool}
  Branches.InfinitePlay()
def closed_family_plays_forever(cands, rest, closed):
  # An equality proof is data; one copy feeds the bank, one the entry.
  +closed = closed
  Family.boundary_family_plays_forever(~cands, ~(board => Boards.has(Boards.insert(rest, G.empty()), board)),
    ~Boards.boards(Boards.insert(rest, G.empty())),
    ~(+board => found => BoardLaws.has_sound(Boards.insert(rest, G.empty()), board, found)),
    closed,
    entry_from_boundary(~cands, ~(board => Boards.has(Boards.insert(rest, G.empty()), board)),
      closed_member_wins(~cands, ~(board => Boards.has(Boards.insert(rest, G.empty()), board)),
        Boards.boards(Boards.insert(rest, G.empty())), G.empty(), closed,
        BoardLaws.has_member(Boards.insert(rest, G.empty()), G.empty(),
          BoardLaws.insert_has(rest, G.empty())))))
