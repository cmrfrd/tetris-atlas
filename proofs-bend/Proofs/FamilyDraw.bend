import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/State.bend as S
import ../Tetris/BoundaryFamily.bend as F
import ./EveryMove.bend as Every
import ./FamilyCache.bend as Cache

# 08. Online policies and entry
#
# For a literal strategy, check each play equation at the source state
# and reuse the successor proof wherever the same complete state recurs.
# Cache.assemble combines the seven replies into the parent win.

# Unfold the name before substituting a literal board. Otherwise conversion
# can try to decide the whole seven-draw game just to compare the two types.
def unpack(~mem: G.Board -> Bool, +root: G.State, entry: Cache.Won(~mem, 7n, root)) ->
  {F.wins(~F.every_move, ~mem, 7n, root) == True{} : Bool}:
  entry

# Guarantees: a successful play into a winning state answers the current reveal.
# Why it matters: the kernel need only reduce one move at a time on a shared path.
law played_draw:
  for ~mem: G.Board -> Bool
  for +n: Nat
  for +drawn: Maybe<&2, G.Turn>
  for +rotation: G.Rotation
  for +column: Nat
  for +next: G.State
  for +lines: Nat
  for played: {S.play_draw(drawn, rotation, column) == G.Played{next, lines} : G.Outcome}
  for won: Cache.Won(~mem, n, next)
  Cache.Draw(~mem, n, drawn)
def played_draw(mem, n, drawn, rotation, column, next, lines, played, won):
  match drawn:
    case None{}: Every.known_true(~F.every_move, ~mem, n)
    case Some{+turn}:
      Every.hit_lift(~F.every_move, ~F.every_move, ~mem, ~Every.every_lists, n, turn,
        (P.AtlasMove{rotation, column}, next, lines, played, won), +s => w => w)

# Keep each reply as its own argument until the state is abstract.
# Reducing the tuple type at a literal board can expand its U32 words
# and force the kernel to compare two wins by running the suffix search.
def assemble(~mem: G.Board -> Bool, +n: Nat, +state: G.State, valid: {P.node_valid(state) == True{} : Bool},
  i: Cache.Draw(~mem, n, G.draw(state, G.I{})),
  j: Cache.Draw(~mem, n, G.draw(state, G.J{})),
  l: Cache.Draw(~mem, n, G.draw(state, G.L{})),
  o: Cache.Draw(~mem, n, G.draw(state, G.O{})),
  s: Cache.Draw(~mem, n, G.draw(state, G.S{})),
  t: Cache.Draw(~mem, n, G.draw(state, G.T{})),
  z: Cache.Draw(~mem, n, G.draw(state, G.Z{}))) -> Cache.Won(~mem, 1n+n, state):
  Cache.assemble(~mem, n, state, valid, (z, t, s, o, l, j, i, Unit{}))
