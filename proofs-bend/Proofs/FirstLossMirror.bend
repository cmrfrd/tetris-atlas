import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Mirror.bend as M
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./EveryMove.bend as Every

# A self-mirrored observation needs a fixed move under any strictly
# reflection-equivariant deterministic move policy. The opening T turn is
# such an observation, yet has no fixed fitting move on the ten-column board.
def opening() -> G.Turn:
  G.Turn{G.empty(),U32.and(127,U32.not(G.piece_mask(G.T{}))),G.T{}}

def left(move: P.AtlasMove) -> Nat:
  match move:
    case P.AtlasMove{r,col}: col

def clockwise(move: P.AtlasMove) -> Bool:
  match move:
    case P.AtlasMove{G.R90{},col}: True{}
    case _: False{}

def centered(+col: Nat, fits: {Nat.is_le(col,7n) == True{} : Bool},
  same: {col == M.column(3n,col) : Nat}) -> Empty:
  match col:
    case 0n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,7n),0n,7n,same))
    case 1n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,6n),1n,6n,same))
    case 2n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,5n),2n,5n,same))
    case 3n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,4n),3n,4n,same))
    case 4n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,3n),4n,3n,same))
    case 5n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,2n),5n,2n,same))
    case 6n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,1n),6n,1n,same))
    case 7n: A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,0n),7n,0n,same))
    case 8n+n: A.false_true(fits)

# Horizontal T orientations have odd width. Left reflection sends column
# x to 7-x, which has no integral fixed point. For vertical orientations
# reflection exchanges R90 and R270, even if the column stays the same.
def no_fixed(+move: P.AtlasMove, +next: G.State, +lines: Nat,
  played: {P.play_move(opening(),move) == G.Played{next,lines} : G.Outcome},
  fixed: {move == M.move(G.T{},move) : P.AtlasMove}) -> Empty:
  match move:
    case P.AtlasMove{G.R0{},+col}:
      centered(col,Every.shape_fits(G.empty(),111,G.shape(G.T{},G.R0{}),col,next,lines,played),
        Equal.cong(P.AtlasMove,Nat,left,P.AtlasMove{G.R0{},col},M.move(G.T{},P.AtlasMove{G.R0{},col}),fixed))
    case P.AtlasMove{G.R180{},+col}:
      centered(col,Every.shape_fits(G.empty(),111,G.shape(G.T{},G.R180{}),col,next,lines,played),
        Equal.cong(P.AtlasMove,Nat,left,P.AtlasMove{G.R180{},col},M.move(G.T{},P.AtlasMove{G.R180{},col}),fixed))
    case P.AtlasMove{G.R90{},+col}:
      A.false_true(Equal.cong(P.AtlasMove,Bool,clockwise,M.move(G.T{},P.AtlasMove{G.R90{},col}),P.AtlasMove{G.R90{},col},
        Equal.sym(P.AtlasMove,P.AtlasMove{G.R90{},col},M.move(G.T{},P.AtlasMove{G.R90{},col}),fixed)))
    case P.AtlasMove{G.R270{},+col}:
      A.false_true(Equal.cong(P.AtlasMove,Bool,clockwise,P.AtlasMove{G.R270{},col},M.move(G.T{},P.AtlasMove{G.R270{},col}),fixed))

def safe_fixed(+move: P.AtlasMove, +out: G.Outcome, actual: {P.play_move(opening(),move) == out : G.Outcome},
  safe: {P.resume(y => True{},Some{out}) == True{} : Bool}, fixed: {move == M.move(G.T{},move) : P.AtlasMove}) -> Empty:
  match out:
    case G.Invalid{}: A.false_true(safe)
    case G.TopOut{}: A.false_true(safe)
    case G.Played{next,lines}: no_fixed(move,next,lines,actual,fixed)

# Guarantees: any online deterministic policy that survives the first T
# draw must violate strict move equivariance at that self-mirrored turn.
law first_loss_opening_mirror_obstruction:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for survived: {V.run(~D,~choose,ctx,[G.T{}])(G.init()) == True{} : Bool}
  for equivariant: {choose(ctx,M.turn(opening())) == M.move(G.T{},choose(ctx,opening())) : P.AtlasMove}
  Empty
def first_loss_opening_mirror_obstruction(D,choose,ctx,survived,equivariant):
  +move = choose(ctx,opening())
  safe_fixed(move,P.play_move(opening(),move),{==},survived,equivariant)
