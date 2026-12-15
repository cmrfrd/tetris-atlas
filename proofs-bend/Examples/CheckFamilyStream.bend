# Native cross-check of the byte decoder against floor footprints.
# The constants are the distinct empty-board drops in the Rust catalog,
# encoded as bit 4*y+x. Only the geometry crosses the engine boundary.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/Policy.bend as P
import ../Tetris/FamilyStream.bend as R

def masks(piece: G.Piece) -> +List<U32>:
  match piece:
    case G.I{}: [15, 4369]
    case G.J{}: [23, 116, 547, 785]
    case G.L{}: [71, 113, 275, 802]
    case G.O{}: [51]
    case G.S{}: [99, 306]
    case G.T{}: [39, 114, 305, 562]
    case G.Z{}: [54, 561]

def column(+mask: U32, +offset: U32) -> U32:
  +x = U32.shrn(mask, U32.to_nat(offset))
  U32.or(U32.and(x, 1), U32.or(U32.and(U32.shrn(x, 3n), 2),
    U32.or(U32.and(U32.shrn(x, 6n), 4), U32.and(U32.shrn(x, 9n), 8))))

def cell(shape: U32, +start: U32, +x: U32) -> U32:
  +dx = U32.sub(x, start)
  # Keep the conversion to Nat small even to the left of the sprite.
  Bool.pick(U32, U32.is_lt(dx, 4), column(shape, U32.and(dx, 3)), 0)

def board(+shape: U32, +start: U32) -> G.Board:
  G.Board{cell(shape, start, 0), cell(shape, start, 1), cell(shape, start, 2), cell(shape, start, 3),
    cell(shape, start, 4), cell(shape, start, 5), cell(shape, start, 6), cell(shape, start, 7),
    cell(shape, start, 8), cell(shape, start, 9)}

def cells(b: G.Board) -> Nat:
  G.Board{a,b0,c,d,e,f,g,h,i,j} = b
  lo = Nat.add(Nat.add(U32.popcount(a), U32.popcount(b0)), Nat.add(U32.popcount(c), U32.popcount(d)))
  mid = Nat.add(Nat.add(U32.popcount(e), U32.popcount(f)), Nat.add(U32.popcount(g), U32.popcount(h)))
  Nat.add(lo, Nat.add(mid, Nat.add(U32.popcount(i), U32.popcount(j))))

def expected(rank: Maybe<&2, U32>, +x: U32) -> Maybe<&2, G.Board>:
  match rank:
    case None{}: None{}
    case Some{+shape}:
      +b = board(shape, x)
      Bool.pick(Maybe<&2, G.Board>, Nat.is_eq(cells(b), 4n), Some{b}, None{})

type Counts is Data:
  Counts{checked: U32, legal: U32}
  Mismatch{}

def check(wanted: Maybe<&2, G.Board>, played: G.Outcome, mask: U32, rest: Counts) -> Counts:
  match wanted played rest:
    case None{} G.Invalid{} Counts{n,k}: Counts{U32.inc(n),k}
    case Some{b} G.Played{state, 0n} Counts{n,k}:
      Bool.pick(Counts, E.state_same(G.State{b, mask}, state), Counts{U32.inc(n), U32.inc(k)}, Mismatch{})
    case _ _ _: Mismatch{}

def all_codes(+piece: G.Piece, +turn: G.Turn, +mask: U32, n: Nat, rest: Counts) -> Counts:
  match n:
    case 0n: rest
    case 1n+ +i:
      +code = U32.from_nat(i)
      shape = List.get(&2, U32, masks(piece), U32.to_nat(U32.shrn(code, 4n)))
      actual = P.play_move(turn, R.decode(piece, code))
      check(expected(shape, U32.and(code, 15)), actual, mask, all_codes(piece, turn, mask, i, rest))

def drawn(piece: G.Piece, turn: Maybe<&2, G.Turn>, rest: Counts) -> Counts:
  match turn:
    case None{}: Mismatch{}
    case Some{G.Turn{b,+mask,current}}: all_codes(piece, G.Turn{b,mask,current}, mask, 256n, rest)

def all(pieces: +List<G.Piece>) -> Counts:
  match pieces:
    case Nil{}: Counts{0,0}
    case Con{+piece,tail}: drawn(piece, G.draw(G.init(), piece), all(tail))

def report(counts: Counts) -> IO(Unit):
  match counts:
    case Counts{n,k}: IO.print("FAMILY_MOVES_OK bytes=" ++ U32.show(n) ++ " legal=" ++ U32.show(k))
    case Mismatch{}: IO.die(Unit, 1, "family move catalog mismatch")

def main() -> IO(Unit):
  report(all(G.pieces()))
