import Base
import ../Tetris/Game.bend as G
import ../Rules/State.bend as R
import ../Rules/Cells.bend as C
import ../Rules/History.bend as H
import ./BagCount.bend as BagCount
import ./FullClear.bend as FullClear
import ./Arithmetic.bend as A

def step(+start: U32, +piece: G.Piece, +end: U32,
  nonempty: {U32.is_zero(start) == False{} : Bool},
  accepted: {G.draw(G.State{G.empty(), start}, piece) == Some{G.Turn{G.empty(), end, piece}} : Maybe<&2, G.Turn>}) ->
  {1n+C.column_count(end) == C.column_count(start) : Nat}:
  %accepted : R.DrawCount(start, _)
  %nonempty :
    R.DrawCount(G.refill(start, _), G.draw(G.State{G.empty(), start}, piece))
  BagCount.draw(G.State{G.empty(), start}, piece)

def count(+records: +List<H.BagDraw>, +start: U32, +end: U32, epoch: H.Epoch(start, records, end)) ->
  {Nat.add(H.length(records), C.column_count(end)) == C.column_count(start) : Nat}:
  match records:
    case Nil{}:
      Equal.sym(Nat, C.column_count(start), C.column_count(end), Equal.cong(U32, Nat, value => C.column_count(value), start, end, epoch))
    case Con{H.BagDraw{+piece, +remaining}, +tail}:
      (nonempty, accepted, child) = epoch
      Equal.trans(Nat, 1n+Nat.add(H.length(tail), C.column_count(end)), 1n+C.column_count(remaining), C.column_count(start),
        Equal.cong(Nat, Nat, value => 1n+value, Nat.add(H.length(tail), C.column_count(end)), C.column_count(remaining), count(tail, remaining, end, child)),
        step(start, piece, remaining, nonempty, accepted))


def seven_count(+records: +List<H.BagDraw>, +end: U32, epoch: H.Epoch(127, records, end),
  seven: {H.length(records) == 7n : Nat}) -> {7n+C.column_count(end) == 7n : Nat}:
  %seven : {Nat.add(_, C.column_count(end)) == 7n : Nat}
  count(records, 127, end, epoch)

def predecessor(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: p

def exhausted(+records: +List<H.BagDraw>, +end: U32, epoch: H.Epoch(127, records, end),
  seven: {H.length(records) == 7n : Nat}) -> {end == 0 : U32}:
  FullClear.count_zero(end, Equal.cong(Nat, Nat, value => predecessor(predecessor(predecessor(predecessor(predecessor(predecessor(predecessor(value))))))), 7n+C.column_count(end), 7n, seven_count(records, end, epoch, seven)))

def le_add(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.add(a, b)) == True{} : Bool}:
  match a:
    case 0n: A.zero_le(b)
    case 1n+p: le_add(p, b)

def bounded(+records: +List<H.BagDraw>, +end: U32, epoch: H.Epoch(127, records, end)) ->
  {Nat.is_le(H.length(records), 7n) == True{} : Bool}:
  %count(records, 127, end, epoch) : {Nat.is_le(H.length(records), _) == True{} : Bool}
  le_add(H.length(records), C.column_count(end))
